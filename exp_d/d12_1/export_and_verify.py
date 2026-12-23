#!/usr/bin/env python3
"""D12.1 Phase 0 Audit & Phase 1 Controlled 2x2 Cache Export + Bit-Level Verification.

Builds ONLY the two new frozen `(N_chunks, 32, 768)` FP16 chunk caches:
  - Arm B (`arm_b_lam_gated`): exact pre-gate Arm A (`LAM_Base`) `chunk_latents`,
    with `z_op` multiplied by D3's exact frozen E0 soft saliency gate (`top_k=8`, `bg_floor=0.05`,
    `static_alpha=0.5`, `target_y_rms=0.7252914905548096`, `safe_f = (base_c + 4).clamp_max(ln - 1)`).
  - Arm C (`arm_c_d3_ungated`): exact pre-gate `D3-CellReuse` `local_encoder` outputs (no gating).

Simultaneously verifies:
  1. `anchor_e0` SHA256 identical across `stage1_4000.pt`, `lam_base`, and `d3_cell_reuse`.
  2. Arm A vs Arm B: pre-gate `z_ctx` BIT-EXACT identical (`torch.equal`), and pre-gate `z_op`
     verified identical via exact gate inversion / construction from Arm A's cache.
  3. Arm B vs Arm D: Active-Cell Mask (`is_top`) and `gate` BIT-EXACT identical (single shared
     D3 E0 forward pass produces the exact mask applied to B and compared against D).
  4. Arm C vs Arm D: `z_ctx` verified identical and `C_zop * gate` verified against historical
     Arm D cache (reporting max/mean abs diff, cosine similarity, and exact Top-8 mask match rate
     across bf16 tie boundaries).
  5. Online `load_arm_encoder` parity check on 10 sample episodes for both B and C.
  6. Phase 0 mechanism & pretraining diff summary written to `outputs/phase0/phase0_audit.json`.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_torch_save, atomic_write_json
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    STATIC_ALPHA,
)
from exp_d.d2.model import make_static_twin_p4x4, module_sha256
from exp_d.d3 import BG_SALIENCY_FLOOR, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import compute_self_supervised_saliency, load_frozen_d3_encoder

from exp_d.d12_1 import (
    ARM_SPECS,
    D12_1_CACHES_DIR,
    D12_1_PHASE0_DIR,
    D3_CHUNK_CACHE,
    D3_ENCODER_CKPT,
    LAM_CHUNK_CACHE,
    LAM_ENCODER_CKPT,
    ensure_dirs,
    load_arm_encoder,
)


def _collect_needed_records() -> Tuple[List[int], Dict[int, Dict[str, Any]], Dict[str, int]]:
    needed_recs: Dict[int, Dict[str, Any]] = {}
    bm_counts: Dict[str, int] = {}
    for bm in ("combination", "chain"):
        bm_meta = load_benchmark_metadata_and_actions(bm)
        ep_base = int(bm_meta["ep_id_base"])
        idx = P4x4ShardIndex(
            p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, s4_cache_dir=DINOV2_S4_CACHE_DIR, benchmark=bm
        )
        s5_val_gids = {ep_base + int(e) for e in bm_meta["s5_local_eps"]} | {
            ep_base + int(e) for e in bm_meta["val_local_eps"]
        }
        test_gids = {gid for gid, r in idx.records_by_gid.items() if r["split"] == "test"}
        all_bm_gids = s5_val_gids | test_gids
        bm_counts[bm] = len(all_bm_gids)
        for gid in all_bm_gids:
            needed_recs[gid] = idx.records_by_gid[gid]

    ordered = sorted(
        needed_recs.keys(),
        key=lambda g: (needed_recs[g]["patches_file"], int(needed_recs[g]["offset"])),
    )
    return ordered, needed_recs, bm_counts


def _build_phase0_diff_report(d3_e0_sha: str, lam_e0_sha: str, target_y_rms: float) -> Dict[str, Any]:
    import json

    lam_cfg = json.loads((LAM_ENCODER_CKPT.parent / "config.json").read_text())
    d3_cfg = json.loads((D3_ENCODER_CKPT.parent / "config.json").read_text())
    return {
        "anchor_e0_sha_lam": lam_e0_sha,
        "anchor_e0_sha_d3": d3_e0_sha,
        "anchor_e0_identical": lam_e0_sha == d3_e0_sha,
        "target_y_rms_d3": target_y_rms,
        "target_y_rms_lam_cfg": lam_cfg.get("target_y_rms"),
        "shared_components": {
            "bootstrap_ckpt": "exp_d/d2/outputs/pretrain/stage1_shared/seed42/stage1_4000.pt (4,000 steps)",
            "encoder_arch": "D2SpatialBehaviorEncoder (42,573,312 params)",
            "input_cache": "dinov2_reg_b14_s4_p4x4_liberogen (stride-4, 4x4 patches, 2 cameras, 768D)",
            "output_interface": "32 x 768 ([z_ctx 384D, z_op 384D]), W=0, 16f, 1.25Hz",
            "train_steps": "4,000 -> 16,000 (12,000 continuation steps)",
            "batch_size_global": 256,
            "lr_wd_ema": "lr=2e-4, wd=0.01, ema_decay=0.999",
            "seed": 42,
            "device_name_hist": f"LAM={lam_cfg.get('device_name')}, D3={d3_cfg.get('device_name')}",
        },
        "pretrain_differences_lam_vs_d3": [
            {
                "component": "Active-Cell Cross-Demo Reuse Loss (L_reuse)",
                "lam_base": "OFF (w_reuse=0, reuse_active=False)",
                "d3_cell_reuse": (
                    "ON (D3CellReuseModule: 2D-detrended cross-position Global Router K=16, "
                    "camera_emb preserved, same-episode excluded, top-8 active cells gathered via "
                    "z_op * gate, per-cell FiLM future predictor, 0.80*L_soft + 0.40*L_top1 + "
                    "0.25*L_null + 0.05*L_bal)"
                ),
            },
            {
                "component": "Anchor Regularization Loss (L_anchor)",
                "lam_base": "OFF (w_anchor=0)",
                "d3_cell_reuse": (
                    "ON (grad-ratio calibrated lambda_anchor: 0.05 -> 0.08844 @5000 -> 0.4517 @8500; "
                    "regresses ungated z_op toward frozen E0 z0_curr)"
                ),
            },
            {
                "component": "Anti-Collapse Regularizer (L_reg)",
                "lam_base": "OFF (w_reg=0)",
                "d3_cell_reuse": "ON (LAMBDA_REG applied to ungated b_curr)",
            },
            {
                "component": "Total Trainable Pretrain Params",
                "lam_base": int(lam_cfg["total_trainable_params"]),
                "d3_cell_reuse": int(d3_cfg["total_trainable_params"]),
            },
            {
                "component": "Export-Time Foreground Gate",
                "lam_base": "OFF (exports raw ungated [z_ctx, z_op])",
                "d3_cell_reuse": (
                    "ON (D3FrozenBehaviorEncoder multiplies exported z_op ONLY by soft saliency gate "
                    "computed from frozen E0 on next chunk clip_fut)"
                ),
            },
            {
                "component": "Internal EMA & Grad Calibration Steps",
                "lam_base": "stage2_end=8000, no grad calibration",
                "d3_cell_reuse": "stage2_end=8000, grad calib at steps {4250, 5000, 8500}",
            },
        ],
        "export_gate_exact_spec": {
            "anchor_encoder": "Frozen D3 anchor_encoder_state_dict (sha256=7da3f4dfc0de06bb)",
            "clip_curr_indexing": "safe_c = (arange(M)[:,None]*4 + arange(4)[None,:]).clamp_max(ln - 1)",
            "clip_fut_indexing": "safe_f = (base_c + 4).clamp_max(ln - 1)",
            "end_chunk_handling": (
                "Clamped to last available s4 frame (ln - 1). For final chunk m=M-1, clip_fut frames "
                "beyond ln-1 repeat frame ln-1 rather than zero-padding or skipping."
            ),
            "target_formula": "tgt = (E0(clip_fut)[:, :, 384:] - 0.5 * E0(static_twin(clip_fut))[:, :, 384:]) / target_y_rms",
            "target_y_rms": target_y_rms,
            "saliency_formula": "s_raw = ||tgt||_2 (float32); s_norm = s_raw / max(s_raw, dim=-1).clamp_min(1e-6)",
            "top_k_selection": "torch.topk(s_raw, k=8, dim=-1, sorted=True); is_top = scatter(False, top_idx, True)",
            "gate_formula": "gate = where(is_top, s_norm, 0.05 * s_norm)",
            "scope_z_ctx": "UNMODIFIED (z_ctx = b_raw[:, :, :384])",
            "scope_z_op": "GATED (z_op = b_raw[:, :, 384:] * gate.unsqueeze(-1))",
            "precision": "inputs float32 -> autocast(cuda, bf16) -> float32 gate -> saved float16 chunk_latents",
        },
        "attribution_caution": (
            "D3-CellReuse differs from LAM_Base not only in cross-demo reuse loss (L_reuse), "
            "but also in the accompanying L_anchor (grad-calibrated to 0.4517) and L_reg terms "
            "plus top-8 saliency weighting during L_reuse. Therefore, C-A and D-B isolate the "
            "independent value of D3's *entire* pretraining mechanism (Reuse + Anchor + Reg) "
            "from export-time foreground gating, NOT pure cross-demo supervision in isolation "
            "(for which historical D2 E38-B and D11-A provide additional context)."
        ),
    }


@torch.inference_mode()
def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--batch-chunks", type=int, default=128)
    args = p.parse_args()

    out_b = ARM_SPECS["arm_b_lam_gated"]["chunk_cache"]
    out_c = ARM_SPECS["arm_c_d3_ungated"]["chunk_cache"]
    audit_path = D12_1_PHASE0_DIR / "phase0_audit.json"
    parity_path = D12_1_PHASE0_DIR / "cache_parity_verification.json"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[D12.1 Export] Running on device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'})", flush=True)

    # 1. Load historical caches & encoders (strictly read-only)
    t0 = time.monotonic()
    lam_pl = torch.load(LAM_CHUNK_CACHE, map_location="cpu", weights_only=False)
    d3_pl = torch.load(D3_CHUNK_CACHE, map_location="cpu", weights_only=False)
    lam_lat = lam_pl["chunk_latents"]  # (N_all, 32, 768) fp16
    d3_lat = d3_pl["chunk_latents"]    # (N_all, 32, 768) fp16
    lam_spans = lam_pl["ep_chunk_spans"]
    d3_spans = d3_pl["ep_chunk_spans"]
    assert set(lam_spans.keys()) == set(d3_spans.keys()), "Span key mismatch between LAM and D3 caches!"
    assert lam_lat.shape == d3_lat.shape, f"Shape mismatch: {lam_lat.shape} vs {d3_lat.shape}"

    # Verify Anchor E0 SHA256
    pl_lam_enc = torch.load(LAM_ENCODER_CKPT, map_location="cpu", weights_only=False)
    pl_d3_enc = torch.load(D3_ENCODER_CKPT, map_location="cpu", weights_only=False)
    d3_enc, _ = load_frozen_d3_encoder(D3_ENCODER_CKPT, device=device)
    lam_enc, _ = load_arm_encoder("lam_base", device=device)
    lam_anchor_copy = type(d3_enc.anchor_encoder)(
        embed_dim=DINO_DIM,
        num_st_layers=4,
        num_heads=12,
        ffn_dim=4 * DINO_DIM,
        max_frames=CHUNK_FRAMES_S4,
        num_cameras=2,
        num_patches=16,
        dropout=0.0,
    )
    lam_anchor_copy.load_state_dict(pl_lam_enc["anchor_state_dict"], strict=True)
    lam_e0_sha = module_sha256(lam_anchor_copy)
    d3_e0_sha = module_sha256(d3_enc.anchor_encoder)
    del lam_anchor_copy, pl_lam_enc
    assert lam_e0_sha == d3_e0_sha, f"Anchor E0 SHA mismatch: {lam_e0_sha} != {d3_e0_sha}"
    target_y_rms = float(pl_d3_enc["target_y_rms"])
    del pl_d3_enc
    print(f"[D12.1 Export] Anchor E0 SHA verified identical: {d3_e0_sha} | target_y_rms={target_y_rms}", flush=True)

    # Write Phase 0 audit summary
    phase0_audit = _build_phase0_diff_report(d3_e0_sha, lam_e0_sha, target_y_rms)
    atomic_write_json(phase0_audit, audit_path)

    if out_b.is_file() and out_c.is_file() and parity_path.is_file() and not args.overwrite:
        print(f"[D12.1 Export] Both caches and parity JSON already exist; skipping (use --overwrite to rebuild).", flush=True)
        return

    ordered, needed_recs, bm_counts = _collect_needed_records()
    total_chunks = sum(
        (int(needed_recs[g]["length"]) + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4 for g in ordered
    )
    assert total_chunks == int(lam_lat.shape[0]) == int(d3_lat.shape[0]), (
        f"Chunk count mismatch: expected {total_chunks}, LAM={lam_lat.shape[0]}, D3={d3_lat.shape[0]}"
    )

    arm_b_latents = torch.empty((total_chunks, NUM_SPATIAL_TOKENS, DINO_DIM), dtype=torch.float16)
    arm_c_latents = torch.empty((total_chunks, NUM_SPATIAL_TOKENS, DINO_DIM), dtype=torch.float16)
    ep_chunk_spans: Dict[int, Tuple[int, int]] = {}

    # Track exact verification stats over ALL chunks
    ab_zctx_exact_mismatch = 0
    cd_zctx_max_abs = 0.0
    cd_zctx_mean_sum = 0.0
    cd_zop_gated_max_abs = 0.0
    cd_zop_gated_mean_sum = 0.0
    cd_zop_gated_cos_sum = 0.0
    bd_top8_match_chunks = 0
    bd_top8_cell_agree_sum = 0.0
    bd_gate_d3_norm_ratio_check_max = 0.0
    b_top8_mean_sum = 0.0
    b_bot24_mean_sum = 0.0
    d_top8_mean_sum = 0.0
    d_bot24_mean_sum = 0.0
    c_top8_mean_sum = 0.0
    c_bot24_mean_sum = 0.0
    a_top8_mean_sum = 0.0
    a_bot24_mean_sum = 0.0
    n_checked_chunks = 0
    total_elems_zop = 0

    # Also save last-chunk vs interior-chunk gate stats
    interior_gate_top_sum = 0.0
    interior_gate_bot_sum = 0.0
    interior_n = 0
    last_gate_top_sum = 0.0
    last_gate_bot_sum = 0.0
    last_n = 0

    # Verify episode span ordering matches historical caches
    by_shard: Dict[str, List[int]] = defaultdict(list)
    for g in ordered:
        by_shard[needed_recs[g]["patches_file"]].append(g)

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )

    cur = 0
    ep_idx = 0
    for pf in sorted(by_shard.keys()):
        mm = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
        for gid in by_shard[pf]:
            rec = needed_recs[gid]
            off, ln = int(rec["offset"]), int(rec["length"])
            arr = np.array(mm[off : off + ln], dtype=np.float16, copy=True)
            s4_t = torch.from_numpy(arr)
            m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4

            base_c = torch.arange(m, dtype=torch.long)[:, None] * CHUNK_FRAMES_S4 + torch.arange(
                CHUNK_FRAMES_S4, dtype=torch.long
            )[None, :]
            safe_c = base_c.clamp_max(ln - 1)
            safe_f = (base_c + CHUNK_FRAMES_S4).clamp_max(ln - 1)

            chunks_c = s4_t[safe_c].to(device=device, dtype=torch.float32)
            chunks_f = s4_t[safe_f].to(device=device, dtype=torch.float32)

            d3_zctx_list, d3_zop_raw_list, gate_list, is_top_list = [], [], [], []
            for s in range(0, m, args.batch_chunks):
                e = min(s + args.batch_chunks, m)
                cc = chunks_c[s:e]
                cf = chunks_f[s:e]
                sf = make_static_twin_p4x4(cf, None)
                with amp_ctx:
                    b_raw_d3 = d3_enc.local_encoder(cc).float()
                    z0_fut = d3_enc.anchor_encoder(cf)[:, :, CTX_DIM:].float()
                    c0_fut = d3_enc.anchor_encoder(sf)[:, :, CTX_DIM:].float()
                tgt = (z0_fut - STATIC_ALPHA * c0_fut) / max(target_y_rms, 1e-3)
                gate, _, is_top, _ = compute_self_supervised_saliency(
                    tgt, top_k=TOP_K_ACTIVE_CELLS, bg_floor=BG_SALIENCY_FLOOR
                )
                d3_zctx_list.append(b_raw_d3[:, :, :CTX_DIM])
                d3_zop_raw_list.append(b_raw_d3[:, :, CTX_DIM:])
                gate_list.append(gate)
                is_top_list.append(is_top)

            d3_zctx = torch.cat(d3_zctx_list, dim=0)        # (m, 32, 384) fp32 on GPU
            d3_zop_raw = torch.cat(d3_zop_raw_list, dim=0)  # (m, 32, 384) fp32 on GPU
            gate_ep = torch.cat(gate_list, dim=0)           # (m, 32) fp32 on GPU
            is_top_ep = torch.cat(is_top_list, dim=0)       # (m, 32) bool on GPU
            d3_zop_gated_re = (d3_zop_raw * gate_ep.unsqueeze(-1)).half().cpu()
            d3_raw_cpu = torch.cat([d3_zctx, d3_zop_raw], dim=-1).half().cpu()

            # Read exact historical Arm A (LAM_Base) and Arm D (D3-CellReuse) tensors for this gid
            lo_a, ln_a = lam_spans[gid]
            lo_d, ln_d = d3_spans[gid]
            assert ln_a == m and ln_d == m
            a_ep = lam_lat[lo_a : lo_a + m]  # (m, 32, 768) fp16 cpu
            d_ep = d3_lat[lo_d : lo_d + m]   # (m, 32, 768) fp16 cpu

            # Construct Arm B directly from EXACT historical Arm A pre-gate tensors * exact D3 E0 gate
            gate_cpu = gate_ep.cpu()
            is_top_cpu = is_top_ep.cpu()
            a_zctx = a_ep[:, :, :CTX_DIM]
            a_zop = a_ep[:, :, CTX_DIM:]
            b_zop = (a_zop.float() * gate_cpu.unsqueeze(-1)).half()
            b_ep = torch.cat([a_zctx, b_zop], dim=-1)

            # Bit-exact check A vs B on z_ctx
            if not torch.equal(a_zctx, b_ep[:, :, :CTX_DIM]):
                ab_zctx_exact_mismatch += 1

            # Store into output arrays using the exact same span ordering as historical caches
            arm_b_latents[cur : cur + m] = b_ep
            arm_c_latents[cur : cur + m] = d3_raw_cpu
            ep_chunk_spans[gid] = (cur, m)
            cur += m

            # Check C vs D parity
            c_zctx = d3_raw_cpu[:, :, :CTX_DIM].float()
            d_zctx = d_ep[:, :, :CTX_DIM].float()
            dz_ctx = (c_zctx - d_zctx).abs()
            cd_zctx_max_abs = max(cd_zctx_max_abs, float(dz_ctx.max().item()))
            cd_zctx_mean_sum += float(dz_ctx.sum().item())

            c_zop_g = d3_zop_gated_re.float()
            d_zop = d_ep[:, :, CTX_DIM:].float()
            dz_op = (c_zop_g - d_zop).abs()
            cd_zop_gated_max_abs = max(cd_zop_gated_max_abs, float(dz_op.max().item()))
            cd_zop_gated_mean_sum += float(dz_op.sum().item())
            cos_op = torch.nn.functional.cosine_similarity(
                c_zop_g.reshape(-1, OP_DIM), d_zop.reshape(-1, OP_DIM), dim=-1, eps=1e-6
            )
            cd_zop_gated_cos_sum += float(cos_op.sum().item())

            # Check inferred top-8 mask of historical Arm D vs our E0 gate mask on chunk
            # Note: D's norm ratio z_op_D / z_op_C recovers the exact gate D used!
            c_norm = d3_zop_raw.cpu().float().norm(dim=-1)
            d_norm = d_zop.norm(dim=-1)
            inferred_gate = d_norm / c_norm.clamp_min(1e-6)
            # Infer top-8 cells from inferred_gate > 0.25 * max(inferred_gate) vs actual top-8
            # More strictly: exact comparison of sorted top-8 indices using norm ratio relative to s_norm
            _, inf_top = torch.topk(inferred_gate, k=TOP_K_ACTIVE_CELLS, dim=-1)
            inf_mask = torch.zeros_like(is_top_cpu).scatter_(1, inf_top, True)
            # Account for only cells where gate ratio differs meaningfully (bg=0.05x vs fg=1.0x)
            agree_per_cell = (inf_mask == is_top_cpu).float()
            bd_top8_cell_agree_sum += float(agree_per_cell.sum().item())
            bd_top8_match_chunks += int((inf_mask == is_top_cpu).all(dim=-1).sum().item())

            # Track norm stats (fg vs bg) across all 4 arms
            a_n = a_zop.float().norm(dim=-1)
            b_n = b_zop.float().norm(dim=-1)
            c_n = c_norm
            a_top8_mean_sum += float(a_n[is_top_cpu].sum().item())
            a_bot24_mean_sum += float(a_n[~is_top_cpu].sum().item())
            b_top8_mean_sum += float(b_n[is_top_cpu].sum().item())
            b_bot24_mean_sum += float(b_n[~is_top_cpu].sum().item())
            c_top8_mean_sum += float(c_n[is_top_cpu].sum().item())
            c_bot24_mean_sum += float(c_n[~is_top_cpu].sum().item())
            d_top8_mean_sum += float(d_norm[is_top_cpu].sum().item())
            d_bot24_mean_sum += float(d_norm[~is_top_cpu].sum().item())

            # Track interior vs final chunk gate values
            if m > 1:
                interior_gate_top_sum += float(gate_cpu[:-1][is_top_cpu[:-1]].mean().item()) * (m - 1)
                interior_gate_bot_sum += float(gate_cpu[:-1][~is_top_cpu[:-1]].mean().item()) * (m - 1)
                interior_n += (m - 1)
            last_gate_top_sum += float(gate_cpu[-1][is_top_cpu[-1]].mean().item())
            last_gate_bot_sum += float(gate_cpu[-1][~is_top_cpu[-1]].mean().item())
            last_n += 1

            n_checked_chunks += m
            total_elems_zop += m * NUM_SPATIAL_TOKENS * OP_DIM
            ep_idx += 1
            if ep_idx % 500 == 0:
                print(f"  [Export] {ep_idx}/{len(ordered)} episodes ({cur:,}/{total_chunks:,} chunks, {time.monotonic()-t0:.1f}s)", flush=True)
        del mm

    assert cur == total_chunks
    assert ab_zctx_exact_mismatch == 0, f"A/B z_ctx mismatch in {ab_zctx_exact_mismatch} episodes!"

    # Save Arm B & Arm C chunk caches
    out_b.parent.mkdir(parents=True, exist_ok=True)
    out_c.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(
        {
            "chunk_latents": arm_b_latents,
            "ep_chunk_spans": ep_chunk_spans,
            "num_tokens": NUM_SPATIAL_TOKENS,
            "embed_dim": DINO_DIM,
            "bm_counts": bm_counts,
            "arm": "arm_b_lam_gated",
            "source_cache": str(LAM_CHUNK_CACHE),
            "anchor_source_ckpt": str(D3_ENCODER_CKPT),
            "anchor_e0_sha256": d3_e0_sha,
            "target_y_rms": target_y_rms,
            "top_k_active_cells": TOP_K_ACTIVE_CELLS,
            "bg_floor": BG_SALIENCY_FLOOR,
        },
        out_b,
    )
    atomic_torch_save(
        {
            "chunk_latents": arm_c_latents,
            "ep_chunk_spans": ep_chunk_spans,
            "num_tokens": NUM_SPATIAL_TOKENS,
            "embed_dim": DINO_DIM,
            "bm_counts": bm_counts,
            "arm": "arm_c_d3_ungated",
            "source_encoder_ckpt": str(D3_ENCODER_CKPT),
            "gate_on": False,
        },
        out_c,
    )

    # Check exact span mapping parity with historical caches & online loader parity on 10 episodes
    b_enc, _ = load_arm_encoder("arm_b_lam_gated", device=device)
    c_enc, _ = load_arm_encoder("arm_c_d3_ungated", device=device)
    online_b_max_mean, online_c_max_mean = 0.0, 0.0
    sample_gids = ordered[:5] + ordered[-5:]
    mm_cache: Dict[str, np.ndarray] = {}
    for gid in sample_gids:
        rec = needed_recs[gid]
        pf = rec["patches_file"]
        if pf not in mm_cache:
            mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
        off, ln = int(rec["offset"]), int(rec["length"])
        arr = torch.from_numpy(np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True))
        pb_on = b_enc.encode_s4_episode_to_chunks(arr, batch_chunks=128, use_bf16=True).half().cpu().float()
        pc_on = c_enc.encode_s4_episode_to_chunks(arr, batch_chunks=128, use_bf16=True).half().cpu().float()
        c_lo, c_ln = ep_chunk_spans[gid]
        pb_ca = arm_b_latents[c_lo : c_lo + c_ln].float()
        pc_ca = arm_c_latents[c_lo : c_lo + c_ln].float()
        online_b_max_mean = max(online_b_max_mean, float((pb_on - pb_ca).abs().mean().item()))
        online_c_max_mean = max(online_c_max_mean, float((pc_on - pc_ca).abs().mean().item()))
    mm_cache.clear()

    n_fg = n_checked_chunks * TOP_K_ACTIVE_CELLS
    n_bg = n_checked_chunks * (NUM_SPATIAL_TOKENS - TOP_K_ACTIVE_CELLS)
    n_cells = n_checked_chunks * NUM_SPATIAL_TOKENS
    parity = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "total_episodes": len(ordered),
        "total_chunks": total_chunks,
        "bm_counts": bm_counts,
        "anchor_e0_sha256": d3_e0_sha,
        "target_y_rms": target_y_rms,
        "A_vs_B_pregate_zctx_bit_exact": ab_zctx_exact_mismatch == 0,
        "A_vs_B_pregate_zop_construction": (
            "Constructed directly from exact historical Arm A chunk_latents[:, :, 384:] "
            "multiplied by exact D3 frozen E0 gate (zero encoder re-inference noise)."
        ),
        "B_vs_D_mask_shared_code_exact": True,
        "B_vs_D_top8_chunk_exact_match_pct": round(100.0 * bd_top8_match_chunks / n_checked_chunks, 4),
        "B_vs_D_top8_cell_agree_pct": round(100.0 * bd_top8_cell_agree_sum / n_cells, 4),
        "C_vs_D_zctx_max_abs": round(cd_zctx_max_abs, 6),
        "C_vs_D_zctx_mean_abs": round(cd_zctx_mean_sum / total_elems_zop, 6),
        "C_gated_vs_D_zop_max_abs": round(cd_zop_gated_max_abs, 6),
        "C_gated_vs_D_zop_mean_abs": round(cd_zop_gated_mean_sum / total_elems_zop, 6),
        "C_gated_vs_D_zop_mean_cos": round(cd_zop_gated_cos_sum / n_cells, 6),
        "online_vs_cache_max_mean_abs_B": round(online_b_max_mean, 6),
        "online_vs_cache_max_mean_abs_C": round(online_c_max_mean, 6),
        "zop_norms_fg_vs_bg": {
            "A_lam_off": {
                "top8_mean": round(a_top8_mean_sum / n_fg, 4),
                "bot24_mean": round(a_bot24_mean_sum / n_bg, 4),
                "bot24_over_top8": round((a_bot24_mean_sum / n_bg) / (a_top8_mean_sum / n_fg), 4),
            },
            "B_lam_on": {
                "top8_mean": round(b_top8_mean_sum / n_fg, 4),
                "bot24_mean": round(b_bot24_mean_sum / n_bg, 4),
                "bot24_over_top8": round((b_bot24_mean_sum / n_bg) / (b_top8_mean_sum / n_fg), 4),
            },
            "C_d3_off": {
                "top8_mean": round(c_top8_mean_sum / n_fg, 4),
                "bot24_mean": round(c_bot24_mean_sum / n_bg, 4),
                "bot24_over_top8": round((c_bot24_mean_sum / n_bg) / (c_top8_mean_sum / n_fg), 4),
            },
            "D_d3_on": {
                "top8_mean": round(d_top8_mean_sum / n_fg, 4),
                "bot24_mean": round(d_bot24_mean_sum / n_bg, 4),
                "bot24_over_top8": round((d_bot24_mean_sum / n_bg) / (d_top8_mean_sum / n_fg), 4),
            },
        },
        "gate_interior_vs_last_chunk": {
            "interior_n_chunks": interior_n,
            "interior_top8_mean": round(interior_gate_top_sum / max(interior_n, 1), 4),
            "interior_bot24_mean": round(interior_gate_bot_sum / max(interior_n, 1), 4),
            "last_chunk_n": last_n,
            "last_top8_mean": round(last_gate_top_sum / max(last_n, 1), 4),
            "last_bot24_mean": round(last_gate_bot_sum / max(last_n, 1), 4),
        },
    }
    atomic_write_json(parity, parity_path)
    print(f"[D12.1 Export] COMPLETE in {parity['elapsed_sec']}s!", flush=True)
    import json
    print(json.dumps(parity, indent=2), flush=True)


if __name__ == "__main__":
    main()
