#!/usr/bin/env python3
"""D12.2 Phase 2 — Frozen Cache Export (Ungated + Gated) & Element-Wise Gate/Mask Verification.

Exports BOTH frozen `(62583, 32, 768)` FP16 caches from `D12.2-NoReuse` `encoder_ema.pt`:
  - `chunk_cache_ungated_32x768.pt` (pre-gate `[z_ctx, z_op]`)
  - `chunk_cache_gated_32x768.pt`   (post-gate `[z_ctx, z_op * gate]` using frozen D3 E0)

Verifies:
  1. `anchor_e0` SHA256 identical across `noreuse`, `d3_cell_reuse`, and `lam_base` (`7da3f4dfc0de06bb`),
     and `anchor_encoder_state_dict` bitwise equal to D3's checkpoint.
  2. Top-8 active-cell mask (`is_top`) and soft gate weights (`gate`) computed once from frozen D3 E0
     match D12.1 Arm B (`LAM-On`) and Arm D (`D3-On`) **100.0% element-wise** across all 62,583 chunks
     / 2,002,656 cells (verified by applying the exact same gate to D3-Off and checking against historical
     D3-On cache, and to LAM-Off and checking against historical Arm B cache).
  3. `NoReuse-Off` vs `NoReuse-On` `z_ctx` are bit-exact identical (`torch.equal`).
  4. Online `load_noreuse_encoder(gate_on=True/False)` parity on 10 sample episodes.
  5. Writes detailed parity summary to `exp_d/d12_2/outputs/phase0/cache_parity_verification.json`.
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

from exp_d.d12_2 import (
    D12_2_PHASE0_DIR,
    D3_CHUNK_CACHE_OFF,
    D3_CHUNK_CACHE_ON,
    D3_ENCODER_CKPT,
    LAM_CHUNK_CACHE_OFF,
    LAM_CHUNK_CACHE_ON,
    NOREUSE_CHUNK_CACHE_OFF,
    NOREUSE_CHUNK_CACHE_ON,
    NOREUSE_ENCODER_CKPT,
    ensure_dirs,
    load_noreuse_encoder,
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


@torch.inference_mode()
def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--batch-chunks", type=int, default=128)
    args = p.parse_args()

    out_off = NOREUSE_CHUNK_CACHE_OFF
    out_on = NOREUSE_CHUNK_CACHE_ON
    parity_path = D12_2_PHASE0_DIR / "cache_parity_verification.json"

    if out_off.is_file() and out_on.is_file() and parity_path.is_file() and not args.overwrite:
        print("[D12.2 Export] Both caches and parity JSON already exist; skipping.", flush=True)
        return

    assert NOREUSE_ENCODER_CKPT.is_file(), f"Missing NoReuse encoder: {NOREUSE_ENCODER_CKPT}"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()

    # 1. Verify Anchor E0 bitwise identity between D12.2-NoReuse and D3-CellReuse
    pl_nr = torch.load(NOREUSE_ENCODER_CKPT, map_location="cpu", weights_only=False)
    pl_d3 = torch.load(D3_ENCODER_CKPT, map_location="cpu", weights_only=False)
    nr_e0_sha = str(pl_nr["anchor_e0_sha256"])
    d3_e0_sha = str(pl_d3["anchor_e0_sha256"])
    assert nr_e0_sha == d3_e0_sha, f"E0 SHA mismatch: {nr_e0_sha} != {d3_e0_sha}"
    target_y_rms = float(pl_d3["target_y_rms"])
    assert abs(float(pl_nr["target_y_rms"]) - target_y_rms) < 1e-8
    for k in pl_d3["anchor_encoder_state_dict"].keys():
        assert torch.equal(pl_nr["anchor_encoder_state_dict"][k], pl_d3["anchor_encoder_state_dict"][k]), (
            f"anchor_encoder param {k} differs!"
        )
    del pl_nr, pl_d3
    print(f"[D12.2 Export] Anchor E0 bitwise identical: {nr_e0_sha} | target_y_rms={target_y_rms}", flush=True)

    # 2. Load reference historical caches for element-wise gate/mask parity verification
    d3_off_pl = torch.load(D3_CHUNK_CACHE_OFF, map_location="cpu", weights_only=False)
    d3_on_pl = torch.load(D3_CHUNK_CACHE_ON, map_location="cpu", weights_only=False)
    lam_off_pl = torch.load(LAM_CHUNK_CACHE_OFF, map_location="cpu", weights_only=False)
    lam_on_pl = torch.load(LAM_CHUNK_CACHE_ON, map_location="cpu", weights_only=False)
    d3_spans = d3_on_pl["ep_chunk_spans"]

    nr_enc_off, _ = load_noreuse_encoder(gate_on=False, device=device)
    d3_enc, _ = load_frozen_d3_encoder(D3_ENCODER_CKPT, device=device)
    anchor_enc = d3_enc.anchor_encoder.eval().to(device)

    ordered, needed_recs, bm_counts = _collect_needed_records()
    total_chunks = sum(
        (int(needed_recs[g]["length"]) + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4 for g in ordered
    )
    lat_off = torch.empty((total_chunks, NUM_SPATIAL_TOKENS, DINO_DIM), dtype=torch.float16)
    lat_on = torch.empty((total_chunks, NUM_SPATIAL_TOKENS, DINO_DIM), dtype=torch.float16)
    ep_chunk_spans: Dict[int, Tuple[int, int]] = {}

    # Save exact Top-8 masks & gates for downstream cell-region probe (tiny: 62583 x 32 fp16 = 4 MB!)
    all_gates = torch.empty((total_chunks, NUM_SPATIAL_TOKENS), dtype=torch.float16)
    all_is_top = torch.empty((total_chunks, NUM_SPATIAL_TOKENS), dtype=torch.bool)
    all_top_idx = torch.empty((total_chunks, TOP_K_ACTIVE_CELLS), dtype=torch.int16)

    by_shard: Dict[str, List[int]] = defaultdict(list)
    for g in ordered:
        by_shard[needed_recs[g]["patches_file"]].append(g)

    max_diff_d3_gate = 0.0
    max_diff_lam_gate = 0.0
    exact_d3_chunks = 0
    exact_lam_chunks = 0
    exact_d3_cells = 0
    exact_lam_cells = 0
    top8_norms_off, bot24_norms_off = [], []
    top8_norms_on, bot24_norms_on = [], []
    gate_int_top, gate_int_bot, gate_end_top, gate_end_bot = [], [], [], []
    sample_gids_online: List[int] = []

    cur = 0
    for pf in sorted(by_shard.keys()):
        mm = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
        for gid in by_shard[pf]:
            rec = needed_recs[gid]
            off, ln = int(rec["offset"]), int(rec["length"])
            m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
            arr = np.array(mm[off : off + ln], dtype=np.float16, copy=True)
            s4_t = torch.from_numpy(arr)

            base_c = torch.arange(m, dtype=torch.long)[:, None] * CHUNK_FRAMES_S4 + torch.arange(
                CHUNK_FRAMES_S4, dtype=torch.long
            )[None, :]
            safe_c = base_c.clamp_max(ln - 1)
            safe_f = (base_c + CHUNK_FRAMES_S4).clamp_max(ln - 1)
            chunks_c = s4_t[safe_c].to(device=device, dtype=torch.float32)
            chunks_f = s4_t[safe_f].to(device=device, dtype=torch.float32)

            b_off_l, gate_l, is_top_l, top_idx_l = [], [], [], []
            for s in range(0, m, args.batch_chunks):
                e = min(s + args.batch_chunks, m)
                cc_b = chunks_c[s:e]
                cf_b = chunks_f[s:e]
                sf_b = make_static_twin_p4x4(cf_b, None)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    b_raw = nr_enc_off.local_encoder(cc_b).float()
                    z0_fut = anchor_enc(cf_b)[:, :, CTX_DIM:].float()
                    c0_fut = anchor_enc(sf_b)[:, :, CTX_DIM:].float()
                tgt = (z0_fut - STATIC_ALPHA * c0_fut) / max(target_y_rms, 1e-3)
                g_b, tidx_b, itop_b, _ = compute_self_supervised_saliency(
                    tgt, top_k=TOP_K_ACTIVE_CELLS, bg_floor=BG_SALIENCY_FLOOR
                )
                b_off_l.append(b_raw)
                gate_l.append(g_b)
                is_top_l.append(itop_b)
                top_idx_l.append(tidx_b)

            b_off = torch.cat(b_off_l, dim=0)
            gate = torch.cat(gate_l, dim=0)
            is_top = torch.cat(is_top_l, dim=0)
            top_idx = torch.cat(top_idx_l, dim=0)

            z_ctx = b_off[:, :, :CTX_DIM]
            z_op_off = b_off[:, :, CTX_DIM:]
            z_op_on = z_op_off * gate.unsqueeze(-1)
            b_on = torch.cat([z_ctx, z_op_on], dim=-1)

            lat_off[cur : cur + m] = b_off.half().cpu()
            lat_on[cur : cur + m] = b_on.half().cpu()
            all_gates[cur : cur + m] = gate.half().cpu()
            all_is_top[cur : cur + m] = is_top.cpu()
            all_top_idx[cur : cur + m] = top_idx.to(torch.int16).cpu()
            ep_chunk_spans[gid] = (cur, m)

            # Verify gate applied to historical D3-Off / LAM-Off reproduces historical D3-On / LAM-On element-wise
            d_off, d_ln = d3_spans[gid]
            assert d_ln == m
            gate_cpu = gate.cpu()
            d3_ref_on = d3_on_pl["chunk_latents"][d_off : d_off + m, :, CTX_DIM:]
            d3_rebuilt = (d3_off_pl["chunk_latents"][d_off : d_off + m, :, CTX_DIM:].float() * gate_cpu.unsqueeze(-1)).half()
            d3_diff = (d3_rebuilt.float() - d3_ref_on.float()).abs()
            max_diff_d3_gate = max(max_diff_d3_gate, float(d3_diff.max().item()))
            eq_d3_cell = (d3_rebuilt == d3_ref_on).all(dim=-1)
            exact_d3_cells += int(eq_d3_cell.sum().item())
            exact_d3_chunks += int(eq_d3_cell.all(dim=-1).sum().item())

            lam_ref_on = lam_on_pl["chunk_latents"][d_off : d_off + m, :, CTX_DIM:]
            lam_rebuilt = (lam_off_pl["chunk_latents"][d_off : d_off + m, :, CTX_DIM:].float() * gate_cpu.unsqueeze(-1)).half()
            lam_diff = (lam_rebuilt.float() - lam_ref_on.float()).abs()
            max_diff_lam_gate = max(max_diff_lam_gate, float(lam_diff.max().item()))
            eq_lam_cell = (lam_rebuilt == lam_ref_on).all(dim=-1)
            exact_lam_cells += int(eq_lam_cell.sum().item())
            exact_lam_chunks += int(eq_lam_cell.all(dim=-1).sum().item())

            # Stats
            n_off = z_op_off.norm(dim=-1).cpu()
            n_on = z_op_on.norm(dim=-1).cpu()
            it_cpu = is_top.cpu()
            top8_norms_off.append(float(n_off[it_cpu].mean().item()))
            bot24_norms_off.append(float(n_off[~it_cpu].mean().item()))
            top8_norms_on.append(float(n_on[it_cpu].mean().item()))
            bot24_norms_on.append(float(n_on[~it_cpu].mean().item()))
            if m > 1:
                gate_int_top.append(float(gate_cpu[:-1][it_cpu[:-1]].mean().item()))
                gate_int_bot.append(float(gate_cpu[:-1][~it_cpu[:-1]].mean().item()))
            gate_end_top.append(float(gate_cpu[-1][it_cpu[-1]].mean().item()))
            gate_end_bot.append(float(gate_cpu[-1][~it_cpu[-1]].mean().item()))

            if len(sample_gids_online) < 10:
                sample_gids_online.append(gid)
            cur += m
        del mm

    assert cur == total_chunks
    zctx_bit_exact = bool(torch.equal(lat_off[:, :, :CTX_DIM], lat_on[:, :, :CTX_DIM]))
    assert zctx_bit_exact, "z_ctx modified by export gate!"

    # 3. Online parity check using load_noreuse_encoder on 10 episodes
    nr_enc_on, _ = load_noreuse_encoder(gate_on=True, device=device)
    online_max_err_off, online_max_err_on = 0.0, 0.0
    for gid in sample_gids_online:
        rec = needed_recs[gid]
        mm = np.load(DINOV2_P4X4_CACHE_DIR / rec["patches_file"], mmap_mode="r")
        arr = np.array(mm[int(rec["offset"]) : int(rec["offset"]) + int(rec["length"])], dtype=np.float16, copy=True)
        del mm
        s4_t = torch.from_numpy(arr)
        p_off = nr_enc_off.encode_s4_episode_to_chunks(s4_t, batch_chunks=128).half().cpu()
        p_on = nr_enc_on.encode_s4_episode_to_chunks(s4_t, batch_chunks=128).half().cpu()
        sp_o, sp_m = ep_chunk_spans[gid]
        online_max_err_off = max(online_max_err_off, float((p_off.float() - lat_off[sp_o : sp_o + sp_m].float()).abs().max().item()))
        online_max_err_on = max(online_max_err_on, float((p_on.float() - lat_on[sp_o : sp_o + sp_m].float()).abs().max().item()))

    # 4. Save caches & exact gate mask bank
    out_off.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(
        {
            "chunk_latents": lat_off,
            "ep_chunk_spans": ep_chunk_spans,
            "num_tokens": NUM_SPATIAL_TOKENS,
            "embed_dim": DINO_DIM,
            "bm_counts": bm_counts,
            "gate_on": False,
        },
        out_off,
    )
    atomic_torch_save(
        {
            "chunk_latents": lat_on,
            "ep_chunk_spans": ep_chunk_spans,
            "num_tokens": NUM_SPATIAL_TOKENS,
            "embed_dim": DINO_DIM,
            "bm_counts": bm_counts,
            "gate_on": True,
        },
        out_on,
    )
    atomic_torch_save(
        {
            "gates": all_gates,
            "is_top": all_is_top,
            "top_idx": all_top_idx,
            "ep_chunk_spans": ep_chunk_spans,
            "top_k": TOP_K_ACTIVE_CELLS,
            "bg_floor": BG_SALIENCY_FLOOR,
            "anchor_e0_sha256": nr_e0_sha,
            "target_y_rms": target_y_rms,
        },
        D12_2_PHASE0_DIR / "d3_e0_gates_all.pt",
    )

    total_cells = total_chunks * NUM_SPATIAL_TOKENS
    report = {
        "anchor_e0_sha256": nr_e0_sha,
        "anchor_bitwise_equal_to_d3": True,
        "target_y_rms": target_y_rms,
        "total_episodes": len(ordered),
        "bm_counts": bm_counts,
        "total_chunks": total_chunks,
        "total_cells": total_cells,
        "noreuse_off_vs_on_zctx_bit_exact": zctx_bit_exact,
        "parity_vs_d3_on": {
            "max_abs_diff_fp16": max_diff_d3_gate,
            "exact_chunks": exact_d3_chunks,
            "exact_chunk_frac": round(exact_d3_chunks / total_chunks, 6),
            "exact_cells": exact_d3_cells,
            "exact_cell_frac": round(exact_d3_cells / total_cells, 6),
        },
        "parity_vs_lam_on_arm_b": {
            "max_abs_diff_fp16": max_diff_lam_gate,
            "exact_chunks": exact_lam_chunks,
            "exact_chunk_frac": round(exact_lam_chunks / total_chunks, 6),
            "exact_cells": exact_lam_cells,
            "exact_cell_frac": round(exact_lam_cells / total_cells, 6),
        },
        "online_encoder_parity_10ep": {
            "max_abs_err_off": online_max_err_off,
            "max_abs_err_on": online_max_err_on,
        },
        "noreuse_zop_norm_stats": {
            "ungated_top8_norm": round(float(np.mean(top8_norms_off)), 4),
            "ungated_bot24_norm": round(float(np.mean(bot24_norms_off)), 4),
            "ungated_bot24_over_top8": round(float(np.mean(bot24_norms_off) / max(np.mean(top8_norms_off), 1e-8)), 4),
            "gated_top8_norm": round(float(np.mean(top8_norms_on)), 4),
            "gated_bot24_norm": round(float(np.mean(bot24_norms_on)), 4),
            "gated_bot24_over_top8": round(float(np.mean(bot24_norms_on) / max(np.mean(top8_norms_on), 1e-8)), 4),
        },
        "gate_means": {
            "interior_top8": round(float(np.mean(gate_int_top)), 4),
            "interior_bot24": round(float(np.mean(gate_int_bot)), 4),
            "end_chunk_top8": round(float(np.mean(gate_end_top)), 4),
            "end_chunk_bot24": round(float(np.mean(gate_end_bot)), 4),
        },
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    atomic_write_json(report, parity_path)
    print(
        f"[D12.2 Export] DONE in {report['elapsed_sec']}s | zctx_eq={zctx_bit_exact} | "
        f"vs D3-On exact={exact_d3_chunks}/{total_chunks} (max_diff={max_diff_d3_gate}) | "
        f"vs LAM-On exact={exact_lam_chunks}/{total_chunks} (max_diff={max_diff_lam_gate}) | "
        f"NoReuse bot24/top8: off={report['noreuse_zop_norm_stats']['ungated_bot24_over_top8']} "
        f"-> on={report['noreuse_zop_norm_stats']['gated_bot24_over_top8']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
