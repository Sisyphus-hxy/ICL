#!/usr/bin/env python3
"""D8 Pretrainer: Variable-Duration Cross-Demonstration Reuse (`4K -> 16K` from D2 Stage-1 Bootstrap).

Trains three controlled variable-duration arms on identical frozen purely-visual segments
(`exp_d/d8/outputs/segments/d42_mid_cap12_all.npz`, selected strictly on Val in Phase 0):
  - `d8_lam`     : Adaptive variable-duration segments, Reuse OFF (`mode="lam_only"`).
  - `d8_reuse`   : Adaptive variable-duration segments, full `D3-CellReuse` Active-Cell Reuse ON.
  - `d8_aligned` : `d8_reuse` + within-segment relative temporal progress alignment for cross-speed reuse.

Strictly preserves:
  - D2 Stage-1 Bootstrap init (`stage1_4000.pt`, permanently frozen E0 `sha=7da3f4dfc0de06bb`, `target_y_rms=0.725292`).
  - 4K + 12K = 16K training budget, `B = 256` (`176 Chain + 80 Combo`, random sampling).
  - Exact D3 Anchor gradient calibration schedule (`{4250, 5000, 8500}`).
  - Fixed-16 future target strictly after segment end (zero future leakage).
  - Zero D4/D6/D7 auxiliary losses; zero segmentation network.
  - PyTorch 2.8 cuDNN FlashAttention (`SDPBackend.CUDNN_ATTENTION`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e37.pretrain import get_e37_schedule

from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2.model import D2BehaviorModel, module_sha256
from exp_d.d2.pretrain import _compute_token_geom
from exp_d.d3.model import compute_self_supervised_saliency

from exp_d.d8 import (
    ANCHOR_GRAD_RATIO_TARGET,
    BG_SALIENCY_FLOOR,
    CHUNK_FRAMES_S4,
    D2_STAGE1_CKPT,
    D8_SEG_CACHE_DIR,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    FULL_PRETRAIN_STEPS,
    LAMBDA_ANCHOR_INIT,
    LAMBDA_REG,
    NUM_PROGRESS_ANCHORS,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    PRETRAIN_BATCH_SIZE,
    PRETRAIN_EMA_DECAY,
    PRETRAIN_GRAD_CLIP,
    PRETRAIN_LR,
    PRETRAIN_WARMUP_PROPORTION,
    PRETRAIN_WEIGHT_DECAY,
    STAGE1_END,
    STAGE2_END,
    STATE_DIM,
    STATIC_ALPHA,
    TOP_K_ACTIVE_CELLS,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d8.data import D8VariableSegmentDataPool
from exp_d.d8.model import (
    D8AlignedCellReuseModule,
    D8BehaviorModel,
    D8FrozenBehaviorEncoder,
    load_frozen_d8_encoder,
)
from exp_d.d8.segmenters import FrozenSegmentLookup


DEFAULT_SEG_CACHE = D8_SEG_CACHE_DIR / "d42_mid_cap12_all.npz"


def _save_d8_encoder_ema(
    raw_model: D8BehaviorModel,
    config: Dict[str, Any],
    step: int,
    val_metrics: Dict[str, Any],
    out_path: Path,
) -> None:
    payload: Dict[str, Any] = {
        "encoder_state_dict": raw_model.local_encoder.state_dict(),
        "config": config,
        "step": int(step),
        "val_metrics": val_metrics,
        "target_y_rms": float(raw_model.target_y_rms.item()),
        "anchor_e0_sha256": module_sha256(raw_model.anchor_encoder),
    }
    if raw_model.active_cell_reuse:
        payload["anchor_encoder_state_dict"] = raw_model.anchor_encoder.state_dict()
    atomic_torch_save(payload, out_path)


def _save_full_ckpt(
    raw_model: D8BehaviorModel,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    config: Dict[str, Any],
    step: int,
    val_metrics: Dict[str, Any],
    extra_state: Dict[str, Any],
    out_path: Path,
) -> None:
    atomic_torch_save(
        {
            "model": raw_model.state_dict(),
            "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "config": config,
            "step": int(step),
            "val_metrics": val_metrics,
            "extra_state": extra_state,
        },
        out_path,
    )


def _load_d2_stage1_into_d8(
    raw_model: D8BehaviorModel,
    trainable_params: List[nn.Parameter],
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    stage1_ckpt: Path,
    device: torch.device,
) -> Tuple[int, float, str]:
    """Warm-start D8BehaviorModel from exact D2 Stage-1 Bootstrap (`stage1_4000.pt`, frozen Anchor E0)."""
    assert stage1_ckpt.is_file(), f"Missing D2 Stage-1 ckpt: {stage1_ckpt}"
    pl = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    src_sd = pl["model"]

    # 1. Warm-start variable-duration `local_encoder` and `local_encoder_ema` cleanly from D2 encoder
    d2_enc_sd = {k[len("local_encoder."):]: v for k, v in src_sd.items() if k.startswith("local_encoder.")}
    d2_enc_ema_sd = {k[len("local_encoder_ema."):]: v for k, v in src_sd.items() if k.startswith("local_encoder_ema.")}
    raw_model.local_encoder.load_from_d2_encoder_sd(d2_enc_sd)
    raw_model.local_encoder_ema.load_from_d2_encoder_sd(d2_enc_ema_sd)

    # 2. Load all exact shape-matched non-encoder/non-reuse params & buffers (state_encoder, lam_*, anchor_encoder, target_y_rms, etc.)
    own_sd = raw_model.state_dict()
    loaded_exact = 0
    for k, v in src_sd.items():
        if k.startswith(("local_encoder.", "local_encoder_ema.", "reuse_module.")):
            continue
        if k in own_sd and own_sd[k].shape == v.shape:
            own_sd[k].copy_(v)
            loaded_exact += 1
    raw_model.load_state_dict(own_sd, strict=True)

    # Verify permanently frozen Anchor E0 integrity
    for p in raw_model.anchor_encoder.parameters():
        p.requires_grad_(False)
    raw_model.anchor_encoder.eval()
    assert bool(raw_model.anchor_frozen_ready.item()), "Stage-1 ckpt missing frozen Anchor E0!"
    anchor_sha = module_sha256(raw_model.anchor_encoder)

    # 3. Restore EMA shadow & optimizer states for exact shape-matched shared params
    tmp_d2 = D2BehaviorModel()
    d2_names = [n for n, p in tmp_d2.named_parameters() if p.requires_grad]
    del tmp_d2
    src_ema_shadow = pl["ema"]["shadow_params"]
    assert len(d2_names) == len(src_ema_shadow)
    d2_ema_by_name = {n: s for n, s in zip(d2_names, src_ema_shadow)}
    src_opt_state = pl["optimizer"]["state"]
    src_param_groups = pl["optimizer"]["param_groups"][0]["params"]
    d2_opt_by_name = {
        d2_names[idx]: src_opt_state[pid]
        for idx, pid in enumerate(src_param_groups)
        if pid in src_opt_state
    }

    d8_names = [n for n, p in raw_model.named_parameters() if p.requires_grad]
    assert len(d8_names) == len(trainable_params)
    restored_ema = 0
    for idx, (name, p) in enumerate(zip(d8_names, trainable_params)):
        if name.startswith("reuse_module."):
            continue
        if name in d2_ema_by_name and d2_ema_by_name[name].shape == p.shape:
            ema.shadow_params[idx].copy_(d2_ema_by_name[name].to(device=device, dtype=p.dtype))
            restored_ema += 1
            if name in d2_opt_by_name:
                st = d2_opt_by_name[name]
                if all((not torch.is_tensor(v)) or v.ndim == 0 or v.shape == p.shape for v in st.values()):
                    optimizer.state[p] = {
                        k: (v.to(device=device) if torch.is_tensor(v) else v) for k, v in st.items()
                    }
        elif name == "local_encoder.temporal_pos_emb" and name in d2_ema_by_name:
            # Copy initialized expanded temporal_pos_emb (with EMA first 4 frames) into EMA shadow
            ema_v = d2_ema_by_name[name].to(device=device, dtype=p.dtype)
            ema.shadow_params[idx].copy_(p.data)
            ema.shadow_params[idx][:, : ema_v.shape[1]].copy_(ema_v)

    ema.decay = float(pl["ema"].get("decay", ema.decay))
    ema.optimization_step = int(pl["ema"].get("optimization_step", int(pl["step"])))
    lr_scheduler.load_state_dict(pl["lr_scheduler"])

    start_step = int(pl["step"])
    lambda_anchor_calib = float(pl.get("extra_state", {}).get("lambda_anchor_calib", LAMBDA_ANCHOR_INIT))
    print(
        f"[D8Init] Loaded D2 Stage-1 ({stage1_ckpt.name}) @step={start_step} | "
        f"exact_keys={loaded_exact} restored_ema={restored_ema}/{len(d8_names)} | E0={anchor_sha}",
        flush=True,
    )
    return start_step, lambda_anchor_calib, anchor_sha


@torch.inference_mode()
def evaluate_d8_validation(
    raw_model: D8BehaviorModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    raw_model.eval()
    per_bm: Dict[str, Any] = {}
    all_zop: List[torch.Tensor] = []
    all_zctx: List[torch.Tensor] = []

    for bm, pack in val_packs.items():
        cc = pack["clip_curr"].to(device).float()
        pc = pack["pad_curr"].to(device)
        cf = pack["clip_fut"].to(device).float()
        sl = pack["seg_lens"].to(device)
        ep = pack["ep_ids"].to(device)
        tid = pack["task_ids"].to(device)
        N = cc.shape[0]

        zctx_l, zop_l, uprog_l, ctx_l, tgt_l = [], [], [], [], []
        for s in range(0, N, 128):
            e = min(s + 128, N)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_t, u_p = raw_model.local_encoder(cc[s:e], clip_pad_mask=pc[s:e], return_progress=True)
            zctx_l.append(raw_model.extract_z_ctx(b_t).float())
            zop_l.append(raw_model.extract_z_op(b_t).float())
            if u_p is not None:
                uprog_l.append(u_p.float())
            anc_b = raw_model.encode_d8_anchor_signals(cc[s:e], pc[s:e], cf[s:e], None)
            ctx_l.append(anc_b["ctx_reuse"])
            tgt_l.append(anc_b["tgt_reuse"])

        Z_ctx = torch.cat(zctx_l, dim=0)
        Z_op = torch.cat(zop_l, dim=0)
        CTX = torch.cat(ctx_l, dim=0)
        TGT = torch.cat(tgt_l, dim=0)

        bm_stat: Dict[str, Any] = {
            "z_op": _compute_token_geom(Z_op),
            "z_ctx": _compute_token_geom(Z_ctx),
            "mean_seg_len_s4": round(float(sl.float().mean().item()), 2),
        }

        if raw_model.active_cell_reuse:
            gate, top_idx, _, _ = compute_self_supervised_saliency(
                TGT, top_k=raw_model.top_k_active_cells, bg_floor=BG_SALIENCY_FLOOR
            )
            K_act = top_idx.shape[1]
            zr = (Z_op * gate.unsqueeze(-1)).gather(
                1, top_idx[..., None].expand(N, K_act, OP_DIM)
            ).reshape(N * K_act, OP_DIM)
            ctx_c = CTX.gather(1, top_idx[..., None].expand(N, K_act, OP_DIM)).reshape(N * K_act, OP_DIM)
            tgt_c = TGT.gather(1, top_idx[..., None].expand(N, K_act, OP_DIM)).reshape(N * K_act, OP_DIM)
            cell_id = top_idx.reshape(N * K_act)
            ep_c = ep[:, None].expand(N, K_act).reshape(N * K_act)
            tid_c = tid[:, None].expand(N, K_act).reshape(N * K_act)
            sl_c = sl[:, None].expand(N, K_act).reshape(N * K_act)

            perm_shuf = torch.randperm(N * K_act, device=device)

            if raw_model.progress_aligned and isinstance(raw_model.reuse_module, D8AlignedCellReuseModule):
                U_prog = torch.cat(uprog_l, dim=0)  # (N, P, 32, 384)
                P_a = U_prog.shape[1]
                u_g = (U_prog * gate[:, None, :, None]).permute(0, 2, 1, 3)  # (N, 32, P, 384)
                uc = u_g.gather(1, top_idx[:, :, None, None].expand(N, K_act, P_a, OP_DIM)).reshape(
                    N * K_act, P_a, OP_DIM
                )
                W, _, _, _, top1_idx = raw_model.reuse_module.compute_aligned_relation_weights(
                    zr, zr, uc, uc, cell_id, cell_id, ep_c, ep_c
                )
                z_soft_raw = W @ zr
                u_soft = torch.einsum("bn,npd->bpd", W, uc)
                z_soft, A_soft = raw_model.reuse_module.warp_and_fuse_donor(z_soft_raw, uc, u_soft)
                z_t1, _ = raw_model.reuse_module.warp_and_fuse_donor(zr[top1_idx], uc, uc[top1_idx])
                z_self, _ = raw_model.reuse_module.warp_and_fuse_donor(zr, uc, uc)
                z_shuf, _ = raw_model.reuse_module.warp_and_fuse_donor(zr[perm_shuf], uc, uc[perm_shuf])
                bm_stat["align_diag_mass"] = round(
                    float(torch.diagonal(A_soft, dim1=-2, dim2=-1).mean().item()), 4
                )
            else:
                W, _, _, _, top1_idx = raw_model.reuse_module.compute_relation_weights(
                    zr, zr, cell_id, cell_id, ep_c, ep_c
                )
                z_soft = W @ zr
                z_t1 = zr[top1_idx]
                z_self = zr
                z_shuf = zr[perm_shuf]

            pred_soft = raw_model.reuse_module.forward_pred(ctx_c, z_soft, cell_id)
            pred_t1 = raw_model.reuse_module.forward_pred(ctx_c, z_t1, cell_id)
            pred_null = raw_model.reuse_module.forward_pred(ctx_c, torch.zeros_like(zr), cell_id)
            pred_self = raw_model.reuse_module.forward_pred(ctx_c, z_self, cell_id)
            pred_shuf = raw_model.reuse_module.forward_pred(ctx_c, z_shuf, cell_id)

            var_t = (tgt_c - tgt_c.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            soft_r2 = float(1.0 - (pred_soft - tgt_c).square().mean().item() / var_t.item())
            t1_r2 = float(1.0 - (pred_t1 - tgt_c).square().mean().item() / var_t.item())
            null_r2 = float(1.0 - (pred_null - tgt_c).square().mean().item() / var_t.item())
            self_r2 = float(1.0 - (pred_self - tgt_c).square().mean().item() / var_t.item())
            shuf_r2 = float(1.0 - (pred_shuf - tgt_c).square().mean().item() / var_t.item())

            per_l_soft = raw_model.reuse_module.per_cell_pred_loss(pred_soft, tgt_c)
            per_l_t1 = raw_model.reuse_module.per_cell_pred_loss(pred_t1, tgt_c)
            per_l_null = raw_model.reuse_module.per_cell_pred_loss(pred_null, tgt_c)
            per_l_shuf = raw_model.reuse_module.per_cell_pred_loss(pred_shuf, tgt_c)

            l_soft = float(per_l_soft.mean().item())
            l_null = float(per_l_null.mean().item())
            l_shuf = float(per_l_shuf.mean().item())
            st_mat = (tid_c[:, None] == tid_c[None, :]).float()
            same_task_w = float((W * st_mat).sum(dim=-1).mean().item())
            cross_pos_t1 = float(((cell_id % 16) != (cell_id[top1_idx] % 16)).float().mean().item())
            same_cam_t1 = float(((cell_id // 16) == (cell_id[top1_idx] // 16)).float().mean().item())

            # Cross-speed donor pairing audit: |L_q - L_d| >= 3 vs <= 1 s4-frames
            dl = (sl_c - sl_c[top1_idx]).abs()
            xspeed_frac = float((dl >= 3).float().mean().item())
            xspeed_gain = float((per_l_null[dl >= 3] - per_l_t1[dl >= 3]).mean().item()) if (dl >= 3).any() else 0.0
            samespd_gain = float((per_l_null[dl <= 1] - per_l_t1[dl <= 1]).mean().item()) if (dl <= 1).any() else 0.0

            bm_stat.update(
                {
                    "reuse_soft_r2": round(soft_r2, 4),
                    "reuse_top1_r2": round(t1_r2, 4),
                    "reuse_null_r2": round(null_r2, 4),
                    "reuse_self_r2": round(self_r2, 4),
                    "reuse_shuf_r2": round(shuf_r2, 4),
                    "reuse_soft_loss": round(l_soft, 5),
                    "reuse_null_loss": round(l_null, 5),
                    "reuse_shuf_loss": round(l_shuf, 5),
                    "reuse_gain_over_null": round(l_null - l_soft, 5),
                    "reuse_gain_over_shuf": round(l_shuf - l_soft, 5),
                    "val_same_task_w_frac": round(same_task_w, 4),
                    "cross_pos_top1_frac": round(cross_pos_t1, 4),
                    "same_cam_top1_frac": round(same_cam_t1, 4),
                    "xspeed_top1_frac_ge3s4": round(xspeed_frac, 4),
                    "xspeed_top1_gain": round(xspeed_gain, 5),
                    "samespeed_top1_gain": round(samespd_gain, 5),
                }
            )
        per_bm[bm] = bm_stat
        all_zop.append(Z_op)
        all_zctx.append(Z_ctx)

    bms = list(val_packs.keys())
    out: Dict[str, Any] = {
        "per_benchmark": per_bm,
        "pooled_z_op": _compute_token_geom(torch.cat(all_zop, dim=0)),
        "pooled_z_ctx": _compute_token_geom(torch.cat(all_zctx, dim=0)),
    }
    if raw_model.active_cell_reuse:
        out.update(
            {
                "mean_reuse_soft_r2": round(float(np.mean([per_bm[b]["reuse_soft_r2"] for b in bms])), 4),
                "mean_reuse_null_r2": round(float(np.mean([per_bm[b]["reuse_null_r2"] for b in bms])), 4),
                "mean_reuse_shuf_r2": round(float(np.mean([per_bm[b]["reuse_shuf_r2"] for b in bms])), 4),
                "mean_reuse_gain_over_null": round(
                    float(np.mean([per_bm[b]["reuse_gain_over_null"] for b in bms])), 5
                ),
                "mean_xspeed_top1_gain": round(
                    float(np.mean([per_bm[b]["xspeed_top1_gain"] for b in bms])), 5
                ),
            }
        )
    return out


def _calibrate_anchor_grad_ratio(
    raw_model: D8BehaviorModel,
    batch_gpu: Dict[str, torch.Tensor],
    sched: Any,
    *,
    target_ratio: float = ANCHOR_GRAD_RATIO_TARGET,
    min_lambda: float = 0.05,
    max_lambda: float = 4.0,
) -> Tuple[float, Dict[str, float]]:
    raw_model.train()
    raw_model.state_encoder_ema.eval()
    raw_model.local_encoder_ema.eval()
    raw_model.anchor_encoder.eval()
    enc_params = [p for p in raw_model.local_encoder.parameters() if p.requires_grad]

    out = raw_model(
        clip_curr=batch_gpu["clip_curr"],
        pad_curr=batch_gpu["pad_curr"],
        clip_fut=batch_gpu["clip_fut"],
        pad_fut=None,
        clip_neg=batch_gpu["clip_neg"],
        pad_neg=None,
        ep_local=batch_gpu["ep_ids"],
        task_local_diag=batch_gpu["task_ids_diag"],
        w_lam=0.0,
        w_reuse=sched.w_reuse,
        reuse_active=True,
        reuse_self_weight=sched.reuse_self_weight,
        w_anchor=1.0,
        w_reg=0.0,
        use_ddp_gather=False,
    )
    g_reu = torch.autograd.grad(out["weighted_reu"], enc_params, retain_graph=True, allow_unused=True)
    g_anc = torch.autograd.grad(out["raw_anc"], enc_params, retain_graph=False, allow_unused=True)
    n_reu = math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in g_reu if g is not None))
    n_anc = math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in g_anc if g is not None))
    if n_anc > 1e-8 and n_reu > 1e-8:
        lam_new = float(np.clip(target_ratio * n_reu / n_anc, min_lambda, max_lambda))
    else:
        lam_new = LAMBDA_ANCHOR_INIT
    raw_model.zero_grad(set_to_none=True)
    return lam_new, {
        "grad_norm_reuse": round(n_reu, 5),
        "grad_norm_anchor_raw": round(n_anc, 5),
        "calibrated_lambda_anchor": round(lam_new, 5),
    }


@torch.inference_mode()
def export_frozen_segment_cache(
    encoder: D8FrozenBehaviorEncoder,
    seg_lookup: FrozenSegmentLookup,
    out_path: Path,
    device: torch.device,
    *,
    p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
    s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
) -> Dict[str, Any]:
    """Export frozen variable-duration `(N, 32, 768)` FP16 segment cache for all S5 + Val + Test demos."""
    t0 = time.monotonic()
    encoder.eval().to(device)

    needed_recs: Dict[int, Dict[str, Any]] = {}
    bm_gids: Dict[str, List[int]] = {}
    for bm in ("combination", "chain"):
        bm_meta = load_benchmark_metadata_and_actions(bm)
        ep_base = int(bm_meta["ep_id_base"])
        idx = P4x4ShardIndex(p4x4_cache_dir=p4x4_cache_dir, s4_cache_dir=s4_cache_dir, benchmark=bm)
        s5_val_gids = {ep_base + int(e) for e in bm_meta["s5_local_eps"]} | {
            ep_base + int(e) for e in bm_meta["val_local_eps"]
        }
        test_gids = {gid for gid, r in idx.records_by_gid.items() if r["split"] == "test"}
        all_bm_gids = sorted(s5_val_gids | test_gids)
        bm_gids[bm] = all_bm_gids
        for gid in all_bm_gids:
            needed_recs[gid] = idx.records_by_gid[gid]

    ordered = sorted(
        needed_recs.keys(),
        key=lambda g: (needed_recs[g]["patches_file"], int(needed_recs[g]["offset"])),
    )
    total_segs = sum(len(seg_lookup.get_spans(g)) for g in ordered)
    chunk_latents = torch.empty((total_segs, NUM_SPATIAL_TOKENS, DINO_DIM), dtype=torch.float16)
    seg_starts_s4 = np.empty(total_segs, dtype=np.int16)
    seg_ends_s4 = np.empty(total_segs, dtype=np.int16)
    ep_chunk_spans: Dict[int, Tuple[int, int]] = {}

    by_shard: Dict[str, List[int]] = defaultdict(list)
    for g in ordered:
        by_shard[needed_recs[g]["patches_file"]].append(g)

    cur = 0
    for pf in sorted(by_shard.keys()):
        mm = np.load(p4x4_cache_dir / pf, mmap_mode="r")
        for gid in by_shard[pf]:
            rec = needed_recs[gid]
            off, ln = int(rec["offset"]), int(rec["length"])
            spans = seg_lookup.get_spans(gid)
            assert spans[-1][1] == ln, f"Span end mismatch gid={gid}: {spans[-1][1]} != {ln}"
            arr = np.array(mm[off : off + ln], dtype=np.float16, copy=True)
            p_m = encoder.encode_s4_episode_to_segments(torch.from_numpy(arr), spans, batch_segs=64, use_bf16=True)
            m = int(p_m.shape[0])
            assert m == len(spans)
            chunk_latents[cur : cur + m] = p_m.half().cpu()
            for i, (a, b) in enumerate(spans):
                seg_starts_s4[cur + i] = a
                seg_ends_s4[cur + i] = b
            ep_chunk_spans[gid] = (cur, m)
            cur += m
        del mm
    assert cur == total_segs

    bm_token_stats: Dict[str, Any] = {}
    for bm, gl in bm_gids.items():
        cnts = np.array([ep_chunk_spans[g][1] for g in gl], dtype=np.float32)
        bm_token_stats[bm] = {
            "n_episodes": len(gl),
            "mean_segs": round(float(cnts.mean()), 2),
            "max_segs": int(cnts.max()),
            "mean_tokens": round(float(cnts.mean() * NUM_SPATIAL_TOKENS), 1),
            "max_tokens": int(cnts.max() * NUM_SPATIAL_TOKENS),
        }

    payload = {
        "chunk_latents": chunk_latents,
        "ep_chunk_spans": ep_chunk_spans,
        "seg_starts_s4": torch.from_numpy(seg_starts_s4),
        "seg_ends_s4": torch.from_numpy(seg_ends_s4),
        "seg_cache_path": str(seg_lookup.cache_path),
        "seg_spec": seg_lookup.spec,
        "variable_duration": True,
        "num_tokens": NUM_SPATIAL_TOKENS,
        "embed_dim": DINO_DIM,
        "bm_counts": {bm: len(gl) for bm, gl in bm_gids.items()},
        "bm_token_stats": bm_token_stats,
    }
    atomic_torch_save(payload, out_path)
    dt = time.monotonic() - t0
    gb = chunk_latents.nbytes / 1e9
    print(
        f"[D8Export] Saved {out_path.name} ({total_segs:,} var-segs, {gb:.2f} GB FP16, "
        f"tokens={bm_token_stats}) in {dt:.1f}s",
        flush=True,
    )
    return {
        "total_segments": total_segs,
        "size_gb": round(gb, 3),
        "bm_token_stats": bm_token_stats,
        "sec": round(dt, 1),
    }


def train_variant(args: argparse.Namespace) -> None:
    ensure_dirs()
    spec = VARIANT_SPECS[args.variant]
    reuse_active_arm = bool(spec["reuse_active"])
    active_cell_reuse = bool(spec["active_cell_reuse"])
    progress_aligned = bool(spec["progress_aligned"])
    top_k_donors = int(spec["top_k_donors"])
    top_k_active_cells = int(spec["top_k_active_cells"])

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    storage_dev = "cuda:0" if (args.gpu_resident and device.type == "cuda") else "cpu"
    pool = D8VariableSegmentDataPool(
        seg_cache_path=args.seg_cache,
        p4x4_cache_dir=args.p4x4_cache_dir,
        s4_cache_dir=args.s4_cache_dir,
        storage_device=storage_dev,
    )
    max_seg_frames = pool.max_seg_frames

    run_dir = variant_pretrain_dir(args.variant, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    raw_model = D8BehaviorModel(
        active_cell_reuse=active_cell_reuse,
        progress_aligned=progress_aligned,
        max_seg_frames=max_seg_frames,
        top_k_active_cells=top_k_active_cells,
        init_seed=args.seed,
        num_st_layers=ENC_NUM_ST_LAYERS,
        state_dim=STATE_DIM,
        top_k_donors=top_k_donors,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        static_alpha=STATIC_ALPHA,
        dropout=ENC_DROPOUT,
    ).to(device)

    trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.95, 0.999),
        weight_decay=args.weight_decay,
    )
    total_steps = int(args.total_steps)
    warmup_steps = max(1, int(PRETRAIN_WARMUP_PROPORTION * total_steps))
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    ema = EMAModel(
        trainable_params,
        decay=args.ema_decay,
        min_decay=0.0,
        update_after_step=0,
        use_ema_warmup=False,
        inv_gamma=1.0,
        power=0.75,
        foreach=True,
    ).to(device)

    resume_ckpt = run_dir / "latest_full.pt"
    prior_metrics: Dict[str, Any] = {}
    if args.resume and resume_ckpt.is_file():
        pl = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(pl["model"], strict=True)
        for p in raw_model.anchor_encoder.parameters():
            p.requires_grad_(False)
        raw_model.anchor_encoder.eval()
        assert bool(raw_model.anchor_frozen_ready.item()), "Resume ckpt missing frozen Anchor E0!"
        anchor_sha = module_sha256(raw_model.anchor_encoder)
        optimizer.load_state_dict(pl["optimizer"])
        for st in optimizer.state.values():
            for k, v in st.items():
                if torch.is_tensor(v):
                    st[k] = v.to(device=device)
        lr_scheduler.load_state_dict(pl["lr_scheduler"])
        for idx, sh in enumerate(pl["ema"]["shadow_params"]):
            ema.shadow_params[idx].copy_(sh.to(device=device, dtype=trainable_params[idx].dtype))
        ema.decay = float(pl["ema"].get("decay", ema.decay))
        ema.optimization_step = int(pl["ema"].get("optimization_step", int(pl["step"])))
        start_step = int(pl["step"])
        lambda_anchor_calib = float(pl.get("extra_state", {}).get("lambda_anchor_calib", LAMBDA_ANCHOR_INIT))
        if (run_dir / "metrics.json").is_file():
            prior_metrics = json.loads((run_dir / "metrics.json").read_text())
        print(
            f"[D8Resume] Resumed {args.variant} from {resume_ckpt.name} @step={start_step} | "
            f"lambda_anchor={lambda_anchor_calib:.4f} | E0={anchor_sha}",
            flush=True,
        )
    else:
        start_step, lambda_anchor_calib, anchor_sha = _load_d2_stage1_into_d8(
            raw_model, trainable_params, ema, optimizer, lr_scheduler, Path(args.stage1_ckpt), device
        )
    stop_step = min(int(args.stop_step), total_steps)

    seed_everything(args.seed + 2000 + start_step)
    data_rng = np.random.default_rng(args.seed + 20000 + start_step)

    enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
    tot_train_n = sum(p.numel() for p in trainable_params)

    config: Dict[str, Any] = {
        "experiment": "d8_variable_duration_cross_demo_reuse",
        "variant": str(args.variant),
        "label": spec["label"],
        "reuse_active": reuse_active_arm,
        "active_cell_reuse": active_cell_reuse,
        "progress_aligned": progress_aligned,
        "num_progress_anchors": int(NUM_PROGRESS_ANCHORS),
        "max_seg_frames": int(max_seg_frames),
        "seg_cache_path": str(args.seg_cache),
        "seg_spec": pool.seg_lookup.spec,
        "top_k_active_cells": top_k_active_cells,
        "top_k_donors": top_k_donors,
        "sampling": "random",
        "global_router_only": True,
        "hard_task_mask": False,
        "metric_loss_enabled": False,
        "d4_d6_d7_aux_losses": False,
        "seed": int(args.seed),
        "start_step": start_step,
        "stop_step": stop_step,
        "total_steps": total_steps,
        "stage1_end": int(STAGE1_END),
        "stage2_end": int(STAGE2_END),
        "batch_size_global": int(PRETRAIN_BATCH_SIZE),
        "encoder_params": int(enc_params_n),
        "total_trainable_params": int(tot_train_n),
        "anchor_e0_sha256": anchor_sha,
        "target_y_rms": round(float(raw_model.target_y_rms.item()), 6),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "ema_decay": float(args.ema_decay),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[D8:{args.variant}/s{args.seed}] enc={enc_params_n/1e6:.2f}M tot={tot_train_n/1e6:.2f}M | "
        f"reuse={reuse_active_arm} aligned={progress_aligned} max_L={max_seg_frames} | "
        f"steps {start_step}->{stop_step}/{total_steps} | E0={anchor_sha} | y_rms={config['target_y_rms']:.4f} | "
        f"{config['device_name']}",
        flush=True,
    )

    is_gpu_pool = pool.storage_device.type == "cuda"

    def _prefetch_batch() -> Dict[str, torch.Tensor]:
        b = pool.gather_batch(data_rng)
        if device.type == "cuda" and (not is_gpu_pool):
            return {k: v.pin_memory() for k, v in b.items()}
        return b

    prefetch_ex = None if is_gpu_pool else ThreadPoolExecutor(max_workers=1)
    next_fut = None if is_gpu_pool else prefetch_ex.submit(_prefetch_batch)

    eval_steps = {stop_step}
    for st in range(args.eval_every, stop_step + 1, args.eval_every):
        if st > start_step:
            eval_steps.add(st)
    # Exact D3 anchor calibration schedule: {4250, 5000, 8500} (NO extra 12K recalib!)
    calib_steps = {STAGE1_END + 250, STAGE1_END + 1000, STAGE2_END + 500} if reuse_active_arm else set()
    sched_mode = "lam_reuse" if reuse_active_arm else "lam_only"

    acc_keys = ("tot", "lam", "reu", "reu_soft", "reu_null", "reu_gain", "reu_r2", "st_w", "anc", "reg")
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0
    prior_cb = prior_metrics.get("compute_budget", {})
    total_steps_run = int(prior_cb.get("steps_run", 0))
    total_valid_frames_seen = int(
        round(float(prior_cb.get("total_valid_patch_tokens_seen", 0)) / max(NUM_SPATIAL_TOKENS, 1))
    )
    total_padded_frames_seen = int(
        round(
            float(prior_cb.get("mean_padded_s4_frames_per_seg", 0.0)) * total_steps_run * PRETRAIN_BATCH_SIZE
        )
    )
    history: List[Dict[str, Any]] = list(prior_metrics.get("history", []))
    grad_history: List[Dict[str, float]] = list(prior_metrics.get("grad_calib_history", []))
    elapsed_offset = float(prior_metrics.get("elapsed_sec", 0.0))
    t_start = time.monotonic() - elapsed_offset
    t_win = time.monotonic()

    try:
        for step in range(start_step + 1, stop_step + 1):
            sched = get_e37_schedule(
                step,
                mode=sched_mode,
                stage1_end=STAGE1_END,
                stage2_end=STAGE2_END,
                lambda_anchor=lambda_anchor_calib,
                lambda_reg=LAMBDA_REG,
                lambda_metric=0.0,
            )

            if is_gpu_pool:
                batch_gpu = {
                    k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                    for k, v in pool.gather_batch(data_rng).items()
                }
            else:
                batch_cpu = next_fut.result()
                if step < stop_step:
                    next_fut = prefetch_ex.submit(_prefetch_batch)
                batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch_cpu.items()}

            batch_gpu["clip_curr"] = batch_gpu["clip_curr"].float()
            batch_gpu["clip_fut"] = batch_gpu["clip_fut"].float()
            batch_gpu["clip_neg"] = batch_gpu["clip_neg"].float()

            total_valid_frames_seen += int(batch_gpu["seg_lens"].sum().item())
            total_padded_frames_seen += int(batch_gpu["clip_curr"].shape[0] * batch_gpu["clip_curr"].shape[1])
            total_steps_run += 1

            if step in calib_steps and sched.reuse_active:
                lam_new, ginfo = _calibrate_anchor_grad_ratio(raw_model, batch_gpu, sched)
                ginfo["step"] = step
                grad_history.append(ginfo)
                print(
                    f"[D8:{args.variant}] GradCalib @step={step}: reuse_g={ginfo['grad_norm_reuse']:.4f} "
                    f"anc_g={ginfo['grad_norm_anchor_raw']:.4f} -> lambda_anchor={lam_new:.4f}",
                    flush=True,
                )
                lambda_anchor_calib = lam_new
                sched = get_e37_schedule(
                    step,
                    mode=sched_mode,
                    stage1_end=STAGE1_END,
                    stage2_end=STAGE2_END,
                    lambda_anchor=lambda_anchor_calib,
                    lambda_reg=LAMBDA_REG,
                    lambda_metric=0.0,
                )

            raw_model.train()
            raw_model.state_encoder_ema.eval()
            raw_model.local_encoder_ema.eval()
            raw_model.anchor_encoder.eval()

            optimizer.zero_grad(set_to_none=True)
            out = raw_model(
                clip_curr=batch_gpu["clip_curr"],
                pad_curr=batch_gpu["pad_curr"],
                clip_fut=batch_gpu["clip_fut"],
                pad_fut=None,
                clip_neg=batch_gpu["clip_neg"],
                pad_neg=None,
                ep_local=batch_gpu["ep_ids"],
                task_local_diag=batch_gpu["task_ids_diag"],
                w_lam=sched.w_lam,
                w_reuse=sched.w_reuse,
                reuse_active=sched.reuse_active,
                reuse_self_weight=sched.reuse_self_weight,
                w_anchor=sched.w_anchor,
                w_reg=sched.w_reg,
                use_ddp_gather=False,
            )
            loss = out["total_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            optimizer.step()
            lr_scheduler.step()
            ema.step(trainable_params)
            raw_model.update_internal_ema(decay=0.996)

            acc["tot"] += float(loss.detach().item())
            acc["lam"] += float(out["raw_lam"].detach().item())
            acc["reu"] += float(out["raw_reu"].detach().item())
            acc["reu_soft"] += float(out["reu_stats"]["reuse_soft"].item())
            acc["reu_null"] += float(out["reu_stats"]["reuse_null"].item())
            acc["reu_gain"] += float(out["reu_stats"]["reuse_gain_over_null"].item())
            acc["reu_r2"] += float(out["reu_stats"]["reuse_soft_r2"].item())
            acc["st_w"] += float(out["reu_stats"]["same_task_w_frac"].item())
            acc["anc"] += float(out["raw_anc"].detach().item())
            acc["reg"] += float(out["raw_reg"].detach().item())
            acc_n += 1

            if (step % args.log_every == 0) and (step not in eval_steps):
                dt = max(time.monotonic() - t_win, 1e-6)
                ips = acc_n / dt
                al_s = ""
                if progress_aligned and "align_diag_mass" in out["reu_stats"]:
                    al_s = (
                        f" alDiag={out['reu_stats']['align_diag_mass'].item():.2f}"
                        f" pA={out['reu_stats']['prog_route_alpha'].item():.2f}"
                    )
                print(
                    f"[D8:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s) "
                    f"tot={acc['tot']/acc_n:.4f} lam={acc['lam']/acc_n:.4f} "
                    f"reu={acc['reu']/acc_n:.4f} gain={acc['reu_gain']/acc_n:+.4f} "
                    f"r2={acc['reu_r2']/acc_n:.3f} sT_w={acc['st_w']/acc_n:.3f}{al_s} "
                    f"anc={acc['anc']/acc_n:.4f} lr={lr_scheduler.get_last_lr()[0]:.2e} "
                    f"({time.monotonic()-t_start:.0f}s)",
                    flush=True,
                )

            if step in eval_steps:
                train_sec = time.monotonic() - t_win
                ips = acc_n / max(train_sec, 1e-6)
                backup = [p.detach().clone() for p in trainable_params]
                ema.copy_to(trainable_params)

                val_m = evaluate_d8_validation(raw_model, pool.val_packs, device)
                peak_gb = (
                    torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
                )
                rec_h = {
                    "step": step,
                    "stage": sched.stage,
                    "elapsed_sec": round(time.monotonic() - t_start, 1),
                    "it_per_sec": round(ips, 2),
                    "peak_vram_gib": round(peak_gb, 2),
                    "train_avg": {k: round(acc[k] / max(acc_n, 1), 5) for k in acc_keys},
                    "lambda_anchor_calib": round(lambda_anchor_calib, 5),
                    "val": val_m,
                }
                history.append(rec_h)

                gop = val_m["pooled_z_op"]
                gctx = val_m["pooled_z_ctx"]
                reu_s = ""
                if reuse_active_arm:
                    reu_s = (
                        f" | val_r2={val_m['mean_reuse_soft_r2']:.3f} "
                        f"(null={val_m['mean_reuse_null_r2']:.3f}, shuf={val_m['mean_reuse_shuf_r2']:.3f}, "
                        f"gain={val_m['mean_reuse_gain_over_null']:+.4f}, xSpdG={val_m['mean_xspeed_top1_gain']:+.4f})"
                    )
                print(
                    f"[D8 Val:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s) "
                    f"z_op(eRank={gop['erank_tok']}, std={gop['std_mean']}, aniso={gop['aniso']}) "
                    f"z_ctx(eRank={gctx['erank_tok']}, std={gctx['std_mean']}){reu_s} VRAM={peak_gb:.1f}GiB",
                    flush=True,
                )

                if step == stop_step:
                    _save_d8_encoder_ema(raw_model, config, step, val_m, run_dir / "encoder_ema.pt")

                for p, b in zip(trainable_params, backup):
                    p.data.copy_(b)

                _save_full_ckpt(
                    raw_model,
                    ema,
                    optimizer,
                    lr_scheduler,
                    config,
                    step,
                    val_m,
                    {"lambda_anchor_calib": lambda_anchor_calib},
                    run_dir / "latest_full.pt",
                )
                cur_sha = module_sha256(raw_model.anchor_encoder)
                assert cur_sha == anchor_sha, f"Anchor E0 drifted! {cur_sha} != {anchor_sha}"

                compute_budget = {
                    "steps_run": total_steps_run,
                    "mean_valid_s4_frames_per_seg": round(
                        total_valid_frames_seen / max(total_steps_run * PRETRAIN_BATCH_SIZE, 1), 3
                    ),
                    "mean_padded_s4_frames_per_seg": round(
                        total_padded_frames_seen / max(total_steps_run * PRETRAIN_BATCH_SIZE, 1), 3
                    ),
                    "valid_patch_tokens_per_step": round(
                        total_valid_frames_seen * NUM_SPATIAL_TOKENS / max(total_steps_run, 1), 1
                    ),
                    "padded_patch_tokens_per_step": round(
                        total_padded_frames_seen * NUM_SPATIAL_TOKENS / max(total_steps_run, 1), 1
                    ),
                    "total_valid_patch_tokens_seen": int(total_valid_frames_seen * NUM_SPATIAL_TOKENS),
                    "padding_efficiency_frac": round(
                        total_valid_frames_seen / max(total_padded_frames_seen, 1), 4
                    ),
                }
                atomic_write_json(
                    {
                        "config": config,
                        "peak_vram_gib": round(peak_gb, 2),
                        "elapsed_sec": round(time.monotonic() - t_start, 1),
                        "compute_budget": compute_budget,
                        "grad_calib_history": grad_history,
                        "history": history,
                    },
                    run_dir / "metrics.json",
                )
                acc = {k: 0.0 for k in acc_keys}
                acc_n = 0
                t_win = time.monotonic()

        if not args.skip_export:
            enc_eval, _ = load_frozen_d8_encoder(run_dir / "encoder_ema.pt", device=device)
            exp_info = export_frozen_segment_cache(
                enc_eval,
                pool.seg_lookup,
                run_dir / "chunk_cache_32x768.pt",
                device,
                p4x4_cache_dir=args.p4x4_cache_dir,
                s4_cache_dir=args.s4_cache_dir,
            )
            m_path = run_dir / "metrics.json"
            m_data = json.loads(m_path.read_text())
            m_data["export_info"] = exp_info
            atomic_write_json(m_data, m_path)
    finally:
        if prefetch_ex is not None:
            prefetch_ex.shutdown(wait=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="D8 Variable-Duration Pretrainer (4K->16K from D2 Stage-1 Bootstrap)")
    p.add_argument("--variant", type=str, required=True, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--seg-cache", type=Path, default=DEFAULT_SEG_CACHE)
    p.add_argument("--stage1-ckpt", type=Path, default=D2_STAGE1_CKPT)
    p.add_argument("--p4x4-cache-dir", type=Path, default=DINOV2_P4X4_CACHE_DIR)
    p.add_argument("--s4-cache-dir", type=Path, default=DINOV2_S4_CACHE_DIR)
    p.add_argument("--total-steps", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--stop-step", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--lr", type=float, default=PRETRAIN_LR)
    p.add_argument("--weight-decay", type=float, default=PRETRAIN_WEIGHT_DECAY)
    p.add_argument("--grad-clip", type=float, default=PRETRAIN_GRAD_CLIP)
    p.add_argument("--ema-decay", type=float, default=PRETRAIN_EMA_DECAY)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--gpu-resident", action="store_true")
    p.add_argument("--skip-export", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_variant(parse_args())
