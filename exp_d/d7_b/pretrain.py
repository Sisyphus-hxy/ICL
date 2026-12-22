#!/usr/bin/env python3
"""D7.B Pretrainer: Full-Window Multi-Group Behavior Encoder on Locked D3-CellReuse Base.

Branches from shared D2 Stage-1 4K Bootstrap (`exp_d/d2/outputs/pretrain/stage1_shared/seed42/stage1_4000.pt`,
frozen Anchor E0 sha=`7da3f4dfc0de06bb`, `target_y_rms=0.725292`) and trains `4,000 -> 16,000` steps
(`B=256`, random sampling, Global Window Cell Router `K=16`, `K_act=8`, `bg_floor=0.05`, original LAM +
Reuse + Anchor + Reg losses, zero interaction loss, zero task/stage labels) using PyTorch 2.8 cuDNN
FlashAttention (`SDPBackend.CUDNN_ATTENTION`).

Variants:
  - `d7b_24`         : 24 orig frames (L=6 s4-f,  1.2s), G=2 (3 s4-f/grp) -> 2x32 tokens
  - `d7b_32`         : 32 orig frames (L=8 s4-f,  1.6s), G=2 (4 s4-f/grp) -> 2x32 tokens
  - `d7b_48`         : 48 orig frames (L=12 s4-f, 2.4s), G=3 (4 s4-f/grp) -> 3x32 tokens
  - `d7b_32_compact` : 32 orig frames (L=8 s4-f,  1.6s), G=1 (8 s4-f/grp) -> 1x32 tokens
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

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
from exp_d.d3.pretrain import _save_d3_encoder_ema, _save_full_ckpt

from exp_d.d7_b import (
    ANCHOR_GRAD_RATIO_TARGET,
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    CHUNK_FRAMES_S4,
    D2_STAGE1_CKPT,
    D7B_LOG_DIR,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    FULL_PRETRAIN_STEPS,
    LAMBDA_ANCHOR_INIT,
    LAMBDA_REG,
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
from exp_d.d7_b.data import (
    D7BWindowSampler,
    build_d7b_val_packs,
    load_shared_train_store,
)
from exp_d.d7_b.model import (
    D7BBehaviorModel,
    D7BFrozenBehaviorEncoder,
    interpolate_temporal_pos_emb,
    load_frozen_d7b_encoder,
)


def load_d2_stage1_into_d7b(
    raw_model: D7BBehaviorModel,
    trainable_params: List[nn.Parameter],
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    stage1_ckpt: Path,
    device: torch.device,
) -> Tuple[int, float, str]:
    """Load D2 Stage-1 4K Bootstrap into D7BBehaviorModel with smooth temporal_pos_emb interpolation."""
    assert stage1_ckpt.is_file(), f"Missing D2 Stage-1 ckpt: {stage1_ckpt}"
    pl = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    src_sd = pl["model"]

    skip_exact = {"local_encoder.temporal_pos_emb", "local_encoder_ema.temporal_pos_emb"}
    filtered_sd = {
        k: v for k, v in src_sd.items() if (not k.startswith("reuse_module.")) and (k not in skip_exact)
    }
    incomp = raw_model.load_state_dict(filtered_sd, strict=False)
    for k in incomp.missing_keys:
        assert k.startswith("reuse_module.") or k in skip_exact, (
            f"Unexpected missing key loading Stage-1 into D7.B: {k}"
        )
    assert not incomp.unexpected_keys, f"Unexpected keys loading Stage-1 into D7.B: {incomp.unexpected_keys}"

    # Linearly interpolate Stage-1 4-frame temporal_pos_emb -> L frames for chronological ordering
    L = int(raw_model.window_frames_s4)
    with torch.no_grad():
        src_tp = src_sd["local_encoder.temporal_pos_emb"]
        src_tp_ema = src_sd["local_encoder_ema.temporal_pos_emb"]
        assert int(src_tp.shape[1]) == CHUNK_FRAMES_S4
        interp_tp = interpolate_temporal_pos_emb(src_tp, L).to(
            device=raw_model.local_encoder.temporal_pos_emb.device,
            dtype=raw_model.local_encoder.temporal_pos_emb.dtype,
        )
        interp_tp_ema = interpolate_temporal_pos_emb(src_tp_ema, L).to(
            device=raw_model.local_encoder_ema.temporal_pos_emb.device,
            dtype=raw_model.local_encoder_ema.temporal_pos_emb.dtype,
        )
        raw_model.local_encoder.temporal_pos_emb.copy_(interp_tp)
        raw_model.local_encoder_ema.temporal_pos_emb.copy_(interp_tp_ema)

    # Permanently freeze Anchor E0 (exact W=0 4-frame encoder from Stage-1)
    for p in raw_model.anchor_encoder.parameters():
        p.requires_grad_(False)
    raw_model.anchor_encoder.eval()
    assert bool(raw_model.anchor_frozen_ready.item()), "Stage-1 ckpt missing frozen Anchor E0!"
    anchor_sha = module_sha256(raw_model.anchor_encoder)

    # Restore EMA shadow & AdamW optimizer state for all shared parameters
    tmp_d2 = D2BehaviorModel()
    d2_names = [n for n, p in tmp_d2.named_parameters() if p.requires_grad]
    del tmp_d2

    src_ema_shadow = pl["ema"]["shadow_params"]
    src_opt_state = pl["optimizer"]["state"]
    src_param_groups = pl["optimizer"]["param_groups"][0]["params"]
    assert len(d2_names) == len(src_ema_shadow), (
        f"D2 EMA len mismatch: {len(d2_names)} vs {len(src_ema_shadow)}"
    )
    d2_ema_by_name = {n: s for n, s in zip(d2_names, src_ema_shadow)}
    d2_opt_by_name = {}
    for idx, pid in enumerate(src_param_groups):
        if pid in src_opt_state:
            d2_opt_by_name[d2_names[idx]] = src_opt_state[pid]

    d7b_names = [n for n, p in raw_model.named_parameters() if p.requires_grad]
    assert len(d7b_names) == len(trainable_params)
    for idx, (name, p) in enumerate(zip(d7b_names, trainable_params)):
        if name.startswith("reuse_module."):
            continue
        if name == "local_encoder.temporal_pos_emb":
            with torch.no_grad():
                ema_interp = interpolate_temporal_pos_emb(d2_ema_by_name[name], L)
                ema.shadow_params[idx].copy_(ema_interp.to(device=device, dtype=p.dtype))
            continue
        if name in d2_ema_by_name:
            ema.shadow_params[idx].copy_(d2_ema_by_name[name].to(device=device, dtype=p.dtype))
            if name in d2_opt_by_name:
                st = d2_opt_by_name[name]
                optimizer.state[p] = {
                    k: (v.to(device=device) if torch.is_tensor(v) else v) for k, v in st.items()
                }

    ema.decay = float(pl["ema"].get("decay", ema.decay))
    ema.optimization_step = int(pl["ema"].get("optimization_step", int(pl["step"])))
    lr_scheduler.load_state_dict(pl["lr_scheduler"])

    start_step = int(pl["step"])
    lambda_anchor_calib = float(pl.get("extra_state", {}).get("lambda_anchor_calib", LAMBDA_ANCHOR_INIT))
    return start_step, lambda_anchor_calib, anchor_sha


def _calibrate_d7b_anchor_grad_ratio(
    raw_model: D7BBehaviorModel,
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
        clip_fut=batch_gpu["clip_fut"],
        clip_neg=batch_gpu["clip_neg"],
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
def evaluate_d7b_validation(
    raw_model: D7BBehaviorModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
    *,
    return_latents: bool = False,
) -> Dict[str, Any]:
    """Evaluate val geometry, intra-window group similarity, Reuse R²/Gain/Shuffle/RevOrder, and N_eff."""
    raw_model.eval()
    G = int(raw_model.num_groups)
    per_bm: Dict[str, Any] = {}
    all_zop: List[torch.Tensor] = []
    all_zctx: List[torch.Tensor] = []
    saved_latents: Dict[str, Dict[str, torch.Tensor]] = {}
    shuf_rng = torch.Generator(device=device)
    shuf_rng.manual_seed(6042)

    for bm, pack in val_packs.items():
        cc = pack["clip_curr"].to(device).float()
        cf = pack["clip_fut"].to(device).float()  # (N, 4, 2, 16, 768)
        ep = pack["ep_ids"].to(device)
        tid = pack["task_ids"].to(device)
        N = int(cc.shape[0])

        zctx_l, zop_l, ctx_l, tgt_l = [], [], [], []
        for s in range(0, N, 64):
            e = min(s + 64, N)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_raw = raw_model.local_encoder(cc[s:e], clip_pad_mask=None)  # (b, G, 32, 768)
            zctx_l.append(raw_model.extract_z_ctx(b_raw).float())
            zop_l.append(raw_model.extract_z_op(b_raw).float())
            anc_b = raw_model.encode_d7b_anchor_signals(cc[s:e], cf[s:e])
            ctx_l.append(anc_b["ctx_reuse"])
            tgt_l.append(anc_b["tgt_reuse"])

        Z_ctx = torch.cat(zctx_l, dim=0)  # (N, G, 32, 384)
        Z_op = torch.cat(zop_l, dim=0)    # (N, G, 32, 384)
        CTX = torch.cat(ctx_l, dim=0)     # (N, 32, 384)
        TGT = torch.cat(tgt_l, dim=0)     # (N, 32, 384)

        if return_latents:
            saved_latents[bm] = {"z_ctx": Z_ctx.cpu(), "z_op": Z_op.cpu()}

        gate, top_idx, _, _ = compute_self_supervised_saliency(
            TGT, top_k=raw_model.top_k_active_cells, bg_floor=BG_SALIENCY_FLOOR
        )
        K_act = int(top_idx.shape[1])
        z_op_g = Z_op * gate[:, None, :, None]
        z_sp = z_op_g.permute(0, 2, 1, 3)  # (N, 32, G, 384)
        zr = z_sp.gather(1, top_idx[:, :, None, None].expand(N, K_act, G, OP_DIM)).reshape(N * K_act, G, OP_DIM)
        ctx_c = CTX.gather(1, top_idx[:, :, None].expand(N, K_act, OP_DIM)).reshape(N * K_act, OP_DIM)
        tgt_c = TGT.gather(1, top_idx[:, :, None].expand(N, K_act, OP_DIM)).reshape(N * K_act, OP_DIM)
        cell_id = top_idx.reshape(N * K_act)
        ep_c = ep[:, None].expand(N, K_act).reshape(N * K_act)
        tid_c = tid[:, None].expand(N, K_act).reshape(N * K_act)

        W, _, _, _, top1_idx = raw_model.reuse_module.compute_relation_weights(
            zr, zr, cell_id, cell_id, ep_c, ep_c
        )
        z_soft = torch.einsum("ij,jgd->igd", W, zr)
        z_t1 = zr[top1_idx]
        perm = torch.randperm(zr.shape[0], generator=shuf_rng, device=device)
        z_shuf = torch.einsum("ij,jgd->igd", W, zr[perm])

        pred_soft = raw_model.reuse_module.forward_pred(ctx_c, z_soft, cell_id)
        pred_t1 = raw_model.reuse_module.forward_pred(ctx_c, z_t1, cell_id)
        pred_null = raw_model.reuse_module.forward_pred(ctx_c, torch.zeros_like(zr), cell_id)
        pred_self = raw_model.reuse_module.forward_pred(ctx_c, zr, cell_id)
        pred_shuf = raw_model.reuse_module.forward_pred(ctx_c, z_shuf, cell_id)

        var_t = (tgt_c - tgt_c.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
        soft_r2 = float(1.0 - (pred_soft - tgt_c).square().mean().item() / var_t.item())
        t1_r2 = float(1.0 - (pred_t1 - tgt_c).square().mean().item() / var_t.item())
        null_r2 = float(1.0 - (pred_null - tgt_c).square().mean().item() / var_t.item())
        self_r2 = float(1.0 - (pred_self - tgt_c).square().mean().item() / var_t.item())
        shuf_r2 = float(1.0 - (pred_shuf - tgt_c).square().mean().item() / var_t.item())

        l_soft = float(raw_model.reuse_module.per_cell_pred_loss(pred_soft, tgt_c).mean().item())
        l_null = float(raw_model.reuse_module.per_cell_pred_loss(pred_null, tgt_c).mean().item())
        l_shuf = float(raw_model.reuse_module.per_cell_pred_loss(pred_shuf, tgt_c).mean().item())

        # Temporal order-reversal test on donor payloads (proves predictor uses segment order!)
        if G > 1:
            pred_rev = raw_model.reuse_module.forward_pred(ctx_c, z_soft.flip(dims=[1]), cell_id)
            rev_r2 = float(1.0 - (pred_rev - tgt_c).square().mean().item() / var_t.item())
            order_drop_r2 = round(soft_r2 - rev_r2, 4)
            # Intra-window adjacent-group cosine similarity
            g_cos_op = []
            g_cos_ctx = []
            for gi in range(G - 1):
                g_cos_op.append(
                    float(
                        F.cosine_similarity(
                            Z_op[:, gi].flatten(1), Z_op[:, gi + 1].flatten(1), dim=-1, eps=1e-6
                        ).mean().item()
                    )
                )
                g_cos_ctx.append(
                    float(
                        F.cosine_similarity(
                            Z_ctx[:, gi].flatten(1), Z_ctx[:, gi + 1].flatten(1), dim=-1, eps=1e-6
                        ).mean().item()
                    )
                )
            adj_group_cos_op = round(float(np.mean(g_cos_op)), 4)
            adj_group_cos_ctx = round(float(np.mean(g_cos_ctx)), 4)
        else:
            rev_r2 = soft_r2
            order_drop_r2 = 0.0
            adj_group_cos_op = None
            adj_group_cos_ctx = None

        w_ent = -(W * W.clamp_min(1e-8).log()).sum(dim=-1)
        n_eff = float(torch.exp(w_ent).mean().item())
        w_max = float(W.max(dim=-1).values.mean().item())
        st_mat = (tid_c[:, None] == tid_c[None, :]).float()
        same_task_w = float((W * st_mat).sum(dim=-1).mean().item())
        cross_pos_t1 = float(((cell_id % 16) != (cell_id[top1_idx] % 16)).float().mean().item())
        same_cam_t1 = float(((cell_id // 16) == (cell_id[top1_idx] // 16)).float().mean().item())

        zop_flat_b = Z_op.reshape(N * G, NUM_SPATIAL_TOKENS, OP_DIM)
        zctx_flat_b = Z_ctx.reshape(N * G, NUM_SPATIAL_TOKENS, OP_DIM)
        per_bm[bm] = {
            "z_op": _compute_token_geom(zop_flat_b),
            "z_ctx": _compute_token_geom(zctx_flat_b),
            "reuse_soft_r2": round(soft_r2, 4),
            "reuse_top1_r2": round(t1_r2, 4),
            "reuse_null_r2": round(null_r2, 4),
            "reuse_self_r2": round(self_r2, 4),
            "reuse_shuf_r2": round(shuf_r2, 4),
            "reuse_rev_order_r2": round(rev_r2, 4),
            "order_reversal_drop_r2": order_drop_r2,
            "reuse_soft_loss": round(l_soft, 5),
            "reuse_null_loss": round(l_null, 5),
            "reuse_shuf_loss": round(l_shuf, 5),
            "reuse_gain_over_null": round(l_null - l_soft, 5),
            "donor_shuffle_drop_r2": round(soft_r2 - shuf_r2, 4),
            "donor_shuffle_gain_over_null": round(l_null - l_shuf, 5),
            "n_eff_neighbors": round(n_eff, 3),
            "w_max": round(w_max, 4),
            "val_same_task_w_frac": round(same_task_w, 4),
            "cross_pos_top1_frac": round(cross_pos_t1, 4),
            "same_cam_top1_frac": round(same_cam_t1, 4),
            "adj_group_cos_op": adj_group_cos_op,
            "adj_group_cos_ctx": adj_group_cos_ctx,
        }
        all_zop.append(zop_flat_b)
        all_zctx.append(zctx_flat_b)

    bms = list(val_packs.keys())
    out: Dict[str, Any] = {
        "per_benchmark": per_bm,
        "pooled_z_op": _compute_token_geom(torch.cat(all_zop, dim=0)),
        "pooled_z_ctx": _compute_token_geom(torch.cat(all_zctx, dim=0)),
        "mean_reuse_soft_r2": round(float(np.mean([per_bm[b]["reuse_soft_r2"] for b in bms])), 4),
        "mean_reuse_top1_r2": round(float(np.mean([per_bm[b]["reuse_top1_r2"] for b in bms])), 4),
        "mean_reuse_null_r2": round(float(np.mean([per_bm[b]["reuse_null_r2"] for b in bms])), 4),
        "mean_reuse_self_r2": round(float(np.mean([per_bm[b]["reuse_self_r2"] for b in bms])), 4),
        "mean_reuse_shuf_r2": round(float(np.mean([per_bm[b]["reuse_shuf_r2"] for b in bms])), 4),
        "mean_reuse_rev_order_r2": round(float(np.mean([per_bm[b]["reuse_rev_order_r2"] for b in bms])), 4),
        "mean_order_reversal_drop_r2": round(float(np.mean([per_bm[b]["order_reversal_drop_r2"] for b in bms])), 4),
        "mean_reuse_gain_over_null": round(
            float(np.mean([per_bm[b]["reuse_gain_over_null"] for b in bms])), 5
        ),
        "mean_donor_shuffle_drop_r2": round(
            float(np.mean([per_bm[b]["donor_shuffle_drop_r2"] for b in bms])), 4
        ),
        "mean_n_eff_neighbors": round(float(np.mean([per_bm[b]["n_eff_neighbors"] for b in bms])), 3),
        "mean_adj_group_cos_op": (
            round(float(np.mean([per_bm[b]["adj_group_cos_op"] for b in bms])), 4) if G > 1 else None
        ),
    }
    if return_latents:
        out["_latents"] = saved_latents
    return out


@torch.inference_mode()
def export_d7b_frozen_chunk_cache(
    encoder: D7BFrozenBehaviorEncoder,
    out_path: Path,
    device: torch.device,
    *,
    p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
    s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
) -> Dict[str, Any]:
    """Export all S5/val/test Combination + Chain episodes into non-overlapping `(M_win*G, 32, 768)` cache."""
    t0 = time.monotonic()
    encoder.eval().to(device)
    L = int(encoder.window_frames_s4)
    G = int(encoder.num_groups)

    needed_recs: Dict[int, Dict[str, Any]] = {}
    bm_counts: Dict[str, int] = {}
    bm_gids_by_split: Dict[str, Dict[str, List[int]]] = {}
    for bm in ("combination", "chain"):
        bm_meta = load_benchmark_metadata_and_actions(bm)
        ep_base = int(bm_meta["ep_id_base"])
        idx = P4x4ShardIndex(p4x4_cache_dir=p4x4_cache_dir, s4_cache_dir=s4_cache_dir, benchmark=bm)
        s5_gids = {ep_base + int(e) for e in bm_meta["s5_local_eps"]}
        val_gids = {ep_base + int(e) for e in bm_meta["val_local_eps"]}
        test_gids = {gid for gid, r in idx.records_by_gid.items() if r["split"] == "test"}
        all_bm_gids = s5_gids | val_gids | test_gids
        bm_counts[bm] = len(all_bm_gids)
        bm_gids_by_split[bm] = {
            "s5_train": sorted(s5_gids),
            "val": sorted(val_gids),
            "test": sorted(test_gids),
        }
        for gid in all_bm_gids:
            needed_recs[gid] = idx.records_by_gid[gid]

    ordered = sorted(
        needed_recs.keys(),
        key=lambda g: (needed_recs[g]["patches_file"], int(needed_recs[g]["offset"])),
    )
    total_blocks = sum(((int(needed_recs[g]["length"]) + L - 1) // L) * G for g in ordered)
    chunk_latents = torch.empty((total_blocks, NUM_SPATIAL_TOKENS, DINO_DIM), dtype=torch.float16)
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
            arr = np.array(mm[off : off + ln], dtype=np.float16, copy=True)
            p_m = encoder.encode_s4_episode_to_chunks(torch.from_numpy(arr), batch_chunks=128, use_bf16=True)
            m = int(p_m.shape[0])
            exp_m = ((ln + L - 1) // L) * G
            assert m == exp_m, f"Export block len mismatch gid={gid}: {m} != {exp_m}"
            chunk_latents[cur : cur + m] = p_m.half().cpu()
            ep_chunk_spans[gid] = (cur, m)
            cur += m
        del mm
    assert cur == total_blocks

    # Record exact actual downstream token budgets per benchmark & split
    token_budget_stats: Dict[str, Any] = {}
    for bm, sp_map in bm_gids_by_split.items():
        token_budget_stats[bm] = {}
        for sp_name, gids_sp in sp_map.items():
            blks = np.array([ep_chunk_spans[g][1] for g in gids_sp], dtype=np.int64)
            d3_blks = np.array([(int(needed_recs[g]["length"]) + 3) // 4 for g in gids_sp], dtype=np.int64)
            token_budget_stats[bm][sp_name] = {
                "n_eps": int(len(gids_sp)),
                "mean_blocks_32": round(float(blks.mean()), 2),
                "mean_tokens": round(float(blks.mean() * NUM_SPATIAL_TOKENS), 1),
                "p50_tokens": int(np.median(blks) * NUM_SPATIAL_TOKENS),
                "max_blocks_32": int(blks.max()),
                "max_tokens": int(blks.max() * NUM_SPATIAL_TOKENS),
                "ratio_vs_d3": round(float(blks.mean() / d3_blks.mean()), 4),
            }

    payload = {
        "chunk_latents": chunk_latents,
        "ep_chunk_spans": ep_chunk_spans,
        "window_frames_s4": L,
        "num_groups": G,
        "num_tokens": NUM_SPATIAL_TOKENS,
        "embed_dim": DINO_DIM,
        "bm_counts": bm_counts,
        "token_budget_stats": token_budget_stats,
    }
    atomic_torch_save(payload, out_path)
    dt = time.monotonic() - t0
    gb = chunk_latents.nbytes / 1e9
    print(
        f"[D7.B Export:L={L},G={G}] Saved {out_path.name} ({total_blocks:,} blocks, {gb:.2f} GB FP16, "
        f"Combo test={token_budget_stats['combination']['test']['mean_tokens']:.0f} tok "
        f"({token_budget_stats['combination']['test']['ratio_vs_d3']:.2f}x D3), "
        f"Chain test={token_budget_stats['chain']['test']['mean_tokens']:.0f} tok "
        f"({token_budget_stats['chain']['test']['ratio_vs_d3']:.2f}x D3)) in {dt:.1f}s",
        flush=True,
    )
    return {
        "total_blocks": total_blocks,
        "window_frames_s4": L,
        "num_groups": G,
        "size_gb": round(gb, 3),
        "bm_counts": bm_counts,
        "token_budget_stats": token_budget_stats,
        "sec": round(dt, 1),
    }


def _estimate_encoder_st_flops_per_sample(L: int, G: int, d: int = 768, ffn: int = 3072, n_layers: int = 4) -> float:
    """Approximate forward FLOPs (in GFLOPs) of Stage A + B + C per window sample."""
    S = 32
    N_st = L * S
    # Stage A: 4 layers of (QKV + out proj: 8*N*d^2 + attn: 4*N^2*d + FFN: 4*N*d*ffn)
    st_flops = n_layers * (8.0 * N_st * d * d + 4.0 * N_st * N_st * d + 4.0 * N_st * d * ffn)
    # Stage B: G * S queries of len 1 attending to F_g=L/G
    F_g = L // G
    tp_flops = G * S * (2.0 * (1 + F_g) * d * d + 4.0 * F_g * d + 4.0 * d * ffn)
    # Stage C: G groups of 1-layer spatial refine over S=32
    sr_flops = G * (8.0 * S * d * d + 4.0 * S * S * d + 4.0 * S * d * ffn)
    return round((st_flops + tp_flops + sr_flops) / 1e9, 4)


def train_variant_core(
    args: argparse.Namespace,
    *,
    shared_feats: Optional[torch.Tensor] = None,
    shared_bm_meta: Optional[Dict[str, Dict[str, Any]]] = None,
) -> None:
    ensure_dirs()
    spec = VARIANT_SPECS[args.variant]
    L = int(spec["window_frames_s4"])
    G = int(spec["num_groups"])
    F_g = int(spec["frames_per_group"])
    top_k_donors = int(spec["top_k_donors"])
    top_k_active_cells = int(spec["top_k_active_cells"])

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    owns_pool = shared_feats is None or shared_bm_meta is None
    if owns_pool:
        storage_dev = "cuda:0" if (args.gpu_resident and device.type == "cuda") else "cpu"
        feats, bm_meta = load_shared_train_store(
            p4x4_cache_dir=args.p4x4_cache_dir,
            s4_cache_dir=args.s4_cache_dir,
            share_memory=False,
            storage_device=storage_dev,
        )
    else:
        feats, bm_meta = shared_feats, shared_bm_meta

    val_packs = build_d7b_val_packs(
        window_frames_s4=L,
        p4x4_cache_dir=args.p4x4_cache_dir,
        s4_cache_dir=args.s4_cache_dir,
    )
    sampler = D7BWindowSampler(
        feats=feats,
        bm_meta=bm_meta,
        window_frames_s4=L,
        val_packs=val_packs,
    )

    run_dir = variant_pretrain_dir(args.variant, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    raw_model = D7BBehaviorModel(
        window_frames_s4=L,
        num_groups=G,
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

    start_step = STAGE1_END
    prev_history: List[Dict[str, Any]] = []
    prev_grad_history: List[Dict[str, float]] = []
    prev_elapsed = 0.0
    if args.resume_full and (run_dir / "latest_full.pt").is_file():
        pl_res = torch.load(run_dir / "latest_full.pt", map_location="cpu", weights_only=False)
        raw_model.load_state_dict(pl_res["model"], strict=True)
        for p in raw_model.anchor_encoder.parameters():
            p.requires_grad_(False)
        raw_model.anchor_encoder.eval()
        assert bool(raw_model.anchor_frozen_ready.item())
        anchor_sha = module_sha256(raw_model.anchor_encoder)
        with torch.no_grad():
            for sh_dst, sh_src in zip(ema.shadow_params, pl_res["ema"]["shadow_params"]):
                sh_dst.copy_(sh_src.to(device=device, dtype=sh_dst.dtype))
        ema.decay = float(pl_res["ema"].get("decay", ema.decay))
        ema.optimization_step = int(pl_res["ema"].get("optimization_step", int(pl_res["step"])))
        optimizer.load_state_dict(pl_res["optimizer"])
        for st in optimizer.state.values():
            for k, v in list(st.items()):
                if torch.is_tensor(v):
                    st[k] = v.to(device=device)
        lr_scheduler.load_state_dict(pl_res["lr_scheduler"])
        start_step = int(pl_res["step"])
        lambda_anchor_calib = float(pl_res.get("extra_state", {}).get("lambda_anchor_calib", LAMBDA_ANCHOR_INIT))
        if (run_dir / "metrics.json").is_file():
            prev_m = json.loads((run_dir / "metrics.json").read_text())
            prev_history = [h for h in prev_m.get("history", []) if int(h.get("step", 0)) <= start_step]
            prev_grad_history = [
                g for g in prev_m.get("grad_calib_history", []) if int(g.get("step", 0)) <= start_step
            ]
            if prev_history:
                prev_elapsed = float(prev_history[-1].get("elapsed_sec", 0.0))
        print(
            f"[D7.B:{args.variant}] RESUMED from {run_dir / 'latest_full.pt'} @step={start_step} "
            f"(lambda_anchor={lambda_anchor_calib:.4f}, prev_hist={len(prev_history)}, E0={anchor_sha})",
            flush=True,
        )
    else:
        start_step, lambda_anchor_calib, anchor_sha = load_d2_stage1_into_d7b(
            raw_model, trainable_params, ema, optimizer, lr_scheduler, Path(args.stage1_ckpt), device
        )
    stop_step = min(int(args.stop_step), total_steps)

    seed_everything(args.seed + 2000 + (start_step - STAGE1_END))
    data_rng = np.random.default_rng(args.seed + 20000 + (start_step - STAGE1_END))

    enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
    reuse_params_n = sum(p.numel() for p in raw_model.reuse_module.parameters())
    pred_params_n = sum(p.numel() for p in raw_model.reuse_module.forward_pred.parameters())
    tot_train_n = sum(p.numel() for p in trainable_params)
    cov_stats = sampler.coverage_stats(stop_step - STAGE1_END, batch_size=PRETRAIN_BATCH_SIZE)
    enc_gflops = _estimate_encoder_st_flops_per_sample(L, G)
    d3_gflops = _estimate_encoder_st_flops_per_sample(4, 1)

    config: Dict[str, Any] = {
        "experiment": "d7b_behavior_unit_span",
        "variant": str(args.variant),
        "label": spec["label"],
        "window_frames_orig": int(spec["window_frames_orig"]),
        "window_frames_s4": L,
        "num_groups": G,
        "frames_per_group": F_g,
        "window_sec": float(spec["window_sec"]),
        "st_tokens_per_window": L * NUM_SPATIAL_TOKENS,
        "output_tokens_per_window": G * NUM_SPATIAL_TOKENS,
        "nominal_tokens_per_sec": float(spec["tokens_per_sec"]),
        "nominal_token_budget_ratio_vs_d3": float(spec["token_budget_ratio_vs_d3"]),
        "active_cell_reuse": True,
        "struct_code": False,
        "top_k_active_cells": top_k_active_cells,
        "bg_floor": float(BG_SALIENCY_FLOOR),
        "sampling": "random",
        "top_k_donors": top_k_donors,
        "global_router_only": True,
        "hard_task_mask": False,
        "metric_loss_enabled": False,
        "interaction_loss_enabled": False,
        "predictor_kind": "sequential_temporal_film",
        "seed": int(args.seed),
        "start_step": start_step,
        "stop_step": stop_step,
        "total_steps": total_steps,
        "stage1_end": int(STAGE1_END),
        "stage2_end": int(STAGE2_END),
        "batch_size_global": int(PRETRAIN_BATCH_SIZE),
        "encoder_params": int(enc_params_n),
        "extra_temporal_pos_params": int((L - CHUNK_FRAMES_S4) * DINO_DIM),
        "reuse_module_params": int(reuse_params_n),
        "predictor_params": int(pred_params_n),
        "total_trainable_params": int(tot_train_n),
        "encoder_fwd_gflops_per_window": enc_gflops,
        "encoder_fwd_gflops_ratio_vs_d3": round(enc_gflops / d3_gflops, 3),
        "data_coverage": cov_stats,
        "anchor_e0_sha256": anchor_sha,
        "target_y_rms": round(float(raw_model.target_y_rms.item()), 6),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "ema_decay": float(args.ema_decay),
        "gpu_resident": bool(sampler.storage_device.type == "cuda"),
        "shared_cpu_pool": bool(not owns_pool),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[D7.B:{args.variant}/s{args.seed}] L={L} s4-f ({spec['window_frames_orig']}f, {spec['window_sec']}s), "
        f"G={G} ({F_g}f/grp -> {G}x32 tok, {spec['tokens_per_sec']} tok/s) | "
        f"enc={enc_params_n/1e6:.3f}M reu={reuse_params_n/1e6:.3f}M tot={tot_train_n/1e6:.3f}M | "
        f"encGFLOPs={enc_gflops:.2f} ({config['encoder_fwd_gflops_ratio_vs_d3']:.2f}x D3) | "
        f"steps {start_step}->{stop_step}/{total_steps} | E0={anchor_sha} | "
        f"pool={sampler.storage_device} | {config['device_name']}",
        flush=True,
    )

    is_gpu_pool = sampler.storage_device.type == "cuda"

    def _prefetch_batch() -> Dict[str, torch.Tensor]:
        b = sampler.gather_batch(data_rng)
        if device.type == "cuda" and (not is_gpu_pool):
            return {k: v.pin_memory() for k, v in b.items()}
        return b

    prefetch_ex = None if is_gpu_pool else ThreadPoolExecutor(max_workers=1)
    next_fut = None if is_gpu_pool else prefetch_ex.submit(_prefetch_batch)

    eval_steps = {stop_step}
    for st in range(args.eval_every, stop_step + 1, args.eval_every):
        if st > start_step:
            eval_steps.add(st)
    calib_steps = {STAGE1_END + 250, STAGE1_END + 1000, STAGE2_END + 500}

    acc_keys = ("tot", "lam", "reu", "reu_soft", "reu_null", "reu_gain", "reu_r2", "st_w", "n_eff", "anc", "reg")
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0
    history: List[Dict[str, Any]] = list(prev_history)
    grad_history: List[Dict[str, float]] = list(prev_grad_history)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.monotonic() - prev_elapsed
    t_win = time.monotonic()

    # Outer SDPA enables cuDNN + Flash + Efficient (TemporalAnchorAggregator has L_q=1);
    # D7BSpatialBehaviorEncoder locks Stage A ST-Transformer onto SDPBackend.CUDNN_ATTENTION!
    sdp_backends = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]

    try:
        with sdpa_kernel(sdp_backends):
            for step in range(start_step + 1, stop_step + 1):
                sched = get_e37_schedule(
                    step,
                    mode="lam_reuse",
                    stage1_end=STAGE1_END,
                    stage2_end=STAGE2_END,
                    lambda_anchor=lambda_anchor_calib,
                    lambda_reg=LAMBDA_REG,
                    lambda_metric=0.0,
                )

                if is_gpu_pool:
                    batch_gpu = {
                        k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                        for k, v in sampler.gather_batch(data_rng).items()
                    }
                else:
                    batch_cpu = next_fut.result()
                    if step < stop_step:
                        next_fut = prefetch_ex.submit(_prefetch_batch)
                    batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch_cpu.items()}

                if step in calib_steps and sched.reuse_active:
                    lam_new, ginfo = _calibrate_d7b_anchor_grad_ratio(raw_model, batch_gpu, sched)
                    ginfo["step"] = step
                    grad_history.append(ginfo)
                    print(
                        f"[D7.B:{args.variant}] GradCalib @step={step}: reuse_g={ginfo['grad_norm_reuse']:.4f} "
                        f"anc_g={ginfo['grad_norm_anchor_raw']:.4f} -> lambda_anchor={lam_new:.4f}",
                        flush=True,
                    )
                    lambda_anchor_calib = lam_new
                    sched = get_e37_schedule(
                        step,
                        mode="lam_reuse",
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
                    clip_fut=batch_gpu["clip_fut"],
                    clip_neg=batch_gpu["clip_neg"],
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

                rs = out["reu_stats"]
                acc["tot"] += float(loss.detach().item())
                acc["lam"] += float(out["raw_lam"].detach().item())
                acc["reu"] += float(out["raw_reu"].detach().item())
                acc["reu_soft"] += float(rs["reuse_soft"].item())
                acc["reu_null"] += float(rs["reuse_null"].item())
                acc["reu_gain"] += float(rs["reuse_gain_over_null"].item())
                acc["reu_r2"] += float(rs["reuse_soft_r2"].item())
                acc["st_w"] += float(rs["same_task_w_frac"].item())
                acc["n_eff"] += float(rs["n_eff_neighbors"].item())
                acc["anc"] += float(out["raw_anc"].detach().item())
                acc["reg"] += float(out["raw_reg"].detach().item())
                acc_n += 1

                if (step % args.log_every == 0) and (step not in eval_steps):
                    dt = max(time.monotonic() - t_win, 1e-6)
                    ips = acc_n / dt
                    print(
                        f"[D7.B:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s) "
                        f"tot={acc['tot']/acc_n:.4f} lam={acc['lam']/acc_n:.4f} "
                        f"reu={acc['reu']/acc_n:.4f} gain={acc['reu_gain']/acc_n:+.4f} "
                        f"r2={acc['reu_r2']/acc_n:.3f} neff={acc['n_eff']/acc_n:.2f} "
                        f"sT_w={acc['st_w']/acc_n:.3f} anc={acc['anc']/acc_n:.4f} "
                        f"lr={lr_scheduler.get_last_lr()[0]:.2e} ({time.monotonic()-t_start:.0f}s)",
                        flush=True,
                    )

                if step in eval_steps:
                    train_sec = time.monotonic() - t_win
                    ips = acc_n / max(train_sec, 1e-6)
                    backup = [p.detach().clone() for p in trainable_params]
                    ema.copy_to(trainable_params)

                    val_m = evaluate_d7b_validation(raw_model, sampler.val_packs, device)
                    peak_gb = (
                        torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
                    )
                    rec_h = {
                        "step": step,
                        "stage": sched.stage,
                        "elapsed_sec": round(time.monotonic() - t_start, 1),
                        "it_per_sec": round(ips, 2),
                        "step_ms": round(1000.0 / max(ips, 1e-6), 2),
                        "peak_vram_gib": round(peak_gb, 2),
                        "train_avg": {k: round(acc[k] / max(acc_n, 1), 5) for k in acc_keys},
                        "lambda_anchor_calib": round(lambda_anchor_calib, 5),
                        "val": val_m,
                    }
                    history.append(rec_h)

                    gop = val_m["pooled_z_op"]
                    gctx = val_m["pooled_z_ctx"]
                    gcos_s = (
                        f" gCos={val_m['mean_adj_group_cos_op']:.3f} ordDrop={val_m['mean_order_reversal_drop_r2']:+.3f}"
                        if G > 1
                        else ""
                    )
                    print(
                        f"[D7.B Val:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s, {rec_h['step_ms']:.1f}ms) "
                        f"z_op(eRank={gop['erank_tok']}, std={gop['std_mean']}, aniso={gop['aniso']}) "
                        f"z_ctx(eRank={gctx['erank_tok']}) | "
                        f"r2(soft/self/null/shuf)={val_m['mean_reuse_soft_r2']:.3f}/{val_m['mean_reuse_self_r2']:.3f}/"
                        f"{val_m['mean_reuse_null_r2']:.3f}/{val_m['mean_reuse_shuf_r2']:.3f} "
                        f"gain={val_m['mean_reuse_gain_over_null']:+.4f} shufDrop={val_m['mean_donor_shuffle_drop_r2']:+.3f} "
                        f"neff={val_m['mean_n_eff_neighbors']:.2f}{gcos_s} VRAM={peak_gb:.1f}GiB",
                        flush=True,
                    )

                    if step == stop_step:
                        _save_d3_encoder_ema(raw_model, config, step, val_m, run_dir / "encoder_ema.pt")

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

                    atomic_write_json(
                        {
                            "config": config,
                            "peak_vram_gib": round(peak_gb, 2),
                            "elapsed_sec": round(time.monotonic() - t_start, 1),
                            "mean_it_per_sec": round(float(np.mean([h["it_per_sec"] for h in history])), 2),
                            "mean_step_ms": round(float(np.mean([h["step_ms"] for h in history])), 2),
                            "grad_calib_history": grad_history,
                            "history": history,
                        },
                        run_dir / "metrics.json",
                    )
                    acc = {k: 0.0 for k in acc_keys}
                    acc_n = 0
                    t_win = time.monotonic()

            if not args.skip_export:
                if owns_pool:
                    del sampler, feats
                else:
                    del sampler
                del raw_model, optimizer, ema
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                enc_eval, _ = load_frozen_d7b_encoder(run_dir / "encoder_ema.pt", device=device)
                exp_info = export_d7b_frozen_chunk_cache(
                    enc_eval,
                    run_dir / "chunk_cache_32x768.pt",
                    device,
                    p4x4_cache_dir=args.p4x4_cache_dir,
                    s4_cache_dir=args.s4_cache_dir,
                )
                m_path = run_dir / "metrics.json"
                m_data = json.loads(m_path.read_text())
                m_data["export_info"] = exp_info
                atomic_write_json(m_data, m_path)
                done_flag = D7B_LOG_DIR / f"pretrain_{args.variant}.done"
                done_flag.write_text(f"done step={stop_step}\n")
    finally:
        if prefetch_ex is not None:
            prefetch_ex.shutdown(wait=False)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="D7.B Pretrainer (4K->16K from D2 Stage-1 Bootstrap)")
    p.add_argument("--variant", type=str, required=True, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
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
    p.add_argument("--resume-full", action="store_true")
    p.add_argument("--skip-export", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    train_variant_core(parse_args())
