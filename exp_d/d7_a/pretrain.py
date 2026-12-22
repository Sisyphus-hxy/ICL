#!/usr/bin/env python3
"""D7.A Pretrainer: Historical Context Window Expansion (`W=1, W=2`) on Locked D3-CellReuse Base.

Loads shared D2 Stage-1 4K Bootstrap (`exp_d/d2/outputs/pretrain/stage1_shared/seed42/stage1_4000.pt`,
frozen Anchor E0 sha=`7da3f4dfc0de06bb`, `target_y_rms=0.725292`) and trains `4,000 -> 16,000` steps
(`B=256`, random sampling, Global Cell Router `K=16`, `K_act=8`, `bg_floor=0.05`, zero interaction loss,
zero stage/GT supervision) with PyTorch 2.8 cuDNN FlashAttention (`SDPBackend.CUDNN_ATTENTION`).

Variants:
  - `d7a_w1` : W=1 (prev 16 + curr 16 orig frames = 8 s4-frames, 1.6s)
  - `d7a_w2` : W=2 (prev 32 + curr 16 orig frames = 12 s4-frames, 2.4s)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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

from exp_d.d2.model import D2BehaviorModel, module_sha256
from exp_d.d2.pretrain import _compute_token_geom
from exp_d.d3.model import compute_self_supervised_saliency
from exp_d.d3.pretrain import _save_d3_encoder_ema, _save_full_ckpt, export_frozen_chunk_cache

from exp_d.d7_a import (
    ANCHOR_GRAD_RATIO_TARGET,
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    CHUNK_FRAMES_S4,
    D2_STAGE1_CKPT,
    DEFAULT_SEED,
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
from exp_d.d7_a.data import D7AP4x4DataPool
from exp_d.d7_a.model import (
    D7ABehaviorModel,
    apply_masked_history,
    load_frozen_d7a_encoder,
)


def load_d2_stage1_into_d7a(
    raw_model: D7ABehaviorModel,
    trainable_params: List[nn.Parameter],
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    stage1_ckpt: Path,
    device: torch.device,
) -> Tuple[int, float, str]:
    """Load D2 Stage-1 4K Bootstrap into D7ABehaviorModel, preserving Stage-1 embeddings in current 4 slots."""
    assert stage1_ckpt.is_file(), f"Missing D2 Stage-1 ckpt: {stage1_ckpt}"
    pl = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    src_sd = pl["model"]

    # Exclude D2 chunk reuse_module.* and temporal_pos_emb (which expands from 4 -> 4*(W+1))
    skip_exact = {"local_encoder.temporal_pos_emb", "local_encoder_ema.temporal_pos_emb"}
    filtered_sd = {
        k: v for k, v in src_sd.items() if (not k.startswith("reuse_module.")) and (k not in skip_exact)
    }
    incomp = raw_model.load_state_dict(filtered_sd, strict=False)
    for k in incomp.missing_keys:
        assert k.startswith("reuse_module.") or k in skip_exact, (
            f"Unexpected missing key loading Stage-1 into D7.A: {k}"
        )
    assert not incomp.unexpected_keys, f"Unexpected keys loading Stage-1 into D7.A: {incomp.unexpected_keys}"

    # Align Stage-1 4-frame temporal_pos_emb into the LAST 4 (current-chunk) slots;
    # keep newly added history slots [:4*W] at N(0, 0.02) and sync EMA twin.
    with torch.no_grad():
        src_tp = src_sd["local_encoder.temporal_pos_emb"].to(
            device=raw_model.local_encoder.temporal_pos_emb.device,
            dtype=raw_model.local_encoder.temporal_pos_emb.dtype,
        )
        src_tp_ema = src_sd["local_encoder_ema.temporal_pos_emb"].to(
            device=raw_model.local_encoder_ema.temporal_pos_emb.device,
            dtype=raw_model.local_encoder_ema.temporal_pos_emb.dtype,
        )
        assert src_tp.shape[1] == CHUNK_FRAMES_S4
        raw_model.local_encoder.temporal_pos_emb[:, -CHUNK_FRAMES_S4:].copy_(src_tp)
        raw_model.local_encoder_ema.temporal_pos_emb.copy_(raw_model.local_encoder.temporal_pos_emb)
        raw_model.local_encoder_ema.temporal_pos_emb[:, -CHUNK_FRAMES_S4:].copy_(src_tp_ema)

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

    d7a_names = [n for n, p in raw_model.named_parameters() if p.requires_grad]
    assert len(d7a_names) == len(trainable_params)
    for idx, (name, p) in enumerate(zip(d7a_names, trainable_params)):
        if name.startswith("reuse_module."):
            continue
        if name == "local_encoder.temporal_pos_emb":
            # Initialize EMA shadow: history slots from fresh init, current 4 slots from Stage-1 EMA shadow.
            # Keep AdamW state fresh for temporal_pos_emb (6K params) so new history slots have proper bias correction.
            with torch.no_grad():
                ema.shadow_params[idx].copy_(p.data)
                ema.shadow_params[idx][:, -CHUNK_FRAMES_S4:].copy_(
                    d2_ema_by_name[name].to(device=device, dtype=p.dtype)
                )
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


def _calibrate_d7a_anchor_grad_ratio(
    raw_model: D7ABehaviorModel,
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
        pad_fut=batch_gpu["pad_fut"],
        clip_neg=batch_gpu["clip_neg"],
        pad_neg=batch_gpu["pad_neg"],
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
def evaluate_d7a_validation(
    raw_model: D7ABehaviorModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
    *,
    mask_history: bool = False,
    return_latents: bool = False,
) -> Dict[str, Any]:
    """Evaluate val geometry, Reuse Soft/Top1/Null/Self/Shuffle R², Gain > Null, and Shuffle Drop."""
    raw_model.eval()
    per_bm: Dict[str, Any] = {}
    all_zop: List[torch.Tensor] = []
    all_zctx: List[torch.Tensor] = []
    saved_latents: Dict[str, Dict[str, torch.Tensor]] = {}
    shuf_rng = torch.Generator(device=device)
    shuf_rng.manual_seed(6042)

    for bm, pack in val_packs.items():
        cc = pack["clip_curr"].to(device).float()
        pc = pack["pad_curr"].to(device)
        cf = pack["clip_fut"].to(device).float()
        ep = pack["ep_ids"].to(device)
        tid = pack["task_ids"].to(device)
        N = cc.shape[0]

        if mask_history and raw_model.history_chunks > 0:
            cc_in, pc_in = apply_masked_history(cc, pc, raw_model.history_chunks, CHUNK_FRAMES_S4)
        else:
            cc_in, pc_in = cc, pc

        zctx_l, zop_l, ctx_l, tgt_l = [], [], [], []
        for s in range(0, N, 128):
            e = min(s + 128, N)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_raw = raw_model.encode_local_behavior(cc_in[s:e], pc_in[s:e])
            zctx_l.append(raw_model.extract_z_ctx(b_raw).float())
            zop_l.append(raw_model.extract_z_op(b_raw).float())
            # Frozen Anchor E0 strictly sees current 4 frames and future 4 frames
            anc_b = raw_model.encode_e38b_anchor_signals(cc[s:e, -CHUNK_FRAMES_S4:], None, cf[s:e], None)
            ctx_l.append(anc_b["ctx_reuse"])
            tgt_l.append(anc_b["tgt_reuse"])

        Z_ctx = torch.cat(zctx_l, dim=0)
        Z_op = torch.cat(zop_l, dim=0)
        CTX = torch.cat(ctx_l, dim=0)
        TGT = torch.cat(tgt_l, dim=0)

        if return_latents:
            saved_latents[bm] = {"z_ctx": Z_ctx.cpu(), "z_op": Z_op.cpu()}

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

        W, _, _, _, top1_idx = raw_model.reuse_module.compute_relation_weights(
            zr, zr, cell_id, cell_id, ep_c, ep_c
        )
        z_soft = W @ zr
        z_t1 = zr[top1_idx]
        perm = torch.randperm(zr.shape[0], generator=shuf_rng, device=device)
        z_shuf = W @ zr[perm]

        pred_soft = raw_model.reuse_module.forward_pred(ctx_c, z_soft, cell_id, None)
        pred_t1 = raw_model.reuse_module.forward_pred(ctx_c, z_t1, cell_id, None)
        pred_null = raw_model.reuse_module.forward_pred(ctx_c, torch.zeros_like(zr), cell_id, None)
        pred_self = raw_model.reuse_module.forward_pred(ctx_c, zr, cell_id, None)
        pred_shuf = raw_model.reuse_module.forward_pred(ctx_c, z_shuf, cell_id, None)

        var_t = (tgt_c - tgt_c.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
        soft_r2 = float(1.0 - (pred_soft - tgt_c).square().mean().item() / var_t.item())
        t1_r2 = float(1.0 - (pred_t1 - tgt_c).square().mean().item() / var_t.item())
        null_r2 = float(1.0 - (pred_null - tgt_c).square().mean().item() / var_t.item())
        self_r2 = float(1.0 - (pred_self - tgt_c).square().mean().item() / var_t.item())
        shuf_r2 = float(1.0 - (pred_shuf - tgt_c).square().mean().item() / var_t.item())

        l_soft = float(raw_model.reuse_module.per_cell_pred_loss(pred_soft, tgt_c).mean().item())
        l_null = float(raw_model.reuse_module.per_cell_pred_loss(pred_null, tgt_c).mean().item())
        l_shuf = float(raw_model.reuse_module.per_cell_pred_loss(pred_shuf, tgt_c).mean().item())
        st_mat = (tid_c[:, None] == tid_c[None, :]).float()
        same_task_w = float((W * st_mat).sum(dim=-1).mean().item())
        cross_pos_t1 = float(((cell_id % 16) != (cell_id[top1_idx] % 16)).float().mean().item())
        same_cam_t1 = float(((cell_id // 16) == (cell_id[top1_idx] // 16)).float().mean().item())

        per_bm[bm] = {
            "z_op": _compute_token_geom(Z_op),
            "z_ctx": _compute_token_geom(Z_ctx),
            "reuse_soft_r2": round(soft_r2, 4),
            "reuse_top1_r2": round(t1_r2, 4),
            "reuse_null_r2": round(null_r2, 4),
            "reuse_self_r2": round(self_r2, 4),
            "reuse_shuf_r2": round(shuf_r2, 4),
            "reuse_soft_loss": round(l_soft, 5),
            "reuse_null_loss": round(l_null, 5),
            "reuse_shuf_loss": round(l_shuf, 5),
            "reuse_gain_over_null": round(l_null - l_soft, 5),
            "donor_shuffle_drop_r2": round(soft_r2 - shuf_r2, 4),
            "donor_shuffle_gain_over_null": round(l_null - l_shuf, 5),
            "val_same_task_w_frac": round(same_task_w, 4),
            "cross_pos_top1_frac": round(cross_pos_t1, 4),
            "same_cam_top1_frac": round(same_cam_t1, 4),
        }
        all_zop.append(Z_op)
        all_zctx.append(Z_ctx)

    bms = list(val_packs.keys())
    out: Dict[str, Any] = {
        "mask_history": bool(mask_history),
        "per_benchmark": per_bm,
        "pooled_z_op": _compute_token_geom(torch.cat(all_zop, dim=0)),
        "pooled_z_ctx": _compute_token_geom(torch.cat(all_zctx, dim=0)),
        "mean_reuse_soft_r2": round(float(np.mean([per_bm[b]["reuse_soft_r2"] for b in bms])), 4),
        "mean_reuse_top1_r2": round(float(np.mean([per_bm[b]["reuse_top1_r2"] for b in bms])), 4),
        "mean_reuse_null_r2": round(float(np.mean([per_bm[b]["reuse_null_r2"] for b in bms])), 4),
        "mean_reuse_self_r2": round(float(np.mean([per_bm[b]["reuse_self_r2"] for b in bms])), 4),
        "mean_reuse_shuf_r2": round(float(np.mean([per_bm[b]["reuse_shuf_r2"] for b in bms])), 4),
        "mean_reuse_gain_over_null": round(
            float(np.mean([per_bm[b]["reuse_gain_over_null"] for b in bms])), 5
        ),
        "mean_donor_shuffle_drop_r2": round(
            float(np.mean([per_bm[b]["donor_shuffle_drop_r2"] for b in bms])), 4
        ),
    }
    if return_latents:
        out["_latents"] = saved_latents
    return out


@torch.inference_mode()
def evaluate_real_vs_masked_val(
    raw_model: D7ABehaviorModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    """Run paired real-history vs masked-history validation + representation shift on samples with real history."""
    real_m = evaluate_d7a_validation(raw_model, val_packs, device, mask_history=False, return_latents=True)
    mask_m = evaluate_d7a_validation(raw_model, val_packs, device, mask_history=True, return_latents=True)

    lat_r = real_m.pop("_latents")
    lat_m = mask_m.pop("_latents")

    shift_by_bm: Dict[str, Any] = {}
    for bm, pack in val_packs.items():
        has_hist = (pack["k_curr"] > 0).numpy()
        bm_s: Dict[str, Any] = {"n_total": int(len(has_hist)), "n_with_hist": int(has_hist.sum())}
        if has_hist.any():
            for key in ("z_op", "z_ctx"):
                zr = lat_r[bm][key][has_hist].float().flatten(1)
                zm = lat_m[bm][key][has_hist].float().flatten(1)
                cos = F.cosine_similarity(zr, zm, dim=-1, eps=1e-6).mean().item()
                rel_l2 = ((zr - zm).norm(dim=-1) / zr.norm(dim=-1).clamp_min(1e-6)).mean().item()
                bm_s[f"{key}_cos_real_vs_masked"] = round(float(cos), 4)
                bm_s[f"{key}_rel_l2_real_vs_masked"] = round(float(rel_l2), 4)
        shift_by_bm[bm] = bm_s

    delta = {
        "delta_soft_r2": round(real_m["mean_reuse_soft_r2"] - mask_m["mean_reuse_soft_r2"], 4),
        "delta_top1_r2": round(real_m["mean_reuse_top1_r2"] - mask_m["mean_reuse_top1_r2"], 4),
        "delta_self_r2": round(real_m["mean_reuse_self_r2"] - mask_m["mean_reuse_self_r2"], 4),
        "delta_gain_over_null": round(
            real_m["mean_reuse_gain_over_null"] - mask_m["mean_reuse_gain_over_null"], 5
        ),
        "delta_shuf_drop_r2": round(
            real_m["mean_donor_shuffle_drop_r2"] - mask_m["mean_donor_shuffle_drop_r2"], 4
        ),
        "delta_erank_tok": round(
            real_m["pooled_z_op"]["erank_tok"] - mask_m["pooled_z_op"]["erank_tok"], 2
        ),
    }
    return {
        "real_hist": real_m,
        "masked_hist": mask_m,
        "real_minus_masked": delta,
        "repr_shift_on_samples_with_hist": shift_by_bm,
    }


def train_variant(args: argparse.Namespace) -> None:
    ensure_dirs()
    spec = VARIANT_SPECS[args.variant]
    history_chunks = int(spec["history_chunks"])
    window_frames_s4 = int(spec["window_frames_s4"])
    top_k_donors = int(spec["top_k_donors"])
    top_k_active_cells = int(spec["top_k_active_cells"])

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    storage_dev = "cuda:0" if (args.gpu_resident and device.type == "cuda") else "cpu"
    pool = D7AP4x4DataPool(
        history_chunks=history_chunks,
        p4x4_cache_dir=args.p4x4_cache_dir,
        s4_cache_dir=args.s4_cache_dir,
        share_memory=False,
        storage_device=storage_dev,
    )

    run_dir = variant_pretrain_dir(args.variant, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    raw_model = D7ABehaviorModel(
        history_chunks=history_chunks,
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

    start_step, lambda_anchor_calib, anchor_sha = load_d2_stage1_into_d7a(
        raw_model, trainable_params, ema, optimizer, lr_scheduler, Path(args.stage1_ckpt), device
    )
    stop_step = min(int(args.stop_step), total_steps)

    # Exact same data stream & RNG as D3-CellReuse!
    seed_everything(args.seed + 2000)
    data_rng = np.random.default_rng(args.seed + 20000)

    enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
    tot_train_n = sum(p.numel() for p in trainable_params)

    config: Dict[str, Any] = {
        "experiment": "d7a_historical_context_window",
        "variant": str(args.variant),
        "label": spec["label"],
        "history_chunks": history_chunks,
        "window_frames_s4": window_frames_s4,
        "window_sec": float(spec["window_sec"]),
        "st_tokens_per_chunk": window_frames_s4 * NUM_SPATIAL_TOKENS,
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
        "dynamic_input_enabled": False,
        "uses_clip_e0": False,
        "seed": int(args.seed),
        "start_step": start_step,
        "stop_step": stop_step,
        "total_steps": total_steps,
        "stage1_end": int(STAGE1_END),
        "stage2_end": int(STAGE2_END),
        "batch_size_global": int(PRETRAIN_BATCH_SIZE),
        "encoder_params": int(enc_params_n),
        "extra_temporal_pos_params": int(history_chunks * CHUNK_FRAMES_S4 * 768),
        "total_trainable_params": int(tot_train_n),
        "anchor_e0_sha256": anchor_sha,
        "target_y_rms": round(float(raw_model.target_y_rms.item()), 6),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "ema_decay": float(args.ema_decay),
        "gpu_resident": bool(args.gpu_resident),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[D7.A:{args.variant}/s{args.seed}] W={history_chunks} (L={window_frames_s4} s4-f, {spec['window_sec']}s, "
        f"{window_frames_s4*NUM_SPATIAL_TOKENS} ST-tok) | enc={enc_params_n/1e6:.3f}M (+{config['extra_temporal_pos_params']} params) "
        f"tot={tot_train_n/1e6:.3f}M | steps {start_step}->{stop_step}/{total_steps} | E0={anchor_sha} | "
        f"y_rms={config['target_y_rms']:.4f} | {config['device_name']}",
        flush=True,
    )

    is_gpu_pool = pool.storage_device.type == "cuda"

    def _prefetch_batch() -> Dict[str, torch.Tensor]:
        b = pool.gather_rank_batch("random", data_rng, rank=0, world_size=1)
        if device.type == "cuda" and (not is_gpu_pool):
            return {k: v.pin_memory() for k, v in b.items()}
        return b

    prefetch_ex = None if is_gpu_pool else ThreadPoolExecutor(max_workers=1)
    next_fut = None if is_gpu_pool else prefetch_ex.submit(_prefetch_batch)

    eval_steps = {stop_step}
    for st in range(args.eval_every, stop_step + 1, args.eval_every):
        if st > start_step:
            eval_steps.add(st)
    calib_steps = {start_step + 250, start_step + 1000, STAGE2_END + 500}

    acc_keys = ("tot", "lam", "reu", "reu_soft", "reu_null", "reu_gain", "reu_r2", "st_w", "anc", "reg")
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0
    history: List[Dict[str, Any]] = []
    grad_history: List[Dict[str, float]] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.monotonic()
    t_win = t_start

    # Outer SDPA allows cuDNN + Flash + Efficient (TemporalAnchorAggregator has L_q=1, which needs Efficient);
    # D7ASpatialBehaviorEncoder explicitly locks Stage A ST-Transformer onto SDPBackend.CUDNN_ATTENTION!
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
                        for k, v in pool.gather_rank_batch("random", data_rng, rank=0, world_size=1).items()
                    }
                else:
                    batch_cpu = next_fut.result()
                    if step < stop_step:
                        next_fut = prefetch_ex.submit(_prefetch_batch)
                    batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch_cpu.items()}

                if step in calib_steps and sched.reuse_active:
                    lam_new, ginfo = _calibrate_d7a_anchor_grad_ratio(raw_model, batch_gpu, sched)
                    ginfo["step"] = step
                    grad_history.append(ginfo)
                    print(
                        f"[D7.A:{args.variant}] GradCalib @step={step}: reuse_g={ginfo['grad_norm_reuse']:.4f} "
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
                    pad_curr=batch_gpu["pad_curr"],
                    clip_fut=batch_gpu["clip_fut"],
                    pad_fut=batch_gpu["pad_fut"],
                    clip_neg=batch_gpu["clip_neg"],
                    pad_neg=batch_gpu["pad_neg"],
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
                acc["anc"] += float(out["raw_anc"].detach().item())
                acc["reg"] += float(out["raw_reg"].detach().item())
                acc_n += 1

                if (step % args.log_every == 0) and (step not in eval_steps):
                    dt = max(time.monotonic() - t_win, 1e-6)
                    ips = acc_n / dt
                    print(
                        f"[D7.A:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s) "
                        f"tot={acc['tot']/acc_n:.4f} lam={acc['lam']/acc_n:.4f} "
                        f"reu={acc['reu']/acc_n:.4f} gain={acc['reu_gain']/acc_n:+.4f} "
                        f"r2={acc['reu_r2']/acc_n:.3f} sT_w={acc['st_w']/acc_n:.3f} "
                        f"anc={acc['anc']/acc_n:.4f} lr={lr_scheduler.get_last_lr()[0]:.2e} "
                        f"({time.monotonic()-t_start:.0f}s)",
                        flush=True,
                    )

                if step in eval_steps:
                    train_sec = time.monotonic() - t_win
                    ips = acc_n / max(train_sec, 1e-6)
                    backup = [p.detach().clone() for p in trainable_params]
                    ema.copy_to(trainable_params)

                    val_bundle = evaluate_real_vs_masked_val(raw_model, pool.val_packs, device)
                    val_m = val_bundle["real_hist"]
                    mask_m = val_bundle["masked_hist"]
                    d_hm = val_bundle["real_minus_masked"]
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
                        "val_masked_hist": mask_m,
                        "val_real_minus_masked": d_hm,
                        "val_repr_shift": val_bundle["repr_shift_on_samples_with_hist"],
                    }
                    history.append(rec_h)

                    gop = val_m["pooled_z_op"]
                    gctx = val_m["pooled_z_ctx"]
                    sh_co = val_bundle["repr_shift_on_samples_with_hist"]["combination"]
                    print(
                        f"[D7.A Val:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s, {rec_h['step_ms']:.1f}ms) "
                        f"z_op(eRank={gop['erank_tok']}, std={gop['std_mean']}, aniso={gop['aniso']}) "
                        f"z_ctx(eRank={gctx['erank_tok']}) | "
                        f"r2(soft/self/null/shuf)={val_m['mean_reuse_soft_r2']:.3f}/{val_m['mean_reuse_self_r2']:.3f}/"
                        f"{val_m['mean_reuse_null_r2']:.3f}/{val_m['mean_reuse_shuf_r2']:.3f} "
                        f"gain={val_m['mean_reuse_gain_over_null']:+.4f} shufDrop={val_m['mean_donor_shuffle_drop_r2']:+.3f} | "
                        f"real-mask(dSoft={d_hm['delta_soft_r2']:+.4f}, dSelf={d_hm['delta_self_r2']:+.4f}, "
                        f"dGain={d_hm['delta_gain_over_null']:+.4f}, cos_op={sh_co.get('z_op_cos_real_vs_masked', 0):.3f}) "
                        f"VRAM={peak_gb:.1f}GiB",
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
                # Release GPU-resident training pool before export to keep peak VRAM clean
                del pool
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                enc_eval, _ = load_frozen_d7a_encoder(run_dir / "encoder_ema.pt", device=device)
                exp_info = export_frozen_chunk_cache(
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
    finally:
        if prefetch_ex is not None:
            prefetch_ex.shutdown(wait=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="D7.A Pretrainer (4K->16K from D2 Stage-1 Bootstrap)")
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
    p.add_argument("--skip-export", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_variant(parse_args())
