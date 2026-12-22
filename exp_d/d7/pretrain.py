#!/usr/bin/env python3
"""D7 Pretrainer: Interaction-Aware Cross-Demonstration Reuse (`4K -> 16K` from D2 Stage-1 Bootstrap).

Strictly locked on `D3-CellReuse` (`active_cell_reuse=True, struct_code=False`, `B=256`, random
sampling, Global Cell Router `K=16`, `K_act=8`, `bg_floor=0.05`, Fixed Anchor `E0`, `W=0`,
1.25Hz, 32x768):
  - Arm A (`d7_self_int`)  : D3 + Self Interaction Prediction (aux self-supervision control;
                             ZERO interaction gradient to Router or cross-episode donors).
  - Arm B (`d7_cross_int`) : D3 + Cross-Demo Interaction Reuse (full D7: independent per-donor
                             interaction error weighted by Router probs `W_topk`, updating BOTH
                             original Router and Donor Encoder `z_op`).

Both arms share identical architecture (+0.52M pretraining-only `D7CellInteractionPredictor`,
discarded on export), identical stop-gradient normalized target `rel3x3_ssm_ref (56D)` with
identical calibrated `target_int_rms`, identical `lambda_int`, identical data stream & RNG.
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
from torch.nn.attention import SDPBackend, sdpa_kernel

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_write_json, seed_everything
from e37.pretrain import get_e37_schedule

from exp_d.d2.data import D2P4x4DataPool
from exp_d.d2.model import module_sha256
from exp_d.d2.pretrain import _compute_token_geom
from exp_d.d3.model import compute_self_supervised_saliency, load_frozen_d3_encoder
from exp_d.d3.pretrain import (
    _load_d2_stage1_into_d3,
    _save_d3_encoder_ema,
    _save_full_ckpt,
    export_frozen_chunk_cache,
)

from exp_d.d7 import (
    ANCHOR_GRAD_RATIO_TARGET,
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    D2_STAGE1_CKPT,
    DEFAULT_SEED,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    FULL_PRETRAIN_STEPS,
    LAMBDA_ANCHOR_INIT,
    LAMBDA_REG,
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
from exp_d.d7.model import D7BehaviorModel, INT_LOCAL_SIGMA, INT_TARGET_DIM, INT_TARGET_MODE


@torch.no_grad()
def _calibrate_target_int_rms(
    raw_model: D7BehaviorModel,
    pool: D2P4x4DataPool,
    device: torch.device,
    *,
    seed: int = 42,
    n_batches: int = 16,
) -> float:
    """Deterministically calibrate active-cell `target_int_rms` once before training (identical for Arm A & B)."""
    raw_model.eval()
    cal_rng = np.random.default_rng(seed + 7777)
    sq_sum, n_elem = 0.0, 0
    for _ in range(n_batches):
        b = pool.gather_rank_batch("random", cal_rng, rank=0, world_size=1)
        cc = b["clip_curr"].to(device, dtype=torch.float32, non_blocking=True)
        cf = b["clip_fut"].to(device, dtype=torch.float32, non_blocking=True)
        anc = raw_model.encode_e38b_anchor_signals(cc, None, cf, None)
        _, top_idx, _, _ = compute_self_supervised_saliency(
            anc["tgt_reuse"], top_k=raw_model.top_k_active_cells, bg_floor=BG_SALIENCY_FLOOR
        )
        y32 = raw_model.compute_interaction_targets(cc, cf, normalize=False)
        B, K = top_idx.shape
        y_act = y32.gather(1, top_idx[..., None].expand(B, K, raw_model.int_out_dim))
        sq_sum += float(y_act.square().sum().item())
        n_elem += int(y_act.numel())
    rms = max((sq_sum / max(n_elem, 1)) ** 0.5, 1e-3)
    raw_model.target_int_rms.fill_(rms)
    return float(rms)


def _calibrate_d7_anchor_grad_ratio(
    raw_model: D7BehaviorModel,
    batch_gpu: Dict[str, torch.Tensor],
    sched: Any,
    lambda_int: float,
    *,
    target_ratio: float = ANCHOR_GRAD_RATIO_TARGET,
    min_lambda: float = 0.05,
    max_lambda: float = 4.0,
) -> Tuple[float, Dict[str, float]]:
    """Calibrate Anchor grad ratio against total Reuse+Interaction gradient and audit auxiliary grad scale."""
    raw_model.train()
    raw_model.state_encoder_ema.eval()
    raw_model.local_encoder_ema.eval()
    raw_model.anchor_encoder.eval()
    enc_params = [p for p in raw_model.local_encoder.parameters() if p.requires_grad]
    rtr_params = (
        list(raw_model.reuse_module.q_proj.parameters())
        + list(raw_model.reuse_module.k_proj.parameters())
        + list(raw_model.reuse_module.cam_emb.parameters())
        + [raw_model.reuse_module.log_temp]
    )

    w_int_eff = float(lambda_int) * float(sched.w_reuse)
    out = raw_model(
        clip_curr=batch_gpu["clip_curr"],
        pad_curr=None,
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
        w_int=w_int_eff,
        use_ddp_gather=False,
    )
    g_reu_e = torch.autograd.grad(out["weighted_reu"], enc_params, retain_graph=True, allow_unused=True)
    g_int_e = torch.autograd.grad(out["weighted_int"], enc_params, retain_graph=True, allow_unused=True)
    g_tot_e = torch.autograd.grad(
        out["weighted_reu"] + out["weighted_int"], enc_params, retain_graph=True, allow_unused=True
    )
    g_reu_r = torch.autograd.grad(out["weighted_reu"], rtr_params, retain_graph=True, allow_unused=True)
    g_int_r = torch.autograd.grad(out["weighted_int"], rtr_params, retain_graph=True, allow_unused=True)
    g_anc = torch.autograd.grad(out["raw_anc"], enc_params, retain_graph=False, allow_unused=True)

    def _gn(gs) -> float:
        return math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in gs if g is not None))

    n_reu_e = _gn(g_reu_e)
    n_int_e = _gn(g_int_e)
    n_tot_e = _gn(g_tot_e)
    n_reu_r = _gn(g_reu_r)
    n_int_r = _gn(g_int_r)
    n_anc = _gn(g_anc)

    if n_anc > 1e-8 and n_tot_e > 1e-8:
        lam_new = float(np.clip(target_ratio * n_tot_e / n_anc, min_lambda, max_lambda))
    else:
        lam_new = LAMBDA_ANCHOR_INIT
    raw_model.zero_grad(set_to_none=True)
    return lam_new, {
        "grad_norm_reuse_enc": round(n_reu_e, 5),
        "grad_norm_int_enc": round(n_int_e, 5),
        "grad_ratio_int_over_reuse_enc": round(n_int_e / max(n_reu_e, 1e-8), 4),
        "grad_norm_reuse_rtr": round(n_reu_r, 5),
        "grad_norm_int_rtr": round(n_int_r, 5),
        "grad_ratio_int_over_reuse_rtr": round(n_int_r / max(n_reu_r, 1e-8), 4),
        "grad_norm_anchor_raw": round(n_anc, 5),
        "calibrated_lambda_anchor": round(lam_new, 5),
    }


@torch.inference_mode()
def evaluate_d7_validation(
    raw_model: D7BehaviorModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate val geometry, original Reuse R²/Gain/Shuffle, AND Interaction Predictor Donor Necessity."""
    raw_model.eval()
    per_bm: Dict[str, Any] = {}
    all_zop: List[torch.Tensor] = []
    all_zctx: List[torch.Tensor] = []
    shuf_rng = torch.Generator(device=device)
    shuf_rng.manual_seed(7042)

    for bm, pack in val_packs.items():
        cc = pack["clip_curr"].to(device).float()
        cf = pack["clip_fut"].to(device).float()
        ep = pack["ep_ids"].to(device)
        tid = pack["task_ids"].to(device)
        N = cc.shape[0]

        zctx_l, zop_l, ctx_l, tgt_l, yint_l = [], [], [], [], []
        for s in range(0, N, 128):
            e = min(s + 128, N)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_raw = raw_model.encode_local_behavior(cc[s:e])
            zctx_l.append(raw_model.extract_z_ctx(b_raw).float())
            zop_l.append(raw_model.extract_z_op(b_raw).float())
            anc_b = raw_model.encode_e38b_anchor_signals(cc[s:e], None, cf[s:e], None)
            ctx_l.append(anc_b["ctx_reuse"])
            tgt_l.append(anc_b["tgt_reuse"])
            yint_l.append(raw_model.compute_interaction_targets(cc[s:e], cf[s:e], normalize=True))

        Z_ctx = torch.cat(zctx_l, dim=0)
        Z_op = torch.cat(zop_l, dim=0)
        CTX = torch.cat(ctx_l, dim=0)
        TGT = torch.cat(tgt_l, dim=0)
        YINT = torch.cat(yint_l, dim=0)

        gate, top_idx, _, _ = compute_self_supervised_saliency(
            TGT, top_k=raw_model.top_k_active_cells, bg_floor=BG_SALIENCY_FLOOR
        )
        K_act = top_idx.shape[1]
        zr = (Z_op * gate.unsqueeze(-1)).gather(
            1, top_idx[..., None].expand(N, K_act, OP_DIM)
        ).reshape(N * K_act, OP_DIM)
        ctx_c = CTX.gather(1, top_idx[..., None].expand(N, K_act, OP_DIM)).reshape(N * K_act, OP_DIM)
        ctx_cam_c = raw_model.extract_ctx_cam_for_cells(CTX, top_idx)
        tgt_c = TGT.gather(1, top_idx[..., None].expand(N, K_act, OP_DIM)).reshape(N * K_act, OP_DIM)
        yint_c = YINT.gather(1, top_idx[..., None].expand(N, K_act, raw_model.int_out_dim)).reshape(
            N * K_act, raw_model.int_out_dim
        )
        cell_id = top_idx.reshape(N * K_act)
        ep_c = ep[:, None].expand(N, K_act).reshape(N * K_act)
        tid_c = tid[:, None].expand(N, K_act).reshape(N * K_act)

        W, _, _, _, top1_idx, topk_idx, W_topk = raw_model.reuse_module.compute_relation_weights_with_topk(
            zr, zr, cell_id, cell_id, ep_c, ep_c
        )
        # ---- 1. Original D3 Dynamic Reuse metrics ----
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

        # ---- 2. D7 Interaction Predictor & Donor Necessity metrics ----
        ip = raw_model.reuse_module.interaction_pred
        pred_int_k = ip.forward_per_donor_candidates(ctx_c, ctx_cam_c, zr, topk_idx, cell_id)  # (N*8, K, 56)
        err_int_k = raw_model.reuse_module.per_cell_int_loss(
            pred_int_k, yint_c.unsqueeze(1).expand_as(pred_int_k)
        )
        l_int_cross = float((W_topk * err_int_k).sum(dim=-1).mean().item())
        l_int_top1 = float(err_int_k[:, 0].mean().item())

        pred_int_self = ip(ctx_c, ctx_cam_c, zr, cell_id)
        pred_int_null = ip(ctx_c, ctx_cam_c, torch.zeros_like(zr), cell_id)
        pred_int_shuf = ip(ctx_c, ctx_cam_c, zr[perm], cell_id)
        l_int_self = float(raw_model.reuse_module.per_cell_int_loss(pred_int_self, yint_c).mean().item())
        l_int_null = float(raw_model.reuse_module.per_cell_int_loss(pred_int_null, yint_c).mean().item())
        l_int_shuf = float(raw_model.reuse_module.per_cell_int_loss(pred_int_shuf, yint_c).mean().item())

        var_i = (yint_c - yint_c.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
        mse_int_k = (pred_int_k - yint_c.unsqueeze(1)).square().mean(dim=-1)
        int_cross_r2 = float(1.0 - (W_topk * mse_int_k).sum(dim=-1).mean().item() / var_i.item())
        int_t1_r2 = float(1.0 - mse_int_k[:, 0].mean().item() / var_i.item())
        int_self_r2 = float(1.0 - (pred_int_self - yint_c).square().mean().item() / var_i.item())
        int_null_r2 = float(1.0 - (pred_int_null - yint_c).square().mean().item() / var_i.item())
        int_shuf_r2 = float(1.0 - (pred_int_shuf - yint_c).square().mean().item() / var_i.item())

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
            "int_cross_r2": round(int_cross_r2, 4),
            "int_top1_r2": round(int_t1_r2, 4),
            "int_self_r2": round(int_self_r2, 4),
            "int_null_r2": round(int_null_r2, 4),
            "int_shuf_r2": round(int_shuf_r2, 4),
            "int_cross_loss": round(l_int_cross, 5),
            "int_top1_loss": round(l_int_top1, 5),
            "int_self_loss": round(l_int_self, 5),
            "int_null_loss": round(l_int_null, 5),
            "int_shuf_loss": round(l_int_shuf, 5),
            "int_cross_gain_over_null": round(l_int_null - l_int_cross, 5),
            "int_self_gain_over_null": round(l_int_null - l_int_self, 5),
            "int_shuf_drop_cross_r2": round(int_cross_r2 - int_shuf_r2, 4),
            "int_shuf_drop_self_r2": round(int_self_r2 - int_shuf_r2, 4),
            "val_same_task_w_frac": round(same_task_w, 4),
            "cross_pos_top1_frac": round(cross_pos_t1, 4),
            "same_cam_top1_frac": round(same_cam_t1, 4),
        }
        all_zop.append(Z_op)
        all_zctx.append(Z_ctx)

    bms = list(val_packs.keys())
    return {
        "per_benchmark": per_bm,
        "pooled_z_op": _compute_token_geom(torch.cat(all_zop, dim=0)),
        "pooled_z_ctx": _compute_token_geom(torch.cat(all_zctx, dim=0)),
        "mean_reuse_soft_r2": round(float(np.mean([per_bm[b]["reuse_soft_r2"] for b in bms])), 4),
        "mean_reuse_null_r2": round(float(np.mean([per_bm[b]["reuse_null_r2"] for b in bms])), 4),
        "mean_reuse_self_r2": round(float(np.mean([per_bm[b]["reuse_self_r2"] for b in bms])), 4),
        "mean_reuse_shuf_r2": round(float(np.mean([per_bm[b]["reuse_shuf_r2"] for b in bms])), 4),
        "mean_reuse_gain_over_null": round(float(np.mean([per_bm[b]["reuse_gain_over_null"] for b in bms])), 5),
        "mean_donor_shuffle_drop_r2": round(float(np.mean([per_bm[b]["donor_shuffle_drop_r2"] for b in bms])), 4),
        "mean_int_cross_r2": round(float(np.mean([per_bm[b]["int_cross_r2"] for b in bms])), 4),
        "mean_int_self_r2": round(float(np.mean([per_bm[b]["int_self_r2"] for b in bms])), 4),
        "mean_int_null_r2": round(float(np.mean([per_bm[b]["int_null_r2"] for b in bms])), 4),
        "mean_int_shuf_r2": round(float(np.mean([per_bm[b]["int_shuf_r2"] for b in bms])), 4),
        "mean_int_cross_gain_over_null": round(float(np.mean([per_bm[b]["int_cross_gain_over_null"] for b in bms])), 5),
        "mean_int_self_gain_over_null": round(float(np.mean([per_bm[b]["int_self_gain_over_null"] for b in bms])), 5),
        "mean_int_shuf_drop_cross_r2": round(float(np.mean([per_bm[b]["int_shuf_drop_cross_r2"] for b in bms])), 4),
    }


def train_variant(args: argparse.Namespace) -> None:
    ensure_dirs()
    spec = VARIANT_SPECS[args.variant]
    int_mode = str(spec["int_mode"])
    top_k_donors = int(spec["top_k_donors"])
    top_k_active_cells = int(spec["top_k_active_cells"])
    lambda_int = float(args.lambda_int)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    storage_dev = "cuda:0" if (args.gpu_resident and device.type == "cuda") else "cpu"
    pool = D2P4x4DataPool(
        p4x4_cache_dir=args.p4x4_cache_dir,
        s4_cache_dir=args.s4_cache_dir,
        share_memory=False,
        storage_device=storage_dev,
    )

    run_dir = variant_pretrain_dir(args.variant, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    raw_model = D7BehaviorModel(
        int_mode=int_mode,
        int_target_mode=INT_TARGET_MODE,
        int_out_dim=INT_TARGET_DIM,
        int_hidden_dim=256,
        int_local_sigma=INT_LOCAL_SIGMA,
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

    start_step, lambda_anchor_calib, anchor_sha = _load_d2_stage1_into_d3(
        raw_model, trainable_params, ema, optimizer, lr_scheduler, Path(args.stage1_ckpt), device
    )
    target_int_rms = _calibrate_target_int_rms(raw_model, pool, device, seed=args.seed, n_batches=16)
    stop_step = min(int(args.stop_step), total_steps)

    # Exact same data stream & RNG as D3-CellReuse / D6!
    seed_everything(args.seed + 2000)
    data_rng = np.random.default_rng(args.seed + 20000)

    enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
    int_params_n = sum(p.numel() for p in raw_model.reuse_module.interaction_pred.parameters())
    tot_train_n = sum(p.numel() for p in trainable_params)

    config: Dict[str, Any] = {
        "experiment": "d7_interaction_aware_reuse",
        "variant": str(args.variant),
        "label": spec["label"],
        "int_mode": int_mode,
        "int_target_mode": INT_TARGET_MODE,
        "int_out_dim": INT_TARGET_DIM,
        "int_local_sigma": float(INT_LOCAL_SIGMA),
        "lambda_int": float(lambda_int),
        "target_int_rms": round(float(target_int_rms), 6),
        "active_cell_reuse": True,
        "struct_code": False,
        "top_k_active_cells": top_k_active_cells,
        "bg_floor": float(BG_SALIENCY_FLOOR),
        "sampling": "random",
        "top_k_donors": top_k_donors,
        "global_router_only": True,
        "hard_task_mask": False,
        "metric_loss_enabled": False,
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
        "interaction_pred_params": int(int_params_n),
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
        f"[D7:{args.variant}/s{args.seed}] int_mode={int_mode} λ_int={lambda_int} int_rms={target_int_rms:.5f} | "
        f"enc={enc_params_n/1e6:.2f}M int_head={int_params_n/1e6:.3f}M tot={tot_train_n/1e6:.2f}M | "
        f"steps {start_step}->{stop_step}/{total_steps} | E0={anchor_sha} | {config['device_name']}",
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
    calib_steps = {start_step + 250, start_step + 1000, STAGE2_END + 500, 12000}

    acc_keys = (
        "tot", "lam", "reu", "reu_soft", "reu_null", "reu_gain", "reu_r2",
        "int", "int_main", "int_null", "int_gain", "int_r2", "st_w", "anc", "reg",
    )
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0
    history: List[Dict[str, Any]] = []
    grad_history: List[Dict[str, float]] = []
    t_start = time.monotonic()
    t_win = t_start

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
                    lam_new, ginfo = _calibrate_d7_anchor_grad_ratio(raw_model, batch_gpu, sched, lambda_int)
                    ginfo["step"] = step
                    grad_history.append(ginfo)
                    print(
                        f"[D7:{args.variant}] GradCalib @step={step}: "
                        f"enc(int/reu)={ginfo['grad_ratio_int_over_reuse_enc']:.3f} "
                        f"rtr(int/reu)={ginfo['grad_ratio_int_over_reuse_rtr']:.3f} "
                        f"anc_g={ginfo['grad_norm_anchor_raw']:.4f} -> lambda_anchor={lam_new:.4f}",
                        flush=True,
                    )
                    if step <= STAGE2_END + 500:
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

                w_int_eff = float(lambda_int) * float(sched.w_reuse) if sched.reuse_active else 0.0
                optimizer.zero_grad(set_to_none=True)
                out = raw_model(
                    clip_curr=batch_gpu["clip_curr"],
                    pad_curr=None,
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
                    w_int=w_int_eff,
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
                acc["int"] += float(out["raw_int"].detach().item())
                acc["int_main"] += float(rs["int_main"].item())
                acc["int_null"] += float(rs["int_null"].item())
                acc["int_gain"] += float(rs["int_gain_over_null"].item())
                acc["int_r2"] += float(rs["int_main_r2"].item())
                acc["st_w"] += float(rs["same_task_w_frac"].item())
                acc["anc"] += float(out["raw_anc"].detach().item())
                acc["reg"] += float(out["raw_reg"].detach().item())
                acc_n += 1

                if (step % args.log_every == 0) and (step not in eval_steps):
                    dt = max(time.monotonic() - t_win, 1e-6)
                    ips = acc_n / dt
                    print(
                        f"[D7:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s) "
                        f"tot={acc['tot']/acc_n:.4f} lam={acc['lam']/acc_n:.4f} "
                        f"reu={acc['reu']/acc_n:.4f} (gain={acc['reu_gain']/acc_n:+.4f}, r2={acc['reu_r2']/acc_n:.3f}) | "
                        f"int={acc['int']/acc_n:.4f} (gain={acc['int_gain']/acc_n:+.4f}, r2={acc['int_r2']/acc_n:.3f}) | "
                        f"anc={acc['anc']/acc_n:.4f} lr={lr_scheduler.get_last_lr()[0]:.2e} ({time.monotonic()-t_start:.0f}s)",
                        flush=True,
                    )

                if step in eval_steps:
                    train_sec = time.monotonic() - t_win
                    ips = acc_n / max(train_sec, 1e-6)
                    backup = [p.detach().clone() for p in trainable_params]
                    ema.copy_to(trainable_params)

                    val_m = evaluate_d7_validation(raw_model, pool.val_packs, device)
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
                    print(
                        f"[D7 Val:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s) "
                        f"z_op(eRank={gop['erank_tok']}, std={gop['std_mean']}, aniso={gop['aniso']}) "
                        f"z_ctx(eRank={gctx['erank_tok']}) | "
                        f"dyn_r2={val_m['mean_reuse_soft_r2']:.3f}(null={val_m['mean_reuse_null_r2']:.3f}, "
                        f"gain={val_m['mean_reuse_gain_over_null']:+.4f}, shufDrop={val_m['mean_donor_shuffle_drop_r2']:+.3f}) | "
                        f"int_r2(cross/self/null/shuf)={val_m['mean_int_cross_r2']:.3f}/{val_m['mean_int_self_r2']:.3f}/"
                        f"{val_m['mean_int_null_r2']:.3f}/{val_m['mean_int_shuf_r2']:.3f} "
                        f"(xGain={val_m['mean_int_cross_gain_over_null']:+.4f}, xDrop={val_m['mean_int_shuf_drop_cross_r2']:+.3f}) "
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
                        {"lambda_anchor_calib": lambda_anchor_calib, "target_int_rms": target_int_rms},
                        run_dir / "latest_full.pt",
                    )
                    cur_sha = module_sha256(raw_model.anchor_encoder)
                    assert cur_sha == anchor_sha, f"Anchor E0 drifted! {cur_sha} != {anchor_sha}"

                    atomic_write_json(
                        {
                            "config": config,
                            "peak_vram_gib": round(peak_gb, 2),
                            "elapsed_sec": round(time.monotonic() - t_start, 1),
                            "grad_calib_history": grad_history,
                            "history": history,
                        },
                        run_dir / "metrics.json",
                    )
                    acc = {k: 0.0 for k in acc_keys}
                    acc_n = 0
                    t_win = time.monotonic()

            if not args.skip_export:
                enc_eval, _ = load_frozen_d3_encoder(run_dir / "encoder_ema.pt", device=device)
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
    p = argparse.ArgumentParser(description="D7 Pretrainer (4K->16K from D2 Stage-1 Bootstrap)")
    p.add_argument("--variant", type=str, required=True, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--lambda-int", type=float, default=0.75)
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
