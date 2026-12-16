#!/usr/bin/env python3
"""D4.3 Pretrainer — Object- and Goal-Anchored Cross-Demonstration Correspondence (`d43_dino`).

Round 1:
  - Initializes from read-only `D4.1-Full` EMA checkpoint (`encoder_ema.pt`, Anchor E0 locked).
  - Fixed random sampling (`B=256`, Chain 176 + Combo 80, NO E41 Task-Stratified Sampling).
  - Fixed 12,000 steps, AdamW (`enc_lr=1e-4`, `head_lr=2e-4`), cosine schedule + 500-step warmup,
    EMA decay `0.999`, internal EMA decay `0.996`.
  - Exports D2-compatible `encoder_ema.pt` and `chunk_cache_32x768.pt` for the unmodified 37.54M Policy.
"""

from __future__ import annotations

import argparse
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

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from exp_d.d2.data import D2P4x4DataPool
from exp_d.d2.model import D2SpatialBehaviorEncoder, module_sha256
from exp_d.d2.pretrain import _compute_token_geom, export_frozen_chunk_cache
from exp_d.d4.model import build_cross_episode_mask, compute_dynamics_distribution
from exp_d.d4.pretrain import _gini
from exp_d.d4_1.model import compute_hybrid_edge_distribution, load_d2_and_d4_warmup_into_d41

from exp_d.d4_3 import (
    ANCHOR_GRAD_RATIO_TARGET,
    BILINEAR_BAL_WEIGHT,
    BILINEAR_NULL_MARGIN,
    BILINEAR_NULL_WEIGHT,
    BILINEAR_RANK,
    BILINEAR_SELF_PRED_WEIGHT,
    BILINEAR_TAU_U,
    CORR_CENTER_VIEW,
    CORR_DETREND_CELL_ALPHA,
    CORR_NULL_SIM,
    CORR_TEMP,
    CORR_W_ACT_PENALTY,
    CORR_W_APP,
    CORR_W_DELTA,
    CORR_W_TEMPORAL_PHASE,
    D2_E38B_ENCODER_EMA_CKPT,
    D41_EMA_INTERNAL_DECAY,
    D41_FULL_ENCODER_EMA_CKPT,
    D41_W_BILIN,
    D41_W_LAM,
    D41_W_REUSE,
    D4_WARMUP_CKPT,
    D43_ENC_LR,
    D43_HEAD_LR,
    D43_TRAIN_STEPS,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    HYBRID_GAMMA_DYN,
    HYBRID_NULL_PRIOR_RATIO,
    HYBRID_TOP_K,
    LAMBDA_ANCHOR_INIT,
    LAMBDA_REG,
    NUM_SPATIAL_TOKENS,
    PRETRAIN_BATCH_SIZE,
    PRETRAIN_EMA_DECAY,
    PRETRAIN_GRAD_CLIP,
    PRETRAIN_WEIGHT_DECAY,
    SPATIAL_REL_LAMBDA,
    SPATIAL_REL_WARMUP_STEPS,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d4_3.correspondence import (
    CorrespondenceConfig,
    compute_dino_correspondence_topk,
    remap_donor_payloads_topk,
    summarize_correspondence_stats,
)
from exp_d.d4_3.model import D43BehaviorModel, load_d41_full_into_d43


@torch.inference_mode()
def evaluate_d43_validation(
    raw_model: D43BehaviorModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    """Read-only held-out validation on Chain val (512) + Combo val (512).

    Evaluates BOTH Fixed-Grid FiLM R^2 AND D4.3 Correspondence-Remapped FiLM R^2,
    alongside `z_op` eRank / Anisotropy, Correspondence health stats, and RelDistill KL.
    """
    raw_model.eval()
    per_bm: Dict[str, Any] = {}
    all_zop: List[torch.Tensor] = []
    all_zctx: List[torch.Tensor] = []

    for bm, pack in val_packs.items():
        cc = pack["clip_curr"].to(device).float()
        cf = pack["clip_fut"].to(device).float()
        ep = pack["ep_ids"].to(device)
        tid = pack["task_ids"].to(device)
        N = cc.shape[0]

        zctx_l, zop_l, ctx_l, tgt_l = [], [], [], []
        for s in range(0, N, 128):
            e = min(s + 128, N)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_t = raw_model.encode_local_behavior(cc[s:e])
            zctx_l.append(raw_model.extract_z_ctx(b_t).float())
            zop_l.append(raw_model.extract_z_op(b_t).float())
            anc_b = raw_model.encode_e38b_anchor_signals(cc[s:e], None, cf[s:e], None)
            ctx_l.append(anc_b["ctx_reuse"])
            tgt_l.append(anc_b["tgt_reuse"])

        Z_ctx = torch.cat(zctx_l, dim=0)
        Z_op = torch.cat(zop_l, dim=0)
        CTX = torch.cat(ctx_l, dim=0)
        TGT = torch.cat(tgt_l, dim=0)

        g_ctx = _compute_token_geom(Z_ctx)
        g_op = _compute_token_geom(Z_op)

        # Pairwise dynamics matrix
        pw = raw_model.bilinear_pred.compute_pairwise_matrix(CTX, TGT, Z_op, z_op_self_detached=Z_op)
        E_null_b = pw["E_null"]
        E_ij_b = pw["E_ij"]
        u_ij = pw["u_ij"]
        valid = build_cross_episode_mask(ep, ep)
        P_dyn, _ = compute_dynamics_distribution(
            u_ij, valid, tau_u=raw_model.tau_u, null_margin=raw_model.null_margin
        )

        # D2 pure router + Hybrid edge routing
        W_d2, _, _, _, d2_t1_idx = raw_model.reuse_module.compute_relation_weights(Z_op, Z_op, ep, ep)
        hyb = compute_hybrid_edge_distribution(
            raw_model.reuse_module, Z_op, Z_op, u_ij, ep, ep,
            gamma_dyn=raw_model.gamma_dyn, null_prior_ratio=raw_model.null_prior_ratio, top_k=raw_model.top_k_donors,
        )
        topk_idx = hyb["topk_idx"]
        w_cond_topk = hyb["W_cond"].gather(1, topk_idx)

        # Fixed-grid predictions
        pred_film_null = raw_model.reuse_module.forward_pred(CTX, torch.zeros_like(Z_op))
        pred_d2_fixed = raw_model.reuse_module.forward_pred(CTX, torch.einsum("bn,nsd->bsd", W_d2, Z_op))
        pred_hyb_fixed = raw_model.reuse_module.forward_pred(CTX, torch.einsum("bn,nsd->bsd", hyb["W_cond"], Z_op))

        # D4.3 Correspondence-remapped predictions
        corr_hyb = compute_dino_correspondence_topk(cc, cc, topk_idx, raw_model.corr_cfg)
        z_hyb_corr, z_hyb_corr_t1 = remap_donor_payloads_topk(Z_op, topk_idx, corr_hyb["A"], w_cond_topk)
        pred_hyb_corr = raw_model.reuse_module.forward_pred(CTX, z_hyb_corr)
        pred_hyb_corr_t1 = raw_model.reuse_module.forward_pred(CTX, z_hyb_corr_t1)

        # Non-oracle D2 router top-K correspondence-remapped prediction
        d2_topk_w, d2_topk_idx = torch.topk(W_d2, k=min(raw_model.top_k_donors, N - 1), dim=-1)
        d2_topk_w = d2_topk_w / d2_topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        corr_d2 = compute_dino_correspondence_topk(cc, cc, d2_topk_idx, raw_model.corr_cfg)
        z_d2_corr, _ = remap_donor_payloads_topk(Z_op, d2_topk_idx, corr_d2["A"], d2_topk_w)
        pred_d2_corr = raw_model.reuse_module.forward_pred(CTX, z_d2_corr)

        var_t = float((TGT - TGT.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())
        film_null_r2 = float(1.0 - (pred_film_null - TGT).square().mean().item() / var_t)
        film_d2_fixed_r2 = float(1.0 - (pred_d2_fixed - TGT).square().mean().item() / var_t)
        film_d2_corr_r2 = float(1.0 - (pred_d2_corr - TGT).square().mean().item() / var_t)
        film_hyb_fixed_r2 = float(1.0 - (pred_hyb_fixed - TGT).square().mean().item() / var_t)
        film_hyb_corr_r2 = float(1.0 - (pred_hyb_corr - TGT).square().mean().item() / var_t)
        film_hyb_corr_t1_r2 = float(1.0 - (pred_hyb_corr_t1 - TGT).square().mean().item() / var_t)

        cstats = {
            k: round(float(v.item()), 4)
            for k, v in summarize_correspondence_stats(corr_hyb["A"], corr_hyb["p_null"]).items()
        }

        hyb_col_sum = hyb["W"].sum(dim=0)
        hyb_col_mean = hyb["W_cond"].mean(dim=0).clamp_min(1e-7)
        hyb_col_ent = float(-(hyb_col_mean * hyb_col_mean.log()).sum().item() / max(math.log(float(N)), 1e-6))

        bm_stat: Dict[str, Any] = {
            "z_op": g_op,
            "z_ctx": g_ctx,
            "film_null_r2": round(film_null_r2, 4),
            "film_d2_fixed_r2": round(film_d2_fixed_r2, 4),
            "film_d2_corr_r2": round(film_d2_corr_r2, 4),
            "film_hyb_fixed_r2": round(film_hyb_fixed_r2, 4),
            "film_hyb_corr_r2": round(film_hyb_corr_r2, 4),
            "film_hyb_corr_t1_r2": round(film_hyb_corr_t1_r2, 4),
            "corr_gain_over_fixed_hyb": round(film_hyb_corr_r2 - film_hyb_fixed_r2, 4),
            "corr_gain_over_fixed_d2": round(film_d2_corr_r2 - film_d2_fixed_r2, 4),
            "hyb_null_prob_mean": round(float(hyb["p_null"].mean().item()), 4),
            "hyb_max_in_deg": round(float(hyb_col_sum.max().item()), 3),
            "hyb_gini": round(_gini(hyb_col_sum), 4),
            "hyb_col_ent_norm": round(hyb_col_ent, 4),
            **cstats,
        }

        if raw_model.rel_distill_enabled and raw_model.rel_distill is not None:
            l_rel, rel_s = raw_model.compute_correspondence_rel_distill_kl(
                Z_op, Z_op, cc, cc, valid, hyb["P_ext"]
            )
            bm_stat.update(
                {
                    "pz_val_kl": round(float(l_rel.item()), 4),
                    "pz_top1_agree": round(float(rel_s["rel_top1_agree"].item()), 4),
                    "pz_null_prob_mean": round(float(rel_s["rel_p_z_null"].item()), 4),
                    "pz_cell_ent_norm": round(float(rel_s["rel_cell_ent_norm"].item()), 4),
                }
            )

        per_bm[bm] = bm_stat
        all_zop.append(Z_op)
        all_zctx.append(Z_ctx)

    g_op_pool = _compute_token_geom(torch.cat(all_zop, dim=0))
    g_ctx_pool = _compute_token_geom(torch.cat(all_zctx, dim=0))
    bms = list(val_packs.keys())
    return {
        "per_benchmark": per_bm,
        "pooled_z_op": g_op_pool,
        "pooled_z_ctx": g_ctx_pool,
        "mean_film_null_r2": round(float(np.mean([per_bm[b]["film_null_r2"] for b in bms])), 4),
        "mean_film_d2_fixed_r2": round(float(np.mean([per_bm[b]["film_d2_fixed_r2"] for b in bms])), 4),
        "mean_film_d2_corr_r2": round(float(np.mean([per_bm[b]["film_d2_corr_r2"] for b in bms])), 4),
        "mean_film_hyb_fixed_r2": round(float(np.mean([per_bm[b]["film_hyb_fixed_r2"] for b in bms])), 4),
        "mean_film_hyb_corr_r2": round(float(np.mean([per_bm[b]["film_hyb_corr_r2"] for b in bms])), 4),
        "mean_corr_diag_mass": round(float(np.mean([per_bm[b]["corr_diag_mass"] for b in bms])), 4),
        "mean_corr_offdiag_mass": round(float(np.mean([per_bm[b]["corr_offdiag_mass"] for b in bms])), 4),
        "mean_corr_null_mass": round(float(np.mean([per_bm[b]["corr_null_mass"] for b in bms])), 4),
        "mean_pz_val_kl": round(float(np.mean([per_bm[b].get("pz_val_kl", 0.0) for b in bms])), 4),
    }


def _calibrate_anchor_grad_ratio(
    raw_model: D43BehaviorModel,
    batch_gpu: Dict[str, torch.Tensor],
    *,
    w_reuse: float,
    w_rel: float,
    target_ratio: float = ANCHOR_GRAD_RATIO_TARGET,
    min_lambda: float = 0.05,
    max_lambda: float = 4.0,
) -> Tuple[float, Dict[str, float]]:
    raw_model.train()
    for mod in (
        raw_model.state_encoder_ema,
        raw_model.local_encoder_ema,
        raw_model.reuse_module_ema,
        raw_model.anchor_encoder,
        raw_model.bilinear_pred_ema,
    ):
        mod.eval()
    enc_params = [p for p in raw_model.local_encoder.parameters() if p.requires_grad]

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
        w_reuse=w_reuse,
        w_bilin=0.0,
        w_rel=w_rel,
        w_anchor=1.0,
        w_reg=0.0,
    )
    g_reu = torch.autograd.grad(out["weighted_reuse"], enc_params, retain_graph=True, allow_unused=True)
    n_reu = math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in g_reu if g is not None))

    if w_rel > 0.0 and raw_model.rel_distill_enabled:
        g_rel = torch.autograd.grad(out["weighted_rel"], enc_params, retain_graph=True, allow_unused=True)
        n_rel = math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in g_rel if g is not None))
        g_comb = torch.autograd.grad(
            out["weighted_reuse"] + out["weighted_rel"], enc_params, retain_graph=True, allow_unused=True
        )
        n_comb = math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in g_comb if g is not None))
    else:
        n_rel = 0.0
        n_comb = n_reu

    g_anc = torch.autograd.grad(out["raw_anc"], enc_params, retain_graph=False, allow_unused=True)
    n_anc = math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in g_anc if g is not None))
    lam_new = (
        float(np.clip(target_ratio * n_comb / n_anc, min_lambda, max_lambda))
        if (n_anc > 1e-8 and n_comb > 1e-8)
        else LAMBDA_ANCHOR_INIT
    )
    raw_model.zero_grad(set_to_none=True)
    return lam_new, {
        "grad_norm_reuse": round(n_reu, 5),
        "grad_norm_rel": round(n_rel, 5),
        "grad_norm_comb": round(n_comb, 5),
        "grad_norm_anchor_raw": round(n_anc, 5),
        "rel_to_reuse_ratio": round(n_rel / max(n_reu, 1e-8), 4),
        "calibrated_lambda_anchor": round(lam_new, 5),
    }


def _save_encoder_ema(
    raw_model: D43BehaviorModel,
    config: Dict[str, Any],
    step: int,
    val_m: Dict[str, Any],
    out_path: Path,
) -> None:
    payload = {
        "step": int(step),
        "encoder_state_dict": {k: v.detach().cpu() for k, v in raw_model.local_encoder.state_dict().items()},
        "anchor_state_dict": {k: v.detach().cpu() for k, v in raw_model.anchor_encoder.state_dict().items()},
        "model_state_dict": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
        "config": config,
        "val_metrics": val_m,
    }
    atomic_torch_save(payload, out_path)


def _save_full_ckpt(
    raw_model: D43BehaviorModel,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    config: Dict[str, Any],
    step: int,
    val_m: Dict[str, Any],
    extra_state: Dict[str, Any],
    out_path: Path,
) -> None:
    payload: Dict[str, Any] = {
        "step": int(step),
        "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
        "local_encoder": {k: v.detach().cpu() for k, v in raw_model.local_encoder.state_dict().items()},
        "reuse_module": {k: v.detach().cpu() for k, v in raw_model.reuse_module.state_dict().items()},
        "bilinear_pred": {k: v.detach().cpu() for k, v in raw_model.bilinear_pred.state_dict().items()},
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "extra_state": extra_state,
        "config": config,
        "val_metrics": val_m,
    }
    atomic_torch_save(payload, out_path)


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D4.3 Spatial Correspondence Pretrainer")
    p.add_argument("--variant", type=str, default="d43_dino", choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--init-from", type=str, default=None, choices=("d41_full", "d2_e38b"))
    p.add_argument("--init-ckpt", type=Path, default=D41_FULL_ENCODER_EMA_CKPT)
    p.add_argument("--d2-ckpt", type=Path, default=D2_E38B_ENCODER_EMA_CKPT)
    p.add_argument("--d4-warmup-ckpt", type=Path, default=D4_WARMUP_CKPT)
    p.add_argument("--p4x4-cache-dir", type=Path, default=DINOV2_P4X4_CACHE_DIR)
    p.add_argument("--s4-cache-dir", type=Path, default=DINOV2_S4_CACHE_DIR)
    p.add_argument("--storage-device", type=str, default="cpu", choices=("cpu", "cuda:0"))
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--total-steps", type=int, default=D43_TRAIN_STEPS)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--enc-lr", type=float, default=D43_ENC_LR)
    p.add_argument("--head-lr", type=float, default=D43_HEAD_LR)
    p.add_argument("--weight-decay", type=float, default=PRETRAIN_WEIGHT_DECAY)
    p.add_argument("--grad-clip", type=float, default=PRETRAIN_GRAD_CLIP)
    p.add_argument("--ema-decay", type=float, default=PRETRAIN_EMA_DECAY)
    p.add_argument("--lambda-rel", type=float, default=SPATIAL_REL_LAMBDA)
    p.add_argument("--rel-warmup-steps", type=int, default=SPATIAL_REL_WARMUP_STEPS)
    # Correspondence hyperparameters
    p.add_argument("--corr-temp", type=float, default=CORR_TEMP)
    p.add_argument("--corr-null-sim", type=float, default=CORR_NULL_SIM)
    p.add_argument("--corr-w-app", type=float, default=CORR_W_APP)
    p.add_argument("--corr-w-delta", type=float, default=CORR_W_DELTA)
    p.add_argument("--corr-w-act-penalty", type=float, default=CORR_W_ACT_PENALTY)
    p.add_argument("--corr-w-temporal-phase", type=float, default=CORR_W_TEMPORAL_PHASE)
    p.add_argument("--corr-spatial-prior", type=float, default=0.0)
    p.add_argument("--corr-detrend-alpha", type=float, default=CORR_DETREND_CELL_ALPHA)
    p.add_argument("--corr-top-m", type=int, default=16)
    p.add_argument("--no-corr-center-view", action="store_true")
    p.add_argument("--no-corr-in-rel", action="store_true")
    p.add_argument("--skip-export", action="store_true")
    args = p.parse_args()

    spec = VARIANT_SPECS[args.variant]
    run_dir = args.output_dir or variant_pretrain_dir(args.variant, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    storage_dev = torch.device(args.storage_device if device.type == "cuda" else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)

    corr_cfg = CorrespondenceConfig(
        mode=str(spec["corr_mode"]),
        temp=float(args.corr_temp),
        null_sim=float(args.corr_null_sim),
        w_app=float(args.corr_w_app),
        w_delta=float(args.corr_w_delta),
        w_act_penalty=float(args.corr_w_act_penalty),
        w_temporal_phase=float(args.corr_w_temporal_phase),
        center_view=(not args.no_corr_center_view),
        detrend_cell_alpha=float(args.corr_detrend_alpha),
        spatial_prior=float(args.corr_spatial_prior),
        top_m=int(args.corr_top_m),
    )

    pool = D2P4x4DataPool(
        p4x4_cache_dir=args.p4x4_cache_dir,
        s4_cache_dir=args.s4_cache_dir,
        share_memory=False,
        storage_device=str(storage_dev),
    )

    t_start = time.monotonic()
    raw_model = D43BehaviorModel(
        init_seed=args.seed,
        corr_cfg=corr_cfg,
        rel_distill_enabled=bool(spec["rel_distill"]),
        correspondence_in_rel_distill=(not args.no_corr_in_rel),
        gamma_dyn=HYBRID_GAMMA_DYN,
        null_prior_ratio=HYBRID_NULL_PRIOR_RATIO,
        top_k_donors=HYBRID_TOP_K,
        bilinear_rank=BILINEAR_RANK,
        tau_u=BILINEAR_TAU_U,
        null_margin=BILINEAR_NULL_MARGIN,
        self_pred_weight=BILINEAR_SELF_PRED_WEIGHT,
        bilin_null_weight=BILINEAR_NULL_WEIGHT,
        bilin_bal_weight=BILINEAR_BAL_WEIGHT,
        dropout=ENC_DROPOUT,
    )
    init_from = args.init_from or str(spec.get("init_from", "d41_full"))
    if init_from == "d2_e38b":
        init_info = load_d2_and_d4_warmup_into_d41(raw_model, args.d2_ckpt, args.d4_warmup_ckpt)
    else:
        init_info = load_d41_full_into_d43(raw_model, args.init_ckpt)
    raw_model = raw_model.to(device)
    anchor_sha = init_info["anchor_e0_sha256"]

    backbone_params: List[nn.Parameter] = []
    head_params: List[nn.Parameter] = []
    for name, param in raw_model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(("bilinear_pred.", "rel_distill.")):
            head_params.append(param)
        else:
            backbone_params.append(param)
    trainable_params = backbone_params + head_params

    enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
    assert enc_params_n == 42_573_312, f"Locked encoder param count violated: {enc_params_n}"

    total_steps = int(args.total_steps)
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.enc_lr},
            {"params": head_params, "lr": args.head_lr},
        ],
        betas=(0.95, 0.999),
        weight_decay=args.weight_decay,
    )
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=500, num_training_steps=total_steps
    )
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

    config: Dict[str, Any] = {
        "experiment": "d4_3_object_goal_anchored_correspondence",
        "variant": str(args.variant),
        "label": str(spec["label"]),
        "corr_cfg": {
            "mode": corr_cfg.mode,
            "temp": corr_cfg.temp,
            "null_sim": corr_cfg.null_sim,
            "w_app": corr_cfg.w_app,
            "w_delta": corr_cfg.w_delta,
            "w_act_penalty": corr_cfg.w_act_penalty,
            "w_temporal_phase": corr_cfg.w_temporal_phase,
            "center_view": corr_cfg.center_view,
            "detrend_cell_alpha": corr_cfg.detrend_cell_alpha,
            "spatial_prior": corr_cfg.spatial_prior,
            "top_m": corr_cfg.top_m,
        },
        "correspondence_in_rel_distill": (not args.no_corr_in_rel),
        "sampling": "random",
        "seed": int(args.seed),
        "total_steps": total_steps,
        "batch_size_global": int(PRETRAIN_BATCH_SIZE),
        "encoder_params": int(enc_params_n),
        "num_spatial_tokens": int(NUM_SPATIAL_TOKENS),
        "embed_dim": int(DINO_DIM),
        "gamma_dyn": float(HYBRID_GAMMA_DYN),
        "null_prior_ratio": float(HYBRID_NULL_PRIOR_RATIO),
        "top_k_donors": int(HYBRID_TOP_K),
        "lambda_rel": float(args.lambda_rel),
        "rel_warmup_steps": int(args.rel_warmup_steps),
        "w_lam": float(D41_W_LAM),
        "w_reuse": float(D41_W_REUSE),
        "w_bilin": float(D41_W_BILIN),
        "w_reg": float(LAMBDA_REG),
        "enc_lr": float(args.enc_lr),
        "head_lr": float(args.head_lr),
        "weight_decay": float(args.weight_decay),
        "ema_decay": float(args.ema_decay),
        "anchor_e0_sha256": anchor_sha,
        "target_y_rms": round(float(raw_model.target_y_rms.item()), 6),
        "init_info": init_info,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "storage_device": str(pool.storage_device),
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[D4.3:{args.variant}/s{args.seed}@{device}] init=D4.1-Full(E0={anchor_sha}) | "
        f"corr={corr_cfg.mode}(tau={corr_cfg.temp}, null={corr_cfg.null_sim}, sp={corr_cfg.spatial_prior}) | "
        f"steps={total_steps} | storage={pool.storage_device} | {config['device_name']}",
        flush=True,
    )

    # Step 0 baseline validation
    val0 = evaluate_d43_validation(raw_model, pool.val_packs, device)
    print(
        f"[D4.3 Val0:{args.variant}] eRank={val0['pooled_z_op']['erank_tok']} aniso={val0['pooled_z_op']['aniso']} | "
        f"FiLM(d2_fix={val0['mean_film_d2_fixed_r2']:.4f}, d2_corr={val0['mean_film_d2_corr_r2']:.4f}, "
        f"hyb_fix={val0['mean_film_hyb_fixed_r2']:.4f}, hyb_corr={val0['mean_film_hyb_corr_r2']:.4f}) | "
        f"corr(diag={val0['mean_corr_diag_mass']:.3f}, off={val0['mean_corr_offdiag_mass']:.3f}, null={val0['mean_corr_null_mass']:.3f})",
        flush=True,
    )

    # Identical random data stream to D4.1-Full
    seed_everything(args.seed + 6000)
    data_rng = np.random.default_rng(args.seed + 60000)
    is_gpu_pool = pool.storage_device.type == "cuda"

    def _prefetch() -> Dict[str, torch.Tensor]:
        b = pool.gather_rank_batch("random", data_rng, rank=0, world_size=1)
        if device.type == "cuda" and (not is_gpu_pool):
            return {k: v.pin_memory() for k, v in b.items()}
        return b

    prefetch_ex = None if is_gpu_pool else ThreadPoolExecutor(max_workers=1)
    next_fut = None if is_gpu_pool else prefetch_ex.submit(_prefetch)

    eval_steps = set(range(args.eval_every, total_steps + 1, args.eval_every)) | {total_steps}
    calib_steps = {250, 1000, 4000}
    lambda_anchor_calib = float(LAMBDA_ANCHOR_INIT)
    grad_history: List[Dict[str, Any]] = []
    history: List[Dict[str, Any]] = [{"step": 0, "val": val0}]

    acc_keys = (
        "tot", "lam", "reuse", "bilin", "film_r2", "film_null_r2", "film_gain",
        "hyb_pnull", "corr_diag", "corr_off", "corr_null", "rel", "rel_t1", "anc", "reg",
    )
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0
    t_win = time.monotonic()

    try:
        for step in range(1, total_steps + 1):
            if is_gpu_pool:
                batch_cpu = _prefetch()
            else:
                batch_cpu = next_fut.result()
                if step < total_steps:
                    next_fut = prefetch_ex.submit(_prefetch)

            batch_gpu = {
                "clip_curr": batch_cpu["clip_curr"].to(device, non_blocking=True).float(),
                "clip_fut": batch_cpu["clip_fut"].to(device, non_blocking=True).float(),
                "clip_neg": batch_cpu["clip_neg"].to(device, non_blocking=True).float(),
                "ep_ids": batch_cpu["ep_ids"].to(device, non_blocking=True),
                "task_ids_diag": batch_cpu["task_ids_diag"].to(device, non_blocking=True),
            }

            w_rel_cur = (
                float(args.lambda_rel) * min(1.0, float(step) / float(max(args.rel_warmup_steps, 1)))
                if raw_model.rel_distill_enabled
                else 0.0
            )

            if step in calib_steps:
                lam_new, ginfo = _calibrate_anchor_grad_ratio(
                    raw_model, batch_gpu, w_reuse=D41_W_REUSE, w_rel=w_rel_cur
                )
                ginfo["step"] = step
                grad_history.append(ginfo)
                lambda_anchor_calib = lam_new
                print(
                    f"[D4.3:{args.variant}] GradCalib @step={step}: reu_g={ginfo['grad_norm_reuse']:.4f} "
                    f"rel_g={ginfo['grad_norm_rel']:.4f} (ratio={ginfo['rel_to_reuse_ratio']:.3f}) "
                    f"anc_g={ginfo['grad_norm_anchor_raw']:.4f} -> lambda_anchor={lam_new:.4f}",
                    flush=True,
                )

            raw_model.train()
            for mod in (
                raw_model.state_encoder_ema,
                raw_model.local_encoder_ema,
                raw_model.reuse_module_ema,
                raw_model.anchor_encoder,
                raw_model.bilinear_pred_ema,
            ):
                mod.eval()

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
                w_lam=D41_W_LAM,
                w_reuse=D41_W_REUSE,
                w_bilin=D41_W_BILIN,
                w_rel=w_rel_cur,
                w_anchor=lambda_anchor_calib,
                w_reg=LAMBDA_REG,
            )
            loss = out["total_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            optimizer.step()
            lr_scheduler.step()
            ema.step(trainable_params)
            raw_model.update_internal_ema(decay=D41_EMA_INTERNAL_DECAY)

            rs = out["reuse_stats"]
            acc["tot"] += float(loss.detach().item())
            acc["lam"] += float(out["raw_lam"].detach().item())
            acc["reuse"] += float(out["raw_reuse"].detach().item())
            acc["bilin"] += float(out["raw_bilin"].detach().item())
            acc["film_r2"] += float(rs["reuse_soft_r2"].item())
            acc["film_null_r2"] += float(rs["reuse_null_r2"].item())
            acc["film_gain"] += float(rs["reuse_gain_over_null"].item())
            acc["hyb_pnull"] += float(rs["hyb_null_prob"].item())
            acc["corr_diag"] += float(rs["corr_diag_mass"].item())
            acc["corr_off"] += float(rs["corr_offdiag_mass"].item())
            acc["corr_null"] += float(rs["corr_null_mass"].item())
            acc["rel"] += float(out["raw_rel"].detach().item())
            acc["rel_t1"] += float(out["rel_stats"]["rel_top1_agree"].item())
            acc["anc"] += float(out["raw_anc"].detach().item())
            acc["reg"] += float(out["raw_reg"].detach().item())
            acc_n += 1

            if (step % args.log_every == 0) and (step not in eval_steps):
                ips = acc_n / max(time.monotonic() - t_win, 1e-6)
                print(
                    f"[D4.3:{args.variant}] step={step}/{total_steps} ({ips:.2f} it/s) "
                    f"tot={acc['tot']/acc_n:.4f} film_r2={acc['film_r2']/acc_n:.3f} "
                    f"gain={acc['film_gain']/acc_n:+.4f} "
                    f"corr(d={acc['corr_diag']/acc_n:.2f},off={acc['corr_off']/acc_n:.2f},n={acc['corr_null']/acc_n:.2f}) "
                    f"rel_kl={acc['rel']/acc_n:.3f} anc={acc['anc']/acc_n:.4f} "
                    f"lr={lr_scheduler.get_last_lr()[0]:.2e} ({time.monotonic()-t_start:.0f}s)",
                    flush=True,
                )

            if step in eval_steps:
                ips = acc_n / max(time.monotonic() - t_win, 1e-6)
                backup = [p.detach().clone() for p in trainable_params]
                ema.copy_to(trainable_params)
                val_m = evaluate_d43_validation(raw_model, pool.val_packs, device)
                peak_gb = (
                    torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    if device.type == "cuda"
                    else 0.0
                )
                history.append(
                    {
                        "step": step,
                        "elapsed_sec": round(time.monotonic() - t_start, 1),
                        "it_per_sec": round(ips, 2),
                        "peak_vram_gib": round(peak_gb, 2),
                        "train_avg": {k: round(acc[k] / max(acc_n, 1), 5) for k in acc_keys},
                        "lambda_anchor_calib": round(lambda_anchor_calib, 5),
                        "val": val_m,
                    }
                )
                gop = val_m["pooled_z_op"]
                print(
                    f"[D4.3 Val:{args.variant}] step={step}/{total_steps} ({ips:.2f} it/s) "
                    f"z_op(eRank={gop['erank_tok']}, aniso={gop['aniso']}) | "
                    f"FiLM(d2_fix={val_m['mean_film_d2_fixed_r2']:.4f}, d2_corr={val_m['mean_film_d2_corr_r2']:.4f}, "
                    f"hyb_fix={val_m['mean_film_hyb_fixed_r2']:.4f}, hyb_corr={val_m['mean_film_hyb_corr_r2']:.4f}) | "
                    f"pz_kl={val_m['mean_pz_val_kl']:.3f} | VRAM={peak_gb:.1f}GiB",
                    flush=True,
                )
                if step == total_steps:
                    _save_encoder_ema(raw_model, config, step, val_m, run_dir / "encoder_ema.pt")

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
                        "grad_calib_history": grad_history,
                        "history": history,
                    },
                    run_dir / "metrics.json",
                )
                acc = {k: 0.0 for k in acc_keys}
                acc_n = 0
                t_win = time.monotonic()
    finally:
        if prefetch_ex is not None:
            prefetch_ex.shutdown(wait=False)

    if not args.skip_export:
        print(f"[D4.3:{args.variant}] Exporting frozen 32x768 chunk cache...", flush=True)
        enc_pl = torch.load(run_dir / "encoder_ema.pt", map_location="cpu", weights_only=False)
        enc_eval = D2SpatialBehaviorEncoder(
            embed_dim=DINO_DIM,
            num_st_layers=ENC_NUM_ST_LAYERS,
            dropout=0.0,
        )
        enc_eval.load_state_dict(enc_pl["encoder_state_dict"], strict=True)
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
    print(f"[D4.3:{args.variant}] DONE in {(time.monotonic() - t_start)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
