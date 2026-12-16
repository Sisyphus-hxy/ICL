#!/usr/bin/env python3
"""D4.1 Pretrainer — Spatially Preserving Relational Reuse (`d41_graph` & `d41_full`).

Supports two modes:
  1. Single-variant mode:
       `python exp_d/d4_1/pretrain.py --variant d41_graph --seed 42`
  2. Memory-safe Parallel 2-GPU Shared-RAM mode (`--parallel-both`):
       Loads ONE shared-memory 53.7 GB FP16 `D2P4x4DataPool` in host CPU RAM ONCE (ZERO RAM
       duplication, ZERO GPU pool VRAM!), then spawns 2 independent workers:
         - Worker 0 (`cuda:0`): `d41_graph` (B^2 Graph + D2 Spatial FiLM, RelDistill OFF)
         - Worker 1 (`cuda:1`): `d41_full`  (B^2 Graph + D2 Spatial FiLM, Spatial RelDistill ON)
       Peak VRAM per GPU is ONLY ~9-10 GiB (fits comfortably on busy RTX 6000D GPUs 4 & 5
       without any OOM risk, while staying immune to OS page-cache eviction).

Exports D2-compatible `encoder_ema.pt` and `chunk_cache_32x768.pt` for the unmodified 37.54M Policy.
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
import torch.multiprocessing as mp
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

from exp_d.d4_1 import (
    ANCHOR_GRAD_RATIO_TARGET,
    BILINEAR_BAL_WEIGHT,
    BILINEAR_NULL_MARGIN,
    BILINEAR_NULL_WEIGHT,
    BILINEAR_RANK,
    BILINEAR_SELF_PRED_WEIGHT,
    BILINEAR_TAU_U,
    D2_E38B_ENCODER_EMA_CKPT,
    D41_EMA_INTERNAL_DECAY,
    D41_ENC_LR,
    D41_HEAD_LR,
    D41_TRAIN_STEPS,
    D41_W_BILIN,
    D41_W_LAM,
    D41_W_REUSE,
    D4_WARMUP_CKPT,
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
from exp_d.d4_1.model import (
    D41BehaviorModel,
    compute_hybrid_edge_distribution,
    load_d2_and_d4_warmup_into_d41,
)


@torch.inference_mode()
def evaluate_d41_validation(
    raw_model: D41BehaviorModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    """Read-only held-out validation on Chain val (512) + Combo val (512)."""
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

        # 1. B^2 Pairwise Dynamics matrix
        pw = raw_model.bilinear_pred.compute_pairwise_matrix(CTX, TGT, Z_op, z_op_self_detached=Z_op)
        E_null_b = pw["E_null"]
        E_ij_b = pw["E_ij"]
        u_ij = pw["u_ij"]
        E_self_b = pw["E_self"]
        valid = build_cross_episode_mask(ep, ep)
        P_dyn, W_don_b = compute_dynamics_distribution(
            u_ij, valid, tau_u=raw_model.tau_u, null_margin=raw_model.null_margin
        )

        # 2. Pure D2 Global Router FiLM reuse (non-oracle!) vs Hybrid B^2 FiLM reuse
        W_d2, _, _, _, d2_t1_idx = raw_model.reuse_module.compute_relation_weights(Z_op, Z_op, ep, ep)
        z_d2_soft = torch.einsum("bn,nsd->bsd", W_d2, Z_op)
        pred_d2_soft = raw_model.reuse_module.forward_pred(CTX, z_d2_soft)
        pred_d2_t1 = raw_model.reuse_module.forward_pred(CTX, Z_op[d2_t1_idx])
        pred_film_null = raw_model.reuse_module.forward_pred(CTX, torch.zeros_like(Z_op))
        pred_film_self = raw_model.reuse_module.forward_pred(CTX, Z_op)

        hyb = compute_hybrid_edge_distribution(
            raw_model.reuse_module,
            Z_op,
            Z_op,
            u_ij,
            ep,
            ep,
            gamma_dyn=raw_model.gamma_dyn,
            null_prior_ratio=raw_model.null_prior_ratio,
            top_k=raw_model.top_k_donors,
        )
        z_hyb_soft = torch.einsum("bn,nsd->bsd", hyb["W_cond"], Z_op)
        pred_hyb_don = raw_model.reuse_module.forward_pred(CTX, z_hyb_soft)

        var_t = float((TGT - TGT.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())
        film_d2_soft_r2 = float(1.0 - (pred_d2_soft - TGT).square().mean().item() / var_t)
        film_d2_t1_r2 = float(1.0 - (pred_d2_t1 - TGT).square().mean().item() / var_t)
        film_hyb_soft_r2 = float(1.0 - (pred_hyb_don - TGT).square().mean().item() / var_t)
        film_null_r2 = float(1.0 - (pred_film_null - TGT).square().mean().item() / var_t)
        film_self_r2 = float(1.0 - (pred_film_self - TGT).square().mean().item() / var_t)
        l_d2_soft = float(raw_model.reuse_module.per_sample_pred_loss(pred_d2_soft, TGT).mean().item())
        l_hyb_soft = float(raw_model.reuse_module.per_sample_pred_loss(pred_hyb_don, TGT).mean().item())
        l_film_null = float(raw_model.reuse_module.per_sample_pred_loss(pred_film_null, TGT).mean().item())

        # 3. Bilinear pair predictive gain (Non-Oracle Cosine, Non-Oracle D2 Router, Bilinear Exp)
        e_null_m = float(E_null_b.mean().item())
        e_self_m = float(E_self_b.mean().item())
        e_pair_exp = float(((P_dyn[:, :N] * E_ij_b).sum(dim=-1) + P_dyn[:, N] * E_null_b).mean().item())
        e_rand = float(
            ((E_ij_b * valid.float()).sum(dim=-1) / valid.float().sum(dim=-1).clamp_min(1.0)).mean().item()
        )
        zn = F.normalize(Z_op.reshape(N, -1), dim=-1, eps=1e-6)
        cos_mat = (zn @ zn.T).masked_fill(~valid, -1e9)
        cos_t1_idx = cos_mat.argmax(dim=-1)
        e_cos_t1 = float(E_ij_b.gather(1, cos_t1_idx[:, None]).squeeze(-1).mean().item())
        e_d2_t1 = float(E_ij_b.gather(1, d2_t1_idx[:, None]).squeeze(-1).mean().item())

        # Graph health of hybrid edge weights
        hyb_col_sum = hyb["W"].sum(dim=0)
        hyb_col_mean = hyb["W_cond"].mean(dim=0).clamp_min(1e-7)
        hyb_col_ent = float(-(hyb_col_mean * hyb_col_mean.log()).sum().item() / max(math.log(float(N)), 1e-6))
        hyb_t1_cnt = torch.bincount(hyb["top1_don_idx"], minlength=N).float()
        st_mat = (tid[:, None] == tid[None, :]).float()

        bm_stat: Dict[str, Any] = {
            "z_op": g_op,
            "z_ctx": g_ctx,
            "film_d2_soft_r2": round(film_d2_soft_r2, 4),
            "film_d2_t1_r2": round(film_d2_t1_r2, 4),
            "film_hyb_soft_r2": round(film_hyb_soft_r2, 4),
            "film_null_r2": round(film_null_r2, 4),
            "film_self_r2": round(film_self_r2, 4),
            "film_d2_gain_over_null": round(l_film_null - l_d2_soft, 5),
            "film_hyb_gain_over_null": round(l_film_null - l_hyb_soft, 5),
            "bilin_null_r2": round(1.0 - e_null_m / var_t, 4),
            "bilin_self_r2": round(1.0 - e_self_m / var_t, 4),
            "bilin_pair_exp_r2": round(1.0 - e_pair_exp / var_t, 4),
            "bilin_rand_r2": round(1.0 - e_rand / var_t, 4),
            "bilin_cos_t1_r2": round(1.0 - e_cos_t1 / var_t, 4),
            "bilin_d2_t1_r2": round(1.0 - e_d2_t1 / var_t, 4),
            "hyb_null_prob_mean": round(float(hyb["p_null"].mean().item()), 4),
            "hyb_null_top1_frac": round(float(hyb["top1_is_null"].mean().item()), 4),
            "hyb_max_in_deg": round(float(hyb_col_sum.max().item()), 3),
            "hyb_top1_hub_max_frac": round(float(hyb_t1_cnt.max().item() / N), 4),
            "hyb_gini": round(_gini(hyb_col_sum), 4),
            "hyb_col_ent_norm": round(hyb_col_ent, 4),
            "val_same_task_w_d2": round(float((W_d2 * st_mat).sum(dim=-1).mean().item()), 4),
            "val_same_task_w_hyb": round(float((hyb["W_cond"] * st_mat).sum(dim=-1).mean().item()), 4),
        }

        if raw_model.rel_distill_enabled and raw_model.rel_distill is not None:
            logits_all, _, tau_z, alpha = raw_model.rel_distill.compute_student_logits(Z_op, Z_op, valid)
            valid_ext = torch.cat([valid, torch.ones((N, 1), device=device, dtype=torch.bool)], dim=-1)
            P_z = torch.softmax(logits_all.masked_fill(~valid_ext, -1e9), dim=-1)
            pz_t1_idx = P_z[:, :N].argmax(dim=-1)
            e_pz_t1 = float(E_ij_b.gather(1, pz_t1_idx[:, None]).squeeze(-1).mean().item())
            pred_pz_t1 = raw_model.reuse_module.forward_pred(CTX, Z_op[pz_t1_idx])
            film_pz_t1_r2 = float(1.0 - (pred_pz_t1 - TGT).square().mean().item() / var_t)

            # KL(P_hyb || P_z)
            log_pz = F.log_softmax(logits_all.masked_fill(~valid_ext, -1e9), dim=-1)
            p_t = hyb["P_ext"]
            nz = valid_ext & (p_t > 1e-12)
            log_pt = torch.where(nz, p_t.clamp_min(1e-12).log(), torch.zeros_like(p_t))
            val_kl = float(torch.where(nz, p_t * (log_pt - log_pz), torch.zeros_like(p_t)).sum(dim=-1).mean().item())
            cell_ent = float(
                -(alpha * alpha.clamp_min(1e-8).log()).sum(dim=-1).mean().item() / math.log(float(NUM_SPATIAL_TOKENS))
            )
            bm_stat.update(
                {
                    "pz_val_kl": round(val_kl, 4),
                    "pz_tau_z": round(float(tau_z.item()), 4),
                    "pz_bilin_t1_r2": round(1.0 - e_pz_t1 / var_t, 4),
                    "pz_film_t1_r2": round(film_pz_t1_r2, 4),
                    "pz_null_prob_mean": round(float(P_z[:, N].mean().item()), 4),
                    "pz_cell_ent_norm": round(cell_ent, 4),
                }
            )

        per_bm[bm] = bm_stat
        all_zop.append(Z_op)
        all_zctx.append(Z_ctx)

    g_op_pool = _compute_token_geom(torch.cat(all_zop, dim=0))
    g_ctx_pool = _compute_token_geom(torch.cat(all_zctx, dim=0))
    bms = list(val_packs.keys())
    out: Dict[str, Any] = {
        "per_benchmark": per_bm,
        "pooled_z_op": g_op_pool,
        "pooled_z_ctx": g_ctx_pool,
        "mean_film_d2_soft_r2": round(float(np.mean([per_bm[b]["film_d2_soft_r2"] for b in bms])), 4),
        "mean_film_hyb_soft_r2": round(float(np.mean([per_bm[b]["film_hyb_soft_r2"] for b in bms])), 4),
        "mean_film_null_r2": round(float(np.mean([per_bm[b]["film_null_r2"] for b in bms])), 4),
        "mean_film_d2_gain": round(float(np.mean([per_bm[b]["film_d2_gain_over_null"] for b in bms])), 5),
        "mean_film_hyb_gain": round(float(np.mean([per_bm[b]["film_hyb_gain_over_null"] for b in bms])), 5),
        "mean_bilin_cos_t1_r2": round(float(np.mean([per_bm[b]["bilin_cos_t1_r2"] for b in bms])), 4),
        "mean_bilin_d2_t1_r2": round(float(np.mean([per_bm[b]["bilin_d2_t1_r2"] for b in bms])), 4),
        "mean_hyb_null_prob": round(float(np.mean([per_bm[b]["hyb_null_prob_mean"] for b in bms])), 4),
        "mean_hyb_max_in_deg": round(float(np.mean([per_bm[b]["hyb_max_in_deg"] for b in bms])), 3),
    }
    if raw_model.rel_distill_enabled and raw_model.rel_distill is not None:
        out["mean_pz_bilin_t1_r2"] = round(float(np.mean([per_bm[b]["pz_bilin_t1_r2"] for b in bms])), 4)
        out["mean_pz_film_t1_r2"] = round(float(np.mean([per_bm[b]["pz_film_t1_r2"] for b in bms])), 4)
        out["mean_pz_val_kl"] = round(float(np.mean([per_bm[b]["pz_val_kl"] for b in bms])), 4)
        out["mean_pz_null_prob"] = round(float(np.mean([per_bm[b]["pz_null_prob_mean"] for b in bms])), 4)
    return out


def _calibrate_anchor_grad_ratio(
    raw_model: D41BehaviorModel,
    batch_gpu: Dict[str, torch.Tensor],
    *,
    w_reuse: float,
    w_rel: float,
    target_ratio: float = ANCHOR_GRAD_RATIO_TARGET,
    min_lambda: float = 0.05,
    max_lambda: float = 4.0,
) -> Tuple[float, Dict[str, float]]:
    """Keep `||grad_enc(w_anchor * L_anchor)|| == 0.25 * ||grad_enc(w_reuse*L_reuse + w_rel*L_rel)||`."""
    raw_model.train()
    raw_model.state_encoder_ema.eval()
    raw_model.local_encoder_ema.eval()
    raw_model.reuse_module_ema.eval()
    raw_model.anchor_encoder.eval()
    raw_model.bilinear_pred_ema.eval()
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
        comb_loss = out["weighted_reuse"] + out["weighted_rel"]
        g_comb = torch.autograd.grad(comb_loss, enc_params, retain_graph=True, allow_unused=True)
        n_comb = math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in g_comb if g is not None))
    else:
        n_rel = 0.0
        n_comb = n_reu

    g_anc = torch.autograd.grad(out["raw_anc"], enc_params, retain_graph=False, allow_unused=True)
    n_anc = math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in g_anc if g is not None))
    if n_anc > 1e-8 and n_comb > 1e-8:
        lam_new = float(np.clip(target_ratio * n_comb / n_anc, min_lambda, max_lambda))
    else:
        lam_new = LAMBDA_ANCHOR_INIT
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
    raw_model: D41BehaviorModel,
    config: Dict[str, Any],
    step: int,
    val_m: Dict[str, Any],
    out_path: Path,
) -> None:
    """Save D2-compatible `encoder_ema.pt` (exact same keys for unmodified downstream Policy/CL)."""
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
    raw_model: D41BehaviorModel,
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


def run_variant_training(
    pool: D2P4x4DataPool,
    variant: str,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    """Train `d41_graph` or `d41_full` for 12K steps from D2 E38-B + D4 Bilinear Warmup."""
    spec = VARIANT_SPECS[variant]
    rel_enabled = bool(spec["rel_distill"])
    run_dir = Path(args.output_dir) if (args.output_dir and not args.parallel_both) else variant_pretrain_dir(variant, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.monotonic()
    raw_model = D41BehaviorModel(
        init_seed=args.seed,
        rel_distill_enabled=rel_enabled,
        gamma_dyn=args.gamma_dyn,
        null_prior_ratio=args.null_prior_ratio,
        top_k_donors=HYBRID_TOP_K,
        bilinear_rank=args.rank,
        tau_u=BILINEAR_TAU_U,
        null_margin=BILINEAR_NULL_MARGIN,
        self_pred_weight=BILINEAR_SELF_PRED_WEIGHT,
        bilin_null_weight=BILINEAR_NULL_WEIGHT,
        bilin_bal_weight=BILINEAR_BAL_WEIGHT,
        dropout=ENC_DROPOUT,
    )
    init_info = load_d2_and_d4_warmup_into_d41(raw_model, args.d2_ckpt, args.d4_warmup_ckpt)
    raw_model = raw_model.to(device)
    anchor_sha = init_info["anchor_e0_sha256"]

    # Separate param groups: pretrained D2 backbone/LAM/reuse/anchor at enc_lr, auxiliary bilinear/rel heads at head_lr
    backbone_params: List[nn.Parameter] = []
    head_params: List[nn.Parameter] = []
    for name, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(("bilinear_pred.", "rel_distill.")):
            head_params.append(p)
        else:
            backbone_params.append(p)
    trainable_params = backbone_params + head_params

    enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
    reuse_params_n = sum(p.numel() for p in raw_model.reuse_module.parameters())
    bilin_params_n = sum(p.numel() for p in raw_model.bilinear_pred.parameters())
    rel_params_n = (
        sum(p.numel() for p in raw_model.rel_distill.parameters()) if raw_model.rel_distill is not None else 0
    )
    tot_train_n = sum(p.numel() for p in trainable_params)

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
        "experiment": "d4_1_spatially_preserving_relational_reuse",
        "variant": str(variant),
        "label": str(spec["label"]),
        "pairwise_graph": True,
        "spatial_film": True,
        "rel_distill": rel_enabled,
        "sampling": "random",
        "in_batch_b2_only": True,
        "seed": int(args.seed),
        "total_steps": total_steps,
        "batch_size_global": int(PRETRAIN_BATCH_SIZE),
        "encoder_params": int(enc_params_n),
        "reuse_module_params": int(reuse_params_n),
        "bilinear_pred_params": int(bilin_params_n),
        "rel_distill_params": int(rel_params_n),
        "total_trainable_params": int(tot_train_n),
        "num_spatial_tokens": int(NUM_SPATIAL_TOKENS),
        "embed_dim": int(DINO_DIM),
        "bilinear_rank": int(args.rank),
        "gamma_dyn": float(args.gamma_dyn),
        "null_prior_ratio": float(args.null_prior_ratio),
        "top_k_donors": int(HYBRID_TOP_K),
        "lambda_rel": float(args.lambda_rel) if rel_enabled else 0.0,
        "rel_warmup_steps": int(args.rel_warmup_steps) if rel_enabled else 0,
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
        f"[D4.1:{variant}/s{args.seed}@{device}] enc={enc_params_n/1e6:.2f}M "
        f"reuse={reuse_params_n/1e6:.2f}M bilin={bilin_params_n/1e6:.2f}M "
        f"rel={rel_params_n/1e6:.2f}M tot={tot_train_n/1e6:.2f}M | "
        f"gamma_dyn={args.gamma_dyn} null_r={args.null_prior_ratio} rel={rel_enabled}(lam={config['lambda_rel']}) | "
        f"steps={total_steps} | E0={anchor_sha} | {config['device_name']}",
        flush=True,
    )

    # Identical random data stream across both variants for strict apples-to-apples comparison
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
    history: List[Dict[str, Any]] = []
    b2_ms_samples: List[float] = []

    acc_keys = (
        "tot", "lam", "reuse", "bilin", "film_r2", "film_null_r2", "film_gain",
        "hyb_pnull", "hyb_u", "bilin_r2", "rel", "rel_t1", "anc", "reg",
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
                if rel_enabled
                else 0.0
            )

            if step in calib_steps:
                lam_new, ginfo = _calibrate_anchor_grad_ratio(
                    raw_model,
                    batch_gpu,
                    w_reuse=D41_W_REUSE,
                    w_rel=w_rel_cur,
                )
                ginfo["step"] = step
                grad_history.append(ginfo)
                lambda_anchor_calib = lam_new
                print(
                    f"[D4.1:{variant}] GradCalib @step={step}: reu_g={ginfo['grad_norm_reuse']:.4f} "
                    f"rel_g={ginfo['grad_norm_rel']:.4f} (ratio={ginfo['rel_to_reuse_ratio']:.3f}) "
                    f"anc_g={ginfo['grad_norm_anchor_raw']:.4f} -> lambda_anchor={lam_new:.4f}",
                    flush=True,
                )

            raw_model.train()
            raw_model.state_encoder_ema.eval()
            raw_model.local_encoder_ema.eval()
            raw_model.reuse_module_ema.eval()
            raw_model.anchor_encoder.eval()
            raw_model.bilinear_pred_ema.eval()

            # Measure pure B^2 dynamics + hybrid graph overhead on steps 101..150
            if 101 <= step <= 150 and device.type == "cuda":
                with torch.no_grad():
                    anc_t = raw_model.encode_e38b_anchor_signals(
                        batch_gpu["clip_curr"], None, batch_gpu["clip_fut"], None
                    )
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        zop_t = raw_model.extract_z_op(
                            raw_model.encode_local_behavior(batch_gpu["clip_curr"])
                        ).float()
                torch.cuda.synchronize(device)
                t_b2 = time.perf_counter()
                l_b2_t, _ = raw_model.bilinear_pred.forward_loss(
                    anc_t["ctx_reuse"],
                    anc_t["tgt_reuse"],
                    zop_t.detach(),
                    zop_t.detach(),
                    batch_gpu["ep_ids"],
                    batch_gpu["ep_ids"],
                    tau_u=raw_model.tau_u,
                    null_margin=raw_model.null_margin,
                    self_pred_weight=raw_model.self_pred_weight,
                    null_weight=raw_model.bilin_null_weight,
                    bal_weight=raw_model.bilin_bal_weight,
                )
                l_b2_t.backward()
                torch.cuda.synchronize(device)
                b2_ms_samples.append(1000.0 * (time.perf_counter() - t_b2))
                raw_model.zero_grad(set_to_none=True)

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

            acc["tot"] += float(loss.detach().item())
            acc["lam"] += float(out["raw_lam"].detach().item())
            acc["reuse"] += float(out["raw_reuse"].detach().item())
            acc["bilin"] += float(out["raw_bilin"].detach().item())
            acc["film_r2"] += float(out["reuse_stats"]["reuse_soft_r2"].item())
            acc["film_null_r2"] += float(out["reuse_stats"]["reuse_null_r2"].item())
            acc["film_gain"] += float(out["reuse_stats"]["reuse_gain_over_null"].item())
            acc["hyb_pnull"] += float(out["reuse_stats"]["hyb_null_prob"].item())
            acc["hyb_u"] += float(out["reuse_stats"]["hyb_u_weighted"].item())
            acc["bilin_r2"] += float(out["bilin_stats"]["bilin_pair_r2"].item())
            acc["rel"] += float(out["raw_rel"].detach().item())
            acc["rel_t1"] += float(out["rel_stats"]["rel_top1_agree"].item())
            acc["anc"] += float(out["raw_anc"].detach().item())
            acc["reg"] += float(out["raw_reg"].detach().item())
            acc_n += 1

            if (step % args.log_every == 0) and (step not in eval_steps):
                ips = acc_n / max(time.monotonic() - t_win, 1e-6)
                rel_s = (
                    f" rel_kl={acc['rel']/acc_n:.3f} t1_ag={acc['rel_t1']/acc_n:.3f}"
                    if rel_enabled
                    else ""
                )
                print(
                    f"[D4.1:{variant}] step={step}/{total_steps} ({ips:.2f} it/s) "
                    f"tot={acc['tot']/acc_n:.4f} film_r2={acc['film_r2']/acc_n:.3f} "
                    f"null={acc['film_null_r2']/acc_n:.3f} gain={acc['film_gain']/acc_n:+.4f} "
                    f"p_null={acc['hyb_pnull']/acc_n:.3f} u_w={acc['hyb_u']/acc_n:+.3f} "
                    f"b_r2={acc['bilin_r2']/acc_n:.3f}{rel_s} anc={acc['anc']/acc_n:.4f} "
                    f"lr={lr_scheduler.get_last_lr()[0]:.2e} ({time.monotonic()-t_start:.0f}s)",
                    flush=True,
                )

            if step in eval_steps:
                ips = acc_n / max(time.monotonic() - t_win, 1e-6)
                backup = [p.detach().clone() for p in trainable_params]
                ema.copy_to(trainable_params)
                val_m = evaluate_d41_validation(raw_model, pool.val_packs, device)
                peak_gb = (
                    torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    if device.type == "cuda"
                    else 0.0
                )
                rec_h = {
                    "step": step,
                    "elapsed_sec": round(time.monotonic() - t_start, 1),
                    "it_per_sec": round(ips, 2),
                    "peak_vram_gib": round(peak_gb, 2),
                    "train_avg": {k: round(acc[k] / max(acc_n, 1), 5) for k in acc_keys},
                    "lambda_anchor_calib": round(lambda_anchor_calib, 5),
                    "val": val_m,
                }
                history.append(rec_h)
                gop = val_m["pooled_z_op"]
                pz_s = ""
                if rel_enabled:
                    pz_s = (
                        f" | pz(bilin_t1={val_m['mean_pz_bilin_t1_r2']:.4f}, "
                        f"film_t1={val_m['mean_pz_film_t1_r2']:.4f}, kl={val_m['mean_pz_val_kl']:.3f})"
                    )
                print(
                    f"[D4.1 Val:{variant}] step={step}/{total_steps} ({ips:.2f} it/s) "
                    f"z_op(eRank={gop['erank_tok']}, std={gop['std_mean']}, aniso={gop['aniso']}) | "
                    f"FiLM(d2={val_m['mean_film_d2_soft_r2']:.4f}, hyb={val_m['mean_film_hyb_soft_r2']:.4f}, "
                    f"null={val_m['mean_film_null_r2']:.4f}) | "
                    f"p_null={val_m['mean_hyb_null_prob']:.3f} max_in={val_m['mean_hyb_max_in_deg']:.2f}{pz_s} | "
                    f"VRAM={peak_gb:.1f}GiB",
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
                        "b2_fwd_bwd_ms_mean": round(float(np.mean(b2_ms_samples)), 3) if b2_ms_samples else None,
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
    finally:
        if prefetch_ex is not None:
            prefetch_ex.shutdown(wait=False)


def _parallel_worker(
    rank: int,
    pool: D2P4x4DataPool,
    variants: Tuple[str, str],
    args: argparse.Namespace,
) -> None:
    variant = variants[rank]
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    run_variant_training(pool, variant, args, device)


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", type=str, default=None, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument(
        "--parallel-both",
        action="store_true",
        help="Load ONE shared-RAM 53.7GB pool and train d41_graph (cuda:0) + d41_full (cuda:1) in parallel!",
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--d2-ckpt", type=Path, default=D2_E38B_ENCODER_EMA_CKPT)
    p.add_argument("--d4-warmup-ckpt", type=Path, default=D4_WARMUP_CKPT)
    p.add_argument("--total-steps", type=int, default=D41_TRAIN_STEPS)
    p.add_argument("--rank", type=int, default=BILINEAR_RANK)
    p.add_argument("--gamma-dyn", type=float, default=HYBRID_GAMMA_DYN)
    p.add_argument("--null-prior-ratio", type=float, default=HYBRID_NULL_PRIOR_RATIO)
    p.add_argument("--lambda-rel", type=float, default=SPATIAL_REL_LAMBDA)
    p.add_argument("--rel-warmup-steps", type=int, default=SPATIAL_REL_WARMUP_STEPS)
    p.add_argument("--enc-lr", type=float, default=D41_ENC_LR)
    p.add_argument("--head-lr", type=float, default=D41_HEAD_LR)
    p.add_argument("--weight-decay", type=float, default=PRETRAIN_WEIGHT_DECAY)
    p.add_argument("--grad-clip", type=float, default=PRETRAIN_GRAD_CLIP)
    p.add_argument("--ema-decay", type=float, default=PRETRAIN_EMA_DECAY)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--p4x4-cache-dir", type=Path, default=DINOV2_P4X4_CACHE_DIR)
    p.add_argument("--s4-cache-dir", type=Path, default=DINOV2_S4_CACHE_DIR)
    p.add_argument("--gpu-resident", action="store_true")
    p.add_argument("--skip-export", action="store_true")
    args = p.parse_args()

    if args.parallel_both:
        assert not args.gpu_resident, "--parallel-both uses shared CPU RAM (zero VRAM pool, zero OOM!)"
        assert torch.cuda.device_count() >= 2, (
            f"--parallel-both requires 2 visible GPUs (got {torch.cuda.device_count()})"
        )
        pool = D2P4x4DataPool(
            p4x4_cache_dir=args.p4x4_cache_dir,
            s4_cache_dir=args.s4_cache_dir,
            share_memory=True,
            storage_device="cpu",
        )
        variants = ("d41_graph", "d41_full")
        mp.spawn(_parallel_worker, args=(pool, variants, args), nprocs=2, join=True)
    else:
        assert args.variant is not None, "Specify --variant or --parallel-both"
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        pool = D2P4x4DataPool(
            p4x4_cache_dir=args.p4x4_cache_dir,
            s4_cache_dir=args.s4_cache_dir,
            share_memory=False,
            storage_device=("cuda:0" if args.gpu_resident else "cpu"),
        )
        run_variant_training(pool, args.variant, args, device)


if __name__ == "__main__":
    main()
