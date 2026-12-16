#!/usr/bin/env python3
"""D4 Pretrainer: Bilinear Predictor Warmup Gate + D4-Bilinear & D4-DynGraph.

Stages:
  1. `--stage warmup`:
       Loads D2 E38-B best checkpoint (`encoder_ema.pt`, frozen Anchor E0 sha=7da3f4dfc0de06bb),
       freezes `local_encoder`, trains ONLY `BilinearDynamicsPredictor` (r=32) for 2,000 steps
       (`B=256`, random sampling), and validates non-oracle held-out Reuse Gain > Null before
       enabling joint training or Relational Distillation.
  2. `--stage variant --variant d4_bilinear | d4_dyngraph`:
       Branches from the exact same `bilinear_warmup_2000.pt` checkpoint (D2 E38-B encoder +
       validated Bilinear Predictor), trains 12,000 steps (`B=256`, random sampling) with:
         - `d4_bilinear`: Pairwise Dynamics Graph ON,  Relational Distillation OFF
         - `d4_dyngraph`: Pairwise Dynamics Graph ON,  Relational Distillation ON (EMA P^dyn -> P^z)
       Exports D2-compatible `encoder_ema.pt` and `chunk_cache_32x768.pt` for the unmodified
       37.54M Compact Policy.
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

from exp_d.d4 import (
    ANCHOR_GRAD_RATIO_TARGET,
    BILINEAR_BAL_WEIGHT,
    BILINEAR_NULL_MARGIN,
    BILINEAR_NULL_WEIGHT,
    BILINEAR_RANK,
    BILINEAR_SELF_PRED_WEIGHT,
    BILINEAR_TAU_U,
    D2_E38B_ENCODER_EMA_CKPT,
    D4_EMA_INTERNAL_DECAY,
    D4_ENC_LR,
    D4_HEAD_LR,
    D4_NULL_PRECALIB_STEPS,
    D4_TRAIN_STEPS,
    D4_W_LAM,
    D4_W_PAIR,
    D4_WARMUP_STEPS,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    LAMBDA_ANCHOR_INIT,
    LAMBDA_REG,
    NUM_SPATIAL_TOKENS,
    PRETRAIN_BATCH_SIZE,
    PRETRAIN_EMA_DECAY,
    PRETRAIN_GRAD_CLIP,
    PRETRAIN_WEIGHT_DECAY,
    RELDISTILL_LAMBDA,
    RELDISTILL_WARMUP_STEPS,
    STATE_DIM,
    STATIC_ALPHA,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
    warmup_dir,
)
from exp_d.d4.model import (
    D4BehaviorModel,
    build_cross_episode_mask,
    compute_dynamics_distribution,
    load_d2_e38b_into_d4,
)


def _gini(x: torch.Tensor) -> float:
    """Compute Gini coefficient of non-negative 1D donor usage vector."""
    v = x.detach().float().clamp_min(0.0).sort().values
    n = v.numel()
    s = float(v.sum().item())
    if n == 0 or s <= 1e-12:
        return 0.0
    idx = torch.arange(1, n + 1, device=v.device, dtype=torch.float32)
    return float(((2.0 * idx - n - 1.0) * v).sum().item() / (n * s))


@torch.inference_mode()
def evaluate_d4_validation(
    raw_model: D4BehaviorModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    """Read-only held-out validation on Chain val (512) + Combo val (512).

    Reports BOTH oracle dynamics-graph upper bounds AND strictly non-oracle held-out
    predictive gains (Random donor, Cosine Top-1 / Top-5, and Student P^z Top-1 / Expected).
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

        # Pairwise dynamics matrix on all N x N pairs
        pw = raw_model.bilinear_pred.compute_pairwise_matrix(
            CTX, TGT, Z_op, z_op_self_detached=Z_op
        )
        E_null = pw["E_null"]      # (N,)
        E_ij = pw["E_ij"]          # (N, N)
        u_ij = pw["u_ij"]          # (N, N)
        E_self = pw["E_self"]      # (N,)

        valid = build_cross_episode_mask(ep, ep)
        P_dyn, W_don = compute_dynamics_distribution(
            u_ij, valid, tau_u=raw_model.tau_u, null_margin=raw_model.null_margin
        )

        var_t = float((TGT - TGT.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())
        e_null_m = float(E_null.mean().item())
        e_self_m = float(E_self.mean().item())
        e_pair_exp = float(((P_dyn[:, :N] * E_ij).sum(dim=-1) + P_dyn[:, N] * E_null).mean().item())
        e_don_exp = float((W_don * E_ij).sum(dim=-1).mean().item())

        # Oracle top-1 donor by u_ij
        u_masked = u_ij.masked_fill(~valid, -1e9)
        top1_u_val, top1_u_idx = u_masked.max(dim=-1)
        e_top1_u = float(E_ij.gather(1, top1_u_idx[:, None]).squeeze(-1).mean().item())

        # Non-oracle 1: Random cross-episode donor
        e_rand = float(
            ((E_ij * valid.float()).sum(dim=-1) / valid.float().sum(dim=-1).clamp_min(1.0)).mean().item()
        )

        # Non-oracle 2: Cosine similarity on z_op (zero access to target y_i!)
        zn = F.normalize(Z_op.reshape(N, -1), dim=-1, eps=1e-6)
        cos_mat = (zn @ zn.T).masked_fill(~valid, -1e9)
        cos_top1_idx = cos_mat.argmax(dim=-1)
        e_cos_top1 = float(E_ij.gather(1, cos_top1_idx[:, None]).squeeze(-1).mean().item())
        u_cos_top1 = float(u_ij.gather(1, cos_top1_idx[:, None]).squeeze(-1).mean().item())

        _, cos_top5_idx = torch.topk(cos_mat, k=5, dim=-1)
        e_cos_top5 = float(E_ij.gather(1, cos_top5_idx).mean().item())
        u_cos_top5 = float(u_ij.gather(1, cos_top5_idx).mean().item())

        # Utility distribution & graph health
        u_valid = u_ij[valid]
        q_vals = torch.quantile(
            u_valid, torch.tensor([0.50, 0.90, 0.95, 0.99], device=device)
        ).tolist()
        col_sum = P_dyn[:, :N].sum(dim=0)
        col_mean = W_don.mean(dim=0).clamp_min(1e-7)
        col_ent_norm = float(-(col_mean * col_mean.log()).sum().item() / max(math.log(float(N)), 1e-6))
        top1_counts = torch.bincount(top1_u_idx, minlength=N).float()
        st_mat = (tid[:, None] == tid[None, :]).float()

        bm_stat: Dict[str, Any] = {
            "z_op": g_op,
            "z_ctx": g_ctx,
            "null_mse": round(e_null_m, 5),
            "null_r2": round(1.0 - e_null_m / var_t, 4),
            "self_mse": round(e_self_m, 5),
            "self_r2": round(1.0 - e_self_m / var_t, 4),
            "pair_exp_mse": round(e_pair_exp, 5),
            "pair_exp_r2": round(1.0 - e_pair_exp / var_t, 4),
            "pair_gain_over_null": round(e_null_m - e_pair_exp, 5),
            "don_exp_r2": round(1.0 - e_don_exp / var_t, 4),
            "top1_u_oracle_r2": round(1.0 - e_top1_u / var_t, 4),
            "top1_u_oracle_gain": round(e_null_m - e_top1_u, 5),
            "rand_donor_r2": round(1.0 - e_rand / var_t, 4),
            "cos_top1_r2": round(1.0 - e_cos_top1 / var_t, 4),
            "cos_top1_gain_over_null": round(e_null_m - e_cos_top1, 5),
            "cos_top1_gain_over_rand": round(e_rand - e_cos_top1, 5),
            "cos_top1_mean_u": round(u_cos_top1, 4),
            "cos_top5_r2": round(1.0 - e_cos_top5 / var_t, 4),
            "cos_top5_gain_over_null": round(e_null_m - e_cos_top5, 5),
            "cos_top5_mean_u": round(u_cos_top5, 4),
            "u_p50": round(float(q_vals[0]), 4),
            "u_p90": round(float(q_vals[1]), 4),
            "u_p95": round(float(q_vals[2]), 4),
            "u_p99": round(float(q_vals[3]), 4),
            "u_top1_mean": round(float(top1_u_val.mean().item()), 4),
            "pos_pair_frac": round(float((u_valid > 0.0).float().mean().item()), 4),
            "null_prob_mean": round(float(P_dyn[:, N].mean().item()), 4),
            "null_top1_frac": round(float((P_dyn.argmax(dim=-1) == N).float().mean().item()), 4),
            "dyn_max_in_deg": round(float(col_sum.max().item()), 3),
            "dyn_top1_hub_max_frac": round(float(top1_counts.max().item() / N), 4),
            "dyn_gini": round(_gini(col_sum), 4),
            "dyn_col_ent_norm": round(col_ent_norm, 4),
            "val_same_task_w_frac": round(float((W_don * st_mat).sum(dim=-1).mean().item()), 4),
        }

        # Non-oracle 3: Student P^z (D4-DynGraph only — zero access to target y_i!)
        if raw_model.rel_distill_enabled and raw_model.rel_distill is not None:
            logits_all, _, tau_z = raw_model.rel_distill.compute_student_logits(Z_op, Z_op, valid)
            valid_ext = torch.cat([valid, torch.ones((N, 1), device=device, dtype=torch.bool)], dim=-1)
            P_z = torch.softmax(logits_all.masked_fill(~valid_ext, -1e9), dim=-1)
            pz_top1_idx = P_z[:, :N].argmax(dim=-1)
            e_pz_top1 = float(E_ij.gather(1, pz_top1_idx[:, None]).squeeze(-1).mean().item())
            u_pz_top1 = float(u_ij.gather(1, pz_top1_idx[:, None]).squeeze(-1).mean().item())
            e_pz_exp = float(((P_z[:, :N] * E_ij).sum(dim=-1) + P_z[:, N] * E_null).mean().item())

            _, pz_top5_idx = torch.topk(P_z[:, :N], k=5, dim=-1)
            e_pz_top5 = float(E_ij.gather(1, pz_top5_idx).mean().item())
            u_pz_top5 = float(u_ij.gather(1, pz_top5_idx).mean().item())

            # KL(P_dyn || P_z) on val
            log_pz = F.log_softmax(logits_all.masked_fill(~valid_ext, -1e9), dim=-1)
            nz = valid_ext & (P_dyn > 1e-12)
            log_pt = torch.where(nz, P_dyn.clamp_min(1e-12).log(), torch.zeros_like(P_dyn))
            val_kl = float(torch.where(nz, P_dyn * (log_pt - log_pz), torch.zeros_like(P_dyn)).sum(dim=-1).mean().item())

            pz_col_sum = P_z[:, :N].sum(dim=0)
            pz_t1_counts = torch.bincount(pz_top1_idx, minlength=N).float()
            bm_stat.update(
                {
                    "pz_val_kl": round(val_kl, 4),
                    "pz_tau_z": round(float(tau_z.item()), 4),
                    "pz_top1_r2": round(1.0 - e_pz_top1 / var_t, 4),
                    "pz_top1_gain_over_null": round(e_null_m - e_pz_top1, 5),
                    "pz_top1_gain_over_cos": round(e_cos_top1 - e_pz_top1, 5),
                    "pz_top1_mean_u": round(u_pz_top1, 4),
                    "pz_top5_r2": round(1.0 - e_pz_top5 / var_t, 4),
                    "pz_top5_mean_u": round(u_pz_top5, 4),
                    "pz_exp_r2": round(1.0 - e_pz_exp / var_t, 4),
                    "pz_exp_gain_over_null": round(e_null_m - e_pz_exp, 5),
                    "pz_null_prob_mean": round(float(P_z[:, N].mean().item()), 4),
                    "pz_null_top1_frac": round(float((P_z.argmax(dim=-1) == N).float().mean().item()), 4),
                    "pz_max_in_deg": round(float(pz_col_sum.max().item()), 3),
                    "pz_top1_hub_max_frac": round(float(pz_t1_counts.max().item() / N), 4),
                    "pz_gini": round(_gini(pz_col_sum), 4),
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
        "mean_null_r2": round(float(np.mean([per_bm[b]["null_r2"] for b in bms])), 4),
        "mean_self_r2": round(float(np.mean([per_bm[b]["self_r2"] for b in bms])), 4),
        "mean_pair_exp_r2": round(float(np.mean([per_bm[b]["pair_exp_r2"] for b in bms])), 4),
        "mean_pair_gain_over_null": round(float(np.mean([per_bm[b]["pair_gain_over_null"] for b in bms])), 5),
        "mean_top1_u_oracle_r2": round(float(np.mean([per_bm[b]["top1_u_oracle_r2"] for b in bms])), 4),
        "mean_rand_donor_r2": round(float(np.mean([per_bm[b]["rand_donor_r2"] for b in bms])), 4),
        "mean_cos_top1_r2": round(float(np.mean([per_bm[b]["cos_top1_r2"] for b in bms])), 4),
        "mean_cos_top1_gain_over_null": round(float(np.mean([per_bm[b]["cos_top1_gain_over_null"] for b in bms])), 5),
        "mean_cos_top5_r2": round(float(np.mean([per_bm[b]["cos_top5_r2"] for b in bms])), 4),
        "mean_cos_top5_gain_over_null": round(float(np.mean([per_bm[b]["cos_top5_gain_over_null"] for b in bms])), 5),
        "mean_null_prob": round(float(np.mean([per_bm[b]["null_prob_mean"] for b in bms])), 4),
        "mean_dyn_max_in_deg": round(float(np.mean([per_bm[b]["dyn_max_in_deg"] for b in bms])), 3),
    }
    if raw_model.rel_distill_enabled and raw_model.rel_distill is not None:
        out["mean_pz_top1_r2"] = round(float(np.mean([per_bm[b]["pz_top1_r2"] for b in bms])), 4)
        out["mean_pz_top1_gain_over_null"] = round(
            float(np.mean([per_bm[b]["pz_top1_gain_over_null"] for b in bms])), 5
        )
        out["mean_pz_top1_gain_over_cos"] = round(
            float(np.mean([per_bm[b]["pz_top1_gain_over_cos"] for b in bms])), 5
        )
        out["mean_pz_exp_r2"] = round(float(np.mean([per_bm[b]["pz_exp_r2"] for b in bms])), 4)
        out["mean_pz_val_kl"] = round(float(np.mean([per_bm[b]["pz_val_kl"] for b in bms])), 4)
        out["mean_pz_null_prob"] = round(float(np.mean([per_bm[b]["pz_null_prob_mean"] for b in bms])), 4)
    return out


def _calibrate_anchor_grad_ratio(
    raw_model: D4BehaviorModel,
    batch_gpu: Dict[str, torch.Tensor],
    *,
    w_pair: float,
    w_rel: float,
    target_ratio: float = ANCHOR_GRAD_RATIO_TARGET,
    min_lambda: float = 0.05,
    max_lambda: float = 4.0,
) -> Tuple[float, Dict[str, float]]:
    """Keep `||grad_enc(w_anchor * L_anchor)|| == 0.25 * ||grad_enc(w_pair*L_pair + w_rel*L_rel)||`."""
    raw_model.train()
    raw_model.state_encoder_ema.eval()
    raw_model.local_encoder_ema.eval()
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
        w_pair=w_pair,
        w_rel=w_rel,
        w_anchor=1.0,
        w_reg=0.0,
    )
    g_pair = torch.autograd.grad(out["weighted_pair"], enc_params, retain_graph=True, allow_unused=True)
    n_pair = math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in g_pair if g is not None))

    if w_rel > 0.0 and raw_model.rel_distill_enabled:
        g_rel = torch.autograd.grad(out["weighted_rel"], enc_params, retain_graph=True, allow_unused=True)
        n_rel = math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in g_rel if g is not None))
        comb_loss = out["weighted_pair"] + out["weighted_rel"]
        g_comb = torch.autograd.grad(comb_loss, enc_params, retain_graph=True, allow_unused=True)
        n_comb = math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in g_comb if g is not None))
    else:
        n_rel = 0.0
        n_comb = n_pair

    g_anc = torch.autograd.grad(out["raw_anc"], enc_params, retain_graph=False, allow_unused=True)
    n_anc = math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in g_anc if g is not None))
    if n_anc > 1e-8 and n_comb > 1e-8:
        lam_new = float(np.clip(target_ratio * n_comb / n_anc, min_lambda, max_lambda))
    else:
        lam_new = LAMBDA_ANCHOR_INIT
    raw_model.zero_grad(set_to_none=True)
    return lam_new, {
        "grad_norm_pair": round(n_pair, 5),
        "grad_norm_rel": round(n_rel, 5),
        "grad_norm_comb": round(n_comb, 5),
        "grad_norm_anchor_raw": round(n_anc, 5),
        "calibrated_lambda_anchor": round(lam_new, 5),
    }


def _save_encoder_ema(
    raw_model: D4BehaviorModel,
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
    raw_model: D4BehaviorModel,
    ema: Optional[EMAModel],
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
        "bilinear_pred": {k: v.detach().cpu() for k, v in raw_model.bilinear_pred.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "extra_state": extra_state,
        "config": config,
        "val_metrics": val_m,
    }
    if ema is not None:
        payload["ema"] = ema.state_dict()
    atomic_torch_save(payload, out_path)


def run_warmup_gate(pool: D2P4x4DataPool, args: argparse.Namespace, device: torch.device) -> None:
    """Stage 1 Gate: Freeze D2 E38-B encoder, train & verify Bilinear Predictor on held-out pairs."""
    run_dir = Path(args.output_dir) if args.output_dir else warmup_dir(args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.monotonic()
    raw_model = D4BehaviorModel(
        init_seed=args.seed,
        rel_distill_enabled=False,
        bilinear_rank=args.rank,
        tau_u=args.tau_u,
        null_margin=args.null_margin,
        self_pred_weight=args.self_pred_weight,
        null_weight=BILINEAR_NULL_WEIGHT,
        bal_weight=BILINEAR_BAL_WEIGHT,
        dropout=ENC_DROPOUT,
    )
    init_info = load_d2_e38b_into_d4(raw_model, args.d2_ckpt)
    raw_model = raw_model.to(device)

    # Freeze everything EXCEPT bilinear_pred
    for p in raw_model.parameters():
        p.requires_grad_(False)
    for p in raw_model.bilinear_pred.parameters():
        p.requires_grad_(True)

    trainable_params = [p for p in raw_model.bilinear_pred.parameters() if p.requires_grad]
    enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
    bilin_params_n = sum(p.numel() for p in trainable_params)

    total_steps = int(args.warmup_steps)
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.warmup_lr, betas=(0.95, 0.999), weight_decay=args.weight_decay
    )
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.05 * total_steps)), num_training_steps=total_steps
    )
    ema = EMAModel(
        trainable_params,
        decay=0.995,
        min_decay=0.0,
        update_after_step=0,
        use_ema_warmup=False,
        inv_gamma=1.0,
        power=0.75,
        foreach=True,
    ).to(device)

    config: Dict[str, Any] = {
        "experiment": "d4_bilinear_warmup_gate",
        "stage": "warmup",
        "seed": int(args.seed),
        "warmup_steps": total_steps,
        "batch_size": int(PRETRAIN_BATCH_SIZE),
        "sampling": "random",
        "bilinear_rank": int(args.rank),
        "tau_u": float(args.tau_u),
        "null_margin": float(args.null_margin),
        "self_pred_weight": float(args.self_pred_weight),
        "warmup_lr": float(args.warmup_lr),
        "encoder_params": int(enc_params_n),
        "bilinear_pred_params": int(bilin_params_n),
        "d2_init": init_info,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[D4:warmup/s{args.seed}] enc={enc_params_n/1e6:.2f}M (FROZEN) | "
        f"bilin={bilin_params_n/1e6:.2f}M (r={args.rank}) | steps={total_steps} | "
        f"E0={init_info['anchor_e0_sha256']} | {config['device_name']}",
        flush=True,
    )

    seed_everything(args.seed + 4000)
    data_rng = np.random.default_rng(args.seed + 40000)
    history: List[Dict[str, Any]] = []
    b2_ms_samples: List[float] = []
    acc = {"tot": 0.0, "pair_r2": 0.0, "null_r2": 0.0, "self_r2": 0.0, "gain": 0.0, "p_null": 0.0}
    acc_n = 0
    t_win = time.monotonic()
    eval_steps = set(range(args.warmup_eval_every, total_steps + 1, args.warmup_eval_every)) | {total_steps}

    for step in range(1, total_steps + 1):
        batch = pool.gather_rank_batch("random", data_rng, rank=0, world_size=1)
        cc = batch["clip_curr"].to(device, non_blocking=True).float()
        cf = batch["clip_fut"].to(device, non_blocking=True).float()
        ep = batch["ep_ids"].to(device, non_blocking=True)
        tid = batch["task_ids_diag"].to(device, non_blocking=True)

        raw_model.eval()
        raw_model.bilinear_pred.train()
        optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                z_op = raw_model.extract_z_op(raw_model.encode_local_behavior(cc)).float()
            anc = raw_model.encode_e38b_anchor_signals(cc, None, cf, None)
            ctx_loc, tgt_loc = anc["ctx_reuse"], anc["tgt_reuse"]

        if step <= int(D4_NULL_PRECALIB_STEPS):
            # Phase 1a: Pre-calibrate Null baseline b_net cleanly so E[y_i - b_i] ~ 0 before U_net/v_net move!
            b_pred = raw_model.bilinear_pred.predict_null(ctx_loc)
            loss = (tgt_loc.float() - b_pred).square().mean()
            with torch.no_grad():
                tvar = (tgt_loc.float() - tgt_loc.float().mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
                nr2 = 1.0 - loss / tvar
                zero_t = loss.new_zeros(())
                pstats = {
                    "bilin_pair_r2": nr2,
                    "bilin_null_r2": nr2,
                    "bilin_self_r2": nr2,
                    "bilin_gain_over_null": zero_t,
                    "bilin_null_prob": zero_t + 1.0,
                }
            loss.backward()
        else:
            measure_b2 = (step > int(D4_NULL_PRECALIB_STEPS) + 50 and step <= int(D4_NULL_PRECALIB_STEPS) + 150)
            if measure_b2 and device.type == "cuda":
                torch.cuda.synchronize(device)
                t_b2 = time.perf_counter()

            loss, pstats = raw_model.bilinear_pred.forward_loss(
                ctx_loc,
                tgt_loc,
                z_op,
                z_op,
                ep,
                ep,
                tau_u=raw_model.tau_u,
                null_margin=raw_model.null_margin,
                self_pred_weight=raw_model.self_pred_weight,
                null_weight=raw_model.null_weight,
                bal_weight=raw_model.bal_weight,
                task_query_diag=tid,
                task_donor_diag=tid,
            )
            loss.backward()
            if measure_b2 and device.type == "cuda":
                torch.cuda.synchronize(device)
                b2_ms_samples.append(1000.0 * (time.perf_counter() - t_b2))

        torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
        optimizer.step()
        lr_scheduler.step()
        ema.step(trainable_params)

        acc["tot"] += float(loss.detach().item())
        acc["pair_r2"] += float(pstats["bilin_pair_r2"].item())
        acc["null_r2"] += float(pstats["bilin_null_r2"].item())
        acc["self_r2"] += float(pstats["bilin_self_r2"].item())
        acc["gain"] += float(pstats["bilin_gain_over_null"].item())
        acc["p_null"] += float(pstats["bilin_null_prob"].item())
        acc_n += 1

        if (step % 200 == 0) and (step not in eval_steps):
            ips = acc_n / max(time.monotonic() - t_win, 1e-6)
            print(
                f"[D4:warmup] step={step}/{total_steps} ({ips:.2f} it/s) "
                f"tot={acc['tot']/acc_n:.4f} pair_r2={acc['pair_r2']/acc_n:.3f} "
                f"null_r2={acc['null_r2']/acc_n:.3f} self_r2={acc['self_r2']/acc_n:.3f} "
                f"gain={acc['gain']/acc_n:+.4f} p_null={acc['p_null']/acc_n:.3f}",
                flush=True,
            )

        if step in eval_steps:
            ips = acc_n / max(time.monotonic() - t_win, 1e-6)
            backup = [p.detach().clone() for p in trainable_params]
            ema.copy_to(trainable_params)
            val_m = evaluate_d4_validation(raw_model, pool.val_packs, device)
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
            rec = {
                "step": step,
                "elapsed_sec": round(time.monotonic() - t_start, 1),
                "it_per_sec": round(ips, 2),
                "peak_vram_gib": round(peak_gb, 2),
                "train_avg": {k: round(v / max(acc_n, 1), 5) for k, v in acc.items()},
                "val": val_m,
            }
            history.append(rec)
            print(
                f"[D4 Val:warmup] step={step}/{total_steps} ({ips:.2f} it/s) "
                f"null_r2={val_m['mean_null_r2']:.4f} | self_r2={val_m['mean_self_r2']:.4f} | "
                f"pair_r2={val_m['mean_pair_exp_r2']:.4f} (gain={val_m['mean_pair_gain_over_null']:+.4f}) | "
                f"NON-ORACLE cos_t1_r2={val_m['mean_cos_top1_r2']:.4f} (gain={val_m['mean_cos_top1_gain_over_null']:+.4f}) "
                f"cos_t5_r2={val_m['mean_cos_top5_r2']:.4f} rand_r2={val_m['mean_rand_donor_r2']:.4f} | "
                f"p_null={val_m['mean_null_prob']:.3f} max_in={val_m['mean_dyn_max_in_deg']:.2f} VRAM={peak_gb:.1f}GiB",
                flush=True,
            )

            if step == total_steps:
                # Save EMA weights of warmed-up Bilinear Predictor!
                raw_model.sync_bilinear_ema()
                gate_pass = (
                    (val_m["mean_cos_top1_gain_over_null"] > 0.01)
                    and (val_m["mean_pair_gain_over_null"] > 0.02)
                    and (val_m["mean_cos_top1_r2"] > val_m["mean_null_r2"])
                    and (val_m["mean_cos_top1_r2"] > val_m["mean_rand_donor_r2"] + 0.05)
                )
                gate_info = {
                    "gate_pass": bool(gate_pass),
                    "mean_null_r2": val_m["mean_null_r2"],
                    "mean_cos_top1_r2": val_m["mean_cos_top1_r2"],
                    "mean_cos_top1_gain_over_null": val_m["mean_cos_top1_gain_over_null"],
                    "mean_cos_top5_r2": val_m["mean_cos_top5_r2"],
                    "mean_cos_top5_gain_over_null": val_m["mean_cos_top5_gain_over_null"],
                    "mean_pair_exp_r2": val_m["mean_pair_exp_r2"],
                    "mean_pair_gain_over_null": val_m["mean_pair_gain_over_null"],
                    "mean_rand_donor_r2": val_m["mean_rand_donor_r2"],
                    "b2_fwd_bwd_ms_mean": round(float(np.mean(b2_ms_samples)), 3) if b2_ms_samples else None,
                }
                _save_full_ckpt(
                    raw_model,
                    ema,
                    optimizer,
                    lr_scheduler,
                    config,
                    step,
                    val_m,
                    gate_info,
                    run_dir / f"bilinear_warmup_{step}.pt",
                )
                atomic_write_json(
                    {
                        "config": config,
                        "gate": gate_info,
                        "peak_vram_gib": round(peak_gb, 2),
                        "elapsed_sec": round(time.monotonic() - t_start, 1),
                        "history": history,
                    },
                    run_dir / "metrics.json",
                )
                print(
                    f"[D4:warmup] GATE={'PASS' if gate_pass else 'FAIL'} | "
                    f"b2_ms={gate_info['b2_fwd_bwd_ms_mean']} ms/step | "
                    f"cos_t1_r2={val_m['mean_cos_top1_r2']:.4f} vs null_r2={val_m['mean_null_r2']:.4f} "
                    f"(gain={val_m['mean_cos_top1_gain_over_null']:+.5f})",
                    flush=True,
                )

            for p, b in zip(trainable_params, backup):
                p.data.copy_(b)
            acc = {k: 0.0 for k in acc}
            acc_n = 0
            t_win = time.monotonic()


def run_variant_training(pool: D2P4x4DataPool, args: argparse.Namespace, device: torch.device) -> None:
    """Stage 2: Train `d4_bilinear` or `d4_dyngraph` branching from validated `bilinear_warmup_2000.pt`."""
    spec = VARIANT_SPECS[args.variant]
    rel_enabled = bool(spec["rel_distill"])
    run_dir = Path(args.output_dir) if args.output_dir else variant_pretrain_dir(args.variant, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    warmup_ckpt = (
        Path(args.warmup_ckpt)
        if args.warmup_ckpt
        else (warmup_dir(args.seed) / f"bilinear_warmup_{args.warmup_steps}.pt")
    )
    assert warmup_ckpt.is_file(), f"Missing Bilinear Predictor warmup checkpoint: {warmup_ckpt}"
    w_pl = torch.load(warmup_ckpt, map_location="cpu", weights_only=False)
    gate_pass = bool(w_pl.get("extra_state", {}).get("gate_pass", False))
    if rel_enabled and (not gate_pass) and (not args.allow_unverified_gate):
        raise RuntimeError(
            f"Refusing to run {args.variant} (RelDistill ON): Bilinear Predictor warmup gate FAILED! "
            f"Check {warmup_ckpt.parent / 'metrics.json'} first."
        )

    t_start = time.monotonic()
    raw_model = D4BehaviorModel(
        init_seed=args.seed,
        rel_distill_enabled=rel_enabled,
        bilinear_rank=args.rank,
        tau_u=args.tau_u,
        null_margin=args.null_margin,
        self_pred_weight=args.self_pred_weight,
        null_weight=BILINEAR_NULL_WEIGHT,
        bal_weight=BILINEAR_BAL_WEIGHT,
        dropout=ENC_DROPOUT,
    )
    init_info = load_d2_e38b_into_d4(raw_model, args.d2_ckpt)
    raw_model.bilinear_pred.load_state_dict(w_pl["bilinear_pred"], strict=True)
    raw_model.sync_bilinear_ema()
    raw_model = raw_model.to(device)

    anchor_sha = init_info["anchor_e0_sha256"]

    # Separate param groups: pretrained backbone/LAM/anchor at enc_lr, new D4 heads at head_lr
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
        "experiment": "d4_pairwise_dynamics_graph",
        "variant": str(args.variant),
        "label": str(spec["label"]),
        "pairwise_graph": True,
        "rel_distill": rel_enabled,
        "sampling": "random",
        "in_batch_b2_only": True,
        "seed": int(args.seed),
        "total_steps": total_steps,
        "batch_size_global": int(PRETRAIN_BATCH_SIZE),
        "encoder_params": int(enc_params_n),
        "bilinear_pred_params": int(bilin_params_n),
        "rel_distill_params": int(rel_params_n),
        "total_trainable_params": int(tot_train_n),
        "num_spatial_tokens": int(NUM_SPATIAL_TOKENS),
        "embed_dim": int(DINO_DIM),
        "bilinear_rank": int(args.rank),
        "tau_u": float(args.tau_u),
        "null_margin": float(args.null_margin),
        "self_pred_weight": float(args.self_pred_weight),
        "lambda_rel": float(args.lambda_rel) if rel_enabled else 0.0,
        "rel_warmup_steps": int(args.rel_warmup_steps) if rel_enabled else 0,
        "w_lam": float(D4_W_LAM),
        "w_pair": float(D4_W_PAIR),
        "w_reg": float(LAMBDA_REG),
        "enc_lr": float(args.enc_lr),
        "head_lr": float(args.head_lr),
        "weight_decay": float(args.weight_decay),
        "ema_decay": float(args.ema_decay),
        "anchor_e0_sha256": anchor_sha,
        "target_y_rms": round(float(raw_model.target_y_rms.item()), 6),
        "d2_init": init_info,
        "warmup_ckpt": str(warmup_ckpt),
        "warmup_gate_pass": gate_pass,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[D4:{args.variant}/s{args.seed}] enc={enc_params_n/1e6:.2f}M bilin={bilin_params_n/1e6:.2f}M "
        f"rel={rel_params_n/1e6:.2f}M tot={tot_train_n/1e6:.2f}M | rel_distill={rel_enabled} "
        f"(lam_rel={config['lambda_rel']}) | steps={total_steps} | E0={anchor_sha} | {config['device_name']}",
        flush=True,
    )

    # Identical random data stream across both variants for clean apples-to-apples comparison
    seed_everything(args.seed + 5000)
    data_rng = np.random.default_rng(args.seed + 50000)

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

    acc_keys = ("tot", "lam", "pair", "pair_r2", "null_r2", "gain", "p_null", "rel", "rel_t1", "anc", "reg")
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
                    w_pair=D4_W_PAIR,
                    w_rel=w_rel_cur,
                )
                ginfo["step"] = step
                grad_history.append(ginfo)
                lambda_anchor_calib = lam_new
                print(
                    f"[D4:{args.variant}] GradCalib @step={step}: pair_g={ginfo['grad_norm_pair']:.4f} "
                    f"rel_g={ginfo['grad_norm_rel']:.4f} anc_g={ginfo['grad_norm_anchor_raw']:.4f} "
                    f"-> lambda_anchor={lam_new:.4f}",
                    flush=True,
                )

            raw_model.train()
            raw_model.state_encoder_ema.eval()
            raw_model.local_encoder_ema.eval()
            raw_model.anchor_encoder.eval()
            raw_model.bilinear_pred_ema.eval()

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
                w_lam=D4_W_LAM,
                w_pair=D4_W_PAIR,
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
            raw_model.update_internal_ema(decay=D4_EMA_INTERNAL_DECAY)

            acc["tot"] += float(loss.detach().item())
            acc["lam"] += float(out["raw_lam"].detach().item())
            acc["pair"] += float(out["raw_pair"].detach().item())
            acc["pair_r2"] += float(out["pair_stats"]["bilin_pair_r2"].item())
            acc["null_r2"] += float(out["pair_stats"]["bilin_null_r2"].item())
            acc["gain"] += float(out["pair_stats"]["bilin_gain_over_null"].item())
            acc["p_null"] += float(out["pair_stats"]["bilin_null_prob"].item())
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
                    f"[D4:{args.variant}] step={step}/{total_steps} ({ips:.2f} it/s) "
                    f"tot={acc['tot']/acc_n:.4f} pair_r2={acc['pair_r2']/acc_n:.3f} "
                    f"null_r2={acc['null_r2']/acc_n:.3f} gain={acc['gain']/acc_n:+.4f} "
                    f"p_null={acc['p_null']/acc_n:.3f}{rel_s} anc={acc['anc']/acc_n:.4f} "
                    f"lr={lr_scheduler.get_last_lr()[0]:.2e} ({time.monotonic()-t_start:.0f}s)",
                    flush=True,
                )

            if step in eval_steps:
                ips = acc_n / max(time.monotonic() - t_win, 1e-6)
                backup = [p.detach().clone() for p in trainable_params]
                ema.copy_to(trainable_params)
                val_m = evaluate_d4_validation(raw_model, pool.val_packs, device)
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
                        f" | pz_t1_r2={val_m['mean_pz_top1_r2']:.4f} "
                        f"(vs_cos={val_m['mean_pz_top1_gain_over_cos']:+.4f}, kl={val_m['mean_pz_val_kl']:.3f})"
                    )
                print(
                    f"[D4 Val:{args.variant}] step={step}/{total_steps} ({ips:.2f} it/s) "
                    f"z_op(eRank={gop['erank_tok']}, std={gop['std_mean']}, aniso={gop['aniso']}) | "
                    f"null_r2={val_m['mean_null_r2']:.4f} pair_r2={val_m['mean_pair_exp_r2']:.4f} "
                    f"cos_t1_r2={val_m['mean_cos_top1_r2']:.4f}{pz_s} | "
                    f"p_null={val_m['mean_null_prob']:.3f} VRAM={peak_gb:.1f}GiB",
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


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=str, required=True, choices=("warmup", "variant"))
    p.add_argument("--variant", type=str, default=None, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--d2-ckpt", type=Path, default=D2_E38B_ENCODER_EMA_CKPT)
    p.add_argument("--warmup-ckpt", type=Path, default=None)
    p.add_argument("--warmup-steps", type=int, default=D4_WARMUP_STEPS)
    p.add_argument("--warmup-eval-every", type=int, default=500)
    p.add_argument("--warmup-lr", type=float, default=3e-4)
    p.add_argument("--total-steps", type=int, default=D4_TRAIN_STEPS)
    p.add_argument("--rank", type=int, default=BILINEAR_RANK)
    p.add_argument("--tau-u", type=float, default=BILINEAR_TAU_U)
    p.add_argument("--null-margin", type=float, default=BILINEAR_NULL_MARGIN)
    p.add_argument("--self-pred-weight", type=float, default=BILINEAR_SELF_PRED_WEIGHT)
    p.add_argument("--lambda-rel", type=float, default=RELDISTILL_LAMBDA)
    p.add_argument("--rel-warmup-steps", type=int, default=RELDISTILL_WARMUP_STEPS)
    p.add_argument("--enc-lr", type=float, default=D4_ENC_LR)
    p.add_argument("--head-lr", type=float, default=D4_HEAD_LR)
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
    p.add_argument("--allow-unverified-gate", action="store_true")
    args = p.parse_args()

    if args.stage == "variant":
        assert args.variant is not None, "--variant is required when --stage=variant"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pool = D2P4x4DataPool(
        p4x4_cache_dir=args.p4x4_cache_dir,
        s4_cache_dir=args.s4_cache_dir,
        share_memory=False,
        storage_device=("cuda:0" if args.gpu_resident else "cpu"),
    )

    if args.stage == "warmup":
        run_warmup_gate(pool, args, device)
    else:
        run_variant_training(pool, args, device)


if __name__ == "__main__":
    main()
