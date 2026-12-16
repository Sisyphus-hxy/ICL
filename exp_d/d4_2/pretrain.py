#!/usr/bin/env python3
"""D4.2 Pretrainer — Phase-aware Behavioral Correspondence Learning (`d2_continue`, `d42_l`, `d42_ln`).

Strictly aligned with D4.1-Full & D2 E38-B:
  - Identical initialization from D2 E38-B 16K EMA (`encoder_ema.pt`) [+ D4 `bilinear_warmup_3000.pt`].
  - Identical 12,000-step budget (+12K -> 28K total), `B=256` (Chain 176 + Combo 80), random sampling.
  - 100% BIT-IDENTICAL primary batch stream `(clip_curr, clip_fut, clip_neg, ep_ids)` across all arms.
  - Separate gradient norm monitoring for `L_local`, `L_stage`, `L_rel`, `L_cf`, and `L_anchor`.
  - Zero drift check on permanently frozen Fixed Anchor `E0` (`sha=7da3f4dfc0de06bb`).
  - Exports D2-compatible `encoder_ema.pt` and optional `chunk_cache_32x768.pt` for the unmodified
    37.54M `D2CompactPolicy`.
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
from exp_d.d2.model import D2BehaviorModel, D2SpatialBehaviorEncoder, make_static_twin_p4x4, module_sha256
from exp_d.d2.pretrain import _compute_token_geom, evaluate_d2_validation, export_frozen_chunk_cache
from exp_d.d4.model import build_cross_episode_mask, compute_dynamics_distribution
from exp_d.d4.pretrain import _gini
from exp_d.d4_1.model import compute_hybrid_edge_distribution

from exp_d.d4_2 import (
    ANCHOR_GRAD_RATIO_TARGET,
    BILINEAR_BAL_WEIGHT,
    BILINEAR_NULL_MARGIN,
    BILINEAR_NULL_WEIGHT,
    BILINEAR_RANK,
    BILINEAR_SELF_PRED_WEIGHT,
    BILINEAR_TAU_U,
    D2_E38B_ENCODER_EMA_CKPT,
    D42_CF_COMPAT_TGT_COS_MAX,
    D42_CF_COMPAT_U_MAX,
    D42_CF_COS_MARGIN,
    D42_CF_COS_WEIGHT,
    D42_CF_LAMBDA,
    D42_CF_MARGIN,
    D42_CF_POS_MIN_U,
    D42_CF_WARMUP_STEPS,
    D42_EMA_INTERNAL_DECAY,
    D42_ENC_LR,
    D42_HEAD_LR,
    D42_LV2_STAGE_U_BETA,
    D42_LV2_STAGE_U_WARMUP_STEPS,
    D42_STAGE_LAMBDA,
    D42_STAGE_NULL_WEIGHT,
    D42_STAGE_TOP1_WEIGHT,
    D42_STAGE_WARMUP_STEPS,
    D42_TRAIN_STEPS,
    D42_W_BILIN,
    D42_W_LAM,
    D42_W_REUSE,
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
    STAGE_PSEUDO_CACHE_PATH,
    STATE_DIM,
    STATIC_ALPHA,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d4_2.data import D42DataPool
from exp_d.d4_2.model import (
    D42BehaviorModel,
    load_d2_and_d4_warmup_into_d42,
    load_d2_for_continue,
)


@torch.inference_mode()
def calibrate_target_y_stage_rms(
    raw_model: D42BehaviorModel,
    pool: D42DataPool,
    device: torch.device,
    seed: int = 42800,
) -> float:
    """Calibrate fixed scalar RMS of frozen E0 Stage Dynamic Target `y_stage = E_0(V_stage) - 0.5 E_0(S(V_stage))`."""
    rng = np.random.default_rng(seed)
    enc = raw_model.anchor_encoder
    enc.eval()
    sq_sum = 0.0
    n_el = 0.0
    for _ in range(8):
        batch = pool.gather_rank_batch("random", rng, rank=0, world_size=1, include_stage=True)
        sc = batch["stage_conf"]
        valid = sc > 0.0
        if not valid.any():
            continue
        cs = batch["clip_stage"][valid].to(device, non_blocking=True).float()
        st = make_static_twin_p4x4(cs, None)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            z0 = raw_model.extract_z_op(enc(cs)).float()
            c0 = raw_model.extract_z_op(enc(st)).float()
        y_raw = z0 - raw_model.static_alpha * c0
        sq_sum += float(y_raw.double().square().sum().item())
        n_el += float(y_raw.numel())
    rms = max(math.sqrt(sq_sum / max(n_el, 1.0)), 1e-3)
    raw_model.target_y_stage_rms.fill_(rms)
    return rms


@torch.inference_mode()
def evaluate_d42_validation(
    raw_model: D42BehaviorModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    """Read-only held-out validation on Chain val (512) + Combo val (512), including stage-level R^2."""
    raw_model.eval()
    per_bm: Dict[str, Any] = {}
    all_zop: List[torch.Tensor] = []
    all_zctx: List[torch.Tensor] = []

    for bm, pack in val_packs.items():
        cc = pack["clip_curr"].to(device).float()
        cf = pack["clip_fut"].to(device).float()
        ep = pack["ep_ids"].to(device)
        tid = pack["task_ids"].to(device)
        has_stage_val = raw_model.stage_enabled and (raw_model.stage_pred is not None) and ("clip_stage" in pack)
        cs = pack["clip_stage"].to(device).float() if has_stage_val else None
        sc = pack["stage_conf"].to(device).float() if has_stage_val else None
        sdt = pack["stage_dt"].to(device).float() if (has_stage_val and "stage_dt" in pack) else None
        N = cc.shape[0]

        zctx_l, zop_l, ctx_l, tgt_l, tst_l = [], [], [], [], []
        for s in range(0, N, 128):
            e = min(s + 128, N)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_t = raw_model.encode_local_behavior(cc[s:e])
            zctx_l.append(raw_model.extract_z_ctx(b_t).float())
            zop_l.append(raw_model.extract_z_op(b_t).float())
            anc_b = raw_model.encode_e38b_anchor_signals(cc[s:e], None, cf[s:e], None)
            ctx_l.append(anc_b["ctx_reuse"])
            tgt_l.append(anc_b["tgt_reuse"])
            if has_stage_val and cs is not None:
                tst_l.append(raw_model.encode_stage_anchor_target(cs[s:e]))

        Z_ctx = torch.cat(zctx_l, dim=0)
        Z_op = torch.cat(zop_l, dim=0)
        CTX = torch.cat(ctx_l, dim=0)
        TGT = torch.cat(tgt_l, dim=0)
        TST = torch.cat(tst_l, dim=0) if has_stage_val else None

        g_ctx = _compute_token_geom(Z_ctx)
        g_op = _compute_token_geom(Z_op)

        pw = raw_model.bilinear_pred.compute_pairwise_matrix(CTX, TGT, Z_op, z_op_self_detached=Z_op)
        E_null_b, E_ij_b, u_ij, E_self_b = pw["E_null"], pw["E_ij"], pw["u_ij"], pw["E_self"]
        valid = build_cross_episode_mask(ep, ep)
        P_dyn, _ = compute_dynamics_distribution(u_ij, valid, tau_u=raw_model.tau_u, null_margin=raw_model.null_margin)

        W_d2, _, _, _, d2_t1_idx = raw_model.reuse_module.compute_relation_weights(Z_op, Z_op, ep, ep)
        z_d2_soft = torch.einsum("bn,nsd->bsd", W_d2, Z_op)
        pred_d2_soft = raw_model.reuse_module.forward_pred(CTX, z_d2_soft)
        pred_d2_t1 = raw_model.reuse_module.forward_pred(CTX, Z_op[d2_t1_idx])
        pred_film_null = raw_model.reuse_module.forward_pred(CTX, torch.zeros_like(Z_op))

        hyb = compute_hybrid_edge_distribution(
            raw_model.reuse_module, Z_op, Z_op, u_ij, ep, ep,
            gamma_dyn=raw_model.gamma_dyn, null_prior_ratio=raw_model.null_prior_ratio, top_k=raw_model.top_k_donors,
        )
        z_hyb_soft = torch.einsum("bn,nsd->bsd", hyb["W_cond"], Z_op)
        pred_hyb_don = raw_model.reuse_module.forward_pred(CTX, z_hyb_soft)

        var_t = float((TGT - TGT.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())
        film_d2_soft_r2 = float(1.0 - (pred_d2_soft - TGT).square().mean().item() / var_t)
        film_d2_t1_r2 = float(1.0 - (pred_d2_t1 - TGT).square().mean().item() / var_t)
        film_hyb_soft_r2 = float(1.0 - (pred_hyb_don - TGT).square().mean().item() / var_t)
        film_null_r2 = float(1.0 - (pred_film_null - TGT).square().mean().item() / var_t)
        l_d2_soft = float(raw_model.reuse_module.per_sample_pred_loss(pred_d2_soft, TGT).mean().item())
        l_hyb_soft = float(raw_model.reuse_module.per_sample_pred_loss(pred_hyb_don, TGT).mean().item())
        l_film_null = float(raw_model.reuse_module.per_sample_pred_loss(pred_film_null, TGT).mean().item())

        e_null_m = float(E_null_b.mean().item())
        e_pair_exp = float(((P_dyn[:, :N] * E_ij_b).sum(dim=-1) + P_dyn[:, N] * E_null_b).mean().item())
        zn = F.normalize(Z_op.reshape(N, -1), dim=-1, eps=1e-6)
        cos_t1_idx = (zn @ zn.T).masked_fill(~valid, -1e9).argmax(dim=-1)
        e_cos_t1 = float(E_ij_b.gather(1, cos_t1_idx[:, None]).squeeze(-1).mean().item())
        e_d2_t1 = float(E_ij_b.gather(1, d2_t1_idx[:, None]).squeeze(-1).mean().item())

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
            "film_d2_gain_over_null": round(l_film_null - l_d2_soft, 5),
            "film_hyb_gain_over_null": round(l_film_null - l_hyb_soft, 5),
            "bilin_null_r2": round(1.0 - e_null_m / var_t, 4),
            "bilin_pair_exp_r2": round(1.0 - e_pair_exp / var_t, 4),
            "bilin_cos_t1_r2": round(1.0 - e_cos_t1 / var_t, 4),
            "bilin_d2_t1_r2": round(1.0 - e_d2_t1 / var_t, 4),
            "hyb_null_prob_mean": round(float(hyb["p_null"].mean().item()), 4),
            "hyb_max_in_deg": round(float(hyb_col_sum.max().item()), 3),
            "hyb_top1_hub_max_frac": round(float(hyb_t1_cnt.max().item() / N), 4),
            "hyb_gini": round(_gini(hyb_col_sum), 4),
            "hyb_col_ent_norm": round(hyb_col_ent, 4),
            "val_same_task_w_d2": round(float((W_d2 * st_mat).sum(dim=-1).mean().item()), 4),
            "val_same_task_w_hyb": round(float((hyb["W_cond"] * st_mat).sum(dim=-1).mean().item()), 4),
        }

        if has_stage_val and TST is not None and sc is not None and raw_model.stage_pred is not None:
            vm = sc > 0.0
            if vm.any():
                ctx_st = raw_model._cond_stage_ctx(CTX, sdt, use_ema=False)
                pred_st_null = raw_model.stage_pred(ctx_st[vm], torch.zeros_like(Z_op[vm]))
                pred_st_d2 = raw_model.stage_pred(ctx_st[vm], z_d2_soft[vm])
                pred_st_hyb = raw_model.stage_pred(ctx_st[vm], z_hyb_soft[vm])
                tst_v = TST[vm]
                var_s = float((tst_v - tst_v.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())
                ls_null = float(raw_model.reuse_module.per_sample_pred_loss(pred_st_null, tst_v).mean().item())
                ls_d2 = float(raw_model.reuse_module.per_sample_pred_loss(pred_st_d2, tst_v).mean().item())
                ls_hyb = float(raw_model.reuse_module.per_sample_pred_loss(pred_st_hyb, tst_v).mean().item())
                bm_stat.update({
                    "stage_null_r2": round(float(1.0 - (pred_st_null - tst_v).square().mean().item() / var_s), 4),
                    "stage_d2_soft_r2": round(float(1.0 - (pred_st_d2 - tst_v).square().mean().item() / var_s), 4),
                    "stage_hyb_soft_r2": round(float(1.0 - (pred_st_hyb - tst_v).square().mean().item() / var_s), 4),
                    "stage_d2_gain_over_null": round(ls_null - ls_d2, 5),
                    "stage_hyb_gain_over_null": round(ls_null - ls_hyb, 5),
                })

        if raw_model.rel_distill_enabled and raw_model.rel_distill is not None:
            logits_all, _, tau_z, alpha = raw_model.rel_distill.compute_student_logits(Z_op, Z_op, valid)
            valid_ext = torch.cat([valid, torch.ones((N, 1), device=device, dtype=torch.bool)], dim=-1)
            P_z = torch.softmax(logits_all.masked_fill(~valid_ext, -1e9), dim=-1)
            pz_t1_idx = P_z[:, :N].argmax(dim=-1)
            e_pz_t1 = float(E_ij_b.gather(1, pz_t1_idx[:, None]).squeeze(-1).mean().item())
            pred_pz_t1 = raw_model.reuse_module.forward_pred(CTX, Z_op[pz_t1_idx])
            film_pz_t1_r2 = float(1.0 - (pred_pz_t1 - TGT).square().mean().item() / var_t)
            log_pz = F.log_softmax(logits_all.masked_fill(~valid_ext, -1e9), dim=-1)
            p_t = hyb["P_ext"]
            nz = valid_ext & (p_t > 1e-12)
            log_pt = torch.where(nz, p_t.clamp_min(1e-12).log(), torch.zeros_like(p_t))
            val_kl = float(torch.where(nz, p_t * (log_pt - log_pz), torch.zeros_like(p_t)).sum(dim=-1).mean().item())
            cell_ent = float(
                -(alpha * alpha.clamp_min(1e-8).log()).sum(dim=-1).mean().item() / math.log(float(NUM_SPATIAL_TOKENS))
            )
            bm_stat.update({
                "pz_val_kl": round(val_kl, 4),
                "pz_tau_z": round(float(tau_z.item()), 4),
                "pz_bilin_t1_r2": round(1.0 - e_pz_t1 / var_t, 4),
                "pz_film_t1_r2": round(film_pz_t1_r2, 4),
                "pz_null_prob_mean": round(float(P_z[:, N].mean().item()), 4),
                "pz_cell_ent_norm": round(cell_ent, 4),
            })
            if has_stage_val and TST is not None and sc is not None and raw_model.stage_pred is not None:
                vm = sc > 0.0
                if vm.any():
                    ctx_st = raw_model._cond_stage_ctx(CTX, sdt, use_ema=False)
                    pred_st_pz = raw_model.stage_pred(ctx_st[vm], Z_op[pz_t1_idx][vm])
                    tst_v = TST[vm]
                    var_s = float((tst_v - tst_v.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())
                    bm_stat["pz_stage_t1_r2"] = round(
                        float(1.0 - (pred_st_pz - tst_v).square().mean().item() / var_s), 4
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
        "mean_hyb_null_prob": round(float(np.mean([per_bm[b]["hyb_null_prob_mean"] for b in bms])), 4),
        "mean_hyb_max_in_deg": round(float(np.mean([per_bm[b]["hyb_max_in_deg"] for b in bms])), 3),
    }
    if all("stage_hyb_soft_r2" in per_bm[b] for b in bms):
        out["mean_stage_d2_soft_r2"] = round(float(np.mean([per_bm[b]["stage_d2_soft_r2"] for b in bms])), 4)
        out["mean_stage_hyb_soft_r2"] = round(float(np.mean([per_bm[b]["stage_hyb_soft_r2"] for b in bms])), 4)
        out["mean_stage_null_r2"] = round(float(np.mean([per_bm[b]["stage_null_r2"] for b in bms])), 4)
    if raw_model.rel_distill_enabled and raw_model.rel_distill is not None:
        out["mean_pz_bilin_t1_r2"] = round(float(np.mean([per_bm[b]["pz_bilin_t1_r2"] for b in bms])), 4)
        out["mean_pz_film_t1_r2"] = round(float(np.mean([per_bm[b]["pz_film_t1_r2"] for b in bms])), 4)
        out["mean_pz_val_kl"] = round(float(np.mean([per_bm[b]["pz_val_kl"] for b in bms])), 4)
        if all("pz_stage_t1_r2" in per_bm[b] for b in bms):
            out["mean_pz_stage_t1_r2"] = round(float(np.mean([per_bm[b]["pz_stage_t1_r2"] for b in bms])), 4)
    return out


def _grad_norm_of(loss: torch.Tensor, params: List[nn.Parameter], *, retain_graph: bool = True) -> float:
    if not loss.requires_grad:
        return 0.0
    gs = torch.autograd.grad(loss, params, retain_graph=retain_graph, allow_unused=True)
    return math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in gs if g is not None))


def _calibrate_d42_grad_norms(
    raw_model: D42BehaviorModel,
    batch_gpu: Dict[str, torch.Tensor],
    *,
    w_reuse: float,
    w_stage: float,
    w_rel: float,
    w_cf: float,
    stage_u_beta: float = 0.0,
    target_anchor_ratio: float = ANCHOR_GRAD_RATIO_TARGET,
    min_lambda: float = 0.05,
    max_lambda: float = 4.0,
) -> Tuple[float, Dict[str, float]]:
    """Separately monitor encoder gradient norms for L_local, L_stage, L_rel, L_cf, and calibrate L_anchor."""
    raw_model.train()
    raw_model.state_encoder_ema.eval()
    raw_model.local_encoder_ema.eval()
    raw_model.reuse_module_ema.eval()
    raw_model.anchor_encoder.eval()
    raw_model.bilinear_pred_ema.eval()
    if raw_model.stage_pred_ema is not None:
        raw_model.stage_pred_ema.eval()
    if raw_model.stage_dt_emb_ema is not None:
        raw_model.stage_dt_emb_ema.eval()
    if raw_model.bilinear_stage_pred_ema is not None:
        raw_model.bilinear_stage_pred_ema.eval()
    enc_params = [p for p in raw_model.local_encoder.parameters() if p.requires_grad]

    out = raw_model(
        clip_curr=batch_gpu["clip_curr"],
        pad_curr=None,
        clip_fut=batch_gpu["clip_fut"],
        pad_fut=None,
        clip_neg=batch_gpu["clip_neg"],
        pad_neg=None,
        ep_local=batch_gpu["ep_ids"],
        clip_stage=batch_gpu.get("clip_stage"),
        stage_conf=batch_gpu.get("stage_conf"),
        stage_dt=batch_gpu.get("stage_dt"),
        stage_u_beta=stage_u_beta,
        clip_bg_neg=batch_gpu.get("clip_bg_neg"),
        clip_bg_neg_fut=batch_gpu.get("clip_bg_neg_fut"),
        bg_neg_valid=batch_gpu.get("bg_neg_valid"),
        task_local_diag=batch_gpu["task_ids_diag"],
        w_lam=0.0,
        w_reuse=w_reuse,
        w_stage=w_stage,
        w_bilin=0.0,
        w_rel=w_rel,
        w_cf=w_cf,
        w_anchor=1.0,
        w_reg=0.0,
    )
    n_loc = _grad_norm_of(out["weighted_reuse"], enc_params, retain_graph=True)
    n_st = _grad_norm_of(out["weighted_stage"], enc_params, retain_graph=True) if w_stage > 0.0 else 0.0
    n_rel = _grad_norm_of(out["weighted_rel"], enc_params, retain_graph=True) if w_rel > 0.0 else 0.0
    n_cf = _grad_norm_of(out["weighted_cf"], enc_params, retain_graph=True) if w_cf > 0.0 else 0.0

    comb_loss = out["weighted_reuse"] + out["weighted_stage"] + out["weighted_rel"] + out["weighted_cf"]
    n_comb = _grad_norm_of(comb_loss, enc_params, retain_graph=True)
    n_anc = _grad_norm_of(out["raw_anc"], enc_params, retain_graph=False)

    if n_anc > 1e-8 and n_comb > 1e-8:
        lam_new = float(np.clip(target_anchor_ratio * n_comb / n_anc, min_lambda, max_lambda))
    else:
        lam_new = LAMBDA_ANCHOR_INIT
    raw_model.zero_grad(set_to_none=True)
    return lam_new, {
        "grad_norm_local": round(n_loc, 5),
        "grad_norm_stage": round(n_st, 5),
        "grad_norm_rel": round(n_rel, 5),
        "grad_norm_cf": round(n_cf, 5),
        "grad_norm_comb": round(n_comb, 5),
        "grad_norm_anchor_raw": round(n_anc, 5),
        "stage_to_local_ratio": round(n_st / max(n_loc, 1e-8), 4),
        "rel_to_local_ratio": round(n_rel / max(n_loc, 1e-8), 4),
        "cf_to_local_ratio": round(n_cf / max(n_loc, 1e-8), 4),
        "calibrated_lambda_anchor": round(lam_new, 5),
    }


def _calibrate_d2_continue_grad_norms(
    raw_model: D2BehaviorModel,
    batch_gpu: Dict[str, torch.Tensor],
    *,
    w_reuse: float,
    target_anchor_ratio: float = ANCHOR_GRAD_RATIO_TARGET,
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
        pad_curr=None,
        clip_fut=batch_gpu["clip_fut"],
        pad_fut=None,
        clip_neg=batch_gpu["clip_neg"],
        pad_neg=None,
        ep_local=batch_gpu["ep_ids"],
        task_local_diag=batch_gpu["task_ids_diag"],
        w_lam=0.0,
        w_reuse=w_reuse,
        reuse_active=True,
        reuse_self_weight=0.0,
        w_anchor=1.0,
        w_reg=0.0,
        use_ddp_gather=False,
    )
    n_reu = _grad_norm_of(out["weighted_reu"], enc_params, retain_graph=True)
    n_anc = _grad_norm_of(out["raw_anc"], enc_params, retain_graph=False)
    lam_new = (
        float(np.clip(target_anchor_ratio * n_reu / n_anc, min_lambda, max_lambda))
        if (n_anc > 1e-8 and n_reu > 1e-8)
        else LAMBDA_ANCHOR_INIT
    )
    raw_model.zero_grad(set_to_none=True)
    return lam_new, {
        "grad_norm_local": round(n_reu, 5),
        "grad_norm_anchor_raw": round(n_anc, 5),
        "calibrated_lambda_anchor": round(lam_new, 5),
    }


def _save_encoder_ema(
    raw_model: nn.Module,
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
    raw_model: nn.Module,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    config: Dict[str, Any],
    step: int,
    val_m: Dict[str, Any],
    extra_state: Dict[str, Any],
    out_path: Path,
) -> None:
    payload = {
        "step": int(step),
        "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
        "local_encoder": {k: v.detach().cpu() for k, v in raw_model.local_encoder.state_dict().items()},
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "extra_state": extra_state,
        "config": config,
        "val_metrics": val_m,
    }
    atomic_torch_save(payload, out_path)


def run_d2_continue(pool: D42DataPool, args: argparse.Namespace, device: torch.device) -> None:
    """Budget-control baseline: continue D2 E38-B 16K for +12K steps with exact original D2 objective."""
    run_dir = Path(args.output_dir) if args.output_dir else variant_pretrain_dir("d2_continue", args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.monotonic()
    raw_model = D2BehaviorModel(
        init_seed=args.seed,
        num_st_layers=ENC_NUM_ST_LAYERS,
        state_dim=STATE_DIM,
        top_k_donors=HYBRID_TOP_K,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        static_alpha=STATIC_ALPHA,
        dropout=ENC_DROPOUT,
    )
    init_info = load_d2_for_continue(raw_model, args.d2_ckpt)
    raw_model = raw_model.to(device)
    anchor_sha = init_info["anchor_e0_sha256"]

    trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
    enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
    reuse_params_n = sum(p.numel() for p in raw_model.reuse_module.parameters())
    tot_train_n = sum(p.numel() for p in trainable_params)

    total_steps = int(args.total_steps)
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.enc_lr, betas=(0.95, 0.999), weight_decay=args.weight_decay
    )
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=500, num_training_steps=total_steps)
    ema = EMAModel(
        trainable_params, decay=args.ema_decay, min_decay=0.0, update_after_step=0,
        use_ema_warmup=False, inv_gamma=1.0, power=0.75, foreach=True,
    ).to(device)

    config: Dict[str, Any] = {
        "experiment": "d4_2_phase_aware_behavioral_correspondence",
        "variant": "d2_continue",
        "label": "D2-Continue",
        "mode": "d2_continue",
        "pairwise_graph": False,
        "spatial_film": True,
        "rel_distill": False,
        "stage_target": False,
        "process_cf": False,
        "sampling": "random",
        "seed": int(args.seed),
        "total_steps": total_steps,
        "batch_size_global": int(PRETRAIN_BATCH_SIZE),
        "encoder_params": int(enc_params_n),
        "reuse_module_params": int(reuse_params_n),
        "total_trainable_params": int(tot_train_n),
        "w_lam": float(D42_W_LAM),
        "w_reuse": float(D42_W_REUSE),
        "w_reg": float(LAMBDA_REG),
        "enc_lr": float(args.enc_lr),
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
        f"[D4.2:d2_continue/s{args.seed}@{device}] enc={enc_params_n/1e6:.2f}M tot={tot_train_n/1e6:.2f}M | "
        f"steps={total_steps} lr={args.enc_lr:.1e} | E0={anchor_sha} | {config['device_name']}",
        flush=True,
    )

    # Identical random data stream to D4.1-Full and D4.2-L / D4.2-LN
    seed_everything(args.seed + 6000)
    data_rng = np.random.default_rng(args.seed + 60000)
    is_gpu_pool = pool.storage_device.type == "cuda"

    def _prefetch() -> Dict[str, torch.Tensor]:
        b = pool.gather_rank_batch("random", data_rng, rank=0, world_size=1, include_stage=False, include_bg_neg=False)
        if device.type == "cuda" and (not is_gpu_pool):
            return {k: v.pin_memory() for k, v in b.items()}
        return b

    prefetch_ex = None if is_gpu_pool else ThreadPoolExecutor(max_workers=1)
    next_fut = None if is_gpu_pool else prefetch_ex.submit(_prefetch)

    eval_steps = set(range(args.eval_every, total_steps + 1, args.eval_every)) | {total_steps}
    calib_steps = {250, 1000, 4000, 8000}
    lambda_anchor_calib = float(LAMBDA_ANCHOR_INIT)
    grad_history: List[Dict[str, Any]] = []
    history: List[Dict[str, Any]] = []

    acc_keys = ("tot", "lam", "reuse", "film_r2", "film_null_r2", "film_gain", "anc", "reg")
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

            if step in calib_steps:
                lam_new, ginfo = _calibrate_d2_continue_grad_norms(raw_model, batch_gpu, w_reuse=D42_W_REUSE)
                ginfo["step"] = step
                grad_history.append(ginfo)
                lambda_anchor_calib = lam_new
                print(
                    f"[D4.2:d2_continue] GradCalib @step={step}: loc_g={ginfo['grad_norm_local']:.4f} "
                    f"anc_g={ginfo['grad_norm_anchor_raw']:.4f} -> lambda_anchor={lam_new:.4f}",
                    flush=True,
                )

            raw_model.train()
            raw_model.state_encoder_ema.eval()
            raw_model.local_encoder_ema.eval()
            raw_model.anchor_encoder.eval()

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
                w_lam=D42_W_LAM,
                w_reuse=D42_W_REUSE,
                reuse_active=True,
                reuse_self_weight=0.0,
                w_anchor=lambda_anchor_calib,
                w_reg=LAMBDA_REG,
                use_ddp_gather=False,
            )
            loss = out["total_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            optimizer.step()
            lr_scheduler.step()
            ema.step(trainable_params)
            raw_model.update_internal_ema(decay=D42_EMA_INTERNAL_DECAY)

            acc["tot"] += float(loss.detach().item())
            acc["lam"] += float(out["raw_lam"].detach().item())
            acc["reuse"] += float(out["raw_reu"].detach().item())
            acc["film_r2"] += float(out["reu_stats"]["reuse_soft_r2"].item())
            acc["film_null_r2"] += float(out["reu_stats"]["reuse_null_r2"].item())
            acc["film_gain"] += float(out["reu_stats"]["reuse_gain_over_null"].item())
            acc["anc"] += float(out["raw_anc"].detach().item())
            acc["reg"] += float(out["raw_reg"].detach().item())
            acc_n += 1

            if (step % args.log_every == 0) and (step not in eval_steps):
                ips = acc_n / max(time.monotonic() - t_win, 1e-6)
                print(
                    f"[D4.2:d2_continue] step={step}/{total_steps} ({ips:.2f} it/s) "
                    f"tot={acc['tot']/acc_n:.4f} film_r2={acc['film_r2']/acc_n:.3f} "
                    f"null={acc['film_null_r2']/acc_n:.3f} gain={acc['film_gain']/acc_n:+.4f} "
                    f"anc={acc['anc']/acc_n:.4f} lr={lr_scheduler.get_last_lr()[0]:.2e} "
                    f"({time.monotonic()-t_start:.0f}s)",
                    flush=True,
                )

            if step in eval_steps:
                ips = acc_n / max(time.monotonic() - t_win, 1e-6)
                backup = [p.detach().clone() for p in trainable_params]
                ema.copy_to(trainable_params)
                val_m = evaluate_d2_validation(raw_model, pool.val_packs, device)
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
                history.append({
                    "step": step,
                    "elapsed_sec": round(time.monotonic() - t_start, 1),
                    "it_per_sec": round(ips, 2),
                    "peak_vram_gib": round(peak_gb, 2),
                    "train_avg": {k: round(acc[k] / max(acc_n, 1), 5) for k in acc_keys},
                    "lambda_anchor_calib": round(lambda_anchor_calib, 5),
                    "val": val_m,
                })
                gop = val_m["pooled_z_op"]
                print(
                    f"[D4.2 Val:d2_continue] step={step}/{total_steps} ({ips:.2f} it/s) "
                    f"z_op(eRank={gop['erank_tok']}, std={gop['std_mean']}, aniso={gop['aniso']}) | "
                    f"FiLM(d2={val_m['mean_reuse_soft_r2']:.4f}, null={val_m['mean_reuse_null_r2']:.4f}, "
                    f"gain={val_m['mean_reuse_gain_over_null']:+.5f}) | VRAM={peak_gb:.1f}GiB",
                    flush=True,
                )
                if step == total_steps:
                    _save_encoder_ema(raw_model, config, step, val_m, run_dir / "encoder_ema.pt")
                for p, b in zip(trainable_params, backup):
                    p.data.copy_(b)
                _save_full_ckpt(
                    raw_model, ema, optimizer, lr_scheduler, config, step, val_m,
                    {"lambda_anchor_calib": lambda_anchor_calib}, run_dir / "latest_full.pt",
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
            enc_eval = D2SpatialBehaviorEncoder(embed_dim=DINO_DIM, num_st_layers=ENC_NUM_ST_LAYERS, dropout=0.0)
            enc_eval.load_state_dict(enc_pl["encoder_state_dict"], strict=True)
            exp_info = export_frozen_chunk_cache(
                enc_eval, run_dir / "chunk_cache_32x768.pt", device,
                p4x4_cache_dir=args.p4x4_cache_dir, s4_cache_dir=args.s4_cache_dir,
            )
            m_data = json.loads((run_dir / "metrics.json").read_text())
            m_data["export_info"] = exp_info
            atomic_write_json(m_data, run_dir / "metrics.json")
    finally:
        if prefetch_ex is not None:
            prefetch_ex.shutdown(wait=False)


def run_d42_variant(pool: D42DataPool, variant: str, args: argparse.Namespace, device: torch.device) -> None:
    """Train `d42_l` (Phase 1: +Stage Target) or `d42_ln` (Phase 2: +Stage Target +Process CF)."""
    spec = VARIANT_SPECS[variant]
    stage_enabled = bool(spec["stage_target"])
    stage_bilinear_enabled = bool(spec.get("stage_bilinear", False))
    stage_horizon_cond = bool(spec.get("stage_horizon_cond", False))
    cf_enabled = bool(spec["process_cf"])
    rel_enabled = bool(spec["rel_distill"])

    eff_lambda_stage = (
        float(args.lambda_stage)
        if args.lambda_stage is not None
        else float(spec.get("lambda_stage_default", D42_STAGE_LAMBDA))
    )
    eff_stage_u_beta = (
        float(args.stage_u_beta)
        if args.stage_u_beta is not None
        else float(spec.get("stage_u_beta", 0.0))
    )
    eff_lambda_cf = (
        float(args.lambda_cf)
        if args.lambda_cf is not None
        else float(spec.get("lambda_cf_default", D42_CF_LAMBDA))
    )
    eff_cf_cos_margin = (
        float(args.cf_cos_margin)
        if args.cf_cos_margin is not None
        else float(spec.get("cf_cos_margin_default", D42_CF_COS_MARGIN))
    )
    eff_cf_cos_weight = (
        float(args.cf_cos_weight)
        if args.cf_cos_weight is not None
        else float(spec.get("cf_cos_weight_default", D42_CF_COS_WEIGHT))
    )

    run_dir = Path(args.output_dir) if args.output_dir else variant_pretrain_dir(variant, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.monotonic()
    raw_model = D42BehaviorModel(
        init_seed=args.seed,
        rel_distill_enabled=rel_enabled,
        stage_enabled=stage_enabled,
        stage_bilinear_enabled=stage_bilinear_enabled,
        stage_horizon_cond=stage_horizon_cond,
        cf_enabled=cf_enabled,
        stage_top1_weight=D42_STAGE_TOP1_WEIGHT,
        stage_null_weight=D42_STAGE_NULL_WEIGHT,
        cf_margin=args.cf_margin,
        cf_cos_margin=eff_cf_cos_margin,
        cf_cos_weight=eff_cf_cos_weight,
        cf_pos_min_u=D42_CF_POS_MIN_U,
        cf_compat_u_max=D42_CF_COMPAT_U_MAX,
        cf_compat_tgt_cos_max=D42_CF_COMPAT_TGT_COS_MAX,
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
    init_info = load_d2_and_d4_warmup_into_d42(raw_model, args.d2_ckpt, args.d4_warmup_ckpt)
    raw_model = raw_model.to(device)
    anchor_sha = init_info["anchor_e0_sha256"]

    stage_rms = calibrate_target_y_stage_rms(raw_model, pool, device) if stage_enabled else 1.0

    # Separate param groups: pretrained D2 backbone/LAM/reuse/anchor at enc_lr, new/aux heads at head_lr
    backbone_params: List[nn.Parameter] = []
    head_params: List[nn.Parameter] = []
    for name, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(("bilinear_pred.", "bilinear_stage_pred.", "rel_distill.", "stage_pred.", "stage_dt_emb.")):
            head_params.append(p)
        else:
            backbone_params.append(p)
    trainable_params = backbone_params + head_params

    enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
    reuse_params_n = sum(p.numel() for p in raw_model.reuse_module.parameters())
    bilin_params_n = sum(p.numel() for p in raw_model.bilinear_pred.parameters())
    rel_params_n = sum(p.numel() for p in raw_model.rel_distill.parameters()) if raw_model.rel_distill is not None else 0
    stage_params_n = sum(p.numel() for p in raw_model.stage_pred.parameters()) if raw_model.stage_pred is not None else 0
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
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=500, num_training_steps=total_steps)
    ema = EMAModel(
        trainable_params, decay=args.ema_decay, min_decay=0.0, update_after_step=0,
        use_ema_warmup=False, inv_gamma=1.0, power=0.75, foreach=True,
    ).to(device)

    config: Dict[str, Any] = {
        "experiment": "d4_2_phase_aware_behavioral_correspondence",
        "variant": str(variant),
        "label": str(spec["label"]),
        "pairwise_graph": True,
        "spatial_film": True,
        "rel_distill": rel_enabled,
        "stage_target": stage_enabled,
        "stage_bilinear": stage_bilinear_enabled,
        "stage_horizon_cond": stage_horizon_cond,
        "stage_min_conf": float(pool.stage_min_conf),
        "stage_max_horizon_s4": int(pool.stage_max_horizon_s4),
        "stage_u_beta": float(eff_stage_u_beta) if stage_bilinear_enabled else 0.0,
        "process_cf": cf_enabled,
        "sampling": "random",
        "in_batch_b2_only": True,
        "seed": int(args.seed),
        "total_steps": total_steps,
        "batch_size_global": int(PRETRAIN_BATCH_SIZE),
        "encoder_params": int(enc_params_n),
        "reuse_module_params": int(reuse_params_n),
        "bilinear_pred_params": int(bilin_params_n),
        "rel_distill_params": int(rel_params_n),
        "stage_pred_params": int(stage_params_n),
        "total_trainable_params": int(tot_train_n),
        "num_spatial_tokens": int(NUM_SPATIAL_TOKENS),
        "embed_dim": int(DINO_DIM),
        "bilinear_rank": int(args.rank),
        "gamma_dyn": float(args.gamma_dyn),
        "null_prior_ratio": float(args.null_prior_ratio),
        "top_k_donors": int(HYBRID_TOP_K),
        "lambda_rel": float(args.lambda_rel) if rel_enabled else 0.0,
        "rel_warmup_steps": int(args.rel_warmup_steps) if rel_enabled else 0,
        "lambda_stage": float(eff_lambda_stage) if stage_enabled else 0.0,
        "stage_warmup_steps": int(args.stage_warmup_steps) if stage_enabled else 0,
        "lambda_cf": float(eff_lambda_cf) if cf_enabled else 0.0,
        "cf_warmup_steps": int(args.cf_warmup_steps) if cf_enabled else 0,
        "cf_margin": float(args.cf_margin) if cf_enabled else 0.0,
        "cf_cos_margin": float(eff_cf_cos_margin) if cf_enabled else 0.0,
        "cf_cos_weight": float(eff_cf_cos_weight) if cf_enabled else 0.0,
        "w_lam": float(D42_W_LAM),
        "w_reuse": float(D42_W_REUSE),
        "w_bilin": float(D42_W_BILIN),
        "w_reg": float(LAMBDA_REG),
        "enc_lr": float(args.enc_lr),
        "head_lr": float(args.head_lr),
        "weight_decay": float(args.weight_decay),
        "ema_decay": float(args.ema_decay),
        "anchor_e0_sha256": anchor_sha,
        "target_y_rms": round(float(raw_model.target_y_rms.item()), 6),
        "target_y_stage_rms": round(float(stage_rms), 6),
        "init_info": init_info,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "storage_device": str(pool.storage_device),
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[D4.2:{variant}/s{args.seed}@{device}] enc={enc_params_n/1e6:.2f}M reuse={reuse_params_n/1e6:.2f}M "
        f"bilin={bilin_params_n/1e6:.2f}M rel={rel_params_n/1e6:.2f}M stage={stage_params_n/1e6:.2f}M "
        f"tot={tot_train_n/1e6:.2f}M | lam_s={config['lambda_stage']} lam_r={config['lambda_rel']} "
        f"lam_cf={config['lambda_cf']}(m={config['cf_margin']}) | y_rms={config['target_y_rms']} "
        f"ys_rms={config['target_y_stage_rms']} | E0={anchor_sha} | {config['device_name']}",
        flush=True,
    )

    # Identical primary random stream to D4.1-Full & D2-Continue; separate aux_rng for bg_neg
    seed_everything(args.seed + 6000)
    data_rng = np.random.default_rng(args.seed + 60000)
    aux_rng = np.random.default_rng(args.seed + 70000)
    is_gpu_pool = pool.storage_device.type == "cuda"

    def _prefetch() -> Dict[str, torch.Tensor]:
        b = pool.gather_rank_batch(
            "random",
            data_rng,
            rank=0,
            world_size=1,
            include_stage=stage_enabled,
            include_bg_neg=cf_enabled,
            aux_rng=aux_rng if cf_enabled else None,
        )
        if device.type == "cuda" and (not is_gpu_pool):
            return {k: v.pin_memory() for k, v in b.items()}
        return b

    prefetch_ex = None if is_gpu_pool else ThreadPoolExecutor(max_workers=1)
    next_fut = None if is_gpu_pool else prefetch_ex.submit(_prefetch)

    eval_steps = set(range(args.eval_every, total_steps + 1, args.eval_every)) | {total_steps}
    calib_steps = {250, 1000, 2000, 4000, 8000, total_steps}
    lambda_anchor_calib = float(LAMBDA_ANCHOR_INIT)
    grad_history: List[Dict[str, Any]] = []
    history: List[Dict[str, Any]] = []

    acc_keys = (
        "tot", "lam", "reuse", "stage", "bilin", "rel", "cf", "anc", "reg",
        "film_r2", "film_null_r2", "film_gain", "stage_r2", "stage_null_r2", "stage_gain",
        "hyb_pnull", "hyb_u", "bilin_r2", "rel_t1",
        "cf_bg", "cf_obj", "cf_exec", "cf_m_bg", "cf_m_obj", "cf_m_exec",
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

            batch_gpu: Dict[str, torch.Tensor] = {
                "clip_curr": batch_cpu["clip_curr"].to(device, non_blocking=True).float(),
                "clip_fut": batch_cpu["clip_fut"].to(device, non_blocking=True).float(),
                "clip_neg": batch_cpu["clip_neg"].to(device, non_blocking=True).float(),
                "ep_ids": batch_cpu["ep_ids"].to(device, non_blocking=True),
                "task_ids_diag": batch_cpu["task_ids_diag"].to(device, non_blocking=True),
            }
            if stage_enabled:
                batch_gpu["clip_stage"] = batch_cpu["clip_stage"].to(device, non_blocking=True).float()
                batch_gpu["stage_conf"] = batch_cpu["stage_conf"].to(device, non_blocking=True).float()
                batch_gpu["stage_dt"] = batch_cpu["stage_dt"].to(device, non_blocking=True).float()
            if cf_enabled:
                batch_gpu["clip_bg_neg"] = batch_cpu["clip_bg_neg"].to(device, non_blocking=True).float()
                batch_gpu["clip_bg_neg_fut"] = batch_cpu["clip_bg_neg_fut"].to(device, non_blocking=True).float()
                batch_gpu["bg_neg_valid"] = batch_cpu["bg_neg_valid"].to(device, non_blocking=True)

            w_rel_cur = (
                float(args.lambda_rel) * min(1.0, float(step) / float(max(args.rel_warmup_steps, 1)))
                if rel_enabled else 0.0
            )
            w_stage_cur = (
                float(eff_lambda_stage) * min(1.0, float(step) / float(max(args.stage_warmup_steps, 1)))
                if stage_enabled else 0.0
            )
            stage_u_beta_cur = (
                float(eff_stage_u_beta) * min(1.0, float(step) / float(max(D42_LV2_STAGE_U_WARMUP_STEPS, 1)))
                if stage_bilinear_enabled else 0.0
            )
            w_cf_cur = (
                float(eff_lambda_cf) * min(1.0, float(step) / float(max(args.cf_warmup_steps, 1)))
                if cf_enabled else 0.0
            )

            if step in calib_steps:
                lam_new, ginfo = _calibrate_d42_grad_norms(
                    raw_model,
                    batch_gpu,
                    w_reuse=D42_W_REUSE,
                    w_stage=w_stage_cur,
                    w_rel=w_rel_cur,
                    w_cf=w_cf_cur,
                    stage_u_beta=stage_u_beta_cur,
                )
                ginfo["step"] = step
                grad_history.append(ginfo)
                lambda_anchor_calib = lam_new
                print(
                    f"[D4.2:{variant}] GradMonitor @step={step}: loc={ginfo['grad_norm_local']:.4f} "
                    f"stg={ginfo['grad_norm_stage']:.4f}({ginfo['stage_to_local_ratio']:.3f}x) "
                    f"rel={ginfo['grad_norm_rel']:.4f}({ginfo['rel_to_local_ratio']:.3f}x) "
                    f"cf={ginfo['grad_norm_cf']:.4f}({ginfo['cf_to_local_ratio']:.3f}x) "
                    f"anc_raw={ginfo['grad_norm_anchor_raw']:.4f} -> lam_anc={lam_new:.4f}",
                    flush=True,
                )

            raw_model.train()
            raw_model.state_encoder_ema.eval()
            raw_model.local_encoder_ema.eval()
            raw_model.reuse_module_ema.eval()
            raw_model.anchor_encoder.eval()
            raw_model.bilinear_pred_ema.eval()
            if raw_model.stage_pred_ema is not None:
                raw_model.stage_pred_ema.eval()
            if raw_model.stage_dt_emb_ema is not None:
                raw_model.stage_dt_emb_ema.eval()
            if raw_model.bilinear_stage_pred_ema is not None:
                raw_model.bilinear_stage_pred_ema.eval()

            optimizer.zero_grad(set_to_none=True)
            out = raw_model(
                clip_curr=batch_gpu["clip_curr"],
                pad_curr=None,
                clip_fut=batch_gpu["clip_fut"],
                pad_fut=None,
                clip_neg=batch_gpu["clip_neg"],
                pad_neg=None,
                ep_local=batch_gpu["ep_ids"],
                clip_stage=batch_gpu.get("clip_stage"),
                stage_conf=batch_gpu.get("stage_conf"),
                stage_dt=batch_gpu.get("stage_dt"),
                stage_u_beta=stage_u_beta_cur,
                clip_bg_neg=batch_gpu.get("clip_bg_neg"),
                clip_bg_neg_fut=batch_gpu.get("clip_bg_neg_fut"),
                bg_neg_valid=batch_gpu.get("bg_neg_valid"),
                task_local_diag=batch_gpu["task_ids_diag"],
                w_lam=D42_W_LAM,
                w_reuse=D42_W_REUSE,
                w_stage=w_stage_cur,
                w_bilin=D42_W_BILIN,
                w_rel=w_rel_cur,
                w_cf=w_cf_cur,
                w_anchor=lambda_anchor_calib,
                w_reg=LAMBDA_REG,
            )
            loss = out["total_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            optimizer.step()
            lr_scheduler.step()
            ema.step(trainable_params)
            raw_model.update_internal_ema(decay=D42_EMA_INTERNAL_DECAY)

            acc["tot"] += float(loss.detach().item())
            acc["lam"] += float(out["raw_lam"].detach().item())
            acc["reuse"] += float(out["raw_reuse"].detach().item())
            acc["stage"] += float(out["raw_stage"].detach().item())
            acc["bilin"] += float(out["raw_bilin"].detach().item())
            acc["rel"] += float(out["raw_rel"].detach().item())
            acc["cf"] += float(out["raw_cf"].detach().item())
            acc["anc"] += float(out["raw_anc"].detach().item())
            acc["reg"] += float(out["raw_reg"].detach().item())
            acc["film_r2"] += float(out["reuse_stats"]["reuse_soft_r2"].item())
            acc["film_null_r2"] += float(out["reuse_stats"]["reuse_null_r2"].item())
            acc["film_gain"] += float(out["reuse_stats"]["reuse_gain_over_null"].item())
            acc["stage_r2"] += float(out["stage_stats"]["stage_soft_r2"].item())
            acc["stage_null_r2"] += float(out["stage_stats"]["stage_null_r2"].item())
            acc["stage_gain"] += float(out["stage_stats"]["stage_gain_over_null"].item())
            acc["hyb_pnull"] += float(out["reuse_stats"]["hyb_null_prob"].item())
            acc["hyb_u"] += float(out["reuse_stats"]["hyb_u_weighted"].item())
            acc["bilin_r2"] += float(out["bilin_stats"]["bilin_pair_r2"].item())
            acc["rel_t1"] += float(out["rel_stats"]["rel_top1_agree"].item())
            if cf_enabled:
                acc["cf_bg"] += float(out["cf_stats"]["cf_loss_bg"].item())
                acc["cf_obj"] += float(out["cf_stats"]["cf_loss_obj"].item())
                acc["cf_exec"] += float(out["cf_stats"]["cf_loss_exec"].item())
                acc["cf_m_bg"] += float(out["cf_stats"]["cf_margin_bg"].item())
                acc["cf_m_obj"] += float(out["cf_stats"]["cf_margin_obj"].item())
                acc["cf_m_exec"] += float(out["cf_stats"]["cf_margin_exec"].item())
            acc_n += 1

            if (step % args.log_every == 0) and (step not in eval_steps):
                ips = acc_n / max(time.monotonic() - t_win, 1e-6)
                cf_s = (
                    f" cf={acc['cf']/acc_n:.4f}(bg={acc['cf_bg']/acc_n:.3f}/obj={acc['cf_obj']/acc_n:.3f}/ex={acc['cf_exec']/acc_n:.3f})"
                    if cf_enabled else ""
                )
                print(
                    f"[D4.2:{variant}] step={step}/{total_steps} ({ips:.2f} it/s) "
                    f"tot={acc['tot']/acc_n:.4f} loc_r2={acc['film_r2']/acc_n:.3f} "
                    f"stg_r2={acc['stage_r2']/acc_n:.3f}(null={acc['stage_null_r2']/acc_n:.3f},g={acc['stage_gain']/acc_n:+.4f}) "
                    f"rel_kl={acc['rel']/acc_n:.3f}{cf_s} anc={acc['anc']/acc_n:.4f} "
                    f"lr={lr_scheduler.get_last_lr()[0]:.2e} ({time.monotonic()-t_start:.0f}s)",
                    flush=True,
                )

            if step in eval_steps:
                ips = acc_n / max(time.monotonic() - t_win, 1e-6)
                backup = [p.detach().clone() for p in trainable_params]
                ema.copy_to(trainable_params)
                val_m = evaluate_d42_validation(raw_model, pool.val_packs, device)
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
                history.append({
                    "step": step,
                    "elapsed_sec": round(time.monotonic() - t_start, 1),
                    "it_per_sec": round(ips, 2),
                    "peak_vram_gib": round(peak_gb, 2),
                    "train_avg": {k: round(acc[k] / max(acc_n, 1), 5) for k in acc_keys},
                    "lambda_anchor_calib": round(lambda_anchor_calib, 5),
                    "val": val_m,
                })
                gop = val_m["pooled_z_op"]
                stg_s = (
                    f" | Stage(d2={val_m['mean_stage_d2_soft_r2']:.4f}, hyb={val_m['mean_stage_hyb_soft_r2']:.4f}, "
                    f"null={val_m['mean_stage_null_r2']:.4f}, pz_t1={val_m.get('mean_pz_stage_t1_r2', 0.0):.4f})"
                    if "mean_stage_hyb_soft_r2" in val_m else ""
                )
                print(
                    f"[D4.2 Val:{variant}] step={step}/{total_steps} ({ips:.2f} it/s) "
                    f"z_op(eRank={gop['erank_tok']}, std={gop['std_mean']}, aniso={gop['aniso']}) | "
                    f"Local(d2={val_m['mean_film_d2_soft_r2']:.4f}, hyb={val_m['mean_film_hyb_soft_r2']:.4f}, "
                    f"pz_t1={val_m.get('mean_pz_film_t1_r2', 0.0):.4f}){stg_s} | VRAM={peak_gb:.1f}GiB",
                    flush=True,
                )

                if step == total_steps:
                    _save_encoder_ema(raw_model, config, step, val_m, run_dir / "encoder_ema.pt")

                for p, b in zip(trainable_params, backup):
                    p.data.copy_(b)

                _save_full_ckpt(
                    raw_model, ema, optimizer, lr_scheduler, config, step, val_m,
                    {"lambda_anchor_calib": lambda_anchor_calib}, run_dir / "latest_full.pt",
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
            enc_eval = D2SpatialBehaviorEncoder(embed_dim=DINO_DIM, num_st_layers=ENC_NUM_ST_LAYERS, dropout=0.0)
            enc_eval.load_state_dict(enc_pl["encoder_state_dict"], strict=True)
            exp_info = export_frozen_chunk_cache(
                enc_eval, run_dir / "chunk_cache_32x768.pt", device,
                p4x4_cache_dir=args.p4x4_cache_dir, s4_cache_dir=args.s4_cache_dir,
            )
            m_data = json.loads((run_dir / "metrics.json").read_text())
            m_data["export_info"] = exp_info
            atomic_write_json(m_data, run_dir / "metrics.json")
    finally:
        if prefetch_ex is not None:
            prefetch_ex.shutdown(wait=False)


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", type=str, required=True, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--d2-ckpt", type=Path, default=D2_E38B_ENCODER_EMA_CKPT)
    p.add_argument("--d4-warmup-ckpt", type=Path, default=D4_WARMUP_CKPT)
    p.add_argument("--stage-cache", type=Path, default=STAGE_PSEUDO_CACHE_PATH)
    p.add_argument("--p4x4-cache-dir", type=Path, default=DINOV2_P4X4_CACHE_DIR)
    p.add_argument("--s4-cache-dir", type=Path, default=DINOV2_S4_CACHE_DIR)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--storage-device", type=str, default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--total-steps", type=int, default=D42_TRAIN_STEPS)
    p.add_argument("--enc-lr", type=float, default=D42_ENC_LR)
    p.add_argument("--head-lr", type=float, default=D42_HEAD_LR)
    p.add_argument("--weight-decay", type=float, default=PRETRAIN_WEIGHT_DECAY)
    p.add_argument("--grad-clip", type=float, default=PRETRAIN_GRAD_CLIP)
    p.add_argument("--ema-decay", type=float, default=PRETRAIN_EMA_DECAY)
    p.add_argument("--rank", type=int, default=BILINEAR_RANK)
    p.add_argument("--gamma-dyn", type=float, default=HYBRID_GAMMA_DYN)
    p.add_argument("--null-prior-ratio", type=float, default=HYBRID_NULL_PRIOR_RATIO)
    p.add_argument("--lambda-rel", type=float, default=SPATIAL_REL_LAMBDA)
    p.add_argument("--rel-warmup-steps", type=int, default=SPATIAL_REL_WARMUP_STEPS)
    p.add_argument("--lambda-stage", type=float, default=None)
    p.add_argument("--stage-u-beta", type=float, default=None)
    p.add_argument("--stage-min-conf", type=float, default=None)
    p.add_argument("--stage-max-horizon-s4", type=int, default=None)
    p.add_argument("--stage-warmup-steps", type=int, default=D42_STAGE_WARMUP_STEPS)
    p.add_argument("--lambda-cf", type=float, default=None)
    p.add_argument("--cf-warmup-steps", type=int, default=D42_CF_WARMUP_STEPS)
    p.add_argument("--cf-margin", type=float, default=D42_CF_MARGIN)
    p.add_argument("--cf-cos-margin", type=float, default=None)
    p.add_argument("--cf-cos-weight", type=float, default=None)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--skip-export", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    spec = VARIANT_SPECS[args.variant]
    need_stage = bool(spec["stage_target"])
    min_conf = (
        float(args.stage_min_conf)
        if args.stage_min_conf is not None
        else float(spec.get("stage_min_conf", 0.0))
    )
    max_hor = (
        int(args.stage_max_horizon_s4)
        if args.stage_max_horizon_s4 is not None
        else int(spec.get("stage_max_horizon_s4", 999))
    )
    pool = D42DataPool(
        p4x4_cache_dir=args.p4x4_cache_dir,
        s4_cache_dir=args.s4_cache_dir,
        stage_cache_path=args.stage_cache if need_stage else None,
        stage_min_conf=min_conf,
        stage_max_horizon_s4=max_hor,
        share_memory=False,
        storage_device=args.storage_device if device.type == "cuda" else "cpu",
    )
    if args.variant == "d2_continue":
        run_d2_continue(pool, args, device)
    else:
        run_d42_variant(pool, args.variant, args, device)


if __name__ == "__main__":
    main()
