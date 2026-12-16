#!/usr/bin/env python3
"""D4.2.1 Pretrainer — Rank-Preserving Process Discrimination.

Strictly aligned with D4.1-Full & D4.2-L v3:
  - Identical initialization from D2 E38-B 16K EMA + D4 `bilinear_warmup_3000.pt`.
  - Identical 12,000-step budget (+12K -> 28K total), `B=256` (Chain 176 + Combo 80), random sampling.
  - 100% BIT-IDENTICAL primary batch stream `(clip_curr, clip_fut, clip_neg, ep_ids)` across all arms.
  - Separate per-benchmark `Chain eRank / Aniso` and `Combo eRank / Aniso` rank-protection monitoring
    against D4.1-Full & D4.2-L v3 baselines at every validation checkpoint.
  - Detailed CF gradient norm (`cf_to_local_ratio`) and per-type active/valid triplet monitoring.
  - Exports D2-compatible `encoder_ema.pt` & `chunk_cache_32x768.pt` for the unmodified 37.54M Policy.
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

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from exp_d.d2.model import D2SpatialBehaviorEncoder, module_sha256
from exp_d.d2.pretrain import export_frozen_chunk_cache
from exp_d.d4_2.pretrain import (
    _grad_norm_of,
    _save_encoder_ema,
    _save_full_ckpt,
    calibrate_target_y_stage_rms,
    evaluate_d42_validation,
)

from exp_d.d4_2_1 import (
    ANCHOR_GRAD_RATIO_TARGET,
    BILINEAR_BAL_WEIGHT,
    BILINEAR_NULL_MARGIN,
    BILINEAR_NULL_WEIGHT,
    BILINEAR_RANK,
    BILINEAR_SELF_PRED_WEIGHT,
    BILINEAR_TAU_U,
    D2_E38B_ENCODER_EMA_CKPT,
    D4_WARMUP_CKPT,
    D42_CF_COMPAT_TGT_COS_MAX,
    D42_CF_COMPAT_U_MAX,
    D42_CF_COS_MARGIN,
    D42_CF_POS_MIN_U,
    D42_CF_WARMUP_STEPS,
    D42_EMA_INTERNAL_DECAY,
    D42_ENC_LR,
    D42_HEAD_LR,
    D42_LV2_STAGE_U_WARMUP_STEPS,
    D42_STAGE_NULL_WEIGHT,
    D42_STAGE_TOP1_WEIGHT,
    D42_STAGE_WARMUP_STEPS,
    D42_TRAIN_STEPS,
    D42_W_BILIN,
    D42_W_LAM,
    D42_W_REUSE,
    D421_CF_COS_WEIGHT,
    D421_CF_LAMBDA,
    D421_CF_OBJ_LOC_COS_MAX,
    D421_CF_OBJ_MIN_CTX_SIM,
    D421_CF_OBJ_MIN_STAGE_ID,
    D421_CF_OBJ_STAGE_COS_MAX,
    D421_CF_OBJ_U_MAX,
    D421_ROUTE_MIN_HI_BND,
    D421_STAGE_LAMBDA,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    ENC_DROPOUT,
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
    RANK_REF_VAL,
    SPATIAL_REL_LAMBDA,
    SPATIAL_REL_WARMUP_STEPS,
    STAGE_BOUNDARY_META_PATH,
    STAGE_PSEUDO_CACHE_PATH,
    VARIANT_SPECS,
    ENC_NUM_ST_LAYERS,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d4_2_1.data import D421DataPool
from exp_d.d4_2_1.model import D421BehaviorModel, load_d2_and_d4_warmup_into_d42


def _calibrate_d421_grad_norms(
    raw_model: D421BehaviorModel,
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
    """Monitor encoder gradient norms for L_local, L_stage, L_rel, L_cf, and calibrate L_anchor."""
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
        stage_id=batch_gpu.get("stage_id"),
        stage_u_beta=stage_u_beta,
        stage_route_mask=batch_gpu.get("stage_route_mask"),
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

    cfs = out["cf_stats"]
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
        "cf_bg_active_frac": round(float(cfs.get("cf_bg_active_frac", 0.0)), 4),
        "cf_obj_active_frac": round(float(cfs.get("cf_obj_active_frac", 0.0)), 4),
        "cf_exec_active_frac": round(float(cfs.get("cf_exec_active_frac", 0.0)), 4),
        "cf_obj_valid_frac": round(float(cfs.get("cf_obj_valid_frac", 0.0)), 4),
        "calibrated_lambda_anchor": round(lam_new, 5),
    }


def run_d421_variant(pool: D421DataPool, variant: str, args: argparse.Namespace, device: torch.device) -> None:
    """Train a D4.2.1 variant (+12K steps from D2 E38-B 16K EMA + D4 bilinear warmup)."""
    spec = VARIANT_SPECS[variant]
    stage_enabled = bool(spec["stage_target"])
    stage_bilinear_enabled = bool(spec.get("stage_bilinear", True))
    stage_horizon_cond = bool(spec.get("stage_horizon_cond", True))
    stage_route_cond = bool(spec.get("stage_route_cond", True))
    cf_enabled = bool(spec["process_cf"])
    rel_enabled = bool(spec["rel_distill"])
    cf_obj_div_filter = (
        bool(spec.get("cf_obj_div_filter", True))
        if args.cf_obj_div_filter is None
        else bool(args.cf_obj_div_filter)
    )

    eff_lambda_stage = (
        float(args.lambda_stage)
        if args.lambda_stage is not None
        else float(spec.get("lambda_stage_default", D421_STAGE_LAMBDA))
    )
    eff_stage_u_beta = (
        float(args.stage_u_beta)
        if args.stage_u_beta is not None
        else float(spec.get("stage_u_beta", 0.0))
    )
    eff_lambda_cf = (
        float(args.lambda_cf)
        if args.lambda_cf is not None
        else float(spec.get("lambda_cf_default", D421_CF_LAMBDA))
    )
    eff_cf_margin = (
        float(args.cf_margin)
        if args.cf_margin is not None
        else float(spec.get("cf_margin_default", 0.45))
    )
    eff_cf_cos_weight = (
        float(args.cf_cos_weight)
        if args.cf_cos_weight is not None
        else float(spec.get("cf_cos_weight_default", D421_CF_COS_WEIGHT))
    )
    cf_tangent_proj = bool(spec.get("cf_tangent_proj", False))

    run_dir = Path(args.output_dir) if args.output_dir else variant_pretrain_dir(variant, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.monotonic()
    raw_model = D421BehaviorModel(
        init_seed=args.seed,
        rel_distill_enabled=rel_enabled,
        stage_enabled=stage_enabled,
        stage_bilinear_enabled=stage_bilinear_enabled,
        stage_horizon_cond=stage_horizon_cond,
        cf_enabled=cf_enabled,
        stage_top1_weight=D42_STAGE_TOP1_WEIGHT,
        stage_null_weight=D42_STAGE_NULL_WEIGHT,
        cf_margin=eff_cf_margin,
        cf_cos_margin=D42_CF_COS_MARGIN,
        cf_cos_weight=eff_cf_cos_weight,
        cf_pos_min_u=D42_CF_POS_MIN_U,
        cf_compat_u_max=D42_CF_COMPAT_U_MAX,
        cf_compat_tgt_cos_max=D42_CF_COMPAT_TGT_COS_MAX,
        cf_obj_div_filter=cf_obj_div_filter,
        cf_obj_min_stage_id=D421_CF_OBJ_MIN_STAGE_ID,
        cf_obj_u_max=D421_CF_OBJ_U_MAX,
        cf_obj_loc_cos_max=D421_CF_OBJ_LOC_COS_MAX,
        cf_obj_stage_cos_max=D421_CF_OBJ_STAGE_COS_MAX,
        cf_obj_min_ctx_sim=D421_CF_OBJ_MIN_CTX_SIM,
        cf_tangent_proj=cf_tangent_proj,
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
    assert enc_params_n == 42_573_312, f"Encoder parameter count drifted! {enc_params_n}"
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
        "experiment": "d4_2_1_rank_preserving_process_discrimination",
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
        "stage_route_cond": bool(stage_route_cond),
        "stage_route_min_hi_bnd": int(pool.stage_route_min_hi_bnd),
        "process_cf": cf_enabled,
        "cf_obj_div_filter": bool(cf_obj_div_filter) if cf_enabled else False,
        "cf_obj_min_stage_id": int(D421_CF_OBJ_MIN_STAGE_ID),
        "cf_obj_u_max": float(D421_CF_OBJ_U_MAX),
        "cf_obj_loc_cos_max": float(D421_CF_OBJ_LOC_COS_MAX),
        "cf_obj_stage_cos_max": float(D421_CF_OBJ_STAGE_COS_MAX),
        "cf_obj_min_ctx_sim": float(D421_CF_OBJ_MIN_CTX_SIM),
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
        "cf_margin": float(eff_cf_margin) if cf_enabled else 0.0,
        "cf_cos_weight": float(eff_cf_cos_weight) if cf_enabled else 0.0,
        "cf_tangent_proj": bool(cf_tangent_proj) if cf_enabled else False,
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
        f"[D4.2.1:{variant}/s{args.seed}@{device}] enc={enc_params_n/1e6:.2f}M tot={tot_train_n/1e6:.2f}M | "
        f"lam_s={config['lambda_stage']} beta={config['stage_u_beta']}(cond={config['stage_route_cond']},minHi={config['stage_route_min_hi_bnd']}) "
        f"lam_r={config['lambda_rel']} lam_cf={config['lambda_cf']}(m_pred={config['cf_margin']},w_cos={config['cf_cos_weight']},objFilt={config['cf_obj_div_filter']}) | "
        f"E0={anchor_sha} | {config['device_name']}",
        flush=True,
    )

    # Identical primary random stream to D4.1-Full & D4.2; identical aux_rng stream to D4.2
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
        "route_chain_frac", "route_combo_frac",
        "cf_bg", "cf_obj", "cf_exec", "cf_m_bg", "cf_m_obj", "cf_m_exec",
        "cf_act_bg", "cf_act_obj", "cf_act_exec", "cf_val_bg", "cf_val_obj", "cf_val_exec",
        "cf_obj_filt_frac",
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
                batch_gpu["stage_id"] = batch_cpu["stage_id"].to(device, non_blocking=True)
            if "stage_route_mask" in batch_cpu:
                rm_cpu = batch_cpu["stage_route_mask"]
                ic_cpu = batch_cpu["is_combo"]
                # Hard safety invariant: Combination single-stage tasks MUST keep beta = 0!
                if stage_route_cond:
                    assert not bool((rm_cpu & ic_cpu).any().item()), "Invariant violated: beta enabled on Combination!"
                batch_gpu["stage_route_mask"] = rm_cpu.to(device, non_blocking=True)
                chain_m = ~ic_cpu
                acc["route_chain_frac"] += float(rm_cpu[chain_m].float().mean().item()) if chain_m.any() else 0.0
                acc["route_combo_frac"] += float(rm_cpu[ic_cpu].float().mean().item()) if ic_cpu.any() else 0.0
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
                lam_new, ginfo = _calibrate_d421_grad_norms(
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
                    f"[D4.2.1:{variant}] GradMonitor @step={step}: loc={ginfo['grad_norm_local']:.4f} "
                    f"stg={ginfo['grad_norm_stage']:.4f}({ginfo['stage_to_local_ratio']:.3f}x) "
                    f"rel={ginfo['grad_norm_rel']:.4f}({ginfo['rel_to_local_ratio']:.3f}x) "
                    f"cf={ginfo['grad_norm_cf']:.4f}({ginfo['cf_to_local_ratio']:.3f}x "
                    f"act={ginfo['cf_bg_active_frac']*100:.0f}%/{ginfo['cf_obj_active_frac']*100:.0f}%/{ginfo['cf_exec_active_frac']*100:.0f}% "
                    f"objV={ginfo['cf_obj_valid_frac']*100:.0f}%) "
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
                stage_id=batch_gpu.get("stage_id"),
                stage_u_beta=stage_u_beta_cur,
                stage_route_mask=batch_gpu.get("stage_route_mask"),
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
                cfs = out["cf_stats"]
                acc["cf_bg"] += float(cfs["cf_loss_bg"].item())
                acc["cf_obj"] += float(cfs["cf_loss_obj"].item())
                acc["cf_exec"] += float(cfs["cf_loss_exec"].item())
                acc["cf_m_bg"] += float(cfs["cf_margin_bg"].item())
                acc["cf_m_obj"] += float(cfs["cf_margin_obj"].item())
                acc["cf_m_exec"] += float(cfs["cf_margin_exec"].item())
                acc["cf_act_bg"] += float(cfs["cf_bg_active_frac"].item())
                acc["cf_act_obj"] += float(cfs["cf_obj_active_frac"].item())
                acc["cf_act_exec"] += float(cfs["cf_exec_active_frac"].item())
                acc["cf_val_bg"] += float(cfs["cf_bg_valid_frac"].item())
                acc["cf_val_obj"] += float(cfs["cf_obj_valid_frac"].item())
                acc["cf_val_exec"] += float(cfs["cf_exec_valid_frac"].item())
                acc["cf_obj_filt_frac"] += float(cfs["cf_obj_filtered_frac"].item())
            acc_n += 1

            if (step % args.log_every == 0) and (step not in eval_steps):
                ips = acc_n / max(time.monotonic() - t_win, 1e-6)
                cf_s = (
                    f" cf={acc['cf']/acc_n:.4f}(bg={acc['cf_bg']/acc_n:.3f}/obj={acc['cf_obj']/acc_n:.3f}/ex={acc['cf_exec']/acc_n:.3f}"
                    f" act={acc['cf_act_bg']/acc_n*100:.0f}%/{acc['cf_act_obj']/acc_n*100:.0f}%/{acc['cf_act_exec']/acc_n*100:.0f}%"
                    f" objV={acc['cf_val_obj']/acc_n*100:.0f}%)"
                    if cf_enabled else ""
                )
                print(
                    f"[D4.2.1:{variant}] step={step}/{total_steps} ({ips:.2f} it/s) "
                    f"tot={acc['tot']/acc_n:.4f} loc_r2={acc['film_r2']/acc_n:.3f} "
                    f"stg_r2={acc['stage_r2']/acc_n:.3f} rel_kl={acc['rel']/acc_n:.3f} "
                    f"route(ch={acc['route_chain_frac']/acc_n*100:.0f}%,co={acc['route_combo_frac']/acc_n*100:.0f}%)"
                    f"{cf_s} anc={acc['anc']/acc_n:.4f} lr={lr_scheduler.get_last_lr()[0]:.2e} "
                    f"({time.monotonic()-t_start:.0f}s)",
                    flush=True,
                )

            if step in eval_steps:
                ips = acc_n / max(time.monotonic() - t_win, 1e-6)
                backup = [p.detach().clone() for p in trainable_params]
                ema.copy_to(trainable_params)
                val_m = evaluate_d42_validation(raw_model, pool.val_packs, device)
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0

                # Separate Chain & Combination rank protection check against D4.1-Full / D4.2-L v3
                ch_g = val_m["per_benchmark"]["chain"]["z_op"]
                co_g = val_m["per_benchmark"]["combination"]["z_op"]
                ref = RANK_REF_VAL["d41_full"]
                ch_ret = ch_g["erank_tok"] / ref["chain_erank"]
                co_ret = co_g["erank_tok"] / ref["combo_erank"]
                val_m["rank_protection"] = {
                    "chain_erank": ch_g["erank_tok"],
                    "chain_aniso": ch_g["aniso"],
                    "chain_erank_vs_d41_ratio": round(ch_ret, 4),
                    "combo_erank": co_g["erank_tok"],
                    "combo_aniso": co_g["aniso"],
                    "combo_erank_vs_d41_ratio": round(co_ret, 4),
                }

                history.append({
                    "step": step,
                    "elapsed_sec": round(time.monotonic() - t_start, 1),
                    "it_per_sec": round(ips, 2),
                    "peak_vram_gib": round(peak_gb, 2),
                    "train_avg": {k: round(acc[k] / max(acc_n, 1), 5) for k in acc_keys},
                    "lambda_anchor_calib": round(lambda_anchor_calib, 5),
                    "val": val_m,
                })
                stg_s = (
                    f" | Stage(hyb={val_m['mean_stage_hyb_soft_r2']:.4f}, pz_t1={val_m.get('mean_pz_stage_t1_r2', 0.0):.4f})"
                    if "mean_stage_hyb_soft_r2" in val_m else ""
                )
                print(
                    f"[D4.2.1 Val:{variant}] step={step}/{total_steps} ({ips:.2f} it/s) "
                    f"Chain(eRank={ch_g['erank_tok']:.1f}[{ch_ret*100:.1f}%], aniso={ch_g['aniso']:.4f}) | "
                    f"Combo(eRank={co_g['erank_tok']:.1f}[{co_ret*100:.1f}%], aniso={co_g['aniso']:.4f}) | "
                    f"Local(hyb={val_m['mean_film_hyb_soft_r2']:.4f}, pz_t1={val_m.get('mean_pz_film_t1_r2', 0.0):.4f})"
                    f"{stg_s} | VRAM={peak_gb:.1f}GiB",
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
    p.add_argument("--stage-meta", type=Path, default=STAGE_BOUNDARY_META_PATH)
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
    p.add_argument("--stage-route-min-hi-bnd", type=int, default=None)
    p.add_argument("--stage-warmup-steps", type=int, default=D42_STAGE_WARMUP_STEPS)
    p.add_argument("--lambda-cf", type=float, default=None)
    p.add_argument("--cf-warmup-steps", type=int, default=D42_CF_WARMUP_STEPS)
    p.add_argument("--cf-margin", type=float, default=None)
    p.add_argument("--cf-cos-weight", type=float, default=None)
    p.add_argument("--cf-obj-div-filter", type=int, default=None, choices=(0, 1))
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--skip-export", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    spec = VARIANT_SPECS[args.variant]
    min_conf = (
        float(args.stage_min_conf)
        if args.stage_min_conf is not None
        else float(spec.get("stage_min_conf", 0.72))
    )
    max_hor = (
        int(args.stage_max_horizon_s4)
        if args.stage_max_horizon_s4 is not None
        else int(spec.get("stage_max_horizon_s4", 14))
    )
    min_hi_bnd = (
        int(args.stage_route_min_hi_bnd)
        if args.stage_route_min_hi_bnd is not None
        else int(spec.get("stage_route_min_hi_bnd", D421_ROUTE_MIN_HI_BND))
    )
    pool = D421DataPool(
        p4x4_cache_dir=args.p4x4_cache_dir,
        s4_cache_dir=args.s4_cache_dir,
        stage_cache_path=args.stage_cache,
        stage_meta_path=args.stage_meta,
        stage_min_conf=min_conf,
        stage_max_horizon_s4=max_hor,
        stage_route_cond=bool(spec.get("stage_route_cond", True)),
        stage_route_min_hi_bnd=min_hi_bnd,
        share_memory=False,
        storage_device=args.storage_device if device.type == "cuda" else "cpu",
    )
    run_d421_variant(pool, args.variant, args, device)


if __name__ == "__main__":
    main()
