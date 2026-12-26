#!/usr/bin/env python3
"""D13.3 Phase 1 — Split-Domain Full-Batch Joint Pretrainer (14,000 updates @ Effective B=512).

Directly branches from D13.2 shared Stage-1 4K checkpoint (`stage1_4000.pt`), preserving:
  - Exact 42.57M (`42,573,312`) `D2SpatialBehaviorEncoder`
  - Frozen shared 4K Anchor `E0` (`sha256=71c9e561ee9ab9ab`)
  - Frozen per-domain `target_y_rms` (`LIBERO=0.734011`, `DROID=0.788586`)
  - Exact Stage-1 EMA shadow & AdamW momentum/variance/steps for all 163 Stage-1 params
  - `routing_scope="same_domain"`, `saliency_mode="e0_native"`, `K=16`, `bg_floor=0.05`

Each optimizer update `stage2_step in 1..14,000` (`virtual_step = 4000 + 2 * stage2_step in 4002..32000`):
  - Microbatch 1: 256 LIBERO (`176 Chain + 80 Combination`) -> computes ALL losses & batch stats
                  strictly within LIBERO (InfoNCE, VICReg, L_reg, 2D detrend, 255-candidate CellReuse).
  - Microbatch 2: 256 DROID  (256 distinct physical trajectories) -> computes ALL losses & batch stats
                  strictly within DROID  (InfoNCE, VICReg, L_reg, 2D detrend, 255-candidate CellReuse,
                  zero same-trajectory / dual-exterior leakage).
  - Combined gradient: `grad(L_total) = 0.5 * grad(L_LIBERO) + 0.5 * grad(L_DROID)`.
  - Unified gradient clipping (`1.0`), `optimizer.step()`, exposure-matched EMA updates
    (2-step compound `d1 * d2` for main EMA, `0.996^2 = 0.992016` for internal EMA).

Supports two mathematically equivalent execution modes:
  - `--nproc 2` (default on GPU 2 & 3): Domain-Parallel DDP — Rank 0 runs LIBERO B=256 (100% GPU VRAM
    resident on GPU 2), Rank 1 runs DROID B=256 (rotating GPU slab on GPU 3), NCCL AllReduce AVG gives
    exact `0.5 * grad(L_LIBERO) + 0.5 * grad(L_DROID)` at ~2x wall-clock speed and minimal host RAM.
  - `--nproc 1`: Single-GPU sequential gradient accumulation (`(0.5 * L_LIBERO).backward()`,
    `(0.5 * L_DROID).backward()`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.diffusion import EMAModel
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e37.pretrain import get_e37_schedule
from exp_d.d2.model import module_sha256
from exp_d.d3.pretrain import export_frozen_chunk_cache
from exp_d.d13 import D13_AUDIT_DIR, LIBERO_P4X4_CACHE_DIR, LIBERO_S4_CACHE_DIR
from exp_d.d13.data import (
    DroidP4x4Index,
    LiberoTrainBank,
    build_droid_val_packs,
)
from exp_d.d13.model import compute_router_coverage_stats
from exp_d.d13_2 import (
    ANCHOR_GRAD_RATIO_TARGET,
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    DOMAIN_DROID,
    DOMAIN_LIBERO,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    LAMBDA_ANCHOR_INIT,
    LAMBDA_REG,
    OP_DIM,
    PRETRAIN_BATCH_SIZE,
    PRETRAIN_EMA_DECAY,
    PRETRAIN_GRAD_CLIP,
    PRETRAIN_LR,
    PRETRAIN_WEIGHT_DECAY,
    STATE_DIM,
    STATIC_ALPHA,
    TOP_K_ACTIVE_CELLS,
    stage1_dir as d13_2_stage1_dir,
)
from exp_d.d13_2.data import DeterministicDroidTrainBank
from exp_d.d13_2.model import (
    D13_2MultiSourceModel,
    compute_active_cell_stats_from_mask,
    compute_token_geom_full,
    load_d13_2_frozen_encoder,
    save_d13_2_encoder_ema,
    sdpa_cudnn_context,
)
from exp_d.d13_2.pretrain import MixedExposureTracker, evaluate_d13_2_validation

from exp_d.d13_3 import (
    D13_2_SHARED_STAGE1_CKPT,
    D13_3_LOG_DIR,
    DEFAULT_SEED,
    DROID_BATCH_PER_STEP,
    EFFECTIVE_BATCH_SIZE,
    INTERNAL_EMA_DECAY_BASE,
    INTERNAL_EMA_DECAY_EFF,
    LIBERO_BATCH_PER_STEP,
    LIBERO_CHAIN_PER_STEP,
    LIBERO_COMBO_PER_STEP,
    MAIN_EMA_DECAY_BASE,
    STAGE2_ANCHOR_CALIB_STEPS,
    STAGE2_MILESTONE_STEPS,
    STAGE2_TOTAL_OPT_STEPS,
    VARIANT_KEY,
    VARIANT_LABEL,
    VIRTUAL_STAGE1_END,
    VIRTUAL_STAGE2_END,
    VIRTUAL_TOTAL_STEPS,
    VIRTUAL_WARMUP_STEPS,
    d13_3_pretrain_dir,
    ensure_dirs,
    stage2_to_virtual_step,
)


# ---------------------------------------------------------------------------
# Exposure-Matched LR Schedule & Compound EMA Helpers
# ---------------------------------------------------------------------------

def cosine_with_warmup_multiplier(
    virtual_step: int,
    warmup_steps: int = VIRTUAL_WARMUP_STEPS,
    total_steps: int = VIRTUAL_TOTAL_STEPS,
) -> float:
    """Exact D13.2 cosine-with-warmup LR multiplier evaluated at `virtual_step`."""
    if virtual_step < warmup_steps:
        return float(virtual_step) / float(max(1, warmup_steps))
    progress = float(virtual_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def build_virtual_step_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    stage1_end: int = VIRTUAL_STAGE1_END,
    warmup_steps: int = VIRTUAL_WARMUP_STEPS,
    total_virtual_steps: int = VIRTUAL_TOTAL_STEPS,
    last_stage2_step: int = 0,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Map Stage-2 optimizer step `s2` -> `virtual_step = stage1_end + 2 * s2` seamlessly."""
    for pg in optimizer.param_groups:
        pg.setdefault("initial_lr", float(PRETRAIN_LR))
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s2_idx: cosine_with_warmup_multiplier(
            stage1_end + 2 * int(s2_idx),
            warmup_steps=warmup_steps,
            total_steps=total_virtual_steps,
        ),
        last_epoch=(int(last_stage2_step) if last_stage2_step > 0 else -1),
    )


def compute_compound_ema_decay(ema: EMAModel, virtual_step_after: int) -> float:
    """Compute exact 2-virtual-step compound EMA decay `d(v-1) * d(v)` matching D13.2-A exposure."""
    v = int(virtual_step_after)
    d1 = ema.get_decay(v - 1)
    d2 = ema.get_decay(v)
    return float(d1 * d2)


@torch.no_grad()
def step_ema_exposure_matched(
    ema: EMAModel,
    parameters: List[nn.Parameter],
    virtual_step_after: int,
) -> float:
    """Advance `EMAModel` by 2 virtual 256-clip steps (`d_eff = d(v-1) * d(v)`)."""
    d_eff = compute_compound_ema_decay(ema, virtual_step_after)
    ema.optimization_step = int(virtual_step_after)
    ema.cur_decay_value = float(d_eff)
    one_minus = 1.0 - d_eff
    params_grad = [p for p in parameters if p.requires_grad]
    s_params_grad = [sp for sp, p in zip(ema.shadow_params, parameters) if p.requires_grad]
    if ema.foreach and params_grad:
        torch._foreach_sub_(
            s_params_grad,
            torch._foreach_sub(s_params_grad, params_grad),
            alpha=one_minus,
        )
    else:
        for sp, p in zip(ema.shadow_params, parameters):
            if p.requires_grad:
                sp.sub_(one_minus * (sp - p))
            else:
                sp.copy_(p)
    return d_eff


# ---------------------------------------------------------------------------
# Stage-1 4K Restoration & Full Checkpoint Save/Load
# ---------------------------------------------------------------------------

def load_d13_2_stage1_checkpoint(
    raw_model: D13_2MultiSourceModel,
    trainable_params: List[nn.Parameter],
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    stage1_ckpt: Path,
    device: torch.device,
) -> Tuple[int, float, str, Dict[str, Any]]:
    """Restore D13.2 shared 4K Stage-1 weights, frozen E0, per-domain y_rms, EMA shadow, and AdamW state."""
    assert stage1_ckpt.is_file(), f"Missing Stage-1 checkpoint: {stage1_ckpt}"
    pl = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    src_sd = pl["model"]
    dst_sd = raw_model.state_dict()
    loadable = {
        k: v
        for k, v in src_sd.items()
        if k in dst_sd and dst_sd[k].shape == v.shape and not k.startswith("reuse_module.")
    }
    incomp = raw_model.load_state_dict(loadable, strict=False)
    for k in incomp.missing_keys:
        assert k.startswith("reuse_module."), f"Unexpected missing key loading Stage-1: {k}"

    for p in raw_model.anchor_encoder.parameters():
        p.requires_grad_(False)
    raw_model.anchor_encoder.eval()
    assert bool(raw_model.anchor_frozen_ready.item()), "Stage-1 ckpt missing frozen Anchor E0!"
    assert bool(raw_model.use_per_domain_y_rms.item()), "Stage-1 ckpt missing per-domain target_y_rms!"
    anchor_sha = module_sha256(raw_model.anchor_encoder)

    # Restore exact EMA shadow & AdamW state for all shared non-reuse parameters
    src_cfg = pl.get("config", {})
    tmp_src = D13_2MultiSourceModel(
        active_cell_reuse=bool(src_cfg.get("stage1_model_active_cell", True)),
        routing_scope="global",
        saliency_mode="e0_native",
        y_rms_mode=str(src_cfg.get("y_rms_mode", "per_domain")),
    )
    src_names = [n for n, p in tmp_src.named_parameters() if p.requires_grad]
    del tmp_src

    src_ema_shadow = pl["ema"]["shadow_params"]
    src_opt_state = pl["optimizer"]["state"]
    src_param_groups = pl["optimizer"]["param_groups"][0]["params"]
    assert len(src_names) == len(src_ema_shadow)
    src_ema_map = {n: s for n, s in zip(src_names, src_ema_shadow)}
    src_opt_map = {
        src_names[idx]: src_opt_state[pid]
        for idx, pid in enumerate(src_param_groups)
        if pid in src_opt_state
    }

    dst_names = [n for n, p in raw_model.named_parameters() if p.requires_grad]
    assert len(dst_names) == len(trainable_params)
    restored_ema = 0
    restored_opt = 0
    for idx, (name, p) in enumerate(zip(dst_names, trainable_params)):
        if name in src_ema_map and src_ema_map[name].shape == p.shape and not name.startswith("reuse_module."):
            ema.shadow_params[idx].copy_(src_ema_map[name].to(device=device, dtype=p.dtype))
            restored_ema += 1
            if name in src_opt_map:
                st = src_opt_map[name]
                optimizer.state[p] = {
                    k: (
                        (v.detach().cpu().clone() if k == "step" else v.to(device=device))
                        if torch.is_tensor(v)
                        else v
                    )
                    for k, v in st.items()
                }
                restored_opt += 1

    ema.decay = float(pl["ema"].get("decay", MAIN_EMA_DECAY_BASE))
    ema.optimization_step = int(pl["ema"].get("optimization_step", int(pl["step"])))

    extra = dict(pl.get("extra_state", {}))
    extra["stage1_restored_ema_params"] = restored_ema
    extra["stage1_restored_opt_params"] = restored_opt
    extra["stage1_source_step"] = int(pl["step"])
    lam_anc = float(extra.get("lambda_anchor_calib", LAMBDA_ANCHOR_INIT))
    return int(pl["step"]), lam_anc, anchor_sha, extra


def _save_full_ckpt(
    raw_model: D13_2MultiSourceModel,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    config: Dict[str, Any],
    stage2_step: int,
    virtual_step: int,
    val_metrics: Dict[str, Any],
    extra_state: Dict[str, Any],
    out_path: Path,
) -> None:
    atomic_torch_save(
        {
            "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
            "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "config": config,
            "step": int(virtual_step),
            "stage2_step": int(stage2_step),
            "virtual_step": int(virtual_step),
            "val_metrics": val_metrics,
            "extra_state": extra_state,
        },
        out_path,
    )


# ---------------------------------------------------------------------------
# Held-Out Validation: Full In-Domain B=256 (M=255) + Mixed B=256 (M=127)
# ---------------------------------------------------------------------------

def _build_mixed_val_pack(val_packs: Dict[str, Dict[str, torch.Tensor]], n_per_domain: int = 512) -> Dict[str, torch.Tensor]:
    ch = val_packs["libero_chain"]
    co = val_packs["libero_combination"]
    dr = val_packs["droid"]
    n_ch = min(n_per_domain // 2, int(ch["clip_curr"].shape[0]))
    n_co = min(n_per_domain - n_ch, int(co["clip_curr"].shape[0]))
    n_use = min(n_ch + n_co, int(dr["clip_curr"].shape[0]))
    cc_l = torch.cat([ch["clip_curr"][:n_ch], co["clip_curr"][:n_co]], dim=0)[:n_use]
    cf_l = torch.cat([ch["clip_fut"][:n_ch], co["clip_fut"][:n_co]], dim=0)[:n_use]
    cn_l = torch.cat([ch["clip_neg"][:n_ch], co["clip_neg"][:n_co]], dim=0)[:n_use]
    ep_l = torch.cat([ch["ep_ids"][:n_ch], co["ep_ids"][:n_co]], dim=0)[:n_use]
    cc_d = dr["clip_curr"][:n_use]
    cf_d = dr["clip_fut"][:n_use]
    cn_d = dr["clip_neg"][:n_use]
    ep_d = dr["ep_ids"][:n_use]
    N_tot = 2 * n_use
    cc = torch.empty((N_tot,) + cc_l.shape[1:], dtype=cc_l.dtype)
    cf = torch.empty_like(cc)
    cn = torch.empty_like(cc)
    ep = torch.empty((N_tot,), dtype=torch.long)
    dom = torch.empty((N_tot,), dtype=torch.long)
    cc[0::2], cc[1::2] = cc_l, cc_d
    cf[0::2], cf[1::2] = cf_l, cf_d
    cn[0::2], cn[1::2] = cn_l, cn_d
    ep[0::2], ep[1::2] = ep_l, ep_d
    dom[0::2] = DOMAIN_LIBERO
    dom[1::2] = DOMAIN_DROID
    return {"clip_curr": cc, "clip_fut": cf, "clip_neg": cn, "ep_ids": ep, "domain_ids": dom}


@torch.inference_mode()
def evaluate_full_indomain_reuse_val(
    raw_model: D13_2MultiSourceModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
    *,
    seed: int = 13998,
) -> Dict[str, Any]:
    """Evaluate full B=256 in-domain Reuse (M=255 candidates) separately for LIBERO and DROID."""
    raw_model.eval()
    rng = np.random.default_rng(seed)
    out: Dict[str, Any] = {}

    # Build 2 x B=256 LIBERO packs (176 Chain + 80 Combo each) and 2 x B=256 DROID packs
    ch = val_packs["libero_chain"]
    co = val_packs["libero_combination"]
    dr = val_packs["droid"]

    domain_mbs: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = {
        "libero": [],
        "droid": [],
    }
    for mb_i in range(2):
        c0 = mb_i * LIBERO_CHAIN_PER_STEP
        k0 = mb_i * LIBERO_COMBO_PER_STEP
        if c0 + LIBERO_CHAIN_PER_STEP <= len(ch["clip_curr"]) and k0 + LIBERO_COMBO_PER_STEP <= len(co["clip_curr"]):
            cc_l = torch.cat([ch["clip_curr"][c0 : c0 + LIBERO_CHAIN_PER_STEP], co["clip_curr"][k0 : k0 + LIBERO_COMBO_PER_STEP]], dim=0)
            cf_l = torch.cat([ch["clip_fut"][c0 : c0 + LIBERO_CHAIN_PER_STEP], co["clip_fut"][k0 : k0 + LIBERO_COMBO_PER_STEP]], dim=0)
            ep_l = torch.cat([ch["ep_ids"][c0 : c0 + LIBERO_CHAIN_PER_STEP], co["ep_ids"][k0 : k0 + LIBERO_COMBO_PER_STEP]], dim=0)
            ti_l = torch.cat([ch["task_ids"][c0 : c0 + LIBERO_CHAIN_PER_STEP], co["task_ids"][k0 : k0 + LIBERO_COMBO_PER_STEP] + 10000], dim=0)
            domain_mbs["libero"].append((cc_l, cf_l, ep_l, ti_l))
        d0 = mb_i * DROID_BATCH_PER_STEP
        if d0 + DROID_BATCH_PER_STEP <= len(dr["clip_curr"]):
            domain_mbs["droid"].append((
                dr["clip_curr"][d0 : d0 + DROID_BATCH_PER_STEP],
                dr["clip_fut"][d0 : d0 + DROID_BATCH_PER_STEP],
                dr["ep_ids"][d0 : d0 + DROID_BATCH_PER_STEP],
                dr["task_ids"][d0 : d0 + DROID_BATCH_PER_STEP],
            ))

    for dom_str, dom_id in (("libero", DOMAIN_LIBERO), ("droid", DOMAIN_DROID)):
        mb_stats = []
        for cc_cpu, cf_cpu, ep_cpu, ti_cpu in domain_mbs[dom_str]:
            cc = cc_cpu.to(device).float()
            cf = cf_cpu.to(device).float()
            ep = ep_cpu.to(device)
            ti = ti_cpu.to(device)
            dom_v = torch.full((len(cc),), dom_id, device=device, dtype=torch.long)
            with sdpa_cudnn_context(device.type == "cuda"), torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                b_t = raw_model.encode_local_behavior(cc)
            z_op = raw_model.extract_z_op(b_t).float()
            anc = raw_model.encode_e38b_anchor_signals_mixed(cc, None, cf, None, domain_ids=dom_v)
            gate, top_idx, _, _ = raw_model.compute_saliency_and_cells(cc, anc["tgt_reuse"])
            B_s, K_act = top_idx.shape
            Q = B_s * K_act
            zr = (z_op * gate.unsqueeze(-1)).gather(1, top_idx[..., None].expand(B_s, K_act, OP_DIM)).reshape(Q, OP_DIM)
            ctx_c = anc["ctx_reuse"].gather(1, top_idx[..., None].expand(B_s, K_act, OP_DIM)).reshape(Q, OP_DIM)
            tgt_c = anc["tgt_reuse"].gather(1, top_idx[..., None].expand(B_s, K_act, OP_DIM)).reshape(Q, OP_DIM)
            cell_c = top_idx.reshape(Q)
            ep_c = ep[:, None].expand(B_s, K_act).reshape(Q)
            dom_c = dom_v[:, None].expand(B_s, K_act).reshape(Q)
            ti_c = ti[:, None].expand(B_s, K_act).reshape(Q)

            W, _, valid, _, top1_idx, topk_idx = raw_model.reuse_module.compute_relation_weights(
                zr, zr, cell_c, cell_c, ep_c, ep_c,
                domain_query=dom_c, domain_donor=dom_c, routing_scope="same_domain", return_topk_idx=True,
            )
            assert int((ep_c == ep_c[top1_idx]).sum().item()) == 0
            pred_soft = raw_model.reuse_module.forward_pred(ctx_c, W @ zr, cell_c, None)
            pred_null = raw_model.reuse_module.forward_pred(ctx_c, torch.zeros_like(zr), cell_c, None)
            l_soft_v = raw_model.reuse_module.per_cell_pred_loss(pred_soft, tgt_c)
            l_null_v = raw_model.reuse_module.per_cell_pred_loss(pred_null, tgt_c)
            tv = (tgt_c - tgt_c.mean(0, keepdim=True)).square().mean().clamp_min(1e-8)
            r2 = float(1.0 - (pred_soft - tgt_c).square().mean().item() / tv.item())
            w_ent = float(-(W * W.clamp_min(1e-8).log()).sum(dim=-1).mean().item())
            w_max = float(W.max(dim=-1).values.mean().item())
            cov = compute_router_coverage_stats(W)

            st_w = float((W * ((ti_c[:, None] == ti_c[None, :]) & (ti_c[:, None] >= 0)).float()).sum(dim=-1).mean().item())
            mb_stats.append({
                "pool_valid_clips_mean": float(valid.sum(dim=-1).float().mean().item() / K_act),
                "soft_r2": r2,
                "soft_loss": float(l_soft_v.mean().item()),
                "null_loss": float(l_null_v.mean().item()),
                "gain_null": float((l_null_v - l_soft_v).mean().item()),
                "pos_gain_null_frac": float((l_soft_v < l_null_v).float().mean().item()),
                "w_entropy": w_ent,
                "w_max": w_max,
                "same_task_w_frac": st_w,
                "same_cam_top1_frac": float(((cell_c // 16) == (cell_c[top1_idx] // 16)).float().mean().item()),
                "cross_pos_top1_frac": float(((cell_c % 16) != (cell_c[top1_idx] % 16)).float().mean().item()),
                **cov,
            })
        if mb_stats:
            out[dom_str] = {k: round(float(np.mean([d[k] for d in mb_stats])), 5) for k in mb_stats[0]}
    return out


# ---------------------------------------------------------------------------
# Split-Domain Anchor Gradient Calibration & Gradient Cosine Audit
# ---------------------------------------------------------------------------

def _flat_enc_grad(
    raw_model: D13_2MultiSourceModel,
    loss_t: torch.Tensor,
    *,
    retain: bool,
) -> torch.Tensor:
    enc_params = [p for p in raw_model.local_encoder.parameters() if p.requires_grad]
    dev = enc_params[0].device
    if (not loss_t.requires_grad) or float(loss_t.detach().abs().item()) == 0.0:
        return torch.zeros(sum(p.numel() for p in enc_params), device=dev, dtype=torch.float32)
    gs = torch.autograd.grad(loss_t, enc_params, retain_graph=retain, allow_unused=True)
    return torch.cat(
        [
            (g.detach().float().reshape(-1) if g is not None else torch.zeros(p.numel(), device=dev))
            for g, p in zip(gs, enc_params)
        ],
        dim=0,
    )


def _calibrate_anchor_and_audit_ddp(
    raw_model: D13_2MultiSourceModel,
    batch_local: Dict[str, torch.Tensor],
    domain_str: str,
    sched: Any,
    device: torch.device,
    *,
    rank: int,
    world_size: int,
    calibrate_anchor: bool,
    target_anchor_ratio: float = ANCHOR_GRAD_RATIO_TARGET,
    min_lambda: float = 0.05,
    max_lambda: float = 4.0,
) -> Tuple[Optional[float], Dict[str, Any]]:
    """Compute split-domain encoder grads `g_L`, `g_D`, `cos(g_L, g_D)`, and optional Anchor calibration."""
    raw_model.train()
    raw_model.state_encoder_ema.eval()
    raw_model.local_encoder_ema.eval()
    raw_model.anchor_encoder.eval()
    raw_model.zero_grad(set_to_none=True)

    out = raw_model(
        clip_curr=batch_local["clip_curr"].to(device, non_blocking=True).float(),
        pad_curr=None,
        clip_fut=batch_local["clip_fut"].to(device, non_blocking=True).float(),
        pad_fut=None,
        clip_neg=batch_local["clip_neg"].to(device, non_blocking=True).float(),
        pad_neg=None,
        ep_local=batch_local["ep_ids"].to(device, non_blocking=True),
        domain_local=batch_local["domain_ids"].to(device, non_blocking=True),
        task_local_diag=batch_local["task_ids_diag"].to(device, non_blocking=True),
        domain=domain_str,
        w_lam=sched.w_lam,
        w_reuse=sched.w_reuse,
        reuse_active=bool(sched.reuse_active),
        reuse_self_weight=sched.reuse_self_weight,
        w_anchor=(1.0 if calibrate_anchor else sched.w_anchor),
        w_reg=sched.w_reg,
        use_ddp_gather=False,
    )

    lam_new: Optional[float] = None
    info: Dict[str, Any] = {}
    if calibrate_anchor:
        g_reu_loc = _flat_enc_grad(raw_model, out["weighted_reu"], retain=True)
        g_anc_loc = _flat_enc_grad(raw_model, out["raw_anc"], retain=True)
        # Recompute actual total loss with current w_anchor for total grad audit
        tot_actual = out["weighted_lam"] + out["weighted_reu"] + float(sched.w_anchor) * out["raw_anc"] + out["weighted_reg"]
        g_tot_loc = _flat_enc_grad(raw_model, tot_actual, retain=False)
    else:
        g_reu_loc = None
        g_anc_loc = None
        g_tot_loc = _flat_enc_grad(raw_model, out["total_loss"], retain=False)
    raw_model.zero_grad(set_to_none=True)

    # Combine across Rank 0 (LIBERO) and Rank 1 (DROID)
    assert world_size == 2
    g_other = torch.empty_like(g_tot_loc)
    # Rank 1 sends g_D -> Rank 0, Rank 0 computes exact norms & cos(g_L, g_D)
    if rank == 1:
        dist.send(g_tot_loc, dst=0)
    else:
        dist.recv(g_other, src=1)
        n_l = float(g_tot_loc.norm().item())
        n_d = float(g_other.norm().item())
        cos_ld = float(F.cosine_similarity(g_tot_loc.unsqueeze(0), g_other.unsqueeze(0)).item())
        g_comb = 0.5 * (g_tot_loc + g_other)
        info["grad_norm_total_libero"] = round(n_l, 5)
        info["grad_norm_total_droid"] = round(n_d, 5)
        info["grad_norm_total_combined"] = round(float(g_comb.norm().item()), 5)
        info["grad_ratio_droid_over_libero"] = round(n_d / max(n_l, 1e-12), 4)
        info["grad_cos_libero_droid"] = round(cos_ld, 4)

    if calibrate_anchor:
        assert g_reu_loc is not None and g_anc_loc is not None
        g_reu_avg = g_reu_loc.clone()
        g_anc_avg = g_anc_loc.clone()
        dist.all_reduce(g_reu_avg, op=dist.ReduceOp.AVG)
        dist.all_reduce(g_anc_avg, op=dist.ReduceOp.AVG)
        nr = float(g_reu_avg.norm().item())
        na = float(g_anc_avg.norm().item())
        if na > 1e-8 and nr > 1e-8:
            lam_new = float(np.clip(target_anchor_ratio * nr / na, min_lambda, max_lambda))
        else:
            lam_new = float(LAMBDA_ANCHOR_INIT)
        if rank == 0:
            info["grad_norm_reuse_split"] = round(nr, 5)
            info["grad_norm_anchor_raw_split"] = round(na, 5)
            info["calibrated_lambda_anchor"] = round(lam_new, 5)

    return lam_new, info


def _calibrate_anchor_and_audit_single_gpu(
    raw_model: D13_2MultiSourceModel,
    b_lib: Dict[str, torch.Tensor],
    b_dro: Dict[str, torch.Tensor],
    sched: Any,
    device: torch.device,
    *,
    calibrate_anchor: bool,
    target_anchor_ratio: float = ANCHOR_GRAD_RATIO_TARGET,
    min_lambda: float = 0.05,
    max_lambda: float = 4.0,
) -> Tuple[Optional[float], Dict[str, Any]]:
    raw_model.train()
    raw_model.state_encoder_ema.eval()
    raw_model.local_encoder_ema.eval()
    raw_model.anchor_encoder.eval()

    g_tot = {}
    g_reu = {}
    g_anc = {}
    for dom_str, b in (("libero", b_lib), ("droid", b_dro)):
        raw_model.zero_grad(set_to_none=True)
        out = raw_model(
            clip_curr=b["clip_curr"].to(device, non_blocking=True).float(),
            pad_curr=None,
            clip_fut=b["clip_fut"].to(device, non_blocking=True).float(),
            pad_fut=None,
            clip_neg=b["clip_neg"].to(device, non_blocking=True).float(),
            pad_neg=None,
            ep_local=b["ep_ids"].to(device, non_blocking=True),
            domain_local=b["domain_ids"].to(device, non_blocking=True),
            task_local_diag=b["task_ids_diag"].to(device, non_blocking=True),
            domain=dom_str,
            w_lam=sched.w_lam,
            w_reuse=sched.w_reuse,
            reuse_active=bool(sched.reuse_active),
            reuse_self_weight=sched.reuse_self_weight,
            w_anchor=(1.0 if calibrate_anchor else sched.w_anchor),
            w_reg=sched.w_reg,
            use_ddp_gather=False,
        )
        if calibrate_anchor:
            g_reu[dom_str] = _flat_enc_grad(raw_model, out["weighted_reu"], retain=True)
            g_anc[dom_str] = _flat_enc_grad(raw_model, out["raw_anc"], retain=True)
            tot_a = out["weighted_lam"] + out["weighted_reu"] + float(sched.w_anchor) * out["raw_anc"] + out["weighted_reg"]
            g_tot[dom_str] = _flat_enc_grad(raw_model, tot_a, retain=False)
        else:
            g_tot[dom_str] = _flat_enc_grad(raw_model, out["total_loss"], retain=False)
        raw_model.zero_grad(set_to_none=True)

    n_l = float(g_tot["libero"].norm().item())
    n_d = float(g_tot["droid"].norm().item())
    cos_ld = float(F.cosine_similarity(g_tot["libero"].unsqueeze(0), g_tot["droid"].unsqueeze(0)).item())
    info: Dict[str, Any] = {
        "grad_norm_total_libero": round(n_l, 5),
        "grad_norm_total_droid": round(n_d, 5),
        "grad_norm_total_combined": round(float((0.5 * (g_tot["libero"] + g_tot["droid"])).norm().item()), 5),
        "grad_ratio_droid_over_libero": round(n_d / max(n_l, 1e-12), 4),
        "grad_cos_libero_droid": round(cos_ld, 4),
    }
    lam_new = None
    if calibrate_anchor:
        nr = float((0.5 * (g_reu["libero"] + g_reu["droid"])).norm().item())
        na = float((0.5 * (g_anc["libero"] + g_anc["droid"])).norm().item())
        lam_new = float(np.clip(target_anchor_ratio * nr / na, min_lambda, max_lambda)) if (na > 1e-8 and nr > 1e-8) else float(LAMBDA_ANCHOR_INIT)
        info["grad_norm_reuse_split"] = round(nr, 5)
        info["grad_norm_anchor_raw_split"] = round(na, 5)
        info["calibrated_lambda_anchor"] = round(lam_new, 5)
    return lam_new, info


# ---------------------------------------------------------------------------
# Main Training Worker (Domain-Parallel 2-GPU DDP or Single-GPU Grad Accum)
# ---------------------------------------------------------------------------

def _sample_libero_b256(libero: LiberoTrainBank, rng: np.random.Generator) -> Dict[str, Any]:
    b = libero.sample_batch(
        rng,
        chain_clips=LIBERO_CHAIN_PER_STEP,
        combo_clips=LIBERO_COMBO_PER_STEP,
        rank=0,
        world_size=1,
    )
    b["domain_ids"] = torch.full((LIBERO_BATCH_PER_STEP,), DOMAIN_LIBERO, dtype=torch.long)
    return b


def _sample_droid_b256(droid: DeterministicDroidTrainBank, rng: np.random.Generator) -> Dict[str, Any]:
    b = droid.sample_batch(DROID_BATCH_PER_STEP, rng, rank=0, world_size=1)
    b["domain_ids"] = torch.full((DROID_BATCH_PER_STEP,), DOMAIN_DROID, dtype=torch.long)
    return b


def _train_worker(
    rank: int,
    world_size: int,
    init_file: str,
    args: argparse.Namespace,
) -> None:
    is_ddp = world_size == 2
    is_main = rank == 0
    assert world_size in (1, 2), f"D13.3 supports nproc=1 (grad accum) or nproc=2 (domain-parallel DDP), got {world_size}"

    if is_ddp:
        torch.cuda.set_device(rank)
        dist.init_process_group(
            backend="nccl",
            init_method=f"file://{init_file}",
            world_size=world_size,
            rank=rank,
        )
        device = torch.device(f"cuda:{rank}")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    libero_bank: Optional[LiberoTrainBank] = None
    droid_bank: Optional[DeterministicDroidTrainBank] = None
    try:
        run_dir = Path(args.output_dir) if args.output_dir else d13_3_pretrain_dir(args.seed)
        if is_main:
            run_dir.mkdir(parents=True, exist_ok=True)
        if is_ddp:
            dist.barrier()

        if device.type == "cuda":
            torch.cuda.set_device(device)
            torch.cuda.init()
            free_gib, tot_gib = [x / (1024 ** 3) for x in torch.cuda.mem_get_info(device)]
            print(f"[D13.3 GPU rank={rank}] device={device} free={free_gib:.1f} GiB / total={tot_gib:.1f} GiB", flush=True)

        # ---- Load Domain Data Banks (Rank 0 = LIBERO on GPU, Rank 1 = DROID slab on GPU!) ----
        import exp_d.d13.data as _d13_data_mod
        _orig_fadvise = _d13_data_mod._fadvise_dontneed

        val_packs: Dict[str, Dict[str, torch.Tensor]] = {}
        mixed_val_pack: Dict[str, torch.Tensor] = {}
        n_libero_chunks = 1
        n_chain_chunks = 1
        n_combo_chunks = 1
        n_droid_chunks = 1
        droid_train_sha = ""
        libero_storage_used = args.libero_storage
        droid_storage_used = args.droid_storage
        droid_slab_dev_used = args.droid_slab_device

        if (not is_ddp) or rank == 0:
            if libero_storage_used == "auto":
                if device.type == "cuda":
                    fg = torch.cuda.mem_get_info(device)[0] / (1024 ** 3)
                    libero_storage_used = "gpu" if fg >= 66.0 else "ram"
                else:
                    libero_storage_used = "ram"
            _d13_data_mod._fadvise_dontneed = lambda _p: None
            try:
                libero_bank = LiberoTrainBank(
                    p4x4_cache_dir=args.libero_p4x4_dir,
                    s4_cache_dir=args.libero_s4_dir,
                    storage=libero_storage_used,
                    device=device,
                    val_clips_per_bm=args.val_clips,
                )
            finally:
                _d13_data_mod._fadvise_dontneed = _orig_fadvise
            n_libero_chunks = libero_bank.num_chunks_total
            n_chain_chunks = libero_bank.num_chunks_chain
            n_combo_chunks = libero_bank.num_chunks_combo
            val_packs.update(libero_bank.val_packs)
            prepacked_droid_val = D13_AUDIT_DIR / "droid_val_packs.pt"
            if prepacked_droid_val.is_file() and int(args.val_clips) == 512:
                val_packs.update(torch.load(prepacked_droid_val, map_location="cpu", weights_only=False))
            else:
                tmp_idx = DroidP4x4Index(args.droid_cache_dir, max_train_phys_eps=args.droid_max_train_eps)
                val_packs.update(build_droid_val_packs(tmp_idx, max_clips=args.val_clips))
            mixed_val_pack = _build_mixed_val_pack(val_packs, n_per_domain=min(512, args.val_clips))

        if (not is_ddp) or rank == 1:
            droid_index = DroidP4x4Index(args.droid_cache_dir, max_train_phys_eps=args.droid_max_train_eps)
            # Verify exact D13 / D13.2 DROID 30K split SHA
            if args.droid_max_train_eps == 30_000:
                d13_mf = D13_AUDIT_DIR / "droid30k_split_manifest.json"
                if d13_mf.is_file():
                    ref = json.loads(d13_mf.read_text()).get("split_sha256", {})
                    for sp in ("train", "val", "test"):
                        got = droid_index.split_stats(sp).get("phys_ids_sha256")
                        exp = ref.get(sp)
                        if exp and got != exp:
                            raise RuntimeError(f"DROID split SHA mismatch on {sp}: {got} != {exp}")
            if droid_slab_dev_used == "auto":
                if device.type == "cuda":
                    fg = torch.cuda.mem_get_info(device)[0] / (1024 ** 3)
                    need_g = (float(args.droid_slab_gb) / 1.07374) + 22.0
                    droid_slab_dev_used = "cuda" if fg >= need_g else "cpu"
                else:
                    droid_slab_dev_used = "cpu"
            droid_bank = DeterministicDroidTrainBank(
                droid_index,
                storage=droid_storage_used,
                device=device,
                slab_gb=args.droid_slab_gb,
                slab_refresh_steps=args.droid_slab_refresh_steps,
                slab_device=droid_slab_dev_used,
                slab_seed=13100 + VIRTUAL_STAGE1_END,
            )
            n_droid_chunks = int(droid_index.split_stats("train")["num_physical_chunks_0p8s"])
            droid_train_sha = str(droid_index.split_stats("train").get("phys_ids_sha256", ""))
            droid_storage_used = droid_bank.storage
            droid_slab_dev_used = droid_bank.slab_device

        if is_ddp:
            meta_share = [None, None]
            local_meta = {
                "n_libero_chunks": n_libero_chunks,
                "n_chain_chunks": n_chain_chunks,
                "n_combo_chunks": n_combo_chunks,
                "n_droid_chunks": n_droid_chunks,
                "droid_train_sha": droid_train_sha,
                "libero_storage": libero_storage_used,
                "droid_storage": droid_storage_used,
                "droid_slab_device": droid_slab_dev_used,
            }
            dist.all_gather_object(meta_share, local_meta)
            n_libero_chunks = meta_share[0]["n_libero_chunks"]
            n_chain_chunks = meta_share[0]["n_chain_chunks"]
            n_combo_chunks = meta_share[0]["n_combo_chunks"]
            libero_storage_used = meta_share[0]["libero_storage"]
            n_droid_chunks = meta_share[1]["n_droid_chunks"]
            droid_train_sha = meta_share[1]["droid_train_sha"]
            droid_storage_used = meta_share[1]["droid_storage"]
            droid_slab_dev_used = meta_share[1]["droid_slab_device"]

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        t_start = time.monotonic()
        # Exact same model initialization seed as D13.2-A!
        seed_everything(args.seed)
        raw_model = D13_2MultiSourceModel(
            active_cell_reuse=True,
            routing_scope="same_domain",
            saliency_mode="e0_native",
            top_k_active_cells=TOP_K_ACTIVE_CELLS,
            top_k_donors=CELL_TOP_K_DONORS,
            y_rms_mode="per_domain",
            init_seed=args.seed,
            num_st_layers=ENC_NUM_ST_LAYERS,
            state_dim=STATE_DIM,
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

        exposure = MixedExposureTracker(
            n_libero_chunks=n_libero_chunks,
            n_droid_chunks=n_droid_chunks,
            n_chain_chunks=n_chain_chunks,
            n_combo_chunks=n_combo_chunks,
        )

        stop_s2_step = int(args.stage2_steps)
        start_s2_step = 0
        lambda_anchor_calib = float(LAMBDA_ANCHOR_INIT)
        anchor_sha = ""
        history: List[Dict[str, Any]] = []
        grad_history: List[Dict[str, Any]] = []
        resumed_lib_rng = None
        resumed_dro_rng = None
        stage1_restore_info: Dict[str, Any] = {}

        latest_ckpt = run_dir / "latest_full.pt"
        if latest_ckpt.is_file() and (not args.no_resume):
            pl = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
            raw_model.load_state_dict(pl["model"], strict=True)
            ema.load_state_dict(pl["ema"])
            ema.to(device)
            optimizer.load_state_dict(pl["optimizer"])
            start_s2_step = int(pl["stage2_step"])
            lr_scheduler = build_virtual_step_lr_scheduler(
                optimizer,
                stage1_end=VIRTUAL_STAGE1_END,
                warmup_steps=VIRTUAL_WARMUP_STEPS,
                total_virtual_steps=VIRTUAL_TOTAL_STEPS,
            )
            lr_scheduler.load_state_dict(pl["lr_scheduler"])
            extra = pl.get("extra_state", {})
            lambda_anchor_calib = float(extra.get("lambda_anchor_calib", LAMBDA_ANCHOR_INIT))
            if "exposure" in extra:
                exposure.load_state_dict(extra["exposure"])
            resumed_lib_rng = extra.get("libero_rng_state")
            resumed_dro_rng = extra.get("droid_rng_state")
            stage1_restore_info = dict(extra.get("stage1_restore_info", {}))
            if droid_bank is not None and start_s2_step > 0:
                droid_bank.fast_forward_rotations(start_s2_step)
            for p in raw_model.anchor_encoder.parameters():
                p.requires_grad_(False)
            raw_model.anchor_encoder.eval()
            anchor_sha = module_sha256(raw_model.anchor_encoder)
            metrics_p = run_dir / "metrics.json"
            if metrics_p.is_file():
                prev_m = json.loads(metrics_p.read_text())
                history = list(prev_m.get("history", []))
                grad_history = list(prev_m.get("grad_audit_history", []))
            if is_main:
                print(
                    f"[D13.3] Resumed cleanly from {latest_ckpt} @ s2_step={start_s2_step}/{stop_s2_step} "
                    f"(virtual_step={stage2_to_virtual_step(start_s2_step)})",
                    flush=True,
                )
        else:
            s1_path = Path(args.stage1_ckpt) if args.stage1_ckpt else D13_2_SHARED_STAGE1_CKPT
            s1_step, lambda_anchor_calib, anchor_sha, extra = load_d13_2_stage1_checkpoint(
                raw_model, trainable_params, ema, optimizer, s1_path, device
            )
            assert s1_step == VIRTUAL_STAGE1_END, f"Expected Stage-1 step 4000, got {s1_step}"
            if "exposure" in extra:
                exposure.load_state_dict(extra["exposure"])
            stage1_restore_info = {
                "stage1_ckpt": str(s1_path),
                "stage1_step": s1_step,
                "restored_ema_params": extra.get("stage1_restored_ema_params"),
                "restored_opt_params": extra.get("stage1_restored_opt_params"),
                "initial_ema_opt_step": ema.optimization_step,
            }
            # Ensure initial_lr is base LR=2e-4 and scheduler begins at exact virtual_step=4000 LR!
            for pg in optimizer.param_groups:
                pg["initial_lr"] = float(args.lr)
                pg["lr"] = float(args.lr)
            lr_scheduler = build_virtual_step_lr_scheduler(
                optimizer,
                stage1_end=VIRTUAL_STAGE1_END,
                warmup_steps=VIRTUAL_WARMUP_STEPS,
                total_virtual_steps=VIRTUAL_TOTAL_STEPS,
            )
            # Symlink Stage-1 milestones (2K, 4K) into D13.3 milestones dir
            if is_main:
                for ms_s1 in (2000, VIRTUAL_STAGE1_END):
                    src_ms = d13_2_stage1_dir(args.seed) / "milestones" / f"step_{ms_s1:06d}"
                    dst_ms = run_dir / "milestones" / f"step_{ms_s1:06d}"
                    if src_ms.is_dir() and not dst_ms.exists():
                        dst_ms.parent.mkdir(parents=True, exist_ok=True)
                        os.symlink(src_ms, dst_ms)

        # Deterministic per-domain RNGs (identical behavior across 1-GPU & 2-GPU modes!)
        seed_everything(args.seed + 3000 + rank)
        libero_rng = np.random.default_rng(args.seed + 30000)
        droid_rng = np.random.default_rng(args.seed + 40000)
        if resumed_lib_rng is not None:
            libero_rng.bit_generator.state = resumed_lib_rng
        if resumed_dro_rng is not None:
            droid_rng.bit_generator.state = resumed_dro_rng

        # Wrap with DDP when world_size==2 (Rank 0 = LIBERO 256, Rank 1 = DROID 256)
        model_mod: nn.Module = (
            DDP(raw_model, device_ids=[rank], output_device=rank, find_unused_parameters=False)
            if is_ddp
            else raw_model
        )

        enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
        tot_train_n = sum(p.numel() for p in trainable_params)
        config: Dict[str, Any] = {
            "experiment": "d13_3_split_domain_full_pool_reuse",
            "run_name": VARIANT_KEY,
            "variant": VARIANT_KEY,
            "label": VARIANT_LABEL,
            "batch_mode": "split_domain_full_pool",
            "batch_composition": {
                "libero_chain": LIBERO_CHAIN_PER_STEP,
                "libero_combination": LIBERO_COMBO_PER_STEP,
                "libero_total": LIBERO_BATCH_PER_STEP,
                "droid_total": DROID_BATCH_PER_STEP,
                "effective_batch_size": EFFECTIVE_BATCH_SIZE,
            },
            "loss_combination": "0.5 * L_LIBERO + 0.5 * L_DROID",
            "reuse_active": True,
            "active_cell_reuse": True,
            "routing_scope": "same_domain",
            "saliency_mode": "e0_native",
            "top_k_active_cells": TOP_K_ACTIVE_CELLS,
            "top_k_donors": CELL_TOP_K_DONORS,
            "in_domain_candidates_per_query": 255,
            "bg_floor_export": BG_SALIENCY_FLOOR,
            "y_rms_mode": "per_domain",
            "use_per_domain_y_rms": bool(raw_model.use_per_domain_y_rms.item()),
            "target_y_rms_libero": round(float(raw_model.target_y_rms_libero.item()), 6),
            "target_y_rms_droid": round(float(raw_model.target_y_rms_droid.item()), 6),
            "target_y_rms": round(float(raw_model.target_y_rms.item()), 6),
            "anchor_e0_sha256": anchor_sha,
            "seed": int(args.seed),
            "stage1_restore_info": stage1_restore_info,
            "stage2_start_step": start_s2_step,
            "stage2_total_opt_steps": stop_s2_step,
            "virtual_stage1_end": VIRTUAL_STAGE1_END,
            "virtual_stage2_end": VIRTUAL_STAGE2_END,
            "virtual_total_steps": VIRTUAL_TOTAL_STEPS,
            "virtual_warmup_steps": VIRTUAL_WARMUP_STEPS,
            "anchor_calib_s2_steps": list(STAGE2_ANCHOR_CALIB_STEPS),
            "anchor_calib_virtual_steps": [stage2_to_virtual_step(s) for s in STAGE2_ANCHOR_CALIB_STEPS],
            "milestone_s2_steps": list(STAGE2_MILESTONE_STEPS),
            "milestone_virtual_steps": [2000, 4000] + [stage2_to_virtual_step(s) for s in STAGE2_MILESTONE_STEPS],
            "encoder_params": int(enc_params_n),
            "total_trainable_params": int(tot_train_n),
            "lr": float(args.lr),
            "initial_stage2_lr": round(float(lr_scheduler.get_last_lr()[0]), 9),
            "weight_decay": float(args.weight_decay),
            "ema_decay_base": float(args.ema_decay),
            "ema_decay_mode": "compound_2step_exposure_matched",
            "ema_decay_asymptotic_per_opt_step": round(float(args.ema_decay) ** 2, 6),
            "internal_ema_decay_base": INTERNAL_EMA_DECAY_BASE,
            "internal_ema_decay_eff": round(INTERNAL_EMA_DECAY_EFF, 6),
            "grad_clip": float(args.grad_clip),
            "libero_storage": libero_storage_used,
            "droid_storage": droid_storage_used,
            "droid_slab_device": droid_slab_dev_used,
            "droid_slab_gb": float(args.droid_slab_gb),
            "droid_slab_refresh_steps": int(args.droid_slab_refresh_steps),
            "droid_train_ids_sha256": droid_train_sha,
            "world_size": world_size,
            "parallel_mode": "domain_parallel_ddp" if is_ddp else "single_gpu_grad_accum",
            "device_name": f"{world_size}x {torch.cuda.get_device_name(device)}" if device.type == "cuda" else "cpu",
        }

        if is_main:
            atomic_write_json(config, run_dir / "config.json")
            print(
                f"[D13.3/s{args.seed}] enc={enc_params_n/1e6:.2f}M tot={tot_train_n/1e6:.2f}M | "
                f"s2_steps {start_s2_step}->{stop_s2_step} (vstep {stage2_to_virtual_step(start_s2_step)}->{stage2_to_virtual_step(stop_s2_step)}) | "
                f"LR0={lr_scheduler.get_last_lr()[0]:.6e} | E0={anchor_sha} | "
                f"y_rms=(L:{config['target_y_rms_libero']}, D:{config['target_y_rms_droid']}) | "
                f"mode={config['parallel_mode']} storage=(lib:{libero_storage_used}, dro:{droid_storage_used}/{droid_slab_dev_used})",
                flush=True,
            )

        eval_every = int(args.eval_every)
        log_every = int(args.log_every)
        milestone_s2_steps = {int(s) for s in STAGE2_MILESTONE_STEPS if s <= stop_s2_step}
        eval_s2_steps = {stop_s2_step}
        for st in range(eval_every, stop_s2_step + 1, eval_every):
            if st > start_s2_step:
                eval_s2_steps.add(st)
        eval_s2_steps |= {s for s in milestone_s2_steps if start_s2_step < s <= stop_s2_step}
        calib_s2_steps = set(STAGE2_ANCHOR_CALIB_STEPS)

        acc_keys = (
            "tot", "L_tot", "D_tot",
            "L_lam", "D_lam", "L_reu", "D_reu", "L_anc", "D_anc", "L_reg", "D_reg",
            "grad_norm_enc", "L_r2", "D_r2", "L_gain", "D_gain",
            "L_w_ent", "D_w_ent", "cam0_L", "cam0_D",
        )
        acc = {k: 0.0 for k in acc_keys}
        acc_n = 0
        t_win = time.monotonic()
        step_log_path = run_dir / "step_log.jsonl"

        for s2_step in range(start_s2_step + 1, stop_s2_step + 1):
            v_step = stage2_to_virtual_step(s2_step)  # 4002, 4004, ..., 32000

            # Sample domain batches independently
            if is_ddp:
                if rank == 0:
                    assert libero_bank is not None
                    b_local = _sample_libero_b256(libero_bank, libero_rng)
                    dom_local_str = "libero"
                else:
                    assert droid_bank is not None
                    b_local = _sample_droid_b256(droid_bank, droid_rng)
                    dom_local_str = "droid"
            else:
                assert libero_bank is not None and droid_bank is not None
                b_lib = _sample_libero_b256(libero_bank, libero_rng)
                b_dro = _sample_droid_b256(droid_bank, droid_rng)

            # Record exact 512-clip exposure (176 Chain + 80 Combo + 256 DROID)
            exposure.record_mixed_step(LIBERO_CHAIN_PER_STEP, LIBERO_COMBO_PER_STEP, DROID_BATCH_PER_STEP)

            # Virtual-step schedule matching D13.2-A exposure progress
            sched = get_e37_schedule(
                v_step,
                mode="lam_reuse",
                stage1_end=VIRTUAL_STAGE1_END,
                stage2_end=VIRTUAL_STAGE2_END,
                lambda_anchor=lambda_anchor_calib,
                lambda_reg=LAMBDA_REG,
                lambda_metric=0.0,
            )

            # Anchor gradient calibration at exact virtual steps {4250, 5000, 8500} -> s2 {125, 500, 2250}
            if s2_step in calib_s2_steps and sched.reuse_active:
                if is_ddp:
                    # Fresh deterministic audit batch per domain
                    if rank == 0:
                        assert libero_bank is not None
                        b_cal = _sample_libero_b256(libero_bank, np.random.default_rng(13555 + v_step))
                    else:
                        assert droid_bank is not None
                        b_cal = _sample_droid_b256(droid_bank, np.random.default_rng(14555 + v_step))
                    lam_new, ginfo = _calibrate_anchor_and_audit_ddp(
                        raw_model, b_cal, dom_local_str, sched, device,
                        rank=rank, world_size=world_size, calibrate_anchor=True,
                    )
                else:
                    assert libero_bank is not None and droid_bank is not None
                    b_cal_l = _sample_libero_b256(libero_bank, np.random.default_rng(13555 + v_step))
                    b_cal_d = _sample_droid_b256(droid_bank, np.random.default_rng(14555 + v_step))
                    lam_new, ginfo = _calibrate_anchor_and_audit_single_gpu(
                        raw_model, b_cal_l, b_cal_d, sched, device, calibrate_anchor=True
                    )
                assert lam_new is not None
                lambda_anchor_calib = lam_new
                if is_main:
                    ginfo["stage2_step"] = s2_step
                    ginfo["virtual_step"] = v_step
                    ginfo["event"] = "anchor_calib"
                    grad_history.append(ginfo)
                    print(
                        f"[D13.3] GradCalib @s2={s2_step} (v={v_step}): "
                        f"reu_g={ginfo.get('grad_norm_reuse_split', 0):.4f} "
                        f"anc_g={ginfo.get('grad_norm_anchor_raw_split', 0):.4f} "
                        f"||g_L||={ginfo['grad_norm_total_libero']:.4f} ||g_D||={ginfo['grad_norm_total_droid']:.4f} "
                        f"dro/lib={ginfo['grad_ratio_droid_over_libero']:.3f} "
                        f"cos={ginfo['grad_cos_libero_droid']:+.3f} -> lambda_anchor={lam_new:.4f}",
                        flush=True,
                    )
                sched = get_e37_schedule(
                    v_step,
                    mode="lam_reuse",
                    stage1_end=VIRTUAL_STAGE1_END,
                    stage2_end=VIRTUAL_STAGE2_END,
                    lambda_anchor=lambda_anchor_calib,
                    lambda_reg=LAMBDA_REG,
                    lambda_metric=0.0,
                )

            # ---- Split-Domain Forward + Backward ----
            model_mod.train()
            raw_model.state_encoder_ema.eval()
            raw_model.local_encoder_ema.eval()
            raw_model.anchor_encoder.eval()
            optimizer.zero_grad(set_to_none=True)

            if is_ddp:
                out_loc = model_mod(
                    clip_curr=b_local["clip_curr"].to(device, non_blocking=True).float(),
                    pad_curr=None,
                    clip_fut=b_local["clip_fut"].to(device, non_blocking=True).float(),
                    pad_fut=None,
                    clip_neg=b_local["clip_neg"].to(device, non_blocking=True).float(),
                    pad_neg=None,
                    ep_local=b_local["ep_ids"].to(device, non_blocking=True),
                    domain_local=b_local["domain_ids"].to(device, non_blocking=True),
                    task_local_diag=b_local["task_ids_diag"].to(device, non_blocking=True),
                    domain=dom_local_str,
                    w_lam=sched.w_lam,
                    w_reuse=sched.w_reuse,
                    reuse_active=bool(sched.reuse_active),
                    reuse_self_weight=sched.reuse_self_weight,
                    w_anchor=sched.w_anchor,
                    w_reg=sched.w_reg,
                    use_ddp_gather=False,
                )
                # DDP AllReduce AVG across Rank 0 (L_LIBERO) & Rank 1 (L_DROID) -> 0.5*g_L + 0.5*g_D!
                out_loc["total_loss"].backward()

                # Gather scalar telemetry from both ranks (tiny 10-float tensor)
                rs = out_loc["reu_stats"]
                dd = out_loc["domain_diag"]
                loc_vec = torch.tensor(
                    [
                        float(out_loc["total_loss"].detach().item()),
                        float(out_loc["raw_lam"].detach().item()),
                        float(out_loc["raw_reu"].detach().item()),
                        float(out_loc["raw_anc"].detach().item()),
                        float(out_loc["raw_reg"].detach().item()),
                        float(rs["reuse_soft_r2"].item()),
                        float(rs["reuse_gain_over_null"].item()),
                        float(rs["w_entropy"].item()),
                        float(dd.get("active_cam0_frac", 0.0)),
                    ],
                    device=device,
                    dtype=torch.float32,
                )
                gathered_vecs = [torch.empty_like(loc_vec), torch.empty_like(loc_vec)]
                dist.all_gather(gathered_vecs, loc_vec)
                vL = gathered_vecs[0].cpu().tolist()
                vD = gathered_vecs[1].cpu().tolist()
            else:
                out_L = raw_model(
                    clip_curr=b_lib["clip_curr"].to(device, non_blocking=True).float(),
                    pad_curr=None,
                    clip_fut=b_lib["clip_fut"].to(device, non_blocking=True).float(),
                    pad_fut=None,
                    clip_neg=b_lib["clip_neg"].to(device, non_blocking=True).float(),
                    pad_neg=None,
                    ep_local=b_lib["ep_ids"].to(device, non_blocking=True),
                    domain_local=b_lib["domain_ids"].to(device, non_blocking=True),
                    task_local_diag=b_lib["task_ids_diag"].to(device, non_blocking=True),
                    domain="libero",
                    w_lam=sched.w_lam,
                    w_reuse=sched.w_reuse,
                    reuse_active=bool(sched.reuse_active),
                    reuse_self_weight=sched.reuse_self_weight,
                    w_anchor=sched.w_anchor,
                    w_reg=sched.w_reg,
                    use_ddp_gather=False,
                )
                (0.5 * out_L["total_loss"]).backward()

                out_D = raw_model(
                    clip_curr=b_dro["clip_curr"].to(device, non_blocking=True).float(),
                    pad_curr=None,
                    clip_fut=b_dro["clip_fut"].to(device, non_blocking=True).float(),
                    pad_fut=None,
                    clip_neg=b_dro["clip_neg"].to(device, non_blocking=True).float(),
                    pad_neg=None,
                    ep_local=b_dro["ep_ids"].to(device, non_blocking=True),
                    domain_local=b_dro["domain_ids"].to(device, non_blocking=True),
                    task_local_diag=b_dro["task_ids_diag"].to(device, non_blocking=True),
                    domain="droid",
                    w_lam=sched.w_lam,
                    w_reuse=sched.w_reuse,
                    reuse_active=bool(sched.reuse_active),
                    reuse_self_weight=sched.reuse_self_weight,
                    w_anchor=sched.w_anchor,
                    w_reg=sched.w_reg,
                    use_ddp_gather=False,
                )
                (0.5 * out_D["total_loss"]).backward()

                rsL, ddL = out_L["reu_stats"], out_L["domain_diag"]
                rsD, ddD = out_D["reu_stats"], out_D["domain_diag"]
                vL = [
                    float(out_L["total_loss"].detach().item()),
                    float(out_L["raw_lam"].detach().item()),
                    float(out_L["raw_reu"].detach().item()),
                    float(out_L["raw_anc"].detach().item()),
                    float(out_L["raw_reg"].detach().item()),
                    float(rsL["reuse_soft_r2"].item()),
                    float(rsL["reuse_gain_over_null"].item()),
                    float(rsL["w_entropy"].item()),
                    float(ddL.get("active_cam0_frac", 0.0)),
                ]
                vD = [
                    float(out_D["total_loss"].detach().item()),
                    float(out_D["raw_lam"].detach().item()),
                    float(out_D["raw_reu"].detach().item()),
                    float(out_D["raw_anc"].detach().item()),
                    float(out_D["raw_reg"].detach().item()),
                    float(rsD["reuse_soft_r2"].item()),
                    float(rsD["reuse_gain_over_null"].item()),
                    float(rsD["w_entropy"].item()),
                    float(ddD.get("active_cam0_frac", 0.0)),
                ]

            # Combined encoder gradient norm before clipping
            enc_grad_sq = 0.0
            for p in raw_model.local_encoder.parameters():
                if p.grad is not None:
                    enc_grad_sq += float(p.grad.detach().float().square().sum().item())
            enc_grad_norm = math.sqrt(enc_grad_sq)

            # Unified clip, step, virtual-step LR decay, and exposure-matched EMA updates
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            optimizer.step()
            lr_scheduler.step()
            ema_d_eff = step_ema_exposure_matched(ema, trainable_params, v_step)
            raw_model.update_internal_ema(decay=INTERNAL_EMA_DECAY_EFF)

            acc["tot"] += 0.5 * (vL[0] + vD[0])
            acc["L_tot"] += vL[0]; acc["D_tot"] += vD[0]
            acc["L_lam"] += vL[1]; acc["D_lam"] += vD[1]
            acc["L_reu"] += vL[2]; acc["D_reu"] += vD[2]
            acc["L_anc"] += vL[3]; acc["D_anc"] += vD[3]
            acc["L_reg"] += vL[4]; acc["D_reg"] += vD[4]
            acc["grad_norm_enc"] += enc_grad_norm
            acc["L_r2"] += vL[5]; acc["D_r2"] += vD[5]
            acc["L_gain"] += vL[6]; acc["D_gain"] += vD[6]
            acc["L_w_ent"] += vL[7]; acc["D_w_ent"] += vD[7]
            acc["cam0_L"] += vL[8]; acc["cam0_D"] += vD[8]
            acc_n += 1

            if is_main and (s2_step % log_every == 0) and (s2_step not in eval_s2_steps):
                dt = max(time.monotonic() - t_win, 1e-6)
                ips = acc_n / dt
                avg = {k: acc[k] / max(acc_n, 1) for k in acc_keys}
                lr_cur = lr_scheduler.get_last_lr()[0]
                exp_s = exposure.snapshot()
                print(
                    f"[D13.3] s2={s2_step}/{stop_s2_step} (v={v_step}, {ips:.2f} opt_it/s) "
                    f"tot={avg['tot']:.3f} (L={avg['L_tot']:.3f},D={avg['D_tot']:.3f}) "
                    f"lam(L={avg['L_lam']:.2f},D={avg['D_lam']:.2f}) "
                    f"reu(L={avg['L_reu']:.2f},D={avg['D_reu']:.2f}) gEnc={avg['grad_norm_enc']:.3f} | "
                    f"r2(L={avg['L_r2']:.3f},D={avg['D_r2']:.3f}) "
                    f"H(L={avg['L_w_ent']:.2f},D={avg['D_w_ent']:.2f}) "
                    f"cam0(L={avg['cam0_L']*100:.0f}%,D={avg['cam0_D']*100:.0f}%) "
                    f"lr={lr_cur:.2e} ema={ema_d_eff:.5f}",
                    flush=True,
                )
                with open(step_log_path, "a") as f_sl:
                    f_sl.write(json.dumps({
                        "stage2_step": s2_step,
                        "virtual_step": v_step,
                        "lr": lr_cur,
                        "ema_decay_eff": round(ema_d_eff, 6),
                        "opt_it_per_sec": round(ips, 2),
                        "w_lam": round(sched.w_lam, 4),
                        "w_reuse": round(sched.w_reuse, 4),
                        "w_anchor": round(sched.w_anchor, 4),
                        "w_reg": round(sched.w_reg, 4),
                        **{k: round(v, 5) for k, v in avg.items()},
                        "ep_libero": exp_s["equiv_epochs_libero"],
                        "ep_droid": exp_s["equiv_epochs_droid"],
                    }) + "\n")

            if s2_step in eval_s2_steps:
                if is_ddp:
                    dist.barrier()
                    # Periodic split-domain gradient norm & cosine audit on fresh B=256 batches
                    if rank == 0:
                        assert libero_bank is not None
                        b_aud = _sample_libero_b256(libero_bank, np.random.default_rng(13777 + v_step))
                    else:
                        assert droid_bank is not None
                        b_aud = _sample_droid_b256(droid_bank, np.random.default_rng(14777 + v_step))
                    _, ginfo_eval = _calibrate_anchor_and_audit_ddp(
                        raw_model, b_aud, dom_local_str, sched, device,
                        rank=rank, world_size=world_size, calibrate_anchor=False,
                    )
                    # Collect Rank 1's DROID RNG state, coverage stats, peak VRAM & param parity checksum
                    r1_state = [None, None]
                    my_sha = module_sha256(raw_model.local_encoder)
                    my_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
                    local_payload = {
                        "enc_sha": my_sha,
                        "peak_vram_gib": round(my_vram, 2),
                        "droid_rng_state": droid_rng.bit_generator.state if rank == 1 else None,
                        "droid_coverage": droid_bank.coverage_stats() if (rank == 1 and droid_bank is not None) else None,
                        "droid_slab_state": droid_bank.get_slab_state() if (rank == 1 and droid_bank is not None) else None,
                    }
                    dist.all_gather_object(r1_state, local_payload)
                    assert r1_state[0]["enc_sha"] == r1_state[1]["enc_sha"], (
                        f"Rank 0/1 encoder diverged! {r1_state[0]['enc_sha']} != {r1_state[1]['enc_sha']}"
                    )
                    dro_rng_save = r1_state[1]["droid_rng_state"]
                    dro_cov_save = r1_state[1]["droid_coverage"]
                    peak_vram_by_rank = {"rank0_libero": r1_state[0]["peak_vram_gib"], "rank1_droid": r1_state[1]["peak_vram_gib"]}
                else:
                    assert libero_bank is not None and droid_bank is not None
                    b_aud_l = _sample_libero_b256(libero_bank, np.random.default_rng(13777 + v_step))
                    b_aud_d = _sample_droid_b256(droid_bank, np.random.default_rng(14777 + v_step))
                    _, ginfo_eval = _calibrate_anchor_and_audit_single_gpu(
                        raw_model, b_aud_l, b_aud_d, sched, device, calibrate_anchor=False
                    )
                    dro_rng_save = droid_rng.bit_generator.state
                    dro_cov_save = droid_bank.coverage_stats()
                    vram0 = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
                    peak_vram_by_rank = {"rank0": round(vram0, 2)}

                if is_main:
                    ips = acc_n / max(time.monotonic() - t_win, 1e-6)
                    ginfo_eval["stage2_step"] = s2_step
                    ginfo_eval["virtual_step"] = v_step
                    ginfo_eval["event"] = "periodic_eval"
                    grad_history.append(ginfo_eval)

                    backup = [p.detach().clone() for p in trainable_params]
                    ema.copy_to(trainable_params)

                    val_m = evaluate_d13_2_validation(raw_model, val_packs, mixed_val_pack, device)
                    val_m["full_indomain_reuse_m255"] = evaluate_full_indomain_reuse_val(raw_model, val_packs, device)

                    exp_snap = exposure.snapshot()
                    lr_cur = lr_scheduler.get_last_lr()[0]
                    rec_h = {
                        "stage2_step": s2_step,
                        "step": v_step,
                        "virtual_step": v_step,
                        "stage": sched.stage,
                        "lr": lr_cur,
                        "ema_decay_eff": round(float(ema_d_eff), 6),
                        "elapsed_sec": round(time.monotonic() - t_start, 1),
                        "opt_it_per_sec": round(ips, 2),
                        "peak_vram_gib": peak_vram_by_rank,
                        "train_avg": {k: round(acc[k] / max(acc_n, 1), 5) for k in acc_keys},
                        "grad_audit": ginfo_eval,
                        "exposure": exp_snap,
                        "coverage": {
                            "libero": libero_bank.coverage_stats() if libero_bank is not None else {},
                            "droid": dro_cov_save,
                        },
                        "lambda_anchor_calib": round(lambda_anchor_calib, 5),
                        "val": val_m,
                    }
                    history.append(rec_h)

                    gop = val_m["pooled_z_op"]
                    fi_L = val_m["full_indomain_reuse_m255"].get("libero", {})
                    fi_D = val_m["full_indomain_reuse_m255"].get("droid", {})
                    print(
                        f"[D13.3 Val] s2={s2_step}/{stop_s2_step} (v={v_step}, {ips:.2f} opt_it/s) "
                        f"z_op(EV={gop['ev_erank_tok']}, SV={gop['sv_erank_tok']}, std={gop['std_mean']}, aniso={gop['aniso']}) | "
                        f"M255 R2(L={fi_L.get('soft_r2',0):.4f}, D={fi_D.get('soft_r2',0):.4f}) "
                        f"Gain(L={fi_L.get('gain_null',0):+.4f}, D={fi_D.get('gain_null',0):+.4f}) "
                        f"grad_D/L={ginfo_eval['grad_ratio_droid_over_libero']:.2f} "
                        f"cos_LD={ginfo_eval['grad_cos_libero_droid']:+.3f} VRAM={peak_vram_by_rank}",
                        flush=True,
                    )

                    if s2_step == stop_s2_step:
                        save_d13_2_encoder_ema(raw_model, config, v_step, val_m, run_dir / "encoder_ema.pt")
                    if s2_step in milestone_s2_steps:
                        ms_dir = run_dir / "milestones" / f"step_{v_step:06d}"
                        ms_dir.mkdir(parents=True, exist_ok=True)
                        save_d13_2_encoder_ema(raw_model, config, v_step, val_m, ms_dir / "encoder_ema.pt")

                    for p, b in zip(trainable_params, backup):
                        p.data.copy_(b)

                    extra_save = {
                        "lambda_anchor_calib": lambda_anchor_calib,
                        "exposure": exposure.state_dict(),
                        "libero_rng_state": libero_rng.bit_generator.state,
                        "droid_rng_state": dro_rng_save,
                        "stage1_restore_info": stage1_restore_info,
                    }
                    _save_full_ckpt(
                        raw_model, ema, optimizer, lr_scheduler, config, s2_step, v_step, val_m, extra_save,
                        run_dir / "latest_full.pt",
                    )
                    if s2_step in milestone_s2_steps:
                        ms_dir = run_dir / "milestones" / f"step_{v_step:06d}"
                        _save_full_ckpt(
                            raw_model, ema, optimizer, lr_scheduler, config, s2_step, v_step, val_m, extra_save,
                            ms_dir / "latest_full.pt",
                        )

                    cur_sha = module_sha256(raw_model.anchor_encoder)
                    assert cur_sha == anchor_sha, f"Anchor E0 drifted! {cur_sha} != {anchor_sha}"

                    atomic_write_json(
                        {
                            "config": config,
                            "peak_vram_gib": peak_vram_by_rank,
                            "elapsed_sec": round(time.monotonic() - t_start, 1),
                            "exposure_final": exp_snap,
                            "coverage": {
                                "libero": libero_bank.coverage_stats() if libero_bank is not None else {},
                                "droid": dro_cov_save,
                            },
                            "grad_audit_history": grad_history,
                            "history": history,
                        },
                        run_dir / "metrics.json",
                    )

                if is_ddp:
                    dist.barrier()
                acc = {k: 0.0 for k in acc_keys}
                acc_n = 0
                t_win = time.monotonic()

        # Export frozen LIBERO (32, 768) chunk cache using D13_2FrozenBehaviorEncoder (exact E0-native soft gating!)
        if is_main and (not args.skip_export):
            out_cc = run_dir / "chunk_cache_32x768.pt"
            if not out_cc.is_file() or args.force_export:
                # Free LIBERO GPU bank first if needed so export has plenty of VRAM
                if libero_bank is not None:
                    libero_bank.close()
                    libero_bank = None
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                enc_eval, _ = load_d13_2_frozen_encoder(run_dir / "encoder_ema.pt", device=device)
                exp_info = export_frozen_chunk_cache(
                    enc_eval,
                    out_cc,
                    device,
                    p4x4_cache_dir=args.libero_p4x4_dir,
                    s4_cache_dir=args.libero_s4_dir,
                )
                m_path = run_dir / "metrics.json"
                if m_path.is_file():
                    m_data = json.loads(m_path.read_text())
                    m_data["export_info"] = exp_info
                    atomic_write_json(m_data, m_path)
                print(f"[D13.3 Export] Done: {exp_info}", flush=True)
        if is_ddp:
            dist.barrier()
    finally:
        if libero_bank is not None:
            libero_bank.close()
        if droid_bank is not None:
            droid_bank.close()
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--stage1-ckpt", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--libero-p4x4-dir", type=Path, default=LIBERO_P4X4_CACHE_DIR)
    p.add_argument("--libero-s4-dir", type=Path, default=LIBERO_S4_CACHE_DIR)
    p.add_argument("--droid-cache-dir", type=Path, default=None)
    p.add_argument("--libero-storage", type=str, default="auto", choices=("auto", "gpu", "ram", "mmap"))
    p.add_argument("--droid-storage", type=str, default="auto", choices=("auto", "gpu", "ram", "slab", "mmap"))
    p.add_argument("--droid-slab-gb", type=float, default=24.0)
    p.add_argument("--droid-slab-refresh-steps", type=int, default=1400)
    p.add_argument("--droid-slab-device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--droid-max-train-eps", type=int, default=30_000)
    p.add_argument("--stage2-steps", type=int, default=STAGE2_TOTAL_OPT_STEPS)
    p.add_argument("--lr", type=float, default=PRETRAIN_LR)
    p.add_argument("--weight-decay", type=float, default=PRETRAIN_WEIGHT_DECAY)
    p.add_argument("--grad-clip", type=float, default=PRETRAIN_GRAD_CLIP)
    p.add_argument("--ema-decay", type=float, default=PRETRAIN_EMA_DECAY)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--val-clips", type=int, default=512)
    p.add_argument("--skip-export", action="store_true")
    p.add_argument("--force-export", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--nproc", type=int, default=2, choices=(1, 2))
    return p.parse_args()


def main() -> None:
    ensure_dirs()
    args = parse_args()
    world_size = int(args.nproc)
    if world_size == 2:
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        assert n_gpus >= 2, f"Requested nproc=2 but visible GPUs={n_gpus}"
        init_file = str(D13_3_LOG_DIR / f"d13_3_ddp_{os.getpid()}_{int(time.time())}.init")
        if os.path.exists(init_file):
            os.unlink(init_file)
        try:
            mp.spawn(_train_worker, args=(world_size, init_file, args), nprocs=world_size, join=True)
        finally:
            if os.path.exists(init_file):
                try:
                    os.unlink(init_file)
                except OSError:
                    pass
    else:
        _train_worker(0, 1, "", args)


if __name__ == "__main__":
    main()
