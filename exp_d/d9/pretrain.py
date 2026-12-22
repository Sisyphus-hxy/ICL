#!/usr/bin/env python3
"""D9 Pretrainer: Unified Global vs Selective Cross-Demonstration Reuse.

Branches from shared D2 Stage-1 4K Bootstrap (`stage1_4000.pt`, frozen Anchor E0 sha=7da3f4dfc0de06bb)
and trains 4,000 -> 16,000 steps (`B=256` = 176 Chain + 80 Combo random sampling, `seed=42`):
  - Arm A (`d9_global`)    : Unified 4-subframe shared Predictor + direct foreground-weighted
                             384D `z_op` cosine Top-16 routing, global Cross-Demo Reuse.
  - Arm B (`d9_selective`) : Identical to Arm A except replacing global Reuse with selective
                             local Reuse `w_ij(t, s) = sg[exp(-relu(Delta_ij(t, s)) / sigma)]`.

Protocol Invariants:
  - Fixed 16f, W=0, DINO 4x4, 1.25Hz, 32x768, full 384D z_op, ZERO Global Router MLP.
  - Anchor calibration strictly at `{4250, 5000, 8500}` (NO 12K recalibration).
  - PyTorch 2.8 cuDNN FlashAttention (`SDPBackend.CUDNN_ATTENTION`) + `--gpu-resident`.
  - Exports native `load_frozen_d3_encoder`-compatible `encoder_ema.pt` + `chunk_cache_32x768.pt`.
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
from e37.pretrain import get_e37_schedule

from exp_d.d2.data import D2P4x4DataPool
from exp_d.d2.model import D2BehaviorModel, module_sha256
from exp_d.d2.pretrain import _compute_token_geom
from exp_d.d3.model import compute_self_supervised_saliency, load_frozen_d3_encoder
from exp_d.d3.pretrain import export_frozen_chunk_cache

from exp_d.d9 import (
    ANCHOR_GRAD_RATIO_TARGET,
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    D2_STAGE1_CKPT,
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
from exp_d.d9.model import (
    D9BehaviorModel,
    compute_unified_ts_loss,
    extract_d9_unified_curr4f_target,
)


def _save_d9_encoder_ema(
    raw_model: D9BehaviorModel,
    config: Dict[str, Any],
    step: int,
    val_metrics: Dict[str, Any],
    out_path: Path,
) -> None:
    """Save exported encoder_ema.pt strictly compatible with `load_frozen_d3_encoder`."""
    payload: Dict[str, Any] = {
        "encoder_state_dict": raw_model.local_encoder.state_dict(),
        "anchor_encoder_state_dict": raw_model.anchor_encoder.state_dict(),
        "config": config,
        "step": int(step),
        "val_metrics": val_metrics,
        "target_y_rms": float(raw_model.target_y_rms.item()),
        "anchor_e0_sha256": module_sha256(raw_model.anchor_encoder),
    }
    atomic_torch_save(payload, out_path)


def _save_full_ckpt(
    raw_model: D9BehaviorModel,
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


def _load_d2_stage1_into_d9(
    raw_model: D9BehaviorModel,
    trainable_params: List[nn.Parameter],
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    stage1_ckpt: Path,
    device: torch.device,
) -> Tuple[int, float, str]:
    """Load exact shared D2 Stage-1 4K Bootstrap into D9BehaviorModel (continuous EMA & optimizer)."""
    assert stage1_ckpt.is_file(), f"Missing D2 Stage-1 ckpt: {stage1_ckpt}"
    pl = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    src_sd = pl["model"]

    # Exclude D2 reuse_module.* (replaced by D9SelectiveReuseModule)
    filtered_sd = {k: v for k, v in src_sd.items() if not k.startswith("reuse_module.")}
    incomp = raw_model.load_state_dict(filtered_sd, strict=False)
    for k in incomp.missing_keys:
        assert k.startswith(("reuse_module.", "target_dino_rms", "target_ssm_rms")), (
            f"Unexpected missing key loading Stage-1 into D9: {k}"
        )
    assert not incomp.unexpected_keys, f"Unexpected keys loading Stage-1 into D9: {incomp.unexpected_keys}"

    for p in raw_model.anchor_encoder.parameters():
        p.requires_grad_(False)
    raw_model.anchor_encoder.eval()
    assert bool(raw_model.anchor_frozen_ready.item()), "Stage-1 ckpt missing frozen Anchor E0!"
    anchor_sha = module_sha256(raw_model.anchor_encoder)

    # Restore EMA shadow & optimizer state for shared encoder/LAM/anchor_proj params
    tmp_d2 = D2BehaviorModel()
    d2_names = [n for n, p in tmp_d2.named_parameters() if p.requires_grad]
    del tmp_d2
    src_ema_shadow = pl["ema"]["shadow_params"]
    assert len(d2_names) == len(src_ema_shadow)
    d2_ema_by_name = {n: s for n, s in zip(d2_names, src_ema_shadow)}

    src_opt_state = pl["optimizer"]["state"]
    src_param_groups = pl["optimizer"]["param_groups"][0]["params"]
    d2_opt_by_name = {}
    for idx, pid in enumerate(src_param_groups):
        if pid in src_opt_state:
            d2_opt_by_name[d2_names[idx]] = src_opt_state[pid]

    d9_shared_set = {
        n for n, p in raw_model.named_parameters() if p.requires_grad and not n.startswith("reuse_module.")
    }
    d9_names = [n for n, p in raw_model.named_parameters() if p.requires_grad]
    assert len(d9_names) == len(trainable_params)
    for idx, (name, p) in enumerate(zip(d9_names, trainable_params)):
        if name in d9_shared_set and name in d2_ema_by_name:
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


@torch.no_grad()
def calibrate_d9_target_rms(
    raw_model: D9BehaviorModel,
    pool: D2P4x4DataPool,
    device: torch.device,
    *,
    n_batches: int = 16,
    seed: int = 94001,
) -> Tuple[float, float]:
    """Calibrate stop-grad `target_dino_rms` and `target_ssm_rms` once on unlabeled train batches."""
    rng = np.random.default_rng(seed)
    dino_sq, ssm_sq = 0.0, 0.0
    for _ in range(n_batches):
        b = pool.gather_rank_batch("random", rng, rank=0, world_size=1)
        cc = b["clip_curr"].to(device, non_blocking=True).float()
        cf = b["clip_fut"].to(device, non_blocking=True).float()
        yd, ys, _ = extract_d9_unified_curr4f_target(cc, cf, rms_dino=1.0, rms_ssm=1.0)
        dino_sq += float(yd.square().mean().item())
        ssm_sq += float(ys.square().mean().item())
    rd = max(math.sqrt(dino_sq / n_batches), 1e-4)
    rs = max(math.sqrt(ssm_sq / n_batches), 1e-4)
    raw_model.target_dino_rms.fill_(rd)
    raw_model.target_ssm_rms.fill_(rs)
    return rd, rs


@torch.inference_mode()
def evaluate_d9_validation(
    raw_model: D9BehaviorModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate Val Reuse Donor Necessity (Self / Cross / Null / Shuffle), Selective Weights & Geometry."""
    raw_model.eval()
    rm = raw_model.reuse_module
    per_bm: Dict[str, Any] = {}
    all_zop: List[torch.Tensor] = []
    all_zctx: List[torch.Tensor] = []

    for bm, pack in val_packs.items():
        cc = pack["clip_curr"].to(device).float()
        cf = pack["clip_fut"].to(device).float()
        ep = pack["ep_ids"].to(device)
        tid = pack["task_ids"].to(device)
        N = cc.shape[0]

        zctx_l, zop_l, ctx_l, gate_l = [], [], [], []
        yd_l, ys_l, ec_l = [], [], []
        for s in range(0, N, 128):
            e = min(s + 128, N)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_t = raw_model.encode_local_behavior(cc[s:e])
            zctx_l.append(raw_model.extract_z_ctx(b_t).float())
            zop_l.append(raw_model.extract_z_op(b_t).float())
            anc_b = raw_model.encode_e38b_anchor_signals(cc[s:e], None, cf[s:e], None)
            ctx_l.append(anc_b["ctx_reuse"])
            g_b, _, _, _ = compute_self_supervised_saliency(
                anc_b["tgt_reuse"], top_k=raw_model.top_k_active_cells, bg_floor=raw_model.bg_floor
            )
            gate_l.append(g_b)
            yd_b, ys_b, ec_b = extract_d9_unified_curr4f_target(
                cc[s:e], cf[s:e], rms_dino=raw_model.target_dino_rms, rms_ssm=raw_model.target_ssm_rms
            )
            yd_l.append(yd_b)
            ys_l.append(ys_b)
            ec_l.append(ec_b)

        Z_ctx = torch.cat(zctx_l, dim=0)
        Z_op = torch.cat(zop_l, dim=0)
        CTX = torch.cat(ctx_l, dim=0)
        GATE = torch.cat(gate_l, dim=0)
        YD = torch.cat(yd_l, dim=0)
        YS = torch.cat(ys_l, dim=0)
        EC = torch.cat(ec_l, dim=0)
        F0 = cc[:, 0].reshape(N, NUM_SPATIAL_TOKENS, DINO_DIM)

        # Direct foreground-weighted 384D z_op cosine Top-16 routing
        rt = rm.compute_direct_cosine_routing(Z_op, GATE, Z_op, GATE, ep, ep)
        a_fg = rt["a_fg_q"]
        top_idx = rt["top_idx"]  # (N, K)
        p_cross = rt["p_cross"]
        p_null = rt["p_null"]
        p_cond = p_cross / p_cross.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        e_norm = EC / EC.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        a_loss = 0.5 * a_fg + 0.5 * e_norm
        a_ts = a_loss[:, None, :] / 4.0

        Z_g = Z_op * GATE.unsqueeze(-1)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            hc = rm.predictor.encode_query_ctx(CTX, F0)
            hd, gm, bt = rm.predictor.encode_behavior(Z_g, a_fg)
            hd0, gm0, bt0 = rm.predictor.encode_behavior(torch.zeros_like(Z_g), None)

            # Evaluate Self, Null, Top-1 Cross, and Deterministic Shuffle
            pred_self = rm.predictor.decode_from_encoded(hc, hd, gm, bt)
            pred_null = rm.predictor.decode_from_encoded(hc, hd0, gm0, bt0)
            t1_idx = top_idx[:, 0]
            pred_t1 = rm.predictor.decode_from_encoded(hc, hd[t1_idx], gm[t1_idx], bt[t1_idx])
            shuf_idx = torch.roll(torch.arange(N, device=device), shifts=N // 2 + 7)
            same_ep_sh = ep[shuf_idx] == ep
            if same_ep_sh.any():
                shuf_idx = torch.where(same_ep_sh, (shuf_idx + 1) % N, shuf_idx)
            pred_shuf = rm.predictor.decode_from_encoded(hc, hd[shuf_idx], gm[shuf_idx], bt[shuf_idx])

            # Soft-weighted prediction loss across all K=16 donors
            l_cross_all = []
            for ks in range(0, top_idx.shape[1], 4):
                ke = min(ks + 4, top_idx.shape[1])
                ic = top_idx[:, ks:ke]
                lk = rm._chunk_cross_loss(hc, hd[ic], gm[ic], bt[ic], YD, YS)
                l_cross_all.append(lk)
            l_cross_ts = torch.cat(l_cross_all, dim=1)  # (N, K, 4, 32)

        l_self_ts = compute_unified_ts_loss(pred_self, YD, YS, w_ssm=rm.w_ssm, diff_weight=rm.diff_weight)
        l_null_ts = compute_unified_ts_loss(pred_null, YD, YS, w_ssm=rm.w_ssm, diff_weight=rm.diff_weight)
        l_t1_ts = compute_unified_ts_loss(pred_t1, YD, YS, w_ssm=rm.w_ssm, diff_weight=rm.diff_weight)
        l_shuf_ts = compute_unified_ts_loss(pred_shuf, YD, YS, w_ssm=rm.w_ssm, diff_weight=rm.diff_weight)

        # Unified R^2 helper
        vd = (YD - YD.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item()
        vs = (YS - YS.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item()

        def _r2_u(pr: torch.Tensor) -> float:
            r2d = 1.0 - float((pr[..., :DINO_DIM].float() - YD).square().mean().item()) / vd
            r2s = 1.0 - float((pr[..., DINO_DIM:].float() - YS).square().mean().item()) / vs
            return float((1.0 - rm.w_ssm) * r2d + rm.w_ssm * r2s)

        self_r2 = _r2_u(pred_self)
        t1_r2 = _r2_u(pred_t1)
        null_r2 = _r2_u(pred_null)
        shuf_r2 = _r2_u(pred_shuf)

        l_self_m = float((l_self_ts * a_ts).sum(dim=(-2, -1)).mean().item())
        l_null_m = float((l_null_ts * a_ts).sum(dim=(-2, -1)).mean().item())
        l_t1_m = float((l_t1_ts * a_ts).sum(dim=(-2, -1)).mean().item())
        l_shuf_m = float((l_shuf_ts * a_ts).sum(dim=(-2, -1)).mean().item())
        l_soft_m = float((p_cond[:, :, None, None] * (a_loss[:, None, None, :] / 4.0) * l_cross_ts).sum().item() / N)

        # Selective weight & substitution cost diagnostics
        delta_ts = l_cross_ts - l_self_ts[:, None, :, :]
        pos_delta = F.relu(delta_ts)
        sigma = rm.sigma_ema.clamp_min(rm.sigma_min)
        w_sel = torch.exp(-pos_delta / sigma)
        w_use = w_sel if rm.selective else torch.ones_like(w_sel)
        eff_cov = float((p_cross[:, :, None, None] * (a_loss[:, None, None, :] / 4.0) * w_use).sum().item() / N)
        fg_w = p_cond[:, :, None, None] * (a_loss[:, None, None, :] / 4.0)
        w_sel_fg = float(((w_sel * fg_w).sum() / (fg_w.sum() * 4.0).clamp_min(1e-6)).item())
        d_t1_flat = pos_delta[:, 0].reshape(N, -1)

        st_topk = (tid[:, None] == tid[top_idx]).float()
        same_task_w = float((p_cond * st_topk).sum(dim=-1).mean().item())
        same_task_t1 = float(st_topk[:, 0].mean().item())

        per_bm[bm] = {
            "z_op": _compute_token_geom(Z_op),
            "z_ctx": _compute_token_geom(Z_ctx),
            "self_r2": round(self_r2, 4),
            "top1_r2": round(t1_r2, 4),
            "null_r2": round(null_r2, 4),
            "shuf_r2": round(shuf_r2, 4),
            "shuf_drop_r2": round(t1_r2 - shuf_r2, 4),
            "self_loss": round(l_self_m, 5),
            "soft_loss": round(l_soft_m, 5),
            "top1_loss": round(l_t1_m, 5),
            "null_loss": round(l_null_m, 5),
            "shuf_loss": round(l_shuf_m, 5),
            "gain_vs_null": round(l_null_m - l_soft_m, 5),
            "t1_gain_vs_null": round(l_null_m - l_t1_m, 5),
            "t1_gain_vs_shuf": round(l_shuf_m - l_t1_m, 5),
            "eff_coverage": round(eff_cov, 4),
            "w_sel_fg_mean": round(w_sel_fg, 4),
            "w_sel_cam0": round(float(w_sel[:, 0, :, :16].mean().item()), 4),
            "w_sel_cam1": round(float(w_sel[:, 0, :, 16:].mean().item()), 4),
            "delta_p10": round(float(torch.quantile(d_t1_flat, 0.10, dim=-1).mean().item()), 5),
            "delta_p50": round(float(torch.quantile(d_t1_flat, 0.50, dim=-1).mean().item()), 5),
            "delta_p90": round(float(torch.quantile(d_t1_flat, 0.90, dim=-1).mean().item()), 5),
            "reject_prob": round(float(p_null.mean().item()), 4),
            "val_same_task_w_frac": round(same_task_w, 4),
            "val_same_task_t1_frac": round(same_task_t1, 4),
        }
        all_zop.append(Z_op)
        all_zctx.append(Z_ctx)

    bms = list(val_packs.keys())
    return {
        "per_benchmark": per_bm,
        "pooled_z_op": _compute_token_geom(torch.cat(all_zop, dim=0)),
        "pooled_z_ctx": _compute_token_geom(torch.cat(all_zctx, dim=0)),
        "mean_self_r2": round(float(np.mean([per_bm[b]["self_r2"] for b in bms])), 4),
        "mean_top1_r2": round(float(np.mean([per_bm[b]["top1_r2"] for b in bms])), 4),
        "mean_null_r2": round(float(np.mean([per_bm[b]["null_r2"] for b in bms])), 4),
        "mean_shuf_r2": round(float(np.mean([per_bm[b]["shuf_r2"] for b in bms])), 4),
        "mean_shuf_drop_r2": round(float(np.mean([per_bm[b]["shuf_drop_r2"] for b in bms])), 4),
        "mean_gain_vs_null": round(float(np.mean([per_bm[b]["gain_vs_null"] for b in bms])), 5),
        "mean_eff_coverage": round(float(np.mean([per_bm[b]["eff_coverage"] for b in bms])), 4),
        "mean_w_sel_fg": round(float(np.mean([per_bm[b]["w_sel_fg_mean"] for b in bms])), 4),
        "mean_reject_prob": round(float(np.mean([per_bm[b]["reject_prob"] for b in bms])), 4),
        "sigma_ema": round(float(rm.sigma_ema.item()), 5),
        "temp": round(float(rm.log_temp.exp().clamp(0.05, 0.50).item()), 4),
        "reject_thresh": round(float(rm.reject_thresh.clamp(-0.20, 0.95).item()), 4),
    }


def _audit_and_optionally_calibrate_grads(
    raw_model: D9BehaviorModel,
    batch_gpu: Dict[str, torch.Tensor],
    sched: Any,
    *,
    beta_sel: float,
    calibrate_anchor: bool,
    target_ratio: float = ANCHOR_GRAD_RATIO_TARGET,
    min_lambda: float = 0.05,
    max_lambda: float = 4.0,
) -> Tuple[Optional[float], Dict[str, float]]:
    """Measure exact per-loss encoder gradient norms; optionally calibrate `lambda_anchor`."""
    raw_model.train()
    raw_model.state_encoder_ema.eval()
    raw_model.local_encoder_ema.eval()
    raw_model.anchor_encoder.eval()
    enc_params = [p for p in raw_model.local_encoder.parameters() if p.requires_grad]

    def _gnorm(loss_t: torch.Tensor, retain: bool) -> float:
        if not loss_t.requires_grad:
            return 0.0
        gs = torch.autograd.grad(loss_t, enc_params, retain_graph=retain, allow_unused=True)
        return math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in gs if g is not None))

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
        reuse_active=True,
        w_anchor=1.0,
        w_reg=sched.w_reg,
        beta_sel=beta_sel,
        update_sigma=False,
    )
    rs = out["reu_stats"]
    n_self = _gnorm(float(sched.w_reuse) * rs["_loss_self_raw"], retain=True)
    n_cross = _gnorm(float(sched.w_reuse) * rs["_loss_cross_raw"], retain=True)
    n_route = _gnorm(float(sched.w_reuse) * 0.10 * rs["_loss_route_raw"], retain=True)
    n_reu = _gnorm(out["weighted_reu"], retain=True)
    n_lam = _gnorm(out["weighted_lam"], retain=True)
    n_reg = _gnorm(out["weighted_reg"], retain=True)
    n_anc_raw = _gnorm(out["raw_anc"], retain=False)
    raw_model.zero_grad(set_to_none=True)

    lam_new: Optional[float] = None
    if calibrate_anchor:
        if n_anc_raw > 1e-8 and n_reu > 1e-8:
            lam_new = float(np.clip(target_ratio * n_reu / n_anc_raw, min_lambda, max_lambda))
        else:
            lam_new = LAMBDA_ANCHOR_INIT

    lam_eff = lam_new if lam_new is not None else float(sched.w_anchor)
    info = {
        "calibrated": bool(calibrate_anchor),
        "grad_norm_reuse_total": round(n_reu, 5),
        "grad_norm_self": round(n_self, 5),
        "grad_norm_cross": round(n_cross, 5),
        "grad_norm_route": round(n_route, 5),
        "grad_norm_lam": round(n_lam, 5),
        "grad_norm_reg": round(n_reg, 5),
        "grad_norm_anchor_raw": round(n_anc_raw, 5),
        "grad_norm_anchor_weighted": round(lam_eff * n_anc_raw, 5),
        "cross_to_self_grad_ratio": round(n_cross / max(n_self, 1e-8), 4),
        "route_to_self_grad_ratio": round(n_route / max(n_self, 1e-8), 4),
        "lambda_anchor": round(lam_eff, 5),
    }
    return lam_new, info


def train_variant(args: argparse.Namespace) -> None:
    ensure_dirs()
    spec = VARIANT_SPECS[args.variant]
    selective = bool(spec["selective"])
    top_k_donors = int(spec["top_k_donors"])
    top_k_active_cells = int(spec["top_k_active_cells"])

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

    raw_model = D9BehaviorModel(
        selective=selective,
        top_k_active_cells=top_k_active_cells,
        bg_floor=BG_SALIENCY_FLOOR,
        init_seed=args.seed,
        num_st_layers=ENC_NUM_ST_LAYERS,
        state_dim=STATE_DIM,
        top_k_donors=top_k_donors,
        init_temp=0.07,
        init_reject_thresh=0.70,
        w_ssm=float(args.w_ssm),
        diff_weight=float(args.diff_weight),
        static_alpha=STATIC_ALPHA,
        dropout=ENC_DROPOUT,
        k_chunk=int(args.k_chunk),
        use_ckpt=True,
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

    latest_ckpt = run_dir / "latest_full.pt"
    history: List[Dict[str, Any]] = []
    grad_history: List[Dict[str, Any]] = []

    if args.resume and latest_ckpt.is_file():
        pl = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(pl["model"], strict=True)
        ema.load_state_dict(pl["ema"])
        ema.to(device)
        optimizer.load_state_dict(pl["optimizer"])
        lr_scheduler.load_state_dict(pl["lr_scheduler"])
        start_step = int(pl["step"])
        lambda_anchor_calib = float(pl.get("extra_state", {}).get("lambda_anchor_calib", LAMBDA_ANCHOR_INIT))
        anchor_sha = module_sha256(raw_model.anchor_encoder)
        rd = float(raw_model.target_dino_rms.item())
        rs = float(raw_model.target_ssm_rms.item())
        if (run_dir / "metrics.json").is_file():
            old_m = json.loads((run_dir / "metrics.json").read_text())
            history = old_m.get("history", [])
            grad_history = old_m.get("grad_calibration", [])
        print(f"[D9:{args.variant}] Resumed from step={start_step} (lambda_anc={lambda_anchor_calib:.4f})", flush=True)
    else:
        start_step, lambda_anchor_calib, anchor_sha = _load_d2_stage1_into_d9(
            raw_model, trainable_params, ema, optimizer, lr_scheduler, Path(args.stage1_ckpt), device
        )
        rd, rs = calibrate_d9_target_rms(raw_model, pool, device, n_batches=16, seed=94001)
        print(
            f"[D9:{args.variant}] Calibrated unified curr4f target RMS: dino={rd:.5f}, ssm={rs:.5f}",
            flush=True,
        )

    stop_step = min(int(args.stop_step), total_steps)
    seed_everything(args.seed + 2000 + start_step)
    data_rng = np.random.default_rng(args.seed + 20000 + start_step)

    enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
    reu_params_n = sum(p.numel() for p in raw_model.reuse_module.parameters())
    tot_train_n = sum(p.numel() for p in trainable_params)

    config: Dict[str, Any] = {
        "experiment": "d9_selective_cross_demo_reuse",
        "variant": str(args.variant),
        "label": spec["label"],
        "selective": selective,
        "active_cell_reuse": True,
        "struct_code": False,
        "global_router_mlp_removed": True,
        "direct_fg_zop_cosine_routing": True,
        "top_k_active_cells": top_k_active_cells,
        "top_k_donors": top_k_donors,
        "unified_target": "curr4f_dino_plus_rel3x3_ssm",
        "w_ssm": float(args.w_ssm),
        "diff_weight": float(args.diff_weight),
        "sel_warmup_steps": int(args.sel_warmup_steps),
        "sampling": "random",
        "seed": int(args.seed),
        "start_step": start_step,
        "stop_step": stop_step,
        "total_steps": total_steps,
        "stage1_end": int(STAGE1_END),
        "stage2_end": int(STAGE2_END),
        "batch_size_global": int(PRETRAIN_BATCH_SIZE),
        "encoder_params": int(enc_params_n),
        "reuse_module_params": int(reu_params_n),
        "total_trainable_params": int(tot_train_n),
        "anchor_e0_sha256": anchor_sha,
        "target_y_rms": round(float(raw_model.target_y_rms.item()), 6),
        "target_dino_rms": round(rd, 6),
        "target_ssm_rms": round(rs, 6),
        "anchor_calib_steps": [4250, 5000, 8500],
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "ema_decay": float(args.ema_decay),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[D9:{args.variant}/s{args.seed}] enc={enc_params_n/1e6:.2f}M reu={reu_params_n/1e6:.2f}M "
        f"tot={tot_train_n/1e6:.2f}M | selective={selective} | steps {start_step}->{stop_step}/{total_steps} | "
        f"E0={anchor_sha} | {config['device_name']}",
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

    # Anchor calibrated STRICTLY at {4250, 5000, 8500} (NO 12K recalib!)
    calib_steps = {4250, 5000, 8500}
    # Read-only gradient audit also logged at 12K and 16K without altering lambda_anchor
    grad_audit_only_steps = {12000, stop_step}

    acc_keys = (
        "tot", "lam", "reu", "self", "cross", "route", "null", "gain",
        "cov", "wsel", "rej", "st_w", "anc", "reg",
    )
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0
    t_start = time.monotonic()
    t_win = t_start

    try:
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
            # Gentle 500-step warmup of selective sharpness during early Predictor init (4001..4500),
            # strictly 1.0 for steps 4500..16000!
            if args.sel_warmup_steps > 0:
                beta_sel = min(1.0, max(0.0, float(step - STAGE1_END) / float(args.sel_warmup_steps)))
            else:
                beta_sel = 1.0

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

            if (step in calib_steps or step in grad_audit_only_steps) and sched.reuse_active:
                do_cal = step in calib_steps
                lam_new, ginfo = _audit_and_optionally_calibrate_grads(
                    raw_model, batch_gpu, sched, beta_sel=beta_sel, calibrate_anchor=do_cal
                )
                ginfo["step"] = step
                grad_history.append(ginfo)
                tag = "GradCalib" if do_cal else "GradAudit(NoRecalib)"
                print(
                    f"[D9:{args.variant}] {tag} @step={step}: reu={ginfo['grad_norm_reuse_total']:.4f} "
                    f"(self={ginfo['grad_norm_self']:.4f} cross={ginfo['grad_norm_cross']:.4f} "
                    f"route={ginfo['grad_norm_route']:.4f}) lam={ginfo['grad_norm_lam']:.4f} "
                    f"anc_raw={ginfo['grad_norm_anchor_raw']:.4f} -> lambda_anc={ginfo['lambda_anchor']:.4f}",
                    flush=True,
                )
                if do_cal and lam_new is not None:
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
                w_anchor=sched.w_anchor,
                w_reg=sched.w_reg,
                beta_sel=beta_sel,
                update_sigma=True,
            )
            loss = out["total_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            optimizer.step()
            lr_scheduler.step()
            ema.step(trainable_params)
            raw_model.update_internal_ema(decay=0.996)

            rs_d = out["reu_stats"]
            acc["tot"] += float(loss.detach().item())
            acc["lam"] += float(out["raw_lam"].detach().item())
            acc["reu"] += float(out["raw_reu"].detach().item())
            acc["self"] += float(rs_d["reuse_self"].item())
            acc["cross"] += float(rs_d["reuse_cross"].item())
            acc["route"] += float(rs_d["reuse_route"].item())
            acc["null"] += float(rs_d["reuse_null"].item())
            acc["gain"] += float(rs_d["reuse_gain_over_null"].item())
            acc["cov"] += float(rs_d["eff_coverage"].item())
            acc["wsel"] += float(rs_d.get("w_sel_fg_mean", out["raw_reu"].new_zeros(())).item())
            acc["rej"] += float(rs_d.get("reject_prob", out["raw_reu"].new_zeros(())).item())
            acc["st_w"] += float(rs_d["same_task_w_frac"].item())
            acc["anc"] += float(out["raw_anc"].detach().item())
            acc["reg"] += float(out["raw_reg"].detach().item())
            acc_n += 1

            if (step % args.log_every == 0) and (step not in eval_steps):
                dt = max(time.monotonic() - t_win, 1e-6)
                ips = acc_n / dt
                print(
                    f"[D9:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s) "
                    f"tot={acc['tot']/acc_n:.4f} lam={acc['lam']/acc_n:.4f} "
                    f"reu={acc['reu']/acc_n:.4f} (s={acc['self']/acc_n:.3f} c={acc['cross']/acc_n:.3f} "
                    f"rt={acc['route']/acc_n:.3f} g={acc['gain']/acc_n:+.4f}) "
                    f"cov={acc['cov']/acc_n:.3f} wsel={acc['wsel']/acc_n:.3f} rej={acc['rej']/acc_n:.3f} "
                    f"sT={acc['st_w']/acc_n:.3f} anc={acc['anc']/acc_n:.4f} "
                    f"lr={lr_scheduler.get_last_lr()[0]:.2e} ({time.monotonic()-t_start:.0f}s)",
                    flush=True,
                )

            if step in eval_steps:
                train_sec = time.monotonic() - t_win
                ips = acc_n / max(train_sec, 1e-6)
                backup = [p.detach().clone() for p in trainable_params]
                ema.copy_to(trainable_params)

                assert module_sha256(raw_model.anchor_encoder) == anchor_sha, "Anchor E0 SHA drifted!"
                val_m = evaluate_d9_validation(raw_model, pool.val_packs, device)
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
                    f"[D9 Val:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s) "
                    f"z_op(eRank={gop['erank_tok']}, std={gop['std_mean']}, aniso={gop['aniso']}) "
                    f"z_ctx(eRank={gctx['erank_tok']}) | "
                    f"R2(S/T1/N/Sh)={val_m['mean_self_r2']:.3f}/{val_m['mean_top1_r2']:.3f}/"
                    f"{val_m['mean_null_r2']:.3f}/{val_m['mean_shuf_r2']:.3f} "
                    f"(gain={val_m['mean_gain_vs_null']:+.4f}, shDrop={val_m['mean_shuf_drop_r2']:+.3f}) | "
                    f"cov={val_m['mean_eff_coverage']:.3f} wsel={val_m['mean_w_sel_fg']:.3f} "
                    f"rej={val_m['mean_reject_prob']:.3f} sig={val_m['sigma_ema']:.4f} VRAM={peak_gb:.1f}GiB",
                    flush=True,
                )

                if step == stop_step:
                    _save_d9_encoder_ema(raw_model, config, step, val_m, run_dir / "encoder_ema.pt")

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
                    latest_ckpt,
                )
                atomic_write_json(
                    {
                        "config": config,
                        "step": step,
                        "elapsed_sec": round(time.monotonic() - t_start, 1),
                        "peak_vram_gib": round(peak_gb, 2),
                        "grad_calibration": grad_history,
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

    # Release train GPU pool before exporting downstream chunk cache
    del pool, raw_model, ema, optimizer
    torch.cuda.empty_cache()

    # Export frozen 32x768 chunk cache via native `load_frozen_d3_encoder` (exact D3 parity!)
    export_info: Dict[str, Any] = {}
    if not args.skip_export and (run_dir / "encoder_ema.pt").is_file():
        enc_wrapper, _ = load_frozen_d3_encoder(run_dir / "encoder_ema.pt", device=device)
        export_info = export_frozen_chunk_cache(
            enc_wrapper,
            run_dir / "chunk_cache_32x768.pt",
            device=device,
            p4x4_cache_dir=args.p4x4_cache_dir,
            s4_cache_dir=args.s4_cache_dir,
        )
        del enc_wrapper
        torch.cuda.empty_cache()

        m_data = json.loads((run_dir / "metrics.json").read_text())
        m_data["export_info"] = export_info
        atomic_write_json(m_data, run_dir / "metrics.json")

    print(
        f"[D9 DONE:{args.variant}/s{args.seed}] total={time.monotonic()-t_start:.1f}s | export={export_info}",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="D9 Selective Cross-Demo Reuse Pretrainer")
    p.add_argument("--variant", type=str, required=True, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--stage1-ckpt", type=Path, default=D2_STAGE1_CKPT)
    p.add_argument("--p4x4-cache-dir", type=Path, default=DINOV2_P4X4_CACHE_DIR)
    p.add_argument("--s4-cache-dir", type=Path, default=DINOV2_S4_CACHE_DIR)
    p.add_argument("--total-steps", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--stop-step", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--lr", type=float, default=PRETRAIN_LR)
    p.add_argument("--weight-decay", type=float, default=PRETRAIN_WEIGHT_DECAY)
    p.add_argument("--ema-decay", type=float, default=PRETRAIN_EMA_DECAY)
    p.add_argument("--grad-clip", type=float, default=PRETRAIN_GRAD_CLIP)
    p.add_argument("--w-ssm", type=float, default=0.60)
    p.add_argument("--diff-weight", type=float, default=0.50)
    p.add_argument("--sel-warmup-steps", type=int, default=500)
    p.add_argument("--k-chunk", type=int, default=4)
    p.add_argument("--gpu-resident", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-export", action="store_true")
    args = p.parse_args()
    train_variant(args)


if __name__ == "__main__":
    main()
