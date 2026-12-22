#!/usr/bin/env python3
"""D10 Pretrainer: Arm A (`D10-Difference`) & Arm B (`D10-Relational`) on Locked D3-CellReuse.

Branches from the exact shared D2 Stage-1 4K Bootstrap (`stage1_4000.pt`, frozen Anchor E0
`sha=7da3f4dfc0de06bb`, `target_y_rms=0.725292`) and trains `4,000 -> 16,000` steps
(`B=256` = 176 Chain + 80 Combo, random sampling, `seed=42`):
  - Arm A (`d10_diff`)       : D3-CellReuse + B^2 multi-scale heteroscedastic linear difference
                               learning (`coarse`, `mid`, `fine`) on foreground-aggregated 384D `z_op`.
  - Arm B (`d10_relational`) : Arm A + cross-demo first-order relation transport
                               `F(c_i, z_j + (z_l - z_k)) -> Y_i` reusing D3's `forward_pred`.

Strict Phase 2 Protocol Invariants:
  - Frozen DINOv2 Reg-B/14 4x4 cache, 16f, W=0, 1.25Hz, 32x768 exported interface.
  - Anchor calibration strictly at `{4250, 5000, 8500}` (read-only grad audits at 12,000 & 16,000).
  - Pure visual self-supervision (zero external teachers, action/task/stage/object labels).
  - PyTorch 2.8 cuDNN FlashAttention (`SDPBackend.CUDNN_ATTENTION`).
  - Exports `encoder_ema.pt` (+0 extra inference params, natively compatible with `load_frozen_d3_encoder`)
    and `chunk_cache_32x768.pt`.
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

from exp_d.d10 import (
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
from exp_d.d10.model import D10BehaviorModel, SCALES
from exp_d.d10.multiscale_signals import extract_multiscale_visual_targets, pool_zop_views


def _save_d10_encoder_ema(
    raw_model: D10BehaviorModel,
    config: Dict[str, Any],
    step: int,
    val_metrics: Dict[str, Any],
    out_path: Path,
) -> None:
    """Export clean D3-compatible `encoder_ema.pt` (diff_head discarded -> +0 inference params!)."""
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
    raw_model: D10BehaviorModel,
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


def _load_d2_stage1_into_d10(
    raw_model: D10BehaviorModel,
    trainable_params: List[nn.Parameter],
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    stage1_ckpt: Path,
    device: torch.device,
) -> Tuple[int, float, str]:
    """Load exact shared D2 Stage-1 4K Bootstrap into D10BehaviorModel (continuous EMA & optimizer)."""
    assert stage1_ckpt.is_file(), f"Missing D2 Stage-1 ckpt: {stage1_ckpt}"
    pl = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    src_sd = pl["model"]

    # Exclude D2 chunk reuse_module.* (replaced by D3 active-cell reuse_module + D10 diff_head)
    filtered_sd = {k: v for k, v in src_sd.items() if not k.startswith("reuse_module.")}
    incomp = raw_model.load_state_dict(filtered_sd, strict=False)
    for k in incomp.missing_keys:
        assert k.startswith(("reuse_module.", "diff_head.")), f"Unexpected missing key loading Stage-1: {k}"
    assert not incomp.unexpected_keys, f"Unexpected keys loading Stage-1: {incomp.unexpected_keys}"

    for p in raw_model.anchor_encoder.parameters():
        p.requires_grad_(False)
    raw_model.anchor_encoder.eval()
    assert bool(raw_model.anchor_frozen_ready.item()), "Stage-1 ckpt missing frozen Anchor E0!"
    anchor_sha = module_sha256(raw_model.anchor_encoder)

    # Restore EMA shadow & AdamW optimizer state for shared encoder/LAM/anchor_proj params (exact D3 parity!)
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

    shared_set = {
        n for n, p in raw_model.named_parameters()
        if p.requires_grad and not n.startswith(("reuse_module.", "diff_head."))
    }
    d10_names = [n for n, p in raw_model.named_parameters() if p.requires_grad]
    assert len(d10_names) == len(trainable_params)
    for idx, (name, p) in enumerate(zip(d10_names, trainable_params)):
        if name in shared_set and name in d2_ema_by_name:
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


@torch.inference_mode()
def evaluate_d10_validation(
    raw_model: D10BehaviorModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate zero-order Reuse R^2, multi-scale diff R^2/beta/weights, 1st-order relation gain & geometry."""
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

        # 1. Standard D3 Zero-Order Reuse Val Metrics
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

        W, _, _, _, top1_idx = rm.compute_relation_weights(zr, zr, cell_id, cell_id, ep_c, ep_c)
        z_soft = W @ zr
        z_t1 = zr[top1_idx]

        gen = torch.Generator(device=device)
        gen.manual_seed(10007)
        shuf_idx = torch.randperm(zr.shape[0], generator=gen, device=device)
        same_ep_m = ep_c[shuf_idx] == ep_c
        if same_ep_m.any():
            shuf_idx[same_ep_m] = (shuf_idx[same_ep_m] + K_act) % zr.shape[0]
        z_shuf = zr[shuf_idx]

        pred_soft = rm.forward_pred(ctx_c, z_soft, cell_id, None)
        pred_t1 = rm.forward_pred(ctx_c, z_t1, cell_id, None)
        pred_null = rm.forward_pred(ctx_c, torch.zeros_like(zr), cell_id, None)
        pred_self = rm.forward_pred(ctx_c, zr, cell_id, None)
        pred_shuf = rm.forward_pred(ctx_c, z_shuf, cell_id, None)

        var_t = (tgt_c - tgt_c.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item()
        soft_r2 = float(1.0 - (pred_soft - tgt_c).square().mean().item() / var_t)
        t1_r2 = float(1.0 - (pred_t1 - tgt_c).square().mean().item() / var_t)
        null_r2 = float(1.0 - (pred_null - tgt_c).square().mean().item() / var_t)
        self_r2 = float(1.0 - (pred_self - tgt_c).square().mean().item() / var_t)
        shuf_r2 = float(1.0 - (pred_shuf - tgt_c).square().mean().item() / var_t)
        l_soft = float(rm.per_cell_pred_loss(pred_soft, tgt_c).mean().item())
        l_null = float(rm.per_cell_pred_loss(pred_null, tgt_c).mean().item())

        st_mat = (tid_c[:, None] == tid_c[None, :]).float()
        same_task_w = float((W * st_mat).sum(dim=-1).mean().item())
        cross_pos_t1 = float(((cell_id % 16) != (cell_id[top1_idx] % 16)).float().mean().item())

        # 2. Multi-Scale Difference Val Metrics (on 256-sample chunk matching train batch size)
        n_ev = min(256, N)
        ms_ev = extract_multiscale_visual_targets(cc[:n_ev], cf[:n_ev])
        views_ev = pool_zop_views(
            Z_op[:n_ev], cc[:n_ev],
            w_all=ms_ev["w_all"], w_cam0=ms_ev["w_cam0"], w_cam1=ms_ev["w_cam1"],
        )
        diff_val: Dict[str, Any] = {}
        if raw_model.diff_head is not None:
            _, dst = raw_model.diff_head(views_ev["fg_pool"], ms_ev, ep[:n_ev], update_ema=False)
            for s in SCALES:
                diff_val[s] = {
                    "r2": round(float(dst[f"diff_{s}_r2"].item()), 4),
                    "r2_q1": round(float(dst[f"diff_{s}_r2_q1"].item()), 4),
                    "r2_q4": round(float(dst[f"diff_{s}_r2_q4"].item()), 4),
                    "cos": round(float(dst[f"diff_{s}_cos"].item()), 4),
                    "sigma0_sq": round(float(dst[f"diff_{s}_sigma0_sq"].item()), 4),
                    "beta": round(float(dst[f"diff_{s}_beta"].item()), 4),
                    "w_ratio_q1_q4": round(float(dst[f"diff_{s}_w_ratio_q1_q4"].item()), 4),
                }

        # 3. First-Order Relation Transport Val Audit (run for BOTH Arm A & Arm B on n_ev=256!)
        ctx_ev = CTX[:n_ev].gather(1, top_idx[:n_ev, ..., None].expand(n_ev, K_act, OP_DIM)).reshape(n_ev * K_act, OP_DIM)
        tgt_ev = TGT[:n_ev].gather(1, top_idx[:n_ev, ..., None].expand(n_ev, K_act, OP_DIM)).reshape(n_ev * K_act, OP_DIM)
        cid_ev = top_idx[:n_ev].reshape(n_ev * K_act)
        _, rst = raw_model.compute_first_order_relation_loss(
            clip_curr=cc[:n_ev],
            z_fg=views_ev["fg_pool"],
            z_c0=views_ev["cam0"],
            z_c1=views_ev["cam1"],
            ep_local=ep[:n_ev],
            ctx_cells=ctx_ev,
            tgt_cells=tgt_ev,
            cell_local=cid_ev,
            gate_e0=gate[:n_ev],
            top_idx=top_idx[:n_ev],
            compute_controls=True,
        )
        rel_val = {
            "eff_1st_rate": round(float(rst["rel_eff_1st_rate"].item()), 4),
            "zero_rate": round(float(rst["rel_zero_rate"].item()), 4),
            "cancel_l_lt_j_before": round(float(rst["rel_cancel_l_lt_j_before"].item()), 4),
            "cancel_l_lt_j_after": round(float(rst["rel_cancel_l_lt_j_after"].item()), 4),
            "cancel_k_approx_j": round(float(rst["rel_cancel_k_approx_j"].item()), 4),
            "cancel_l_approx_i": round(float(rst["rel_cancel_l_approx_i"].item()), 4),
            "r2_rel_act": round(float(rst["rel_r2_act"].item()), 4),
            "r2_j_act": round(float(rst["rel_j_r2_act"].item()), 4),
            "r2_l_all": round(float(rst["rel_l_r2_all"].item()), 4),
            "r2_rand_act": round(float(rst["rel_rand_r2_act"].item()), 4),
            "r2_rev_act": round(float(rst["rel_rev_r2_act"].item()), 4),
            "gain_vs_j_act": round(float(rst["rel_gain_vs_j_act"].item()), 5),
            "gain_vs_rand_act": round(float(rst["rel_gain_vs_rand_act"].item()), 5),
            "gain_vs_rev_act": round(float(rst["rel_gain_vs_rev_act"].item()), 5),
        }

        per_bm[bm] = {
            "z_op": _compute_token_geom(Z_op),
            "z_ctx": _compute_token_geom(Z_ctx),
            "reuse_self_r2": round(self_r2, 4),
            "reuse_soft_r2": round(soft_r2, 4),
            "reuse_top1_r2": round(t1_r2, 4),
            "reuse_null_r2": round(null_r2, 4),
            "reuse_shuf_r2": round(shuf_r2, 4),
            "reuse_gain_over_null": round(l_null - l_soft, 5),
            "val_same_task_w_frac": round(same_task_w, 4),
            "cross_pos_top1_frac": round(cross_pos_t1, 4),
            "diff_val": diff_val,
            "rel_val": rel_val,
        }
        all_zop.append(Z_op)
        all_zctx.append(Z_ctx)

    bms = list(val_packs.keys())
    return {
        "per_benchmark": per_bm,
        "pooled_z_op": _compute_token_geom(torch.cat(all_zop, dim=0)),
        "pooled_z_ctx": _compute_token_geom(torch.cat(all_zctx, dim=0)),
        "mean_reuse_self_r2": round(float(np.mean([per_bm[b]["reuse_self_r2"] for b in bms])), 4),
        "mean_reuse_soft_r2": round(float(np.mean([per_bm[b]["reuse_soft_r2"] for b in bms])), 4),
        "mean_reuse_top1_r2": round(float(np.mean([per_bm[b]["reuse_top1_r2"] for b in bms])), 4),
        "mean_reuse_null_r2": round(float(np.mean([per_bm[b]["reuse_null_r2"] for b in bms])), 4),
        "mean_reuse_shuf_r2": round(float(np.mean([per_bm[b]["reuse_shuf_r2"] for b in bms])), 4),
        "mean_reuse_gain_over_null": round(float(np.mean([per_bm[b]["reuse_gain_over_null"] for b in bms])), 5),
        "mean_rel_eff_1st_rate": round(float(np.mean([per_bm[b]["rel_val"]["eff_1st_rate"] for b in bms])), 4),
        "mean_rel_gain_vs_j_act": round(float(np.mean([per_bm[b]["rel_val"]["gain_vs_j_act"] for b in bms])), 5),
        "mean_rel_gain_vs_rand_act": round(float(np.mean([per_bm[b]["rel_val"]["gain_vs_rand_act"] for b in bms])), 5),
        "mean_rel_gain_vs_rev_act": round(float(np.mean([per_bm[b]["rel_val"]["gain_vs_rev_act"] for b in bms])), 5),
    }


def _audit_and_optionally_calibrate_grads(
    raw_model: D10BehaviorModel,
    batch_gpu: Dict[str, torch.Tensor],
    sched: Any,
    *,
    w_diff: float,
    w_rel: float,
    calibrate_anchor: bool,
    target_ratio: float = ANCHOR_GRAD_RATIO_TARGET,
    min_lambda: float = 0.05,
    max_lambda: float = 4.0,
) -> Tuple[Optional[float], Dict[str, Any]]:
    """Audit exact per-loss, per-scale & per-distance-bucket Encoder gradient norms + calibrate Anchor."""
    raw_model.train()
    raw_model.state_encoder_ema.eval()
    raw_model.local_encoder_ema.eval()
    raw_model.anchor_encoder.eval()

    enc_params = [p for p in raw_model.local_encoder.parameters() if p.requires_grad]
    rm_router_names = {"q_proj", "k_proj", "cam_emb", "log_temp"}
    router_params = [
        p for n, p in raw_model.reuse_module.named_parameters() if n.split(".")[0] in rm_router_names
    ]

    out = raw_model(
        clip_curr=batch_gpu["clip_curr"],
        pad_curr=None,
        clip_fut=batch_gpu["clip_fut"],
        pad_fut=None,
        clip_neg=batch_gpu["clip_neg"],
        pad_neg=None,
        ep_local=batch_gpu["ep_ids"],
        task_local_diag=batch_gpu["task_ids_diag"],
        w_lam=max(float(sched.w_lam), 1e-6),
        w_reuse=float(sched.w_reuse),
        reuse_active=True,
        reuse_self_weight=float(sched.reuse_self_weight),
        w_anchor=1.0,
        w_reg=max(float(sched.w_reg), 1e-6),
        w_diff=w_diff,
        w_rel=w_rel,
        update_diff_ema=False,
        return_diff_buckets=True,
        compute_rel_controls=True,
    )

    def _gnorm(loss_t: torch.Tensor, params: List[nn.Parameter], retain: bool = True) -> float:
        if (not torch.is_tensor(loss_t)) or (not loss_t.requires_grad):
            return 0.0
        gs = torch.autograd.grad(loss_t, params, retain_graph=retain, allow_unused=True)
        return math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in gs if g is not None))

    n_reu_enc = _gnorm(out["weighted_reu"], enc_params)
    n_reu_router = _gnorm(out["weighted_reu"], router_params)
    n_lam_enc = _gnorm(out["weighted_lam"], enc_params)
    n_reg_enc = _gnorm(out["weighted_reg"], enc_params)
    n_diff_enc = _gnorm(out["weighted_diff"], enc_params) if w_diff > 0.0 else 0.0
    n_rel_enc = _gnorm(out["weighted_rel"], enc_params) if (raw_model.enable_relational and w_rel > 0.0) else 0.0

    diff_bucket_gn: Dict[str, float] = {}
    diff_scale_gn: Dict[str, float] = {}
    if w_diff > 0.0 and "_bucket_losses" in out["diff_stats"]:
        for qk, ql in out["diff_stats"]["_bucket_losses"].items():
            diff_bucket_gn[qk] = round(_gnorm(float(w_diff) * ql, enc_params), 5)
        sw = raw_model.diff_head.scale_weights
        sw_sum = raw_model.diff_head._scale_weight_sum
        for sk, sl in out["diff_stats"]["_scale_losses"].items():
            diff_scale_gn[sk] = round(_gnorm(float(w_diff) * (sw[sk] / sw_sum) * sl, enc_params), 5)

    n_anc_raw = _gnorm(out["raw_anc"], enc_params, retain=False)
    raw_model.zero_grad(set_to_none=True)

    # Calibrate Anchor strictly to D3's Reuse gradient (exact D3 protocol, NEVER distorted by aux losses!)
    lam_new: Optional[float] = None
    if calibrate_anchor:
        if n_anc_raw > 1e-8 and n_reu_enc > 1e-8:
            lam_new = float(np.clip(target_ratio * n_reu_enc / n_anc_raw, min_lambda, max_lambda))
        else:
            lam_new = LAMBDA_ANCHOR_INIT

    lam_eff = lam_new if lam_new is not None else float(sched.w_anchor)
    info: Dict[str, Any] = {
        "calibrated": bool(calibrate_anchor),
        "grad_norm_reuse_enc": round(n_reu_enc, 5),
        "grad_norm_reuse_router": round(n_reu_router, 5),
        "grad_norm_lam_enc": round(n_lam_enc, 5),
        "grad_norm_reg_enc": round(n_reg_enc, 5),
        "grad_norm_diff_enc": round(n_diff_enc, 5),
        "grad_norm_rel_enc": round(n_rel_enc, 5),
        "grad_ratio_diff_to_reuse": round(n_diff_enc / max(n_reu_enc, 1e-8), 4),
        "grad_ratio_rel_to_reuse": round(n_rel_enc / max(n_reu_enc, 1e-8), 4),
        "diff_bucket_grad_norm": diff_bucket_gn,
        "diff_scale_grad_norm": diff_scale_gn,
        "grad_norm_anchor_raw": round(n_anc_raw, 5),
        "grad_norm_anchor_weighted": round(lam_eff * n_anc_raw, 5),
        "lambda_anchor": round(lam_eff, 5),
    }
    if out["diff_stats"]:
        ds = out["diff_stats"]
        info["diff_params"] = {
            s: {
                "sigma0_sq": round(float(ds[f"diff_{s}_sigma0_sq"].item()), 4),
                "beta": round(float(ds[f"diff_{s}_beta"].item()), 4),
                "w_ratio_q1_q4": round(float(ds[f"diff_{s}_w_ratio_q1_q4"].item()), 4),
            }
            for s in SCALES
        }
    if out["rel_stats"]:
        rs = out["rel_stats"]
        info["rel_audit"] = {
            "eff_1st_rate": round(float(rs["rel_eff_1st_rate"].item()), 4),
            "zero_rate": round(float(rs["rel_zero_rate"].item()), 4),
            "cancel_l_lt_j_after": round(float(rs["rel_cancel_l_lt_j_after"].item()), 4),
            "cancel_k_approx_j": round(float(rs["rel_cancel_k_approx_j"].item()), 4),
        }
    return lam_new, info


def train_variant(args: argparse.Namespace) -> None:
    ensure_dirs()
    spec = VARIANT_SPECS[args.variant]
    enable_diff = bool(spec["enable_diff"])
    enable_relational = bool(spec["enable_relational"])
    w_diff_target = float(args.w_diff) if enable_diff else 0.0
    w_rel_target = float(args.w_rel) if enable_relational else 0.0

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

    raw_model = D10BehaviorModel(
        enable_diff=enable_diff,
        enable_relational=enable_relational,
        diff_lambda_dir=float(args.diff_lambda_dir),
        diff_sigma0_min=float(args.diff_sigma0_min),
        diff_sigma0_init=float(args.diff_sigma0_init),
        diff_beta_init=float(args.diff_beta_init),
        rel_n_ctx_nbrs=int(args.rel_n_ctx_nbrs),
        rel_n_beh_nbrs=int(args.rel_n_beh_nbrs),
        rel_min_dist_frac=float(args.rel_min_dist_frac),
        top_k_active_cells=TOP_K_ACTIVE_CELLS,
        init_seed=args.seed,
        num_st_layers=ENC_NUM_ST_LAYERS,
        state_dim=STATE_DIM,
        top_k_donors=CELL_TOP_K_DONORS,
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
        if (run_dir / "metrics.json").is_file():
            old_m = json.loads((run_dir / "metrics.json").read_text())
            history = old_m.get("history", [])
            grad_history = old_m.get("grad_calibration", [])
        print(f"[D10:{args.variant}] Resumed from step={start_step} (lambda_anc={lambda_anchor_calib:.4f})", flush=True)
    else:
        start_step, lambda_anchor_calib, anchor_sha = _load_d2_stage1_into_d10(
            raw_model, trainable_params, ema, optimizer, lr_scheduler, Path(args.stage1_ckpt), device
        )

    stop_step = min(int(args.stop_step), total_steps)
    seed_everything(args.seed + 2000 + start_step)
    data_rng = np.random.default_rng(args.seed + 20000 + start_step)

    enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
    reu_params_n = sum(p.numel() for p in raw_model.reuse_module.parameters())
    diff_params_n = sum(p.numel() for p in raw_model.diff_head.parameters()) if raw_model.diff_head is not None else 0
    tot_train_n = sum(p.numel() for p in trainable_params)

    config: Dict[str, Any] = {
        "experiment": "d10_multiscale_relational_reuse",
        "variant": str(args.variant),
        "label": spec["label"],
        "arm": spec["arm"],
        "enable_diff": enable_diff,
        "enable_relational": enable_relational,
        "w_diff": w_diff_target,
        "w_rel": w_rel_target,
        "d10_warmup_steps": int(args.d10_warmup_steps),
        "diff_lambda_dir": float(args.diff_lambda_dir),
        "diff_sigma0_min": float(args.diff_sigma0_min),
        "diff_sigma0_init": float(args.diff_sigma0_init),
        "diff_beta_init": float(args.diff_beta_init),
        "rel_n_ctx_nbrs": int(args.rel_n_ctx_nbrs),
        "rel_n_beh_nbrs": int(args.rel_n_beh_nbrs),
        "rel_min_dist_frac": float(args.rel_min_dist_frac),
        "active_cell_reuse": True,
        "struct_code": False,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
        "top_k_donors": CELL_TOP_K_DONORS,
        "bg_floor": BG_SALIENCY_FLOOR,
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
        "diff_head_params_train_only": int(diff_params_n),
        "total_trainable_params": int(tot_train_n),
        "anchor_e0_sha256": anchor_sha,
        "target_y_rms": round(float(raw_model.target_y_rms.item()), 6),
        "anchor_calib_steps": [4250, 5000, 8500],
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "ema_decay": float(args.ema_decay),
        "storage_device": str(storage_dev),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[D10:{args.variant}/s{args.seed}] enc={enc_params_n/1e6:.2f}M reu={reu_params_n/1e6:.2f}M "
        f"diff_train_only={diff_params_n/1e6:.3f}M | w_diff={w_diff_target} w_rel={w_rel_target} "
        f"warmup={args.d10_warmup_steps} | steps {start_step}->{stop_step}/{total_steps} | "
        f"pool={storage_dev} | E0={anchor_sha} | {config['device_name']}",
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

    # Anchor calibrated STRICTLY at {4250, 5000, 8500}; read-only grad audits at 12,000 & 16,000
    calib_steps = {4250, 5000, 8500}
    grad_audit_only_steps = {12000, stop_step}

    acc_keys = (
        "tot", "lam", "reu", "gain", "r2", "st_w", "anc", "reg",
        "diff", "diff_c_r2", "diff_m_r2", "diff_f_r2",
        "beta_c", "beta_m", "beta_f", "wr_f",
        "rel", "rel_eff", "rel_zero", "rel_gj", "rel_grnd", "rel_grev", "rel_canc",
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
            ramp = (
                min(1.0, max(0.0, float(step - STAGE1_END) / float(args.d10_warmup_steps)))
                if args.d10_warmup_steps > 0
                else 1.0
            )
            w_diff_step = w_diff_target * ramp
            w_rel_step = w_rel_target * ramp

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
                    raw_model, batch_gpu, sched,
                    w_diff=w_diff_step, w_rel=w_rel_step, calibrate_anchor=do_cal,
                )
                ginfo["step"] = step
                grad_history.append(ginfo)
                tag = "GradCalib" if do_cal else "GradAudit(NoRecalib)"
                bq_str = "/".join(f"{ginfo['diff_bucket_grad_norm'].get(f'Q{i}',0):.3f}" for i in range(1, 5))
                bs_str = "/".join(f"{ginfo['diff_scale_grad_norm'].get(s,0):.3f}" for s in SCALES)
                print(
                    f"[D10:{args.variant}] {tag} @step={step}: reu_enc={ginfo['grad_norm_reuse_enc']:.4f} "
                    f"rt={ginfo['grad_norm_reuse_router']:.4f} lam={ginfo['grad_norm_lam_enc']:.4f} "
                    f"diff={ginfo['grad_norm_diff_enc']:.4f}({ginfo['grad_ratio_diff_to_reuse']:.2f}x, Q={bq_str}, cmf={bs_str}) "
                    f"rel={ginfo['grad_norm_rel_enc']:.4f}({ginfo['grad_ratio_rel_to_reuse']:.2f}x) "
                    f"anc_raw={ginfo['grad_norm_anchor_raw']:.4f} -> lam_anc={ginfo['lambda_anchor']:.4f}",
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

            # Compute Arm B control metrics every 20 steps to avoid redundant no-grad forward_pred overhead
            do_rel_ctrl = enable_relational and ((step % 20 == 0) or (step % args.log_every == 0) or (step in eval_steps))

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
                w_diff=w_diff_step,
                w_rel=w_rel_step,
                update_diff_ema=True,
                return_diff_buckets=False,
                compute_rel_controls=do_rel_ctrl,
            )
            loss = out["total_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            optimizer.step()
            lr_scheduler.step()
            ema.step(trainable_params)
            raw_model.update_internal_ema(decay=0.996)

            rs_d = out["reu_stats"]
            ds_d = out["diff_stats"]
            rel_d = out["rel_stats"]

            acc["tot"] += float(loss.detach().item())
            acc["lam"] += float(out["raw_lam"].detach().item())
            acc["reu"] += float(out["raw_reu"].detach().item())
            acc["gain"] += float(rs_d["reuse_gain_over_null"].item())
            acc["r2"] += float(rs_d["reuse_soft_r2"].item())
            acc["st_w"] += float(rs_d["same_task_w_frac"].item())
            acc["anc"] += float(out["raw_anc"].detach().item())
            acc["reg"] += float(out["raw_reg"].detach().item())
            acc["diff"] += float(out["raw_diff"].detach().item())
            if ds_d:
                acc["diff_c_r2"] += float(ds_d["diff_coarse_r2"].item())
                acc["diff_m_r2"] += float(ds_d["diff_mid_r2"].item())
                acc["diff_f_r2"] += float(ds_d["diff_fine_r2"].item())
                acc["beta_c"] += float(ds_d["diff_coarse_beta"].item())
                acc["beta_m"] += float(ds_d["diff_mid_beta"].item())
                acc["beta_f"] += float(ds_d["diff_fine_beta"].item())
                acc["wr_f"] += float(ds_d["diff_fine_w_ratio_q1_q4"].item())
            acc["rel"] += float(out["raw_rel"].detach().item())
            if rel_d:
                acc["rel_eff"] += float(rel_d["rel_eff_1st_rate"].item())
                acc["rel_zero"] += float(rel_d["rel_zero_rate"].item())
                acc["rel_canc"] += float(rel_d["rel_cancel_l_lt_j_after"].item())
                if "rel_gain_vs_j_act" in rel_d:
                    acc["rel_gj"] += float(rel_d["rel_gain_vs_j_act"].item())
                    acc["rel_grnd"] += float(rel_d["rel_gain_vs_rand_act"].item())
                    acc["rel_grev"] += float(rel_d["rel_gain_vs_rev_act"].item())
            acc_n += 1

            if (step % args.log_every == 0) and (step not in eval_steps):
                dt = max(time.monotonic() - t_win, 1e-6)
                ips = acc_n / dt
                rel_part = (
                    f" rel={acc['rel']/acc_n:.4f}(eff={acc['rel_eff']/acc_n:.2f},canc={acc['rel_canc']/acc_n:.3f})"
                    if enable_relational else ""
                )
                print(
                    f"[D10:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s) "
                    f"tot={acc['tot']/acc_n:.4f} reu={acc['reu']/acc_n:.4f}(r2={acc['r2']/acc_n:.3f},g={acc['gain']/acc_n:+.3f}) "
                    f"diff={acc['diff']/acc_n:.4f}(r2={acc['diff_c_r2']/acc_n:.2f}/{acc['diff_m_r2']/acc_n:.2f}/{acc['diff_f_r2']/acc_n:.2f} "
                    f"b={acc['beta_c']/acc_n:.2f}/{acc['beta_m']/acc_n:.2f}/{acc['beta_f']/acc_n:.2f} wrF={acc['wr_f']/acc_n:.2f})"
                    f"{rel_part} anc={acc['anc']/acc_n:.4f} lr={lr_scheduler.get_last_lr()[0]:.2e} "
                    f"({time.monotonic()-t_start:.0f}s)",
                    flush=True,
                )

            if step in eval_steps:
                train_sec = time.monotonic() - t_win
                ips = acc_n / max(train_sec, 1e-6)
                backup = [p.detach().clone() for p in trainable_params]
                ema.copy_to(trainable_params)

                assert module_sha256(raw_model.anchor_encoder) == anchor_sha, "Anchor E0 SHA drifted!"
                val_m = evaluate_d10_validation(raw_model, pool.val_packs, device)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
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
                co_d = val_m["per_benchmark"]["combination"]["diff_val"]
                co_r = val_m["per_benchmark"]["combination"]["rel_val"]
                d_str = (
                    f"DiffR2(c/m/f)={co_d['coarse']['r2']:.2f}/{co_d['mid']['r2']:.2f}/{co_d['fine']['r2']:.2f} "
                    f"beta={co_d['coarse']['beta']:.2f}/{co_d['mid']['beta']:.2f}/{co_d['fine']['beta']:.2f}"
                    if co_d else ""
                )
                print(
                    f"[D10 Val:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s) "
                    f"z_op(eRank={gop['erank_tok']}, std={gop['std_mean']}, aniso={gop['aniso']}) "
                    f"z_ctx(eRank={gctx['erank_tok']}) | "
                    f"R2(S/Soft/T1/N/Sh)={val_m['mean_reuse_self_r2']:.3f}/{val_m['mean_reuse_soft_r2']:.3f}/"
                    f"{val_m['mean_reuse_top1_r2']:.3f}/{val_m['mean_reuse_null_r2']:.3f}/{val_m['mean_reuse_shuf_r2']:.3f} | "
                    f"{d_str} | Rel(eff={co_r['eff_1st_rate']:.2f}, R2 rel/j/rnd/rev={co_r['r2_rel_act']:.3f}/{co_r['r2_j_act']:.3f}/{co_r['r2_rand_act']:.3f}/{co_r['r2_rev_act']:.3f}) "
                    f"VRAM={peak_gb:.1f}GiB",
                    flush=True,
                )

                if step == stop_step:
                    _save_d10_encoder_ema(raw_model, config, step, val_m, run_dir / "encoder_ema.pt")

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
                        "history": history,
                        "grad_calibration": grad_history,
                        "elapsed_sec": round(time.monotonic() - t_start, 1),
                        "peak_vram_gib": round(peak_gb, 2),
                    },
                    run_dir / "metrics.json",
                )
                acc = {k: 0.0 for k in acc_keys}
                acc_n = 0
                t_win = time.monotonic()
    finally:
        if prefetch_ex is not None:
            prefetch_ex.shutdown(wait=False)

    # Export frozen chunk cache (32x768 FP16) for downstream 5% S5 policy & closed-loop eval
    if not args.skip_export and (run_dir / "encoder_ema.pt").is_file():
        del pool, raw_model, optimizer, ema
        torch.cuda.empty_cache()
        enc, _ = load_frozen_d3_encoder(run_dir / "encoder_ema.pt", device=device)
        exp_info = export_frozen_chunk_cache(
            enc,
            run_dir / "chunk_cache_32x768.pt",
            device=device,
            p4x4_cache_dir=args.p4x4_cache_dir,
            s4_cache_dir=args.s4_cache_dir,
        )
        m_path = run_dir / "metrics.json"
        if m_path.is_file():
            m = json.loads(m_path.read_text())
            m["export_info"] = exp_info
            atomic_write_json(m, m_path)
    print(f"[D10:{args.variant}] Pretrain + Export COMPLETE ({time.monotonic()-t_start:.1f}s)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="D10 Multi-Scale Relational Reuse Pretrainer")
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
    p.add_argument("--w-diff", type=float, default=0.45)
    p.add_argument("--w-rel", type=float, default=0.15)
    p.add_argument("--d10-warmup-steps", type=int, default=500)
    p.add_argument("--diff-lambda-dir", type=float, default=0.25)
    p.add_argument("--diff-sigma0-min", type=float, default=0.10)
    p.add_argument("--diff-sigma0-init", type=float, default=0.50)
    p.add_argument("--diff-beta-init", type=float, default=0.25)
    p.add_argument("--rel-n-ctx-nbrs", type=int, default=2)
    p.add_argument("--rel-n-beh-nbrs", type=int, default=2)
    p.add_argument("--rel-min-dist-frac", type=float, default=0.15)
    p.add_argument("--gpu-resident", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-export", action="store_true")
    args = p.parse_args()
    train_variant(args)


if __name__ == "__main__":
    main()
