#!/usr/bin/env python3
"""D9.1 Pretrainer: Selective Cell Reuse vs Equal-Strength Shuffled Control on Locked D3-CellReuse.

Branches from the exact shared D2 Stage-1 4K Bootstrap (`stage1_4000.pt`, frozen Anchor E0
`sha=7da3f4dfc0de06bb`, `target_y_rms=0.725292`) and trains `4,000 -> 16,000` steps
(`B=256` = 176 Chain + 80 Combo, random sampling, `seed=42`):
  - Arm A (`d91_shuffled`)  : Computes true per-donor, per-active-cell selective weights, then
                              shuffles weights across donors & spatial positions within matched
                              camera view & active cells (equal-strength random control).
  - Arm B (`d91_selective`) : Uses true per-donor, per-active-cell selective weights
                              `w_ij(s) = sg[exp(-beta_sel * relu(Delta_ij(s)) / sigma_ema)]`.

Strict D3 Protocol Invariants:
  - Post-block future dynamic target `E_0(V_{t+16})`, Global Router MLP, Per-Cell FiLM `forward_pred`.
  - +0 trainable parameters (`53,933,377` total, `42,573,312` encoder).
  - LAM, Fixed Anchor E0, Active Cell Top-8, Router K=16, bg_floor=0.05, 16f, W=0, DINO 4x4, 32x768.
  - Anchor calibration strictly at `{4250, 5000, 8500}` (last calibration at 8,500; read-only grad
    audits also logged at 12,000 and 16,000).
  - PyTorch 2.8 cuDNN FlashAttention (`SDPBackend.CUDNN_ATTENTION`) + `--gpu-resident`.
  - Exports `encoder_ema.pt` natively compatible with `load_frozen_d3_encoder` + `chunk_cache_32x768.pt`.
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

from exp_d.d9_1 import (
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
    NUM_PATCHES_4X4,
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
from exp_d.d9_1.model import D91BehaviorModel


def _save_d91_encoder_ema(
    raw_model: D91BehaviorModel,
    config: Dict[str, Any],
    step: int,
    val_metrics: Dict[str, Any],
    out_path: Path,
) -> None:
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
    raw_model: D91BehaviorModel,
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


def _load_d2_stage1_into_d91(
    raw_model: D91BehaviorModel,
    trainable_params: List[nn.Parameter],
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    stage1_ckpt: Path,
    device: torch.device,
) -> Tuple[int, float, str]:
    """Load exact shared D2 Stage-1 4K Bootstrap into D91BehaviorModel (continuous EMA & optimizer)."""
    assert stage1_ckpt.is_file(), f"Missing D2 Stage-1 ckpt: {stage1_ckpt}"
    pl = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    src_sd = pl["model"]

    # Exclude D2 chunk reuse_module.* (replaced by D3/D9.1 cell reuse_module)
    filtered_sd = {k: v for k, v in src_sd.items() if not k.startswith("reuse_module.")}
    incomp = raw_model.load_state_dict(filtered_sd, strict=False)
    for k in incomp.missing_keys:
        assert k.startswith("reuse_module."), f"Unexpected missing key loading Stage-1: {k}"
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
        n for n, p in raw_model.named_parameters() if p.requires_grad and not n.startswith("reuse_module.")
    }
    d91_names = [n for n, p in raw_model.named_parameters() if p.requires_grad]
    assert len(d91_names) == len(trainable_params)
    for idx, (name, p) in enumerate(zip(d91_names, trainable_params)):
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
def evaluate_d91_validation(
    raw_model: D91BehaviorModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate Self/Cross_Soft/Cross_Top1/Null/Shuffle R^2, selective weights, coverage & geometry."""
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

        W, _, _, _, top1_idx, topk_idx, p_topk = rm.compute_relation_weights_with_topk(
            zr, zr, cell_id, cell_id, ep_c, ep_c
        )
        l_self_c, l_cross_qk, delta_qk = rm.compute_substitution_costs(
            zr, zr, ctx_c, tgt_c, cell_id, topk_idx
        )
        pos_d = F.relu(delta_qk)
        sigma = float(rm.sigma_ema.clamp_min(rm.sigma_min).item())
        w_sel = torch.exp(-pos_d / sigma)

        # Standard D3 soft mixture + Top-1 + Null + Self + Shuffled donor (camera-matched, diff episode)
        z_soft = W @ zr
        z_t1 = zr[top1_idx]
        # Selective-reweighted mixture (diagnostic)
        pw = p_topk * w_sel
        p_sel = pw / pw.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        z_soft_sel = (p_sel.unsqueeze(-1) * zr[topk_idx]).sum(dim=1)

        gen = torch.Generator(device=device)
        gen.manual_seed(91007)
        shuf_idx = torch.randperm(zr.shape[0], generator=gen, device=device)
        same_ep_m = ep_c[shuf_idx] == ep_c
        if same_ep_m.any():
            shuf_idx[same_ep_m] = (shuf_idx[same_ep_m] + K_act) % zr.shape[0]
        z_shuf = zr[shuf_idx]

        pred_soft = rm.forward_pred(ctx_c, z_soft, cell_id, None)
        pred_soft_sel = rm.forward_pred(ctx_c, z_soft_sel, cell_id, None)
        pred_t1 = rm.forward_pred(ctx_c, z_t1, cell_id, None)
        pred_null = rm.forward_pred(ctx_c, torch.zeros_like(zr), cell_id, None)
        pred_self = rm.forward_pred(ctx_c, zr, cell_id, None)
        pred_shuf = rm.forward_pred(ctx_c, z_shuf, cell_id, None)

        var_t = (tgt_c - tgt_c.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item()
        soft_r2 = float(1.0 - (pred_soft - tgt_c).square().mean().item() / var_t)
        soft_sel_r2 = float(1.0 - (pred_soft_sel - tgt_c).square().mean().item() / var_t)
        t1_r2 = float(1.0 - (pred_t1 - tgt_c).square().mean().item() / var_t)
        null_r2 = float(1.0 - (pred_null - tgt_c).square().mean().item() / var_t)
        self_r2 = float(1.0 - (pred_self - tgt_c).square().mean().item() / var_t)
        shuf_r2 = float(1.0 - (pred_shuf - tgt_c).square().mean().item() / var_t)

        l_soft = float(rm.per_cell_pred_loss(pred_soft, tgt_c).mean().item())
        l_t1 = float(rm.per_cell_pred_loss(pred_t1, tgt_c).mean().item())
        l_null = float(rm.per_cell_pred_loss(pred_null, tgt_c).mean().item())
        l_shuf = float(rm.per_cell_pred_loss(pred_shuf, tgt_c).mean().item())

        st_mat = (tid_c[:, None] == tid_c[None, :]).float()
        same_task_w = float((W * st_mat).sum(dim=-1).mean().item())
        cross_pos_t1 = float(((cell_id % 16) != (cell_id[top1_idx] % 16)).float().mean().item())
        same_cam_t1 = float(((cell_id // 16) == (cell_id[top1_idx] // 16)).float().mean().item())

        w_cell_soft = (p_topk * w_sel).sum(dim=-1)
        w_t1 = w_sel[:, 0]
        cam_c = cell_id // NUM_PATCHES_4X4
        w_c0 = float(w_t1[cam_c == 0].mean().item()) if (cam_c == 0).any() else 0.0
        w_c1 = float(w_t1[cam_c == 1].mean().item()) if (cam_c == 1).any() else 0.0
        w_q = torch.quantile(
            w_t1, torch.tensor([0.10, 0.25, 0.50, 0.75, 0.90], device=device)
        ).cpu().tolist()

        per_bm[bm] = {
            "z_op": _compute_token_geom(Z_op),
            "z_ctx": _compute_token_geom(Z_ctx),
            "reuse_self_r2": round(self_r2, 4),
            "reuse_soft_r2": round(soft_r2, 4),
            "reuse_soft_sel_r2": round(soft_sel_r2, 4),
            "reuse_top1_r2": round(t1_r2, 4),
            "reuse_null_r2": round(null_r2, 4),
            "reuse_shuf_r2": round(shuf_r2, 4),
            "donor_shuffle_drop_r2": round(soft_r2 - shuf_r2, 4),
            "reuse_soft_loss": round(l_soft, 5),
            "reuse_top1_loss": round(l_t1, 5),
            "reuse_null_loss": round(l_null, 5),
            "reuse_shuf_loss": round(l_shuf, 5),
            "reuse_gain_over_null": round(l_null - l_soft, 5),
            "reuse_gain_over_shuf": round(l_shuf - l_soft, 5),
            "val_same_task_w_frac": round(same_task_w, 4),
            "cross_pos_top1_frac": round(cross_pos_t1, 4),
            "same_cam_top1_frac": round(same_cam_t1, 4),
            "sigma_ema": round(sigma, 5),
            "eff_cov_soft": round(float(w_cell_soft.mean().item()), 4),
            "eff_cov_top1": round(float(w_t1.mean().item()), 4),
            "w_sel_cam0": round(w_c0, 4),
            "w_sel_cam1": round(w_c1, 4),
            "w_t1_quantiles_p10_25_50_75_90": [round(float(x), 4) for x in w_q],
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
        "mean_reuse_soft_sel_r2": round(float(np.mean([per_bm[b]["reuse_soft_sel_r2"] for b in bms])), 4),
        "mean_reuse_top1_r2": round(float(np.mean([per_bm[b]["reuse_top1_r2"] for b in bms])), 4),
        "mean_reuse_null_r2": round(float(np.mean([per_bm[b]["reuse_null_r2"] for b in bms])), 4),
        "mean_reuse_shuf_r2": round(float(np.mean([per_bm[b]["reuse_shuf_r2"] for b in bms])), 4),
        "mean_donor_shuffle_drop_r2": round(float(np.mean([per_bm[b]["donor_shuffle_drop_r2"] for b in bms])), 4),
        "mean_reuse_gain_over_null": round(float(np.mean([per_bm[b]["reuse_gain_over_null"] for b in bms])), 5),
        "mean_eff_cov_soft": round(float(np.mean([per_bm[b]["eff_cov_soft"] for b in bms])), 4),
        "mean_eff_cov_top1": round(float(np.mean([per_bm[b]["eff_cov_top1"] for b in bms])), 4),
    }


def _audit_and_optionally_calibrate_grads(
    raw_model: D91BehaviorModel,
    batch_gpu: Dict[str, torch.Tensor],
    sched: Any,
    *,
    beta_sel: float,
    calibrate_anchor: bool,
    target_ratio: float = ANCHOR_GRAD_RATIO_TARGET,
    min_lambda: float = 0.05,
    max_lambda: float = 4.0,
) -> Tuple[Optional[float], Dict[str, Any]]:
    """Audit exact per-loss Encoder & Router gradient norms + optionally calibrate lambda_anchor."""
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
        beta_sel=beta_sel,
        update_sigma=False,
    )

    def _gnorm(loss_t: torch.Tensor, params: List[nn.Parameter], retain: bool) -> float:
        if not loss_t.requires_grad:
            return 0.0
        gs = torch.autograd.grad(loss_t, params, retain_graph=retain, allow_unused=True)
        return math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in gs if g is not None))

    rs = out["reu_stats"]
    w_r = float(sched.w_reuse)
    n_reu_enc = _gnorm(out["weighted_reu"], enc_params, retain=True)
    n_soft_enc = _gnorm(w_r * 0.80 * rs["_loss_soft_raw"], enc_params, retain=True)
    n_top1_enc = _gnorm(w_r * raw_model.reuse_module.top1_reuse_weight * rs["_loss_top1_raw"], enc_params, retain=True)
    n_self_enc = _gnorm(w_r * rs["_loss_self_raw"], enc_params, retain=True)
    n_bal_enc = _gnorm(w_r * rs["_loss_bal_raw"], enc_params, retain=True)
    n_reu_router = _gnorm(out["weighted_reu"], router_params, retain=True)
    n_lam_enc = _gnorm(out["weighted_lam"], enc_params, retain=True)
    n_reg_enc = _gnorm(out["weighted_reg"], enc_params, retain=True)
    n_anc_raw = _gnorm(out["raw_anc"], enc_params, retain=False)
    raw_model.zero_grad(set_to_none=True)

    lam_new: Optional[float] = None
    if calibrate_anchor:
        if n_anc_raw > 1e-8 and n_reu_enc > 1e-8:
            lam_new = float(np.clip(target_ratio * n_reu_enc / n_anc_raw, min_lambda, max_lambda))
        else:
            lam_new = LAMBDA_ANCHOR_INIT

    lam_eff = lam_new if lam_new is not None else float(sched.w_anchor)
    info = {
        "calibrated": bool(calibrate_anchor),
        "grad_norm_reuse_enc": round(n_reu_enc, 5),
        "grad_norm_soft_enc": round(n_soft_enc, 5),
        "grad_norm_top1_enc": round(n_top1_enc, 5),
        "grad_norm_self_enc": round(n_self_enc, 5),
        "grad_norm_bal_enc": round(n_bal_enc, 5),
        "grad_norm_reuse_router": round(n_reu_router, 5),
        "grad_norm_lam_enc": round(n_lam_enc, 5),
        "grad_norm_reg_enc": round(n_reg_enc, 5),
        "grad_norm_anchor_raw": round(n_anc_raw, 5),
        "grad_norm_anchor_weighted": round(lam_eff * n_anc_raw, 5),
        "lambda_anchor": round(lam_eff, 5),
        "eff_cov_soft": round(float(rs["eff_cov_soft"].item()), 4),
        "eff_cov_top1": round(float(rs["eff_cov_top1"].item()), 4),
        "sigma_ema": round(float(rs["sigma_ema"].item()), 5),
        "w_use_cam0": round(float(rs["w_use_cam0"].item()), 4),
        "w_use_cam1": round(float(rs["w_use_cam1"].item()), 4),
    }
    return lam_new, info


def train_variant(args: argparse.Namespace) -> None:
    ensure_dirs()
    spec = VARIANT_SPECS[args.variant]
    weight_mode = str(spec["weight_mode"])
    top_k_donors = int(spec["top_k_donors"])
    top_k_active_cells = int(spec["top_k_active_cells"])
    reweight_mixture = not bool(args.no_reweight_mixture)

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

    raw_model = D91BehaviorModel(
        weight_mode=weight_mode,
        shuffle_mode=str(args.shuffle_mode),
        reweight_mixture=reweight_mixture,
        cov_floor=float(args.cov_floor),
        sigma_min=float(args.sigma_min),
        sigma_ema_decay=float(args.sigma_ema_decay),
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
        print(f"[D9.1:{args.variant}] Resumed from step={start_step} (lambda_anc={lambda_anchor_calib:.4f})", flush=True)
    else:
        start_step, lambda_anchor_calib, anchor_sha = _load_d2_stage1_into_d91(
            raw_model, trainable_params, ema, optimizer, lr_scheduler, Path(args.stage1_ckpt), device
        )

    stop_step = min(int(args.stop_step), total_steps)
    seed_everything(args.seed + 2000 + start_step)
    data_rng = np.random.default_rng(args.seed + 20000 + start_step)

    enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
    reu_params_n = sum(p.numel() for p in raw_model.reuse_module.parameters())
    tot_train_n = sum(p.numel() for p in trainable_params)

    config: Dict[str, Any] = {
        "experiment": "d9_1_selective_cell_reuse_on_d3",
        "variant": str(args.variant),
        "label": spec["label"],
        "weight_mode": weight_mode,
        "shuffle_mode": str(args.shuffle_mode),
        "reweight_mixture": reweight_mixture,
        "cov_floor": float(args.cov_floor),
        "sigma_min": float(args.sigma_min),
        "sigma_ema_decay": float(args.sigma_ema_decay),
        "sel_warmup_steps": int(args.sel_warmup_steps),
        "active_cell_reuse": True,
        "struct_code": False,
        "top_k_active_cells": top_k_active_cells,
        "top_k_donors": top_k_donors,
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
        "total_trainable_params": int(tot_train_n),
        "anchor_e0_sha256": anchor_sha,
        "target_y_rms": round(float(raw_model.target_y_rms.item()), 6),
        "anchor_calib_steps": [4250, 5000, 8500],
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "ema_decay": float(args.ema_decay),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[D9.1:{args.variant}/s{args.seed}] enc={enc_params_n/1e6:.2f}M reu={reu_params_n/1e6:.2f}M "
        f"tot={tot_train_n/1e6:.2f}M (+0 vs D3) | mode={weight_mode} shuf={args.shuffle_mode} "
        f"rmix={reweight_mixture} warmup={args.sel_warmup_steps} | steps {start_step}->{stop_step}/{total_steps} | "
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

    # Anchor calibrated STRICTLY at {4250, 5000, 8500} (last calibration at 8500!)
    calib_steps = {4250, 5000, 8500}
    grad_audit_only_steps = {12000, stop_step}

    acc_keys = (
        "tot", "lam", "reu", "soft", "top1", "null", "gain", "r2",
        "cov_s", "cov_t1", "w_c0", "w_c1", "sigma", "st_w", "anc", "reg",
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
                    f"[D9.1:{args.variant}] {tag} @step={step}: reu_enc={ginfo['grad_norm_reuse_enc']:.4f} "
                    f"(soft={ginfo['grad_norm_soft_enc']:.4f} t1={ginfo['grad_norm_top1_enc']:.4f} "
                    f"self={ginfo['grad_norm_self_enc']:.4f}) rt={ginfo['grad_norm_reuse_router']:.4f} "
                    f"lam={ginfo['grad_norm_lam_enc']:.4f} anc_raw={ginfo['grad_norm_anchor_raw']:.4f} -> "
                    f"lambda_anc={ginfo['lambda_anchor']:.4f} | cov={ginfo['eff_cov_soft']:.3f}/{ginfo['eff_cov_top1']:.3f} "
                    f"sig={ginfo['sigma_ema']:.4f}",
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
                reuse_self_weight=sched.reuse_self_weight,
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
            acc["soft"] += float(rs_d["reuse_soft"].item())
            acc["top1"] += float(rs_d["reuse_top1"].item())
            acc["null"] += float(rs_d["reuse_null"].item())
            acc["gain"] += float(rs_d["reuse_gain_over_null"].item())
            acc["r2"] += float(rs_d["reuse_soft_r2"].item())
            acc["cov_s"] += float(rs_d["eff_cov_soft"].item())
            acc["cov_t1"] += float(rs_d["eff_cov_top1"].item())
            acc["w_c0"] += float(rs_d["w_use_cam0"].item())
            acc["w_c1"] += float(rs_d["w_use_cam1"].item())
            acc["sigma"] += float(rs_d["sigma_ema"].item())
            acc["st_w"] += float(rs_d["same_task_w_frac"].item())
            acc["anc"] += float(out["raw_anc"].detach().item())
            acc["reg"] += float(out["raw_reg"].detach().item())
            acc_n += 1

            if (step % args.log_every == 0) and (step not in eval_steps):
                dt = max(time.monotonic() - t_win, 1e-6)
                ips = acc_n / dt
                print(
                    f"[D9.1:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s) "
                    f"tot={acc['tot']/acc_n:.4f} lam={acc['lam']/acc_n:.4f} "
                    f"reu={acc['reu']/acc_n:.4f} g={acc['gain']/acc_n:+.4f} r2={acc['r2']/acc_n:.3f} "
                    f"cov={acc['cov_s']/acc_n:.3f}/{acc['cov_t1']/acc_n:.3f} "
                    f"w0/1={acc['w_c0']/acc_n:.3f}/{acc['w_c1']/acc_n:.3f} "
                    f"sig={acc['sigma']/acc_n:.4f} sT={acc['st_w']/acc_n:.3f} "
                    f"anc={acc['anc']/acc_n:.4f} lr={lr_scheduler.get_last_lr()[0]:.2e} "
                    f"({time.monotonic()-t_start:.0f}s)",
                    flush=True,
                )

            if step in eval_steps:
                train_sec = time.monotonic() - t_win
                ips = acc_n / max(train_sec, 1e-6)
                backup = [p.detach().clone() for p in trainable_params]
                ema.copy_to(trainable_params)

                assert module_sha256(raw_model.anchor_encoder) == anchor_sha, "Anchor E0 SHA drifted!"
                val_m = evaluate_d91_validation(raw_model, pool.val_packs, device)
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
                print(
                    f"[D9.1 Val:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s) "
                    f"z_op(eRank={gop['erank_tok']}, std={gop['std_mean']}, aniso={gop['aniso']}) "
                    f"z_ctx(eRank={gctx['erank_tok']}) | "
                    f"R2(S/Soft/T1/N/Sh)={val_m['mean_reuse_self_r2']:.3f}/{val_m['mean_reuse_soft_r2']:.3f}/"
                    f"{val_m['mean_reuse_top1_r2']:.3f}/{val_m['mean_reuse_null_r2']:.3f}/{val_m['mean_reuse_shuf_r2']:.3f} "
                    f"gain={val_m['mean_reuse_gain_over_null']:+.4f} cov={val_m['mean_eff_cov_soft']:.3f}/{val_m['mean_eff_cov_top1']:.3f} "
                    f"VRAM={peak_gb:.1f}GiB",
                    flush=True,
                )

                if step == stop_step:
                    _save_d91_encoder_ema(raw_model, config, step, val_m, run_dir / "encoder_ema.pt")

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
    print(f"[D9.1:{args.variant}] Pretrain + Export COMPLETE ({time.monotonic()-t_start:.1f}s)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="D9.1 Selective Cell Reuse on D3 Pretrainer")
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
    p.add_argument("--shuffle-mode", type=str, default="flat_cam", choices=("flat_cam", "per_rank_cam"))
    p.add_argument("--no-reweight-mixture", action="store_true")
    p.add_argument("--cov-floor", type=float, default=0.15)
    p.add_argument("--sigma-min", type=float, default=0.02)
    p.add_argument("--sigma-ema-decay", type=float, default=0.98)
    p.add_argument("--sel-warmup-steps", type=int, default=500)
    p.add_argument("--gpu-resident", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-export", action="store_true")
    args = p.parse_args()
    train_variant(args)


if __name__ == "__main__":
    main()
