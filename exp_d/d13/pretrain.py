#!/usr/bin/env python3
"""D13 Multi-Source Joint Pretrainer (LIBERO + DROID 30K: Stage 1 + D13-LAM + D13-Reuse).

Pipeline stages:
  1. `--stage stage1`:
       Trains shared multi-source Stage-1 LAM Bootstrap from scratch (`0 -> stage1_steps`)
       mixing LIBERO + DROID via deterministic domain-alternating full `B=256` batches.
       Freezes multi-source Anchor `E0` from EMA encoder, calibrates per-domain
       `target_y_rms_libero` & `target_y_rms_droid`, and saves `stage1_<stage1_steps>.pt`.
  2. `--stage variant --variant d13_lam | d13_reuse`:
       Branches identically from the multi-source Stage-1 checkpoint (continuous EMA/opt/LR,
       zero LIBERO-only old Anchor!).
       - `--phase health_check`: short-run gate (`stage1 -> stage1 + health_steps`) checking
         per-domain dynamics, gradient ratio, Reuse > Null/Shuffled, Router coverage & E0 lock.
       - `--phase full`: resumes cleanly from `latest_full.pt` (or Stage 1) to `total_steps`,
         always preserving step `16,000` + periodic milestones, running convergence check,
         and exporting LIBERO `chunk_cache_32x768.pt`.
       - `--extend-steps N`: optional matched compute extension (applied equally to BOTH
         `d13_lam` and `d13_reuse` if validation curves have not yet plateaued).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e37.pretrain import get_e37_schedule

from exp_d.d2.model import make_static_twin_p4x4, module_sha256
from exp_d.d2.pretrain import _compute_token_geom
from exp_d.d3.model import compute_self_supervised_saliency
from exp_d.d3.pretrain import export_frozen_chunk_cache

from exp_d.d13 import (
    ANCHOR_GRAD_RATIO_TARGET,
    BG_SALIENCY_FLOOR,
    D13_LOG_DIR,
    D13_VARIANT_SPECS,
    DEFAULT_SEED,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    LAMBDA_ANCHOR_INIT,
    LAMBDA_REG,
    LIBERO_P4X4_CACHE_DIR,
    LIBERO_S4_CACHE_DIR,
    OP_DIM,
    PRETRAIN_BATCH_SIZE,
    PRETRAIN_EMA_DECAY,
    PRETRAIN_GRAD_CLIP,
    PRETRAIN_LR,
    PRETRAIN_WEIGHT_DECAY,
    STATE_DIM,
    STATIC_ALPHA,
    TOP_K_ACTIVE_CELLS,
    ensure_dirs,
    stage1_dir,
    variant_pretrain_dir,
)
from exp_d.d13.budget import (
    DomainSchedule,
    ExposureTracker,
    ScaledBudgetPlan,
    assess_convergence_trend,
    compute_scaled_budget,
)
from exp_d.d13.data import MultiSourceDataPool
from exp_d.d13.model import (
    D13MultiSourceModel,
    compute_active_cell_distribution,
    compute_router_coverage_stats,
    load_d13_frozen_encoder,
    save_d13_encoder_ema,
    sdpa_cudnn_context,
)


def _save_full_ckpt(
    raw_model: D13MultiSourceModel,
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
            "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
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


def _load_stage1_into_variant(
    raw_model: D13MultiSourceModel,
    trainable_params: List[nn.Parameter],
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    stage1_ckpt: Path,
    device: torch.device,
) -> Tuple[int, float, str, Dict[str, Any]]:
    """Branch cleanly from shared multi-source Stage-1 ckpt into D13-LAM or D13-Reuse."""
    assert stage1_ckpt.is_file(), f"Missing multi-source Stage-1 checkpoint: {stage1_ckpt}"
    pl = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    src_sd = pl["model"]

    # Load all shared parameters & buffers (local_encoder, state_encoder, lam_*, anchor_encoder,
    # target_y_rms_*, anchor_proj). Reuse head may match directly (when Stage 1 used D13MultiSourceModel)
    # or start fresh if shapes differ (e.g. D13-LAM vs D13-Reuse reuse_module).
    dst_sd = raw_model.state_dict()
    loadable = {k: v for k, v in src_sd.items() if k in dst_sd and dst_sd[k].shape == v.shape}
    incomp = raw_model.load_state_dict(loadable, strict=False)
    for k in incomp.missing_keys:
        assert k.startswith("reuse_module."), f"Unexpected missing key loading Stage-1: {k}"

    for p in raw_model.anchor_encoder.parameters():
        p.requires_grad_(False)
    raw_model.anchor_encoder.eval()
    assert bool(raw_model.anchor_frozen_ready.item()), "Stage-1 checkpoint missing frozen Anchor E0!"
    anchor_sha = module_sha256(raw_model.anchor_encoder)

    # Restore EMA & optimizer states by matching parameter names cleanly
    src_ema_shadow = pl["ema"]["shadow_params"]
    src_opt_state = pl["optimizer"]["state"]
    src_param_groups = pl["optimizer"]["param_groups"][0]["params"]

    # Reconstruct source trainable param names using Stage-1 config
    src_cfg = pl.get("config", {})
    tmp_src = D13MultiSourceModel(
        active_cell_reuse=bool(src_cfg.get("active_cell_reuse", True)),
        y_rms_mode=str(src_cfg.get("y_rms_mode", "per_domain")),
    )
    src_names = [n for n, p in tmp_src.named_parameters() if p.requires_grad]
    del tmp_src
    assert len(src_names) == len(src_ema_shadow), (
        f"Stage-1 EMA length mismatch: {len(src_names)} vs {len(src_ema_shadow)}"
    )
    src_ema_map = {n: s for n, s in zip(src_names, src_ema_shadow)}
    src_opt_map = {
        src_names[idx]: src_opt_state[pid]
        for idx, pid in enumerate(src_param_groups)
        if pid in src_opt_state
    }

    dst_names = [n for n, p in raw_model.named_parameters() if p.requires_grad]
    assert len(dst_names) == len(trainable_params)
    for idx, (name, p) in enumerate(zip(dst_names, trainable_params)):
        if name in src_ema_map and src_ema_map[name].shape == p.shape and not name.startswith("reuse_module."):
            ema.shadow_params[idx].copy_(src_ema_map[name].to(device=device, dtype=p.dtype))
            if name in src_opt_map:
                st = src_opt_map[name]
                optimizer.state[p] = {
                    k: (v.to(device=device) if torch.is_tensor(v) else v) for k, v in st.items()
                }

    ema.decay = float(pl["ema"].get("decay", ema.decay))
    ema.optimization_step = int(pl["ema"].get("optimization_step", int(pl["step"])))
    lr_scheduler.load_state_dict(pl["lr_scheduler"])

    start_step = int(pl["step"])
    extra = dict(pl.get("extra_state", {}))
    lam_anc = float(extra.get("lambda_anchor_calib", LAMBDA_ANCHOR_INIT))
    return start_step, lam_anc, anchor_sha, extra


@torch.inference_mode()
def calibrate_per_domain_target_y_rms(
    raw_model: D13MultiSourceModel,
    pool: MultiSourceDataPool,
    device: torch.device,
    *,
    batches_per_domain: int = 8,
    batch_size: int = PRETRAIN_BATCH_SIZE,
    seed: int = 13800,
) -> Dict[str, Any]:
    """Calibrate frozen E0 Future Dynamic Target RMS separately for LIBERO and DROID."""
    rng = np.random.default_rng(seed)
    enc = raw_model.anchor_encoder
    enc.eval()
    rms_out: Dict[str, float] = {}
    for dom in ("libero", "droid"):
        sq_sum = 0.0
        n_el = 0.0
        for _ in range(int(batches_per_domain)):
            b = pool.sample_domain_batch(dom, rng, batch_size=batch_size, rank=0, world_size=1)
            cf = b["clip_fut"].to(device, non_blocking=True).float()
            sf = make_static_twin_p4x4(cf, None)
            amp_ctx = (
                torch.autocast(device_type=device.type, dtype=torch.bfloat16)
                if device.type == "cuda"
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with sdpa_cudnn_context(device.type == "cuda"), amp_ctx:
                zf = raw_model.extract_z_op(enc(cf)).float()
                csf = raw_model.extract_z_op(enc(sf)).float()
            y_raw = zf - raw_model.static_alpha * csf
            sq_sum += float(y_raw.double().square().sum().item())
            n_el += float(y_raw.numel())
        rms_out[dom] = max(math.sqrt(sq_sum / max(n_el, 1.0)), 1e-3)
    return raw_model.set_calibrated_y_rms(
        rms_libero=rms_out["libero"],
        rms_droid=rms_out["droid"],
    )


@torch.inference_mode()
def evaluate_d13_validation(
    raw_model: D13MultiSourceModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
    *,
    seed: int = 13999,
) -> Dict[str, Any]:
    """Read-only held-out validation on BOTH LIBERO (chain, combo) and DROID packs.

    Measures:
      - `z_op` & `z_ctx` geometry (`eRank_tok`, `eRank_clip`, `std_mean`, `aniso`),
      - LAM future-window prediction (`lam_loss`, `lam_end_nce`, `lam_future`),
      - Reuse future prediction & anti-shortcut controls (`Correct Soft/Top-1`, `Shuffled`,
        `Null`, `Self`, `Gain > Null`, `Gain > Shuffled`),
      - Active-Cell foreground distribution (`cam0_top8_frac`, `top8_energy_share`,
        `bot24_over_top8_gated`),
      - Router coverage (`active_donor_frac`, `unique_top1_donor_frac`, `eff_donor_pool_frac`,
        `donor_col_gini`, `cross_pos_top1_frac`, `same_cam_top1_frac`),
      - DROID same-physical-trajectory zero-match assertion!
    """
    raw_model.eval()
    has_anchor = bool(raw_model.anchor_frozen_ready.item())
    per_split: Dict[str, Any] = {}
    zop_by_dom: Dict[str, List[torch.Tensor]] = {"libero": [], "droid": []}
    zctx_by_dom: Dict[str, List[torch.Tensor]] = {"libero": [], "droid": []}
    rng = np.random.default_rng(seed)

    eval_keys = [k for k in ("libero_chain", "libero_combination", "droid") if k in val_packs]
    for split_k in eval_keys:
        dom = "libero" if split_k.startswith("libero") else "droid"
        pack = val_packs[split_k]
        cc = pack["clip_curr"].to(device).float()
        cf = pack["clip_fut"].to(device).float()
        cn = pack["clip_neg"].to(device).float()
        ep = pack["ep_ids"].to(device)
        tid = pack["task_ids"].to(device)
        N = int(cc.shape[0])

        zctx_l, zop_l, ctx_l, tgt_l = [], [], [], []
        y_raw_rms_l, y_norm_rms_l = [], []
        lam_tot_l, lam_fut_l, lam_nce_l = [], [], []

        for s in range(0, N, 128):
            e = min(s + 128, N)
            amp_ctx = (
                torch.autocast(device_type=device.type, dtype=torch.bfloat16)
                if device.type == "cuda"
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with amp_ctx:
                b_t = raw_model.encode_local_behavior(cc[s:e])
            zctx_l.append(raw_model.extract_z_ctx(b_t).float())
            zop_l.append(raw_model.extract_z_op(b_t).float())

            # LAM future prediction eval (on both D13-LAM and D13-Reuse)
            if (e - s) >= 8:
                with sdpa_cudnn_context(device.type == "cuda"):
                    l_lam, ls = raw_model.compute_lam_loss(
                        b_t, cc[s:e], None, cf[s:e], None, cn[s:e], None, n_rev=min(32, e - s)
                    )
                lam_tot_l.append(float(l_lam.item()))
                lam_fut_l.append(float(ls["lam_future"].item()))
                lam_nce_l.append(float(ls["lam_end_nce"].item()))

            if has_anchor:
                anc_b = raw_model.encode_e38b_anchor_signals(cc[s:e], None, cf[s:e], None, domain=dom)
                ctx_l.append(anc_b["ctx_reuse"])
                tgt_l.append(anc_b["tgt_reuse"])
                y_raw_rms_l.append(float(anc_b["y_raw_rms"].item()))
                y_norm_rms_l.append(float(anc_b["y_norm_rms"].item()))

        Z_ctx = torch.cat(zctx_l, dim=0)
        Z_op = torch.cat(zop_l, dim=0)
        zop_by_dom[dom].append(Z_op)
        zctx_by_dom[dom].append(Z_ctx)

        sp_stat: Dict[str, Any] = {
            "domain": dom,
            "n_clips": N,
            "z_op": _compute_token_geom(Z_op),
            "z_ctx": _compute_token_geom(Z_ctx),
            "lam_loss": round(float(np.mean(lam_tot_l)), 5) if lam_tot_l else 0.0,
            "lam_future_loss": round(float(np.mean(lam_fut_l)), 5) if lam_fut_l else 0.0,
            "lam_end_nce": round(float(np.mean(lam_nce_l)), 5) if lam_nce_l else 0.0,
        }

        if has_anchor:
            CTX = torch.cat(ctx_l, dim=0)
            TGT = torch.cat(tgt_l, dim=0)
            sp_stat["y_raw_rms"] = round(float(np.mean(y_raw_rms_l)), 5)
            sp_stat["y_norm_rms"] = round(float(np.mean(y_norm_rms_l)), 5)
            sp_stat["active_cell_dist"] = compute_active_cell_distribution(
                TGT, top_k=raw_model.top_k_active_cells, bg_floor=BG_SALIENCY_FLOOR
            )

            if raw_model.active_cell_reuse:
                gate, top_idx, _, _ = compute_self_supervised_saliency(
                    TGT, top_k=raw_model.top_k_active_cells, bg_floor=BG_SALIENCY_FLOOR
                )
                K_act = int(top_idx.shape[1])
                zr = (Z_op * gate.unsqueeze(-1)).gather(
                    1, top_idx[..., None].expand(N, K_act, OP_DIM)
                ).reshape(N * K_act, OP_DIM)
                ctx_c = CTX.gather(1, top_idx[..., None].expand(N, K_act, OP_DIM)).reshape(N * K_act, OP_DIM)
                tgt_c = TGT.gather(1, top_idx[..., None].expand(N, K_act, OP_DIM)).reshape(N * K_act, OP_DIM)
                cell_id = top_idx.reshape(N * K_act)
                ep_c = ep[:, None].expand(N, K_act).reshape(N * K_act)
                tid_c = tid[:, None].expand(N, K_act).reshape(N * K_act)

                W, _, valid, _, top1_idx = raw_model.reuse_module.compute_relation_weights(
                    zr, zr, cell_id, cell_id, ep_c, ep_c
                )
                # Hard check: zero same-physical-trajectory matching!
                same_ep_matches = int((ep_c == ep_c[top1_idx]).sum().item())
                assert same_ep_matches == 0, f"Same-trajectory donor match detected in {split_k}: {same_ep_matches}"

                z_soft = W @ zr
                z_t1 = zr[top1_idx]
                # Cross-trajectory shuffled donor control (derangement across episodes)
                shuf_ep_perm = torch.from_numpy((np.arange(N) + int(rng.integers(1, max(N, 2)))) % N).to(device)
                shuf_cell_idx = (shuf_ep_perm[:, None] * K_act + torch.arange(K_act, device=device)[None, :]).reshape(-1)
                z_shuf = zr[shuf_cell_idx]

                pred_soft = raw_model.reuse_module.forward_pred(ctx_c, z_soft, cell_id, None)
                pred_t1 = raw_model.reuse_module.forward_pred(ctx_c, z_t1, cell_id, None)
                pred_shuf = raw_model.reuse_module.forward_pred(ctx_c, z_shuf, cell_id, None)
                pred_null = raw_model.reuse_module.forward_pred(ctx_c, torch.zeros_like(zr), cell_id, None)
                pred_self = raw_model.reuse_module.forward_pred(ctx_c, zr, cell_id, None)

                var_t = (tgt_c - tgt_c.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
                soft_r2 = float(1.0 - (pred_soft - tgt_c).square().mean().item() / var_t.item())
                t1_r2 = float(1.0 - (pred_t1 - tgt_c).square().mean().item() / var_t.item())
                shuf_r2 = float(1.0 - (pred_shuf - tgt_c).square().mean().item() / var_t.item())
                null_r2 = float(1.0 - (pred_null - tgt_c).square().mean().item() / var_t.item())
                self_r2 = float(1.0 - (pred_self - tgt_c).square().mean().item() / var_t.item())

                l_soft = float(raw_model.reuse_module.per_cell_pred_loss(pred_soft, tgt_c).mean().item())
                l_shuf = float(raw_model.reuse_module.per_cell_pred_loss(pred_shuf, tgt_c).mean().item())
                l_null = float(raw_model.reuse_module.per_cell_pred_loss(pred_null, tgt_c).mean().item())

                cross_pos_t1 = float(((cell_id % 16) != (cell_id[top1_idx] % 16)).float().mean().item())
                same_cam_t1 = float(((cell_id // 16) == (cell_id[top1_idx] // 16)).float().mean().item())
                st_w = (
                    float((W * (tid_c[:, None] == tid_c[None, :]).float()).sum(dim=-1).mean().item())
                    if bool((tid_c >= 0).all().item())
                    else -1.0
                )

                sp_stat.update(
                    {
                        "reuse_soft_r2": round(soft_r2, 4),
                        "reuse_top1_r2": round(t1_r2, 4),
                        "reuse_shuffled_r2": round(shuf_r2, 4),
                        "reuse_null_r2": round(null_r2, 4),
                        "reuse_self_r2": round(self_r2, 4),
                        "reuse_soft_loss": round(l_soft, 5),
                        "reuse_shuffled_loss": round(l_shuf, 5),
                        "reuse_null_loss": round(l_null, 5),
                        "reuse_gain_over_null": round(l_null - l_soft, 5),
                        "reuse_gain_over_shuffled": round(l_shuf - l_soft, 5),
                        "cross_pos_top1_frac": round(cross_pos_t1, 4),
                        "same_cam_top1_frac": round(same_cam_t1, 4),
                        "same_ep_donor_matches": same_ep_matches,
                        "val_same_task_w_frac": round(st_w, 4),
                        "router_coverage": compute_router_coverage_stats(W),
                    }
                )
        per_split[split_k] = sp_stat

    all_zop = [t for lst in zop_by_dom.values() for t in lst]
    all_zctx = [t for lst in zctx_by_dom.values() for t in lst]
    out: Dict[str, Any] = {
        "per_split": per_split,
        "pooled_z_op": _compute_token_geom(torch.cat(all_zop, dim=0)),
        "pooled_z_ctx": _compute_token_geom(torch.cat(all_zctx, dim=0)),
        "lam_val": {
            "libero_lam_loss": round(
                float(np.mean([per_split[k]["lam_loss"] for k in eval_keys if k.startswith("libero")])), 5
            ),
            "droid_lam_loss": per_split["droid"]["lam_loss"] if "droid" in per_split else None,
            "mean_lam_loss": round(float(np.mean([per_split[k]["lam_loss"] for k in eval_keys])), 5),
        },
    }
    if has_anchor and raw_model.active_cell_reuse:
        lib_keys = [k for k in eval_keys if k.startswith("libero")]
        out["libero_reuse_soft_r2"] = round(float(np.mean([per_split[k]["reuse_soft_r2"] for k in lib_keys])), 4)
        out["libero_reuse_gain_over_null"] = round(
            float(np.mean([per_split[k]["reuse_gain_over_null"] for k in lib_keys])), 5
        )
        out["libero_reuse_gain_over_shuffled"] = round(
            float(np.mean([per_split[k]["reuse_gain_over_shuffled"] for k in lib_keys])), 5
        )
        if "droid" in per_split:
            out["droid_reuse_soft_r2"] = per_split["droid"]["reuse_soft_r2"]
            out["droid_reuse_gain_over_null"] = per_split["droid"]["reuse_gain_over_null"]
            out["droid_reuse_gain_over_shuffled"] = per_split["droid"]["reuse_gain_over_shuffled"]
        out["mean_reuse_soft_r2"] = round(float(np.mean([per_split[k]["reuse_soft_r2"] for k in eval_keys])), 4)
        out["mean_reuse_null_r2"] = round(float(np.mean([per_split[k]["reuse_null_r2"] for k in eval_keys])), 4)
        out["mean_reuse_gain_over_null"] = round(
            float(np.mean([per_split[k]["reuse_gain_over_null"] for k in eval_keys])), 5
        )
        out["mean_reuse_gain_over_shuffled"] = round(
            float(np.mean([per_split[k]["reuse_gain_over_shuffled"] for k in eval_keys])), 5
        )
    return out


def _measure_domain_grad_audit(
    raw_model: D13MultiSourceModel,
    pool: MultiSourceDataPool,
    sched: Any,
    device: torch.device,
    *,
    batch_size: int = PRETRAIN_BATCH_SIZE,
    seed: int = 13555,
    calibrate_anchor: bool = False,
    target_anchor_ratio: float = ANCHOR_GRAD_RATIO_TARGET,
    min_lambda: float = 0.05,
    max_lambda: float = 4.0,
) -> Tuple[Optional[float], Dict[str, Any]]:
    """Measure per-domain encoder gradient norms, cos(g_libero, g_droid), and optional multi-source Anchor calib."""
    raw_model.train()
    raw_model.state_encoder_ema.eval()
    raw_model.local_encoder_ema.eval()
    raw_model.anchor_encoder.eval()
    enc_params = [p for p in raw_model.local_encoder.parameters() if p.requires_grad]
    rng = np.random.default_rng(seed)

    def _flat(loss_t: torch.Tensor, retain: bool) -> torch.Tensor:
        if (not loss_t.requires_grad) or float(loss_t.detach().abs().item()) == 0.0:
            return torch.zeros(sum(p.numel() for p in enc_params), device=device, dtype=torch.float32)
        gs = torch.autograd.grad(loss_t, enc_params, retain_graph=retain, allow_unused=True)
        return torch.cat(
            [
                (g.detach().float().reshape(-1) if g is not None else torch.zeros(p.numel(), device=device))
                for g, p in zip(gs, enc_params)
            ],
            dim=0,
        )

    dom_vecs: Dict[str, torch.Tensor] = {}
    reu_norms: List[float] = []
    anc_norms: List[float] = []
    info: Dict[str, Any] = {}

    for dom in ("libero", "droid"):
        b = pool.sample_domain_batch(dom, rng, batch_size=batch_size, rank=0, world_size=1)
        out = raw_model(
            clip_curr=b["clip_curr"].to(device, non_blocking=True).float(),
            pad_curr=None,
            clip_fut=b["clip_fut"].to(device, non_blocking=True).float(),
            pad_fut=None,
            clip_neg=b["clip_neg"].to(device, non_blocking=True).float(),
            pad_neg=None,
            ep_local=b["ep_ids"].to(device, non_blocking=True),
            task_local_diag=b["task_ids_diag"].to(device, non_blocking=True),
            domain=dom,
            w_lam=sched.w_lam,
            w_reuse=sched.w_reuse if raw_model.active_cell_reuse else 0.0,
            reuse_active=bool(sched.reuse_active and raw_model.active_cell_reuse),
            reuse_self_weight=sched.reuse_self_weight,
            w_anchor=1.0 if (calibrate_anchor and sched.reuse_active and raw_model.active_cell_reuse) else sched.w_anchor,
            w_reg=sched.w_reg,
            use_ddp_gather=False,
        )
        need_calib = bool(calibrate_anchor and sched.reuse_active and raw_model.active_cell_reuse)
        g_tot = _flat(out["total_loss"], retain=need_calib)
        dom_vecs[dom] = g_tot
        info[f"grad_norm_total_{dom}"] = round(float(g_tot.norm().item()), 5)

        if need_calib:
            g_reu = _flat(out["weighted_reu"], retain=True)
            g_anc = _flat(out["raw_anc"], retain=False)
            nr = float(g_reu.norm().item())
            na = float(g_anc.norm().item())
            reu_norms.append(nr)
            anc_norms.append(na)
            info[f"grad_norm_reuse_{dom}"] = round(nr, 5)
            info[f"grad_norm_anchor_raw_{dom}"] = round(na, 5)
        raw_model.zero_grad(set_to_none=True)

    n_lib = max(float(dom_vecs["libero"].norm().item()), 1e-12)
    n_dro = max(float(dom_vecs["droid"].norm().item()), 1e-12)
    cos_ld = float(F.cosine_similarity(dom_vecs["libero"].unsqueeze(0), dom_vecs["droid"].unsqueeze(0)).item())
    info["grad_ratio_droid_over_libero"] = round(n_dro / n_lib, 4)
    info["grad_cos_libero_droid"] = round(cos_ld, 4)

    lam_new: Optional[float] = None
    if reu_norms and anc_norms:
        mean_reu = float(np.mean(reu_norms))
        mean_anc = float(np.mean(anc_norms))
        if mean_anc > 1e-8 and mean_reu > 1e-8:
            lam_new = float(np.clip(target_anchor_ratio * mean_reu / mean_anc, min_lambda, max_lambda))
        else:
            lam_new = float(LAMBDA_ANCHOR_INIT)
        info["calibrated_lambda_anchor"] = round(lam_new, 5)
    return lam_new, info


def evaluate_health_gate(
    variant: str,
    val_m: Dict[str, Any],
    grad_info: Dict[str, Any],
    anchor_ok: bool,
) -> Dict[str, Any]:
    """Automated short-run health check verifying both domains before committing full budget."""
    checks: Dict[str, bool] = {"anchor_zero_drift": bool(anchor_ok)}
    ps = val_m["per_split"]
    for sk in ("libero_chain", "libero_combination", "droid"):
        if sk not in ps:
            continue
        gop = ps[sk]["z_op"]
        gctx = ps[sk]["z_ctx"]
        checks[f"{sk}_zop_erank_ok"] = float(gop["erank_tok"]) >= 30.0
        checks[f"{sk}_zctx_erank_ok"] = float(gctx["erank_tok"]) >= 30.0
        checks[f"{sk}_zop_std_ok"] = float(gop["std_mean"]) >= 0.15
        if variant == "d13_reuse":
            checks[f"{sk}_reuse_gain_null_pos"] = float(ps[sk]["reuse_gain_over_null"]) > 0.0
            checks[f"{sk}_reuse_gain_shuf_pos"] = float(ps[sk]["reuse_gain_over_shuffled"]) > 0.0
            checks[f"{sk}_same_ep_zero"] = int(ps[sk]["same_ep_donor_matches"]) == 0
            checks[f"{sk}_router_cov_ok"] = float(ps[sk]["router_coverage"]["active_donor_frac"]) >= 0.25

    gr = float(grad_info.get("grad_ratio_droid_over_libero", 1.0))
    checks["domain_grad_ratio_balanced"] = 0.15 <= gr <= 6.5
    passed = all(checks.values())
    return {
        "passed": passed,
        "variant": variant,
        "grad_ratio_droid_over_libero": gr,
        "checks": checks,
    }


def _train_worker(
    rank: int,
    world_size: int,
    init_file: str,
    args: argparse.Namespace,
) -> None:
    is_ddp = world_size > 1
    is_main = rank == 0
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

    pool: Optional[MultiSourceDataPool] = None
    prefetch_ex: Optional[ThreadPoolExecutor] = None
    try:
        pool = MultiSourceDataPool(
            libero_p4x4_dir=args.libero_p4x4_dir,
            libero_s4_dir=args.libero_s4_dir,
            droid_cache_dir=args.droid_cache_dir,
            libero_storage=args.libero_storage,
            droid_storage=args.droid_storage,
            device=device,
            droid_slab_gb=args.droid_slab_gb,
            droid_slab_refresh_steps=args.droid_slab_refresh_steps,
            droid_slab_device=args.droid_slab_device,
            droid_max_train_eps=args.droid_max_train_eps,
            val_clips_per_split=args.val_clips,
            droid_chunk_count_mode=args.droid_chunk_mode,
        )

        budget: ScaledBudgetPlan = compute_scaled_budget(
            n_libero_chunks=pool.n_libero_chunks,
            n_droid_chunks=pool.n_droid_chunks,
            sampling_mode=args.sampling_mode,
            p_libero=(args.p_libero if args.sampling_mode == "balanced" else None),
            batch_size=args.batch_size,
            ema_decay=args.ema_decay,
            total_steps_override=args.total_steps,
            stage1_steps_override=args.stage1_steps,
        )
        dom_sched = DomainSchedule(p_libero=budget.p_libero)

        is_stage1 = args.stage == "stage1"
        if is_stage1:
            run_name = "stage1_shared"
            reuse_enabled = False
            active_cell_reuse = True  # Matches D13-Reuse module structure cleanly
            run_dir = Path(args.output_dir) if args.output_dir else stage1_dir(args.seed)
            stop_step = budget.stage1_steps
        else:
            spec = D13_VARIANT_SPECS[args.variant]
            run_name = str(args.variant)
            reuse_enabled = bool(spec["reuse_active"])
            active_cell_reuse = bool(spec["active_cell_reuse"])
            run_dir = Path(args.output_dir) if args.output_dir else variant_pretrain_dir(args.variant, args.seed)
            if args.phase == "health_check":
                stop_step = budget.health_check_stop_step
            elif args.stop_step is not None:
                stop_step = int(args.stop_step)
            else:
                stop_step = budget.total_steps + int(args.extend_steps)

        if is_main:
            run_dir.mkdir(parents=True, exist_ok=True)
        if is_ddp:
            dist.barrier()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        t_start = time.monotonic()
        raw_model = D13MultiSourceModel(
            active_cell_reuse=active_cell_reuse,
            top_k_active_cells=TOP_K_ACTIVE_CELLS,
            top_k_donors=16,
            y_rms_mode=args.y_rms_mode,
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
        eff_total_steps = max(budget.total_steps, stop_step)
        lr_scheduler = get_cosine_schedule_with_warmup(optimizer, budget.warmup_steps, budget.total_steps)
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

        exposure = ExposureTracker(
            n_libero_chunks=pool.n_libero_chunks,
            n_droid_chunks=pool.n_droid_chunks,
            n_chain_chunks=pool.libero.num_chunks_chain,
            n_combo_chunks=pool.libero.num_chunks_combo,
        )

        start_step = 0
        lambda_anchor_calib = float(LAMBDA_ANCHOR_INIT)
        anchor_sha = ""
        history: List[Dict[str, Any]] = []
        grad_history: List[Dict[str, Any]] = []

        latest_ckpt = run_dir / "latest_full.pt"
        if latest_ckpt.is_file() and (not args.no_resume):
            pl = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
            raw_model.load_state_dict(pl["model"], strict=True)
            ema.load_state_dict(pl["ema"])
            ema.to(device)
            optimizer.load_state_dict(pl["optimizer"])
            start_step = int(pl["step"])
            extra = pl.get("extra_state", {})
            lambda_anchor_calib = float(extra.get("lambda_anchor_calib", LAMBDA_ANCHOR_INIT))
            if "exposure" in extra:
                exposure.load_state_dict(extra["exposure"])
            if start_step < budget.total_steps:
                lr_scheduler.load_state_dict(pl["lr_scheduler"])
            elif stop_step > start_step:
                # Fair cosine tail extension when extending beyond initial budget.total_steps
                for pg in optimizer.param_groups:
                    pg["lr"] = args.lr * 0.15
                lr_scheduler = get_cosine_schedule_with_warmup(
                    optimizer, max(1, (stop_step - start_step) // 20), max(1, stop_step - start_step)
                )
            if bool(raw_model.anchor_frozen_ready.item()):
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
                print(f"[D13:{run_name}] Resumed cleanly from {latest_ckpt} @ step={start_step}", flush=True)
        elif not is_stage1:
            s1_path = (
                Path(args.stage1_ckpt)
                if args.stage1_ckpt
                else (stage1_dir(args.seed) / f"stage1_{budget.stage1_steps}.pt")
            )
            start_step, lambda_anchor_calib, anchor_sha, extra = _load_stage1_into_variant(
                raw_model, trainable_params, ema, optimizer, lr_scheduler, s1_path, device
            )
            if "exposure" in extra:
                exposure.load_state_dict(extra["exposure"])

        seed_everything(args.seed + 2000 + rank + start_step)
        data_rng = np.random.default_rng(args.seed + (10000 if is_stage1 else 20000) + start_step * 7)

        model_mod: nn.Module = (
            DDP(raw_model, device_ids=[rank], output_device=rank, find_unused_parameters=True)
            if is_ddp
            else raw_model
        )

        enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
        tot_train_n = sum(p.numel() for p in trainable_params)
        config: Dict[str, Any] = {
            "experiment": "d13_universal_behavior_encoder_libero_droid30k",
            "run_name": run_name,
            "stage": str(args.stage),
            "variant": None if is_stage1 else str(args.variant),
            "phase": str(args.phase),
            "reuse_active": reuse_enabled,
            "active_cell_reuse": active_cell_reuse if not is_stage1 else False,
            "struct_code": False,
            "top_k_active_cells": TOP_K_ACTIVE_CELLS,
            "top_k_donors": 16,
            "bg_floor_export": BG_SALIENCY_FLOOR,
            "y_rms_mode": str(args.y_rms_mode),
            "use_per_domain_y_rms": bool(raw_model.use_per_domain_y_rms.item()),
            "target_y_rms_libero": round(float(raw_model.target_y_rms_libero.item()), 6),
            "target_y_rms_droid": round(float(raw_model.target_y_rms_droid.item()), 6),
            "target_y_rms": round(float(raw_model.target_y_rms.item()), 6),
            "anchor_e0_sha256": anchor_sha,
            "seed": int(args.seed),
            "start_step": start_step,
            "stop_step": stop_step,
            "eff_total_steps": eff_total_steps,
            "budget_plan": budget.to_dict(),
            "encoder_params": int(enc_params_n),
            "total_trainable_params": int(tot_train_n),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "ema_decay": float(args.ema_decay),
            "grad_clip": float(args.grad_clip),
            "libero_storage": pool.libero.storage,
            "droid_storage": pool.droid.storage,
            "droid_slab_device": pool.droid.slab_device,
            "droid_layout": pool.droid_index.layout,
            "droid_train_ids_sha256": pool.droid_index.split_stats("train").get("phys_ids_sha256"),
            "device_name": f"{world_size}x {torch.cuda.get_device_name(device)}" if device.type == "cuda" else "cpu",
        }
        if is_main:
            atomic_write_json(config, run_dir / "config.json")
            print(
                f"[D13:{run_name}/s{args.seed}] enc={enc_params_n/1e6:.2f}M tot={tot_train_n/1e6:.2f}M | "
                f"steps {start_step}->{stop_step} (budget={budget.total_steps}, s1={budget.stage1_steps}, "
                f"s2={budget.stage2_end}, scale={budget.scale:.2f}x, p_lib={budget.p_libero:.2f}) | "
                f"storage=(lib:{pool.libero.storage}, dro:{pool.droid.storage}) | E0={anchor_sha or 'pending'}",
                flush=True,
            )

        eval_every = int(args.eval_every) if args.eval_every is not None else budget.eval_every
        log_every = int(args.log_every) if args.log_every is not None else budget.log_every
        eval_steps = {stop_step}
        for st in range(eval_every, stop_step + 1, eval_every):
            if st > start_step:
                eval_steps.add(st)
        milestone_steps = set(budget.milestone_steps)
        eval_steps |= {s for s in milestone_steps if start_step < s <= stop_step}
        calib_steps = set(budget.anchor_calib_steps) if (not is_stage1 and reuse_enabled) else set()

        def _fetch_for_step(st: int) -> Dict[str, Any]:
            dom = dom_sched.domain_for_step(st)
            b = pool.sample_domain_batch(dom, data_rng, batch_size=args.batch_size, rank=rank, world_size=world_size)
            if device.type == "cuda":
                for k in ("clip_curr", "clip_fut", "clip_neg", "ep_ids", "task_ids_diag"):
                    if torch.is_tensor(b[k]) and b[k].device.type == "cpu":
                        b[k] = b[k].pin_memory()
            return b

        prefetch_ex = ThreadPoolExecutor(max_workers=1)
        next_fut = prefetch_ex.submit(_fetch_for_step, start_step + 1) if start_step < stop_step else None

        acc_keys = ("tot", "lam", "reu", "reu_gain", "reu_r2", "anc", "reg")
        acc_by_dom = {d: {k: 0.0 for k in acc_keys} for d in ("libero", "droid")}
        acc_n_by_dom = {"libero": 0, "droid": 0}
        t_win = time.monotonic()

        for step in range(start_step + 1, stop_step + 1):
            assert next_fut is not None
            batch = next_fut.result()
            if step < stop_step:
                next_fut = prefetch_ex.submit(_fetch_for_step, step + 1)

            dom = str(batch["domain"])
            exposure.record_step(
                dom,
                args.batch_size,
                chain_clips=int(batch.get("chain_clips", 0)),
                combo_clips=int(batch.get("combo_clips", 0)),
            )

            sched = get_e37_schedule(
                step,
                mode="lam_reuse" if reuse_enabled else "lam_only",
                stage1_end=budget.stage1_steps,
                stage2_end=budget.stage2_end,
                lambda_anchor=lambda_anchor_calib,
                lambda_reg=LAMBDA_REG,
                lambda_metric=0.0,
            )

            if step in calib_steps and sched.reuse_active:
                if is_main:
                    lam_new, ginfo = _measure_domain_grad_audit(
                        raw_model,
                        pool,
                        sched,
                        device,
                        batch_size=args.batch_size,
                        seed=13555 + step,
                        calibrate_anchor=True,
                    )
                    ginfo["step"] = step
                    ginfo["event"] = "anchor_calib"
                    grad_history.append(ginfo)
                    print(
                        f"[D13:{run_name}] GradCalib @step={step}: "
                        f"dro/lib={ginfo['grad_ratio_droid_over_libero']:.3f} "
                        f"cos={ginfo['grad_cos_libero_droid']:+.3f} -> lambda_anchor={lam_new:.4f}",
                        flush=True,
                    )
                else:
                    lam_new = lambda_anchor_calib
                if is_ddp:
                    t_lam = torch.tensor([float(lam_new)], device=device, dtype=torch.float32)
                    dist.broadcast(t_lam, src=0)
                    lam_new = float(t_lam.item())
                assert lam_new is not None
                lambda_anchor_calib = lam_new
                sched = get_e37_schedule(
                    step,
                    mode="lam_reuse",
                    stage1_end=budget.stage1_steps,
                    stage2_end=budget.stage2_end,
                    lambda_anchor=lambda_anchor_calib,
                    lambda_reg=LAMBDA_REG,
                    lambda_metric=0.0,
                )

            model_mod.train()
            raw_model.state_encoder_ema.eval()
            raw_model.local_encoder_ema.eval()
            raw_model.anchor_encoder.eval()

            optimizer.zero_grad(set_to_none=True)
            out = model_mod(
                clip_curr=batch["clip_curr"].to(device, non_blocking=True).float(),
                pad_curr=None,
                clip_fut=batch["clip_fut"].to(device, non_blocking=True).float(),
                pad_fut=None,
                clip_neg=batch["clip_neg"].to(device, non_blocking=True).float(),
                pad_neg=None,
                ep_local=batch["ep_ids"].to(device, non_blocking=True),
                task_local_diag=batch["task_ids_diag"].to(device, non_blocking=True),
                domain=dom,
                w_lam=sched.w_lam,
                w_reuse=sched.w_reuse if reuse_enabled else 0.0,
                reuse_active=bool(sched.reuse_active and reuse_enabled),
                reuse_self_weight=sched.reuse_self_weight,
                w_anchor=sched.w_anchor if reuse_enabled else 0.0,
                w_reg=sched.w_reg if reuse_enabled else 0.0,
                use_ddp_gather=is_ddp,
            )
            loss = out["total_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            optimizer.step()
            lr_scheduler.step()
            ema.step(trainable_params)
            raw_model.update_internal_ema(decay=0.996)

            ad = acc_by_dom[dom]
            ad["tot"] += float(loss.detach().item())
            ad["lam"] += float(out["raw_lam"].detach().item())
            ad["reu"] += float(out["raw_reu"].detach().item())
            ad["reu_gain"] += float(out["reu_stats"]["reuse_gain_over_null"].item())
            ad["reu_r2"] += float(out["reu_stats"]["reuse_soft_r2"].item())
            ad["anc"] += float(out["raw_anc"].detach().item())
            ad["reg"] += float(out["raw_reg"].detach().item())
            acc_n_by_dom[dom] += 1

            if is_main and (step % log_every == 0) and (step not in eval_steps):
                dt = max(time.monotonic() - t_win, 1e-6)
                tot_n = acc_n_by_dom["libero"] + acc_n_by_dom["droid"]
                ips = tot_n / dt
                nl = max(acc_n_by_dom["libero"], 1)
                nd = max(acc_n_by_dom["droid"], 1)
                exp_s = exposure.snapshot()
                print(
                    f"[D13:{run_name}] step={step}/{stop_step} ({ips:.2f} it/s) "
                    f"L(tot={acc_by_dom['libero']['tot']/nl:.3f}, r2={acc_by_dom['libero']['reu_r2']/nl:.3f}, "
                    f"g={acc_by_dom['libero']['reu_gain']/nl:+.3f}) "
                    f"D(tot={acc_by_dom['droid']['tot']/nd:.3f}, r2={acc_by_dom['droid']['reu_r2']/nd:.3f}, "
                    f"g={acc_by_dom['droid']['reu_gain']/nd:+.3f}) "
                    f"ep(L={exp_s['equiv_epochs_libero']:.2f}, D={exp_s['equiv_epochs_droid']:.2f}) "
                    f"lr={lr_scheduler.get_last_lr()[0]:.2e}",
                    flush=True,
                )

            if step in eval_steps:
                if is_ddp:
                    dist.barrier()
                if is_main:
                    tot_n = acc_n_by_dom["libero"] + acc_n_by_dom["droid"]
                    ips = tot_n / max(time.monotonic() - t_win, 1e-6)

                    # Domain gradient ratio audit before EMA swap
                    _, ginfo_eval = _measure_domain_grad_audit(
                        raw_model,
                        pool,
                        sched,
                        device,
                        batch_size=args.batch_size,
                        seed=13777 + step,
                        calibrate_anchor=False,
                    )
                    ginfo_eval["step"] = step
                    ginfo_eval["event"] = "periodic_eval"
                    grad_history.append(ginfo_eval)

                    backup = [p.detach().clone() for p in trainable_params]
                    ema.copy_to(trainable_params)

                    # Freeze multi-source Anchor E0 + calibrate per-domain target_y_rms at Stage-1 end!
                    if is_stage1 and step == stop_step:
                        ema_enc_sd = {
                            k: v.detach().clone() for k, v in raw_model.local_encoder.state_dict().items()
                        }
                        anchor_sha = raw_model.freeze_anchor_from_encoder(ema_enc_sd)
                        y_info = calibrate_per_domain_target_y_rms(
                            raw_model, pool, device, batches_per_domain=args.y_rms_calib_batches, batch_size=args.batch_size
                        )
                        config["anchor_e0_sha256"] = anchor_sha
                        config.update(y_info)
                        atomic_write_json(config, run_dir / "config.json")
                        print(
                            f"[D13:stage1] Froze multi-source Anchor E0 sha={anchor_sha} | {y_info}",
                            flush=True,
                        )

                    val_m = evaluate_d13_validation(raw_model, pool.val_packs, device)
                    peak_gb = (
                        torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
                    )
                    exp_snap = exposure.snapshot()
                    rec_h = {
                        "step": step,
                        "stage": sched.stage,
                        "elapsed_sec": round(time.monotonic() - t_start, 1),
                        "it_per_sec": round(ips, 2),
                        "peak_vram_gib": round(peak_gb, 2),
                        "train_avg_by_domain": {
                            d: {k: round(acc_by_dom[d][k] / max(acc_n_by_dom[d], 1), 5) for k in acc_keys}
                            for d in ("libero", "droid")
                        },
                        "grad_audit": ginfo_eval,
                        "exposure": exp_snap,
                        "lambda_anchor_calib": round(lambda_anchor_calib, 5),
                        "val": val_m,
                    }
                    history.append(rec_h)

                    gop = val_m["pooled_z_op"]
                    r_str = ""
                    if "libero_reuse_soft_r2" in val_m:
                        r_str = (
                            f" | ReuR2(L={val_m['libero_reuse_soft_r2']:.3f}, "
                            f"D={val_m.get('droid_reuse_soft_r2', 0.0):.3f}) "
                            f"GainNull(L={val_m['libero_reuse_gain_over_null']:+.4f}, "
                            f"D={val_m.get('droid_reuse_gain_over_null', 0.0):+.4f})"
                        )
                    print(
                        f"[D13 Val:{run_name}] step={step}/{stop_step} ({ips:.2f} it/s) "
                        f"z_op(eRank={gop['erank_tok']}, std={gop['std_mean']}, aniso={gop['aniso']}) "
                        f"grad_D/L={ginfo_eval['grad_ratio_droid_over_libero']:.2f} "
                        f"cos_LD={ginfo_eval['grad_cos_libero_droid']:+.2f}{r_str} "
                        f"ep(L={exp_snap['equiv_epochs_libero']:.2f}, D={exp_snap['equiv_epochs_droid']:.2f}) "
                        f"VRAM={peak_gb:.1f}GiB",
                        flush=True,
                    )

                    # Save EMA encoder at stop_step and milestone checkpoints (ALWAYS incl. 16,000!)
                    if step == stop_step:
                        save_d13_encoder_ema(raw_model, config, step, val_m, run_dir / "encoder_ema.pt")
                    if step in milestone_steps:
                        ms_dir = run_dir / "milestones" / f"step_{step:06d}"
                        ms_dir.mkdir(parents=True, exist_ok=True)
                        save_d13_encoder_ema(raw_model, config, step, val_m, ms_dir / "encoder_ema.pt")

                    for p, b in zip(trainable_params, backup):
                        p.data.copy_(b)

                    extra_save = {
                        "lambda_anchor_calib": lambda_anchor_calib,
                        "exposure": exposure.state_dict(),
                    }
                    if is_stage1 and step == stop_step:
                        _save_full_ckpt(
                            raw_model, ema, optimizer, lr_scheduler, config, step, val_m, extra_save,
                            run_dir / f"stage1_{step}.pt",
                        )
                    _save_full_ckpt(
                        raw_model, ema, optimizer, lr_scheduler, config, step, val_m, extra_save,
                        run_dir / "latest_full.pt",
                    )
                    if step in milestone_steps:
                        ms_dir = run_dir / "milestones" / f"step_{step:06d}"
                        _save_full_ckpt(
                            raw_model, ema, optimizer, lr_scheduler, config, step, val_m, extra_save,
                            ms_dir / "latest_full.pt",
                        )

                    anchor_ok = True
                    if not is_stage1:
                        cur_sha = module_sha256(raw_model.anchor_encoder)
                        anchor_ok = (cur_sha == anchor_sha)
                        assert anchor_ok, f"Multi-source Anchor E0 drifted! {cur_sha} != {anchor_sha}"

                    conv_key = "mean_reuse_soft_r2" if reuse_enabled else "lam_val_loss"
                    conv_info = assess_convergence_trend(history, metric_key=conv_key)
                    atomic_write_json(
                        {
                            "config": config,
                            "peak_vram_gib": round(peak_gb, 2),
                            "elapsed_sec": round(time.monotonic() - t_start, 1),
                            "exposure_final": exp_snap,
                            "coverage": {
                                "libero": pool.libero.coverage_stats(),
                                "droid": pool.droid.coverage_stats(),
                            },
                            "convergence": conv_info,
                            "grad_audit_history": grad_history,
                            "history": history,
                        },
                        run_dir / "metrics.json",
                    )

                    if (not is_stage1) and args.phase == "health_check" and step == stop_step:
                        gate = evaluate_health_gate(args.variant, val_m, ginfo_eval, anchor_ok)
                        atomic_write_json(gate, run_dir / "health_gate.json")
                        print(f"[D13 HealthGate:{run_name}] PASSED={gate['passed']} | {gate['checks']}", flush=True)

                if is_ddp:
                    dist.barrier()
                acc_by_dom = {d: {k: 0.0 for k in acc_keys} for d in ("libero", "droid")}
                acc_n_by_dom = {"libero": 0, "droid": 0}
                t_win = time.monotonic()

        # Export frozen LIBERO (32, 768) chunk cache for unmodified 37.54M D2CompactPolicy
        if (not is_stage1) and is_main and (args.phase == "full") and (not args.skip_export):
            enc_eval, _ = load_d13_frozen_encoder(run_dir / "encoder_ema.pt", device=device)
            exp_info = export_frozen_chunk_cache(
                enc_eval,
                run_dir / "chunk_cache_32x768.pt",
                device,
                p4x4_cache_dir=args.libero_p4x4_dir,
                s4_cache_dir=args.libero_s4_dir,
            )
            m_path = run_dir / "metrics.json"
            if m_path.is_file():
                m_data = json.loads(m_path.read_text())
                m_data["export_info"] = exp_info
                atomic_write_json(m_data, m_path)
            for ms_step in args.export_milestones:
                ms_dir = run_dir / "milestones" / f"step_{int(ms_step):06d}"
                if (ms_dir / "encoder_ema.pt").is_file():
                    enc_ms, _ = load_d13_frozen_encoder(ms_dir / "encoder_ema.pt", device=device)
                    export_frozen_chunk_cache(
                        enc_ms,
                        ms_dir / "chunk_cache_32x768.pt",
                        device,
                        p4x4_cache_dir=args.libero_p4x4_dir,
                        s4_cache_dir=args.libero_s4_dir,
                    )
        if is_ddp:
            dist.barrier()
    finally:
        if prefetch_ex is not None:
            prefetch_ex.shutdown(wait=False)
        if pool is not None:
            pool.close()
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=str, required=True, choices=("stage1", "variant"))
    p.add_argument("--variant", type=str, default=None, choices=tuple(D13_VARIANT_SPECS.keys()))
    p.add_argument("--phase", type=str, default="full", choices=("health_check", "full"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--stage1-ckpt", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--libero-p4x4-dir", type=Path, default=LIBERO_P4X4_CACHE_DIR)
    p.add_argument("--libero-s4-dir", type=Path, default=LIBERO_S4_CACHE_DIR)
    p.add_argument("--droid-cache-dir", type=Path, default=None)
    p.add_argument("--libero-storage", type=str, default="auto", choices=("auto", "gpu", "ram", "mmap"))
    p.add_argument("--droid-storage", type=str, default="auto", choices=("auto", "gpu", "ram", "slab", "mmap"))
    p.add_argument("--droid-slab-gb", type=float, default=14.0)
    p.add_argument("--droid-slab-refresh-steps", type=int, default=256)
    p.add_argument("--droid-slab-device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--droid-max-train-eps", type=int, default=30_000)
    p.add_argument("--sampling-mode", type=str, default="balanced", choices=("balanced", "proportional"))
    p.add_argument("--p-libero", type=float, default=0.50)
    p.add_argument("--droid-chunk-mode", type=str, default="physical", choices=("physical", "view"))
    p.add_argument("--y-rms-mode", type=str, default="per_domain", choices=("per_domain", "shared", "auto"))
    p.add_argument("--y-rms-calib-batches", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=PRETRAIN_BATCH_SIZE)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--stage1-steps", type=int, default=None)
    p.add_argument("--stop-step", type=int, default=None)
    p.add_argument("--extend-steps", type=int, default=0)
    p.add_argument("--lr", type=float, default=PRETRAIN_LR)
    p.add_argument("--weight-decay", type=float, default=PRETRAIN_WEIGHT_DECAY)
    p.add_argument("--grad-clip", type=float, default=PRETRAIN_GRAD_CLIP)
    p.add_argument("--ema-decay", type=float, default=PRETRAIN_EMA_DECAY)
    p.add_argument("--log-every", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--val-clips", type=int, default=512)
    p.add_argument("--export-milestones", nargs="*", type=int, default=[16000])
    p.add_argument("--skip-export", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--nproc", type=int, default=1)
    return p.parse_args()


def main() -> None:
    ensure_dirs()
    args = parse_args()
    if args.stage == "variant":
        assert args.variant is not None, "--variant is required when --stage=variant"

    world_size = max(1, int(args.nproc))
    if world_size > 1:
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        assert n_gpus >= world_size, f"Requested nproc={world_size} > visible GPUs={n_gpus}"
        init_file = str(D13_LOG_DIR / f"d13_ddp_{os.getpid()}_{int(time.time())}.init")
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
