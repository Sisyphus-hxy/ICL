#!/usr/bin/env python3
"""D13.2 Unified Multi-Dataset Mixed-Batch Pretrainer (`0->4K` Stage 1 + `4K->32K` 5-Arm Matrix).

Stages:
  1. `--stage stage1`:
       Trains shared Mixed-Batch LAM bootstrap (`0 -> 4,000` steps, B=256 = 88 Chain + 40 Combo + 128 DROID).
       LR cosine schedule is initialized directly for the full 32,000-step budget (`warmup=1,600`).
       At step 4,000: freezes shared Anchor `E0` from EMA encoder, calibrates per-domain
       `target_y_rms_libero` & `target_y_rms_droid`, saves milestones `2K, 4K` and `stage1_4000.pt`.
  2. `--stage variant --variant d13_2_lam | d13_2_a | d13_2_b | d13_2_c | d13_2_d`:
       Strictly branches from the exact same `stage1_4000.pt` (shared weights, EMA, optimizer,
       LR schedule, frozen 4K E0, per-domain `target_y_rms`, and deterministic data sequence!).
       Runs `4,000 -> 32,000` steps:
         - `d13_2_lam`: Pure LAM (`w_lam=1.0`) to 32K.
         - `d13_2_a/b/c/d`: Exact D3 relative schedule (`w_lam: 1.0->0.1` over 4K-8K then 0.1;
           `w_reuse: 0.25->1.0`; `reuse_self_weight: 0.25->0.0`; `w_anchor` & `w_reg` linear warmup;
           Anchor grad calibration at `{4250, 5000, 8500}`).
       Saves milestones `{2K, 4K, 8K, 16K, 24K, 32K}`, `encoder_ema.pt`, `latest_full.pt`,
       `metrics.json`, `step_log.jsonl`, and exports LIBERO `chunk_cache_32x768.pt` with parity check.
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
from exp_d.d3.pretrain import export_frozen_chunk_cache

from exp_d.d13_2 import (
    ANCHOR_CALIB_STEPS,
    ANCHOR_GRAD_RATIO_TARGET,
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    D13_2_LOG_DIR,
    D13_2_VARIANT_SPECS,
    DEFAULT_SEED,
    DINO_TOP_K_CAM0,
    DINO_TOP_K_CAM1,
    DOMAIN_DROID,
    DOMAIN_LIBERO,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    LAMBDA_ANCHOR_INIT,
    LAMBDA_REG,
    LIBERO_P4X4_CACHE_DIR,
    LIBERO_S4_CACHE_DIR,
    MILESTONE_STEPS,
    MIXED_CHAIN_PER_BATCH,
    MIXED_COMBO_PER_BATCH,
    MIXED_DROID_PER_BATCH,
    MIXED_LIBERO_PER_BATCH,
    OP_DIM,
    PRETRAIN_BATCH_SIZE,
    PRETRAIN_EMA_DECAY,
    PRETRAIN_GRAD_CLIP,
    PRETRAIN_LR,
    PRETRAIN_WEIGHT_DECAY,
    STAGE1_END,
    STAGE2_END,
    STATE_DIM,
    STATIC_ALPHA,
    TOP_K_ACTIVE_CELLS,
    TOTAL_STEPS,
    WARMUP_STEPS,
    ensure_dirs,
    stage1_dir,
    variant_pretrain_dir,
)
from exp_d.d13_2.data import MixedBatchDataPool
from exp_d.d13_2.model import (
    D13_2MultiSourceModel,
    compute_active_cell_stats_from_mask,
    compute_router_coverage_stats,
    compute_token_geom_full,
    load_d13_2_frozen_encoder,
    save_d13_2_encoder_ema,
    sdpa_cudnn_context,
)


class MixedExposureTracker:
    """Tracks exact LIBERO (Chain + Combo) and DROID exposures & equivalent chunk epochs."""

    def __init__(
        self,
        *,
        n_libero_chunks: int,
        n_droid_chunks: int,
        n_chain_chunks: int,
        n_combo_chunks: int,
    ):
        self.n_libero_chunks = max(int(n_libero_chunks), 1)
        self.n_droid_chunks = max(int(n_droid_chunks), 1)
        self.n_chain_chunks = max(int(n_chain_chunks), 1)
        self.n_combo_chunks = max(int(n_combo_chunks), 1)
        self.total_steps = 0
        self.clips = {"libero": 0, "chain": 0, "combination": 0, "droid": 0}

    def record_mixed_step(self, chain_clips: int, combo_clips: int, droid_clips: int) -> None:
        self.total_steps += 1
        self.clips["chain"] += int(chain_clips)
        self.clips["combination"] += int(combo_clips)
        self.clips["libero"] += int(chain_clips) + int(combo_clips)
        self.clips["droid"] += int(droid_clips)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "total_steps": int(self.total_steps),
            "clips_libero": int(self.clips["libero"]),
            "clips_chain": int(self.clips["chain"]),
            "clips_combination": int(self.clips["combination"]),
            "clips_droid": int(self.clips["droid"]),
            "equiv_epochs_libero": round(self.clips["libero"] / self.n_libero_chunks, 3),
            "equiv_epochs_chain": round(self.clips["chain"] / self.n_chain_chunks, 3),
            "equiv_epochs_combination": round(self.clips["combination"] / self.n_combo_chunks, 3),
            "equiv_epochs_droid": round(self.clips["droid"] / self.n_droid_chunks, 3),
            "libero_vs_d3_16k_ratio": round(self.clips["libero"] / float(16_000 * 256), 4),
        }

    def state_dict(self) -> Dict[str, Any]:
        return {"total_steps": int(self.total_steps), "clips": dict(self.clips)}

    def load_state_dict(self, sd: Dict[str, Any]) -> None:
        self.total_steps = int(sd.get("total_steps", 0))
        for k, v in sd.get("clips", {}).items():
            self.clips[k] = int(v)


def _save_full_ckpt(
    raw_model: D13_2MultiSourceModel,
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
    raw_model: D13_2MultiSourceModel,
    trainable_params: List[nn.Parameter],
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    stage1_ckpt: Path,
    device: torch.device,
) -> Tuple[int, float, str, Dict[str, Any]]:
    """Branch identically from shared mixed Stage-1 4K checkpoint into LAM/A/B/C/D."""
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
    anchor_sha = module_sha256(raw_model.anchor_encoder)

    # Restore exact EMA shadow & AdamW momentum/variance for all shared non-reuse parameters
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
                    k: (
                        (v.detach().cpu().clone() if k == "step" else v.to(device=device))
                        if torch.is_tensor(v)
                        else v
                    )
                    for k, v in st.items()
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
    raw_model: D13_2MultiSourceModel,
    pool: MixedBatchDataPool,
    device: torch.device,
    *,
    batches_per_domain: int = 12,
    batch_size: int = PRETRAIN_BATCH_SIZE,
    seed: int = 13800,
) -> Dict[str, Any]:
    """Calibrate frozen 4K E0 Future Dynamic Target RMS separately for LIBERO and DROID."""
    rng = np.random.default_rng(seed)
    enc = raw_model.anchor_encoder
    enc.eval()
    rms_out: Dict[str, float] = {}
    for dom in ("libero", "droid"):
        sq_sum = 0.0
        n_el = 0.0
        for _ in range(int(batches_per_domain)):
            b = pool.sample_single_domain_batch(dom, rng, batch_size=batch_size)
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
def evaluate_d13_2_validation(
    raw_model: D13_2MultiSourceModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    mixed_val_pack: Dict[str, torch.Tensor],
    device: torch.device,
    *,
    seed: int = 13999,
) -> Dict[str, Any]:
    """Held-out validation on LIBERO Chain, LIBERO Combo, DROID, AND Mixed B=256 pools."""
    raw_model.eval()
    has_anchor = bool(raw_model.anchor_frozen_ready.item())
    per_split: Dict[str, Any] = {}
    zop_by_dom: Dict[str, List[torch.Tensor]] = {"libero": [], "droid": []}
    zctx_by_dom: Dict[str, List[torch.Tensor]] = {"libero": [], "droid": []}

    eval_keys = [k for k in ("libero_chain", "libero_combination", "droid") if k in val_packs]
    for split_k in eval_keys:
        dom_str = "libero" if split_k.startswith("libero") else "droid"
        dom_id = DOMAIN_LIBERO if dom_str == "libero" else DOMAIN_DROID
        pack = val_packs[split_k]
        cc = pack["clip_curr"].to(device).float()
        cf = pack["clip_fut"].to(device).float()
        cn = pack["clip_neg"].to(device).float()
        N = int(cc.shape[0])

        zctx_l, zop_l, tgt_l = [], [], []
        y_raw_l, y_norm_l = [], []
        lam_tot_l, lam_fut_l, lam_nce_l = [], [], []
        gate_l, top_l, istop_l, snorm_l = [], [], [], []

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

            if (e - s) >= 8:
                with sdpa_cudnn_context(device.type == "cuda"):
                    l_lam, ls = raw_model.compute_lam_loss(
                        b_t, cc[s:e], None, cf[s:e], None, cn[s:e], None, n_rev=min(32, e - s)
                    )
                lam_tot_l.append(float(l_lam.item()))
                lam_fut_l.append(float(ls["lam_future"].item()))
                lam_nce_l.append(float(ls["lam_end_nce"].item()))

            if has_anchor:
                dom_vec = torch.full((e - s,), dom_id, device=device, dtype=torch.long)
                anc_b = raw_model.encode_e38b_anchor_signals_mixed(
                    cc[s:e], None, cf[s:e], None, domain_ids=dom_vec
                )
                tgt_b = anc_b["tgt_reuse"]
                tgt_l.append(tgt_b)
                y_raw_l.append(float(anc_b["y_raw_rms"].item()))
                y_norm_l.append(float(anc_b["y_norm_rms"].item()))
                if raw_model.active_cell_reuse:
                    gb, tb, itb, snb = raw_model.compute_saliency_and_cells(cc[s:e], tgt_b)
                    gate_l.append(gb); top_l.append(tb); istop_l.append(itb); snorm_l.append(snb)

        Z_ctx = torch.cat(zctx_l, dim=0)
        Z_op = torch.cat(zop_l, dim=0)
        zop_by_dom[dom_str].append(Z_op)
        zctx_by_dom[dom_str].append(Z_ctx)

        sp_stat: Dict[str, Any] = {
            "domain": dom_str,
            "n_clips": N,
            "z_op": compute_token_geom_full(Z_op),
            "z_ctx": compute_token_geom_full(Z_ctx),
            "lam_loss": round(float(np.mean(lam_tot_l)), 5) if lam_tot_l else 0.0,
            "lam_future_loss": round(float(np.mean(lam_fut_l)), 5) if lam_fut_l else 0.0,
            "lam_end_nce": round(float(np.mean(lam_nce_l)), 5) if lam_nce_l else 0.0,
        }
        if has_anchor:
            sp_stat["y_raw_rms"] = round(float(np.mean(y_raw_l)), 5)
            sp_stat["y_norm_rms"] = round(float(np.mean(y_norm_l)), 5)
            if gate_l:
                G_all = torch.cat(gate_l, dim=0)
                T_all = torch.cat(top_l, dim=0)
                IT_all = torch.cat(istop_l, dim=0)
                SN_all = torch.cat(snorm_l, dim=0)
                sp_stat["active_cell_dist"] = compute_active_cell_stats_from_mask(G_all, T_all, IT_all, SN_all)
                z_op_g = Z_op * G_all.unsqueeze(-1)
                sp_stat["z_op_gated"] = compute_token_geom_full(z_op_g)
                ng = z_op_g.norm(dim=-1)
                sp_stat["exported_z_op_bot24_over_top8"] = round(
                    float(ng[~IT_all].mean().item() / max(float(ng[IT_all].mean().item()), 1e-8)), 4
                )
        per_split[split_k] = sp_stat

    # Mixed B=256 (128 LIBERO + 128 DROID) Reuse & Cross-Domain Routing Evaluation
    mixed_reuse: Dict[str, Any] = {}
    if has_anchor and raw_model.active_cell_reuse:
        rng = np.random.default_rng(seed)
        cc_m = mixed_val_pack["clip_curr"].to(device).float()
        cf_m = mixed_val_pack["clip_fut"].to(device).float()
        ep_m = mixed_val_pack["ep_ids"].to(device)
        dom_m = mixed_val_pack["domain_ids"].to(device)
        N_m = int(cc_m.shape[0])

        # Evaluate in chunks of 256 (exact training candidate pool size: 128 LIBERO + 128 DROID!)
        mb_size = min(PRETRAIN_BATCH_SIZE, N_m)
        mb_stats: List[Dict[str, float]] = []
        for s in range(0, N_m - mb_size + 1, mb_size):
            e = s + mb_size
            amp_ctx = (
                torch.autocast(device_type=device.type, dtype=torch.bfloat16)
                if device.type == "cuda"
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with amp_ctx:
                b_t = raw_model.encode_local_behavior(cc_m[s:e])
            z_op_b = raw_model.extract_z_op(b_t).float()
            anc_b = raw_model.encode_e38b_anchor_signals_mixed(
                cc_m[s:e], None, cf_m[s:e], None, domain_ids=dom_m[s:e]
            )
            ctx_b = anc_b["ctx_reuse"]
            tgt_b = anc_b["tgt_reuse"]
            gate_b, top_b, _, _ = raw_model.compute_saliency_and_cells(cc_m[s:e], tgt_b)

            B_s, K_act = top_b.shape
            zr = (z_op_b * gate_b.unsqueeze(-1)).gather(
                1, top_b[..., None].expand(B_s, K_act, OP_DIM)
            ).reshape(B_s * K_act, OP_DIM)
            ctx_c = ctx_b.gather(1, top_b[..., None].expand(B_s, K_act, OP_DIM)).reshape(B_s * K_act, OP_DIM)
            tgt_c = tgt_b.gather(1, top_b[..., None].expand(B_s, K_act, OP_DIM)).reshape(B_s * K_act, OP_DIM)
            cell_c = top_b.reshape(B_s * K_act)
            ep_c = ep_m[s:e, None].expand(B_s, K_act).reshape(B_s * K_act)
            dom_c = dom_m[s:e, None].expand(B_s, K_act).reshape(B_s * K_act)

            W, _, valid, _, top1_idx, topk_idx = raw_model.reuse_module.compute_relation_weights(
                zr, zr, cell_c, cell_c, ep_c, ep_c,
                domain_query=dom_c, domain_donor=dom_c,
                routing_scope=raw_model.routing_scope,
                return_topk_idx=True,
            )
            same_ep = int((ep_c == ep_c[top1_idx]).sum().item())
            assert same_ep == 0, f"Same-trajectory match in mixed val: {same_ep}"

            z_soft = W @ zr
            # Random valid donor baseline (uniform over valid mask per query, K=16 average)
            rand_scores = torch.from_numpy(rng.random(W.shape, dtype=np.float32)).to(device)
            rand_scores = rand_scores.masked_fill(~valid, -1e9)
            _, rand_k = torch.topk(rand_scores, k=min(CELL_TOP_K_DONORS, int(valid.sum(dim=-1).min().item())), dim=-1)
            W_rand = torch.zeros_like(W).scatter_(1, rand_k, 1.0 / float(rand_k.shape[1]))
            z_rand = W_rand @ zr

            pred_soft = raw_model.reuse_module.forward_pred(ctx_c, z_soft, cell_c, None)
            pred_rand = raw_model.reuse_module.forward_pred(ctx_c, z_rand, cell_c, None)
            pred_null = raw_model.reuse_module.forward_pred(ctx_c, torch.zeros_like(zr), cell_c, None)

            l_soft_v = raw_model.reuse_module.per_cell_pred_loss(pred_soft, tgt_c)
            l_rand_v = raw_model.reuse_module.per_cell_pred_loss(pred_rand, tgt_c)
            l_null_v = raw_model.reuse_module.per_cell_pred_loss(pred_null, tgt_c)

            m_l = dom_c == DOMAIN_LIBERO
            m_d = dom_c == DOMAIN_DROID
            tv_all = (tgt_c - tgt_c.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            tv_l = (tgt_c[m_l] - tgt_c[m_l].mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            tv_d = (tgt_c[m_d] - tgt_c[m_d].mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)

            dg_is_d = (dom_c == DOMAIN_DROID).float()
            dg_is_l = (dom_c == DOMAIN_LIBERO).float()
            topk_dom = dom_c[topk_idx]
            cov = compute_router_coverage_stats(W)

            w_ld = float((W[m_l] * dg_is_d[None, :]).sum(dim=-1).mean().item())
            w_dl = float((W[m_d] * dg_is_l[None, :]).sum(dim=-1).mean().item())
            if raw_model.routing_scope == "same_domain":
                assert w_ld < 1e-6 and w_dl < 1e-6, (
                    f"Cross-domain leak in same_domain model! w_LD={w_ld}, w_DL={w_dl}"
                )

            mb_stats.append({
                "mean_soft_r2": float(1.0 - (pred_soft - tgt_c).square().mean().item() / tv_all.item()),
                "libero_soft_r2": float(1.0 - (pred_soft[m_l] - tgt_c[m_l]).square().mean().item() / tv_l.item()),
                "droid_soft_r2": float(1.0 - (pred_soft[m_d] - tgt_c[m_d]).square().mean().item() / tv_d.item()),
                "mean_gain_null": float((l_null_v - l_soft_v).mean().item()),
                "libero_gain_null": float((l_null_v[m_l] - l_soft_v[m_l]).mean().item()),
                "droid_gain_null": float((l_null_v[m_d] - l_soft_v[m_d]).mean().item()),
                "mean_gain_rand": float((l_rand_v - l_soft_v).mean().item()),
                "libero_gain_rand": float((l_rand_v[m_l] - l_soft_v[m_l]).mean().item()),
                "droid_gain_rand": float((l_rand_v[m_d] - l_soft_v[m_d]).mean().item()),
                "pos_gain_null_frac": float((l_soft_v < l_null_v).float().mean().item()),
                "pos_gain_rand_frac": float((l_soft_v < l_rand_v).float().mean().item()),
                "w_L_from_D": w_ld,
                "w_D_from_L": w_dl,
                "topk_L_from_D": float((topk_dom[m_l] == DOMAIN_DROID).float().mean().item()),
                "topk_D_from_L": float((topk_dom[m_d] == DOMAIN_LIBERO).float().mean().item()),
                "top1_L_from_D": float((dom_c[top1_idx[m_l]] == DOMAIN_DROID).float().mean().item()),
                "top1_D_from_L": float((dom_c[top1_idx[m_d]] == DOMAIN_LIBERO).float().mean().item()),
                "cross_pos_top1_frac": float(((cell_c % 16) != (cell_c[top1_idx] % 16)).float().mean().item()),
                "same_cam_top1_frac": float(((cell_c // 16) == (cell_c[top1_idx] // 16)).float().mean().item()),
                "active_donor_frac": cov["active_donor_frac"],
                "eff_donor_pool_frac": cov["eff_donor_pool_frac"],
                "donor_col_gini": cov["donor_col_gini"],
            })

        if mb_stats:
            keys = list(mb_stats[0].keys())
            mixed_reuse = {k: round(float(np.mean([d[k] for d in mb_stats])), 5) for k in keys}
            mixed_reuse["n_minibatches"] = len(mb_stats)
            mixed_reuse["pool_clips_per_mb"] = mb_size

    all_zop = [t for lst in zop_by_dom.values() for t in lst]
    all_zctx = [t for lst in zctx_by_dom.values() for t in lst]
    out: Dict[str, Any] = {
        "per_split": per_split,
        "pooled_z_op": compute_token_geom_full(torch.cat(all_zop, dim=0)),
        "pooled_z_ctx": compute_token_geom_full(torch.cat(all_zctx, dim=0)),
        "libero_z_op": compute_token_geom_full(torch.cat(zop_by_dom["libero"], dim=0)),
        "droid_z_op": compute_token_geom_full(torch.cat(zop_by_dom["droid"], dim=0)),
        "lam_val": {
            "libero_lam_loss": round(
                float(np.mean([per_split[k]["lam_loss"] for k in eval_keys if k.startswith("libero")])), 5
            ),
            "droid_lam_loss": per_split["droid"]["lam_loss"] if "droid" in per_split else None,
            "mean_lam_loss": round(float(np.mean([per_split[k]["lam_loss"] for k in eval_keys])), 5),
        },
        "mixed_reuse": mixed_reuse,
    }
    return out


def _measure_mixed_grad_audit_and_calib(
    raw_model: D13_2MultiSourceModel,
    pool: MixedBatchDataPool,
    sched: Any,
    device: torch.device,
    *,
    seed: int = 13555,
    calibrate_anchor: bool = False,
    target_anchor_ratio: float = ANCHOR_GRAD_RATIO_TARGET,
    min_lambda: float = 0.05,
    max_lambda: float = 4.0,
) -> Tuple[Optional[float], Dict[str, Any]]:
    """Measure per-domain & mixed encoder grad norms, cos(g_L, g_D), and optional Anchor grad calibration."""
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

    info: Dict[str, Any] = {}
    lam_new: Optional[float] = None

    # 1. Mixed-batch Anchor calibration (exact D3 formula on actual mixed training batch!)
    if calibrate_anchor and sched.reuse_active and raw_model.active_cell_reuse:
        bm = pool.sample_mixed_batch(rng, rank=0, world_size=1)
        out_m = raw_model(
            clip_curr=bm["clip_curr"].to(device, non_blocking=True).float(),
            pad_curr=None,
            clip_fut=bm["clip_fut"].to(device, non_blocking=True).float(),
            pad_fut=None,
            clip_neg=bm["clip_neg"].to(device, non_blocking=True).float(),
            pad_neg=None,
            ep_local=bm["ep_ids"].to(device, non_blocking=True),
            domain_local=bm["domain_ids"].to(device, non_blocking=True),
            task_local_diag=bm["task_ids_diag"].to(device, non_blocking=True),
            w_lam=0.0,
            w_reuse=sched.w_reuse,
            reuse_active=True,
            reuse_self_weight=sched.reuse_self_weight,
            w_anchor=1.0,
            w_reg=0.0,
            use_ddp_gather=False,
        )
        g_reu = _flat(out_m["weighted_reu"], retain=True)
        g_anc = _flat(out_m["raw_anc"], retain=False)
        nr = float(g_reu.norm().item())
        na = float(g_anc.norm().item())
        if na > 1e-8 and nr > 1e-8:
            lam_new = float(np.clip(target_anchor_ratio * nr / na, min_lambda, max_lambda))
        else:
            lam_new = float(LAMBDA_ANCHOR_INIT)
        info["grad_norm_reuse_mixed"] = round(nr, 5)
        info["grad_norm_anchor_raw_mixed"] = round(na, 5)
        info["calibrated_lambda_anchor"] = round(lam_new, 5)
        raw_model.zero_grad(set_to_none=True)

    # 2. Per-domain gradient ratio & cosine audit (using single-domain batches of B=128)
    dom_vecs: Dict[str, torch.Tensor] = {}
    for dom in ("libero", "droid"):
        b = pool.sample_single_domain_batch(dom, rng, batch_size=MIXED_LIBERO_PER_BATCH)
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
            domain=dom,
            w_lam=sched.w_lam,
            w_reuse=sched.w_reuse if raw_model.active_cell_reuse else 0.0,
            reuse_active=bool(sched.reuse_active and raw_model.active_cell_reuse),
            reuse_self_weight=sched.reuse_self_weight,
            w_anchor=sched.w_anchor if raw_model.active_cell_reuse else 0.0,
            w_reg=sched.w_reg if raw_model.active_cell_reuse else 0.0,
            use_ddp_gather=False,
        )
        g_tot = _flat(out["total_loss"], retain=False)
        dom_vecs[dom] = g_tot
        info[f"grad_norm_total_{dom}"] = round(float(g_tot.norm().item()), 5)
        raw_model.zero_grad(set_to_none=True)

    n_lib = max(float(dom_vecs["libero"].norm().item()), 1e-12)
    n_dro = max(float(dom_vecs["droid"].norm().item()), 1e-12)
    cos_ld = float(F.cosine_similarity(dom_vecs["libero"].unsqueeze(0), dom_vecs["droid"].unsqueeze(0)).item())
    info["grad_ratio_droid_over_libero"] = round(n_dro / n_lib, 4)
    info["grad_cos_libero_droid"] = round(cos_ld, 4)
    return lam_new, info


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

    pool: Optional[MixedBatchDataPool] = None
    prefetch_ex: Optional[ThreadPoolExecutor] = None
    try:
        is_stage1 = args.stage == "stage1"
        if is_stage1:
            run_name = "stage1_shared"
            reuse_enabled = False
            active_cell_reuse = True  # Same parameter template for clean branching
            routing_scope = "global"
            saliency_mode = "e0_native"
            run_dir = Path(args.output_dir) if args.output_dir else stage1_dir(args.seed)
            stop_step = int(args.stage1_steps)
            slab_seed = 13100
        else:
            spec = D13_2_VARIANT_SPECS[args.variant]
            run_name = str(args.variant)
            reuse_enabled = bool(spec["reuse_active"])
            active_cell_reuse = bool(spec["active_cell_reuse"])
            routing_scope = str(spec["routing_scope"])
            saliency_mode = str(spec["saliency_mode"])
            run_dir = Path(args.output_dir) if args.output_dir else variant_pretrain_dir(args.variant, args.seed)
            stop_step = int(args.stop_step) if args.stop_step is not None else int(args.total_steps)
            # Identical slab seed across ALL 5 variants after step 4,000!
            slab_seed = 13100 + int(args.stage1_steps)

        if is_main:
            run_dir.mkdir(parents=True, exist_ok=True)
        if is_ddp:
            dist.barrier()
        if device.type == "cuda":
            torch.cuda.set_device(device)
            torch.cuda.init()
            free_gib, tot_gib = [x / (1024 ** 3) for x in torch.cuda.mem_get_info(device)]
            if is_main:
                print(f"[D13.2 GPU] device={device} free={free_gib:.1f} GiB / total={tot_gib:.1f} GiB", flush=True)
            if args.libero_storage == "auto":
                args.libero_storage = "gpu" if free_gib >= 68.0 else "ram"
            if args.droid_slab_device == "auto":
                need_after_lib = (50.0 if args.libero_storage == "gpu" else 0.0) + (float(args.droid_slab_gb) / 1.07374) + 18.0
                args.droid_slab_device = "cuda" if free_gib >= need_after_lib else "cpu"

        pool = MixedBatchDataPool(
            libero_p4x4_dir=args.libero_p4x4_dir,
            libero_s4_dir=args.libero_s4_dir,
            droid_cache_dir=args.droid_cache_dir,
            libero_storage=args.libero_storage,
            droid_storage=args.droid_storage,
            device=device,
            droid_slab_gb=args.droid_slab_gb,
            droid_slab_refresh_steps=args.droid_slab_refresh_steps,
            droid_slab_device=args.droid_slab_device,
            droid_slab_seed=slab_seed,
            droid_max_train_eps=args.droid_max_train_eps,
            val_clips_per_split=args.val_clips,
        )
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        mixed_val_pack = pool.build_mixed_val_pack(n_per_domain=min(512, args.val_clips))

        total_steps = int(args.total_steps)
        stage1_end = int(args.stage1_steps)
        stage2_end = int(args.stage2_end)
        warmup_steps = max(1, int(round(0.05 * total_steps)))

        t_start = time.monotonic()
        seed_everything(args.seed)
        raw_model = D13_2MultiSourceModel(
            active_cell_reuse=active_cell_reuse,
            routing_scope=routing_scope,
            saliency_mode=saliency_mode,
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

        exposure = MixedExposureTracker(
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
        resumed_rng_state = None
        variant_steps_done = 0

        latest_ckpt = run_dir / "latest_full.pt"
        if latest_ckpt.is_file() and (not args.no_resume):
            pl = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
            raw_model.load_state_dict(pl["model"], strict=True)
            ema.load_state_dict(pl["ema"])
            ema.to(device)
            optimizer.load_state_dict(pl["optimizer"])
            lr_scheduler.load_state_dict(pl["lr_scheduler"])
            start_step = int(pl["step"])
            extra = pl.get("extra_state", {})
            lambda_anchor_calib = float(extra.get("lambda_anchor_calib", LAMBDA_ANCHOR_INIT))
            if "exposure" in extra:
                exposure.load_state_dict(extra["exposure"])
            resumed_rng_state = extra.get("data_rng_state")
            variant_steps_done = int(extra.get("variant_steps_done", max(0, start_step - (0 if is_stage1 else stage1_end))))
            if variant_steps_done > 0:
                pool.droid.fast_forward_rotations(variant_steps_done)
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
                print(
                    f"[D13.2:{run_name}] Resumed cleanly from {latest_ckpt} @ step={start_step}/{stop_step}",
                    flush=True,
                )
        elif not is_stage1:
            s1_path = (
                Path(args.stage1_ckpt)
                if args.stage1_ckpt
                else (stage1_dir(args.seed) / f"stage1_{stage1_end}.pt")
            )
            start_step, lambda_anchor_calib, anchor_sha, extra = _load_stage1_into_variant(
                raw_model, trainable_params, ema, optimizer, lr_scheduler, s1_path, device
            )
            if "exposure" in extra:
                exposure.load_state_dict(extra["exposure"])
            # Symlink Stage 1 milestones (2K, 4K) into variant milestones dir for completeness
            if is_main:
                for ms_s1 in (2000, stage1_end):
                    src_ms = stage1_dir(args.seed) / "milestones" / f"step_{ms_s1:06d}"
                    dst_ms = run_dir / "milestones" / f"step_{ms_s1:06d}"
                    if src_ms.is_dir() and not dst_ms.exists():
                        dst_ms.parent.mkdir(parents=True, exist_ok=True)
                        os.symlink(src_ms, dst_ms)

        # Deterministic RNG: identical across ALL 5 variants for steps 4K..32K!
        seed_everything(args.seed + 2000 + rank)
        data_rng = np.random.default_rng(args.seed + (10000 if is_stage1 else 20000))
        if resumed_rng_state is not None:
            data_rng.bit_generator.state = resumed_rng_state

        model_mod: nn.Module = (
            DDP(raw_model, device_ids=[rank], output_device=rank, find_unused_parameters=True)
            if is_ddp
            else raw_model
        )

        enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
        tot_train_n = sum(p.numel() for p in trainable_params)
        config: Dict[str, Any] = {
            "experiment": "d13_2_unified_cross_domain_reuse",
            "run_name": run_name,
            "stage": str(args.stage),
            "variant": None if is_stage1 else str(args.variant),
            "batch_mode": "mixed",
            "batch_composition": {
                "libero_chain": MIXED_CHAIN_PER_BATCH,
                "libero_combination": MIXED_COMBO_PER_BATCH,
                "droid": MIXED_DROID_PER_BATCH,
                "global_total": PRETRAIN_BATCH_SIZE,
            },
            "reuse_active": reuse_enabled,
            "active_cell_reuse": active_cell_reuse if not is_stage1 else False,
            "stage1_model_active_cell": active_cell_reuse,
            "routing_scope": routing_scope if not is_stage1 else "none",
            "saliency_mode": saliency_mode if not is_stage1 else "none",
            "dino_top_k_cam0": DINO_TOP_K_CAM0,
            "dino_top_k_cam1": DINO_TOP_K_CAM1,
            "top_k_active_cells": TOP_K_ACTIVE_CELLS,
            "top_k_donors": CELL_TOP_K_DONORS,
            "bg_floor_export": BG_SALIENCY_FLOOR,
            "y_rms_mode": "per_domain",
            "use_per_domain_y_rms": bool(raw_model.use_per_domain_y_rms.item()),
            "target_y_rms_libero": round(float(raw_model.target_y_rms_libero.item()), 6),
            "target_y_rms_droid": round(float(raw_model.target_y_rms_droid.item()), 6),
            "target_y_rms": round(float(raw_model.target_y_rms.item()), 6),
            "anchor_e0_sha256": anchor_sha,
            "seed": int(args.seed),
            "start_step": start_step,
            "stop_step": stop_step,
            "total_steps": total_steps,
            "stage1_end": stage1_end,
            "stage2_end": stage2_end,
            "warmup_steps": warmup_steps,
            "anchor_calib_steps": list(ANCHOR_CALIB_STEPS),
            "milestone_steps": list(MILESTONE_STEPS),
            "encoder_params": int(enc_params_n),
            "total_trainable_params": int(tot_train_n),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "ema_decay": float(args.ema_decay),
            "grad_clip": float(args.grad_clip),
            "libero_storage": pool.libero.storage,
            "droid_storage": pool.droid.storage,
            "droid_slab_device": pool.droid.slab_device,
            "droid_train_ids_sha256": pool.droid_index.split_stats("train").get("phys_ids_sha256"),
            "world_size": world_size,
            "device_name": f"{world_size}x {torch.cuda.get_device_name(device)}" if device.type == "cuda" else "cpu",
        }
        if is_main:
            atomic_write_json(config, run_dir / "config.json")
            print(
                f"[D13.2:{run_name}/s{args.seed}] enc={enc_params_n/1e6:.2f}M tot={tot_train_n/1e6:.2f}M | "
                f"steps {start_step}->{stop_step}/{total_steps} | routing={config['routing_scope']} "
                f"saliency={config['saliency_mode']} | E0={anchor_sha or 'pending'} | "
                f"storage=(lib:{pool.libero.storage}, dro:{pool.droid.storage}/{pool.droid.slab_device})",
                flush=True,
            )

        eval_every = int(args.eval_every)
        log_every = int(args.log_every)
        milestone_steps = {int(s) for s in MILESTONE_STEPS if s <= stop_step}
        eval_steps = {stop_step}
        for st in range(eval_every, stop_step + 1, eval_every):
            if st > start_step:
                eval_steps.add(st)
        eval_steps |= {s for s in milestone_steps if start_step < s <= stop_step}
        calib_steps = set(ANCHOR_CALIB_STEPS) if (not is_stage1 and reuse_enabled) else set()

        use_bg_prefetch = not (
            pool.libero.storage == "gpu"
            and (pool.droid.storage == "gpu" or (pool.droid.storage == "slab" and pool.droid.slab_device == "cuda"))
        )

        def _fetch_mixed() -> Dict[str, Any]:
            b = pool.sample_mixed_batch(data_rng, rank=rank, world_size=world_size)
            if device.type == "cuda" and use_bg_prefetch:
                for k in ("clip_curr", "clip_fut", "clip_neg", "ep_ids", "task_ids_diag", "domain_ids", "source_ids"):
                    if torch.is_tensor(b[k]) and b[k].device.type == "cpu":
                        b[k] = b[k].pin_memory()
            return b

        prefetch_ex = ThreadPoolExecutor(max_workers=1) if use_bg_prefetch else None
        next_fut = (
            prefetch_ex.submit(_fetch_mixed)
            if (prefetch_ex is not None and start_step < stop_step)
            else None
        )

        acc_keys = (
            "tot", "lam", "reu", "anc", "reg", "grad_norm_enc",
            "L_r2", "D_r2", "L_gain", "D_gain", "w_LD", "w_DL", "cam0_L", "cam0_D",
        )
        acc = {k: 0.0 for k in acc_keys}
        acc_n = 0
        t_win = time.monotonic()
        step_log_path = run_dir / "step_log.jsonl"

        for step in range(start_step + 1, stop_step + 1):
            if use_bg_prefetch:
                assert next_fut is not None and prefetch_ex is not None
                batch = next_fut.result()
                if step < stop_step:
                    next_fut = prefetch_ex.submit(_fetch_mixed)
            else:
                batch = _fetch_mixed()
            variant_steps_done += 1

            exposure.record_mixed_step(
                batch["chain_clips"], batch["combo_clips"], batch["droid_clips"]
            )

            sched = get_e37_schedule(
                step,
                mode="lam_reuse" if reuse_enabled else "lam_only",
                stage1_end=stage1_end,
                stage2_end=stage2_end,
                lambda_anchor=lambda_anchor_calib,
                lambda_reg=LAMBDA_REG,
                lambda_metric=0.0,
            )

            if step in calib_steps and sched.reuse_active:
                if is_main:
                    lam_new, ginfo = _measure_mixed_grad_audit_and_calib(
                        raw_model, pool, sched, device, seed=13555 + step, calibrate_anchor=True
                    )
                    ginfo["step"] = step
                    ginfo["event"] = "anchor_calib"
                    grad_history.append(ginfo)
                    print(
                        f"[D13.2:{run_name}] GradCalib @step={step}: "
                        f"reu_g={ginfo.get('grad_norm_reuse_mixed', 0):.4f} "
                        f"anc_g={ginfo.get('grad_norm_anchor_raw_mixed', 0):.4f} "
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
                    stage1_end=stage1_end,
                    stage2_end=stage2_end,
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
                domain_local=batch["domain_ids"].to(device, non_blocking=True),
                task_local_diag=batch["task_ids_diag"].to(device, non_blocking=True),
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

            # Compute encoder gradient norm before clipping
            enc_grad_sq = 0.0
            for p in raw_model.local_encoder.parameters():
                if p.grad is not None:
                    enc_grad_sq += float(p.grad.detach().float().square().sum().item())
            enc_grad_norm = math.sqrt(enc_grad_sq)

            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            optimizer.step()
            lr_scheduler.step()
            ema.step(trainable_params)
            raw_model.update_internal_ema(decay=0.996)

            rs = out["reu_stats"]
            dd = out["domain_diag"]
            acc["tot"] += float(loss.detach().item())
            acc["lam"] += float(out["raw_lam"].detach().item())
            acc["reu"] += float(out["raw_reu"].detach().item())
            acc["anc"] += float(out["raw_anc"].detach().item())
            acc["reg"] += float(out["raw_reg"].detach().item())
            acc["grad_norm_enc"] += enc_grad_norm
            acc["L_r2"] += float(rs["libero_reuse_r2"].item())
            acc["D_r2"] += float(rs["droid_reuse_r2"].item())
            acc["L_gain"] += float(rs["libero_reuse_gain"].item())
            acc["D_gain"] += float(rs["droid_reuse_gain"].item())
            acc["w_LD"] += float(rs["w_L_from_D"].item())
            acc["w_DL"] += float(rs["w_D_from_L"].item())
            acc["cam0_L"] += float(dd.get("active_cam0_frac_libero", 0.0))
            acc["cam0_D"] += float(dd.get("active_cam0_frac_droid", 0.0))
            acc_n += 1

            if is_main and (step % log_every == 0) and (step not in eval_steps):
                dt = max(time.monotonic() - t_win, 1e-6)
                ips = acc_n / dt
                avg = {k: acc[k] / max(acc_n, 1) for k in acc_keys}
                lr_cur = lr_scheduler.get_last_lr()[0]
                exp_s = exposure.snapshot()
                print(
                    f"[D13.2:{run_name}] step={step}/{stop_step} ({ips:.2f} it/s) "
                    f"tot={avg['tot']:.3f} lam={avg['lam']:.3f} reu={avg['reu']:.3f} anc={avg['anc']:.3f} "
                    f"gEnc={avg['grad_norm_enc']:.3f} | "
                    f"r2(L={avg['L_r2']:.3f},D={avg['D_r2']:.3f}) "
                    f"xDomW(LD={avg['w_LD']*100:.1f}%,DL={avg['w_DL']*100:.1f}%) "
                    f"cam0(L={avg['cam0_L']*100:.0f}%,D={avg['cam0_D']*100:.0f}%) "
                    f"lr={lr_cur:.2e}",
                    flush=True,
                )
                with open(step_log_path, "a") as f_sl:
                    f_sl.write(json.dumps({
                        "step": step,
                        "lr": lr_cur,
                        "it_per_sec": round(ips, 2),
                        "w_lam": round(sched.w_lam, 4),
                        "w_reuse": round(sched.w_reuse if reuse_enabled else 0.0, 4),
                        "w_anchor": round(sched.w_anchor if reuse_enabled else 0.0, 4),
                        **{k: round(v, 5) for k, v in avg.items()},
                        "ep_libero": exp_s["equiv_epochs_libero"],
                        "ep_droid": exp_s["equiv_epochs_droid"],
                    }) + "\n")

            if step in eval_steps:
                if is_ddp:
                    dist.barrier()
                if is_main:
                    ips = acc_n / max(time.monotonic() - t_win, 1e-6)
                    _, ginfo_eval = _measure_mixed_grad_audit_and_calib(
                        raw_model, pool, sched, device, seed=13777 + step, calibrate_anchor=False
                    )
                    ginfo_eval["step"] = step
                    ginfo_eval["event"] = "periodic_eval"
                    grad_history.append(ginfo_eval)

                    backup = [p.detach().clone() for p in trainable_params]
                    ema.copy_to(trainable_params)

                    # Freeze shared 4K Anchor E0 + calibrate per-domain target_y_rms at Stage-1 end
                    if is_stage1 and step == stop_step:
                        ema_enc_sd = {
                            k: v.detach().clone() for k, v in raw_model.local_encoder.state_dict().items()
                        }
                        anchor_sha = raw_model.freeze_anchor_from_encoder(ema_enc_sd)
                        y_info = calibrate_per_domain_target_y_rms(
                            raw_model, pool, device, batches_per_domain=args.y_rms_calib_batches
                        )
                        config["anchor_e0_sha256"] = anchor_sha
                        config.update(y_info)
                        atomic_write_json(config, run_dir / "config.json")
                        print(
                            f"[D13.2:stage1] Froze shared 4K Anchor E0 sha={anchor_sha} | {y_info}",
                            flush=True,
                        )

                    val_m = evaluate_d13_2_validation(raw_model, pool.val_packs, mixed_val_pack, device)
                    peak_gb = (
                        torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
                    )
                    exp_snap = exposure.snapshot()
                    lr_cur = lr_scheduler.get_last_lr()[0]
                    rec_h = {
                        "step": step,
                        "stage": sched.stage,
                        "lr": lr_cur,
                        "ema_decay": float(ema.decay),
                        "elapsed_sec": round(time.monotonic() - t_start, 1),
                        "it_per_sec": round(ips, 2),
                        "peak_vram_gib": round(peak_gb, 2),
                        "train_avg": {k: round(acc[k] / max(acc_n, 1), 5) for k in acc_keys},
                        "grad_audit": ginfo_eval,
                        "exposure": exp_snap,
                        "coverage": {
                            "libero": pool.libero.coverage_stats(),
                            "droid": pool.droid.coverage_stats(),
                        },
                        "lambda_anchor_calib": round(lambda_anchor_calib, 5),
                        "val": val_m,
                    }
                    history.append(rec_h)

                    gop = val_m["pooled_z_op"]
                    mr = val_m["mixed_reuse"]
                    r_str = ""
                    if mr:
                        r_str = (
                            f" | ReuR2(L={mr['libero_soft_r2']:.3f},D={mr['droid_soft_r2']:.3f}) "
                            f"GainNull(L={mr['libero_gain_null']:+.4f},D={mr['droid_gain_null']:+.4f}) "
                            f"xDomW(LD={mr['w_L_from_D']*100:.1f}%,DL={mr['w_D_from_L']*100:.1f}%)"
                        )
                    print(
                        f"[D13.2 Val:{run_name}] step={step}/{stop_step} ({ips:.2f} it/s) "
                        f"z_op(EV={gop['ev_erank_tok']}, SV={gop['sv_erank_tok']}, std={gop['std_mean']}, aniso={gop['aniso']}) "
                        f"grad_D/L={ginfo_eval['grad_ratio_droid_over_libero']:.2f} "
                        f"cos_LD={ginfo_eval['grad_cos_libero_droid']:+.2f}{r_str} VRAM={peak_gb:.1f}GiB",
                        flush=True,
                    )

                    if step == stop_step:
                        save_d13_2_encoder_ema(raw_model, config, step, val_m, run_dir / "encoder_ema.pt")
                    if step in milestone_steps:
                        ms_dir = run_dir / "milestones" / f"step_{step:06d}"
                        ms_dir.mkdir(parents=True, exist_ok=True)
                        save_d13_2_encoder_ema(raw_model, config, step, val_m, ms_dir / "encoder_ema.pt")

                    for p, b in zip(trainable_params, backup):
                        p.data.copy_(b)

                    extra_save = {
                        "lambda_anchor_calib": lambda_anchor_calib,
                        "exposure": exposure.state_dict(),
                        "data_rng_state": data_rng.bit_generator.state,
                        "variant_steps_done": int(variant_steps_done),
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

                    if not is_stage1:
                        cur_sha = module_sha256(raw_model.anchor_encoder)
                        assert cur_sha == anchor_sha, f"Anchor E0 drifted! {cur_sha} != {anchor_sha}"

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

        # Export frozen LIBERO (32, 768) chunk cache using D13_2FrozenBehaviorEncoder (matches saliency_mode!)
        if (not is_stage1) and is_main and (not args.skip_export):
            out_cc = run_dir / "chunk_cache_32x768.pt"
            if not out_cc.is_file() or args.force_export:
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
    p.add_argument("--variant", type=str, default=None, choices=tuple(D13_2_VARIANT_SPECS.keys()))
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
    p.add_argument("--y-rms-calib-batches", type=int, default=12)
    p.add_argument("--total-steps", type=int, default=TOTAL_STEPS)
    p.add_argument("--stage1-steps", type=int, default=STAGE1_END)
    p.add_argument("--stage2-end", type=int, default=STAGE2_END)
    p.add_argument("--stop-step", type=int, default=None)
    p.add_argument("--lr", type=float, default=PRETRAIN_LR)
    p.add_argument("--weight-decay", type=float, default=PRETRAIN_WEIGHT_DECAY)
    p.add_argument("--grad-clip", type=float, default=PRETRAIN_GRAD_CLIP)
    p.add_argument("--ema-decay", type=float, default=PRETRAIN_EMA_DECAY)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--val-clips", type=int, default=512)
    p.add_argument("--skip-export", action="store_true")
    p.add_argument("--force-export", action="store_true")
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
        init_file = str(D13_2_LOG_DIR / f"d13_2_ddp_{os.getpid()}_{int(time.time())}.init")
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
