#!/usr/bin/env python3
"""D9.1 Phase 0: Training-Free Diagnosis Directly on Frozen `D3-CellReuse` (STRICTLY VAL-ONLY).

Zero test-set episodes are ever loaded or touched (`ep_split == 0` on Combination Val,
`split == "val"` on Goal Chain Val).

Reuses frozen `D3-CellReuse` (`latest_full.pt` EMA) original `forward_pred` and post-block
future dynamic target `tgt_reuse = (E_0(V_{t+16}) - 0.5 E_0(S(V_{t+16}))) / target_y_rms`
to compute per-cell substitution cost:
    Delta_ij(s) = L_cross(i, j, s) - L_self(i, s)
    w_ij(s)     = stopgrad(exp(-relu(Delta_ij(s)) / sigma))
Self prediction is used ONLY to compute substitution cost (ZERO extra Self reconstruction loss).

Five Structured Phase 0 Verifications:
  1. D3 Original Reuse Audit & Exact `w=1` Numerical + Gradient Equivalence on real Val batch (B=256).
  2. Spatial Heterogeneity & Effective Coverage on Combination Val (7,031 chunks / 28,074 Release pairs)
     and actual D3 Active-Cell Top-16 Router-routed Val batches (N_c=2048 active cells x K=16 donors).
  3. BiB Release Bucket Weight Ordering (`Exact_DS_SG`, `CrossLoc_SameContainer`, `SameLoc_DiffContainer`,
     `DiffLoc_DiffContainer`) — both pair-level (all 32 cells, active Top-8, cam0, cam1, cam1 center)
     and under actual D3 Active-Cell Router Top-16 routing.
  4. Goal Chain Same-Background (`same layout`, `diff episode`) Different-Stage vs Same-Stage
     substitution cost & selective weight contrast (500 Val eps / 50 layouts / ~14,169 pairs).
  5. Phase 1 Control Fairness Audit (`D3 w=1` vs `Arm A Shuffled` vs `Arm B Selective`, comparing
     `flat_cam` vs `per_rank_cam` and `reweight_mixture` ON vs OFF on real Val batches at 16K & 4K).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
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
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from exp_d.d2 import (
    CTX_DIM,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
)
from exp_d.d3 import BG_SALIENCY_FLOOR, CELL_TOP_K_DONORS, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import D3BehaviorModel, compute_self_supervised_saliency
from exp_d.d6.eval_offline import _build_val_packs, _load_full_model_ema as load_d3_full_ema
from exp_d.d9.phase0_diag import (
    _auc_and_d,
    _paired_query_contrast,
    build_chain_val_samebg_pairs,
    build_combo_val_release_pairs,
    load_chain_val_data,
    load_combo_val_data,
)

from exp_d.d9_1 import (
    D2_STAGE1_CKPT,
    D3_CELL_REUSE_FULL_CKPT,
    D91_PHASE0_DIR,
    DEFAULT_SEED,
    ensure_dirs,
)
from exp_d.d9_1.model import D91BehaviorModel

# 2x2 center cells of 4x4 grid (indices 5, 6, 9, 10)
CENTER_4X4 = np.array([5, 6, 9, 10], dtype=np.int64)
CAM1_CENTER = 16 + CENTER_4X4


def _load_d91_from_d3_ckpt(
    ckpt_path: Path,
    *,
    weight_mode: str,
    shuffle_mode: str = "flat_cam",
    reweight_mixture: bool = True,
    use_ema: bool = True,
    device: torch.device = torch.device("cuda:0"),
) -> D91BehaviorModel:
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = D91BehaviorModel(
        weight_mode=weight_mode,
        shuffle_mode=shuffle_mode,
        reweight_mixture=reweight_mixture,
        top_k_active_cells=TOP_K_ACTIVE_CELLS,
        top_k_donors=CELL_TOP_K_DONORS,
    ).to(device)
    incomp = model.load_state_dict(pl["model"], strict=False)
    for k in incomp.missing_keys:
        assert k.endswith(("sigma_ema", "sigma_initialized")), f"Unexpected missing key: {k}"
    assert not incomp.unexpected_keys, f"Unexpected keys: {incomp.unexpected_keys}"
    if use_ema and "ema" in pl:
        trainable = [p for p in model.parameters() if p.requires_grad]
        for p, sh in zip(trainable, pl["ema"]["shadow_params"]):
            p.data.copy_(sh.to(device=device, dtype=p.dtype))
    return model


def _load_d3_raw(ckpt_path: Path, *, use_ema: bool, device: torch.device) -> D3BehaviorModel:
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = D3BehaviorModel(
        active_cell_reuse=True,
        struct_code=False,
        top_k_active_cells=TOP_K_ACTIVE_CELLS,
        top_k_donors=CELL_TOP_K_DONORS,
    ).to(device)
    model.load_state_dict(pl["model"], strict=True)
    if use_ema and "ema" in pl:
        trainable = [p for p in model.parameters() if p.requires_grad]
        for p, sh in zip(trainable, pl["ema"]["shadow_params"]):
            p.data.copy_(sh.to(device=device, dtype=p.dtype))
    return model


def _grad_norm_of(params: List[nn.Parameter]) -> float:
    return math.sqrt(
        sum(float(p.grad.detach().float().square().sum().item()) for p in params if p.grad is not None)
    )


def _flat_grad_vec(params: List[nn.Parameter]) -> torch.Tensor:
    parts = [
        p.grad.detach().float().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), device=p.device)
        for p in params
    ]
    return torch.cat(parts, dim=0)


# ---------------------------------------------------------------------------
# Check 1: Exact D3 Audit & w=1 Numerical + Gradient Equivalence on Real Val Batch
# ---------------------------------------------------------------------------

def run_check1_d3_w1_parity(
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    print("\n=== [Phase 0 / Check 1] D3 Original Reuse Audit & Exact w=1 Parity (B=256) ===", flush=True)
    # Build a real mixed B=256 Val batch (176 Chain + 80 Combo)
    ch_p = val_packs["chain"]
    co_p = val_packs["combination"]
    B_ch, B_co = min(176, ch_p["clip_curr"].shape[0]), min(80, co_p["clip_curr"].shape[0])
    clip_curr = torch.cat([ch_p["clip_curr"][:B_ch], co_p["clip_curr"][:B_co]], dim=0).to(device).float()
    clip_fut = torch.cat([ch_p["clip_fut"][:B_ch], co_p["clip_fut"][:B_co]], dim=0).to(device).float()
    ep_ids = torch.cat([ch_p["ep_ids"][:B_ch], co_p["ep_ids"][:B_co] + 1_000_000], dim=0).to(device)
    B = clip_curr.shape[0]

    # Load identical D3 16K EMA weights into original D3BehaviorModel & D91BehaviorModel(weight_mode="ones")
    m_d3 = _load_d3_raw(D3_CELL_REUSE_FULL_CKPT, use_ema=True, device=device)
    m_d91 = _load_d91_from_d3_ckpt(D3_CELL_REUSE_FULL_CKPT, weight_mode="ones", use_ema=True, device=device)

    # First check exact Reuse-module-level parity on the EXACT same encoded z_route_cells (eliminates any SDPA fp16/bf16 kernel diff)
    m_d3.eval()
    m_d91.eval()
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            b_curr = m_d3.encode_local_behavior(clip_curr, None)
        z_op = m_d3.extract_z_op(b_curr).float()
        anc = m_d3.encode_e38b_anchor_signals(clip_curr, None, clip_fut, None)
        gate, top_idx, _, _ = compute_self_supervised_saliency(
            anc["tgt_reuse"], top_k=TOP_K_ACTIVE_CELLS, bg_floor=BG_SALIENCY_FLOOR
        )
        K_act = top_idx.shape[1]
        z_cells_base = (z_op * gate.unsqueeze(-1)).gather(
            1, top_idx[..., None].expand(B, K_act, OP_DIM)
        ).reshape(B * K_act, OP_DIM)
        ctx_cells = anc["ctx_reuse"].gather(1, top_idx[..., None].expand(B, K_act, OP_DIM)).reshape(B * K_act, OP_DIM)
        tgt_cells = anc["tgt_reuse"].gather(1, top_idx[..., None].expand(B, K_act, OP_DIM)).reshape(B * K_act, OP_DIM)
        cell_local = top_idx.reshape(B * K_act)
        ep_cells = ep_ids[:, None].expand(B, K_act).reshape(B * K_act)

    # Compare original D3CellReuseModule vs D91SelectiveCellReuseModule(weight_mode="ones") in train() mode with identical RNG
    m_d3.reuse_module.train()
    m_d91.reuse_module.train()
    m_d3.zero_grad(set_to_none=True)
    m_d91.zero_grad(set_to_none=True)

    z1 = z_cells_base.detach().clone().requires_grad_(True)
    z2 = z_cells_base.detach().clone().requires_grad_(True)

    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state(device)
    loss_d3, st_d3 = m_d3.reuse_module.forward_loss(
        z1, z1, cell_local, cell_local, ep_cells, ep_cells, ctx_cells, tgt_cells, self_weight=0.0
    )
    loss_d3.backward()

    torch.set_rng_state(rng_cpu)
    torch.cuda.set_rng_state(rng_cuda, device)
    loss_d91, st_d91 = m_d91.reuse_module.forward_loss(
        z2, z2, cell_local, cell_local, ep_cells, ep_cells, ctx_cells, tgt_cells, self_weight=0.0
    )
    loss_d91.backward()

    router_names = {"q_proj", "k_proj", "cam_emb", "log_temp"}
    router_p1 = [p for n, p in m_d3.reuse_module.named_parameters() if n.split(".")[0] in router_names]
    router_p2 = [p for n, p in m_d91.reuse_module.named_parameters() if n.split(".")[0] in router_names]
    pred_p1 = [p for n, p in m_d3.reuse_module.named_parameters() if n.startswith("forward_pred.")]
    pred_p2 = [p for n, p in m_d91.reuse_module.named_parameters() if n.startswith("forward_pred.")]

    g_z1, g_z2 = z1.grad.detach().float(), z2.grad.detach().float()
    g_r1, g_r2 = _flat_grad_vec(router_p1), _flat_grad_vec(router_p2)
    g_f1, g_f2 = _flat_grad_vec(pred_p1), _flat_grad_vec(pred_p2)

    parity = {
        "batch_chunks": int(B),
        "active_cells": int(B * K_act),
        "d3_reuse_architecture": {
            "active_cell_top_k": TOP_K_ACTIVE_CELLS,
            "bg_floor": BG_SALIENCY_FLOOR,
            "router_top_k_donors": CELL_TOP_K_DONORS,
            "soft_weight": 0.80,
            "top1_st_weight": 0.40,
            "null_weight": 0.25,
            "bal_weight": 0.05,
            "stage2_self_weight": "0.25 -> 0.0 (linearly decays 4K..8K, strictly 0.0 in Stage 3)",
            "d3_trainable_params": sum(p.numel() for p in m_d3.parameters() if p.requires_grad),
            "d91_trainable_params": sum(p.numel() for p in m_d91.parameters() if p.requires_grad),
        },
        "loss_d3": round(float(loss_d3.item()), 6),
        "loss_d91_w1": round(float(loss_d91.item()), 6),
        "loss_abs_diff": float(f"{abs(float(loss_d3.item()) - float(loss_d91.item())):.3e}"),
        "subloss_abs_diffs": {
            k: float(f"{abs(float(st_d3[k].item()) - float(st_d91[k].item())):.3e}")
            for k in ("reuse_soft", "reuse_top1", "reuse_null", "reuse_bal")
        },
        "grad_z_cells_max_abs_diff": float(f"{(g_z1 - g_z2).abs().max().item():.3e}"),
        "grad_z_cells_cos": round(float(F.cosine_similarity(g_z1.flatten(), g_z2.flatten(), dim=0).item()), 8),
        "grad_router_max_abs_diff": float(f"{(g_r1 - g_r2).abs().max().item():.3e}"),
        "grad_router_cos": round(float(F.cosine_similarity(g_r1, g_r2, dim=0).item()), 8),
        "grad_forward_pred_max_abs_diff": float(f"{(g_f1 - g_f2).abs().max().item():.3e}"),
        "grad_forward_pred_cos": round(float(F.cosine_similarity(g_f1, g_f2, dim=0).item()), 8),
        "w1_parity_pass": bool(
            abs(float(loss_d3.item()) - float(loss_d91.item())) < 1e-5
            and float((g_z1 - g_z2).abs().max().item()) < 1e-5
            and float((g_r1 - g_r2).abs().max().item()) < 1e-5
            and float((g_f1 - g_f2).abs().max().item()) < 1e-5
        ),
    }
    assert parity["w1_parity_pass"], f"w=1 parity FAILED: {parity}"
    print(
        f"[Check 1 PASS] loss_diff={parity['loss_abs_diff']:.2e} | "
        f"z_grad_diff={parity['grad_z_cells_max_abs_diff']:.2e} (cos={parity['grad_z_cells_cos']}) | "
        f"router_grad_diff={parity['grad_router_max_abs_diff']:.2e} | "
        f"pred_grad_diff={parity['grad_forward_pred_max_abs_diff']:.2e}",
        flush=True,
    )
    del m_d3, m_d91
    torch.cuda.empty_cache()
    return parity


# ---------------------------------------------------------------------------
# Helper: Evaluate D3 Native forward_pred per-cell losses on Forced (q, d) Pairs
# ---------------------------------------------------------------------------

@torch.inference_mode()
def eval_d3_native_pair_losses(
    d3_model: D3BehaviorModel,
    z_op_gated: torch.Tensor,
    ctx_reuse: torch.Tensor,
    tgt_reuse: torch.Tensor,
    q_idx: np.ndarray,
    d_idx: np.ndarray,
    device: torch.device,
    batch_size: int = 2048,
) -> Dict[str, np.ndarray]:
    """Compute exact per-(pair, cell s in 0..31) L_self, L_cross, L_null, Delta using D3 forward_pred."""
    rm = d3_model.reuse_module
    fp = rm.forward_pred
    fp.eval()

    N = z_op_gated.shape[0]
    S = NUM_SPATIAL_TOKENS
    cell_grid = torch.arange(S, device=device, dtype=torch.long)

    # Precompute L_self(i, s) and L_null(i, s) for every chunk i once
    l_self_all = np.empty((N, S), dtype=np.float32)
    l_null_all = np.empty((N, S), dtype=np.float32)
    for s in range(0, N, 512):
        e = min(s + 512, N)
        nb = e - s
        c_b = ctx_reuse[s:e].to(device=device, dtype=torch.float32).reshape(nb * S, OP_DIM)
        z_b = z_op_gated[s:e].to(device=device, dtype=torch.float32).reshape(nb * S, OP_DIM)
        t_b = tgt_reuse[s:e].to(device=device, dtype=torch.float32).reshape(nb * S, OP_DIM)
        cid = cell_grid.unsqueeze(0).expand(nb, S).reshape(nb * S)
        ps = fp(c_b, z_b, cid, None)
        pn = fp(c_b, torch.zeros_like(z_b), cid, None)
        l_self_all[s:e] = rm.per_cell_pred_loss(ps, t_b).reshape(nb, S).cpu().numpy()
        l_null_all[s:e] = rm.per_cell_pred_loss(pn, t_b).reshape(nb, S).cpu().numpy()

    # Precompute factorized hc(i, s), hd(i, s), gamma(i, s), beta(i, s) on CPU/GPU for fast pair eval
    H = fp.hidden_dim
    HC = torch.empty((N, S, H), dtype=torch.float32)
    HD = torch.empty((N, S, H), dtype=torch.float32)
    GM = torch.empty((N, S, H), dtype=torch.float32)
    BT = torch.empty((N, S, H), dtype=torch.float32)
    for s in range(0, N, 512):
        e = min(s + 512, N)
        nb = e - s
        c_b = ctx_reuse[s:e].to(device=device, dtype=torch.float32).reshape(nb * S, OP_DIM)
        z_b = z_op_gated[s:e].to(device=device, dtype=torch.float32).reshape(nb * S, OP_DIM)
        cid = cell_grid.unsqueeze(0).expand(nb, S).reshape(nb * S)
        hc_b = fp.q_proj(c_b) + fp.pos_emb(cid)
        hd_b = fp.d_proj(z_b)
        gm_b, bt_b = fp.film(hd_b).chunk(2, dim=-1)
        HC[s:e] = hc_b.reshape(nb, S, H).cpu()
        HD[s:e] = hd_b.reshape(nb, S, H).cpu()
        GM[s:e] = gm_b.reshape(nb, S, H).cpu()
        BT[s:e] = bt_b.reshape(nb, S, H).cpu()

    M = len(q_idx)
    l_cross = np.empty((M, S), dtype=np.float32)
    for s in range(0, M, batch_size):
        e = min(s + batch_size, M)
        qi = q_idx[s:e]
        di = d_idx[s:e]
        hc_p = HC[qi].to(device)
        hd_p = HD[di].to(device)
        gm_p = GM[di].to(device)
        bt_p = BT[di].to(device)
        tg_p = tgt_reuse[qi].to(device=device, dtype=torch.float32)
        h_p = hc_p * (1.0 + 0.5 * torch.tanh(gm_p)) + bt_p + 0.5 * hd_p
        pred_c = fp.head(h_p)
        l_cross[s:e] = rm.per_cell_pred_loss(pred_c, tg_p).cpu().numpy()

    l_self_p = l_self_all[q_idx]
    l_null_p = l_null_all[q_idx]
    delta_p = l_cross - l_self_p
    gain_p = l_null_p - l_cross
    return {
        "l_self": l_self_p,
        "l_cross": l_cross,
        "l_null": l_null_p,
        "delta": delta_p,
        "gain": gain_p,
    }


def _weighted_summary(
    delta: np.ndarray,
    gain: np.ndarray,
    top_idx_q: np.ndarray,
    sigma: float,
) -> Dict[str, Any]:
    """Summarize Delta and w = exp(-relu(Delta)/sigma) across spatial partitions."""
    M, S = delta.shape
    pos_d = np.maximum(delta, 0.0)
    w = np.exp(-pos_d / max(sigma, 1e-6))

    # Active-cell mask (M, 32)
    act_mask = np.zeros((M, S), dtype=bool)
    act_mask[np.arange(M)[:, None], top_idx_q] = True
    cam0_mask = np.zeros((M, S), dtype=bool)
    cam0_mask[:, :16] = True
    cam1_mask = ~cam0_mask
    cam0_act = act_mask & cam0_mask
    cam1_act = act_mask & cam1_mask

    def _masked_pair_mean(arr: np.ndarray, m: np.ndarray) -> np.ndarray:
        cnt = m.sum(axis=1)
        out = np.full(M, np.nan, dtype=np.float64)
        ok = cnt > 0
        out[ok] = (arr[ok] * m[ok]).sum(axis=1) / cnt[ok]
        return out

    d_act = _masked_pair_mean(delta, act_mask)
    w_act = _masked_pair_mean(w, act_mask)
    w_c0 = w[:, :16].mean(axis=1)
    w_c1 = w[:, 16:].mean(axis=1)
    w_c0_act = _masked_pair_mean(w, cam0_act)
    w_c1_act = _masked_pair_mean(w, cam1_act)
    w_c1_ctr = w[:, CAM1_CENTER].mean(axis=1)
    d_c0 = delta[:, :16].mean(axis=1)
    d_c1 = delta[:, 16:].mean(axis=1)
    d_c0_act = _masked_pair_mean(delta, cam0_act)
    d_c1_act = _masked_pair_mean(delta, cam1_act)
    d_c1_ctr = delta[:, CAM1_CENTER].mean(axis=1)
    g_act = _masked_pair_mean(gain, act_mask)

    return {
        "n": int(M),
        "delta_all": round(float(delta.mean()), 5),
        "delta_act": round(float(np.nanmean(d_act)), 5),
        "delta_cam0": round(float(d_c0.mean()), 5),
        "delta_cam1": round(float(d_c1.mean()), 5),
        "delta_cam0_act": round(float(np.nanmean(d_c0_act)), 5),
        "delta_cam1_act": round(float(np.nanmean(d_c1_act)), 5),
        "delta_cam1_ctr": round(float(d_c1_ctr.mean()), 5),
        "delta_p90": round(float(np.percentile(pos_d, 90, axis=1).mean()), 5),
        "w_all": round(float(w.mean()), 4),
        "w_act": round(float(np.nanmean(w_act)), 4),
        "w_cam0": round(float(w_c0.mean()), 4),
        "w_cam1": round(float(w_c1.mean()), 4),
        "w_cam0_act": round(float(np.nanmean(w_c0_act)), 4),
        "w_cam1_act": round(float(np.nanmean(w_c1_act)), 4),
        "w_cam1_ctr": round(float(w_c1_ctr.mean()), 4),
        "w_cam0_minus_cam1": round(float((w_c0 - w_c1).mean()), 4),
        "gain_all": round(float(gain.mean()), 5),
        "gain_act": round(float(np.nanmean(g_act)), 5),
        "frac_gain_act_pos": round(float((g_act > 0).mean()), 4),
        # Return arrays for paired contrasts
        "_arrays": {
            "d_act": d_act,
            "w_act": w_act,
            "w_all": w.mean(axis=1),
            "w_c0": w_c0,
            "w_c1": w_c1,
            "w_c0_act": w_c0_act,
            "w_c1_act": w_c1_act,
            "w_c1_ctr": w_c1_ctr,
            "d_c0": d_c0,
            "d_c1": d_c1,
            "d_c0_act": d_c0_act,
            "d_c1_act": d_c1_act,
            "d_c1_ctr": d_c1_ctr,
            "w_c0_minus_c1": w_c0 - w_c1,
            "d_c1_minus_c0": d_c1 - d_c0,
        },
    }


# ---------------------------------------------------------------------------
# Checks 2 & 3: Combination Val Spatial Heterogeneity, Coverage & BiB Ordering
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_checks_2_and_3_combo_val(
    d3_model: D3BehaviorModel,
    combo: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    print("\n=== [Phase 0 / Checks 2 & 3] Combo Val Spatial Heterogeneity, Coverage & BiB Release Ordering ===", flush=True)
    pairs = build_combo_val_release_pairs(combo, seed=9001)
    q_idx, d_idx = pairs["q"], pairs["d"]
    res_p = eval_d3_native_pair_losses(
        d3_model, combo["z_op_gated"], combo["ctx_reuse"], combo["tgt_reuse"], q_idx, d_idx, device
    )
    delta = res_p["delta"]      # (M, 32)
    gain = res_p["gain"]        # (M, 32)
    pos_d = np.maximum(delta, 0.0)
    top_idx_q = combo["top_idx"].numpy()[q_idx]  # (M, 8)
    M = len(q_idx)

    # Extract active-cell subset (M, 8) for each pair
    delta_act8 = delta[np.arange(M)[:, None], top_idx_q]
    pos_act8 = pos_d[np.arange(M)[:, None], top_idx_q]

    # Calibrate adaptive sigma = mean(relu(Delta)) on active cells (matches training formula!)
    sigma_act = float(pos_act8.mean())
    sigma_all = float(pos_d.mean())

    # 1. Spatial heterogeneity (within-pair vs between-pair variance decomposition)
    def _hetero(arr: np.ndarray, sig: float) -> Dict[str, Any]:
        tot_var = float(arr.var()) + 1e-12
        pair_means = arr.mean(axis=1, keepdims=True)
        within_var = float((arr - pair_means).var())
        between_var = float(pair_means.var())
        w_a = np.exp(-np.maximum(arr, 0.0) / max(sig, 1e-6))
        coexist = ((w_a > 0.7).any(axis=1) & (w_a < 0.3).any(axis=1)).mean()
        return {
            "total_var": round(tot_var, 5),
            "within_pair_var_frac": round(within_var / tot_var, 4),
            "between_pair_var_frac": round(between_var / tot_var, 4),
            "within_pair_delta_std": round(float(arr.std(axis=1).mean()), 5),
            "within_pair_w_std": round(float(w_a.std(axis=1).mean()), 4),
            "frac_pairs_coexist_hi07_lo03": round(float(coexist), 4),
            "eff_coverage_mean_w": round(float(w_a.mean()), 4),
            "w_quantiles_p10_p25_p50_p75_p90": [
                round(float(x), 4) for x in np.percentile(w_a, [10, 25, 50, 75, 90])
            ],
            "pos_delta_quantiles_p10_p25_p50_p75_p90": [
                round(float(x), 5) for x in np.percentile(np.maximum(arr, 0.0), [10, 25, 50, 75, 90])
            ],
        }

    sigma_sweep = {}
    for mult in (0.5, 1.0, 1.5, 2.0):
        s_m = sigma_act * mult
        w_m = np.exp(-pos_act8 / max(s_m, 1e-6))
        sigma_sweep[f"{mult:.1f}x"] = {
            "sigma": round(s_m, 5),
            "eff_cov_act": round(float(w_m.mean()), 4),
            "frac_w_lt_05": round(float((w_m < 0.5).mean()), 4),
            "frac_w_lt_03": round(float((w_m < 0.3).mean()), 4),
            "w_std": round(float(w_m.std()), 4),
        }

    # 2. BiB Release bucket ordering (using sigma_act!)
    q_bib = pairs["q_is_bib"]
    bt = pairs["bucket"]
    bucket_names = {
        0: "Exact_DS_SG",
        1: "SameLoc_DiffContainer",
        2: "CrossLoc_SameContainer",
        3: "DiffLoc_DiffContainer",
    }
    bib_buckets: Dict[str, Any] = {}
    bib_arrs: Dict[str, Dict[str, np.ndarray]] = {}
    bib_q_ids: Dict[str, np.ndarray] = {}
    for code, bname in bucket_names.items():
        m = q_bib & (bt == code)
        summ = _weighted_summary(delta[m], gain[m], top_idx_q[m], sigma=sigma_act)
        bib_arrs[bname] = summ.pop("_arrays")
        bib_q_ids[bname] = q_idx[m]
        bib_buckets[bname] = summ

    # Paired within-query contrasts on BiB Release queries
    bib_mask = q_bib
    q_bib_all = q_idx[bib_mask]
    bt_bib_all = bt[bib_mask]
    summ_all_bib = _weighted_summary(delta[bib_mask], gain[bib_mask], top_idx_q[bib_mask], sigma=sigma_act)
    arr_bib = summ_all_bib.pop("_arrays")

    m_ex = bt_bib_all == 0
    m_sldc = bt_bib_all == 1
    m_clsc = bt_bib_all == 2
    m_dldc = bt_bib_all == 3

    bib_contrasts = {
        "Exact_gt_SLDC_w_act": _paired_query_contrast(q_bib_all, arr_bib["w_act"], m_ex, m_sldc),
        "Exact_gt_SLDC_w_cam1": _paired_query_contrast(q_bib_all, arr_bib["w_c1"], m_ex, m_sldc),
        "Exact_gt_SLDC_w_cam1_act": _paired_query_contrast(q_bib_all, arr_bib["w_c1_act"], m_ex, m_sldc),
        "Exact_gt_SLDC_w_cam1_ctr": _paired_query_contrast(q_bib_all, arr_bib["w_c1_ctr"], m_ex, m_sldc),
        "CLSC_gt_SLDC_w_cam1": _paired_query_contrast(q_bib_all, arr_bib["w_c1"], m_clsc, m_sldc),
        "CLSC_gt_SLDC_w_cam1_act": _paired_query_contrast(q_bib_all, arr_bib["w_c1_act"], m_clsc, m_sldc),
        "CLSC_gt_SLDC_w_cam1_ctr": _paired_query_contrast(q_bib_all, arr_bib["w_c1_ctr"], m_clsc, m_sldc),
        "SLDC_gt_CLSC_w_cam0": _paired_query_contrast(q_bib_all, arr_bib["w_c0"], m_sldc, m_clsc),
        "SLDC_gt_CLSC_w_cam0_act": _paired_query_contrast(q_bib_all, arr_bib["w_c0_act"], m_sldc, m_clsc),
        "Exact_gt_CLSC_w_act": _paired_query_contrast(q_bib_all, arr_bib["w_act"], m_ex, m_clsc),
        "Exact_gt_CLSC_w_cam1": _paired_query_contrast(q_bib_all, arr_bib["w_c1"], m_ex, m_clsc),
        "CLSC_vs_SLDC_cam_asym_w_c0_minus_c1": _paired_query_contrast(
            q_bib_all, arr_bib["w_c0_minus_c1"], m_sldc, m_clsc
        ),
        "auc_SLDC_vs_Exact_delta_cam1": _auc_and_d(arr_bib["d_c1"][m_sldc], arr_bib["d_c1"][m_ex]),
        "auc_SLDC_vs_CLSC_delta_cam1": _auc_and_d(arr_bib["d_c1"][m_sldc], arr_bib["d_c1"][m_clsc]),
        "auc_SLDC_vs_CLSC_cam_asym": _auc_and_d(
            arr_bib["d_c1_minus_c0"][m_sldc], arr_bib["d_c1_minus_c0"][m_clsc]
        ),
    }

    # 3. Actual D3 Active-Cell Top-16 Router-routed evaluation on Combination Val Release chunks!
    rel_idx = np.where(combo["macro_stage"] == 3)[0]
    N_r = len(rel_idx)
    K_act = TOP_K_ACTIVE_CELLS
    z_r = combo["z_op_gated"][rel_idx].to(device)
    c_r = combo["ctx_reuse"][rel_idx].to(device)
    t_r = combo["tgt_reuse"][rel_idx].to(device)
    ti_r = combo["top_idx"][rel_idx].to(device)
    ep_r = torch.from_numpy(combo["ep_id"][rel_idx]).to(device)

    z_cells = z_r.gather(1, ti_r[..., None].expand(N_r, K_act, OP_DIM)).reshape(N_r * K_act, OP_DIM)
    c_cells = c_r.gather(1, ti_r[..., None].expand(N_r, K_act, OP_DIM)).reshape(N_r * K_act, OP_DIM)
    t_cells = t_r.gather(1, ti_r[..., None].expand(N_r, K_act, OP_DIM)).reshape(N_r * K_act, OP_DIM)
    cid_cells = ti_r.reshape(N_r * K_act)
    ep_cells = ep_r[:, None].expand(N_r, K_act).reshape(N_r * K_act)

    # Use D91 module wrapper on exact D3 weights for routed topk & substitution cost
    rm_d91 = _load_d91_from_d3_ckpt(
        D3_CELL_REUSE_FULL_CKPT, weight_mode="selective", use_ema=True, device=device
    ).reuse_module
    rm_d91.eval()
    # Chunked routing if N_r * K_act is large; here N_r ~ 1400 -> N_c ~ 11200 -> 11200x11200 = 500MB, fits easily!
    W_r, _, _, _, _, topk_r, p_r = rm_d91.compute_relation_weights_with_topk(
        z_cells, z_cells, cid_cells, cid_cells, ep_cells, ep_cells
    )
    l_self_r, l_cross_r, delta_r = rm_d91.compute_substitution_costs(
        z_cells, z_cells, c_cells, t_cells, cid_cells, topk_r
    )
    pos_dr = F.relu(delta_r)
    sigma_routed = float((pos_dr * p_r).sum().item() / float(z_cells.shape[0]))
    w_r = torch.exp(-pos_dr / max(sigma_routed, 0.02))  # (N_c, 16)

    # Routed BiB Release bucket breakdown (mapping donor active cell back to donor chunk)
    q_chunk_r = (torch.arange(N_r, device=device)[:, None].expand(N_r, K_act).reshape(-1)).cpu().numpy()
    d_chunk_r = (topk_r // K_act).cpu().numpy()  # (N_c, 16)
    cam_q_r = (cid_cells // NUM_PATCHES_4X4).cpu().numpy()
    w_r_np = w_r.cpu().numpy()
    d_r_np = delta_r.cpu().numpy()
    p_r_np = p_r.cpu().numpy()

    tid_rel = combo["task_id"][rel_idx]
    src_rel = combo["src_loc_id"][rel_idx]
    gloc_rel = combo["goal_loc_id"][rel_idx]
    gex_rel = combo["goal_exact_id"][rel_idx]
    bib_rel = combo["is_bib"][rel_idx]
    ccls_rel = combo["ccls"][rel_idx]

    routed_bib_buckets: Dict[str, Any] = {}
    is_bib_q = bib_rel[q_chunk_r]  # (N_c,)
    q_idx_exp = np.broadcast_to(q_chunk_r[:, None], d_chunk_r.shape)
    m_xtask = tid_rel[q_idx_exp] != tid_rel[d_chunk_r]
    m_bib_pair = np.broadcast_to(is_bib_q[:, None], d_chunk_r.shape) & m_xtask
    m_ss = src_rel[q_idx_exp] == src_rel[d_chunk_r]
    m_gex = gex_rel[q_idx_exp] == gex_rel[d_chunk_r]
    m_gloc = gloc_rel[q_idx_exp] == gloc_rel[d_chunk_r]
    m_ccls = ccls_rel[q_idx_exp] == ccls_rel[d_chunk_r]
    m_obib = bib_rel[q_idx_exp] != bib_rel[d_chunk_r]
    cam_exp = np.broadcast_to(cam_q_r[:, None], d_chunk_r.shape)

    for bname, bm in (
        ("Exact_DS_SG", m_bib_pair & (~m_ss) & m_gex),
        ("CrossLoc_SameContainer", m_bib_pair & (~m_gloc) & m_ccls),
        ("SameLoc_DiffContainer", m_bib_pair & m_gloc & m_obib),
        ("DiffLoc_DiffContainer", m_bib_pair & (~m_ss) & (~m_gloc) & (~m_ccls)),
    ):
        bm_c0 = bm & (cam_exp == 0)
        bm_c1 = bm & (cam_exp == 1)
        routed_bib_buckets[bname] = {
            "n_cell_donor_pairs": int(bm.sum()),
            "w_all": round(float(w_r_np[bm].mean()), 4) if bm.any() else float("nan"),
            "w_cam0": round(float(w_r_np[bm_c0].mean()), 4) if bm_c0.any() else float("nan"),
            "w_cam1": round(float(w_r_np[bm_c1].mean()), 4) if bm_c1.any() else float("nan"),
            "delta_all": round(float(d_r_np[bm].mean()), 5) if bm.any() else float("nan"),
            "delta_cam0": round(float(d_r_np[bm_c0].mean()), 5) if bm_c0.any() else float("nan"),
            "delta_cam1": round(float(d_r_np[bm_c1].mean()), 5) if bm_c1.any() else float("nan"),
        }

    # Rank profile & within-chunk / within-cell heterogeneity under actual D3 Router
    w_by_rank = [round(float(w_r_np[:, k].mean()), 4) for k in range(CELL_TOP_K_DONORS)]
    w_chunk_t1 = w_r_np[:, 0].reshape(N_r, K_act)
    tot_v_chunk = float(w_chunk_t1.var()) + 1e-12
    within_chunk_v = float((w_chunk_t1 - w_chunk_t1.mean(axis=1, keepdims=True)).var())
    tot_v_don = float(w_r_np.var()) + 1e-12
    within_cell_don_v = float((w_r_np - w_r_np.mean(axis=1, keepdims=True)).var())

    out = {
        "n_combo_val_chunks": int(combo["N"]),
        "n_release_pairs": int(M),
        "sigma_pair_act8": round(sigma_act, 5),
        "sigma_pair_all32": round(sigma_all, 5),
        "heterogeneity_all32": _hetero(delta, sigma_all),
        "heterogeneity_act8": _hetero(delta_act8, sigma_act),
        "sigma_sensitivity_act8": sigma_sweep,
        "bib_release_pair_buckets": bib_buckets,
        "bib_release_paired_contrasts": bib_contrasts,
        "actual_d3_router_release": {
            "n_release_chunks": int(N_r),
            "n_active_cells": int(N_r * K_act),
            "sigma_routed": round(sigma_routed, 5),
            "eff_cov_soft": round(float((p_r_np * w_r_np).sum(axis=1).mean()), 4),
            "eff_cov_top1": round(float(w_r_np[:, 0].mean()), 4),
            "w_cam0_top1": round(float(w_r_np[cam_q_r == 0, 0].mean()), 4),
            "w_cam1_top1": round(float(w_r_np[cam_q_r == 1, 0].mean()), 4),
            "within_chunk_8cells_w_var_frac": round(within_chunk_v / tot_v_chunk, 4),
            "within_cell_16donors_w_var_frac": round(within_cell_don_v / tot_v_don, 4),
            "w_mean_by_rank_k0_to_k15": w_by_rank,
            "bib_routed_buckets": routed_bib_buckets,
        },
    }

    print(
        f"[Check 2] Pair Act-8: sigma={sigma_act:.4f}, within_var={out['heterogeneity_act8']['within_pair_var_frac']}, "
        f"C_eff={out['heterogeneity_act8']['eff_coverage_mean_w']}, coexist(hi0.7/lo0.3)={out['heterogeneity_act8']['frac_pairs_coexist_hi07_lo03']}",
        flush=True,
    )
    print(
        f"[Check 2 Routed] sigma={sigma_routed:.4f}, C_eff(soft/t1)={out['actual_d3_router_release']['eff_cov_soft']}/"
        f"{out['actual_d3_router_release']['eff_cov_top1']} | w(cam0/cam1)={out['actual_d3_router_release']['w_cam0_top1']}/"
        f"{out['actual_d3_router_release']['w_cam1_top1']} | rank w[0]={w_by_rank[0]}, w[15]={w_by_rank[15]}",
        flush=True,
    )
    for bn in ("Exact_DS_SG", "CrossLoc_SameContainer", "SameLoc_DiffContainer", "DiffLoc_DiffContainer"):
        b = bib_buckets[bn]
        br = routed_bib_buckets[bn]
        print(
            f"[Check 3 BiB {bn:23s}] Pair w(act/c0/c1/c1ctr)={b['w_act']:.4f}/{b['w_cam0']:.4f}/{b['w_cam1']:.4f}/{b['w_cam1_ctr']:.4f} | "
            f"Routed w(all/c0/c1)={br['w_all']:.4f}/{br['w_cam0']:.4f}/{br['w_cam1']:.4f} (n={br['n_cell_donor_pairs']})",
            flush=True,
        )
    print(
        f"[Check 3 Contrasts] Exact>SLDC(w_c1) diff={bib_contrasts['Exact_gt_SLDC_w_cam1']['diff']:+.4f} "
        f"(p={bib_contrasts['Exact_gt_SLDC_w_cam1']['p']}) | "
        f"CLSC>SLDC(w_c1) diff={bib_contrasts['CLSC_gt_SLDC_w_cam1']['diff']:+.4f} "
        f"(p={bib_contrasts['CLSC_gt_SLDC_w_cam1']['p']}) | "
        f"SLDC>CLSC(w_c0) diff={bib_contrasts['SLDC_gt_CLSC_w_cam0']['diff']:+.4f} "
        f"(p={bib_contrasts['SLDC_gt_CLSC_w_cam0']['p']}) | "
        f"CamAsym p={bib_contrasts['CLSC_vs_SLDC_cam_asym_w_c0_minus_c1']['p']}",
        flush=True,
    )
    del rm_d91, W_r
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Check 4: Goal Chain Val Same-Background Different-Stage vs Same-Stage Contrast
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_check4_chain_val(
    d3_model: D3BehaviorModel,
    chain: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    print("\n=== [Phase 0 / Check 4] Goal Chain Val Same-BG Diff-Stage vs Same-Stage ===", flush=True)
    pairs = build_chain_val_samebg_pairs(chain, seed=9003, max_q=1500)
    q_idx, d_idx = pairs["q"], pairs["d"]
    same_st = pairs["same_stage"]
    res_p = eval_d3_native_pair_losses(
        d3_model, chain["z_op_gated"], chain["ctx_reuse"], chain["tgt_reuse"], q_idx, d_idx, device
    )
    delta = res_p["delta"]
    gain = res_p["gain"]
    top_idx_q = chain["top_idx"].numpy()[q_idx]
    M = len(q_idx)
    pos_act8 = np.maximum(delta[np.arange(M)[:, None], top_idx_q], 0.0)
    sigma_ch = float(pos_act8.mean())

    summ_ss = _weighted_summary(delta[same_st], gain[same_st], top_idx_q[same_st], sigma=sigma_ch)
    summ_ds = _weighted_summary(delta[~same_st], gain[~same_st], top_idx_q[~same_st], sigma=sigma_ch)
    summ_ss.pop("_arrays")
    summ_ds.pop("_arrays")

    summ_all = _weighted_summary(delta, gain, top_idx_q, sigma=sigma_ch)
    arr = summ_all.pop("_arrays")

    contrasts = {
        "DiffStage_gt_SameStage_delta_act": _paired_query_contrast(q_idx, arr["d_act"], ~same_st, same_st),
        "SameStage_gt_DiffStage_w_act": _paired_query_contrast(q_idx, arr["w_act"], same_st, ~same_st),
        "SameStage_gt_DiffStage_w_all": _paired_query_contrast(q_idx, arr["w_all"], same_st, ~same_st),
        "SameStage_gt_DiffStage_w_cam0": _paired_query_contrast(q_idx, arr["w_c0"], same_st, ~same_st),
        "SameStage_gt_DiffStage_w_cam1": _paired_query_contrast(q_idx, arr["w_c1"], same_st, ~same_st),
        "auc_Diff_vs_Same_delta_act": _auc_and_d(arr["d_act"][~same_st], arr["d_act"][same_st]),
        "auc_Same_vs_Diff_w_act": _auc_and_d(arr["w_act"][same_st], arr["w_act"][~same_st]),
    }

    # Also evaluate within-pair heterogeneity on Chain Val
    d_act8 = delta[np.arange(M)[:, None], top_idx_q]
    tot_v = float(d_act8.var()) + 1e-12
    within_v = float((d_act8 - d_act8.mean(axis=1, keepdims=True)).var())

    out = {
        "n_chain_val_eps": int(chain["n_eps"]),
        "n_chain_val_layouts": int(chain["n_layouts"]),
        "n_chain_val_chunks": int(chain["N"]),
        "n_samebg_pairs": int(M),
        "sigma_chain_act8": round(sigma_ch, 5),
        "within_pair_var_frac_act8": round(within_v / tot_v, 4),
        "SameBG_SameStage": summ_ss,
        "SameBG_DiffStage": summ_ds,
        "contrasts": contrasts,
    }
    c_da = contrasts["DiffStage_gt_SameStage_delta_act"]
    c_wa = contrasts["SameStage_gt_DiffStage_w_act"]
    print(
        f"[Check 4 Chain Same-BG] n_pairs={M} (sigma={sigma_ch:.4f}): "
        f"SameStage delta_act={summ_ss['delta_act']:.5f} (w_act={summ_ss['w_act']:.4f}) vs "
        f"DiffStage delta_act={summ_ds['delta_act']:.5f} (w_act={summ_ds['w_act']:.4f}) | "
        f"paired Diff>Same delta win={c_da['frac_a_gt_b']*100:.1f}% (p={c_da['p']}), "
        f"Same>Diff w_act diff={c_wa['diff']:+.4f} (p={c_wa['p']}), AUC={contrasts['auc_Same_vs_Diff_w_act']['auc']}",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Check 5: Phase 1 Control Fairness & Gradient Audit (D3 vs Shuffled vs Selective)
# ---------------------------------------------------------------------------

def run_check5_control_audit(
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    print("\n=== [Phase 0 / Check 5] Phase 1 Control Fairness Audit (D3 vs Shuffled vs Selective) ===", flush=True)
    ch_p = val_packs["chain"]
    co_p = val_packs["combination"]
    # Build 4 mixed Val batches of B=256 (176 Chain + 80 Combo)
    n_batches = 4
    batches = []
    rng = np.random.default_rng(9105)
    for _ in range(n_batches):
        i_ch = rng.choice(ch_p["clip_curr"].shape[0], size=176, replace=False)
        i_co = rng.choice(co_p["clip_curr"].shape[0], size=80, replace=False)
        cc = torch.cat([ch_p["clip_curr"][i_ch], co_p["clip_curr"][i_co]], dim=0).to(device).float()
        cf = torch.cat([ch_p["clip_fut"][i_ch], co_p["clip_fut"][i_co]], dim=0).to(device).float()
        ep = torch.cat([ch_p["ep_ids"][i_ch], co_p["ep_ids"][i_co] + 1_000_000], dim=0).to(device)
        batches.append((cc, cf, ep))

    configs = [
        ("d3_w1", "ones", "flat_cam", True),
        ("selective_mixON", "selective", "flat_cam", True),
        ("shuffled_flat_mixON", "shuffled", "flat_cam", True),
        ("shuffled_rank_mixON", "shuffled", "per_rank_cam", True),
        ("selective_mixOFF", "selective", "flat_cam", False),
        ("shuffled_flat_mixOFF", "shuffled", "flat_cam", False),
        ("shuffled_rank_mixOFF", "shuffled", "per_rank_cam", False),
    ]

    results: Dict[str, Any] = {}
    for ckpt_tag, ckpt_path, is_stage1 in (
        ("d3_16k_ema", D3_CELL_REUSE_FULL_CKPT, False),
        ("stage1_4k_init", D2_STAGE1_CKPT, True),
    ):
        tag_res: Dict[str, Any] = {}
        ref_enc_grad: Optional[torch.Tensor] = None
        for cname, wmode, smode, rmix in configs:
            seed_everything(42)
            if not is_stage1:
                model = _load_d91_from_d3_ckpt(
                    ckpt_path,
                    weight_mode=wmode,
                    shuffle_mode=smode,
                    reweight_mixture=rmix,
                    use_ema=True,
                    device=device,
                )
            else:
                pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                model = D91BehaviorModel(
                    weight_mode=wmode,
                    shuffle_mode=smode,
                    reweight_mixture=rmix,
                    init_seed=42,
                ).to(device)
                filtered = {k: v for k, v in pl["model"].items() if not k.startswith("reuse_module.")}
                model.load_state_dict(filtered, strict=False)
            model.train()
            model.anchor_encoder.eval()
            model.local_encoder_ema.eval()
            model.state_encoder_ema.eval()

            enc_params = [p for p in model.local_encoder.parameters() if p.requires_grad]
            rm_names_router = {"q_proj", "k_proj", "cam_emb", "log_temp"}
            router_params = [
                p for n, p in model.reuse_module.named_parameters() if n.split(".")[0] in rm_names_router
            ]
            pred_params = [p for n, p in model.reuse_module.named_parameters() if n.startswith("forward_pred.")]

            metrics_acc = defaultdict(list)
            for b_i, (cc, cf, ep) in enumerate(batches):
                model.zero_grad(set_to_none=True)
                out = model(
                    clip_curr=cc,
                    pad_curr=None,
                    clip_fut=cf,
                    pad_fut=None,
                    clip_neg=cc,
                    pad_neg=None,
                    ep_local=ep,
                    w_lam=0.0,
                    w_reuse=1.0,
                    reuse_active=True,
                    reuse_self_weight=0.0,
                    w_anchor=0.0,
                    w_reg=0.0,
                    beta_sel=1.0,
                    update_sigma=True,
                )
                out["total_loss"].backward()
                rs = out["reu_stats"]
                metrics_acc["raw_reu"].append(float(out["raw_reu"].item()))
                metrics_acc["l_soft"].append(float(rs["reuse_soft"].item()))
                metrics_acc["l_soft_raw"].append(float(rs["reuse_soft_raw"].item()))
                metrics_acc["l_top1"].append(float(rs["reuse_top1"].item()))
                metrics_acc["eff_cov_soft"].append(float(rs["eff_cov_soft"].item()))
                metrics_acc["eff_cov_top1"].append(float(rs["eff_cov_top1"].item()))
                metrics_acc["w_use_cam0"].append(float(rs["w_use_cam0"].item()))
                metrics_acc["w_use_cam1"].append(float(rs["w_use_cam1"].item()))
                metrics_acc["sigma_ema"].append(float(rs["sigma_ema"].item()))
                metrics_acc["g_enc"].append(_grad_norm_of(enc_params))
                metrics_acc["g_router"].append(_grad_norm_of(router_params))
                metrics_acc["g_pred"].append(_grad_norm_of(pred_params))

                if b_i == 0:
                    gv = _flat_grad_vec(enc_params).cpu()
                    if cname == "d3_w1":
                        ref_enc_grad = gv
                        metrics_acc["cos_vs_d3"].append(1.0)
                    elif ref_enc_grad is not None:
                        cval = float(F.cosine_similarity(gv, ref_enc_grad, dim=0).item())
                        metrics_acc["cos_vs_d3"].append(cval)

            tag_res[cname] = {k: round(float(np.mean(v)), 5) for k, v in metrics_acc.items()}
            print(
                f"[Check 5 {ckpt_tag:14s} | {cname:21s}] "
                f"cov(s/t1)={tag_res[cname]['eff_cov_soft']:.4f}/{tag_res[cname]['eff_cov_top1']:.4f} "
                f"c0/c1={tag_res[cname]['w_use_cam0']:.3f}/{tag_res[cname]['w_use_cam1']:.3f} "
                f"sigma={tag_res[cname]['sigma_ema']:.4f} | "
                f"g_enc={tag_res[cname]['g_enc']:.4f} g_rt={tag_res[cname]['g_router']:.4f} "
                f"g_fp={tag_res[cname]['g_pred']:.4f} cos_d3={tag_res[cname].get('cos_vs_d3', 0):.4f}",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()
        results[ckpt_tag] = tag_res
    return results


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D9.1 Phase 0 Training-Free Val-Only Diagnosis")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)

    # Load Val packs & frozen D3-CellReuse EMA model
    vp = _build_val_packs()
    check1 = run_check1_d3_w1_parity(vp, device)

    d3_model = load_d3_full_ema(D3_CELL_REUSE_FULL_CKPT, device=device)
    combo = load_combo_val_data(d3_model, device)
    checks23 = run_checks_2_and_3_combo_val(d3_model, combo, device)
    del combo
    torch.cuda.empty_cache()

    chain = load_chain_val_data(d3_model, device, max_eps=500, seed=9002)
    check4 = run_check4_chain_val(d3_model, chain, device)
    del chain, d3_model
    torch.cuda.empty_cache()

    check5 = run_check5_control_audit(vp, device)

    summary = {
        "strict_val_only": True,
        "contains_test_episodes": False,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "check1_d3_w1_parity": check1,
        "checks23_combo_val": checks23,
        "check4_chain_val": check4,
        "check5_control_fairness": check5,
    }
    out_path = D91_PHASE0_DIR / "phase0_diag.json"
    atomic_write_json(summary, out_path)
    print(f"\n[D9.1 Phase 0 DONE] Saved -> {out_path} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
