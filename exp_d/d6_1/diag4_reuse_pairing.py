#!/usr/bin/env python3
"""D6.1 Part 4: Reuse Router Pairing Quality, High-Gain Incompatibility & Directional Asymmetry.

Diagnoses all 4 Reuse-pretrained models (`d2_e38b`, `d3_cell_reuse`, `d6_proj`, `d6_norm`)
using frozen EMA weights from `latest_full.pt` (zero retraining):
  - Evaluates on two Combination held-out (`val + test`, 1,170 distinct episodes: 230 BiB + 940 Non-BiB) pools:
      1. `release_phase_pool` : 1 release-phase chunk (`m in {m_rel-1, m_rel}`) per episode (N=1,170)
      2. `natural_stage_pool` : 1 natural random-stage chunk per episode (N=1,170)
  - Computes exact Router similarity `cos(q, k)`, weights `W (top-16)`, `top-1` neighbor, and
    exact per-query `Reuse Gain = loss_null - loss_soft` (and `loss_null - loss_top1`).
  - Measures true MuJoCo physical discrepancies vs same-stage random baseline:
      * 3D/XY relative motion angle, cosine similarity, opposite-XY %
      * Relative height above goal `|Δobj_goal_dz|` & episode release height `|Δep_rel_dz|` (and signed bias)
      * Vertical descent speed `|Δv_z|`, sign conflict %, speed & pre-contact deceleration difference
      * Release & contact timing difference `|Δt_release|`, `|Δt_contact|`
  - Checks whether high Router similarity / high Reuse Gain (`Q4` vs `Q1` + Spearman ρ) still
    exhibits fine-grained physical incompatibility.
  - Audits Directional Asymmetry:
      * Router reciprocity (`i in topk(j)` given `j=top1(i)`), `|S_ij - S_ji|`, hub concentration
      * BiB <-> Non-BiB cross-class routing lift & signed physical bias
      * Reverse Reuse Gain asymmetry: `gain(i <- j*)` vs `gain(j* <- i)` and `BiB <- Non-BiB` vs `Non-BiB <- BiB`.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    DINOV2_P4X4_CACHE_DIR,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    STATE_DIM,
    STATIC_ALPHA,
)
from exp_d.d2.model import D2BehaviorModel
from exp_d.d3 import BG_SALIENCY_FLOOR, CELL_TOP_K_DONORS, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import D3BehaviorModel, compute_self_supervised_saliency, detrend_2d_spatial_position
from exp_d.d6.model import D6BehaviorModel
from exp_d.d6_1 import D61_DIAG4_DIR, D61_GT_DIR, MODEL_SPECS, ensure_dirs

REUSE_MODELS = ["d2_e38b", "d3_cell_reuse", "d6_proj", "d6_norm"]


def _load_reuse_model_ema(model_key: str, device: torch.device) -> torch.nn.Module:
    spec = MODEL_SPECS[model_key]
    pl = torch.load(spec["full_ckpt"], map_location="cpu", weights_only=False)
    rk = spec["router_kind"]

    if rk == "d2_chunk":
        m = D2BehaviorModel(
            init_seed=42,
            num_st_layers=ENC_NUM_ST_LAYERS,
            state_dim=STATE_DIM,
            top_k_donors=16,
            top1_reuse_weight=0.40,
            init_temp=0.07,
            static_alpha=STATIC_ALPHA,
            dropout=ENC_DROPOUT,
        ).to(device)
        m.load_state_dict(pl["model"], strict=True)
    elif rk == "d3_cell":
        m = D3BehaviorModel(
            active_cell_reuse=True,
            struct_code=False,
            top_k_active_cells=TOP_K_ACTIVE_CELLS,
            init_seed=42,
            num_st_layers=ENC_NUM_ST_LAYERS,
            state_dim=STATE_DIM,
            top_k_donors=CELL_TOP_K_DONORS,
            top1_reuse_weight=0.40,
            init_temp=0.07,
            static_alpha=STATIC_ALPHA,
            dropout=ENC_DROPOUT,
        ).to(device)
        m.load_state_dict(pl["model"], strict=True)
    elif rk == "d6_cell":
        m = D6BehaviorModel(
            grad_mode="passthrough",
            top_k_active_cells=TOP_K_ACTIVE_CELLS,
            init_seed=42,
            num_st_layers=ENC_NUM_ST_LAYERS,
            state_dim=STATE_DIM,
            top_k_donors=CELL_TOP_K_DONORS,
            top1_reuse_weight=0.40,
            init_temp=0.07,
            static_alpha=STATIC_ALPHA,
            dropout=ENC_DROPOUT,
        ).to(device)
        m.load_state_dict(pl["model"], strict=True)
    else:
        raise ValueError(f"Unknown router_kind={rk}")

    # Apply EMA shadow weights onto trainable parameters
    trainable = [p for p in m.parameters() if p.requires_grad]
    shadow = pl["ema"]["shadow_params"]
    assert len(trainable) == len(shadow), f"{model_key}: trainable {len(trainable)} != shadow {len(shadow)}"
    with torch.no_grad():
        for p, s in zip(trainable, shadow):
            p.data.copy_(s.to(device=device, dtype=p.dtype))
    m.eval()
    return m


def _build_pool_clips(
    episodes: Dict[int, Dict[str, Any]],
    p4x4_idx: P4x4ShardIndex,
    mode: str,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build 1-clip-per-episode pool across all `val + test` Combination episodes (N=1,170)."""
    rng = np.random.default_rng(seed + (101 if mode == "release" else 202))
    gids = sorted(g for g, ep in episodes.items() if ep["split"] in ("val", "test"))

    N = len(gids)
    clip_curr = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)
    clip_fut = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)

    phys = {
        "gid": np.zeros((N,), dtype=np.int64),
        "is_bib": np.zeros((N,), dtype=bool),
        "macro_stage": np.zeros((N,), dtype=np.int64),
        "has_release": np.zeros((N,), dtype=bool),
        "obj_goal_dz_cm": np.zeros((N,), dtype=np.float32),
        "obj_goal_dxy_cm": np.zeros((N,), dtype=np.float32),
        "ep_rel_dz_cm": np.zeros((N,), dtype=np.float32),
        "ep_rel_dxy_cm": np.zeros((N,), dtype=np.float32),
        "descent_vz_cms": np.zeros((N,), dtype=np.float32),
        "speed_ee_cms": np.zeros((N,), dtype=np.float32),
        "pre_contact_decel_cms": np.zeros((N,), dtype=np.float32),
        "time_to_release_s": np.zeros((N,), dtype=np.float32),
        "time_to_contact_s": np.zeros((N,), dtype=np.float32),
        "ee_disp_cm": np.zeros((N, 3), dtype=np.float32),
        "src_disp_cm": np.zeros((N, 3), dtype=np.float32),
        "task_id": np.zeros((N,), dtype=np.int64),
    }
    task_to_id: Dict[str, int] = {}
    mm_cache: Dict[str, np.ndarray] = {}

    for i, gid in enumerate(gids):
        ep = episodes[gid]
        M = int(ep["M"])
        m_rel = int(ep["m_release"])
        if mode == "release":
            # Alternate cleanly between m_rel-1 (pre-release descent) and m_rel (release)
            cand = [m for m in (m_rel - 1, m_rel) if 0 <= m < M - 1]
            m = int(cand[i % len(cand)]) if cand else max(0, min(M - 2, m_rel))
        else:
            # Natural stage distribution across valid chunks with a next chunk
            m = int(rng.integers(0, max(1, M - 1)))

        ch = ep["chunks"][m]
        rec = p4x4_idx.records_by_gid[gid]
        pf = rec["patches_file"]
        if pf not in mm_cache:
            mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
        off, ln = int(rec["offset"]), int(rec["length"])
        idx_c = np.minimum(4 * m + np.arange(CHUNK_FRAMES_S4), ln - 1)
        idx_f = np.minimum(4 * (m + 1) + np.arange(CHUNK_FRAMES_S4), ln - 1)
        clip_curr[i] = torch.from_numpy(np.array(mm_cache[pf][off + idx_c], dtype=np.float16, copy=True))
        clip_fut[i] = torch.from_numpy(np.array(mm_cache[pf][off + idx_f], dtype=np.float16, copy=True))

        tname = str(ep["task"])
        if tname not in task_to_id:
            task_to_id[tname] = len(task_to_id)

        phys["gid"][i] = gid
        phys["is_bib"][i] = bool(ep["is_bib"])
        phys["macro_stage"][i] = int(ch["macro_stage"])
        phys["has_release"][i] = bool(ch["has_release"])
        phys["obj_goal_dz_cm"][i] = float(ch["obj_goal_dz_cm"])
        phys["obj_goal_dxy_cm"][i] = float(ch["obj_goal_dxy_cm"])
        phys["ep_rel_dz_cm"][i] = float(ep["ep_rel_dz_cm"])
        phys["ep_rel_dxy_cm"][i] = float(ep["ep_rel_dxy_cm"])
        phys["descent_vz_cms"][i] = float(ch["descent_vz_cms"])
        phys["speed_ee_cms"][i] = float(ch["speed_ee_cms"])
        phys["pre_contact_decel_cms"][i] = float(ch["pre_contact_decel_cms"])
        phys["time_to_release_s"][i] = float(ch["time_to_release_s"])
        phys["time_to_contact_s"][i] = float(ch["time_to_contact_s"])
        phys["ee_disp_cm"][i] = ch["ee_disp_cm"]
        phys["src_disp_cm"][i] = ch["src_disp_cm"]
        phys["task_id"][i] = task_to_id[tname]

    mm_cache.clear()
    return {"clip_curr": clip_curr, "clip_fut": clip_fut, "phys": phys}


def _pair_phys_metrics(
    q_clip: np.ndarray,
    d_clip: np.ndarray,
    phys: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Compute per-pair physical compatibility arrays for matched `(q_clip, d_clip)` indices."""
    ee_q = phys["ee_disp_cm"][q_clip]
    ee_d = phys["ee_disp_cm"][d_clip]
    n_q = np.linalg.norm(ee_q, axis=-1)
    n_d = np.linalg.norm(ee_d, axis=-1)
    cos_3d = (ee_q * ee_d).sum(axis=-1) / np.maximum(n_q * n_d, 1e-6)
    cos_3d = np.clip(cos_3d, -1.0, 1.0)
    ang_3d = np.degrees(np.arccos(cos_3d))

    nxy_q = np.linalg.norm(ee_q[:, :2], axis=-1)
    nxy_d = np.linalg.norm(ee_d[:, :2], axis=-1)
    cos_xy = (ee_q[:, :2] * ee_d[:, :2]).sum(axis=-1) / np.maximum(nxy_q * nxy_d, 1e-6)
    cos_xy = np.clip(cos_xy, -1.0, 1.0)

    src_q = phys["src_disp_cm"][q_clip]
    src_d = phys["src_disp_cm"][d_clip]
    cos_src = (src_q * src_d).sum(axis=-1) / np.maximum(
        np.linalg.norm(src_q, axis=-1) * np.linalg.norm(src_d, axis=-1), 1e-6
    )
    cos_src = np.clip(cos_src, -1.0, 1.0)

    vz_q = phys["descent_vz_cms"][q_clip]
    vz_d = phys["descent_vz_cms"][d_clip]
    vz_conflict = (vz_q * vz_d) < 0.0

    return {
        "cos_ee_3d": cos_3d,
        "angle_ee_3d_deg": ang_3d,
        "cos_ee_xy": cos_xy,
        "opp_xy_dir": (cos_xy < 0.0).astype(np.float32),
        "cos_src_3d": cos_src,
        "abs_d_obj_goal_dz_cm": np.abs(phys["obj_goal_dz_cm"][q_clip] - phys["obj_goal_dz_cm"][d_clip]),
        "signed_d_obj_goal_dz_cm": phys["obj_goal_dz_cm"][d_clip] - phys["obj_goal_dz_cm"][q_clip],
        "abs_d_ep_rel_dz_cm": np.abs(phys["ep_rel_dz_cm"][q_clip] - phys["ep_rel_dz_cm"][d_clip]),
        "signed_d_ep_rel_dz_cm": phys["ep_rel_dz_cm"][d_clip] - phys["ep_rel_dz_cm"][q_clip],
        "abs_d_obj_goal_dxy_cm": np.abs(phys["obj_goal_dxy_cm"][q_clip] - phys["obj_goal_dxy_cm"][d_clip]),
        "abs_d_vz_cms": np.abs(vz_q - vz_d),
        "signed_d_vz_cms": vz_d - vz_q,
        "vz_sign_conflict": vz_conflict.astype(np.float32),
        "abs_d_speed_cms": np.abs(phys["speed_ee_cms"][q_clip] - phys["speed_ee_cms"][d_clip]),
        "abs_d_decel_cms": np.abs(phys["pre_contact_decel_cms"][q_clip] - phys["pre_contact_decel_cms"][d_clip]),
        "abs_d_t_rel_s": np.abs(phys["time_to_release_s"][q_clip] - phys["time_to_release_s"][d_clip]),
        "abs_d_t_contact_s": np.abs(phys["time_to_contact_s"][q_clip] - phys["time_to_contact_s"][d_clip]),
        "same_macro_stage": (phys["macro_stage"][q_clip] == phys["macro_stage"][d_clip]).astype(np.float32),
        "same_task": (phys["task_id"][q_clip] == phys["task_id"][d_clip]).astype(np.float32),
        "q_bib": phys["is_bib"][q_clip],
        "d_bib": phys["is_bib"][d_clip],
    }


def _summarize_phys_dict(pm: Dict[str, np.ndarray], mask: np.ndarray) -> Dict[str, float]:
    out: Dict[str, float] = {"n": int(mask.sum())}
    if mask.sum() == 0:
        return out
    for k, v in pm.items():
        if k in ("q_bib", "d_bib"):
            continue
        arr = v[mask]
        out[k] = round(float(np.mean(arr)), 4)
    return out


@torch.inference_mode()
def evaluate_router_on_pool(
    model_key: str,
    model: torch.nn.Module,
    pool: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Run exact Router & Reuse Gain evaluation for one model on one clip pool."""
    spec = MODEL_SPECS[model_key]
    rk = spec["router_kind"]
    cc = pool["clip_curr"]
    cf = pool["clip_fut"]
    phys = pool["phys"]
    N = int(cc.shape[0])
    ep_ids = torch.from_numpy(phys["gid"]).to(device)

    # Encode all N clips in batches to obtain z_op, ctx_anchor, tgt_anchor (and top-8 active cells for D3/D6)
    bs = 128
    z_op_list, ctx_list, tgt_list, top_idx_list = [], [], [], []
    for s in range(0, N, bs):
        e = min(s + bs, N)
        c_b = cc[s:e].to(device=device, dtype=torch.float32)
        f_b = cf[s:e].to(device=device, dtype=torch.float32)
        b_full = model.local_encoder(c_b)
        z_op = b_full[..., OP_DIM:].float()  # (B, 32, 384)
        anc = model.encode_e38b_anchor_signals(c_b, None, f_b, None)
        ctx_a = anc["ctx_reuse"].float()
        tgt_a = anc["tgt_reuse"].float()
        if rk != "d2_chunk":
            gate, tidx, _, _ = compute_self_supervised_saliency(
                tgt_a, top_k=TOP_K_ACTIVE_CELLS, bg_floor=BG_SALIENCY_FLOOR
            )
            z_op = z_op * gate.unsqueeze(-1)
            top_idx_list.append(tidx)
        z_op_list.append(z_op)
        ctx_list.append(ctx_a)
        tgt_list.append(tgt_a)

    Z_op = torch.cat(z_op_list, dim=0)   # (N, 32, 384)
    Ctx = torch.cat(ctx_list, dim=0)     # (N, 32, 384)
    Tgt = torch.cat(tgt_list, dim=0)     # (N, 32, 384)
    rm = model.reuse_module

    if rk == "d2_chunk":
        # Chunk-level Global Router: N queries x N donors
        qn = F.normalize(rm.q_proj(Z_op), dim=-1, eps=1e-6)
        kn = F.normalize(rm.k_proj(Z_op), dim=-1, eps=1e-6)
        S = qn @ kn.T  # (N, N) raw cosine similarity
        W, _, valid, _, top1_idx = rm.compute_relation_weights(Z_op, Z_op, ep_ids, ep_ids)

        # Compute exact per-query Reuse Loss & Gain
        z_soft = torch.einsum("ij,jcd->icd", W, Z_op)
        z_t1 = Z_op[top1_idx]
        pred_soft = rm.forward_pred(Ctx, z_soft)
        pred_t1 = rm.forward_pred(Ctx, z_t1)
        pred_null = rm.forward_pred(Ctx, torch.zeros_like(Z_op))
        loss_soft = rm.per_sample_pred_loss(pred_soft, Tgt)
        loss_t1 = rm.per_sample_pred_loss(pred_t1, Tgt)
        loss_null = rm.per_sample_pred_loss(pred_null, Tgt)

        # Reverse Reuse Gain for top-1 pairs: gain(j* <- i) using query i as donor for j*!
        pred_rev_t1 = rm.forward_pred(Ctx[top1_idx], Z_op)
        loss_rev_t1 = rm.per_sample_pred_loss(pred_rev_t1, Tgt[top1_idx])
        gain_fwd_t1 = (loss_null - loss_t1).cpu().numpy()
        gain_rev_t1 = (loss_null[top1_idx] - loss_rev_t1).cpu().numpy()
        gain_soft = (loss_null - loss_soft).cpu().numpy()

        q_clip = np.arange(N, dtype=np.int64)
        d_clip_t1 = top1_idx.cpu().numpy()
        S_np = S.cpu().numpy()
        W_np = W.cpu().numpy()
        sim_t1 = S_np[np.arange(N), d_clip_t1]
        sim_rev_t1 = S_np[d_clip_t1, np.arange(N)]
        # Reciprocity on top-k
        topk_mask_np = W_np > 0
        recip_topk = topk_mask_np[d_clip_t1, np.arange(N)].astype(np.float32)
        recip_top1 = (d_clip_t1[d_clip_t1] == np.arange(N)).astype(np.float32)
        # Hub in-degree (sum of incoming weight W[:, j])
        in_weight = W_np.sum(axis=0)
        # Also compute top-5 weighted neighbor physical discrepancies
        topk_vals, topk_ids = torch.topk(W, k=min(5, N - 1), dim=-1)
        topk_vals = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-8)).cpu().numpy()
        topk_clip_ids = topk_ids.cpu().numpy()
    else:
        # Active-cell Cross-Position Global Router: N * 8 active cells
        top_idx = torch.cat(top_idx_list, dim=0)  # (N, 8)
        K_act = int(top_idx.shape[1])
        b_idx = torch.arange(N, device=device)[:, None].expand(N, K_act)
        z_flat = Z_op[b_idx, top_idx].reshape(N * K_act, OP_DIM)
        ctx_flat = Ctx[b_idx, top_idx].reshape(N * K_act, OP_DIM)
        tgt_flat = Tgt[b_idx, top_idx].reshape(N * K_act, OP_DIM)
        cell_flat = top_idx.reshape(N * K_act)
        ep_flat = ep_ids[:, None].expand(N, K_act).reshape(N * K_act)
        clip_of_cell = np.repeat(np.arange(N, dtype=np.int64), K_act)

        M_tot = z_flat.shape[0]
        sp_f = cell_flat % NUM_PATCHES_4X4
        cam_f = cell_flat // NUM_PATCHES_4X4
        z_det = detrend_2d_spatial_position(z_flat, sp_f)
        qn = F.normalize(rm.q_proj(z_det) + rm.cam_emb(cam_f), dim=-1, eps=1e-6)
        kn = F.normalize(rm.k_proj(z_det) + rm.cam_emb(cam_f), dim=-1, eps=1e-6)
        temp = rm.log_temp.exp().clamp(0.05, 0.50)

        # Compute top-k in chunks to keep VRAM super light (<1 GB)
        k_eff = int(rm.top_k_donors)
        top1_idx_list, top5_ids_list, top5_w_list = [], [], []
        sim_t1_list, sim_rev_list = [], []
        loss_soft_list, loss_t1_list, loss_null_list = [], [], []
        topk_sets_all: List[torch.Tensor] = []
        in_weight = np.zeros((M_tot,), dtype=np.float64)

        chunk_q = 1024
        for qs in range(0, M_tot, chunk_q):
            qe = min(qs + chunk_q, M_tot)
            scores_raw = qn[qs:qe] @ kn.T  # (cq, M_tot)
            valid = ep_flat[qs:qe, None] != ep_flat[None, :]
            scores_scaled = (scores_raw / temp).masked_fill(~valid, -1e9)
            tv, ti = torch.topk(scores_scaled, k=k_eff, dim=-1)  # (cq, k)
            w_k = torch.softmax(tv, dim=-1)  # (cq, k)
            t1 = ti[:, 0]
            top1_idx_list.append(t1)
            topk_sets_all.append(ti.cpu())

            # Soft & top1 reuse predictions
            z_k = z_flat[ti]  # (cq, k, 384)
            z_soft = (w_k.unsqueeze(-1) * z_k).sum(dim=1)
            z_t1 = z_flat[t1]
            c_q = ctx_flat[qs:qe]
            t_q = tgt_flat[qs:qe]
            cid_q = cell_flat[qs:qe]

            p_soft = rm.forward_pred(c_q, z_soft, cid_q)
            p_t1 = rm.forward_pred(c_q, z_t1, cid_q)
            p_null = rm.forward_pred(c_q, torch.zeros_like(z_soft), cid_q)
            loss_soft_list.append(rm.per_cell_pred_loss(p_soft, t_q))
            loss_t1_list.append(rm.per_cell_pred_loss(p_t1, t_q))
            loss_null_list.append(rm.per_cell_pred_loss(p_null, t_q))

            # Raw cosine sim(q_i, k_{j*}) and reverse sim(q_{j*}, k_i)
            s_fwd = scores_raw[torch.arange(qe - qs, device=device), t1]
            s_rev = (qn[t1] * kn[qs:qe]).sum(dim=-1)
            sim_t1_list.append(s_fwd)
            sim_rev_list.append(s_rev)

            # Top-5 weights & clip ids
            w5 = w_k[:, :5]
            w5 = w5 / w5.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            top5_w_list.append(w5.cpu().numpy())
            top5_ids_list.append(clip_of_cell[ti[:, :5].cpu().numpy()])

            # Accumulate incoming donor weights
            ti_np = ti.cpu().numpy().reshape(-1)
            wk_np = w_k.cpu().numpy().reshape(-1)
            np.add.at(in_weight, ti_np, wk_np)

        top1_all = torch.cat(top1_idx_list, dim=0)
        loss_soft = torch.cat(loss_soft_list, dim=0)
        loss_t1 = torch.cat(loss_t1_list, dim=0)
        loss_null = torch.cat(loss_null_list, dim=0)
        sim_t1 = torch.cat(sim_t1_list, dim=0).cpu().numpy()
        sim_rev_t1 = torch.cat(sim_rev_list, dim=0).cpu().numpy()

        # Reverse Reuse Gain for top-1 pairs: gain(j* <- i)
        loss_rev_list = []
        for qs in range(0, M_tot, chunk_q):
            qe = min(qs + chunk_q, M_tot)
            t1_b = top1_all[qs:qe]
            p_rev = rm.forward_pred(ctx_flat[t1_b], z_flat[qs:qe], cell_flat[t1_b])
            loss_rev_list.append(rm.per_cell_pred_loss(p_rev, tgt_flat[t1_b]))
        loss_rev_t1 = torch.cat(loss_rev_list, dim=0)

        gain_soft = (loss_null - loss_soft).cpu().numpy()
        gain_fwd_t1 = (loss_null - loss_t1).cpu().numpy()
        gain_rev_t1 = (loss_null[top1_all] - loss_rev_t1).cpu().numpy()

        t1_np = top1_all.cpu().numpy()
        topk_mat = torch.cat(topk_sets_all, dim=0).numpy()  # (M_tot, k_eff)
        recip_topk = np.array([i in topk_mat[t1_np[i]] for i in range(M_tot)], dtype=np.float32)
        recip_top1 = (t1_np[t1_np] == np.arange(M_tot)).astype(np.float32)

        q_clip = clip_of_cell
        d_clip_t1 = clip_of_cell[t1_np]
        topk_vals = np.concatenate(top5_w_list, axis=0)
        topk_clip_ids = np.concatenate(top5_ids_list, axis=0)

    # 1. Top-1 Physical Compatibility (All, BiB, Non-BiB)
    pm_t1 = _pair_phys_metrics(q_clip, d_clip_t1, phys)
    q_bib = pm_t1["q_bib"]
    d_bib = pm_t1["d_bib"]

    # Same-stage Random Baseline (matched sample size & stage distribution!)
    rng_b = np.random.default_rng(777)
    rand_d = np.zeros_like(d_clip_t1)
    by_stage = {st: np.where(phys["macro_stage"] == st)[0] for st in np.unique(phys["macro_stage"])}
    for idx_i in range(len(q_clip)):
        qc = int(q_clip[idx_i])
        st = int(phys["macro_stage"][qc])
        cands = by_stage[st]
        pick = int(cands[rng_b.integers(0, len(cands))])
        if pick == qc and len(cands) > 1:
            pick = int(cands[(np.where(cands == pick)[0][0] + 1) % len(cands)])
        rand_d[idx_i] = pick
    pm_rand = _pair_phys_metrics(q_clip, rand_d, phys)

    # 2. Top-5 W-weighted Physical Compatibility (for key physical metrics)
    w5_metrics: Dict[str, Dict[str, float]] = {}
    w5_accum = {k: np.zeros(len(q_clip), dtype=np.float64) for k in (
        "angle_ee_3d_deg", "opp_xy_dir", "abs_d_obj_goal_dz_cm", "abs_d_ep_rel_dz_cm",
        "abs_d_vz_cms", "vz_sign_conflict", "abs_d_t_rel_s", "same_macro_stage",
    )}
    for k_i in range(topk_clip_ids.shape[1]):
        pm_k = _pair_phys_metrics(q_clip, topk_clip_ids[:, k_i], phys)
        wk = topk_vals[:, k_i]
        for mk_n in w5_accum:
            w5_accum[mk_n] += wk * pm_k[mk_n]
    for sl_name, mask in (("all", np.ones(len(q_clip), dtype=bool)), ("bib", q_bib), ("non_bib", ~q_bib)):
        w5_metrics[sl_name] = {mk_n: round(float(w5_accum[mk_n][mask].mean()), 4) for mk_n in w5_accum}

    # 3. High-Gain / High-Similarity Stratification (Q4 vs Q1 + Spearman ρ)
    incompat_keys = [
        "angle_ee_3d_deg",
        "opp_xy_dir",
        "abs_d_obj_goal_dz_cm",
        "abs_d_ep_rel_dz_cm",
        "abs_d_vz_cms",
        "vz_sign_conflict",
        "abs_d_decel_cms",
        "abs_d_t_rel_s",
    ]
    def _stratify_by(score: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
        sc = score[mask]
        q25, q75 = np.percentile(sc, [25, 75])
        m_q1 = mask & (score <= q25)
        m_q4 = mask & (score >= q75)
        corr = {}
        for k in incompat_keys:
            r_val, p_val = spearmanr(score[mask], pm_t1[k][mask])
            corr[k] = {
                "spearman_r": round(float(r_val), 4) if np.isfinite(r_val) else 0.0,
                "p": round(float(p_val), 6) if np.isfinite(p_val) else 1.0,
                "q1_mean": round(float(pm_t1[k][m_q1].mean()), 4),
                "q4_mean": round(float(pm_t1[k][m_q4].mean()), 4),
            }
        return {
            "score_q1_mean": round(float(score[m_q1].mean()), 4),
            "score_q4_mean": round(float(score[m_q4].mean()), 4),
            "metrics": corr,
        }

    all_m = np.ones(len(q_clip), dtype=bool)
    gain_strat = {
        "all": _stratify_by(gain_soft, all_m),
        "bib": _stratify_by(gain_soft, q_bib),
    }
    sim_strat = {
        "all": _stratify_by(sim_t1, all_m),
        "bib": _stratify_by(sim_t1, q_bib),
    }

    # 4. Directional Asymmetry Audit
    base_bib_rate = float(phys["is_bib"].mean())
    base_nbib_rate = 1.0 - base_bib_rate
    p_d_nbib_given_q_bib = float((~d_bib[q_bib]).mean()) if q_bib.any() else 0.0
    p_d_bib_given_q_nbib = float((d_bib[~q_bib]).mean()) if (~q_bib).any() else 0.0

    m_bib_to_nbib = q_bib & (~d_bib)
    m_nbib_to_bib = (~q_bib) & d_bib
    m_bib_to_bib = q_bib & d_bib

    # Gini coefficient of incoming donor weights (hubness)
    iw = np.sort(in_weight)
    n_iw = len(iw)
    gini = float((2.0 * np.sum(np.arange(1, n_iw + 1) * iw) / max(n_iw * np.sum(iw), 1e-12)) - (n_iw + 1.0) / n_iw)

    asymmetry = {
        "router_sim_fwd_mean": round(float(sim_t1.mean()), 4),
        "router_sim_rev_mean": round(float(sim_rev_t1.mean()), 4),
        "router_sim_abs_asym": round(float(np.abs(sim_t1 - sim_rev_t1).mean()), 4),
        "router_sim_fwd_rev_corr": round(float(np.corrcoef(sim_t1, sim_rev_t1)[0, 1]), 4),
        "recip_top1_pct": round(100.0 * float(recip_top1.mean()), 2),
        "recip_topk_pct": round(100.0 * float(recip_topk.mean()), 2),
        "donor_hub_gini": round(gini, 4),
        "donor_max_in_weight": round(float(in_weight.max()), 3),
        "gain_soft_mean": round(float(gain_soft.mean()), 4),
        "gain_fwd_t1_mean": round(float(gain_fwd_t1.mean()), 4),
        "gain_rev_t1_mean": round(float(gain_rev_t1.mean()), 4),
        "gain_abs_asym": round(float(np.abs(gain_fwd_t1 - gain_rev_t1).mean()), 4),
        "gain_fwd_rev_corr": round(float(np.corrcoef(gain_fwd_t1, gain_rev_t1)[0, 1]), 4),
        "base_bib_frac": round(base_bib_rate, 4),
        "p_donor_nbib_given_q_bib": round(p_d_nbib_given_q_bib, 4),
        "lift_bib_to_nbib": round(p_d_nbib_given_q_bib / max(base_nbib_rate, 1e-6), 4),
        "p_donor_bib_given_q_nbib": round(p_d_bib_given_q_nbib, 4),
        "lift_nbib_to_bib": round(p_d_bib_given_q_nbib / max(base_bib_rate, 1e-6), 4),
        "cross_class_signed_bias": {
            "bib_to_nbib": {
                "n": int(m_bib_to_nbib.sum()),
                "gain_fwd_t1": round(float(gain_fwd_t1[m_bib_to_nbib].mean()), 4) if m_bib_to_nbib.any() else None,
                "gain_rev_t1": round(float(gain_rev_t1[m_bib_to_nbib].mean()), 4) if m_bib_to_nbib.any() else None,
                "signed_d_ep_rel_dz_cm": round(float(pm_t1["signed_d_ep_rel_dz_cm"][m_bib_to_nbib].mean()), 4) if m_bib_to_nbib.any() else None,
                "signed_d_obj_goal_dz_cm": round(float(pm_t1["signed_d_obj_goal_dz_cm"][m_bib_to_nbib].mean()), 4) if m_bib_to_nbib.any() else None,
                "signed_d_vz_cms": round(float(pm_t1["signed_d_vz_cms"][m_bib_to_nbib].mean()), 4) if m_bib_to_nbib.any() else None,
                "abs_d_ep_rel_dz_cm": round(float(pm_t1["abs_d_ep_rel_dz_cm"][m_bib_to_nbib].mean()), 4) if m_bib_to_nbib.any() else None,
                "abs_d_t_rel_s": round(float(pm_t1["abs_d_t_rel_s"][m_bib_to_nbib].mean()), 4) if m_bib_to_nbib.any() else None,
            },
            "nbib_to_bib": {
                "n": int(m_nbib_to_bib.sum()),
                "gain_fwd_t1": round(float(gain_fwd_t1[m_nbib_to_bib].mean()), 4) if m_nbib_to_bib.any() else None,
                "gain_rev_t1": round(float(gain_rev_t1[m_nbib_to_bib].mean()), 4) if m_nbib_to_bib.any() else None,
                "signed_d_ep_rel_dz_cm": round(float(pm_t1["signed_d_ep_rel_dz_cm"][m_nbib_to_bib].mean()), 4) if m_nbib_to_bib.any() else None,
                "signed_d_obj_goal_dz_cm": round(float(pm_t1["signed_d_obj_goal_dz_cm"][m_nbib_to_bib].mean()), 4) if m_nbib_to_bib.any() else None,
                "signed_d_vz_cms": round(float(pm_t1["signed_d_vz_cms"][m_nbib_to_bib].mean()), 4) if m_nbib_to_bib.any() else None,
                "abs_d_ep_rel_dz_cm": round(float(pm_t1["abs_d_ep_rel_dz_cm"][m_nbib_to_bib].mean()), 4) if m_nbib_to_bib.any() else None,
                "abs_d_t_rel_s": round(float(pm_t1["abs_d_t_rel_s"][m_nbib_to_bib].mean()), 4) if m_nbib_to_bib.any() else None,
            },
            "bib_to_bib": {
                "n": int(m_bib_to_bib.sum()),
                "gain_fwd_t1": round(float(gain_fwd_t1[m_bib_to_bib].mean()), 4) if m_bib_to_bib.any() else None,
                "abs_d_ep_rel_dz_cm": round(float(pm_t1["abs_d_ep_rel_dz_cm"][m_bib_to_bib].mean()), 4) if m_bib_to_bib.any() else None,
                "abs_d_t_rel_s": round(float(pm_t1["abs_d_t_rel_s"][m_bib_to_bib].mean()), 4) if m_bib_to_bib.any() else None,
            },
        },
    }

    return {
        "n_queries": int(len(q_clip)),
        "top1": {
            "all": _summarize_phys_dict(pm_t1, all_m),
            "bib": _summarize_phys_dict(pm_t1, q_bib),
            "non_bib": _summarize_phys_dict(pm_t1, ~q_bib),
        },
        "top5_weighted": w5_metrics,
        "random_same_stage_baseline": {
            "all": _summarize_phys_dict(pm_rand, all_m),
            "bib": _summarize_phys_dict(pm_rand, q_bib),
        },
        "gain_stratified": gain_strat,
        "sim_stratified": sim_strat,
        "asymmetry": asymmetry,
    }


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D6.1 Part 4: Reuse Router Pairing Quality Diagnosis")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()

    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()

    with open(D61_GT_DIR / "combo_fine_gt.pkl", "rb") as f:
        episodes: Dict[int, Dict[str, Any]] = pickle.load(f)

    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    pools = {
        "release_phase": _build_pool_clips(episodes, p4x4_idx, mode="release", seed=args.seed),
        "natural_stage": _build_pool_clips(episodes, p4x4_idx, mode="natural", seed=args.seed),
    }
    print(f"[D6.1 Part4] Built 2 held-out val+test pools (N=1,170 eps each) in {time.monotonic()-t0:.1f}s", flush=True)

    summary: Dict[str, Any] = {
        "meta": {
            "seed": args.seed,
            "n_episodes_per_pool": int(pools["release_phase"]["clip_curr"].shape[0]),
            "n_bib_per_pool": int(pools["release_phase"]["phys"]["is_bib"].sum()),
            "n_non_bib_per_pool": int((~pools["release_phase"]["phys"]["is_bib"]).sum()),
        },
        "models": {},
    }

    for mk in REUSE_MODELS:
        t_m = time.monotonic()
        model = _load_reuse_model_ema(mk, device=device)
        summary["models"][mk] = {"label": MODEL_SPECS[mk]["label"], "pools": {}}
        for pname, pool in pools.items():
            res = evaluate_router_on_pool(mk, model, pool, device=device)
            summary["models"][mk]["pools"][pname] = res
            t1 = res["top1"]["all"]
            rb = res["random_same_stage_baseline"]["all"]
            asym = res["asymmetry"]
            gs = res["gain_stratified"]["all"]["metrics"]
            print(
                f"[{mk:13s} | {pname:13s}] "
                f"ang3D={t1['angle_ee_3d_deg']:.1f}°(rand {rb['angle_ee_3d_deg']:.1f}°) "
                f"oppXY={t1['opp_xy_dir']*100:.1f}% | "
                f"|ΔrelZ|={t1['abs_d_ep_rel_dz_cm']:.2f}cm(Q4 {gs['abs_d_ep_rel_dz_cm']['q4_mean']:.2f} vs Q1 {gs['abs_d_ep_rel_dz_cm']['q1_mean']:.2f}, ρ={gs['abs_d_ep_rel_dz_cm']['spearman_r']:+.3f}) | "
                f"|Δvz|={t1['abs_d_vz_cms']:.1f}cm/s(conf {t1['vz_sign_conflict']*100:.1f}%) | "
                f"|ΔtRel|={t1['abs_d_t_rel_s']:.2f}s | "
                f"recipTop1={asym['recip_top1_pct']:.1f}% BiB->NBiB={asym['p_donor_nbib_given_q_bib']*100:.1f}%",
                flush=True,
            )
        del model
        torch.cuda.empty_cache()
        print(f"[D6.1 Part4] Finished {mk} in {time.monotonic()-t_m:.1f}s", flush=True)

    out_json = D61_DIAG4_DIR / "reuse_pairing_summary.json"
    atomic_write_json(summary, out_json)
    print(f"[D6.1 Part4 DONE] Saved -> {out_json} (total {time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
