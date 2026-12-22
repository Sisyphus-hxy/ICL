#!/usr/bin/env python3
"""D11 Phase 0 — Donor Compatibility, Trajectory Extension, Matcher Comparison & 64x4 Sampling Audit.

Strictly Val-Only (ZERO test episodes ever touched). Semantic labels (stage, object, goal,
layout, task) are used ONLY for post-hoc evaluation and NEVER for matching or sampling.

Audits all 5 Phase 0 items:
  1. D3 Top-1 / Top-4 / Top-16 donor compatibility rates:
       - current stage, interacted object / source, future goal (exact & loc / step1 / step2),
         cross-layout rate, and subsequent-stage compatibility (`stage[j+1] == stage[i+1]` &
         `same_future_goal`).
  2. Trajectory-level extension & local-vs-intent mismatch:
       - Given locally compatible donors (`same_stage`, and `same_stage & ee_dir_cos > 0.5`),
         measures what fraction has a DIFFERENT future goal (`diff_goal` / `diff_step2`),
         broken down by query stage (early/approach/grasp vs mid/carry vs late/release).
  3. Label-free donor matcher comparison (strictly `clip_curr` 16-frame visible info, ZERO `clip_fut`):
       - D3 original Router (cell-level active-cell Top-8 w/ `clip_curr` saliency + chunk-pooled)
       - D3 `z_op` (fg-pooled, cam1-weighted, 2D-detrended)
       - Stage-1 4K Frozen Anchor `E0(clip_curr)` (`z_op_0`, `full_0`) — available from step 4,000!
       - Frozen DINO visual dynamic descriptors (`dino_fg_delta`, `dino_cam1_dyn`,
         `dino_ms_curr` coarse+mid+fine_curr, `dino_ctx_dyn`)
       - Combinations: `E0_zop + dino_fg_delta`, `E0_zop + dino_ms_curr`, `D3_router + dino_fg_delta`
       - Also checks same-layout vs cross-layout balance so background similarity is not a shortcut!
  4. 64x4 Stratified Sampling Audit (100 simulated B=256 batches: 44 Chain + 20 Combo & per-BM):
       - Compares Uniform 4-Quartile vs Visual-Dynamic-Weighted 4-Quartile sampling.
       - Reports stage coverage per trajectory, release/goal-interaction coverage,
         donor coverage, unique donor trajectory diversity, hubness (max in-degree),
         and match quality inside 64x4 batches (63x4 = 252 candidates).
  5. Query-only vs Donor Oracle R^2 sanity audit on `tgt_reuse` (all-32 cells vs Top-8 active cells;
     1-frame vs 2-frame `[k-1, k]` vs `[k, k+1]` Query) to quantify anti-shortcut headroom.
  6. Automatic consistency verification of D10.1 report (`report_consistency.py`).
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINO_DIM,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
)
from exp_d.d3 import BG_SALIENCY_FLOOR, CELL_TOP_K_DONORS, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import D3BehaviorModel, compute_self_supervised_saliency, detrend_2d_spatial_position
from exp_d.d10.multiscale_signals import (
    CAM1_CENTER_LIST,
    CENTER_4X4_LIST,
    compute_curr_fg_weights,
    extract_curr_context_descriptor,
    extract_multiscale_visual_targets,
    pool_zop_views,
)
from exp_d.d10.phase0_diag import D8_VAL_GT_PKL, load_chain_val_dataset, load_combo_val_dataset

from exp_d.d11 import (
    CHAIN_EPS_PER_BATCH,
    CHUNKS_PER_EPISODE,
    COMBO_EPS_PER_BATCH,
    D2_STAGE1_CKPT,
    D3_CELL_REUSE_FULL_CKPT,
    D11_PHASE0_DIR,
    ensure_dirs,
)
from exp_d.d11.report_consistency import assert_d101_report_markdown_consistent


def _parse_chain_task_parts(task: str) -> Tuple[str, str, str]:
    rest = task.split("/", 1)[1] if "/" in task else task
    base = re.sub(r"_\d+$", "", rest)
    if "_and_then_" in rest:
        s1, s2 = rest.split("_and_then_", 1)
    elif "_and_" in rest:
        s1, s2 = rest.split("_and_", 1)
    else:
        s1, s2 = base, base
    return base, re.sub(r"_\d+$", "", s1), re.sub(r"_\d+$", "", s2)


def _enrich_metadata(ds: Dict[str, Any]) -> Dict[str, Any]:
    """Attach next-chunk pointers, episode chunk lengths, and Chain step1/step2/future-obj IDs."""
    N = int(ds["N"])
    ep_gid = ds["ep_gid"]
    ch_m = ds["ch_m"]

    # Map (ep_gid, m) -> index
    ep_to_m = collections.defaultdict(dict)
    for i in range(N):
        ep_to_m[int(ep_gid[i])][int(ch_m[i])] = i

    ep_M = np.zeros(N, dtype=np.int64)
    next_idx = np.full(N, -1, dtype=np.int64)
    rel_pos = np.zeros(N, dtype=np.float32)
    for g, mp in ep_to_m.items():
        m_max = max(mp.keys()) + 1
        for m, idx in mp.items():
            ep_M[idx] = m_max
            rel_pos[idx] = float(m) / float(max(m_max - 1, 1))
            if (m + 1) in mp:
                next_idx[idx] = mp[m + 1]

    ds["ep_M"] = ep_M
    ds["next_idx"] = next_idx
    ds["rel_pos"] = rel_pos
    ds["ep_to_indices"] = {g: np.array([mp[m] for m in sorted(mp.keys())], dtype=np.int64) for g, mp in ep_to_m.items()}

    # Stage key unified
    ds["stage"] = ds["stage_idx"]
    ds["ee_dir_3d"] = ds["phys"]["mid_ee_dir_3d"]
    if ds["name"] != "combination":
        with open(D8_VAL_GT_PKL, "rb") as f:
            d8 = pickle.load(f)
        ch_eps = d8["benchmarks"]["chain"]["episodes"]
        base_s, s1_s, s2_s = {}, {}, {}
        for g in np.unique(ep_gid):
            b, s1, s2 = _parse_chain_task_parts(str(ch_eps[int(g)]["task"]))
            base_s[int(g)] = b
            s1_s[int(g)] = s1
            s2_s[int(g)] = s2
        b2i = {x: i for i, x in enumerate(sorted(set(base_s.values())))}
        s12i = {x: i for i, x in enumerate(sorted(set(s1_s.values())))}
        s22i = {x: i for i, x in enumerate(sorted(set(s2_s.values())))}
        ds["base_task_id"] = np.array([b2i[base_s[int(g)]] for g in ep_gid], dtype=np.int64)
        ds["step1_id"] = np.array([s12i[s1_s[int(g)]] for g in ep_gid], dtype=np.int64)
        ds["step2_id"] = np.array([s22i[s2_s[int(g)]] for g in ep_gid], dtype=np.int64)

        # Future interacted object in trajectory (majority obj among remaining chunks > m)
        fut_obj = np.full(N, -1, dtype=np.int64)
        oc = ds["obj_cat_id"]
        for g, idxs in ds["ep_to_indices"].items():
            for pos_k, idx in enumerate(idxs):
                if pos_k + 1 < len(idxs):
                    fut_obj[idx] = int(oc[idxs[pos_k + 1]])
                else:
                    fut_obj[idx] = int(oc[idx])
        ds["next_obj_id"] = fut_obj
    return ds


@torch.inference_mode()
def extract_all_features(
    ds: Dict[str, Any],
    d3_model: D3BehaviorModel,
    device: torch.device,
    batch_size: int = 256,
) -> Dict[str, Any]:
    """Extract D3 Router/Encoder, Stage-1 E0 Anchor, and pure frozen DINO visual descriptors.

    Strictly separates `clip_curr`-only descriptors from `tgt_reuse` (which is used ONLY to
    audit original D3-CellReuse behavior and Query-only R^2, NEVER for D11 matching!).
    """
    N = int(ds["N"])
    cc_all = ds["clip_curr"]
    cf_all = ds["clip_fut"]

    # Storage buffers on CPU float32
    d3_zop_fg = torch.empty((N, OP_DIM), dtype=torch.float32)
    d3_zop_c1 = torch.empty((N, OP_DIM), dtype=torch.float32)
    d3_zop_32 = torch.empty((N, NUM_SPATIAL_TOKENS, OP_DIM), dtype=torch.float16)
    d3_q_chunk = torch.empty((N, 256), dtype=torch.float32)
    d3_k_chunk = torch.empty((N, 256), dtype=torch.float32)

    e0_zop_fg = torch.empty((N, OP_DIM), dtype=torch.float32)
    e0_zop_c0 = torch.empty((N, OP_DIM), dtype=torch.float32)
    e0_zop_c1 = torch.empty((N, OP_DIM), dtype=torch.float32)
    e0_full_fg = torch.empty((N, DINO_DIM), dtype=torch.float32)
    tgt_reuse_all = torch.empty((N, NUM_SPATIAL_TOKENS, OP_DIM), dtype=torch.float16)
    ctx_reuse_all = torch.empty((N, NUM_SPATIAL_TOKENS, OP_DIM), dtype=torch.float16)

    dino_fg_delta = torch.empty((N, 3 * DINO_DIM), dtype=torch.float32)
    dino_cam1_dyn = torch.empty((N, 2 * DINO_DIM), dtype=torch.float32)
    dino_ctx_desc = torch.empty((N, 3 * DINO_DIM), dtype=torch.float32)
    dino_ms_raw = torch.empty((N, 56 + 88 + 960), dtype=torch.float32)
    dino_motion_energy = torch.empty((N,), dtype=torch.float32)
    curr_w_all = torch.empty((N, NUM_SPATIAL_TOKENS), dtype=torch.float32)

    rm = d3_model.reuse_module
    sp_ids_32 = torch.arange(NUM_SPATIAL_TOKENS, device=device) % NUM_PATCHES_4X4
    cam_ids_32 = torch.arange(NUM_SPATIAL_TOKENS, device=device) // NUM_PATCHES_4X4

    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        B = e - s
        cc = cc_all[s:e].to(device=device, dtype=torch.float32)
        cf = cf_all[s:e].to(device=device, dtype=torch.float32)

        # 1. Pure current-block DINO saliency & multi-scale visual descriptors (ZERO clip_fut!)
        w_all, w_c0, w_c1 = compute_curr_fg_weights(cc)
        curr_w_all[s:e] = w_all.cpu()

        x_n = F.normalize(cc, dim=-1, eps=1e-6)  # (B, 4, 2, 16, 768)
        step_e = (x_n[:, 1:] - x_n[:, :-1]).norm(dim=-1).mean(dim=(1, 2, 3))
        net_e = (x_n[:, 3] - x_n[:, 0]).norm(dim=-1).mean(dim=(1, 2))
        dino_motion_energy[s:e] = (0.5 * step_e + 0.5 * net_e).cpu()

        # Foreground-weighted temporal delta (x3 - x0) + mid-delta (x2 - x0) across cam0, cam1, cam1_ctr
        dx = (x_n[:, 3] - x_n[:, 0]) + 0.5 * (x_n[:, 2] - x_n[:, 1])  # (B, 2, 16, 768)
        dx_c0 = F.normalize((dx[:, 0] * w_c0.unsqueeze(-1)).sum(dim=1), dim=-1, eps=1e-6)
        dx_c1 = F.normalize((dx[:, 1] * w_c1.unsqueeze(-1)).sum(dim=1), dim=-1, eps=1e-6)
        dx_c1_ctr = F.normalize(dx[:, 1, CENTER_4X4_LIST].mean(dim=1), dim=-1, eps=1e-6)
        dino_fg_delta[s:e] = F.normalize(torch.cat([dx_c0, dx_c1, dx_c1_ctr], dim=-1), dim=-1, eps=1e-6).cpu()

        # Wrist camera (cam1) foreground appearance + delta (layout-invariant interaction cue)
        app_c1 = F.normalize((x_n[:, 0, 1] * w_c1.unsqueeze(-1)).sum(dim=1), dim=-1, eps=1e-6)
        dino_cam1_dyn[s:e] = F.normalize(torch.cat([0.6 * app_c1, dx_c1], dim=-1), dim=-1, eps=1e-6).cpu()

        # Frame-0 static context descriptor
        ctx_d = extract_curr_context_descriptor(cc)
        dino_ctx_desc[s:e] = ctx_d.cpu()

        # D10 multi-scale strictly-current-block descriptors (clip_fut=None!)
        ms = extract_multiscale_visual_targets(cc, clip_fut=None)
        dino_ms_raw[s:e] = torch.cat([ms["coarse"], ms["mid"], ms["fine"]], dim=-1).cpu()

        # 2. D3 16K EMA Encoder & Stage-1 4K Frozen Anchor E0 (strictly on clip_curr!)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            b_d3 = d3_model.encode_local_behavior(cc).float()
            b_e0 = d3_model.anchor_encoder(cc).float()
        anc = d3_model.encode_e38b_anchor_signals(cc, None, cf, None)
        tgt_reuse_all[s:e] = anc["tgt_reuse"].half().cpu()
        ctx_reuse_all[s:e] = anc["ctx_reuse"].half().cpu()

        zop_d3 = b_d3[:, :, CTX_DIM:]  # (B, 32, 384)
        zop_e0 = b_e0[:, :, CTX_DIM:]
        zctx_e0 = b_e0[:, :, :CTX_DIM]
        d3_zop_32[s:e] = zop_d3.half().cpu()

        v_d3 = pool_zop_views(zop_d3, cc, w_all=w_all, w_cam0=w_c0, w_cam1=w_c1)
        d3_zop_fg[s:e] = F.normalize(v_d3["fg_pool"], dim=-1, eps=1e-6).cpu()
        d3_zop_c1[s:e] = F.normalize(v_d3["cam1"], dim=-1, eps=1e-6).cpu()

        v_e0 = pool_zop_views(zop_e0, cc, w_all=w_all, w_cam0=w_c0, w_cam1=w_c1)
        e0_zop_fg[s:e] = F.normalize(v_e0["fg_pool"], dim=-1, eps=1e-6).cpu()
        e0_zop_c0[s:e] = F.normalize(v_e0["cam0"], dim=-1, eps=1e-6).cpu()
        e0_zop_c1[s:e] = F.normalize(v_e0["cam1"], dim=-1, eps=1e-6).cpu()
        e0_full_p = (b_e0 * w_all.unsqueeze(-1)).sum(dim=1)
        e0_full_fg[s:e] = F.normalize(e0_full_p, dim=-1, eps=1e-6).cpu()

        # D3 Router chunk-level projection using strictly clip_curr fg weights (no clip_fut!)
        # Project all 32 cells through D3 q_proj/k_proj + cam_emb, then fg-pool
        z_flat = zop_d3.reshape(B * NUM_SPATIAL_TOKENS, OP_DIM)
        sp_b = sp_ids_32.unsqueeze(0).expand(B, -1).reshape(-1)
        cam_b = cam_ids_32.unsqueeze(0).expand(B, -1).reshape(-1)
        z_det = detrend_2d_spatial_position(z_flat, sp_b)
        q_c = F.normalize(rm.q_proj(z_det) + rm.cam_emb(cam_b), dim=-1, eps=1e-6).reshape(B, NUM_SPATIAL_TOKENS, 256)
        k_c = F.normalize(rm.k_proj(z_det) + rm.cam_emb(cam_b), dim=-1, eps=1e-6).reshape(B, NUM_SPATIAL_TOKENS, 256)
        d3_q_chunk[s:e] = F.normalize((q_c * w_all.unsqueeze(-1)).sum(dim=1), dim=-1, eps=1e-6).cpu()
        d3_k_chunk[s:e] = F.normalize((k_c * w_all.unsqueeze(-1)).sum(dim=1), dim=-1, eps=1e-6).cpu()

    # Standardize dino_ms_raw across val dataset (simulating EMA standardization)
    mu = dino_ms_raw.mean(dim=0, keepdim=True)
    sd = dino_ms_raw.std(dim=0, keepdim=True).clamp_min(1e-3)
    ms_std = ((dino_ms_raw - mu) / sd).clamp(-6.0, 6.0)
    # Weight coarse(56), mid(88), fine(960) equally by L2-normalizing each scale block
    ms_c = F.normalize(ms_std[:, :56], dim=-1, eps=1e-6)
    ms_m = F.normalize(ms_std[:, 56 : 56 + 88], dim=-1, eps=1e-6)
    ms_f = F.normalize(ms_std[:, 56 + 88 :], dim=-1, eps=1e-6)
    dino_ms_curr = F.normalize(torch.cat([ms_c, ms_m, ms_f], dim=-1), dim=-1, eps=1e-6)

    # Also build combined descriptors
    e0_view = F.normalize(torch.cat([e0_zop_c0, e0_zop_c1], dim=-1), dim=-1, eps=1e-6)
    e0_plus_fgdelta = F.normalize(torch.cat([e0_view, dino_fg_delta], dim=-1), dim=-1, eps=1e-6)
    e0_plus_ms = F.normalize(torch.cat([e0_view, dino_ms_curr], dim=-1), dim=-1, eps=1e-6)
    e0_plus_c1dyn = F.normalize(torch.cat([e0_view, dino_cam1_dyn], dim=-1), dim=-1, eps=1e-6)
    dino_ctx_dyn = F.normalize(torch.cat([0.5 * dino_ctx_desc, dino_fg_delta], dim=-1), dim=-1, eps=1e-6)
    d3_plus_fgdelta = F.normalize(torch.cat([d3_zop_fg, dino_fg_delta], dim=-1), dim=-1, eps=1e-6)

    return {
        "d3_zop_32": d3_zop_32,
        "tgt_reuse": tgt_reuse_all,
        "ctx_reuse": ctx_reuse_all,
        "curr_w_all": curr_w_all,
        "dino_motion_energy": dino_motion_energy.numpy(),
        "descriptors": {
            "d3_router_chunk": (d3_q_chunk, d3_k_chunk),
            "d3_zop_fg": (d3_zop_fg, d3_zop_fg),
            "d3_zop_c1": (d3_zop_c1, d3_zop_c1),
            "e0_zop_fg": (e0_zop_fg, e0_zop_fg),
            "e0_zop_view": (e0_view, e0_view),
            "e0_zop_c1": (e0_zop_c1, e0_zop_c1),
            "e0_full_fg": (e0_full_fg, e0_full_fg),
            "dino_fg_delta": (dino_fg_delta, dino_fg_delta),
            "dino_cam1_dyn": (dino_cam1_dyn, dino_cam1_dyn),
            "dino_ms_curr": (dino_ms_curr, dino_ms_curr),
            "dino_ctx_dyn": (dino_ctx_dyn, dino_ctx_dyn),
            "e0_plus_fgdelta": (e0_plus_fgdelta, e0_plus_fgdelta),
            "e0_plus_ms": (e0_plus_ms, e0_plus_ms),
            "e0_plus_c1dyn": (e0_plus_c1dyn, e0_plus_c1dyn),
            "d3_plus_fgdelta": (d3_plus_fgdelta, d3_plus_fgdelta),
        },
    }


def _eval_donor_indices(
    ds: Dict[str, Any],
    q_idx: np.ndarray,
    d_topk: np.ndarray,  # (Nq, K) chunk indices in ds
    ks: Tuple[int, ...] = (1, 4, 16),
) -> Dict[str, Any]:
    """Compute post-hoc semantic compatibility metrics for Top-K donors on Combo or Chain."""
    bm = ds["name"]
    stage = ds["stage"]
    next_idx = ds["next_idx"]
    ee_dir = ds["ee_dir_3d"]  # (N, 3)

    q_st = stage[q_idx]  # (Nq,)
    q_nxt = next_idx[q_idx]  # (Nq,)
    has_q_nxt = q_nxt >= 0
    q_nxt_st = np.where(has_q_nxt, stage[np.maximum(q_nxt, 0)], -1)
    q_dir = ee_dir[q_idx]  # (Nq, 3)

    out: Dict[str, Any] = {}
    for k in ks:
        kk = min(k, d_topk.shape[1])
        dk = d_topk[:, :kk]  # (Nq, kk)
        d_st = stage[dk]
        same_stage = (d_st == q_st[:, None])

        # Local motion direction alignment
        d_dir = ee_dir[dk]  # (Nq, kk, 3)
        dir_cos = (q_dir[:, None, :] * d_dir).sum(axis=-1)
        local_motion_sim = same_stage & (dir_cos > 0.5)

        # Next-chunk stage compatibility (when both q and d have a next chunk)
        d_nxt = next_idx[dk]
        both_nxt = has_q_nxt[:, None] & (d_nxt >= 0)
        d_nxt_st = np.where(d_nxt >= 0, stage[np.maximum(d_nxt, 0)], -2)
        same_next_stage = np.where(both_nxt, (d_nxt_st == q_nxt_st[:, None]), False)

        # Relative progress difference
        rel_diff = np.abs(ds["rel_pos"][dk] - ds["rel_pos"][q_idx][:, None])

        if bm == "combination":
            same_src = ds["sloc_id"][dk] == ds["sloc_id"][q_idx][:, None]
            cross_src = ~same_src
            same_gloc = ds["gloc_id"][dk] == ds["gloc_id"][q_idx][:, None]
            same_bib = ds["is_bib"][dk] == ds["is_bib"][q_idx][:, None]
            same_goal_exact = same_gloc & same_bib
            same_task = ds["task_id"][dk] == ds["task_id"][q_idx][:, None]

            # Trajectory extension: conditional on local compatibility, does future goal match or differ?
            m_ss = same_stage
            m_lm = local_motion_sim
            diff_gloc_given_ss = float((~same_gloc)[m_ss].mean()) if m_ss.any() else float("nan")
            diff_gex_given_ss = float((~same_goal_exact)[m_ss].mean()) if m_ss.any() else float("nan")
            diff_gloc_given_lm = float((~same_gloc)[m_lm].mean()) if m_lm.any() else float("nan")
            diff_gex_given_lm = float((~same_goal_exact)[m_lm].mean()) if m_lm.any() else float("nan")

            # Per-stage breakdown for Top-1
            per_stage = {}
            if k == 1:
                for st_id, st_nm in ((0, "approach"), (1, "grasp"), (2, "carry"), (3, "release"), (4, "retreat")):
                    sm = (q_st == st_id)
                    if sm.sum() == 0:
                        continue
                    ss_s = same_stage[sm, 0]
                    gl_s = same_gloc[sm, 0]
                    gx_s = same_goal_exact[sm, 0]
                    cs_s = cross_src[sm, 0]
                    per_stage[st_nm] = {
                        "n": int(sm.sum()),
                        "same_stage": round(float(ss_s.mean()), 4),
                        "same_src": round(float(same_src[sm, 0].mean()), 4),
                        "cross_layout_src": round(float(cs_s.mean()), 4),
                        "same_goal_loc": round(float(gl_s.mean()), 4),
                        "same_goal_exact": round(float(gx_s.mean()), 4),
                        "diff_goal_loc_given_same_stage": round(float((~gl_s)[ss_s].mean()), 4) if ss_s.any() else None,
                        "diff_goal_exact_given_same_stage": round(float((~gx_s)[ss_s].mean()), 4) if ss_s.any() else None,
                    }

            out[f"top{k}"] = {
                "same_stage": round(float(same_stage.mean()), 4),
                "same_src_obj": round(float(same_src.mean()), 4),
                "cross_layout_src": round(float(cross_src.mean()), 4),
                "same_goal_loc": round(float(same_gloc.mean()), 4),
                "same_goal_exact": round(float(same_goal_exact.mean()), 4),
                "same_task": round(float(same_task.mean()), 4),
                "same_next_stage": round(float(same_next_stage[both_nxt].mean()), 4) if both_nxt.any() else None,
                "same_stage_and_same_goal_loc": round(float((same_stage & same_gloc).mean()), 4),
                "same_stage_and_cross_layout": round(float((same_stage & cross_src).mean()), 4),
                "diff_goal_loc_given_same_stage": round(diff_gloc_given_ss, 4),
                "diff_goal_exact_given_same_stage": round(diff_gex_given_ss, 4),
                "diff_goal_loc_given_local_motion_sim": round(diff_gloc_given_lm, 4),
                "diff_goal_exact_given_local_motion_sim": round(diff_gex_given_lm, 4),
                "ee_dir_cos": round(float(dir_cos.mean()), 4),
                "rel_time_abs_diff": round(float(rel_diff.mean()), 4),
                **({"per_stage": per_stage} if per_stage else {}),
            }
        else:
            same_obj = ds["obj_cat_id"][dk] == ds["obj_cat_id"][q_idx][:, None]
            same_lay = ds["layout_id"][dk] == ds["layout_id"][q_idx][:, None]
            cross_lay = ~same_lay
            same_s1 = ds["step1_id"][dk] == ds["step1_id"][q_idx][:, None]
            same_s2 = ds["step2_id"][dk] == ds["step2_id"][q_idx][:, None]
            same_base = ds["base_task_id"][dk] == ds["base_task_id"][q_idx][:, None]
            same_task = ds["task_id"][dk] == ds["task_id"][q_idx][:, None]
            same_next_obj = ds["next_obj_id"][dk] == ds["next_obj_id"][q_idx][:, None]

            m_ss = same_stage
            m_so = same_stage & same_obj
            m_lm = local_motion_sim & same_obj

            per_stage = {}
            if k == 1:
                for st_id in sorted(np.unique(q_st).tolist()):
                    sm = (q_st == st_id)
                    if sm.sum() < 10:
                        continue
                    ss_s = same_stage[sm, 0]
                    so_s = same_obj[sm, 0]
                    s2_s = same_s2[sm, 0]
                    sb_s = same_base[sm, 0]
                    per_stage[f"kin_stage_{st_id}"] = {
                        "n": int(sm.sum()),
                        "same_stage": round(float(ss_s.mean()), 4),
                        "same_obj": round(float(so_s.mean()), 4),
                        "cross_layout": round(float(cross_lay[sm, 0].mean()), 4),
                        "same_step1": round(float(same_s1[sm, 0].mean()), 4),
                        "same_step2": round(float(s2_s.mean()), 4),
                        "same_base_task": round(float(sb_s.mean()), 4),
                        "diff_step2_given_same_stage_obj": round(float((~s2_s)[ss_s & so_s].mean()), 4) if (ss_s & so_s).any() else None,
                    }

            out[f"top{k}"] = {
                "same_stage": round(float(same_stage.mean()), 4),
                "same_obj": round(float(same_obj.mean()), 4),
                "cross_layout": round(float(cross_lay.mean()), 4),
                "same_step1": round(float(same_s1.mean()), 4),
                "same_step2_future_goal": round(float(same_s2.mean()), 4),
                "same_base_task": round(float(same_base.mean()), 4),
                "same_exact_task": round(float(same_task.mean()), 4),
                "same_next_stage": round(float(same_next_stage[both_nxt].mean()), 4) if both_nxt.any() else None,
                "same_next_obj": round(float(same_next_obj.mean()), 4),
                "same_stage_obj_and_cross_layout": round(float((same_stage & same_obj & cross_lay).mean()), 4),
                "diff_step2_given_same_stage": round(float((~same_s2)[m_ss].mean()), 4) if m_ss.any() else None,
                "diff_step2_given_same_stage_obj": round(float((~same_s2)[m_so].mean()), 4) if m_so.any() else None,
                "diff_base_given_local_motion_sim_obj": round(float((~same_base)[m_lm].mean()), 4) if m_lm.any() else None,
                "ee_dir_cos": round(float(dir_cos.mean()), 4),
                "rel_time_abs_diff": round(float(rel_diff.mean()), 4),
                **({"per_stage": per_stage} if per_stage else {}),
            }
    return out


@torch.inference_mode()
def audit_d3_active_cell_router_original(
    ds: Dict[str, Any],
    feats: Dict[str, Any],
    d3_model: D3BehaviorModel,
    device: torch.device,
    n_batches: int = 30,
    batch_size: int = 256,
    seed: int = 11001,
) -> Dict[str, Any]:
    """Audit original D3-CellReuse active-cell Global Router Top-1/4/16 on B=256 Val batches."""
    rng = np.random.default_rng(seed)
    N = int(ds["N"])
    rm = d3_model.reuse_module
    ep_gid = ds["ep_gid"]
    zop_32 = feats["d3_zop_32"]
    tgt_all = feats["tgt_reuse"]

    all_q_chunks: List[np.ndarray] = []
    all_d_chunks: List[np.ndarray] = []

    for _ in range(n_batches):
        idx = rng.choice(N, size=min(batch_size, N), replace=False)
        B = len(idx)
        zop_b = zop_32[idx].to(device=device, dtype=torch.float32)
        tgt_b = tgt_all[idx].to(device=device, dtype=torch.float32)
        ep_b = torch.from_numpy(ep_gid[idx]).to(device)

        gate, top_idx, _, _ = compute_self_supervised_saliency(
            tgt_b, top_k=TOP_K_ACTIVE_CELLS, bg_floor=BG_SALIENCY_FLOOR
        )
        K_act = top_idx.shape[1]
        zr = (zop_b * gate.unsqueeze(-1)).gather(
            1, top_idx[..., None].expand(B, K_act, OP_DIM)
        ).reshape(B * K_act, OP_DIM)
        cid = top_idx.reshape(B * K_act)
        ep_c = ep_b[:, None].expand(B, K_act).reshape(B * K_act)

        # Compute Top-16 donor cell indices -> map back to source chunk indices in `idx`
        sp_q = cid % NUM_PATCHES_4X4
        cam_q = cid // NUM_PATCHES_4X4
        z_det = detrend_2d_spatial_position(zr, sp_q)
        qn = F.normalize(rm.q_proj(z_det) + rm.cam_emb(cam_q), dim=-1, eps=1e-6)
        kn = F.normalize(rm.k_proj(z_det) + rm.cam_emb(cam_q), dim=-1, eps=1e-6)
        scores = qn @ kn.T
        valid = ep_c[:, None] != ep_c[None, :]
        scores = scores.masked_fill(~valid, -1e9)
        _, topk_cell = torch.topk(scores, k=16, dim=-1)  # (B*K_act, 16)
        topk_chunk_local = (topk_cell // K_act).cpu().numpy()  # (B*K_act, 16)
        q_chunk_local = np.repeat(np.arange(B, dtype=np.int64), K_act)
        all_q_chunks.append(idx[q_chunk_local])
        all_d_chunks.append(idx[topk_chunk_local])

    q_all = np.concatenate(all_q_chunks, axis=0)
    d_all = np.concatenate(all_d_chunks, axis=0)
    return _eval_donor_indices(ds, q_all, d_all, ks=(1, 4, 16))


@torch.inference_mode()
def audit_matchers_full_val(
    ds: Dict[str, Any],
    feats: Dict[str, Any],
    device: torch.device,
    max_queries: int = 3000,
    seed: int = 11002,
) -> Dict[str, Any]:
    """Compare all pure-visual label-free matchers across the full Val pool (Top-1/4/16)."""
    N = int(ds["N"])
    ep_t = torch.from_numpy(ds["ep_gid"]).to(device)
    rng = np.random.default_rng(seed)
    q_idx = np.sort(rng.choice(N, size=min(max_queries, N), replace=False))
    q_t = torch.from_numpy(q_idx).to(device)
    valid = ep_t[q_t, None] != ep_t[None, :]  # (Nq, N)

    res: Dict[str, Any] = {}
    for name, (Q_cpu, K_cpu) in feats["descriptors"].items():
        Q = F.normalize(Q_cpu[q_idx].to(device), dim=-1, eps=1e-6)
        K = F.normalize(K_cpu.to(device), dim=-1, eps=1e-6)
        sim = (Q @ K.T).masked_fill(~valid, -1e9)
        _, topk = torch.topk(sim, k=16, dim=-1)
        d_topk = topk.cpu().numpy()
        # Hubness / diversity on Top-1
        top1_eps = ds["ep_gid"][d_topk[:, 0]]
        uniq_eps = len(np.unique(top1_eps))
        cnts = np.bincount(np.searchsorted(np.unique(ds["ep_gid"]), top1_eps), minlength=ds["n_eps"])
        p_ep = cnts[cnts > 0].astype(np.float64) / float(len(top1_eps))
        ep_ent = float(-(p_ep * np.log(p_ep)).sum())
        max_share = float(cnts.max() / max(len(top1_eps), 1))

        m_res = _eval_donor_indices(ds, q_idx, d_topk, ks=(1, 4, 16))
        m_res["diversity"] = {
            "unique_donor_eps_top1": int(uniq_eps),
            "donor_ep_coverage": round(float(uniq_eps / ds["n_eps"]), 4),
            "donor_ep_entropy": round(ep_ent, 4),
            "max_ep_in_share": round(max_share, 4),
        }
        res[name] = m_res
    return res


def _sample_4_chunks_from_episode(
    ep_indices: np.ndarray,
    motion_energy: np.ndarray,
    rng: np.random.Generator,
    mode: str = "quartile_dyn",
    dyn_mix: float = 0.5,
) -> np.ndarray:
    """Sample 4 time-dispersed chunks from one episode using strictly pure visual cues."""
    L = len(ep_indices)
    if L <= 4:
        # Repeat evenly if very short episode (< 4 valid chunks)
        pos = np.linspace(0, max(L - 1, 0), 4).round().astype(np.int64)
        return ep_indices[pos]

    edges = np.linspace(0, L, 5).round().astype(np.int64)
    chosen = np.empty(4, dtype=np.int64)
    for q in range(4):
        lo = int(edges[q])
        hi = max(int(edges[q + 1]), lo + 1)
        hi = min(hi, L)
        lo = min(lo, hi - 1)
        cands = ep_indices[lo:hi]
        if len(cands) == 1 or mode == "quartile_uniform":
            chosen[q] = cands[int(rng.integers(0, len(cands)))]
        else:
            e = motion_energy[cands].astype(np.float64)
            e = e - e.min()
            if e.sum() > 1e-8:
                p_dyn = e / e.sum()
            else:
                p_dyn = np.full(len(cands), 1.0 / len(cands))
            p_uni = np.full(len(cands), 1.0 / len(cands))
            probs = (1.0 - dyn_mix) * p_uni + dyn_mix * p_dyn
            probs = probs / probs.sum()
            chosen[q] = cands[int(rng.choice(len(cands), p=probs))]
    return chosen


@torch.inference_mode()
def audit_64x4_sampling(
    combo_ds: Dict[str, Any],
    combo_feats: Dict[str, Any],
    chain_ds: Dict[str, Any],
    chain_feats: Dict[str, Any],
    matcher_names: List[str],
    device: torch.device,
    n_batches: int = 100,
    seed: int = 11003,
) -> Dict[str, Any]:
    """Audit 64x4 sampling (44 Chain + 20 Combo mixed & 64 per-benchmark) for coverage & matching."""
    out: Dict[str, Any] = {}

    for samp_mode in ("quartile_uniform", "quartile_dyn"):
        rng = np.random.default_rng(seed + (0 if samp_mode == "quartile_uniform" else 100))
        mode_res: Dict[str, Any] = {}

        # 1. Per-benchmark stage & goal-interaction coverage + in-batch 64x4 matching
        for bm_name, ds, feats, n_eps_b in (
            ("combination_20eps_in_mixed", combo_ds, combo_feats, COMBO_EPS_PER_BATCH),
            ("chain_44eps_in_mixed", chain_ds, chain_feats, CHAIN_EPS_PER_BATCH),
            ("combination_64eps", combo_ds, combo_feats, 64),
            ("chain_64eps", chain_ds, chain_feats, 64),
        ):
            ep_list = sorted(ds["ep_to_indices"].keys())
            me = feats["dino_motion_energy"]
            stage_cov_list: List[float] = []
            rel_hit_list: List[float] = []
            time_span_list: List[float] = []

            # Collect matcher stats across batches
            m_q_all = {m: [] for m in matcher_names}
            m_d_all = {m: [] for m in matcher_names}
            m_div = {m: {"uniq_eps": [], "max_ep_share": [], "cross_bm_rate": []} for m in matcher_names}

            for _ in range(n_batches):
                sel_eps = rng.choice(ep_list, size=min(n_eps_b, len(ep_list)), replace=False)
                b_chunks = []
                for g in sel_eps:
                    c4 = _sample_4_chunks_from_episode(ds["ep_to_indices"][int(g)], me, rng, mode=samp_mode)
                    b_chunks.append(c4)
                    sts = ds["stage"][c4]
                    stage_cov_list.append(float(len(np.unique(sts))))
                    rp = ds["rel_pos"][c4]
                    time_span_list.append(float(rp.max() - rp.min()))
                    if ds["name"] == "combination":
                        rel_hit_list.append(float((np.abs(ds["ch_rel_offset"][c4]) <= 1).any()))
                    else:
                        # Late interaction stage (>= 3) coverage
                        rel_hit_list.append(float((sts >= 3).any()))

                idx_b = np.concatenate(b_chunks, axis=0)  # (n_eps_b*4,)
                ep_b = torch.from_numpy(ds["ep_gid"][idx_b]).to(device)
                valid_b = ep_b[:, None] != ep_b[None, :]

                for mname in matcher_names:
                    Q_cpu, K_cpu = feats["descriptors"][mname]
                    Q = F.normalize(Q_cpu[idx_b].to(device), dim=-1, eps=1e-6)
                    K = F.normalize(K_cpu[idx_b].to(device), dim=-1, eps=1e-6)
                    sim = (Q @ K.T).masked_fill(~valid_b, -1e9)
                    _, topk = torch.topk(sim, k=min(16, len(idx_b) - 4), dim=-1)
                    d_local = topk.cpu().numpy()
                    m_q_all[mname].append(idx_b)
                    m_d_all[mname].append(idx_b[d_local])

                    # Unique donor trajectories in batch (Top-1)
                    d_eps_t1 = ds["ep_gid"][idx_b[d_local[:, 0]]]
                    uniq_d, cnts_d = np.unique(d_eps_t1, return_counts=True)
                    m_div[mname]["uniq_eps"].append(float(len(uniq_d)) / float(len(sel_eps)))
                    m_div[mname]["max_ep_share"].append(float(cnts_d.max()) / float(len(idx_b)))

            bm_entry: Dict[str, Any] = {
                "n_eps_per_batch": int(n_eps_b),
                "mean_distinct_stages_per_ep": round(float(np.mean(stage_cov_list)), 4),
                "goal_interaction_coverage_rate": round(float(np.mean(rel_hit_list)), 4),
                "mean_rel_time_span": round(float(np.mean(time_span_list)), 4),
                "matchers": {},
            }
            for mname in matcher_names:
                q_cat = np.concatenate(m_q_all[mname], axis=0)
                d_cat = np.concatenate(m_d_all[mname], axis=0)
                ev = _eval_donor_indices(ds, q_cat, d_cat, ks=(1, 4))
                ev["donor_ep_coverage_ratio"] = round(float(np.mean(m_div[mname]["uniq_eps"])), 4)
                ev["donor_ep_max_share"] = round(float(np.mean(m_div[mname]["max_ep_share"])), 4)
                bm_entry["matchers"][mname] = ev
            mode_res[bm_name] = bm_entry

        # 2. True Mixed 64x4 Batch (44 Chain + 20 Combo = 256 chunks): check cross-benchmark leakage!
        ch_eps = sorted(chain_ds["ep_to_indices"].keys())
        co_eps = sorted(combo_ds["ep_to_indices"].keys())
        ch_me = chain_feats["dino_motion_energy"]
        co_me = combo_feats["dino_motion_energy"]
        mixed_stats = {m: {"same_bm_chain": [], "same_bm_combo": [], "uniq_ep_ratio": []} for m in matcher_names}

        for _ in range(n_batches):
            sel_ch = rng.choice(ch_eps, size=CHAIN_EPS_PER_BATCH, replace=False)
            sel_co = rng.choice(co_eps, size=COMBO_EPS_PER_BATCH, replace=False)
            ch_idx = np.concatenate([_sample_4_chunks_from_episode(chain_ds["ep_to_indices"][int(g)], ch_me, rng, mode=samp_mode) for g in sel_ch])
            co_idx = np.concatenate([_sample_4_chunks_from_episode(combo_ds["ep_to_indices"][int(g)], co_me, rng, mode=samp_mode) for g in sel_co])
            bm_tag = np.concatenate([np.zeros(len(ch_idx), dtype=np.int64), np.ones(len(co_idx), dtype=np.int64)])
            ep_tag = np.concatenate([chain_ds["ep_gid"][ch_idx], combo_ds["ep_gid"][co_idx] + 10_000_000])
            ep_t = torch.from_numpy(ep_tag).to(device)
            valid_m = ep_t[:, None] != ep_t[None, :]

            for mname in matcher_names:
                Q_ch, K_ch = chain_feats["descriptors"][mname]
                Q_co, K_co = combo_feats["descriptors"][mname]
                Q = F.normalize(torch.cat([Q_ch[ch_idx], Q_co[co_idx]], dim=0).to(device), dim=-1, eps=1e-6)
                K = F.normalize(torch.cat([K_ch[ch_idx], K_co[co_idx]], dim=0).to(device), dim=-1, eps=1e-6)
                sim = (Q @ K.T).masked_fill(~valid_m, -1e9)
                top1 = sim.argmax(dim=-1).cpu().numpy()
                same_bm = (bm_tag[top1] == bm_tag)
                mixed_stats[mname]["same_bm_chain"].append(float(same_bm[: len(ch_idx)].mean()))
                mixed_stats[mname]["same_bm_combo"].append(float(same_bm[len(ch_idx) :].mean()))
                mixed_stats[mname]["uniq_ep_ratio"].append(float(len(np.unique(ep_tag[top1]))) / 64.0)

        mode_res["mixed_64x4_cross_benchmark"] = {
            m: {
                "chain_same_bm_top1": round(float(np.mean(v["same_bm_chain"])), 4),
                "combo_same_bm_top1": round(float(np.mean(v["same_bm_combo"])), 4),
                "unique_donor_ep_ratio": round(float(np.mean(v["uniq_ep_ratio"])), 4),
            }
            for m, v in mixed_stats.items()
        }
        out[samp_mode] = mode_res
    return out


@torch.inference_mode()
def audit_query_only_shortcut_headroom(
    ds: Dict[str, Any],
    feats: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Quantify linear Query-only predictability of `tgt_reuse` on All-32 cells vs Top-8 active cells.

    Compares 1-frame `clip_curr[:, 0]` vs 2-frame `clip_curr[:, :2]` vs full 4-frame `clip_curr`
    using episode-disjoint Ridge regression to measure how much static-background shortcut exists
    on all-32 cells vs Top-8 active cells!
    """
    N = int(ds["N"])
    ep_gid = ds["ep_gid"]
    uniq_eps = np.unique(ep_gid)
    rng = np.random.default_rng(11004)
    perm_eps = rng.permutation(uniq_eps)
    n_tr = int(0.6 * len(perm_eps))
    tr_set = set(perm_eps[:n_tr].tolist())
    tr_m = np.array([int(g) in tr_set for g in ep_gid], dtype=bool)
    va_m = ~tr_m

    # Subsample up to 2500 train / 1500 val chunks for speed
    tr_idx = np.where(tr_m)[0]
    va_idx = np.where(va_m)[0]
    if len(tr_idx) > 2500:
        tr_idx = np.sort(rng.choice(tr_idx, size=2500, replace=False))
    if len(va_idx) > 1500:
        va_idx = np.sort(rng.choice(va_idx, size=1500, replace=False))

    cc = ds["clip_curr"]  # (N, 4, 2, 16, 768) fp16
    tgt = feats["tgt_reuse"]  # (N, 32, 384) fp16

    # Compute saliency norms on tgt_reuse
    tgt_all_va = tgt[va_idx].to(device=device, dtype=torch.float32)
    tgt_all_tr = tgt[tr_idx].to(device=device, dtype=torch.float32)
    _, top8_va, is_top8_va, s_norm_va = compute_self_supervised_saliency(tgt_all_va, top_k=TOP_K_ACTIVE_CELLS)

    # Energy ratio: Top-8 active cells vs 24 background cells
    cell_e = tgt_all_va.square().mean(dim=-1)  # (Nv, 32)
    top8_e = cell_e[is_top8_va].mean().item()
    bg24_e = cell_e[~is_top8_va].mean().item()

    # For each cell s in 0..31, fit Ridge from query patch feature at cell s -> tgt_reuse[:, s]
    def _eval_query_input(name: str, q_tr: torch.Tensor, q_va: torch.Tensor) -> Dict[str, float]:
        # q_tr: (Ntr, 32, Dq), q_va: (Nva, 32, Dq)
        preds_va = torch.empty_like(tgt_all_va)
        lam = 10.0
        eye = lam * torch.eye(q_tr.shape[-1] + 1, device=device, dtype=torch.float32)
        eye[-1, -1] = 0.0
        for cell_s in range(NUM_SPATIAL_TOKENS):
            Xtr = torch.cat([q_tr[:, cell_s], torch.ones((len(tr_idx), 1), device=device)], dim=-1)
            Xva = torch.cat([q_va[:, cell_s], torch.ones((len(va_idx), 1), device=device)], dim=-1)
            Ytr = tgt_all_tr[:, cell_s]
            W = torch.linalg.solve(Xtr.T @ Xtr + eye, Xtr.T @ Ytr)
            preds_va[:, cell_s] = Xva @ W

        # Overall R^2 (all 32 cells), Top-8 active cells R^2, and BG-24 cells R^2
        def _r2(p: torch.Tensor, y: torch.Tensor) -> float:
            var = (y - y.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            return float(1.0 - (p - y).square().mean().item() / var.item())

        r2_all32 = _r2(preds_va.reshape(-1, OP_DIM), tgt_all_va.reshape(-1, OP_DIM))
        r2_top8 = _r2(preds_va[is_top8_va], tgt_all_va[is_top8_va])
        r2_bg24 = _r2(preds_va[~is_top8_va], tgt_all_va[~is_top8_va])
        return {
            "r2_all32": round(r2_all32, 4),
            "r2_top8_active": round(r2_top8, 4),
            "r2_bg24_static": round(r2_bg24, 4),
        }

    q1_tr = cc[tr_idx, 0].to(device=device, dtype=torch.float32).reshape(len(tr_idx), 32, DINO_DIM)
    q1_va = cc[va_idx, 0].to(device=device, dtype=torch.float32).reshape(len(va_idx), 32, DINO_DIM)
    # Two starting frames [f0, f1] (concat mean + diff per cell -> compact & expressive)
    f0_tr, f1_tr = q1_tr, cc[tr_idx, 1].to(device=device, dtype=torch.float32).reshape(len(tr_idx), 32, DINO_DIM)
    f0_va, f1_va = q1_va, cc[va_idx, 1].to(device=device, dtype=torch.float32).reshape(len(va_idx), 32, DINO_DIM)
    q2_tr = torch.cat([f0_tr, f1_tr - f0_tr], dim=-1)
    q2_va = torch.cat([f0_va, f1_va - f0_va], dim=-1)

    return {
        "tgt_energy_top8_vs_bg24": {
            "top8_mean_sq": round(top8_e, 5),
            "bg24_mean_sq": round(bg24_e, 5),
            "ratio_top8_over_bg24": round(top8_e / max(bg24_e, 1e-8), 3),
        },
        "linear_q_only_1frame_f0": _eval_query_input("1f", q1_tr, q1_va),
        "linear_q_only_2frame_f0_f1": _eval_query_input("2f", q2_tr, q2_va),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="D11 Phase 0 Donor Compatibility & Sampling Audit")
    p.add_argument("--max-chain-eps", type=int, default=600)
    p.add_argument("--n-64x4-batches", type=int, default=100)
    args = p.parse_args()

    ensure_dirs()
    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[D11 Phase 0] Running on {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'})", flush=True)

    # Item 5: Verify D10.1 report consistency assertion first
    d101 = REPO_ROOT / "exp_d/d10_1"
    d101_check = assert_d101_report_markdown_consistent(
        report_path=d101 / "REPORT.md",
        audit_json_path=d101 / "outputs/phase0a/phase0a_closed_loop_audit.json",
        combo_csv_path=d101 / "outputs/tables/table_0a_combo_tasks.csv",
    )
    print(f"[D11 Phase 0] D10.1 Report Consistency Check: {d101_check['status']}", flush=True)

    # Load frozen D3-CellReuse 16K EMA full model (contains BOTH D3 16K EMA encoder/router AND frozen Stage-1 Anchor E0!)
    pl = torch.load(D3_CELL_REUSE_FULL_CKPT, map_location="cpu", weights_only=False)
    d3_model = D3BehaviorModel(
        active_cell_reuse=True,
        struct_code=False,
        top_k_active_cells=TOP_K_ACTIVE_CELLS,
        top_k_donors=CELL_TOP_K_DONORS,
    ).to(device)
    d3_model.load_state_dict(pl["model"], strict=True)
    if "ema" in pl:
        trainable = [p for p in d3_model.parameters() if p.requires_grad]
        for p_m, sh in zip(trainable, pl["ema"]["shadow_params"]):
            p_m.data.copy_(sh.to(device=device, dtype=p_m.dtype))
    d3_model.eval()
    del pl

    # Load Val-only datasets
    combo_ds = _enrich_metadata(load_combo_val_dataset())
    chain_ds = _enrich_metadata(load_chain_val_dataset(max_eps=args.max_chain_eps))

    print("[D11 Phase 0] Extracting features for Combination Val...", flush=True)
    combo_feats = extract_all_features(combo_ds, d3_model, device)
    print("[D11 Phase 0] Extracting features for Goal Chain Val...", flush=True)
    chain_feats = extract_all_features(chain_ds, d3_model, device)

    # 1 & 2. Original D3 Active-Cell Router Top-1/4/16 audit
    print("[D11 Phase 0] Auditing original D3-CellReuse Active-Cell Router (Top-1/4/16)...", flush=True)
    d3_orig_combo = audit_d3_active_cell_router_original(combo_ds, combo_feats, d3_model, device)
    d3_orig_chain = audit_d3_active_cell_router_original(chain_ds, chain_feats, d3_model, device)

    # 3. Full Val Matcher Comparison (15 label-free matchers!)
    print("[D11 Phase 0] Comparing 15 pure-visual label-free matchers on Full Val...", flush=True)
    matchers_combo = audit_matchers_full_val(combo_ds, combo_feats, device)
    matchers_chain = audit_matchers_full_val(chain_ds, chain_feats, device)

    # 4. 64x4 Sampling Audit (Uniform vs Dynamic-Weighted 4-Quartile)
    key_matchers = [
        "d3_router_chunk",
        "d3_zop_fg",
        "e0_zop_fg",
        "e0_zop_view",
        "e0_zop_c1",
        "e0_full_fg",
        "dino_fg_delta",
        "dino_cam1_dyn",
        "dino_ms_curr",
        "dino_ctx_dyn",
        "e0_plus_fgdelta",
        "e0_plus_ms",
        "e0_plus_c1dyn",
        "d3_plus_fgdelta",
    ]
    print(f"[D11 Phase 0] Auditing 64x4 sampling ({args.n_64x4_batches} batches)...", flush=True)
    samp_64x4 = audit_64x4_sampling(
        combo_ds, combo_feats, chain_ds, chain_feats, key_matchers, device, n_batches=args.n_64x4_batches
    )

    # 5. Query-only shortcut headroom on tgt_reuse
    print("[D11 Phase 0] Auditing Query-only shortcut headroom on tgt_reuse...", flush=True)
    qonly_combo = audit_query_only_shortcut_headroom(combo_ds, combo_feats, device)
    qonly_chain = audit_query_only_shortcut_headroom(chain_ds, chain_feats, device)

    result = {
        "strict_val_only": True,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "d101_consistency_check": d101_check,
        "dataset_sizes": {
            "combination": {"n_eps": combo_ds["n_eps"], "n_chunks": combo_ds["N"]},
            "chain": {"n_eps": chain_ds["n_eps"], "n_chunks": chain_ds["N"]},
        },
        "d3_original_active_cell_router": {
            "combination": d3_orig_combo,
            "chain": d3_orig_chain,
        },
        "full_val_matcher_comparison": {
            "combination": matchers_combo,
            "chain": matchers_chain,
        },
        "sampling_64x4_audit": samp_64x4,
        "query_only_headroom": {
            "combination": qonly_combo,
            "chain": qonly_chain,
        },
    }

    out_json = D11_PHASE0_DIR / "phase0_donor_audit.json"
    atomic_write_json(result, out_json)

    # Export clean CSV comparison table for matchers
    csv_rows = []
    for mname in key_matchers:
        co = matchers_combo[mname]["top1"]
        ch = matchers_chain[mname]["top1"]
        co_64 = samp_64x4["quartile_dyn"]["combination_20eps_in_mixed"]["matchers"][mname]["top1"]
        ch_64 = samp_64x4["quartile_dyn"]["chain_44eps_in_mixed"]["matchers"][mname]["top1"]
        mx_64 = samp_64x4["quartile_dyn"]["mixed_64x4_cross_benchmark"][mname]
        csv_rows.append({
            "matcher": mname,
            "combo_val_same_stage": co["same_stage"],
            "combo_val_same_goal_loc": co["same_goal_loc"],
            "combo_val_same_goal_exact": co["same_goal_exact"],
            "combo_val_cross_layout": co["cross_layout_src"],
            "combo_val_diff_gloc_given_ss": co["diff_goal_loc_given_same_stage"],
            "combo_val_same_next_stage": co["same_next_stage"],
            "chain_val_same_stage": ch["same_stage"],
            "chain_val_same_obj": ch["same_obj"],
            "chain_val_same_step2": ch["same_step2_future_goal"],
            "chain_val_cross_layout": ch["cross_layout"],
            "chain_val_diff_s2_given_so": ch["diff_step2_given_same_stage_obj"],
            "chain_val_same_next_stage": ch["same_next_stage"],
            "b64_combo_same_stage": co_64["same_stage"],
            "b64_combo_same_goal_loc": co_64["same_goal_loc"],
            "b64_combo_cross_layout": co_64["cross_layout_src"],
            "b64_chain_same_stage": ch_64["same_stage"],
            "b64_chain_same_obj": ch_64["same_obj"],
            "b64_chain_same_step2": ch_64["same_step2_future_goal"],
            "b64_chain_cross_layout": ch_64["cross_layout"],
            "b64_mixed_chain_same_bm": mx_64["chain_same_bm_top1"],
            "b64_mixed_combo_same_bm": mx_64["combo_same_bm_top1"],
            "b64_mixed_uniq_ep_ratio": mx_64["unique_donor_ep_ratio"],
        })
    csv_path = D11_PHASE0_DIR / "phase0_matcher_comparison.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # Concise human-readable console summary
    print("\n================ D11 PHASE 0 SUMMARY ================", flush=True)
    print(f"Elapsed: {result['elapsed_sec']}s | Saved -> {out_json}", flush=True)
    print("\n[1] Original D3-CellReuse Active-Cell Router (B=256 batches):")
    for k in ("top1", "top4", "top16"):
        c = d3_orig_combo[k]
        h = d3_orig_chain[k]
        print(
            f"  {k:5s} | Combo: stg={c['same_stage']:.3f} src={c['same_src_obj']:.3f} xLay={c['cross_layout_src']:.3f} "
            f"gloc={c['same_goal_loc']:.3f} gEx={c['same_goal_exact']:.3f} nxtStg={c['same_next_stage']:.3f} "
            f"diffGoal|ss={c['diff_goal_loc_given_same_stage']:.3f} | "
            f"Chain: stg={h['same_stage']:.3f} obj={h['same_obj']:.3f} xLay={h['cross_layout']:.3f} "
            f"s1={h['same_step1']:.3f} s2={h['same_step2_future_goal']:.3f} nxtStg={h['same_next_stage']:.3f} "
            f"diffS2|so={h['diff_step2_given_same_stage_obj']:.3f}"
        )
    print("\n[2] Full Val Top-1 Matcher Comparison:")
    print(
        f"  {'matcher':18s} | {'Co_stg':6s} {'Co_glc':6s} {'Co_xLy':6s} {'Co_dG|s':7s} | "
        f"{'Ch_stg':6s} {'Ch_obj':6s} {'Ch_s2':6s} {'Ch_xLy':6s} {'Ch_dS2':6s} | {'Mx_sameBM':9s} {'Mx_uEp':6s}"
    )
    for r in csv_rows:
        print(
            f"  {r['matcher']:18s} | {r['combo_val_same_stage']:6.3f} {r['combo_val_same_goal_loc']:6.3f} "
            f"{r['combo_val_cross_layout']:6.3f} {r['combo_val_diff_gloc_given_ss']:7.3f} | "
            f"{r['chain_val_same_stage']:6.3f} {r['chain_val_same_obj']:6.3f} {r['chain_val_same_step2']:6.3f} "
            f"{r['chain_val_cross_layout']:6.3f} {r['chain_val_diff_s2_given_so']:6.3f} | "
            f"{0.5*(r['b64_mixed_chain_same_bm']+r['b64_mixed_combo_same_bm']):9.3f} {r['b64_mixed_uniq_ep_ratio']:6.3f}"
        )
    print("\n[3] 64x4 Sampling Coverage:")
    for sm in ("quartile_uniform", "quartile_dyn"):
        co = samp_64x4[sm]["combination_20eps_in_mixed"]
        ch = samp_64x4[sm]["chain_44eps_in_mixed"]
        print(
            f"  {sm:18s} | Combo(20ep): stg/ep={co['mean_distinct_stages_per_ep']:.2f} rel_cov={co['goal_interaction_coverage_rate']:.3f} span={co['mean_rel_time_span']:.3f} | "
            f"Chain(44ep): stg/ep={ch['mean_distinct_stages_per_ep']:.2f} late_cov={ch['goal_interaction_coverage_rate']:.3f} span={ch['mean_rel_time_span']:.3f}"
        )
    print("\n[4] Query-Only Shortcut Headroom on tgt_reuse:")
    print(f"  Combo: {json.dumps(qonly_combo)}")
    print(f"  Chain: {json.dumps(qonly_chain)}")


if __name__ == "__main__":
    main()
