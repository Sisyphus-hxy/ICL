#!/usr/bin/env python3
"""D6.3 Step 0: Build Shared Held-Out Dataset Cache, Task/Role Taxonomy Audit & Model Features.

Builds:
  1. `cache/shared_meta.pt`:
       All 1,170 held-out Combination episodes (`val=670, test=500`, 144 tasks, 14,113 chunks total,
       12,943 with genuine `m+1 < M`), including:
         - Parsed task / source object / source location / goal container / goal location / precision group
         - Full physical GT arrays from `combo_fine_gt_aug.pkl`
         - Raw DINOv2 1.25Hz chunk features `(N, 32, 768)` fp16 & episode `v0` features `(E, 32, 768)` fp16
         - Fixed Anchor `E0` signals (`ctx_reuse`, `tgt_reuse`, `saliency_gate`, `saliency_top_idx`)
         - Frozen DINO descriptors for D4.3 spatial correspondence (`d43_desc`)
  2. `cache/task_taxonomy_audit.json`:
       Exact audit of source objects, source locations, goal containers, goal locations,
       distractor-variant tasks (`_2`/`_3`), and 4-category candidate coverage across pools & splits.
  3. `cache/model_<mk>.pt` (for each encoder model):
       Frozen EMA `z_ctx`, `z_op`, actual Router projections (`q_router`, `k_router`, `router_temp`),
       and for D4.1-Full / D4.3-Unified also distilled `P^z` projections (`pz_q_n`, `pz_k_n`, `pz_alpha`, `pz_tau`).
"""

from __future__ import annotations

import argparse
import collections
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINOV2_P4X4_CACHE_DIR,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
)
from exp_d.d3 import BG_SALIENCY_FLOOR, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import compute_self_supervised_saliency, detrend_2d_spatial_position
from exp_d.d4_3.correspondence import extract_frozen_dino_cell_descriptors
from exp_d.d6_2 import D62_GT_DIR
from exp_d.d6_3 import (
    CAT_NAMES,
    D63_CACHE_DIR,
    MODEL_ORDER,
    MODEL_SPECS,
    STAGE_NAMES,
    ensure_dirs,
    parse_combination_task,
)
from exp_d.d6_3.model_loader import get_ema_encoder, get_ema_reuse_module, load_model_ema


def _load_heldout_clips(
    episodes: Dict[int, Dict[str, Any]],
    gids: List[int],
    p4x4_idx: P4x4ShardIndex,
) -> Dict[str, Any]:
    """Load `clip_curr` and `clip_fut` for ALL chunks of all `gids` (~2.6 GiB each in fp16)."""
    total_chunks = sum(int(episodes[g]["M"]) for g in gids)
    E = len(gids)
    clip_curr = torch.empty((total_chunks, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)
    clip_fut = torch.empty((total_chunks, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)
    raw_dino_v0 = torch.empty((E, 32, 768), dtype=torch.float16)

    mm_cache: Dict[str, np.ndarray] = {}
    ptr = 0
    for ei, gid in enumerate(gids):
        ep = episodes[gid]
        M = int(ep["M"])
        rec = p4x4_idx.records_by_gid[gid]
        pf = rec["patches_file"]
        if pf not in mm_cache:
            mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
        off, ln = int(rec["offset"]), int(rec["length"])
        ep_arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)  # (ln, 2, 16, 768)
        raw_dino_v0[ei] = torch.from_numpy(ep_arr[0].reshape(32, 768))

        for m in range(M):
            idx_c = np.minimum(4 * m + np.arange(CHUNK_FRAMES_S4), ln - 1)
            m_next = min(m + 1, M - 1)
            idx_f = np.minimum(4 * m_next + np.arange(CHUNK_FRAMES_S4), ln - 1)
            clip_curr[ptr] = torch.from_numpy(ep_arr[idx_c])
            clip_fut[ptr] = torch.from_numpy(ep_arr[idx_f])
            ptr += 1

    mm_cache.clear()
    assert ptr == total_chunks
    return {
        "clip_curr": clip_curr,
        "clip_fut": clip_fut,
        "raw_dino_v0": raw_dino_v0,
    }


def build_shared_meta(device: torch.device, overwrite: bool = False) -> Path:
    meta_path = D63_CACHE_DIR / "shared_meta.pt"
    audit_path = D63_CACHE_DIR / "task_taxonomy_audit.json"
    if meta_path.is_file() and audit_path.is_file() and not overwrite:
        print(f"[D6.3 Prep] Shared cache already exists -> {meta_path}", flush=True)
        return meta_path

    t0 = time.monotonic()
    with open(D62_GT_DIR / "combo_fine_gt_aug.pkl", "rb") as f:
        gt_all: Dict[int, Dict[str, Any]] = pickle.load(f)

    # Audit ALL 174 tasks (train+val+test) and specifically held-out (val+test)
    gids = sorted(g for g, ep in gt_all.items() if ep["split"] in ("val", "test"))
    E = len(gids)
    total_chunks = sum(int(gt_all[g]["M"]) for g in gids)
    print(f"[D6.3 Prep] Building shared meta for {E} held-out episodes ({total_chunks} chunks)...", flush=True)

    # Parse all tasks across the full dataset to build canonical vocabularies
    parsed_by_gid: Dict[int, Dict[str, Any]] = {g: parse_combination_task(ep["task"], ep) for g, ep in gt_all.items()}

    task_names = sorted(set(parsed_by_gid[g]["task"] for g in gids))
    base_task_names = sorted(set(parsed_by_gid[g]["base_task"] for g in gids))
    src_loc_names = sorted(set(parsed_by_gid[g]["src_loc"] for g in gids))
    goal_exact_names = sorted(set(parsed_by_gid[g]["goal_exact"] for g in gids))
    goal_loc_names = sorted(set(parsed_by_gid[g]["goal_loc"] for g in gids))
    goal_container_names = sorted(set(parsed_by_gid[g]["goal_container"] for g in gids))
    prec_group_names = sorted(set(parsed_by_gid[g]["goal_precision_group"] for g in gids))

    task_to_id = {x: i for i, x in enumerate(task_names)}
    base_to_id = {x: i for i, x in enumerate(base_task_names)}
    src_to_id = {x: i for i, x in enumerate(src_loc_names)}
    gex_to_id = {x: i for i, x in enumerate(goal_exact_names)}
    gloc_to_id = {x: i for i, x in enumerate(goal_loc_names)}
    gcon_to_id = {x: i for i, x in enumerate(goal_container_names)}
    prec_to_id = {x: i for i, x in enumerate(prec_group_names)}

    # Episode-level arrays
    ep_gid = np.zeros(E, dtype=np.int64)
    ep_split = np.zeros(E, dtype=np.int64)  # 0=val, 1=test
    ep_task_id = np.zeros(E, dtype=np.int64)
    ep_base_task_id = np.zeros(E, dtype=np.int64)
    ep_src_loc_id = np.zeros(E, dtype=np.int64)
    ep_goal_exact_id = np.zeros(E, dtype=np.int64)
    ep_goal_loc_id = np.zeros(E, dtype=np.int64)
    ep_goal_container_id = np.zeros(E, dtype=np.int64)
    ep_prec_group_id = np.zeros(E, dtype=np.int64)
    ep_is_bib = np.zeros(E, dtype=bool)
    ep_M = np.zeros(E, dtype=np.int64)
    ep_T = np.zeros(E, dtype=np.int64)
    ep_m_grasp = np.zeros(E, dtype=np.int64)
    ep_m_release = np.zeros(E, dtype=np.int64)
    ep_t_grasp = np.zeros(E, dtype=np.int64)
    ep_t_release = np.zeros(E, dtype=np.int64)
    ep_t_contact = np.zeros(E, dtype=np.int64)
    ep_chunk_start = np.zeros(E, dtype=np.int64)
    ep_chunk_end = np.zeros(E, dtype=np.int64)

    ep_p_src_0_cm = np.zeros((E, 3), dtype=np.float32)
    ep_p_goal_0_cm = np.zeros((E, 3), dtype=np.float32)
    ep_init_rel_xyz_cm = np.zeros((E, 3), dtype=np.float32)
    ep_rel_dz_cm = np.zeros(E, dtype=np.float32)
    ep_rel_dxy_cm = np.zeros(E, dtype=np.float32)
    ep_rel_dx_cm = np.zeros(E, dtype=np.float32)
    ep_rel_dy_cm = np.zeros(E, dtype=np.float32)
    ep_pre_rel_vz_cms = np.zeros(E, dtype=np.float32)
    ep_pre_rel_decel_cms = np.zeros(E, dtype=np.float32)
    ep_contact_before_rel_s = np.zeros(E, dtype=np.float32)
    ep_t_rel_after_grasp_s = np.zeros(E, dtype=np.float32)
    ep_traj_approach_ee_src_cm = np.zeros((E, 8, 3), dtype=np.float32)
    ep_traj_pre_rel_cm = np.zeros((E, 8, 3), dtype=np.float32)
    ep_traj_pre_rel_shape_cm = np.zeros((E, 8, 3), dtype=np.float32)
    ep_traj_pre_rel_vz_cms = np.zeros((E, 8), dtype=np.float32)
    ep_traj_carry_rel_cm = np.zeros((E, 16, 3), dtype=np.float32)
    ep_traj_carry_shape_cm = np.zeros((E, 16, 3), dtype=np.float32)

    # Chunk-level arrays
    N = total_chunks
    ch_ep_idx = np.zeros(N, dtype=np.int64)
    ch_gid = np.zeros(N, dtype=np.int64)
    ch_split = np.zeros(N, dtype=np.int64)
    ch_m = np.zeros(N, dtype=np.int64)
    ch_M = np.zeros(N, dtype=np.int64)
    ch_has_next = np.zeros(N, dtype=bool)
    ch_m_grasp = np.zeros(N, dtype=np.int64)
    ch_m_release = np.zeros(N, dtype=np.int64)
    ch_macro_stage = np.zeros(N, dtype=np.int64)
    ch_t0 = np.zeros(N, dtype=np.int64)
    ch_t_mid = np.zeros(N, dtype=np.int64)
    ch_t_last = np.zeros(N, dtype=np.int64)

    ch_task_id = np.zeros(N, dtype=np.int64)
    ch_base_task_id = np.zeros(N, dtype=np.int64)
    ch_src_loc_id = np.zeros(N, dtype=np.int64)
    ch_goal_exact_id = np.zeros(N, dtype=np.int64)
    ch_goal_loc_id = np.zeros(N, dtype=np.int64)
    ch_goal_container_id = np.zeros(N, dtype=np.int64)
    ch_prec_group_id = np.zeros(N, dtype=np.int64)
    ch_is_bib = np.zeros(N, dtype=bool)

    ch_ee_disp_cm = np.zeros((N, 3), dtype=np.float32)
    ch_src_disp_cm = np.zeros((N, 3), dtype=np.float32)
    ch_descent_vz_cms = np.zeros(N, dtype=np.float32)
    ch_speed_ee_cms = np.zeros(N, dtype=np.float32)
    ch_pre_contact_decel_cms = np.zeros(N, dtype=np.float32)
    ch_grip_open_rate_mms = np.zeros(N, dtype=np.float32)
    ch_obj_goal_dz_cm = np.zeros(N, dtype=np.float32)
    ch_obj_goal_dxy_cm = np.zeros(N, dtype=np.float32)
    ch_time_to_release_s = np.zeros(N, dtype=np.float32)
    ch_time_to_contact_s = np.zeros(N, dtype=np.float32)

    ptr = 0
    for ei, gid in enumerate(gids):
        ep = gt_all[gid]
        pt = parsed_by_gid[gid]
        M = int(ep["M"])
        ep_gid[ei] = gid
        ep_split[ei] = 1 if ep["split"] == "test" else 0
        ep_task_id[ei] = task_to_id[pt["task"]]
        ep_base_task_id[ei] = base_to_id[pt["base_task"]]
        ep_src_loc_id[ei] = src_to_id[pt["src_loc"]]
        ep_goal_exact_id[ei] = gex_to_id[pt["goal_exact"]]
        ep_goal_loc_id[ei] = gloc_to_id[pt["goal_loc"]]
        ep_goal_container_id[ei] = gcon_to_id[pt["goal_container"]]
        ep_prec_group_id[ei] = prec_to_id[pt["goal_precision_group"]]
        ep_is_bib[ei] = bool(pt["is_bib"])
        ep_M[ei] = M
        ep_T[ei] = int(ep["T"])
        ep_m_grasp[ei] = int(ep["m_grasp"])
        ep_m_release[ei] = int(ep["m_release"])
        ep_t_grasp[ei] = int(ep["t_grasp"])
        ep_t_release[ei] = int(ep["t_release"])
        ep_t_contact[ei] = int(ep["t_contact"])
        ep_chunk_start[ei] = ptr
        ep_chunk_end[ei] = ptr + M

        ep_p_src_0_cm[ei] = ep["p_src_0_cm"]
        ep_p_goal_0_cm[ei] = ep["p_goal_0_cm"]
        ep_init_rel_xyz_cm[ei] = ep["init_rel_xyz_cm"]
        ep_rel_dz_cm[ei] = float(ep["ep_rel_dz_cm"])
        ep_rel_dxy_cm[ei] = float(ep["ep_rel_dxy_cm"])
        ep_rel_dx_cm[ei] = float(ep["ep_rel_dx_cm"])
        ep_rel_dy_cm[ei] = float(ep["ep_rel_dy_cm"])
        ep_pre_rel_vz_cms[ei] = float(ep["ep_pre_rel_vz_cms"])
        ep_pre_rel_decel_cms[ei] = float(ep["ep_pre_rel_decel_cms"])
        ep_contact_before_rel_s[ei] = float(ep["ep_contact_before_rel_s"])
        ep_t_rel_after_grasp_s[ei] = float(ep["ep_t_rel_after_grasp_s"])
        ep_traj_approach_ee_src_cm[ei] = ep["traj_approach_ee_src_cm"]
        ep_traj_pre_rel_cm[ei] = ep["traj_pre_rel_cm"]
        ep_traj_pre_rel_shape_cm[ei] = ep["traj_pre_rel_shape_cm"]
        ep_traj_pre_rel_vz_cms[ei] = ep["traj_pre_rel_vz_cms"]
        ep_traj_carry_rel_cm[ei] = ep["traj_carry_rel_cm"]
        ep_traj_carry_shape_cm[ei] = ep["traj_carry_shape_cm"]

        for m, ch in enumerate(ep["chunks"]):
            ch_ep_idx[ptr] = ei
            ch_gid[ptr] = gid
            ch_split[ptr] = ep_split[ei]
            ch_m[ptr] = m
            ch_M[ptr] = M
            ch_has_next[ptr] = bool(m < M - 1)
            ch_m_grasp[ptr] = ep_m_grasp[ei]
            ch_m_release[ptr] = ep_m_release[ei]
            ch_macro_stage[ptr] = int(ch["macro_stage"])
            ch_t0[ptr] = int(ch["t0"])
            ch_t_mid[ptr] = int(ch["t_mid"])
            ch_t_last[ptr] = int(ch["t_last"])

            ch_task_id[ptr] = ep_task_id[ei]
            ch_base_task_id[ptr] = ep_base_task_id[ei]
            ch_src_loc_id[ptr] = ep_src_loc_id[ei]
            ch_goal_exact_id[ptr] = ep_goal_exact_id[ei]
            ch_goal_loc_id[ptr] = ep_goal_loc_id[ei]
            ch_goal_container_id[ptr] = ep_goal_container_id[ei]
            ch_prec_group_id[ptr] = ep_prec_group_id[ei]
            ch_is_bib[ptr] = ep_is_bib[ei]

            ch_ee_disp_cm[ptr] = ch["ee_disp_cm"]
            ch_src_disp_cm[ptr] = ch["src_disp_cm"]
            ch_descent_vz_cms[ptr] = float(ch["descent_vz_cms"])
            ch_speed_ee_cms[ptr] = float(ch["speed_ee_cms"])
            ch_pre_contact_decel_cms[ptr] = float(ch["pre_contact_decel_cms"])
            ch_grip_open_rate_mms[ptr] = float(ch["grip_open_rate_mms"])
            ch_obj_goal_dz_cm[ptr] = float(ch["obj_goal_dz_cm"])
            ch_obj_goal_dxy_cm[ptr] = float(ch["obj_goal_dxy_cm"])
            ch_time_to_release_s[ptr] = float(ch["time_to_release_s"])
            ch_time_to_contact_s[ptr] = float(ch["time_to_contact_s"])
            ptr += 1

    assert ptr == N

    # Compute exact episode-level and chunk-level 4-category coverage audit (excl same task & same ep)
    same_task_ep = ep_task_id[:, None] == ep_task_id[None, :]
    valid_ep = ~same_task_ep
    ss_ep = ep_src_loc_id[:, None] == ep_src_loc_id[None, :]
    sg_exact_ep = ep_goal_exact_id[:, None] == ep_goal_exact_id[None, :]
    sg_loc_ep = ep_goal_loc_id[:, None] == ep_goal_loc_id[None, :]

    def _cov_summary(mask_q: np.ndarray, sg_mat: np.ndarray) -> Dict[str, Any]:
        out: Dict[str, Any] = {"n_episodes": int(mask_q.sum())}
        mats = {
            "SS_SG": valid_ep & ss_ep & sg_mat,
            "SS_DG": valid_ep & ss_ep & (~sg_mat),
            "DS_SG": valid_ep & (~ss_ep) & sg_mat,
            "DS_DG": valid_ep & (~ss_ep) & (~sg_mat),
        }
        tot_valid = valid_ep[mask_q].sum(axis=1).astype(np.float64)
        for cname, mat in mats.items():
            cnts = mat[mask_q].sum(axis=1)
            out[cname] = {
                "coverage_pct": round(100.0 * float((cnts > 0).mean()), 2),
                "mean_cand_eps": round(float(cnts.mean()), 2),
                "median_cand_eps": round(float(np.median(cnts)), 1),
                "min_cand_eps": int(cnts.min()),
                "max_cand_eps": int(cnts.max()),
                "mean_rand_prior_pct": round(100.0 * float((cnts / np.maximum(tot_valid, 1.0)).mean()), 3),
            }
        # Also check 3-way (SS_DG & DS_SG & DS_DG) and 4-way (all 4) joint coverage
        c3 = (mats["SS_DG"][mask_q].sum(axis=1) > 0) & (mats["DS_SG"][mask_q].sum(axis=1) > 0) & (mats["DS_DG"][mask_q].sum(axis=1) > 0)
        c4 = c3 & (mats["SS_SG"][mask_q].sum(axis=1) > 0)
        out["joint_3way_coverage_pct"] = round(100.0 * float(c3.mean()), 2)
        out["joint_4way_coverage_pct"] = round(100.0 * float(c4.mean()), 2)
        return out

    # Same-stage chunk-level coverage audit (for each macro stage, excluding same task)
    stage_cov_audit: Dict[str, Any] = {}
    for st_id, st_name in enumerate(STAGE_NAMES):
        idx_st = np.where(ch_macro_stage == st_id)[0]
        t_st = ch_task_id[idx_st]
        s_st = ch_src_loc_id[idx_st]
        g_st = ch_goal_exact_id[idx_st]
        v_st = t_st[:, None] != t_st[None, :]
        ss_st = s_st[:, None] == s_st[None, :]
        sg_st = g_st[:, None] == g_st[None, :]
        tot_st = v_st.sum(axis=1).astype(np.float64)
        st_rec: Dict[str, Any] = {"n_chunks": int(len(idx_st))}
        for cname, mat in (
            ("SS_SG", v_st & ss_st & sg_st),
            ("SS_DG", v_st & ss_st & (~sg_st)),
            ("DS_SG", v_st & (~ss_st) & sg_st),
            ("DS_DG", v_st & (~ss_st) & (~sg_st)),
        ):
            cnts = mat.sum(axis=1)
            st_rec[cname] = {
                "coverage_pct": round(100.0 * float((cnts > 0).mean()), 2),
                "mean_cand_chunks": round(float(cnts.mean()), 2),
                "mean_rand_prior_pct": round(100.0 * float((cnts / np.maximum(tot_st, 1.0)).mean()), 3),
            }
        stage_cov_audit[st_name] = st_rec

    # Load P4x4 clips and extract raw DINO 1.25Hz, Fixed Anchor E0 signals, saliency, and D4.3 descriptors
    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    clips = _load_heldout_clips(gt_all, gids, p4x4_idx)
    clip_curr = clips["clip_curr"]  # (N, 4, 2, 16, 768) fp16
    clip_fut = clips["clip_fut"]    # (N, 4, 2, 16, 768) fp16
    raw_dino_v0 = clips["raw_dino_v0"]  # (E, 32, 768) fp16
    print(f"[D6.3 Prep] Loaded all {N} clips in {time.monotonic()-t0:.1f}s. Computing raw DINO 1.25Hz & Fixed Anchor E0...", flush=True)

    # Raw DINO 1.25Hz: 4-frame mean pooled (N, 32, 768) fp16
    raw_dino_mean = clip_curr.float().mean(dim=1).reshape(N, NUM_SPATIAL_TOKENS, 768).to(torch.float16)

    # Fixed Anchor E0 (identical sha=7da3f4dfc0de06bb across all D2/D3/D4/D6 models; load via d2_e38b)
    m_anc = load_model_ema("d2_e38b", device=device)
    assert m_anc is not None
    ctx_reuse = torch.empty((N, NUM_SPATIAL_TOKENS, OP_DIM), dtype=torch.float16)
    tgt_reuse = torch.empty((N, NUM_SPATIAL_TOKENS, OP_DIM), dtype=torch.float16)
    saliency_gate = torch.empty((N, NUM_SPATIAL_TOKENS), dtype=torch.float16)
    saliency_top_idx = torch.empty((N, TOP_K_ACTIVE_CELLS), dtype=torch.int16)

    # Also compute D4.3 frozen DINO cell descriptors (using D4.3-Unified config: center_view=True, detrend_cell_alpha=0.35)
    d43_ckpt = torch.load(MODEL_SPECS["d43_unified"]["full_ckpt"], map_location="cpu", weights_only=False)
    d43_corr_cfg = d43_ckpt["config"]["corr_cfg"]
    d43_app = torch.empty((N, 2, 16, 768), dtype=torch.float16)
    d43_delta = torch.empty((N, 2, 16, 768), dtype=torch.float16)
    d43_act = torch.empty((N, 2, 16), dtype=torch.float16)
    d43_phase = torch.empty((N, 2, 16, 3), dtype=torch.float16)

    bs = 256
    with torch.inference_mode():
        for s in range(0, N, bs):
            e = min(s + bs, N)
            cb = clip_curr[s:e].to(device=device, dtype=torch.float32)
            fb = clip_fut[s:e].to(device=device, dtype=torch.float32)
            anc = m_anc.encode_e38b_anchor_signals(cb, None, fb, None)
            ctx_b = anc["ctx_reuse"].float()
            tgt_b = anc["tgt_reuse"].float()
            gate_b, tidx_b, _, _ = compute_self_supervised_saliency(
                tgt_b, top_k=TOP_K_ACTIVE_CELLS, bg_floor=BG_SALIENCY_FLOOR
            )
            ctx_reuse[s:e] = ctx_b.to(torch.float16).cpu()
            tgt_reuse[s:e] = tgt_b.to(torch.float16).cpu()
            saliency_gate[s:e] = gate_b.to(torch.float16).cpu()
            saliency_top_idx[s:e] = tidx_b.to(torch.int16).cpu()

            desc_b = extract_frozen_dino_cell_descriptors(
                cb,
                center_view=bool(d43_corr_cfg["center_view"]),
                detrend_cell_alpha=float(d43_corr_cfg["detrend_cell_alpha"]),
                app_frame=str(d43_corr_cfg.get("app_frame", "mean")),
            )
            d43_app[s:e] = desc_b["app"].to(torch.float16).cpu()
            d43_delta[s:e] = desc_b["delta"].to(torch.float16).cpu()
            d43_act[s:e] = desc_b["act"].to(torch.float16).cpu()
            d43_phase[s:e] = desc_b["phase"].to(torch.float16).cpu()

    del m_anc
    torch.cuda.empty_cache()

    audit = {
        "n_episodes_heldout": E,
        "n_val_episodes": int((ep_split == 0).sum()),
        "n_test_episodes": int((ep_split == 1).sum()),
        "n_bib_episodes": int(ep_is_bib.sum()),
        "n_non_bib_episodes": int((~ep_is_bib).sum()),
        "n_chunks_all": N,
        "n_chunks_has_next": int(ch_has_next.sum()),
        "stage_counts_all": {STAGE_NAMES[i]: int((ch_macro_stage == i).sum()) for i in range(5)},
        "stage_counts_has_next": {STAGE_NAMES[i]: int(((ch_macro_stage == i) & ch_has_next).sum()) for i in range(5)},
        "taxonomy": {
            "n_tasks_heldout": len(task_names),
            "n_base_tasks_heldout": len(base_task_names),
            "n_distractor_variant_tasks_heldout": len(task_names) - len(base_task_names),
            "src_obj_classes": ["akita_black_bowl"],
            "src_locs": src_loc_names,
            "goal_exact_list": goal_exact_names,
            "goal_locs": goal_loc_names,
            "goal_containers": goal_container_names,
            "precision_groups": prec_group_names,
        },
        "episode_coverage_exact_goal": {
            "all_heldout": _cov_summary(np.ones(E, dtype=bool), sg_exact_ep),
            "val_only": _cov_summary(ep_split == 0, sg_exact_ep),
            "test_unseen10": _cov_summary(ep_split == 1, sg_exact_ep),
            "bib_all": _cov_summary(ep_is_bib, sg_exact_ep),
            "non_bib_all": _cov_summary(~ep_is_bib, sg_exact_ep),
            "bib_test": _cov_summary(ep_is_bib & (ep_split == 1), sg_exact_ep),
            "non_bib_test": _cov_summary((~ep_is_bib) & (ep_split == 1), sg_exact_ep),
        },
        "episode_coverage_goal_loc": {
            "all_heldout": _cov_summary(np.ones(E, dtype=bool), sg_loc_ep),
            "test_unseen10": _cov_summary(ep_split == 1, sg_loc_ep),
            "bib_all": _cov_summary(ep_is_bib, sg_loc_ep),
            "non_bib_all": _cov_summary(~ep_is_bib, sg_loc_ep),
        },
        "same_stage_chunk_coverage_exact_goal": stage_cov_audit,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    atomic_write_json(audit, audit_path)

    payload = {
        "vocab": {
            "task_names": task_names,
            "base_task_names": base_task_names,
            "src_loc_names": src_loc_names,
            "goal_exact_names": goal_exact_names,
            "goal_loc_names": goal_loc_names,
            "goal_container_names": goal_container_names,
            "prec_group_names": prec_group_names,
        },
        "ep": {
            "gid": ep_gid,
            "split": ep_split,
            "task_id": ep_task_id,
            "base_task_id": ep_base_task_id,
            "src_loc_id": ep_src_loc_id,
            "goal_exact_id": ep_goal_exact_id,
            "goal_loc_id": ep_goal_loc_id,
            "goal_container_id": ep_goal_container_id,
            "prec_group_id": ep_prec_group_id,
            "is_bib": ep_is_bib,
            "M": ep_M,
            "T": ep_T,
            "m_grasp": ep_m_grasp,
            "m_release": ep_m_release,
            "t_grasp": ep_t_grasp,
            "t_release": ep_t_release,
            "t_contact": ep_t_contact,
            "chunk_start": ep_chunk_start,
            "chunk_end": ep_chunk_end,
            "p_src_0_cm": ep_p_src_0_cm,
            "p_goal_0_cm": ep_p_goal_0_cm,
            "init_rel_xyz_cm": ep_init_rel_xyz_cm,
            "ep_rel_dz_cm": ep_rel_dz_cm,
            "ep_rel_dxy_cm": ep_rel_dxy_cm,
            "ep_rel_dx_cm": ep_rel_dx_cm,
            "ep_rel_dy_cm": ep_rel_dy_cm,
            "ep_pre_rel_vz_cms": ep_pre_rel_vz_cms,
            "ep_pre_rel_decel_cms": ep_pre_rel_decel_cms,
            "ep_contact_before_rel_s": ep_contact_before_rel_s,
            "ep_t_rel_after_grasp_s": ep_t_rel_after_grasp_s,
            "traj_approach_ee_src_cm": ep_traj_approach_ee_src_cm,
            "traj_pre_rel_cm": ep_traj_pre_rel_cm,
            "traj_pre_rel_shape_cm": ep_traj_pre_rel_shape_cm,
            "traj_pre_rel_vz_cms": ep_traj_pre_rel_vz_cms,
            "traj_carry_rel_cm": ep_traj_carry_rel_cm,
            "traj_carry_shape_cm": ep_traj_carry_shape_cm,
        },
        "ch": {
            "ep_idx": ch_ep_idx,
            "gid": ch_gid,
            "split": ch_split,
            "m": ch_m,
            "M": ch_M,
            "has_next": ch_has_next,
            "m_grasp": ch_m_grasp,
            "m_release": ch_m_release,
            "macro_stage": ch_macro_stage,
            "t0": ch_t0,
            "t_mid": ch_t_mid,
            "t_last": ch_t_last,
            "task_id": ch_task_id,
            "base_task_id": ch_base_task_id,
            "src_loc_id": ch_src_loc_id,
            "goal_exact_id": ch_goal_exact_id,
            "goal_loc_id": ch_goal_loc_id,
            "goal_container_id": ch_goal_container_id,
            "prec_group_id": ch_prec_group_id,
            "is_bib": ch_is_bib,
            "ee_disp_cm": ch_ee_disp_cm,
            "src_disp_cm": ch_src_disp_cm,
            "descent_vz_cms": ch_descent_vz_cms,
            "speed_ee_cms": ch_speed_ee_cms,
            "pre_contact_decel_cms": ch_pre_contact_decel_cms,
            "grip_open_rate_mms": ch_grip_open_rate_mms,
            "obj_goal_dz_cm": ch_obj_goal_dz_cm,
            "obj_goal_dxy_cm": ch_obj_goal_dxy_cm,
            "time_to_release_s": ch_time_to_release_s,
            "time_to_contact_s": ch_time_to_contact_s,
        },
        "raw_dino_mean": raw_dino_mean,
        "raw_dino_v0": raw_dino_v0,
        "ctx_reuse": ctx_reuse,
        "tgt_reuse": tgt_reuse,
        "saliency_gate": saliency_gate,
        "saliency_top_idx": saliency_top_idx,
        "d43_desc": {
            "app": d43_app,
            "delta": d43_delta,
            "act": d43_act,
            "phase": d43_phase,
            "corr_cfg": d43_corr_cfg,
        },
    }
    torch.save(payload, meta_path)
    print(f"[D6.3 Prep] Saved shared_meta.pt ({meta_path.stat().st_size/1e9:.2f} GB) & audit in {time.monotonic()-t0:.1f}s", flush=True)
    return meta_path


@torch.inference_mode()
def extract_model_cache(
    model_key: str,
    device: torch.device,
    clip_curr: torch.Tensor,
    saliency_gate: torch.Tensor,
    saliency_top_idx: torch.Tensor,
    overwrite: bool = False,
) -> Path:
    """Extract frozen EMA embeddings + exact Router projections for one model across all 14,113 chunks."""
    out_path = D63_CACHE_DIR / f"model_{model_key}.pt"
    if out_path.is_file() and not overwrite:
        print(f"[D6.3 Prep] Cache already exists -> {out_path}", flush=True)
        return out_path

    if model_key == "raw_125hz":
        return out_path

    t0 = time.monotonic()
    spec = MODEL_SPECS[model_key]
    N = int(clip_curr.shape[0])
    model = load_model_ema(model_key, device=device)
    assert model is not None
    enc = get_ema_encoder(model_key, model)

    z_ctx = torch.empty((N, NUM_SPATIAL_TOKENS, CTX_DIM), dtype=torch.float16)
    z_op = torch.empty((N, NUM_SPATIAL_TOKENS, OP_DIM), dtype=torch.float16)

    bs = 256
    for s in range(0, N, bs):
        e = min(s + bs, N)
        cb = clip_curr[s:e].to(device=device, dtype=torch.float32)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            b_full = enc(cb)
        z_ctx[s:e] = b_full[..., :CTX_DIM].to(torch.float16).cpu()
        z_op[s:e] = b_full[..., CTX_DIM:].to(torch.float16).cpu()

    out: Dict[str, Any] = {
        "model_key": model_key,
        "label": spec["label"],
        "z_ctx": z_ctx,
        "z_op": z_op,
    }

    if spec["has_router"]:
        rm = get_ema_reuse_module(model_key, model)
        rk = spec["router_kind"]
        temp = float(rm.log_temp.exp().clamp(0.05, 0.50).item())
        out["router_kind"] = rk
        out["router_temp"] = temp
        out["top_k_donors"] = int(rm.top_k_donors)

        if rk in ("d2_chunk", "d41_chunk", "d43_chunk"):
            q_list, k_list = [], []
            for s in range(0, N, bs):
                e = min(s + bs, N)
                zb = z_op[s:e].to(device=device, dtype=torch.float32)
                qn = F.normalize(rm.q_proj(zb), dim=-1, eps=1e-6)
                kn = F.normalize(rm.k_proj(zb), dim=-1, eps=1e-6)
                q_list.append(qn.cpu())
                k_list.append(kn.cpu())
            out["q_router"] = torch.cat(q_list, dim=0)  # (N, D) fp32
            out["k_router"] = torch.cat(k_list, dim=0)  # (N, D) fp32

        elif rk in ("d3_cell", "d6_cell"):
            # Exact D3/D6 active-cell cross-position router projection (with saliency gate + 2D spatial detrending + cam_emb)
            K_act = int(saliency_top_idx.shape[1])
            z_op_all = z_op.to(device=device, dtype=torch.float32)
            gate_all = saliency_gate.to(device=device, dtype=torch.float32)
            tidx_all = saliency_top_idx.to(device=device, dtype=torch.long)
            z_gated = z_op_all * gate_all.unsqueeze(-1)
            b_idx = torch.arange(N, device=device)[:, None].expand(N, K_act)
            z_flat = z_gated[b_idx, tidx_all].reshape(N * K_act, OP_DIM)
            cell_flat = tidx_all.reshape(N * K_act)
            sp_f = cell_flat % NUM_PATCHES_4X4
            cam_f = cell_flat // NUM_PATCHES_4X4
            z_det = detrend_2d_spatial_position(z_flat, sp_f)

            d_rk = int(rm.cam_emb.embedding_dim)
            q_cell = torch.empty((N * K_act, d_rk), dtype=torch.float16)
            k_cell = torch.empty((N * K_act, d_rk), dtype=torch.float16)
            bs_c = 4096
            for s in range(0, N * K_act, bs_c):
                e = min(s + bs_c, N * K_act)
                qc = F.normalize(rm.q_proj(z_det[s:e]) + rm.cam_emb(cam_f[s:e]), dim=-1, eps=1e-6)
                kc = F.normalize(rm.k_proj(z_det[s:e]) + rm.cam_emb(cam_f[s:e]), dim=-1, eps=1e-6)
                q_cell[s:e] = qc.to(torch.float16).cpu()
                k_cell[s:e] = kc.to(torch.float16).cpu()
            out["q_cell"] = q_cell.reshape(N, K_act, d_rk)
            out["k_cell"] = k_cell.reshape(N, K_act, d_rk)
            del z_op_all, gate_all, tidx_all, z_gated, z_flat, z_det

        # Also extract distilled P^z student router for D4.1-Full and D4.3-Unified (non-oracle!)
        if spec.get("has_pz_router") and getattr(model, "rel_distill", None) is not None:
            rd = model.rel_distill
            d_tok = int(rd.proj_tok_dim)
            pz_q_n = torch.empty((N, NUM_SPATIAL_TOKENS, d_tok), dtype=torch.float16)
            pz_k_n = torch.empty((N, NUM_SPATIAL_TOKENS, d_tok), dtype=torch.float16)
            pz_alpha = torch.empty((N, NUM_SPATIAL_TOKENS), dtype=torch.float32)
            for s in range(0, N, bs):
                e = min(s + bs, N)
                zb = z_op[s:e].to(device=device, dtype=torch.float32)
                q_raw = rd.q_tok(zb) * rd.q_pos_scale + rd.q_pos_bias
                k_raw = rd.k_tok(zb) * rd.k_pos_scale + rd.k_pos_bias
                qn = F.normalize(q_raw, dim=-1, eps=1e-6)
                kn = F.normalize(k_raw, dim=-1, eps=1e-6)
                gate_logits = rd.cell_gate(zb).squeeze(-1)
                alpha = (0.5 / float(rd.num_tokens)) + 0.5 * torch.softmax(gate_logits, dim=-1)
                pz_q_n[s:e] = qn.to(torch.float16).cpu()
                pz_k_n[s:e] = kn.to(torch.float16).cpu()
                pz_alpha[s:e] = alpha.cpu()
            out["pz_q_n"] = pz_q_n
            out["pz_k_n"] = pz_k_n
            out["pz_alpha"] = pz_alpha
            out["pz_tau"] = float(rd.log_temp.exp().clamp(0.05, 0.30).item())

    torch.save(out, out_path)
    del model
    torch.cuda.empty_cache()
    print(f"[D6.3 Prep] Extracted {model_key:14s} -> {out_path.name} ({out_path.stat().st_size/1e9:.2f} GB) in {time.monotonic()-t0:.1f}s", flush=True)
    return out_path


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D6.3 Step 0: Shared cache + model feature extraction")
    p.add_argument("--models", nargs="+", default=["all"], help="Models to extract ('shared', 'all', or subset)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if "shared" in args.models or "all" in args.models:
        build_shared_meta(device=device, overwrite=args.overwrite)
        if args.models == ["shared"]:
            return

    meta = torch.load(D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    target_models = [m for m in MODEL_ORDER if m != "raw_125hz"] if "all" in args.models else [m for m in args.models if m not in ("shared", "raw_125hz")]

    # Check if any model still needs extraction before loading raw clips
    pending = [m for m in target_models if args.overwrite or not (D63_CACHE_DIR / f"model_{m}.pt").is_file()]
    if not pending:
        print("[D6.3 Prep] All requested model caches already exist.", flush=True)
        return

    with open(D62_GT_DIR / "combo_fine_gt_aug.pkl", "rb") as f:
        gt_all = pickle.load(f)
    gids = meta["ep"]["gid"].tolist()
    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    clips = _load_heldout_clips(gt_all, gids, p4x4_idx)
    clip_curr = clips["clip_curr"]

    for mk in pending:
        extract_model_cache(
            mk,
            device=device,
            clip_curr=clip_curr,
            saliency_gate=meta["saliency_gate"],
            saliency_top_idx=meta["saliency_top_idx"],
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
