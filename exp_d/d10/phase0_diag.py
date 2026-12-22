#!/usr/bin/env python3
"""D10 Phase 0: Frozen Encoder Relational Geometry Diagnosis (STRICTLY VAL-ONLY).

Zero test-set episodes are ever loaded or touched (`split == "val"` strictly enforced).
Evaluates 5 frozen EMA encoders (`LAM_Base`, `D2-E38B`, `D3-CellReuse`, `D8.1-Aligned`,
`D9-Selective`) without updating any encoder parameters:

  Part 1 — Multi-Scale Difference Decodability:
    - 4 spatial views of 384D `z_op`: `fg_pool`, `cam0`, `cam1`, `cam1_center`.
    - Cross-trajectory pairs `Delta_z_ij = z_i - z_j` (`ep_i != ep_j`).
    - Strictly episode-disjoint Probe Train / Val split (ZERO shared endpoints).
    - Global shared bias-free linear Ridge Probe `y_hat_ij = W (z_i - z_j)`.
    - Evaluated in BOTH own latent-distance Q1-Q4 AND fixed unified DINO-distance Q1-Q4
      on identical cross-trajectory Val pairs.
    - Macro (stage change, gripper state, motion energy), Mid (EE 3D disp, vel, dir),
      and Micro (release height, descent vz, release phase, decel residual, container type).
    - Reports R^2, MAE, direction cosine, target variance, and sample count per bucket.

  Part 2 — Quadruple Analogy Relationship Diagnosis (16f chunk scale):
    - Strictly 4 mutually disjoint trajectories `ep(A), ep(B), ep(C), ep(D)`.
    - Combination Val: Cross-Location Container (`Flat -> BiB` at release) & Cross-Location Stage.
    - Goal Chain Val: Cross-Scene (same object, diff layout) & Cross-Object (diff object, diff layout).
    - Reports diff norms, relation direction cosine, normalized parallelogram residual,
      and analogy retrieval `z_A + (z_D - z_C) -> B` (`R@1`, `R@5`, `MRR`) compared against
      single donor `A`, single donor `D`, random relation, reversed relation, and equal-norm
      isotropic random difference vector.

  Part 3 — Self-Supervised Signal Feasibility:
    - 3A: Correspondence between frozen-DINO multi-scale visual differences (`coarse`, `mid`,
      `fine`) and real physical differences across Fixed DINO Q1-Q4.
    - 3B: Unlabeled relation pool audit (`B=256`, 2-4 neighbors/sample -> 512-1024 relations):
      coverage, physical consistency, frozen D3 `forward_pred` relation transport gain
      (`F(c_i, z_j + (z_l - z_k))` vs single donor `j`, `l`, random, reversed, null), and
      endpoint cancellation shortcut audit (`k ≈ j`, `l ≈ i`, `d(i,l) >= d(i,j)`).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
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
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    ENC_DROPOUT,
    ENC_NUM_HEADS,
    ENC_NUM_ST_LAYERS,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    STATE_DIM,
    STATIC_ALPHA,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d2.model import D2SpatialBehaviorEncoder, make_static_twin_p4x4
from exp_d.d3 import BG_SALIENCY_FLOOR, CELL_TOP_K_DONORS, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import D3BehaviorModel, compute_self_supervised_saliency
from exp_d.d6_2 import D62_GT_DIR
from exp_d.d6_3 import parse_combination_task

from exp_d.d10 import (
    D10_PHASE0_DIR,
    D3_CELL_REUSE_FULL_CKPT,
    DEFAULT_SEED,
    PHASE0_MODELS,
    ensure_dirs,
)
from exp_d.d10.multiscale_signals import (
    CAM1_CENTER_LIST,
    COARSE_DIM,
    FINE_DIM,
    MID_DIM,
    compute_curr_fg_weights,
    extract_curr_context_descriptor,
    extract_multiscale_visual_targets,
    pool_zop_views,
)

VIEWS = ("fg_pool", "cam0", "cam1", "cam1_center")
D8_VAL_GT_PKL = REPO_ROOT / "exp_d/d8/outputs/phase0/phase0_val_gt.pkl"


# ---------------------------------------------------------------------------
# 0. Strict Val-Only Dataset Loaders (Combo Val 670 eps & Chain Val 600 eps)
# ---------------------------------------------------------------------------

def load_combo_val_dataset() -> Dict[str, Any]:
    """Load strictly `split == 'val'` Combination episodes (670 eps) with full physical GT & clips."""
    t0 = time.monotonic()
    with open(D62_GT_DIR / "combo_fine_gt_aug.pkl", "rb") as f:
        cg: Dict[int, Dict[str, Any]] = pickle.load(f)
    with open(D8_VAL_GT_PKL, "rb") as f:
        d8 = pickle.load(f)
    assert bool(d8["strict_val_only"]) and (not bool(d8["contains_test_episodes"]))
    d8_co = d8["benchmarks"]["combination"]["episodes"]

    val_gids = sorted(g for g, e in cg.items() if e["split"] == "val")
    assert len(val_gids) == 670, f"Expected 670 Combo Val eps, got {len(val_gids)}"
    for g in val_gids:
        assert cg[g]["split"] == "val" and d8_co[g]["split"] == "val"

    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")

    # Build canonical task/location vocab
    parsed = {g: parse_combination_task(cg[g]["task"], cg[g]) for g in val_gids}
    goal_locs = sorted(set(parsed[g]["goal_loc"] for g in val_gids))
    src_locs = sorted(set(parsed[g]["src_loc"] for g in val_gids))
    tasks = sorted(set(parsed[g]["task"] for g in val_gids))
    gloc2id = {x: i for i, x in enumerate(goal_locs)}
    sloc2id = {x: i for i, x in enumerate(src_locs)}
    task2id = {x: i for i, x in enumerate(tasks)}

    # Collect all chunks with has_next (m < M - 1) PLUS ensure exact release chunk is always included
    rows: List[Tuple[int, int]] = []
    for g in val_gids:
        M = int(cg[g]["M"])
        for m in range(M - 1):
            rows.append((g, m))
    N = len(rows)

    clip_curr = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)
    clip_fut = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)

    ep_gid = np.empty(N, dtype=np.int64)
    ch_m = np.empty(N, dtype=np.int64)
    ch_m_rel = np.empty(N, dtype=np.int64)
    ch_rel_offset = np.empty(N, dtype=np.int64)
    ch_task_id = np.empty(N, dtype=np.int64)
    ch_gloc_id = np.empty(N, dtype=np.int64)
    ch_sloc_id = np.empty(N, dtype=np.int64)
    ch_is_bib = np.empty(N, dtype=np.float32)

    # Physical GT arrays (strictly offline diagnostic!)
    stage_idx = np.empty(N, dtype=np.int64)
    stage_oh = np.zeros((N, 5), dtype=np.float32)
    grip_width_mm = np.empty(N, dtype=np.float32)
    grip_cmd_mean = np.empty(N, dtype=np.float32)
    speed_ee_cms = np.empty(N, dtype=np.float32)
    ee_disp_3d = np.empty((N, 3), dtype=np.float32)
    ee_disp_norm = np.empty(N, dtype=np.float32)
    ee_vel_3d = np.empty((N, 3), dtype=np.float32)
    ee_dir_3d = np.empty((N, 3), dtype=np.float32)

    obj_goal_dz = np.empty(N, dtype=np.float32)
    obj_goal_dxy = np.empty(N, dtype=np.float32)
    descent_vz = np.empty(N, dtype=np.float32)
    time_to_rel = np.empty(N, dtype=np.float32)
    grip_open_rate = np.empty(N, dtype=np.float32)
    pre_contact_decel = np.empty(N, dtype=np.float32)
    vz_decel = np.empty(N, dtype=np.float32)
    ep_rel_dz = np.empty(N, dtype=np.float32)
    ep_pre_rel_vz = np.empty(N, dtype=np.float32)
    ep_pre_rel_decel = np.empty(N, dtype=np.float32)

    by_gid = collections.defaultdict(list)
    for idx_i, (g, m) in enumerate(rows):
        by_gid[g].append((idx_i, m))

    mm_cache: Dict[str, np.ndarray] = {}
    dt = 0.05
    for g in val_gids:
        ep = cg[g]
        e8 = d8_co[g]
        pt = parsed[g]
        M = int(ep["M"])
        T = int(ep["T"])
        actions = np.asarray(e8["actions_20hz"], dtype=np.float32)
        ee_pos = np.asarray(e8["ee_pos_20hz"], dtype=np.float32)

        rec = p4x4_idx.records_by_gid[g]
        pf = rec["patches_file"]
        if pf not in mm_cache:
            mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
        off, ln = int(rec["offset"]), int(rec["length"])
        ep_arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)

        for idx_i, m in by_gid[g]:
            idx_c = np.minimum(4 * m + np.arange(CHUNK_FRAMES_S4), ln - 1)
            idx_f = np.minimum(4 * min(m + 1, M - 1) + np.arange(CHUNK_FRAMES_S4), ln - 1)
            clip_curr[idx_i] = torch.from_numpy(ep_arr[idx_c])
            clip_fut[idx_i] = torch.from_numpy(ep_arr[idx_f])

            c = ep["chunks"][m]
            t0_r, tl_r = int(c["t0"]), int(c["t_last"])
            sl = slice(t0_r, min(tl_r + 1, T))
            dur = max((tl_r - t0_r) * dt, dt)

            ep_gid[idx_i] = g
            ch_m[idx_i] = m
            ch_m_rel[idx_i] = int(ep["m_release"])
            ch_rel_offset[idx_i] = int(c["rel_chunk_offset"])
            ch_task_id[idx_i] = task2id[pt["task"]]
            ch_gloc_id[idx_i] = gloc2id[pt["goal_loc"]]
            ch_sloc_id[idx_i] = sloc2id[pt["src_loc"]]
            ch_is_bib[idx_i] = 1.0 if pt["is_bib"] else 0.0

            st = int(c["macro_stage"])
            stage_idx[idx_i] = st
            stage_oh[idx_i, st] = 1.0
            grip_width_mm[idx_i] = float(c["grip_width_end_mm"])
            grip_cmd_mean[idx_i] = float(actions[sl, 6].mean()) if sl.stop > sl.start else 0.0
            speed_ee_cms[idx_i] = float(c["speed_ee_cms"])

            disp = np.asarray(c["ee_disp_cm"], dtype=np.float32)
            ee_disp_3d[idx_i] = disp
            dnorm = float(np.linalg.norm(disp))
            ee_disp_norm[idx_i] = dnorm
            ee_vel_3d[idx_i] = disp / dur
            ee_dir_3d[idx_i] = disp / max(dnorm, 1.0)  # smooth attenuation below 1 cm

            obj_goal_dz[idx_i] = float(c["obj_goal_dz_cm"])
            obj_goal_dxy[idx_i] = float(c["obj_goal_dxy_cm"])
            descent_vz[idx_i] = float(c["descent_vz_cms"])
            time_to_rel[idx_i] = float(c["time_to_release_s"])
            grip_open_rate[idx_i] = float(c["grip_open_rate_mms"])
            pre_contact_decel[idx_i] = float(c["pre_contact_decel_cms"])
            vz_decel[idx_i] = float(c["vz_decel_cms"])
            ep_rel_dz[idx_i] = float(ep["ep_rel_dz_cm"])
            ep_pre_rel_vz[idx_i] = float(ep["ep_pre_rel_vz_cms"])
            ep_pre_rel_decel[idx_i] = float(ep["ep_pre_rel_decel_cms"])
    mm_cache.clear()

    # Compute fixed model-independent DINO chunk descriptor for unified distance bucketing
    # Concatenate mean frame-0 DINO + frame-delta DINO (both L2-normalized)
    with torch.no_grad():
        x_f = clip_curr.float()
        d0 = F.normalize(x_f[:, 0].mean(dim=(1, 2)), dim=-1, eps=1e-6)
        dd = F.normalize((x_f[:, 3] - x_f[:, 0]).mean(dim=(1, 2)), dim=-1, eps=1e-6)
        dino_desc = F.normalize(torch.cat([d0, dd], dim=-1), dim=-1, eps=1e-6).numpy()

    # Within-task residual of pre_contact_decel (subtract task mean over release-window chunks)
    decel_resid = pre_contact_decel.copy()
    rel_win_mask = np.abs(ch_rel_offset) <= 1
    for tid in np.unique(ch_task_id):
        tm = (ch_task_id == tid) & rel_win_mask
        if tm.sum() >= 2:
            decel_resid[ch_task_id == tid] = pre_contact_decel[ch_task_id == tid] - float(pre_contact_decel[tm].mean())

    print(
        f"[Phase0] Loaded Combo Val: {len(val_gids)} eps, {N} chunks "
        f"(rel_win={int(rel_win_mask.sum())}, exact_rel={int((ch_rel_offset==0).sum())}) in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return {
        "name": "combination",
        "N": N,
        "n_eps": len(val_gids),
        "clip_curr": clip_curr,
        "clip_fut": clip_fut,
        "dino_desc": dino_desc,
        "ep_gid": ep_gid,
        "ch_m": ch_m,
        "ch_m_rel": ch_m_rel,
        "ch_rel_offset": ch_rel_offset,
        "task_id": ch_task_id,
        "gloc_id": ch_gloc_id,
        "sloc_id": ch_sloc_id,
        "is_bib": ch_is_bib,
        "goal_locs": goal_locs,
        "stage_idx": stage_idx,
        "phys": {
            "macro_stage_oh": stage_oh,                              # (N, 5)
            "macro_stage_scalar": stage_idx[:, None].astype(np.float32),  # (N, 1)
            "macro_grip_state": np.stack([grip_width_mm, grip_cmd_mean], axis=-1),  # (N, 2)
            "macro_motion_energy": np.stack([speed_ee_cms, ee_disp_norm], axis=-1), # (N, 2)
            "mid_ee_disp_3d": ee_disp_3d,                            # (N, 3)
            "mid_ee_vel_3d": ee_vel_3d,                              # (N, 3)
            "mid_ee_dir_3d": ee_dir_3d,                              # (N, 3)
            "micro_rel_height": obj_goal_dz[:, None],                # (N, 1)
            "micro_descent_vz": descent_vz[:, None],                 # (N, 1)
            "micro_release_phase": np.stack([time_to_rel, grip_open_rate], axis=-1),  # (N, 2)
            "micro_decel_resid": np.stack([decel_resid, vz_decel], axis=-1),          # (N, 2)
            "micro_container_type": ch_is_bib[:, None],              # (N, 1)
            "micro_ep_rel_dz": ep_rel_dz[:, None],
            "micro_ep_pre_rel_vz": ep_pre_rel_vz[:, None],
            "micro_ep_pre_rel_decel": ep_pre_rel_decel[:, None],
        },
    }


def load_chain_val_dataset(max_eps: int = 600, seed: int = 10002) -> Dict[str, Any]:
    """Load strictly `split == 'val'` Goal Chain episodes (stratified across all 50 layouts)."""
    t0 = time.monotonic()
    with open(D8_VAL_GT_PKL, "rb") as f:
        d8 = pickle.load(f)
    assert bool(d8["strict_val_only"]) and (not bool(d8["contains_test_episodes"]))
    eps_dict = d8["benchmarks"]["chain"]["episodes"]

    by_layout = collections.defaultdict(list)
    valid_gids = []
    for gid, e in eps_dict.items():
        assert e["split"] == "val"
        if int(e["s4_len"]) >= 9 and len(np.unique(e["kin_stage_20hz"])) >= 3:
            valid_gids.append(int(gid))
            by_layout[int(e["layout"])].append(int(gid))

    rng = np.random.default_rng(seed)
    chosen_gids: List[int] = []
    layouts = sorted(by_layout.keys())
    per_lay = max(2, max_eps // max(len(layouts), 1))
    for lay in layouts:
        gl = sorted(by_layout[lay])
        if len(gl) <= per_lay:
            chosen_gids.extend(gl)
        else:
            chosen_gids.extend(rng.choice(gl, size=per_lay, replace=False).tolist())
    if len(chosen_gids) < max_eps:
        rem = sorted(set(valid_gids) - set(chosen_gids))
        need = min(max_eps - len(chosen_gids), len(rem))
        if need > 0:
            chosen_gids.extend(rng.choice(rem, size=need, replace=False).tolist())
    chosen_gids = sorted(chosen_gids[:max_eps])

    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="chain")
    obj_cats = sorted(
        set(str(x) for g in chosen_gids for x in np.unique(eps_dict[g]["s4_obj_cat"]))
    )
    obj2id = {x: i for i, x in enumerate(obj_cats)}
    tasks = sorted(set(str(eps_dict[g]["task"]) for g in chosen_gids))
    task2id = {x: i for i, x in enumerate(tasks)}

    rows: List[Tuple[int, int]] = []
    for g in chosen_gids:
        ln = int(eps_dict[g]["s4_len"])
        M = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
        for m in range(M - 1):
            rows.append((g, m))
    N = len(rows)

    clip_curr = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)
    clip_fut = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)

    ep_gid = np.empty(N, dtype=np.int64)
    ch_m = np.empty(N, dtype=np.int64)
    layout_id = np.empty(N, dtype=np.int64)
    obj_cat_id = np.empty(N, dtype=np.int64)
    task_id = np.empty(N, dtype=np.int64)
    kin_stage = np.empty(N, dtype=np.int64)
    stage_oh = np.zeros((N, 6), dtype=np.float32)

    grip_width_mm = np.empty(N, dtype=np.float32)
    grip_cmd_mean = np.empty(N, dtype=np.float32)
    speed_ee_cms = np.empty(N, dtype=np.float32)
    ee_disp_3d = np.empty((N, 3), dtype=np.float32)
    ee_disp_norm = np.empty(N, dtype=np.float32)
    ee_vel_3d = np.empty((N, 3), dtype=np.float32)
    ee_dir_3d = np.empty((N, 3), dtype=np.float32)

    by_gid = collections.defaultdict(list)
    for idx_i, (g, m) in enumerate(rows):
        by_gid[g].append((idx_i, m))

    mm_cache: Dict[str, np.ndarray] = {}
    dt = 0.05
    for g in chosen_gids:
        e = eps_dict[g]
        rec = p4x4_idx.records_by_gid[g]
        pf = rec["patches_file"]
        if pf not in mm_cache:
            mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
        off, ln = int(rec["offset"]), int(rec["length"])
        ep_arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
        M = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4

        ee_pos = np.asarray(e["ee_pos_20hz"], dtype=np.float32)
        speed = np.asarray(e["speed_ee_20hz"], dtype=np.float32)
        grip_w = np.asarray(e["grip_width_20hz"], dtype=np.float32)
        actions = np.asarray(e["actions_20hz"], dtype=np.float32)
        ks_20 = np.asarray(e["kin_stage_20hz"], dtype=np.int64)
        oc_s4 = e["s4_obj_cat"]
        T = int(e["T"])

        for idx_i, m in by_gid[g]:
            idx_c = np.minimum(4 * m + np.arange(CHUNK_FRAMES_S4), ln - 1)
            idx_f = np.minimum(4 * min(m + 1, M - 1) + np.arange(CHUNK_FRAMES_S4), ln - 1)
            clip_curr[idx_i] = torch.from_numpy(ep_arr[idx_c])
            clip_fut[idx_i] = torch.from_numpy(ep_arr[idx_f])

            t0_r = min(int(idx_c[0]) * TEMPORAL_STRIDE_S4, T - 1)
            tl_r = min(int(idx_c[-1]) * TEMPORAL_STRIDE_S4, T - 1)
            sl = slice(t0_r, min(tl_r + 1, T))
            dur = max((tl_r - t0_r) * dt, dt)

            ep_gid[idx_i] = g
            ch_m[idx_i] = m
            layout_id[idx_i] = int(e["layout"])
            task_id[idx_i] = task2id[str(e["task"])]

            # Majority kinematic stage and object category in chunk
            ks_seg = ks_20[sl] if sl.stop > sl.start else ks_20[t0_r : t0_r + 1]
            vals, cnts = np.unique(ks_seg, return_counts=True)
            kst = int(vals[np.argmax(cnts)])
            kin_stage[idx_i] = kst
            if 0 <= kst < 6:
                stage_oh[idx_i, kst] = 1.0

            oc_seg = [str(oc_s4[min(int(k), len(oc_s4) - 1)]) for k in idx_c]
            oc_maj = collections.Counter(oc_seg).most_common(1)[0][0]
            obj_cat_id[idx_i] = obj2id[oc_maj]

            grip_width_mm[idx_i] = float(grip_w[tl_r] * 1000.0)
            grip_cmd_mean[idx_i] = float(actions[sl, 6].mean()) if sl.stop > sl.start else 0.0
            speed_ee_cms[idx_i] = float(speed[sl].mean() * 100.0) if sl.stop > sl.start else 0.0

            disp = (ee_pos[tl_r] - ee_pos[t0_r]) * 100.0
            ee_disp_3d[idx_i] = disp
            dnorm = float(np.linalg.norm(disp))
            ee_disp_norm[idx_i] = dnorm
            ee_vel_3d[idx_i] = disp / dur
            ee_dir_3d[idx_i] = disp / max(dnorm, 1.0)
    mm_cache.clear()

    with torch.no_grad():
        x_f = clip_curr.float()
        d0 = F.normalize(x_f[:, 0].mean(dim=(1, 2)), dim=-1, eps=1e-6)
        dd = F.normalize((x_f[:, 3] - x_f[:, 0]).mean(dim=(1, 2)), dim=-1, eps=1e-6)
        dino_desc = F.normalize(torch.cat([d0, dd], dim=-1), dim=-1, eps=1e-6).numpy()

    print(
        f"[Phase0] Loaded Chain Val: {len(chosen_gids)} eps ({len(np.unique(layout_id))} layouts), "
        f"{N} chunks in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return {
        "name": "chain",
        "N": N,
        "n_eps": len(chosen_gids),
        "clip_curr": clip_curr,
        "clip_fut": clip_fut,
        "dino_desc": dino_desc,
        "ep_gid": ep_gid,
        "ch_m": ch_m,
        "layout_id": layout_id,
        "obj_cat_id": obj_cat_id,
        "obj_cats": obj_cats,
        "task_id": task_id,
        "stage_idx": kin_stage,
        "phys": {
            "macro_stage_oh": stage_oh,                               # (N, 6)
            "macro_stage_scalar": kin_stage[:, None].astype(np.float32),
            "macro_grip_state": np.stack([grip_width_mm, grip_cmd_mean], axis=-1),
            "macro_motion_energy": np.stack([speed_ee_cms, ee_disp_norm], axis=-1),
            "mid_ee_disp_3d": ee_disp_3d,
            "mid_ee_vel_3d": ee_vel_3d,
            "mid_ee_dir_3d": ee_dir_3d,
        },
    }


# ---------------------------------------------------------------------------
# 1. Frozen Encoder Loader & 4-View Feature Extractor
# ---------------------------------------------------------------------------

def load_frozen_local_encoder(ckpt_path: Path, device: torch.device) -> D2SpatialBehaviorEncoder:
    """Load exact frozen EMA `D2SpatialBehaviorEncoder` from any D2/D3/D8.1/D9/D10 `encoder_ema.pt`."""
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    enc = D2SpatialBehaviorEncoder(
        embed_dim=DINO_DIM,
        num_st_layers=int(cfg.get("num_st_layers", ENC_NUM_ST_LAYERS)),
        num_heads=ENC_NUM_HEADS,
        ffn_dim=4 * DINO_DIM,
        max_frames=CHUNK_FRAMES_S4,
        num_cameras=NUM_CAMERAS,
        num_patches=NUM_PATCHES_4X4,
        dropout=0.0,
    ).to(device)
    enc.load_state_dict(pl["encoder_state_dict"], strict=True)
    enc.eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc


@torch.inference_mode()
def encode_dataset_4views(
    enc: D2SpatialBehaviorEncoder,
    clip_curr: torch.Tensor,
    w_all: torch.Tensor,
    w_cam0: torch.Tensor,
    w_cam1: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> Dict[str, np.ndarray]:
    """Encode all chunks with frozen encoder and extract 4 view-aligned 384D `z_op` representations."""
    N = clip_curr.shape[0]
    out = {v: np.empty((N, OP_DIM), dtype=np.float32) for v in VIEWS}
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        cc = clip_curr[s:e].to(device=device, dtype=torch.float32)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            b = enc(cc)
        z_op = b[:, :, CTX_DIM:].float()  # (b, 32, 384)
        pooled = pool_zop_views(
            z_op,
            cc,
            w_all=w_all[s:e],
            w_cam0=w_cam0[s:e],
            w_cam1=w_cam1[s:e],
        )
        for v in VIEWS:
            out[v][s:e] = pooled[v].cpu().numpy()
    return out


# ---------------------------------------------------------------------------
# 2. Part 1 — Multi-Scale Difference Decodability (Episode-Disjoint Pairs)
# ---------------------------------------------------------------------------

def make_episode_disjoint_split(
    ep_gid: np.ndarray,
    strat_key: Optional[np.ndarray] = None,
    train_frac: float = 0.60,
    seed: int = 10101,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return boolean chunk masks `(train_mask, val_mask)` with STRICTLY disjoint episodes."""
    rng = np.random.default_rng(seed)
    uniq_eps = np.unique(ep_gid)
    train_eps = set()
    if strat_key is not None:
        ep_to_st = {}
        for g in uniq_eps.tolist():
            idx0 = int(np.argmax(ep_gid == g))
            ep_to_st[g] = int(strat_key[idx0])
        by_st = collections.defaultdict(list)
        for g, st in ep_to_st.items():
            by_st[st].append(g)
        for st in sorted(by_st.keys()):
            gl = np.array(sorted(by_st[st]), dtype=np.int64)
            rng.shuffle(gl)
            n_tr = max(1, int(round(len(gl) * train_frac)))
            if len(gl) >= 2:
                n_tr = min(n_tr, len(gl) - 1)
            train_eps.update(gl[:n_tr].tolist())
    else:
        perm = rng.permutation(uniq_eps)
        n_tr = int(round(len(perm) * train_frac))
        train_eps.update(perm[:n_tr].tolist())

    tr_mask = np.isin(ep_gid, list(train_eps))
    va_mask = ~tr_mask
    assert len(set(ep_gid[tr_mask].tolist()) & set(ep_gid[va_mask].tolist())) == 0
    return tr_mask, va_mask


def sample_stratified_cross_ep_pairs(
    indices: np.ndarray,
    ep_gid: np.ndarray,
    dino_desc: np.ndarray,
    n_pairs: int,
    *,
    seed: int = 10202,
    enrich_same_group: Optional[np.ndarray] = None,
    same_group_frac: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample fixed cross-trajectory pairs `(idx_i, idx_j, dino_dist)` spanning near-to-far distances.

    Draws a large candidate pool (mixing random cross-ep pairs + near DINO neighbors + optional
    same-group pairs such as same goal location), then uniformly stratifies across DINO distance
    quantiles so Q1..Q4 are densely and cleanly populated!
    """
    rng = np.random.default_rng(seed)
    M = len(indices)
    sub_ep = ep_gid[indices]
    sub_d = torch.from_numpy(dino_desc[indices]).float()

    # 1. Random cross-episode pairs (covers medium & far)
    n_rand = max(n_pairs * 2, 16000)
    a_r = rng.integers(0, M, size=n_rand)
    b_r = rng.integers(0, M, size=n_rand)
    ok_r = sub_ep[a_r] != sub_ep[b_r]
    a_r, b_r = a_r[ok_r], b_r[ok_r]

    # 2. Near DINO cross-episode pairs (ensures dense coverage of very near pairs Q1)
    # Compute cosine sim on subset (M <= ~5000, tiny on CPU/GPU)
    sim = sub_d @ sub_d.T  # (M, M)
    same_ep = torch.from_numpy(sub_ep[:, None] == sub_ep[None, :])
    sim.masked_fill_(same_ep, -2.0)
    k_near = min(12, M - 1)
    _, top_nbr = torch.topk(sim, k=k_near, dim=-1)
    a_n = np.repeat(np.arange(M), k_near)
    b_n = top_nbr.numpy().reshape(-1)
    ok_n = sub_ep[a_n] != sub_ep[b_n]
    a_n, b_n = a_n[ok_n], b_n[ok_n]

    cand_a = [a_r, a_n]
    cand_b = [b_r, b_n]

    # 3. Optional same-group enrichment (e.g., same goal_loc for micro container-type contrast)
    if enrich_same_group is not None and same_group_frac > 0.0:
        sub_g = enrich_same_group[indices]
        by_g = collections.defaultdict(list)
        for loc_i, gval in enumerate(sub_g.tolist()):
            by_g[gval].append(loc_i)
        ga, gb = [], []
        target_g = int(n_pairs * same_group_frac * 2.0)
        groups = [np.array(v, dtype=np.int64) for v in by_g.values() if len(v) >= 2]
        if groups:
            per_g = max(20, target_g // len(groups))
            for arr in groups:
                x1 = rng.choice(arr, size=per_g, replace=True)
                x2 = rng.choice(arr, size=per_g, replace=True)
                ok = sub_ep[x1] != sub_ep[x2]
                ga.append(x1[ok])
                gb.append(x2[ok])
            if ga:
                cand_a.append(np.concatenate(ga))
                cand_b.append(np.concatenate(gb))

    all_a = np.concatenate(cand_a)
    all_b = np.concatenate(cand_b)
    # Deduplicate unordered pairs while preserving random orientation
    lo = np.minimum(all_a, all_b)
    hi = np.maximum(all_a, all_b)
    keys = lo.astype(np.int64) * M + hi.astype(np.int64)
    _, uniq_pos = np.unique(keys, return_index=True)
    all_a = all_a[uniq_pos]
    all_b = all_b[uniq_pos]

    # Compute DINO L2 distances for candidate pairs
    diff_d = dino_desc[indices[all_a]] - dino_desc[indices[all_b]]
    dist_d = np.linalg.norm(diff_d, axis=-1).astype(np.float32)

    # Stratify into 4 balanced DINO distance bands using 25/50/75th percentiles of RANDOM cross-ep pairs
    rand_d = np.linalg.norm(dino_desc[indices[a_r]] - dino_desc[indices[b_r]], axis=-1)
    q25, q50, q75 = np.quantile(rand_d, [0.25, 0.50, 0.75])
    # Also ensure the near tail (below q25) is well represented: 4 bins [0..q25, q25..q50, q50..q75, q75..inf]
    edges = [-1.0, float(q25), float(q50), float(q75), float("inf")]
    per_bin = n_pairs // 4
    sel_a, sel_b, sel_dist = [], [], []
    for bi in range(4):
        bm = np.where((dist_d > edges[bi]) & (dist_d <= edges[bi + 1]))[0]
        take = min(per_bin, len(bm))
        chosen = rng.choice(bm, size=take, replace=False) if len(bm) > take else bm
        sel_a.append(all_a[chosen])
        sel_b.append(all_b[chosen])
        sel_dist.append(dist_d[chosen])

    fa = indices[np.concatenate(sel_a)]
    fb = indices[np.concatenate(sel_b)]
    fd = np.concatenate(sel_dist)
    # Verify strict cross-episode
    assert np.all(ep_gid[fa] != ep_gid[fb])
    # Randomize orientation 50/50 so pairs are strictly antisymmetric / zero-mean
    flip = rng.random(len(fa)) < 0.5
    ia = np.where(flip, fb, fa)
    ib = np.where(flip, fa, fb)
    return ia.astype(np.int64), ib.astype(np.int64), fd.astype(np.float32)


def fit_and_eval_bias_free_diff_probe(
    X_tr: torch.Tensor,         # (N_tr, D) Delta_z_ij (NO bias!)
    Y_tr: torch.Tensor,         # (N_tr, K) Delta_y_ij
    ep_i_tr: np.ndarray,
    ep_j_tr: np.ndarray,
    X_va: torch.Tensor,         # (N_va, D) Delta_z_ij
    Y_va: torch.Tensor,         # (N_va, K) Delta_y_ij
    bucket_ids_dict: Dict[str, np.ndarray],  # scheme_name -> int array in {0,1,2,3}
    *,
    is_vector_target: bool = False,
    alphas: Sequence[float] = (1e-2, 1e-1, 1.0, 3.0, 1e1, 3e1, 1e2, 3e2, 1e3, 3e3, 1e4),
) -> Dict[str, Any]:
    """Global shared bias-free linear Ridge Probe `Y_hat = X @ W` (zero intercept!).

    Selects `alpha` via 3-fold episode-disjoint inner CV on `X_tr` (no endpoint leaks between inner
    train & val folds), fits ONE global `W` on all `X_tr`, and evaluates per distance bucket Q1-Q4.
    """
    dev = X_tr.device
    D = X_tr.shape[1]
    # Scale features by global RMS (NO mean subtraction -> strictly preserves bias-free odd linearity!)
    x_rms = X_tr.square().mean().sqrt().clamp_min(1e-5)
    Xn_tr = X_tr / x_rms
    Xn_va = X_va / x_rms

    y_rms = Y_tr.square().mean(dim=0, keepdim=True).sqrt().clamp_min(1e-5)
    Yn_tr = Y_tr / y_rms

    # 3-fold episode-disjoint inner CV over alpha
    uniq_eps = np.unique(np.concatenate([ep_i_tr, ep_j_tr]))
    rng = np.random.default_rng(7711)
    perm_eps = rng.permutation(uniq_eps)
    ep_fold = {int(e): i % 3 for i, e in enumerate(perm_eps)}
    fi = np.array([ep_fold[int(e)] for e in ep_i_tr], dtype=np.int64)
    fj = np.array([ep_fold[int(e)] for e in ep_j_tr], dtype=np.int64)

    eye_D = torch.eye(D, device=dev, dtype=torch.float32)
    alpha_errs = {float(a): 0.0 for a in alphas}
    alpha_cnts = {float(a): 0 for a in alphas}

    for f in range(3):
        # Strictly episode-disjoint inner split: train pairs have BOTH endpoints != f, val have BOTH == f
        tr_m = torch.from_numpy((fi != f) & (fj != f)).to(dev)
        va_m = torch.from_numpy((fi == f) & (fj == f)).to(dev)
        if int(tr_m.sum()) < 50 or int(va_m.sum()) < 20:
            continue
        Xt = Xn_tr[tr_m]
        Yt = Yn_tr[tr_m]
        Xv = Xn_tr[va_m]
        Yv = Yn_tr[va_m]
        XtX = Xt.T @ Xt
        XtY = Xt.T @ Yt
        # Eigendecompose XtX once per fold -> exact sweep across all alphas in microseconds!
        evals, evecs = torch.linalg.eigh(XtX)
        evals = evals.clamp_min(0.0)
        UtXtY = evecs.T @ XtY
        XvU = Xv @ evecs
        n_v = int(va_m.sum())
        for a in alphas:
            inv = 1.0 / (evals + float(a))
            pred_v = XvU @ (inv[:, None] * UtXtY)
            alpha_errs[float(a)] += float((pred_v - Yv).square().mean().item()) * n_v
            alpha_cnts[float(a)] += n_v

    best_alpha = float(alphas[len(alphas) // 2])
    best_mse = float("inf")
    for a in alphas:
        if alpha_cnts[float(a)] > 0:
            m = alpha_errs[float(a)] / alpha_cnts[float(a)]
            if m < best_mse:
                best_mse = m
                best_alpha = float(a)

    # Fit ONE global bias-free W on full Probe-Train
    XtX_full = Xn_tr.T @ Xn_tr + best_alpha * eye_D
    XtY_full = Xn_tr.T @ Yn_tr
    W = torch.linalg.solve(XtX_full, XtY_full)  # (D, K)
    pred_va = (Xn_va @ W) * y_rms               # (N_va, K)

    yt_np = Y_va.detach().cpu().numpy()
    yp_np = pred_va.detach().cpu().numpy()

    def _eval_mask(mask: np.ndarray) -> Dict[str, Any]:
        n = int(mask.sum())
        if n < 5:
            return {"n": n, "r2": float("nan"), "mae": float("nan"), "dir_cos": float("nan"), "target_var": float("nan")}
        yt = yt_np[mask]
        yp = yp_np[mask]
        diff = yt - yp
        mae = float(np.mean(np.abs(diff)))
        ss_res = float(np.sum(diff ** 2))
        y_mean = np.mean(yt, axis=0, keepdims=True)
        ss_tot = float(np.sum((yt - y_mean) ** 2))
        t_var = float(ss_tot / (n * yt.shape[1]))
        r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))

        if is_vector_target and yt.shape[1] >= 2:
            tn = np.linalg.norm(yt, axis=-1)
            pn = np.linalg.norm(yp, axis=-1)
            valid_v = (tn > 1e-4) & (pn > 1e-6)
            if valid_v.sum() >= 5:
                cos = float(np.mean((yt[valid_v] * yp[valid_v]).sum(axis=-1) / (tn[valid_v] * pn[valid_v])))
            else:
                cos = float("nan")
        else:
            # Sign / scalar alignment cosine
            tn = np.linalg.norm(yt, axis=-1)
            pn = np.linalg.norm(yp, axis=-1)
            valid_v = (tn > 1e-4) & (pn > 1e-6)
            cos = float(np.mean((yt[valid_v] * yp[valid_v]).sum(axis=-1) / (tn[valid_v] * pn[valid_v]))) if valid_v.sum() >= 5 else float("nan")

        return {
            "n": n,
            "r2": round(r2, 4),
            "mae": round(mae, 4),
            "dir_cos": round(cos, 4) if math.isfinite(cos) else None,
            "target_var": round(t_var, 4),
        }

    res: Dict[str, Any] = {
        "best_alpha": best_alpha,
        "overall": _eval_mask(np.ones(len(yt_np), dtype=bool)),
    }
    for scheme_name, b_ids in bucket_ids_dict.items():
        res[scheme_name] = {f"Q{q+1}": _eval_mask(b_ids == q) for q in range(4)}
    return res


def _quantile_buckets(dists: np.ndarray) -> Tuple[np.ndarray, List[float]]:
    q25, q50, q75 = np.quantile(dists, [0.25, 0.50, 0.75])
    bids = np.zeros(len(dists), dtype=np.int64)
    bids[dists > q25] = 1
    bids[dists > q50] = 2
    bids[dists > q75] = 3
    return bids, [round(float(q25), 4), round(float(q50), 4), round(float(q75), 4)]


# ---------------------------------------------------------------------------
# 3. Part 2 — Quadruple Analogy Relationship Diagnosis (Strictly 4-Ep Disjoint)
# ---------------------------------------------------------------------------

def build_quadruple_families(
    combo: Dict[str, Any],
    chain: Dict[str, Any],
    seed: int = 10303,
    max_quads: int = 2000,
) -> Dict[str, Dict[str, Any]]:
    """Build 4 strictly 4-episode-disjoint physical quadruple families on Val (16f chunk scale)."""
    rng = np.random.default_rng(seed)
    families: Dict[str, Dict[str, Any]] = {}

    # Family 1: Combo Cross-Location Container Transition (Flat -> BiB at exact release m == m_release)
    rel_idx = np.where(combo["ch_rel_offset"] == 0)[0]
    by_loc_bib = collections.defaultdict(list)
    for i in rel_idx.tolist():
        by_loc_bib[(int(combo["gloc_id"][i]), int(combo["is_bib"][i] > 0.5))].append(i)
    shared_locs = sorted(
        loc for loc in range(len(combo["goal_locs"]))
        if len(by_loc_bib[(loc, 0)]) > 0 and len(by_loc_bib[(loc, 1)]) > 0
    )
    # Enumerate or sample strictly 4-disjoint (A=(L1,Flat), B=(L1,BiB), C=(L2,Flat), D=(L2,BiB))
    total_possible_1 = sum(
        len(by_loc_bib[(l1, 0)]) * len(by_loc_bib[(l1, 1)]) * len(by_loc_bib[(l2, 0)]) * len(by_loc_bib[(l2, 1)])
        for l1 in shared_locs for l2 in shared_locs if l1 != l2
    )
    loc_pairs = [(l1, l2) for l1 in shared_locs for l2 in shared_locs if l1 != l2]
    q1_a, q1_b, q1_c, q1_d, q1_l1 = [], [], [], [], []
    per_lp = max(1, (max_quads + len(loc_pairs) - 1) // max(len(loc_pairs), 1))
    for l1, l2 in loc_pairs:
        a_pool = by_loc_bib[(l1, 0)]
        b_pool = by_loc_bib[(l1, 1)]
        c_pool = by_loc_bib[(l2, 0)]
        d_pool = by_loc_bib[(l2, 1)]
        tries = 0
        got = 0
        seen_local = set()
        while got < per_lp and tries < per_lp * 10:
            tries += 1
            a = int(rng.choice(a_pool))
            b = int(rng.choice(b_pool))
            c = int(rng.choice(c_pool))
            d = int(rng.choice(d_pool))
            if (a, b, c, d) in seen_local:
                continue
            eps = {int(combo["ep_gid"][x]) for x in (a, b, c, d)}
            if len(eps) == 4:
                seen_local.add((a, b, c, d))
                q1_a.append(a); q1_b.append(b); q1_c.append(c); q1_d.append(d); q1_l1.append(l1)
                got += 1
    families["combo_xloc_container"] = {
        "dataset": "combination",
        "description": "Cross-Location Flat->BiB Container Transition at Release (10 shared goal_locs)",
        "A": np.array(q1_a[:max_quads], dtype=np.int64),
        "B": np.array(q1_b[:max_quads], dtype=np.int64),
        "C": np.array(q1_c[:max_quads], dtype=np.int64),
        "D": np.array(q1_d[:max_quads], dtype=np.int64),
        "context_id": np.array(q1_l1[:max_quads], dtype=np.int64),
        "gallery_pool": rel_idx,
        "coverage": {
            "n_shared_locs": len(shared_locs),
            "n_loc_pairs": len(loc_pairs),
            "total_possible_quads": int(total_possible_1),
            "evaluated_quads": int(min(len(q1_a), max_quads)),
        },
    }

    # Family 2: Combo Cross-Location Stage Transition (s1 -> s2 across distinct goal locations)
    by_loc_st = collections.defaultdict(list)
    for i in range(combo["N"]):
        by_loc_st[(int(combo["gloc_id"][i]), int(combo["stage_idx"][i]))].append(i)
    st_transitions_co = [(0, 1), (1, 2), (2, 3), (3, 4)]
    q2_a, q2_b, q2_c, q2_d, q2_l1 = [], [], [], [], []
    all_glocs = sorted(set(int(x) for x in combo["gloc_id"]))
    valid_triples_2 = 0
    for s1, s2 in st_transitions_co:
        good_locs = [l for l in all_glocs if len(by_loc_st[(l, s1)]) >= 5 and len(by_loc_st[(l, s2)]) >= 5]
        lps = [(l1, l2) for l1 in good_locs for l2 in good_locs if l1 != l2]
        valid_triples_2 += len(lps)
        per_t = max(1, (max_quads // len(st_transitions_co)) // max(len(lps), 1))
        for l1, l2 in lps:
            got = 0
            for _ in range(per_t * 10):
                if got >= per_t:
                    break
                a = int(rng.choice(by_loc_st[(l1, s1)]))
                b = int(rng.choice(by_loc_st[(l1, s2)]))
                c = int(rng.choice(by_loc_st[(l2, s1)]))
                d = int(rng.choice(by_loc_st[(l2, s2)]))
                if len({int(combo["ep_gid"][x]) for x in (a, b, c, d)}) == 4:
                    q2_a.append(a); q2_b.append(b); q2_c.append(c); q2_d.append(d); q2_l1.append(l1)
                    got += 1
    families["combo_xloc_stage"] = {
        "dataset": "combination",
        "description": "Cross-Location Stage Transition (App->Grp, Grp->Car, Car->Rel, Rel->Ret)",
        "A": np.array(q2_a[:max_quads], dtype=np.int64),
        "B": np.array(q2_b[:max_quads], dtype=np.int64),
        "C": np.array(q2_c[:max_quads], dtype=np.int64),
        "D": np.array(q2_d[:max_quads], dtype=np.int64),
        "context_id": np.array(q2_l1[:max_quads], dtype=np.int64),
        "gallery_pool": np.arange(combo["N"], dtype=np.int64),
        "coverage": {
            "n_locs": len(all_glocs),
            "n_stage_loc_pairs": int(valid_triples_2),
            "evaluated_quads": int(min(len(q2_a), max_quads)),
        },
    }

    # Family 3: Goal Chain Cross-Scene (same object category, different layouts, same kin_stage transition)
    by_lay_obj_st = collections.defaultdict(list)
    for i in range(chain["N"]):
        by_lay_obj_st[(int(chain["layout_id"][i]), int(chain["obj_cat_id"][i]), int(chain["stage_idx"][i]))].append(i)
    st_transitions_ch = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
    q3_a, q3_b, q3_c, q3_d, q3_ctx = [], [], [], [], []
    n_objs = len(chain["obj_cats"])
    all_lays = sorted(set(int(x) for x in chain["layout_id"]))
    covered_objs_3, covered_lays_3 = set(), set()
    # Sample balanced across transitions & objects
    target_per_tr = max_quads // len(st_transitions_ch)
    for s1, s2 in st_transitions_ch:
        cands = []
        for obj in range(n_objs):
            good_lays = [l for l in all_lays if len(by_lay_obj_st[(l, obj, s1)]) >= 2 and len(by_lay_obj_st[(l, obj, s2)]) >= 2]
            if len(good_lays) >= 2:
                covered_objs_3.add(obj)
                covered_lays_3.update(good_lays)
                for l1 in good_lays:
                    for l2 in good_lays:
                        if l1 != l2:
                            cands.append((obj, l1, l2))
        if not cands:
            continue
        rng.shuffle(cands)
        got = 0
        idx_c = 0
        while got < target_per_tr and idx_c < len(cands) * 4:
            obj, l1, l2 = cands[idx_c % len(cands)]
            idx_c += 1
            a = int(rng.choice(by_lay_obj_st[(l1, obj, s1)]))
            b = int(rng.choice(by_lay_obj_st[(l1, obj, s2)]))
            c = int(rng.choice(by_lay_obj_st[(l2, obj, s1)]))
            d = int(rng.choice(by_lay_obj_st[(l2, obj, s2)]))
            if len({int(chain["ep_gid"][x]) for x in (a, b, c, d)}) == 4:
                q3_a.append(a); q3_b.append(b); q3_c.append(c); q3_d.append(d); q3_ctx.append(l1)
                got += 1
    families["chain_xscene_stage"] = {
        "dataset": "chain",
        "description": "Goal Chain Cross-Scene (same object, diff layout, 5 kin_stage transitions)",
        "A": np.array(q3_a[:max_quads], dtype=np.int64),
        "B": np.array(q3_b[:max_quads], dtype=np.int64),
        "C": np.array(q3_c[:max_quads], dtype=np.int64),
        "D": np.array(q3_d[:max_quads], dtype=np.int64),
        "context_id": np.array(q3_ctx[:max_quads], dtype=np.int64),
        "gallery_pool": np.arange(chain["N"], dtype=np.int64),
        "coverage": {
            "n_objects_covered": len(covered_objs_3),
            "n_layouts_covered": len(covered_lays_3),
            "evaluated_quads": int(min(len(q3_a), max_quads)),
        },
    }

    # Family 4: Goal Chain Cross-Object & Cross-Scene (diff object AND diff layout, same kin_stage transition)
    q4_a, q4_b, q4_c, q4_d, q4_ctx = [], [], [], [], []
    covered_obj_pairs_4 = set()
    for s1, s2 in st_transitions_ch:
        valid_lo = [
            (l, obj) for l in all_lays for obj in range(n_objs)
            if len(by_lay_obj_st[(l, obj, s1)]) >= 2 and len(by_lay_obj_st[(l, obj, s2)]) >= 2
        ]
        if len(valid_lo) < 2:
            continue
        got = 0
        tries = 0
        while got < target_per_tr and tries < target_per_tr * 20:
            tries += 1
            i1, i2 = rng.integers(0, len(valid_lo), size=2)
            l1, o1 = valid_lo[int(i1)]
            l2, o2 = valid_lo[int(i2)]
            if o1 == o2 or l1 == l2:
                continue
            a = int(rng.choice(by_lay_obj_st[(l1, o1, s1)]))
            b = int(rng.choice(by_lay_obj_st[(l1, o1, s2)]))
            c = int(rng.choice(by_lay_obj_st[(l2, o2, s1)]))
            d = int(rng.choice(by_lay_obj_st[(l2, o2, s2)]))
            if len({int(chain["ep_gid"][x]) for x in (a, b, c, d)}) == 4:
                q4_a.append(a); q4_b.append(b); q4_c.append(c); q4_d.append(d); q4_ctx.append(l1)
                covered_obj_pairs_4.add((o1, o2))
                got += 1
    families["chain_xobj_xscene_stage"] = {
        "dataset": "chain",
        "description": "Goal Chain Cross-Object + Cross-Scene (diff object & diff layout, 5 kin_stage transitions)",
        "A": np.array(q4_a[:max_quads], dtype=np.int64),
        "B": np.array(q4_b[:max_quads], dtype=np.int64),
        "C": np.array(q4_c[:max_quads], dtype=np.int64),
        "D": np.array(q4_d[:max_quads], dtype=np.int64),
        "context_id": np.array(q4_ctx[:max_quads], dtype=np.int64),
        "gallery_pool": np.arange(chain["N"], dtype=np.int64),
        "coverage": {
            "n_ordered_obj_pairs": len(covered_obj_pairs_4),
            "evaluated_quads": int(min(len(q4_a), max_quads)),
        },
    }

    # Verify strict 4-trajectory disjointness across EVERY quadruple in EVERY family
    for fname, fam in families.items():
        ds = combo if fam["dataset"] == "combination" else chain
        ep = ds["ep_gid"]
        ea, eb, ec, ed = ep[fam["A"]], ep[fam["B"]], ep[fam["C"]], ep[fam["D"]]
        assert np.all((ea != eb) & (ea != ec) & (ea != ed) & (eb != ec) & (eb != ed) & (ec != ed)), (
            f"Episode overlap found in quadruple family {fname}!"
        )
        print(f"[Phase0 Quadruples] {fname}: N={len(fam['A'])}, coverage={fam['coverage']}", flush=True)
    return families


@torch.inference_mode()
def evaluate_quadruple_family(
    Z_np: np.ndarray,           # (N, 384)
    ep_gid: np.ndarray,         # (N,)
    fam: Dict[str, Any],
    device: torch.device,
    *,
    gallery_size: int = 256,
    seed: int = 10404,
) -> Dict[str, Any]:
    """Evaluate parallelogram geometry and analogy retrieval vs 5 controls on GPU."""
    Z = torch.from_numpy(Z_np).to(device=device, dtype=torch.float32)
    A = torch.from_numpy(fam["A"]).to(device)
    B = torch.from_numpy(fam["B"]).to(device)
    C = torch.from_numpy(fam["C"]).to(device)
    D = torch.from_numpy(fam["D"]).to(device)
    Q = len(A)
    if Q == 0:
        return {"n": 0}

    zA, zB, zC, zD = Z[A], Z[B], Z[C], Z[D]
    d_AB = zB - zA
    d_CD = zD - zC
    n_AB = d_AB.norm(dim=-1).clamp_min(1e-6)
    n_CD = d_CD.norm(dim=-1).clamp_min(1e-6)

    rel_cos = F.cosine_similarity(d_AB, d_CD, dim=-1, eps=1e-6)
    para_res = (d_AB - d_CD).norm(dim=-1) / (n_AB + n_CD)
    rel_err = (zA + d_CD - zB).norm(dim=-1) / n_AB

    # Build random disjoint relation (k, l) and equal-norm isotropic random vector
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    pool = torch.from_numpy(fam["gallery_pool"]).to(device)
    ep_t = torch.from_numpy(ep_gid).to(device)
    rk_idx = pool[torch.randint(0, len(pool), (Q,), generator=gen, device=device)]
    rl_idx = pool[torch.randint(0, len(pool), (Q,), generator=gen, device=device)]
    bad_r = (ep_t[rk_idx] == ep_t[rl_idx]) | (ep_t[rk_idx] == ep_t[A]) | (ep_t[rl_idx] == ep_t[B])
    if bad_r.any():
        rl_idx[bad_r] = pool[(torch.randint(0, len(pool), (int(bad_r.sum()),), generator=gen, device=device))]
    d_rand_rel = Z[rl_idx] - Z[rk_idx]

    u_iso = torch.randn((Q, Z.shape[1]), generator=gen, device=device)
    u_iso = F.normalize(u_iso, dim=-1, eps=1e-6)
    d_rand_eq = u_iso * n_CD.unsqueeze(-1)

    queries = {
        "analogy": zA + d_CD,
        "donor_A": zA,
        "donor_D": zD,
        "rand_rel": zA + d_rand_rel,
        "rev_rel": zA - d_CD,
        "rand_eqnorm": zA + d_rand_eq,
    }

    # Candidate gallery: either full pool (for release-only ~670) or deterministic 256-candidate gallery
    # Strictly masks out ep(A), ep(C), ep(D) (keeping true B as index 0 or valid target!)
    use_full_pool = len(pool) <= 800
    if use_full_pool:
        Z_gal = Z[pool]                    # (G, 384)
        ep_gal = ep_t[pool]                # (G,)
        # Mask out ep(A), ep(C), ep(D) AND non-B chunks of ep(B) so true B is unique
        invalid = (
            (ep_gal[None, :] == ep_t[A][:, None])
            | (ep_gal[None, :] == ep_t[C][:, None])
            | (ep_gal[None, :] == ep_t[D][:, None])
            | ((ep_gal[None, :] == ep_t[B][:, None]) & (pool[None, :] != B[:, None]))
        )
        # Find exact column index of true B in pool
        true_col = (pool[None, :] == B[:, None]).float().argmax(dim=-1)  # (Q,)
    else:
        # Fixed gallery per query: [true B, (G-1) random distractors from pool with ep not in {A,B,C,D}]
        G = gallery_size
        rng_np = np.random.default_rng(seed + 17)
        pool_np = fam["gallery_pool"]
        gal_idx = np.empty((Q, G), dtype=np.int64)
        gal_idx[:, 0] = fam["B"]
        ep_a_np, ep_b_np, ep_c_np, ep_d_np = ep_gid[fam["A"]], ep_gid[fam["B"]], ep_gid[fam["C"]], ep_gid[fam["D"]]
        # Oversample distractors vectorially
        raw_d = pool_np[rng_np.integers(0, len(pool_np), size=(Q, G + 16))]
        ep_raw = ep_gid[raw_d]
        bad = (
            (ep_raw == ep_a_np[:, None])
            | (ep_raw == ep_b_np[:, None])
            | (ep_raw == ep_c_np[:, None])
            | (ep_raw == ep_d_np[:, None])
        )
        for qi in range(Q):
            good = raw_d[qi][~bad[qi]]
            gal_idx[qi, 1:] = good[: G - 1]
        gal_t = torch.from_numpy(gal_idx).to(device)  # (Q, G)
        Z_gal_per_q = Z[gal_t]                        # (Q, G, 384)
        true_col = torch.zeros(Q, dtype=torch.long, device=device)

    retrieval: Dict[str, Any] = {}
    for mname, qvec in queries.items():
        if use_full_pool:
            # L2 distance (primary for vector addition z_A + (z_D - z_C)!) & Cosine similarity
            d_l2 = torch.cdist(qvec, Z_gal)  # (Q, G)
            d_l2 = d_l2.masked_fill(invalid, 1e9)
            cos_m = F.normalize(qvec, dim=-1) @ F.normalize(Z_gal, dim=-1).T
            cos_m = cos_m.masked_fill(invalid, -1e9)
        else:
            d_l2 = (Z_gal_per_q - qvec.unsqueeze(1)).norm(dim=-1)  # (Q, G)
            cos_m = F.cosine_similarity(Z_gal_per_q, qvec.unsqueeze(1), dim=-1, eps=1e-6)

        # L2 ranks (smaller is better)
        true_d = d_l2.gather(1, true_col[:, None])
        rank_l2 = (d_l2 < true_d).sum(dim=-1) + 1  # 1-indexed
        # Cosine ranks (larger is better)
        true_c = cos_m.gather(1, true_col[:, None])
        rank_cos = (cos_m > true_c).sum(dim=-1) + 1

        retrieval[mname] = {
            "l2_R1": round(float((rank_l2 <= 1).float().mean().item() * 100.0), 2),
            "l2_R5": round(float((rank_l2 <= 5).float().mean().item() * 100.0), 2),
            "l2_MRR": round(float((1.0 / rank_l2.float()).mean().item()), 4),
            "cos_R1": round(float((rank_cos <= 1).float().mean().item() * 100.0), 2),
            "cos_R5": round(float((rank_cos <= 5).float().mean().item() * 100.0), 2),
            "cos_MRR": round(float((1.0 / rank_cos.float()).mean().item()), 4),
            "mean_cos_to_B": round(float(F.cosine_similarity(qvec, zB, dim=-1, eps=1e-6).mean().item()), 4),
            "mean_l2_to_B": round(float((qvec - zB).norm(dim=-1).mean().item()), 4),
        }

    return {
        "n": int(Q),
        "gallery_size": int(len(pool) if use_full_pool else gallery_size),
        "norm_AB": round(float(n_AB.mean().item()), 4),
        "norm_CD": round(float(n_CD.mean().item()), 4),
        "norm_ratio": round(float((n_CD / n_AB).median().item()), 4),
        "rel_cos_mean": round(float(rel_cos.mean().item()), 4),
        "rel_cos_pos_frac": round(float((rel_cos > 0.0).float().mean().item()), 4),
        "para_resid_mean": round(float(para_res.mean().item()), 4),
        "rel_err_mean": round(float(rel_err.mean().item()), 4),
        "retrieval": retrieval,
    }


# ---------------------------------------------------------------------------
# 4. Part 3B — Unlabeled Relation Pool Audit & Transport Prediction Gain
# ---------------------------------------------------------------------------

def _load_d3_full_ema(device: torch.device) -> D3BehaviorModel:
    pl = torch.load(D3_CELL_REUSE_FULL_CKPT, map_location="cpu", weights_only=False)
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
    trainable = [p for p in m.parameters() if p.requires_grad]
    for p, sh in zip(trainable, pl["ema"]["shadow_params"]):
        p.data.copy_(sh.to(device=device, dtype=p.dtype))
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@torch.inference_mode()
def audit_unlabeled_relation_pool(
    d3_model: D3BehaviorModel,
    combo: Dict[str, Any],
    chain: Dict[str, Any],
    device: torch.device,
    *,
    n_batches: int = 16,
    batch_size: int = 256,
    n_rel_neighbors: int = 3,
    seed: int = 10505,
) -> Dict[str, Any]:
    """Simulate B=256 pretrain-like Val batches (176 Chain + 80 Combo) and audit unlabeled relation pool.

    Strictly uses ONLY current-block visible info (`clip_curr`, `z_op(clip_curr)`, frame-0 context)
    to construct the candidate relation pool (512-1024 relations) and select the Top-1 relation!
    Evaluates:
      1. Coverage & zero-relation rate (before and after `d(i, l) >= d(i, j)`).
      2. Physical difference consistency (`cos(Delta_y_ij, Delta_y_kl)` vs random).
      3. Endpoint cancellation shortcut rates (`k ≈ j`, `l ≈ i`, `d(i,l) < d(i,j)`).
      4. First-order relation transport prediction gain via frozen D3 `forward_pred`:
         `F(c_i, z_j + (z_l - z_k)) -> Y_i` vs single donor `j`, single donor `l`,
         random relation, reversed relation, and Null!
    """
    rng = np.random.default_rng(seed)
    results_by_mode: Dict[str, Any] = {}

    for mode in ("mixed_176ch_80co", "combo_only", "chain_only"):
        stats_acc = collections.defaultdict(list)
        # Also compare BEFORE vs AFTER enforcing d(i,l) >= d(i,j)
        cancel_before = collections.defaultdict(list)

        for bi in range(n_batches):
            if mode == "mixed_176ch_80co":
                n_ch, n_co = 176, 80
            elif mode == "combo_only":
                n_ch, n_co = 0, batch_size
            else:
                n_ch, n_co = batch_size, 0

            cc_list, cf_list, ep_list, disp_list, vel_list, st_list = [], [], [], [], [], []
            if n_ch > 0:
                idx_ch = rng.choice(chain["N"], size=n_ch, replace=False)
                cc_list.append(chain["clip_curr"][idx_ch])
                cf_list.append(chain["clip_fut"][idx_ch])
                ep_list.append(chain["ep_gid"][idx_ch])
                disp_list.append(chain["phys"]["mid_ee_disp_3d"][idx_ch])
                vel_list.append(chain["phys"]["mid_ee_vel_3d"][idx_ch])
                st_list.append(chain["stage_idx"][idx_ch])
            if n_co > 0:
                idx_co = rng.choice(combo["N"], size=n_co, replace=False)
                cc_list.append(combo["clip_curr"][idx_co])
                cf_list.append(combo["clip_fut"][idx_co])
                ep_list.append(combo["ep_gid"][idx_co] + 10_000_000)  # ensure disjoint IDs across bms
                disp_list.append(combo["phys"]["mid_ee_disp_3d"][idx_co])
                vel_list.append(combo["phys"]["mid_ee_vel_3d"][idx_co])
                st_list.append(combo["stage_idx"][idx_co] + 100)

            cc = torch.cat(cc_list, dim=0).to(device=device, dtype=torch.float32)
            cf = torch.cat(cf_list, dim=0).to(device=device, dtype=torch.float32)
            ep = torch.from_numpy(np.concatenate(ep_list)).to(device)
            disp_gt = torch.from_numpy(np.concatenate(disp_list)).to(device=device, dtype=torch.float32)
            vel_gt = torch.from_numpy(np.concatenate(vel_list)).to(device=device, dtype=torch.float32)
            st_gt = torch.from_numpy(np.concatenate(st_list)).to(device)
            B = cc.shape[0]

            # Encode strictly current block -> z_op_raw (B, 32, 384)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                b_raw = d3_model.encode_local_behavior(cc, None)
            z_op_raw = b_raw[:, :, CTX_DIM:].float()  # (B, 32, 384)

            # Strictly current-block foreground pooling & view-aligned carriers (ZERO clip_fut!)
            views = pool_zop_views(z_op_raw, cc)
            z_fg = views["fg_pool"]       # (B, 384)
            z_c0 = views["cam0"]          # (B, 384)
            z_c1 = views["cam1"]          # (B, 384)
            ctx_f0 = extract_curr_context_descriptor(cc)  # (B, 2304), strictly frame 0!

            # Pairwise latent distances & cross-episode mask (strictly current-block!)
            dist_z = torch.cdist(z_fg, z_fg)              # (B, B)
            diff_ep = ep[:, None] != ep[None, :]          # (B, B)

            # Base zero-order donor j for each query i: nearest cross-episode neighbor in z_fg
            # (strictly current-block visible!)
            dist_for_j = dist_z.masked_fill(~diff_ep, 1e9)
            j_idx = dist_for_j.argmin(dim=-1)             # (B,)
            d_ij = dist_z[torch.arange(B, device=device), j_idx]  # (B,)

            # Build unlabeled candidate relation pool: each sample k picks 4 cross-ep neighbors l
            # (2 context-matched + 2 behavior-matched -> 1024 candidate relations per B=256 batch!)
            sim_ctx = ctx_f0 @ ctx_f0.T                   # (B, B)
            sim_beh = F.normalize(z_fg, dim=-1) @ F.normalize(z_fg, dim=-1).T
            med_d = dist_z[diff_ep].median().clamp_min(1e-4)
            non_trivial = (dist_z > 0.15 * med_d) & diff_ep
            _, nbr_ctx = torch.topk((sim_ctx + 0.25 * sim_beh).masked_fill(~non_trivial, -1e9), k=2, dim=-1)
            _, nbr_beh = torch.topk((sim_beh + 0.25 * sim_ctx).masked_fill(~non_trivial, -1e9), k=2, dim=-1)
            nbr_l = torch.cat([nbr_ctx, nbr_beh], dim=-1)  # (B, 4)
            k_pool = torch.arange(B, device=device)[:, None].expand(B, 4).reshape(-1)  # (1024,)
            l_pool = nbr_l.reshape(-1)                                                 # (1024,)
            R = len(k_pool)

            # Candidate relation vectors (in fg_pool AND view-aligned cam0/cam1!)
            rel_fg = z_fg[l_pool] - z_fg[k_pool]          # (R, 384)
            rel_c0 = z_c0[l_pool] - z_c0[k_pool]          # (R, 384)
            rel_c1 = z_c1[l_pool] - z_c1[k_pool]          # (R, 384)

            # --- Frozen D3 Router & forward_pred on E0(V_{t+16}) ---
            anc = d3_model.encode_e38b_anchor_signals(cc, None, cf, None)
            ctx_e0 = anc["ctx_reuse"]                     # (B, 32, 384)
            tgt_e0 = anc["tgt_reuse"]                     # (B, 32, 384)
            gate_e0, top_idx, _, _ = compute_self_supervised_saliency(
                tgt_e0, top_k=TOP_K_ACTIVE_CELLS, bg_floor=BG_SALIENCY_FLOOR
            )
            K_act = top_idx.shape[1]
            z_op_g = z_op_raw * gate_e0.unsqueeze(-1)
            z_cells = z_op_g.gather(1, top_idx[..., None].expand(B, K_act, OP_DIM)).reshape(B * K_act, OP_DIM)
            ctx_c = ctx_e0.gather(1, top_idx[..., None].expand(B, K_act, OP_DIM)).reshape(B * K_act, OP_DIM)
            tgt_c = tgt_e0.gather(1, top_idx[..., None].expand(B, K_act, OP_DIM)).reshape(B * K_act, OP_DIM)
            cell_id = top_idx.reshape(B * K_act)
            cam_c = cell_id // NUM_PATCHES_4X4
            ep_cells = ep[:, None].expand(B, K_act).reshape(-1)
            _, _, _, _, top1_cell_idx = d3_model.reuse_module.compute_relation_weights(
                z_cells, z_cells, cell_id, cell_id, ep_cells, ep_cells
            )

            # Query & D3-Router top-1 donor clip indices (strictly current-block z_fg for relation matching!)
            q_idx_c = torch.arange(B, device=device)[:, None].expand(B, K_act).reshape(-1)
            j_clip_d3 = top1_cell_idx // K_act
            r_ij = z_fg[q_idx_c] - z_fg[j_clip_d3]        # (B*8, 384)
            d_ij = dist_z[q_idx_c, j_clip_d3]             # (B*8,)
            r_norm_sq = r_ij.square().sum(dim=-1).clamp_min(1e-6)

            # Matching score: negative residual error after adding relation (direction + magnitude!)
            err_sq = torch.cdist(r_ij, rel_fg).square()   # (B*8, R)
            rel_gain_lat = 1.0 - err_sq / r_norm_sq[:, None]

            # 4-trajectory disjointness mask: ep(i), ep(j), ep(k), ep(l) ALL distinct!
            ep_i = ep[q_idx_c][:, None]
            ep_j = ep[j_clip_d3][:, None]
            ep_k = ep[k_pool][None, :]
            ep_l = ep[l_pool][None, :]
            disjoint4 = (ep_k != ep_i) & (ep_k != ep_j) & (ep_l != ep_i) & (ep_l != ep_j) & (ep_k != ep_l)

            # Anti-cancellation constraint: d(i, l) >= d(i, j)
            d_il = dist_z[q_idx_c][:, l_pool]             # (B*8, R)
            anti_cancel = d_il >= d_ij[:, None]

            # --- Audit BEFORE anti-cancellation (only 4-ep disjoint) ---
            score_unconst = rel_gain_lat.masked_fill(~disjoint4, -1e9)
            best_g_u, best_r_u = score_unconst.max(dim=-1)
            use_u = best_g_u > 0.0
            if use_u.any():
                ku = k_pool[best_r_u[use_u]]
                lu = l_pool[best_r_u[use_u]]
                iu = q_idx_c[use_u]
                ju = j_clip_d3[use_u]
                cancel_before["frac_l_closer_than_j"].append(float((dist_z[iu, lu] < dist_z[iu, ju]).float().mean().item()))
                cancel_before["frac_k_approx_j"].append(float((dist_z[ju, ku] < 0.35 * dist_z[iu, ju]).float().mean().item()))
                cancel_before["frac_l_approx_i"].append(float((dist_z[iu, lu] < 0.35 * dist_z[iu, ju]).float().mean().item()))

            # --- Audit AFTER anti-cancellation: disjoint4 & d(i, l) >= d(i, j) ---
            valid_r = disjoint4 & anti_cancel
            score_c = rel_gain_lat.masked_fill(~valid_r, -1e9)
            best_g, best_r = score_c.max(dim=-1)
            has_valid = valid_r.any(dim=-1)
            use_rel = has_valid & (best_g > 0.0)          # zero-relation fallback when best_g <= 0!

            k_sel = k_pool[best_r]
            l_sel = l_pool[best_r]
            stats_acc["pool_size"].append(float(R))
            stats_acc["has_valid_4disjoint_rate"].append(float(has_valid.float().mean().item()))
            stats_acc["eff_1st_order_rate"].append(float(use_rel.float().mean().item()))
            stats_acc["zero_rel_rate"].append(float((~use_rel).float().mean().item()))

            if use_rel.any():
                ia = q_idx_c[use_rel]
                ja = j_clip_d3[use_rel]
                ka = k_sel[use_rel]
                la = l_sel[use_rel]
                stats_acc["after_l_closer_than_j"].append(float((dist_z[ia, la] < dist_z[ia, ja]).float().mean().item()))
                stats_acc["after_k_approx_j"].append(float((dist_z[ja, ka] < 0.35 * dist_z[ia, ja]).float().mean().item()))
                stats_acc["after_l_approx_i"].append(float((dist_z[ia, la] < 0.35 * dist_z[ia, ja]).float().mean().item()))
                stats_acc["cos_zk_zj"].append(float(F.cosine_similarity(z_fg[ka], z_fg[ja], dim=-1).mean().item()))
                stats_acc["cos_zl_zi"].append(float(F.cosine_similarity(z_fg[la], z_fg[ia], dim=-1).mean().item()))
                stats_acc["lat_rel_cos"].append(float(F.cosine_similarity(r_ij[use_rel], rel_fg[best_r[use_rel]], dim=-1).mean().item()))
                stats_acc["lat_err_reduction"].append(float(best_g[use_rel].mean().item()))

                # Physical consistency on active 1st-order queries (EE 3D disp & vel diff cosine)
                d_disp_ij = disp_gt[ia] - disp_gt[ja]
                d_disp_kl = disp_gt[la] - disp_gt[ka]
                d_vel_ij = vel_gt[ia] - vel_gt[ja]
                d_vel_kl = vel_gt[la] - vel_gt[ka]
                rand_r = torch.randint(0, R, (len(ia),), device=device)
                d_disp_rand = disp_gt[l_pool[rand_r]] - disp_gt[k_pool[rand_r]]

                m_d = (d_disp_ij.norm(dim=-1) > 1.0) & (d_disp_kl.norm(dim=-1) > 1.0)
                if m_d.sum() >= 5:
                    stats_acc["phys_disp_cos"].append(float(F.cosine_similarity(d_disp_ij[m_d], d_disp_kl[m_d], dim=-1).mean().item()))
                    stats_acc["phys_disp_cos_rand"].append(float(F.cosine_similarity(d_disp_ij[m_d], d_disp_rand[m_d], dim=-1).mean().item()))
                m_v = (d_vel_ij.norm(dim=-1) > 1.0) & (d_vel_kl.norm(dim=-1) > 1.0)
                if m_v.sum() >= 5:
                    stats_acc["phys_vel_cos"].append(float(F.cosine_similarity(d_vel_ij[m_v], d_vel_kl[m_v], dim=-1).mean().item()))

            # --- Relation Transport Prediction Gain via FROZEN D3 forward_pred on D3 active-cell donor ---
            g_c = gate_e0.gather(1, top_idx).reshape(B * K_act, 1)
            use_c = use_rel.float().unsqueeze(-1)

            def _view_vec(idx_v: torch.Tensor) -> torch.Tensor:
                return torch.where((cam_c == 0).unsqueeze(-1), z_c0[idx_v], z_c1[idx_v]) * g_c

            z_j_d3 = z_cells[top1_cell_idx]
            zl_v = _view_vec(l_sel)
            zk_v = _view_vec(k_sel)
            d_rel_v = (zl_v - zk_v) * use_c

            rand_r_c = torch.randint(0, R, (B * K_act,), device=device)
            d_rand_v = (_view_vec(l_pool[rand_r_c]) - _view_vec(k_pool[rand_r_c])) * use_c

            fp = d3_model.reuse_module.forward_pred
            p_rel = fp(ctx_c, z_j_d3 + d_rel_v, cell_id, None)
            p_j = fp(ctx_c, z_j_d3, cell_id, None)
            p_l = fp(ctx_c, zl_v, cell_id, None)
            p_rand = fp(ctx_c, z_j_d3 + d_rand_v, cell_id, None)
            p_rev = fp(ctx_c, z_j_d3 - d_rel_v, cell_id, None)
            p_null = fp(ctx_c, torch.zeros_like(z_j_d3), cell_id, None)

            m_act = use_rel
            loss_fn = d3_model.reuse_module.per_cell_pred_loss
            var_t = (tgt_c - tgt_c.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)

            for tag, pred_t in (
                ("rel", p_rel), ("donor_j", p_j), ("donor_l", p_l),
                ("rand_rel", p_rand), ("rev_rel", p_rev), ("null", p_null),
            ):
                l_all = loss_fn(pred_t, tgt_c)
                stats_acc[f"loss_{tag}_all"].append(float(l_all.mean().item()))
                stats_acc[f"r2_{tag}_all"].append(float((1.0 - (pred_t - tgt_c).square().mean() / var_t).item()))
                if m_act.any():
                    stats_acc[f"loss_{tag}_active"].append(float(l_all[m_act].mean().item()))
                    var_a = (tgt_c[m_act] - tgt_c[m_act].mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
                    stats_acc[f"r2_{tag}_active"].append(float((1.0 - (pred_t[m_act] - tgt_c[m_act]).square().mean() / var_a).item()))

        summary = {k: round(float(np.mean(v)), 5) for k, v in stats_acc.items() if len(v) > 0}
        summary["before_anti_cancel"] = {k: round(float(np.mean(v)), 5) for k, v in cancel_before.items() if len(v) > 0}
        summary["gain_rel_over_j_all"] = round(summary.get("loss_donor_j_all", 0.0) - summary.get("loss_rel_all", 0.0), 5)
        summary["gain_rel_over_j_active"] = round(summary.get("loss_donor_j_active", 0.0) - summary.get("loss_rel_active", 0.0), 5)
        summary["gain_rel_over_l_active"] = round(summary.get("loss_donor_l_active", 0.0) - summary.get("loss_rel_active", 0.0), 5)
        summary["gain_rel_over_rand_active"] = round(summary.get("loss_rand_rel_active", 0.0) - summary.get("loss_rel_active", 0.0), 5)
        summary["gain_rel_over_rev_active"] = round(summary.get("loss_rev_rel_active", 0.0) - summary.get("loss_rel_active", 0.0), 5)
        results_by_mode[mode] = summary

    return results_by_mode


# ---------------------------------------------------------------------------
# 5. Main Phase 0 Runner (also reusable in Phase 3 for D10 Arm A & Arm B!)
# ---------------------------------------------------------------------------

def run_phase0(
    model_specs: Dict[str, Dict[str, Any]],
    out_json: Path,
    device: torch.device,
    *,
    run_part3: bool = True,
    max_chain_eps: int = 600,
) -> Dict[str, Any]:
    t_all = time.monotonic()
    seed_everything(DEFAULT_SEED)

    # 1. Load strictly Val-only datasets
    combo = load_combo_val_dataset()
    chain = load_chain_val_dataset(max_eps=max_chain_eps)

    # Precompute current-block foreground weights once (identical across all models!)
    def _precompute_weights_and_phi(ds: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, np.ndarray]]:
        N = ds["N"]
        w_all = torch.empty((N, 32), dtype=torch.float32)
        w_c0 = torch.empty((N, 16), dtype=torch.float32)
        w_c1 = torch.empty((N, 16), dtype=torch.float32)
        phi = {
            "coarse": np.empty((N, COARSE_DIM), dtype=np.float32),
            "mid": np.empty((N, MID_DIM), dtype=np.float32),
            "fine": np.empty((N, FINE_DIM), dtype=np.float32),
            "fine_strict_curr": np.empty((N, FINE_DIM), dtype=np.float32),
        }
        for s in range(0, N, 256):
            e = min(s + 256, N)
            cc = ds["clip_curr"][s:e].to(device=device, dtype=torch.float32)
            cf = ds["clip_fut"][s:e].to(device=device, dtype=torch.float32)
            res = extract_multiscale_visual_targets(cc, cf)
            res_sc = extract_multiscale_visual_targets(cc, None)
            w_all[s:e] = res["w_all"].cpu()
            w_c0[s:e] = res["w_cam0"].cpu()
            w_c1[s:e] = res["w_cam1"].cpu()
            phi["coarse"][s:e] = res["coarse"].cpu().numpy()
            phi["mid"][s:e] = res["mid"].cpu().numpy()
            phi["fine"][s:e] = res["fine"].cpu().numpy()
            phi["fine_strict_curr"][s:e] = res_sc["fine"].cpu().numpy()
        return w_all, w_c0, w_c1, phi

    print("[Phase0] Precomputing strictly current-block saliency weights & multi-scale DINO phi...", flush=True)
    co_wa, co_w0, co_w1, co_phi = _precompute_weights_and_phi(combo)
    ch_wa, ch_w0, ch_w1, ch_phi = _precompute_weights_and_phi(chain)

    # 2. Build strict episode-disjoint splits & FIXED unified pair sets (identical across ALL models!)
    co_tr_m, co_va_m = make_episode_disjoint_split(combo["ep_gid"], strat_key=combo["task_id"], train_frac=0.60, seed=10101)
    ch_tr_m, ch_va_m = make_episode_disjoint_split(chain["ep_gid"], strat_key=chain["layout_id"], train_frac=0.60, seed=10102)

    # Pair Set A: Combo All (Macro + Mid)
    co_tr_i, co_tr_j, _ = sample_stratified_cross_ep_pairs(
        np.where(co_tr_m)[0], combo["ep_gid"], combo["dino_desc"], n_pairs=24000, seed=10201
    )
    co_va_i, co_va_j, co_va_dd = sample_stratified_cross_ep_pairs(
        np.where(co_va_m)[0], combo["ep_gid"], combo["dino_desc"], n_pairs=16000, seed=10202
    )
    co_dino_bids, co_dino_q = _quantile_buckets(co_va_dd)

    # Pair Set B: Combo Release-Window (Micro: m in [m_rel-1, m_rel], enriched with same-goal-loc pairs!)
    rel_w = (combo["ch_rel_offset"] >= -1) & (combo["ch_rel_offset"] <= 0)
    co_mic_tr_i, co_mic_tr_j, _ = sample_stratified_cross_ep_pairs(
        np.where(co_tr_m & rel_w)[0], combo["ep_gid"], combo["dino_desc"],
        n_pairs=16000, seed=10203, enrich_same_group=combo["gloc_id"], same_group_frac=0.35,
    )
    co_mic_va_i, co_mic_va_j, co_mic_va_dd = sample_stratified_cross_ep_pairs(
        np.where(co_va_m & rel_w)[0], combo["ep_gid"], combo["dino_desc"],
        n_pairs=12000, seed=10204, enrich_same_group=combo["gloc_id"], same_group_frac=0.35,
    )
    co_mic_dino_bids, co_mic_dino_q = _quantile_buckets(co_mic_va_dd)

    # Also evaluate exact-release Same-Goal-Location BiB-vs-Flat subset mask inside Micro Val pairs!
    same_gloc_mic = combo["gloc_id"][co_mic_va_i] == combo["gloc_id"][co_mic_va_j]

    # Pair Set C: Chain All (Macro + Mid)
    ch_tr_i, ch_tr_j, _ = sample_stratified_cross_ep_pairs(
        np.where(ch_tr_m)[0], chain["ep_gid"], chain["dino_desc"], n_pairs=24000, seed=10205
    )
    ch_va_i, ch_va_j, ch_va_dd = sample_stratified_cross_ep_pairs(
        np.where(ch_va_m)[0], chain["ep_gid"], chain["dino_desc"], n_pairs=16000, seed=10206
    )
    ch_dino_bids, ch_dino_q = _quantile_buckets(ch_va_dd)

    print(
        f"[Phase0 Pairs] ComboAll(tr={len(co_tr_i)}, va={len(co_va_i)}, dinoQ={co_dino_q}) | "
        f"ComboMicro(tr={len(co_mic_tr_i)}, va={len(co_mic_va_i)}, sameGLoc={int(same_gloc_mic.sum())}) | "
        f"ChainAll(tr={len(ch_tr_i)}, va={len(ch_va_i)})",
        flush=True,
    )

    # 3. Build fixed 4-disjoint quadruple families (identical across ALL models!)
    quad_families = build_quadruple_families(combo, chain, seed=10303, max_quads=2000)

    # Target definitions for Part 1
    MACRO_MID_SPECS = [
        ("macro_stage_oh", True),
        ("macro_grip_state", False),
        ("macro_motion_energy", False),
        ("mid_ee_disp_3d", True),
        ("mid_ee_vel_3d", True),
        ("mid_ee_dir_3d", True),
    ]
    MICRO_SPECS = [
        ("micro_rel_height", False),
        ("micro_descent_vz", False),
        ("micro_release_phase", False),
        ("micro_decel_resid", False),
        ("micro_container_type", False),
    ]

    def _run_diff_probes_for_feature(
        Z_co: np.ndarray,
        Z_ch: np.ndarray,
        *,
        include_latent_buckets: bool = True,
    ) -> Dict[str, Any]:
        out_f: Dict[str, Any] = {"combo_macro_mid": {}, "combo_micro": {}, "chain_macro_mid": {}}

        # Combo Macro + Mid
        X_tr = torch.from_numpy(Z_co[co_tr_i] - Z_co[co_tr_j]).to(device)
        X_va = torch.from_numpy(Z_co[co_va_i] - Z_co[co_va_j]).to(device)
        bdict_co = {"dino_Q": co_dino_bids}
        if include_latent_buckets:
            ld_co = X_va.norm(dim=-1).cpu().numpy()
            lb_co, lq_co = _quantile_buckets(ld_co)
            bdict_co["latent_Q"] = lb_co
            out_f["combo_latent_q_edges"] = lq_co
        for tname, is_vec in MACRO_MID_SPECS:
            Y_arr = combo["phys"][tname]
            Y_tr = torch.from_numpy(Y_arr[co_tr_i] - Y_arr[co_tr_j]).to(device)
            Y_va = torch.from_numpy(Y_arr[co_va_i] - Y_arr[co_va_j]).to(device)
            out_f["combo_macro_mid"][tname] = fit_and_eval_bias_free_diff_probe(
                X_tr, Y_tr, combo["ep_gid"][co_tr_i], combo["ep_gid"][co_tr_j],
                X_va, Y_va, bdict_co, is_vector_target=is_vec,
            )

        # Combo Micro (Release Window)
        Xm_tr = torch.from_numpy(Z_co[co_mic_tr_i] - Z_co[co_mic_tr_j]).to(device)
        Xm_va = torch.from_numpy(Z_co[co_mic_va_i] - Z_co[co_mic_va_j]).to(device)
        bdict_mic = {"dino_Q": co_mic_dino_bids}
        if include_latent_buckets:
            ld_m = Xm_va.norm(dim=-1).cpu().numpy()
            lb_m, lq_m = _quantile_buckets(ld_m)
            bdict_mic["latent_Q"] = lb_m
            out_f["combo_micro_latent_q_edges"] = lq_m
        for tname, is_vec in MICRO_SPECS:
            Y_arr = combo["phys"][tname]
            Y_tr = torch.from_numpy(Y_arr[co_mic_tr_i] - Y_arr[co_mic_tr_j]).to(device)
            Y_va = torch.from_numpy(Y_arr[co_mic_va_i] - Y_arr[co_mic_va_j]).to(device)
            out_f["combo_micro"][tname] = fit_and_eval_bias_free_diff_probe(
                Xm_tr, Y_tr, combo["ep_gid"][co_mic_tr_i], combo["ep_gid"][co_mic_tr_j],
                Xm_va, Y_va, bdict_mic, is_vector_target=is_vec,
            )

        # Chain Macro + Mid
        Xc_tr = torch.from_numpy(Z_ch[ch_tr_i] - Z_ch[ch_tr_j]).to(device)
        Xc_va = torch.from_numpy(Z_ch[ch_va_i] - Z_ch[ch_va_j]).to(device)
        bdict_ch = {"dino_Q": ch_dino_bids}
        if include_latent_buckets:
            ld_c = Xc_va.norm(dim=-1).cpu().numpy()
            lb_c, lq_c = _quantile_buckets(ld_c)
            bdict_ch["latent_Q"] = lb_c
            out_f["chain_latent_q_edges"] = lq_c
        for tname, is_vec in MACRO_MID_SPECS:
            Y_arr = chain["phys"][tname]
            Y_tr = torch.from_numpy(Y_arr[ch_tr_i] - Y_arr[ch_tr_j]).to(device)
            Y_va = torch.from_numpy(Y_arr[ch_va_i] - Y_arr[ch_va_j]).to(device)
            out_f["chain_macro_mid"][tname] = fit_and_eval_bias_free_diff_probe(
                Xc_tr, Y_tr, chain["ep_gid"][ch_tr_i], chain["ep_gid"][ch_tr_j],
                Xc_va, Y_va, bdict_ch, is_vector_target=is_vec,
            )
        return out_f

    # 4. Evaluate each frozen model across Part 1 (4 views) & Part 2 (4 views x 4 families)
    part1_results: Dict[str, Any] = {}
    part2_results: Dict[str, Any] = {}

    for mkey, mspec in model_specs.items():
        tm = time.monotonic()
        print(f"\n=== [Phase0 Model] {mkey} ({mspec['label']}) ===", flush=True)
        enc = load_frozen_local_encoder(Path(mspec["encoder_ckpt"]), device)
        co_views = encode_dataset_4views(enc, combo["clip_curr"], co_wa, co_w0, co_w1, device)
        ch_views = encode_dataset_4views(enc, chain["clip_curr"], ch_wa, ch_w0, ch_w1, device)
        del enc
        torch.cuda.empty_cache()

        part1_results[mkey] = {"label": mspec["label"], "views": {}}
        part2_results[mkey] = {"label": mspec["label"], "views": {}}

        for v in VIEWS:
            part1_results[mkey]["views"][v] = _run_diff_probes_for_feature(co_views[v], ch_views[v], include_latent_buckets=True)
            v_quads: Dict[str, Any] = {}
            for fname, fam in quad_families.items():
                Z_use = co_views[v] if fam["dataset"] == "combination" else ch_views[v]
                ep_use = combo["ep_gid"] if fam["dataset"] == "combination" else chain["ep_gid"]
                v_quads[fname] = evaluate_quadruple_family(Z_use, ep_use, fam, device)
            part2_results[mkey]["views"][v] = v_quads

        # Concise live summary for this model on fg_pool & cam1_center
        p1_fg = part1_results[mkey]["views"]["fg_pool"]
        p1_c1 = part1_results[mkey]["views"]["cam1_center"]
        mac_co = np.mean([p1_fg["combo_macro_mid"][k]["overall"]["r2"] for k in ("macro_stage_oh", "macro_grip_state", "macro_motion_energy")])
        mid_co = np.mean([p1_fg["combo_macro_mid"][k]["overall"]["r2"] for k in ("mid_ee_disp_3d", "mid_ee_vel_3d", "mid_ee_dir_3d")])
        mic_fg = np.mean([p1_fg["combo_micro"][k]["overall"]["r2"] for k, _ in MICRO_SPECS])
        mic_c1 = np.mean([p1_c1["combo_micro"][k]["overall"]["r2"] for k, _ in MICRO_SPECS])
        q_c = part2_results[mkey]["views"]["cam1_center"]["combo_xloc_container"]
        q_s = part2_results[mkey]["views"]["fg_pool"]["chain_xscene_stage"]
        print(
            f"  [{mkey}] Combo Diff R2 (fg_pool): Macro={mac_co:.3f} Mid={mid_co:.3f} Micro(fg/c1ctr)={mic_fg:.3f}/{mic_c1:.3f} | "
            f"Quad(BiB c1ctr): cos={q_c['rel_cos_mean']:.3f} para={q_c['para_resid_mean']:.3f} "
            f"R@5(ana/A/D/rand/rev)={q_c['retrieval']['analogy']['l2_R5']}/{q_c['retrieval']['donor_A']['l2_R5']}/"
            f"{q_c['retrieval']['donor_D']['l2_R5']}/{q_c['retrieval']['rand_rel']['l2_R5']}/{q_c['retrieval']['rev_rel']['l2_R5']} | "
            f"Quad(ChainXSc fg): cos={q_s['rel_cos_mean']:.3f} R@5(ana/A/D)={q_s['retrieval']['analogy']['l2_R5']}/"
            f"{q_s['retrieval']['donor_A']['l2_R5']}/{q_s['retrieval']['donor_D']['l2_R5']} ({time.monotonic()-tm:.1f}s)",
            flush=True,
        )

    # 5. Part 3 — Self-Supervised Signal Feasibility
    part3_results: Dict[str, Any] = {}
    if run_part3:
        print("\n=== [Phase0 Part 3A] Frozen-DINO Multi-Scale Visual Diff -> Physical Diff ===", flush=True)
        # Standardize each scale cleanly when concatenating all 3 scales
        def _cat_std(pdict: Dict[str, np.ndarray], keys: Sequence[str]) -> np.ndarray:
            parts = []
            for k in keys:
                x = pdict[k]
                sd = np.sqrt(np.mean(x ** 2) + 1e-8)
                parts.append(x / sd)
            return np.concatenate(parts, axis=-1).astype(np.float32)

        phi_modes = {
            "phi_coarse": (co_phi["coarse"], ch_phi["coarse"]),
            "phi_mid": (co_phi["mid"], ch_phi["mid"]),
            "phi_fine_curr4f": (co_phi["fine"], ch_phi["fine"]),
            "phi_fine_strict_curr": (co_phi["fine_strict_curr"], ch_phi["fine_strict_curr"]),
            "phi_all3_curr4f": (_cat_std(co_phi, ("coarse", "mid", "fine")), _cat_std(ch_phi, ("coarse", "mid", "fine"))),
            "phi_all3_strict_curr": (_cat_std(co_phi, ("coarse", "mid", "fine_strict_curr")), _cat_std(ch_phi, ("coarse", "mid", "fine_strict_curr"))),
        }
        vis_to_phys = {}
        for pname, (z_co, z_ch) in phi_modes.items():
            vis_to_phys[pname] = _run_diff_probes_for_feature(z_co, z_ch, include_latent_buckets=False)
            p_co = vis_to_phys[pname]["combo_macro_mid"]
            p_mi = vis_to_phys[pname]["combo_micro"]
            mac_r2 = np.mean([p_co[k]["overall"]["r2"] for k in ("macro_stage_oh", "macro_grip_state", "macro_motion_energy")])
            mid_r2 = np.mean([p_co[k]["overall"]["r2"] for k in ("mid_ee_disp_3d", "mid_ee_vel_3d", "mid_ee_dir_3d")])
            mic_r2 = np.mean([p_mi[k]["overall"]["r2"] for k, _ in MICRO_SPECS])
            print(f"  [{pname:22s}] Combo Diff R2: Macro={mac_r2:.3f} | Mid={mid_r2:.3f} | Micro={mic_r2:.3f}", flush=True)

        print("\n=== [Phase0 Part 3B] Unlabeled Relation Pool & Transport Gain Audit (Frozen D3) ===", flush=True)
        d3_full = _load_d3_full_ema(device)
        rel_pool_audit = audit_unlabeled_relation_pool(d3_full, combo, chain, device)
        del d3_full
        torch.cuda.empty_cache()
        for mode, st in rel_pool_audit.items():
            print(
                f"  [Pool:{mode}] cov4d={st['has_valid_4disjoint_rate']:.3f} eff1st={st['eff_1st_order_rate']:.3f} "
                f"zero={st['zero_rel_rate']:.3f} | phys_disp_cos={st.get('phys_disp_cos', 0):.3f} (rand={st.get('phys_disp_cos_rand', 0):.3f}) | "
                f"cancel(before l<j={st['before_anti_cancel'].get('frac_l_closer_than_j',0):.3f} -> after={st.get('after_l_closer_than_j',0):.3f}, k~j={st.get('after_k_approx_j',0):.3f}) | "
                f"Active R2(rel/j/l/rand/rev/null)={st.get('r2_rel_active',0):.3f}/{st.get('r2_donor_j_active',0):.3f}/{st.get('r2_donor_l_active',0):.3f}/"
                f"{st.get('r2_rand_rel_active',0):.3f}/{st.get('r2_rev_rel_active',0):.3f}/{st.get('r2_null_active',0):.3f}",
                flush=True,
            )
        part3_results = {
            "visual_to_physical_diff": vis_to_phys,
            "unlabeled_relation_pool": rel_pool_audit,
        }

    # Assemble full output JSON
    payload = {
        "strict_val_only": True,
        "contains_test_episodes": False,
        "elapsed_sec": round(time.monotonic() - t_all, 1),
        "datasets": {
            "combination_val": {"n_eps": combo["n_eps"], "n_chunks": combo["N"], "dino_q_edges": co_dino_q, "micro_dino_q_edges": co_mic_dino_q},
            "chain_val": {"n_eps": chain["n_eps"], "n_chunks": chain["N"], "dino_q_edges": ch_dino_q},
        },
        "quadruple_coverage": {fname: fam["coverage"] for fname, fam in quad_families.items()},
        "part1_diff_decodability": part1_results,
        "part2_quadruple_analogy": part2_results,
        "part3_self_supervised_feasibility": part3_results,
    }
    atomic_write_json(payload, out_json)
    print(f"\n[Phase0 DONE] Saved full diagnosis -> {out_json} ({payload['elapsed_sec']}s)", flush=True)
    return payload


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D10 Phase 0 Relational Geometry Diagnosis (Val-Only)")
    p.add_argument("--out", type=Path, default=D10_PHASE0_DIR / "phase0_diag.json")
    p.add_argument("--max-chain-eps", type=int, default=600)
    p.add_argument("--skip-part3", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    run_phase0(PHASE0_MODELS, args.out, device, run_part3=(not args.skip_part3), max_chain_eps=args.max_chain_eps)


if __name__ == "__main__":
    main()
