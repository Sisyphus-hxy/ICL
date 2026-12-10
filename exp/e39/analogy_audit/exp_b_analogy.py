#!/usr/bin/env python3
"""Experiment B — Cross-Scene Behavior Analogy on LIBERO Chain, LIBERO Combo & RLBench-18.

Constructs strictly cross-scene (`scene(A) != scene(B)`), offline-GT-matched behavior-change
quadruples `(A_1, A_2, B_1, B_2)` on held-out episodes (ZERO train overlap) and tests:
    z_hat(B_2) = z(B_1) + z(A_2) - z(A_1)

Evaluates TWO complementary analogy regimes:
  1. `consec_16f`: Consecutive non-overlapping 16-frame transitions `[t,t+16) -> [t+16,t+32)`
     (matching Reuse's exact prediction horizon), with Active Stage-Change & Cross-Object slices.
  2. `cross_stage_nonadj`: Non-adjacent cross-stage transitions (`|t2 - t1| >= 32`, `stage1 != stage2`)
     within episodes — completely eliminates adjacent-window temporal proximity shortcuts!

Controlled across FOUR candidate pool difficulties (IDENTICAL across every method):
  - `pool_same_episode`:      All other non-overlapping windows of episode B (ultra-hard, same scene/ep)
  - `pool_same_scene`:        Same-scene pool (K=64, zero scene shortcut)
  - `pool_same_scene_time`:   Same-scene + time-matched pool (K=32, |Δrel_time| <= 0.15)
  - `pool_global_hard`:       Global dataset pool (K=256) INCLUDING same-episode hard distractors
  - `pool_global_easy`:       Global dataset pool (K=256) EXCLUDING other ep-B windows (exposes ep-ID shortcut)

Methods compared on EVERY pool for BOTH Raw `z` and Dynamic `d = z - 0.5 c_0`:
  - `cos_knn_B1`:             Plain Cosine kNN using z(B_1)
  - `analogy_add`:            z(B_1) + (z(A_2) - z(A_1))
  - `analogy_3cosadd`:        u(B_1) + u(A_2) - u(A_1) (L2-normalized 3CosAdd)
  - `analogy_lam_025/050/200`: Step-size sweep λ ∈ {0.25, 0.5, 2.0}
  - `shuffled_delta`:         z(B_1) + (z(A_2') - z(A_1')) random transition (5-seed avg)
  - `same_time_shuf_delta`:   Random transition with matched relative time (controls global temporal drift)
  - `direct_A2`:              Plain Cosine using z(A_2) alone (disentangles state-matching vs vector addition)
  - `oracle_phys_analogy`:    Oracle best physical cross-scene correspondence A* (evaluation upper bound)
  - `raw_clip_analogy`:       Zero-learning raw CLIP (`v_both_mean`) reference
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_EXP = Path(__file__).resolve().parent.parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_write_json
from e37 import OP_DIM, Z_OP_DIM
from e38.edge_audit_e38 import load_e38_model
from e38.model import make_static_twin

from e39.analogy_audit import (
    DATASET_NAMES,
    EVAL_BANK_NPZ,
    EVAL_CLIPS_NPZ,
    EVAL_META_JSON,
    EXP_B_DIR,
    MODEL_SPECS,
    STAGE_NAMES,
    STATIC_ALPHA,
    ensure_dirs,
)

EXP_B_SEED = 39200


def _ep_clustered_bootstrap(
    vals: np.ndarray, ep_ids: np.ndarray, n_boot: int = 1000, seed: int = 39201
) -> Dict[str, float]:
    """Episode-clustered bootstrap 95% CI (accounts for multiple queries per episode)."""
    v = np.asarray(vals, dtype=np.float64)
    ep = np.asarray(ep_ids, dtype=np.int64)
    ok = np.isfinite(v)
    v, ep = v[ok], ep[ok]
    if len(v) == 0:
        return {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n": 0}
    uniq_ep, inv = np.unique(ep, return_inverse=True)
    n_ep = len(uniq_ep)
    ep_sum = np.bincount(inv, weights=v, minlength=n_ep)
    ep_cnt = np.bincount(inv, minlength=n_ep).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_ep, size=(n_boot, n_ep))
    boots = ep_sum[idx].sum(axis=1) / np.maximum(ep_cnt[idx].sum(axis=1), 1.0)
    return {
        "mean": round(float(v.mean()), 4),
        "ci95_lo": round(float(np.percentile(boots, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(boots, 97.5)), 4),
        "n": int(len(v)),
    }


def _safe_unit(x: np.ndarray, eps: float = 1e-4) -> Tuple[np.ndarray, np.ndarray]:
    xf = x.astype(np.float32)
    n = np.linalg.norm(xf, axis=-1, keepdims=True)
    valid = n[:, 0] >= eps
    u = np.where(n >= eps, xf / np.maximum(n, eps), 0.0).astype(np.float32)
    return u, valid


@torch.inference_mode()
def encode_eval_bank(
    fm: Any, clips_np: np.ndarray, device: torch.device, batch_size: int = 256
) -> Dict[str, torch.Tensor]:
    """Encode all N clips into Raw `Z_raw`, Frozen Static-Twin `C0`, and Dynamic `D_a05`."""
    N = len(clips_np)
    zr_l, c0_l = [], []
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        cc = torch.from_numpy(clips_np[s:e]).to(device=device, dtype=torch.float32)
        st = make_static_twin(cc, None)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            zr = fm.extract_z_op(fm.local_encoder(cc, clip_pad_mask=None)).float()
            c0 = fm.extract_z_op(fm.anchor_encoder(st, clip_pad_mask=None)).float()
        zr_l.append(zr)
        c0_l.append(c0)
    Z_raw = torch.cat(zr_l, dim=0)
    C0 = torch.cat(c0_l, dim=0)
    D_a05 = Z_raw - STATIC_ALPHA * C0
    return {"Z_raw": Z_raw, "C0": C0, "D_a05": D_a05}


def build_consec_quadruples_for_ds(
    bank: Dict[str, np.ndarray],
    ds_idx: int,
    max_queries: int = 800,
    seed: int = EXP_B_SEED,
) -> Dict[str, Any]:
    """Construct deterministic cross-scene consecutive 16-frame transition quadruples for dataset `ds_idx`."""
    rng = np.random.default_rng(seed + ds_idx * 101)
    ds_mask = bank["ds_id"] == ds_idx
    next_idx = bank["next_idx"]
    is_static = bank["is_static"]

    # Valid non-static transitions (w1 -> w2) in this dataset
    trans_w1 = np.flatnonzero(ds_mask & (next_idx >= 0))
    trans_w2 = next_idx[trans_w1]
    active = ~((is_static[trans_w1] == 1) & (is_static[trans_w2] == 1))
    trans_w1 = trans_w1[active]
    trans_w2 = trans_w2[active]
    M = len(trans_w1)

    stage1 = bank["manip_stage"][trans_w1]
    stage2 = bank["manip_stage"][trans_w2]
    grip1 = bank["grip_bin"][trans_w1]
    grip2 = bank["grip_bin"][trans_w2]
    scene = bank["scene_id"][trans_w1]
    ep = bank["global_ep_id"][trans_w1]
    rel_t = bank["rel_time"][trans_w1]
    obj_cat1 = bank["obj_cat_id"][trans_w1]
    obj_cat2 = bank["obj_cat_id"][trans_w2]

    u_cur, _ = _safe_unit(bank["dpos_seq"][trans_w1].reshape(M, -1), 1e-3)
    u_fut, _ = _safe_unit(bank["dpos_seq"][trans_w2].reshape(M, -1), 1e-3)
    dv_phys = bank["dpos_net"][trans_w2] - bank["dpos_net"][trans_w1]
    u_dv, dv_valid = _safe_unit(dv_phys, 1e-3)

    # Group transitions by discrete transition signature (stage1, stage2, grip1, grip2)
    by_sig: Dict[Tuple[int, int, int, int], List[int]] = defaultdict(list)
    for loc_i in range(M):
        sig = (int(stage1[loc_i]), int(stage2[loc_i]), int(grip1[loc_i]), int(grip2[loc_i]))
        by_sig[sig].append(loc_i)

    # For every B, find matching cross-scene A transitions
    cand_records: List[Dict[str, Any]] = []
    for sig, idxs in sorted(by_sig.items()):
        if len(idxs) < 2:
            continue
        arr = np.array(idxs, dtype=np.int64)
        sc_g = scene[arr]
        if len(np.unique(sc_g)) < 2:
            continue
        uc_g = u_cur[arr]
        uf_g = u_fut[arr]
        udv_g = u_dv[arr]
        dvv_g = dv_valid[arr]

        S_cur = uc_g @ uc_g.T
        S_fut = uf_g @ uf_g.T
        S_dv = udv_g @ udv_g.T
        if not np.all(dvv_g):
            S_dv[~dvv_g, :] = 0.0
            S_dv[:, ~dvv_g] = 0.0
        S_phys = 0.35 * S_cur + 0.35 * S_fut + 0.30 * S_dv

        xsc = sc_g[:, None] != sc_g[None, :]
        # Strict physical behavior-change match across different scenes!
        ok_mat = xsc & (S_cur > 0.45) & (S_fut > 0.45) & (S_dv > 0.35)

        for r in range(len(arr)):
            matches = np.flatnonzero(ok_mat[r])
            if len(matches) == 0:
                continue
            b_loc = int(arr[r])
            # Standard matched cross-scene A (random among valid physical matches)
            pick_r = int(rng.choice(matches))
            a_loc = int(arr[pick_r])
            # Oracle best physical cross-scene A*
            best_r = int(matches[np.argmax(S_phys[r, matches])])
            a_ora_loc = int(arr[best_r])

            cand_records.append({
                "b1": int(trans_w1[b_loc]),
                "b2": int(trans_w2[b_loc]),
                "a1": int(trans_w1[a_loc]),
                "a2": int(trans_w2[a_loc]),
                "a1_ora": int(trans_w1[a_ora_loc]),
                "a2_ora": int(trans_w2[a_ora_loc]),
                "b_loc": b_loc,
                "a_loc": a_loc,
                "stage_changed": int(sig[0] != sig[1]),
                "sig": sig,
                "phys_score": float(S_phys[r, pick_r]),
                "phys_score_ora": float(S_phys[r, best_r]),
                "cur_traj_cos": float(S_cur[r, pick_r]),
                "fut_traj_cos": float(S_fut[r, pick_r]),
                "dv_phys_cos": float(S_dv[r, pick_r]),
                "is_cross_obj": int(
                    (obj_cat1[b_loc] >= 0)
                    and (obj_cat1[a_loc] != obj_cat1[b_loc])
                    and (obj_cat2[a_loc] != obj_cat2[b_loc])
                ),
            })

    # Balanced subsampling up to `max_queries` (prioritizing stage-change transitions 50/50!)
    if len(cand_records) > max_queries:
        sc_yes = [r for r in cand_records if r["stage_changed"] == 1]
        sc_no = [r for r in cand_records if r["stage_changed"] == 0]
        rng.shuffle(sc_yes)
        rng.shuffle(sc_no)
        n_yes = min(len(sc_yes), max_queries // 2)
        n_no = min(len(sc_no), max_queries - n_yes)
        if n_yes + n_no < max_queries:
            n_yes = min(len(sc_yes), max_queries - n_no)
        sel = sc_yes[:n_yes] + sc_no[:n_no]
        rng.shuffle(sel)
    else:
        sel = cand_records

    # Pre-build shuffled & time-matched-shuffled transitions (5 seeds for low variance!)
    Q = len(sel)
    shuf_a1 = np.zeros((5, Q), dtype=np.int64)
    shuf_a2 = np.zeros((5, Q), dtype=np.int64)
    tshuf_a1 = np.zeros((5, Q), dtype=np.int64)
    tshuf_a2 = np.zeros((5, Q), dtype=np.int64)
    for si in range(5):
        rng_s = np.random.default_rng(seed + ds_idx * 1000 + 50 + si)
        for qi, rec in enumerate(sel):
            b_ep = bank["global_ep_id"][rec["b1"]]
            b_sc = bank["scene_id"][rec["b1"]]
            b_rt = bank["rel_time"][rec["b1"]]
            # Random cross-scene transition
            valid_sh = np.flatnonzero((ep != b_ep) & (scene != b_sc))
            p_sh = int(rng_s.choice(valid_sh))
            shuf_a1[si, qi] = int(trans_w1[p_sh])
            shuf_a2[si, qi] = int(trans_w2[p_sh])
            # Time-matched random cross-scene transition (|Δrel_time| <= 0.15)
            valid_ts = np.flatnonzero((ep != b_ep) & (scene != b_sc) & (np.abs(rel_t - b_rt) <= 0.15))
            if len(valid_ts) == 0:
                valid_ts = valid_sh
            p_ts = int(rng_s.choice(valid_ts))
            tshuf_a1[si, qi] = int(trans_w1[p_ts])
            tshuf_a2[si, qi] = int(trans_w2[p_ts])

    return {
        "records": sel,
        "shuf_a1": shuf_a1,
        "shuf_a2": shuf_a2,
        "tshuf_a1": tshuf_a1,
        "tshuf_a2": tshuf_a2,
        "all_trans_w1": trans_w1,
        "all_trans_w2": trans_w2,
    }


def build_nonadj_cross_stage_quadruples_for_ds(
    bank: Dict[str, np.ndarray],
    ds_idx: int,
    max_queries: int = 800,
    seed: int = EXP_B_SEED + 500,
) -> Dict[str, Any]:
    """Construct non-adjacent cross-stage quadruples (`|t2 - t1| >= 32`, `stage1 != stage2`)!

    Eliminates temporal-proximity shortcuts completely: in the same-episode candidate pool,
    adjacent windows to B_1 are DISTRACTORS while true B_2 is >= 32 frames away!
    """
    rng = np.random.default_rng(seed + ds_idx * 101)
    ds_idxs = np.flatnonzero(bank["ds_id"] == ds_idx)
    ep_to_w: Dict[int, List[int]] = defaultdict(list)
    for wi in ds_idxs:
        ep_to_w[int(bank["global_ep_id"][wi])].append(int(wi))

    # Build within-episode non-adjacent cross-stage pairs (w1, w2) with start_frame[w2] - start_frame[w1] >= 32
    pair_w1, pair_w2 = [], []
    for ge, wlist in sorted(ep_to_w.items()):
        wlist.sort(key=lambda idx: int(bank["start_frame"][idx]))
        ep_pairs = []
        for i in range(len(wlist)):
            w1 = wlist[i]
            if bank["is_static"][w1] == 1:
                continue
            for j in range(i + 2, len(wlist)):  # >= 32 frames forward!
                w2 = wlist[j]
                if bank["is_static"][w2] == 1:
                    continue
                if bank["manip_stage"][w1] != bank["manip_stage"][w2]:
                    ep_pairs.append((w1, w2))
        if len(ep_pairs) > 8:
            rng.shuffle(ep_pairs)
            ep_pairs = ep_pairs[:8]
        for w1, w2 in ep_pairs:
            pair_w1.append(w1)
            pair_w2.append(w2)

    pw1 = np.array(pair_w1, dtype=np.int64)
    pw2 = np.array(pair_w2, dtype=np.int64)
    M = len(pw1)

    stage1 = bank["manip_stage"][pw1]
    stage2 = bank["manip_stage"][pw2]
    grip1 = bank["grip_bin"][pw1]
    grip2 = bank["grip_bin"][pw2]
    scene = bank["scene_id"][pw1]
    ep = bank["global_ep_id"][pw1]
    dt = bank["start_frame"][pw2] - bank["start_frame"][pw1]
    rel_t1 = bank["rel_time"][pw1]
    rel_t2 = bank["rel_time"][pw2]
    obj_cat1 = bank["obj_cat_id"][pw1]
    obj_cat2 = bank["obj_cat_id"][pw2]

    u_cur, _ = _safe_unit(bank["dpos_seq"][pw1].reshape(M, -1), 1e-3)
    u_fut, _ = _safe_unit(bank["dpos_seq"][pw2].reshape(M, -1), 1e-3)
    u_dv, dv_valid = _safe_unit(bank["dpos_net"][pw2] - bank["dpos_net"][pw1], 1e-3)

    by_sig: Dict[Tuple[int, int, int, int], List[int]] = defaultdict(list)
    for loc_i in range(M):
        by_sig[(int(stage1[loc_i]), int(stage2[loc_i]), int(grip1[loc_i]), int(grip2[loc_i]))].append(loc_i)

    cand_records: List[Dict[str, Any]] = []
    for sig, idxs in sorted(by_sig.items()):
        if len(idxs) < 2:
            continue
        arr = np.array(idxs, dtype=np.int64)
        sc_g = scene[arr]
        if len(np.unique(sc_g)) < 2:
            continue
        S_cur = u_cur[arr] @ u_cur[arr].T
        S_fut = u_fut[arr] @ u_fut[arr].T
        S_dv = u_dv[arr] @ u_dv[arr].T
        S_phys = 0.35 * S_cur + 0.35 * S_fut + 0.30 * S_dv
        xsc = sc_g[:, None] != sc_g[None, :]
        ok_mat = xsc & (S_cur > 0.40) & (S_fut > 0.40) & (S_dv > 0.30)

        for r in range(len(arr)):
            matches = np.flatnonzero(ok_mat[r])
            if len(matches) == 0:
                continue
            b_loc = int(arr[r])
            pick_r = int(rng.choice(matches))
            a_loc = int(arr[pick_r])
            best_r = int(matches[np.argmax(S_phys[r, matches])])
            a_ora_loc = int(arr[best_r])
            cand_records.append({
                "b1": int(pw1[b_loc]),
                "b2": int(pw2[b_loc]),
                "a1": int(pw1[a_loc]),
                "a2": int(pw2[a_loc]),
                "a1_ora": int(pw1[a_ora_loc]),
                "a2_ora": int(pw2[a_ora_loc]),
                "stage_changed": 1,
                "sig": sig,
                "dt_frames": int(dt[b_loc]),
                "phys_score": float(S_phys[r, pick_r]),
                "phys_score_ora": float(S_phys[r, best_r]),
                "cur_traj_cos": float(S_cur[r, pick_r]),
                "fut_traj_cos": float(S_fut[r, pick_r]),
                "dv_phys_cos": float(S_dv[r, pick_r]),
                "is_cross_obj": int(
                    (obj_cat1[b_loc] >= 0)
                    and (obj_cat1[a_loc] != obj_cat1[b_loc])
                    and (obj_cat2[a_loc] != obj_cat2[b_loc])
                ),
            })

    if len(cand_records) > max_queries:
        rng.shuffle(cand_records)
        sel = cand_records[:max_queries]
    else:
        sel = cand_records

    Q = len(sel)
    shuf_a1 = np.zeros((5, Q), dtype=np.int64)
    shuf_a2 = np.zeros((5, Q), dtype=np.int64)
    tshuf_a1 = np.zeros((5, Q), dtype=np.int64)
    tshuf_a2 = np.zeros((5, Q), dtype=np.int64)
    for si in range(5):
        rng_s = np.random.default_rng(seed + ds_idx * 1000 + 70 + si)
        for qi, rec in enumerate(sel):
            b_ep = bank["global_ep_id"][rec["b1"]]
            b_sc = bank["scene_id"][rec["b1"]]
            b_rt1 = bank["rel_time"][rec["b1"]]
            b_rt2 = bank["rel_time"][rec["b2"]]
            valid_sh = np.flatnonzero((ep != b_ep) & (scene != b_sc))
            p_sh = int(rng_s.choice(valid_sh))
            shuf_a1[si, qi] = int(pw1[p_sh])
            shuf_a2[si, qi] = int(pw2[p_sh])
            valid_ts = np.flatnonzero(
                (ep != b_ep)
                & (scene != b_sc)
                & (np.abs(rel_t1 - b_rt1) <= 0.15)
                & (np.abs(rel_t2 - b_rt2) <= 0.15)
            )
            if len(valid_ts) == 0:
                valid_ts = valid_sh
            p_ts = int(rng_s.choice(valid_ts))
            tshuf_a1[si, qi] = int(pw1[p_ts])
            tshuf_a2[si, qi] = int(pw2[p_ts])

    return {
        "records": sel,
        "shuf_a1": shuf_a1,
        "shuf_a2": shuf_a2,
        "tshuf_a1": tshuf_a1,
        "tshuf_a2": tshuf_a2,
    }


def build_candidate_pools(
    bank: Dict[str, np.ndarray],
    ds_idx: int,
    records: List[Dict[str, Any]],
    seed: int = EXP_B_SEED + 900,
) -> Dict[str, List[np.ndarray]]:
    """Build deterministic, method-identical candidate pools for every query quadruple!

    Guarantees:
      - `b2` is ALWAYS at position 0 of every pool array.
      - `b1`, `a1`, `a2`, `a1_ora`, `a2_ora` are NEVER included as distractors.
      - Pool order is fixed; scoring is purely permutation-invariant over pool elements.
    """
    rng = np.random.default_rng(seed + ds_idx * 13)
    ds_all = np.flatnonzero(bank["ds_id"] == ds_idx)
    ep_arr = bank["global_ep_id"]
    sc_arr = bank["scene_id"]
    rt_arr = bank["rel_time"]

    ep_to_w: Dict[int, np.ndarray] = {}
    for ge in np.unique(ep_arr[ds_all]):
        ep_to_w[int(ge)] = ds_all[ep_arr[ds_all] == ge]
    sc_to_w: Dict[int, np.ndarray] = {}
    for sc in np.unique(sc_arr[ds_all]):
        sc_to_w[int(sc)] = ds_all[sc_arr[ds_all] == sc]

    pools: Dict[str, List[np.ndarray]] = {
        "same_episode": [],
        "same_scene_64": [],
        "same_scene_time_32": [],
        "global_hard_256": [],
        "global_easy_256": [],
    }

    for rec in records:
        b1, b2 = rec["b1"], rec["b2"]
        forbid = {b1, b2, rec["a1"], rec["a2"], rec["a1_ora"], rec["a2_ora"]}
        b_ep = int(ep_arr[b1])
        b_sc = int(sc_arr[b1])
        b2_rt = float(rt_arr[b2])

        # 1. Same-Episode Pool (all other non-overlapping windows of ep B, excluding b1)
        ep_w = [int(w) for w in ep_to_w[b_ep] if int(w) not in forbid]
        pools["same_episode"].append(np.array([b2] + ep_w, dtype=np.int64))

        # 2. Same-Scene Pool (K=64: b2 + ep B distractors + other same-scene windows)
        sc_w_other = np.array(
            [int(w) for w in sc_to_w[b_sc] if int(w) not in forbid and int(ep_arr[w]) != b_ep],
            dtype=np.int64,
        )
        need = max(0, 64 - 1 - len(ep_w))
        if len(sc_w_other) > need:
            pick_sc = rng.choice(sc_w_other, size=need, replace=False).tolist()
        else:
            pick_sc = sc_w_other.tolist()
        p_sc = [b2] + ep_w + pick_sc
        pools["same_scene_64"].append(np.array(p_sc[:64], dtype=np.int64))

        # 3. Same-Scene + Time-Matched Pool (K=32: |rel_time(c) - rel_time(b2)| <= 0.15)
        sc_t = np.array(
            [
                int(w)
                for w in sc_to_w[b_sc]
                if int(w) not in forbid and abs(float(rt_arr[w]) - b2_rt) <= 0.15
            ],
            dtype=np.int64,
        )
        if len(sc_t) > 31:
            pick_st = rng.choice(sc_t, size=31, replace=False).tolist()
        else:
            pick_st = sc_t.tolist()
        pools["same_scene_time_32"].append(np.array([b2] + pick_st, dtype=np.int64))

        # 4. Global Hard Pool (K=256: b2 + ep B distractors + global distractors)
        glob_other = ds_all[(ep_arr[ds_all] != b_ep) & (~np.isin(ds_all, list(forbid)))]
        need_gh = max(0, 256 - 1 - len(ep_w))
        pick_gh = rng.choice(glob_other, size=min(need_gh, len(glob_other)), replace=False).tolist()
        pools["global_hard_256"].append(np.array(([b2] + ep_w + pick_gh)[:256], dtype=np.int64))

        # 5. Global Easy Pool (K=256: b2 + ONLY other-episode distractors — exposes ep-ID shortcut!)
        pick_ge = rng.choice(glob_other, size=min(255, len(glob_other)), replace=False).tolist()
        pools["global_easy_256"].append(np.array([b2] + pick_ge, dtype=np.int64))

    return pools


def _score_queries_on_pools(
    Z: torch.Tensor,
    C0: Optional[torch.Tensor],
    bank: Dict[str, np.ndarray],
    pack: Dict[str, Any],
    pools: Dict[str, List[np.ndarray]],
    eval_symmetric_past: bool = False,
    seed: int = 39220,
) -> Dict[str, Any]:
    """Evaluate all analogy methods & controls on the EXACT same quadruples and pools."""
    records = pack["records"]
    Q = len(records)
    if Q == 0:
        return {"n_queries": 0}

    dev = Z.device
    Zf = Z.float()
    Zu = F.normalize(Zf, dim=-1, eps=1e-6)

    b1 = torch.tensor([r["b1"] for r in records], device=dev, dtype=torch.long)
    b2 = torch.tensor([r["b2"] for r in records], device=dev, dtype=torch.long)
    a1 = torch.tensor([r["a1"] for r in records], device=dev, dtype=torch.long)
    a2 = torch.tensor([r["a2"] for r in records], device=dev, dtype=torch.long)
    a1_ora = torch.tensor([r["a1_ora"] for r in records], device=dev, dtype=torch.long)
    a2_ora = torch.tensor([r["a2_ora"] for r in records], device=dev, dtype=torch.long)
    ep_q = np.array([bank["global_ep_id"][r["b1"]] for r in records], dtype=np.int64)
    sc_chg = np.array([r["stage_changed"] for r in records], dtype=np.int64)
    xobj = np.array([r["is_cross_obj"] for r in records], dtype=np.int64)

    zb1, zb2 = Zf[b1], Zf[b2]
    za1, za2 = Zf[a1], Zf[a2]
    za1_o, za2_o = Zf[a1_ora], Zf[a2_ora]

    dz_b = zb2 - zb1
    dz_a = za2 - za1
    dz_a_ora = za2_o - za1_o

    # --- Geometry & Delta Alignment Diagnostics ---
    dz_bu = F.normalize(dz_b, dim=-1, eps=1e-6)
    dz_au = F.normalize(dz_a, dim=-1, eps=1e-6)
    dz_aou = F.normalize(dz_a_ora, dim=-1, eps=1e-6)

    delta_cos_matched = (dz_au * dz_bu).sum(dim=-1).cpu().numpy()
    delta_cos_oracle = (dz_aou * dz_bu).sum(dim=-1).cpu().numpy()

    # Centered delta cosine (removes global temporal/stage drift)
    dz_ac = F.normalize(dz_a - dz_a.mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
    dz_bc = F.normalize(dz_b - dz_b.mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
    delta_cos_centered = (dz_ac * dz_bc).sum(dim=-1).cpu().numpy()

    # Random & time-matched-random delta cosine
    shuf_cos_l, tshuf_cos_l = [], []
    for si in range(5):
        sa1 = torch.tensor(pack["shuf_a1"][si], device=dev, dtype=torch.long)
        sa2 = torch.tensor(pack["shuf_a2"][si], device=dev, dtype=torch.long)
        ta1 = torch.tensor(pack["tshuf_a1"][si], device=dev, dtype=torch.long)
        ta2 = torch.tensor(pack["tshuf_a2"][si], device=dev, dtype=torch.long)
        shuf_cos_l.append((F.normalize(Zf[sa2] - Zf[sa1], dim=-1, eps=1e-6) * dz_bu).sum(dim=-1).cpu().numpy())
        tshuf_cos_l.append((F.normalize(Zf[ta2] - Zf[ta1], dim=-1, eps=1e-6) * dz_bu).sum(dim=-1).cpu().numpy())
    delta_cos_shuf = np.mean(shuf_cos_l, axis=0)
    delta_cos_tshuf = np.mean(tshuf_cos_l, axis=0)

    # Parallelogram Euclidean residual ratio: ||(z_B1 + Δz_A) - z_B2|| / ||z_B1 - z_B2||
    # < 1.0 means vector addition moved strictly closer to B_2; >= 1.0 means it moved FURTHER away!
    denom_eucl = dz_b.norm(dim=-1).clamp_min(1e-6)
    res_ratio_add = ((zb1 + dz_a - zb2).norm(dim=-1) / denom_eucl).cpu().numpy()
    res_ratio_ora = ((zb1 + dz_a_ora - zb2).norm(dim=-1) / denom_eucl).cpu().numpy()
    res_ratio_shuf_l = []
    for si in range(5):
        sa1 = torch.tensor(pack["shuf_a1"][si], device=dev, dtype=torch.long)
        sa2 = torch.tensor(pack["shuf_a2"][si], device=dev, dtype=torch.long)
        res_ratio_shuf_l.append(((zb1 + (Zf[sa2] - Zf[sa1]) - zb2).norm(dim=-1) / denom_eucl).cpu().numpy())
    res_ratio_shuf = np.mean(res_ratio_shuf_l, axis=0)

    # OU Mean-Reversion & Static-Twin alignment
    ou_mr = (dz_bu * (-Zu[b1])).sum(dim=-1).cpu().numpy()
    static_proj_frac = float("nan")
    if C0 is not None:
        c0u = F.normalize(C0[b1].float(), dim=-1, eps=1e-6)
        proj = (dz_bu * c0u).sum(dim=-1).square().cpu().numpy()
        static_proj_frac = round(float(proj.mean()), 5)

    geometry = {
        "delta_cos_matched": _ep_clustered_bootstrap(delta_cos_matched, ep_q, seed=seed),
        "delta_cos_oracle": _ep_clustered_bootstrap(delta_cos_oracle, ep_q, seed=seed + 1),
        "delta_cos_centered": _ep_clustered_bootstrap(delta_cos_centered, ep_q, seed=seed + 2),
        "delta_cos_shuf": _ep_clustered_bootstrap(delta_cos_shuf, ep_q, seed=seed + 3),
        "delta_cos_tshuf": _ep_clustered_bootstrap(delta_cos_tshuf, ep_q, seed=seed + 4),
        "delta_cos_margin_vs_shuf": _ep_clustered_bootstrap(delta_cos_matched - delta_cos_shuf, ep_q, seed=seed + 5),
        "delta_cos_margin_vs_tshuf": _ep_clustered_bootstrap(delta_cos_matched - delta_cos_tshuf, ep_q, seed=seed + 6),
        "eucl_residual_ratio_matched": _ep_clustered_bootstrap(res_ratio_add, ep_q, seed=seed + 7),
        "eucl_residual_ratio_oracle": _ep_clustered_bootstrap(res_ratio_ora, ep_q, seed=seed + 8),
        "eucl_residual_ratio_shuf": _ep_clustered_bootstrap(res_ratio_shuf, ep_q, seed=seed + 9),
        "eucl_closer_than_B1_pct": round(100.0 * float((res_ratio_add < 1.0).mean()), 2),
        "eucl_closer_oracle_pct": round(100.0 * float((res_ratio_ora < 1.0).mean()), 2),
        "ou_mean_reversion_cos": round(float(ou_mr.mean()), 4),
        "rel_delta_norm": round(float((dz_b.norm(dim=-1) / zb1.norm(dim=-1).clamp_min(1e-6)).mean().item()), 4),
        "static_twin_proj_sq": static_proj_frac,
    }

    # --- Query Vectors for All Methods ---
    single_methods: Dict[str, torch.Tensor] = {
        "cos_knn_B1": Zu[b1],
        "analogy_add": F.normalize(zb1 + dz_a, dim=-1, eps=1e-6),
        "analogy_3cosadd": F.normalize(Zu[b1] + Zu[a2] - Zu[a1], dim=-1, eps=1e-6),
        "analogy_lam_025": F.normalize(zb1 + 0.25 * dz_a, dim=-1, eps=1e-6),
        "analogy_lam_050": F.normalize(zb1 + 0.50 * dz_a, dim=-1, eps=1e-6),
        "analogy_lam_200": F.normalize(zb1 + 2.00 * dz_a, dim=-1, eps=1e-6),
        "direct_A2": Zu[a2],
        "oracle_phys_analogy": F.normalize(zb1 + dz_a_ora, dim=-1, eps=1e-6),
    }
    multi_seed_methods: Dict[str, List[torch.Tensor]] = {
        "shuffled_delta": [
            F.normalize(
                zb1 + (Zf[torch.tensor(pack["shuf_a2"][si], device=dev)] - Zf[torch.tensor(pack["shuf_a1"][si], device=dev)]),
                dim=-1, eps=1e-6,
            )
            for si in range(5)
        ],
        "same_time_shuf_delta": [
            F.normalize(
                zb1 + (Zf[torch.tensor(pack["tshuf_a2"][si], device=dev)] - Zf[torch.tensor(pack["tshuf_a1"][si], device=dev)]),
                dim=-1, eps=1e-6,
            )
            for si in range(5)
        ],
    }

    def _eval_query_vecs_on_pool(q_u: torch.Tensor, pool_list: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r1 = np.zeros(Q, dtype=np.float64)
        r5 = np.zeros(Q, dtype=np.float64)
        mrr = np.zeros(Q, dtype=np.float64)
        ranks = np.zeros(Q, dtype=np.float64)
        # Vectorized evaluation by grouping equal-size pools or fast loop (Q<=800 takes <5ms on GPU!)
        all_lens = [len(p) for p in pool_list]
        if len(set(all_lens)) == 1:
            P_idx = torch.from_numpy(np.stack(pool_list, axis=0)).to(dev)  # (Q, K)
            P_u = Zu[P_idx]  # (Q, K, D)
            scores = torch.einsum("qd,qkd->qk", q_u, P_u)
            tgt = scores[:, 0]
            rk = (scores > tgt[:, None]).sum(dim=1).float() + 1.0
            ranks = rk.cpu().numpy()
            r1 = (ranks <= 1.0).astype(np.float64) * 100.0
            r5 = (ranks <= 5.0).astype(np.float64) * 100.0
            mrr = 1.0 / ranks
        else:
            for qi, p_np in enumerate(pool_list):
                p_t = torch.from_numpy(p_np).to(dev)
                sc = Zu[p_t] @ q_u[qi]
                rk = float((sc > sc[0]).sum().item()) + 1.0
                ranks[qi] = rk
                r1[qi] = 100.0 if rk <= 1.0 else 0.0
                r5[qi] = 100.0 if rk <= 5.0 else 0.0
                mrr[qi] = 1.0 / rk
        return r1, r5, mrr, ranks

    pool_results: Dict[str, Any] = {}
    per_query_cache: Dict[str, Dict[str, np.ndarray]] = {}

    for pname, plist in pools.items():
        avg_k = float(np.mean([len(p) for p in plist]))
        p_out: Dict[str, Any] = {"avg_pool_size": round(avg_k, 1), "methods": {}}
        r1_store: Dict[str, np.ndarray] = {}
        mrr_store: Dict[str, np.ndarray] = {}
        rk_store: Dict[str, np.ndarray] = {}

        for mname, qu in single_methods.items():
            r1, r5, mrr, rk = _eval_query_vecs_on_pool(qu, plist)
            r1_store[mname] = r1
            mrr_store[mname] = mrr
            rk_store[mname] = rk
            p_out["methods"][mname] = {
                "r1_pct": _ep_clustered_bootstrap(r1, ep_q, seed=seed + 30),
                "r5_pct": _ep_clustered_bootstrap(r5, ep_q, seed=seed + 31),
                "mrr": _ep_clustered_bootstrap(mrr, ep_q, seed=seed + 32),
                "median_rank": round(float(np.median(rk)), 2),
            }
        for mname, qlist in multi_seed_methods.items():
            r1s, r5s, mrrs, rks = [], [], [], []
            for qu in qlist:
                r1, r5, mrr, rk = _eval_query_vecs_on_pool(qu, plist)
                r1s.append(r1)
                r5s.append(r5)
                mrrs.append(mrr)
                rks.append(rk)
            r1_m = np.mean(r1s, axis=0)
            r5_m = np.mean(r5s, axis=0)
            mrr_m = np.mean(mrrs, axis=0)
            rk_m = np.mean(rks, axis=0)
            r1_store[mname] = r1_m
            mrr_store[mname] = mrr_m
            rk_store[mname] = rk_m
            p_out["methods"][mname] = {
                "r1_pct": _ep_clustered_bootstrap(r1_m, ep_q, seed=seed + 35),
                "r5_pct": _ep_clustered_bootstrap(r5_m, ep_q, seed=seed + 36),
                "mrr": _ep_clustered_bootstrap(mrr_m, ep_q, seed=seed + 37),
                "median_rank": round(float(np.median(rk_m)), 2),
            }

        # Paired bootstrap gains (Analogy vs kNN, Analogy vs Shuffled, Analogy vs Time-Shuf, Oracle vs kNN)
        p_out["paired_gains"] = {
            "analogy_minus_knn_r1": _ep_clustered_bootstrap(r1_store["analogy_add"] - r1_store["cos_knn_B1"], ep_q, seed=seed + 40),
            "analogy_minus_knn_mrr": _ep_clustered_bootstrap(mrr_store["analogy_add"] - mrr_store["cos_knn_B1"], ep_q, seed=seed + 41),
            "analogy_minus_shuf_r1": _ep_clustered_bootstrap(r1_store["analogy_add"] - r1_store["shuffled_delta"], ep_q, seed=seed + 42),
            "analogy_minus_shuf_mrr": _ep_clustered_bootstrap(mrr_store["analogy_add"] - mrr_store["shuffled_delta"], ep_q, seed=seed + 43),
            "analogy_minus_tshuf_r1": _ep_clustered_bootstrap(r1_store["analogy_add"] - r1_store["same_time_shuf_delta"], ep_q, seed=seed + 44),
            "oracle_minus_knn_r1": _ep_clustered_bootstrap(r1_store["oracle_phys_analogy"] - r1_store["cos_knn_B1"], ep_q, seed=seed + 45),
            "oracle_minus_shuf_r1": _ep_clustered_bootstrap(r1_store["oracle_phys_analogy"] - r1_store["shuffled_delta"], ep_q, seed=seed + 46),
        }

        # Stratifications: Active Stage-Change vs Same-Stage, and Cross-Object (Chain)
        slices: Dict[str, Any] = {}
        for sname, smask in (("stage_changed", sc_chg == 1), ("same_stage", sc_chg == 0), ("cross_object", xobj == 1)):
            if int(smask.sum()) >= 20:
                slices[sname] = {
                    "n": int(smask.sum()),
                    "cos_knn_B1_r1": round(float(r1_store["cos_knn_B1"][smask].mean()), 2),
                    "analogy_add_r1": round(float(r1_store["analogy_add"][smask].mean()), 2),
                    "shuffled_delta_r1": round(float(r1_store["shuffled_delta"][smask].mean()), 2),
                    "oracle_r1": round(float(r1_store["oracle_phys_analogy"][smask].mean()), 2),
                    "direct_A2_r1": round(float(r1_store["direct_A2"][smask].mean()), 2),
                    "gain_vs_knn_r1": _ep_clustered_bootstrap(
                        (r1_store["analogy_add"] - r1_store["cos_knn_B1"])[smask], ep_q[smask], seed=seed + 50
                    ),
                    "gain_vs_shuf_r1": _ep_clustered_bootstrap(
                        (r1_store["analogy_add"] - r1_store["shuffled_delta"])[smask], ep_q[smask], seed=seed + 51
                    ),
                }
        p_out["slices"] = slices
        pool_results[pname] = p_out
        if pname == "same_episode":
            per_query_cache = {
                "rk_knn": rk_store["cos_knn_B1"],
                "rk_an": rk_store["analogy_add"],
                "rk_sh": rk_store["shuffled_delta"],
                "rk_ora": rk_store["oracle_phys_analogy"],
                "delta_cos": delta_cos_matched,
                "res_ratio": res_ratio_add,
            }

    # Symmetric Past (-16) vs Future (+16) 2AFC (exact equidistant temporal control for consec_16f!)
    sym_past_res: Optional[Dict[str, Any]] = None
    if eval_symmetric_past:
        prev_arr = bank["prev_idx"]
        has_prev = np.array([prev_arr[r["b1"]] >= 0 for r in records], dtype=bool)
        if int(has_prev.sum()) >= 20:
            hp_idx = np.flatnonzero(has_prev)
            b0_t = torch.tensor([int(prev_arr[records[i]["b1"]]) for i in hp_idx], device=dev, dtype=torch.long)
            b2_t = b2[hp_idx]
            u_b0, u_b2 = Zu[b0_t], Zu[b2_t]
            sym_past_res = {"n_with_prev": int(len(hp_idx)), "beat_past_W0_pct": {}}
            for mname, qu in single_methods.items():
                qh = qu[hp_idx]
                win = ((qh * u_b2).sum(dim=-1) > (qh * u_b0).sum(dim=-1)).float().cpu().numpy() * 100.0
                sym_past_res["beat_past_W0_pct"][mname] = _ep_clustered_bootstrap(win, ep_q[hp_idx], seed=seed + 60)
            for mname, qlist in multi_seed_methods.items():
                wins = [
                    ((qu[hp_idx] * u_b2).sum(dim=-1) > (qu[hp_idx] * u_b0).sum(dim=-1)).float().cpu().numpy() * 100.0
                    for qu in qlist
                ]
                sym_past_res["beat_past_W0_pct"][mname] = _ep_clustered_bootstrap(
                    np.mean(wins, axis=0), ep_q[hp_idx], seed=seed + 65
                )

    return {
        "n_queries": Q,
        "geometry": geometry,
        "pools": pool_results,
        "symmetric_past_2afc": sym_past_res,
        "_per_query_same_ep": per_query_cache,
    }


def _extract_case_studies(
    records: List[Dict[str, Any]],
    pq: Dict[str, np.ndarray],
    samples_meta: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    if not records or not pq:
        return {"success": [], "failure": []}
    rk_knn = pq["rk_knn"]
    rk_an = pq["rk_an"]
    rk_sh = pq["rk_sh"]
    dcos = pq["delta_cos"]
    rrat = pq["res_ratio"]

    def _fmt(i: int) -> Dict[str, Any]:
        r = records[i]
        m_a1, m_a2 = samples_meta[r["a1"]], samples_meta[r["a2"]]
        m_b1, m_b2 = samples_meta[r["b1"]], samples_meta[r["b2"]]
        return {
            "A_scene": m_a1["scene"],
            "A_task": m_a1["task"],
            "A_obj": m_a1["obj_cat"],
            "B_scene": m_b1["scene"],
            "B_task": m_b1["task"],
            "B_obj": m_b1["obj_cat"],
            "transition": f"{STAGE_NAMES[r['sig'][0]]} -> {STAGE_NAMES[r['sig'][1]]}",
            "phys_score": round(r["phys_score"], 3),
            "dv_phys_cos": round(r["dv_phys_cos"], 3),
            "latent_delta_cos": round(float(dcos[i]), 4),
            "eucl_res_ratio": round(float(rrat[i]), 3),
            "rank_knn": round(float(rk_knn[i]), 1),
            "rank_analogy": round(float(rk_an[i]), 1),
            "rank_shuf": round(float(rk_sh[i]), 1),
        }

    # Best analogy wins: analogy rank=1 while knn rank >= 3, sorted by largest gain
    gain = rk_knn - rk_an
    succ_idx = [i for i in np.argsort(-gain) if rk_an[i] <= 1.0 and rk_knn[i] >= 2.0][:5]
    if len(succ_idx) < 5:
        succ_idx = list(np.argsort(-gain)[:5])
    # Worst analogy failures: knn rank <= 2 while analogy drops badly (or high physical score yet rank_an bad)
    fail_idx = list(np.argsort(gain)[:5])
    return {
        "success": [_fmt(int(i)) for i in succ_idx],
        "failure": [_fmt(int(i)) for i in fail_idx],
    }


def _eval_cross_dataset_transfer(
    Z: torch.Tensor,
    bank: Dict[str, np.ndarray],
    src_ds: int,
    tgt_ds: int,
    seed: int = 39280,
) -> Dict[str, Any]:
    """Cross-dataset analogy transfer: take delta Δz_A from `src_ds` (e.g. Chain) and apply to `tgt_ds` (e.g. Combo)!"""
    rng = np.random.default_rng(seed + src_ds * 10 + tgt_ds)
    dev = Z.device
    Zf = Z.float()
    Zu = F.normalize(Zf, dim=-1, eps=1e-6)
    next_idx = bank["next_idx"]
    is_static = bank["is_static"]

    def _get_trans(d: int) -> Tuple[np.ndarray, np.ndarray]:
        w1 = np.flatnonzero((bank["ds_id"] == d) & (next_idx >= 0))
        w2 = next_idx[w1]
        act = ~((is_static[w1] == 1) & (is_static[w2] == 1))
        return w1[act], w2[act]

    a1_all, a2_all = _get_trans(src_ds)
    b1_all, b2_all = _get_trans(tgt_ds)

    ua_c, _ = _safe_unit(bank["dpos_seq"][a1_all].reshape(len(a1_all), -1), 1e-3)
    ua_f, _ = _safe_unit(bank["dpos_seq"][a2_all].reshape(len(a2_all), -1), 1e-3)
    ua_dv, _ = _safe_unit(bank["dpos_net"][a2_all] - bank["dpos_net"][a1_all], 1e-3)

    ub_c, _ = _safe_unit(bank["dpos_seq"][b1_all].reshape(len(b1_all), -1), 1e-3)
    ub_f, _ = _safe_unit(bank["dpos_seq"][b2_all].reshape(len(b2_all), -1), 1e-3)
    ub_dv, _ = _safe_unit(bank["dpos_net"][b2_all] - bank["dpos_net"][b1_all], 1e-3)

    # Match transitions across datasets by identical (stage1, stage2, grip1, grip2) + trajectory sim
    src_by_sig: Dict[Tuple[int, int, int, int], List[int]] = defaultdict(list)
    for i in range(len(a1_all)):
        sig = (
            int(bank["manip_stage"][a1_all[i]]),
            int(bank["manip_stage"][a2_all[i]]),
            int(bank["grip_bin"][a1_all[i]]),
            int(bank["grip_bin"][a2_all[i]]),
        )
        src_by_sig[sig].append(i)

    ep_to_w: Dict[int, np.ndarray] = {}
    tgt_all_w = np.flatnonzero(bank["ds_id"] == tgt_ds)
    for ge in np.unique(bank["global_ep_id"][tgt_all_w]):
        ep_to_w[int(ge)] = tgt_all_w[bank["global_ep_id"][tgt_all_w] == ge]

    quads = []
    for j in range(len(b1_all)):
        sig = (
            int(bank["manip_stage"][b1_all[j]]),
            int(bank["manip_stage"][b2_all[j]]),
            int(bank["grip_bin"][b1_all[j]]),
            int(bank["grip_bin"][b2_all[j]]),
        )
        if sig not in src_by_sig:
            continue
        cands = np.array(src_by_sig[sig], dtype=np.int64)
        sc = ua_c[cands] @ ub_c[j]
        sf = ua_f[cands] @ ub_f[j]
        sdv = ua_dv[cands] @ ub_dv[j]
        ok = (sc > 0.45) & (sf > 0.45) & (sdv > 0.35)
        if not np.any(ok):
            continue
        ok_c = cands[ok]
        pick = int(rng.choice(ok_c))
        quads.append((int(a1_all[pick]), int(a2_all[pick]), int(b1_all[j]), int(b2_all[j])))

    if len(quads) > 400:
        rng.shuffle(quads)
        quads = quads[:400]
    if len(quads) < 20:
        return {"n_queries": len(quads)}

    Q = len(quads)
    a1 = torch.tensor([q[0] for q in quads], device=dev)
    a2 = torch.tensor([q[1] for q in quads], device=dev)
    b1 = torch.tensor([q[2] for q in quads], device=dev)
    b2 = torch.tensor([q[3] for q in quads], device=dev)
    ep_q = np.array([bank["global_ep_id"][q[2]] for q in quads], dtype=np.int64)

    dz_a = Zf[a2] - Zf[a1]
    dz_b = Zf[b2] - Zf[b1]
    dcos = (F.normalize(dz_a, dim=-1, eps=1e-6) * F.normalize(dz_b, dim=-1, eps=1e-6)).sum(dim=-1).cpu().numpy()
    perm = torch.roll(torch.arange(Q, device=dev), shifts=17)
    dcos_sh = (F.normalize(dz_a[perm], dim=-1, eps=1e-6) * F.normalize(dz_b, dim=-1, eps=1e-6)).sum(dim=-1).cpu().numpy()

    q_knn = Zu[b1]
    q_an = F.normalize(Zf[b1] + dz_a, dim=-1, eps=1e-6)
    q_sh = F.normalize(Zf[b1] + dz_a[perm], dim=-1, eps=1e-6)

    r1_k, r1_a, r1_s = np.zeros(Q), np.zeros(Q), np.zeros(Q)
    mrr_k, mrr_a, mrr_s = np.zeros(Q), np.zeros(Q), np.zeros(Q)
    for qi, (_, _, qb1, qb2) in enumerate(quads):
        b_ep = int(bank["global_ep_id"][qb1])
        ep_w = [int(w) for w in ep_to_w[b_ep] if int(w) not in (qb1, qb2)]
        p_t = torch.tensor([qb2] + ep_w, device=dev)
        Pu = Zu[p_t]
        for qv, r1_arr, mrr_arr in ((q_knn[qi], r1_k, mrr_k), (q_an[qi], r1_a, mrr_a), (q_sh[qi], r1_s, mrr_s)):
            sc = Pu @ qv
            rk = float((sc > sc[0]).sum().item()) + 1.0
            r1_arr[qi] = 100.0 if rk <= 1.0 else 0.0
            mrr_arr[qi] = 1.0 / rk

    return {
        "n_queries": Q,
        "delta_cos_same": _ep_clustered_bootstrap(dcos, ep_q, seed=seed),
        "delta_cos_shuf": _ep_clustered_bootstrap(dcos_sh, ep_q, seed=seed + 1),
        "same_ep_cos_knn_r1": _ep_clustered_bootstrap(r1_k, ep_q, seed=seed + 2),
        "same_ep_analogy_r1": _ep_clustered_bootstrap(r1_a, ep_q, seed=seed + 3),
        "same_ep_shuf_r1": _ep_clustered_bootstrap(r1_s, ep_q, seed=seed + 4),
        "same_ep_analogy_mrr": _ep_clustered_bootstrap(mrr_a, ep_q, seed=seed + 5),
        "gain_vs_knn_r1": _ep_clustered_bootstrap(r1_a - r1_k, ep_q, seed=seed + 6),
        "gain_vs_shuf_r1": _ep_clustered_bootstrap(r1_a - r1_s, ep_q, seed=seed + 7),
    }


def run_exp_b_for_model(model_key: str, device: torch.device) -> Dict[str, Any]:
    t0 = time.monotonic()
    ensure_dirs()
    spec = MODEL_SPECS[model_key]
    ckpt_path = Path(str(spec["ckpt"]))
    assert ckpt_path.is_file(), f"Missing checkpoint: {ckpt_path}"

    bank = dict(np.load(EVAL_BANK_NPZ, allow_pickle=False))
    clips = np.load(EVAL_CLIPS_NPZ, allow_pickle=False)["clips"]
    meta = json.loads(EVAL_META_JSON.read_text())
    samples_meta = meta["samples"]

    fm, pl = load_e38_model(ckpt_path, str(spec["e38_variant"]), device)
    enc = encode_eval_bank(fm, clips, device)
    Z_raw = enc["Z_raw"]
    C0 = enc["C0"]
    D_a05 = enc["D_a05"]
    V_clip = torch.from_numpy(bank["v_both_mean"]).to(device=device, dtype=torch.float32)

    out: Dict[str, Any] = {
        "model_key": model_key,
        "label": str(spec["label"]),
        "ckpt": str(ckpt_path),
        "step": int(pl.get("step", -1)),
        "datasets": {},
        "cross_dataset_transfer": {},
    }

    for ds_idx, ds_name in enumerate(DATASET_NAMES):
        pack_consec = build_consec_quadruples_for_ds(bank, ds_idx, max_queries=800)
        pools_consec = build_candidate_pools(bank, ds_idx, pack_consec["records"], seed=EXP_B_SEED + 900)

        pack_nonadj = build_nonadj_cross_stage_quadruples_for_ds(bank, ds_idx, max_queries=800)
        pools_nonadj = build_candidate_pools(bank, ds_idx, pack_nonadj["records"], seed=EXP_B_SEED + 1900)

        ds_out: Dict[str, Any] = {"consec_16f": {}, "cross_stage_nonadj": {}}
        for rname, Zt, C0_in in (("raw", Z_raw, C0), ("dyn", D_a05, C0), ("raw_clip", V_clip, None)):
            res_c = _score_queries_on_pools(Zt, C0_in, bank, pack_consec, pools_consec, eval_symmetric_past=True)
            pq_c = res_c.pop("_per_query_same_ep", {})
            if rname in ("raw", "dyn"):
                res_c["case_studies"] = _extract_case_studies(pack_consec["records"], pq_c, samples_meta)
            ds_out["consec_16f"][rname] = res_c

            res_n = _score_queries_on_pools(Zt, C0_in, bank, pack_nonadj, pools_nonadj, eval_symmetric_past=False)
            pq_n = res_n.pop("_per_query_same_ep", {})
            if rname in ("raw", "dyn"):
                res_n["case_studies"] = _extract_case_studies(pack_nonadj["records"], pq_n, samples_meta)
            ds_out["cross_stage_nonadj"][rname] = res_n

        out["datasets"][ds_name] = ds_out

    # Cross-dataset transfer checks: Chain -> Combo, Combo -> Chain, Chain -> RLBench
    for rname, Zt in (("raw", Z_raw), ("dyn", D_a05)):
        out["cross_dataset_transfer"][rname] = {
            "chain_to_combo": _eval_cross_dataset_transfer(Zt, bank, 0, 1),
            "combo_to_chain": _eval_cross_dataset_transfer(Zt, bank, 1, 0),
            "chain_to_rlbench": _eval_cross_dataset_transfer(Zt, bank, 0, 2),
        }

    out["elapsed_sec"] = round(time.monotonic() - t0, 1)
    out_p = EXP_B_DIR / f"exp_b_{model_key}.json"
    atomic_write_json(out, out_p)

    # Concise console summary
    lines = [f"[ExpB:{model_key}] ({out['elapsed_sec']}s) Cross-Scene Behavior Analogy Summary:"]
    for ds_name in DATASET_NAMES:
        for reg in ("consec_16f", "cross_stage_nonadj"):
            for rname in ("raw", "dyn"):
                d = out["datasets"][ds_name][reg][rname]
                g = d["geometry"]
                se = d["pools"]["same_episode"]["methods"]
                ss = d["pools"]["same_scene_64"]["methods"]
                lines.append(
                    f"  {ds_name:7s} {reg:18s} {rname:3s} (Q={d['n_queries']}): "
                    f"Δcos={g['delta_cos_matched']['mean']:+.3f} (shuf={g['delta_cos_shuf']['mean']:+.3f}, "
                    f"res={g['eucl_residual_ratio_matched']['mean']:.3f}) | "
                    f"SameEp R@1 kNN/An/Sh/Ora/A2={se['cos_knn_B1']['r1_pct']['mean']:.1f}/"
                    f"{se['analogy_add']['r1_pct']['mean']:.1f}/{se['shuffled_delta']['r1_pct']['mean']:.1f}/"
                    f"{se['oracle_phys_analogy']['r1_pct']['mean']:.1f}/{se['direct_A2']['r1_pct']['mean']:.1f}% | "
                    f"SameSc64 kNN/An/Sh={ss['cos_knn_B1']['r1_pct']['mean']:.1f}/"
                    f"{ss['analogy_add']['r1_pct']['mean']:.1f}/{ss['shuffled_delta']['r1_pct']['mean']:.1f}%"
                )
    print("\n".join(lines), flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=str, required=True, choices=tuple(MODEL_SPECS.keys()))
    args = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_exp_b_for_model(args.model, dev)


if __name__ == "__main__":
    main()
