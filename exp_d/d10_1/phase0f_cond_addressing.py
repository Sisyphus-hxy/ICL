#!/usr/bin/env python3
"""Phase 0F: Conditional Reuse & Same-Background Demonstration Addressing Audit.

Compares frozen D3 (`d3_cell_reuse`), D10-A (`d10_diff`), and D10-B (`d10_relational`)
downstream policies on BOTH Combination Val and Goal Chain Val using the exact same
fixed real-time Val queries (`n_val = 1024`), exact same fixed DDIM noise (`seed = 12345`),
and ZERO parameter modifications or test-set usage.

Constructs all 8 required demonstration conditions under TWO strictly controlled protocols:
  Protocol A — Full-Demo + Exact-Count Position-Preserved Masked Sibling:
    1. C1_correct_full:          Correct full demo (`cross_a`: same task, diff ep)
    2. C2_correct_stage_masked:  Exact `K_m` correct-stage chunks from `cross_a` (orig pos)
    3. C3_wrong_stage_masked:    Exact `K_m` wrong-stage sibling chunks from SAME `cross_a` (orig pos)
    4. C4_simbg_difftarget_full: Similar/identical BG, different target demo
    5. C5_sameop_diffscene_full: Same operation/target, different scene demo
    6. C6_diffexec_full:         Same target/task, maximally different local execution demo
       (+ C6_nearexec_full:      Same target/task, most similar local execution demo)
    7. C7_random_full:           Random different-task, different-scene demo
    8. C8_nodemo:                No demonstration (`z_ref = 0`)

  Protocol B — Strictly Candidate-, Token-, Position-, & Scale-Matched K=2 Pool (64 tokens):
    Every condition feeds EXACTLY K=2 chunks (`64` tokens, `chunk_pos_emb[:, :2]`):
      - B_C2_correct_K2, B_C3_wrong_sibling_K2, B_C4_simbg_difftarget_K2,
        B_C5_sameop_diffscene_K2, B_C6_diffexec_K2, B_C6_nearexec_K2, B_C7_random_K2
      - B_C23_sibling_choice_sym: [1 correct-stage chunk, 1 wrong-stage sibling chunk] from SAME
        trajectory/BG, order-counterbalanced `[pos, neg]` & `[neg, pos]` to eliminate pos bias!
      - B_C14_target_choice_sym: [1 correct-stage C1 chunk, 1 stage-matched C4 SimBG-DiffTarget
        chunk], order-counterbalanced `[C1, C4]` & `[C4, C1]`!
      - Plus RMS-scale-matched verification (`B_C3_wrong_sibling_K2_rms`, `B_C4_simbg_K2_rms`,
        `B_C5_sameop_K2_rms`) equalizing per-sample 768D RMS norm to `B_C2_correct_K2`.

Reports Correct Demo Gain, Same-Trajectory Sibling Discrimination (action & Reader attention),
Cross-Scene Operation Reuse Gain, Local Execution Sensitivity (C6_far vs C6_near),
Counterfactual Demo Following (attraction toward C4's own GT action), Reader stage/target
attention metrics, per-stage MSE10, and episode-clustered 95% bootstrap CIs.
"""

from __future__ import annotations

import collections
import math
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from exp_d.d0_2_slim4x4.train import _action_metrics
from exp_d.d2 import ACTION_DIM_10D, ACTION_HORIZON, CTX_DIM, DEFAULT_SEED
from exp_d.d2.downstream_bank import D2FrozenChunkS5Bank
from exp_d.d2.policy import load_d2_policy_from_ckpt
from exp_d.d6_2 import D62_GT_DIR
from exp_d.d10.phase0_diag import D8_VAL_GT_PKL
from exp_d.d10_1 import D101_P0F_DIR, MODELS, ensure_dirs
from exp_d.d10_1.phase0e_policy_interv import _load_stage_and_goal_gt, forward_policy_kv_split


def _cluster_boot_diff(a: np.ndarray, b: np.ndarray, clusters: np.ndarray, n_boot: int = 1000, seed: int = 10601) -> Dict[str, float]:
    """Episode-clustered bootstrap 95% CI for mean(a - b)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    uniq, inv = np.unique(clusters, return_inverse=True)
    n_c = len(uniq)
    c_sums = np.bincount(inv, weights=diff, minlength=n_c)
    c_cnts = np.bincount(inv, minlength=n_c).astype(np.float64)
    pt = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    boot_means = c_sums[idx].sum(axis=1) / np.maximum(c_cnts[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {"mean": round(pt, 5), "ci95": [round(float(lo), 5), round(float(hi), 5)]}


def _parse_combo_task(task: str) -> Tuple[str, str, str, bool]:
    parts = task.split("_and_place_it_")
    src = parts[0]
    goal_exact = parts[1] if len(parts) > 1 else ""
    is_bib = goal_exact.startswith("in_the_black_bowl_")
    goal_norm = re.sub(r"_\d+$", "", goal_exact)
    goal_loc = goal_norm[len("in_the_black_bowl_"):] if goal_norm.startswith("in_the_black_bowl_") else goal_norm
    return src, goal_exact, goal_loc, is_bib


def _parse_chain_task(task: str) -> Tuple[str, str, str]:
    """Returns (split_group, base_name_no_num, step_parts_list_key)."""
    sg, rest = task.split("/", 1) if "/" in task else ("", task)
    base_no_num = re.sub(r"_\d+$", "", rest)
    return sg, rest, base_no_num


def _load_rich_metadata(benchmark: str, bank: D2FrozenChunkS5Bank) -> Dict[int, Dict[str, Any]]:
    """Build per-Val-episode metadata needed to select C4, C5, C6_far, C6_near, C7 deterministically."""
    ep_base = bank.ep_id_base
    meta: Dict[int, Dict[str, Any]] = {}
    if benchmark == "combination":
        with open(D62_GT_DIR / "combo_fine_gt_aug.pkl", "rb") as f:
            cg = pickle.load(f)
        # Collect raw kinematic feature matrix to standardize within Val
        raw_feats = {}
        for ep_loc in bank.val_episode_ids:
            gid = ep_base + ep_loc
            e = cg[gid]
            src, goal_exact, goal_loc, is_bib = _parse_combo_task(str(e["task"]))
            vec = np.array(
                [
                    float(e.get("ep_pre_rel_vz_cms", 0.0)),
                    float(e.get("ep_pre_rel_decel_cms", 0.0)),
                    float(e.get("ep_rel_dz_cm", 0.0)),
                    float(e.get("ep_carry_peak_dz_cm", 0.0)),
                    float(e.get("ep_t_rel_after_grasp_s", 0.0)),
                ],
                dtype=np.float64,
            )
            vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
            raw_feats[ep_loc] = vec
            meta[ep_loc] = {
                "task": str(e["task"]),
                "src": src,
                "goal_exact": goal_exact,
                "goal_norm": re.sub(r"_\d+$", "", goal_exact),
                "goal_loc": goal_loc,
                "is_bib": is_bib,
                "M": int(e["M"]),
            }
        mat = np.stack([raw_feats[e] for e in bank.val_episode_ids], axis=0)
        mu = mat.mean(axis=0)
        sd = np.maximum(mat.std(axis=0), 1e-6)
        for ep_loc in bank.val_episode_ids:
            meta[ep_loc]["exec_z"] = (raw_feats[ep_loc] - mu) / sd
    else:
        with open(D8_VAL_GT_PKL, "rb") as f:
            d8 = pickle.load(f)
        ch = d8["benchmarks"]["chain"]["episodes"]
        raw_feats = {}
        for ep_loc in bank.val_episode_ids:
            gid = ep_base + ep_loc
            e = ch[gid]
            sg, rest, base_no_num = _parse_chain_task(str(e["task"]))
            # Split chain into step1 / step2 if applicable
            if "_and_then_" in rest:
                s1, s2 = rest.split("_and_then_", 1)
            elif "_and_" in rest:
                s1, s2 = rest.split("_and_", 1)
            else:
                s1, s2 = base_no_num, base_no_num
            s4_obj = list(e.get("s4_obj_cat", []))
            ee_p = np.asarray(e.get("ee_pos_20hz", np.zeros((16, 3))), dtype=np.float64)
            ee_v = np.asarray(e.get("ee_vel_20hz", np.zeros((16, 3))), dtype=np.float64)
            spd = np.linalg.norm(ee_v, axis=-1) if ee_v.ndim == 2 and len(ee_v) > 0 else np.zeros(1)
            vec = np.array(
                [
                    float(e["s4_len"]),
                    float(spd.mean()),
                    float(np.percentile(spd, 90)) if len(spd) else 0.0,
                    float(ee_p[:, 2].max() - ee_p[:, 2].min()) if ee_p.ndim == 2 and len(ee_p) else 0.0,
                    float(np.abs(ee_v[:, 2]).mean()) if ee_v.ndim == 2 and len(ee_v) else 0.0,
                ],
                dtype=np.float64,
            )
            vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
            raw_feats[ep_loc] = vec
            meta[ep_loc] = {
                "task": str(e["task"]),
                "split_group": sg,
                "base_no_num": base_no_num,
                "step1": re.sub(r"_\d+$", "", s1),
                "step2": re.sub(r"_\d+$", "", s2),
                "layout": int(e["layout"]),
                "s4_obj_cat": s4_obj,
                "s4_len": int(e["s4_len"]),
                "M": (int(e["s4_len"]) + 3) // 4,
            }
        mat = np.stack([raw_feats[e] for e in bank.val_episode_ids], axis=0)
        mu = mat.mean(axis=0)
        sd = np.maximum(mat.std(axis=0), 1e-6)
        for ep_loc in bank.val_episode_ids:
            meta[ep_loc]["exec_z"] = (raw_feats[ep_loc] - mu) / sd
    return meta


def _build_condition_episode_indices(
    benchmark: str,
    bank: D2FrozenChunkS5Bank,
    ep_gt: Dict[int, Dict[str, Any]],
    meta: Dict[int, Dict[str, Any]],
    q_eps: np.ndarray,
    q_ks: np.ndarray,
    d_cross_eps: np.ndarray,
    d_wrong_eps: np.ndarray,
) -> Dict[str, Any]:
    """Deterministically build episode indices for C4, C5, C6_far, C6_near, C7, plus coverage stats.

    Identical episode selections are reused across D3, D10-A, and D10-B!
    """
    N = len(q_eps)
    val_eps = list(bank.val_episode_ids)
    rng = np.random.default_rng(10600)

    by_task = collections.defaultdict(list)
    for e in val_eps:
        by_task[meta[e]["task"]].append(e)

    d_c4 = np.zeros(N, dtype=np.int64)
    d_c5 = np.zeros(N, dtype=np.int64)
    d_c6_far = np.zeros(N, dtype=np.int64)
    d_c6_near = np.zeros(N, dtype=np.int64)
    d_c7 = d_wrong_eps.astype(np.int64).copy()

    c4_exact_hit = np.zeros(N, dtype=bool)
    c5_exact_hit = np.zeros(N, dtype=bool)
    c6_dist_far = np.zeros(N, dtype=np.float64)
    c6_dist_near = np.zeros(N, dtype=np.float64)

    if benchmark == "combination":
        by_src = collections.defaultdict(list)
        by_goal_exact = collections.defaultdict(list)
        by_goal_norm = collections.defaultdict(list)
        by_goal_loc = collections.defaultdict(list)
        for e in val_eps:
            m = meta[e]
            by_src[m["src"]].append(e)
            by_goal_exact[m["goal_exact"]].append(e)
            by_goal_norm[m["goal_norm"]].append(e)
            by_goal_loc[m["goal_loc"]].append(e)

        for i in range(N):
            qe = int(q_eps[i])
            mq = meta[qe]
            # C4: Similar BG (same src_loc), different target (diff goal_loc, diff task)
            cand4 = [e for e in by_src[mq["src"]] if meta[e]["goal_loc"] != mq["goal_loc"] and e != qe]
            if not cand4:
                cand4 = [e for e in by_src[mq["src"]] if meta[e]["task"] != mq["task"] and e != qe]
            if cand4:
                d_c4[i] = int(cand4[rng.integers(0, len(cand4))])
                c4_exact_hit[i] = True
            else:
                d_c4[i] = int(d_c7[i])

            # C5: Same operation / target (same goal_exact or goal_norm), different scene/source (diff src)
            cand5 = [e for e in by_goal_exact[mq["goal_exact"]] if meta[e]["src"] != mq["src"] and e != qe]
            if not cand5:
                cand5 = [e for e in by_goal_norm[mq["goal_norm"]] if meta[e]["src"] != mq["src"] and e != qe]
            if not cand5:
                cand5 = [e for e in by_goal_loc[mq["goal_loc"]] if meta[e]["src"] != mq["src"] and e != qe]
            if cand5:
                d_c5[i] = int(cand5[rng.integers(0, len(cand5))])
                c5_exact_hit[i] = True
            else:
                d_c5[i] = int(d_cross_eps[i])

            # C6: Same task, maximally vs minimally different local execution style
            peers = [e for e in by_task[mq["task"]] if e != qe]
            dists = [float(np.linalg.norm(meta[e]["exec_z"] - mq["exec_z"])) for e in peers]
            order = np.argsort(dists)
            d_c6_near[i] = int(peers[order[0]])
            d_c6_far[i] = int(peers[order[-1]])
            c6_dist_near[i] = dists[order[0]]
            c6_dist_far[i] = dists[order[-1]]

            # Ensure C7 is strictly different task, different src, different goal_loc when possible
            if meta[int(d_c7[i])]["src"] == mq["src"] or meta[int(d_c7[i])]["goal_loc"] == mq["goal_loc"]:
                cand7 = [
                    e for e in val_eps
                    if meta[e]["task"] != mq["task"]
                    and meta[e]["src"] != mq["src"]
                    and meta[e]["goal_loc"] != mq["goal_loc"]
                ]
                if cand7:
                    d_c7[i] = int(cand7[rng.integers(0, len(cand7))])
    else:
        by_layout = collections.defaultdict(list)
        by_base = collections.defaultdict(list)
        by_s1 = collections.defaultdict(list)
        by_s2 = collections.defaultdict(list)
        by_obj = collections.defaultdict(list)
        for e in val_eps:
            m = meta[e]
            by_layout[m["layout"]].append(e)
            by_base[m["base_no_num"]].append(e)
            by_s1[m["step1"]].append(e)
            by_s2[m["step2"]].append(e)
            for oc in set(m["s4_obj_cat"]):
                by_obj[oc].append(e)

        for i in range(N):
            qe = int(q_eps[i])
            qk = int(q_ks[i])
            mq = meta[qe]
            # C4: Exact SAME layout (identical BG scene!), different task!
            cand4 = [e for e in by_layout[mq["layout"]] if meta[e]["task"] != mq["task"] and e != qe]
            if cand4:
                d_c4[i] = int(cand4[rng.integers(0, len(cand4))])
                c4_exact_hit[i] = True
            else:
                d_c4[i] = int(d_c7[i])

            # C5: Same atomic operation, different scene (different task & different layout)
            frac_t = qk / max(mq["s4_len"] - 1, 1)
            cand5 = [
                e for e in by_base[mq["base_no_num"]]
                if meta[e]["task"] != mq["task"] and meta[e]["layout"] != mq["layout"]
            ]
            if not cand5:
                step_key = mq["step1"] if frac_t < 0.5 else mq["step2"]
                pool = by_s1[step_key] if frac_t < 0.5 else by_s2[step_key]
                cand5 = [e for e in pool if meta[e]["task"] != mq["task"] and meta[e]["layout"] != mq["layout"]]
            if not cand5:
                # Fallback: same active manipulated object category in a different task & layout
                oc = mq["s4_obj_cat"][min(qk, len(mq["s4_obj_cat"]) - 1)] if mq["s4_obj_cat"] else ""
                cand5 = [e for e in by_obj.get(oc, []) if meta[e]["task"] != mq["task"] and meta[e]["layout"] != mq["layout"]]
            if cand5:
                d_c5[i] = int(cand5[rng.integers(0, len(cand5))])
                c5_exact_hit[i] = True
            else:
                d_c5[i] = int(d_cross_eps[i])

            # C6: Same task, maximally vs minimally different local execution style
            peers = [e for e in by_task[mq["task"]] if e != qe]
            dists = [float(np.linalg.norm(meta[e]["exec_z"] - mq["exec_z"])) for e in peers]
            order = np.argsort(dists)
            d_c6_near[i] = int(peers[order[0]])
            d_c6_far[i] = int(peers[order[-1]])
            c6_dist_near[i] = dists[order[0]]
            c6_dist_far[i] = dists[order[-1]]

            # Ensure C7 has strictly different task AND different layout
            if meta[int(d_c7[i])]["layout"] == mq["layout"] or meta[int(d_c7[i])]["task"] == mq["task"]:
                cand7 = [
                    e for e in val_eps
                    if meta[e]["task"] != mq["task"] and meta[e]["layout"] != mq["layout"]
                ]
                if cand7:
                    d_c7[i] = int(cand7[rng.integers(0, len(cand7))])

    return {
        "d_c4": d_c4,
        "d_c5": d_c5,
        "d_c6_far": d_c6_far,
        "d_c6_near": d_c6_near,
        "d_c7": d_c7,
        "coverage": {
            "c4_exact_frac": round(float(c4_exact_hit.mean()), 4),
            "c5_exact_frac": round(float(c5_exact_hit.mean()), 4),
            "c6_exec_z_dist_far_mean": round(float(c6_dist_far.mean()), 4),
            "c6_exec_z_dist_near_mean": round(float(c6_dist_near.mean()), 4),
        },
    }


def _pick_chunk_indices_for_query(
    chunk_stages: np.ndarray,
    q_stage: int,
    q_rel_pos: float,
    want_same: bool,
    k_need: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, bool]:
    """Select `k_need` chunk indices matching (or mismatching) `q_stage`."""
    M = len(chunk_stages)
    if want_same:
        pool = np.where(chunk_stages == q_stage)[0]
    else:
        pool = np.where(chunk_stages != q_stage)[0]

    has_exact = len(pool) > 0
    if not has_exact:
        # Fallback: nearest (if want_same) or farthest (if not want_same) chunk by relative progress
        target_m = int(round(q_rel_pos * max(M - 1, 0)))
        if want_same:
            pool = np.array([min(max(target_m, 0), M - 1)], dtype=np.int64)
        else:
            far_m = 0 if target_m >= M // 2 else M - 1
            pool = np.array([far_m], dtype=np.int64)

    if len(pool) >= k_need:
        # Sort by closeness to q_rel_pos (for same) or stage distance (for wrong) to be deterministic
        if want_same:
            target_m = q_rel_pos * max(M - 1, 1)
            ord_p = np.argsort(np.abs(pool - target_m))
            chosen = np.sort(pool[ord_p[:k_need]])
        else:
            # Prefer a clearly distinct stage (e.g. |s - q_stage| >= 1, sorted descending by stage distance then random tie-break)
            s_dist = np.abs(chunk_stages[pool] - q_stage)
            jitter = rng.uniform(0.0, 0.25, size=len(pool))
            ord_p = np.argsort(-(s_dist + jitter))
            chosen = np.sort(pool[ord_p[:k_need]])
        return chosen.astype(np.int64), has_exact
    else:
        # Fewer than k_need available: pad by repeating closest valid chunk so token count stays exact!
        reps = [int(pool[min(j, len(pool) - 1)]) for j in range(k_need)]
        return np.array(reps, dtype=np.int64), has_exact


def _gather_counterfactual_gt_actions(
    bank: D2FrozenChunkS5Bank,
    ep_gt: Dict[int, Dict[str, Any]],
    d_c4: np.ndarray,
    q_macro_stage: np.ndarray,
    q_rel_pos: np.ndarray,
) -> np.ndarray:
    """Extract a stage-matched GT 10D action from each C4 counterfactual demo episode for Counterfactual Following."""
    N = len(d_c4)
    out = np.zeros((N, ACTION_HORIZON, ACTION_DIM_10D), dtype=np.float32)
    for i in range(N):
        de = int(d_c4[i])
        st = ep_gt[de]["chunk_stage"]
        same = np.where(st == int(q_macro_stage[i]))[0]
        if len(same) > 0:
            target_m = q_rel_pos[i] * max(len(st) - 1, 1)
            m_pick = int(same[np.argmin(np.abs(same - target_m))])
        else:
            m_pick = min(int(round(q_rel_pos[i] * max(len(st) - 1, 1))), len(st) - 1)
        ep_len_s4 = int(bank.s4_lengths[de].item())
        k_pick = min(m_pick * 4, max(ep_len_s4 - 1, 0))
        a_off = int(bank.action_offsets[de].item())
        len20 = int(bank.ep_lengths_20hz[de].item())
        t20 = k_pick * 4
        steps = np.minimum(t20 + np.arange(ACTION_HORIZON, dtype=np.int64), max(len20 - 1, 0))
        out[i] = bank.actions_10d[a_off + steps].float().cpu().numpy()
    return out


def _eval_model_benchmark(
    model_name: str,
    benchmark: str,
    shared_setup: Dict[str, Any],
    device: torch.device,
    *,
    batch_size: int = 128,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    print(f"\n  --- [Phase 0F] model={model_name} | benchmark={benchmark} ---", flush=True)

    pol_ckpt = MODELS[model_name][f"{'combo' if benchmark == 'combination' else 'chain'}_policy_ckpt"]
    policy, _ = load_d2_policy_from_ckpt(pol_ckpt, device=device)
    policy.eval()

    bank = D2FrozenChunkS5Bank(
        benchmark=benchmark,
        chunk_cache_path=MODELS[model_name]["chunk_cache"],
        device=device,
        seed=DEFAULT_SEED,
    )

    q_eps = shared_setup["q_eps"]
    q_ks = shared_setup["q_ks"]
    d_c1 = shared_setup["d_c1"]
    d_c4 = shared_setup["d_c4"]
    d_c5 = shared_setup["d_c5"]
    d_c6_far = shared_setup["d_c6_far"]
    d_c6_near = shared_setup["d_c6_near"]
    d_c7 = shared_setup["d_c7"]
    q_macro_stage = shared_setup["q_macro_stage"]
    q_fine_stage = shared_setup["q_fine_stage"]
    q_is_trans = shared_setup["q_is_trans"]
    ep_gt = shared_setup["ep_gt"]
    c2_orig_mask = shared_setup["c2_orig_mask"]     # (N, M_c1) bool True=valid
    c3_orig_mask = shared_setup["c3_orig_mask"]     # (N, M_c1) bool True=valid
    k2_idx = shared_setup["k2_idx"]                 # dict cond -> (N, 2) chunk indices
    a_c4_gt = shared_setup["a_c4_gt"]               # (N, 16, 10)
    all_noise = shared_setup["all_noise"].to(device)
    n_use = len(q_eps)

    # Gather full-demo batches
    b_c1 = bank._gather_batch(q_eps, q_ks, d_c1)
    b_c4 = bank._gather_batch(q_eps, q_ks, d_c4)
    b_c5 = bank._gather_batch(q_eps, q_ks, d_c5)
    b_c6f = bank._gather_batch(q_eps, q_ks, d_c6_far)
    b_c6n = bank._gather_batch(q_eps, q_ks, d_c6_near)
    b_c7 = bank._gather_batch(q_eps, q_ks, d_c7)

    obs_4x4 = b_c1["obs_4x4"]
    gt_act = b_c1["actions_10d"].float().cpu().numpy()

    def _run_batched(demo_768: Optional[torch.Tensor], pad_m: Optional[torch.Tensor], *, no_demo: bool = False):
        acts, cw_l, tw_l, sm_l, ent_l = [], [], [], [], []
        for s in range(0, n_use, batch_size):
            e = min(s + batch_size, n_use)
            r = forward_policy_kv_split(
                policy,
                obs_4x4[s:e],
                demo_768[s:e] if demo_768 is not None else None,
                demo_768[s:e] if demo_768 is not None else None,
                pad_m[s:e] if pad_m is not None else None,
                all_noise[s:e],
                no_demo=no_demo,
            )
            acts.append(r["action_10d"].cpu().numpy())
            cw_l.append(r["chunk_w"].cpu().numpy())
            if r["tok_w"] is not None:
                tw_l.append(r["tok_w"].cpu().numpy())
            sm_l.append(r["sink_mass"].cpu().numpy())
            ent_l.append(r["attn_ent"].cpu().numpy())
        return {
            "act": np.concatenate(acts, 0),
            "chunk_w": np.concatenate(cw_l, 0),
            "tok_w": np.concatenate(tw_l, 0) if tw_l else None,
            "sink": np.concatenate(sm_l, 0),
            "ent": np.concatenate(ent_l, 0),
        }

    def _gather_k2_tensor(d_eps: np.ndarray, idx_2: np.ndarray) -> torch.Tensor:
        out_t = torch.empty((n_use, 2, 32, 768), dtype=torch.float32, device=device)
        offs = bank.chunk_offsets[torch.from_numpy(d_eps).to(device)].cpu().numpy()
        flat_idx = np.empty(n_use * 2, dtype=np.int64)
        for i in range(n_use):
            flat_idx[2 * i] = offs[i] + idx_2[i, 0]
            flat_idx[2 * i + 1] = offs[i] + idx_2[i, 1]
        gathered = bank.demo_chunk_latents[torch.from_numpy(flat_idx).to(device)].float()
        out_t.copy_(gathered.view(n_use, 2, 32, 768))
        return out_t

    stage_names = (
        {0: "approach", 1: "grasp", 2: "carry", 3: "descent", 4: "release", 5: "retreat"}
        if benchmark == "combination"
        else {i: f"kin_stage_{i}" for i in range(6)}
    )

    def _demo_stage_and_goal_masks(d_eps: np.ndarray, M_max: int) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        st_arr = np.full((n_use, M_max), -1, dtype=np.int64)
        gm_arr = np.zeros((n_use, M_max, 32), dtype=bool) if benchmark == "combination" else None
        for i in range(n_use):
            dgt = ep_gt[int(d_eps[i])]
            Md = min(len(dgt["chunk_stage"]), M_max)
            st_arr[i, :Md] = dgt["chunk_stage"][:Md]
            if gm_arr is not None:
                gm_arr[i, :Md] = dgt["goal_cell_mask"][:Md]
        return st_arr, gm_arr

    def _summarize(out_r: Dict[str, Any], demo_768: Optional[torch.Tensor], pad_m: Optional[torch.Tensor], d_eps: Optional[np.ndarray] = None) -> Dict[str, Any]:
        act = out_r["act"]
        m_all = _action_metrics(act, gt_act)
        per_samp = ((act - gt_act) ** 2).mean(axis=(1, 2))
        per_stg = {}
        for sid, sname in stage_names.items():
            sm = q_fine_stage == sid
            if sm.sum() >= 5:
                per_stg[sname] = round(float(per_samp[sm].mean()), 5)
        if q_is_trans.sum() >= 5:
            per_stg["stage_transition"] = round(float(per_samp[q_is_trans].mean()), 5)

        res: Dict[str, Any] = {
            "mse10": round(m_all["action10_mse"], 5),
            "pos_l2": round(m_all["pos_l2"], 5),
            "grip_acc_pct": round(100.0 * m_all["grip_sign_acc"], 2),
            "per_stage_mse10": per_stg,
            "sink_mass": round(float(out_r["sink"].mean()), 5),
            "attn_ent": round(float(out_r["ent"].mean()), 4),
        }
        if demo_768 is not None:
            if pad_m is not None:
                vm = ~pad_m
                n_ch = vm.float().sum(dim=-1)
                rms = torch.sqrt((demo_768.square().mean(dim=(-1, -2)) * vm.float()).sum(dim=-1) / n_ch.clamp_min(1.0))
                res["mean_chunks"] = round(float(n_ch.mean().item()), 2)
                res["mean_tokens"] = round(float((n_ch * 32.0).mean().item()), 1)
            else:
                M_c = demo_768.shape[1]
                rms = torch.sqrt(demo_768.square().mean(dim=(-1, -2, -3)))
                res["mean_chunks"] = float(M_c)
                res["mean_tokens"] = float(M_c * 32)
            res["input_rms_768"] = round(float(rms.mean().item()), 4)

        if d_eps is not None and demo_768 is not None and pad_m is not None:
            M_max = demo_768.shape[1]
            st_arr, gm_arr = _demo_stage_and_goal_masks(d_eps, M_max)
            pad_np = pad_m.cpu().numpy()
            vm = ~pad_np
            same_st = (st_arr == q_macro_stage[:, None]) & vm
            cw = out_r["chunk_w"]
            st_mass = (cw * same_st.astype(np.float32)).sum(axis=-1)
            rand_st = same_st.sum(axis=-1) / np.maximum(vm.sum(axis=-1), 1)
            hs = rand_st > 0
            res["correct_stage_mass"] = round(float(st_mass[hs].mean()), 4) if hs.any() else None
            res["correct_stage_lift"] = round(float(np.mean(st_mass[hs] / rand_st[hs])), 4) if hs.any() else None
            if gm_arr is not None and out_r["tok_w"] is not None:
                gm = gm_arr & vm[:, :, None]
                g_mass = (out_r["tok_w"] * gm.astype(np.float32)).sum(axis=(1, 2))
                g_rand = gm.sum(axis=(1, 2)) / np.maximum(vm.sum(axis=-1) * 32.0, 1.0)
                hg = g_rand > 0
                res["goal_cell_lift"] = round(float(np.mean(g_mass[hg] / g_rand[hg])), 4) if hg.any() else None
        return res

    # =========================================================================
    # Protocol A: Full-Demo (C1, C4, C5, C6_far, C6_near, C7, C8) + Orig-Pos Masked Sibling (C2, C3)
    # =========================================================================
    out_c8 = _run_batched(None, None, no_demo=True)
    out_c1 = _run_batched(b_c1["precomputed_demo_768"], b_c1["chunk_pad_mask"])
    out_c4 = _run_batched(b_c4["precomputed_demo_768"], b_c4["chunk_pad_mask"])
    out_c5 = _run_batched(b_c5["precomputed_demo_768"], b_c5["chunk_pad_mask"])
    out_c6f = _run_batched(b_c6f["precomputed_demo_768"], b_c6f["chunk_pad_mask"])
    out_c6n = _run_batched(b_c6n["precomputed_demo_768"], b_c6n["chunk_pad_mask"])
    out_c7 = _run_batched(b_c7["precomputed_demo_768"], b_c7["chunk_pad_mask"])

    pad_c2 = torch.from_numpy(~c2_orig_mask).to(device) | b_c1["chunk_pad_mask"]
    pad_c3 = torch.from_numpy(~c3_orig_mask).to(device) | b_c1["chunk_pad_mask"]
    out_c2m = _run_batched(b_c1["precomputed_demo_768"], pad_c2)
    out_c3m = _run_batched(b_c1["precomputed_demo_768"], pad_c3)

    proto_a = {
        "C1_correct_full": _summarize(out_c1, b_c1["precomputed_demo_768"], b_c1["chunk_pad_mask"], d_c1),
        "C2_correct_stage_masked": _summarize(out_c2m, b_c1["precomputed_demo_768"], pad_c2, d_c1),
        "C3_wrong_stage_sibling_masked": _summarize(out_c3m, b_c1["precomputed_demo_768"], pad_c3, d_c1),
        "C4_simbg_difftarget_full": _summarize(out_c4, b_c4["precomputed_demo_768"], b_c4["chunk_pad_mask"], d_c4),
        "C5_sameop_diffscene_full": _summarize(out_c5, b_c5["precomputed_demo_768"], b_c5["chunk_pad_mask"], d_c5),
        "C6_samegoal_diffexec_full": _summarize(out_c6f, b_c6f["precomputed_demo_768"], b_c6f["chunk_pad_mask"], d_c6_far),
        "C6_samegoal_nearexec_full": _summarize(out_c6n, b_c6n["precomputed_demo_768"], b_c6n["chunk_pad_mask"], d_c6_near),
        "C7_random_full": _summarize(out_c7, b_c7["precomputed_demo_768"], b_c7["chunk_pad_mask"], d_c7),
        "C8_nodemo": _summarize(out_c8, None, None, None),
    }

    # =========================================================================
    # Protocol B: Strictly Matched K=2 Chunks (64 Tokens, chunk_pos_emb[:, :2])
    # =========================================================================
    t_c2 = _gather_k2_tensor(d_c1, k2_idx["c2"])
    t_c3 = _gather_k2_tensor(d_c1, k2_idx["c3"])
    t_c4 = _gather_k2_tensor(d_c4, k2_idx["c4"])
    t_c5 = _gather_k2_tensor(d_c5, k2_idx["c5"])
    t_c6f = _gather_k2_tensor(d_c6_far, k2_idx["c6_far"])
    t_c6n = _gather_k2_tensor(d_c6_near, k2_idx["c6_near"])
    t_c7 = _gather_k2_tensor(d_c7, k2_idx["c7"])

    pad_k2 = torch.zeros((n_use, 2), dtype=torch.bool, device=device)

    out_b2 = _run_batched(t_c2, pad_k2)
    out_b3 = _run_batched(t_c3, pad_k2)
    out_b4 = _run_batched(t_c4, pad_k2)
    out_b5 = _run_batched(t_c5, pad_k2)
    out_b6f = _run_batched(t_c6f, pad_k2)
    out_b6n = _run_batched(t_c6n, pad_k2)
    out_b7 = _run_batched(t_c7, pad_k2)

    # RMS-scale-matched controls (match per-sample 768D RMS norm exactly to t_c2!)
    rms_c2 = torch.sqrt(t_c2.square().mean(dim=(-1, -2, -3), keepdim=True).clamp_min(1e-8))
    def _match_rms(t: torch.Tensor) -> torch.Tensor:
        return t * (rms_c2 / torch.sqrt(t.square().mean(dim=(-1, -2, -3), keepdim=True).clamp_min(1e-8)))

    out_b3_rms = _run_batched(_match_rms(t_c3), pad_k2)
    out_b4_rms = _run_batched(_match_rms(t_c4), pad_k2)
    out_b5_rms = _run_batched(_match_rms(t_c5), pad_k2)

    # Order-counterbalanced 2-chunk choice: [C2_pos_0, C3_neg_0] vs [C3_neg_0, C2_pos_0] (SAME traj & BG!)
    t_c23_pn = torch.stack([t_c2[:, 0], t_c3[:, 0]], dim=1)
    t_c23_np = torch.stack([t_c3[:, 0], t_c2[:, 0]], dim=1)
    out_c23_pn = _run_batched(t_c23_pn, pad_k2)
    out_c23_np = _run_batched(t_c23_np, pad_k2)

    pos_share_pn = out_c23_pn["chunk_w"][:, 0]
    pos_share_np = out_c23_np["chunk_w"][:, 1]
    pos_share_sym = 0.5 * (pos_share_pn + pos_share_np)
    pos_top1_sym = 0.5 * ((pos_share_pn > 0.5).astype(np.float64) + (pos_share_np > 0.5).astype(np.float64))
    slot0_bias_c23 = 0.5 * (out_c23_pn["chunk_w"][:, 0] + out_c23_np["chunk_w"][:, 0]) - 0.5
    mse_c23_sym = 0.5 * (
        ((out_c23_pn["act"] - gt_act) ** 2).mean(axis=(1, 2))
        + ((out_c23_np["act"] - gt_act) ** 2).mean(axis=(1, 2))
    )

    # Order-counterbalanced 2-chunk target choice: [C2_pos_0 (correct target), C4_0 (SimBG DiffTarget)]!
    t_c14_pn = torch.stack([t_c2[:, 0], t_c4[:, 0]], dim=1)
    t_c14_np = torch.stack([t_c4[:, 0], t_c2[:, 0]], dim=1)
    out_c14_pn = _run_batched(t_c14_pn, pad_k2)
    out_c14_np = _run_batched(t_c14_np, pad_k2)

    c1_share_pn = out_c14_pn["chunk_w"][:, 0]
    c1_share_np = out_c14_np["chunk_w"][:, 1]
    c1_share_sym = 0.5 * (c1_share_pn + c1_share_np)
    c1_top1_sym = 0.5 * ((c1_share_pn > 0.5).astype(np.float64) + (c1_share_np > 0.5).astype(np.float64))
    mse_c14_sym = 0.5 * (
        ((out_c14_pn["act"] - gt_act) ** 2).mean(axis=(1, 2))
        + ((out_c14_np["act"] - gt_act) ** 2).mean(axis=(1, 2))
    )

    # Per-stage breakdown of sibling choice & target choice attention
    c23_by_stg = {}
    c14_by_stg = {}
    for sid, sname in stage_names.items():
        sm = q_fine_stage == sid
        if sm.sum() >= 5:
            c23_by_stg[sname] = {
                "n": int(sm.sum()),
                "correct_stage_attn_share": round(float(pos_share_sym[sm].mean()), 4),
                "top1_acc": round(float(pos_top1_sym[sm].mean()), 4),
                "mse10": round(float(mse_c23_sym[sm].mean()), 5),
            }
            c14_by_stg[sname] = {
                "n": int(sm.sum()),
                "correct_target_attn_share": round(float(c1_share_sym[sm].mean()), 4),
                "top1_acc": round(float(c1_top1_sym[sm].mean()), 4),
                "mse10": round(float(mse_c14_sym[sm].mean()), 5),
            }

    proto_b = {
        "B_C2_correct_stage_K2": _summarize(out_b2, t_c2, pad_k2),
        "B_C3_wrong_stage_sibling_K2": _summarize(out_b3, t_c3, pad_k2),
        "B_C3_wrong_stage_sibling_K2_rms": _summarize(out_b3_rms, _match_rms(t_c3), pad_k2),
        "B_C4_simbg_difftarget_K2": _summarize(out_b4, t_c4, pad_k2),
        "B_C4_simbg_difftarget_K2_rms": _summarize(out_b4_rms, _match_rms(t_c4), pad_k2),
        "B_C5_sameop_diffscene_K2": _summarize(out_b5, t_c5, pad_k2),
        "B_C5_sameop_diffscene_K2_rms": _summarize(out_b5_rms, _match_rms(t_c5), pad_k2),
        "B_C6_diffexec_K2": _summarize(out_b6f, t_c6f, pad_k2),
        "B_C6_nearexec_K2": _summarize(out_b6n, t_c6n, pad_k2),
        "B_C7_random_K2": _summarize(out_b7, t_c7, pad_k2),
        "B_C23_sibling_choice_sym": {
            "mse10": round(float(mse_c23_sym.mean()), 5),
            "correct_stage_attn_share": round(float(pos_share_sym.mean()), 4),
            "correct_stage_attn_share_ci95": _cluster_boot_diff(pos_share_sym, np.full_like(pos_share_sym, 0.5), q_eps)["ci95"],
            "attn_contrast_pos_minus_neg": round(float((2.0 * pos_share_sym - 1.0).mean()), 4),
            "top1_select_acc": round(float(pos_top1_sym.mean()), 4),
            "slot0_order_bias": round(float(slot0_bias_c23.mean()), 4),
            "sink_mass": round(float(0.5 * (out_c23_pn["sink"].mean() + out_c23_np["sink"].mean())), 5),
            "by_stage": c23_by_stg,
        },
        "B_C14_target_choice_sym": {
            "mse10": round(float(mse_c14_sym.mean()), 5),
            "correct_target_attn_share": round(float(c1_share_sym.mean()), 4),
            "attn_contrast_c1_minus_c4": round(float((2.0 * c1_share_sym - 1.0).mean()), 4),
            "top1_select_acc": round(float(c1_top1_sym.mean()), 4),
            "sink_mass": round(float(0.5 * (out_c14_pn["sink"].mean() + out_c14_np["sink"].mean())), 5),
            "by_stage": c14_by_stg,
        },
    }

    # =========================================================================
    # Derived High-Level Contrasts with Episode-Clustered 95% CIs
    # =========================================================================
    mse_c1 = ((out_c1["act"] - gt_act) ** 2).mean(axis=(1, 2))
    mse_c2m = ((out_c2m["act"] - gt_act) ** 2).mean(axis=(1, 2))
    mse_c3m = ((out_c3m["act"] - gt_act) ** 2).mean(axis=(1, 2))
    mse_c4 = ((out_c4["act"] - gt_act) ** 2).mean(axis=(1, 2))
    mse_c5 = ((out_c5["act"] - gt_act) ** 2).mean(axis=(1, 2))
    mse_c6f = ((out_c6f["act"] - gt_act) ** 2).mean(axis=(1, 2))
    mse_c6n = ((out_c6n["act"] - gt_act) ** 2).mean(axis=(1, 2))
    mse_c7 = ((out_c7["act"] - gt_act) ** 2).mean(axis=(1, 2))
    mse_c8 = ((out_c8["act"] - gt_act) ** 2).mean(axis=(1, 2))

    mse_b2 = ((out_b2["act"] - gt_act) ** 2).mean(axis=(1, 2))
    mse_b3 = ((out_b3["act"] - gt_act) ** 2).mean(axis=(1, 2))
    mse_b5 = ((out_b5["act"] - gt_act) ** 2).mean(axis=(1, 2))
    mse_b6f = ((out_b6f["act"] - gt_act) ** 2).mean(axis=(1, 2))
    mse_b6n = ((out_b6n["act"] - gt_act) ** 2).mean(axis=(1, 2))
    mse_b7 = ((out_b7["act"] - gt_act) ** 2).mean(axis=(1, 2))

    # Counterfactual Demo Following (C4 vs C1): does C4 pull predictions toward C4's own GT action a_c4_gt?
    mse_c1_to_c4gt = ((out_c1["act"] - a_c4_gt) ** 2).mean(axis=(1, 2))
    mse_c4_to_c4gt = ((out_c4["act"] - a_c4_gt) ** 2).mean(axis=(1, 2))
    cf_shift = (out_c4["act"] - out_c1["act"]).reshape(n_use, -1)
    cf_dir = (a_c4_gt - gt_act).reshape(n_use, -1)
    n_sh = np.linalg.norm(cf_shift, axis=-1)
    n_dr = np.linalg.norm(cf_dir, axis=-1)
    vc = (n_sh > 1e-6) & (n_dr > 1e-6)
    cf_cos = float(np.mean((cf_shift[vc] * cf_dir[vc]).sum(-1) / (n_sh[vc] * n_dr[vc]))) if vc.any() else 0.0

    # Placement-stage subset for Combination Cross-Scene Operation Reuse (carry/descent/release where goal_exact applies!)
    if benchmark == "combination":
        place_mask = np.isin(q_fine_stage, [2, 3, 4])
    else:
        place_mask = np.ones(n_use, dtype=bool)

    contrasts = {
        "correct_demo_gain_vs_nodemo": _cluster_boot_diff(mse_c8, mse_c1, q_eps),
        "correct_demo_gain_vs_random": _cluster_boot_diff(mse_c7, mse_c1, q_eps),
        "same_traj_sibling_disc_masked_origpos": _cluster_boot_diff(mse_c3m, mse_c2m, q_eps),
        "same_traj_sibling_disc_K2_posneutral": _cluster_boot_diff(mse_b3, mse_b2, q_eps),
        "sibling_choice_gap_vs_correct_K2": _cluster_boot_diff(mse_c23_sym, mse_b2, q_eps),
        "sibling_choice_gain_vs_wrong_K2": _cluster_boot_diff(mse_b3, mse_c23_sym, q_eps),
        "cross_scene_op_reuse_gain_vs_random_full": _cluster_boot_diff(mse_c7, mse_c5, q_eps),
        "cross_scene_op_reuse_gain_vs_nodemo_full": _cluster_boot_diff(mse_c8, mse_c5, q_eps),
        "cross_scene_op_reuse_gain_vs_random_place_stages": _cluster_boot_diff(mse_c7[place_mask], mse_c5[place_mask], q_eps[place_mask]),
        "cross_scene_op_reuse_gain_vs_random_K2": _cluster_boot_diff(mse_b7, mse_b5, q_eps),
        "cross_scene_op_retention_vs_correct_full": round(
            float((mse_c7.mean() - mse_c5.mean()) / max(mse_c7.mean() - mse_c1.mean(), 1e-9)), 4
        ),
        "local_exec_diff_far_minus_near_full": _cluster_boot_diff(mse_c6f, mse_c6n, q_eps),
        "local_exec_diff_far_minus_near_K2": _cluster_boot_diff(mse_b6f, mse_b6n, q_eps),
        "local_exec_action_shift_l2_full": round(float(np.linalg.norm(out_c6f["act"] - out_c6n["act"], axis=-1).mean()), 5),
        "counterfactual_following": {
            "damage_mse_c4_minus_c1": _cluster_boot_diff(mse_c4, mse_c1, q_eps),
            "damage_ratio_c4_over_c1": round(float(mse_c4.mean() / max(mse_c1.mean(), 1e-9)), 4),
            "damage_ratio_c7_over_c1": round(float(mse_c7.mean() / max(mse_c1.mean(), 1e-9)), 4),
            "action_shift_l2_c4_vs_c1": round(float(np.linalg.norm(out_c4["act"] - out_c1["act"], axis=-1).mean()), 5),
            "attraction_toward_c4_gt_mse": _cluster_boot_diff(mse_c1_to_c4gt, mse_c4_to_c4gt, q_eps),
            "cos_shift_toward_c4_gt": round(cf_cos, 4),
            "c4_sink_minus_c1_sink": round(float(out_c4["sink"].mean() - out_c1["sink"].mean()), 5),
        },
    }

    print(
        f"    Full MSE10: C1={proto_a['C1_correct_full']['mse10']:.5f} | C2m={proto_a['C2_correct_stage_masked']['mse10']:.5f} "
        f"C3m={proto_a['C3_wrong_stage_sibling_masked']['mse10']:.5f} | C4(SimBG)={proto_a['C4_simbg_difftarget_full']['mse10']:.5f} "
        f"C5(xScOp)={proto_a['C5_sameop_diffscene_full']['mse10']:.5f} C6(far/near)={proto_a['C6_samegoal_diffexec_full']['mse10']:.5f}/{proto_a['C6_samegoal_nearexec_full']['mse10']:.5f} "
        f"C7={proto_a['C7_random_full']['mse10']:.5f} C8={proto_a['C8_nodemo']['mse10']:.5f}",
        flush=True,
    )
    print(
        f"    K=2  MSE10: C2={proto_b['B_C2_correct_stage_K2']['mse10']:.5f} C3={proto_b['B_C3_wrong_stage_sibling_K2']['mse10']:.5f} "
        f"C23_sym={proto_b['B_C23_sibling_choice_sym']['mse10']:.5f} (posAttn={proto_b['B_C23_sibling_choice_sym']['correct_stage_attn_share']:.3f}, top1={proto_b['B_C23_sibling_choice_sym']['top1_select_acc']:.3f}) | "
        f"C14_sym(tgtAttn={proto_b['B_C14_target_choice_sym']['correct_target_attn_share']:.3f}, top1={proto_b['B_C14_target_choice_sym']['top1_select_acc']:.3f}) | "
        f"CF_follow_cos={contrasts['counterfactual_following']['cos_shift_toward_c4_gt']:+.3f}",
        flush=True,
    )

    del policy, bank, b_c1, b_c4, b_c5, b_c6f, b_c6n, b_c7
    torch.cuda.empty_cache()

    return {
        "model": model_name,
        "benchmark": benchmark,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "protocol_a_full": proto_a,
        "protocol_b_matched_K2": proto_b,
        "contrasts": contrasts,
    }


def run_benchmark_0f(benchmark: str, device: torch.device, *, n_val: int = 1024) -> Dict[str, Any]:
    print(f"\n=== [Phase 0F] Building shared Val conditions for benchmark={benchmark} ===", flush=True)
    # Build shared deterministic Val indices using D3's bank (Val splits/ordering/actions are identical across D3, D10-A, D10-B!)
    ref_bank = D2FrozenChunkS5Bank(
        benchmark=benchmark,
        chunk_cache_path=MODELS["d3_cell_reuse"]["chunk_cache"],
        device=torch.device("cpu"),
        seed=DEFAULT_SEED,
    )
    ep_gt = _load_stage_and_goal_gt(benchmark, ref_bank)
    meta = _load_rich_metadata(benchmark, ref_bank)

    n_use = min(n_val, ref_bank.num_val_cross_samples())
    valid_idx = ref_bank._val_eval_order[:n_use]
    q_eps = ref_bank.val_episodes[valid_idx].astype(np.int64)
    q_ks = ref_bank.val_ks[valid_idx].astype(np.int64)
    d_c1 = ref_bank.val_cross_a[valid_idx].astype(np.int64)
    d_wrong = ref_bank.val_wrong_demos[valid_idx].astype(np.int64)

    cond_idx = _build_condition_episode_indices(benchmark, ref_bank, ep_gt, meta, q_eps, q_ks, d_c1, d_wrong)

    # Query stage & relative progress
    q_macro_stage = np.zeros(n_use, dtype=np.int64)
    q_fine_stage = np.zeros(n_use, dtype=np.int64)
    q_is_trans = np.zeros(n_use, dtype=bool)
    q_rel_pos = np.zeros(n_use, dtype=np.float64)

    for i in range(n_use):
        qe, qk = int(q_eps[i]), int(q_ks[i])
        cm = qk // 4
        qgt = ep_gt[qe]
        Mq = len(qgt["chunk_stage"])
        q_macro_stage[i] = int(qgt["chunk_stage"][min(cm, Mq - 1)])
        q_fine_stage[i] = int(qgt["chunk_fine_stage"][min(cm, Mq - 1)])
        c_prev = int(qgt["chunk_stage"][max(0, min(cm - 1, Mq - 1))])
        c_next = int(qgt["chunk_stage"][min(cm + 1, Mq - 1)])
        q_is_trans[i] = (c_prev != q_macro_stage[i]) or (c_next != q_macro_stage[i])
        q_rel_pos[i] = float(cm) / max(Mq - 1, 1)

    # Exact-count orig-pos masks for C2 & C3 on C1 (`cross_a`) + K=2 chunk indices for all conditions
    c1_lens = ref_bank.chunk_lengths[torch.from_numpy(d_c1)].numpy()
    M_c1_max = int(c1_lens.max())
    c2_orig_mask = np.zeros((n_use, M_c1_max), dtype=bool)
    c3_orig_mask = np.zeros((n_use, M_c1_max), dtype=bool)

    rng_ch = np.random.default_rng(10602)
    k2_idx = {k: np.zeros((n_use, 2), dtype=np.int64) for k in ("c2", "c3", "c4", "c5", "c6_far", "c6_near", "c7")}
    c2_exact_hits, c3_exact_hits = [], []

    for i in range(n_use):
        de1 = int(d_c1[i])
        st1 = ep_gt[de1]["chunk_stage"]
        qs = int(q_macro_stage[i])
        qr = float(q_rel_pos[i])

        pos_pool = np.where(st1 == qs)[0]
        neg_pool = np.where(st1 != qs)[0]
        k_m = min(len(pos_pool), len(neg_pool), 2)
        if k_m >= 1:
            p_sel, _ = _pick_chunk_indices_for_query(st1, qs, qr, True, k_m, rng_ch)
            n_sel, _ = _pick_chunk_indices_for_query(st1, qs, qr, False, k_m, rng_ch)
            c2_orig_mask[i, p_sel] = True
            c3_orig_mask[i, n_sel] = True
        else:
            # Degenerate single-stage episode fallback: 1 chunk each
            p_sel, _ = _pick_chunk_indices_for_query(st1, qs, qr, True, 1, rng_ch)
            n_sel, _ = _pick_chunk_indices_for_query(st1, qs, qr, False, 1, rng_ch)
            c2_orig_mask[i, p_sel] = True
            c3_orig_mask[i, n_sel] = True

        # K=2 chunk indices for Protocol B
        k2_idx["c2"][i], h2 = _pick_chunk_indices_for_query(st1, qs, qr, True, 2, rng_ch)
        k2_idx["c3"][i], h3 = _pick_chunk_indices_for_query(st1, qs, qr, False, 2, rng_ch)
        c2_exact_hits.append(h2)
        c3_exact_hits.append(h3)
        k2_idx["c4"][i], _ = _pick_chunk_indices_for_query(ep_gt[int(cond_idx["d_c4"][i])]["chunk_stage"], qs, qr, True, 2, rng_ch)
        k2_idx["c5"][i], _ = _pick_chunk_indices_for_query(ep_gt[int(cond_idx["d_c5"][i])]["chunk_stage"], qs, qr, True, 2, rng_ch)
        k2_idx["c6_far"][i], _ = _pick_chunk_indices_for_query(ep_gt[int(cond_idx["d_c6_far"][i])]["chunk_stage"], qs, qr, True, 2, rng_ch)
        k2_idx["c6_near"][i], _ = _pick_chunk_indices_for_query(ep_gt[int(cond_idx["d_c6_near"][i])]["chunk_stage"], qs, qr, True, 2, rng_ch)
        k2_idx["c7"][i], _ = _pick_chunk_indices_for_query(ep_gt[int(cond_idx["d_c7"][i])]["chunk_stage"], qs, qr, True, 2, rng_ch)

    a_c4_gt = _gather_counterfactual_gt_actions(ref_bank, ep_gt, cond_idx["d_c4"], q_macro_stage, q_rel_pos)

    gen = torch.Generator(device="cpu").manual_seed(12345)
    all_noise = torch.randn((n_use, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)

    shared_setup = {
        "q_eps": q_eps,
        "q_ks": q_ks,
        "d_c1": d_c1,
        "d_c4": cond_idx["d_c4"],
        "d_c5": cond_idx["d_c5"],
        "d_c6_far": cond_idx["d_c6_far"],
        "d_c6_near": cond_idx["d_c6_near"],
        "d_c7": cond_idx["d_c7"],
        "q_macro_stage": q_macro_stage,
        "q_fine_stage": q_fine_stage,
        "q_is_trans": q_is_trans,
        "ep_gt": ep_gt,
        "c2_orig_mask": c2_orig_mask,
        "c3_orig_mask": c3_orig_mask,
        "k2_idx": k2_idx,
        "a_c4_gt": a_c4_gt,
        "all_noise": all_noise,
    }
    del ref_bank

    print(
        f"  Condition coverage ({benchmark}): {cond_idx['coverage']} | "
        f"c2_exact={np.mean(c2_exact_hits):.3f} c3_exact={np.mean(c3_exact_hits):.3f} "
        f"c2_masked_mean_chunks={c2_orig_mask.sum(1).mean():.2f} c3_masked_mean_chunks={c3_orig_mask.sum(1).mean():.2f}",
        flush=True,
    )

    models_out = {}
    for m_name in ("d3_cell_reuse", "d10_diff", "d10_relational"):
        models_out[m_name] = _eval_model_benchmark(m_name, benchmark, shared_setup, device)

    return {
        "benchmark": benchmark,
        "n_val": n_use,
        "condition_coverage": {
            **cond_idx["coverage"],
            "c2_stage_exact_frac": round(float(np.mean(c2_exact_hits)), 4),
            "c3_wrong_stage_exact_frac": round(float(np.mean(c3_exact_hits)), 4),
            "c2_masked_mean_chunks": round(float(c2_orig_mask.sum(1).mean()), 2),
            "c3_masked_mean_chunks": round(float(c3_orig_mask.sum(1).mean()), 2),
        },
        "models": models_out,
    }


def main() -> None:
    ensure_dirs()
    t0 = time.monotonic()
    seed_everything(DEFAULT_SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    res_co = run_benchmark_0f("combination", device=device, n_val=1024)
    res_ch = run_benchmark_0f("chain", device=device, n_val=1024)

    out = {
        "strict_val_only": True,
        "contains_test_episodes": False,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "combination": res_co,
        "chain": res_ch,
    }
    out_path = D101_P0F_DIR / "phase0f_cond_addressing.json"
    atomic_write_json(out, out_path)
    print(f"\n[Phase 0F DONE] Saved -> {out_path} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
