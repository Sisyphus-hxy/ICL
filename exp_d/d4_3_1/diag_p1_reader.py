#!/usr/bin/env python3
"""D4.3.1 P1 Reader Addressing Diagnosis (Reusing P0 Closed-Loop Trajectories).

1. Precomputes exact MuJoCo+BDDL per-chunk Oracle annotations for all 200 Combination test prompt
   demos (`10 tasks x demo_0..19`), identifying:
     - `post_grasp_chunks` (`carry_place`: from first bowl lift through placement/release)
     - `src_cell_mask (M, 32)` (Oracle source-object 4x4 cell in agentview & eye_in_hand)
     - `goal_cell_mask (M, 32)` (Oracle goal-container 4x4 cell in agentview & eye_in_hand)
   and caches them to `combo_demo_oracles.pkl` (also reused by P1 causal intervention).

2. Analyzes post-grasp ReferenceReader cross-attention across all 4 layers (`L0..L3`) and
   specifically final layer `L3` on every grasped episode from P0 rollouts:
     - Attention mass & Lift over exact random baseline on:
         (a) Correct demo stage (`carry_place`),
         (b) Source-object cell (both cams & agentview-only),
         (c) Goal-container cell (both cams & agentview-only),
         (d) Joint `(correct stage ∩ goal cell)` and `(goal cell | correct stage)`.
     - Stratified by `success` vs `wp` failure (and by `wp` physical sub-categories) with
       episode-level 95% bootstrap CIs and Mann-Whitney U tests.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from e30 import LIBERO_DATA_ROOT, COMBO_TEST_SPLIT, get_combo_test_tasks
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import CHUNK_FRAMES_S4, DINOV2_P4X4_CACHE_DIR, NUM_PATCHES_4X4
from exp_d.d4_3.oracle import LiberoEpisodeOracle

from exp_d.d4_3_1 import (
    D431_ORACLE_CACHE_DIR,
    D431_P0_PLACE_DIR,
    D431_P1_READER_DIR,
    MODEL_REGISTRY,
    ensure_dirs,
)

COMBO_HDF5_DIR = LIBERO_DATA_ROOT / COMBO_TEST_SPLIT


def _extract_demo_oracle_worker(job: Tuple[str, int, str, int]) -> Tuple[Tuple[str, int], Dict[str, Any]]:
    """Extract chunk-level Oracle stage + source/goal 4x4 cell masks for one Combination prompt demo."""
    task, demo_idx, h5_path, s4_len = job
    ora = LiberoEpisodeOracle(h5_path, f"demo_{demo_idx}")
    M = (int(s4_len) + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4

    # Track bowl & EE trajectory per chunk midpoint to determine exact physical grasp/carry/release chunks
    p_src_m = np.zeros((M, 3), dtype=np.float64)
    p_goal_m = np.zeros((M, 3), dtype=np.float64)
    p_ee_m = np.zeros((M, 3), dtype=np.float64)
    src_cell_mask = np.zeros((M, 32), dtype=bool)
    goal_cell_mask = np.zeros((M, 32), dtype=bool)
    src_cell_ag = np.full((M,), -1, dtype=np.int64)
    goal_cell_ag = np.full((M,), -1, dtype=np.int64)

    for m in range(M):
        # Chunk m spans s4 frames [4m..4m+3] -> raw HDF5 frames [16m, 16m+4, 16m+8, 16m+12]
        obs_t = min(16 * m + 6, ora.T - 1)
        info = ora.get_frame_oracle(obs_t)
        p_src_m[m] = info["p_src"]
        p_goal_m[m] = info["p_goal"]
        p_ee_m[m] = info["p_ee"]
        for c in (0, 1):
            sc = int(info["cams"][c]["src"]["cell"])
            gc = int(info["cams"][c]["goal"]["cell"])
            if sc >= 0:
                src_cell_mask[m, c * NUM_PATCHES_4X4 + sc] = True
            if gc >= 0:
                goal_cell_mask[m, c * NUM_PATCHES_4X4 + gc] = True
        src_cell_ag[m] = int(info["cams"][0]["src"]["cell"])
        goal_cell_ag[m] = int(info["cams"][0]["goal"]["cell"])

    bowl_dz = p_src_m[:, 2] - p_src_m[0, 2]
    bowl_disp = np.linalg.norm(p_src_m - p_src_m[0:1], axis=-1)
    ee_src_d = np.linalg.norm(p_ee_m - p_src_m, axis=-1)
    src_goal_xy = np.linalg.norm(p_src_m[:, :2] - p_goal_m[:, :2], axis=-1)

    # First grasp/lift chunk: bowl lifted > 1.5cm or displaced > 3cm while EE near bowl
    lifted = (ee_src_d < 0.11) & ((bowl_dz > 0.015) | (bowl_disp > 0.03))
    lifted_idx = np.where(lifted)[0]
    m_grasp = int(lifted_idx[0]) if len(lifted_idx) > 0 else max(1, M // 3)

    # Last placement/release chunk: last chunk where bowl is moving or EE is within 12cm of bowl near goal
    near_goal_held = (np.arange(M) >= m_grasp) & ((ee_src_d < 0.12) | (src_goal_xy > 0.06))
    # Stop when bowl has arrived at goal AND EE retreated > 12cm away
    arrived_retreat = np.where((np.arange(M) > m_grasp) & (src_goal_xy < 0.07) & (ee_src_d > 0.12))[0]
    m_release = int(arrived_retreat[0]) if len(arrived_retreat) > 0 else (M - 1)
    if m_release < m_grasp:
        m_release = M - 1

    post_grasp_chunks = np.zeros((M,), dtype=bool)
    post_grasp_chunks[m_grasp : m_release + 1] = True

    return (task, demo_idx), {
        "task": task,
        "demo_idx": int(demo_idx),
        "M": int(M),
        "m_grasp": int(m_grasp),
        "m_release": int(m_release),
        "post_grasp_chunks": post_grasp_chunks,
        "src_cell_mask": src_cell_mask,
        "goal_cell_mask": goal_cell_mask,
        "src_cell_ag": src_cell_ag,
        "goal_cell_ag": goal_cell_ag,
    }


def build_or_load_combo_demo_oracles(workers: int = 16) -> Dict[Tuple[str, int], Dict[str, Any]]:
    cache_path = D431_ORACLE_CACHE_DIR / "combo_demo_oracles.pkl"
    if cache_path.is_file():
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
        print(f"[DemoOracle] Loaded {len(data)} Combination prompt demo oracles from {cache_path}", flush=True)
        return data

    t0 = time.monotonic()
    idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    tasks = get_combo_test_tasks()
    jobs = []
    for task in tasks:
        h5_path = str(COMBO_HDF5_DIR / f"{task}_demo.hdf5")
        for di in range(20):
            rec = idx.test_by_task_demo[(task, f"demo_{di}")]
            jobs.append((task, di, h5_path, int(rec["length"])))

    out: Dict[Tuple[str, int], Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, v in ex.map(_extract_demo_oracle_worker, jobs):
            out[k] = v

    D431_ORACLE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[DemoOracle] Extracted {len(out)} prompt demo oracles in {time.monotonic()-t0:.1f}s -> {cache_path}", flush=True)
    return out


def _boot_ci(vals: Sequence[float], n_boot: int = 2000, seed: int = 42) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"n": 0, "mean": None, "ci95": [None, None]}
    mean = float(arr.mean())
    if len(arr) == 1:
        return {"n": 1, "mean": round(mean, 4), "ci95": [round(mean, 4), round(mean, 4)]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n": int(len(arr)), "mean": round(mean, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def _mwu_p(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    aa, bb = aa[np.isfinite(aa)], bb[np.isfinite(bb)]
    if len(aa) < 3 or len(bb) < 3:
        return None
    try:
        from scipy.stats import mannwhitneyu

        _, pval = mannwhitneyu(aa, bb, alternative="two-sided")
        return float(pval)
    except Exception:
        return None


def analyze_model_reader(
    model_key: str,
    demo_oracles: Dict[Tuple[str, int], Dict[str, Any]],
) -> Dict[str, Any]:
    place_dir = D431_P0_PLACE_DIR / model_key
    episodes = json.loads((place_dir / "episodes_all.json").read_text())
    attn_by_proto: Dict[str, Dict[Tuple[int, int], List[Dict[str, Any]]]] = {}
    for proto in ("default", "shifted"):
        ap = place_dir / f"reader_attn_{proto}.pkl"
        if ap.is_file():
            with open(ap, "rb") as f:
                attn_by_proto[proto] = pickle.load(f)

    ep_metrics: List[Dict[str, Any]] = []
    for ep in episodes:
        proto = ep["prompt_mode"]
        ti = int(ep["task_idx"])
        layout = int(ep["layout"])
        if proto not in attn_by_proto or (ti, layout) not in attn_by_proto[proto]:
            continue
        recs = attn_by_proto[proto][(ti, layout)]
        # Select post-grasp replans: start from post_grasp_replan_idx (or t_grasp // 8)
        pg_rep = int(ep["post_grasp_replan_idx"])
        if pg_rep < 0:
            if int(ep["t_grasp"]) >= 0:
                pg_rep = int(ep["t_grasp"]) // 8
            else:
                continue  # never grasped -> exclude from post-grasp addressing diagnosis
        # End at release (+1 replan) if released, else episode end
        t_rel = int(ep["t_release"])
        end_rep = (t_rel // 8 + 1) if t_rel >= 0 else 99999
        pg_recs = [r for r in recs if pg_rep <= int(r["replan_idx"]) <= end_rep]
        if not pg_recs:
            pg_recs = [r for r in recs if int(r["replan_idx"]) >= pg_rep]
        if not pg_recs:
            continue

        d_ora = demo_oracles[(ep["task"], int(ep["demo_idx"]))]
        M = int(d_ora["M"])
        pg_chunks = d_ora["post_grasp_chunks"]        # (M,)
        src_mask = d_ora["src_cell_mask"]             # (M, 32)
        goal_mask = d_ora["goal_cell_mask"]           # (M, 32)
        stage_mask = np.repeat(pg_chunks[:, None], 32, axis=1)
        sg_mask = stage_mask & goal_mask

        # Agentview-only masks (cells 0..15, where both src and goal are 100% visible)
        src_ag_mask = src_mask[:, :16]                # (M, 16)
        goal_ag_mask = goal_mask[:, :16]              # (M, 16)
        stage_ag_mask = np.repeat(pg_chunks[:, None], 16, axis=1)
        sg_ag_mask = stage_ag_mask & goal_ag_mask

        # Random baselines for this specific demo
        rand_stage = max(float(pg_chunks.mean()), 1e-6)
        rand_src = max(float(src_mask.mean()), 1e-6)
        rand_goal = max(float(goal_mask.mean()), 1e-6)
        rand_sg = max(float(sg_mask.mean()), 1e-6)
        rand_src_ag = max(float(src_ag_mask.mean()), 1e-6)
        rand_goal_ag = max(float(goal_ag_mask.mean()), 1e-6)
        rand_sg_ag = max(float(sg_ag_mask.mean()), 1e-6)
        rand_goal_given_stage_ag = max(float(goal_ag_mask[pg_chunks].mean()), 1e-6) if pg_chunks.any() else 1.0 / 16.0

        # Compute per-layer metrics averaged across all post-grasp replans of this episode
        per_layer_ep: Dict[str, Dict[str, float]] = {}
        for l_key, l_slice in (("L0", 0), ("L1", 1), ("L2", 2), ("L3", 3), ("L_mean", None)):
            vals = {
                "sink_mass": [],
                "stage_mass": [], "stage_lift": [], "top1_stage_hit": [],
                "src_mass": [], "src_lift": [],
                "goal_mass": [], "goal_lift": [],
                "sg_mass": [], "sg_lift": [],
                "ag_cam_share": [],
                "src_ag_mass": [], "src_ag_lift": [],
                "goal_ag_mass": [], "goal_ag_lift": [],
                "sg_ag_mass": [], "sg_ag_lift": [],
                "goal_given_stage_ag_mass": [], "goal_given_stage_ag_lift": [],
            }
            for rec in pg_recs:
                a4 = rec["attn_4_m_32"].astype(np.float64)  # (4, M, 32)
                s4 = rec["sink_4"].astype(np.float64)       # (4,)
                if l_slice is None:
                    A = a4.mean(axis=0)[:M]
                    sk = float(s4.mean())
                else:
                    A = a4[l_slice][:M]
                    sk = float(s4[l_slice])
                tot = max(float(A.sum()), 1e-8)
                P = A / tot  # normalized over valid demo tokens (M, 32)
                chunk_p = P.sum(axis=1)  # (M,)

                m_st = float(chunk_p[pg_chunks].sum())
                m_src = float(P[src_mask].sum())
                m_gol = float(P[goal_mask].sum())
                m_sg = float(P[sg_mask].sum())
                t1_st = float(pg_chunks[int(np.argmax(chunk_p))])

                # Agentview-normalized spatial distribution (cells 0..15)
                P_ag_raw = P[:, :16]
                ag_share = float(P_ag_raw.sum())
                P_ag = P_ag_raw / max(ag_share, 1e-8)
                m_src_ag = float(P_ag[src_ag_mask].sum())
                m_gol_ag = float(P_ag[goal_ag_mask].sum())
                m_sg_ag = float(P_ag[sg_ag_mask].sum())
                # Goal cell concentration conditioned on being inside post-grasp stage chunks
                p_st_ag = float(P_ag[pg_chunks].sum())
                m_g_given_st_ag = float(P_ag[sg_ag_mask].sum() / max(p_st_ag, 1e-8))

                vals["sink_mass"].append(sk)
                vals["stage_mass"].append(m_st)
                vals["stage_lift"].append(m_st / rand_stage)
                vals["top1_stage_hit"].append(t1_st)
                vals["src_mass"].append(m_src)
                vals["src_lift"].append(m_src / rand_src)
                vals["goal_mass"].append(m_gol)
                vals["goal_lift"].append(m_gol / rand_goal)
                vals["sg_mass"].append(m_sg)
                vals["sg_lift"].append(m_sg / rand_sg)
                vals["ag_cam_share"].append(ag_share)
                vals["src_ag_mass"].append(m_src_ag)
                vals["src_ag_lift"].append(m_src_ag / rand_src_ag)
                vals["goal_ag_mass"].append(m_gol_ag)
                vals["goal_ag_lift"].append(m_gol_ag / rand_goal_ag)
                vals["sg_ag_mass"].append(m_sg_ag)
                vals["sg_ag_lift"].append(m_sg_ag / rand_sg_ag)
                vals["goal_given_stage_ag_mass"].append(m_g_given_st_ag)
                vals["goal_given_stage_ag_lift"].append(m_g_given_st_ag / rand_goal_given_stage_ag)

            per_layer_ep[l_key] = {k: float(np.mean(v)) for k, v in vals.items()}

        ep_metrics.append(
            {
                "task": ep["task"],
                "layout": layout,
                "prompt_mode": proto,
                "success": bool(ep["success"]),
                "failure_type": ep["failure_type"],
                "wp_subcat": ep["wp_subcat"],
                "n_pg_replans": len(pg_recs),
                "rand_baselines": {
                    "stage": rand_stage,
                    "src": rand_src,
                    "goal": rand_goal,
                    "sg": rand_sg,
                    "src_ag": rand_src_ag,
                    "goal_ag": rand_goal_ag,
                    "sg_ag": rand_sg_ag,
                },
                "layers": per_layer_ep,
            }
        )

    def _agg_group(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        out_g: Dict[str, Any] = {"n_episodes": len(sub)}
        if not sub:
            return out_g
        out_g["mean_rand_baselines"] = {
            k: round(float(np.mean([e["rand_baselines"][k] for e in sub])), 4)
            for k in sub[0]["rand_baselines"].keys()
        }
        out_g["layers"] = {}
        for l_key in ("L0", "L1", "L2", "L3", "L_mean"):
            metric_keys = list(sub[0]["layers"][l_key].keys())
            out_g["layers"][l_key] = {
                mk: _boot_ci([e["layers"][l_key][mk] for e in sub]) for mk in metric_keys
            }
        return out_g

    succ_eps = [e for e in ep_metrics if e["success"]]
    wp_eps = [e for e in ep_metrics if e["failure_type"] == "grasped_wrong_place_or_drop"]

    # Statistical comparison Success vs WP on key L3 & L_mean metrics
    succ_vs_wp: Dict[str, Any] = {}
    for l_key in ("L3", "L_mean"):
        succ_vs_wp[l_key] = {}
        for mk in (
            "stage_mass", "stage_lift", "top1_stage_hit",
            "src_mass", "src_lift", "goal_mass", "goal_lift",
            "sg_mass", "sg_lift", "goal_ag_mass", "goal_ag_lift",
            "sg_ag_mass", "sg_ag_lift", "goal_given_stage_ag_lift",
        ):
            s_v = [e["layers"][l_key][mk] for e in succ_eps]
            w_v = [e["layers"][l_key][mk] for e in wp_eps]
            succ_vs_wp[l_key][mk] = {
                "succ_mean": round(float(np.mean(s_v)), 4) if s_v else None,
                "wp_mean": round(float(np.mean(w_v)), 4) if w_v else None,
                "diff_succ_minus_wp": round(float(np.mean(s_v) - np.mean(w_v)), 4) if (s_v and w_v) else None,
                "mwu_p": _mwu_p(s_v, w_v),
            }

    by_subcat = {}
    for sc in ("wrong_target_approach", "drop_in_transit", "near_goal_offset", "release_or_collision_fail", "timeout_stall"):
        sc_eps = [e for e in wp_eps if e["wp_subcat"] == sc]
        by_subcat[sc] = _agg_group(sc_eps)

    return {
        "model_key": model_key,
        "label": MODEL_REGISTRY[model_key]["label"],
        "n_grasped_episodes": len(ep_metrics),
        "all_grasped": _agg_group(ep_metrics),
        "success": _agg_group(succ_eps),
        "wp_fail": _agg_group(wp_eps),
        "succ_vs_wp_tests": succ_vs_wp,
        "by_wp_subcat": by_subcat,
    }


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D4.3.1 P1 Reader Addressing Diagnosis")
    p.add_argument("--models", nargs="+", default=["d41_full", "d43_unified", "d3_cell_reuse", "d43_dino"])
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out", type=Path, default=D431_P1_READER_DIR / "reader_addressing_summary.json")
    args = p.parse_args()

    demo_oracles = build_or_load_combo_demo_oracles(workers=args.workers)
    out: Dict[str, Any] = {"models": {}}
    for mk in args.models:
        if not (D431_P0_PLACE_DIR / mk / "episodes_all.json").is_file():
            print(f"[P1-Reader] Skipping {mk} (no episodes_all.json yet)", flush=True)
            continue
        res = analyze_model_reader(mk, demo_oracles)
        out["models"][mk] = res
        l3_all = res["all_grasped"]["layers"]["L3"]
        l3_svw = res["succ_vs_wp_tests"]["L3"]
        print(
            f"[P1-Reader:{mk:13s}] n={res['n_grasped_episodes']:3d} (succ={res['success']['n_episodes']}, wp={res['wp_fail']['n_episodes']}) | "
            f"L3 StageLift={l3_all['stage_lift']['mean']:.2f}x (S={l3_svw['stage_lift']['succ_mean']:.2f} vs WP={l3_svw['stage_lift']['wp_mean']:.2f}, p={l3_svw['stage_lift']['mwu_p']}) | "
            f"SrcAgLift={l3_all['src_ag_lift']['mean']:.2f}x | GoalAgLift={l3_all['goal_ag_lift']['mean']:.2f}x "
            f"(S={l3_svw['goal_ag_lift']['succ_mean']:.2f} vs WP={l3_svw['goal_ag_lift']['wp_mean']:.2f}, p={l3_svw['goal_ag_lift']['mwu_p']}) | "
            f"Stage∩GoalAgLift={l3_all['sg_ag_lift']['mean']:.2f}x",
            flush=True,
        )

    atomic_write_json(out, args.out)
    print(f"[P1-Reader] DONE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
