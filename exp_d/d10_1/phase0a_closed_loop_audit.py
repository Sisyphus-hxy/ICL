#!/usr/bin/env python3
"""Phase 0A: Re-audit D10 Closed-Loop Degradation Mechanisms on Existing Paired Logs.

0A.1 Combination Paired Failure Transition Matrices (N=1,000 identical episodes + N=120 paired physical replays):
  - D3 vs D10-A, D3 vs D10-B, D10-A vs D10-B 4x4 failure transition matrices
    (`success`, `wrong_bowl_grasped`, `grasped_wrong_place_or_drop`, `never_grasped_approach_fail`).
  - Deep dive into D3-succ/D10A-fail (164) vs D10A-succ/D3-fail (116) and clean-grasp -> wp flips.
  - Separate statistics for All / BiB / Non-BiB / Default / Shifted and 2x2 interactions.
  - Complete per-task table for all 10 Unseen-10 tasks (highlighting the two -33pp tasks).
  - Exact paired 120-episode 6-way `wp_subcat_refined` transitions + physical telemetry + Reader attention.

0A.2 Goal Chain Stage-Selection Bias Audit (N=1,000 identical episodes):
  - Exact 2x2 partition by `step1_ever` (both_step1, d3_only_step1, d10a_only_step1, neither_step1).
  - Exact algebraic decomposition of naive conditional Step2|Step1 gap (-7.93 pp) into
    (a) true paired degradation within `both_step1` vs (b) selection-bias dilution from harder
    newly-entering episodes (`d10a_only_step1` vs `d3_only_step1`).
  - Per-task breakdown across all 10 Goal Chain tasks + Default/Shifted + Counterfactual parity.
"""

from __future__ import annotations

import csv
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d4_3_1.analyze_p0_placement import SUBCATS, refine_wp_subcat, wilson_ci
from exp_d.d10_1 import D101_P0A_DIR, MODELS, ensure_dirs

COMBO_CATS = (
    "success",
    "wrong_bowl_grasped",
    "grasped_wrong_place_or_drop",
    "never_grasped_approach_fail",
)
COMBO_SHORT = {
    "success": "Success",
    "wrong_bowl_grasped": "wrong_bowl",
    "grasped_wrong_place_or_drop": "wrong_place",
    "never_grasped_approach_fail": "no_grasp",
}
FOCUS_TASKS_COMBO = (
    "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_plate_and_place_it_on_the_table_center",
)


def _boot_paired_diff_ci(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 42,
    clusters: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Paired difference (a - b) in percentage points with exact McNemar p & bootstrap 95% CI."""
    n = len(a)
    if n == 0:
        return {"n": 0}
    a = a.astype(np.int32)
    b = b.astype(np.int32)
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    disc = n10 + n01
    pval = float(binomtest(n10, disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    diff = float((a.mean() - b.mean()) * 100.0)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bdiffs = (a[idx].mean(axis=1) - b[idx].mean(axis=1)) * 100.0
    lo, hi = np.percentile(bdiffs, [2.5, 97.5])

    out: Dict[str, Any] = {
        "n": int(n),
        "a_pct": round(float(a.mean() * 100.0), 2),
        "b_pct": round(float(b.mean() * 100.0), 2),
        "diff_pp": round(diff, 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "n10": n10,
        "n01": n01,
        "mcnemar_p": float(f"{pval:.3e}") if pval < 1e-3 else round(pval, 5),
    }

    if clusters is not None:
        uniq = np.unique(clusters)
        if len(uniq) >= 3:
            c_groups = [np.where(clusters == c)[0] for c in uniq]
            c_sums_a = np.array([a[g].sum() for g in c_groups], dtype=np.float64)
            c_sums_b = np.array([b[g].sum() for g in c_groups], dtype=np.float64)
            c_ns = np.array([len(g) for g in c_groups], dtype=np.float64)
            c_idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
            tot_n = c_ns[c_idx].sum(axis=1)
            cdiffs = ((c_sums_a[c_idx].sum(axis=1) - c_sums_b[c_idx].sum(axis=1)) / tot_n) * 100.0
            clo, chi = np.percentile(cdiffs, [2.5, 97.5])
            out["cluster_ci95"] = [round(float(clo), 2), round(float(chi), 2)]
            out["n_clusters"] = int(len(uniq))
    return out


def _load_combo_rows(eval_dir: Path) -> Dict[Tuple[str, str, int], Dict[str, Any]]:
    rows: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    for proto in ("default", "shifted"):
        csv_p = eval_dir / proto / "rollout_results.csv"
        with open(csv_p, "r", newline="") as f:
            for r in csv.DictReader(f):
                key = (proto, r["task"], int(r["layout"]))
                rows[key] = {
                    "proto": proto,
                    "task": r["task"],
                    "category": r["category"],
                    "layout": int(r["layout"]),
                    "is_bib": ("in_the_black_bowl" in r["task"]),
                    "success": str(r["success"]).lower() == "true",
                    "failure_type": r["failure_type"],
                    "steps": int(r["steps"]),
                    "target_bowl_disp": float(r["target_bowl_disp"]),
                    "other_bowl_disp": float(r["other_bowl_disp"]),
                    "mean_max_w": float(r["mean_max_w"]),
                }
    assert len(rows) == 1000, f"Expected 1000 Combo rows in {eval_dir}, got {len(rows)}"
    return rows


def _load_chain_rows(eval_dir: Path) -> Dict[Tuple[str, str, int], Dict[str, Any]]:
    rows: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    for proto in ("default", "shifted"):
        csv_p = eval_dir / proto / "rollout_results.csv"
        with open(csv_p, "r", newline="") as f:
            for r in csv.DictReader(f):
                key = (proto, r["task"], int(r["layout"]))
                rows[key] = {
                    "proto": proto,
                    "task": r["task"],
                    "layout": int(r["layout"]),
                    "success": str(r["success"]).lower() == "true",
                    "step1_ever": str(r["step1_ever"]).lower() == "true",
                    "step1_final": str(r["step1_final"]).lower() == "true",
                    "step2_ever": str(r["step2_ever"]).lower() == "true",
                    "failure_type": r["failure_type"],
                    "steps": int(r["steps"]),
                    "replans": int(r["replans"]),
                    "max_obj_disp_m": float(r["max_obj_disp_m"]),
                    "mean_max_w": float(r["mean_max_w"]),
                    "wrong_task_idx": int(r["wrong_task_idx"]),
                }
    assert len(rows) == 1000, f"Expected 1000 Chain rows in {eval_dir}, got {len(rows)}"
    return rows


def _transition_matrix_4x4(
    rows_a: Dict[Tuple[str, str, int], Dict[str, Any]],
    rows_b: Dict[Tuple[str, str, int], Dict[str, Any]],
    keys: List[Tuple[str, str, int]],
) -> Dict[str, Any]:
    mat = {COMBO_SHORT[c1]: {COMBO_SHORT[c2]: 0 for c2 in COMBO_CATS} for c1 in COMBO_CATS}
    marg_a = Counter()
    marg_b = Counter()
    for k in keys:
        fa = rows_a[k]["failure_type"]
        fb = rows_b[k]["failure_type"]
        assert fa in COMBO_SHORT and fb in COMBO_SHORT, f"Unexpected failure_type: {fa}, {fb}"
        mat[COMBO_SHORT[fa]][COMBO_SHORT[fb]] += 1
        marg_a[COMBO_SHORT[fa]] += 1
        marg_b[COMBO_SHORT[fb]] += 1
    succ_a = np.array([1 if rows_a[k]["success"] else 0 for k in keys])
    succ_b = np.array([1 if rows_b[k]["success"] else 0 for k in keys])
    tasks = np.array([k[1] for k in keys])
    # Clean-grasp conditional transition: both grasped cleanly (Success or wrong_place)
    both_clean = [
        k for k in keys
        if rows_a[k]["failure_type"] in ("success", "grasped_wrong_place_or_drop")
        and rows_b[k]["failure_type"] in ("success", "grasped_wrong_place_or_drop")
    ]
    bc_sa = np.array([1 if rows_a[k]["success"] else 0 for k in both_clean])
    bc_sb = np.array([1 if rows_b[k]["success"] else 0 for k in both_clean])
    bc_tasks = np.array([k[1] for k in both_clean])
    return {
        "n": len(keys),
        "matrix_row_A_col_B": mat,
        "marginal_A": {COMBO_SHORT[c]: int(marg_a[COMBO_SHORT[c]]) for c in COMBO_CATS},
        "marginal_B": {COMBO_SHORT[c]: int(marg_b[COMBO_SHORT[c]]) for c in COMBO_CATS},
        "paired_sr_B_minus_A": _boot_paired_diff_ci(succ_b, succ_a, clusters=tasks),
        "both_clean_grasp_B_minus_A": _boot_paired_diff_ci(bc_sb, bc_sa, clusters=bc_tasks),
    }


def run_0a1_combination() -> Dict[str, Any]:
    d3 = _load_combo_rows(MODELS["d3_cell_reuse"]["combo_eval_dir"])
    da = _load_combo_rows(MODELS["d10_diff"]["combo_eval_dir"])
    db = _load_combo_rows(MODELS["d10_relational"]["combo_eval_dir"])
    keys = sorted(d3.keys())
    assert set(keys) == set(da.keys()) == set(db.keys())

    # Subsets
    subsets = {
        "all_1000": keys,
        "bib_300": [k for k in keys if d3[k]["is_bib"]],
        "non_bib_700": [k for k in keys if not d3[k]["is_bib"]],
        "default_500": [k for k in keys if k[0] == "default"],
        "shifted_500": [k for k in keys if k[0] == "shifted"],
        "bib_default_150": [k for k in keys if d3[k]["is_bib"] and k[0] == "default"],
        "bib_shifted_150": [k for k in keys if d3[k]["is_bib"] and k[0] == "shifted"],
        "non_bib_default_350": [k for k in keys if (not d3[k]["is_bib"]) and k[0] == "default"],
        "non_bib_shifted_350": [k for k in keys if (not d3[k]["is_bib"]) and k[0] == "shifted"],
    }

    transitions = {}
    for pair_name, ra, rb in (
        ("d3_to_d10a", d3, da),
        ("d3_to_d10b", d3, db),
        ("d10a_to_d10b", da, db),
    ):
        transitions[pair_name] = {
            sname: _transition_matrix_4x4(ra, rb, skeys) for sname, skeys in subsets.items()
        }

    # Detailed analysis of the 164 (D3 succ, D10-A fail) and 116 (D10-A succ, D3 fail)
    k_164 = [k for k in keys if d3[k]["success"] and (not da[k]["success"])]
    k_116 = [k for k in keys if (not d3[k]["success"]) and da[k]["success"]]
    assert len(k_164) == 164 and len(k_116) == 116, f"Got {len(k_164)}, {len(k_116)}"

    def _profile_group(gkeys: List[Tuple[str, str, int]], label: str) -> Dict[str, Any]:
        by_task = Counter(k[1] for k in gkeys)
        by_proto = Counter(k[0] for k in gkeys)
        by_bib = Counter("bib" if d3[k]["is_bib"] else "non_bib" for k in gkeys)
        d3_ft = Counter(COMBO_SHORT[d3[k]["failure_type"]] for k in gkeys)
        da_ft = Counter(COMBO_SHORT[da[k]["failure_type"]] for k in gkeys)
        db_ft = Counter(COMBO_SHORT[db[k]["failure_type"]] for k in gkeys)
        return {
            "label": label,
            "n": len(gkeys),
            "by_proto": dict(by_proto),
            "by_bib": dict(by_bib),
            "d3_failure_types": dict(d3_ft),
            "d10a_failure_types": dict(da_ft),
            "d10b_failure_types": dict(db_ft),
            "by_task": dict(by_task.most_common()),
            "d3_mean_steps": round(float(np.mean([d3[k]["steps"] for k in gkeys])), 1),
            "d10a_mean_steps": round(float(np.mean([da[k]["steps"] for k in gkeys])), 1),
            "d3_mean_target_disp": round(float(np.mean([d3[k]["target_bowl_disp"] for k in gkeys])), 4),
            "d10a_mean_target_disp": round(float(np.mean([da[k]["target_bowl_disp"] for k in gkeys])), 4),
            "d3_mean_max_w": round(float(np.mean([d3[k]["mean_max_w"] for k in gkeys])), 4),
            "d10a_mean_max_w": round(float(np.mean([da[k]["mean_max_w"] for k in gkeys])), 4),
        }

    # Complete per-task table (all 10 tasks)
    all_tasks = sorted({k[1] for k in keys})
    per_task: Dict[str, Any] = {}
    for t in all_tasks:
        tk = [k for k in keys if k[1] == t]
        s3 = np.array([1 if d3[k]["success"] else 0 for k in tk])
        sa = np.array([1 if da[k]["success"] else 0 for k in tk])
        sb = np.array([1 if db[k]["success"] else 0 for k in tk])
        per_task[t] = {
            "is_bib": bool(d3[tk[0]]["is_bib"]),
            "category": d3[tk[0]]["category"],
            "n": len(tk),
            "d3_sr_pct": round(float(s3.mean() * 100.0), 1),
            "d10a_sr_pct": round(float(sa.mean() * 100.0), 1),
            "d10b_sr_pct": round(float(sb.mean() * 100.0), 1),
            "d10a_vs_d3": _boot_paired_diff_ci(sa, s3),
            "d10b_vs_d3": _boot_paired_diff_ci(sb, s3),
            "d10b_vs_d10a": _boot_paired_diff_ci(sb, sa),
            "d3_to_d10a_4x4": _transition_matrix_4x4(d3, da, tk)["matrix_row_A_col_B"],
            "default_d3_d10a_d10b": [
                round(100.0 * np.mean([d3[k]["success"] for k in tk if k[0] == "default"]), 1),
                round(100.0 * np.mean([da[k]["success"] for k in tk if k[0] == "default"]), 1),
                round(100.0 * np.mean([db[k]["success"] for k in tk if k[0] == "default"]), 1),
            ],
            "shifted_d3_d10a_d10b": [
                round(100.0 * np.mean([d3[k]["success"] for k in tk if k[0] == "shifted"]), 1),
                round(100.0 * np.mean([da[k]["success"] for k in tk if k[0] == "shifted"]), 1),
                round(100.0 * np.mean([db[k]["success"] for k in tk if k[0] == "shifted"]), 1),
            ],
        }

    # Paired 120-episode physical replay breakdown (D3 vs D10-A vs D10-B)
    wp_models = {}
    for mk in ("d3_cell_reuse", "d10_diff", "d10_relational"):
        raw = json.loads((MODELS[mk]["wp_breakdown_dir"] / "episodes_all.json").read_text())
        mp = {}
        for r in raw:
            sc, fr = refine_wp_subcat(r)
            rr = dict(r)
            rr["wp_subcat_refined"] = sc
            rr["wp_reason_refined"] = fr
            mp[(r["prompt_mode"], r["task"], int(r["layout"]))] = rr
        wp_models[mk] = mp
    wp_keys = sorted(wp_models["d3_cell_reuse"].keys())
    assert set(wp_keys) == set(wp_models["d10_diff"].keys()) == set(wp_models["d10_relational"].keys())

    # Check parity between 120-ep replay and full 1000-ep official run!
    replay_parity = {}
    for mk, full_rows in (("d3_cell_reuse", d3), ("d10_diff", da), ("d10_relational", db)):
        same_s = sum(1 for k in wp_keys if wp_models[mk][k]["success"] == full_rows[k]["success"])
        replay_parity[mk] = {
            "n": len(wp_keys),
            "replay_sr_pct": round(100.0 * np.mean([wp_models[mk][k]["success"] for k in wp_keys]), 2),
            "official_120_sr_pct": round(100.0 * np.mean([full_rows[k]["success"] for k in wp_keys]), 2),
            "episode_match_pct": round(100.0 * same_s / len(wp_keys), 2),
        }

    # Paired 120-ep transitions: specifically where D3=success -> D10-A=wp, and vice versa, plus by task!
    d3_wp_r = wp_models["d3_cell_reuse"]
    da_wp_r = wp_models["d10_diff"]
    db_wp_r = wp_models["d10_relational"]

    def _summarize_wp_set(sub_keys: List[Tuple[str, str, int]], mod_map: Dict[Any, Any]) -> Dict[str, Any]:
        c_sub = Counter(mod_map[k]["wp_subcat_refined"] for k in sub_keys)
        c_rea = Counter(mod_map[k]["wp_reason_refined"] for k in sub_keys)
        wp_only = [mod_map[k] for k in sub_keys if mod_map[k]["failure_type"] == "grasped_wrong_place_or_drop"]
        return {
            "n": len(sub_keys),
            "subcats": dict(c_sub),
            "reasons": dict(c_rea.most_common()),
            "wp_mean_min_xy_cm": round(float(np.mean([r["min_d_goal_xy_m"] * 100.0 for r in wp_only])), 2) if wp_only else None,
            "wp_mean_rel_xy_cm": round(float(np.mean([r["d_goal_at_release_xy_m"] * 100.0 for r in wp_only])), 2) if wp_only else None,
            "wp_mean_z_exc_cm": round(float(np.mean([r["z_excess_at_rel_m"] * 100.0 for r in wp_only])), 2) if wp_only else None,
            "wp_mean_t_grasp": round(float(np.mean([r["t_grasp"] for r in wp_only if r["t_grasp"] >= 0])), 1) if any(r["t_grasp"] >= 0 for r in wp_only) else None,
            "wp_mean_t_rel": round(float(np.mean([r["t_release"] for r in wp_only if r["t_release"] >= 0])), 1) if any(r["t_release"] >= 0 for r in wp_only) else None,
        }

    wp_d3_succ_da_wp = [k for k in wp_keys if d3_wp_r[k]["success"] and da_wp_r[k]["failure_type"] == "grasped_wrong_place_or_drop"]
    wp_da_succ_d3_wp = [k for k in wp_keys if da_wp_r[k]["success"] and d3_wp_r[k]["failure_type"] == "grasped_wrong_place_or_drop"]
    wp_both_wp = [k for k in wp_keys if d3_wp_r[k]["failure_type"] == "grasped_wrong_place_or_drop" and da_wp_r[k]["failure_type"] == "grasped_wrong_place_or_drop"]

    # 120-ep breakdown per task (including focus tasks!)
    wp_per_task = {}
    for t in all_tasks:
        tk = [k for k in wp_keys if k[1] == t]
        wp_per_task[t] = {
            "n_120": len(tk),
            "d3": _summarize_wp_set(tk, d3_wp_r),
            "d10a": _summarize_wp_set(tk, da_wp_r),
            "d10b": _summarize_wp_set(tk, db_wp_r),
        }

    # Check closed-loop Reader attention stats from reader_attn_{default,shifted}.pkl (D3 vs D10-A vs D10-B)
    attn_summary = {}
    for mk in ("d3_cell_reuse", "d10_diff", "d10_relational"):
        rec_dir = MODELS[mk]["wp_breakdown_dir"]
        sinks, maxws, ents = [], [], []
        for proto in ("default", "shifted"):
            ap = rec_dir / f"reader_attn_{proto}.pkl"
            if not ap.is_file():
                continue
            with open(ap, "rb") as f:
                adata = pickle.load(f)
            if isinstance(adata, list):
                for item in adata:
                    if isinstance(item, dict):
                        if "sink_mass" in item:
                            sinks.append(float(np.mean(item["sink_mass"])))
                        if "max_w" in item:
                            maxws.append(float(np.mean(item["max_w"])))
            elif isinstance(adata, dict):
                attn_summary[mk] = {"keys": list(adata.keys())[:10]}
        if sinks or maxws:
            attn_summary[mk] = {
                "n_items": max(len(sinks), len(maxws)),
                "mean_sink": round(float(np.mean(sinks)), 5) if sinks else None,
                "mean_max_w": round(float(np.mean(maxws)), 4) if maxws else None,
            }

    return {
        "transitions_1000": transitions,
        "d3_succ_d10a_fail_164": _profile_group(k_164, "D3_succ_D10A_fail"),
        "d10a_succ_d3_fail_116": _profile_group(k_116, "D10A_succ_D3_fail"),
        "focus_tasks_combo": {t: per_task[t] for t in FOCUS_TASKS_COMBO},
        "per_task_all10": per_task,
        "replay_120_audit": {
            "parity_vs_official_1000": replay_parity,
            "d3_all_120": _summarize_wp_set(wp_keys, d3_wp_r),
            "d10a_all_120": _summarize_wp_set(wp_keys, da_wp_r),
            "d10b_all_120": _summarize_wp_set(wp_keys, db_wp_r),
            "paired_d3_succ_to_d10a_wp": _summarize_wp_set(wp_d3_succ_da_wp, da_wp_r),
            "paired_d10a_succ_to_d3_wp": _summarize_wp_set(wp_da_succ_d3_wp, d3_wp_r),
            "paired_both_wp_d3": _summarize_wp_set(wp_both_wp, d3_wp_r),
            "paired_both_wp_d10a": _summarize_wp_set(wp_both_wp, da_wp_r),
            "per_task_120": wp_per_task,
            "focus_tasks_120": {t: wp_per_task[t] for t in FOCUS_TASKS_COMBO},
            "reader_attn_120_meta": attn_summary,
        },
    }


def _chain_step1_audit_pair(
    rows_a: Dict[Tuple[str, str, int], Dict[str, Any]],
    rows_b: Dict[Tuple[str, str, int], Dict[str, Any]],
    label_a: str,
    label_b: str,
) -> Dict[str, Any]:
    keys = sorted(rows_a.keys())
    both = [k for k in keys if rows_a[k]["step1_ever"] and rows_b[k]["step1_ever"]]
    a_only = [k for k in keys if rows_a[k]["step1_ever"] and (not rows_b[k]["step1_ever"])]
    b_only = [k for k in keys if (not rows_a[k]["step1_ever"]) and rows_b[k]["step1_ever"]]
    neither = [k for k in keys if (not rows_a[k]["step1_ever"]) and (not rows_b[k]["step1_ever"])]

    def _cell_stats(ckeys: List[Tuple[str, str, int]]) -> Dict[str, Any]:
        if not ckeys:
            return {"n": 0}
        sa = np.array([1 if rows_a[k]["success"] else 0 for k in ckeys])
        sb = np.array([1 if rows_b[k]["success"] else 0 for k in ckeys])
        tasks = np.array([k[1] for k in ckeys])
        reg_a = np.array([1 if rows_a[k]["failure_type"] == "step1_regressed" else 0 for k in ckeys])
        reg_b = np.array([1 if rows_b[k]["failure_type"] == "step1_regressed" else 0 for k in ckeys])
        s1f_a = np.array([1 if rows_a[k]["step1_final"] else 0 for k in ckeys])
        s1f_b = np.array([1 if rows_b[k]["step1_final"] else 0 for k in ckeys])
        s2e_a = np.array([1 if rows_a[k]["step2_ever"] else 0 for k in ckeys])
        s2e_b = np.array([1 if rows_b[k]["step2_ever"] else 0 for k in ckeys])

        succ_both = [k for k in ckeys if rows_a[k]["success"] and rows_b[k]["success"]]
        return {
            "n": len(ckeys),
            "by_proto": dict(Counter(k[0] for k in ckeys)),
            "sr_B_minus_A": _boot_paired_diff_ci(sb, sa, clusters=tasks),
            "sr_A_count": int(sa.sum()),
            "sr_B_count": int(sb.sum()),
            "step1_final_A_pct": round(float(s1f_a.mean() * 100.0), 2),
            "step1_final_B_pct": round(float(s1f_b.mean() * 100.0), 2),
            "step1_regress_B_minus_A": _boot_paired_diff_ci(reg_b, reg_a, clusters=tasks),
            "step2_ever_A_pct": round(float(s2e_a.mean() * 100.0), 2),
            "step2_ever_B_pct": round(float(s2e_b.mean() * 100.0), 2),
            "fail_types_A": dict(Counter(rows_a[k]["failure_type"] for k in ckeys)),
            "fail_types_B": dict(Counter(rows_b[k]["failure_type"] for k in ckeys)),
            "mean_steps_A": round(float(np.mean([rows_a[k]["steps"] for k in ckeys])), 1),
            "mean_steps_B": round(float(np.mean([rows_b[k]["steps"] for k in ckeys])), 1),
            "both_succ_n": len(succ_both),
            "both_succ_steps_A": round(float(np.mean([rows_a[k]["steps"] for k in succ_both])), 1) if succ_both else None,
            "both_succ_steps_B": round(float(np.mean([rows_b[k]["steps"] for k in succ_both])), 1) if succ_both else None,
            "mean_max_w_A": round(float(np.mean([rows_a[k]["mean_max_w"] for k in ckeys])), 4),
            "mean_max_w_B": round(float(np.mean([rows_b[k]["mean_max_w"] for k in ckeys])), 4),
            "by_task": dict(Counter(k[1] for k in ckeys).most_common()),
        }

    # Exact algebraic decomposition of naive conditional gap:
    # P(S_B | S1_B) - P(S_A | S1_A)
    n_s1a = len(both) + len(a_only)
    n_s1b = len(both) + len(b_only)
    p_a_all = sum(rows_a[k]["success"] for k in both + a_only) / max(n_s1a, 1)
    p_b_all = sum(rows_b[k]["success"] for k in both + b_only) / max(n_s1b, 1)
    p_a_both = sum(rows_a[k]["success"] for k in both) / max(len(both), 1)
    p_b_both = sum(rows_b[k]["success"] for k in both) / max(len(both), 1)
    p_a_only = sum(rows_a[k]["success"] for k in a_only) / max(len(a_only), 1) if a_only else 0.0
    p_b_only = sum(rows_b[k]["success"] for k in b_only) / max(len(b_only), 1) if b_only else 0.0

    naive_gap = (p_b_all - p_a_all) * 100.0
    shared_gap = (p_b_both - p_a_both) * 100.0
    selection_bias_component = naive_gap - shared_gap
    # Exact identity:
    # p_b_all - p_a_all = (p_b_both - p_a_both)
    #                   + (len(b_only)/n_s1b) * (p_b_only - p_b_both)
    #                   - (len(a_only)/n_s1a) * (p_a_only - p_a_both)
    b_entry_dilution = (len(b_only) / max(n_s1b, 1)) * (p_b_only - p_b_both) * 100.0
    a_exit_effect = -(len(a_only) / max(n_s1a, 1)) * (p_a_only - p_a_both) * 100.0

    # Per-task breakdown of both_step1 and b_only
    all_tasks = sorted({k[1] for k in keys})
    per_task = {}
    for t in all_tasks:
        tk = [k for k in keys if k[1] == t]
        tb = [k for k in tk if rows_a[k]["step1_ever"] and rows_b[k]["step1_ever"]]
        ta_o = [k for k in tk if rows_a[k]["step1_ever"] and (not rows_b[k]["step1_ever"])]
        tb_o = [k for k in tk if (not rows_a[k]["step1_ever"]) and rows_b[k]["step1_ever"]]
        per_task[t] = {
            "n": len(tk),
            "sr_A_pct": round(100.0 * np.mean([rows_a[k]["success"] for k in tk]), 1),
            "sr_B_pct": round(100.0 * np.mean([rows_b[k]["success"] for k in tk]), 1),
            "s1_A": len(tb) + len(ta_o),
            "s1_B": len(tb) + len(tb_o),
            "both_s1_n": len(tb),
            "both_s1_sr_A_pct": round(100.0 * np.mean([rows_a[k]["success"] for k in tb]), 1) if tb else None,
            "both_s1_sr_B_pct": round(100.0 * np.mean([rows_b[k]["success"] for k in tb]), 1) if tb else None,
            "a_only_s1_n": len(ta_o),
            "a_only_sr_A_pct": round(100.0 * np.mean([rows_a[k]["success"] for k in ta_o]), 1) if ta_o else None,
            "b_only_s1_n": len(tb_o),
            "b_only_sr_B_pct": round(100.0 * np.mean([rows_b[k]["success"] for k in tb_o]), 1) if tb_o else None,
        }

    return {
        "pair": f"{label_a}_vs_{label_b}",
        "counts_2x2": {
            "both_step1": len(both),
            f"{label_a}_only_step1": len(a_only),
            f"{label_b}_only_step1": len(b_only),
            "neither_step1": len(neither),
        },
        "naive_conditional_decomp": {
            f"{label_a}_naive_s2_given_s1_pct": round(p_a_all * 100.0, 2),
            f"{label_b}_naive_s2_given_s1_pct": round(p_b_all * 100.0, 2),
            "naive_gap_pp": round(naive_gap, 2),
            "true_paired_gap_on_both_step1_pp": round(shared_gap, 2),
            "selection_bias_total_pp": round(selection_bias_component, 2),
            "b_newly_entering_dilution_pp": round(b_entry_dilution, 2),
            "a_only_exit_effect_pp": round(a_exit_effect, 2),
            "check_sum_pp": round(shared_gap + b_entry_dilution + a_exit_effect, 2),
        },
        "cells": {
            "both_step1": _cell_stats(both),
            f"{label_a}_only_step1": _cell_stats(a_only),
            f"{label_b}_only_step1": _cell_stats(b_only),
            "neither_step1": _cell_stats(neither),
        },
        "per_task": per_task,
    }


def run_0a2_chain() -> Dict[str, Any]:
    d3 = _load_chain_rows(MODELS["d3_cell_reuse"]["chain_eval_dir"])
    da = _load_chain_rows(MODELS["d10_diff"]["chain_eval_dir"])
    db = _load_chain_rows(MODELS["d10_relational"]["chain_eval_dir"])
    return {
        "d3_vs_d10a": _chain_step1_audit_pair(d3, da, "d3", "d10a"),
        "d3_vs_d10b": _chain_step1_audit_pair(d3, db, "d3", "d10b"),
        "d10a_vs_d10b": _chain_step1_audit_pair(da, db, "d10a", "d10b"),
    }


def main() -> None:
    ensure_dirs()
    res_0a1 = run_0a1_combination()
    res_0a2 = run_0a2_chain()
    out = {"phase0a1_combination": res_0a1, "phase0a2_chain": res_0a2}
    out_path = D101_P0A_DIR / "phase0a_closed_loop_audit.json"
    atomic_write_json(out, out_path)

    # Concise console summary
    print("=== PHASE 0A.1: COMBINATION PAIRED AUDIT (N=1,000) ===")
    t_all = res_0a1["transitions_1000"]["d3_to_d10a"]["all_1000"]
    print("D3 -> D10-A 4x4 (rows=D3, cols=D10-A):")
    for rname, rdict in t_all["matrix_row_A_col_B"].items():
        print(f"  {rname:12s}: {rdict}")
    print("  Paired SR (D10-A - D3):", t_all["paired_sr_B_minus_A"])
    print("  Both-clean-grasp SR (D10-A - D3):", t_all["both_clean_grasp_B_minus_A"])
    for sn in ("bib_300", "non_bib_700", "default_500", "shifted_500"):
        ts = res_0a1["transitions_1000"]["d3_to_d10a"][sn]
        print(f"  [{sn:11s}] D3={ts['paired_sr_B_minus_A']['b_pct']}% -> D10-A={ts['paired_sr_B_minus_A']['a_pct']}% "
              f"(Δ={ts['paired_sr_B_minus_A']['diff_pp']:+.2f}pp, p={ts['paired_sr_B_minus_A']['mcnemar_p']}) | "
              f"D3_succ->D10A_wp={ts['matrix_row_A_col_B']['Success']['wrong_place']}, "
              f"D3_wp->D10A_succ={ts['matrix_row_A_col_B']['wrong_place']['Success']}")
    print("\nFocus tasks (-33 pp):")
    for ft in FOCUS_TASKS_COMBO:
        pt = res_0a1["per_task_all10"][ft]
        print(f"  {ft}")
        print(f"    D3={pt['d3_sr_pct']}% D10-A={pt['d10a_sr_pct']}% D10-B={pt['d10b_sr_pct']}% | "
              f"D3->D10A succ->wp={pt['d3_to_d10a_4x4']['Success']['wrong_place']}, "
              f"wp->succ={pt['d3_to_d10a_4x4']['wrong_place']['Success']} | "
              f"Def={pt['default_d3_d10a_d10b']} Shf={pt['shifted_d3_d10a_d10b']}")
    r120 = res_0a1["replay_120_audit"]
    print("\nPaired 120-ep physical replay:")
    print("  Parity vs official 1000:", r120["parity_vs_official_1000"])
    print("  Paired D3=succ -> D10-A=wp (n=%d): subcats=%s | reasons=%s" % (
        r120["paired_d3_succ_to_d10a_wp"]["n"],
        r120["paired_d3_succ_to_d10a_wp"]["subcats"],
        r120["paired_d3_succ_to_d10a_wp"]["reasons"],
    ))
    print("  Paired D10-A=succ -> D3=wp (n=%d): subcats=%s | reasons=%s" % (
        r120["paired_d10a_succ_to_d3_wp"]["n"],
        r120["paired_d10a_succ_to_d3_wp"]["subcats"],
        r120["paired_d10a_succ_to_d3_wp"]["reasons"],
    ))

    print("\n=== PHASE 0A.2: GOAL CHAIN STEP-1 SELECTION BIAS AUDIT (N=1,000) ===")
    c_da = res_0a2["d3_vs_d10a"]
    print("2x2 Step-1 counts (D3 vs D10-A):", c_da["counts_2x2"])
    print("Exact decomposition:", c_da["naive_conditional_decomp"])
    for cname, cd in c_da["cells"].items():
        if cd.get("n", 0) == 0:
            continue
        sr_d = cd["sr_B_minus_A"]
        rg_d = cd["step1_regress_B_minus_A"]
        print(f"  [{cname:16s}] n={cd['n']:3d} | SR: D3={sr_d['b_pct']:5.2f}% ({cd['sr_A_count']}) vs D10-A={sr_d['a_pct']:5.2f}% ({cd['sr_B_count']}) "
              f"(Δ={sr_d['diff_pp']:+.2f}pp, p={sr_d['mcnemar_p']}) | "
              f"Regress: D3={rg_d['b_pct']:.2f}% vs D10-A={rg_d['a_pct']:.2f}% | "
              f"both_succ steps: D3={cd['both_succ_steps_A']} vs D10-A={cd['both_succ_steps_B']}")
    print(f"\n[Phase 0A DONE] Saved -> {out_path}")


if __name__ == "__main__":
    main()
