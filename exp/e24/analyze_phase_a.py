"""E24 Phase A Statistical Attribution, Reproduction Audit & Publication Figures.

Analyzes all completed E24 Phase A conditions (primary 2x2 A/B/C/D + V100-MatchedU controls
B-Ctrl/D-Ctrl) alongside reference E22 5% (`A-NR`, `A`) and E23 (`O_task_top8`) runs:
  1. Bit-exact `init_sha256` audit across every protocol & against E22/E23.
  2. Complete 5-protocol closed-loop summary (Default, Shifted, Oracle-GT, 3-Proto Mean,
     Counterfactual DFR/WOrig, No-Demo, Pooled 1,831 SR) + Step-1 / Step-2 / failure taxonomy.
  3. Per-episode paired Bootstrap 95% CIs (10,000 resamples) & Exact McNemar p-values for:
       - Delta_video_NoReuse = SR(B) - SR(A)
       - Delta_video_Full    = SR(D) - SR(C)
       - Delta_interaction   = Delta_video_Full - Delta_video_NoReuse
       - Delta_reuse_S5      = SR(C) - SR(A)
       - Delta_reuse_V100    = SR(D) - SR(B)
       - Pool-quality vs Unique-donor-diversity decompositions via B-Ctrl / D-Ctrl
       - Direct reproduction checks vs E23 O_task_top8 (67.89%) and E22 S5 baselines
  4. Publication figures saved under `e24/outputs/figures/`.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from e5.train import atomic_write_json
from e22 import E22_EVAL_DIR, E22_POLICIES_DIR
from e23.analyze_and_report import _extract_policy_val_metrics, _wilson_ci
from e23.donor_diagnosis import E23_DIAG_EVAL_DIR, E23_DIAG_POLICIES_DIR

from . import (
    ALL_PROTOCOLS,
    CONTROL_MATCHU_KEYS,
    DEFAULT_SEED,
    E24_FIGURES_DIR,
    E24_PHASE_A_DIR,
    PHASE_A_CONDITIONS,
    PRIMARY_2X2_KEYS,
    phase_a_eval_dir,
    phase_a_policy_dir,
)


def load_rollout_csv_full(path: Path) -> Dict[Tuple[str, int], Dict[str, Any]]:
    rows: Dict[Tuple[str, int], Dict[str, Any]] = {}
    if not path.is_file():
        return rows
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = (str(r["task"]), int(r["layout"]))
            rows[key] = {
                "task": str(r["task"]),
                "layout": int(r["layout"]),
                "success": r["success"].strip().lower() == "true",
                "dfr": r["demo_following_success"].strip().lower() == "true",
                "orig": r["orig_task_success"].strip().lower() == "true",
                "step1_ever": r["step1_ever"].strip().lower() == "true",
                "step1_final": r["step1_final"].strip().lower() == "true",
                "step2_ever": r["step2_ever"].strip().lower() == "true",
                "failure_type": str(r["failure_type"]),
                "init_sha256": str(r.get("init_sha256", "")),
            }
    return rows


def paired_binary_stats(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 24001,
) -> Dict[str, Any]:
    """Paired stats for B - A in percentage points (10,000 bootstrap + Exact McNemar)."""
    a = a_vals.astype(np.int64)
    b = b_vals.astype(np.int64)
    n = len(a)
    diff = (b - a).astype(np.float64) * 100.0
    wins = int(np.sum((b == 1) & (a == 0)))
    losses = int(np.sum((b == 0) & (a == 1)))
    ties = int(n - wins - losses)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.quantile(boot_means, [0.025, 0.975])
    disc = wins + losses
    p_mcnemar = float(binomtest(min(wins, losses), disc, 0.5).pvalue) if disc > 0 else 1.0
    return {
        "n": int(n),
        "sr_b": round(100.0 * float(b.mean()), 2),
        "sr_a": round(100.0 * float(a.mean()), 2),
        "delta_pp": round(float(diff.mean()), 2),
        "ci_lo_pp": round(float(ci_lo), 2),
        "ci_hi_pp": round(float(ci_hi), 2),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "p_mcnemar": p_mcnemar,
        "significant_95": bool(ci_lo > 0.0 or ci_hi < 0.0),
    }


def paired_interaction_stats(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    c_vals: np.ndarray,
    d_vals: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 24099,
) -> Dict[str, Any]:
    """Paired Difference-in-Differences: [(D - C) - (B - A)] on exact per-episode outcomes."""
    a = a_vals.astype(np.float64)
    b = b_vals.astype(np.float64)
    c = c_vals.astype(np.float64)
    d = d_vals.astype(np.float64)
    n = len(a)
    d_nr = (b - a) * 100.0
    d_full = (d - c) * 100.0
    inter = d_full - d_nr

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_inter = inter[idx].mean(axis=1)
    ci_lo, ci_hi = np.quantile(boot_inter, [0.025, 0.975])
    # Two-sided bootstrap p-value (percentile sign test)
    p_two = float(2.0 * min(np.mean(boot_inter <= 0.0), np.mean(boot_inter >= 0.0)))
    p_two = min(1.0, max(p_two, 1.0 / float(n_boot)))

    # Also exact paired t-style SE for reference
    se = float(inter.std(ddof=1) / math.sqrt(max(n, 1)))
    return {
        "n": int(n),
        "delta_video_noreuse_pp": round(float(d_nr.mean()), 2),
        "delta_video_full_pp": round(float(d_full.mean()), 2),
        "delta_interaction_pp": round(float(inter.mean()), 2),
        "se_pp": round(se, 2),
        "ci_lo_pp": round(float(ci_lo), 2),
        "ci_hi_pp": round(float(ci_hi), 2),
        "p_boot_two_sided": round(p_two, 5),
        "significant_95": bool(ci_lo > 0.0 or ci_hi < 0.0),
    }


def summarize_one_run(
    *,
    policy_dir: Path,
    eval_dir: Path,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Dict[Tuple[str, int], Dict[str, Any]]]]]:
    if not (eval_dir / "default" / "rollout_results.csv").is_file():
        return None, None
    rmap: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]] = {}
    for pr in ALL_PROTOCOLS:
        rmap[pr] = load_rollout_csv_full(eval_dir / pr / "rollout_results.csv")
        if pr != "no_demo" and len(rmap[pr]) == 0:
            return None, None

    def _rate(pr: str, field: str = "dfr") -> Tuple[float, float, float, int]:
        rows = rmap.get(pr, {})
        n = len(rows)
        if n == 0:
            return 0.0, 0.0, 0.0, 0
        s = sum(1 for r in rows.values() if r[field])
        lo, hi = _wilson_ci(s, n)
        return round(100.0 * s / n, 2), round(100.0 * lo, 2), round(100.0 * hi, 2), n

    def_sr, def_lo, def_hi, n_def = _rate("default", "dfr")
    def_s1, _, _, _ = _rate("default", "step1_ever")
    def_s1f, _, _, _ = _rate("default", "step1_final")
    def_s2, _, _, _ = _rate("default", "step2_ever")

    sh_sr, sh_lo, sh_hi, n_sh = _rate("shifted", "dfr")
    sh_s1, _, _, _ = _rate("shifted", "step1_ever")
    sh_s2, _, _, _ = _rate("shifted", "step2_ever")

    og_sr, og_lo, og_hi, n_og = _rate("oracle_gt", "dfr")
    og_s1, _, _, _ = _rate("oracle_gt", "step1_ever")
    og_s2, _, _, _ = _rate("oracle_gt", "step2_ever")

    cf_dfr, cf_lo, cf_hi, n_cf = _rate("counterfactual", "dfr")
    cf_orig, _, _, _ = _rate("counterfactual", "orig")
    cf_s1, _, _, _ = _rate("counterfactual", "step1_ever")
    cf_s2, _, _, _ = _rate("counterfactual", "step2_ever")

    nd_sr, _, _, n_nd = _rate("no_demo", "orig")

    pooled_protos = ("default", "shifted", "oracle_gt", "counterfactual")
    pooled_s = sum(sum(1 for r in rmap[pr].values() if r["dfr"]) for pr in pooled_protos)
    pooled_s1 = sum(sum(1 for r in rmap[pr].values() if r["step1_ever"]) for pr in pooled_protos)
    pooled_s2 = sum(sum(1 for r in rmap[pr].values() if r["step2_ever"]) for pr in pooled_protos)
    pooled_n = sum(len(rmap[pr]) for pr in pooled_protos)
    p_lo, p_hi = _wilson_ci(pooled_s, pooled_n)

    # Conditional Step-2 completion given Step-1 reached (i.e. full success | step1_ever)
    def _cond_s2(pr: str) -> float:
        rows = rmap[pr].values()
        s1 = [r for r in rows if r["step1_ever"]]
        if not s1:
            return 0.0
        return round(100.0 * sum(1 for r in s1 if r["dfr"]) / len(s1), 2)

    pooled_s1_rows = [r for pr in pooled_protos for r in rmap[pr].values() if r["step1_ever"]]
    pooled_s2_given_s1 = (
        round(100.0 * sum(1 for r in pooled_s1_rows if r["dfr"]) / len(pooled_s1_rows), 2)
        if pooled_s1_rows
        else 0.0
    )

    fb_def = dict(Counter(r["failure_type"] for r in rmap["default"].values()))
    fb_og = dict(Counter(r["failure_type"] for r in rmap["oracle_gt"].values()))
    fb_pool = dict(Counter(r["failure_type"] for pr in pooled_protos for r in rmap[pr].values()))

    # Per-task breakdown on Default & Pooled
    tasks = sorted({r["task"] for r in rmap["default"].values()})
    per_task: Dict[str, Dict[str, float]] = {}
    for t in tasks:
        t_def = [r for r in rmap["default"].values() if r["task"] == t]
        t_pool = [r for pr in pooled_protos for r in rmap[pr].values() if r["task"] == t]
        per_task[t] = {
            "default_sr": round(100.0 * sum(1 for r in t_def if r["dfr"]) / max(len(t_def), 1), 2),
            "pooled_sr": round(100.0 * sum(1 for r in t_pool if r["dfr"]) / max(len(t_pool), 1), 2),
            "default_n": len(t_def),
            "pooled_n": len(t_pool),
        }

    val_m = _extract_policy_val_metrics(policy_dir)
    summary = {
        "default_sr": def_sr,
        "default_ci": [def_lo, def_hi],
        "default_n": n_def,
        "default_step1_ever": def_s1,
        "default_step1_final": def_s1f,
        "default_step2_ever": def_s2,
        "default_s2_given_s1": _cond_s2("default"),
        "shifted_sr": sh_sr,
        "shifted_ci": [sh_lo, sh_hi],
        "shifted_n": n_sh,
        "shifted_step1_ever": sh_s1,
        "shifted_step2_ever": sh_s2,
        "oracle_gt_sr": og_sr,
        "oracle_gt_ci": [og_lo, og_hi],
        "oracle_gt_n": n_og,
        "oracle_gt_step1_ever": og_s1,
        "oracle_gt_step2_ever": og_s2,
        "oracle_gt_s2_given_s1": _cond_s2("oracle_gt"),
        "mean_3proto": round((def_sr + sh_sr + og_sr) / 3.0, 2),
        "cf_dfr": cf_dfr,
        "cf_ci": [cf_lo, cf_hi],
        "cf_wrong_orig": cf_orig,
        "cf_n": n_cf,
        "cf_step1_ever": cf_s1,
        "cf_step2_ever": cf_s2,
        "no_demo_sr": nd_sr,
        "no_demo_n": n_nd,
        "demo_sens_gap_pp": round(def_sr - nd_sr, 2),
        "pooled_all_sr": round(100.0 * pooled_s / max(pooled_n, 1), 2),
        "pooled_all_ci": [round(100.0 * p_lo, 2), round(100.0 * p_hi, 2)],
        "pooled_n": pooled_n,
        "pooled_step1_ever": round(100.0 * pooled_s1 / max(pooled_n, 1), 2),
        "pooled_step2_ever": round(100.0 * pooled_s2 / max(pooled_n, 1), 2),
        "pooled_s2_given_s1": pooled_s2_given_s1,
        "step1_only_timeout_def_pct": round(100.0 * fb_def.get("step1_only_timeout", 0) / max(n_def, 1), 2),
        "grasped_no_subgoal_def_pct": round(100.0 * fb_def.get("grasped_no_subgoal", 0) / max(n_def, 1), 2),
        "step1_only_timeout_pool_pct": round(100.0 * fb_pool.get("step1_only_timeout", 0) / max(pooled_n, 1), 2),
        "grasped_no_subgoal_pool_pct": round(100.0 * fb_pool.get("grasped_no_subgoal", 0) / max(pooled_n, 1), 2),
        "failure_breakdown_default": fb_def,
        "failure_breakdown_oracle_gt": fb_og,
        "failure_breakdown_pooled": fb_pool,
        "per_task": per_task,
        **val_m,
    }
    return summary, rmap


def _aligned_vectors(
    rmap_a: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]],
    rmap_b: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]],
    proto: str,
) -> Tuple[np.ndarray, np.ndarray]:
    if proto == "pooled_all":
        av, bv = [], []
        for pr in ("default", "shifted", "oracle_gt", "counterfactual"):
            keys = sorted(set(rmap_a[pr].keys()) & set(rmap_b[pr].keys()))
            av.extend(int(rmap_a[pr][k]["dfr"]) for k in keys)
            bv.extend(int(rmap_b[pr][k]["dfr"]) for k in keys)
        return np.array(av, dtype=np.int64), np.array(bv, dtype=np.int64)
    if proto == "3proto_pooled":
        av, bv = [], []
        for pr in ("default", "shifted", "oracle_gt"):
            keys = sorted(set(rmap_a[pr].keys()) & set(rmap_b[pr].keys()))
            av.extend(int(rmap_a[pr][k]["dfr"]) for k in keys)
            bv.extend(int(rmap_b[pr][k]["dfr"]) for k in keys)
        return np.array(av, dtype=np.int64), np.array(bv, dtype=np.int64)
    keys = sorted(set(rmap_a[proto].keys()) & set(rmap_b[proto].keys()))
    av = np.array([int(rmap_a[proto][k]["dfr"]) for k in keys], dtype=np.int64)
    bv = np.array([int(rmap_b[proto][k]["dfr"]) for k in keys], dtype=np.int64)
    return av, bv


def _aligned_four_vectors(
    rmaps: List[Dict[str, Dict[Tuple[str, int], Dict[str, Any]]]],
    proto: str,
) -> List[np.ndarray]:
    if proto == "pooled_all":
        protos = ("default", "shifted", "oracle_gt", "counterfactual")
    elif proto == "3proto_pooled":
        protos = ("default", "shifted", "oracle_gt")
    else:
        protos = (proto,)
    vecs = [[] for _ in rmaps]
    for pr in protos:
        common = set(rmaps[0][pr].keys())
        for rm in rmaps[1:]:
            common &= set(rm[pr].keys())
        for k in sorted(common):
            for idx, rm in enumerate(rmaps):
                vecs[idx].append(int(rm[pr][k]["dfr"]))
    return [np.array(v, dtype=np.int64) for v in vecs]


def _audit_init_sha256(
    all_rmaps: Dict[str, Dict[str, Dict[Tuple[str, int], Dict[str, Any]]]],
) -> Dict[str, Any]:
    """Verify exact init_sha256 parity across every condition & protocol."""
    ref_key = next(iter(all_rmaps.keys()))
    ref = all_rmaps[ref_key]
    mismatches = 0
    checked = 0
    for ckey, rmap in all_rmaps.items():
        if ckey == ref_key:
            continue
        for pr in ALL_PROTOCOLS:
            common = sorted(set(ref[pr].keys()) & set(rmap[pr].keys()))
            for k in common:
                checked += 1
                if ref[pr][k]["init_sha256"] != rmap[pr][k]["init_sha256"]:
                    mismatches += 1
    return {
        "reference_condition": ref_key,
        "conditions_audited": list(all_rmaps.keys()),
        "episode_pairs_checked": checked,
        "mismatches": mismatches,
        "status": "PASSED" if mismatches == 0 else "FAILED",
    }


def make_phase_a_figures(
    summaries: Dict[str, Dict[str, Any]],
    paired: Dict[str, Dict[str, Any]],
    interactions: Dict[str, Dict[str, Any]],
) -> None:
    E24_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 1: 2x2 Causal Factorial & Matched-U Control across Protocols
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left panel: 2x2 Pooled SR + Matched-U Decomposition
    ax = axes[0]
    has_ctrl = (
        "B_ctrl_noreuse_v100_matchu" in summaries
        and "D_ctrl_full_v100_matchu" in summaries
    )
    if has_ctrl:
        x_labels = ["S5 Pool\n(u=1.33, K=8)", "V100-MatchedU\n(u=1.33, K=8)", "V100 Pool\n(u=8.00, K=8)"]
        nr_keys = ["A_noreuse_s5_k8", "B_ctrl_noreuse_v100_matchu", "B_noreuse_v100_k8"]
        full_keys = ["C_full_s5_k8", "D_ctrl_full_v100_matchu", "D_full_v100_k8"]
    else:
        x_labels = ["S5 Pool\n(u=1.33, K=8)", "V100 Pool\n(u=8.00, K=8)"]
        nr_keys = ["A_noreuse_s5_k8", "B_noreuse_v100_k8"]
        full_keys = ["C_full_s5_k8", "D_full_v100_k8"]

    xs = np.arange(len(x_labels))
    w = 0.34
    nr_vals = [summaries[k]["pooled_all_sr"] for k in nr_keys]
    nr_err = [[summaries[k]["pooled_all_sr"] - summaries[k]["pooled_all_ci"][0] for k in nr_keys],
              [summaries[k]["pooled_all_ci"][1] - summaries[k]["pooled_all_sr"] for k in nr_keys]]
    full_vals = [summaries[k]["pooled_all_sr"] for k in full_keys]
    full_err = [[summaries[k]["pooled_all_sr"] - summaries[k]["pooled_all_ci"][0] for k in full_keys],
                [summaries[k]["pooled_all_ci"][1] - summaries[k]["pooled_all_sr"] for k in full_keys]]

    b1 = ax.bar(xs - w / 2, nr_vals, w, yerr=nr_err, capsize=4, label="G2-NoReuse", color="#4c78a8", edgecolor="black", linewidth=0.7)
    b2 = ax.bar(xs + w / 2, full_vals, w, yerr=full_err, capsize=4, label="G2 Full (+Cross-Demo Reuse)", color="#e45756", edgecolor="black", linewidth=0.7)
    if "Ref_E23_O_task_top8" in summaries:
        ax.axhline(summaries["Ref_E23_O_task_top8"]["pooled_all_sr"], color="#2ca02c", linestyle="--", linewidth=1.3, label=f"E23 Oracle-Task Ref ({summaries['Ref_E23_O_task_top8']['pooled_all_sr']:.2f}%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Pooled Closed-Loop SR (%, n=1,831)")
    ax.set_ylim(40, 82)
    ax.set_title("Phase A: Unlabeled Video Pool × Cross-Demo Reuse (Pooled SR)")
    ax.legend(loc="lower right", fontsize=8.5)

    # Right panel: Per-Protocol breakdown for A, B, C, D
    ax2 = axes[1]
    protos = [("default_sr", "Default\n(500)"), ("shifted_sr", "Shifted\n(500)"), ("oracle_gt_sr", "Oracle-GT\n(331)"), ("cf_dfr", "CF DFR\n(500)"), ("pooled_all_sr", "Pooled\n(1,831)")]
    xp = np.arange(len(protos))
    bw = 0.19
    cond_styles = [
        ("A_noreuse_s5_k8", "A: NoReuse × S5", "#9ecae1"),
        ("B_noreuse_v100_k8", "B: NoReuse × V100", "#3182bd"),
        ("C_full_s5_k8", "C: Full × S5", "#fcae91"),
        ("D_full_v100_k8", "D: Full × V100", "#de2d26"),
    ]
    for ci, (ckey, clab, ccol) in enumerate(cond_styles):
        vals = [summaries[ckey][pk] for pk, _ in protos]
        ax2.bar(xp + (ci - 1.5) * bw, vals, bw, label=clab, color=ccol, edgecolor="black", linewidth=0.5)
    ax2.set_xticks(xp)
    ax2.set_xticklabels([pl for _, pl in protos])
    ax2.set_ylabel("Closed-Loop Success Rate (%)")
    ax2.set_ylim(40, 82)
    ax2.set_title("Primary 2×2 Across All Closed-Loop Protocols")
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(E24_FIGURES_DIR / "fig1_phase_a_2x2_causal.png", dpi=180)
    plt.close(fig)

    # Fig 2: Causal Contrast Forest Plot (Delta_video, Delta_interaction, Pool Quality vs Diversity)
    contrast_items: List[Tuple[str, float, float, float, str]] = []
    if "Delta_video_NoReuse" in paired:
        r = paired["Delta_video_NoReuse"]["pooled_all"]
        contrast_items.append(("Δvideo (G2-NoReuse: B - A)", r["delta_pp"], r["ci_lo_pp"], r["ci_hi_pp"], "#3182bd"))
    if "Delta_video_Full" in paired:
        r = paired["Delta_video_Full"]["pooled_all"]
        contrast_items.append(("Δvideo (G2 Full: D - C)", r["delta_pp"], r["ci_lo_pp"], r["ci_hi_pp"], "#de2d26"))
    if "primary_2x2" in interactions:
        r = interactions["primary_2x2"]["pooled_all"]
        contrast_items.append(("Δinteraction = ΔFull - ΔNoReuse", r["delta_interaction_pp"], r["ci_lo_pp"], r["ci_hi_pp"], "#756bb1"))
    if "Delta_reuse_S5" in paired:
        r = paired["Delta_reuse_S5"]["pooled_all"]
        contrast_items.append(("Δreuse on S5 (C - A)", r["delta_pp"], r["ci_lo_pp"], r["ci_hi_pp"], "#636363"))
    if "Delta_reuse_V100" in paired:
        r = paired["Delta_reuse_V100"]["pooled_all"]
        contrast_items.append(("Δreuse on V100 (D - B)", r["delta_pp"], r["ci_lo_pp"], r["ci_hi_pp"], "#252525"))
    if "Delta_pool_quality_NoReuse" in paired:
        r = paired["Delta_pool_quality_NoReuse"]["pooled_all"]
        contrast_items.append(("Pool Quality @ u=1.33 (NoReuse: B-Ctrl - A)", r["delta_pp"], r["ci_lo_pp"], r["ci_hi_pp"], "#6baed6"))
        r2 = paired["Delta_diversity_NoReuse"]["pooled_all"]
        contrast_items.append(("Donor Diversity u=8 vs 1.33 (NoReuse: B - B-Ctrl)", r2["delta_pp"], r2["ci_lo_pp"], r2["ci_hi_pp"], "#08519c"))
    if "Delta_pool_quality_Full" in paired:
        r = paired["Delta_pool_quality_Full"]["pooled_all"]
        contrast_items.append(("Pool Quality @ u=1.33 (Full: D-Ctrl - C)", r["delta_pp"], r["ci_lo_pp"], r["ci_hi_pp"], "#fb6a4a"))
        r2 = paired["Delta_diversity_Full"]["pooled_all"]
        contrast_items.append(("Donor Diversity u=8 vs 1.33 (Full: D - D-Ctrl)", r2["delta_pp"], r2["ci_lo_pp"], r2["ci_hi_pp"], "#a50f15"))

    if contrast_items:
        fig, ax = plt.subplots(figsize=(9.5, 0.58 * len(contrast_items) + 1.6))
        ys = np.arange(len(contrast_items))[::-1]
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
        for y, (lbl, est, lo, hi, col) in zip(ys, contrast_items):
            ax.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt="o", color=col, ecolor=col, capsize=4, markersize=7, linewidth=2.0)
            ax.text(hi + 0.4, y, f"{est:+.2f} pp [{lo:+.2f}, {hi:+.2f}]", va="center", fontsize=8.8)
        ax.set_yticks(ys)
        ax.set_yticklabels([x[0] for x in contrast_items])
        ax.set_xlabel("Paired Difference in Pooled SR (percentage points, 95% Bootstrap CI, n=1,831)")
        ax.set_title("E24 Phase A: Paired Causal Effect Decomposition (Seed 42)")
        lo_min = min(x[2] for x in contrast_items) - 2.0
        hi_max = max(x[3] for x in contrast_items) + 8.5
        ax.set_xlim(min(lo_min, -6.0), max(hi_max, 14.0))
        fig.tight_layout()
        fig.savefig(E24_FIGURES_DIR / "fig2_phase_a_causal_effects.png", dpi=180)
        plt.close(fig)

    # Fig 3: Step-1 / Step-2 & Failure Mode Attribution
    keys_avail = [k for k in (list(PRIMARY_2X2_KEYS) + list(CONTROL_MATCHU_KEYS)) if k in summaries]
    if keys_avail:
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
        ax = axes[0]
        xs = np.arange(len(keys_avail))
        s1_vals = [summaries[k]["pooled_step1_ever"] for k in keys_avail]
        sr_vals = [summaries[k]["pooled_all_sr"] for k in keys_avail]
        s2g1_vals = [summaries[k]["pooled_s2_given_s1"] for k in keys_avail]
        w = 0.26
        ax.bar(xs - w, s1_vals, w, label="Step-1 Reached (%)", color="#74c476", edgecolor="black", linewidth=0.5)
        ax.bar(xs, s2g1_vals, w, label="Full Success | Step-1 (%)", color="#fd8d3c", edgecolor="black", linewidth=0.5)
        ax.bar(xs + w, sr_vals, w, label="Full 2-Step Pooled SR (%)", color="#3182bd", edgecolor="black", linewidth=0.5)
        ax.set_xticks(xs)
        ax.set_xticklabels([PHASE_A_CONDITIONS[k].cell_label + "\n" + PHASE_A_CONDITIONS[k].encoder_label for k in keys_avail], fontsize=8.5)
        ax.set_ylabel("Rate (%, n=1,831)")
        ax.set_ylim(0, 102)
        ax.set_title("Step-1 vs Conditional Step-2 Completion (Pooled)")
        ax.legend(fontsize=8.5)

        ax2 = axes[1]
        fail_types = ["success", "step1_only_timeout", "grasped_no_subgoal", "step1_regressed", "never_grasped", "wrong_task_executed"]
        fail_colors = ["#2ca02c", "#ff7f0e", "#d62728", "#9467bd", "#8c564b", "#17becf"]
        bottom = np.zeros(len(keys_avail))
        for ft, fc in zip(fail_types, fail_colors):
            vals = np.array([
                100.0 * summaries[k]["failure_breakdown_pooled"].get(ft, 0) / max(summaries[k]["pooled_n"], 1)
                for k in keys_avail
            ])
            ax2.bar(xs, vals, 0.55, bottom=bottom, label=ft, color=fc, edgecolor="white", linewidth=0.4)
            bottom += vals
        ax2.set_xticks(xs)
        ax2.set_xticklabels([PHASE_A_CONDITIONS[k].cell_label + "\n" + PHASE_A_CONDITIONS[k].encoder_label for k in keys_avail], fontsize=8.5)
        ax2.set_ylabel("Outcome Share (%, n=1,831)")
        ax2.set_ylim(0, 102)
        ax2.set_title("Pooled Physical Outcome & Failure Taxonomy")
        ax2.legend(loc="upper right", fontsize=7.5)
        fig.tight_layout()
        fig.savefig(E24_FIGURES_DIR / "fig3_phase_a_step1_step2_failures.png", dpi=180)
        plt.close(fig)


def analyze_phase_a(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    E24_PHASE_A_DIR.mkdir(parents=True, exist_ok=True)
    summaries: Dict[str, Dict[str, Any]] = {}
    rmaps: Dict[str, Dict[str, Dict[Tuple[str, int], Dict[str, Any]]]] = {}

    for ckey in list(PRIMARY_2X2_KEYS) + list(CONTROL_MATCHU_KEYS):
        s, rm = summarize_one_run(
            policy_dir=phase_a_policy_dir(ckey, seed),
            eval_dir=phase_a_eval_dir(ckey, seed),
        )
        if s is not None and rm is not None:
            summaries[ckey] = s
            rmaps[ckey] = rm

    # Reference runs from E22 and E23 for reproduction comparison (never conflated with E24 unified 2x2)
    refs = [
        ("Ref_E22_A_NR_S5", E22_POLICIES_DIR / "g2_no_reuse" / "pct005" / f"seed{seed}", E22_EVAL_DIR / "g2_no_reuse" / "pct005" / f"seed{seed}"),
        ("Ref_E22_A_Full_S5", E22_POLICIES_DIR / "e19_g2" / "pct005" / f"seed{seed}", E22_EVAL_DIR / "e19_g2" / "pct005" / f"seed{seed}"),
        ("Ref_E23_O_task_top8", E23_DIAG_POLICIES_DIR / "O_task_top8" / f"seed{seed}", E23_DIAG_EVAL_DIR / "O_task_top8" / f"seed{seed}"),
    ]
    for rkey, pdir, edir in refs:
        s, rm = summarize_one_run(policy_dir=pdir, eval_dir=edir)
        if s is not None and rm is not None:
            summaries[rkey] = s
            rmaps[rkey] = rm

    init_audit = _audit_init_sha256(rmaps) if rmaps else {"status": "EMPTY"}

    protos_eval = ("default", "shifted", "oracle_gt", "counterfactual", "3proto_pooled", "pooled_all")
    pair_specs = [
        ("Delta_video_NoReuse", "A_noreuse_s5_k8", "B_noreuse_v100_k8"),
        ("Delta_video_Full", "C_full_s5_k8", "D_full_v100_k8"),
        ("Delta_reuse_S5", "A_noreuse_s5_k8", "C_full_s5_k8"),
        ("Delta_reuse_V100", "B_noreuse_v100_k8", "D_full_v100_k8"),
        ("Delta_pool_quality_NoReuse", "A_noreuse_s5_k8", "B_ctrl_noreuse_v100_matchu"),
        ("Delta_diversity_NoReuse", "B_ctrl_noreuse_v100_matchu", "B_noreuse_v100_k8"),
        ("Delta_pool_quality_Full", "C_full_s5_k8", "D_ctrl_full_v100_matchu"),
        ("Delta_diversity_Full", "D_ctrl_full_v100_matchu", "D_full_v100_k8"),
        ("Delta_reuse_V100_MatchedU", "B_ctrl_noreuse_v100_matchu", "D_ctrl_full_v100_matchu"),
        ("Repro_D_vs_E23_O_task_top8", "Ref_E23_O_task_top8", "D_full_v100_k8"),
        ("Repro_C_vs_E22_A_Full", "Ref_E22_A_Full_S5", "C_full_s5_k8"),
        ("Repro_A_vs_E22_A_NR", "Ref_E22_A_NR_S5", "A_noreuse_s5_k8"),
    ]
    paired: Dict[str, Dict[str, Any]] = {}
    for pname, ka, kb in pair_specs:
        if ka in rmaps and kb in rmaps:
            paired[pname] = {}
            for pr in protos_eval:
                va, vb = _aligned_vectors(rmaps[ka], rmaps[kb], pr)
                paired[pname][pr] = paired_binary_stats(va, vb)

    interactions: Dict[str, Dict[str, Any]] = {}
    inter_specs = [
        ("primary_2x2", "A_noreuse_s5_k8", "B_noreuse_v100_k8", "C_full_s5_k8", "D_full_v100_k8"),
        ("pool_quality_matchu", "A_noreuse_s5_k8", "B_ctrl_noreuse_v100_matchu", "C_full_s5_k8", "D_ctrl_full_v100_matchu"),
        ("diversity_k8_vs_matchu", "B_ctrl_noreuse_v100_matchu", "B_noreuse_v100_k8", "D_ctrl_full_v100_matchu", "D_full_v100_k8"),
    ]
    for iname, ka, kb, kc, kd in inter_specs:
        if all(k in rmaps for k in (ka, kb, kc, kd)):
            interactions[iname] = {}
            for pr in protos_eval:
                va, vb, vc, vd = _aligned_four_vectors([rmaps[ka], rmaps[kb], rmaps[kc], rmaps[kd]], pr)
                interactions[iname][pr] = paired_interaction_stats(va, vb, vc, vd)

    if all(k in summaries for k in PRIMARY_2X2_KEYS):
        make_phase_a_figures(summaries, paired, interactions)

    out = {
        "seed": seed,
        "init_sha256_audit": init_audit,
        "conditions": summaries,
        "paired_contrasts": paired,
        "interactions": interactions,
    }
    atomic_write_json(out, E24_PHASE_A_DIR / "phase_a_summary.json")

    # Write flat CSV table
    csv_rows: List[Dict[str, Any]] = []
    for k, s in summaries.items():
        row = {"condition": k}
        for fk, fv in s.items():
            if not isinstance(fv, (dict, list)):
                row[fk] = fv
        csv_rows.append(row)
    if csv_rows:
        with open(E24_PHASE_A_DIR / "phase_a_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)

    print(f"[E24 Analyze] init_sha256 audit: {init_audit['status']} (mismatches={init_audit.get('mismatches', 'N/A')})")
    for k, s in summaries.items():
        print(
            f"  {k:30s} | ValMSE={s['val_cross_mse10']:.5f} (step {s['best_step']:5d}) | "
            f"Def={s['default_sr']:5.2f}% Sh={s['shifted_sr']:5.2f}% OGT={s['oracle_gt_sr']:5.2f}% "
            f"3Proto={s['mean_3proto']:5.2f}% CF={s['cf_dfr']:5.2f}% ND={s['no_demo_sr']:4.2f}% | "
            f"Pooled={s['pooled_all_sr']:5.2f}% | S1={s['pooled_step1_ever']:5.2f}% S2|S1={s['pooled_s2_given_s1']:5.2f}%"
        )
    if "primary_2x2" in interactions:
        p = interactions["primary_2x2"]["pooled_all"]
        print(
            f"\n[E24 Primary 2x2 Pooled (n={p['n']})]\n"
            f"  Delta_video_NoReuse (B-A) = {p['delta_video_noreuse_pp']:+.2f} pp "
            f"(CI {paired['Delta_video_NoReuse']['pooled_all']['ci_lo_pp']:+.2f}, {paired['Delta_video_NoReuse']['pooled_all']['ci_hi_pp']:+.2f}; McNemar p={paired['Delta_video_NoReuse']['pooled_all']['p_mcnemar']:.3e})\n"
            f"  Delta_video_Full    (D-C) = {p['delta_video_full_pp']:+.2f} pp "
            f"(CI {paired['Delta_video_Full']['pooled_all']['ci_lo_pp']:+.2f}, {paired['Delta_video_Full']['pooled_all']['ci_hi_pp']:+.2f}; McNemar p={paired['Delta_video_Full']['pooled_all']['p_mcnemar']:.3e})\n"
            f"  Delta_interaction         = {p['delta_interaction_pp']:+.2f} pp "
            f"(CI {p['ci_lo_pp']:+.2f}, {p['ci_hi_pp']:+.2f}; p_boot={p['p_boot_two_sided']:.4f})"
        )
    return out


if __name__ == "__main__":
    analyze_phase_a()
