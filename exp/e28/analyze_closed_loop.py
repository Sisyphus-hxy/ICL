"""E28-CL Comprehensive Paired Statistical Analysis & Publication Figures.

Loads paired closed-loop LIBERO Goal Chain rollout results (`default`, `shifted`, `oracle_gt`)
from `exp/e28/outputs/closed_loop/<subdir>/`, verifies 100% cryptographic `init_sha256`
trial alignment, computes pooled & 3-proto metrics, per-trial paired 10,000-sample bootstrap
95% CIs, exact two-sided McNemar p-values, Demo-mask recovery analysis (`A=1 & B=0`),
per-task breakdowns, concrete case studies, and 4 publication-grade figures.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import E28_CLOSED_LOOP_DIR, E28_FIGURES_DIR

PROTOCOLS = ["default", "shifted", "oracle_gt"]
PRIMARY_CONDS = [
    "A_intact_no_mem",
    "B_masked_no_mem",
    "C_masked_e27_blind",
    "D_masked_rand_mem",
    "E_masked_wrong_task",
    "F_no_demo_mem_only",
]
DIAG_CONDS = [
    "C2_masked_e27_direct",
    "F_blind_no_demo",
    "F_rand_no_demo",
]
COND_LABELS = {
    "A_intact_no_mem": "A: Intact Demo\n(No Mem)",
    "B_masked_no_mem": "B: Masked Demo\n(No Mem)",
    "C_masked_e27_blind": "C: Masked Demo\n+ E27 Blind Mem",
    "D_masked_rand_mem": "D: Masked Demo\n+ Random Mem",
    "E_masked_wrong_task": "E: Masked Demo\n+ Wrong-Task Mem",
    "F_no_demo_mem_only": "F: No Demo\n+ E27 Mem-Only",
    "C2_masked_e27_direct": "C2 (Diag): Masked\n+ E27 Direct Mem",
    "F_blind_no_demo": "F_blind (Diag): No Demo\n+ E27 Blind Mem",
    "F_rand_no_demo": "F_rand (Diag): No Demo\n+ Random Mem",
}
SHORT_TASK = {
    "open_the_middle_drawer_of_the_cabinet_and_then_put_the_cream_cheese_on_the_stove": "MidDrawer->CheeseStove",
    "open_the_top_drawer_and_then_put_the_wine_bottle_on_top_of_the_cabinet": "TopDrawer->WineCab",
    "push_the_plate_to_the_front_of_the_stove_and_then_put_the_bowl_on_the_plate": "PushPlate->BowlPlate",
    "put_the_bowl_on_the_plate_and_then_put_the_cream_cheese_in_the_bowl": "BowlPlate->CheeseBowl",
    "put_the_bowl_on_top_of_the_cabinet_and_then_put_the_cream_cheese_on_the_plate": "BowlCab->CheesePlate",
    "put_the_cream_cheese_on_the_plate_and_then_put_the_bowl_on_the_cream_cheese": "CheesePlate->BowlCheese",
    "put_the_cream_cheese_on_top_of_the_cabinet_and_then_put_the_wine_bottle_in_the_bowl": "CheeseCab->WineBowl",
    "put_the_wine_bottle_in_front_of_the_stove_and_then_put_the_bowl_on_the_stove": "WineStove->BowlStove",
    "put_the_wine_bottle_on_the_rack_and_then_put_the_bowl_on_top_of_the_cabinet": "WineRack->BowlCab",
    "turn_on_the_stove_and_then_put_the_bowl_on_the_stove": "StoveOn->BowlStove",
}


def _b(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() == "true"


def exact_mcnemar_p(wins: int, losses: int) -> float:
    """Exact two-sided binomial (McNemar) p-value on discordant pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    # Sum_{i=0..k} C(n, i) * 0.5^n * 2 using log-gamma for numerical stability
    log_half_n = -n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_c = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        tail += math.exp(log_c + log_half_n)
    return float(min(1.0, 2.0 * tail))


def paired_bootstrap_ci(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 2028
) -> Dict[str, Any]:
    """Paired bootstrap 95% CI + exact McNemar p-value for `(a - b)` in percentage points."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1
    n = len(a)
    diff = a - b
    mean_pp = float(100.0 * diff.mean())
    wins = int(np.sum((a == 1) & (b == 0)))
    losses = int(np.sum((a == 0) & (b == 1)))
    both_ok = int(np.sum((a == 1) & (b == 1)))
    both_fail = int(np.sum((a == 0) & (b == 0)))

    rng = np.random.default_rng(seed)
    # Multinomial resampling on the 4 paired contingency outcomes (exact & super fast!)
    probs = np.array([both_ok, wins, losses, both_fail], dtype=np.float64) / max(n, 1)
    draws = rng.multinomial(n, probs, size=n_boot)  # (n_boot, 4)
    boot_pp = 100.0 * (draws[:, 1] - draws[:, 2]) / max(n, 1)
    lo, hi = np.percentile(boot_pp, [2.5, 97.5])
    p_val = exact_mcnemar_p(wins, losses)
    return {
        "n": n,
        "a_rate_pct": round(100.0 * float(a.mean()), 2),
        "b_rate_pct": round(100.0 * float(b.mean()), 2),
        "delta_pp": round(mean_pp, 2),
        "ci95_lo_pp": round(float(lo), 2),
        "ci95_hi_pp": round(float(hi), 2),
        "wins": wins,
        "losses": losses,
        "both_ok": both_ok,
        "both_fail": both_fail,
        "mcnemar_p": float(p_val),
    }


def load_condition_data(
    eval_root: Path, cond: str, protocols: List[str]
) -> Optional[Dict[str, Any]]:
    per_proto: Dict[str, Dict[str, Dict[str, Any]]] = {}
    telemetry: Dict[str, Dict[str, Any]] = {}
    for proto in protocols:
        csv_p = eval_root / cond / proto / "rollout_results.csv"
        if not csv_p.is_file():
            return None
        with open(csv_p) as f:
            rows = {}
            for r in csv.DictReader(f):
                rows[r["name"]] = r
        per_proto[proto] = rows
        tp = eval_root / cond / proto / "server_telemetry.json"
        if tp.is_file():
            telemetry[proto] = json.loads(tp.read_text())
    return {"per_proto": per_proto, "telemetry": telemetry}


def compute_metrics_for_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}
    n_succ = sum(_b(r["success"]) for r in rows)
    n_s1_ever = sum(_b(r["step1_ever"]) for r in rows)
    n_s1_fin = sum(_b(r["step1_final"]) for r in rows)
    n_s2_ever = sum(_b(r["step2_ever"]) for r in rows)
    n_s2_given_s1 = sum(_b(r["step1_ever"]) and _b(r["step2_ever"]) for r in rows)
    n_succ_given_s1 = sum(_b(r["step1_ever"]) and _b(r["success"]) for r in rows)
    fails = Counter(r["failure_type"] for r in rows)
    n_never_grasp = fails.get("never_grasped_or_approach_fail", 0)
    n_engaged = n - n_never_grasp  # Grasp / object contact engagement
    succ_steps = [int(r["steps"]) for r in rows if _b(r["success"])]
    return {
        "n": n,
        "successes": n_succ,
        "sr_pct": round(100.0 * n_succ / n, 2),
        "step1_ever_pct": round(100.0 * n_s1_ever / n, 2),
        "step1_final_pct": round(100.0 * n_s1_fin / n, 2),
        "step2_ever_pct": round(100.0 * n_s2_ever / n, 2),
        "step2_given_s1_pct": round(100.0 * n_s2_given_s1 / max(n_s1_ever, 1), 2),
        "succ_given_s1_pct": round(100.0 * n_succ_given_s1 / max(n_s1_ever, 1), 2),
        "grasp_engage_pct": round(100.0 * n_engaged / n, 2),
        "step1_only_timeout_n": fails.get("step1_only_timeout", 0),
        "step1_only_timeout_pct": round(100.0 * fails.get("step1_only_timeout", 0) / n, 2),
        "step1_regressed_pct": round(100.0 * fails.get("step1_regressed", 0) / n, 2),
        "grasped_no_subgoal_pct": round(100.0 * fails.get("grasped_no_subgoal", 0) / n, 2),
        "wrong_task_pct": round(100.0 * fails.get("wrong_task_executed", 0) / n, 2),
        "never_grasped_pct": round(100.0 * n_never_grasp / n, 2),
        "mean_steps_on_success": round(float(np.mean(succ_steps)), 1) if succ_steps else 0.0,
        "failure_counts": dict(fails),
    }


def make_figures(analysis: Dict[str, Any], fig_dir: Path) -> List[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 160,
        }
    )
    saved: List[str] = []
    conds = [c for c in PRIMARY_CONDS if c in analysis["conditions"]]
    colors = {
        "A_intact_no_mem": "#2B5B84",
        "B_masked_no_mem": "#7F8C8D",
        "C_masked_e27_blind": "#27AE60",
        "D_masked_rand_mem": "#E67E22",
        "E_masked_wrong_task": "#C0392B",
        "F_no_demo_mem_only": "#8E44AD",
    }

    # --- Fig 1: Main Closed-Loop SR Across Protocols + Pooled + 3-Proto Mean ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.1), gridspec_kw={"width_ratios": [1.35, 1.05]})
    groups = ["default", "shifted", "oracle_gt", "3proto_mean", "pooled"]
    g_labels = ["Default\n(500)", "Shifted\n(500)", "Oracle-GT\n(331)", "3-Proto\nMean", "Pooled\n(1,331)"]
    x = np.arange(len(groups))
    w = 0.13
    stagger_y = {
        "A_intact_no_mem": 1.0,
        "B_masked_no_mem": 1.0,
        "C_masked_e27_blind": 4.2,
        "D_masked_rand_mem": 1.0,
        "E_masked_wrong_task": 4.2,
        "F_no_demo_mem_only": 1.0,
    }
    for i, c in enumerate(conds):
        cd = analysis["conditions"][c]
        vals = [
            cd["per_proto"]["default"]["sr_pct"],
            cd["per_proto"]["shifted"]["sr_pct"],
            cd["per_proto"]["oracle_gt"]["sr_pct"],
            cd["three_proto_mean_sr_pct"],
            cd["pooled"]["sr_pct"],
        ]
        offs = x + (i - (len(conds) - 1) / 2.0) * w
        bars = ax1.bar(offs, vals, width=w, label=COND_LABELS[c].replace("\n", " "), color=colors[c], edgecolor="white", linewidth=0.5)
        b_rect = bars[-1]
        v = vals[-1]
        ax1.text(b_rect.get_x() + b_rect.get_width() / 2, v + stagger_y.get(c, 1.0), f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(g_labels)
    ax1.set_ylabel("Closed-Loop Success Rate (%)")
    ax1.set_title("E28-CL: Real MuJoCo Closed-Loop SR Across All Protocols", pad=44)
    ax1.set_ylim(0, 72.0)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.155), ncol=2, frameon=True, fontsize=7.4)

    # Panel 2: Paired Deltas (Pooled 1,331) with 95% Bootstrap CIs
    pair_specs = [
        ("C_vs_B", "C (E27 Blind) vs B (No Mem)"),
        ("C_vs_D", "C (E27 Blind) vs D (Random)"),
        ("C_vs_E", "C (E27 Blind) vs E (Wrong-Task)"),
        ("D_vs_B", "D (Random) vs B (No Mem)"),
        ("E_vs_B", "E (Wrong-Task) vs B (No Mem)"),
        ("F_vs_B", "F (Mem-Only) vs B (Masked)"),
    ]
    pair_specs = [(k, lbl) for k, lbl in pair_specs if k in analysis["paired_pooled"]]
    y_pos = np.arange(len(pair_specs))
    deltas = [analysis["paired_pooled"][k]["delta_pp"] for k, _ in pair_specs]
    lo_err = [analysis["paired_pooled"][k]["delta_pp"] - analysis["paired_pooled"][k]["ci95_lo_pp"] for k, _ in pair_specs]
    hi_err = [analysis["paired_pooled"][k]["ci95_hi_pp"] - analysis["paired_pooled"][k]["delta_pp"] for k, _ in pair_specs]
    p_cols = ["#27AE60" if k.startswith("C_vs") else ("#8E44AD" if k.startswith("F_") else "#95A5A6") for k, _ in pair_specs]
    ax2.axvline(0.0, color="black", linewidth=0.9, linestyle="--")
    ax2.barh(y_pos, deltas, xerr=[lo_err, hi_err], color=p_cols, alpha=0.88, capsize=3, height=0.55)
    for yi, (k, _) in enumerate(pair_specs):
        st = analysis["paired_pooled"][k]
        p_s = f"p={st['mcnemar_p']:.1e}" if st["mcnemar_p"] < 0.001 else f"p={st['mcnemar_p']:.3f}"
        x_txt = st["ci95_hi_pp"] + 0.8 if st["delta_pp"] >= 0 else st["ci95_lo_pp"] - 0.8
        ha = "left" if st["delta_pp"] >= 0 else "right"
        ax2.text(x_txt, yi, f"{st['delta_pp']:+.2f}pp ({p_s})", va="center", ha=ha, fontsize=8.0, fontweight="bold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl in pair_specs], fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Paired SR Difference (pp, 95% Bootstrap CI, n=1,331)")
    ax2.set_title("Paired Contrasts & Exact McNemar Significance", pad=12)
    ax2.grid(axis="x", alpha=0.25, linestyle="--")
    xlim_lo = min(-8.0, min(analysis["paired_pooled"][k]["ci95_lo_pp"] for k, _ in pair_specs) - 5.0)
    xlim_hi = max(56.0, max(analysis["paired_pooled"][k]["ci95_hi_pp"] for k, _ in pair_specs) + 25.0)
    ax2.set_xlim(xlim_lo, xlim_hi)

    fig.tight_layout()
    p1 = fig_dir / "cl_fig1_main_comparison.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p1))

    # --- Fig 2: Stage Funnel & Mutually-Exclusive Failure-Mode Breakdown ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))
    x_c = np.arange(len(conds))
    compact_lbls = {
        "A_intact_no_mem": "A: Intact\nNo Mem",
        "B_masked_no_mem": "B: Masked\nNo Mem",
        "C_masked_e27_blind": "C: Masked\nE27 Blind",
        "D_masked_rand_mem": "D: Masked\nRandom",
        "E_masked_wrong_task": "E: Masked\nWrongTask",
        "F_no_demo_mem_only": "F: No Demo\nMem-Only",
    }
    c_short = [compact_lbls[c] for c in conds]

    # Stacked failure taxonomy
    tax = [
        ("sr_pct", "Success (Step-1 + Step-2)", "#27AE60"),
        ("step1_only_timeout_pct", "Step1-Only Timeout (Step-2 Failed)", "#E74C3C"),
        ("grasped_no_subgoal_pct", "Grasped, No Subgoal", "#F39C12"),
        ("step1_regressed_pct", "Step-1 Regressed", "#9B59B6"),
        ("wrong_task_pct", "Wrong Task Executed", "#34495E"),
        ("never_grasped_pct", "Never Grasped / Approach Fail", "#BDC3C7"),
    ]
    bottom = np.zeros(len(conds))
    for key, label, col in tax:
        vals = np.array([analysis["conditions"][c]["pooled"][key] for c in conds])
        ax1.bar(x_c, vals, bottom=bottom, label=label, color=col, width=0.58, edgecolor="white", linewidth=0.4)
        for xi, v in enumerate(vals):
            if v >= 7.0:
                ax1.text(xi, bottom[xi] + v / 2.0, f"{v:.1f}%", ha="center", va="center", fontsize=7.5, color="white" if col != "#BDC3C7" else "black", fontweight="bold")
        bottom += vals
    ax1.set_xticks(x_c)
    ax1.set_xticklabels(c_short, fontsize=8.2)
    ax1.set_ylabel("Share of Pooled Trials (%, n=1,331)")
    ax1.set_title("Mutually-Exclusive Physical Failure Taxonomy")
    ax1.set_ylim(0, 105)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.0, frameon=True)

    # Stage funnel: Grasp Engagement -> Step-1 Ever -> Step-2 Ever (Release) -> Full SR -> S2|S1
    stage_metrics = [
        ("grasp_engage_pct", "Grasp/Contact Engage", "#3498DB"),
        ("step1_ever_pct", "Step-1 Success", "#1ABC9C"),
        ("step2_ever_pct", "Step-2 Release/Place", "#F39C12"),
        ("step2_given_s1_pct", "Step-2 | Step-1", "#E74C3C"),
        ("sr_pct", "Full Chain SR", "#2C3E50"),
    ]
    w2 = 0.15
    for si, (mk, mlbl, col) in enumerate(stage_metrics):
        vals = [analysis["conditions"][c]["pooled"][mk] for c in conds]
        ax2.bar(x_c + (si - 2.0) * w2, vals, width=w2, label=mlbl, color=col)
    ax2.set_xticks(x_c)
    ax2.set_xticklabels(c_short, fontsize=8.2)
    ax2.set_ylabel("Rate (%, Pooled n=1,331)")
    ax2.set_title("Interaction Stage Funnel (Grasp -> Step-1 -> Step-2 Release)")
    ax2.set_ylim(0, 108)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8.0, frameon=True)

    fig.tight_layout()
    p2 = fig_dir / "cl_fig2_stage_failure_breakdown.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p2))

    # --- Fig 3: Per-Task SR Heatmap + Mask-Broken Trial Recovery ---
    tasks = sorted(analysis["per_task_pooled"].keys())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})
    mat = np.zeros((len(tasks), len(conds)))
    for ti, t in enumerate(tasks):
        for ci, c in enumerate(conds):
            mat[ti, ci] = analysis["per_task_pooled"][t][c]["sr_pct"]
    im = ax1.imshow(mat, cmap="YlGn", vmin=0.0, vmax=100.0, aspect="auto")
    for ti in range(len(tasks)):
        for ci in range(len(conds)):
            v = mat[ti, ci]
            ax1.text(ci, ti, f"{v:.1f}", ha="center", va="center", fontsize=8.0, color="white" if v > 60 else "black", fontweight="bold")
    ax1.set_xticks(np.arange(len(conds)))
    hm_lbls = {
        "A_intact_no_mem": "A: Intact",
        "B_masked_no_mem": "B: NoMem",
        "C_masked_e27_blind": "C: E27Blind",
        "D_masked_rand_mem": "D: Rand",
        "E_masked_wrong_task": "E: Wrong",
        "F_no_demo_mem_only": "F: MemOnly",
    }
    ax1.set_xticklabels([hm_lbls[c] for c in conds], fontsize=8.5)
    ax1.set_yticks(np.arange(len(tasks)))
    ax1.set_yticklabels([SHORT_TASK.get(t, t[:24]) for t in tasks], fontsize=8.5)
    ax1.set_title("Per-Task Closed-Loop SR (%, Pooled n=1,331)")
    fig.colorbar(im, ax=ax1, fraction=0.035, pad=0.02, label="SR (%)")

    # Mask-Broken Recovery per Task (A=1, B=0)
    rec_conds = [c for c in ["C_masked_e27_blind", "D_masked_rand_mem", "E_masked_wrong_task", "F_no_demo_mem_only"] if c in conds]
    y_t = np.arange(len(tasks))
    h_b = 0.19
    for ri, rc in enumerate(rec_conds):
        vals = [analysis["recovery_per_task"][t]["recovery_pct"][rc] for t in tasks]
        ax2.barh(y_t + (ri - (len(rec_conds) - 1) / 2.0) * h_b, vals, height=h_b, label=COND_LABELS[rc].replace("\n", " "), color=colors[rc])
    ax2.set_yticks(y_t)
    ax2.set_yticklabels([f"{SHORT_TASK.get(t, t[:20])} (n={analysis['recovery_per_task'][t]['n_broken']})" for t in tasks], fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlabel("Recovery Rate on Mask-Broken Trials (A=1 & B=0, %)")
    ax2.set_title(f"Mask-Broken Trial Recovery (n={analysis['recovery_pooled']['n_broken']})")
    ax2.grid(axis="x", alpha=0.25, linestyle="--")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=2, fontsize=7.6, frameon=True)

    fig.tight_layout()
    p3 = fig_dir / "cl_fig3_task_recovery_heatmap.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p3))

    # --- Fig 4: Conditioning Shift (rel_cond_delta) vs Closed-Loop SR & 2x2 Diagnostic Attribution ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0))
    diag_def = analysis.get("diag_default", {})
    pts = []
    for c in conds:
        rd = analysis["conditions"][c]["telemetry_per_proto"].get("default", {}).get("mean_rel_cond_delta_pct", 0.0)
        sr = analysis["conditions"][c]["per_proto"]["default"]["sr_pct"]
        pts.append((c, rd, sr, colors[c], "o"))
    diag_cols = {
        "C2_masked_e27_direct": "#16A085",
        "F_blind_no_demo": "#D35400",
        "F_rand_no_demo": "#7F8C8D",
    }
    for dc in DIAG_CONDS:
        if dc in diag_def:
            rd = diag_def[dc]["telemetry"].get("mean_rel_cond_delta_pct", 0.0)
            sr = diag_def[dc]["metrics"]["sr_pct"]
            pts.append((dc, rd, sr, diag_cols[dc], "D"))
    for c, rx, sy, col, mk in pts:
        ax1.scatter([rx], [sy], s=130 if mk == "o" else 110, c=[col], marker=mk, edgecolors="black", linewidths=0.9, zorder=4)
    # Exact data-space label positions with clean arrows for the crowded partial-mask cluster
    label_pos = {
        "A_intact_no_mem": (4.0, 60.4, "left", False),
        "C_masked_e27_blind": (22.0, 29.5, "left", True),
        "C2_masked_e27_direct": (22.0, 23.0, "left", True),
        "E_masked_wrong_task": (22.0, 16.5, "left", True),
        "D_masked_rand_mem": (22.0, 10.0, "left", True),
        "B_masked_no_mem": (22.0, 3.5, "left", True),
        "F_no_demo_mem_only": (77.0, 56.5, "right", True),
        "F_blind_no_demo": (73.0, 11.5, "right", True),
        "F_rand_no_demo": (71.0, -2.5, "right", True),
    }
    short_names = {
        "A_intact_no_mem": "A: Intact Demo",
        "B_masked_no_mem": "B: Masked (NoMem)",
        "C_masked_e27_blind": "C: E27-Blind",
        "D_masked_rand_mem": "D: Random Mem",
        "E_masked_wrong_task": "E: Wrong-Task",
        "C2_masked_e27_direct": "C2: E27-Direct (Diag)",
        "F_no_demo_mem_only": "F: Mem-Only (E27)",
        "F_blind_no_demo": "F_blind (NoDemo)",
        "F_rand_no_demo": "F_rand (NoDemo)",
    }
    for c, rx, sy, col, mk in pts:
        tx, ty, ha, use_arr = label_pos.get(c, (rx + 4, sy + 2, "left", False))
        kw = dict(fontsize=7.9, fontweight="bold", ha=ha, va="center")
        if use_arr:
            kw["arrowprops"] = dict(arrowstyle="-", color="#555555", lw=0.8, shrinkA=0, shrinkB=4)
        ax1.annotate(f"{short_names.get(c, c)} ({sy:.1f}%)", xy=(rx, sy), xytext=(tx, ty), **kw)
    ax1.axvspan(-2, 14, color="#E74C3C", alpha=0.07, label="Partial-Mask Residual Regime (~6% shift)")
    ax1.axvspan(72, 94, color="#8E44AD", alpha=0.07, label="Memory-Only Takeover Regime (~84% shift)")
    ax1.set_xlabel("Relative Conditioning Shift ||delta_c|| / ||c_demo|| (%, Default n=500)")
    ax1.set_ylabel("Closed-Loop Success Rate (%, Default n=500)")
    ax1.set_title("Regime Lock-In Diagnosis: Conditioning Shift vs Closed-Loop SR")
    ax1.grid(True, alpha=0.25, linestyle="--")
    ax1.set_xlim(-5, 96)
    ax1.set_ylim(-6, 70)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.45, 0.72), fontsize=7.5, frameon=True)

    # Panel 2: 2x2 Factorial Decomposition on Default (n=500)
    # Rows: Partial-Masked Demo (no_demo=False) vs Memory-Only Takeover (no_demo=True)
    # Cols: Random/No Mem | E27 Blind (Zero-Peek) | E27 Direct (Task-Matched)
    if all(k in diag_def for k in DIAG_CONDS):
        cats = ["Random / No Mem", "E27 Blind\n(Zero-Peek)", "E27 Direct\n(Task-Matched)"]
        partial_vals = [
            analysis["conditions"]["D_masked_rand_mem"]["per_proto"]["default"]["sr_pct"],
            analysis["conditions"]["C_masked_e27_blind"]["per_proto"]["default"]["sr_pct"],
            diag_def["C2_masked_e27_direct"]["metrics"]["sr_pct"],
        ]
        nodemo_vals = [
            diag_def["F_rand_no_demo"]["metrics"]["sr_pct"],
            diag_def["F_blind_no_demo"]["metrics"]["sr_pct"],
            analysis["conditions"]["F_no_demo_mem_only"]["per_proto"]["default"]["sr_pct"],
        ]
        x2 = np.arange(len(cats))
        w2 = 0.34
        b1 = ax2.bar(x2 - w2 / 2, partial_vals, width=w2, label="Partial-Masked Demo (no_demo=False, rel_d~6%)", color="#3498DB", edgecolor="black", linewidth=0.5)
        b2 = ax2.bar(x2 + w2 / 2, nodemo_vals, width=w2, label="No-Demo Takeover (no_demo=True, rel_d~84%)", color="#8E44AD", edgecolor="black", linewidth=0.5)
        for rect in list(b1) + list(b2):
            h = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax2.axhline(analysis["conditions"]["A_intact_no_mem"]["per_proto"]["default"]["sr_pct"], color="#2B5B84", linestyle="--", linewidth=1.2, label="A: Intact Demo Baseline (60.4%)")
        ax2.set_xticks(x2)
        ax2.set_xticklabels(cats, fontsize=9.0)
        ax2.set_ylabel("Closed-Loop SR (%, Default n=500)")
        ax2.set_title("2x2 Attribution: Regime Lock-In x Retrieval Specifiability")
        ax2.set_ylim(0, 70)
        ax2.grid(axis="y", alpha=0.25, linestyle="--")
        ax2.legend(loc="upper left", fontsize=7.8, frameon=True)
    else:
        x_p = np.arange(len(conds))
        srs = [analysis["conditions"][c]["pooled"]["sr_pct"] for c in conds]
        ax2.bar(x_p, srs, color=[colors[c] for c in conds], edgecolor="black", linewidth=0.5, width=0.62)
        ax2.set_xticks(x_p)
        ax2.set_xticklabels([c.split("_")[0] for c in conds])
        ax2.set_ylabel("Pooled Closed-Loop SR (%)")

    fig.tight_layout()
    p4 = fig_dir / "cl_fig4_mechanism_attribution.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(str(p4))

    return saved


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--subdir", type=str, default="full_eval")
    p.add_argument("--protocols", nargs="+", default=PROTOCOLS)
    args = p.parse_args()

    eval_root = E28_CLOSED_LOOP_DIR / args.subdir
    protocols = list(args.protocols)

    loaded: Dict[str, Dict[str, Any]] = {}
    for c in PRIMARY_CONDS + DIAG_CONDS:
        d = load_condition_data(eval_root, c, protocols)
        if d is not None:
            loaded[c] = d

    for c in PRIMARY_CONDS:
        if c not in loaded:
            raise FileNotFoundError(f"Missing primary condition {c} in {eval_root}")

    # 1. Verify 100% cryptographic init_sha256 alignment across ALL loaded conditions & protocols
    trial_keys_by_proto: Dict[str, List[str]] = {}
    sha_mismatches = 0
    for proto in protocols:
        keys = sorted(loaded["A_intact_no_mem"]["per_proto"][proto].keys())
        trial_keys_by_proto[proto] = keys
        for c, cd in loaded.items():
            assert sorted(cd["per_proto"][proto].keys()) == keys, f"Key mismatch in {c}/{proto}"
        for k in keys:
            shas = {loaded[c]["per_proto"][proto][k]["init_sha256"] for c in loaded}
            if len(shas) != 1:
                sha_mismatches += 1
    assert sha_mismatches == 0, f"Found {sha_mismatches} init_sha256 mismatches!"

    # 2. Per-condition metrics & pooled telemetry
    cond_summary: Dict[str, Any] = {}
    pooled_vec: Dict[str, np.ndarray] = {}
    proto_vec: Dict[str, Dict[str, np.ndarray]] = defaultdict(dict)

    for c, cd in loaded.items():
        per_proto_m: Dict[str, Any] = {}
        all_rows: List[Dict[str, Any]] = []
        for proto in protocols:
            keys = trial_keys_by_proto[proto]
            rows = [cd["per_proto"][proto][k] for k in keys]
            per_proto_m[proto] = compute_metrics_for_rows(rows)
            proto_vec[c][proto] = np.array([1 if _b(r["success"]) else 0 for r in rows], dtype=np.int32)
            all_rows.extend(rows)
        pooled_m = compute_metrics_for_rows(all_rows)
        pooled_vec[c] = np.concatenate([proto_vec[c][p_] for p_ in protocols], axis=0)
        three_proto_mean = round(float(np.mean([per_proto_m[p_]["sr_pct"] for p_ in protocols])), 2)

        # Aggregate telemetry weighted by total_inference_items
        t_items = sum(cd["telemetry"][p_].get("total_inference_items", 0) for p_ in cd["telemetry"])
        telem_pooled: Dict[str, float] = {}
        if t_items > 0:
            for tk in [
                "mean_mem_attn_weight_pct",
                "mean_gate_val",
                "mean_rel_cond_delta_pct",
                "mean_eff_num_exp",
                "mean_masked_frac_pct",
            ]:
                telem_pooled[tk] = round(
                    sum(
                        cd["telemetry"][p_].get(tk, 0.0) * cd["telemetry"][p_].get("total_inference_items", 0)
                        for p_ in cd["telemetry"]
                    )
                    / t_items,
                    3,
                )
            telem_pooled["total_inference_items"] = int(t_items)

        cond_summary[c] = {
            "per_proto": per_proto_m,
            "pooled": pooled_m,
            "three_proto_mean_sr_pct": three_proto_mean,
            "telemetry_per_proto": {
                p_: {k: v for k, v in td.items() if k != "sample_masks"}
                for p_, td in cd["telemetry"].items()
            },
            "telemetry_pooled": telem_pooled,
        }

    # 3. Paired comparisons (Pooled + Per-Protocol)
    pairs = [
        ("C_vs_B", "C_masked_e27_blind", "B_masked_no_mem"),
        ("C_vs_D", "C_masked_e27_blind", "D_masked_rand_mem"),
        ("C_vs_E", "C_masked_e27_blind", "E_masked_wrong_task"),
        ("B_vs_A", "B_masked_no_mem", "A_intact_no_mem"),
        ("C_vs_A", "C_masked_e27_blind", "A_intact_no_mem"),
        ("D_vs_B", "D_masked_rand_mem", "B_masked_no_mem"),
        ("E_vs_B", "E_masked_wrong_task", "B_masked_no_mem"),
        ("F_vs_B", "F_no_demo_mem_only", "B_masked_no_mem"),
        ("F_vs_A", "F_no_demo_mem_only", "A_intact_no_mem"),
        ("F_vs_C", "F_no_demo_mem_only", "C_masked_e27_blind"),
        ("F_vs_D", "F_no_demo_mem_only", "D_masked_rand_mem"),
        ("F_vs_E", "F_no_demo_mem_only", "E_masked_wrong_task"),
        ("C2_vs_B", "C2_masked_e27_direct", "B_masked_no_mem"),
        ("C2_vs_C", "C2_masked_e27_direct", "C_masked_e27_blind"),
        ("F_vs_F0", "F_no_demo_mem_only", "F0_no_demo_no_mem"),
        ("F_vs_Frand", "F_no_demo_mem_only", "F_rand_no_demo"),
    ]
    paired_pooled: Dict[str, Any] = {}
    paired_per_proto: Dict[str, Dict[str, Any]] = {}
    for pk, ca, cb in pairs:
        if ca in loaded and cb in loaded:
            paired_pooled[pk] = paired_bootstrap_ci(pooled_vec[ca], pooled_vec[cb])
            paired_per_proto[pk] = {
                proto: paired_bootstrap_ci(proto_vec[ca][proto], proto_vec[cb][proto])
                for proto in protocols
            }

    # 4. Targeted Recovery Analysis on Trials Broken by Demo Masking (A=1 & B=0)
    broken_trials: List[Tuple[str, str]] = []
    for proto in protocols:
        for k in trial_keys_by_proto[proto]:
            if _b(loaded["A_intact_no_mem"]["per_proto"][proto][k]["success"]) and (
                not _b(loaded["B_masked_no_mem"]["per_proto"][proto][k]["success"])
            ):
                broken_trials.append((proto, k))

    rec_pooled: Dict[str, Any] = {
        "n_broken": len(broken_trials),
        "n_a_success": int(pooled_vec["A_intact_no_mem"].sum()),
        "broken_frac_of_a_pct": round(100.0 * len(broken_trials) / max(int(pooled_vec["A_intact_no_mem"].sum()), 1), 2),
        "by_condition": {},
        "by_proto": {},
    }
    for c in loaded:
        if c in ("A_intact_no_mem", "B_masked_no_mem"):
            continue
        n_rec = sum(_b(loaded[c]["per_proto"][proto][k]["success"]) for proto, k in broken_trials)
        rec_pooled["by_condition"][c] = {
            "n_recovered": n_rec,
            "recovery_pct": round(100.0 * n_rec / max(len(broken_trials), 1), 2),
        }
    for proto in protocols:
        b_p = [k for p_, k in broken_trials if p_ == proto]
        rec_pooled["by_proto"][proto] = {
            "n_broken": len(b_p),
            "by_condition": {
                c: {
                    "n_recovered": sum(_b(loaded[c]["per_proto"][proto][k]["success"]) for k in b_p),
                    "recovery_pct": round(
                        100.0 * sum(_b(loaded[c]["per_proto"][proto][k]["success"]) for k in b_p) / max(len(b_p), 1),
                        2,
                    ),
                }
                for c in loaded
                if c not in ("A_intact_no_mem", "B_masked_no_mem")
            },
        }

    # 5. Per-task pooled SR & recovery
    all_tasks = sorted({r["task"] for proto in protocols for r in loaded["A_intact_no_mem"]["per_proto"][proto].values()})
    per_task_pooled: Dict[str, Dict[str, Any]] = {}
    recovery_per_task: Dict[str, Dict[str, Any]] = {}
    for t in all_tasks:
        per_task_pooled[t] = {}
        for c in loaded:
            t_rows = [
                loaded[c]["per_proto"][proto][k]
                for proto in protocols
                for k in trial_keys_by_proto[proto]
                if loaded[c]["per_proto"][proto][k]["task"] == t
            ]
            per_task_pooled[t][c] = compute_metrics_for_rows(t_rows)
        t_broken = [(proto, k) for proto, k in broken_trials if loaded["A_intact_no_mem"]["per_proto"][proto][k]["task"] == t]
        recovery_per_task[t] = {
            "n_broken": len(t_broken),
            "recovery_n": {
                c: sum(_b(loaded[c]["per_proto"][proto][k]["success"]) for proto, k in t_broken)
                for c in loaded
                if c not in ("A_intact_no_mem", "B_masked_no_mem")
            },
            "recovery_pct": {
                c: round(
                    100.0 * sum(_b(loaded[c]["per_proto"][proto][k]["success"]) for proto, k in t_broken) / max(len(t_broken), 1),
                    2,
                )
                for c in loaded
                if c not in ("A_intact_no_mem", "B_masked_no_mem")
            },
        }

    # 6. Concrete Case Studies (Recovered by C, Recovered by F only, Still Failed in C & F, Broken by C)
    cases = {
        "recovered_by_C_failed_B_D_E": [],
        "recovered_by_F_failed_B_C_D_E": [],
        "regressed_by_C_passed_B": [],
        "failed_all_masked_A_passed": [],
    }
    for proto in protocols:
        for k in trial_keys_by_proto[proto]:
            rA = loaded["A_intact_no_mem"]["per_proto"][proto][k]
            rB = loaded["B_masked_no_mem"]["per_proto"][proto][k]
            rC = loaded["C_masked_e27_blind"]["per_proto"][proto][k]
            rD = loaded["D_masked_rand_mem"]["per_proto"][proto][k]
            rE = loaded["E_masked_wrong_task"]["per_proto"][proto][k]
            rF = loaded["F_no_demo_mem_only"]["per_proto"][proto][k]
            sA, sB, sC, sD, sE, sF = _b(rA["success"]), _b(rB["success"]), _b(rC["success"]), _b(rD["success"]), _b(rE["success"]), _b(rF["success"])
            rec = {
                "proto": proto,
                "task": rA["task"],
                "layout": int(rA["layout"]),
                "donor": rA["donor"],
                "A": rA["failure_type"],
                "B": rB["failure_type"],
                "C": rC["failure_type"],
                "D": rD["failure_type"],
                "E": rE["failure_type"],
                "F": rF["failure_type"],
                "steps_A": int(rA["steps"]),
                "steps_C": int(rC["steps"]),
                "steps_F": int(rF["steps"]),
            }
            if sA and (not sB) and sC and (not sD) and (not sE):
                cases["recovered_by_C_failed_B_D_E"].append(rec)
            elif sA and (not sB) and (not sC) and (not sD) and (not sE) and sF:
                cases["recovered_by_F_failed_B_C_D_E"].append(rec)
            elif sB and (not sC):
                cases["regressed_by_C_passed_B"].append(rec)
            elif sA and (not sB) and (not sC) and (not sF):
                cases["failed_all_masked_A_passed"].append(rec)

    # 7. Load optional diag_attribution (default, n=500) for 2x2 factorial attribution!
    diag_root = E28_CLOSED_LOOP_DIR / "diag_attribution"
    diag_default: Dict[str, Any] = {}
    diag_paired_default: Dict[str, Any] = {}
    diag_sha_mismatches = 0
    if diag_root.is_dir() and "default" in trial_keys_by_proto:
        def_keys = trial_keys_by_proto["default"]
        def_vecs = {c: proto_vec[c]["default"] for c in loaded}
        for dc in DIAG_CONDS:
            dd = load_condition_data(diag_root, dc, ["default"])
            if dd is None:
                continue
            rows_d = dd["per_proto"]["default"]
            assert sorted(rows_d.keys()) == def_keys, f"Key mismatch in diag {dc}"
            for k in def_keys:
                if rows_d[k]["init_sha256"] != loaded["A_intact_no_mem"]["per_proto"]["default"][k]["init_sha256"]:
                    diag_sha_mismatches += 1
            ordered = [rows_d[k] for k in def_keys]
            def_vecs[dc] = np.array([1 if _b(r["success"]) else 0 for r in ordered], dtype=np.int32)
            td = dd["telemetry"].get("default", {})
            diag_default[dc] = {
                "metrics": compute_metrics_for_rows(ordered),
                "telemetry": {k: v for k, v in td.items() if k != "sample_masks"},
            }
        assert diag_sha_mismatches == 0, f"Found {diag_sha_mismatches} diag sha256 mismatches!"
        diag_pairs = [
            ("C2_vs_B", "C2_masked_e27_direct", "B_masked_no_mem"),
            ("C2_vs_C", "C2_masked_e27_direct", "C_masked_e27_blind"),
            ("F_vs_C2", "F_no_demo_mem_only", "C2_masked_e27_direct"),
            ("F_vs_Fblind", "F_no_demo_mem_only", "F_blind_no_demo"),
            ("F_vs_Frand", "F_no_demo_mem_only", "F_rand_no_demo"),
            ("Fblind_vs_Frand", "F_blind_no_demo", "F_rand_no_demo"),
        ]
        for pk, ca, cb in diag_pairs:
            if ca in def_vecs and cb in def_vecs:
                diag_paired_default[pk] = paired_bootstrap_ci(def_vecs[ca], def_vecs[cb])

    analysis = {
        "subdir": args.subdir,
        "protocols": protocols,
        "total_trials_per_cond": sum(len(trial_keys_by_proto[p_]) for p_ in protocols),
        "init_sha256_mismatches": sha_mismatches,
        "diag_sha256_mismatches": diag_sha_mismatches,
        "conditions": cond_summary,
        "paired_pooled": paired_pooled,
        "paired_per_proto": paired_per_proto,
        "recovery_pooled": rec_pooled,
        "per_task_pooled": per_task_pooled,
        "recovery_per_task": recovery_per_task,
        "case_counts": {k: len(v) for k, v in cases.items()},
        "sample_cases": {k: v[:15] for k, v in cases.items()},
        "diag_default": diag_default,
        "diag_paired_default": diag_paired_default,
    }

    out_json = eval_root / "cl_analysis.json"
    out_json.write_text(json.dumps(analysis, indent=2))
    figs = make_figures(analysis, E28_FIGURES_DIR)

    # Concise console summary
    print(f"=== E28-CL Analysis ({args.subdir}, n={analysis['total_trials_per_cond']}/cond, sha256_mismatches={sha_mismatches}, diag_sha={diag_sha_mismatches}) ===")
    for c in loaded:
        cm = cond_summary[c]
        tp = cm["telemetry_pooled"]
        print(
            f"  {c:22s} | Def={cm['per_proto']['default']['sr_pct']:5.2f}% | Shi={cm['per_proto']['shifted']['sr_pct']:5.2f}% | "
            f"Ora={cm['per_proto']['oracle_gt']['sr_pct']:5.2f}% | 3P={cm['three_proto_mean_sr_pct']:5.2f}% | "
            f"Pool={cm['pooled']['sr_pct']:5.2f}% ({cm['pooled']['successes']}/{cm['pooled']['n']}) | "
            f"S1={cm['pooled']['step1_ever_pct']:5.1f}% | S2|S1={cm['pooled']['step2_given_s1_pct']:5.1f}% | "
            f"TO={cm['pooled']['step1_only_timeout_pct']:5.1f}% | rel_d={tp.get('mean_rel_cond_delta_pct',0.0):5.1f}%"
        )
    if diag_default:
        print("\n--- Attribution Diagnostics (Default, n=500) ---")
        for dc, dv in diag_default.items():
            m = dv["metrics"]
            t = dv["telemetry"]
            print(
                f"  {dc:22s} | Def={m['sr_pct']:5.2f}% ({m['successes']}/{m['n']}) | "
                f"S1={m['step1_ever_pct']:5.1f}% | S2|S1={m['step2_given_s1_pct']:5.1f}% | "
                f"TO={m['step1_only_timeout_pct']:5.1f}% | rel_d={t.get('mean_rel_cond_delta_pct',0.0):5.1f}%"
            )
        for pk, st in diag_paired_default.items():
            print(
                f"  {pk:16s}: {st['delta_pp']:+6.2f} pp [95% CI {st['ci95_lo_pp']:+6.2f}, {st['ci95_hi_pp']:+6.2f}] | "
                f"W/L={st['wins']}/{st['losses']} | McNemar p={st['mcnemar_p']:.4g}"
            )
    print("\n--- Paired Pooled Contrasts (n=1,331) ---")
    for pk, st in paired_pooled.items():
        print(
            f"  {pk:10s}: {st['delta_pp']:+6.2f} pp [95% CI {st['ci95_lo_pp']:+6.2f}, {st['ci95_hi_pp']:+6.2f}] | "
            f"W/L={st['wins']}/{st['losses']} | McNemar p={st['mcnemar_p']:.4g}"
        )
    print(f"\n--- Recovery of Demo-Mask-Broken Trials (A=1 & B=0: n={rec_pooled['n_broken']}) ---")
    for c, rv in rec_pooled["by_condition"].items():
        print(f"  {c:22s}: {rv['n_recovered']}/{rec_pooled['n_broken']} ({rv['recovery_pct']:.2f}%)")
    print(f"\nSaved JSON: {out_json}")
    print(f"Saved Figures: {figs}")


if __name__ == "__main__":
    main()
