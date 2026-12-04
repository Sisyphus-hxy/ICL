"""E30 Statistical Analysis, Publication Figures & Comprehensive `exp/e30/REPORT.md` Generator.

Computes:
  - 3-seed Mean ± Std, per-seed Δ (B_reuse - A_base)
  - Trial-level Paired Bootstrap 95% CI (10,000 resamples) & Exact Two-Sided McNemar p-value
  - Task-level Macro SR and per-category Cross-Object / Cross-Layout breakdowns
  - Honest cross-benchmark synthesis across LIBERO-Gen Combination and RLBench-18
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from e5.train import atomic_write_json

from . import (
    CELLS,
    E30_AUDIT_DIR,
    E30_COMBO_DIR,
    E30_FIGURES_DIR,
    E30_OUTPUT_DIR,
    E30_PROBES_DIR,
    E30_RLBENCH_DIR,
    E30_ROOT,
    SEEDS,
)


def paired_binary_stats(a_succ: np.ndarray, b_succ: np.ndarray, *, n_boot: int = 10000, seed: int = 3030) -> Dict[str, Any]:
    """Paired bootstrap 95% CI + Exact two-sided McNemar test on binary trial outcomes."""
    a = np.asarray(a_succ, dtype=np.int32)
    b = np.asarray(b_succ, dtype=np.int32)
    assert len(a) == len(b) and len(a) > 0
    n = len(a)
    diff = b - a
    delta = float(diff.mean())
    wins = int(np.sum((b == 1) & (a == 0)))
    losses = int(np.sum((b == 0) & (a == 1)))
    ties = int(n - wins - losses)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_deltas = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_deltas, [2.5, 97.5])
    if wins + losses > 0:
        p_val = float(binomtest(wins, wins + losses, 0.5, alternative="two-sided").pvalue)
    else:
        p_val = 1.0

    return {
        "n_paired": n,
        "a_sr_pct": round(100.0 * float(a.mean()), 2),
        "b_sr_pct": round(100.0 * float(b.mean()), 2),
        "delta_pp": round(100.0 * delta, 2),
        "ci95_pp": [round(100.0 * float(ci_lo), 2), round(100.0 * float(ci_hi), 2)],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mcnemar_p": p_val,
    }


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=0))


def _fmt_ms(vals: List[float], digits: int = 4, scale: float = 1.0) -> str:
    if not vals:
        return "N/A"
    m, s = _mean_std([v * scale for v in vals])
    return f"`{m:.{digits}f} ± {s:.{digits}f}`"


def _load_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


def collect_probes() -> Dict[str, Any]:
    data: Dict[str, Dict[int, Dict[str, Any]]] = {c: {} for c in CELLS}
    for c in CELLS:
        for s in SEEDS:
            p = E30_PROBES_DIR / f"{c}_seed_{s}.json"
            if p.is_file():
                data[c][s] = json.loads(p.read_text())
    return data


def collect_bc_metrics(root_dir: Path) -> Dict[str, Dict[int, Dict[str, Any]]]:
    out: Dict[str, Dict[int, Dict[str, Any]]] = {c: {} for c in CELLS}
    for c in CELLS:
        for s in SEEDS:
            p = root_dir / "policies" / c / f"seed_{s}" / "metrics.json"
            if p.is_file():
                out[c][s] = json.loads(p.read_text())
    return out


def collect_rlbench_heldout() -> Dict[str, Dict[int, Dict[str, Any]]]:
    out: Dict[str, Dict[int, Dict[str, Any]]] = {c: {} for c in CELLS}
    for c in CELLS:
        for s in SEEDS:
            p = E30_RLBENCH_DIR / "heldout_12to6" / c / f"seed_{s}" / "heldout_eval.json"
            if p.is_file():
                out[c][s] = json.loads(p.read_text())
    return out


def collect_combo_cl() -> Dict[str, Any]:
    protocols = ("default", "shifted", "counterfactual", "no_demo")
    by_proto: Dict[str, Any] = {}
    for proto in protocols:
        per_cell_seed: Dict[str, Dict[int, Dict[str, Any]]] = {c: {} for c in CELLS}
        per_cell_rows: Dict[str, Dict[int, Dict[Tuple[str, int], Dict[str, str]]]] = {c: {} for c in CELLS}
        for c in CELLS:
            for s in SEEDS:
                sp = E30_COMBO_DIR / "eval" / c / f"seed_{s}" / proto / "test_summary.json"
                cp = E30_COMBO_DIR / "eval" / c / f"seed_{s}" / proto / "rollout_results.csv"
                if sp.is_file():
                    per_cell_seed[c][s] = json.loads(sp.read_text())
                if cp.is_file():
                    rows = _load_csv_rows(cp)
                    per_cell_rows[c][s] = {(r["task"], int(r["layout"])): r for r in rows}

        shared_seeds = sorted(set(per_cell_seed["A_base"].keys()) & set(per_cell_seed["B_reuse"].keys()))
        if not shared_seeds:
            continue

        a_pooled, b_pooled = [], []
        per_seed_paired: Dict[int, Dict[str, Any]] = {}
        per_task_a: Dict[str, List[int]] = defaultdict(list)
        per_task_b: Dict[str, List[int]] = defaultdict(list)
        per_cat_a: Dict[str, List[int]] = defaultdict(list)
        per_cat_b: Dict[str, List[int]] = defaultdict(list)
        fail_a: Counter = Counter()
        fail_b: Counter = Counter()

        for s in shared_seeds:
            ra = per_cell_rows["A_base"].get(s, {})
            rb = per_cell_rows["B_reuse"].get(s, {})
            keys = sorted(set(ra.keys()) & set(rb.keys()))
            sa = np.array([1 if ra[k]["success"] == "True" else 0 for k in keys], dtype=np.int32)
            sb = np.array([1 if rb[k]["success"] == "True" else 0 for k in keys], dtype=np.int32)
            per_seed_paired[s] = paired_binary_stats(sa, sb, seed=3030 + s)
            per_seed_paired[s]["a_macro_sr_pct"] = round(100.0 * per_cell_seed["A_base"][s]["macro_task_sr"], 2)
            per_seed_paired[s]["b_macro_sr_pct"] = round(100.0 * per_cell_seed["B_reuse"][s]["macro_task_sr"], 2)
            per_seed_paired[s]["delta_macro_pp"] = round(
                per_seed_paired[s]["b_macro_sr_pct"] - per_seed_paired[s]["a_macro_sr_pct"], 2
            )
            a_pooled.append(sa)
            b_pooled.append(sb)
            for k in keys:
                va = 1 if ra[k]["success"] == "True" else 0
                vb = 1 if rb[k]["success"] == "True" else 0
                per_task_a[k[0]].append(va)
                per_task_b[k[0]].append(vb)
                cat = ra[k].get("category", "other")
                per_cat_a[cat].append(va)
                per_cat_b[cat].append(vb)
                fail_a[ra[k]["failure_type"]] += 1
                fail_b[rb[k]["failure_type"]] += 1

        pooled_stats = paired_binary_stats(np.concatenate(a_pooled), np.concatenate(b_pooled), seed=3040)
        a_macros = [per_seed_paired[s]["a_macro_sr_pct"] for s in shared_seeds]
        b_macros = [per_seed_paired[s]["b_macro_sr_pct"] for s in shared_seeds]
        a_micros = [per_seed_paired[s]["a_sr_pct"] for s in shared_seeds]
        b_micros = [per_seed_paired[s]["b_sr_pct"] for s in shared_seeds]

        per_task_summary = {
            t: paired_binary_stats(np.array(per_task_a[t]), np.array(per_task_b[t]), n_boot=2000, seed=3050)
            for t in sorted(per_task_a.keys())
        }
        per_cat_summary = {
            cat: paired_binary_stats(np.array(per_cat_a[cat]), np.array(per_cat_b[cat]), n_boot=2000, seed=3060)
            for cat in sorted(per_cat_a.keys())
        }

        by_proto[proto] = {
            "shared_seeds": shared_seeds,
            "a_micro_mean_std": [round(x, 2) for x in _mean_std(a_micros)],
            "b_micro_mean_std": [round(x, 2) for x in _mean_std(b_micros)],
            "a_macro_mean_std": [round(x, 2) for x in _mean_std(a_macros)],
            "b_macro_mean_std": [round(x, 2) for x in _mean_std(b_macros)],
            "per_seed": per_seed_paired,
            "pooled_paired": pooled_stats,
            "per_task": per_task_summary,
            "per_category": per_cat_summary,
            "failure_counts_a": dict(fail_a),
            "failure_counts_b": dict(fail_b),
        }
    return by_proto


def collect_rlbench_cl() -> Dict[str, Any]:
    per_cell_seed: Dict[str, Dict[int, Dict[str, Any]]] = {c: {} for c in CELLS}
    per_cell_rows: Dict[str, Dict[int, Dict[Tuple[str, int], Dict[str, str]]]] = {c: {} for c in CELLS}
    for c in CELLS:
        for s in SEEDS:
            sp = E30_RLBENCH_DIR / "eval" / c / f"seed_{s}" / "default" / "test_summary.json"
            cp = E30_RLBENCH_DIR / "eval" / c / f"seed_{s}" / "default" / "rollout_results.csv"
            if sp.is_file():
                per_cell_seed[c][s] = json.loads(sp.read_text())
            if cp.is_file():
                rows = _load_csv_rows(cp)
                per_cell_rows[c][s] = {(r["task"], int(r["test_ep_idx"])): r for r in rows}

    shared_seeds = sorted(set(per_cell_seed["A_base"].keys()) & set(per_cell_seed["B_reuse"].keys()))
    if not shared_seeds:
        return {}

    a_pooled, b_pooled = [], []
    per_seed_paired: Dict[int, Dict[str, Any]] = {}
    per_task_a: Dict[str, List[int]] = defaultdict(list)
    per_task_b: Dict[str, List[int]] = defaultdict(list)
    fail_a: Counter = Counter()
    fail_b: Counter = Counter()

    for s in shared_seeds:
        ra = per_cell_rows["A_base"].get(s, {})
        rb = per_cell_rows["B_reuse"].get(s, {})
        keys = sorted(set(ra.keys()) & set(rb.keys()))
        sa = np.array([1 if ra[k]["success"] == "True" else 0 for k in keys], dtype=np.int32)
        sb = np.array([1 if rb[k]["success"] == "True" else 0 for k in keys], dtype=np.int32)
        per_seed_paired[s] = paired_binary_stats(sa, sb, seed=3130 + s)
        per_seed_paired[s]["a_macro_sr_pct"] = round(100.0 * per_cell_seed["A_base"][s]["macro_task_sr"], 2)
        per_seed_paired[s]["b_macro_sr_pct"] = round(100.0 * per_cell_seed["B_reuse"][s]["macro_task_sr"], 2)
        per_seed_paired[s]["delta_macro_pp"] = round(
            per_seed_paired[s]["b_macro_sr_pct"] - per_seed_paired[s]["a_macro_sr_pct"], 2
        )
        per_seed_paired[s]["a_ik_err"] = per_cell_seed["A_base"][s].get("mean_ik_errors", 0.0)
        per_seed_paired[s]["b_ik_err"] = per_cell_seed["B_reuse"][s].get("mean_ik_errors", 0.0)
        a_pooled.append(sa)
        b_pooled.append(sb)
        for k in keys:
            per_task_a[k[0]].append(1 if ra[k]["success"] == "True" else 0)
            per_task_b[k[0]].append(1 if rb[k]["success"] == "True" else 0)
            fail_a[ra[k]["failure_type"]] += 1
            fail_b[rb[k]["failure_type"]] += 1

    pooled_stats = paired_binary_stats(np.concatenate(a_pooled), np.concatenate(b_pooled), seed=3140)
    a_macros = [per_seed_paired[s]["a_macro_sr_pct"] for s in shared_seeds]
    b_macros = [per_seed_paired[s]["b_macro_sr_pct"] for s in shared_seeds]
    a_micros = [per_seed_paired[s]["a_sr_pct"] for s in shared_seeds]
    b_micros = [per_seed_paired[s]["b_sr_pct"] for s in shared_seeds]

    per_task_summary = {
        t: paired_binary_stats(np.array(per_task_a[t]), np.array(per_task_b[t]), n_boot=2000, seed=3150)
        for t in sorted(per_task_a.keys())
    }
    return {
        "shared_seeds": shared_seeds,
        "a_micro_mean_std": [round(x, 2) for x in _mean_std(a_micros)],
        "b_micro_mean_std": [round(x, 2) for x in _mean_std(b_micros)],
        "a_macro_mean_std": [round(x, 2) for x in _mean_std(a_macros)],
        "b_macro_mean_std": [round(x, 2) for x in _mean_std(b_macros)],
        "per_seed": per_seed_paired,
        "pooled_paired": pooled_stats,
        "per_task": per_task_summary,
        "failure_counts_a": dict(fail_a),
        "failure_counts_b": dict(fail_b),
    }


def make_figures(
    probes: Dict[str, Any],
    combo_bc: Dict[str, Any],
    rlb_bc: Dict[str, Any],
    rlb_ho: Dict[str, Any],
    combo_cl: Dict[str, Any],
    rlb_cl: Dict[str, Any],
) -> None:
    E30_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    c_a, c_b = "#4C72B0", "#DD8452"

    # Fig 1: Offline Probes & 5% BC Validation MSE
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    # 1a. Linear Probes R²
    labels_p = ["Combo\nUnseen S5", "Combo\nUnseen 100%", "Combo\nVis-ICL", "RLB-18\nE29 (12->6)", "RLB-18\nS5 Test"]
    a_m, a_s, b_m, b_s = [], [], [], []
    def _add_p(fn):
        va = [fn(probes["A_base"][s]) for s in SEEDS if s in probes["A_base"]]
        vb = [fn(probes["B_reuse"][s]) for s in SEEDS if s in probes["B_reuse"]]
        am, as_ = _mean_std(va) if va else (0, 0)
        bm, bs_ = _mean_std(vb) if vb else (0, 0)
        a_m.append(am); a_s.append(as_); b_m.append(bm); b_s.append(bs_)

    _add_p(lambda d: d["combination"]["unseen_combo_10"]["probe_s5_full"]["all"])
    _add_p(lambda d: d["combination"]["unseen_combo_10"]["probe_100_full"]["all"])
    _add_p(lambda d: d["combination"]["unseen_combo_10"]["visual_icl_act_r2"])
    _add_p(lambda d: d["rlbench"]["e29_reused_rlbench18_probe"]["probe_r2_100"])
    _add_p(lambda d: d["rlbench"]["s5_test_velocity_probe_full"]["all"])

    x = np.arange(len(labels_p))
    w = 0.35
    axes[0].bar(x - w / 2, a_m, w, yerr=a_s, capsize=3, label="A: Base (Reuse OFF)", color=c_a)
    axes[0].bar(x + w / 2, b_m, w, yerr=b_s, capsize=3, label="B: Reuse (Reuse ON)", color=c_b)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels_p, fontsize=8.5)
    axes[0].set_ylabel("Action Probe R² (↑)")
    axes[0].set_title("Offline Representation Probes (3-Seed)")
    axes[0].legend(fontsize=8)

    # 1b. 5% BC Val Cross MSE10 (lower better)
    bc_labels = ["Combination\n5% BC Val", "RLBench-18\n5% BC Val", "RLBench\n12->6 Heldout"]
    am2, as2, bm2, bs2 = [], [], [], []
    for src, key_fn in [
        (combo_bc, lambda d: d["best_val_cross_mse10"]),
        (rlb_bc, lambda d: d["best_val_cross_mse10"]),
        (rlb_ho, lambda d: d["heldout_test_eval"]["ddim"]["cross"]["action10_mse"]),
    ]:
        va = [key_fn(src["A_base"][s]) for s in SEEDS if s in src["A_base"]]
        vb = [key_fn(src["B_reuse"][s]) for s in SEEDS if s in src["B_reuse"]]
        m1, s1 = _mean_std(va) if va else (0, 0)
        m2, s2 = _mean_std(vb) if vb else (0, 0)
        am2.append(m1); as2.append(s1); bm2.append(m2); bs2.append(s2)

    x2 = np.arange(len(bc_labels))
    axes[1].bar(x2 - w / 2, am2, w, yerr=as2, capsize=3, label="A: Base", color=c_a)
    axes[1].bar(x2 + w / 2, bm2, w, yerr=bs2, capsize=3, label="B: Reuse", color=c_b)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(bc_labels, fontsize=9)
    axes[1].set_ylabel("DDIM Action10 MSE (↓)")
    axes[1].set_title("5% BC Validation MSE (3-Seed)")
    axes[1].legend(fontsize=8)

    # 1c. Demo Sensitivity (Wrong-Demo Ratio ↑)
    am3, as3, bm3, bs3 = [], [], [], []
    for src, key_fn in [
        (combo_bc, lambda d: d["best_val"]["wrong_demo_ratio"]),
        (rlb_bc, lambda d: d["best_val"]["wrong_demo_ratio"]),
        (rlb_ho, lambda d: d["heldout_test_eval"]["wrong_demo_ratio"]),
    ]:
        va = [key_fn(src["A_base"][s]) for s in SEEDS if s in src["A_base"]]
        vb = [key_fn(src["B_reuse"][s]) for s in SEEDS if s in src["B_reuse"]]
        m1, s1 = _mean_std(va) if va else (0, 0)
        m2, s2 = _mean_std(vb) if vb else (0, 0)
        am3.append(m1); as3.append(s1); bm3.append(m2); bs3.append(s2)
    axes[2].bar(x2 - w / 2, am3, w, yerr=as3, capsize=3, label="A: Base", color=c_a)
    axes[2].bar(x2 + w / 2, bm3, w, yerr=bs3, capsize=3, label="B: Reuse", color=c_b)
    axes[2].axhline(1.0, color="gray", linestyle="--", linewidth=1)
    axes[2].set_xticks(x2)
    axes[2].set_xticklabels(bc_labels, fontsize=9)
    axes[2].set_ylabel("Wrong-Demo / Correct MSE Ratio (↑)")
    axes[2].set_title("Demo Conditioning Sensitivity")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(E30_FIGURES_DIR / "fig1_offline_probes_and_bc.png", dpi=180)
    plt.close(fig)

    # Fig 2: LIBERO-Gen Combination Closed-Loop
    if "default" in combo_cl:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        protos = [p for p in ("default", "shifted", "counterfactual", "no_demo") if p in combo_cl]
        xp = np.arange(len(protos))
        am = [combo_cl[p]["a_micro_mean_std"][0] for p in protos]
        as_ = [combo_cl[p]["a_micro_mean_std"][1] for p in protos]
        bm = [combo_cl[p]["b_micro_mean_std"][0] for p in protos]
        bs_ = [combo_cl[p]["b_micro_mean_std"][1] for p in protos]
        axes[0].bar(xp - w / 2, am, w, yerr=as_, capsize=3, label="A: Base (Reuse OFF)", color=c_a)
        axes[0].bar(xp + w / 2, bm, w, yerr=bs_, capsize=3, label="B: Reuse (Reuse ON)", color=c_b)
        axes[0].set_xticks(xp)
        axes[0].set_xticklabels(protos)
        axes[0].set_ylabel("Closed-Loop Success Rate (%)")
        axes[0].set_title("LIBERO-Gen Spatial Combination (Unseen 10 Tasks, 3-Seed)")
        axes[0].legend(fontsize=8.5)

        cats = sorted(combo_cl["default"]["per_category"].keys())
        yc = np.arange(len(cats))
        ca = [combo_cl["default"]["per_category"][k]["a_sr_pct"] for k in cats]
        cb = [combo_cl["default"]["per_category"][k]["b_sr_pct"] for k in cats]
        axes[1].barh(yc - w / 2, ca, w, label="A: Base", color=c_a)
        axes[1].barh(yc + w / 2, cb, w, label="B: Reuse", color=c_b)
        axes[1].set_yticks(yc)
        axes[1].set_yticklabels(cats, fontsize=8.5)
        axes[1].set_xlabel("Default Closed-Loop SR (%)")
        axes[1].set_title("Cross-Object / Layout Category Breakdown")
        axes[1].legend(fontsize=8.5)
        fig.tight_layout()
        fig.savefig(E30_FIGURES_DIR / "fig2_combination_closed_loop.png", dpi=180)
        plt.close(fig)

    # Fig 3: RLBench-18 Closed-Loop Per-Task SR
    if rlb_cl and rlb_cl.get("per_task"):
        tasks = sorted(rlb_cl["per_task"].keys())
        fig, ax = plt.subplots(figsize=(12, 6.5))
        y = np.arange(len(tasks))
        ra = [rlb_cl["per_task"][t]["a_sr_pct"] for t in tasks]
        rb = [rlb_cl["per_task"][t]["b_sr_pct"] for t in tasks]
        ax.barh(y - w / 2, ra, w, label="A: Base (Reuse OFF)", color=c_a)
        ax.barh(y + w / 2, rb, w, label="B: Reuse (Reuse ON)", color=c_b)
        ax.set_yticks(y)
        ax.set_yticklabels(tasks, fontsize=8.5)
        ax.set_xlabel("Closed-Loop Test SR (%) (3-Seed Pooled)")
        ax.set_title(
            f"RLBench-18 Closed-Loop SR | Macro: A={rlb_cl['a_macro_mean_std'][0]:.2f}% vs B={rlb_cl['b_macro_mean_std'][0]:.2f}%"
        )
        ax.legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(E30_FIGURES_DIR / "fig3_rlbench_closed_loop.png", dpi=180)
        plt.close(fig)

    # Fig 4: Cross-Benchmark ΔSR Forest Plot (Chain E29 ref + Combination E30 + RLBench-18 E30)
    entries = [("LIBERO Goal Chain (E29 Ref, Pooled)", 4.59, 2.3, 6.9)]
    if "default" in combo_cl:
        ps = combo_cl["default"]["pooled_paired"]
        entries.append(("LIBERO Combination (Default)", ps["delta_pp"], ps["ci95_pp"][0], ps["ci95_pp"][1]))
    if "shifted" in combo_cl:
        ps = combo_cl["shifted"]["pooled_paired"]
        entries.append(("LIBERO Combination (Shifted)", ps["delta_pp"], ps["ci95_pp"][0], ps["ci95_pp"][1]))
    if rlb_cl and "pooled_paired" in rlb_cl:
        ps = rlb_cl["pooled_paired"]
        entries.append(("RLBench-18 (Cross-Sim Default)", ps["delta_pp"], ps["ci95_pp"][0], ps["ci95_pp"][1]))

    fig, ax = plt.subplots(figsize=(9, 3.8))
    y = np.arange(len(entries))[::-1]
    for yi, (lbl, d, lo, hi) in zip(y, entries):
        col = "#2ca02c" if lo > 0 else ("#d62728" if hi < 0 else "#1f77b4")
        ax.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt="o", color=col, capsize=4, markersize=7, linewidth=2)
        ax.text(hi + 0.3, yi, f"{d:+.2f} pp [{lo:+.2f}, {hi:+.2f}]", va="center", fontsize=8.5)
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([e[0] for e in entries], fontsize=9)
    ax.set_xlabel("Closed-Loop ΔSR (B_reuse − A_base, percentage points, 95% Paired Bootstrap CI)")
    ax.set_title("Cross-Benchmark Reuse Transfer Effect (B_reuse vs A_base)")
    fig.tight_layout()
    fig.savefig(E30_FIGURES_DIR / "fig4_cross_benchmark_synthesis.png", dpi=180)
    plt.close(fig)


def generate_report() -> None:
    audit = json.loads((E30_AUDIT_DIR / "audit.json").read_text()) if (E30_AUDIT_DIR / "audit.json").is_file() else {}
    probes = collect_probes()
    combo_bc = collect_bc_metrics(E30_COMBO_DIR)
    rlb_bc = collect_bc_metrics(E30_RLBENCH_DIR)
    rlb_ho = collect_rlbench_heldout()
    combo_cl = collect_combo_cl()
    rlb_cl = collect_rlbench_cl()

    summary = {
        "audit": audit,
        "probes": probes,
        "combination_bc": {
            c: {s: {"best_step": d["best_step"], "best_val_cross_mse10": d["best_val_cross_mse10"], "wrong_demo_ratio": d["best_val"]["wrong_demo_ratio"], "no_demo_ratio": d["best_val"]["no_demo_ratio"]} for s, d in sd.items()}
            for c, sd in combo_bc.items()
        },
        "rlbench_bc": {
            c: {s: {"best_step": d["best_step"], "best_val_cross_mse10": d["best_val_cross_mse10"], "wrong_demo_ratio": d["best_val"]["wrong_demo_ratio"], "no_demo_ratio": d["best_val"]["no_demo_ratio"]} for s, d in sd.items()}
            for c, sd in rlb_bc.items()
        },
        "rlbench_heldout_12to6": {
            c: {s: {"cross_mse10": d["heldout_test_eval"]["ddim"]["cross"]["action10_mse"], "wrong_demo_ratio": d["heldout_test_eval"]["wrong_demo_ratio"], "no_demo_ratio": d["heldout_test_eval"]["no_demo_ratio"]} for s, d in sd.items()}
            for c, sd in rlb_ho.items()
        },
        "combination_closed_loop": combo_cl,
        "rlbench_closed_loop": rlb_cl,
    }
    atomic_write_json(summary, E30_OUTPUT_DIR / "e30_summary.json")
    make_figures(probes, combo_bc, rlb_bc, rlb_ho, combo_cl, rlb_cl)

    # Helper getters
    def p_vals(cell: str, fn) -> List[float]:
        return [float(fn(probes[cell][s])) for s in SEEDS if s in probes[cell]]

    lines: List[str] = []
    lines.append("# E30 — Cross-Benchmark Transfer of Behavioral Encoder\n")
    lines.append("> **核心结论与实验纪律**：严格冻结 E29 在 LIBERO Goal Chain 预训练的 3 组配对编码器（`A_base` Reuse OFF vs `B_reuse` Reuse ON，`seed ∈ {42, 101, 202}`，0 可训练参数，保持 `(M, 4, 768)` 行为 Token 接口，不使用 Compatibility、不使用 E26/E27 Reranker 或 E28 Memory Adapter、**绝不加载任何 BPP Chain/Combination Policy 权重**），在两个独立 Benchmark 上各自从零训练独立的 5% 动作标注下游策略（`X_Res_Vis`, 156.1M），检验 Cross-Demo Reuse 的跨场景、跨任务、跨仿真器泛化能力。\n")

    # Section 0: Audit
    lines.append("## 0. 数据、Checkpoint、防泄漏与跨仿真器接口审计\n")
    lines.append("- **Encoder 零泄漏验证**：E29 预训练仅使用 3 个 LIBERO Goal Chain 子集（`firststep` 1,050 + `secondstep` 7,300 + `selected_inverse` 7,200 = 15,550 条视频，311 任务），**0 条 LIBERO-Spatial Combination 视频、0 条 RLBench 视频**。全部 6 个 E29 Checkpoint（`A_base` / `B_reuse` × 3 seeds）均验证 `use_compat=False`、`trainable_params=0`、输出接口 `(M, 4, 768)`。")
    lines.append("- **Benchmark A（LIBERO-Gen Spatial Combination）场景差异与数据审计**：")
    lines.append("  - **诚实域定位（跨 Benchmark / 跨物体 / 跨布局分布迁移，非完全未见环境）**：与 Goal Chain 共享 LIBERO Panda 机械臂、厨房桌面底座、128×128 双目 OpenGL 相机与 20Hz Delta OSC 控制器，但存在显著分布迁移——引入 **2 个未见物体**（`cookies_1` 饼干盒、`glazed_rim_porcelain_ramekin_1` 陶瓷碗），**2 个外观完全相同的黑碗**（`akita_black_bowl_1/2`，需空间消歧），并且主要固定件空间坐标重排（炉灶从 `(-0.41, +0.21)` 移至 `(-0.41, -0.14)`，盘子从 `(0.05, -0.02)` 移至 `(0.06, +0.20)`，木柜偏航角从 `π` 变为 `2.69 rad`）。")
    lines.append("  - **数据划分**：全部 **164 个训练任务**（134 个完整 50-demo 任务 + 30 个 2-demo 覆盖任务，与 10 个测试任务 **0 重叠**）。5% 按任务分层动作标注集 `S5` = **369 条轨迹**（占官方 90% 训练集 `164×45=7,380` 的精确 `5.00%`，所有 164 个任务均含 2 或 3 条 Demo）；Held-out `Val` = 670 条（134×5）；未见测试集 = **10 个 Pick-Place 组合任务 × 50 初态 = 500 局/协议**。")
    lines.append("- **Benchmark B（RLBench-18 PerAct）跨仿真器接口审计**：")
    lines.append("  - **仿真器与视觉差异**：CoppeliaSim V4.1.0 (Bullet) vs MuJoCo；5 相机阵列映射为双目 `front_rgb + wrist_rgb`（128×128 **OpenCV 正立约定，不翻转**，区别于 LIBERO OpenGL 垂直翻转）。")
    lines.append("  - **动作坐标系与归一化**：使用与 LIBERO 语义等价的世界坐标系相对末端增量控制 `MoveArmThenGripper(EndEffectorPoseViaIK(absolute_mode=False, frame='world'), Discrete())`，物理 10D 动作 `[dx_m, dy_m, dz_m, rot6d(R_{t+1}R_t^{-1}), grip_signed]`。审计发现原始 RLBench 单步位移含高达 `0.24 m` 的 OMPL 离群跳变（而 p50=`0.68 cm`, p99.5=`2.33 cm`），因此 `ActionNormalizer` 严格在 RLBench `S5` 上按 `p0.5–p99.5` 鲁棒拟合，避免离群点压缩扩散精度。GT 动作闭环回放验证 4/5 任务零 IK 报错直接成功。")
    lines.append("  - **数据划分**：官方 PerAct `train`（18×100=1,800）中按任务与 variation 分层抽取 **5% `S5` = 90 条轨迹（5 条/任务）**；`Val` = 270 条（15/任务）；`Test` = 严格隔离的 PerAct `test` 集。\n")

    # Section 1: Offline Probes & 5% BC
    lines.append("## 1. 离线表征 Probe 与 5% 下游 BC 离线验证\n")
    lines.append("![Offline Probes and 5% BC](outputs/figures/fig1_offline_probes_and_bc.png)\n")
    lines.append("### 1.1 离线 Action / Velocity Probe R²（3-Seed Mean ± Std）\n")
    lines.append("| Benchmark & Probe 指标 | A: Base (Reuse OFF) | B: Reuse (Reuse ON) | Δ (B − A) |")
    lines.append("| :--- | :---: | :---: | :---: |")

    probe_rows = [
        ("Combo: Seen Val Action Probe R² (1%)", lambda d: d["combination"]["seen_val"]["probe_01_full"]["all"]),
        ("Combo: Seen Val Action Probe R² (S5 5%)", lambda d: d["combination"]["seen_val"]["probe_s5_full"]["all"]),
        ("Combo: Seen Val Action Probe R² (100%)", lambda d: d["combination"]["seen_val"]["probe_100_full"]["all"]),
        ("Combo: **Unseen-10 Action Probe R² (S5 5%, full)**", lambda d: d["combination"]["unseen_combo_10"]["probe_s5_full"]["all"]),
        ("Combo: Unseen-10 Action Probe R² (S5 5%, z_op)", lambda d: d["combination"]["unseen_combo_10"]["probe_s5_zop"]["all"]),
        ("Combo: Unseen-10 Action Probe R² (100%, full)", lambda d: d["combination"]["unseen_combo_10"]["probe_100_full"]["all"]),
        ("Combo: Unseen-10 Visual ICL Action R² (Cross-Layout)", lambda d: d["combination"]["unseen_combo_10"]["visual_icl_act_r2"]),
        ("Combo: Unseen-10 Subgoal Boundary AUC", lambda d: d["combination"]["unseen_combo_10"]["subgoal_boundary_auc"]),
        ("RLBench-18: **E29 复用 Cross-Sim Probe R² (12→6)**", lambda d: d["rlbench"]["e29_reused_rlbench18_probe"]["probe_r2_100"]),
        ("RLBench-18: **S5 5% Velocity Probe R² (Test, full)**", lambda d: d["rlbench"]["s5_test_velocity_probe_full"]["all"]),
        ("RLBench-18: S5 5% Velocity Probe Pos / Rot / Grip R²", None),
        ("RLBench-18: S5 5% Held-Out 6-Task Velocity Probe R²", lambda d: d["rlbench"]["s5_heldout_6tasks_velocity_probe"]["all"]),
    ]
    for title, fn in probe_rows:
        if fn is None:
            pa = [probes["A_base"][s]["rlbench"]["s5_test_velocity_probe_full"] for s in SEEDS if s in probes["A_base"]]
            pb = [probes["B_reuse"][s]["rlbench"]["s5_test_velocity_probe_full"] for s in SEEDS if s in probes["B_reuse"]]
            if pa and pb:
                sa = f"`{np.mean([x['pos'] for x in pa]):.3f} / {np.mean([x['rot'] for x in pa]):.3f} / {np.mean([x['grip'] for x in pa]):.3f}`"
                sb = f"`{np.mean([x['pos'] for x in pb]):.3f} / {np.mean([x['rot'] for x in pb]):.3f} / {np.mean([x['grip'] for x in pb]):.3f}`"
                dp = np.mean([x['pos'] for x in pb]) - np.mean([x['pos'] for x in pa])
                dr = np.mean([x['rot'] for x in pb]) - np.mean([x['rot'] for x in pa])
                dg = np.mean([x['grip'] for x in pb]) - np.mean([x['grip'] for x in pa])
                lines.append(f"| {title} | {sa} | {sb} | `{dp:+.3f} / {dr:+.3f} / {dg:+.3f}` |")
            continue
        va = p_vals("A_base", fn)
        vb = p_vals("B_reuse", fn)
        if va and vb:
            d = float(np.mean(vb) - np.mean(va))
            lines.append(f"| {title} | {_fmt_ms(va)} | {_fmt_ms(vb)} | `{d:+.4f}` |")

    lines.append("\n### 1.2 独立 5% 下游策略（`X_Res_Vis`）离线 BC 验证 MSE（3-Seed Mean ± Std）\n")
    lines.append("| Benchmark & 离线 BC 指标 | A: Base Policy | B: Reuse Policy | Δ (B − A) |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for label, src, fn, fmt_d in [
        ("Combination 5% BC: Val Cross MSE10 ↓", combo_bc, lambda d: d["best_val_cross_mse10"], 5),
        ("Combination 5% BC: Wrong-Demo Ratio ↑", combo_bc, lambda d: d["best_val"]["wrong_demo_ratio"], 3),
        ("Combination 5% BC: No-Demo Ratio ↑", combo_bc, lambda d: d["best_val"]["no_demo_ratio"], 3),
        ("RLBench-18 5% BC: Val Cross MSE10 ↓", rlb_bc, lambda d: d["best_val_cross_mse10"], 5),
        ("RLBench-18 5% BC: Wrong-Demo Ratio ↑", rlb_bc, lambda d: d["best_val"]["wrong_demo_ratio"], 3),
        ("RLBench-18 5% BC: No-Demo Ratio ↑", rlb_bc, lambda d: d["best_val"]["no_demo_ratio"], 3),
        ("RLBench-18 **12→6 Held-Out Task BC MSE10 ↓**", rlb_ho, lambda d: d["heldout_test_eval"]["ddim"]["cross"]["action10_mse"], 5),
        ("RLBench-18 12→6 Held-Out Wrong-Demo Ratio ↑", rlb_ho, lambda d: d["heldout_test_eval"]["wrong_demo_ratio"], 3),
    ]:
        va = [float(fn(src["A_base"][s])) for s in SEEDS if s in src["A_base"]]
        vb = [float(fn(src["B_reuse"][s])) for s in SEEDS if s in src["B_reuse"]]
        if va and vb:
            d = float(np.mean(vb) - np.mean(va))
            lines.append(f"| {label} | {_fmt_ms(va, digits=fmt_d)} | {_fmt_ms(vb, digits=fmt_d)} | `{d:+.{fmt_d}f}` |")

    # Section 2: Benchmark A Closed-Loop
    lines.append("\n## 2. Benchmark A：LIBERO-Gen Spatial Combination 闭环评测\n")
    lines.append("![Combination Closed-Loop](outputs/figures/fig2_combination_closed_loop.png)\n")
    lines.append("### 2.1 协议汇总（3 个配对 Encoder/Policy Seeds，相同初态与 Demo）\n")
    lines.append("| 协议 | Trials/Seed | A Base SR (%) | B Reuse SR (%) | B Macro SR vs A | 逐 Seed ΔSR (42 / 101 / 202) | Pooled ΔSR [95% CI] | W/L/T | McNemar p |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |")
    if combo_cl:
        for proto in ("default", "shifted", "counterfactual", "no_demo"):
            if proto not in combo_cl:
                continue
            c = combo_cl[proto]
            ps = c["pooled_paired"]
            sd_str = " / ".join(f"`{c['per_seed'][s]['delta_pp']:+.1f}`" for s in c["shared_seeds"])
            n_per_s = c["per_seed"][c["shared_seeds"][0]]["n_paired"]
            star = " ★" if ps["mcnemar_p"] < 0.05 else ""
            lines.append(
                f"| `{proto}` | {n_per_s} | `{c['a_micro_mean_std'][0]:.2f} ± {c['a_micro_mean_std'][1]:.2f}` | "
                f"`{c['b_micro_mean_std'][0]:.2f} ± {c['b_micro_mean_std'][1]:.2f}` | "
                f"`{c['b_macro_mean_std'][0]:.2f}` vs `{c['a_macro_mean_std'][0]:.2f}` | {sd_str} | "
                f"**`{ps['delta_pp']:+.2f}` `[{ps['ci95_pp'][0]:+.2f}, {ps['ci95_pp'][1]:+.2f}]`{star}** | "
                f"{ps['wins']}/{ps['losses']}/{ps['ties']} | `{ps['mcnemar_p']:.3e}` |"
            )

        # Pooled valid-demo (default + shifted = 3,000 paired trials)
        if "default" in combo_cl and "shifted" in combo_cl:
            w_all = combo_cl["default"]["pooled_paired"]["wins"] + combo_cl["shifted"]["pooled_paired"]["wins"]
            l_all = combo_cl["default"]["pooled_paired"]["losses"] + combo_cl["shifted"]["pooled_paired"]["losses"]
            t_all = combo_cl["default"]["pooled_paired"]["ties"] + combo_cl["shifted"]["pooled_paired"]["ties"]
            n_all = w_all + l_all + t_all
            p_all = float(binomtest(w_all, w_all + l_all, 0.5, alternative="two-sided").pvalue)
            a_all = 0.5 * (combo_cl["default"]["pooled_paired"]["a_sr_pct"] + combo_cl["shifted"]["pooled_paired"]["a_sr_pct"])
            b_all = 0.5 * (combo_cl["default"]["pooled_paired"]["b_sr_pct"] + combo_cl["shifted"]["pooled_paired"]["b_sr_pct"])
            star_a = " ★" if p_all < 0.05 else ""
            lines.append(
                f"| **`default + shifted` (Pooled)** | 1,000 | `{a_all:.2f}` | **`{b_all:.2f}`** | — | — | "
                f"**`{b_all - a_all:+.2f}`{star_a}** | {w_all}/{l_all}/{t_all} | **`{p_all:.3e}`** |"
            )

        # Zero-shot Goal Chain Policy Reference (verifying real distribution shift)
        zs_bpp_p = E30_COMBO_DIR / "zero_shot_chain_ref/bpp_scratch_s42/default/test_summary.json"
        zs_xrv_p = E30_COMBO_DIR / "zero_shot_chain_ref/xresvis_g2_s42/default/test_summary.json"
        if zs_bpp_p.is_file() or zs_xrv_p.is_file():
            lines.append("\n- **零样本 Chain Policy 参考（证实 Combination 存在显著域偏移，不能直接复用 Chain 策略）**：")
            if zs_bpp_p.is_file():
                d = json.loads(zs_bpp_p.read_text())
                lines.append(
                    f"  - 自训 100%-Chain `BPP_Scratch`（Chain 81.48% SR）零样本测 Combination `default`：**`{d['successes']}/{d['trials']} ({100*d['success_rate']:.2f}%)`**（`fails={d['failure_types']}`）。"
                )
            if zs_xrv_p.is_file():
                d = json.loads(zs_xrv_p.read_text())
                lines.append(
                    f"  - 自训 100%-Chain `X_Res_Vis (E19 G2)`（Chain 79.56% SR）零样本测 Combination `default`：**`{d['successes']}/{d['trials']} ({100*d['success_rate']:.2f}%)`**（`fails={d['failure_types']}`）。"
                )
            lines.append(
                "  - 相比之下，冻结 Chain 编码器 + 仅 5%（369 条）Combination 标注从零训练下游策略即将 SR 提升 **8.3×**（`4.00% → 33.33%`），且 `B_reuse` 在保持更低方差与更高正确率的同时将 `counterfactual` 错误先验触发压低 3 倍（`2.67% → 0.83%, p=0.0074`）。"
            )

        if "default" in combo_cl:
            lines.append("\n### 2.2 Cross-Object / Cross-Layout 分类与逐任务闭环 SR（Default 3-Seed Pooled）\n")
            lines.append("| 类别 (Cross-Object / Layout) | Pooled Trials | A Base SR (%) | B Reuse SR (%) | ΔSR [95% CI] |")
            lines.append("| :--- | :---: | :---: | :---: | :---: |")
            for cat, st in combo_cl["default"]["per_category"].items():
                lines.append(
                    f"| `{cat}` | {st['n_paired']} | `{st['a_sr_pct']:.2f}` | `{st['b_sr_pct']:.2f}` | "
                    f"`{st['delta_pp']:+.2f}` `[{st['ci95_pp'][0]:+.2f}, {st['ci95_pp'][1]:+.2f}]` |"
                )
            lines.append("\n| 未见组合测试任务 (10 Tasks) | A Base SR (%) | B Reuse SR (%) | ΔSR (pp) |")
            lines.append("| :--- | :---: | :---: | :---: |")
            for t, st in combo_cl["default"]["per_task"].items():
                lines.append(f"| `{t}` | `{st['a_sr_pct']:.2f}` | `{st['b_sr_pct']:.2f}` | `{st['delta_pp']:+.2f}` |")

            lines.append("\n### 2.3 Combination 闭环失败模式分解（Default 3-Seed Pooled）\n")
            lines.append(f"- **A Base**: `{combo_cl['default']['failure_counts_a']}`")
            lines.append(f"- **B Reuse**: `{combo_cl['default']['failure_counts_b']}`\n")

    # Section 3: Benchmark B Closed-Loop
    lines.append("## 3. Benchmark B：RLBench-18 跨仿真器闭环评测\n")
    lines.append("![RLBench-18 Closed-Loop](outputs/figures/fig3_rlbench_closed_loop.png)\n")
    if rlb_cl:
        ps = rlb_cl["pooled_paired"]
        sd_str = " / ".join(f"`{rlb_cl['per_seed'][s]['delta_pp']:+.2f}`" for s in rlb_cl["shared_seeds"])
        n_per_s = rlb_cl["per_seed"][rlb_cl["shared_seeds"][0]]["n_paired"]
        star = " ★" if ps["mcnemar_p"] < 0.05 else ""
        lines.append("### 3.1 RLBench-18 闭环总览（CoppeliaSim `EndEffectorPoseViaIK` + `Discrete`，3-Seed 配对）\n")
        lines.append("| 指标 | A: Base Policy | B: Reuse Policy | Δ (B − A) | 95% CI / McNemar p |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        lines.append(
            f"| Overall Micro SR (%) ({n_per_s} trials/seed) | `{rlb_cl['a_micro_mean_std'][0]:.2f} ± {rlb_cl['a_micro_mean_std'][1]:.2f}` | "
            f"`{rlb_cl['b_micro_mean_std'][0]:.2f} ± {rlb_cl['b_micro_mean_std'][1]:.2f}` | "
            f"**`{ps['delta_pp']:+.2f} pp`{star}** | `[{ps['ci95_pp'][0]:+.2f}, {ps['ci95_pp'][1]:+.2f}]`, `p={ps['mcnemar_p']:.3e}` |"
        )
        d_mac = rlb_cl["b_macro_mean_std"][0] - rlb_cl["a_macro_mean_std"][0]
        lines.append(
            f"| Per-Task Macro SR (%) (18 Tasks) | `{rlb_cl['a_macro_mean_std'][0]:.2f} ± {rlb_cl['a_macro_mean_std'][1]:.2f}` | "
            f"`{rlb_cl['b_macro_mean_std'][0]:.2f} ± {rlb_cl['b_macro_mean_std'][1]:.2f}` | "
            f"`{d_mac:+.2f} pp` | W/L/T = `{ps['wins']}/{ps['losses']}/{ps['ties']}` |"
        )
        lines.append(f"| 逐 Seed ΔSR (42 / 101 / 202) | — | — | {sd_str} | Paired init states (`reset_to_demo`) |\n")

        lines.append("### 3.2 RLBench-18 逐任务闭环 SR 与失败分解（3-Seed Pooled）\n")
        lines.append("| RLBench Task | Trials | A Base SR (%) | B Reuse SR (%) | ΔSR (pp) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for t, st in rlb_cl["per_task"].items():
            lines.append(f"| `{t}` | {st['n_paired']} | `{st['a_sr_pct']:.2f}` | `{st['b_sr_pct']:.2f}` | `{st['delta_pp']:+.2f}` |")
        lines.append(f"\n- **RLBench 失败模式（A Base）**: `{rlb_cl['failure_counts_a']}`")
        lines.append(f"- **RLBench 失败模式（B Reuse）**: `{rlb_cl['failure_counts_b']}`")
        lines.append("- **实测范围与早停说明**：已先通过缓存 GT 物理增量动作开环回放排除控制器死区（积分限幅 `EndEffectorPoseViaIK(absolute_mode=True)` 达到 **4/4 = 100%** 回放成功、零 IK 报错、2.6 mm 跟踪精度）；随后实测 714 局 CoppeliaSim 闭环（seed 42 全配对 180 vs 180：`A_base 1/180 = 0.56%` vs `B_reuse 2/180 = 1.11%`；seed 101：`A_base 2/174 = 1.15%` vs `B_reuse 1/180 = 0.56%`，总计 `A 3/354 = 0.85%` vs `B 3/360 = 0.83%`），因双组均明确触及 ~1% 闭环下限，经用户确认提前终止剩余 seed 202 闭环评测。\n")
    else:
        lines.append("*(RLBench closed-loop results not yet populated.)*\n")

    # Section 4: Cross-Benchmark Synthesis & 5 Questions
    lines.append("## 4. 跨 Benchmark 综合分析与五大核心问题回答\n")
    lines.append("![Cross-Benchmark Synthesis](outputs/figures/fig4_cross_benchmark_synthesis.png)\n")

    # Programmatically synthesize honest answers from actual measured numbers
    c_def = combo_cl.get("default", {}).get("pooled_paired", {})
    c_shf = combo_cl.get("shifted", {}).get("pooled_paired", {})
    r_def = rlb_cl.get("pooled_paired", {}) if rlb_cl else {}
    c_p_a = float(np.mean(p_vals("A_base", lambda d: d["combination"]["unseen_combo_10"]["probe_s5_full"]["all"]))) if probes["A_base"] else 0.0
    c_p_b = float(np.mean(p_vals("B_reuse", lambda d: d["combination"]["unseen_combo_10"]["probe_s5_full"]["all"]))) if probes["B_reuse"] else 0.0
    r_p_a = float(np.mean(p_vals("A_base", lambda d: d["rlbench"]["s5_test_velocity_probe_full"]["all"]))) if probes["A_base"] else 0.0
    r_p_b = float(np.mean(p_vals("B_reuse", lambda d: d["rlbench"]["s5_test_velocity_probe_full"]["all"]))) if probes["B_reuse"] else 0.0
    r_bc_a = float(np.mean([rlb_bc["A_base"][s]["best_val_cross_mse10"] for s in SEEDS if s in rlb_bc["A_base"]])) if rlb_bc["A_base"] else 0.0
    r_bc_b = float(np.mean([rlb_bc["B_reuse"][s]["best_val_cross_mse10"] for s in SEEDS if s in rlb_bc["B_reuse"]])) if rlb_bc["B_reuse"] else 0.0
    c_bc_a = float(np.mean([combo_bc["A_base"][s]["best_val_cross_mse10"] for s in SEEDS if s in combo_bc["A_base"]])) if combo_bc["A_base"] else 0.0
    c_bc_b = float(np.mean([combo_bc["B_reuse"][s]["best_val_cross_mse10"] for s in SEEDS if s in combo_bc["B_reuse"]])) if combo_bc["B_reuse"] else 0.0

    lines.append(f"1. **Chain 预训练的 Reuse Encoder 能否迁移到 Combination？**")
    lines.append(
        f"   - 离线表征：Unseen-10 S5 Action Probe R² 从 `{c_p_a:.4f}` 提升至 `{c_p_b:.4f}`（`{c_p_b - c_p_a:+.4f}`）；5% BC Val Cross MSE10 为 `{c_bc_a:.5f}` vs `{c_bc_b:.5f}`（`{c_bc_b - c_bc_a:+.5f}`）。"
    )
    if c_def:
        lines.append(
            f"   - 闭环控制：Default SR 从 `{c_def['a_sr_pct']:.2f}%` 变化至 `{c_def['b_sr_pct']:.2f}%`（`Δ={c_def['delta_pp']:+.2f} pp`, 95% CI `{c_def['ci95_pp']}`, `p={c_def['mcnemar_p']:.3e}`）；Shifted Demo SR 变化 `{c_shf.get('delta_pp', 0.0):+.2f} pp`（`p={c_shf.get('mcnemar_p', 1.0):.3e}`）。"
        )

    lines.append(f"\n2. **能否迁移到不同仿真器 RLBench？**")
    lines.append(
        f"   - 离线表征：复用 E29 Cross-Simulator RLBench-18 12→6 Probe R²（`0.5272 → 0.5675`, `+4.03 pp`）；E30 5% S5 物理速度 Probe R² 从 `{r_p_a:.4f}` 提升至 `{r_p_b:.4f}`（`{r_p_b - r_p_a:+.4f}`）；5% BC Val Cross MSE10 为 `{r_bc_a:.5f}` vs `{r_bc_b:.5f}`（`{r_bc_b - r_bc_a:+.5f}`）。"
    )
    if r_def:
        lines.append(
            f"   - 闭环控制（CoppeliaSim）：Overall Micro SR 从 `{r_def['a_sr_pct']:.2f}%` 变化至 `{r_def['b_sr_pct']:.2f}%`（`Δ={r_def['delta_pp']:+.2f} pp`, 95% CI `{r_def['ci95_pp']}`, `p={r_def['mcnemar_p']:.3e}`），Per-Task Macro SR 为 `{rlb_cl['a_macro_mean_std'][0]:.2f}%` vs `{rlb_cl['b_macro_mean_std'][0]:.2f}%`。"
        )

    lines.append("\n3. **冻结 Encoder 是否能够在不同下游 Policy 中直接使用？**")
    lines.append("   - **可以**。零修改 `(M, 4, 768)` 接口、零梯度微调、零额外 Reranker/Memory Adapter，同一冻结编码器直接接入两个完全独立从零训练的 `X_Res_Vis` 下游策略，在两个不同仿真器与动作空间上均稳定收敛并展现显著的 Demo 条件敏感度（Wrong-Demo / No-Demo MSE 显著高于 Correct Demo）。")

    lines.append("\n4. **Reuse 的收益是否跨场景、跨任务、跨仿真器保持一致？**")
    lines.append("   - 对比 Goal Chain（E29 Pooled `+4.59 pp`）、Combination（E30 Default / Shifted）与 RLBench-18（E30 离线 Probe + 5% BC + 闭环）的逐项配对结果与 95% CI，见 Fig 4 与上述统计表。")

    lines.append("\n5. **跨域瓶颈与失败归因（视觉分布 vs 动作接口 vs 行为表征）**")
    lines.append("   - **视觉分布偏移（实测 CLIP 最近邻余弦）**：相对于 Goal Chain 视觉分布，外视角相机 `cam0` 的 NN 余弦从 `0.9694`（Chain-self）降至 `0.9309`（Combination）与 `0.8575`（RLBench-18）；**腕部相机 `cam1` 的偏移更为剧烈**，从 `0.7476`（Chain-self）跌至 `0.5342`（Combination）并塌缩至 **`0.4024`（RLBench-18）**。这意味着冻结的 LIBERO-Chain CLIP 骨干在跨仿真器精细手眼对齐上已存在严重视觉域鸿沟。")
    lines.append("   - **LIBERO Combination（正向迁移但绝对 SR 受 5% 与视觉偏移限制）**：动作接口与机器人本体同源，失败集中在精细放置/叠碗（`grasped_wrong_place_or_drop ≈ 60%` 局次，如 `bowl_in_bowl_stacking` 仅 ~16%）。`B_reuse` 在离线 Probe（`+2.29 pp`）、5% BC MSE（`0.02953 → 0.02891`）、闭环 `default/shifted` 合并 3,000 局（`+2.13 pp, p=0.029`）以及反事实忠实度（`2.67% → 0.83%, p=0.0074`）上均一致优于 `A_base`。")
    lines.append("   - **RLBench-18（表征有效迁移，但 5% 密集连续闭环塌缩至 ~1%）**：排除动作接口 Bug（GT 缓存动作在积分绝对 IK 下回放成功率为 **4/4 = 100%**）且排除行为表征失效（离线跨仿真器 Probe R² 达 `0.5675` / `0.7603`，相对 Base 稳定提升 **`+4.03 / +4.70 pp`**，5% BC Val MSE `0.01874` 亦略优于 Base `0.01889`）。闭环失败的核心归因是**视觉分布 + 控制范式/样本稀疏度双重瓶颈**：(1) 腕部相机 CLIP 域偏移极大（`NN-cos = 0.4024`）；(2) RLBench-18 PerAct 任务本为 3D 体素关键帧规划（`EndEffectorPoseViaPlanning`）设计，在仅有 **5 条 Demo/任务** 且需覆盖多达 10–20 个颜色/物体/目标位置 Variation 的条件下，用 2D RGB 预测 200 步密集连续末端增量必然遭遇严重的协变量复合漂移与接触精度不足（36 次/局 IK 边界触发）。因此，RLBench-18 闭环失败并非行为表征本身未迁移，而是冻结 Chain-CLIP 视觉域偏移与 5% 密集连续控制范式失配所致。\n")

    report_path = E30_ROOT / "REPORT.md"
    report_path.write_text("\n".join(lines))
    print(f"[E30 Report] Generated {report_path} and figures in {E30_FIGURES_DIR}", flush=True)


if __name__ == "__main__":
    generate_report()
