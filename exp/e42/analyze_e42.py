#!/usr/bin/env python3
"""E42 Statistical Analysis & Publication-Grade Figure Generator.

Computes exact paired two-sided McNemar tests + 10,000-resample 95% bootstrap CIs
across all strictly aligned Spatial Combination Unseen-10 and Goal Chain arms,
writes structured `analysis_summary.json`, and generates 4 publication figures in
`exp/e42/outputs/figures/`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

REPO_EXP = Path("/data2/huangxiangyun/project/icl/exp")
E34_CL = REPO_EXP / "e34/phase_c/outputs/closed_loop"
E42_CL = REPO_EXP / "e42/outputs/closed_loop_pure5"
FIG_DIR = REPO_EXP / "e42/outputs/figures"
OUT_JSON = REPO_EXP / "e42/outputs/analysis_summary.json"


def _load_combo_map(run_dir: Path, proto: str) -> Dict[Tuple[str, int], int]:
    csv_p = run_dir / proto / "rollout_results.csv"
    if not csv_p.is_file():
        return {}
    out: Dict[Tuple[str, int], int] = {}
    with open(csv_p, "r", newline="") as f:
        for r in csv.DictReader(f):
            out[(r["task"], int(r["layout"]))] = 1 if str(r["success"]).lower() == "true" else 0
    return out


def _load_chain_map(run_dir: Path, proto: str) -> Dict[Tuple[str, int], int]:
    csv_p = run_dir / proto / "rollout_results.csv"
    if not csv_p.is_file():
        return {}
    out: Dict[Tuple[str, int], int] = {}
    with open(csv_p, "r", newline="") as f:
        for r in csv.DictReader(f):
            col = "demo_following_success" if "demo_following_success" in r else "success"
            out[(r["task"], int(r["layout"]))] = 1 if str(r[col]).lower() == "true" else 0
    return out


def _load_chain_orig_map(run_dir: Path, proto: str) -> Dict[Tuple[str, int], int]:
    csv_p = run_dir / proto / "rollout_results.csv"
    if not csv_p.is_file():
        return {}
    out: Dict[Tuple[str, int], int] = {}
    with open(csv_p, "r", newline="") as f:
        for r in csv.DictReader(f):
            col = "orig_task_success" if "orig_task_success" in r else "success"
            out[(r["task"], int(r["layout"]))] = 1 if str(r[col]).lower() == "true" else 0
    return out


def paired_mcnemar_and_ci(
    a_map: Dict[Tuple[str, int], int],
    b_map: Dict[Tuple[str, int], int],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    keys = sorted(set(a_map.keys()) & set(b_map.keys()))
    if not keys:
        return {"n": 0}
    a = np.array([a_map[k] for k in keys], dtype=np.int32)
    b = np.array([b_map[k] for k in keys], dtype=np.int32)
    n = len(keys)
    n10 = int(((a == 1) & (b == 0)).sum())  # A wins, B fails
    n01 = int(((a == 0) & (b == 1)).sum())  # B wins, A fails
    disc = n10 + n01
    pval = float(binomtest(n10, disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0

    diff = float((a.mean() - b.mean()) * 100.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diffs = (a[idx].mean(axis=1) - b[idx].mean(axis=1)) * 100.0
    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])
    return {
        "n": n,
        "a_sr_pct": round(float(a.mean() * 100.0), 2),
        "b_sr_pct": round(float(b.mean() * 100.0), 2),
        "diff_pp": round(diff, 2),
        "ci95_lo": round(float(ci_lo), 2),
        "ci95_hi": round(float(ci_hi), 2),
        "n10_a_only": n10,
        "n01_b_only": n01,
        "mcnemar_p": pval,
    }


def load_pooled(loader, run_dir: Path, protos: Tuple[str, ...]) -> Dict[Tuple[str, int], int]:
    pooled: Dict[Tuple[str, int], int] = {}
    for p in protos:
        m = loader(run_dir, p)
        for k, v in m.items():
            pooled[(f"{p}::{k[0]}", k[1])] = v
    return pooled


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    combo_dirs = {
        "E34-D": E34_CL / "combination/eval/D_multi_domainmean/seed_42",
        "E34-B": E34_CL / "combination/eval/B_multi_within/seed_42",
        "E34-D+16K": E42_CL / "combination_e34d_cont16k_vanilla5",
        "Rel-Reuse-v2 (s42)": E42_CL / "combination_rel_reuse_v2_vanilla5",
        "Rel-Reuse-v2 (s43)": E42_CL / "combination_rel_reuse_v2_vanilla5_s43",
        "Rel-Reuse-v3": E42_CL / "combination_rel_reuse_v3_vanilla5",
        "Rel-Reuse-v4": E42_CL / "combination_rel_reuse_v4_vanilla5",
        "Rel-Reuse-v4b": E42_CL / "combination_rel_reuse_v4b_vanilla5",
        "Rel-Reuse-v2+vd0.1": E42_CL / "combination_combo_rel_reuse_v2_vdrop010",
        "Rel-Reuse-v2+vd0.2": E42_CL / "combination_combo_rel_reuse_v2_vdrop020",
        "WholeVid-NoReuse (W4)": E42_CL / "combination_wholevid_noreuse_vanilla5",
        "WholeVid-RelReuse v1 (W4H3)": E42_CL / "combination_wholevid_relreuse_vanilla5",
        "WholeVid-NoReuse-v2 (W6)": E42_CL / "combination_wholevid_noreuse_v2_vanilla5",
        "WholeVid-RelReuse v2 (W6H3)": E42_CL / "combination_wholevid_relreuse_v2_vanilla5",
        "WholeVid-RelReuse v3 (W6H5)": E42_CL / "combination_wholevid_relreuse_v3_h5_vanilla5",
        "WholeVid-RelReuse v4 (W4H3,v2)": E42_CL / "combination_wholevid_relreuse_v4_w4_vanilla5",
        "WholeVid-RelReuse v5 (W4H5)": E42_CL / "combination_wholevid_relreuse_v5_w4h5_vanilla5",
    }

    chain_dirs = {
        "E34-D": E34_CL / "chain/eval/D_multi_domainmean/seed_42",
        "Rel-Reuse-v2": E42_CL / "chain_rel_reuse_v2_vanilla5",
        "Rel-Reuse-v3": E42_CL / "chain_rel_reuse_v3_vanilla5",
        "WholeVid-NoReuse (W4)": E42_CL / "chain_wholevid_noreuse_vanilla5",
        "WholeVid-RelReuse v1 (W4H3)": E42_CL / "chain_wholevid_relreuse_vanilla5",
        "WholeVid-RelReuse v3 (W6H5)": E42_CL / "chain_wholevid_relreuse_v3_h5_vanilla5",
    }

    summary: Dict[str, Any] = {"combination": {}, "chain": {}, "paired_tests": {}}

    for name, d in combo_dirs.items():
        rec: Dict[str, Any] = {}
        for pr in ("default", "shifted", "counterfactual", "no_demo"):
            m = _load_combo_map(d, pr)
            if m:
                rec[pr] = round(100.0 * sum(m.values()) / len(m), 2)
                rec[f"{pr}_n"] = len(m)
        if "default" in rec and "shifted" in rec:
            rec["def_shf_mean"] = round(0.5 * (rec["default"] + rec["shifted"]), 2)
        summary["combination"][name] = rec

    for name, d in chain_dirs.items():
        rec = {}
        for pr in ("default", "shifted", "counterfactual", "no_demo"):
            m = _load_chain_map(d, pr)
            if m:
                rec[pr] = round(100.0 * sum(m.values()) / len(m), 2)
                rec[f"{pr}_n"] = len(m)
                if pr == "counterfactual":
                    om = _load_chain_orig_map(d, pr)
                    rec["cf_orig_sr"] = round(100.0 * sum(om.values()) / len(om), 2)
        if "default" in rec and "shifted" in rec:
            rec["def_shf_mean"] = round(0.5 * (rec["default"] + rec["shifted"]), 2)
        summary["chain"][name] = rec

    combo_pairs = [
        ("combo_wv_v1_vs_noreuse_w4", "WholeVid-RelReuse v1 (W4H3)", "WholeVid-NoReuse (W4)", ("default", "shifted")),
        ("combo_wv_v3_vs_noreuse_v2_w6", "WholeVid-RelReuse v3 (W6H5)", "WholeVid-NoReuse-v2 (W6)", ("default", "shifted")),
        ("combo_wv_v3_vs_noreuse_v2_def", "WholeVid-RelReuse v3 (W6H5)", "WholeVid-NoReuse-v2 (W6)", ("default",)),
        ("combo_wv_v3_vs_e34d", "WholeVid-RelReuse v3 (W6H5)", "E34-D", ("default", "shifted")),
        ("combo_wv_v3_vs_e34d16k", "WholeVid-RelReuse v3 (W6H5)", "E34-D+16K", ("default", "shifted")),
        ("combo_wv_v4_vs_noreuse_w4_def", "WholeVid-RelReuse v4 (W4H3,v2)", "WholeVid-NoReuse (W4)", ("default",)),
        ("combo_wv_v1_vs_e34d", "WholeVid-RelReuse v1 (W4H3)", "E34-D", ("default", "shifted")),
        ("combo_relv2_vs_e34d", "Rel-Reuse-v2 (s42)", "E34-D", ("default", "shifted")),
        ("combo_relv2_vs_e34d16k", "Rel-Reuse-v2 (s42)", "E34-D+16K", ("default", "shifted")),
    ]
    for key, a_name, b_name, protos in combo_pairs:
        a_m = load_pooled(_load_combo_map, combo_dirs[a_name], protos)
        b_m = load_pooled(_load_combo_map, combo_dirs[b_name], protos)
        summary["paired_tests"][key] = paired_mcnemar_and_ci(a_m, b_m)

    chain_pairs = [
        ("chain_wv_v1_vs_noreuse_w4", "WholeVid-RelReuse v1 (W4H3)", "WholeVid-NoReuse (W4)", ("default", "shifted")),
        ("chain_wv_v1_vs_noreuse_w4_cf", "WholeVid-RelReuse v1 (W4H3)", "WholeVid-NoReuse (W4)", ("counterfactual",)),
        ("chain_wv_v1_vs_e34d", "WholeVid-RelReuse v1 (W4H3)", "E34-D", ("default", "shifted")),
        ("chain_wv_v1_vs_e34d_cf", "WholeVid-RelReuse v1 (W4H3)", "E34-D", ("counterfactual",)),
        ("chain_wv_v1_vs_relv2", "WholeVid-RelReuse v1 (W4H3)", "Rel-Reuse-v2", ("default", "shifted")),
        ("chain_wv_v1_vs_relv2_cf", "WholeVid-RelReuse v1 (W4H3)", "Rel-Reuse-v2", ("counterfactual",)),
        ("chain_wv_v1_vs_v3_w6", "WholeVid-RelReuse v1 (W4H3)", "WholeVid-RelReuse v3 (W6H5)", ("default", "shifted")),
    ]
    for key, a_name, b_name, protos in chain_pairs:
        a_m = load_pooled(_load_chain_map, chain_dirs[a_name], protos)
        b_m = load_pooled(_load_chain_map, chain_dirs[b_name], protos)
        summary["paired_tests"][key] = paired_mcnemar_and_ci(a_m, b_m)

    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {OUT_JSON}")
    for k, v in summary["paired_tests"].items():
        if v.get("n", 0) > 0:
            print(
                f"  {k:<32} N={v['n']:4d} | {v['a_sr_pct']:5.2f}% vs {v['b_sr_pct']:5.2f}% | "
                f"diff={v['diff_pp']:+6.2f} pp [{v['ci95_lo']:+5.2f}, {v['ci95_hi']:+5.2f}] | "
                f"n10={v['n10_a_only']:3d} n01={v['n01_b_only']:3d} | p={v['mcnemar_p']:.4g}"
            )

    # --- Figure 1: Dual-Benchmark Main Comparison ---
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=180)

    # Panel A: Spatial Combination Unseen-10
    c_arms = [
        ("E34-D\n(Init)", "E34-D", "#8c96a0"),
        ("E34-D\n+16K Ctrl", "E34-D+16K", "#6c7a89"),
        ("WholeVid\nNoReuse (W4)", "WholeVid-NoReuse (W4)", "#d98880"),
        ("WholeVid\nNoReuse-v2 (W6)", "WholeVid-NoReuse-v2 (W6)", "#cd6155"),
        ("Rel-Reuse-v2\n(16f, s42)", "Rel-Reuse-v2 (s42)", "#5dade2"),
        ("WholeVid\nRelReuse v1", "WholeVid-RelReuse v1 (W4H3)", "#2e86c1"),
        ("WholeVid\nRelReuse v3", "WholeVid-RelReuse v3 (W6H5)", "#1b4f72"),
    ]
    x = np.arange(len(c_arms))
    w = 0.36
    defs = [summary["combination"][k].get("default", 0) for _, k, _ in c_arms]
    shfs = [summary["combination"][k].get("shifted", 0) for _, k, _ in c_arms]
    ax = axes[0]
    b1 = ax.bar(x - w / 2, defs, w, label="Default (500 eps)", color=[c for _, _, c in c_arms], alpha=0.95)
    b2 = ax.bar(x + w / 2, shfs, w, label="Shifted (500 eps)", color=[c for _, _, c in c_arms], alpha=0.55, hatch="//", edgecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _, _ in c_arms], fontsize=8)
    ax.set_ylim(0, 54)
    ax.set_ylabel("Closed-Loop Success Rate (%)")
    ax.set_title("A. LIBERO Spatial Combination Unseen-10 (5% S5 = 369 eps)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Goal Chain
    ch_arms = [
        ("E34-D\n(Init)", "E34-D", "#8c96a0"),
        ("Rel-Reuse-v2\n(16f)", "Rel-Reuse-v2", "#5dade2"),
        ("WholeVid\nNoReuse (W4)", "WholeVid-NoReuse (W4)", "#d98880"),
        ("WholeVid\nRelReuse v3 (W6)", "WholeVid-RelReuse v3 (W6H5)", "#5499c7"),
        ("WholeVid\nRelReuse v1 (W4)", "WholeVid-RelReuse v1 (W4H3)", "#1b4f72"),
    ]
    ch_arms = [a for a in ch_arms if summary["chain"].get(a[1], {}).get("default") is not None]
    x2 = np.arange(len(ch_arms))
    w2 = 0.25
    ch_def = [summary["chain"][k].get("default", 0) for _, k, _ in ch_arms]
    ch_shf = [summary["chain"][k].get("shifted", 0) for _, k, _ in ch_arms]
    ch_cf = [summary["chain"][k].get("counterfactual", 0) for _, k, _ in ch_arms]
    ax2 = axes[1]
    b1 = ax2.bar(x2 - w2, ch_def, w2, label="Default DFR (500)", color=[c for _, _, c in ch_arms], alpha=0.95)
    b2 = ax2.bar(x2, ch_shf, w2, label="Shifted DFR (500)", color=[c for _, _, c in ch_arms], alpha=0.65, hatch="//", edgecolor="white")
    b3 = ax2.bar(x2 + w2, ch_cf, w2, label="Counterfactual DFR (500)", color=[c for _, _, c in ch_arms], alpha=0.38, hatch="..", edgecolor="black")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for lbl, _, _ in ch_arms], fontsize=8.5)
    ax2.set_ylim(0, 82)
    ax2.set_ylabel("Closed-Loop Demo-Following Rate (%)")
    ax2.set_title("B. LIBERO Goal Chain Long-Horizon (5% S5 = 700 eps)")
    ax2.legend(frameon=False, loc="upper left", fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_dual_benchmark_breakthrough.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Zero-Shot Unseen-10 X-Ray Probe (WholeVid Series) ---
    xray_models = [
        ("WV-NoReuse\n(W4)", 2.8, 14.2, 78.4, 45.0, 7.8),
        ("WV-NoReuse-v2\n(W6)", 3.6, 13.0, 71.4, 46.0, 8.2),
        ("WV-RelReuse v1\n(W4, H3)", 6.6, 28.2, 69.4, 45.6, 7.0),
        ("WV-RelReuse v4\n(W4, H3, v2)", 8.0, 24.2, 66.2, 49.4, 7.0),
        ("WV-RelReuse v2\n(W6, H3)", 9.4, 27.0, 64.4, 49.8, 6.6),
        ("WV-RelReuse v5\n(W4, H5)", 8.4, 30.4, 60.8, 51.8, 6.0),
        ("WV-RelReuse v3\n(W6, H5)", 9.8, 32.6, 59.8, 48.4, 6.6),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), dpi=180)
    xm = np.arange(len(xray_models))
    ax = axes[0]
    ax.bar(xm - 0.18, [r[1] for r in xray_models], 0.34, label="Trans->B @1 (%)", color="#1b4f72")
    ax.bar(xm + 0.18, [r[2] for r in xray_models], 0.34, label="Trans->B @5 (%)", color="#5dade2")
    for i, r in enumerate(xray_models):
        ax.text(i - 0.18, r[1] + 0.6, f"{r[1]:.1f}", ha="center", fontsize=7.5, fontweight="bold")
        ax.text(i + 0.18, r[2] + 0.6, f"{r[2]:.1f}", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels([r[0] for r in xray_models], fontsize=8)
    ax.set_ylim(0, 39)
    ax.set_ylabel("Zero-Shot Cross-Task Retrieval (%)")
    ax.set_title("A. Mid-Transport Future-Goal (`B`) Emergence (Zero Labels)")
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = axes[1]
    ax2.plot(xm, [r[3] for r in xray_models], "o-", color="#c0392b", lw=2.2, label="Trans A-Leakage (%) [Lower=Better]")
    ax2.plot(xm, [r[4] for r in xray_models], "s-", color="#1e8449", lw=2.2, label="Place->B @1 (%) [Higher=Better]")
    for i, r in enumerate(xray_models):
        ax2.text(i, r[3] + 1.4, f"{r[3]:.1f}%", ha="center", fontsize=7.5, color="#c0392b", fontweight="bold")
        ax2.text(i, r[4] - 3.6, f"{r[4]:.1f}%", ha="center", fontsize=7.5, color="#1e8449", fontweight="bold")
    ax2.set_xticks(xm)
    ax2.set_xticklabels([r[0] for r in xray_models], fontsize=8)
    ax2.set_ylim(38, 86)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("B. Pick-Source (`A`) Disentanglement & Place Target (`B`) Accuracy")
    ax2.legend(frameon=False, loc="center right")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_zero_shot_xray_probe.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Per-Task Combination Default Breakdown ---
    show_models = [
        ("WV-NoReuse (37.0%)", combo_dirs["WholeVid-NoReuse (W4)"], "#d98880"),
        ("WV-RelReuse v1 (45.0%)", combo_dirs["WholeVid-RelReuse v1 (W4H3)"], "#5dade2"),
        ("WV-RelReuse v3 (45.8%)", combo_dirs["WholeVid-RelReuse v3 (W6H5)"], "#2471a3"),
        ("WV-RelReuse v4 (46.6%)", combo_dirs["WholeVid-RelReuse v4 (W4H3,v2)"], "#1b4f72"),
    ]
    jsons = [json.loads((d / "default/test_summary.json").read_text()) for _, d, _ in show_models]
    tasks = sorted(jsons[0]["per_task"].keys())
    short_tasks = [
        t.replace("pick_up_the_black_bowl_", "").replace("_and_place_it_", "\n-> ").replace("_", " ")
        for t in tasks
    ]
    fig, ax = plt.subplots(figsize=(14.5, 5.2), dpi=180)
    xt = np.arange(len(tasks))
    wt = 0.20
    for idx_m, ((lbl, _, col), jd) in enumerate(zip(show_models, jsons)):
        srs = [100.0 * jd["per_task"][t]["success_rate"] for t in tasks]
        ax.bar(xt + (idx_m - 1.5) * wt, srs, wt, label=lbl, color=col)
    ax.set_xticks(xt)
    ax.set_xticklabels(short_tasks, fontsize=7.5, rotation=15, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Default Success Rate (%)")
    ax.set_title("Per-Task Unseen-10 Combination Closed-Loop Breakdown (50 trials / task)")
    ax.legend(frameon=False, ncol=4, loc="upper center")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_combo_per_task_breakdown.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: Complete E42 Ablation & Failure-Mode Map ---
    abl_rows = [
        ("S5 Splice 0.35 (Def only)", 19.0, "#b03a2e"),
        ("Stage1 LatICL (E34-D)", 26.5, "#cb4335"),
        ("Stage1 LatICL (Rel-v2)", 31.5, "#dc7633"),
        ("Rel-v4b (L_out, no v0)", 34.0, "#e59866"),
        ("WV-NoReuse (W4)", 36.5, "#d98880"),
        ("WV-RelReuse v5 (W4H5)", 38.2, "#eb984e"),
        ("Rel-v3 (L_icl v0)", 38.8, "#f0b27a"),
        ("WV-NoReuse-v2 (W6)", 39.8, "#cd6155"),
        ("E34-D (Init)", 40.5, "#99a3a4"),
        ("E34-D +16K Ctrl", 41.9, "#7f8c8d"),
        ("WV-RelReuse v2 (W6H3)", 42.2, "#85c1e9"),
        ("Rel-v2 + vis_drop 0.2", 42.3, "#7fb3d5"),
        ("Rel-v2 + vis_drop 0.1", 43.0, "#5dade2"),
        ("WV-RelReuse v4 (W4H3,v2)", 43.6, "#3498db"),
        ("Rel-Reuse-v2 (2-seed)", 43.7, "#2e86c1"),
        ("WV-RelReuse v1 (W4H3)", 44.0, "#21618c"),
        ("WV-RelReuse v3 (W6H5)", 44.6, "#1b4f72"),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=180)
    y = np.arange(len(abl_rows))
    ax.barh(y, [r[1] for r in abl_rows], color=[r[2] for r in abl_rows], height=0.68)
    for i, (_, val, _) in enumerate(abl_rows):
        ax.text(val + 0.4, i, f"{val:.1f}%", va="center", fontsize=8.5, fontweight="bold")
    ax.axvline(40.5, color="#566573", linestyle="--", lw=1.2, label="E34-D Init (40.5%)")
    ax.axvline(41.9, color="#2c3e50", linestyle=":", lw=1.2, label="E34-D +16K Ctrl (41.9%)")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in abl_rows], fontsize=8.5)
    ax.set_xlim(0, 50)
    ax.set_xlabel("LIBERO Spatial Combination Unseen-10 Def+Shf Mean SR (%)")
    ax.set_title("Complete E42 Pure-5% Exploration & Ablation Landscape (17 Closed-Loop Arms)")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_ablation_landscape.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Generated 4 figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
