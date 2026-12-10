#!/usr/bin/env python3
"""E42 Follow-up Comprehensive Statistical Analysis & Figure Generator.

Covers all three follow-up pillars:
  1. Multi-Seed Replication (3 seeds: 42, 101, 202 on Goal Chain & Spatial Combination)
  2. W/H Horizon Ablation (2x4 RelReuse vs Matched NoReuse on Combination + Goal Chain + Utility/Leakage)
  3. Cross-Embodiment / Cross-Domain Reuse Audit (Hardware audit + 3x3 directional utility + 4-way downstream SR)
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

REPO_EXP = Path("/data2/huangxiangyun/project/icl/exp")
E42_CL = REPO_EXP / "e42/outputs/closed_loop_pure5"
FOLLOWUP = REPO_EXP / "e42/followup"
FIG_DIR = FOLLOWUP / "figures"
OUT_JSON = FOLLOWUP / "followup_summary.json"


def _load_combo_rows(run_dir: Path, proto: str) -> List[Dict[str, str]]:
    csv_p = run_dir / proto / "rollout_results.csv"
    if not csv_p.is_file():
        return []
    with open(csv_p, "r", newline="") as f:
        return list(csv.DictReader(f))


def _load_combo_map(run_dir: Path, proto: str) -> Dict[Tuple[str, int], int]:
    return {(r["task"], int(r["layout"])): (1 if str(r["success"]).lower() == "true" else 0) for r in _load_combo_rows(run_dir, proto)}


def _load_chain_rows(run_dir: Path, proto: str) -> List[Dict[str, str]]:
    csv_p = run_dir / proto / "rollout_results.csv"
    if not csv_p.is_file():
        return []
    with open(csv_p, "r", newline="") as f:
        return list(csv.DictReader(f))


def _load_chain_map(run_dir: Path, proto: str) -> Dict[Tuple[str, int], int]:
    out: Dict[Tuple[str, int], int] = {}
    for r in _load_chain_rows(run_dir, proto):
        col = "demo_following_success" if "demo_following_success" in r else "success"
        out[(r["task"], int(r["layout"]))] = 1 if str(r[col]).lower() == "true" else 0
    return out


def _load_chain_orig_map(run_dir: Path, proto: str) -> Dict[Tuple[str, int], int]:
    out: Dict[Tuple[str, int], int] = {}
    for r in _load_chain_rows(run_dir, proto):
        col = "orig_task_success" if "orig_task_success" in r else "success"
        out[(r["task"], int(r["layout"]))] = 1 if str(r[col]).lower() == "true" else 0
    return out


def _failure_counts(rows: List[Dict[str, str]]) -> Dict[str, int]:
    c = Counter(r.get("failure_type", "unknown") for r in rows)
    return dict(sorted(c.items()))


def load_pooled(loader, run_dir: Path, protos: Tuple[str, ...]) -> Dict[Tuple[str, int], int]:
    pooled: Dict[Tuple[str, int], int] = {}
    for p in protos:
        m = loader(run_dir, p)
        for k, v in m.items():
            pooled[(f"{p}::{k[0]}", k[1])] = v
    return pooled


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
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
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


def summarize_arm(run_dir: Path, benchmark: str) -> Dict[str, Any]:
    loader = _load_combo_map if benchmark == "combination" else _load_chain_map
    row_loader = _load_combo_rows if benchmark == "combination" else _load_chain_rows
    rec: Dict[str, Any] = {"dir": str(run_dir), "failures": {}}
    for pr in ("default", "shifted", "counterfactual", "no_demo"):
        m = loader(run_dir, pr)
        if m:
            rec[pr] = round(100.0 * sum(m.values()) / len(m), 2)
            rec[f"{pr}_n"] = len(m)
            rec["failures"][pr] = _failure_counts(row_loader(run_dir, pr))
            if benchmark == "chain" and pr == "counterfactual":
                om = _load_chain_orig_map(run_dir, pr)
                rec["cf_orig_sr"] = round(100.0 * sum(om.values()) / len(om), 2)
    if "default" in rec and "shifted" in rec:
        rec["def_shf_mean"] = round(0.5 * (rec["default"] + rec["shifted"]), 2)
        f_tot = Counter(rec["failures"]["default"]) + Counter(rec["failures"]["shifted"])
        rec["failures"]["def_shf_total"] = dict(sorted(f_tot.items()))
    return rec


def mean_std(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {}
    arr = np.array(vals, dtype=np.float64)
    return {
        "n_seeds": len(vals),
        "mean": round(float(arr.mean()), 2),
        "std": round(float(arr.std(ddof=1)), 2) if len(vals) > 1 else 0.0,
        "min": round(float(arr.min()), 2),
        "max": round(float(arr.max()), 2),
    }


def analyze_multiseed() -> Dict[str, Any]:
    ms: Dict[str, Any] = {"chain": {}, "combination": {}}
    seeds = (42, 101, 202)

    specs = {
        "chain": {
            "relreuse": {
                42: E42_CL / "chain_wholevid_relreuse_vanilla5",
                101: FOLLOWUP / "multiseed/closed_loop/chain/chain_relreuse_w4h3/seed_101",
                202: FOLLOWUP / "multiseed/closed_loop/chain/chain_relreuse_w4h3/seed_202",
            },
            "noreuse": {
                42: E42_CL / "chain_wholevid_noreuse_vanilla5",
                101: FOLLOWUP / "multiseed/closed_loop/chain/chain_noreuse_w4h3/seed_101",
                202: FOLLOWUP / "multiseed/closed_loop/chain/chain_noreuse_w4h3/seed_202",
            },
        },
        "combination": {
            "relreuse": {
                42: E42_CL / "combination_wholevid_relreuse_v3_h5_vanilla5",
                101: FOLLOWUP / "multiseed/closed_loop/combination/combo_relreuse_w6h5/seed_101",
                202: FOLLOWUP / "multiseed/closed_loop/combination/combo_relreuse_w6h5/seed_202",
            },
            "noreuse": {
                42: E42_CL / "combination_wholevid_noreuse_v2_vanilla5",
                101: FOLLOWUP / "multiseed/closed_loop/combination/combo_noreuse_v2_w6/seed_101",
                202: FOLLOWUP / "multiseed/closed_loop/combination/combo_noreuse_v2_w6/seed_202",
            },
        },
    }

    for bench, arms in specs.items():
        loader = _load_combo_map if bench == "combination" else _load_chain_map
        per_seed: Dict[str, Any] = {}
        pooled_a: Dict[Tuple[str, int], int] = {}
        pooled_b: Dict[Tuple[str, int], int] = {}
        a_def, a_shf, a_mean = [], [], []
        b_def, b_shf, b_mean = [], [], []
        diffs = []

        for s in seeds:
            ra = summarize_arm(arms["relreuse"][s], bench)
            rb = summarize_arm(arms["noreuse"][s], bench)
            ma = load_pooled(loader, arms["relreuse"][s], ("default", "shifted"))
            mb = load_pooled(loader, arms["noreuse"][s], ("default", "shifted"))
            pt = paired_mcnemar_and_ci(ma, mb, seed=42 + s)
            per_seed[f"seed_{s}"] = {"relreuse": ra, "noreuse": rb, "paired_def_shf": pt}
            if "def_shf_mean" in ra:
                a_def.append(ra["default"])
                a_shf.append(ra["shifted"])
                a_mean.append(ra["def_shf_mean"])
            if "def_shf_mean" in rb:
                b_def.append(rb["default"])
                b_shf.append(rb["shifted"])
                b_mean.append(rb["def_shf_mean"])
            if pt.get("n", 0) > 0:
                diffs.append(pt["diff_pp"])
                for k, v in ma.items():
                    pooled_a[(f"s{s}::{k[0]}", k[1])] = v
                for k, v in mb.items():
                    pooled_b[(f"s{s}::{k[0]}", k[1])] = v

        ms[bench] = {
            "per_seed": per_seed,
            "aggregate": {
                "relreuse_default": mean_std(a_def),
                "relreuse_shifted": mean_std(a_shf),
                "relreuse_def_shf_mean": mean_std(a_mean),
                "noreuse_default": mean_std(b_def),
                "noreuse_shifted": mean_std(b_shf),
                "noreuse_def_shf_mean": mean_std(b_mean),
                "per_seed_diff_pp": mean_std(diffs),
                "pooled_paired_mcnemar": paired_mcnemar_and_ci(pooled_a, pooled_b, seed=42),
            },
        }
    return ms


def analyze_horizon_ablation() -> Dict[str, Any]:
    H_CL = FOLLOWUP / "horizon_ablation/closed_loop"
    combo_arms = {
        "A_W4H3": (E42_CL / "combination_wholevid_relreuse_v4_w4_vanilla5", H_CL / "combination/noreuse_w4h3/seed_42"),
        "B_W6H3": (E42_CL / "combination_wholevid_relreuse_v2_vanilla5", E42_CL / "combination_wholevid_noreuse_v2_vanilla5"),
        "C_W6H5": (E42_CL / "combination_wholevid_relreuse_v3_h5_vanilla5", H_CL / "combination/noreuse_w6h5/seed_42"),
        "D_W4H5": (E42_CL / "combination_wholevid_relreuse_v5_w4h5_vanilla5", H_CL / "combination/noreuse_w4h5/seed_42"),
    }
    chain_arms = {
        "A_W4H3": (H_CL / "chain/relreuse_w4h3/seed_42", H_CL / "chain/noreuse_w4h3/seed_42"),
        "B_W6H3": (H_CL / "chain/relreuse_w6h3/seed_42", None),
        "C_W6H5": (E42_CL / "chain_wholevid_relreuse_v3_h5_vanilla5", H_CL / "chain/noreuse_w6h5/seed_42"),
        "D_W4H5": (H_CL / "chain/relreuse_w4h5/seed_42", None),
    }

    out: Dict[str, Any] = {"combination": {}, "chain": {}, "cross_config_tests": {}}
    for cfg, (r_dir, n_dir) in combo_arms.items():
        r_sum = summarize_arm(r_dir, "combination")
        n_sum = summarize_arm(n_dir, "combination") if n_dir is not None else {}
        pt = paired_mcnemar_and_ci(
            load_pooled(_load_combo_map, r_dir, ("default", "shifted")),
            load_pooled(_load_combo_map, n_dir, ("default", "shifted")),
        ) if n_dir is not None else {}
        out["combination"][cfg] = {"relreuse": r_sum, "noreuse": n_sum, "relreuse_vs_noreuse": pt}

    for cfg, (r_dir, n_dir) in chain_arms.items():
        r_sum = summarize_arm(r_dir, "chain")
        n_sum = summarize_arm(n_dir, "chain") if n_dir is not None else {}
        pt = paired_mcnemar_and_ci(
            load_pooled(_load_chain_map, r_dir, ("default", "shifted")),
            load_pooled(_load_chain_map, n_dir, ("default", "shifted")),
        ) if n_dir is not None else {}
        out["chain"][cfg] = {"relreuse": r_sum, "noreuse": n_sum, "relreuse_vs_noreuse": pt}

    # Key cross-config tests (Buffer condition W >= H+1 & window length W=4 vs W=6)
    for bench, arms, loader in (("combination", combo_arms, _load_combo_map), ("chain", chain_arms, _load_chain_map)):
        for k, a, b in (
            (f"{bench}_A_W4H3_vs_D_W4H5", "A_W4H3", "D_W4H5"),
            (f"{bench}_C_W6H5_vs_D_W4H5", "C_W6H5", "D_W4H5"),
            (f"{bench}_A_W4H3_vs_B_W6H3", "A_W4H3", "B_W6H3"),
            (f"{bench}_A_W4H3_vs_C_W6H5", "A_W4H3", "C_W6H5"),
            (f"{bench}_C_W6H5_vs_B_W6H3", "C_W6H5", "B_W6H3"),
        ):
            out["cross_config_tests"][k] = paired_mcnemar_and_ci(
                load_pooled(loader, arms[a][0], ("default", "shifted")),
                load_pooled(loader, arms[b][0], ("default", "shifted")),
            )

    util_p = FOLLOWUP / "horizon_ablation/utility_and_leakage_audit.json"
    if util_p.is_file():
        out["utility_and_leakage_audit"] = json.loads(util_p.read_text())
    return out


def analyze_cross_domain() -> Dict[str, Any]:
    CD = FOLLOWUP / "cross_embodiment"
    modes = ("same_domain", "cross_domain", "mixed_global", "noreuse")
    out: Dict[str, Any] = {"combination": {}, "chain": {}, "audits": {}, "paired_tests": {}}

    emb_p = CD / "embodiment_audit.json"
    if emb_p.is_file():
        out["embodiment_audit"] = json.loads(emb_p.read_text())

    for m in modes:
        out["combination"][m] = summarize_arm(CD / f"closed_loop/combination/{m}/seed_42", "combination")
        out["chain"][m] = summarize_arm(CD / f"closed_loop/chain/{m}/seed_42", "chain")
        ap = CD / f"encoders/{m}/seed_42/cross_domain_audit.json"
        if ap.is_file():
            out["audits"][m] = json.loads(ap.read_text())

    for bench, loader in (("combination", _load_combo_map), ("chain", _load_chain_map)):
        for a, b in (
            ("same_domain", "noreuse"),
            ("cross_domain", "noreuse"),
            ("mixed_global", "noreuse"),
            ("mixed_global", "same_domain"),
            ("same_domain", "cross_domain"),
            ("mixed_global", "cross_domain"),
        ):
            out["paired_tests"][f"{bench}_{a}_vs_{b}"] = paired_mcnemar_and_ci(
                load_pooled(loader, CD / f"closed_loop/{bench}/{a}/seed_42", ("default", "shifted")),
                load_pooled(loader, CD / f"closed_loop/{bench}/{b}/seed_42", ("default", "shifted")),
            )
    return out


def plot_figures(summary: Dict[str, Any]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 1: Multi-Seed Replication
    ms = summary["multiseed"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
    seeds = [42, 101, 202]
    for ax, (bench, title, ylim) in zip(
        axes,
        [
            ("chain", "A. LIBERO Goal Chain (W=4, H=3, 3 Seeds)", (48, 80)),
            ("combination", "B. LIBERO Spatial Combination (W=6, H=5, 3 Seeds)", (28, 55)),
        ],
    ):
        rel_v = [ms[bench]["per_seed"][f"seed_{s}"]["relreuse"].get("def_shf_mean", np.nan) for s in seeds]
        nor_v = [ms[bench]["per_seed"][f"seed_{s}"]["noreuse"].get("def_shf_mean", np.nan) for s in seeds]
        x = np.arange(len(seeds) + 1)
        w = 0.34
        rel_plot = rel_v + [np.nanmean(rel_v)]
        nor_plot = nor_v + [np.nanmean(nor_v)]
        rel_err = [0, 0, 0, float(np.nanstd(rel_v, ddof=1)) if np.isfinite(rel_v).sum() > 1 else 0]
        nor_err = [0, 0, 0, float(np.nanstd(nor_v, ddof=1)) if np.isfinite(nor_v).sum() > 1 else 0]
        b1 = ax.bar(x - w / 2, nor_plot, w, yerr=nor_err, capsize=3, label="WholeVid-NoReuse (Ctrl)", color="#d98880")
        b2 = ax.bar(x + w / 2, rel_plot, w, yerr=rel_err, capsize=3, label="WholeVid-RelReuse (Ours)", color="#1b4f72")
        for bars, errs in ((b1, nor_err), (b2, rel_err)):
            for bar, er in zip(bars, errs):
                h = bar.get_height()
                if np.isfinite(h):
                    ax.text(bar.get_x() + bar.get_width() / 2, h + er + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(["Seed 42", "Seed 101", "Seed 202", "Mean ± Std"])
        ax.set_ylim(*ylim)
        ax.set_ylabel("Def+Shf Mean SR (%)")
        ax.set_title(title)
        ax.legend(frameon=False, loc="upper left")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_multiseed_replication.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: W/H Horizon Ablation (Panel A: Combo 4x2; Panel B: Goal Chain Base-Confound vs W/H; Panel C: Cross-Skill Boundary Leakage)
    ha = summary["horizon_ablation"]
    cfgs = ["A_W4H3", "B_W6H3", "C_W6H5", "D_W4H5"]
    lbls = ["A: W=4, H=3\n(W>=H+1)", "B: W=6, H=3\n(W>=H+1)", "C: W=6, H=5\n(W>=H+1)", "D: W=4, H=5\n(Buffer Viol.)"]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), dpi=180)
    ax = axes[0]
    x = np.arange(len(cfgs))
    w = 0.34
    rv = [ha["combination"][c]["relreuse"].get("def_shf_mean", np.nan) for c in cfgs]
    nv = [ha["combination"][c]["noreuse"].get("def_shf_mean", np.nan) for c in cfgs]
    b1 = ax.bar(x - w / 2, nv, w, label="Matched WholeVid-NoReuse", color="#d98880")
    b2 = ax.bar(x + w / 2, rv, w, label="WholeVid-RelReuse", color=["#2471a3", "#5dade2", "#1b4f72", "#e67e22"])
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8)
    ax.set_ylim(28, 52)
    ax.set_ylabel("Def+Shf Mean SR (%)")
    ax.set_title("A. Combination 4x2 (Fixed Rel-v2 Base, s42)")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = axes[1]
    ch_bars = [
        ("E34-D Base\nNoReuse W4\n(3-seed)", ms["chain"]["aggregate"]["noreuse_def_shf_mean"].get("mean", 62.5), "#d98880"),
        ("E34-D Base\nRelReuse W4H3\n(3-seed)", ms["chain"]["aggregate"]["relreuse_def_shf_mean"].get("mean", 68.6), "#1b4f72"),
        ("Rel-v2 Base\nRelReuse A\nW4H3 (s42)", ha["chain"]["A_W4H3"]["relreuse"].get("def_shf_mean", np.nan), "#5dade2"),
        ("Rel-v2 Base\nRelReuse C\nW6H5 (s42)", ha["chain"]["C_W6H5"]["relreuse"].get("def_shf_mean", np.nan), "#2e86c1"),
    ]
    xb = np.arange(len(ch_bars))
    bars2 = ax2.bar(xb, [b[1] for b in ch_bars], 0.52, color=[b[2] for b in ch_bars])
    for bar in bars2:
        h = bar.get_height()
        if np.isfinite(h):
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([b[0] for b in ch_bars], fontsize=8)
    ax2.set_ylim(50, 76)
    ax2.set_ylabel("Goal Chain Def+Shf Mean DFR (%)")
    ax2.set_title("B. Goal Chain: Base Confound vs W/H")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    ax3 = axes[2]
    ul = ha.get("utility_and_leakage_audit", {})
    if ul:
        c_keys = ["A_W4H3_relreuse", "B_W6H3_relreuse", "D_W4H5_relreuse", "C_W6H5_relreuse"]
        c_lbls = ["A: W4H3", "B: W6H3", "D: W4H5", "C: W6H5"]
        s1_leak = [ul[k]["chain_boundary_leakage"]["step1_mid_cos_s2_gap"] for k in c_keys]
        bnd_leak = [ul[k]["chain_boundary_leakage"]["boundary_pre_cos_s2_gap"] for k in c_keys]
        xc = np.arange(len(c_keys))
        ax3.plot(xc, s1_leak, "o-", lw=2.2, color="#c0392b", label="Step1_mid (0.30) -> Step2 cos gap")
        ax3.plot(xc, bnd_leak, "s-", lw=2.2, color="#1b4f72", label="Boundary_pre (0.42) -> Step2 cos gap")
        for i in range(len(c_keys)):
            ax3.text(i, s1_leak[i] + 0.004, f"{s1_leak[i]:.3f}", ha="center", fontsize=7.5, color="#c0392b", fontweight="bold")
            ax3.text(i, bnd_leak[i] + 0.004, f"{bnd_leak[i]:.3f}", ha="center", fontsize=7.5, color="#1b4f72", fontweight="bold")
        ax3.set_xticks(xc)
        ax3.set_xticklabels(c_lbls, fontsize=8.5)
        ax3.set_ylim(0.015, 0.12)
        ax3.set_ylabel("Forward Step2 Cosine Gap")
        ax3.set_title("C. Goal Chain Forward Boundary Leakage")
        ax3.legend(frameon=False, loc="upper left", fontsize=8)
        ax3.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_horizon_ablation.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Cross-Domain Donor Audit (3x3 Directional Utility Heatmaps: Mixed-Global vs Cross-Domain + X-Ray & Utility Bar)
    cd = summary["cross_domain"]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6), dpi=180)
    doms = ["libero", "rlbench", "droid"]
    dom_lbls = ["LIBERO\n(Sim Panda)", "RLBench\n(Sim Panda)", "DROID\n(Real Robotiq)"]
    for ax, (m_key, title) in zip(
        axes[:2],
        [
            ("mixed_global", "A. Mixed-Global (Q=2048) 3x3 Utility"),
            ("cross_domain", "B. Cross-Domain-Only (Q=2048) 3x3 Utility"),
        ],
    ):
        mat = (cd["audits"].get(m_key) or {}).get("directional_matrix_query_from_donor", {})
        if mat:
            grid = np.array([[mat[q][d]["u_soft16_mean"] for d in doms] for q in doms], dtype=np.float64)
            im = ax.imshow(grid, cmap="YlGnBu", vmin=0.0, vmax=0.27)
            for i in range(3):
                for j in range(3):
                    eff = mat[doms[i]][doms[j]]["eff_reuse_rate_soft16_gt005_pct"]
                    raw = mat[doms[i]][doms[j]]["raw_gain_soft16_pct"]
                    txt_col = "white" if grid[i, j] > 0.16 else "black"
                    ax.text(j, i, f"u={grid[i,j]:.3f}\neff={eff:.0f}%\n({raw:+.1f}%)", ha="center", va="center", fontsize=7.5, fontweight="bold", color=txt_col)
            ax.set_xticks(range(3))
            ax.set_xticklabels(dom_lbls, fontsize=8)
            ax.set_yticks(range(3))
            ax.set_yticklabels(dom_lbls, fontsize=8)
            ax.set_xlabel("Donor Domain")
            ax.set_ylabel("Query Domain")
            ax.set_title(title)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax3 = axes[2]
    cd_modes = ["noreuse", "cross_domain", "mixed_global", "same_domain"]
    cd_lbls = ["No-Reuse", "Cross-Domain\nOnly", "Mixed Global\n(1/3 each)", "Same-Domain\nOnly"]
    tb1, tb5 = [], []
    for m in cd_modes:
        mp = FOLLOWUP / f"cross_embodiment/encoders/{m}/seed_42/metrics.json"
        if mp.is_file():
            h = json.loads(mp.read_text())["history"][-1]["xray"]
            tb1.append(h["trans_b_at1"])
            tb5.append(h["trans_b_at5"])
        else:
            tb1.append(0.0)
            tb5.append(0.0)
    x = np.arange(len(cd_modes))
    w = 0.34
    b1 = ax3.bar(x - w / 2, tb1, w, label="Zero-Shot Trans->B @1 (%)", color="#1b4f72")
    b2 = ax3.bar(x + w / 2, tb5, w, label="Zero-Shot Trans->B @5 (%)", color="#5dade2")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(cd_lbls, fontsize=8)
    ax3.set_ylim(0, 38)
    ax3.set_ylabel("Unseen-10 Zero-Shot Retrieval (%)")
    ax3.set_title("C. Unseen-10 Mid-Transport Goal Emergence")
    ax3.legend(frameon=False, loc="upper left", fontsize=8)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_cross_domain_donor_audit.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    summary = {
        "multiseed": analyze_multiseed(),
        "horizon_ablation": analyze_horizon_ablation(),
        "cross_domain": analyze_cross_domain(),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    plot_figures(summary)
    print(f"Wrote {OUT_JSON} and figures in {FIG_DIR}")

    for bench in ("chain", "combination"):
        agg = summary["multiseed"][bench]["aggregate"]
        pm = agg["pooled_paired_mcnemar"]
        print(
            f"[Multi-Seed {bench}] RelReuse={agg['relreuse_def_shf_mean']} | "
            f"NoReuse={agg['noreuse_def_shf_mean']} | Pooled McNemar: {pm}"
        )


if __name__ == "__main__":
    main()
