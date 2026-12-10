#!/usr/bin/env python3
"""E44 Statistical Analysis, Offline Boundary Audit Merger & Summary Generator.

Computes exact paired two-sided McNemar tests + 10,000-resample 95% bootstrap CIs
(N=1,000 aligned default+shifted) for E44 Arm A (`e44_bgate_frozen`) and Arm B
(`e44_bgate_ordered`) against E42 `Rel-Reuse-v2 (16f)`, E42 `WholeVid-RelReuse v3 (W=6)`,
E42 `WholeVid-RelReuse v1 (W=4)`, and E42 `WholeVid-NoReuse`, extracts downstream `mean_max_w`,
Combination `wp / ng`, Goal Chain `Step1 Ever / s1_timeout`, merges offline `audit_e44.py`
results, writes `outputs/e44_summary.json`, and saves comparison figures in `outputs/figures/`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

REPO_EXP = Path("/data2/huangxiangyun/project/icl/exp")
E42_CL = REPO_EXP / "e42/outputs/closed_loop_pure5"
E43_CL = REPO_EXP / "e43/outputs/closed_loop_pure5"
E44_ROOT = REPO_EXP / "e44"
E44_CL = E44_ROOT / "outputs/closed_loop_pure5"
AUDIT_DIR = E44_ROOT / "outputs/audit"
FIG_DIR = E44_ROOT / "outputs/figures"
OUT_JSON = E44_ROOT / "outputs/e44_summary.json"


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


def _load_summary_json(run_dir: Path, proto: str) -> Optional[Dict[str, Any]]:
    p = run_dir / proto / "test_summary.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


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


def load_pooled(loader, run_dir: Path, protos: Tuple[str, ...]) -> Dict[Tuple[str, int], int]:
    pooled: Dict[Tuple[str, int], int] = {}
    for p in protos:
        m = loader(run_dir, p)
        for k, v in m.items():
            pooled[(f"{p}::{k[0]}", k[1])] = v
    return pooled


def _summarize_combo(d: Path) -> Dict[str, Any]:
    rec: Dict[str, Any] = {}
    ft_ds: Dict[str, int] = {}
    mws: List[float] = []
    for pr in ("default", "shifted", "counterfactual", "no_demo"):
        m = _load_combo_map(d, pr)
        sj = _load_summary_json(d, pr)
        if m:
            rec[pr] = round(100.0 * sum(m.values()) / len(m), 2)
            rec[f"{pr}_n"] = len(m)
        if sj:
            if sj.get("mean_max_w") is not None:
                rec[f"{pr}_mean_max_w"] = round(float(sj["mean_max_w"]), 4)
                if pr in ("default", "shifted"):
                    mws.append(float(sj["mean_max_w"]))
            if "failure_types" in sj:
                rec[f"{pr}_failure_types"] = sj["failure_types"]
                if pr in ("default", "shifted"):
                    for fk, fv in sj["failure_types"].items():
                        ft_ds[fk] = ft_ds.get(fk, 0) + int(fv)
            if pr in ("default", "shifted") and "per_task" in sj:
                rec[f"{pr}_per_task"] = {t: round(100.0 * v["success_rate"], 1) for t, v in sj["per_task"].items()}
    if "default" in rec and "shifted" in rec:
        rec["def_shf_mean"] = round(0.5 * (rec["default"] + rec["shifted"]), 2)
    if ft_ds:
        rec["def_shf_failure_types"] = ft_ds
    if mws:
        rec["def_shf_mean_max_w"] = round(float(np.mean(mws)), 4)
    return rec


def _summarize_chain(d: Path) -> Dict[str, Any]:
    rec: Dict[str, Any] = {}
    ft_ds: Dict[str, int] = {}
    s1_e, s1_f, mws = [], [], []
    for pr in ("default", "shifted", "counterfactual", "no_demo"):
        m = _load_chain_map(d, pr)
        sj = _load_summary_json(d, pr)
        if m:
            rec[pr] = round(100.0 * sum(m.values()) / len(m), 2)
            rec[f"{pr}_n"] = len(m)
            if pr == "counterfactual":
                om = _load_chain_orig_map(d, pr)
                if om:
                    rec["cf_orig_sr"] = round(100.0 * sum(om.values()) / len(om), 2)
        if sj:
            if sj.get("mean_max_w") is not None:
                rec[f"{pr}_mean_max_w"] = round(float(sj["mean_max_w"]), 4)
                if pr in ("default", "shifted"):
                    mws.append(float(sj["mean_max_w"]))
            if sj.get("step1_ever_rate") is not None:
                rec[f"{pr}_step1_ever"] = round(100.0 * float(sj["step1_ever_rate"]), 2)
                if pr in ("default", "shifted"):
                    s1_e.append(100.0 * float(sj["step1_ever_rate"]))
            if sj.get("step1_final_rate") is not None:
                rec[f"{pr}_step1_final"] = round(100.0 * float(sj["step1_final_rate"]), 2)
                if pr in ("default", "shifted"):
                    s1_f.append(100.0 * float(sj["step1_final_rate"]))
            if "failure_types" in sj:
                rec[f"{pr}_failure_types"] = sj["failure_types"]
                if pr in ("default", "shifted"):
                    for fk, fv in sj["failure_types"].items():
                        ft_ds[fk] = ft_ds.get(fk, 0) + int(fv)
    if "default" in rec and "shifted" in rec:
        rec["def_shf_mean"] = round(0.5 * (rec["default"] + rec["shifted"]), 2)
    if ft_ds:
        rec["def_shf_failure_types"] = ft_ds
    if s1_e:
        rec["def_shf_step1_ever"] = round(float(np.mean(s1_e)), 2)
    if s1_f:
        rec["def_shf_step1_final"] = round(float(np.mean(s1_f)), 2)
    if mws:
        rec["def_shf_mean_max_w"] = round(float(np.mean(mws)), 4)
    return rec


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    audits: Dict[str, Any] = {}
    if AUDIT_DIR.is_dir():
        for p in sorted(AUDIT_DIR.glob("*.json")):
            audits.update(json.loads(p.read_text()))

    combo_dirs: Dict[str, Path] = {
        "E42 Rel-Reuse-v2 (16f)": E42_CL / "combination_rel_reuse_v2_vanilla5",
        "E42 WholeVid-NoReuse-v2 (W6)": E42_CL / "combination_wholevid_noreuse_v2_vanilla5",
        "E42 WholeVid-RelReuse v1 (W4H3)": E42_CL / "combination_wholevid_relreuse_vanilla5",
        "E42 WholeVid-RelReuse v3 (W6H5)": E42_CL / "combination_wholevid_relreuse_v3_h5_vanilla5",
        "E43 RelReuse-v3 + LEACE": E43_CL / "combination_leace_relreuse_v3",
        "E43-Ctrl-SingleVidCI": E43_CL / "combination_ctrl_singlevid_ci",
        "E44 Arm A (bgate_frozen)": E44_CL / "combination_e44_bgate_frozen",
        "E44 Arm B (bgate_ordered)": E44_CL / "combination_e44_bgate_ordered",
    }
    chain_dirs: Dict[str, Path] = {
        "E42 Rel-Reuse-v2 (16f)": E42_CL / "chain_rel_reuse_v2_vanilla5",
        "E42 WholeVid-NoReuse (W4)": E42_CL / "chain_wholevid_noreuse_vanilla5",
        "E42 WholeVid-RelReuse v1 (W4H3)": E42_CL / "chain_wholevid_relreuse_vanilla5",
        "E42 WholeVid-RelReuse v3 (W6H5)": E42_CL / "chain_wholevid_relreuse_v3_h5_vanilla5",
        "E43 RelReuse-v3 + LEACE": E43_CL / "chain_leace_relreuse_v3",
        "E44 Arm A (bgate_frozen)": E44_CL / "chain_e44_bgate_frozen",
        "E44 Arm B (bgate_ordered)": E44_CL / "chain_e44_bgate_ordered",
    }

    summary: Dict[str, Any] = {
        "offline_audit": audits,
        "combination": {},
        "chain": {},
        "paired_tests": {"combination": {}, "chain": {}},
    }

    active_combo: Dict[str, Path] = {}
    for k, d in combo_dirs.items():
        rec = _summarize_combo(d)
        if rec:
            summary["combination"][k] = rec
            active_combo[k] = d

    active_chain: Dict[str, Path] = {}
    for k, d in chain_dirs.items():
        rec = _summarize_chain(d)
        if rec:
            summary["chain"][k] = rec
            active_chain[k] = d

    refs_combo = [
        "E42 Rel-Reuse-v2 (16f)",
        "E42 WholeVid-RelReuse v3 (W6H5)",
        "E42 WholeVid-RelReuse v1 (W4H3)",
        "E42 WholeVid-NoReuse-v2 (W6)",
        "E44 Arm A (bgate_frozen)",
    ]
    for arm in ("E44 Arm A (bgate_frozen)", "E44 Arm B (bgate_ordered)"):
        if arm not in active_combo:
            continue
        am = load_pooled(_load_combo_map, active_combo[arm], ("default", "shifted"))
        if len(am) < 1000:
            continue
        for ref in refs_combo:
            if ref == arm or ref not in active_combo:
                continue
            bm = load_pooled(_load_combo_map, active_combo[ref], ("default", "shifted"))
            if len(bm) < 1000:
                continue
            summary["paired_tests"]["combination"][f"{arm}  vs  {ref}"] = paired_mcnemar_and_ci(am, bm)

    refs_chain = [
        "E42 Rel-Reuse-v2 (16f)",
        "E42 WholeVid-RelReuse v3 (W6H5)",
        "E42 WholeVid-RelReuse v1 (W4H3)",
        "E42 WholeVid-NoReuse (W4)",
        "E44 Arm A (bgate_frozen)",
    ]
    for arm in ("E44 Arm A (bgate_frozen)", "E44 Arm B (bgate_ordered)"):
        if arm not in active_chain:
            continue
        am = load_pooled(_load_chain_map, active_chain[arm], ("default", "shifted"))
        if len(am) < 1000:
            continue
        for ref in refs_chain:
            if ref == arm or ref not in active_chain:
                continue
            bm = load_pooled(_load_chain_map, active_chain[ref], ("default", "shifted"))
            if len(bm) < 1000:
                continue
            summary["paired_tests"]["chain"][f"{arm}  vs  {ref}"] = paired_mcnemar_and_ci(am, bm)

    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {OUT_JSON}")

    print("\n=== COMBINATION (Unseen-10, 5% S5) ===")
    for k, v in summary["combination"].items():
        ft = v.get("def_shf_failure_types", {})
        print(
            f"  {k:<34} | Def={str(v.get('default','-')):>6}% Shf={str(v.get('shifted','-')):>6}% "
            f"Mean={str(v.get('def_shf_mean','-')):>6}% | CF={str(v.get('counterfactual','-')):>4}% "
            f"ND={str(v.get('no_demo','-')):>4}% | wp={str(ft.get('grasped_wrong_place_or_drop','-')):>3} "
            f"ng={str(ft.get('never_grasped_approach_fail','-')):>3} mw={v.get('def_shf_mean_max_w','-')}"
        )

    print("\n=== GOAL CHAIN (Long-Horizon, 5% S5) ===")
    for k, v in summary["chain"].items():
        ft = v.get("def_shf_failure_types", {})
        print(
            f"  {k:<34} | Def={str(v.get('default','-')):>6}% Shf={str(v.get('shifted','-')):>6}% "
            f"Mean={str(v.get('def_shf_mean','-')):>6}% | CF={str(v.get('counterfactual','-')):>5}% "
            f"ND={str(v.get('no_demo','-')):>4}% | S1={str(v.get('def_shf_step1_ever','-')):>5}% "
            f"s1_to={str(ft.get('step1_only_timeout','-')):>3} mw={v.get('def_shf_mean_max_w','-')}"
        )

    print("\n=== E44 PAIRED MCNEMAR (N=1,000 Def+Shf) ===")
    for bench in ("combination", "chain"):
        if summary["paired_tests"][bench]:
            print(f" [{bench}]")
            for k, v in summary["paired_tests"][bench].items():
                print(
                    f"  {k:<64} | {v['a_sr_pct']:5.2f}% vs {v['b_sr_pct']:5.2f}% | "
                    f"{v['diff_pp']:+6.2f} pp [{v['ci95_lo']:+5.2f}, {v['ci95_hi']:+5.2f}] | "
                    f"n10={v['n10_a_only']:3d} n01={v['n01_b_only']:3d} p={v['mcnemar_p']:.4g}"
                )

    _plot_e44_figures(summary, audits)


def _plot_e44_figures(summary: Dict[str, Any], audits: Dict[str, Any]) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 1: Zero-Shot Boundary F1 comparison
    if "e44_bgate_frozen" in audits and "e44_bgate_ordered" in audits:
        a_d = audits["e44_bgate_frozen"]
        b_d = audits["e44_bgate_ordered"]
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), dpi=180)
        cats = ["Combo val\n(N=670)", "Chain All\n(N=1,555)", "Chain 2-Step\n(N=720)"]
        keys = ["boundary_f1_combo_val", "boundary_f1_chain_val_all", "boundary_f1_chain_val_2step"]
        for ax, (op_key, title) in zip(axes, [("p80", "A. Boundary F1 at 80th-Percentile Threshold"), ("best", "B. Boundary F1 at Best-Matched Percentile")]):
            x = np.arange(len(cats))
            w = 0.25
            cos_v = [a_d[k]["single_video_cos_dist"][op_key]["f1"] for k in keys]
            armA_v = [a_d[k]["gate_1_minus_c"][op_key]["f1"] for k in keys]
            armB_v = [b_d[k]["gate_1_minus_c"][op_key]["f1"] for k in keys]
            b1 = ax.bar(x - w, cos_v, w, label="Single-video 1 - cos(h_t, h_{t+1})", color="#7f8c8d")
            b2 = ax.bar(x, armA_v, w, label="E44 Arm A (bgate_frozen)", color="#1b4f72")
            b3 = ax.bar(x + w, armB_v, w, label="E44 Arm B (bgate_ordered)", color="#2e86c1")
            for bars in (b1, b2, b3):
                for bar in bars:
                    h = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
            ax.set_xticks(x)
            ax.set_xticklabels(cats)
            ax.set_ylim(0, 100)
            ax.set_ylabel("Zero-Shot Boundary F1 (%)")
            ax.set_title(title)
            ax.legend(frameon=False, fontsize=8, loc="lower right")
            ax.grid(axis="y", linestyle="--", alpha=0.35)
        plt.tight_layout()
        plt.savefig(FIG_DIR / "fig1_e44_boundary_f1.png", bbox_inches="tight")
        plt.close(fig)

    # Fig 2: Dual-Benchmark Closed-Loop SR
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8), dpi=180)
    c_order = [
        ("E42 Rel-Reuse-v2\n(16f)", "E42 Rel-Reuse-v2 (16f)", "#85c1e9"),
        ("E42 WV-NoReuse-v2\n(W6)", "E42 WholeVid-NoReuse-v2 (W6)", "#cd6155"),
        ("E42 WV-RelReuse\nv1 (W4)", "E42 WholeVid-RelReuse v1 (W4H3)", "#5499c7"),
        ("E42 WV-RelReuse\nv3 (W6)", "E42 WholeVid-RelReuse v3 (W6H5)", "#2471a3"),
        ("E44 Arm A\nbgate_frozen (W6)", "E44 Arm A (bgate_frozen)", "#1e8449"),
        ("E44 Arm B\nbgate_ordered (W6)", "E44 Arm B (bgate_ordered)", "#27ae60"),
    ]
    c_rows = [(l, k, c) for l, k, c in c_order if summary["combination"].get(k, {}).get("default") is not None]
    ax = axes[0]
    if c_rows:
        x = np.arange(len(c_rows))
        w = 0.35
        defs = [summary["combination"][k].get("default", 0) for _, k, _ in c_rows]
        shfs = [summary["combination"][k].get("shifted", 0) for _, k, _ in c_rows]
        b1 = ax.bar(x - w / 2, defs, w, label="Default (500)", color=[c for _, _, c in c_rows], alpha=0.95)
        b2 = ax.bar(x + w / 2, shfs, w, label="Shifted (500)", color=[c for _, _, c in c_rows], alpha=0.55, hatch="//", edgecolor="white")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([r[0] for r in c_rows], fontsize=7.8)
        ax.set_ylim(0, 58)
    ax.set_ylabel("Closed-Loop Success Rate (%)")
    ax.set_title("A. LIBERO Spatial Combination Unseen-10 (5% S5)")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ch_order = [
        ("E42 Rel-Reuse-v2\n(16f)", "E42 Rel-Reuse-v2 (16f)", "#85c1e9"),
        ("E42 WV-NoReuse\n(W4)", "E42 WholeVid-NoReuse (W4)", "#cd6155"),
        ("E42 WV-RelReuse\nv1 (W4)", "E42 WholeVid-RelReuse v1 (W4H3)", "#5499c7"),
        ("E42 WV-RelReuse\nv3 (W6)", "E42 WholeVid-RelReuse v3 (W6H5)", "#2471a3"),
        ("E43 RelReuse-v3\n+LEACE (W6)", "E43 RelReuse-v3 + LEACE", "#7d3c98"),
        ("E44 Arm A\nbgate_frozen (W6)", "E44 Arm A (bgate_frozen)", "#1e8449"),
        ("E44 Arm B\nbgate_ordered (W6)", "E44 Arm B (bgate_ordered)", "#27ae60"),
    ]
    ch_rows = [(l, k, c) for l, k, c in ch_order if summary["chain"].get(k, {}).get("default") is not None]
    ax2 = axes[1]
    if ch_rows:
        x2 = np.arange(len(ch_rows))
        w2 = 0.25
        defs = [summary["chain"][k].get("default", 0) for _, k, _ in ch_rows]
        shfs = [summary["chain"][k].get("shifted", 0) for _, k, _ in ch_rows]
        cfs = [summary["chain"][k].get("counterfactual", 0) for _, k, _ in ch_rows]
        b1 = ax2.bar(x2 - w2, defs, w2, label="Default DFR (500)", color=[c for _, _, c in ch_rows], alpha=0.95)
        b2 = ax2.bar(x2, shfs, w2, label="Shifted DFR (500)", color=[c for _, _, c in ch_rows], alpha=0.6, hatch="//", edgecolor="white")
        b3 = ax2.bar(x2 + w2, cfs, w2, label="Counterfactual DFR (500)", color=[c for _, _, c in ch_rows], alpha=0.35, hatch="..", edgecolor="black")
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)
        ax2.set_xticks(x2)
        ax2.set_xticklabels([r[0] for r in ch_rows], fontsize=7.5)
        ax2.set_ylim(0, 82)
    ax2.set_ylabel("Closed-Loop Demo-Following Rate (%)")
    ax2.set_title("B. LIBERO Goal Chain Long-Horizon (5% S5)")
    ax2.legend(frameon=False, loc="upper left", fontsize=7.8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_e44_dual_benchmark_cl.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
