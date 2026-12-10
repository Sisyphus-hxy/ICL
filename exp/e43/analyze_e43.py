#!/usr/bin/env python3
"""E43 Statistical Analysis, External Leakage Merger & Figure Generator.

Computes exact paired two-sided McNemar tests + 10,000-resample 95% bootstrap CIs
across all strictly aligned LIBERO Spatial Combination Unseen-10 and LIBERO Goal Chain
closed-loop runs (N=1,000 default+shifted + counterfactual + no_demo), merges all
Phase 0 / Phase 1 external leakage audits, extracts failure-mode & Step-1/Step-2
breakdowns, writes `outputs/e43_summary.json`, and generates publication figures
in `outputs/figures/`.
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
E34_CL = REPO_EXP / "e34/phase_c/outputs/closed_loop"
E42_CL = REPO_EXP / "e42/outputs/closed_loop_pure5"
E43_ROOT = REPO_EXP / "e43"
E43_CL = E43_ROOT / "outputs/closed_loop_pure5"
AUDIT_DIR = E43_ROOT / "outputs/audit"
FIG_DIR = E43_ROOT / "outputs/figures"
OUT_JSON = E43_ROOT / "outputs/e43_summary.json"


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


def load_all_audits() -> Dict[str, Any]:
    ordered_files = [
        "phase0_leakage_audit.json",
        "phase1_part1_leakage_audit.json",
        "phase1_toplora_lp010_audit.json",
        "phase1_toplora_lp025_audit.json",
        "phase1_symqv2_frozen_lp005_audit.json",
        "phase1_symqv2_frozen_lp010_audit.json",
        "phase1_symqv2_frozen_lp100_audit.json",
        "phase1_symqv2_toplora_lp010_audit.json",
        "phase1_symqv3_asym_lp025_audit.json",
    ]
    merged: Dict[str, Any] = {}
    seen = set()
    for fname in ordered_files:
        p = AUDIT_DIR / fname
        if p.is_file():
            seen.add(fname)
            merged.update(json.loads(p.read_text()))
    for p in sorted(AUDIT_DIR.glob("*.json")):
        if p.name not in seen:
            merged.update(json.loads(p.read_text()))
    return merged


def _summarize_combo_dir(d: Path) -> Dict[str, Any]:
    rec: Dict[str, Any] = {}
    ft_def_shf: Dict[str, int] = {}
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
                        ft_def_shf[fk] = ft_def_shf.get(fk, 0) + int(fv)
            if pr == "default" and "per_task" in sj:
                rec["default_per_task"] = {
                    t: round(100.0 * v["success_rate"], 1) for t, v in sj["per_task"].items()
                }
            if pr == "shifted" and "per_task" in sj:
                rec["shifted_per_task"] = {
                    t: round(100.0 * v["success_rate"], 1) for t, v in sj["per_task"].items()
                }
    if "default" in rec and "shifted" in rec:
        rec["def_shf_mean"] = round(0.5 * (rec["default"] + rec["shifted"]), 2)
    if ft_def_shf:
        rec["def_shf_failure_types"] = ft_def_shf
    if mws:
        rec["def_shf_mean_max_w"] = round(float(np.mean(mws)), 4)
    return rec


def _summarize_chain_dir(d: Path) -> Dict[str, Any]:
    rec: Dict[str, Any] = {}
    ft_def_shf: Dict[str, int] = {}
    s1_ever: List[float] = []
    s1_final: List[float] = []
    mws: List[float] = []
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
                    s1_ever.append(100.0 * float(sj["step1_ever_rate"]))
            if sj.get("step1_final_rate") is not None:
                rec[f"{pr}_step1_final"] = round(100.0 * float(sj["step1_final_rate"]), 2)
                if pr in ("default", "shifted"):
                    s1_final.append(100.0 * float(sj["step1_final_rate"]))
            if "failure_types" in sj:
                rec[f"{pr}_failure_types"] = sj["failure_types"]
                if pr in ("default", "shifted"):
                    for fk, fv in sj["failure_types"].items():
                        ft_def_shf[fk] = ft_def_shf.get(fk, 0) + int(fv)
    if "default" in rec and "shifted" in rec:
        rec["def_shf_mean"] = round(0.5 * (rec["default"] + rec["shifted"]), 2)
    if ft_def_shf:
        rec["def_shf_failure_types"] = ft_def_shf
    if s1_ever:
        rec["def_shf_step1_ever"] = round(float(np.mean(s1_ever)), 2)
    if s1_final:
        rec["def_shf_step1_final"] = round(float(np.mean(s1_final)), 2)
    if mws:
        rec["def_shf_mean_max_w"] = round(float(np.mean(mws)), 4)
    return rec


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    audits = load_all_audits()

    # Known baselines + E43 candidate arms (only include existing directories with results)
    combo_candidates: Dict[str, Path] = {
        # E34 / E42 baselines
        "E34-D": E34_CL / "combination/eval/D_multi_domainmean/seed_42",
        "E42 Rel-Reuse-v2 (16f)": E42_CL / "combination_rel_reuse_v2_vanilla5",
        "E42 WholeVid-NoReuse (W4)": E42_CL / "combination_wholevid_noreuse_vanilla5",
        "E42 WholeVid-NoReuse-v2 (W6)": E42_CL / "combination_wholevid_noreuse_v2_vanilla5",
        "E42 WholeVid-RelReuse v1 (W4H3)": E42_CL / "combination_wholevid_relreuse_vanilla5",
        "E42 WholeVid-RelReuse v3 (W6H5)": E42_CL / "combination_wholevid_relreuse_v3_h5_vanilla5",
        # E43 Phase 0 LEACE
        "E43 NoReuse-v2 + LEACE": E43_CL / "combination_leace_noreuse_v2",
        "E43 RelReuse-v3 + LEACE": E43_CL / "combination_leace_relreuse_v3",
        # E43 Phase 1/2 Negative control & SymQ v1
        "E43-Ctrl-SingleVidCI": E43_CL / "combination_ctrl_singlevid_ci",
        "E43-SymQ-Frozen (v1, lp=0.10)": E43_CL / "combination_symq_frozen_lp010",
        "E43-SymQ-Frozen (v1, lp=0.25)": E43_CL / "combination_symq_frozen_lp025",
        "E43-SymQ-TopLoRA (v1, lp=0.10)": E43_CL / "combination_symq_toplora_lp010",
        "E43-SymQ-TopLoRA (v1, lp=0.25)": E43_CL / "combination_symq_toplora_lp025",
        # E43 Phase 1/2 SymQ-v2
        "E43-SymQ-v2-Frozen (lp=0.05)": E43_CL / "combination_symq_v2_frozen_lp005",
        "E43-SymQ-v2-Frozen (lp=0.10)": E43_CL / "combination_symq_v2_frozen_lp010",
        "E43-SymQ-v2-TopLoRA (lp=0.10)": E43_CL / "combination_symq_v2_toplora_lp010",
    }

    chain_candidates: Dict[str, Path] = {
        # E34 / E42 baselines
        "E34-D": E34_CL / "chain/eval/D_multi_domainmean/seed_42",
        "E42 Rel-Reuse-v2 (16f)": E42_CL / "chain_rel_reuse_v2_vanilla5",
        "E42 WholeVid-NoReuse (W4)": E42_CL / "chain_wholevid_noreuse_vanilla5",
        "E42 WholeVid-RelReuse v1 (W4H3)": E42_CL / "chain_wholevid_relreuse_vanilla5",
        "E42 WholeVid-RelReuse v3 (W6H5)": E42_CL / "chain_wholevid_relreuse_v3_h5_vanilla5",
        # E43 Phase 0 LEACE (if run on Chain)
        "E43 RelReuse-v3 + LEACE": E43_CL / "chain_leace_relreuse_v3",
        # E43 Phase 1/2
        "E43-Ctrl-SingleVidCI": E43_CL / "chain_ctrl_singlevid_ci",
        "E43-SymQ-Frozen (v1, lp=0.10)": E43_CL / "chain_symq_frozen_lp010",
        "E43-SymQ-Frozen (v1, lp=0.25)": E43_CL / "chain_symq_frozen_lp025",
        "E43-SymQ-TopLoRA (v1, lp=0.10)": E43_CL / "chain_symq_toplora_lp010",
        "E43-SymQ-v2-Frozen (lp=0.05)": E43_CL / "chain_symq_v2_frozen_lp005",
        "E43-SymQ-v2-Frozen (lp=0.10)": E43_CL / "chain_symq_v2_frozen_lp010",
        "E43-SymQ-v2-TopLoRA (lp=0.10)": E43_CL / "chain_symq_v2_toplora_lp010",
    }

    # Auto-discover any extra E43 eval dirs (e.g. seed_101, seed_202, or LEACE combos)
    known_paths = set(combo_candidates.values()) | set(chain_candidates.values())
    if E43_CL.is_dir():
        for d in sorted(E43_CL.iterdir()):
            if not d.is_dir() or d in known_paths:
                continue
            if d.name.startswith("combination_"):
                combo_candidates[f"E43 {d.name[len('combination_'):]}"] = d
            elif d.name.startswith("chain_"):
                chain_candidates[f"E43 {d.name[len('chain_'):]}"] = d

    summary: Dict[str, Any] = {
        "external_leakage_audit": audits,
        "combination": {},
        "chain": {},
        "paired_tests": {"combination": {}, "chain": {}},
    }

    active_combo: Dict[str, Path] = {}
    for name, d in combo_candidates.items():
        rec = _summarize_combo_dir(d)
        if rec:
            summary["combination"][name] = rec
            active_combo[name] = d

    active_chain: Dict[str, Path] = {}
    for name, d in chain_candidates.items():
        rec = _summarize_chain_dir(d)
        if rec:
            summary["chain"][name] = rec
            active_chain[name] = d

    # Paired McNemar tests: every E43 arm vs key references
    combo_refs = [
        "E42 WholeVid-NoReuse-v2 (W6)",
        "E42 Rel-Reuse-v2 (16f)",
        "E42 WholeVid-RelReuse v1 (W4H3)",
        "E42 WholeVid-RelReuse v3 (W6H5)",
        "E43 NoReuse-v2 + LEACE",
        "E43 RelReuse-v3 + LEACE",
        "E43-Ctrl-SingleVidCI",
    ]
    for arm_name, arm_dir in active_combo.items():
        if not arm_name.startswith("E43"):
            continue
        arm_m = load_pooled(_load_combo_map, arm_dir, ("default", "shifted"))
        if len(arm_m) < 1000:
            continue
        for ref_name in combo_refs:
            if ref_name == arm_name or ref_name not in active_combo:
                continue
            ref_m = load_pooled(_load_combo_map, active_combo[ref_name], ("default", "shifted"))
            if len(ref_m) < 1000:
                continue
            key = f"{arm_name}  vs  {ref_name}"
            summary["paired_tests"]["combination"][key] = paired_mcnemar_and_ci(arm_m, ref_m)

    chain_refs = [
        "E42 WholeVid-NoReuse (W4)",
        "E42 Rel-Reuse-v2 (16f)",
        "E42 WholeVid-RelReuse v1 (W4H3)",
        "E42 WholeVid-RelReuse v3 (W6H5)",
        "E43 RelReuse-v3 + LEACE",
        "E43-Ctrl-SingleVidCI",
    ]
    for arm_name, arm_dir in active_chain.items():
        if not arm_name.startswith("E43"):
            continue
        arm_m = load_pooled(_load_chain_map, arm_dir, ("default", "shifted"))
        if len(arm_m) < 1000:
            continue
        for ref_name in chain_refs:
            if ref_name == arm_name or ref_name not in active_chain:
                continue
            ref_m = load_pooled(_load_chain_map, active_chain[ref_name], ("default", "shifted"))
            if len(ref_m) < 1000:
                continue
            key = f"{arm_name}  vs  {ref_name}"
            summary["paired_tests"]["chain"][key] = paired_mcnemar_and_ci(arm_m, ref_m)

    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {OUT_JSON}")

    # Console summary
    print("\n=== COMBINATION (Unseen-10, 5% S5) ===")
    for k, v in summary["combination"].items():
        ft = v.get("def_shf_failure_types", {})
        wp = ft.get("grasped_wrong_place_or_drop", "-")
        ng = ft.get("never_grasped_approach_fail", "-")
        mw = v.get("def_shf_mean_max_w", "-")
        print(
            f"  {k:<36} | Def={str(v.get('default','-')):>6}%  Shf={str(v.get('shifted','-')):>6}%  "
            f"Mean={str(v.get('def_shf_mean','-')):>6}% | CF={str(v.get('counterfactual','-')):>4}%  "
            f"ND={str(v.get('no_demo','-')):>4}% | wp={str(wp):>3} ng={str(ng):>3} mw={mw}"
        )

    print("\n=== GOAL CHAIN (Long-Horizon, 5% S5) ===")
    for k, v in summary["chain"].items():
        ft = v.get("def_shf_failure_types", {})
        s1 = v.get("def_shf_step1_ever", "-")
        t1 = ft.get("step1_only_timeout", "-")
        print(
            f"  {k:<36} | Def={str(v.get('default','-')):>6}%  Shf={str(v.get('shifted','-')):>6}%  "
            f"Mean={str(v.get('def_shf_mean','-')):>6}% | CF={str(v.get('counterfactual','-')):>5}%  "
            f"ND={str(v.get('no_demo','-')):>4}% | S1={str(s1):>5}% s1_to={t1}"
        )

    print("\n=== PAIRED MCNEMAR (N=1,000 Def+Shf) — vs E42 RelReuse-v3 (W6H5) ===")
    for bench in ("combination", "chain"):
        print(f" [{bench}]")
        for k, v in summary["paired_tests"][bench].items():
            if "E42 WholeVid-RelReuse v3 (W6H5)" in k or "E42 WholeVid-NoReuse-v2 (W6)" in k or "E42 WholeVid-RelReuse v1 (W4H3)" in k:
                print(
                    f"  {k:<68} | {v['a_sr_pct']:5.2f}% vs {v['b_sr_pct']:5.2f}% | "
                    f"{v['diff_pp']:+6.2f} pp [{v['ci95_lo']:+5.2f}, {v['ci95_hi']:+5.2f}] | "
                    f"n10={v['n10_a_only']:3d} n01={v['n01_b_only']:3d} p={v['mcnemar_p']:.4g}"
                )

    # --- Generate Figures ---
    _plot_external_leakage(audits)
    _plot_dual_benchmark(summary)
    _plot_failure_and_erank(summary, audits)
    print(f"Saved figures to {FIG_DIR}")


def _plot_external_leakage(audits: Dict[str, Any]) -> None:
    if not audits:
        return
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=180)

    order = [
        ("E34-D", "#7f8c8d"),
        ("Rel-Reuse-v2", "#85c1e9"),
        ("WholeVid-NoReuse-v2", "#cd6155"),
        ("WholeVid-RelReuse-v3", "#2471a3"),
        ("NoReuse-v2+LEACE", "#e67e22"),
        ("RelReuse-v3+LEACE", "#1b4f72"),
        ("E43-Ctrl-SingleVidCI", "#a569bd"),
        ("E43-SymQ-Frozen-lp010", "#f4d03f"),
        ("E43-SymQ-Frozen-lp025", "#f39c12"),
        ("E43-SymQ-TopLoRA-lp010", "#e74c3c"),
        ("E43-SymQ-TopLoRA-lp025", "#922b21"),
        ("E43-SymQ-v2-Frozen-lp005", "#58d68d"),
        ("E43-SymQ-v2-Frozen-lp010", "#27ae60"),
        ("E43-SymQ-v2-TopLoRA-lp010", "#145a32"),
        ("E43-SymQ-v3-Asym-lp025", "#1abc9c"),
    ]
    rows = [(k, c, audits[k]) for k, c in order if k in audits]

    # Panel A: Trans A_leak vs eRank
    ax = axes[0]
    for k, c, d in rows:
        ax.scatter(d["xray"]["erank_pooled"], d["xray"]["trans_a_leak"], color=c, s=75, edgecolors="black", lw=0.6, zorder=3)
        short = k.replace("WholeVid-", "WV-").replace("E43-", "").replace("RelReuse", "RR")
        ax.annotate(short, (d["xray"]["erank_pooled"], d["xray"]["trans_a_leak"]),
                    textcoords="offset points", xytext=(4, 3), fontsize=6.5)
    ax.set_xlabel("Effective Rank (eRank, pooled) [Higher = Richer]")
    ax.set_ylabel("Mid-Transport Source Leakage A_leak (%) [Lower = Better]")
    ax.set_title("A. Prefix Leakage vs. Effective Rank Trade-Off")
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel B: CIRCE Trans vs Place
    ax = axes[1]
    y = np.arange(len(rows))
    ax.barh(y - 0.18, [r[2]["circe_trans"]["nhsic_rbf"] for r in rows], 0.34, label="CIRCE Trans (nHSIC)", color="#2e86c1", alpha=0.9)
    ax.barh(y + 0.18, [r[2]["circe_place"]["nhsic_rbf"] for r in rows], 0.34, label="CIRCE Place (nHSIC)", color="#1e8449", alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0].replace("WholeVid-", "WV-").replace("E43-", "") for r in rows], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("CIRCE Residual nHSIC [Lower = More Cond. Indep.]")
    ax.set_title("B. CIRCE Conditional Independence (Given Target B)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel C: CKA Ratio & Conditional V-Info
    ax = axes[2]
    ax.barh(y, [r[2]["cka"]["cka_ratio_place_sameB_over_within"] for r in rows], color=[r[1] for r in rows], height=0.62, edgecolor="black", lw=0.4)
    for i, (_, _, d) in enumerate(rows):
        ratio = d["cka"]["cka_ratio_place_sameB_over_within"]
        vi = d["vinfo_trans"]["I_V_bits"]
        ax.text(ratio + 0.04, i, f"{ratio:.2f}x  (V={vi:.2f}b)", va="center", fontsize=6.8)
    ax.set_yticks(y)
    ax.set_yticklabels(["" for _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 3.85)
    ax.set_xlabel("CKA_sameB(place) / CKA_within(place, pick) [Higher = Better]")
    ax.set_title("C. Cross-Stage CKA Ratio & Cond. V-Info (Trans)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_external_leakage_audit.png", bbox_inches="tight")
    plt.close(fig)


def _plot_dual_benchmark(summary: Dict[str, Any]) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2), dpi=180)

    c_order = [
        ("WV-NoReuse-v2\n(W6)", "E42 WholeVid-NoReuse-v2 (W6)", "#cd6155"),
        ("Rel-Reuse-v2\n(16f)", "E42 Rel-Reuse-v2 (16f)", "#85c1e9"),
        ("WV-RelReuse\nv3 (W6H5)", "E42 WholeVid-RelReuse v3 (W6H5)", "#2471a3"),
        ("NoReuse-v2\n+LEACE", "E43 NoReuse-v2 + LEACE", "#eb984e"),
        ("RelReuse-v3\n+LEACE", "E43 RelReuse-v3 + LEACE", "#1b4f72"),
        ("Ctrl\nSingleVidCI", "E43-Ctrl-SingleVidCI", "#a569bd"),
        ("SymQ v1\nFroz lp0.10", "E43-SymQ-Frozen (v1, lp=0.10)", "#f4d03f"),
        ("SymQ v1\nFroz lp0.25", "E43-SymQ-Frozen (v1, lp=0.25)", "#f39c12"),
        ("SymQ v1\nLoRA lp0.10", "E43-SymQ-TopLoRA (v1, lp=0.10)", "#e74c3c"),
        ("SymQ-v2\nFroz lp0.05", "E43-SymQ-v2-Frozen (lp=0.05)", "#58d68d"),
        ("SymQ-v2\nFroz lp0.10", "E43-SymQ-v2-Frozen (lp=0.10)", "#27ae60"),
        ("SymQ-v2\nLoRA lp0.10", "E43-SymQ-v2-TopLoRA (lp=0.10)", "#145a32"),
    ]
    c_rows = [(lbl, k, col) for lbl, k, col in c_order if summary["combination"].get(k, {}).get("default") is not None]
    ax = axes[0]
    if c_rows:
        x = np.arange(len(c_rows))
        w = 0.36
        defs = [summary["combination"][k].get("default", 0) for _, k, _ in c_rows]
        shfs = [summary["combination"][k].get("shifted", 0) for _, k, _ in c_rows]
        b1 = ax.bar(x - w / 2, defs, w, label="Default (500)", color=[c for _, _, c in c_rows], alpha=0.95)
        b2 = ax.bar(x + w / 2, shfs, w, label="Shifted (500)", color=[c for _, _, c in c_rows], alpha=0.55, hatch="//", edgecolor="white")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
        ax.axhline(44.6, color="#2471a3", linestyle="--", lw=1.0, alpha=0.8, label="E42 v3 Mean (44.6%)")
        ax.set_xticks(x)
        ax.set_xticklabels([r[0] for r in c_rows], fontsize=7.2)
        ax.set_ylim(0, 56)
    ax.set_ylabel("Closed-Loop Success Rate (%)")
    ax.set_title("A. LIBERO Spatial Combination Unseen-10 (5% S5 = 369 eps)")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ch_order = [
        ("WV-NoReuse\n(W4)", "E42 WholeVid-NoReuse (W4)", "#cd6155"),
        ("Rel-Reuse-v2\n(16f)", "E42 Rel-Reuse-v2 (16f)", "#85c1e9"),
        ("WV-RelReuse\nv1 (W4H3)", "E42 WholeVid-RelReuse v1 (W4H3)", "#1b4f72"),
        ("WV-RelReuse\nv3 (W6H5)", "E42 WholeVid-RelReuse v3 (W6H5)", "#2471a3"),
        ("RelReuse-v3\n+LEACE", "E43 RelReuse-v3 + LEACE", "#16a085"),
        ("SymQ v1\nFroz lp0.25", "E43-SymQ-Frozen (v1, lp=0.25)", "#f39c12"),
        ("SymQ v1\nLoRA lp0.10", "E43-SymQ-TopLoRA (v1, lp=0.10)", "#e74c3c"),
        ("SymQ-v2\nFroz lp0.05", "E43-SymQ-v2-Frozen (lp=0.05)", "#58d68d"),
        ("SymQ-v2\nFroz lp0.10", "E43-SymQ-v2-Frozen (lp=0.10)", "#27ae60"),
        ("SymQ-v2\nLoRA lp0.10", "E43-SymQ-v2-TopLoRA (lp=0.10)", "#145a32"),
    ]
    ch_rows = [(lbl, k, col) for lbl, k, col in ch_order if summary["chain"].get(k, {}).get("default") is not None]
    ax2 = axes[1]
    if ch_rows:
        x2 = np.arange(len(ch_rows))
        w2 = 0.25
        ch_def = [summary["chain"][k].get("default", 0) for _, k, _ in ch_rows]
        ch_shf = [summary["chain"][k].get("shifted", 0) for _, k, _ in ch_rows]
        ch_cf = [summary["chain"][k].get("counterfactual", 0) for _, k, _ in ch_rows]
        b1 = ax2.bar(x2 - w2, ch_def, w2, label="Default DFR (500)", color=[c for _, _, c in ch_rows], alpha=0.95)
        b2 = ax2.bar(x2, ch_shf, w2, label="Shifted DFR (500)", color=[c for _, _, c in ch_rows], alpha=0.62, hatch="//", edgecolor="white")
        b3 = ax2.bar(x2 + w2, ch_cf, w2, label="Counterfactual DFR", color=[c for _, _, c in ch_rows], alpha=0.35, hatch="..", edgecolor="black")
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
        ax2.axhline(62.6, color="#2471a3", linestyle="--", lw=1.0, alpha=0.8, label="E42 v3 W6 Mean (62.6%)")
        ax2.axhline(70.3, color="#1b4f72", linestyle=":", lw=1.0, alpha=0.8, label="E42 v1 W4 Mean (70.3%)")
        ax2.set_xticks(x2)
        ax2.set_xticklabels([r[0] for r in ch_rows], fontsize=7.5)
        ax2.set_ylim(0, 82)
    ax2.set_ylabel("Closed-Loop Demo-Following Rate (%)")
    ax2.set_title("B. LIBERO Goal Chain Long-Horizon (5% S5 = 700 eps)")
    ax2.legend(frameon=False, loc="upper left", fontsize=7.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_dual_benchmark_closed_loop.png", bbox_inches="tight")
    plt.close(fig)


def _plot_failure_and_erank(summary: Dict[str, Any], audits: Dict[str, Any]) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=180)

    # Panel A: Combination Failure Mode Breakdown (Def+Shf pooled, out of 1000)
    ax = axes[0]
    arms = [
        k for k in summary["combination"]
        if summary["combination"][k].get("def_shf_failure_types") and summary["combination"][k].get("def_shf_mean") is not None
    ]
    if arms:
        y = np.arange(len(arms))
        succ = [summary["combination"][k]["def_shf_failure_types"].get("success", 0) / 10.0 for k in arms]
        wp = [summary["combination"][k]["def_shf_failure_types"].get("grasped_wrong_place_or_drop", 0) / 10.0 for k in arms]
        ng = [summary["combination"][k]["def_shf_failure_types"].get("never_grasped_approach_fail", 0) / 10.0 for k in arms]
        wb = [summary["combination"][k]["def_shf_failure_types"].get("wrong_bowl_grasped", 0) / 10.0 for k in arms]
        ax.barh(y, succ, color="#27ae60", label="Success")
        ax.barh(y, wp, left=succ, color="#e74c3c", label="Grasped -> Wrong Place / Drop")
        ax.barh(y, ng, left=np.array(succ) + np.array(wp), color="#f39c12", label="Never Grasped")
        ax.barh(y, wb, left=np.array(succ) + np.array(wp) + np.array(ng), color="#7f8c8d", label="Wrong Bowl Grasped")
        ax.set_yticks(y)
        ax.set_yticklabels([a.replace("WholeVid-", "WV-").replace("E43-", "") for a in arms], fontsize=7.8)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of 1,000 Aligned Episodes (%)")
        ax.set_title("A. Combination Failure-Mode Shift (Def + Shf)")
        ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    # Panel B: eRank vs Combination Closed-Loop SR
    ax2 = axes[1]
    audit_map = {
        "E34-D": "E34-D",
        "E42 Rel-Reuse-v2 (16f)": "Rel-Reuse-v2",
        "E42 WholeVid-NoReuse-v2 (W6)": "WholeVid-NoReuse-v2",
        "E42 WholeVid-RelReuse v1 (W4H3)": "WholeVid-RelReuse-v1",
        "E42 WholeVid-RelReuse v3 (W6H5)": "WholeVid-RelReuse-v3",
        "E43 NoReuse-v2 + LEACE": "NoReuse-v2+LEACE",
        "E43 RelReuse-v3 + LEACE": "RelReuse-v3+LEACE",
        "E43-Ctrl-SingleVidCI": "E43-Ctrl-SingleVidCI",
        "E43-SymQ-Frozen (v1, lp=0.10)": "E43-SymQ-Frozen-lp010",
        "E43-SymQ-Frozen (v1, lp=0.25)": "E43-SymQ-Frozen-lp025",
        "E43-SymQ-TopLoRA (v1, lp=0.10)": "E43-SymQ-TopLoRA-lp010",
        "E43-SymQ-TopLoRA (v1, lp=0.25)": "E43-SymQ-TopLoRA-lp025",
        "E43-SymQ-v2-Frozen (lp=0.05)": "E43-SymQ-v2-Frozen-lp005",
        "E43-SymQ-v2-Frozen (lp=0.10)": "E43-SymQ-v2-Frozen-lp010",
        "E43-SymQ-v2-TopLoRA (lp=0.10)": "E43-SymQ-v2-TopLoRA-lp010",
    }
    for cname, aname in audit_map.items():
        if cname in summary["combination"] and aname in audits:
            sr = summary["combination"][cname].get("def_shf_mean")
            if sr is None:
                continue
            erk = audits[aname]["xray"]["erank_pooled"]
            alk = audits[aname]["xray"]["trans_a_leak"]
            col = "#27ae60" if "SymQ-v2" in cname else ("#e74c3c" if "SymQ" in cname else ("#1b4f72" if "LEACE" in cname else "#2471a3"))
            ax2.scatter(erk, sr, s=90, color=col, edgecolors="black", lw=0.6, zorder=3)
            short = cname.replace("E42 WholeVid-", "WV-").replace("E43-", "").replace("E43 ", "")
            ax2.annotate(f"{short}\n(A={alk:.0f}%)", (erk, sr), textcoords="offset points", xytext=(5, 2), fontsize=6.5)
    ax2.set_xlabel("Pooled Effective Rank (eRank)")
    ax2.set_ylabel("Combination Def+Shf Mean SR (%)")
    ax2.set_title("B. Representation Rank vs. Closed-Loop Control Performance")
    ax2.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_failure_modes_and_erank.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
