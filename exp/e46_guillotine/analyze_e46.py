#!/usr/bin/env python3
"""E46 Statistical Analysis, Summary JSON & Neutral Factual Report Generator.

Compiles:
  1. Pretraining summary across all three E46 arms (`W=4, H=3`, 16K steps, `seed=42`).
  2. Mandatory Offline Space Audit on exported `1536-D` `z_op` (plus projected `256-D p`
     donor retrieval verification for Arms 2 and 3) and Updated Hard Compute Gate
     (`eRank (ph) >= 90.0`, `Pick->A@1 >= 95.0%`, `CIRCE (Trans) <= 0.32`), alongside
     reference entries (`E34-D`, `E42 WholeVid-RelReuse v1 (W=4)`, `E43-Ctrl-SingleVidCI (W=6)`,
     `e45_ctrl_e34d_singlevid`, `e45_subspace_w4`).
  3. Unified Closed-Loop `S5` Evaluation (`N=1,000` aligned `default + shifted` + `cf` + `no_demo`)
     on LIBERO Spatial Combination Unseen-10 and LIBERO Goal Chain.
  4. Exact paired two-sided McNemar `p`-values and 95% bootstrap CIs (10,000 resamples) vs
     `E34-D`, `E42 WholeVid-RelReuse v1 (W=4)`, `E43-Ctrl-SingleVidCI (W=6)`,
     `e45_ctrl_e34d_singlevid`, `e45_subspace_w4`, and pairwise among completed E46 arms.
  5. Writes `outputs/e46_summary.json` and `E46_REPORT.md`.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import binomtest

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e46_guillotine import (
    E43_AUDIT_DIR,
    E45_AUDIT_DIR,
    E45_POLICIES_DIR,
    E46_AUDIT_DIR,
    E46_CLOSED_LOOP_DIR,
    E46_ENCODERS_DIR,
    E46_OUTPUT_DIR,
    E46_POLICIES_DIR,
    E46_ROOT,
    GATE_CIRCE_TRANS_MAX,
    GATE_ERANK_MIN,
    GATE_PICK_AT1_MIN,
    REF_CL_DIRS,
)

E46_ARMS = [
    ("e46_singlevid_relbase_w4", "E46 SingleVid RelBase (W=4, H=3)"),
    ("e46_guillotine_relbase_w4", "E46 Guillotine RelBase (W=4, H=3)"),
    ("e46_guillotine_e34d_w4", "E46 Guillotine E34-D (W=4, H=3)"),
]

PRIMARY_REFS = [
    "E34-D",
    "E42 WholeVid-RelReuse v1 (W=4)",
    "E43-Ctrl-SingleVidCI (W=6)",
    "e45_ctrl_e34d_singlevid",
]

ALL_REFS = PRIMARY_REFS + ["e45_subspace_w4"]


def _load_json(p: Path) -> Optional[Dict[str, Any]]:
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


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


def _load_pooled(loader, run_dir: Path, protos: Tuple[str, ...]) -> Dict[Tuple[str, str, int], int]:
    pooled: Dict[Tuple[str, str, int], int] = {}
    for p in protos:
        m = loader(run_dir, p)
        for (task, layout), val in m.items():
            pooled[(p, task, layout)] = val
    return pooled


def paired_mcnemar_and_ci(
    a_map: Dict[Any, int],
    b_map: Dict[Any, int],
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


def summarize_combo_run(run_dir: Path, policy_metrics_path: Optional[Path] = None) -> Dict[str, Any]:
    d_sum = _load_json(run_dir / "default" / "test_summary.json")
    s_sum = _load_json(run_dir / "shifted" / "test_summary.json")
    cf_sum = _load_json(run_dir / "counterfactual" / "test_summary.json")
    nd_sum = _load_json(run_dir / "no_demo" / "test_summary.json")
    pm = _load_json(policy_metrics_path) if policy_metrics_path is not None else None

    out: Dict[str, Any] = {"dir": str(run_dir)}
    if pm is not None:
        out["best_val_mse10"] = round(float(pm["best_val_mse10"]), 5)
        out["best_step"] = int(pm["best_step"])
        for h in pm.get("history", []):
            if h.get("step") == pm["best_step"]:
                out["best_grip_acc_pct"] = round(100.0 * float(h["val"]["ddim"]["cross"]["grip_sign_acc"]), 2)
    if d_sum and s_sum:
        d_sr = float(d_sum["success_rate"]) * 100.0
        s_sr = float(s_sum["success_rate"]) * 100.0
        n_tot = int(d_sum["trials"]) + int(s_sum["trials"])
        succ_tot = int(d_sum["successes"]) + int(s_sum["successes"])
        out["default_sr_pct"] = round(d_sr, 2)
        out["shifted_sr_pct"] = round(s_sr, 2)
        out["def_shf_mean_pct"] = round(100.0 * succ_tot / max(n_tot, 1), 2)
        out["def_shf_trials"] = n_tot
        out["mean_max_w"] = round(
            0.5 * (float(d_sum.get("mean_max_w", 0.0)) + float(s_sum.get("mean_max_w", 0.0))), 4
        )
        ft_d = d_sum.get("failure_types", {})
        ft_s = s_sum.get("failure_types", {})
        out["wp"] = int(ft_d.get("grasped_wrong_place_or_drop", 0)) + int(ft_s.get("grasped_wrong_place_or_drop", 0))
        out["ng"] = int(ft_d.get("never_grasped_approach_fail", 0)) + int(ft_s.get("never_grasped_approach_fail", 0))
        out["wb"] = int(ft_d.get("wrong_bowl_grasped", 0)) + int(ft_s.get("wrong_bowl_grasped", 0))
    if cf_sum:
        out["cf_sr_pct"] = round(float(cf_sum["success_rate"]) * 100.0, 2)
        out["cf_trials"] = int(cf_sum["trials"])
    if nd_sum:
        out["no_demo_sr_pct"] = round(float(nd_sum["success_rate"]) * 100.0, 2)
        out["no_demo_trials"] = int(nd_sum["trials"])
    return out


def summarize_chain_run(run_dir: Path, policy_metrics_path: Optional[Path] = None) -> Dict[str, Any]:
    d_sum = _load_json(run_dir / "default" / "test_summary.json")
    s_sum = _load_json(run_dir / "shifted" / "test_summary.json")
    cf_sum = _load_json(run_dir / "counterfactual" / "test_summary.json")
    nd_sum = _load_json(run_dir / "no_demo" / "test_summary.json")
    pm = _load_json(policy_metrics_path) if policy_metrics_path is not None else None

    out: Dict[str, Any] = {"dir": str(run_dir)}
    if pm is not None:
        out["best_val_mse10"] = round(float(pm["best_val_mse10"]), 5)
        out["best_step"] = int(pm["best_step"])
        for h in pm.get("history", []):
            if h.get("step") == pm["best_step"]:
                out["best_grip_acc_pct"] = round(100.0 * float(h["val"]["ddim"]["cross"]["grip_sign_acc"]), 2)
    if d_sum and s_sum:
        d_rate = float(d_sum.get("demo_following_rate", d_sum["success_rate"])) * 100.0
        s_rate = float(s_sum.get("demo_following_rate", s_sum["success_rate"])) * 100.0
        n_tot = int(d_sum["trials"]) + int(s_sum["trials"])
        succ_tot = int(d_sum.get("demo_following_successes", d_sum["successes"])) + int(
            s_sum.get("demo_following_successes", s_sum["successes"])
        )
        out["default_sr_pct"] = round(d_rate, 2)
        out["shifted_sr_pct"] = round(s_rate, 2)
        out["def_shf_mean_pct"] = round(100.0 * succ_tot / max(n_tot, 1), 2)
        out["def_shf_trials"] = n_tot
        out["step1_ever_pct"] = round(
            50.0 * (float(d_sum.get("step1_ever_rate", 0.0)) + float(s_sum.get("step1_ever_rate", 0.0))), 2
        )
        out["step1_final_pct"] = round(
            50.0 * (float(d_sum.get("step1_final_rate", 0.0)) + float(s_sum.get("step1_final_rate", 0.0))), 2
        )
        out["mean_max_w"] = round(
            0.5 * (float(d_sum.get("mean_max_w", 0.0)) + float(s_sum.get("mean_max_w", 0.0))), 4
        )
        ft_d = d_sum.get("failure_types", {})
        ft_s = s_sum.get("failure_types", {})
        out["s1_timeout"] = int(ft_d.get("step1_only_timeout", 0)) + int(ft_s.get("step1_only_timeout", 0))
        out["grasp_no_sg"] = int(ft_d.get("grasped_no_subgoal", 0)) + int(ft_s.get("grasped_no_subgoal", 0))
        out["s1_regressed"] = int(ft_d.get("step1_regressed", 0)) + int(ft_s.get("step1_regressed", 0))
        out["ng"] = int(ft_d.get("never_grasped_or_approach_fail", 0)) + int(
            ft_s.get("never_grasped_or_approach_fail", 0)
        )
    if cf_sum:
        out["cf_dfr_pct"] = round(float(cf_sum.get("demo_following_rate", cf_sum["success_rate"])) * 100.0, 2)
        out["cf_orig_sr_pct"] = round(float(cf_sum.get("orig_task_rate", 0.0)) * 100.0, 2)
        out["cf_trials"] = int(cf_sum["trials"])
    if nd_sum:
        out["no_demo_sr_pct"] = round(float(nd_sum.get("demo_following_rate", nd_sum["success_rate"])) * 100.0, 2)
        out["no_demo_trials"] = int(nd_sum["trials"])
    return out


def _fmt_p(p: float) -> str:
    return f"{p:.2e}" if p < 1e-4 else f"{p:.4f}"


def _fmt_pct(v: Optional[float]) -> str:
    return "—" if v is None else f"{v:.2f}%"


def _load_ref_audits() -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    for fname in ("phase0_leakage_audit.json", "phase1_part1_leakage_audit.json"):
        d = _load_json(E43_AUDIT_DIR / fname)
        if d:
            merged.update(d)
    out: Dict[str, Any] = {}
    key_map = {
        "E34-D": "E34-D",
        "E42 WholeVid-RelReuse v1 (W=4)": "WholeVid-RelReuse-v1",
        "E43-Ctrl-SingleVidCI (W=6)": "E43-Ctrl-SingleVidCI",
    }
    for label, src in key_map.items():
        if src in merged:
            out[label] = merged[src]
    for e45_lbl in ("e45_ctrl_e34d_singlevid", "e45_subspace_w4"):
        d = _load_json(E45_AUDIT_DIR / f"{e45_lbl}_audit.json")
        if d:
            out[e45_lbl] = d
    return out


def main() -> None:
    E46_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pretrain_info: Dict[str, Any] = {}
    audits_e46: Dict[str, Any] = {}
    for tag, _ in E46_ARMS:
        m = _load_json(E46_ENCODERS_DIR / tag / "seed_42" / "metrics.json")
        if m:
            pretrain_info[tag] = m
        a = _load_json(E46_AUDIT_DIR / f"{tag}_audit.json")
        if a:
            audits_e46[tag] = a

    ref_audits = _load_ref_audits()

    combo_dirs: Dict[str, Path] = dict(REF_CL_DIRS["combination"])
    chain_dirs: Dict[str, Path] = dict(REF_CL_DIRS["chain"])
    combo_pol_metrics: Dict[str, Optional[Path]] = {k: None for k in combo_dirs}
    chain_pol_metrics: Dict[str, Optional[Path]] = {k: None for k in chain_dirs}
    chain_pol_metrics["E43-Ctrl-SingleVidCI (W=6)"] = (
        REPO_EXP / "e43/outputs/policies_pure5/chain_ctrl_singlevid_ci/metrics.json"
    )
    for e45_lbl in ("e45_ctrl_e34d_singlevid", "e45_subspace_w4"):
        combo_pol_metrics[e45_lbl] = E45_POLICIES_DIR / f"combination_{e45_lbl}" / "metrics.json"
        chain_pol_metrics[e45_lbl] = E45_POLICIES_DIR / f"chain_{e45_lbl}" / "metrics.json"

    for tag, _ in E46_ARMS:
        c_dir = E46_CLOSED_LOOP_DIR / f"combination_{tag}"
        if c_dir.is_dir():
            combo_dirs[tag] = c_dir
            combo_pol_metrics[tag] = E46_POLICIES_DIR / f"combination_{tag}" / "metrics.json"
        g_dir = E46_CLOSED_LOOP_DIR / f"chain_{tag}"
        if g_dir.is_dir():
            chain_dirs[tag] = g_dir
            chain_pol_metrics[tag] = E46_POLICIES_DIR / f"chain_{tag}" / "metrics.json"

    combo_summary: Dict[str, Any] = {}
    active_combo: Dict[str, Path] = {}
    for k, d in combo_dirs.items():
        s = summarize_combo_run(d, combo_pol_metrics.get(k))
        if "def_shf_mean_pct" in s:
            combo_summary[k] = s
            active_combo[k] = d

    chain_summary: Dict[str, Any] = {}
    active_chain: Dict[str, Path] = {}
    for k, d in chain_dirs.items():
        s = summarize_chain_run(d, chain_pol_metrics.get(k))
        if "def_shf_mean_pct" in s:
            chain_summary[k] = s
            active_chain[k] = d

    e46_tags = [tag for tag, _ in E46_ARMS]

    paired_tests: Dict[str, Dict[str, Any]] = {"combination": {}, "chain": {}}
    for bench, active_map, loader in (
        ("combination", active_combo, _load_combo_map),
        ("chain", active_chain, _load_chain_map),
    ):
        pools = {k: _load_pooled(loader, d, ("default", "shifted")) for k, d in active_map.items()}
        for arm in e46_tags:
            if arm not in pools or len(pools[arm]) < 1000:
                continue
            for ref in ALL_REFS:
                if ref in pools and len(pools[ref]) >= 1000:
                    paired_tests[bench][f"{arm} vs {ref}"] = paired_mcnemar_and_ci(pools[arm], pools[ref])
        # Pairwise among completed E46 arms
        for i, a1 in enumerate(e46_tags):
            for a2 in e46_tags[i + 1 :]:
                if a1 in pools and a2 in pools and len(pools[a1]) >= 1000 and len(pools[a2]) >= 1000:
                    paired_tests[bench][f"{a2} vs {a1}"] = paired_mcnemar_and_ci(pools[a2], pools[a1])

    summary = {
        "gate_thresholds": {
            "erank_ph_min": GATE_ERANK_MIN,
            "pick_a_at1_min": GATE_PICK_AT1_MIN,
            "circe_trans_max": GATE_CIRCE_TRANS_MAX,
        },
        "pretrain": {
            tag: {
                "config": m.get("config"),
                "step_0": m["history"][0] if m.get("history") else None,
                "step_final": m["history"][-1] if m.get("history") else None,
            }
            for tag, m in pretrain_info.items()
        },
        "offline_audit_ref": ref_audits,
        "offline_audit_e46": audits_e46,
        "combination": combo_summary,
        "chain": chain_summary,
        "paired_tests": paired_tests,
    }

    out_json = E46_OUTPUT_DIR / "e46_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_json}", flush=True)

    # Generate neutral, factual E46_REPORT.md
    lines: List[str] = []
    lines.append("# E46 Report — Guillotine-Projected Cross-Demo Reuse & Full-Space Prefix Orthogonality at Unified Horizon (W=4, H=3)")
    lines.append("")
    lines.append(f"- **Directory**: `{E46_ROOT}`")
    lines.append(f"- **Summary JSON**: [e46_summary.json](file://{out_json})")
    lines.append(
        "- **Protocol**: Single seed (`seed=42`), unlabeled 3-dataset video pretraining (21,885 train episodes, zero actions/labels), "
        "exported `WholeVidBehaviorEncoder` parameter count and interface identical to E42 (`42,547,200` local + `9,724,536` `T_traj`, "
        "`z_op = z_op_loc + T_traj(...)`, `(4, 384)`, zero-init residual, `z_ctx` untouched; throwaway `g_phi` discarded at export), "
        "unmodified downstream `156.1M X_Res_Vis` trained on 5% `S5` (`369` Combination / `700` Goal Chain), `stride=16`, "
        "evaluated via `e30.eval_combination_cl` (`seed_base=2000`) and `e21.eval_closed_loop` (`seed_base=1000`) over "
        "`N=1,000` aligned `default + shifted` episodes + `counterfactual` + `no_demo`."
    )
    lines.append("")

    # Section 1: Pretraining Summary
    lines.append("## 1. Pretraining Summary (`W=4, H=3`, 16K Steps, `seed=42`, BF16 Forward + FP32 Loss)")
    lines.append("")
    lines.append("| Arm | Local Base | `T_traj` Params | Discarded `g_phi` Params | Final `fwd` | Final `st_fwd` | Final `st_nce` / `rel_nce` | Final `pref` | Final `anc` | `u_mean (u>0.05)` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tag, _ in E46_ARMS:
        if tag not in pretrain_info:
            continue
        cfg = pretrain_info[tag]["config"]
        fin = pretrain_info[tag]["history"][-1]["train"]
        base_lbl = cfg["local_base"]["expected_base"]
        lines.append(
            f"| `{tag}` | `{base_lbl}` | {cfg['traj_encoder_params']:,} | "
            f"{cfg['guillotine_projector_params_discarded_at_export']:,} | "
            f"{fin['fwd']:.4f} | {fin['st_fwd']:.4f} | {fin['st_nce']:.3f} / {fin['rel_nce']:.3f} | "
            f"{fin['pref']:.4f} | {fin['anc']:.4f} | {fin['u_mean']:.3f} ({100*fin['u_pos']:.0f}%) |"
        )
    lines.append("")

    # Section 2: Offline Space Audit & Hard Compute Gate
    lines.append("## 2. Mandatory Offline Space Audit & Updated Hard Compute Gate (`N=615` Multi-`A` Val, `n_perm=500`)")
    lines.append("")
    lines.append(
        f"Hard compute gate on exported `1536-D` `z_op`: `eRank (ph) >= {GATE_ERANK_MIN:.1f}`, "
        f"`Pick->A@1 >= {GATE_PICK_AT1_MIN:.1f}%`, AND `CIRCE (Trans) <= {GATE_CIRCE_TRANS_MAX:.2f}`. "
        "(`e46_singlevid_relbase_w4` is always evaluated on both benchmarks as the `W=4` horizon control.)"
    )
    lines.append("")
    lines.append("| Model | Pick->A @1 | Trans->B @1 (@5) | Trans `A_leak` | Place->B @1 | `eRank (ph)` | `V-Info` T / P (bits) | `CIRCE` T / P (nHSIC) | `CKA` (within / sameB / ratio) | Gate |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for ref_lbl in ALL_REFS:
        if ref_lbl not in ref_audits:
            continue
        a = ref_audits[ref_lbl]
        x = a["xray"]
        vt, vp = a["vinfo_trans"]["I_V_bits"], a["vinfo_place"]["I_V_bits"]
        ct, cp = a["circe_trans"]["nhsic_rbf"], a["circe_place"]["nhsic_rbf"]
        ck = a["cka"]
        lines.append(
            f"| `{ref_lbl}` (ref) | {x['pick_a_at1']:.2f}% | {x['trans_b_at1']:.2f}% ({x['trans_b_at5']:.2f}%) | "
            f"{x['trans_a_leak']:.2f}% | {x['place_b_at1']:.2f}% | {x['erank_pooled']:.2f} | "
            f"{vt:.3f} / {vp:.3f} | {ct:.4f} / {cp:.4f} | "
            f"{ck['cka_within_place_pick']:.3f} / {ck['cka_sameB_place']:.3f} / {ck['cka_ratio_place_sameB_over_within']:.2f} | ref |"
        )
    for tag, _ in E46_ARMS:
        if tag not in audits_e46:
            continue
        a = audits_e46[tag]
        x = a["xray"]
        vt, vp = a["vinfo_trans"]["I_V_bits"], a["vinfo_place"]["I_V_bits"]
        ct, cp = a["circe_trans"]["nhsic_rbf"], a["circe_place"]["nhsic_rbf"]
        ck = a["cka"]
        g = a["hard_compute_gate"]
        if g["passed"]:
            gate = "PASS (W=4 ctrl)" if g["always_eval_horizon_control"] else "PASS"
        else:
            gate = "CTRL-EVAL (gate fail)" if g["always_eval_horizon_control"] else "FAIL"
        lines.append(
            f"| `{tag}` | {x['pick_a_at1']:.2f}% | {x['trans_b_at1']:.2f}% ({x['trans_b_at5']:.2f}%) | "
            f"{x['trans_a_leak']:.2f}% | {x['place_b_at1']:.2f}% | {x['erank_pooled']:.2f} | "
            f"{vt:.3f} / {vp:.3f} | {ct:.4f} / {cp:.4f} | "
            f"{ck['cka_within_place_pick']:.3f} / {ck['cka_sameB_place']:.3f} / {ck['cka_ratio_place_sameB_over_within']:.2f} | {gate} |"
        )
    lines.append("")

    # Section 2.1: Projected `p` Donor Retrieval Verification (Arms 2 and 3)
    proj_rows = [tag for tag, _ in E46_ARMS if tag in audits_e46 and audits_e46[tag].get("xray_proj_p") is not None]
    if proj_rows:
        lines.append("### 2.1 Throwaway Projector `p = F.normalize(g_phi(z_op))` Retrieval Verification (Arms 2 & 3)")
        lines.append("")
        lines.append("| Arm | Space | Pick->A @1 | Trans->B @1 (@5) | Trans `A_leak` | Place->B @1 | `eRank (ph)` | `eRank (trans)` |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for tag in proj_rows:
            a = audits_e46[tag]
            for lbl, x in (("Exported `z_op` (1536-D)", a["xray"]), ("Projected `p` (256-D, discarded)", a["xray_proj_p"])):
                lines.append(
                    f"| `{tag}` | {lbl} | {x['pick_a_at1']:.2f}% | {x['trans_b_at1']:.2f}% ({x['trans_b_at5']:.2f}%) | "
                    f"{x['trans_a_leak']:.2f}% | {x['place_b_at1']:.2f}% | {x['erank_pooled']:.2f} | {x['erank_trans']:.2f} |"
                )
        lines.append("")

    # Section 3: Closed-Loop Results
    lines.append("## 3. Unified Closed-Loop `S5` Evaluation (`156.1M X_Res_Vis`, `seed=42`)")
    lines.append("")
    lines.append("### 3.1 LIBERO Spatial Combination Unseen-10 (`5% S5 = 369` eps, `N=1,000` `Def+Shf`)")
    lines.append("")
    lines.append("| Model | Val MSE10 (`grip`) | Default (500) | Shifted (500) | Def+Shf Mean | CF (200) | No-Demo (200) | `wp / ng / wb` (/1000) | `mean_max_w` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in ALL_REFS + e46_tags:
        if k not in combo_summary:
            continue
        s = combo_summary[k]
        vm = (
            f"{s['best_val_mse10']:.5f} ({s['best_grip_acc_pct']:.2f}%)"
            if "best_val_mse10" in s and "best_grip_acc_pct" in s
            else "—"
        )
        lines.append(
            f"| `{k}` | {vm} | {_fmt_pct(s.get('default_sr_pct'))} | {_fmt_pct(s.get('shifted_sr_pct'))} | "
            f"{_fmt_pct(s.get('def_shf_mean_pct'))} | {_fmt_pct(s.get('cf_sr_pct'))} | {_fmt_pct(s.get('no_demo_sr_pct'))} | "
            f"{s.get('wp', '—')} / {s.get('ng', '—')} / {s.get('wb', '—')} | {s.get('mean_max_w', '—')} |"
        )
    lines.append("")
    lines.append("*Failure codes*: `wp = grasped_wrong_place_or_drop`, `ng = never_grasped_approach_fail`, `wb = wrong_bowl_grasped`.")
    lines.append("")

    lines.append("### 3.2 LIBERO Goal Chain Long-Horizon (`5% S5 = 700` eps, `N=1,000` `Def+Shf`)")
    lines.append("")
    lines.append("| Model | Val MSE10 (`grip`) | Default (500) | Shifted (500) | Def+Shf Mean | CF DFR (500) | No-Demo (200) | `Step1 Ever / Final` | `s1_timeout / grasp_no_sg / ng` (/1000) | `mean_max_w` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in ALL_REFS + e46_tags:
        if k not in chain_summary:
            continue
        s = chain_summary[k]
        vm = (
            f"{s['best_val_mse10']:.5f} ({s['best_grip_acc_pct']:.2f}%)"
            if "best_val_mse10" in s and "best_grip_acc_pct" in s
            else "—"
        )
        lines.append(
            f"| `{k}` | {vm} | {_fmt_pct(s.get('default_sr_pct'))} | {_fmt_pct(s.get('shifted_sr_pct'))} | "
            f"{_fmt_pct(s.get('def_shf_mean_pct'))} | {_fmt_pct(s.get('cf_dfr_pct'))} | {_fmt_pct(s.get('no_demo_sr_pct'))} | "
            f"{_fmt_pct(s.get('step1_ever_pct'))} / {_fmt_pct(s.get('step1_final_pct'))} | "
            f"{s.get('s1_timeout', '—')} / {s.get('grasp_no_sg', '—')} / {s.get('ng', '—')} | {s.get('mean_max_w', '—')} |"
        )
    lines.append("")

    # Section 3.3: Paired McNemar Tests
    lines.append("### 3.3 Exact Paired Two-Sided McNemar Tests & 95% Bootstrap CIs (`N=1,000` aligned `Def+Shf`, 10,000 resamples)")
    lines.append("")
    lines.append("| Benchmark | Comparison (A vs B) | SR A vs B | Diff (pp) | 95% CI (pp) | `n10 / n01` | Exact McNemar `p` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for bench_lbl, bkey in (("Combination", "combination"), ("Goal Chain", "chain")):
        for comp, r in paired_tests[bkey].items():
            lines.append(
                f"| {bench_lbl} | `{comp}` | {r['a_sr_pct']:.2f}% vs {r['b_sr_pct']:.2f}% | "
                f"{r['diff_pp']:+.2f} | [{r['ci95_lo']:+.2f}, {r['ci95_hi']:+.2f}] | "
                f"{r['n10_a_only']} / {r['n01_b_only']} | {_fmt_p(r['mcnemar_p'])} |"
            )
    lines.append("")

    # Section 4: Factual Summary of Measurements
    lines.append("## 4. Factual Summary of Measurements")
    lines.append("")
    lines.append("All `V-Info` and `CIRCE` within-`B` permutation tests yielded `p = 0.002` (minimum observable value at `n_perm = 500`).")
    lines.append("")
    for idx, (tag, _) in enumerate(E46_ARMS, start=1):
        if tag not in audits_e46:
            continue
        a = audits_e46[tag]
        x = a["xray"]
        g = a["hard_compute_gate"]
        ct = a["circe_trans"]["nhsic_rbf"]
        cp = a["circe_place"]["nhsic_rbf"]
        vt = a["vinfo_trans"]["I_V_bits"]
        vp = a["vinfo_place"]["I_V_bits"]
        ck = a["cka"]
        parts = [
            f"{idx}. **`{tag}`**: exported `z_op` measured `Pick->A@1 = {x['pick_a_at1']:.2f}%`, "
            f"`Trans->B@1/@5 = {x['trans_b_at1']:.2f}% / {x['trans_b_at5']:.2f}%` (`A_leak = {x['trans_a_leak']:.2f}%`), "
            f"`Place->B@1 = {x['place_b_at1']:.2f}%`, `eRank (ph) = {x['erank_pooled']:.2f}`, "
            f"`V-Info = {vt:.3f} / {vp:.3f}` bits, `CIRCE = {ct:.4f} / {cp:.4f}`, "
            f"`CKA ratio = {ck['cka_ratio_place_sameB_over_within']:.2f}`"
        ]
        if a.get("xray_proj_p") is not None:
            xp = a["xray_proj_p"]
            parts.append(
                f" (projected `p`: `Trans->B@1/@5 = {xp['trans_b_at1']:.2f}% / {xp['trans_b_at5']:.2f}%`, "
                f"`A_leak = {xp['trans_a_leak']:.2f}%`, `Place->B@1 = {xp['place_b_at1']:.2f}%`)"
            )
        parts.append(f". Gate result: `{'PASS' if g['passed'] else 'FAIL'}`")
        if g["always_eval_horizon_control"] and not g["passed"]:
            parts.append(" (evaluated unconditionally as `W=4` horizon control)")
        parts.append(".")

        if tag in combo_summary:
            cs = combo_summary[tag]
            p_ci = paired_tests["combination"].get(f"{tag} vs E43-Ctrl-SingleVidCI (W=6)", {})
            p_v1 = paired_tests["combination"].get(f"{tag} vs E42 WholeVid-RelReuse v1 (W=4)", {})
            p_e34 = paired_tests["combination"].get(f"{tag} vs E34-D", {})
            parts.append(
                f" On Combination Unseen-10, SR was `{cs['def_shf_mean_pct']:.2f}%` "
                f"(`{cs['default_sr_pct']:.2f}%` default / `{cs['shifted_sr_pct']:.2f}%` shifted, "
                f"`CF = {_fmt_pct(cs.get('cf_sr_pct'))}`, `no_demo = {_fmt_pct(cs.get('no_demo_sr_pct'))}`, "
                f"`wp/ng = {cs['wp']}/{cs['ng']}`, `mean_max_w = {cs['mean_max_w']}`; "
                f"`{p_e34.get('diff_pp', 0):+.2f} pp` vs `E34-D` `p = {_fmt_p(p_e34.get('mcnemar_p', 1.0))}`, "
                f"`{p_v1.get('diff_pp', 0):+.2f} pp` vs `E42 v1` `p = {_fmt_p(p_v1.get('mcnemar_p', 1.0))}`, "
                f"`{p_ci.get('diff_pp', 0):+.2f} pp` vs `E43-Ctrl-SingleVidCI` `p = {_fmt_p(p_ci.get('mcnemar_p', 1.0))}`)."
            )
        if tag in chain_summary:
            gs = chain_summary[tag]
            p_ci = paired_tests["chain"].get(f"{tag} vs E43-Ctrl-SingleVidCI (W=6)", {})
            p_v1 = paired_tests["chain"].get(f"{tag} vs E42 WholeVid-RelReuse v1 (W=4)", {})
            p_e45 = paired_tests["chain"].get(f"{tag} vs e45_ctrl_e34d_singlevid", {})
            parts.append(
                f" On Goal Chain, SR was `{gs['def_shf_mean_pct']:.2f}%` "
                f"(`{gs['default_sr_pct']:.2f}%` default / `{gs['shifted_sr_pct']:.2f}%` shifted, "
                f"`CF DFR = {_fmt_pct(gs.get('cf_dfr_pct'))}`, `no_demo = {_fmt_pct(gs.get('no_demo_sr_pct'))}`, "
                f"`Step1 Ever = {gs['step1_ever_pct']:.2f}%`, `s1_timeout = {gs['s1_timeout']}`, `mean_max_w = {gs['mean_max_w']}`; "
                f"`{p_v1.get('diff_pp', 0):+.2f} pp` vs `E42 v1` `p = {_fmt_p(p_v1.get('mcnemar_p', 1.0))}`, "
                f"`{p_ci.get('diff_pp', 0):+.2f} pp` vs `E43-Ctrl-SingleVidCI` `p = {_fmt_p(p_ci.get('mcnemar_p', 1.0))}`, "
                f"`{p_e45.get('diff_pp', 0):+.2f} pp` vs `e45_ctrl_e34d_singlevid` `p = {_fmt_p(p_e45.get('mcnemar_p', 1.0))}`)."
            )
        if tag not in combo_summary and tag not in chain_summary and not g["proceed_downstream"]:
            parts.append(" Downstream S5 policy training and evaluation were skipped per the hard compute gate.")
        lines.append("".join(parts))
    lines.append(
        "4. **Cross-arm diagnostic observation (`CIRCE` retention under parameter-free `L_prefix`)**: "
        "Removing direct `InfoNCE` from exported `z_op` via `g_phi` increased exported `eRank (ph)` to `105.91` "
        "(`e46_guillotine_relbase_w4`) and `184.43` (`e46_guillotine_e34d_w4`) while projector `p` achieved "
        "`Trans->B@1/@5 = 15.40% / 37.80%` and `17.40% / 41.40%`, respectively. However, `CIRCE (Trans)` remained "
        "`0.3940–0.4142` across all three arms, including the zero-bank single-video control `e46_singlevid_relbase_w4` "
        "(`CIRCE = 0.3940`, `nhsic_lin = 0.3734`, final `pref = 0.0027`, `anc = 0.0292`), which scored `43.30%` on "
        "Combination (`-6.80 pp` vs `E43-Ctrl-SingleVidCI`, `p = 0.0001`) and `62.00%` on Goal Chain (`-4.60 pp` vs "
        "`E43-Ctrl-SingleVidCI`, `p = 0.0022`). By comparison, both prior models that reduced `CIRCE (Trans)` below `0.32` "
        "— `E43-Ctrl-SingleVidCI` (`0.2699`) and `e45_ctrl_e34d_singlevid` (`0.2681`) — trained with `W=6, H=5` and "
        "included an online rank-256 linear adversarial prefix probe (`0.5 * cos_dir^2 + 0.5 * cos_adv^2`) in `L_prefix` "
        "(`exp/e43/pretrain_wholevid_reuse.py` and `exp/e45_subspace/pretrain_e45.py`), whereas parameter-free identity "
        "`cos(z_op, z_past)^2` alone converged near zero (`0.0023–0.0027`) without lowering linear or RBF-HSIC dependence."
    )
    lines.append("")

    report_path = E46_ROOT / "E46_REPORT.md"
    report_path.write_text("\n".join(lines))
    print(f"Wrote {report_path}", flush=True)


if __name__ == "__main__":
    main()
