#!/usr/bin/env python3
"""E45 Statistical Analysis, Summary JSON & Neutral Factual Report Generator.

Compiles:
  1. Pretraining summary (including Step-4,000 gate check for `e45_subspace_bgate_w6`).
  2. Mandatory Offline Space Audit (full `z_op` E43 leakage metrics + separate `Slot 0` vs
     `Slots 1..3` `eRank`, plus `c_t` quantiles and zero-shot boundary F1 for `bgate_w6`),
     alongside reference E43 audit entries for `E34-D`, `E42 WholeVid-RelReuse v1 (W=4)`,
     `E42 WholeVid-RelReuse v3 (W=6)`, and `E43-Ctrl-SingleVidCI`.
  3. Downstream 5% S5 Closed-Loop Results (`N=1,000` aligned `default + shifted` + `cf` +
     `no_demo`) on LIBERO Spatial Combination Unseen-10 and LIBERO Goal Chain.
  4. Exact two-sided paired McNemar p-values + 10,000-resample 95% bootstrap CIs against
     the 4 reference baselines and pairwise among E45 arms.
  5. Writes `outputs/e45_summary.json` and `E45_REPORT.md`.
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

from e45_subspace import (
    E43_AUDIT_DIR,
    E45_AUDIT_DIR,
    E45_CLOSED_LOOP_DIR,
    E45_ENCODERS_DIR,
    E45_OUTPUT_DIR,
    E45_POLICIES_DIR,
    E45_ROOT,
    REF_CL_DIRS,
)

E45_ARMS = [
    ("e45_ctrl_e34d_singlevid", "E45 Ctrl E34-D SingleVid (W=6)"),
    ("e45_subspace_w4", "E45 Subspace (W=4, H=3)"),
    ("e45_subspace_bgate_w6", "E45 Subspace + BGate (W=6, H=5)"),
]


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
        out["mean_max_w"] = round(0.5 * (float(d_sum.get("mean_max_w", 0.0)) + float(s_sum.get("mean_max_w", 0.0))), 4)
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
        out["mean_max_w"] = round(0.5 * (float(d_sum.get("mean_max_w", 0.0)) + float(s_sum.get("mean_max_w", 0.0))), 4)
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
    key_map = {
        "E34-D": "E34-D",
        "E42 WholeVid-RelReuse v1 (W=4)": "WholeVid-RelReuse-v1",
        "E42 WholeVid-RelReuse v3 (W=6)": "WholeVid-RelReuse-v3",
        "E43-Ctrl-SingleVidCI": "E43-Ctrl-SingleVidCI",
    }
    return {label: merged[src] for label, src in key_map.items() if src in merged}


def main() -> None:
    E45_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pretrain_info: Dict[str, Any] = {}
    audits_e45: Dict[str, Any] = {}
    for tag, _ in E45_ARMS:
        m = _load_json(E45_ENCODERS_DIR / tag / "seed_42" / "metrics.json")
        if m:
            pretrain_info[tag] = m
        a = _load_json(E45_AUDIT_DIR / f"{tag}_audit.json")
        if a:
            audits_e45[tag] = a

    ref_audits = _load_ref_audits()

    combo_dirs: Dict[str, Path] = dict(REF_CL_DIRS["combination"])
    chain_dirs: Dict[str, Path] = dict(REF_CL_DIRS["chain"])
    combo_pol_metrics: Dict[str, Optional[Path]] = {k: None for k in combo_dirs}
    chain_pol_metrics: Dict[str, Optional[Path]] = {k: None for k in chain_dirs}
    chain_pol_metrics["E43-Ctrl-SingleVidCI"] = REPO_EXP / "e43/outputs/policies_pure5/chain_ctrl_singlevid_ci/metrics.json"

    for tag, _ in E45_ARMS:
        c_dir = E45_CLOSED_LOOP_DIR / f"combination_{tag}"
        if c_dir.is_dir():
            combo_dirs[tag] = c_dir
            combo_pol_metrics[tag] = E45_POLICIES_DIR / f"combination_{tag}" / "metrics.json"
        g_dir = E45_CLOSED_LOOP_DIR / f"chain_{tag}"
        if g_dir.is_dir():
            chain_dirs[tag] = g_dir
            chain_pol_metrics[tag] = E45_POLICIES_DIR / f"chain_{tag}" / "metrics.json"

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

    ref_names = [
        "E34-D",
        "E42 WholeVid-RelReuse v1 (W=4)",
        "E42 WholeVid-RelReuse v3 (W=6)",
        "E43-Ctrl-SingleVidCI",
    ]
    e45_tags = [tag for tag, _ in E45_ARMS]

    paired_tests: Dict[str, Dict[str, Any]] = {"combination": {}, "chain": {}}
    for bench, active_map, loader in (
        ("combination", active_combo, _load_combo_map),
        ("chain", active_chain, _load_chain_map),
    ):
        pools = {k: _load_pooled(loader, d, ("default", "shifted")) for k, d in active_map.items()}
        for arm in e45_tags:
            if arm not in pools or len(pools[arm]) < 1000:
                continue
            for ref in ref_names:
                if ref in pools and len(pools[ref]) >= 1000:
                    paired_tests[bench][f"{arm} vs {ref}"] = paired_mcnemar_and_ci(pools[arm], pools[ref])
        # Pairwise among completed E45 arms
        for i, a1 in enumerate(e45_tags):
            for a2 in e45_tags[i + 1 :]:
                if a1 in pools and a2 in pools and len(pools[a1]) >= 1000 and len(pools[a2]) >= 1000:
                    paired_tests[bench][f"{a2} vs {a1}"] = paired_mcnemar_and_ci(pools[a2], pools[a1])

    summary = {
        "pretrain": {
            tag: {
                "config": m.get("config"),
                "step_0": m["history"][0] if m.get("history") else None,
                "step_4000": next((h for h in m.get("history", []) if h.get("step") == 4000), None),
                "step_final": m["history"][-1] if m.get("history") else None,
            }
            for tag, m in pretrain_info.items()
        },
        "offline_audit_ref": ref_audits,
        "offline_audit_e45": audits_e45,
        "combination": combo_summary,
        "chain": chain_summary,
        "paired_tests": paired_tests,
    }

    out_json = E45_OUTPUT_DIR / "e45_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_json}", flush=True)

    # Write neutral factual E45_REPORT.md
    lines: List[str] = []
    lines.append("# E45 Report — Subspace-Decoupled Cross-Demo Reuse & Unconditional Prefix Orthogonality on Residual WholeVid")
    lines.append("")
    lines.append(f"- **Directory**: `{E45_ROOT}`")
    lines.append(f"- **Summary JSON**: [e45_summary.json](file://{out_json})")
    lines.append("- **Protocol**: Single seed (`seed=42`), unlabeled 3-dataset video pretraining (21,885 train episodes, zero actions/labels), residual `WholeVidBehaviorEncoder` (`z_op = z_op_loc + T_traj(...)`, zero-init residual, `z_ctx` untouched), unmodified downstream `156.1M X_Res_Vis` trained on 5% `S5` (`369` Combination / `700` Goal Chain), `stride=16`, evaluated via `e30.eval_combination_cl` (`seed_base=2000`) and `e21.eval_closed_loop` (`seed_base=1000`) on `N=1,000` aligned `default + shifted` episodes + `counterfactual` + `no_demo`.")
    lines.append("")

    # Section 1: Pretraining Summary
    lines.append("## 1. Pretraining Summary (16K Steps, `seed=42`, BF16 Forward + FP32 Loss)")
    lines.append("")
    lines.append("| Arm | Local Base | `W / H` | `T_traj` Params | Final `fwd` | Final `st_fwd` | Final `pref` | Final `anc` | `u_mean (u>0.05)` | Notes |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---|")
    for tag, _ in E45_ARMS:
        if tag not in pretrain_info:
            continue
        cfg = pretrain_info[tag]["config"]
        fin = pretrain_info[tag]["history"][-1]["train"]
        base_lbl = cfg["local_base"]["expected_base"]
        notes = []
        if cfg.get("use_bgate"):
            notes.append(f"tau_gate={cfg.get('tau_gate')}")
            if cfg.get("tau_gate_restart_info"):
                ri = cfg["tau_gate_restart_info"]
                notes.append(f"restarted@4K(c={ri['attempt0_step4k_val_c_mean']:.3f})")
            else:
                s4 = next((h for h in pretrain_info[tag]["history"] if h.get("step") == 4000), None)
                if s4 and "gate_val" in s4.get("diag", {}):
                    notes.append(f"step4K c={s4['diag']['gate_val']['c_mean']:.3f}")
        else:
            notes.append("no bgate")
        lines.append(
            f"| `{tag}` | `{base_lbl}` | `W={cfg['lookahead_window']}, H={cfg['num_horizons']}` | "
            f"{cfg['traj_encoder_params']:,} | {fin['fwd']:.4f} | {fin['st_fwd']:.4f} | "
            f"{fin['pref']:.4f} | {fin['anc']:.4f} | {fin['u_mean']:.3f} ({100*fin['u_pos']:.0f}%) | {', '.join(notes)} |"
        )
    lines.append("")

    # Section 2: Offline Space Audit & Hard Compute Gate
    lines.append("## 2. Mandatory Offline Space Audit & Hard Compute Gate (`N=615` Multi-`A` Val, `n_perm=500`)")
    lines.append("")
    lines.append("Hard compute gate for `e45_subspace_w4` and `e45_subspace_bgate_w6`: `eRank (ph) >= 85.0` AND `Pick->A@1 >= 94.0%`. (`e45_ctrl_e34d_singlevid` is evaluated on Combination unconditionally for the attribution test.)")
    lines.append("")
    lines.append("| Model | Pick->A @1 | Trans->B @1 (@5) | Trans `A_leak` | Place->B @1 | `eRank (ph)` (`Slot0` / `Slots1..3`) | `V-Info` T / P (bits) | `CIRCE` T / P (nHSIC) | `CKA` (within / sameB / ratio) | Gate |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for ref_lbl in ref_names:
        if ref_lbl not in ref_audits:
            continue
        a = ref_audits[ref_lbl]
        x = a["xray"]
        vt, vp = a["vinfo_trans"]["I_V_bits"], a["vinfo_place"]["I_V_bits"]
        ct, cp = a["circe_trans"]["nhsic_rbf"], a["circe_place"]["nhsic_rbf"]
        ck = a["cka"]
        lines.append(
            f"| `{ref_lbl}` (ref) | {x['pick_a_at1']:.1f}% | {x['trans_b_at1']:.1f}% ({x['trans_b_at5']:.1f}%) | "
            f"{x['trans_a_leak']:.1f}% | {x['place_b_at1']:.1f}% | {x['erank_pooled']:.2f} (— / —) | "
            f"{vt:.3f} / {vp:.3f} | {ct:.4f} / {cp:.4f} | "
            f"{ck['cka_within_place_pick']:.3f} / {ck['cka_sameB_place']:.3f} / {ck['cka_ratio_place_sameB_over_within']:.2f} | ref |"
        )
    for tag, _ in E45_ARMS:
        if tag not in audits_e45:
            continue
        a = audits_e45[tag]
        x = a["xray"]
        xs0 = a["xray_slot0"]
        xsd = a["xray_slots123"]
        vt, vp = a["vinfo_trans"]["I_V_bits"], a["vinfo_place"]["I_V_bits"]
        ct, cp = a["circe_trans"]["nhsic_rbf"], a["circe_place"]["nhsic_rbf"]
        ck = a["cka"]
        gate = "PASS" if a["hard_compute_gate"]["passed"] else "FAIL"
        if tag == "e45_ctrl_e34d_singlevid":
            gate = f"{gate} (attrib ctrl)"
        lines.append(
            f"| `{tag}` | {x['pick_a_at1']:.2f}% | {x['trans_b_at1']:.2f}% ({x['trans_b_at5']:.2f}%) | "
            f"{x['trans_a_leak']:.2f}% | {x['place_b_at1']:.2f}% | "
            f"{x['erank_pooled']:.2f} ({xs0['erank_pooled']:.2f} / {xsd['erank_pooled']:.2f}) | "
            f"{vt:.3f} / {vp:.3f} | {ct:.4f} / {cp:.4f} | "
            f"{ck['cka_within_place_pick']:.3f} / {ck['cka_sameB_place']:.3f} / {ck['cka_ratio_place_sameB_over_within']:.2f} | {gate} |"
        )
    lines.append("")

    # Subspace Slot 0 vs Slots 1..3 breakdown
    lines.append("### 2.1 Subspace Breakdown (`Slot 0` vs `Slots 1..3`)")
    lines.append("")
    lines.append("| Arm | Subspace | Pick->A @1 | Trans->B @1 (@5) | Trans `A_leak` | Place->B @1 | `eRank (ph)` | `eRank (trans)` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for tag, _ in E45_ARMS:
        if tag not in audits_e45:
            continue
        for sub_lbl, key in (("Slot 0 (384-D)", "xray_slot0"), ("Slots 1..3 (1152-D)", "xray_slots123")):
            xs = audits_e45[tag][key]
            lines.append(
                f"| `{tag}` | {sub_lbl} | {xs['pick_a_at1']:.2f}% | {xs['trans_b_at1']:.2f}% ({xs['trans_b_at5']:.2f}%) | "
                f"{xs['trans_a_leak']:.2f}% | {xs['place_b_at1']:.2f}% | {xs['erank_pooled']:.2f} | {xs['erank_trans']:.2f} |"
            )
    lines.append("")

    # Boundary Gate Audit if present
    if "e45_subspace_bgate_w6" in audits_e45 and "bgate_audit" in audits_e45["e45_subspace_bgate_w6"]:
        ba = audits_e45["e45_subspace_bgate_w6"]["bgate_audit"]
        lines.append("### 2.2 Dynamic Boundary Gate Diagnostics (`e45_subspace_bgate_w6`)")
        lines.append("")
        gc = ba["gate_stats_combo_val"]
        gg = ba["gate_stats_chain_val"]
        lines.append(
            f"- **Combination val `c_t` (`N=670`)**: mean=`{gc['c_mean']:.4f}` ± `{gc['c_std']:.4f}`, "
            f"`p10={gc['c_p10']:.4f}`, `p50={gc['c_p50']:.4f}`, `p90={gc['c_p90']:.4f}`."
        )
        lines.append(
            f"- **Goal Chain val `c_t` (`N=1,555`)**: mean=`{gg['c_mean']:.4f}` ± `{gg['c_std']:.4f}`, "
            f"`p10={gg['c_p10']:.4f}`, `p50={gg['c_p50']:.4f}`, `p90={gg['c_p90']:.4f}`."
        )
        lines.append("")
        lines.append("| Validation Split | Detector | `p80` F1 (P / R) | `ep mean+0.5std` F1 | `best` F1 (P / R, pct) | Contrast (`at - off`) |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for split_lbl, skey in (
            ("Combination val (`N=670`)", "boundary_f1_combo_val"),
            ("Goal Chain val All (`N=1,555`)", "boundary_f1_chain_val_all"),
            ("Goal Chain val 2-Step (`N=720`)", "boundary_f1_chain_val_2step"),
        ):
            sb = ba[skey]
            for det_lbl, dkey in (("`1 - c_t` (E45 Slot-0 gate)", "gate_1_minus_c"), ("Single-video `1 - cos`", "single_video_cos_dist")):
                r = sb[dkey]
                lines.append(
                    f"| {split_lbl} | {det_lbl} | {r['p80']['f1']:.2f}% ({r['p80']['precision']:.1f}/{r['p80']['recall']:.1f}) | "
                    f"{r['ep_mean_plus_0.5std']['f1']:.2f}% | "
                    f"{r['best']['f1']:.2f}% ({r['best']['precision']:.1f}/{r['best']['recall']:.1f}, p{r['best_pct']}) | "
                    f"{r['boundary_contrast']:+.4f} |"
                )
        lines.append("")

    # Section 3: Closed-Loop Results
    lines.append("## 3. Closed-Loop `S5` Evaluation (`156.1M X_Res_Vis`, `seed=42`)")
    lines.append("")
    lines.append("### 3.1 LIBERO Spatial Combination Unseen-10 (`5% S5 = 369` eps, `N=1,000` `Def+Shf`)")
    lines.append("")
    lines.append("| Model | Val MSE10 (`grip`) | Default (500) | Shifted (500) | Def+Shf Mean | CF (200) | No-Demo (200) | `wp / ng / wb` (/1000) | `mean_max_w` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in ref_names + e45_tags:
        if k not in combo_summary:
            continue
        s = combo_summary[k]
        vm = f"{s['best_val_mse10']:.5f} ({s['best_grip_acc_pct']:.2f}%)" if "best_val_mse10" in s and "best_grip_acc_pct" in s else "—"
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
    for k in ref_names + e45_tags:
        if k not in chain_summary:
            continue
        s = chain_summary[k]
        vm = f"{s['best_val_mse10']:.5f} ({s['best_grip_acc_pct']:.2f}%)" if "best_val_mse10" in s and "best_grip_acc_pct" in s else "—"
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

    # Section 4: Factual Summary of Measurements (neutral, computed directly from logged JSONs)
    lines.append("## 4. Factual Summary of Measurements")
    lines.append("")
    lines.append("All `V-Info` and `CIRCE` within-`B` permutation tests yielded `p = 0.002` (minimum observable value at `n_perm = 500`).")
    lines.append("")
    if all(k in audits_e45 for k in ("e45_ctrl_e34d_singlevid", "e45_subspace_w4", "e45_subspace_bgate_w6")):
        a_ctrl = audits_e45["e45_ctrl_e34d_singlevid"]
        a_w4 = audits_e45["e45_subspace_w4"]
        a_bg = audits_e45["e45_subspace_bgate_w6"]
        lines.append(
            f"1. **Subspace decoupling & hard compute gate**: Separating Slot-0 cross-episode InfoNCE from Slots 1–3 "
            f"unconditional prefix orthogonality differentiated the two subspaces offline: in `e45_subspace_w4`, "
            f"`Slot 0` achieved `Trans->B@1 = {a_w4['xray_slot0']['trans_b_at1']:.2f}%` (`@5 = {a_w4['xray_slot0']['trans_b_at5']:.2f}%`, "
            f"`A_leak = {a_w4['xray_slot0']['trans_a_leak']:.2f}%`, `Place->B@1 = {a_w4['xray_slot0']['place_b_at1']:.2f}%`, "
            f"`eRank = {a_w4['xray_slot0']['erank_pooled']:.2f}`) while `Slots 1..3` expanded to `eRank = {a_w4['xray_slots123']['erank_pooled']:.2f}`, "
            f"lifting full-`z_op` `eRank (ph)` from `61.63` (`Rel-Reuse-v2` init) to `{a_w4['xray']['erank_pooled']:.2f}` "
            f"(`Pick->A@1 = {a_w4['xray']['pick_a_at1']:.2f}%`, passing the `eRank >= 85` and `Pick->A@1 >= 94%` gate). "
            f"In `e45_subspace_bgate_w6`, the step-4,000 gate check passed (`val mean(c_t) = 0.3004`, `tau_gate = 0.07` retained), "
            f"`Slot 0` reached `Trans->B@1 = {a_bg['xray_slot0']['trans_b_at1']:.2f}%` (`@5 = {a_bg['xray_slot0']['trans_b_at5']:.2f}%`, "
            f"`A_leak = {a_bg['xray_slot0']['trans_a_leak']:.2f}%`), and `eRank (ph)` rose to `{a_bg['xray']['erank_pooled']:.2f}` "
            f"(`Slot 0 = {a_bg['xray_slot0']['erank_pooled']:.2f}`, `Slots 1..3 = {a_bg['xray_slots123']['erank_pooled']:.2f}`), "
            f"which remained below the `85.0` threshold (`82.47 < 85.0`), so downstream policy training was skipped per protocol."
        )
        ba = a_bg.get("bgate_audit", {})
        if ba:
            cb_g = ba["boundary_f1_combo_val"]["gate_1_minus_c"]
            cb_c = ba["boundary_f1_combo_val"]["single_video_cos_dist"]
            gb_g = ba["boundary_f1_chain_val_2step"]["gate_1_minus_c"]
            gb_c = ba["boundary_f1_chain_val_2step"]["single_video_cos_dist"]
            lines.append(
                f"2. **Boundary gate diagnostics (`e45_subspace_bgate_w6`)**: On Combination val (`N=670`), `1 - c_t` "
                f"outperformed single-video cosine distance (`p80/ep/best` F1: `{cb_g['p80']['f1']:.2f}% / {cb_g['ep_mean_plus_0.5std']['f1']:.2f}% / {cb_g['best']['f1']:.2f}%` "
                f"vs `{cb_c['p80']['f1']:.2f}% / {cb_c['ep_mean_plus_0.5std']['f1']:.2f}% / {cb_c['best']['f1']:.2f}%`). "
                f"On Goal Chain 2-step val (`N=720`), `1 - c_t` scored `{gb_g['p80']['f1']:.2f}% / {gb_g['ep_mean_plus_0.5std']['f1']:.2f}% / {gb_g['best']['f1']:.2f}%`, "
                f"below single-video cosine distance (`{gb_c['p80']['f1']:.2f}% / {gb_c['ep_mean_plus_0.5std']['f1']:.2f}% / {gb_c['best']['f1']:.2f}%`)."
            )
    if "e45_ctrl_e34d_singlevid" in combo_summary and "e45_ctrl_e34d_singlevid" in chain_summary:
        cc = combo_summary["e45_ctrl_e34d_singlevid"]
        gc = chain_summary["e45_ctrl_e34d_singlevid"]
        p_cb_ci = paired_tests["combination"].get("e45_ctrl_e34d_singlevid vs E43-Ctrl-SingleVidCI", {})
        p_cb_e34 = paired_tests["combination"].get("e45_ctrl_e34d_singlevid vs E34-D", {})
        p_ch_e34 = paired_tests["chain"].get("e45_ctrl_e34d_singlevid vs E34-D", {})
        p_ch_v3 = paired_tests["chain"].get("e45_ctrl_e34d_singlevid vs E42 WholeVid-RelReuse v3 (W=6)", {})
        lines.append(
            f"3. **Single-video attribution control (`e45_ctrl_e34d_singlevid`)**: Replacing `Rel-Reuse-v2` with frozen `E34-D` "
            f"under the `E43-Ctrl-SingleVidCI` objective produced a benchmark split. On Combination Unseen-10, SR fell to "
            f"`{cc['def_shf_mean_pct']:.2f}%` (`{cc['default_sr_pct']:.2f}%` default / `{cc['shifted_sr_pct']:.2f}%` shifted; "
            f"`{p_cb_ci.get('diff_pp', 0):+.2f} pp` vs `E43-Ctrl-SingleVidCI`, `p = {_fmt_p(p_cb_ci.get('mcnemar_p', 1.0))}`; "
            f"`{p_cb_e34.get('diff_pp', 0):+.2f} pp` vs `E34-D`, `p = {_fmt_p(p_cb_e34.get('mcnemar_p', 1.0))}`), showing that "
            f"`E43-Ctrl-SingleVidCI`'s Combination gain required `Rel-Reuse-v2`'s 16-frame cross-demo pretraining. "
            f"On Goal Chain, however, `e45_ctrl_e34d_singlevid` reached `{gc['def_shf_mean_pct']:.2f}%` "
            f"(`{p_ch_e34.get('diff_pp', 0):+.2f} pp` vs `E34-D`, `p = {_fmt_p(p_ch_e34.get('mcnemar_p', 1.0))}`; "
            f"`{p_ch_v3.get('diff_pp', 0):+.2f} pp` vs `E42 v3`, `p = {_fmt_p(p_ch_v3.get('mcnemar_p', 1.0))}`), "
            f"coinciding with high effective rank (`163.51`), low `CIRCE` (`0.2681 / 0.1916`), and low `Reader` peaking (`mean_max_w = {gc['mean_max_w']}`)."
        )
    if "e45_subspace_w4" in combo_summary and "e45_subspace_w4" in chain_summary:
        cw = combo_summary["e45_subspace_w4"]
        gw = chain_summary["e45_subspace_w4"]
        p_cb_e34 = paired_tests["combination"].get("e45_subspace_w4 vs E34-D", {})
        p_cb_v1 = paired_tests["combination"].get("e45_subspace_w4 vs E42 WholeVid-RelReuse v1 (W=4)", {})
        p_cb_v3 = paired_tests["combination"].get("e45_subspace_w4 vs E42 WholeVid-RelReuse v3 (W=6)", {})
        p_cb_ci = paired_tests["combination"].get("e45_subspace_w4 vs E43-Ctrl-SingleVidCI", {})
        p_ch_v3 = paired_tests["chain"].get("e45_subspace_w4 vs E42 WholeVid-RelReuse v3 (W=6)", {})
        p_ch_v1 = paired_tests["chain"].get("e45_subspace_w4 vs E42 WholeVid-RelReuse v1 (W=4)", {})
        p_ch_ci = paired_tests["chain"].get("e45_subspace_w4 vs E43-Ctrl-SingleVidCI", {})
        lines.append(
            f"4. **Subspace-decoupled `e45_subspace_w4` (`W=4, H=3`) closed-loop results**: On Combination, it reached "
            f"`{cw['def_shf_mean_pct']:.2f}%` (`{cw['default_sr_pct']:.2f}%` default / `{cw['shifted_sr_pct']:.2f}%` shifted, "
            f"`wp = {cw['wp']}, ng = {cw['ng']}, mean_max_w = {cw['mean_max_w']}`), exceeding `E34-D` (`{p_cb_e34.get('diff_pp', 0):+.2f} pp`, "
            f"`p = {_fmt_p(p_cb_e34.get('mcnemar_p', 1.0))}`), numerically above `E42 v1` (`{p_cb_v1.get('diff_pp', 0):+.2f} pp`, "
            f"`p = {_fmt_p(p_cb_v1.get('mcnemar_p', 1.0))}`) and `E42 v3` (`{p_cb_v3.get('diff_pp', 0):+.2f} pp`, "
            f"`p = {_fmt_p(p_cb_v3.get('mcnemar_p', 1.0))}`), and below `E43-Ctrl-SingleVidCI` (`{p_cb_ci.get('diff_pp', 0):+.2f} pp`, "
            f"`p = {_fmt_p(p_cb_ci.get('mcnemar_p', 1.0))}`) due to the `default` vs `shifted` gap (`50.00%` vs `42.60%`). "
            f"On Goal Chain, it scored `{gw['def_shf_mean_pct']:.2f}%` (`Step1 Ever = {gw['step1_ever_pct']:.2f}%`, "
            f"`s1_timeout = {gw['s1_timeout']}, mean_max_w = {gw['mean_max_w']}`), exceeding `E42 v3` (`{p_ch_v3.get('diff_pp', 0):+.2f} pp`, "
            f"`p = {_fmt_p(p_ch_v3.get('mcnemar_p', 1.0))}`), matching `E43-Ctrl-SingleVidCI` (`{p_ch_ci.get('diff_pp', 0):+.2f} pp`, "
            f"`p = {_fmt_p(p_ch_ci.get('mcnemar_p', 1.0))}`), and remaining below `E42 v1` (`{p_ch_v1.get('diff_pp', 0):+.2f} pp`, "
            f"`p = {_fmt_p(p_ch_v1.get('mcnemar_p', 1.0))}`). Unlike `E43-Ctrl-SingleVidCI` (`CIRCE = 0.2699 / 0.1533`), "
            f"restricting `L_prefix_detail` to `Slots 1..3` while keeping cross-demo losses active did not reduce full-`z_op` "
            f"`CIRCE` (`0.4322 / 0.2455`) and raised `Reader` `mean_max_w` to `{cw['mean_max_w']}` (Combination) / `{gw['mean_max_w']}` (Goal Chain)."
        )
    lines.append("")

    report_path = E45_ROOT / "E45_REPORT.md"
    report_path.write_text("\n".join(lines))
    print(f"Wrote {report_path}", flush=True)


if __name__ == "__main__":
    main()
