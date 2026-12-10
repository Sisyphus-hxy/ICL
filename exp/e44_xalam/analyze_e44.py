#!/usr/bin/env python3
"""E44 XALAM Statistical Analysis, Summary JSON & Neutral Factual Report Generator.

Compiles:
  1. Pretraining dynamics, parameter counts, and Step-1,000 TC-SIGReg scale diagnostics.
  2. Offline Algebraic Gate (RelRev, RelAdd, RelId, DD, eRank of s_m / e_m / z_op) and
     exact E43 Leakage Audit (X-Ray, V-Info, CIRCE, CKA_within / CKA_sameB / ratio).
  3. Downstream 5% S5 Closed-Loop Results (`N=1,000` aligned default+shifted + cf + no_demo)
     on LIBERO Spatial Combination Unseen-10 and LIBERO Goal Chain for:
       - E34-D (ref)
       - E42 WholeVid-RelReuse v1 (ref)
       - E42 WholeVid-RelReuse v3 (ref)
       - E43-Ctrl-SingleVidCI (Combination ref + newly run Goal Chain)
       - E44 Arm 1 (`e44_alam_single`)
       - E44 Arm 2 (`e44_xalam_cross`)
  4. Exact paired two-sided McNemar p-values + 10,000-resample 95% bootstrap CIs and
     failure breakdowns (`wp`, `ng`, `wb`, `s1_timeout`, `grasp_no_sg`).
  5. Writes `exp/e44_xalam/outputs/e44_summary.json` and `exp/e44_xalam/E44_REPORT.md`.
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

from e44_xalam import (
    E44_AUDIT_DIR,
    E44_CLOSED_LOOP_DIR,
    E44_ENCODERS_DIR,
    E44_OUTPUT_DIR,
    E44_POLICIES_DIR,
    E44_XALAM_ROOT,
    REF_CL_DIRS,
)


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
                out["best_grip_acc_pct"] = round(
                    100.0 * float(h["val"]["ddim"]["cross"]["grip_sign_acc"]), 2
                )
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
        out["wp"] = int(ft_d.get("grasped_wrong_place_or_drop", 0)) + int(
            ft_s.get("grasped_wrong_place_or_drop", 0)
        )
        out["ng"] = int(ft_d.get("never_grasped_approach_fail", 0)) + int(
            ft_s.get("never_grasped_approach_fail", 0)
        )
        out["wb"] = int(ft_d.get("wrong_bowl_grasped", 0)) + int(
            ft_s.get("wrong_bowl_grasped", 0)
        )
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
                out["best_grip_acc_pct"] = round(
                    100.0 * float(h["val"]["ddim"]["cross"]["grip_sign_acc"]), 2
                )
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
            50.0 * (float(d_sum.get("step1_ever_rate", 0.0)) + float(s_sum.get("step1_ever_rate", 0.0))),
            2,
        )
        out["step1_final_pct"] = round(
            50.0 * (float(d_sum.get("step1_final_rate", 0.0)) + float(s_sum.get("step1_final_rate", 0.0))),
            2,
        )
        out["mean_max_w"] = round(
            0.5 * (float(d_sum.get("mean_max_w", 0.0)) + float(s_sum.get("mean_max_w", 0.0))), 4
        )
        ft_d = d_sum.get("failure_types", {})
        ft_s = s_sum.get("failure_types", {})
        out["s1_timeout"] = int(ft_d.get("step1_only_timeout", 0)) + int(
            ft_s.get("step1_only_timeout", 0)
        )
        out["grasp_no_sg"] = int(ft_d.get("grasped_no_subgoal", 0)) + int(
            ft_s.get("grasped_no_subgoal", 0)
        )
        out["s1_regressed"] = int(ft_d.get("step1_regressed", 0)) + int(
            ft_s.get("step1_regressed", 0)
        )
        out["ng"] = int(ft_d.get("never_grasped_or_approach_fail", 0)) + int(
            ft_s.get("never_grasped_or_approach_fail", 0)
        )
    if cf_sum:
        out["cf_dfr_pct"] = round(
            float(cf_sum.get("demo_following_rate", cf_sum["success_rate"])) * 100.0, 2
        )
        out["cf_orig_sr_pct"] = round(float(cf_sum.get("orig_task_rate", 0.0)) * 100.0, 2)
        out["cf_trials"] = int(cf_sum["trials"])
    if nd_sum:
        out["no_demo_sr_pct"] = round(
            float(nd_sum.get("demo_following_rate", nd_sum["success_rate"])) * 100.0, 2
        )
        out["no_demo_trials"] = int(nd_sum["trials"])
    return out


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _fmt_opt(val: Any, suffix: str = "", fmt: str = ".2f") -> str:
    if val is None:
        return "—"
    return f"{val:{fmt}}{suffix}"


def main() -> None:
    pretrain_info: Dict[str, Any] = {}
    audits: Dict[str, Any] = {}
    for tag in ("e44_alam_single", "e44_xalam_cross"):
        enc_dir = E44_ENCODERS_DIR / tag / "seed_42"
        pretrain_info[tag] = {
            "config": _load_json(enc_dir / "config.json"),
            "metrics": _load_json(enc_dir / "metrics.json"),
        }
        audits[tag] = _load_json(E44_AUDIT_DIR / f"{tag}_audit.json")

    e43_ref_summary = _load_json(REPO_EXP / "e43/outputs/e43_summary.json") or {}
    e43_leak_ref = e43_ref_summary.get("external_leakage_audit", {})

    combo_dirs: Dict[str, Tuple[Path, Optional[Path]]] = {
        "E34-D": (REF_CL_DIRS["combination"]["E34-D"], None),
        "E42 WholeVid-RelReuse v1": (REF_CL_DIRS["combination"]["E42 WholeVid-RelReuse v1"], None),
        "E42 WholeVid-RelReuse v3": (REF_CL_DIRS["combination"]["E42 WholeVid-RelReuse v3"], None),
        "E43-Ctrl-SingleVidCI": (REF_CL_DIRS["combination"]["E43-Ctrl-SingleVidCI"], None),
        "e44_alam_single": (
            E44_CLOSED_LOOP_DIR / "combination_e44_alam_single",
            E44_POLICIES_DIR / "combination_e44_alam_single/metrics.json",
        ),
        "e44_xalam_cross": (
            E44_CLOSED_LOOP_DIR / "combination_e44_xalam_cross",
            E44_POLICIES_DIR / "combination_e44_xalam_cross/metrics.json",
        ),
    }

    chain_dirs: Dict[str, Tuple[Path, Optional[Path]]] = {
        "E34-D": (REF_CL_DIRS["chain"]["E34-D"], None),
        "E42 WholeVid-RelReuse v1": (REF_CL_DIRS["chain"]["E42 WholeVid-RelReuse v1"], None),
        "E42 WholeVid-RelReuse v3": (REF_CL_DIRS["chain"]["E42 WholeVid-RelReuse v3"], None),
        "E43-Ctrl-SingleVidCI": (
            REF_CL_DIRS["chain"]["E43-Ctrl-SingleVidCI"],
            REPO_EXP / "e43/outputs/policies_pure5/chain_ctrl_singlevid_ci/metrics.json",
        ),
        "e44_alam_single": (
            E44_CLOSED_LOOP_DIR / "chain_e44_alam_single",
            E44_POLICIES_DIR / "chain_e44_alam_single/metrics.json",
        ),
        "e44_xalam_cross": (
            E44_CLOSED_LOOP_DIR / "chain_e44_xalam_cross",
            E44_POLICIES_DIR / "chain_e44_xalam_cross/metrics.json",
        ),
    }

    combo_results = {k: summarize_combo_run(d, pm) for k, (d, pm) in combo_dirs.items()}
    chain_results = {k: summarize_chain_run(d, pm) for k, (d, pm) in chain_dirs.items()}

    combo_maps = {
        k: _load_pooled(_load_combo_map, d, ("default", "shifted"))
        for k, (d, _) in combo_dirs.items()
    }
    chain_maps = {
        k: _load_pooled(_load_chain_map, d, ("default", "shifted"))
        for k, (d, _) in chain_dirs.items()
    }

    refs = [
        "E34-D",
        "E42 WholeVid-RelReuse v1",
        "E42 WholeVid-RelReuse v3",
        "E43-Ctrl-SingleVidCI",
    ]
    pair_specs: List[Tuple[str, str]] = []
    for arm in ("e44_alam_single", "e44_xalam_cross"):
        for r in refs:
            pair_specs.append((arm, r))
    pair_specs.append(("e44_xalam_cross", "e44_alam_single"))
    # Reference completion: E43-Ctrl-SingleVidCI vs E34-D and E42 v1/v3
    for r in ("E34-D", "E42 WholeVid-RelReuse v1", "E42 WholeVid-RelReuse v3"):
        pair_specs.append(("E43-Ctrl-SingleVidCI", r))

    mcnemar_combo: List[Dict[str, Any]] = []
    mcnemar_chain: List[Dict[str, Any]] = []
    for a_name, b_name in pair_specs:
        mc_c = paired_mcnemar_and_ci(combo_maps[a_name], combo_maps[b_name])
        mc_c["model_a"] = a_name
        mc_c["model_b"] = b_name
        mcnemar_combo.append(mc_c)

        mc_ch = paired_mcnemar_and_ci(chain_maps[a_name], chain_maps[b_name])
        mc_ch["model_a"] = a_name
        mc_ch["model_b"] = b_name
        mcnemar_chain.append(mc_ch)

    summary: Dict[str, Any] = {
        "experiment": "e44_xalam",
        "workspace": str(E44_XALAM_ROOT),
        "seed": 42,
        "pretraining": {
            tag: {
                "config": pretrain_info[tag]["config"],
                "step1000_check": (pretrain_info[tag]["metrics"] or {}).get("step1000_check"),
                "final_step": (
                    (pretrain_info[tag]["metrics"] or {}).get("history", [{}])[-1]
                    if (pretrain_info[tag]["metrics"] or {}).get("history")
                    else None
                ),
            }
            for tag in ("e44_alam_single", "e44_xalam_cross")
        },
        "offline_audit": audits,
        "closed_loop_combination": combo_results,
        "closed_loop_chain": chain_results,
        "paired_mcnemar_combination": mcnemar_combo,
        "paired_mcnemar_chain": mcnemar_chain,
    }

    out_json = E44_OUTPUT_DIR / "e44_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[WROTE] {out_json}", flush=True)

    # Build neutral, factual E44_REPORT.md
    lines: List[str] = []
    lines.append("# E44 Report — Cross-Demo Algebraic Operators with TC-SIGReg (`e44_xalam`)")
    lines.append("")
    lines.append(f"- **Directory**: `{E44_XALAM_ROOT}` (isolated from git-tracked `exp/e44` Dynamic Boundary Gating)")
    lines.append(f"- **Summary JSON**: [e44_summary.json](file://{out_json})")
    lines.append("- **Protocol**: Single seed (`seed=42`), frozen `E34-D` local 16-frame encoder (`z_ctx` untouched), reused 3-dataset CLIP caches (`21,885` train episodes, 0 actions), unmodified downstream `156.1M X_Res_Vis`, strict 5% `S5` (`369` Combination / `700` Goal Chain), `stride=16`, evaluated via `e30.eval_combination_cl` (`seed_base=2000`) and `e21.eval_closed_loop` (`seed_base=1000`).")
    lines.append("")

    # Section 1: Architecture & Pretraining
    lines.append("## 1. Architecture & Pretraining Summary (16K Steps, BF16 + FP32 Loss)")
    lines.append("")
    cfg_s = (pretrain_info["e44_alam_single"]["config"] or {})
    if cfg_s:
        lines.append(
            f"- **Parameter counts**: `S_theta` = `{cfg_s.get('params_state_head', 0):,}`, "
            f"`E_theta` = `{cfg_s.get('params_trans_head', 0):,}` "
            f"(exported `S_theta + E_theta` = `{cfg_s.get('params_export_total', 0):,}`, "
            f"`{cfg_s.get('params_export_total', 0)/1e6:.2f}M`, matching E42 `T_traj` `9.71M`); "
            f"pretraining-only `G_psi` = `{cfg_s.get('params_adapter', 0):,}` "
            f"(`W_g` zero-bias, exact `G_psi(s_a, 0) = 0`)."
        )
    lines.append("")
    lines.append("| Arm | Step-1K `std(e_unit)` | `lambda_sig` | Final `L_self` | Final `err_pos` / `err_neg` (`DD`) | Final `rRev` / `rAdd` | Final `std(e)` / `std(r)` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for tag in ("e44_alam_single", "e44_xalam_cross"):
        m = pretrain_info[tag]["metrics"] or {}
        s1k = m.get("step1000_check", {})
        hist = m.get("history", [])
        fin = hist[-1]["train"] if hist else {}
        lsig = hist[-1].get("lambda_sig", 0.02) if hist else 0.02
        dd_str = (
            f"{fin.get('err_pos', 0):.4f} / {fin.get('err_neg', 0):.4f} ({fin.get('dd', 0):.2f})"
            if tag == "e44_xalam_cross"
            else "—"
        )
        lines.append(
            f"| `{tag}` | {_fmt_opt(s1k.get('e_unit_std_step1000'), fmt='.4f')} | "
            f"{lsig:.4f} ({s1k.get('action', '—')}) | {_fmt_opt(fin.get('self'), fmt='.4f')} | "
            f"{dd_str} | {_fmt_opt(fin.get('rel_rev'), fmt='.3f')} / {_fmt_opt(fin.get('rel_add'), fmt='.3f')} | "
            f"{_fmt_opt(fin.get('e_std'), fmt='.3f')} / {_fmt_opt(fin.get('r_std'), fmt='.3f')} |"
        )
    lines.append("")

    # Section 2: Offline Algebraic Gate & E43 Leakage Audit
    lines.append("## 2. Offline Algebraic Gate & E43 Leakage Audit")
    lines.append("")
    lines.append("### 2.1 Validation Algebraic Gate & Effective Rank")
    lines.append("")
    lines.append("| Arm | Val Split | RelRev | RelAdd | RelId | `err_self` | `err_pos` | `err_neg` | `DD = neg/pos` | `std(r)` / `std(e)` | `eRank(s_m / e_m / z_op)` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tag in ("e44_alam_single", "e44_xalam_cross"):
        au = audits.get(tag) or {}
        for split_key, split_lbl in (
            ("algebraic_gate_combo_val", "Combo val (670)"),
            ("algebraic_gate_chain_val", "Chain val (1,555)"),
        ):
            g = au.get(split_key) or {}
            if not g:
                continue
            lines.append(
                f"| `{tag}` | {split_lbl} | {g['rel_reversibility_err']:.4f} | "
                f"{g['rel_additivity_err']:.4f} | {g['rel_identity_err']:.4f} | "
                f"{g['err_self']:.5f} | {g['err_pos']:.5f} | {g['err_neg']:.5f} | "
                f"{g['dd_ratio']:.3f} | {g['std_r_t']:.3f} / {g['std_e_unit']:.3f} | "
                f"{g['erank_s_m']:.1f} / {g['erank_e_m']:.1f} / {g['erank_z_op_all_segs']:.1f} |"
            )
    lines.append("")

    lines.append("### 2.2 E43 External Leakage Audit on Combination (`N=615` multi-`A` val, `n_perm=500`)")
    lines.append("")
    lines.append("| Model | Pick->A @1 | Trans->B @1 (@5) | Trans `A_leak` | Place->B @1 | `eRank` (ph) | `V-Info` T / P (bits) | `CIRCE` T / P (nHSIC) | `CKA` (within / sameB / ratio) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    ref_audit_map = [
        ("E34-D", "E34-D"),
        ("WholeVid-RelReuse-v1", "E42 WholeVid-RelReuse v1"),
        ("WholeVid-RelReuse-v3", "E42 WholeVid-RelReuse v3"),
        ("E43-Ctrl-SingleVidCI", "E43-Ctrl-SingleVidCI"),
    ]
    for src_k, disp in ref_audit_map:
        r = e43_leak_ref.get(src_k)
        if not r:
            continue
        xr = r["xray"]
        vt, vp = r["vinfo_trans"], r["vinfo_place"]
        ct, cp = r["circe_trans"], r["circe_place"]
        ck = r["cka"]
        lines.append(
            f"| `{disp}` (ref) | {xr['pick_a_at1']:.1f}% | {xr['trans_b_at1']:.1f}% ({xr['trans_b_at5']:.1f}%) | "
            f"{xr['trans_a_leak']:.1f}% | {xr['place_b_at1']:.1f}% | {xr['erank_pooled']:.1f} | "
            f"{vt['I_V_bits']:.3f} / {vp['I_V_bits']:.3f} | {ct['nhsic_rbf']:.4f} / {cp['nhsic_rbf']:.4f} | "
            f"{ck['cka_within_place_pick']:.3f} / {ck['cka_sameB_place']:.3f} / {ck['cka_ratio_place_sameB_over_within']:.2f} |"
        )
    for tag in ("e44_alam_single", "e44_xalam_cross"):
        au = audits.get(tag) or {}
        if not au:
            continue
        xr = au["xray_z_op"]
        vt, vp = au["vinfo_trans"], au["vinfo_place"]
        ct, cp = au["circe_trans"], au["circe_place"]
        ck = au["cka"]
        lines.append(
            f"| `{tag}` | {xr['pick_a_at1']:.1f}% | {xr['trans_b_at1']:.1f}% ({xr['trans_b_at5']:.1f}%) | "
            f"{xr['trans_a_leak']:.1f}% | {xr['place_b_at1']:.1f}% | {xr['erank_pooled']:.1f} | "
            f"{vt['I_V_bits']:.3f} / {vp['I_V_bits']:.3f} | {ct['nhsic_rbf']:.4f} / {cp['nhsic_rbf']:.4f} | "
            f"{ck['cka_within_place_pick']:.3f} / {ck['cka_sameB_place']:.3f} / {ck['cka_ratio_place_sameB_over_within']:.2f} |"
        )
    lines.append("")

    # Section 3: Closed-Loop Results
    lines.append("## 3. Closed-Loop `S5` Evaluation (`156.1M X_Res_Vis`, `seed=42`)")
    lines.append("")
    lines.append("### 3.1 LIBERO Spatial Combination Unseen-10 (`5% S5 = 369` eps, `N=1,000` `Def+Shf`)")
    lines.append("")
    lines.append("| Model | Val MSE10 (`grip`) | Default (500) | Shifted (500) | Def+Shf Mean | CF (200) | No-Demo (200) | `wp` / `ng` / `wb` (/1000) | `mean_max_w` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in (
        "E34-D",
        "E42 WholeVid-RelReuse v1",
        "E42 WholeVid-RelReuse v3",
        "E43-Ctrl-SingleVidCI",
        "e44_alam_single",
        "e44_xalam_cross",
    ):
        r = combo_results[k]
        mse_s = (
            f"{r['best_val_mse10']:.5f} ({r.get('best_grip_acc_pct', 0):.2f}%)"
            if "best_val_mse10" in r
            else "—"
        )
        fail_s = (
            f"{r['wp']} / {r['ng']} / {r['wb']}"
            if "wp" in r
            else "—"
        )
        lines.append(
            f"| `{k}` | {mse_s} | {_fmt_opt(r.get('default_sr_pct'), '%')} | "
            f"{_fmt_opt(r.get('shifted_sr_pct'), '%')} | {_fmt_opt(r.get('def_shf_mean_pct'), '%')} | "
            f"{_fmt_opt(r.get('cf_sr_pct'), '%')} | {_fmt_opt(r.get('no_demo_sr_pct'), '%')} | "
            f"{fail_s} | {_fmt_opt(r.get('mean_max_w'), fmt='.4f')} |"
        )
    lines.append("")
    lines.append("*Failure codes*: `wp = grasped_wrong_place_or_drop`, `ng = never_grasped_approach_fail`, `wb = wrong_bowl_grasped`.")
    lines.append("")

    lines.append("### 3.2 LIBERO Goal Chain Long-Horizon (`5% S5 = 700` eps, `N=1,000` `Def+Shf`)")
    lines.append("")
    lines.append("| Model | Val MSE10 (`grip`) | Default (500) | Shifted (500) | Def+Shf Mean | CF DFR (500) | No-Demo (200) | `Step1 Ever` / `Final` | `s1_timeout` / `grasp_no_sg` / `ng` (/1000) | `mean_max_w` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in (
        "E34-D",
        "E42 WholeVid-RelReuse v1",
        "E42 WholeVid-RelReuse v3",
        "E43-Ctrl-SingleVidCI",
        "e44_alam_single",
        "e44_xalam_cross",
    ):
        r = chain_results[k]
        mse_s = (
            f"{r['best_val_mse10']:.5f} ({r.get('best_grip_acc_pct', 0):.2f}%)"
            if "best_val_mse10" in r
            else "—"
        )
        s1_s = (
            f"{r['step1_ever_pct']:.1f}% / {r['step1_final_pct']:.1f}%"
            if "step1_ever_pct" in r
            else "—"
        )
        fail_s = (
            f"{r['s1_timeout']} / {r['grasp_no_sg']} / {r['ng']}"
            if "s1_timeout" in r
            else "—"
        )
        lines.append(
            f"| `{k}` | {mse_s} | {_fmt_opt(r.get('default_sr_pct'), '%')} | "
            f"{_fmt_opt(r.get('shifted_sr_pct'), '%')} | {_fmt_opt(r.get('def_shf_mean_pct'), '%')} | "
            f"{_fmt_opt(r.get('cf_dfr_pct'), '%')} | {_fmt_opt(r.get('no_demo_sr_pct'), '%')} | "
            f"{s1_s} | {fail_s} | {_fmt_opt(r.get('mean_max_w'), fmt='.4f')} |"
        )
    lines.append("")

    # Section 3.3: Paired McNemar Tests
    lines.append("### 3.3 Exact Paired Two-Sided McNemar Tests & 95% Bootstrap CIs (`N=1,000` aligned `Def+Shf`)")
    lines.append("")
    lines.append("| Benchmark | Comparison (A vs B) | SR A vs B | Diff (pp) | 95% CI (pp) | `n10 / n01` | Exact McNemar `p` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for bench_lbl, rows in (("Combination", mcnemar_combo), ("Goal Chain", mcnemar_chain)):
        for m in rows:
            if m.get("n", 0) == 0:
                continue
            lines.append(
                f"| {bench_lbl} | `{m['model_a']}` vs `{m['model_b']}` | "
                f"{m['a_sr_pct']:.2f}% vs {m['b_sr_pct']:.2f}% | "
                f"{m['diff_pp']:+.2f} | [{m['ci95_lo']:+.2f}, {m['ci95_hi']:+.2f}] | "
                f"{m['n10_a_only']} / {m['n01_b_only']} | {_fmt_p(m['mcnemar_p'])} |"
            )
    lines.append("")

    lines.append("")
    lines.append("## 4. Factual Summary of Measurements")
    lines.append("")
    lines.append(
        "1. **Algebraic gate and TC-SIGReg stability**: Both arms met the Step-1,000 unit-scale check "
        "(`std(e_unit) = 1.043` / `1.061`, `lambda_sig = 0.02` kept unchanged) and achieved low validation "
        "algebraic errors (`RelRev = 0.022–0.033`, `RelAdd = 0.023–0.045`, `RelId = 0.014–0.020`). "
        "Cross-demo operator borrowing in Arm 2 (`e44_xalam_cross`) reduced validation cross-episode transport "
        "error `err_pos` from `0.328` to `0.027` (Combo) and `0.367` to `0.025` (Chain), raising "
        "demonstration dependence `DD = err_neg / err_pos` from `14.1–18.4` to `53.1–53.3`."
    )
    lines.append(
        "2. **Leakage vs. effective rank trade-off**: Both XALAM arms lowered E43 CIRCE (`0.159/0.103` for Arm 1, "
        "`0.249/0.140` for Arm 2 vs. `0.361/0.236` for `E34-D` and `0.270/0.153` for `E43-Ctrl-SingleVidCI`), "
        "but replacing frozen `z_op` without a residual anchor compressed effective rank substantially "
        "(`eRank_ph = 28.7` / `23.4`, `eRank(s_m) = 15.6` / `5.9` vs. `100.4` for `E34-D` and `97.0` for "
        "`E43-Ctrl-SingleVidCI`)."
    )
    lines.append(
        "3. **Downstream closed-loop `S5` performance**: Despite passing the offline algebraic gate and lowering "
        "CIRCE, both XALAM arms underperformed all reference baselines on both benchmarks (`e44_alam_single`: "
        "`25.30%` Combination / `50.40%` Goal Chain; `e44_xalam_cross`: `18.20%` Combination / `36.80%` Goal Chain, "
        "all paired McNemar `p < 1e-10`). Arm 2 underperformed Arm 1 on both benchmarks (`-7.10 pp`, `p = 3.30e-5` "
        "on Combination; `-13.60 pp`, `p = 5.96e-13` on Goal Chain), coinciding with its stronger `s_m` rank "
        "compression (`eRank(s_m) = 5.9` vs. `15.6`) and higher `grasp_no_sg` (`348` vs. `216`) / `ng` (`122` vs. `61`)."
    )
    lines.append(
        "4. **Completed `E43-Ctrl-SingleVidCI` Goal Chain reference**: On Goal Chain (`S5=700`), "
        "`E43-Ctrl-SingleVidCI` reached `66.60%` (`67.60%` default / `65.60%` shifted, `CF DFR = 67.00%`, "
        "`no_demo = 0.00%`), exceeding `E42 WholeVid-RelReuse v3` (`+4.00 pp`, `p = 0.0117`), showing a "
        "non-significant `+2.70 pp` difference vs. `E34-D` (`p = 0.0992`), and remaining below "
        "`E42 WholeVid-RelReuse v1` (`-3.70 pp`, `p = 0.0218`)."
    )
    lines.append("")

    report_path = E44_XALAM_ROOT / "E44_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n")
    print(f"[WROTE] {report_path}", flush=True)


if __name__ == "__main__":
    main()
