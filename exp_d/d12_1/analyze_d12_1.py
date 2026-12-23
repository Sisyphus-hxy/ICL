#!/usr/bin/env python3
"""D12.1 Phase 4 — Complete 2x2 Causal Decomposition, Statistical Tests & CSV Table Export.

Computes exact paired episode-level tests across Arms A/B/C/D (N=1,000 identical episodes
per benchmark, seed=42):
  - C - A : Reuse pretraining gain WITHOUT export gate
  - D - B : Reuse pretraining gain WITH identical export gate (PRIMARY metric)
  - B - A : Export gate gain on LAM_Base
  - D - C : Export gate gain on D3-CellReuse
  - Interaction = (D - C) - (B - A) : Synergy between Reuse pretraining and export gating

Reports:
  - Paired Bootstrap 95% CI (10,000 resamples) for every contrast & interaction
  - Exact two-sided McNemar test for C-A, D-B, B-A, D-C + BH-FDR q-values
  - Paired sign-flip randomization/permutation test (50,000 perms) for Interaction
  - Combo BiB/Non-BiB, wb/wp/ng, post-grasp CSR, CF, NoDemo
  - Chain Step1, Step2|Step1, paired `both_step1` selection-bias decomp, CF DFR, CF Orig, NoDemo
  - Unified summary CSVs under `outputs/tables/` and JSON under `outputs/d12_1_summary.json`
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d12.stats_utils import (
    benjamini_hochberg,
    chain_both_step1_decomp,
    load_eval_run,
    paired_episode_test,
)
from exp_d.d12_1 import (
    ARMS_ORDER,
    ARM_SPECS,
    BENCHMARKS,
    D12_1_DIAG_DIR,
    D12_1_OUTPUT_DIR,
    D12_1_PHASE0_DIR,
    D12_1_TABLES_DIR,
    ensure_dirs,
)


def interaction_test(
    y_a: np.ndarray,
    y_b: np.ndarray,
    y_c: np.ndarray,
    y_d: np.ndarray,
    *,
    n_boot: int = 10000,
    n_perm: int = 50000,
    seed: int = 12142,
) -> Dict[str, Any]:
    """Paired Bootstrap 95% CI + paired sign-flip permutation test for (D-C) - (B-A)."""
    ya = np.asarray(y_a, dtype=np.float64)
    yb = np.asarray(y_b, dtype=np.float64)
    yc = np.asarray(y_c, dtype=np.float64)
    yd = np.asarray(y_d, dtype=np.float64)
    assert len(ya) == len(yb) == len(yc) == len(yd)
    n = len(ya)
    d = (yd - yc) - (yb - ya)
    obs_pp = float(d.mean() * 100.0)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_pp = d[idx].mean(axis=1) * 100.0
    ci95 = [round(float(np.percentile(boot_pp, 2.5)), 2), round(float(np.percentile(boot_pp, 97.5)), 2)]

    # Exact paired sign-flip permutation test (vectorized in chunks to keep RAM tiny)
    abs_obs = abs(obs_pp)
    exceed = 0
    batch = 5000
    done = 0
    while done < n_perm:
        b = min(batch, n_perm - done)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(b, n))
        perm_pp = (signs @ d) / float(n) * 100.0
        exceed += int(np.sum(np.abs(perm_pp) >= abs_obs - 1e-12))
        done += b
    p_perm = float((1 + exceed) / (1 + n_perm))

    nonzero_d = int(np.sum(d != 0.0))
    return {
        "n": int(n),
        "n_nonzero_diff": nonzero_d,
        "d_minus_c_pp": round(float((yd.mean() - yc.mean()) * 100.0), 2),
        "b_minus_a_pp": round(float((yb.mean() - ya.mean()) * 100.0), 2),
        "interaction_pp": round(obs_pp, 2),
        "ci95_pp": ci95,
        "perm_p": round(p_perm, 6),
        "n_perm": int(n_perm),
        "n_boot": int(n_boot),
    }


def _write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    fieldnames: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _strip_vec(r: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in r.items() if k not in ("succ_vec", "step1_vec", "ftype_list", "task_list", "is_bib", "is_def")}


def _assert_pairing(runs: Dict[str, Dict[str, Any]], bm: str) -> None:
    ref = runs[ARMS_ORDER[0]]
    for ak in ARMS_ORDER[1:]:
        assert runs[ak]["task_list"] == ref["task_list"], f"Task pairing mismatch for {ak} on {bm}!"
        assert np.array_equal(runs[ak]["is_def"], ref["is_def"]), f"Proto pairing mismatch for {ak} on {bm}!"


def main() -> None:
    ensure_dirs()
    summary: Dict[str, Any] = {"closed_loop": {}, "causal_contrasts": {}, "both_step1": {}, "diagnostics": {}}

    # 1. Load & verify all 8 closed-loop evals (4 arms x 2 benchmarks)
    cl_rows: List[Dict[str, Any]] = []
    contrast_rows: List[Dict[str, Any]] = []
    all_runs: Dict[str, Dict[str, Dict[str, Any]]] = {}

    pvals_for_bh: List[float] = []
    bh_refs: List[tuple] = []

    for bm in BENCHMARKS:
        bm_runs: Dict[str, Dict[str, Any]] = {}
        for ak in ARMS_ORDER:
            ed = Path(ARM_SPECS[ak]["eval"][bm])
            r = load_eval_run(ed, bm)
            if r is None:
                raise FileNotFoundError(f"Missing closed-loop eval for {ak}/{bm}: {ed}")
            bm_runs[ak] = r
        _assert_pairing(bm_runs, bm)
        all_runs[bm] = bm_runs

        summary["closed_loop"][bm] = {ak: _strip_vec(bm_runs[ak]) for ak in ARMS_ORDER}
        for ak in ARMS_ORDER:
            r = bm_runs[ak]
            row = {
                "benchmark": bm,
                "arm": ARM_SPECS[ak]["arm"],
                "key": ak,
                "encoder": ARM_SPECS[ak]["encoder_name"],
                "gate": "On" if ARM_SPECS[ak]["gate_on"] else "Off",
                "sr_pct": r["sr_pct"],
                "default_sr_pct": r["default_sr_pct"],
                "shifted_sr_pct": r["shifted_sr_pct"],
                "no_demo_sr_pct": r["no_demo_sr_pct"],
            }
            if bm == "combination":
                row.update({
                    "bib_sr_pct": r["bib_sr_pct"],
                    "nonbib_sr_pct": r["nonbib_sr_pct"],
                    "clean_grasp_pct": r["clean_grasp_pct"],
                    "post_grasp_csr_pct": r["post_grasp_csr_pct"],
                    "wb": r["wb"],
                    "wp": r["wp"],
                    "ng": r["ng"],
                    "cf_sr_pct": r["cf_sr_pct"],
                })
            else:
                row.update({
                    "step1_ever_pct": r["step1_ever_pct"],
                    "s2_given_s1_pct": r["s2_given_s1_pct"],
                    "s1_to": r["s1_to"],
                    "s1_reg": r["s1_reg"],
                    "grasp_no_sg": r["grasp_no_sg"],
                    "ng": r["ng"],
                    "cf_dfr_pct": r["cf_dfr_pct"],
                    "cf_orig_sr_pct": r["cf_orig_sr_pct"],
                })
            cl_rows.append(row)

        # Causal contrasts
        ya = bm_runs["lam_base"]["succ_vec"]
        yb = bm_runs["arm_b_lam_gated"]["succ_vec"]
        yc = bm_runs["arm_c_d3_ungated"]["succ_vec"]
        yd = bm_runs["d3_cell_reuse"]["succ_vec"]

        pairs = [
            ("C_minus_A", "Reuse w/o Gate (C - A)", yc, ya, 12110),
            ("D_minus_B", "Reuse w/ Gate (D - B) [PRIMARY]", yd, yb, 12120),
            ("B_minus_A", "Gate on LAM (B - A)", yb, ya, 12130),
            ("D_minus_C", "Gate on D3 (D - C)", yd, yc, 12140),
        ]
        bm_c: Dict[str, Any] = {}
        for ck, desc, v1, v2, sd in pairs:
            t = paired_episode_test(v1, v2, n_boot=10000, seed=sd)
            t["desc"] = desc
            bm_c[ck] = t
            pvals_for_bh.append(t["mcnemar_p"])
            bh_refs.append((bm, ck))
            contrast_rows.append({
                "benchmark": bm,
                "contrast": ck,
                "desc": desc,
                "a_pct": t["a_pct"],
                "b_pct": t["b_pct"],
                "diff_pp": t["diff_pp"],
                "ci95_lo": t["ci95_pp"][0],
                "ci95_hi": t["ci95_pp"][1],
                "n10": t["n10"],
                "n01": t["n01"],
                "p_value": t["mcnemar_p"],
                "test": "exact_mcnemar",
            })

        it = interaction_test(ya, yb, yc, yd, n_boot=10000, n_perm=50000, seed=12150)
        bm_c["Interaction"] = it
        contrast_rows.append({
            "benchmark": bm,
            "contrast": "Interaction",
            "desc": "(D - C) - (B - A)",
            "a_pct": it["d_minus_c_pp"],
            "b_pct": it["b_minus_a_pp"],
            "diff_pp": it["interaction_pp"],
            "ci95_lo": it["ci95_pp"][0],
            "ci95_hi": it["ci95_pp"][1],
            "n10": it["n_nonzero_diff"],
            "n01": 0,
            "p_value": it["perm_p"],
            "test": "sign_flip_perm_50k",
        })
        summary["causal_contrasts"][bm] = bm_c

        if bm == "chain":
            summary["both_step1"] = {
                "C_vs_A": chain_both_step1_decomp(bm_runs["lam_base"], bm_runs["arm_c_d3_ungated"]),
                "D_vs_B": chain_both_step1_decomp(bm_runs["arm_b_lam_gated"], bm_runs["d3_cell_reuse"]),
                "B_vs_A": chain_both_step1_decomp(bm_runs["lam_base"], bm_runs["arm_b_lam_gated"]),
                "D_vs_C": chain_both_step1_decomp(bm_runs["arm_c_d3_ungated"], bm_runs["d3_cell_reuse"]),
            }

    # BH-FDR over the 8 pairwise McNemar contrasts
    qvals = benjamini_hochberg(pvals_for_bh)
    for (bm, ck), qv in zip(bh_refs, qvals):
        summary["causal_contrasts"][bm][ck]["bh_q"] = qv
        for row in contrast_rows:
            if row["benchmark"] == bm and row["contrast"] == ck:
                row["bh_q"] = qv

    _write_csv(cl_rows, D12_1_TABLES_DIR / "closed_loop_4arm.csv")
    _write_csv(contrast_rows, D12_1_TABLES_DIR / "causal_contrasts.csv")

    # Combo subgroup contrasts (BiB & Non-BiB)
    combo_sub_rows = []
    cr = all_runs["combination"]
    for sub_name, mask in (("BiB_300", cr["lam_base"]["is_bib"]), ("NonBiB_700", ~cr["lam_base"]["is_bib"])):
        ya, yb, yc, yd = (cr[k]["succ_vec"][mask] for k in ARMS_ORDER)
        for ck, v1, v2 in (("C-A", yc, ya), ("D-B", yd, yb), ("B-A", yb, ya), ("D-C", yd, yc)):
            t = paired_episode_test(v1, v2, n_boot=10000, seed=12200)
            combo_sub_rows.append({
                "subset": sub_name, "contrast": ck,
                "a_pct": t["a_pct"], "b_pct": t["b_pct"], "diff_pp": t["diff_pp"],
                "ci95_lo": t["ci95_pp"][0], "ci95_hi": t["ci95_pp"][1], "mcnemar_p": t["mcnemar_p"],
            })
        it = interaction_test(ya, yb, yc, yd, n_boot=10000, n_perm=50000, seed=12250)
        combo_sub_rows.append({
            "subset": sub_name, "contrast": "Interaction",
            "a_pct": it["d_minus_c_pp"], "b_pct": it["b_minus_a_pp"], "diff_pp": it["interaction_pp"],
            "ci95_lo": it["ci95_pp"][0], "ci95_hi": it["ci95_pp"][1], "mcnemar_p": it["perm_p"],
        })
    _write_csv(combo_sub_rows, D12_1_TABLES_DIR / "combo_subgroup_contrasts.csv")
    summary["combo_subgroup_contrasts"] = combo_sub_rows

    # 2. Load diagnostics (if present) and export tidy CSV tables
    p_repr = D12_1_DIAG_DIR / "repr_stats" / "repr_stats_4arm.json"
    if p_repr.is_file():
        d_repr = json.loads(p_repr.read_text())
        summary["diagnostics"]["repr_stats"] = d_repr
        rows = []
        for bm in BENCHMARKS:
            for ak in ARMS_ORDER:
                w = d_repr["benchmarks"][bm]["arms"][ak]
                rows.append({
                    "benchmark": bm, "arm": ARM_SPECS[ak]["arm"], "key": ak,
                    "zctx_erank": w["z_ctx_geom"]["erank_tok"],
                    "zctx_cell_erank": w["z_ctx_per_cell"]["cell_erank_mean"],
                    "zctx_std": w["z_ctx_geom"]["std_mean"],
                    "zop_erank": w["z_op_geom"]["erank_tok"],
                    "zop_cell_erank": w["z_op_per_cell"]["cell_erank_mean"],
                    "zop_std": w["z_op_geom"]["std_mean"],
                    "zop_norm": w["z_op_norm_mean"],
                    "cka_pool": w["pooled_cka_zctx_zop"],
                    "cka_c4": w["cell_center4_cka_zctx_zop"],
                    "cka_all32": w["cell_all32_sub8k_cka_zctx_zop"],
                    "r2_pool_ctx2op": w["pooled_ctx_to_op"]["r2"],
                    "r2_pool_op2ctx": w["pooled_op_to_ctx"]["r2"],
                    "r2_c4_ctx2op": w["cell_center4_ctx_to_op"]["r2"],
                    "r2_c4_op2ctx": w["cell_center4_op_to_ctx"]["r2"],
                })
        _write_csv(rows, D12_1_TABLES_DIR / "repr_stats_4arm.csv")

    p_0e = D12_1_DIAG_DIR / "phase0e_kv" / "d12_1_phase0e_kv.json"
    if p_0e.is_file():
        d_0e = json.loads(p_0e.read_text())
        summary["diagnostics"]["phase0e_kv"] = d_0e
        rows = []
        for bm in BENCHMARKS:
            for ak in ARMS_ORDER:
                m = d_0e[bm][ak]
                kv, ko, vo = m["summary_KV"], m["summary_K_only"], m["summary_V_only"]
                rows.append({
                    "benchmark": bm, "arm": ARM_SPECS[ak]["arm"], "key": ak,
                    "E0_mse10": m["E0_orig"]["mse10"],
                    "KV_delta_zop": kv["delta_zop"], "KV_delta_zctx": kv["delta_zctx"],
                    "KV_sum_single": kv["sum_single"], "KV_delta_both": kv["delta_both"],
                    "KV_ratio": kv["redundancy_ratio"], "KV_op_over_ctx": kv["zop_over_zctx"],
                    "K_only_ratio": ko["redundancy_ratio"], "V_only_ratio": vo["redundancy_ratio"],
                    "delta_nodemo": m["delta_nodemo"],
                })
        _write_csv(rows, D12_1_TABLES_DIR / "phase0e_kv_4arm.csv")

    p_0f = D12_1_DIAG_DIR / "phase0f" / "d12_1_phase0f.json"
    if p_0f.is_file():
        d_0f = json.loads(p_0f.read_text())
        summary["diagnostics"]["phase0f"] = d_0f
        rows = []
        for bm in BENCHMARKS:
            for ak in ARMS_ORDER:
                mm = d_0f[bm]["models"][ak]
                pa = mm["protocol_a_full"]
                pb = mm.get("protocol_b_matched_K2", {})
                ct = mm.get("contrasts", {})
                c23 = pb.get("B_C23_sibling_choice_sym", {})
                cf = ct.get("counterfactual_following", {})
                c8_mse = pa.get("C8_no_demo", pa.get("C8_nodemo", {})).get("mse10")
                rows.append({
                    "benchmark": bm, "arm": ARM_SPECS[ak]["arm"], "key": ak,
                    "C1_mse10": pa["C1_correct_full"]["mse10"],
                    "C1_stg_lift": pa["C1_correct_full"]["correct_stage_lift"],
                    "C1_goal_cell_lift": pa["C1_correct_full"].get("goal_cell_lift"),
                    "C4_mse10": pa["C4_simbg_difftarget_full"]["mse10"],
                    "C5_mse10": pa["C5_sameop_diffscene_full"]["mse10"],
                    "B_C23_sym_top1_pct": round(float(c23.get("top1_select_acc", 0.0)) * 100.0, 2) if c23 else None,
                    "B_C23_sym_share": c23.get("correct_stage_attn_share"),
                    "C4_over_C1": cf.get("damage_ratio_c4_over_c1"),
                    "cf_cos_toward_c4": cf.get("cos_shift_toward_c4_gt"),
                    "C8_nodemo_mse10": c8_mse,
                    "demo_dep_gain_vs_nodemo": ct.get("correct_demo_gain_vs_nodemo", {}).get("mean"),
                    "demo_dep_gain_vs_random": ct.get("correct_demo_gain_vs_random", {}).get("mean"),
                })
        _write_csv(rows, D12_1_TABLES_DIR / "phase0f_4arm.csv")

    p_d61 = D12_1_DIAG_DIR / "d61" / "d12_1_d61_probe_summary.json"
    if p_d61.is_file():
        summary["diagnostics"]["d61"] = json.loads(p_d61.read_text())

    p_d63 = D12_1_DIAG_DIR / "d63" / "d12_1_d63_summary.json"
    if p_d63.is_file():
        summary["diagnostics"]["d63"] = json.loads(p_d63.read_text())

    p_p0 = D12_1_PHASE0_DIR / "phase0_audit.json"
    if p_p0.is_file():
        summary["phase0_audit"] = json.loads(p_p0.read_text())
    p_par = D12_1_PHASE0_DIR / "cache_parity_verification.json"
    if p_par.is_file():
        summary["cache_parity"] = json.loads(p_par.read_text())

    atomic_write_json(summary, D12_1_OUTPUT_DIR / "d12_1_summary.json")

    print("\n=== D12.1 2x2 CLOSED-LOOP RESULTS (seed=42, N=1000) ===")
    for r in cl_rows:
        print(r)
    print("\n=== D12.1 CAUSAL CONTRASTS ===")
    for r in contrast_rows:
        print(r)
    print("\n=== COMBO SUBGROUP CONTRASTS ===")
    for r in combo_sub_rows:
        print(r)


if __name__ == "__main__":
    main()
