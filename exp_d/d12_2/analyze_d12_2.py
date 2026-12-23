#!/usr/bin/env python3
"""D12.2 Phase 4 — Core Attribution Analysis, Paired Stats & CSV/JSON Export.

Reuses D12.1 historical results (`LAM-On`, `D3-On`, plus `LAM-Off`, `D3-Off` context)
and evaluates the 3 core contrasts (paired N=1,000 episodes per benchmark, seed=42):
  1. `NoReuse − LAM-On` : Joint gain of Anchor + Reg (+ w_lam decay schedule)
  2. `D3-On − NoReuse`  : Independent incremental gain of complete Reuse branch [PRIMARY]
  3. `D3-On − LAM-On`   : Overall pretraining gain (with identical Export Gate ON)

Reports:
  - Paired Bootstrap 95% CI (10,000 resamples)
  - Exact two-sided McNemar test + BH-FDR q-values (over the 6 core contrasts)
  - Combination BiB (300) / Non-BiB (700) subgroup contrasts
  - Goal Chain `both_step1` paired selection-bias decomposition
  - Exported CSV tables under `outputs/tables/` and JSON under `outputs/d12_2_summary.json`.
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
from exp_d.d12_2 import (
    ALL_REPR_ARMS,
    ARM_SPECS,
    BENCHMARKS,
    D12_2_DIAG_DIR,
    D12_2_OUTPUT_DIR,
    D12_2_PHASE0_DIR,
    D12_2_PRETRAIN_DIR,
    D12_2_TABLES_DIR,
    PRIMARY_GATED_ARMS,
    ensure_dirs,
)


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


def _assert_pairing(runs: Dict[str, Dict[str, Any]], bm: str, keys: List[str]) -> None:
    ref = runs[keys[0]]
    for ak in keys[1:]:
        assert runs[ak]["task_list"] == ref["task_list"], f"Task pairing mismatch for {ak} on {bm}!"
        assert np.array_equal(runs[ak]["is_def"], ref["is_def"]), f"Proto pairing mismatch for {ak} on {bm}!"


def main() -> None:
    ensure_dirs()
    summary: Dict[str, Any] = {
        "closed_loop": {},
        "core_contrasts": {},
        "combo_subgroup_contrasts": [],
        "both_step1": {},
        "diagnostics": {},
    }

    cl_arms = ["lam_ungated", "lam_gated", "noreuse_gated", "d3_ungated", "d3_gated"]
    cl_rows: List[Dict[str, Any]] = []
    contrast_rows: List[Dict[str, Any]] = []
    all_runs: Dict[str, Dict[str, Dict[str, Any]]] = {}
    missing_arms: Dict[str, List[str]] = {}

    pvals_for_bh: List[float] = []
    bh_refs: List[tuple] = []

    for bm in BENCHMARKS:
        bm_runs: Dict[str, Dict[str, Any]] = {}
        bm_missing: List[str] = []
        for ak in cl_arms:
            ed = Path(ARM_SPECS[ak]["eval"][bm])
            r = load_eval_run(ed, bm)
            if r is None:
                if ak in ("noreuse_gated", "d3_gated"):
                    raise FileNotFoundError(f"Missing required closed-loop eval for {ak}/{bm}: {ed}")
                bm_missing.append(ak)
                print(f"[D12.2 Analyze WARN] Optional/historical eval missing for {ak}/{bm}: {ed}", flush=True)
                continue
            bm_runs[ak] = r
        present_arms = [ak for ak in cl_arms if ak in bm_runs]
        _assert_pairing(bm_runs, bm, present_arms)
        all_runs[bm] = bm_runs
        if bm_missing:
            missing_arms[bm] = bm_missing
        summary["closed_loop"][bm] = {ak: _strip_vec(bm_runs[ak]) for ak in present_arms}

        for ak in present_arms:
            r = bm_runs[ak]
            row = {
                "benchmark": bm,
                "key": ak,
                "short": ARM_SPECS[ak]["short"],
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
                    "wb": r["wb"], "wp": r["wp"], "ng": r["ng"],
                    "cf_sr_pct": r["cf_sr_pct"],
                })
            else:
                row.update({
                    "step1_ever_pct": r["step1_ever_pct"],
                    "s2_given_s1_pct": r["s2_given_s1_pct"],
                    "s1_to": r["s1_to"], "s1_reg": r["s1_reg"],
                    "grasp_no_sg": r["grasp_no_sg"], "ng": r["ng"],
                    "cf_dfr_pct": r["cf_dfr_pct"],
                    "cf_orig_sr_pct": r["cf_orig_sr_pct"],
                })
            cl_rows.append(row)

        yn = bm_runs["noreuse_gated"]["succ_vec"]
        yd = bm_runs["d3_gated"]["succ_vec"]

        pairs = []
        if "lam_gated" in bm_runs:
            yl = bm_runs["lam_gated"]["succ_vec"]
            pairs.append(("NoReuse_minus_LAM_On", "Anchor+Reg+wLamDecay (NoReuse-On - LAM-On)", yn, yl, 12210))
        pairs.append(("D3_On_minus_NoReuse", "Complete Reuse Branch (D3-On - NoReuse-On) [PRIMARY]", yd, yn, 12220))
        if "lam_gated" in bm_runs:
            yl = bm_runs["lam_gated"]["succ_vec"]
            pairs.append(("D3_On_minus_LAM_On", "Total Pretraining Gain (D3-On - LAM-On)", yd, yl, 12230))
        if "lam_ungated" in bm_runs:
            ylo = bm_runs["lam_ungated"]["succ_vec"]
            pairs.append(("NoReuse_minus_LAM_Off", "Reference: NoReuse-On - LAM-Off (D2)", yn, ylo, 12240))
            pairs.append(("D3_On_minus_LAM_Off", "Reference: D3-On - LAM-Off (D2)", yd, ylo, 12245))

        bm_c: Dict[str, Any] = {}
        for ck, desc, v1, v2, sd in pairs:
            t = paired_episode_test(v1, v2, n_boot=10000, seed=sd)
            t["desc"] = desc
            bm_c[ck] = t
            if ck in ("NoReuse_minus_LAM_On", "D3_On_minus_NoReuse", "D3_On_minus_LAM_On"):
                pvals_for_bh.append(t["mcnemar_p"])
                bh_refs.append((bm, ck))
            contrast_rows.append({
                "benchmark": bm, "contrast": ck, "desc": desc,
                "a_pct": t["a_pct"], "b_pct": t["b_pct"], "diff_pp": t["diff_pp"],
                "ci95_lo": t["ci95_pp"][0], "ci95_hi": t["ci95_pp"][1],
                "n10": t["n10"], "n01": t["n01"], "mcnemar_p": t["mcnemar_p"],
            })
        summary["core_contrasts"][bm] = bm_c

        if bm == "chain":
            bs1: Dict[str, Any] = {
                "D3_On_vs_NoReuse": chain_both_step1_decomp(bm_runs["noreuse_gated"], bm_runs["d3_gated"]),
            }
            if "lam_gated" in bm_runs:
                bs1["NoReuse_vs_LAM_On"] = chain_both_step1_decomp(bm_runs["lam_gated"], bm_runs["noreuse_gated"])
                bs1["D3_On_vs_LAM_On"] = chain_both_step1_decomp(bm_runs["lam_gated"], bm_runs["d3_gated"])
            if "lam_ungated" in bm_runs:
                bs1["NoReuse_vs_LAM_Off"] = chain_both_step1_decomp(bm_runs["lam_ungated"], bm_runs["noreuse_gated"])
                bs1["D3_On_vs_LAM_Off"] = chain_both_step1_decomp(bm_runs["lam_ungated"], bm_runs["d3_gated"])
            summary["both_step1"] = bs1

    if missing_arms:
        summary["missing_historical_eval_arms"] = missing_arms

    qvals = benjamini_hochberg(pvals_for_bh)
    for (bm, ck), qv in zip(bh_refs, qvals):
        summary["core_contrasts"][bm][ck]["bh_q"] = qv
        for row in contrast_rows:
            if row["benchmark"] == bm and row["contrast"] == ck:
                row["bh_q"] = qv

    _write_csv(cl_rows, D12_2_TABLES_DIR / "closed_loop_3core_plus_ref.csv")
    _write_csv(contrast_rows, D12_2_TABLES_DIR / "core_contrasts.csv")

    # Combo subgroup contrasts (BiB 300 & Non-BiB 700)
    combo_sub_rows = []
    cr = all_runs["combination"]
    ref_bib_mask = cr["noreuse_gated"]["is_bib"]
    for sub_name, mask in (("BiB_300", ref_bib_mask), ("NonBiB_700", ~ref_bib_mask)):
        yn = cr["noreuse_gated"]["succ_vec"][mask]
        yd = cr["d3_gated"]["succ_vec"][mask]
        sub_pairs = []
        if "lam_gated" in cr:
            yl = cr["lam_gated"]["succ_vec"][mask]
            sub_pairs.append(("NoReuse-LAM_On", yn, yl))
        sub_pairs.append(("D3_On-NoReuse", yd, yn))
        if "lam_gated" in cr:
            yl = cr["lam_gated"]["succ_vec"][mask]
            sub_pairs.append(("D3_On-LAM_On", yd, yl))
        if "lam_ungated" in cr:
            ylo = cr["lam_ungated"]["succ_vec"][mask]
            sub_pairs.append(("NoReuse-LAM_Off", yn, ylo))
            sub_pairs.append(("D3_On-LAM_Off", yd, ylo))
        for ck, v1, v2 in sub_pairs:
            t = paired_episode_test(v1, v2, n_boot=10000, seed=12250)
            combo_sub_rows.append({
                "subset": sub_name, "contrast": ck,
                "a_pct": t["a_pct"], "b_pct": t["b_pct"], "diff_pp": t["diff_pp"],
                "ci95_lo": t["ci95_pp"][0], "ci95_hi": t["ci95_pp"][1],
                "n10": t["n10"], "n01": t["n01"], "mcnemar_p": t["mcnemar_p"],
            })
    _write_csv(combo_sub_rows, D12_2_TABLES_DIR / "combo_subgroup_contrasts.csv")
    summary["combo_subgroup_contrasts"] = combo_sub_rows

    # Diagnostics tidy tables
    p_repr = D12_2_DIAG_DIR / "repr_stats" / "repr_stats_6arm.json"
    if p_repr.is_file():
        d_repr = json.loads(p_repr.read_text())
        summary["diagnostics"]["repr_stats"] = d_repr
        rows = []
        for bm in BENCHMARKS:
            for ak in ALL_REPR_ARMS:
                w = d_repr["benchmarks"][bm]["arms"][ak]
                rows.append({
                    "benchmark": bm, "key": ak, "short": w["short"],
                    "zctx_erank": w["z_ctx_geom"]["erank_tok"],
                    "zctx_std": w["z_ctx_geom"]["std_mean"],
                    "zop_erank": w["z_op_geom"]["erank_tok"],
                    "zop_cell_erank": w["z_op_per_cell"]["cell_erank_mean"],
                    "zop_std": w["z_op_geom"]["std_mean"],
                    "zop_aniso": w["z_op_geom"]["aniso"],
                    "cka_pool": w["pooled_cka_zctx_zop"],
                    "cka_c4": w["cell_center4_cka_zctx_zop"],
                    "cka_all32": w["cell_all32_sub8k_cka_zctx_zop"],
                    "r2_c4_ctx2op": w["cell_center4_ctx_to_op"]["r2"],
                    "r2_c4_op2ctx": w["cell_center4_op_to_ctx"]["r2"],
                })
        _write_csv(rows, D12_2_TABLES_DIR / "repr_stats_6arm.csv")

    p_0e = D12_2_DIAG_DIR / "phase0e_kv" / "d12_2_phase0e_kv.json"
    if p_0e.is_file():
        d_0e = json.loads(p_0e.read_text())
        summary["diagnostics"]["phase0e_kv"] = d_0e
        rows = []
        for bm in BENCHMARKS:
            for ak in ("lam_ungated", "lam_gated", "noreuse_gated", "d3_ungated", "d3_gated"):
                if ak not in d_0e[bm]:
                    continue
                m = d_0e[bm][ak]
                kv, ko = m["summary_KV"], m["summary_K_only"]
                rows.append({
                    "benchmark": bm, "key": ak, "short": ARM_SPECS[ak]["short"],
                    "E0_mse10": m["E0_orig"]["mse10"],
                    "KV_delta_zop": kv["delta_zop"], "KV_delta_zctx": kv["delta_zctx"],
                    "KV_delta_both": kv["delta_both"], "KV_ratio": kv["redundancy_ratio"],
                    "KV_op_over_ctx": kv["zop_over_zctx"],
                    "K_only_ratio": ko["redundancy_ratio"],
                    "delta_nodemo": m["delta_nodemo"],
                })
        _write_csv(rows, D12_2_TABLES_DIR / "phase0e_kv.csv")

    p_0f = D12_2_DIAG_DIR / "phase0f" / "d12_2_phase0f.json"
    if p_0f.is_file():
        d_0f = json.loads(p_0f.read_text())
        summary["diagnostics"]["phase0f"] = d_0f
        rows = []
        for bm in BENCHMARKS:
            for ak in ("lam_ungated", "lam_gated", "noreuse_gated", "d3_ungated", "d3_gated"):
                if ak not in d_0f[bm]["models"]:
                    continue
                mm = d_0f[bm]["models"][ak]
                pa = mm["protocol_a_full"]
                pb = mm.get("protocol_b_matched_K2", {})
                ct = mm.get("contrasts", {})
                c23 = pb.get("B_C23_sibling_choice_sym", {})
                cf = ct.get("counterfactual_following", {})
                c8_mse = pa.get("C8_no_demo", pa.get("C8_nodemo", {})).get("mse10")
                rows.append({
                    "benchmark": bm, "key": ak, "short": ARM_SPECS[ak]["short"],
                    "C1_mse10": pa["C1_correct_full"]["mse10"],
                    "C1_stg_lift": pa["C1_correct_full"]["correct_stage_lift"],
                    "C1_goal_cell_lift": pa["C1_correct_full"].get("goal_cell_lift"),
                    "B_C23_sym_top1_pct": round(float(c23.get("top1_select_acc", 0.0)) * 100.0, 2) if c23 else None,
                    "C4_over_C1": cf.get("damage_ratio_c4_over_c1"),
                    "cf_cos_toward_c4": cf.get("cos_shift_toward_c4_gt"),
                    "C8_nodemo_mse10": c8_mse,
                    "demo_dep_gain_vs_nodemo": ct.get("correct_demo_gain_vs_nodemo", {}).get("mean"),
                })
        _write_csv(rows, D12_2_TABLES_DIR / "phase0f.csv")

    p_cr = D12_2_DIAG_DIR / "cell_region" / "d12_2_cell_region_probe.json"
    if p_cr.is_file():
        d_cr = json.loads(p_cr.read_text())
        summary["diagnostics"]["cell_region"] = d_cr
        rows = []
        for ak in ALL_REPR_ARMS:
            mm = d_cr["models"][ak]
            for mode in ("mean_pool", "spatial_masked"):
                dm = mm[mode]
                rows.append({
                    "key": ak, "short": mm["short"], "mode": mode,
                    "top8_UT": dm["top8_active"]["unseen_task_all8"],
                    "bot24_UT": dm["bot24_inactive"]["unseen_task_all8"],
                    "bot8_UT": dm["bot8_lowest"]["unseen_task_all8"],
                    "rand8_all_UT": dm["rand8_all_mean"]["unseen_task_all8"],
                    "rand8_inact_UT": dm["rand8_inactive_mean"]["unseen_task_all8"],
                    "all32_UT": dm["all32"]["unseen_task_all8"],
                    "gap_top8_rand8in_UT": dm["gap_top8_minus_rand8_inact"]["unseen_task_all8"],
                    "top8_CL": dm["top8_active"]["cross_layout_all8"],
                    "rand8_inact_CL": dm["rand8_inactive_mean"]["cross_layout_all8"],
                    "gap_top8_rand8in_CL": dm["gap_top8_minus_rand8_inact"]["cross_layout_all8"],
                    "top8_WR": dm["top8_active"]["within_task_resid_all8"],
                    "rand8_inact_WR": dm["rand8_inactive_mean"]["within_task_resid_all8"],
                    "gap_top8_rand8in_WR": dm["gap_top8_minus_rand8_inact"]["within_task_resid_all8"],
                })
        _write_csv(rows, D12_2_TABLES_DIR / "cell_region_probe.csv")

    p_d61 = D12_2_DIAG_DIR / "d61" / "d12_2_d61_probe_summary.json"
    if p_d61.is_file():
        summary["diagnostics"]["d61"] = json.loads(p_d61.read_text())
    p_d63 = D12_2_DIAG_DIR / "d63" / "d12_2_d63_summary.json"
    if p_d63.is_file():
        summary["diagnostics"]["d63"] = json.loads(p_d63.read_text())

    for nm, path in (
        ("phase0_audit", D12_2_PHASE0_DIR / "phase0_audit.json"),
        ("cache_parity", D12_2_PHASE0_DIR / "cache_parity_verification.json"),
        ("pretrain_metrics", D12_2_PRETRAIN_DIR / "metrics.json"),
    ):
        if path.is_file():
            summary[nm] = json.loads(path.read_text())

    atomic_write_json(summary, D12_2_OUTPUT_DIR / "d12_2_summary.json")

    print("\n=== D12.2 CLOSED-LOOP RESULTS (seed=42, N=1000) ===")
    for r in cl_rows:
        print(r)
    print("\n=== D12.2 CORE ATTRIBUTION CONTRASTS ===")
    for r in contrast_rows:
        print(r)
    print("\n=== COMBO SUBGROUP CONTRASTS ===")
    for r in combo_sub_rows:
        print(r)
    print("\n=== GOAL CHAIN both_step1 DECOMP ===")
    print(json.dumps(summary["both_step1"], indent=2))


if __name__ == "__main__":
    main()
