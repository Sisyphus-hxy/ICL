#!/usr/bin/env python3
"""Unified Statistical Synthesis, Multiple-Comparison Corrections, CSV Export, and Figures for D10.1 Phase 0."""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_d101")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_d.d10_1 import (
    D101_OUTPUT_DIR,
    D101_P0A_DIR,
    D101_P0B_DIR,
    D101_P0C_DIR,
    D101_P0D_DIR,
    D101_P0E_DIR,
    D101_P0F_DIR,
)

TABLES_DIR = D101_OUTPUT_DIR / "tables"
FIGURES_DIR = D101_OUTPUT_DIR / "figures"

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 180,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    for r in rows[1:]:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _bh_fdr(pvals: Sequence[float]) -> List[float]:
    """Benjamini-Hochberg FDR adjusted q-values."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        rank = rank_rev + 1
        val = min(prev, float(pvals[idx]) * m / rank)
        q[idx] = val
        prev = val
    return [round(float(min(max(x, 0.0), 1.0)), 6) for x in q]


def _holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank0, idx in enumerate(order):
        val = max(prev, float(pvals[idx]) * (m - rank0))
        adj[idx] = min(val, 1.0)
        prev = adj[idx]
    return [round(float(x), 6) for x in adj]


def _two_sided_p_from_ci(mean: float, ci95: Sequence[float]) -> float:
    """Approximate two-sided Gaussian p-value from a symmetric bootstrap 95% CI."""
    se = max((float(ci95[1]) - float(ci95[0])) / (2.0 * 1.959964), 1e-12)
    z = abs(float(mean)) / se
    return float(math.erfc(z / math.sqrt(2.0)))


def _two_sided_p_from_z(val: float, mu: float, sd: float) -> float:
    z = abs(float(val) - float(mu)) / max(float(sd), 1e-9)
    return float(math.erfc(z / math.sqrt(2.0)))


def _short_combo_task(t: str) -> str:
    parts = t.split("_and_place_it_")
    src = parts[0].replace("pick_up_the_black_bowl_", "").replace("_of_the_wooden_cabinet", "")
    goal = parts[1].replace("in_the_black_bowl_", "BiB:").replace("_of_the_wooden_cabinet", "") if len(parts) > 1 else ""
    src = src.replace("between_the_plate_and_the_ramekin", "btwn_plt_rmk").replace("next_to_", "nxt_").replace("on_the_", "on_").replace("in_the_", "in_").replace("from_", "")
    goal = goal.replace("between_the_plate_and_the_ramekin", "btwn_plt_rmk").replace("next_to_", "nxt_").replace("on_the_", "on_").replace("in_the_", "in_").replace("table_center", "tbl_ctr")
    return f"{src} -> {goal}"


def _micro3_from_mm(mm: Dict[str, Any]) -> float:
    kt = mm["key_targets"]
    return float(np.mean([kt["micro_descent_vz"]["all"], kt["micro_decel_resid"]["all"], kt["micro_container_type"]["all"]]))


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    with open(D101_P0A_DIR / "phase0a_closed_loop_audit.json") as f:
        p0a = json.load(f)
    with open(D101_P0A_DIR / "phase0a_chain_telemetry_summary.json") as f:
        p0a_tel = json.load(f)
    with open(D101_P0B_DIR / "phase0b_subspace_diag.json") as f:
        p0b = json.load(f)
    with open(D101_P0C_DIR / "phase0c_separability.json") as f:
        p0c = json.load(f)
    with open(D101_P0D_DIR / "phase0d_analogy_reuse.json") as f:
        p0d = json.load(f)
    with open(D101_P0E_DIR / "phase0e_policy_interv.json") as f:
        p0e = json.load(f)
    with open(D101_P0F_DIR / "phase0f_cond_addressing.json") as f:
        p0f = json.load(f)

    # =========================================================================
    # 1. Export CSV Tables
    # =========================================================================
    # 1A: Phase 0A Combination tasks + slices
    rows_0a_combo = []
    c1 = p0a["phase0a1_combination"]
    for sp in ("all_1000", "bib_300", "non_bib_700", "default_500", "shifted_500"):
        s_a = c1["transitions_1000"]["d3_to_d10a"][sp]
        s_b = c1["transitions_1000"]["d3_to_d10b"][sp]
        rows_0a_combo.append({
            "scope": f"slice:{sp}",
            "is_bib": sp == "bib_300",
            "n": s_a["n"],
            "d3_sr_pct": s_a["paired_sr_B_minus_A"]["b_pct"],
            "d10a_sr_pct": s_a["paired_sr_B_minus_A"]["a_pct"],
            "d10a_minus_d3_pp": s_a["paired_sr_B_minus_A"]["diff_pp"],
            "d10a_mcnemar_p": s_a["paired_sr_B_minus_A"]["mcnemar_p"],
            "d10b_sr_pct": s_b["paired_sr_B_minus_A"]["a_pct"],
            "d10b_minus_d3_pp": s_b["paired_sr_B_minus_A"]["diff_pp"],
            "d10b_mcnemar_p": s_b["paired_sr_B_minus_A"]["mcnemar_p"],
            "d3_to_d10a_S_to_wp": s_a["matrix_row_A_col_B"]["Success"]["wrong_place"],
            "d3_to_d10a_wp_to_S": s_a["matrix_row_A_col_B"]["wrong_place"]["Success"],
            "clean_grasp_n": s_a["both_clean_grasp_B_minus_A"]["n"],
            "clean_grasp_d10a_minus_d3_pp": s_a["both_clean_grasp_B_minus_A"]["diff_pp"],
        })
    task_pvals = []
    task_items = sorted(c1["per_task_all10"].items(), key=lambda kv: kv[1]["d10a_vs_d3"]["diff_pp"])
    for t, v in task_items:
        task_pvals.append(v["d10a_vs_d3"]["mcnemar_p"])
    task_qvals = _bh_fdr(task_pvals)
    for (t, v), qv in zip(task_items, task_qvals):
        m = v["d3_to_d10a_4x4"]
        rows_0a_combo.append({
            "scope": f"task:{t}",
            "is_bib": v["is_bib"],
            "n": v["n"],
            "d3_sr_pct": v["d3_sr_pct"],
            "d10a_sr_pct": v["d10a_sr_pct"],
            "d10a_minus_d3_pp": v["d10a_vs_d3"]["diff_pp"],
            "d10a_mcnemar_p": v["d10a_vs_d3"]["mcnemar_p"],
            "d10a_bh_fdr_q": qv,
            "d10b_sr_pct": v["d10b_sr_pct"],
            "d10b_minus_d3_pp": v["d10b_vs_d3"]["diff_pp"],
            "d10b_mcnemar_p": v["d10b_vs_d3"]["mcnemar_p"],
            "d3_to_d10a_S_to_wp": m["Success"]["wrong_place"],
            "d3_to_d10a_wp_to_S": m["wrong_place"]["Success"],
        })
    _write_csv(TABLES_DIR / "table_0a_combo_tasks.csv", rows_0a_combo)

    # 1B: Phase 0A.2 Chain audit + telemetry
    ch_a = p0a["phase0a2_chain"]["d3_vs_d10a"]
    bt = p0a_tel["both_step1_telemetry"]
    rows_0a_chain = [
        {"section": "2x2_partition_N1000", "metric": k, "value": v}
        for k, v in ch_a["counts_2x2"].items()
    ] + [
        {"section": "naive_decomp_N1000", "metric": k, "value": v}
        for k, v in ch_a["naive_conditional_decomp"].items()
    ] + [
        {"section": "both_step1_telemetry_n173", "metric": k, "d3": bt["d3"].get(k), "d10a": bt["d10a"].get(k)}
        for k in ("sr_pct", "step1_regress_pct", "t_step1_mean_steps", "remaining_budget_mean_steps",
                  "second_target_first_approach_rate_all_pct", "second_target_first_approach_rate_given_app_pct",
                  "second_target_first_engage_rate_all_pct", "switch_delay_approach_mean_steps", "switch_delay_engage_mean_steps")
    ]
    _write_csv(TABLES_DIR / "table_0a_chain_audit.csv", rows_0a_chain)

    # 1C: Phase 0B Subspace SVD & Variance
    rows_0b = []
    for nm, sv in p0b["head_svd"].items():
        ev16 = p0b["explained_var_holdout"]["16"].get(nm, {})
        ev32 = p0b["explained_var_holdout"]["32"].get(nm, {})
        rows_0b.append({
            "head": nm,
            "rows": sv["shape"][0],
            "cols": sv["shape"][1],
            "fro_norm": sv["fro_norm"],
            "erank": sv["erank"],
            "cum_energy_r16": sv["cum_energy_at_r"]["16"],
            "cum_energy_r32": sv["cum_energy_at_r"]["32"],
            "r_for_80pct": sv["r_for_80pct"],
            "combo_var_frac_r16": ev16.get("combo_fg_var_frac"),
            "combo_var_frac_r32": ev32.get("combo_fg_var_frac"),
            "chain_var_frac_r32": ev32.get("chain_fg_var_frac"),
            "d10a_d3_var_ratio_in_P_r32": ev32.get("d10a_to_d3_var_ratio_in_P"),
            "d10a_d3_var_ratio_out_P_r32": ev32.get("d10a_to_d3_var_ratio_in_I_minus_P"),
        })
    _write_csv(TABLES_DIR / "table_0b_subspace_svd.csv", rows_0b)

    # 1D: Phase 0C Separability (Baselines + r=16, 32 primary + sensitivity)
    rows_0c = []
    c01_b = p0c["phase0c1_local_exec"]["baselines"]
    c02_d63_b = p0c["phase0c2_macro_addressing"]["d63"]["baselines"]
    c02_ch_b = p0c["phase0c2_macro_addressing"]["chain"]["baselines"]
    c02_xt_b = p0c["phase0c2_macro_addressing"]["combo_xtask"]["baselines"]
    for tag in ("d3_z_op", "d3_z_ctx", "d3_full", "d10a_z_op", "d10a_z_ctx", "d10a_full", "d10a_full_d3scale"):
        b1 = c01_b[tag]
        r4 = b1["diff_4regimes"]
        mm = r4["macro_mid_micro"]
        sr = r4["same_task_same_stage_resid_r2"]
        d61 = b1["d61"]
        d63 = c02_d63_b[tag]
        chb = c02_ch_b[tag]
        xtb = c02_xt_b[tag]
        rows_0c.append({
            "rank": "baseline",
            "candidate": tag,
            "view": "orig",
            "macro_all": mm["macro_all"],
            "mid_all": mm["mid_all"],
            "micro_all_5t": mm["micro_all"],
            "micro_3t": round(_micro3_from_mm(mm), 4),
            "micro_dino_q1": mm["micro_dino_Q1"],
            "st_resid_vz": sr["micro_descent_vz"],
            "st_resid_decel": sr["micro_decel_resid"],
            "d61_val_all8": d61["val_all8_r2"],
            "d61_val_bib_vz": d61["val_bib_vz_r2"],
            "d61_val_xy_mae": d61["val_bib_xy_mae_cm"],
            "d61_val_rmr": d61["val_rel_mom_resid_r2"],
            "d61_val_pd": d61["val_pair_diff_r2"],
            "d63_all_bal3_sw": d63["all_heldout"]["bal3_all_switch"],
            "d63_val_bal3_sw": d63["val_only"]["bal3_all_switch"],
            "d63_bib_exact_pct": d63["all_heldout"]["bib_rel_exact_pct"],
            "d63_cont_auroc_val": d63["container_auroc_val"],
            "chain_same_bg": chb["same_bg_margin"],
            "chain_xpos_r1": chb["xpos_r1_pct"],
            "chain_xsc_map": chb["xsc_map_pct"],
            "chain_xobj_map": chb["xobj_map_pct"],
            "chain_stage_f1": chb["stage_f1_pct"],
            "combo_xtask_map": xtb["xtask_map_pct"],
            "combo_stage_f1": xtb["combo_stage_f1_pct"],
        })
    for r in ("16", "32", "8", "64", "128"):
        is_prim = r in ("16", "32")
        cands = ("W_coarse", "W_mid", "W_fine_ssm", "W_fine_vis", "W_fine", "W_joint", "pca_top", "pca_eqvar", "diff_low_sv", "sup_local_cca", "sup_resid_cca") if is_prim else ("W_coarse", "W_mid", "W_fine", "W_joint", "pca_top", "pca_eqvar", "diff_low_sv")
        for nm in cands:
            if nm not in p0c["phase0c1_local_exec"]["by_rank"][r]:
                continue
            for vw in ("Pz_op", "I_minus_P_z_op", "ctx_plus_Pz_op", "ctx_plus_I_minus_P_z_op"):
                if vw not in p0c["phase0c1_local_exec"]["by_rank"][r][nm]:
                    continue
                e1 = p0c["phase0c1_local_exec"]["by_rank"][r][nm][vw]
                mm = e1["diff_4regimes"]["macro_mid_micro"]
                sr = e1["diff_4regimes"]["same_task_same_stage_resid_r2"]
                d61 = e1.get("d61", {})
                d63 = p0c["phase0c2_macro_addressing"]["d63"]["by_rank"][r][nm][vw]
                chb = p0c["phase0c2_macro_addressing"]["chain"]["by_rank"][r][nm][vw]
                xtb = p0c["phase0c2_macro_addressing"]["combo_xtask"]["by_rank"].get(r, {}).get(nm, {}).get(vw, {})
                rows_0c.append({
                    "rank": int(r),
                    "candidate": nm,
                    "view": vw,
                    "macro_all": mm["macro_all"],
                    "mid_all": mm["mid_all"],
                    "micro_all_5t": mm["micro_all"],
                    "micro_3t": round(_micro3_from_mm(mm), 4),
                    "micro_dino_q1": mm["micro_dino_Q1"],
                    "st_resid_vz": sr["micro_descent_vz"],
                    "st_resid_decel": sr["micro_decel_resid"],
                    "d61_val_all8": d61.get("val_all8_r2"),
                    "d61_val_bib_vz": d61.get("val_bib_vz_r2"),
                    "d61_val_xy_mae": d61.get("val_bib_xy_mae_cm"),
                    "d61_val_rmr": d61.get("val_rel_mom_resid_r2"),
                    "d61_val_pd": d61.get("val_pair_diff_r2"),
                    "d63_all_bal3_sw": d63["all_heldout"]["bal3_all_switch"],
                    "d63_val_bal3_sw": d63["val_only"]["bal3_all_switch"],
                    "d63_bib_exact_pct": d63["all_heldout"]["bib_rel_exact_pct"],
                    "d63_cont_auroc_val": d63.get("container_auroc_val"),
                    "chain_same_bg": chb["same_bg_margin"],
                    "chain_xpos_r1": chb["xpos_r1_pct"],
                    "chain_xsc_map": chb["xsc_map_pct"],
                    "chain_xobj_map": chb["xobj_map_pct"],
                    "chain_stage_f1": chb.get("stage_f1_pct"),
                    "combo_xtask_map": xtb.get("xtask_map_pct"),
                    "combo_stage_f1": xtb.get("combo_stage_f1_pct"),
                })
        # Also append rand_orth_20 mean rows
        for vw in ("Pz_op", "I_minus_P_z_op"):
            r1 = p0c["phase0c1_local_exec"]["by_rank"][r]["rand_orth_20"][vw]
            r2d = p0c["phase0c2_macro_addressing"]["d63"]["by_rank"][r]["rand_orth_20"][vw]
            r2c = p0c["phase0c2_macro_addressing"]["chain"]["by_rank"][r]["rand_orth_20"][vw]
            rows_0c.append({
                "rank": int(r),
                "candidate": "rand_orth_20_mean",
                "view": vw,
                "micro_3t": r1["micro_all"]["mean"],
                "micro_dino_q1": r1["micro_dino_Q1"]["mean"],
                "st_resid_vz": r1["same_task_same_stage_resid_r2"]["micro_descent_vz"]["mean"],
                "st_resid_decel": r1["same_task_same_stage_resid_r2"]["micro_decel_resid"]["mean"],
                "d63_all_bal3_sw": r2d["all_heldout"]["bal3_all_switch"]["mean"],
                "d63_val_bal3_sw": r2d["val_only"]["bal3_all_switch"]["mean"],
                "d63_cont_auroc_val": r2d.get("container_auroc_val_mean"),
                "chain_same_bg": r2c["same_bg_margin"]["mean"],
                "chain_xsc_map": r2c["xsc_map_pct"]["mean"],
                "chain_stage_f1": r2c.get("stage_f1_pct_mean"),
            })
    _write_csv(TABLES_DIR / "table_0c_separability.csv", rows_0c)

    # 1E: Phase 0D Analogy vs Factor Swap + forward_pred
    rows_0d = []
    fam_fp_map = {
        "combo_xloc_container__fg_pool": "combo_xloc_container",
        "combo_xloc_container__cam1_center": "combo_xloc_container",
        "combo_xloc_stage__fg_pool": "combo_xloc_stage",
        "chain_xscene_stage__fg_pool": "chain_xscene_stage",
        "chain_xobj_xscene_stage__fg_pool": "chain_xobj_xscene_stage",
    }
    for fam, fd in p0d["d10a_quadruples"].items():
        fs = fd["full_space"]
        fp_fam = fam_fp_map[fam]
        fp_b = p0d["forward_pred_future_gain"]["d10_diff"][fp_fam]["base"]
        rows_0d.append({
            "family": fam, "rank": "full_384", "candidate": "full_space",
            "proj_cos": fs["rel_cos"],
            "M0_A_R5": fs["M0_donor_A"]["l2_R5"], "M1_D_R5": fs["M1_donor_D"]["l2_R5"], "M2_R5": fs["M2_full_analogy"]["l2_R5"],
            "G_M3_mean": fs["mse_decomp_M2"]["net_G"],
            "fp_M0_loss": fp_b["M0_A"]["loss"], "fp_M1_loss": fp_b["M1_D"]["loss"], "fp_M2_loss": fp_b["M2_full"]["loss"],
        })
        for r in ("16", "32", "8", "64", "128"):
            fp_r = p0d["forward_pred_future_gain"]["d10_diff"][fp_fam]["by_rank"].get(r, {})
            for nm, v in fd["by_rank"][r].items():
                if nm == "M6_rand_orth_20":
                    rows_0d.append({
                        "family": fam, "rank": int(r), "candidate": "M6_rand_orth_20_mean",
                        "proj_cos": v["proj_cos"]["mean"],
                        "M3_R5": v["M3_R5"]["mean"], "M4_R5": v["M4_R5"]["mean"],
                        "G_M3_mean": v["G_m3"]["mean"], "G_M4_mean": v["G_m4"]["mean"],
                    })
                    continue
                if "proj_space" not in v:
                    continue
                pg = v["proj_space"]
                ed = v["mse_decomp"]
                fp_v = fp_r.get(nm, {})
                rows_0d.append({
                    "family": fam, "rank": int(r), "candidate": nm,
                    "proj_cos": pg["rel_cos"],
                    "proj_cos_ci95_lo": pg["rel_cos_ci95"][0],
                    "proj_cos_ci95_hi": pg["rel_cos_ci95"][1],
                    "norm_para_resid": pg["para_resid_proj"],
                    "M3_R1": v["M3_lowrank_analogy"]["l2_R1"],
                    "M3_R5": v["M3_lowrank_analogy"]["l2_R5"],
                    "M3_MRR": v["M3_lowrank_analogy"]["l2_MRR"],
                    "M4_R5": v["M4_direct_factor_swap"]["l2_R5"],
                    "M5_R5": v["M5_mean_trans"]["l2_R5"],
                    "G_M3_mean": ed["M3_net_G"],
                    "dir_2PxPy": ed["M3_dir_gain_2PxPy"],
                    "cost_Py2": ed["M3_norm_cost_Py_sq"],
                    "opt_alpha_star": ed["M3_alpha_star"],
                    "G_M4_mean": ed["M4_net_G"],
                    "fp_M3_loss": fp_v.get("M3", {}).get("loss"),
                    "fp_M3_vs_M0": fp_v.get("M3", {}).get("gain_vs_M0"),
                    "fp_M3_vs_M1": fp_v.get("M3", {}).get("gain_vs_M1"),
                    "fp_M3_vs_M4": fp_v.get("M3", {}).get("gain_vs_M4"),
                    "fp_M4_loss": fp_v.get("M4", {}).get("loss"),
                    "fp_M4_vs_M0": fp_v.get("M4", {}).get("gain_vs_M0"),
                })
    _write_csv(TABLES_DIR / "table_0d_analogy_vs_swap.csv", rows_0d)

    # 1F: Phase 0E Frozen Policy Interventions
    rows_0e = []
    for bm in ("combination", "chain"):
        b = p0e[bm]
        e0 = b["E0_orig"]
        rows_0e.append({
            "benchmark": bm, "interv": "E0_orig", "rank": "-", "mode": "KV",
            "mse10": e0["cross_mse10"], "delta_mse10": 0.0,
            "wrong_over_cross": e0["wrong_over_cross"], "nodemo_over_cross": e0["nodemo_over_cross"],
            "act_delta_l2": 0.0, "stage_lift": e0["reader_attn"]["correct_stage_lift"],
            "goal_lift": e0["reader_attn"]["goal_cell_lift"], "sink_mass": e0["reader_attn"]["sink_mass"],
            "tv_shift": 0.0,
        })
        for md in ("KV", "K_only", "V_only"):
            d1 = b["E1_energy_scale_d3"][md]
            rows_0e.append({
                "benchmark": bm, "interv": "E1_d3_scale", "rank": "-", "mode": md,
                "mse10": d1["cross_mse10"], "delta_mse10": d1["delta_mse10_vs_E0"],
                "wrong_over_cross": d1["wrong_over_cross"], "nodemo_over_cross": d1["nodemo_over_cross"],
                "act_delta_l2": d1["action_delta"]["full_l2"], "stage_lift": d1["reader_attn"]["correct_stage_lift"],
                "goal_lift": d1["reader_attn"]["goal_cell_lift"], "sink_mass": d1["reader_attn"]["sink_mass"],
                "tv_shift": d1["reader_attn"]["tv_shift_vs_E0"],
            })
        for r in ("16", "32"):
            for nm, vd in b["E2_E6_remove_subspace"][r].items():
                for md in ("KV", "K_only", "V_only"):
                    dm = vd[md]
                    rows_0e.append({
                        "benchmark": bm, "interv": f"E2_remove_{nm}", "rank": int(r), "mode": md,
                        "energy_rem": vd["zop_energy_removed_frac"],
                        "mse10": dm["cross_mse10"], "delta_mse10": dm["delta_mse10_vs_E0"],
                        "wrong_over_cross": dm["wrong_over_cross"], "nodemo_over_cross": dm["nodemo_over_cross"],
                        "act_delta_l2": dm["action_delta"]["full_l2"], "stage_lift": dm["reader_attn"]["correct_stage_lift"],
                        "goal_lift": dm["reader_attn"]["goal_cell_lift"], "sink_mass": dm["reader_attn"]["sink_mass"],
                        "tv_shift": dm["reader_attn"]["tv_shift_vs_E0"],
                    })
            e5 = b["E5_random_controls"][r]["equal_energy_5"]
            for md in ("KV", "K_only", "V_only"):
                rows_0e.append({
                    "benchmark": bm, "interv": "E5_rand_eq_energy_5", "rank": int(r), "mode": md,
                    "energy_rem": b["E5_random_controls"][r]["equal_energy_actual_rem_mean"],
                    "mse10": e5[md]["cross_mse10_mean"], "delta_mse10": e5[md]["delta_mse10_mean"],
                    "act_delta_l2": e5[md]["act_delta_l2_mean"], "stage_lift": e5[md]["stage_lift_mean"],
                    "sink_mass": e5[md]["sink_mean"],
                })
            for nm in ("W_joint", "W_fine", "pca_top"):
                vd = b["E4_matched_stage_Pz_swap"][r][nm]
                for md in ("KV", "K_only", "V_only"):
                    dm = vd[md]
                    rows_0e.append({
                        "benchmark": bm, "interv": f"E4_swap_{nm}", "rank": int(r), "mode": md,
                        "mse10": dm["cross_mse10"], "delta_mse10": dm["delta_mse10_vs_E0"],
                        "act_delta_l2": dm["action_delta"]["full_l2"],
                        "stage_lift": dm["reader_attn"]["correct_stage_lift"],
                    })
    _write_csv(TABLES_DIR / "table_0e_policy_interventions.csv", rows_0e)

    # 1G: Phase 0F Conditional Reuse & Addressing
    rows_0f = []
    for bm in ("combination", "chain"):
        for m in ("d3_cell_reuse", "d10_diff", "d10_relational"):
            md = p0f[bm]["models"][m]
            pa = md["protocol_a_full"]
            pb = md["protocol_b_matched_K2"]
            c = md["contrasts"]
            rows_0f.append({
                "benchmark": bm, "model": m,
                "C1_correct": pa["C1_correct_full"]["mse10"],
                "C2m_pos_stg": pa["C2_correct_stage_masked"]["mse10"],
                "C3m_neg_sib": pa["C3_wrong_stage_sibling_masked"]["mse10"],
                "C4_simbg_difftgt": pa["C4_simbg_difftarget_full"]["mse10"],
                "C5_sameop_diffsc": pa["C5_sameop_diffscene_full"]["mse10"],
                "C6_diffexec_far": pa["C6_samegoal_diffexec_full"]["mse10"],
                "C6_nearexec": pa["C6_samegoal_nearexec_full"]["mse10"],
                "C7_random": pa["C7_random_full"]["mse10"],
                "C8_nodemo": pa["C8_nodemo"]["mse10"],
                "B_C2_K2": pb["B_C2_correct_stage_K2"]["mse10"],
                "B_C3_K2": pb["B_C3_wrong_stage_sibling_K2"]["mse10"],
                "B_C23_sym_mse": pb["B_C23_sibling_choice_sym"]["mse10"],
                "B_C23_pos_attn": pb["B_C23_sibling_choice_sym"]["correct_stage_attn_share"],
                "B_C23_top1_acc": pb["B_C23_sibling_choice_sym"]["top1_select_acc"],
                "B_C14_tgt_attn": pb["B_C14_target_choice_sym"]["correct_target_attn_share"],
                "B_C14_top1_acc": pb["B_C14_target_choice_sym"]["top1_select_acc"],
                "correct_gain_vs_nd": c["correct_demo_gain_vs_nodemo"]["mean"],
                "sibling_disc_K2": c["same_traj_sibling_disc_K2_posneutral"]["mean"],
                "xsc_op_gain_vs_rand": c["cross_scene_op_reuse_gain_vs_random_full"]["mean"],
                "xsc_op_retention": c["cross_scene_op_retention_vs_correct_full"],
                "local_exec_far_minus_near": c["local_exec_diff_far_minus_near_full"]["mean"],
                "cf_damage_c4_minus_c1": c["counterfactual_following"]["damage_mse_c4_minus_c1"]["mean"],
                "cf_ratio_c4_over_c1": c["counterfactual_following"]["damage_ratio_c4_over_c1"],
                "cf_ratio_c7_over_c1": c["counterfactual_following"]["damage_ratio_c7_over_c1"],
                "cf_follow_cos": c["counterfactual_following"]["cos_shift_toward_c4_gt"],
                "C1_stg_lift": pa["C1_correct_full"].get("correct_stage_lift"),
                "C1_goal_lift": pa["C1_correct_full"].get("goal_cell_lift"),
                "C1_sink": pa["C1_correct_full"]["sink_mass"],
                "C4_sink": pa["C4_simbg_difftarget_full"]["sink_mass"],
            })
    _write_csv(TABLES_DIR / "table_0f_cond_addressing.csv", rows_0f)

    # =========================================================================
    # 2. Pre-Registered Primary Hypothesis Multiple-Testing Table (BH-FDR & Holm)
    # =========================================================================
    mt_tests = []
    # Phase 0A primary closed-loop tests
    s_co = c1["transitions_1000"]["d3_to_d10a"]["all_1000"]
    mt_tests.append({
        "phase": "0A.1", "hypothesis": "H0_degradation", "test": "Combo N=1000 D10-A vs D3 SR",
        "effect": s_co["paired_sr_B_minus_A"]["diff_pp"], "unit": "pp", "p_raw": s_co["paired_sr_B_minus_A"]["mcnemar_p"],
    })
    mt_tests.append({
        "phase": "0A.1", "hypothesis": "H0_degradation", "test": "Combo Clean-Grasp n=913 D10-A vs D3",
        "effect": s_co["both_clean_grasp_B_minus_A"]["diff_pp"], "unit": "pp", "p_raw": s_co["both_clean_grasp_B_minus_A"]["mcnemar_p"],
    })
    mt_tests.append({
        "phase": "0A.2", "hypothesis": "H0_degradation", "test": "Chain both_step1 n=672 D10-A vs D3 SR",
        "effect": ch_a["cells"]["both_step1"]["sr_B_minus_A"]["diff_pp"], "unit": "pp",
        "p_raw": ch_a["cells"]["both_step1"]["sr_B_minus_A"]["mcnemar_p"],
    })
    mt_tests.append({
        "phase": "0A.2", "hypothesis": "H0_degradation", "test": "Chain telemetry n=173 2nd-tgt 1st-approach",
        "effect": bt["paired_tests_d10a_minus_d3"]["second_target_first_approach_diff_pp"], "unit": "pp",
        "p_raw": bt["paired_tests_d10a_minus_d3"]["second_target_first_approach_mcnemar_p"],
    })

    # Phase 0C primary tests (W_joint r=16, 32 vs rand_orth_20)
    for r in ("16", "32"):
        ro_c1 = p0c["phase0c1_local_exec"]["by_rank"][r]["rand_orth_20"]
        ro_d63 = p0c["phase0c2_macro_addressing"]["d63"]["by_rank"][r]["rand_orth_20"]
        ro_ch = p0c["phase0c2_macro_addressing"]["chain"]["by_rank"][r]["rand_orth_20"]
        wj1 = p0c["phase0c1_local_exec"]["by_rank"][r]["W_joint"]
        wj_d63 = p0c["phase0c2_macro_addressing"]["d63"]["by_rank"][r]["W_joint"]
        wj_ch = p0c["phase0c2_macro_addressing"]["chain"]["by_rank"][r]["W_joint"]

        m3_pz = _micro3_from_mm(wj1["Pz_op"]["diff_4regimes"]["macro_mid_micro"])
        mt_tests.append({
            "phase": "0C.1", "hypothesis": "H2_subspace", "test": f"W_joint r={r} Pz Micro3 vs rand_orth_20",
            "effect": round(m3_pz - ro_c1["Pz_op"]["micro_all"]["mean"], 4), "unit": "R2",
            "p_raw": _two_sided_p_from_z(m3_pz, ro_c1["Pz_op"]["micro_all"]["mean"], ro_c1["Pz_op"]["micro_all"]["std"]),
        })
        sw_ip = wj_d63["I_minus_P_z_op"]["all_heldout"]["bal3_all_switch"]
        mt_tests.append({
            "phase": "0C.2", "hypothesis": "H2_subspace", "test": f"W_joint r={r} (I-P)z D6.3 Bal3Sw vs rand_orth_20",
            "effect": round(sw_ip - ro_d63["I_minus_P_z_op"]["all_heldout"]["bal3_all_switch"]["mean"], 4), "unit": "SwScore",
            "p_raw": _two_sided_p_from_z(sw_ip, ro_d63["I_minus_P_z_op"]["all_heldout"]["bal3_all_switch"]["mean"], ro_d63["I_minus_P_z_op"]["all_heldout"]["bal3_all_switch"]["std"]),
        })
        sbg_ip = wj_ch["I_minus_P_z_op"]["same_bg_margin"]
        mt_tests.append({
            "phase": "0C.2", "hypothesis": "H2_subspace", "test": f"W_joint r={r} (I-P)z Chain SameBG vs rand_orth_20",
            "effect": round(sbg_ip - ro_ch["I_minus_P_z_op"]["same_bg_margin"]["mean"], 4), "unit": "margin",
            "p_raw": _two_sided_p_from_z(sbg_ip, ro_ch["I_minus_P_z_op"]["same_bg_margin"]["mean"], ro_ch["I_minus_P_z_op"]["same_bg_margin"]["std"]),
        })

    # Phase 0D primary tests (W_joint r=32 M3 vs M0_A and vs M4 on forward_pred & G_M3)
    for fam_q, fam_fp in (
        ("combo_xloc_container__fg_pool", "combo_xloc_container"),
        ("combo_xloc_stage__fg_pool", "combo_xloc_stage"),
        ("chain_xscene_stage__fg_pool", "chain_xscene_stage"),
        ("chain_xobj_xscene_stage__fg_pool", "chain_xobj_xscene_stage"),
    ):
        v32 = p0d["d10a_quadruples"][fam_q]["by_rank"]["32"]["W_joint"]
        ed = v32["mse_decomp"]
        mt_tests.append({
            "phase": "0D", "hypothesis": "H3_analogy", "test": f"W_joint r=32 {fam_fp} G_M3 vs 0 (negative=worse than A)",
            "effect": ed["M3_net_G"], "unit": "sqL2",
            "p_raw": _two_sided_p_from_ci(ed["M3_net_G"], ed["M3_net_G_ci95"]),
        })
        fp3 = p0d["forward_pred_future_gain"]["d10_diff"][fam_fp]["by_rank"]["32"]["W_joint"]["M3"]
        mt_tests.append({
            "phase": "0D", "hypothesis": "H3_analogy", "test": f"W_joint r=32 {fam_fp} fwd_pred M3 vs M1_D",
            "effect": fp3["gain_vs_M1"], "unit": "loss",
            "p_raw": _two_sided_p_from_ci(fp3["gain_vs_M1"], fp3["gain_vs_M1_ci95"]),
        })

    # Phase 0F primary tests (LocalExec far-near for H1, Same-Traj Sibling & C4 hijack for H4)
    for bm in ("combination", "chain"):
        for m in ("d3_cell_reuse", "d10_diff"):
            c = p0f[bm]["models"][m]["contrasts"]
            le = c["local_exec_diff_far_minus_near_full"]
            mt_tests.append({
                "phase": "0F", "hypothesis": "H1_local_ctrl", "test": f"{bm} {m} C6_far - C6_near MSE10",
                "effect": le["mean"], "unit": "MSE10", "p_raw": _two_sided_p_from_ci(le["mean"], le["ci95"]),
            })
            c23 = p0f[bm]["models"][m]["protocol_b_matched_K2"]["B_C23_sibling_choice_sym"]
            mt_tests.append({
                "phase": "0F", "hypothesis": "H4_addressing", "test": f"{bm} {m} C23_sym posAttn vs 0.50",
                "effect": round(c23["correct_stage_attn_share"] - 0.5, 4), "unit": "prob",
                "p_raw": _two_sided_p_from_ci(c23["correct_stage_attn_share"] - 0.5, c23["correct_stage_attn_share_ci95"]),
            })
            cf = c["counterfactual_following"]["damage_mse_c4_minus_c1"]
            mt_tests.append({
                "phase": "0F", "hypothesis": "H4_addressing", "test": f"{bm} {m} C4_SimBG - C1 MSE10",
                "effect": cf["mean"], "unit": "MSE10", "p_raw": _two_sided_p_from_ci(cf["mean"], cf["ci95"]),
            })

    p_raw_list = [t["p_raw"] for t in mt_tests]
    q_bh = _bh_fdr(p_raw_list)
    p_holm = _holm_bonferroni(p_raw_list)
    for t, qb, ph in zip(mt_tests, q_bh, p_holm):
        t["p_raw"] = round(float(t["p_raw"]), 6)
        t["q_bh_fdr"] = qb
        t["p_holm"] = ph
    _write_csv(TABLES_DIR / "table_multiple_testing_fdr.csv", mt_tests)

    # =========================================================================
    # 3. Generate 6 Publication-Quality Figures
    # =========================================================================
    # --- FIG 1: Phase 0A Closed-Loop Audit ---
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6))
    # 1A: 4x4 Transition Matrix (D3 -> D10-A)
    cats = ["Success", "wrong_bowl", "wrong_place", "no_grasp"]
    short_cats = ["Success", "Wrong\nBowl", "Wrong\nPlace", "No\nGrasp"]
    mat = np.array([[s_co["matrix_row_A_col_B"][r][c] for c in cats] for r in cats], dtype=float)
    im = axes[0].imshow(mat, cmap="Blues", aspect="auto")
    for i in range(4):
        for j in range(4):
            val = int(mat[i, j])
            axes[0].text(j, i, str(val), ha="center", va="center",
                         color="white" if val > 180 else "black", fontweight="bold" if (i == 0 and j == 2) or (i == 2 and j == 0) else "normal")
    axes[0].set_xticks(range(4)); axes[0].set_xticklabels(short_cats)
    axes[0].set_yticks(range(4)); axes[0].set_yticklabels(short_cats)
    axes[0].set_xlabel("D10-A Outcome (N=1,000)")
    axes[0].set_ylabel("D3 Outcome (N=1,000)")
    axes[0].set_title("A. Combination 4×4 Paired Transitions\n(157/164 lost wins → wrong_place)")

    # 1B: Per-task ΔSR (all 10 tasks)
    t_labels = [_short_combo_task(t) for t, _ in task_items]
    d10a_d = [v["d10a_vs_d3"]["diff_pp"] for _, v in task_items]
    d10b_d = [v["d10b_vs_d3"]["diff_pp"] for _, v in task_items]
    y = np.arange(len(t_labels))
    axes[1].barh(y - 0.18, d10a_d, height=0.35, label="D10-A − D3", color=["#d62728" if x <= -20 else "#1f77b4" for x in d10a_d])
    axes[1].barh(y + 0.18, d10b_d, height=0.35, label="D10-B − D3", color="#ff7f0e", alpha=0.65)
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set_yticks(y); axes[1].set_yticklabels(t_labels, fontsize=7.5)
    axes[1].set_xlabel("Paired ΔSR (pp, n=100/task)")
    axes[1].set_title("B. All-10 Combination Tasks ΔSR\n(2 tasks = −66 eps; other 8 = +18 eps)")
    axes[1].legend(loc="lower right", frameon=False)

    # 1C: Goal Chain Selection-Bias Decomposition + Paired Telemetry
    dec = ch_a["naive_conditional_decomp"]
    bars_lbl = ["Naive Gap\n(60.8 vs\n68.7%)", "True Paired\n(both_S1,\nn=672)", "Selection\nBias\n(177 new)", "Telemetry\n2nd-Tgt\n1st-App"]
    bars_val = [dec["naive_gap_pp"], dec["true_paired_gap_on_both_step1_pp"], dec["selection_bias_total_pp"], bt["paired_tests_d10a_minus_d3"]["second_target_first_approach_diff_pp"]]
    cols = ["#4c566a", "#d62728", "#e69f00", "#9467bd"]
    axes[2].bar(range(4), bars_val, color=cols, width=0.58)
    axes[2].axhline(0, color="black", lw=0.8)
    for i, v in enumerate(bars_val):
        axes[2].text(i, v - 0.6 if v < 0 else v + 0.3, f"{v:+.2f} pp", ha="center", va="top" if v < 0 else "bottom", fontsize=8, fontweight="bold")
    axes[2].set_xticks(range(4)); axes[2].set_xticklabels(bars_lbl, fontsize=7.5)
    axes[2].set_ylabel("D10-A − D3 (percentage points)")
    axes[2].set_ylim(-10.5, 1.5)
    axes[2].set_title("C. Goal Chain Step-1 Selection Bias\n(41.9% of −7.93pp gap is selection bias)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_phase0a_closed_loop_audit.png")
    plt.close(fig)

    # --- FIG 2: Phase 0B Subspace Geometry ---
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    # 2A: Cumulative SV energy vs rank
    rs_num = [8, 16, 32, 64, 128]
    for nm, sty in (("W_coarse", "-o"), ("W_mid", "-s"), ("W_fine_ssm", "-^"), ("W_fine_vis", "--v"), ("W_fine", "--d"), ("W_joint", "-P")):
        ys = [p0b["head_svd"][nm]["cum_energy_at_r"][str(r)] for r in rs_num]
        axes[0].plot(rs_num, ys, sty, label=f"{nm} (er={p0b['head_svd'][nm]['erank']:.1f})", lw=1.6, ms=4.5)
    axes[0].set_xscale("log", base=2); axes[0].set_xticks(rs_num); axes[0].set_xticklabels([str(r) for r in rs_num])
    axes[0].set_xlabel("Subspace Rank r"); axes[0].set_ylabel("Cumulative Singular Energy")
    axes[0].set_title("A. Diff-Head SVD Spectra (D10-A)")
    axes[0].legend(fontsize=7.2, frameon=False)
    axes[0].grid(alpha=0.25)

    # 2B: Pairwise subspace overlap at r=32
    ov_names = ["W_coarse", "W_mid", "W_fine_ssm", "W_fine_vis", "W_fine", "W_joint", "pca_top", "sup_local_cca", "sup_resid_cca"]
    ov_short = ["W_crs", "W_mid", "W_ssm", "W_vis", "W_fin", "W_jnt", "PCA", "CCA_loc", "CCA_res"]
    pg32 = p0b["pairwise_geometry"]["32"]
    ov_mat = np.eye(len(ov_names))
    for i, a in enumerate(ov_names):
        for j, b in enumerate(ov_names):
            if i == j:
                continue
            k1, k2 = f"{a}__vs__{b}", f"{b}__vs__{a}"
            rec = pg32.get(k1) or pg32.get(k2)
            if rec:
                ov_mat[i, j] = rec["overlap_tr_over_r"]
    im2 = axes[1].imshow(ov_mat, cmap="YlGnBu", vmin=0, vmax=1)
    for i in range(len(ov_names)):
        for j in range(len(ov_names)):
            axes[1].text(j, i, f"{ov_mat[i, j]:.2f}", ha="center", va="center",
                         fontsize=6.5, color="white" if ov_mat[i, j] > 0.55 else "black")
    axes[1].set_xticks(range(len(ov_names))); axes[1].set_xticklabels(ov_short, rotation=45, ha="right", fontsize=7.5)
    axes[1].set_yticks(range(len(ov_names))); axes[1].set_yticklabels(ov_short, fontsize=7.5)
    axes[1].set_title("B. Subspace Overlap ||UᵀV||²_F / r (r=32)\n(Random expectation = 0.083)")

    # 2C: Holdout D10-A / D3 variance ratio inside P vs outside P (r=32)
    vcands = ["W_coarse", "W_mid", "W_fine_ssm", "W_fine_vis", "W_fine", "W_joint", "pca_top", "diff_low_sv"]
    in_r = [p0b["explained_var_holdout"]["32"][c]["d10a_to_d3_var_ratio_in_P"] for c in vcands]
    out_r = [p0b["explained_var_holdout"]["32"][c]["d10a_to_d3_var_ratio_in_I_minus_P"] for c in vcands]
    x = np.arange(len(vcands))
    axes[2].bar(x - 0.19, in_r, width=0.36, label="Inside P (D10-A/D3 var)", color="#d62728")
    axes[2].bar(x + 0.19, out_r, width=0.36, label="Outside P: I−P", color="#4c78a8")
    axes[2].axhline(1.0, color="gray", ls="--", lw=0.8)
    axes[2].set_xticks(x); axes[2].set_xticklabels([c.replace("W_", "").replace("diff_low_sv", "low_sv") for c in vcands], rotation=35, ha="right", fontsize=7.5)
    axes[2].set_ylabel("Variance Ratio (D10-A / D3)")
    axes[2].set_ylim(0, 3.55)
    axes[2].set_title("C. Variance Expansion Localization (r=32)\n(z_op/z_ctx ratio: D3 1.10 → D10-A 1.49)")
    axes[2].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_phase0b_subspace_geometry.png")
    plt.close(fig)

    # --- FIG 3: Phase 0C Local vs Macro Separability ---
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.6))
    c32 = p0c["phase0c1_local_exec"]["by_rank"]["32"]
    d32 = p0c["phase0c2_macro_addressing"]["d63"]["by_rank"]["32"]
    ch32 = p0c["phase0c2_macro_addressing"]["chain"]["by_rank"]["32"]
    p_cands = ["W_coarse", "W_mid", "W_fine_ssm", "W_fine_vis", "W_fine", "W_joint", "pca_top", "pca_eqvar", "diff_low_sv", "sup_local_cca"]
    p_lbl = ["W_crs", "W_mid", "W_ssm", "W_vis", "W_fin", "W_jnt", "PCA", "PCA_eq", "lowSV", "CCA*"]

    # 3A: Local execution Pz vs (I-P)z (Micro3 & ST_Resid vz)
    pz_m3 = [_micro3_from_mm(c32[c]["Pz_op"]["diff_4regimes"]["macro_mid_micro"]) for c in p_cands]
    ip_m3 = [_micro3_from_mm(c32[c]["I_minus_P_z_op"]["diff_4regimes"]["macro_mid_micro"]) for c in p_cands]
    ro_pz = c32["rand_orth_20"]["Pz_op"]["micro_all"]["mean"]
    ro_ip = c32["rand_orth_20"]["I_minus_P_z_op"]["micro_all"]["mean"]
    base_m3 = _micro3_from_mm(c01_b["d10a_z_op"]["diff_4regimes"]["macro_mid_micro"])
    x = np.arange(len(p_cands))
    axes[0].bar(x - 0.19, pz_m3, width=0.36, label="Pz_op (Micro 3-target R²)", color="#1f77b4")
    axes[0].bar(x + 0.19, ip_m3, width=0.36, label="(I−P)z_op (after removal)", color="#ff7f0e")
    axes[0].axhline(ro_pz, color="#1f77b4", ls="--", lw=1.0, label=f"Rand-20 Pz ({ro_pz:.3f})")
    axes[0].axhline(base_m3, color="black", ls=":", lw=1.0, label=f"Orig z_op ({base_m3:.3f})")
    axes[0].set_xticks(x); axes[0].set_xticklabels(p_lbl, rotation=38, ha="right", fontsize=7.5)
    axes[0].set_ylabel("Linear Diff R² (Micro 3-Target)")
    axes[0].set_ylim(0, 0.88)
    axes[0].set_title("A. 0C.1 Local Exec Capture vs Removal (r=32)\n(Removing P barely drops Micro; PCA beats W_joint)")
    axes[0].legend(fontsize=6.8, frameon=False, loc="upper center", ncol=2)

    # 3B: Macro addressing tradeoff (D6.3 Bal3 SwitchScore vs Chain SameBG Margin for (I-P)z_op)
    sw_d3 = c02_d63_b["d3_z_op"]["all_heldout"]["bal3_all_switch"]
    sbg_d3 = c02_ch_b["d3_z_op"]["same_bg_margin"]
    sw_d10 = c02_d63_b["d10a_z_op"]["all_heldout"]["bal3_all_switch"]
    sbg_d10 = c02_ch_b["d10a_z_op"]["same_bg_margin"]
    axes[1].scatter([sw_d3], [sbg_d3], marker="*", s=160, color="#2ca02c", zorder=5, label="D3 z_op")
    axes[1].scatter([sw_d10], [sbg_d10], marker="X", s=110, color="#d62728", zorder=5, label="D10-A z_op")
    for c, lb in zip(p_cands, p_lbl):
        sx = d32[c]["I_minus_P_z_op"]["all_heldout"]["bal3_all_switch"]
        sy = ch32[c]["I_minus_P_z_op"]["same_bg_margin"]
        col = "#9467bd" if c == "pca_top" else ("#1f77b4" if c.startswith("W_") else "#7f7f7f")
        axes[1].scatter([sx], [sy], s=50, color=col, alpha=0.85)
        off_xy = (-22, -10) if c == "W_coarse" else (4, 3)
        axes[1].annotate(lb, (sx, sy), xytext=off_xy, textcoords="offset points", fontsize=7)
    ro_sx = d32["rand_orth_20"]["I_minus_P_z_op"]["all_heldout"]["bal3_all_switch"]["mean"]
    ro_sy = ch32["rand_orth_20"]["I_minus_P_z_op"]["same_bg_margin"]["mean"]
    axes[1].scatter([ro_sx], [ro_sy], marker="s", s=55, color="black", label="Rand-20 (I−P)z")
    axes[1].set_xlabel("D6.3 Bal3 SwitchScore (All Heldout)")
    axes[1].set_ylabel("Chain Val SameBG Stage Margin")
    axes[1].set_title("B. 0C.2 Macro Addressing Recovery (r=32)\n(PCA beats W_joint on D6.3; none recovers Chain)")
    axes[1].legend(fontsize=7.2, frameon=False, loc="upper left")
    axes[1].grid(alpha=0.25)

    # 3C: Incremental value of Pz_op given z_ctx (D6.1 Val All8, RMR, PairDiff)
    views_lbl = ["D3\nz_op", "D3\nz_ctx", "D10A\nz_op", "D10A\nz_ctx", "[ctx,\nPz_jnt]", "[ctx,\n(I-P)z]", "D10A\nfull"]
    all8_v = [
        c01_b["d3_z_op"]["d61"]["val_all8_r2"], c01_b["d3_z_ctx"]["d61"]["val_all8_r2"],
        c01_b["d10a_z_op"]["d61"]["val_all8_r2"], c01_b["d10a_z_ctx"]["d61"]["val_all8_r2"],
        c32["W_joint"]["ctx_plus_Pz_op"]["d61"]["val_all8_r2"], c32["W_joint"]["ctx_plus_I_minus_P_z_op"]["d61"]["val_all8_r2"],
        c01_b["d10a_full"]["d61"]["val_all8_r2"],
    ]
    rmr_v = [
        c01_b["d3_z_op"]["d61"]["val_rel_mom_resid_r2"], c01_b["d3_z_ctx"]["d61"]["val_rel_mom_resid_r2"],
        c01_b["d10a_z_op"]["d61"]["val_rel_mom_resid_r2"], c01_b["d10a_z_ctx"]["d61"]["val_rel_mom_resid_r2"],
        c32["W_joint"]["ctx_plus_Pz_op"]["d61"]["val_rel_mom_resid_r2"], c32["W_joint"]["ctx_plus_I_minus_P_z_op"]["d61"]["val_rel_mom_resid_r2"],
        c01_b["d10a_full"]["d61"]["val_rel_mom_resid_r2"],
    ]
    pd_v = [
        c01_b["d3_z_op"]["d61"]["val_pair_diff_r2"], c01_b["d3_z_ctx"]["d61"]["val_pair_diff_r2"],
        c01_b["d10a_z_op"]["d61"]["val_pair_diff_r2"], c01_b["d10a_z_ctx"]["d61"]["val_pair_diff_r2"],
        c32["W_joint"]["ctx_plus_Pz_op"]["d61"]["val_pair_diff_r2"], c32["W_joint"]["ctx_plus_I_minus_P_z_op"]["d61"]["val_pair_diff_r2"],
        c01_b["d10a_full"]["d61"]["val_pair_diff_r2"],
    ]
    x3 = np.arange(len(views_lbl))
    axes[2].bar(x3 - 0.25, all8_v, width=0.25, label="D6.1 Val All-8 R²", color="#2b6cb0")
    axes[2].bar(x3, rmr_v, width=0.25, label="RelMomRes R²", color="#e69f00")
    axes[2].bar(x3 + 0.25, pd_v, width=0.25, label="PairDiff R²", color="#2ca02c")
    axes[2].set_xticks(x3); axes[2].set_xticklabels(views_lbl, fontsize=7.2)
    axes[2].set_ylabel("R² (Combo Val 5-fold)")
    axes[2].set_title("C. Marginal Value of Pz_op Given z_ctx (r=32)\n(z_ctx dominates PairDiff; Pz_jnt adds +0.001 All-8)")
    axes[2].legend(fontsize=7.0, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_phase0c_separability.png")
    plt.close(fig)

    # --- FIG 4: Phase 0D Low-Rank Analogy vs Direct Factor Swap ---
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5))
    fams_q = ["combo_xloc_container__fg_pool", "combo_xloc_stage__fg_pool", "chain_xscene_stage__fg_pool", "chain_xobj_xscene_stage__fg_pool"]
    fams_fp = ["combo_xloc_container", "combo_xloc_stage", "chain_xscene_stage", "chain_xobj_xscene_stage"]
    fam_s = ["Combo\nxLoc Cont", "Combo\nxLoc Stg", "Chain\nxScene Stg", "Chain\nxObj xSc"]
    x4 = np.arange(4)

    # 4A: Projected cosine vs 0.30 target
    for off, nm, lbl, col in ((-0.27, "W_joint", "W_joint (r=32)", "#1f77b4"),
                              (-0.09, "W_fine", "W_fine (r=32)", "#17becf"),
                              (0.09, "pca_top", "pca_top (r=32)", "#9467bd"),
                              (0.27, "M6_rand_orth_20", "Rand-20 (r=32)", "#7f7f7f")):
        vals = [
            p0d["d10a_quadruples"][f]["by_rank"]["32"][nm]["proj_cos"]["mean"]
            if nm == "M6_rand_orth_20"
            else p0d["d10a_quadruples"][f]["by_rank"]["32"][nm]["proj_space"]["rel_cos"]
            for f in fams_q
        ]
        axes[0].bar(x4 + off, vals, width=0.17, label=lbl, color=col)
    axes[0].axhline(0.30, color="#d62728", ls="--", lw=1.2, label="Route-A target (0.30)")
    axes[0].set_xticks(x4); axes[0].set_xticklabels(fam_s)
    axes[0].set_ylabel("cos(P(z_B−z_A), P(z_D−z_C))")
    axes[0].set_title("A. Projected Analogy Cosine (r=32)\n(W_joint < 0.30 everywhere; loses to PCA & Rand)")
    axes[0].legend(fontsize=6.8, frameon=False)

    # 4B: Exact MSE Decomposition G_M3 = 2<Px,Py> - ||Py||^2 vs G_M4 (W_joint r=32)
    dir_t = [p0d["d10a_quadruples"][f]["by_rank"]["32"]["W_joint"]["mse_decomp"]["M3_dir_gain_2PxPy"] for f in fams_q]
    cost_t = [-p0d["d10a_quadruples"][f]["by_rank"]["32"]["W_joint"]["mse_decomp"]["M3_norm_cost_Py_sq"] for f in fams_q]
    gm3 = [p0d["d10a_quadruples"][f]["by_rank"]["32"]["W_joint"]["mse_decomp"]["M3_net_G"] for f in fams_q]
    gm4 = [p0d["d10a_quadruples"][f]["by_rank"]["32"]["W_joint"]["mse_decomp"]["M4_net_G"] for f in fams_q]
    axes[1].bar(x4 - 0.27, dir_t, width=0.17, label="2⟨Px,Py⟩ (dir gain)", color="#2ca02c")
    axes[1].bar(x4 - 0.09, cost_t, width=0.17, label="−||Py||² (norm cost)", color="#d62728")
    axes[1].bar(x4 + 0.09, gm3, width=0.17, label="Net G_M3 (Analogy)", color="#ff7f0e")
    axes[1].bar(x4 + 0.27, gm4, width=0.17, label="Net G_M4 (Swap)", color="#1f77b4")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xticks(x4); axes[1].set_xticklabels(fam_s)
    axes[1].set_ylabel("Squared-L2 Improvement vs A")
    axes[1].set_title("B. Exact Error Decomposition (W_joint r=32)\n(C noise ||Py||² overwhelms dir; M4 swap > 0)")
    axes[1].legend(fontsize=6.8, frameon=False)

    # 4C: Frozen forward_pred future loss improvement over M0_A (higher = better)
    fp_d = p0d["forward_pred_future_gain"]["d10_diff"]
    m1_g = [fp_d[f]["base"]["M0_A"]["loss"] - fp_d[f]["base"]["M1_D"]["loss"] for f in fams_fp]
    m2_g = [fp_d[f]["base"]["M2_full"]["gain_vs_M0"] for f in fams_fp]
    m3_wj = [fp_d[f]["by_rank"]["32"]["W_joint"]["M3"]["gain_vs_M0"] for f in fams_fp]
    m4_wj = [fp_d[f]["by_rank"]["32"]["W_joint"]["M4"]["gain_vs_M0"] for f in fams_fp]
    m4_pc = [fp_d[f]["by_rank"]["32"]["pca_top"]["M4"]["gain_vs_M0"] for f in fams_fp]
    axes[2].bar(x4 - 0.30, m1_g, width=0.14, label="M1 Donor D", color="#2ca02c")
    axes[2].bar(x4 - 0.15, m2_g, width=0.14, label="M2 Full Analogy", color="#7f7f7f")
    axes[2].bar(x4, m3_wj, width=0.14, label="M3 W_joint(32)", color="#ff7f0e")
    axes[2].bar(x4 + 0.15, m4_wj, width=0.14, label="M4 W_joint(32)", color="#1f77b4")
    axes[2].bar(x4 + 0.30, m4_pc, width=0.14, label="M4 PCA(32)", color="#9467bd")
    axes[2].axhline(0, color="black", lw=0.8)
    axes[2].set_xticks(x4); axes[2].set_xticklabels(fam_s)
    axes[2].set_ylabel("Future Loss Reduction vs M0_A (↑ better)")
    axes[2].set_title("C. Frozen forward_pred Gain (D10-A)\n(M1 Donor D & M4 PCA beat W_joint M3)")
    axes[2].legend(fontsize=6.8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_phase0d_analogy_vs_swap.png")
    plt.close(fig)

    # --- FIG 5: Phase 0E Frozen Policy KV-Split Interventions ---
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5))
    # 5A: Combination r=32 KV vs K_only vs V_only ΔMSE10
    e_c = p0e["combination"]
    i_keys = ["E1_scale", "W_coarse", "W_mid", "W_fine", "W_joint", "pca_top", "diff_low_sv", "rand_eqE"]
    i_lbl = ["E1\n0.74×", "W_crs", "W_mid", "W_fin", "W_jnt", "PCA\ntop", "lowSV", "Rand\neq-E"]
    def _get_dm(bm_d, key, md):
        if key == "E1_scale":
            return bm_d["E1_energy_scale_d3"][md]["delta_mse10_vs_E0"] * 1e3
        if key == "rand_eqE":
            return bm_d["E5_random_controls"]["32"]["equal_energy_5"][md]["delta_mse10_mean"] * 1e3
        return bm_d["E2_E6_remove_subspace"]["32"][key][md]["delta_mse10_vs_E0"] * 1e3
    x5 = np.arange(len(i_keys))
    axes[0].bar(x5 - 0.25, [_get_dm(e_c, k, "KV") for k in i_keys], width=0.25, label="KV (both)", color="#1f77b4")
    axes[0].bar(x5, [_get_dm(e_c, k, "K_only") for k in i_keys], width=0.25, label="Key-only", color="#d62728")
    axes[0].bar(x5 + 0.25, [_get_dm(e_c, k, "V_only") for k in i_keys], width=0.25, label="Value-only", color="#2ca02c")
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_xticks(x5); axes[0].set_xticklabels(i_lbl, fontsize=7.5)
    axes[0].set_ylabel("ΔMSE10 vs E0 (×10⁻³, ↓ better)")
    axes[0].set_title("A. Combination KV-Split Ablation (r=32)\n(PCA_top Key-only dominates; W_joint/W_fine ≈ 0)")
    axes[0].legend(fontsize=7.2, frameon=False)

    # 5B: E3 alpha sweep on W_joint r=32 (Combo & Chain)
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    for bm_k, col, mk in (("combination", "#1f77b4", "o"), ("chain", "#d62728", "s")):
        sw = p0e[bm_k]["E3_alpha_sweep"]["32"]["W_joint"]
        axes[1].plot(alphas, [sw[f"{a:.2f}"]["KV"]["delta_mse10_vs_E0"] * 1e3 for a in alphas], f"-{mk}", color=col, label=f"{bm_k} KV")
        axes[1].plot(alphas, [sw[f"{a:.2f}"]["K_only"]["delta_mse10_vs_E0"] * 1e3 for a in alphas], f"--{mk}", color=col, alpha=0.65, label=f"{bm_k} K_only")
        axes[1].plot(alphas, [sw[f"{a:.2f}"]["V_only"]["delta_mse10_vs_E0"] * 1e3 for a in alphas], f":{mk}", color=col, alpha=0.65, label=f"{bm_k} V_only")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xlabel("Attenuation α in (I−P)z + αPz")
    axes[1].set_ylabel("ΔMSE10 vs E0 (×10⁻³)")
    axes[1].set_title("B. E3 Continuous Attenuation (W_joint r=32)\n(No improvement at any α; K-only does not help)")
    axes[1].legend(fontsize=6.8, frameon=False, ncol=2)
    axes[1].grid(alpha=0.25)

    # 5C: Action-Delta L2 & ΔMSE10 scale comparison: E4 Swap vs WrongDemo vs NoDemo (Combination)
    e4_c = p0e["combination"]["E4_matched_stage_Pz_swap"]
    cmp_lbl = ["E4 Swap\nW_fine(32)", "E4 Swap\nW_joint(32)", "E4 Swap\nPCA(32)", "E4 Swap\nFull z_op", "Wrong\nDemo", "No\nDemo"]
    cmp_dm = [
        e4_c["32"]["W_fine"]["KV"]["delta_mse10_vs_E0"] * 1e3,
        e4_c["32"]["W_joint"]["KV"]["delta_mse10_vs_E0"] * 1e3,
        e4_c["32"]["pca_top"]["KV"]["delta_mse10_vs_E0"] * 1e3,
        e4_c["full_zop_stage_swap"]["KV"]["delta_mse10_vs_E0"] * 1e3,
        (e_c["E0_orig"]["cross_mse10"] * (e_c["E0_orig"]["wrong_over_cross"] - 1.0)) * 1e3,
        (e_c["nodemo_mse10"] - e_c["E0_orig"]["cross_mse10"]) * 1e3,
    ]
    axes[2].bar(range(6), cmp_dm, color=["#17becf", "#1f77b4", "#9467bd", "#ff7f0e", "#d62728", "#4c566a"], width=0.58)
    for i, v in enumerate(cmp_dm):
        axes[2].text(i, max(v, 0) + 1.0, f"{v:+.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[2].set_xticks(range(6)); axes[2].set_xticklabels(cmp_lbl, fontsize=7.2)
    axes[2].set_ylabel("ΔMSE10 vs E0 (×10⁻³)")
    axes[2].set_ylim(-2, 60)
    axes[2].set_title("C. E4 Matched-Stage Swap vs Demo Identity\n(Swapping Pz ≈ 0 vs +22.6 WrongDemo / +52.3 NoDemo)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_phase0e_kv_interventions.png")
    plt.close(fig)

    # --- FIG 6: Phase 0F Conditional Reuse & Same-BG Addressing ---
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.6))
    conds = [
        ("C1_correct_full", "C1\nCorr"), ("C6_samegoal_nearexec_full", "C6n\nNear"), ("C6_samegoal_diffexec_full", "C6f\nFar"),
        ("C2_correct_stage_masked", "C2m\nPosStg"), ("C5_sameop_diffscene_full", "C5\nxScOp"),
        ("C3_wrong_stage_sibling_masked", "C3m\nNegSib"), ("C4_simbg_difftarget_full", "C4\nSimBG"),
        ("C7_random_full", "C7\nRand"), ("C8_nodemo", "C8\nNoDemo"),
    ]
    x6 = np.arange(len(conds))
    # 6A: Combination 8-condition MSE10
    for off, m, lbl, col in ((-0.25, "d3_cell_reuse", "D3", "#2ca02c"), (0.0, "d10_diff", "D10-A", "#1f77b4"), (0.25, "d10_relational", "D10-B", "#ff7f0e")):
        ys = [p0f["combination"]["models"][m]["protocol_a_full"][ck]["mse10"] * 1e3 for ck, _ in conds]
        axes[0].bar(x6 + off, ys, width=0.25, label=lbl, color=col)
    axes[0].set_xticks(x6); axes[0].set_xticklabels([l for _, l in conds], fontsize=7)
    axes[0].set_ylabel("Action MSE10 (×10⁻³)")
    axes[0].set_title("A. Combination 8-Condition Profile\n(C6_far ≈ C6_near; C2m/C3m & C1→C2m gap large)")
    axes[0].legend(frameon=False)

    # 6B: Goal Chain 8-condition MSE10 (highlighting C4_SimBG >> C7_Rand hijack!)
    for off, m, lbl, col in ((-0.25, "d3_cell_reuse", "D3", "#2ca02c"), (0.0, "d10_diff", "D10-A", "#1f77b4"), (0.25, "d10_relational", "D10-B", "#ff7f0e")):
        ys = [p0f["chain"]["models"][m]["protocol_a_full"][ck]["mse10"] * 1e3 for ck, _ in conds]
        axes[1].bar(x6 + off, ys, width=0.25, label=lbl, color=col)
    axes[1].set_xticks(x6); axes[1].set_xticklabels([l for _, l in conds], fontsize=7)
    axes[1].set_ylabel("Action MSE10 (×10⁻³)")
    axes[1].set_title("B. Goal Chain 8-Condition Profile\n(Same-BG C4 hijacks 1.5–1.6× worse than Random C7!)")
    axes[1].legend(frameon=False)

    # 6C: Order-counterbalanced K=2 Sibling & Target Addressing (Attention Share vs 50% chance)
    g_lbl = ["Combo\nSibling\n(C23)", "Combo\nTarget\n(C14)", "Chain\nSibling\n(C23)", "Chain\nTarget\n(C14)"]
    xg = np.arange(4)
    for off, m, lbl, col in ((-0.25, "d3_cell_reuse", "D3", "#2ca02c"), (0.0, "d10_diff", "D10-A", "#1f77b4"), (0.25, "d10_relational", "D10-B", "#ff7f0e")):
        vals = [
            p0f["combination"]["models"][m]["protocol_b_matched_K2"]["B_C23_sibling_choice_sym"]["correct_stage_attn_share"] * 100,
            p0f["combination"]["models"][m]["protocol_b_matched_K2"]["B_C14_target_choice_sym"]["correct_target_attn_share"] * 100,
            p0f["chain"]["models"][m]["protocol_b_matched_K2"]["B_C23_sibling_choice_sym"]["correct_stage_attn_share"] * 100,
            p0f["chain"]["models"][m]["protocol_b_matched_K2"]["B_C14_target_choice_sym"]["correct_target_attn_share"] * 100,
        ]
        axes[2].bar(xg + off, vals, width=0.25, label=lbl, color=col)
    axes[2].axhline(50.0, color="#d62728", ls="--", lw=1.2, label="Chance (50%)")
    axes[2].set_ylim(42, 64)
    axes[2].set_xticks(xg); axes[2].set_xticklabels(g_lbl, fontsize=7.8)
    axes[2].set_ylabel("Reader Attention Share on Correct Chunk (%)")
    axes[2].set_title("C. Matched K=2 Order-Balanced Addressing\n(Only 51.8–55.2% on correct sibling; ~50–54% target)")
    axes[2].legend(fontsize=7.2, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig6_phase0f_cond_addressing.png")
    plt.close(fig)

    # =========================================================================
    # 4. Write Master Unified Summary JSON
    # =========================================================================
    summary = {
        "strict_non_test_fitting": True,
        "pre_registered_primary_ranks": [16, 32],
        "sensitivity_ranks": [8, 64, 128],
        "multiple_testing_fdr": mt_tests,
        "route_decision_checklist": {
            "route_A_lowrank_analogy": {
                "proj_cos_gt_030": False,
                "beats_pca_and_rand": False,
                "M3_beats_A_and_D_full384": False,
                "M3_beats_M4_and_M5": False,
                "fwd_pred_independent_gain_over_D": False,
                "verdict": "REJECTED",
            },
            "route_B_subspace_decoupling": {
                "P_enriches_local_over_pca": False,
                "remove_P_drops_local": False,
                "remove_P_recovers_macro_over_pca": False,
                "Pz_independent_policy_control_value": False,
                "verdict": "REJECTED_AS_STANDALONE",
            },
            "route_C_conditional_selective_reuse": {
                "info_present_in_768d": True,
                "same_traj_sibling_addressing_weak": True,
                "same_bg_difftarget_hijack_severe": True,
                "full_demo_stage_lift_low": True,
                "chain_xsc_op_reuse_weak": True,
                "verdict": "PRIMARY_MAINLINE_RECOMMENDED",
            },
            "route_D_factorized_conditional_reuse": {
                "local_diff_independent_policy_control": False,
                "K_only_removal_improves_routing": False,
                "verdict": "DEFERRED_NO_EVIDENCE_FOR_FACTORIZATION_ADDON",
            },
        },
        "artifacts": {
            "tables": sorted(str(p) for p in TABLES_DIR.glob("*.csv")),
            "figures": sorted(str(p) for p in FIGURES_DIR.glob("*.png")),
        },
    }
    with open(D101_OUTPUT_DIR / "d10_1_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[analyze_and_plot DONE] Tables: {len(summary['artifacts']['tables'])}, Figures: {len(summary['artifacts']['figures'])}")


if __name__ == "__main__":
    main()
