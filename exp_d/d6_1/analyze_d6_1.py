#!/usr/bin/env python3
"""D6.1 Master Aggregation & Statistical Synthesis (`exp_d/d6_1/outputs/d6_1_summary.json`)."""

from __future__ import annotations

import json
import math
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
from exp_d.d6.phase0_postgrasp_rollout import _mcnemar_exact_p
from exp_d.d6_1 import (
    D61_DIAG1_DIR,
    D61_DIAG2_DIR,
    D61_DIAG3_DIR,
    D61_DIAG4_DIR,
    D61_GT_DIR,
    D61_OUTPUT_DIR,
    MODEL_ORDER,
    MODEL_SPECS,
)


def _paired_cross_model_cf(rows_a: List[Dict[str, Any]], rows_b: List[Dict[str, Any]]) -> Dict[str, Any]:
    ma = {(r["prompt_mode"], r["task_idx"], r["layout"]): r for r in rows_a}
    mb = {(r["prompt_mode"], r["task_idx"], r["layout"]): r for r in rows_b}
    keys = sorted(set(ma.keys()) & set(mb.keys()))
    n = len(keys)
    n10 = sum(1 for k in keys if ma[k]["success"] and not mb[k]["success"])
    n01 = sum(1 for k in keys if (not ma[k]["success"]) and mb[k]["success"])
    sr_a = 100.0 * sum(1 for k in keys if ma[k]["success"]) / max(n, 1)
    sr_b = 100.0 * sum(1 for k in keys if mb[k]["success"]) / max(n, 1)
    return {
        "n": n,
        "sr_a_pct": round(sr_a, 2),
        "sr_b_pct": round(sr_b, 2),
        "diff_pp": round(sr_a - sr_b, 2),
        "n10": n10,
        "n01": n01,
        "mcnemar_p": round(_mcnemar_exact_p(n10, n01), 6),
    }


def main() -> None:
    gt_audit = json.loads((D61_GT_DIR / "gt_audit.json").read_text())
    d1 = json.loads((D61_DIAG1_DIR / "encoder_probe_summary.json").read_text())
    d2 = json.loads((D61_DIAG2_DIR / "downstream_flow_summary.json").read_text())
    d4 = json.loads((D61_DIAG4_DIR / "reuse_pairing_summary.json").read_text())

    d3_models: Dict[str, Any] = {}
    d3_rows: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for mk in MODEL_ORDER:
        sp = D61_DIAG3_DIR / mk / "summary.json"
        rp = D61_DIAG3_DIR / mk / "all_rows.json"
        if sp.is_file():
            d3_models[mk] = json.loads(sp.read_text())
        if rp.is_file():
            d3_rows[mk] = json.loads(rp.read_text())

    # Cross-model paired McNemar under `orig` on identical 108 post-grasp states (All / BiB / Non-BiB)
    cross_model_orig: Dict[str, Any] = {}
    if "lam_base" in d3_rows:
        for mk in d3_rows:
            if mk == "lam_base":
                continue
            ra = d3_rows[mk]["orig"]
            rb = d3_rows["lam_base"]["orig"]
            cross_model_orig[f"{mk}_vs_lam_base"] = {
                "all": _paired_cross_model_cf(ra, rb),
                "bib": _paired_cross_model_cf([r for r in ra if r["is_bib"]], [r for r in rb if r["is_bib"]]),
                "non_bib": _paired_cross_model_cf([r for r in ra if not r["is_bib"]], [r for r in rb if not r["is_bib"]]),
            }

    # Load historical N=1000 Combination eval results for context table
    d6_sum = json.loads((REPO_ROOT / "exp_d" / "d6" / "outputs" / "d6_summary.json").read_text())
    d52_sum = json.loads((REPO_ROOT / "exp_d" / "d5_2" / "outputs" / "d5_2_summary.json").read_text())
    combo_1000: Dict[str, Any] = {}
    for mk in ("raw_125hz", "lam_base", "d2_e38b", "d3_cell_reuse", "d6_proj", "d6_norm"):
        if mk in d6_sum.get("combo_splits", {}):
            sp = d6_sum["combo_splits"][mk]
            combo_1000[mk] = {
                "all_sr_pct": sp["pooled"]["sr_pct"],
                "cond_sr_pct": sp["pooled"]["cond_sr_pct"],
                "bib_sr_pct": sp["bowl_in_bowl"]["sr_pct"],
                "non_bib_sr_pct": sp["non_bowl_in_bowl"]["sr_pct"],
            }
    if "base_q4" in d52_sum.get("benchmarks", {}).get("combination", {}).get("metrics", {}):
        from exp_d.d4_4.analyze_and_report import _extract_combo_detailed_splits
        ev_dir = Path(d52_sum["benchmarks"]["combination"]["metrics"]["base_q4"]["h12"]["eval_dir"])
        if ev_dir.is_dir():
            sp = _extract_combo_detailed_splits(ev_dir)
            combo_1000["raw_5hz"] = {
                "all_sr_pct": sp["pooled"]["sr_pct"],
                "cond_sr_pct": sp["pooled"]["cond_sr_pct"],
                "bib_sr_pct": sp["bowl_in_bowl"]["sr_pct"],
                "non_bib_sr_pct": sp["non_bowl_in_bowl"]["sr_pct"],
            }

    # Print comprehensive summary tables for verification
    print("================ D6.1 MASTER SUMMARY ================", flush=True)
    print("\n--- [Context] Official Combination N=1000 Closed-Loop SR ---")
    for mk in MODEL_ORDER:
        c = combo_1000.get(mk, {})
        print("%-14s | All=%5.1f%% | cSR=%5.1f%% | BiB=%5.1f%% | NonBiB=%5.1f%%" % (
            mk, c.get("all_sr_pct", -1), c.get("cond_sr_pct", -1), c.get("bib_sr_pct", -1), c.get("non_bib_sr_pct", -1)
        ))

    print("\n--- [Part 1] Encoder Fidelity: Unseen-Task (5 Dynamic Targets excluding tiny-var dx/dy/dxy on BiB + All 8 Targets) ---")
    dyn5 = ["obj_goal_dz_cm", "descent_vz_cms", "time_to_release_s", "grip_open_rate_mms", "pre_contact_decel_cms"]
    xy3 = ["obj_goal_dx_cm", "obj_goal_dy_cm", "obj_goal_dxy_cm"]
    for mk in MODEL_ORDER:
        for sl, r in d1["models"][mk]["slices"].items():
            ut_r = r["unseen_task"]["ridge"]
            ut_m = r["unseen_task"]["mlp"]
            wt_r = r["within_task_resid"]["ridge"]
            wt_m = r["within_task_resid"]["mlp"]
            rm_r = r["release_moment_resid"]["ridge"]
            rm_m = r["release_moment_resid"]["mlp"]
            pd_r = r["within_task_pair_diff"]["ridge"]
            bib_dyn5_r = float(np.mean([ut_r["bib"]["per_target"][k]["r2"] for k in dyn5]))
            bib_dyn5_m = float(np.mean([ut_m["bib"]["per_target"][k]["r2"] for k in dyn5]))
            bib_xy_mae = float(np.mean([ut_r["bib"]["per_target"][k]["mae"] for k in xy3]))
            nb_dyn5_r = float(np.mean([ut_r["non_bib"]["per_target"][k]["r2"] for k in dyn5]))
            nb_xy_r = float(np.mean([ut_r["non_bib"]["per_target"][k]["r2"] for k in xy3]))
            print("%-13s|%-9s | UT(all R/M)=%.3f/%.3f | BiB_dyn5(R/M)=%.3f/%.3f BiB_xyMAE=%.2fcm | NB_dyn5=%.3f NB_xy=%.3f | WT_win(R/M)=%.3f/%.3f | RelMom(R/M)=%.3f/%.3f | PairDiff=%.3f" % (
                mk, sl,
                ut_r["all"]["macro_r2"], ut_m["all"]["macro_r2"],
                bib_dyn5_r, bib_dyn5_m, bib_xy_mae,
                nb_dyn5_r, nb_xy_r,
                wt_r["all"]["macro_r2"], wt_m["all"]["macro_r2"],
                rm_r["all"]["macro_r2"], rm_m["all"]["macro_r2"],
                pd_r["all"]["macro_r2"],
            ))

    print("\n--- [Part 3] Closed-Loop Counterfactual Rollouts (N=108: 35 BiB + 73 Non-BiB) ---")
    for mk in MODEL_ORDER:
        if mk not in d3_models:
            continue
        dm = d3_models[mk]
        for cond in ("orig", "mask_place", "swap_same_task"):
            a, b, nb = dm["conditions"][cond]["all"], dm["conditions"][cond]["bib"], dm["conditions"][cond]["non_bib"]
            print("%-13s | %-14s | All=%5.1f%% BiB=%5.1f%% NB=%5.1f%% | BiB: dxy=%.2fcm dz=%.2fcm tRel=%.2fs knock=%4.1f%% colFail=%4.1f%% off=%4.1f%%" % (
                mk, cond, a["cond_sr_pct"], b["cond_sr_pct"], nb["cond_sr_pct"],
                b["release_dxy_mean_cm"], b["release_dz_mean_cm"], b["t_release_s_mean"] or 0.0,
                b["knocked_goal_pct"], b["release_or_collision_fail_pct"], b["near_goal_offset_pct"],
            ))
        sw = dm["paired_vs_orig"]["swap_same_task"]["all"]
        sw_b = dm["paired_vs_orig"]["swap_same_task"]["bib"]
        pt = sw["preference_tracking"]
        print("  -> swap_same_task vs orig: All ΔSR=%+.1fpp (p=%.4f), BiB ΔSR=%+.1fpp (p=%.4f) | shift XY=%.2fcm Z=%.2fcm t=%.2fs" % (
            sw["delta_sr_pp"], sw["mcnemar_p"], sw_b["delta_sr_pp"], sw_b["mcnemar_p"],
            sw["mean_release_xy_shift_cm"], sw["mean_release_z_shift_cm"], sw["mean_release_t_shift_s"]
        ))
        print("  -> Preference Tracking (n=%d): xy_cos=%+.3f(align=%.1f%%) | dz r=%+.3f(p=%.3f,sign=%.1f%%) | tRel r=%+.3f(p=%.3f,sign=%.1f%%) | vz r=%+.3f(p=%.3f,sign=%.1f%%)" % (
            pt["n_both_released"],
            pt["xy_vec_cos_mean"] or 0, pt["xy_positive_align_pct"] or 0,
            pt["rel_dz_cm"]["pearson_r"] or 0, pt["rel_dz_cm"]["pearson_p"] or 1, pt["rel_dz_cm"]["sign_agree_pct"] or 0,
            pt["t_release_s"]["pearson_r"] or 0, pt["t_release_s"]["pearson_p"] or 1, pt["t_release_s"]["sign_agree_pct"] or 0,
            pt["pre_rel_vz_cms"]["pearson_r"] or 0, pt["pre_rel_vz_cms"]["pearson_p"] or 1, pt["pre_rel_vz_cms"]["sign_agree_pct"] or 0,
        ))

    print("\n--- [Part 3] Cross-Model Paired Comparison under `orig` vs LAM_Base ---")
    for pair_k, res in cross_model_orig.items():
        print("%-26s | All %+.1fpp (p=%.4f) | BiB %+.1fpp (p=%.4f) | NonBiB %+.1fpp (p=%.4f)" % (
            pair_k,
            res["all"]["diff_pp"], res["all"]["mcnemar_p"],
            res["bib"]["diff_pp"], res["bib"]["mcnemar_p"],
            res["non_bib"]["diff_pp"], res["non_bib"]["mcnemar_p"],
        ))

    out_summary = {
        "combo_1000_context": combo_1000,
        "gt_audit": gt_audit,
        "diag1_encoder_probe": d1,
        "diag2_downstream_flow": d2,
        "diag3_closed_loop_cf": {
            "models": d3_models,
            "cross_model_orig_vs_lam": cross_model_orig,
        },
        "diag4_reuse_pairing": d4,
    }
    out_path = D61_OUTPUT_DIR / "d6_1_summary.json"
    atomic_write_json(out_summary, out_path)
    print(f"\n[D6.1 Master Summary] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
