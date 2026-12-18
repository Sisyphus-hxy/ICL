#!/usr/bin/env python3
"""D6.3 Part 4: Representation Channels (`Router / z_op / z_ctx / full`) & Downstream Association.

1. Compares stage-dependent local reuse structure across ALL representation channels
   (`Router`, `Router P^z`, `z_op`, `z_ctx`, `full`, and `Raw DINO 1.25Hz`).
2. Loads exact official Combination Unseen-10 (`N = 1,000` = `500 default + 500 shifted`)
   downstream closed-loop metrics directly from each model's `eval/` directory:
     - `All SR`, `cSR` (post-grasp conditional SR), `BiB SR` (`N=300`), `Non-BiB SR` (`N=700`)
     - Failure breakdown: `wb` (wrong bowl), `wp` (wrong place/drop), `ng` (never grasped),
       plus `BiB wp`, `Non-BiB wp`, `BiB wb`, `Non-BiB wb`
3. Computes rank associations (Spearman ρ, Kendall τ) between Part 1/2/3 local reuse metrics
   and downstream outcomes across all `n = 8` models (and `n = 6` Reuse models), explicitly
   flagging small-sample uncertainty and non-causal dissociations (e.g. `D6-Norm` vs `LAM_Base` on BiB).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.stats import kendalltau, spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d6_1 import is_bib_task
from exp_d.d6_3 import (
    D63_PART1_DIR,
    D63_PART2_DIR,
    D63_PART3_DIR,
    D63_PART4_DIR,
    MODEL_ORDER,
    MODEL_SPECS,
    REUSE_MODELS,
    ensure_dirs,
)
from exp_d.d6_3.run_routing_all import channels_for_model


def load_downstream_combo_metrics() -> Dict[str, Dict[str, Any]]:
    """Aggregate exact official Combination Unseen-10 (`N=1,000`) closed-loop metrics for all 8 models."""
    out: Dict[str, Dict[str, Any]] = {}
    for mk in MODEL_ORDER:
        ed = Path(MODEL_SPECS[mk]["combo_eval_dir"])
        rows: List[Dict[str, Any]] = []
        for cond in ("default", "shifted"):
            for jf in sorted((ed / cond).rglob("result.json")):
                d = json.loads(jf.read_text())
                d["_task"] = jf.parent.parent.name
                d["_cond"] = cond
                rows.append(d)
        N = len(rows)
        assert N == 1000, f"{mk}: expected 1000 episodes in {ed}, got {N}"
        bib = [r for r in rows if is_bib_task(r["_task"])]
        nb = [r for r in rows if not is_bib_task(r["_task"])]
        def_r = [r for r in rows if r["_cond"] == "default"]
        shf_r = [r for r in rows if r["_cond"] == "shifted"]

        def _fcount(sub: List[Dict[str, Any]], ftype: str) -> int:
            return sum(1 for r in sub if (not r.get("success")) and r.get("failure_type") == ftype)

        wb = _fcount(rows, "grasped_wrong_bowl")
        wp = _fcount(rows, "grasped_wrong_place_or_drop")
        ng = _fcount(rows, "never_grasped_approach_fail")
        n_succ = sum(1 for r in rows if r.get("success"))
        # Correct-bowl grasped episodes = success + wp (excluding wb and ng)
        n_correct_grasp = n_succ + wp
        csr = 100.0 * n_succ / max(n_correct_grasp, 1)

        bib_succ = sum(1 for r in bib if r.get("success"))
        nb_succ = sum(1 for r in nb if r.get("success"))
        bib_wp = _fcount(bib, "grasped_wrong_place_or_drop")
        nb_wp = _fcount(nb, "grasped_wrong_place_or_drop")
        bib_wb = _fcount(bib, "grasped_wrong_bowl")
        nb_wb = _fcount(nb, "grasped_wrong_bowl")
        bib_ng = _fcount(bib, "never_grasped_approach_fail")
        nb_ng = _fcount(nb, "never_grasped_approach_fail")

        out[mk] = {
            "label": MODEL_SPECS[mk]["label"],
            "n_total": N,
            "all_sr_pct": round(100.0 * n_succ / N, 2),
            "default_sr_pct": round(100.0 * sum(1 for r in def_r if r.get("success")) / len(def_r), 2),
            "shifted_sr_pct": round(100.0 * sum(1 for r in shf_r if r.get("success")) / len(shf_r), 2),
            "csr_pct": round(csr, 2),
            "bib_sr_pct": round(100.0 * bib_succ / len(bib), 2),
            "non_bib_sr_pct": round(100.0 * nb_succ / len(nb), 2),
            "wb": wb,
            "wp": wp,
            "ng": ng,
            "wp_rate_pct": round(100.0 * wp / N, 2),
            "bib_wp": bib_wp,
            "bib_wp_rate_pct": round(100.0 * bib_wp / len(bib), 2),
            "non_bib_wp": nb_wp,
            "non_bib_wp_rate_pct": round(100.0 * nb_wp / len(nb), 2),
            "bib_wb": bib_wb,
            "non_bib_wb": nb_wb,
            "bib_ng": bib_ng,
            "non_bib_ng": nb_ng,
        }
    return out


def main() -> None:
    ensure_dirs()
    t0 = time.monotonic()

    p1 = json.loads((D63_PART1_DIR / "part1_summary.json").read_text())
    p2 = json.loads((D63_PART2_DIR / "part2_summary.json").read_text())
    p3 = json.loads((D63_PART3_DIR / "part3_summary.json").read_text())
    ds = load_downstream_combo_metrics()

    # 1. Channel-by-channel comparison table (Router, Router_Pz, z_op, z_ctx, full, Raw)
    channel_comparison: Dict[str, Any] = {}
    for mk in MODEL_ORDER:
        channel_comparison[mk] = {"label": MODEL_SPECS[mk]["label"], "channels": {}}
        for ch_name in channels_for_model(mk):
            d1_na = p1["models"][mk]["channels"][ch_name]["nat_all"]["all_heldout"]
            d1_na_bib = p1["models"][mk]["channels"][ch_name]["nat_all"]["bib_all"]
            d1_na_nb = p1["models"][mk]["channels"][ch_name]["nat_all"]["non_bib_all"]
            d1_b3 = p1["models"][mk]["channels"][ch_name]["bal3_all"]["all_heldout"]
            d1_b3s = p1["models"][mk]["channels"][ch_name]["bal3_same"]["all_heldout"]
            d1_b3_bib = p1["models"][mk]["channels"][ch_name]["bal3_all"]["bib_all"]
            d1_b3_nb = p1["models"][mk]["channels"][ch_name]["bal3_all"]["non_bib_all"]

            d2_na = p2["models"][mk]["channels"][ch_name]["nat_all"]["all_heldout"]
            d2_b3 = p2["models"][mk]["channels"][ch_name]["bal3_all"]["all_heldout"]
            d2_b3s = p2["models"][mk]["channels"][ch_name]["bal3_same"]["all_heldout"]
            d2_b3_bib = p2["models"][mk]["channels"][ch_name]["bal3_all"]["bib_all"]
            d2_b3_nb = p2["models"][mk]["channels"][ch_name]["bal3_all"]["non_bib_all"]

            channel_comparison[mk]["channels"][ch_name] = {
                "nat_all_same_stage_w_pct": d1_na["overall"]["same_stage_w_pct"],
                "nat_all_grasp_ssdg_w_pct": d1_na["grasp"]["categories"]["SS_DG"]["weight_pct"],
                "nat_all_grasp_ssdg_lift": d1_na["grasp"]["categories"]["SS_DG"]["lift_w"],
                "nat_all_rel_dssg_w_pct": d1_na["release"]["categories"]["DS_SG"]["weight_pct"],
                "nat_all_rel_dssg_lift": d1_na["release"]["categories"]["DS_SG"]["lift_w"],
                "nat_all_bib_rel_dssg_w_pct": d1_na_bib["release"]["categories"]["DS_SG"]["weight_pct"],
                "nat_all_bib_rel_oppbib_samegl_w_pct": round(
                    d1_na_bib["release"]["goal_loc_confusion"]["SS_sameGoalLoc_oppBib"]["weight_pct"]
                    + d1_na_bib["release"]["goal_loc_confusion"]["DS_sameGoalLoc_oppBib"]["weight_pct"],
                    2,
                ),
                "nat_all_bib_rel_same_bib_w_pct": d1_na_bib["release"]["goal_loc_confusion"]["same_bib"]["weight_pct"],
                "nat_all_nb_rel_dssg_w_pct": d1_na_nb["release"]["categories"]["DS_SG"]["weight_pct"],
                "bal3_all_grasp_ssdg_w_pct": d1_b3["grasp"]["categories"]["SS_DG"]["weight_pct"],
                "bal3_all_rel_dssg_w_pct": d1_b3["release"]["categories"]["DS_SG"]["weight_pct"],
                "bal3_same_grasp_ssdg_w_pct": d1_b3s["grasp"]["categories"]["SS_DG"]["weight_pct"],
                "bal3_same_rel_dssg_w_pct": d1_b3s["release"]["categories"]["DS_SG"]["weight_pct"],
                "bal3_all_bib_rel_dssg_w_pct": d1_b3_bib["release"]["categories"]["DS_SG"]["weight_pct"],
                "bal3_all_nb_rel_dssg_w_pct": d1_b3_nb["release"]["categories"]["DS_SG"]["weight_pct"],
                "nat_all_switch_w": d2_na["switch_score_w"],
                "nat_all_flip_pct": d2_na["flip_strict_pct"],
                "bal3_all_switch_w": d2_b3["switch_score_w"],
                "bal3_all_flip_pct": d2_b3["flip_strict_pct"],
                "bal3_same_switch_w": d2_b3s["switch_score_w"],
                "bal3_same_flip_pct": d2_b3s["flip_strict_pct"],
                "bal3_all_bib_switch_w": d2_b3_bib["switch_score_w"],
                "bal3_all_nb_switch_w": d2_b3_nb["switch_score_w"],
            }

    # 2. Build model-level feature vectors for correlation with downstream outcomes
    #    (A) Across ALL 8 models (using `full_cos` & `z_op_cos`, falling back to `raw_cos` for `raw_125hz`)
    #    (B) Across the 6 Reuse models (also including actual `router` and Part 3 `forward_pred` metrics)
    def _get_ch(mk: str, pref: str) -> str:
        return "raw_cos" if mk == "raw_125hz" else pref

    repr_metrics_8: Dict[str, List[float]] = {
        "full_nat_rel_dssg_w": [],
        "full_bal3_rel_dssg_w": [],
        "full_bal3_switch_w": [],
        "full_bal3_same_switch_w": [],
        "full_same_stage_w": [],
        "full_bib_rel_same_bib_w": [],
        "full_bib_rel_oppbib_samegl_w": [],
        "zop_nat_rel_dssg_w": [],
        "zop_bal3_switch_w": [],
        "zop_bib_rel_same_bib_w": [],
    }
    for mk in MODEL_ORDER:
        cf = channel_comparison[mk]["channels"][_get_ch(mk, "full_cos")]
        cz = channel_comparison[mk]["channels"][_get_ch(mk, "z_op_cos")]
        repr_metrics_8["full_nat_rel_dssg_w"].append(cf["nat_all_rel_dssg_w_pct"])
        repr_metrics_8["full_bal3_rel_dssg_w"].append(cf["bal3_all_rel_dssg_w_pct"])
        repr_metrics_8["full_bal3_switch_w"].append(cf["bal3_all_switch_w"])
        repr_metrics_8["full_bal3_same_switch_w"].append(cf["bal3_same_switch_w"])
        repr_metrics_8["full_same_stage_w"].append(cf["nat_all_same_stage_w_pct"])
        repr_metrics_8["full_bib_rel_same_bib_w"].append(cf["nat_all_bib_rel_same_bib_w_pct"])
        repr_metrics_8["full_bib_rel_oppbib_samegl_w"].append(cf["nat_all_bib_rel_oppbib_samegl_w_pct"])
        repr_metrics_8["zop_nat_rel_dssg_w"].append(cz["nat_all_rel_dssg_w_pct"])
        repr_metrics_8["zop_bal3_switch_w"].append(cz["bal3_all_switch_w"])
        repr_metrics_8["zop_bib_rel_same_bib_w"].append(cz["nat_all_bib_rel_same_bib_w_pct"])

    reuse_metrics_6: Dict[str, List[float]] = {
        "router_nat_rel_dssg_w": [],
        "router_bal3_switch_w": [],
        "router_bib_rel_same_bib_w": [],
        "router_bib_rel_oppbib_samegl_w": [],
        "p3_rel_dssg_gain": [],
        "p3_rel_beta_sg_ctrl": [],
        "p3_grasp_beta_ss_ctrl": [],
        "p3_bib_from_nb_gain": [],
        "p3_bib_exact_minus_nb_samegl": [],
        "full_nat_rel_dssg_w": [],
        "full_bal3_switch_w": [],
    }
    for mk in REUSE_MODELS:
        cr = channel_comparison[mk]["channels"]["router"]
        cf = channel_comparison[mk]["channels"]["full_cos"]
        m3 = p3["models"][mk]
        reuse_metrics_6["router_nat_rel_dssg_w"].append(cr["nat_all_rel_dssg_w_pct"])
        reuse_metrics_6["router_bal3_switch_w"].append(cr["bal3_all_switch_w"])
        reuse_metrics_6["router_bib_rel_same_bib_w"].append(cr["nat_all_bib_rel_same_bib_w_pct"])
        reuse_metrics_6["router_bib_rel_oppbib_samegl_w"].append(cr["nat_all_bib_rel_oppbib_samegl_w_pct"])
        reuse_metrics_6["p3_rel_dssg_gain"].append(
            m3["part3a_forced_replacement"]["rand_same_stage"]["all"]["release"]["conditions"]["DS_SG"]["gain_vs_null"]
        )
        reuse_metrics_6["p3_rel_beta_sg_ctrl"].append(
            m3["part3b_controlled_regression"]["release"]["M3_ctrl_full"]["coefs"]["I_SG"]["beta"]
        )
        reuse_metrics_6["p3_grasp_beta_ss_ctrl"].append(
            m3["part3b_controlled_regression"]["grasp"]["M3_ctrl_full"]["coefs"]["I_SS"]["beta"]
        )
        r2x2 = m3["part3d_bib_precision_asymmetry"]["release_2x2_same_goal_loc"]
        reuse_metrics_6["p3_bib_from_nb_gain"].append(r2x2["bib_from_nb_sameGL"])
        reuse_metrics_6["p3_bib_exact_minus_nb_samegl"].append(
            round(r2x2["bib_from_bib_exact_DSSG"] - r2x2["bib_from_nb_sameGL"], 5)
        )
        reuse_metrics_6["full_nat_rel_dssg_w"].append(cf["nat_all_rel_dssg_w_pct"])
        reuse_metrics_6["full_bal3_switch_w"].append(cf["bal3_all_switch_w"])

    ds_targets = ["all_sr_pct", "csr_pct", "wp_rate_pct", "bib_sr_pct", "non_bib_sr_pct", "bib_wp_rate_pct", "non_bib_wp_rate_pct"]

    def _corr_matrix(feat_dict: Dict[str, List[float]], model_list: List[str]) -> Dict[str, Any]:
        res = {}
        for fn, xvals in feat_dict.items():
            x = np.array(xvals, dtype=np.float64)
            res[fn] = {}
            for tn in ds_targets:
                y = np.array([ds[m][tn] for m in model_list], dtype=np.float64)
                rho, p_s = spearmanr(x, y)
                tau, p_k = kendalltau(x, y)
                res[fn][tn] = {
                    "spearman_rho": round(float(rho), 3) if np.isfinite(rho) else 0.0,
                    "p_spearman": round(float(p_s), 4) if np.isfinite(p_s) else 1.0,
                    "kendall_tau": round(float(tau), 3) if np.isfinite(tau) else 0.0,
                }
        return res

    summary = {
        "meta": {
            "n_all_models": len(MODEL_ORDER),
            "n_reuse_models": len(REUSE_MODELS),
            "caution": "Correlations across n=8 (or n=6) models are observational associations and must NOT be interpreted as causal effects.",
        },
        "downstream_combo_n1000": ds,
        "channel_comparison": channel_comparison,
        "correlations_all8_models": _corr_matrix(repr_metrics_8, MODEL_ORDER),
        "correlations_reuse6_models": _corr_matrix(reuse_metrics_6, REUSE_MODELS),
    }

    out_p = D63_PART4_DIR / "part4_summary.json"
    atomic_write_json(summary, out_p)

    print("\n=== D6.3 PART 4: DOWNSTREAM COMBO N=1,000 vs LOCAL REUSE STRUCTURE ===", flush=True)
    print(f"{'Model':14s} | {'AllSR':6s} {'cSR':6s} {'wp':4s} | {'BiB_SR':6s} {'NB_SR':6s} | {'Full RelDS':10s} {'Full Sw3':8s} | {'Rtr RelDS':9s} {'Rtr Sw3':8s}", flush=True)
    for mk in MODEL_ORDER:
        dm = ds[mk]
        cf = channel_comparison[mk]["channels"][_get_ch(mk, "full_cos")]
        cr = channel_comparison[mk]["channels"].get("router")
        r_rel = f"{cr['nat_all_rel_dssg_w_pct']:5.1f}%" if cr else "   —  "
        r_sw = f"{cr['bal3_all_switch_w']:+.3f}" if cr else "   —  "
        print(
            f"{mk:14s} | {dm['all_sr_pct']:5.1f}% {dm['csr_pct']:5.1f}% {dm['wp']:4d} | "
            f"{dm['bib_sr_pct']:5.1f}% {dm['non_bib_sr_pct']:5.1f}% | "
            f"{cf['nat_all_rel_dssg_w_pct']:6.1f}%    {cf['bal3_all_switch_w']:+.3f}   | "
            f"{r_rel:9s} {r_sw:8s}",
            flush=True,
        )
    print("\n--- Spearman rho across All 8 models (full_cos / raw_cos) ---", flush=True)
    for fn in ("full_nat_rel_dssg_w", "full_bal3_switch_w", "full_same_stage_w", "full_bib_rel_same_bib_w"):
        c = summary["correlations_all8_models"][fn]
        print(
            f"  {fn:28s}: AllSR={c['all_sr_pct']['spearman_rho']:+.3f} (p={c['all_sr_pct']['p_spearman']:.3f}) | "
            f"NB_SR={c['non_bib_sr_pct']['spearman_rho']:+.3f} (p={c['non_bib_sr_pct']['p_spearman']:.3f}) | "
            f"BiB_SR={c['bib_sr_pct']['spearman_rho']:+.3f} (p={c['bib_sr_pct']['p_spearman']:.3f}) | "
            f"wp={c['wp_rate_pct']['spearman_rho']:+.3f}",
            flush=True,
        )
    print(f"\n[D6.3 Part 4 DONE] Saved -> {out_p} ({time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
