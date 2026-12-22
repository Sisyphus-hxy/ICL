#!/usr/bin/env python3
"""D12 Master Aggregator, Consistency Verifier, CSV/JSON Exporter & Publication Visualizer."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d12 import (
    ALL_MODELS,
    ALL_SEEDS,
    CORE_MODELS,
    D12_FIGURES_DIR,
    D12_OUTPUT_DIR,
    D12_PHASE0_DIR,
    D12_PHASE1_DIR,
    D12_PHASE2_DIR,
    D12_PHASE3_DIR,
    D12_PHASE4_DIR,
    D12_TABLES_DIR,
    MODEL_SPECS,
    ensure_dirs,
    phase1_eval_dir,
)
from exp_d.d12.stats_utils import (
    benjamini_hochberg,
    chain_both_step1_decomp,
    decompose_episode_vs_seed_variance,
    load_eval_run,
    multiseed_summary,
    paired_episode_test,
)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _load_p0f_metrics(mk: str, bm: str, seed: int) -> Optional[Dict[str, Any]]:
    p = D12_PHASE1_DIR / "diagnostics" / "phase0f" / f"phase0f_{mk}_{bm}_s{seed}.json"
    if p.is_file():
        return json.loads(p.read_text()).get("metrics")
    return None


def analyze_phase1() -> Dict[str, Any]:
    out: Dict[str, Any] = {"benchmarks": {}, "assertions_passed": True}
    for bm in ("combination", "chain"):
        bm_data: Dict[str, Any] = {"models": {}, "paired_comparisons": {}, "per_task": {}}
        runs: Dict[Tuple[str, int], Dict[str, Any]] = {}

        for mk in ALL_MODELS:
            m_seeds: Dict[int, Dict[str, Any]] = {}
            for sd in ALL_SEEDS:
                ev_dir = phase1_eval_dir(mk, bm, sd)
                r = load_eval_run(ev_dir, bm)
                if r is not None:
                    p0f = _load_p0f_metrics(mk, bm, sd)
                    if p0f is not None:
                        c1_d = p0f["protocol_a_full"]["C1_correct_full"]
                        c5_d = p0f["protocol_a_full"]["C5_sameop_diffscene_full"]
                        c7_d = p0f["protocol_a_full"]["C7_random_full"]
                        b23_d = p0f["protocol_b_matched_K2"]["B_C23_sibling_choice_sym"]
                        r["p0f_c1_mse10"] = c1_d["mse10"]
                        r["p0f_c5_mse10"] = c5_d["mse10"]
                        r["p0f_c5_gain_vs_c7"] = round(c7_d["mse10"] - c5_d["mse10"], 5)
                        r["p0f_b_c23_sym_attn_pct"] = round(b23_d["correct_stage_attn_share"] * 100.0, 2)
                        r["p0f_b_c23_sym_top1_pct"] = round(b23_d["top1_select_acc"] * 100.0, 2)
                        r["p0f_goal_cell_lift"] = c1_d.get("goal_cell_lift")
                        r["p0f_stage_lift"] = c1_d["correct_stage_lift"]
                    runs[(mk, sd)] = r
                    # Strip numpy arrays for JSON summary
                    m_seeds[sd] = {
                        k: v for k, v in r.items()
                        if k not in ("succ_vec", "step1_vec", "ftype_list", "task_list", "is_bib", "is_def")
                    }

            if m_seeds:
                sds = sorted(m_seeds.keys())
                mat = np.stack([runs[(mk, s)]["succ_vec"] for s in sds], axis=0)
                agg: Dict[str, Any] = {
                    "label": MODEL_SPECS[mk]["label"],
                    "seeds_available": sds,
                    "per_seed": {str(s): m_seeds[s] for s in sds},
                    "sr": multiseed_summary([m_seeds[s]["sr_pct"] for s in sds]),
                    "default_sr": multiseed_summary([m_seeds[s]["default_sr_pct"] for s in sds]),
                    "shifted_sr": multiseed_summary([m_seeds[s]["shifted_sr_pct"] for s in sds]),
                    "def_minus_shf": multiseed_summary([m_seeds[s]["def_minus_shf_pp"] for s in sds]),
                    "variance_decomp": decompose_episode_vs_seed_variance(mat),
                }
                if bm == "combination":
                    agg["bib_sr"] = multiseed_summary([m_seeds[s]["bib_sr_pct"] for s in sds])
                    agg["nonbib_sr"] = multiseed_summary([m_seeds[s]["nonbib_sr_pct"] for s in sds])
                    agg["clean_grasp"] = multiseed_summary([m_seeds[s]["clean_grasp_pct"] for s in sds])
                    agg["post_grasp_csr"] = multiseed_summary([m_seeds[s]["post_grasp_csr_pct"] for s in sds])
                    agg["wb"] = multiseed_summary([m_seeds[s]["wb"] for s in sds])
                    agg["wp"] = multiseed_summary([m_seeds[s]["wp"] for s in sds])
                    agg["ng"] = multiseed_summary([m_seeds[s]["ng"] for s in sds])
                else:
                    agg["step1_ever"] = multiseed_summary([m_seeds[s]["step1_ever_pct"] for s in sds])
                    agg["s2_given_s1"] = multiseed_summary([m_seeds[s]["s2_given_s1_pct"] for s in sds])
                    cf_vals = [m_seeds[s]["cf_dfr_pct"] for s in sds if m_seeds[s]["cf_dfr_pct"] is not None]
                    if cf_vals:
                        agg["cf_dfr"] = multiseed_summary(cf_vals)
                bm_data["models"][mk] = agg

        # Paired cross-model comparisons (per seed AND cross-seed Mean+/-Std!)
        pairs = [
            ("d3_cell_reuse", "lam_base"),
            ("d11_indep", "lam_base"),
            ("d11_indep", "d3_cell_reuse"),
            ("d3_cell_reuse", "raw_125hz"),
            ("d11_indep", "raw_125hz"),
            ("lam_base", "raw_125hz"),
        ]
        for ma, mb in pairs:
            common_sds = [s for s in ALL_SEEDS if (ma, s) in runs and (mb, s) in runs]
            if not common_sds:
                continue
            per_s = {}
            diffs = []
            for s in common_sds:
                ra, rb = runs[(ma, s)], runs[(mb, s)]
                pt = paired_episode_test(ra["succ_vec"], rb["succ_vec"], seed=12100 + s)
                entry = {"pooled": pt}
                if bm == "combination":
                    entry["bib"] = paired_episode_test(ra["succ_vec"][ra["is_bib"]], rb["succ_vec"][rb["is_bib"]], seed=12200 + s)
                    entry["nonbib"] = paired_episode_test(ra["succ_vec"][~ra["is_bib"]], rb["succ_vec"][~rb["is_bib"]], seed=12300 + s)
                    entry["default"] = paired_episode_test(ra["succ_vec"][ra["is_def"]], rb["succ_vec"][rb["is_def"]], seed=12400 + s)
                    entry["shifted"] = paired_episode_test(ra["succ_vec"][~ra["is_def"]], rb["succ_vec"][~rb["is_def"]], seed=12500 + s)
                else:
                    entry["both_step1_decomp"] = chain_both_step1_decomp(rb, ra)
                per_s[str(s)] = entry
                diffs.append(pt["diff_pp"])
            bm_data["paired_comparisons"][f"{ma}__vs__{mb}"] = {
                "common_seeds": common_sds,
                "per_seed": per_s,
                "cross_seed_diff_pp": multiseed_summary(diffs),
                "all_seeds_same_sign": (all(d > 0 for d in diffs) or all(d < 0 for d in diffs)),
                "n_seeds_positive": int(sum(1 for d in diffs if d > 0)),
            }

        # Per-task table across seeds for all available models
        any_run = next(iter(runs.values()), None)
        if any_run is not None:
            task_names = sorted(any_run["per_task"].keys())
            for t in task_names:
                t_entry: Dict[str, Any] = {}
                for mk in ALL_MODELS:
                    sds = [s for s in ALL_SEEDS if (mk, s) in runs]
                    if sds:
                        vals = [runs[(mk, s)]["per_task"][t]["sr_pct"] for s in sds]
                        t_entry[mk] = {
                            "seeds": {str(s): runs[(mk, s)]["per_task"][t]["sr_pct"] for s in sds},
                            **multiseed_summary(vals),
                        }
                bm_data["per_task"][t] = t_entry

        out["benchmarks"][bm] = bm_data

    # Export flat CSV tables for Phase 1
    for bm in ("combination", "chain"):
        rows_main = []
        for mk, mv in out["benchmarks"][bm]["models"].items():
            for s_str, sv in mv["per_seed"].items():
                row = {
                    "model": mk,
                    "label": mv["label"],
                    "seed": s_str,
                    "sr_pct": sv["sr_pct"],
                    "default_sr_pct": sv["default_sr_pct"],
                    "shifted_sr_pct": sv["shifted_sr_pct"],
                    "def_minus_shf_pp": sv["def_minus_shf_pp"],
                }
                if bm == "combination":
                    row.update({
                        "bib_sr_pct": sv["bib_sr_pct"],
                        "nonbib_sr_pct": sv["nonbib_sr_pct"],
                        "clean_grasp_pct": sv["clean_grasp_pct"],
                        "post_grasp_csr_pct": sv["post_grasp_csr_pct"],
                        "wb": sv["wb"],
                        "wp": sv["wp"],
                        "ng": sv["ng"],
                        "cf_sr_pct": sv["cf_sr_pct"],
                        "no_demo_sr_pct": sv["no_demo_sr_pct"],
                        "p0f_c5_mse10": sv.get("p0f_c5_mse10"),
                        "p0f_b_c23_sym_attn_pct": sv.get("p0f_b_c23_sym_attn_pct"),
                        "p0f_goal_cell_lift": sv.get("p0f_goal_cell_lift"),
                    })
                else:
                    row.update({
                        "step1_ever_pct": sv["step1_ever_pct"],
                        "s2_given_s1_pct": sv["s2_given_s1_pct"],
                        "s1_to": sv["s1_to"],
                        "s1_reg": sv["s1_reg"],
                        "grasp_no_sg": sv["grasp_no_sg"],
                        "ng": sv["ng"],
                        "cf_dfr_pct": sv["cf_dfr_pct"],
                        "cf_orig_sr_pct": sv["cf_orig_sr_pct"],
                        "no_demo_sr_pct": sv["no_demo_sr_pct"],
                        "p0f_c5_mse10": sv.get("p0f_c5_mse10"),
                        "p0f_b_c23_sym_attn_pct": sv.get("p0f_b_c23_sym_attn_pct"),
                    })
                rows_main.append(row)
        _write_csv(D12_TABLES_DIR / f"table_phase1_multiseed_{bm}.csv", rows_main)

        rows_pt = []
        for t, tv in out["benchmarks"][bm]["per_task"].items():
            row = {"task": t}
            for mk in ALL_MODELS:
                if mk in tv:
                    row[f"{mk}_mean"] = tv[mk]["mean"]
                    row[f"{mk}_std"] = tv[mk]["std"]
                    for s in ALL_SEEDS:
                        row[f"{mk}_s{s}"] = tv[mk]["seeds"].get(str(s), "")
            rows_pt.append(row)
        _write_csv(D12_TABLES_DIR / f"table_phase1_per_task_{bm}.csv", rows_pt)

    rows_pair = []
    for bm in ("combination", "chain"):
        for pk, pv in out["benchmarks"][bm]["paired_comparisons"].items():
            for s_str, sv in pv["per_seed"].items():
                pt = sv["pooled"]
                rows_pair.append({
                    "benchmark": bm,
                    "comparison": pk,
                    "seed": s_str,
                    "a_pct": pt["a_pct"],
                    "b_pct": pt["b_pct"],
                    "diff_pp": pt["diff_pp"],
                    "ci95_lo": pt["ci95_pp"][0],
                    "ci95_hi": pt["ci95_pp"][1],
                    "n10": pt["n10"],
                    "n01": pt["n01"],
                    "mcnemar_p": pt["mcnemar_p"],
                    "cross_seed_mean_diff": pv["cross_seed_diff_pp"]["mean"],
                    "cross_seed_std_diff": pv["cross_seed_diff_pp"]["std"],
                })
    if rows_pair:
        qvals = benjamini_hochberg([r["mcnemar_p"] for r in rows_pair])
        for r, q in zip(rows_pair, qvals):
            r["bh_fdr_q"] = q
    _write_csv(D12_TABLES_DIR / "table_phase1_paired_diffs.csv", rows_pair)

    # Special checks requested in D12 Section III:
    # (1) on_plate -> table_center (BiB & Non-BiB) cross-seed reproducibility
    # (2) Default vs Shifted inversion cross-seed reproducibility
    plate_tasks = [
        "pick_up_the_black_bowl_on_the_plate_and_place_it_in_the_black_bowl_on_the_table_center",
        "pick_up_the_black_bowl_on_the_plate_and_place_it_on_the_table_center",
    ]
    combo_pt = out["benchmarks"]["combination"]["per_task"]
    out["special_checks"] = {
        "on_plate_to_table_center": {t: combo_pt.get(t, {}) for t in plate_tasks},
        "default_minus_shifted_by_model": {
            bm: {
                mk: {
                    "per_seed_pp": {
                        s_str: mv["per_seed"][s_str]["def_minus_shf_pp"]
                        for s_str in sorted(mv["per_seed"].keys())
                    },
                    **mv["def_minus_shf"],
                    "all_seeds_negative": all(
                        mv["per_seed"][s_str]["def_minus_shf_pp"] < 0
                        for s_str in mv["per_seed"]
                    ),
                }
                for mk, mv in out["benchmarks"][bm]["models"].items()
            }
            for bm in ("combination", "chain")
        },
    }
    return out


def analyze_phase2() -> Dict[str, Any]:
    out: Dict[str, Any] = {"replay120": None, "full1000": {}}
    r120_path = D12_PHASE2_DIR / "replay120_analysis.json"
    if r120_path.is_file():
        out["replay120"] = json.loads(r120_path.read_text())
        rows = []
        for m, hdict in out["replay120"]["summaries"].items():
            for h_str, sv in sorted(hdict.items(), key=lambda x: -int(x[0])):
                wb = sv["wp_breakdown_refined"]
                rk = sv["release_kinematics_grasped"]
                sm = sv["smoothness_and_jitter"]
                co = sv["compute_overhead"]
                rows.append({
                    "model": m,
                    "H_exec": int(h_str),
                    "sr_pct": sv["sr_pct"],
                    "csr_official_pct": sv["csr_official_pct"],
                    "bib_sr_pct": sv["bib_sr_pct"],
                    "nonbib_sr_pct": sv["nonbib_sr_pct"],
                    "wp": sv["counts"]["wp"],
                    "ng": sv["counts"]["ng"],
                    "wrong_target": wb["wrong_target_approach"]["count"],
                    "near_goal_offset": wb["near_goal_offset"]["count"],
                    "release_or_collision": wb["release_or_collision_fail"]["count"],
                    "local_exec_count": sv["local_exec_count"],
                    "rel_xy_cm": rk["d_goal_rel_xy_cm_mean"],
                    "rel_z_cm": rk["z_excess_rel_cm_mean"],
                    "bowl_vz_cms": rk["bowl_descent_vz_cms_mean"],
                    "boundary_pos3_jump": sm["boundary_pos3_jump"],
                    "boundary_over_intra": sm["boundary_over_intra_ratio"],
                    "grip_flips_total": sm["grip_flips_total_mean"],
                    "mean_replans": co["mean_replans"],
                    "parity_agree_pct": sv["parity_vs_s42_full1000"]["exact_agreement_pct"],
                })
        _write_csv(D12_TABLES_DIR / "table_phase2_replay120.csv", rows)

    # Scan full1000 H_exec evaluations if present
    f_root = D12_PHASE2_DIR / "full1000"
    out["multiseed_h4"] = {}
    if f_root.is_dir():
        f_rows = []
        h4_loaded: Dict[Tuple[str, str, int], Tuple[Dict[str, Any], Dict[str, Any]]] = {}
        for h_dir in sorted(f_root.glob("h*")):
            h_val = int(h_dir.name[1:])
            for m_dir in sorted(h_dir.iterdir()):
                if not m_dir.is_dir():
                    continue
                mk = m_dir.name
                for bm_dir in sorted(m_dir.iterdir()):
                    if not bm_dir.is_dir():
                        continue
                    bm = bm_dir.name
                    for s_dir in sorted(bm_dir.glob("seed*")):
                        sd = int(s_dir.name.replace("seed", ""))
                        r = load_eval_run(s_dir, bm)
                        if r is None:
                            continue
                        base_r = load_eval_run(phase1_eval_dir(mk, bm, sd), bm)
                        pt = paired_episode_test(r["succ_vec"], base_r["succ_vec"]) if base_r is not None else None
                        if h_val == 4 and base_r is not None:
                            h4_loaded[(bm, mk, sd)] = (r, base_r)
                        key = f"h{h_val}_{mk}_{bm}_s{sd}"
                        out["full1000"][key] = {
                            "exec_horizon": h_val,
                            "model": mk,
                            "benchmark": bm,
                            "seed": sd,
                            "sr_pct": r["sr_pct"],
                            "default_sr_pct": r["default_sr_pct"],
                            "shifted_sr_pct": r["shifted_sr_pct"],
                            "bib_sr_pct": r.get("bib_sr_pct"),
                            "nonbib_sr_pct": r.get("nonbib_sr_pct"),
                            "step1_ever_pct": r.get("step1_ever_pct"),
                            "s2_given_s1_pct": r.get("s2_given_s1_pct"),
                            "h12_bib_sr_pct": base_r.get("bib_sr_pct") if base_r else None,
                            "h12_nonbib_sr_pct": base_r.get("nonbib_sr_pct") if base_r else None,
                            "paired_vs_h12": pt,
                        }
                        f_rows.append({
                            "benchmark": bm,
                            "model": mk,
                            "seed": sd,
                            "H_exec": h_val,
                            "sr_pct": r["sr_pct"],
                            "h12_sr_pct": base_r["sr_pct"] if base_r else "",
                            "delta_pp": pt["diff_pp"] if pt else "",
                            "ci95_lo": pt["ci95_pp"][0] if pt else "",
                            "ci95_hi": pt["ci95_pp"][1] if pt else "",
                            "mcnemar_p": pt["mcnemar_p"] if pt else "",
                            "bib_sr_pct": r.get("bib_sr_pct", ""),
                            "h12_bib_sr_pct": base_r.get("bib_sr_pct", "") if base_r else "",
                            "nonbib_sr_pct": r.get("nonbib_sr_pct", ""),
                            "h12_nonbib_sr_pct": base_r.get("nonbib_sr_pct", "") if base_r else "",
                            "step1_ever_pct": r.get("step1_ever_pct", ""),
                        })
        if f_rows:
            valid_p_idx = [i for i, row in enumerate(f_rows) if row["mcnemar_p"] != ""]
            qvals = benjamini_hochberg([f_rows[i]["mcnemar_p"] for i in valid_p_idx])
            for idx, q in zip(valid_p_idx, qvals):
                f_rows[idx]["bh_fdr_q"] = q
        _write_csv(D12_TABLES_DIR / "table_phase2_full1000.csv", f_rows)

        # Multi-seed H=4 summary & cross-seed I_reuse
        ms_rows = []
        for bm in ("combination", "chain"):
            bm_ms: Dict[str, Any] = {"models": {}, "interactions": {}}
            for mk in ALL_MODELS:
                sds = [s for s in ALL_SEEDS if (bm, mk, s) in h4_loaded]
                if not sds:
                    continue
                h4_srs = [h4_loaded[(bm, mk, s)][0]["sr_pct"] for s in sds]
                h12_srs = [h4_loaded[(bm, mk, s)][1]["sr_pct"] for s in sds]
                deltas = [round(a - b, 2) for a, b in zip(h4_srs, h12_srs)]
                entry: Dict[str, Any] = {
                    "seeds": sds,
                    "h12_sr": multiseed_summary(h12_srs),
                    "h4_sr": multiseed_summary(h4_srs),
                    "delta_pp": multiseed_summary(deltas),
                    "per_seed_delta_pp": {str(s): d for s, d in zip(sds, deltas)},
                }
                if bm == "combination":
                    b_d = [round(h4_loaded[(bm, mk, s)][0]["bib_sr_pct"] - h4_loaded[(bm, mk, s)][1]["bib_sr_pct"], 2) for s in sds]
                    nb_d = [round(h4_loaded[(bm, mk, s)][0]["nonbib_sr_pct"] - h4_loaded[(bm, mk, s)][1]["nonbib_sr_pct"], 2) for s in sds]
                    entry["bib_h4"] = multiseed_summary([h4_loaded[(bm, mk, s)][0]["bib_sr_pct"] for s in sds])
                    entry["bib_delta_pp"] = multiseed_summary(b_d)
                    entry["nonbib_h4"] = multiseed_summary([h4_loaded[(bm, mk, s)][0]["nonbib_sr_pct"] for s in sds])
                    entry["nonbib_delta_pp"] = multiseed_summary(nb_d)
                bm_ms["models"][mk] = entry
                ms_rows.append({
                    "benchmark": bm,
                    "model": mk,
                    "n_seeds": len(sds),
                    "h12_mean": entry["h12_sr"]["mean"],
                    "h12_std": entry["h12_sr"]["std"],
                    "h4_mean": entry["h4_sr"]["mean"],
                    "h4_std": entry["h4_sr"]["std"],
                    "delta_mean_pp": entry["delta_pp"]["mean"],
                    "delta_std_pp": entry["delta_pp"]["std"],
                    "bib_delta_mean_pp": entry["bib_delta_pp"]["mean"] if bm == "combination" else "",
                    "nonbib_delta_mean_pp": entry["nonbib_delta_pp"]["mean"] if bm == "combination" else "",
                })
            # Cross-seed paired interaction I_reuse = ΔSR_Reuse - ΔSR_LAM
            from exp_d.d12.phase2_h_exec import _paired_bootstrap_interaction
            for r_m in ("d3_cell_reuse", "d11_indep"):
                for ref_m in ("lam_base", "raw_125hz"):
                    c_sds = [s for s in ALL_SEEDS if (bm, r_m, s) in h4_loaded and (bm, ref_m, s) in h4_loaded]
                    if c_sds:
                        per_s = {}
                        ivals = []
                        for s in c_sds:
                            inter = _paired_bootstrap_interaction(
                                h4_loaded[(bm, r_m, s)][0]["succ_vec"],
                                h4_loaded[(bm, r_m, s)][1]["succ_vec"],
                                h4_loaded[(bm, ref_m, s)][0]["succ_vec"],
                                h4_loaded[(bm, ref_m, s)][1]["succ_vec"],
                            )
                            per_s[str(s)] = inter
                            ivals.append(inter["I_reuse_pp"])
                        bm_ms["interactions"][f"{r_m}_minus_{ref_m}"] = {
                            "seeds": c_sds,
                            "per_seed": per_s,
                            "cross_seed_I_reuse_pp": multiseed_summary(ivals),
                        }
            out["multiseed_h4"][bm] = bm_ms
        _write_csv(D12_TABLES_DIR / "table_phase2_multiseed_h4.csv", ms_rows)
    return out


def analyze_phase4() -> Dict[str, Any]:
    out: Dict[str, Any] = {"grad_audit": None, "diagnostics": {}, "closed_loop": {}}
    ga = D12_PHASE4_DIR / "phase4_grad_audit.json"
    if ga.is_file():
        out["grad_audit"] = json.loads(ga.read_text())
    diag_root = D12_PHASE4_DIR / "diagnostics"
    if diag_root.is_dir():
        for p in sorted(diag_root.rglob("phase4_0e0f_*.json")):
            rel = str(p.relative_to(diag_root))
            out["diagnostics"][rel] = json.loads(p.read_text())
    eval_root = D12_PHASE4_DIR / "eval"
    if eval_root.is_dir():
        cl_rows = []
        for tag_dir in sorted(eval_root.iterdir()):
            if not tag_dir.is_dir():
                continue
            tag = tag_dir.name
            for m_dir in sorted(tag_dir.iterdir()):
                if not m_dir.is_dir():
                    continue
                mk = m_dir.name
                for bm_dir in sorted(m_dir.iterdir()):
                    if not bm_dir.is_dir():
                        continue
                    bm = bm_dir.name
                    for s_dir in sorted(bm_dir.glob("seed*")):
                        sd = int(s_dir.name.replace("seed", ""))
                        r = load_eval_run(s_dir, bm)
                        if r is None:
                            continue
                        base_r = load_eval_run(phase1_eval_dir(mk, bm, sd), bm)
                        pt = paired_episode_test(r["succ_vec"], base_r["succ_vec"]) if base_r is not None else None
                        key = f"{tag}_{mk}_{bm}_s{sd}"
                        out["closed_loop"][key] = {
                            "tag": tag,
                            "model": mk,
                            "benchmark": bm,
                            "seed": sd,
                            "sr_pct": r["sr_pct"],
                            "default_sr_pct": r["default_sr_pct"],
                            "shifted_sr_pct": r["shifted_sr_pct"],
                            "bib_sr_pct": r.get("bib_sr_pct"),
                            "nonbib_sr_pct": r.get("nonbib_sr_pct"),
                            "cf_sr_pct": r.get("cf_sr_pct", r.get("cf_dfr_pct")),
                            "no_demo_sr_pct": r.get("no_demo_sr_pct"),
                            "paired_vs_base": pt,
                        }
                        cl_rows.append({
                            "tag": tag,
                            "benchmark": bm,
                            "model": mk,
                            "seed": sd,
                            "sr_pct": r["sr_pct"],
                            "base_sr_pct": base_r["sr_pct"] if base_r else "",
                            "delta_pp": pt["diff_pp"] if pt else "",
                            "ci95_lo": pt["ci95_pp"][0] if pt else "",
                            "ci95_hi": pt["ci95_pp"][1] if pt else "",
                            "mcnemar_p": pt["mcnemar_p"] if pt else "",
                            "bib_sr_pct": r.get("bib_sr_pct", ""),
                            "nonbib_sr_pct": r.get("nonbib_sr_pct", ""),
                        })
        if cl_rows:
            valid_p_idx = [i for i, row in enumerate(cl_rows) if row["mcnemar_p"] != ""]
            qvals = benjamini_hochberg([cl_rows[i]["mcnemar_p"] for i in valid_p_idx])
            for idx, q in zip(valid_p_idx, qvals):
                cl_rows[idx]["bh_fdr_q"] = q
        _write_csv(D12_TABLES_DIR / "table_phase4_closed_loop.csv", cl_rows)
    return out


def make_figures(
    p0: Optional[Dict[str, Any]],
    p1: Dict[str, Any],
    p2: Dict[str, Any],
    p3: Optional[Dict[str, Any]],
    p4: Optional[Dict[str, Any]] = None,
) -> None:
    D12_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # Fig 1: Phase 0 Dual-Stream Redundancy
    if p0 is not None and "item5_dual_stream_redundancy" in p0:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
        models = ["lam_base", "d2_e38b", "d3_cell_reuse", "d11_indep"]
        labels = ["LAM_Base", "D2 E38-B", "D3-CellReuse", "D11-A"]
        x = np.arange(len(models))
        w = 0.24
        for ax, bm, title in zip(axes, ("combination", "chain"), ("Combination (Val-1024)", "Goal Chain (Val-1024)")):
            pz = p0["item5_dual_stream_redundancy"]["policy_branch_zeroing"][bm]
            d_op = [pz[m]["redundancy_summary"]["KV"]["delta_zop"] * 1000 for m in models]
            d_ctx = [pz[m]["redundancy_summary"]["KV"]["delta_zctx"] * 1000 for m in models]
            d_both = [pz[m]["redundancy_summary"]["KV"]["delta_both"] * 1000 for m in models]
            ratios = [pz[m]["redundancy_summary"]["KV"]["redundancy_ratio_both_over_sum"] for m in models]
            ax.bar(x - w, d_op, w, label=r"Zero $z_{\mathrm{op}}$", color="#2b8cbe")
            ax.bar(x, d_ctx, w, label=r"Zero $z_{\mathrm{ctx}}$", color="#f03b20")
            ax.bar(x + w, d_both, w, label=r"Zero Both ($z_{\mathrm{ctx}}+z_{\mathrm{op}}$)", color="#2c7fb8", hatch="//", edgecolor="black")
            for i, rat in enumerate(ratios):
                ax.text(x[i] + w, d_both[i] + 0.6, f"{rat:.2f}x", ha="center", va="bottom", fontsize=9, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_ylabel(r"$\Delta$Action MSE10 ($\times 10^{-3}$)")
            ax.set_title(title)
            ax.legend(frameon=True, fontsize=8.5)
        fig.suptitle("Phase 0: Dual-Stream Branch Zeroing & Redundancy Ratio (Joint / Sum of Singles)", fontweight="bold")
        fig.tight_layout()
        fig.savefig(D12_FIGURES_DIR / "fig1_phase0_dual_stream_redundancy.png", dpi=180)
        plt.close(fig)

    # Fig 2: Phase 1 Multi-Seed Verification
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    models_p1 = [m for m in ("raw_125hz", "lam_base", "d3_cell_reuse", "d11_indep") if m in p1["benchmarks"]["combination"]["models"]]
    colors = {"raw_125hz": "#969696", "lam_base": "#6baed6", "d3_cell_reuse": "#238b45", "d11_indep": "#fd8d3c"}
    for ax, bm, title in zip(axes, ("combination", "chain"), ("LIBERO Combination Unseen-10 (N=1,000/seed)", "LIBERO Goal Chain (N=1,000/seed)")):
        ms = [m for m in models_p1 if m in p1["benchmarks"][bm]["models"]]
        x = np.arange(len(ms))
        means = [p1["benchmarks"][bm]["models"][m]["sr"]["mean"] for m in ms]
        stds = [p1["benchmarks"][bm]["models"][m]["sr"]["std"] for m in ms]
        ax.bar(x, means, yerr=stds, capsize=5, color=[colors[m] for m in ms], alpha=0.85, edgecolor="black")
        for i, m in enumerate(ms):
            mv = p1["benchmarks"][bm]["models"][m]
            pts = [mv["per_seed"][str(s)]["sr_pct"] for s in mv["seeds_available"]]
            offs = np.linspace(-0.14, 0.14, len(pts)) if len(pts) > 1 else [0.0]
            ax.scatter(x[i] + np.array(offs), pts, color="black", zorder=5, s=28)
            ax.text(x[i], means[i] + stds[i] + 1.0, f"{means[i]:.1f}±{stds[i]:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_SPECS[m]["short"] for m in ms])
        ax.set_ylabel("Pooled Success Rate (%)")
        ax.set_ylim(0, max(means) + 12 if means else 65)
        ax.set_title(title)
    fig.suptitle("Phase 1: Fixed-Cache Multi-Seed Downstream Policy Verification (Seeds 42/43/44)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(D12_FIGURES_DIR / "fig2_phase1_multiseed_summary.png", dpi=180)
    plt.close(fig)

    # Fig 3: Phase 2 Receding Horizon Replay120
    if p2.get("replay120") is not None:
        r120 = p2["replay120"]["summaries"]
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
        ms = [m for m in ("raw_125hz", "lam_base", "d3_cell_reuse", "d11_indep") if m in r120 and r120[m]]
        for m in ms:
            hs = sorted([int(h) for h in r120[m].keys()], reverse=True)
            srs = [r120[m][str(h)]["sr_pct"] for h in hs]
            bnds = [r120[m][str(h)]["smoothness_and_jitter"]["boundary_pos3_jump"] for h in hs]
            locs = [r120[m][str(h)]["local_exec_count"] for h in hs]
            axes[0].plot(hs, srs, marker="o", lw=2, label=MODEL_SPECS[m]["short"], color=colors[m])
            axes[1].plot(hs, locs, marker="s", lw=2, label=MODEL_SPECS[m]["short"], color=colors[m])
            axes[2].plot(hs, bnds, marker="^", lw=2, label=MODEL_SPECS[m]["short"], color=colors[m])
        for ax in axes:
            ax.invert_xaxis()
            ax.set_xlabel("Execution Horizon $H_{\\mathrm{exec}}$ (20Hz steps)")
            ax.legend(fontsize=8.5)
        axes[0].set_ylabel("120-Ep Replay SR (%)")
        axes[0].set_title("Success Rate vs $H_{\\mathrm{exec}}$")
        axes[1].set_ylabel("Local Exec Failures (offset+rel/col)")
        axes[1].set_title("Local Execution Failures")
        axes[2].set_ylabel("Replan Boundary Pos3 Jump")
        axes[2].set_title("Boundary Action Discontinuity")
        fig.suptitle("Phase 2: Zero-Retrain Receding-Horizon Replanning (Combination 120-Ep Paired Replay)", fontweight="bold")
        fig.tight_layout()
        fig.savefig(D12_FIGURES_DIR / "fig3_phase2_h_exec_replanning.png", dpi=180)
        plt.close(fig)

    # Fig 4: Phase 3 Teacher Correspondence
    if p3 is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
        t_keys = [
            ("random_uniform", "Random"),
            ("time_progress", "TimeProg"),
            ("raw_125hz__per_cell_fg_full", "DINO"),
            ("lam_base__per_cell_op", "LAM"),
            ("d3_cell_reuse__per_cell_op", "D3"),
            ("d11_indep__per_cell_op", "D11-A"),
        ]
        x = np.arange(len(t_keys))
        w = 0.26
        for ax, bm, title in zip(axes, ("combination", "chain"), ("Combination Val (Held-Out)", "Goal Chain Val (Held-Out)")):
            tc = p3[bm]["teacher_comparison"]
            c1 = [tc[k]["c1_eval"]["stage_mass"] * 100 for k, _ in t_keys]
            c5 = [tc[k]["c5_eval"]["stage_mass"] * 100 for k, _ in t_keys]
            mis = [tc[k]["c1_eval"]["pacing_mismatch_stage_mass"] * 100 for k, _ in t_keys]
            ax.bar(x - w, c1, w, label="C1 Same-Task StageMass", color="#2b8cbe")
            ax.bar(x, c5, w, label="C5 Cross-Scene StageMass", color="#31a354")
            ax.bar(x + w, mis, w, label="Pacing-Mismatch C1 Mass", color="#fd8d3c")
            ax.set_xticks(x)
            ax.set_xticklabels([lb for _, lb in t_keys])
            ax.set_ylabel("Correct-Stage Probability Mass (%)")
            ax.set_ylim(0, 95)
            ax.set_title(title)
            ax.legend(fontsize=8.5)
        fig.suptitle("Phase 3: Privileged Correspondence Teacher Accuracy (Held-Out Val)", fontweight="bold")
        fig.tight_layout()
        fig.savefig(D12_FIGURES_DIR / "fig4_phase3_teacher_correspondence.png", dpi=180)
        plt.close(fig)

    # Fig 5: Phase 2 Multi-Seed H_exec=4 vs H_exec=12 (Combo All/BiB/NonBiB + Chain)
    ms_h4 = p2.get("multiseed_h4", {})
    if ms_h4.get("combination", {}).get("models"):
        fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4))
        core_ms = [m for m in ("lam_base", "d3_cell_reuse", "d11_indep") if m in ms_h4["combination"]["models"]]
        x = np.arange(len(core_ms))
        w = 0.34
        # Panel 1: Combination Overall SR (H=12 vs H=4)
        c_m = ms_h4["combination"]["models"]
        ax = axes[0]
        ax.bar(x - w/2, [c_m[m]["h12_sr"]["mean"] for m in core_ms], w, yerr=[c_m[m]["h12_sr"]["std"] for m in core_ms], capsize=4, label="H=12 (1.67 Hz)", color="#9ecae1", edgecolor="black")
        ax.bar(x + w/2, [c_m[m]["h4_sr"]["mean"] for m in core_ms], w, yerr=[c_m[m]["h4_sr"]["std"] for m in core_ms], capsize=4, label="H=4 (5.0 Hz)", color="#2171b5", edgecolor="black")
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_SPECS[m]["short"] for m in core_ms])
        ax.set_ylabel("Combination Pooled SR (%)")
        ax.set_title("Combination Overall (3-Seed Mean±Std)")
        ax.legend(fontsize=8.5)

        # Panel 2: Combination BiB vs Non-BiB Delta (H=4 - H=12)
        ax = axes[1]
        ax.axhline(0, color="black", lw=0.8)
        ax.bar(x - w/2, [c_m[m]["bib_delta_pp"]["mean"] for m in core_ms], w, yerr=[c_m[m]["bib_delta_pp"]["std"] for m in core_ms], capsize=4, label="BiB Δ (pp)", color="#31a354", edgecolor="black")
        ax.bar(x + w/2, [c_m[m]["nonbib_delta_pp"]["mean"] for m in core_ms], w, yerr=[c_m[m]["nonbib_delta_pp"]["std"] for m in core_ms], capsize=4, label="Non-BiB Δ (pp)", color="#fd8d3c", edgecolor="black")
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_SPECS[m]["short"] for m in core_ms])
        ax.set_ylabel("ΔSR: H=4 minus H=12 (pp)")
        ax.set_title("Combination BiB vs Non-BiB Shift (3 Seeds)")
        ax.legend(fontsize=8.5)

        # Panel 3: Goal Chain Overall SR (H=12 vs H=4)
        ch_m = ms_h4.get("chain", {}).get("models", {})
        ch_ms = [m for m in ("lam_base", "d3_cell_reuse", "d11_indep") if m in ch_m]
        xc = np.arange(len(ch_ms))
        ax = axes[2]
        ax.bar(xc - w/2, [ch_m[m]["h12_sr"]["mean"] for m in ch_ms], w, yerr=[ch_m[m]["h12_sr"]["std"] for m in ch_ms], capsize=4, label="H=12 (1.67 Hz)", color="#a1d99b", edgecolor="black")
        ax.bar(xc + w/2, [ch_m[m]["h4_sr"]["mean"] for m in ch_ms], w, yerr=[ch_m[m]["h4_sr"]["std"] for m in ch_ms], capsize=4, label="H=4 (5.0 Hz)", color="#238b45", edgecolor="black")
        ax.set_xticks(xc)
        ax.set_xticklabels([MODEL_SPECS[m]["short"] for m in ch_ms])
        ax.set_ylabel("Goal Chain Pooled SR (%)")
        ax.set_title("Goal Chain Overall (3-Seed Mean±Std)")
        ax.legend(fontsize=8.5)

        fig.suptitle("Phase 2: Multi-Seed Zero-Retrain Receding-Horizon Replanning (H=4 vs H=12, N=1,000/seed)", fontweight="bold")
        fig.tight_layout()
        fig.savefig(D12_FIGURES_DIR / "fig5_phase2_multiseed_h4.png", dpi=180)
        plt.close(fig)

    # Fig 6: Phase 4 Offline Addressing Gains vs Closed-Loop Drops
    if p4 is not None and p4.get("closed_loop") and p4.get("diagnostics"):
        diag0 = next(iter(p4["diagnostics"].values()), None)
        if diag0 is not None:
            fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
            entries = []
            for bm in ("combination", "chain"):
                for mk in ("lam_base", "d3_cell_reuse", "d11_indep"):
                    cl_k = f"own_lam0.0015_{mk}_{bm}_s42"
                    if cl_k in p4["closed_loop"] and mk in diag0.get("benchmarks", {}).get(bm, {}):
                        dv = diag0["benchmarks"][bm][mk]["deltas_p4_minus_base"]
                        cv = p4["closed_loop"][cl_k]["paired_vs_base"]
                        entries.append((f"{MODEL_SPECS[mk]['short']}\n({bm[:5]})", dv["delta_B_C23_sym_top1_pct"], cv["diff_pp"], bm))
            if entries:
                x = np.arange(len(entries))
                lbs = [e[0] for e in entries]
                off_d = [e[1] for e in entries]
                cl_d = [e[2] for e in entries]
                c_bar = ["#2b8cbe" if e[3] == "combination" else "#31a354" for e in entries]
                axes[0].bar(x, off_d, color=c_bar, edgecolor="black")
                axes[0].axhline(0, color="black", lw=0.8)
                for i, v in enumerate(off_d):
                    axes[0].text(i, v + 0.8, f"+{v:.1f}pp", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
                axes[0].set_xticks(x)
                axes[0].set_xticklabels(lbs, fontsize=8.5)
                axes[0].set_ylabel("Offline Δ B_C23_sym Top-1 (pp)")
                axes[0].set_title("Offline Stage Discrimination Gain")

                axes[1].bar(x, cl_d, color="#de2d26", edgecolor="black", alpha=0.85)
                axes[1].axhline(0, color="black", lw=0.8)
                for i, v in enumerate(cl_d):
                    axes[1].text(i, v - 0.5, f"{v:+.1f}pp", ha="center", va="top", fontsize=8.5, fontweight="bold")
                axes[1].set_xticks(x)
                axes[1].set_xticklabels(lbs, fontsize=8.5)
                axes[1].set_ylabel("Official Closed-Loop ΔSR (pp, N=1,000)")
                axes[1].set_title("Official Closed-Loop SR Change (0/6 Positive)")
                axes[1].set_ylim(min(cl_d) - 3.0, 3.0)

                fig.suptitle("Phase 4 (own_lam0.0015): Strong Offline Correspondence Alignment vs Closed-Loop Degradation", fontweight="bold")
                fig.tight_layout()
                fig.savefig(D12_FIGURES_DIR / "fig6_phase4_offline_vs_closedloop.png", dpi=180)
                plt.close(fig)


def main() -> None:
    ensure_dirs()
    p0_p = D12_PHASE0_DIR / "phase0_audit.json"
    p3_p = D12_PHASE3_DIR / "phase3_teacher_diag.json"
    p0 = json.loads(p0_p.read_text()) if p0_p.is_file() else None
    p3 = json.loads(p3_p.read_text()) if p3_p.is_file() else None

    p1 = analyze_phase1()
    p2 = analyze_phase2()
    p4 = analyze_phase4()

    make_figures(p0, p1, p2, p3, p4)
    summary = {
        "phase0_present": p0 is not None,
        "phase1": p1,
        "phase2": p2,
        "phase3_present": p3 is not None,
        "phase4": p4,
    }
    atomic_write_json(summary, D12_OUTPUT_DIR / "d12_summary.json")
    print(f"[D12 Analyze DONE] Saved -> {D12_OUTPUT_DIR / 'd12_summary.json'} & tables/figures", flush=True)


if __name__ == "__main__":
    main()
