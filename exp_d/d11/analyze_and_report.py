#!/usr/bin/env python3
"""D11 Unified Statistical Analysis, Consistency Assertions, CSV Export & Figures.

Produces:
  - `exp_d/d11/outputs/d11_summary.json` (complete structured results + paired stats)
  - `exp_d/d11/outputs/tables/*.csv` (per-task, paired tests, offline, few-shot, Phase 0F)
  - `exp_d/d11/outputs/figures/fig1..fig5_*.png` (publication-grade diagnostics & results)
  - Runs automatic arithmetic consistency assertions on ALL per-task / marginal / transition tables.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_d11")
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
from exp_d.d0_2_slim4x4.analyze import _load_chain_map, _load_combo_map, _load_json, summarize_eval_dir
from exp_d.d2.analyze_and_report import _compare_pair, _summarize_policy_metrics
from exp_d.d4_4.analyze_and_report import _extract_combo_detailed_splits, _has_eval
from exp_d.d6.analyze_and_report import _paired_combo_subset
from exp_d.d9.analyze_and_report import _extract_chain_stage_breakdown
from exp_d.d10_1.phase0a_closed_loop_audit import (
    _boot_paired_diff_ci,
    _chain_step1_audit_pair,
    _load_chain_rows,
    _load_combo_rows,
    _transition_matrix_4x4,
)

from exp_d.d11 import (
    BASELINE_MODELS,
    D3_CELL_REUSE_PRETRAIN_DIR,
    D11_DIAG_DIR,
    D11_FIG_DIR,
    D11_OUTPUT_DIR,
    D11_PHASE0_DIR,
    DEFAULT_SEED,
    VARIANT_SPECS,
    ensure_dirs,
    variant_eval_dir,
    variant_policy_dir,
    variant_pretrain_dir,
)
from exp_d.d11.report_consistency import assert_d101_report_markdown_consistent

TABLES_DIR = D11_OUTPUT_DIR / "tables"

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
    fns = list(rows[0].keys())
    for r in rows[1:]:
        for k in r.keys():
            if k not in fns:
                fns.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fns)
        w.writeheader()
        w.writerows(rows)


def _arm_registry(seed: int) -> Dict[str, Dict[str, Any]]:
    reg: Dict[str, Dict[str, Any]] = {}
    for k, b in BASELINE_MODELS.items():
        cp = b.get("combo_policy_ckpt")
        chp = b.get("chain_policy_ckpt")
        reg[k] = {
            "label": b["label"],
            "pre": D3_CELL_REUSE_PRETRAIN_DIR if k == "d3_cell_reuse" else None,
            "pol": {
                "combination": cp.parent if cp is not None else None,
                "chain": chp.parent if chp is not None else None,
            },
            "eval": {
                "combination": b.get("combo_eval_dir"),
                "chain": b.get("chain_eval_dir"),
            },
        }
    for v, spec in VARIANT_SPECS.items():
        reg[v] = {
            "label": spec["label"],
            "pre": variant_pretrain_dir(v, seed),
            "pol": {
                "combination": variant_policy_dir(v, "combination", seed),
                "chain": variant_policy_dir(v, "chain", seed),
            },
            "eval": {
                "combination": variant_eval_dir(v, "combination", seed),
                "chain": variant_eval_dir(v, "chain", seed),
            },
        }
    return reg


def _extract_pretrain_summary(pre_dir: Optional[Path]) -> Optional[Dict[str, Any]]:
    if pre_dir is None or not (pre_dir / "metrics.json").is_file():
        return None
    m = json.loads((pre_dir / "metrics.json").read_text())
    cfg = m.get("config", {})
    hist = m.get("history", [])
    ips_list = [h["it_per_sec"] for h in hist if "it_per_sec" in h]
    return {
        "label": cfg.get("label"),
        "arm": cfg.get("arm"),
        "pool_mode": cfg.get("pool_mode"),
        "encoder_params": cfg.get("encoder_params"),
        "reader_params_train_only": cfg.get("reader_params_train_only"),
        "predictor_params_train_only": cfg.get("predictor_params_train_only"),
        "total_trainable_params": cfg.get("total_trainable_params"),
        "device_name": cfg.get("device_name"),
        "storage_device": cfg.get("storage_device"),
        "peak_vram_gib": m.get("peak_vram_gib"),
        "elapsed_sec": m.get("elapsed_sec"),
        "mean_it_per_sec": round(sum(ips_list) / len(ips_list), 2) if ips_list else None,
        "grad_calibration": m.get("grad_calibration", []),
        "history": hist,
        "final_val": hist[-1]["val"] if hist else {},
        "export_info": m.get("export_info"),
    }


def _extract_per_task_sr_and_assert(bm: str, eval_dir: Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, int]]:
    loader = _load_combo_map if bm == "combination" else _load_chain_map
    task_stats: Dict[str, Dict[str, int]] = {}
    tot_n = tot_s = def_s = shf_s = 0
    for proto in ("default", "shifted"):
        mp = loader(eval_dir, proto)
        if not mp:
            continue
        for (task, _qid), succ in mp.items():
            d = task_stats.setdefault(
                task,
                {"n": 0, "succ": 0, "default_n": 0, "default_s": 0, "shifted_n": 0, "shifted_s": 0},
            )
            si = int(succ)
            d["n"] += 1
            d["succ"] += si
            d[f"{proto}_n"] += 1
            d[f"{proto}_s"] += si
            tot_n += 1
            tot_s += si
            if proto == "default":
                def_s += si
            else:
                shf_s += si

    # Exact consistency assertions
    assert tot_n == 1000, f"{bm} {eval_dir}: expected 1000 episodes, got {tot_n}"
    assert sum(d["n"] for d in task_stats.values()) == tot_n
    assert sum(d["succ"] for d in task_stats.values()) == tot_s
    assert def_s + shf_s == tot_s

    out: Dict[str, Dict[str, Any]] = {}
    for t in sorted(task_stats.keys()):
        d = task_stats[t]
        assert d["default_s"] + d["shifted_s"] == d["succ"]
        out[t] = {
            "n": d["n"],
            "succ": d["succ"],
            "is_bib": ("in_the_black_bowl" in t) if bm == "combination" else False,
            "sr_pct": round(100.0 * d["succ"] / max(d["n"], 1), 2),
            "default_sr_pct": round(100.0 * d["default_s"] / max(d["default_n"], 1), 2),
            "shifted_sr_pct": round(100.0 * d["shifted_s"] / max(d["shifted_n"], 1), 2),
        }
    return out, {"n": tot_n, "succ": tot_s, "default_succ": def_s, "shifted_succ": shf_s}


def _combo_deep_pair_audit(eval_a: Path, eval_b: Path, label_a: str, label_b: str) -> Dict[str, Any]:
    """Deep paired Combination audit (A=baseline/ref, B=target) with 4x4 matrix, clean-grasp & assertions."""
    ra = _load_combo_rows(eval_a)
    rb = _load_combo_rows(eval_b)
    keys = sorted(ra.keys())
    assert set(keys) == set(rb.keys())

    all_t = _transition_matrix_4x4(ra, rb, keys)
    bib_t = _transition_matrix_4x4(ra, rb, [k for k in keys if ra[k]["is_bib"]])
    non_t = _transition_matrix_4x4(ra, rb, [k for k in keys if not ra[k]["is_bib"]])

    tasks = sorted({k[1] for k in keys})
    per_task: Dict[str, Any] = {}
    sum_sa = sum_sb = sum_swp = sum_wps = sum_n10 = sum_n01 = 0
    for t in tasks:
        tk = [k for k in keys if k[1] == t]
        tm = _transition_matrix_4x4(ra, rb, tk)
        sa = tm["marginal_A"]["Success"]
        sb = tm["marginal_B"]["Success"]
        swp = tm["matrix_row_A_col_B"]["Success"]["wrong_place"]
        wps = tm["matrix_row_A_col_B"]["wrong_place"]["Success"]
        n10 = tm["paired_sr_B_minus_A"]["n10"]
        n01 = tm["paired_sr_B_minus_A"]["n01"]
        assert n10 - n01 == sb - sa, f"Task {t}: n10-n01 != sb-sa"
        sum_sa += sa
        sum_sb += sb
        sum_swp += swp
        sum_wps += wps
        sum_n10 += n10
        sum_n01 += n01
        per_task[t] = {
            "n": len(tk),
            "is_bib": bool(ra[tk[0]]["is_bib"]),
            "a_succ": sa,
            "b_succ": sb,
            "diff_pp": tm["paired_sr_B_minus_A"]["diff_pp"],
            "mcnemar_p": tm["paired_sr_B_minus_A"]["mcnemar_p"],
            "n10": n10,
            "n01": n01,
            "S_to_wp": swp,
            "wp_to_S": wps,
            "matrix_4x4": tm["matrix_row_A_col_B"],
        }

    # Exact consistency assertions: per-task sums MUST equal aggregate totals!
    assert sum_sa == all_t["marginal_A"]["Success"]
    assert sum_sb == all_t["marginal_B"]["Success"]
    assert sum_swp == all_t["matrix_row_A_col_B"]["Success"]["wrong_place"]
    assert sum_wps == all_t["matrix_row_A_col_B"]["wrong_place"]["Success"]
    assert sum_n10 == all_t["paired_sr_B_minus_A"]["n10"]
    assert sum_n01 == all_t["paired_sr_B_minus_A"]["n01"]
    assert bib_t["marginal_B"]["Success"] + non_t["marginal_B"]["Success"] == sum_sb

    return {
        "ref_A": label_a,
        "target_B": label_b,
        "all_1000": all_t,
        "bib_300": bib_t,
        "non_bib_700": non_t,
        "per_task": per_task,
        "consistency_verified": True,
    }


def _chain_deep_pair_audit(eval_a: Path, eval_b: Path, label_a: str, label_b: str) -> Dict[str, Any]:
    """Deep paired Goal Chain audit (A=ref, B=target) with 2x2 Step-1 selection-bias decomposition."""
    ra = _load_chain_rows(eval_a)
    rb = _load_chain_rows(eval_b)
    res = _chain_step1_audit_pair(ra, rb, label_a, label_b)
    # Consistency assertions on 2x2 counts
    c = res["counts_2x2"]
    assert sum(c.values()) == 1000
    keys = sorted(ra.keys())
    sa_tot = sum(1 for k in keys if ra[k]["success"])
    sb_tot = sum(1 for k in keys if rb[k]["success"])
    # Check per-task sum
    tasks = sorted({k[1] for k in keys})
    per_task = {}
    s_a = s_b = 0
    for t in tasks:
        tk = [k for k in keys if k[1] == t]
        a_arr = np.array([1 if ra[k]["success"] else 0 for k in tk])
        b_arr = np.array([1 if rb[k]["success"] else 0 for k in tk])
        s_a += int(a_arr.sum())
        s_b += int(b_arr.sum())
        per_task[t] = _boot_paired_diff_ci(b_arr, a_arr)
    assert s_a == sa_tot and s_b == sb_tot
    res["per_task_paired"] = per_task
    res["consistency_verified"] = True
    return res


def _plot_figures(summary: Dict[str, Any]) -> None:
    D11_FIG_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Figure 1: Phase 0 Donor Compatibility & Matcher Comparison ----
    p0 = summary.get("phase0")
    if p0:
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
        # Panel A: D3 Active-Cell Router Top-1 per stage (same_stage vs diff_goal|same_stage)
        ax = axes[0]
        ps_co = p0["d3_original_active_cell_router"]["combination"]["top1"]["per_stage"]
        stages = ["approach", "grasp", "carry", "release"]
        ss_v = [ps_co[s]["same_stage"] * 100 for s in stages]
        dg_v = [ps_co[s]["diff_goal_loc_given_same_stage"] * 100 for s in stages]
        x = np.arange(len(stages))
        ax.bar(x - 0.18, ss_v, 0.34, label="Same Stage (%)", color="#2b6cb0")
        ax.bar(x + 0.18, dg_v, 0.34, label="Diff Goal | Same Stage (%)", color="#c53030")
        ax.set_xticks(x)
        ax.set_xticklabels(stages)
        ax.set_ylim(0, 105)
        ax.set_ylabel("%")
        ax.set_title("Phase 0: D3 Top-1 Local vs Goal (Combo)")
        ax.legend(frameon=False, fontsize=7.5)

        # Panel B: Chain per stage (same_stage, same_obj, diff_step2|same_stage&obj)
        ax = axes[1]
        ps_ch = p0["d3_original_active_cell_router"]["chain"]["top1"]["per_stage"]
        cst = [f"kin_stage_{i}" for i in range(6) if f"kin_stage_{i}" in ps_ch]
        x = np.arange(len(cst))
        ax.bar(x - 0.2, [ps_ch[s]["same_stage"] * 100 for s in cst], 0.36, label="Same Stage (%)", color="#2b6cb0")
        ax.bar(x + 0.2, [ps_ch[s]["diff_step2_given_same_stage_obj"] * 100 for s in cst], 0.36, label="Diff Step2 | Stg+Obj (%)", color="#c53030")
        ax.set_xticks(x)
        ax.set_xticklabels([s.replace("kin_stage_", "S") for s in cst])
        ax.set_ylim(0, 105)
        ax.set_title("Phase 0: D3 Top-1 Local vs Step2 (Chain)")
        ax.legend(frameon=False, fontsize=7.5)

        # Panel C: 64x4 In-Batch Matcher comparison
        ax = axes[2]
        m_show = ["dino_fg_delta", "dino_ms_curr", "d3_router_chunk", "e0_zop_view", "e0_plus_ms", "d3_zop_fg"]
        su = p0["sampling_64x4_audit"]["quartile_uniform"]
        co_m = [su["combination_20eps_in_mixed"]["matchers"][m]["top1"]["same_stage"] * 100 for m in m_show]
        ch_m = [su["chain_44eps_in_mixed"]["matchers"][m]["top1"]["same_stage"] * 100 for m in m_show]
        mx_m = [
            0.5 * (
                su["mixed_64x4_cross_benchmark"][m]["chain_same_bm_top1"]
                + su["mixed_64x4_cross_benchmark"][m]["combo_same_bm_top1"]
            ) * 100
            for m in m_show
        ]
        x = np.arange(len(m_show))
        ax.bar(x - 0.25, co_m, 0.24, label="Combo SameStg", color="#3182ce")
        ax.bar(x, ch_m, 0.24, label="Chain SameStg", color="#38a169")
        ax.bar(x + 0.25, mx_m, 0.24, label="Mixed SameBM", color="#805ad5")
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace("_", "\n") for m in m_show], fontsize=7)
        ax.set_ylim(50, 102)
        ax.set_title("Phase 0: 64x4 In-Batch Matcher Quality")
        ax.legend(frameon=False, fontsize=7)

        fig.tight_layout()
        fig.savefig(D11_FIG_DIR / "fig1_phase0_donor_compatibility.png")
        plt.close(fig)

    # ---- Figure 2: Pretraining Health & Anti-Shortcut Curves (D11-A vs D11-B) ----
    po = summary.get("pretrain_overhead", {})
    if po.get("d11_indep") and po.get("d11_group"):
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
        for arm, col, lbl in (("d11_indep", "#dd6b20", "D11-A (Indep)"), ("d11_group", "#2b6cb0", "D11-B (Group)")):
            hist = po[arm]["history"]
            steps = [h["step"] / 1000.0 for h in hist]
            r2_c = [h["val"]["per_split"]["mixed"]["audit"]["r2_correct_top8"] for h in hist]
            r2_sh = [h["val"]["per_split"]["mixed"]["audit"]["r2_shuffled_top8"] for h in hist]
            r2_q = [h["val"]["per_split"]["mixed"]["audit"]["r2_qonly_top8"] for h in hist]
            axes[0].plot(steps, r2_c, "-o", ms=3.5, color=col, label=f"{lbl} Correct")
            axes[0].plot(steps, r2_sh, "--", color=col, alpha=0.6, label=f"{lbl} Shuffled")
            if arm == "d11_group":
                axes[0].plot(steps, r2_q, ":", color="#718096", label="Query-Only Probe")

            dnopos = [h["val"]["per_split"]["mixed"]["audit"]["delta_remove_pos_donor"] for h in hist]
            drepf = [h["val"]["per_split"]["mixed"]["audit"]["delta_replace_future"] for h in hist]
            gvi = [h["val"]["per_split"]["mixed"]["audit"]["group_vs_indep_loss_gain"] for h in hist]
            axes[1].plot(steps, gvi, "-o", ms=3.5, color=col, label=f"{lbl} Grp>Ind")
            axes[1].plot(steps, drepf, "--s", ms=3, color=col, alpha=0.7, label=f"{lbl} ΔRepFut")

            pm = [h["val"]["per_split"]["mixed"]["audit"]["attn"]["pos_mass"] for h in hist]
            t1 = [h["val"]["per_split"]["mixed"]["audit"]["attn"]["top1_is_pos"] for h in hist]
            axes[2].plot(steps, pm, "-o", ms=3.5, color=col, label=f"{lbl} PosMass")
            axes[2].plot(steps, t1, "--^", ms=3, color=col, alpha=0.7, label=f"{lbl} Top1=Pos")

        axes[0].set_title("Val Top-8 R²: Correct vs Shuffled vs Q-Only")
        axes[0].set_xlabel("Step (k)")
        axes[0].set_ylabel("R²")
        axes[0].legend(frameon=False, fontsize=7)

        axes[1].axhline(0.0, color="k", lw=0.8, ls=":")
        axes[1].set_title("Multi-Stage Trajectory Gain & Future Ablation")
        axes[1].set_xlabel("Step (k)")
        axes[1].set_ylabel("Loss Delta (positive = helpful)")
        axes[1].legend(frameon=False, fontsize=7)

        axes[2].axhline(0.25, color="k", lw=0.8, ls=":", label="Random (0.25)")
        axes[2].set_title("Reader Positive-Donor Attention")
        axes[2].set_xlabel("Step (k)")
        axes[2].set_ylabel("Mass / Accuracy")
        axes[2].legend(frameon=False, fontsize=7)

        fig.tight_layout()
        fig.savefig(D11_FIG_DIR / "fig2_pretrain_health_antishortcut.png")
        plt.close(fig)

    # ---- Figure 3: Frozen-Encoder Re-Init Reader Few-Shot Probe ----
    fs = summary.get("fewshot_reader")
    if fs:
        mks = [k for k in ("lam_base", "d3_cell_reuse", "d10_diff", "d11_indep", "d11_group") if k in fs]
        if mks:
            fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
            x = np.arange(len(mks))
            short_map = {
                "lam_base": "LAM_Base",
                "d3_cell_reuse": "D3-CellReuse",
                "d10_diff": "D10-A\n(Diff)",
                "d11_indep": "D11-A\n(Indep)",
                "d11_group": "D11-B\n(Group)",
            }
            lbls = [short_map.get(k, k) for k in mks]
            r2_ind = [fs[k]["modes"]["independent"]["val_splits"]["mixed"]["r2_correct_top8"] for k in mks]
            r2_grp = [fs[k]["modes"]["trajectory_group"]["val_splits"]["mixed"]["r2_correct_top8"] for k in mks]
            r2_sh = [fs[k]["modes"]["trajectory_group"]["val_splits"]["mixed"]["r2_shuffled_top8"] for k in mks]
            axes[0].bar(x - 0.25, r2_ind, 0.24, label="Fresh Reader (Indep Pool)", color="#dd6b20")
            axes[0].bar(x, r2_grp, 0.24, label="Fresh Reader (Group Pool)", color="#2b6cb0")
            axes[0].bar(x + 0.25, r2_sh, 0.24, label="Shuffled Pool", color="#a0aec0")
            axes[0].set_xticks(x)
            axes[0].set_xticklabels(lbls, fontsize=8)
            axes[0].set_ylim(0, 0.31)
            axes[0].set_ylabel("Held-out Val Top-8 R²")
            axes[0].set_title("Frozen Encoder + Fresh Re-Init Reader (Few-Shot)")
            axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")

            g_sh = [fs[k]["modes"]["trajectory_group"]["val_splits"]["mixed"]["gain_vs_shuffled"] for k in mks]
            g_gi = [fs[k]["modes"]["trajectory_group"]["val_splits"]["mixed"]["group_vs_indep_loss_gain"] for k in mks]
            axes[1].bar(x - 0.18, g_sh, 0.34, label="Gain vs Shuffled", color="#38a169")
            axes[1].bar(x + 0.18, [v * 10.0 for v in g_gi], 0.34, label="10x (Group > Indep Gain)", color="#805ad5")
            axes[1].axhline(0.0, color="k", lw=0.8)
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(lbls, fontsize=8)
            axes[1].set_ylim(0, 0.108)
            axes[1].set_ylabel("Loss Reduction")
            axes[1].set_title("Independent Donor & Multi-Stage Group Gains")
            axes[1].legend(frameon=False, fontsize=7.5)

            fig.tight_layout()
            fig.savefig(D11_FIG_DIR / "fig3_offline_and_fewshot_reader.png")
            plt.close(fig)

    # ---- Figure 4: Phase 0F Downstream Conditional Reading (D3 vs D10-A vs D11-A vs D11-B) ----
    p0f_ref = summary.get("phase0f_d101_ref") or {}
    p0f_d11 = summary.get("phase0f_d11") or {}
    if p0f_d11 and p0f_ref:
        def _get_p0f_model(bm: str, mk: str) -> Optional[Dict[str, Any]]:
            if bm in p0f_d11 and mk in p0f_d11[bm].get("models", {}):
                return p0f_d11[bm]["models"][mk]
            if bm in p0f_ref and mk in p0f_ref[bm].get("models", {}):
                return p0f_ref[bm]["models"][mk]
            return None

        p0f_keys = [k for k in ("d3_cell_reuse", "d10_diff", "d11_indep", "d11_group")
                    if _get_p0f_model("combination", k) and _get_p0f_model("chain", k)]
        if p0f_keys:
            fig, axes = plt.subplots(1, 3, figsize=(14.0, 3.9))
            x = np.arange(len(p0f_keys))
            p0f_lbl_map = {"d3_cell_reuse": "D3", "d10_diff": "D10-A", "d11_indep": "D11-A", "d11_group": "D11-B"}
            lbls = [p0f_lbl_map.get(k, k) for k in p0f_keys]
            cols = ["#2f855a", "#d69e2e", "#dd6b20", "#2b6cb0"][: len(p0f_keys)]

            # Panel A: C5 Cross-Scene Operation Reuse Gain vs Random (Combo & Chain)
            c5_co = [_get_p0f_model("combination", k)["contrasts"]["cross_scene_op_reuse_gain_vs_random_full"]["mean"] for k in p0f_keys]
            c5_ch = [_get_p0f_model("chain", k)["contrasts"]["cross_scene_op_reuse_gain_vs_random_full"]["mean"] for k in p0f_keys]
            axes[0].bar(x - 0.18, c5_co, 0.34, label="Combination C5 Gain", color="#3182ce")
            axes[0].bar(x + 0.18, c5_ch, 0.34, label="Goal Chain C5 Gain", color="#38a169")
            axes[0].axhline(0.0, color="k", lw=0.8)
            axes[0].set_xticks(x)
            axes[0].set_xticklabels(lbls)
            axes[0].set_ylim(0, 0.032)
            axes[0].set_ylabel("MSE10 Reduction (C7 - C5)")
            axes[0].set_title("Phase 0F: C5 Cross-Layout Reuse Gain")
            axes[0].legend(frameon=False, fontsize=7.5, loc="upper right")

            # Panel B: B_C23_sym Correct-Stage Attention Share & Top-1 Select Acc (Combo & Chain)
            b23_co = [_get_p0f_model("combination", k)["protocol_b_matched_K2"]["B_C23_sibling_choice_sym"]["correct_stage_attn_share"] * 100 for k in p0f_keys]
            b23_ch = [_get_p0f_model("chain", k)["protocol_b_matched_K2"]["B_C23_sibling_choice_sym"]["correct_stage_attn_share"] * 100 for k in p0f_keys]
            axes[1].bar(x - 0.18, b23_co, 0.34, label="Combo B_C23 Attn%", color="#805ad5")
            axes[1].bar(x + 0.18, b23_ch, 0.34, label="Chain B_C23 Attn%", color="#d53f8c")
            axes[1].axhline(50.0, color="k", lw=0.8, ls=":", label="Chance (50%)")
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(lbls)
            axes[1].set_ylim(45, 65)
            axes[1].set_ylabel("Correct-Stage Attn Share (%)")
            axes[1].set_title("Phase 0F: B_C23_sym Stage Addressing")
            axes[1].legend(frameon=False, fontsize=7.5, loc="upper right")

            # Panel C: Full Demo C1 vs C2 MSE10 & CF Following Cosine (Combo)
            c1_co = [_get_p0f_model("combination", k)["protocol_a_full"]["C1_correct_full"]["mse10"] for k in p0f_keys]
            c2_co = [_get_p0f_model("combination", k)["protocol_a_full"]["C2_correct_stage_masked"]["mse10"] for k in p0f_keys]
            c1_ch = [_get_p0f_model("chain", k)["protocol_a_full"]["C1_correct_full"]["mse10"] for k in p0f_keys]
            c2_ch = [_get_p0f_model("chain", k)["protocol_a_full"]["C2_correct_stage_masked"]["mse10"] for k in p0f_keys]
            axes[2].bar(x - 0.27, c1_co, 0.17, label="Combo C1", color="#2b6cb0")
            axes[2].bar(x - 0.09, c2_co, 0.17, label="Combo C2", color="#90cdf4")
            axes[2].bar(x + 0.09, c1_ch, 0.17, label="Chain C1", color="#2f855a")
            axes[2].bar(x + 0.27, c2_ch, 0.17, label="Chain C2", color="#9ae6b4")
            axes[2].set_xticks(x)
            axes[2].set_xticklabels(lbls)
            axes[2].set_ylim(0, 0.056)
            axes[2].set_ylabel("Val Action MSE10 (lower = better)")
            axes[2].set_title("Phase 0F: C1 Full Demo vs C2 Stage-Only")
            axes[2].legend(frameon=False, fontsize=7, ncol=2, loc="upper left")

            fig.tight_layout()
            fig.savefig(D11_FIG_DIR / "fig4_phase0f_cond_reading.png")
            plt.close(fig)

    # ---- Figure 5: Closed-Loop Dual-Benchmark Comparison ----
    ev_co = summary.get("eval", {}).get("combination", {})
    ev_ch = summary.get("eval", {}).get("chain", {})
    show_m = [k for k in ("lam_base", "d3_cell_reuse", "d10_diff", "d11_indep", "d11_group") if k in ev_co and k in ev_ch]
    if show_m:
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
        x = np.arange(len(show_m))
        short_cl = {
            "lam_base": "LAM_Base",
            "d3_cell_reuse": "D3-CellReuse",
            "d10_diff": "D10-A\n(Diff)",
            "d11_indep": "D11-A\n(Indep)",
            "d11_group": "D11-B\n(Group)",
        }
        lbls = [short_cl.get(k, k) for k in show_m]
        co_sr = [ev_co[k]["pooled_def_shf"] for k in show_m]
        ch_sr = [ev_ch[k]["pooled_def_shf"] for k in show_m]
        colors = ["#718096", "#2f855a", "#d69e2e", "#dd6b20", "#2b6cb0"][: len(show_m)]
        for ax, vals, title, ref_y in (
            (axes[0], co_sr, "LIBERO Combination Unseen-10 (N=1,000)", 44.6),
            (axes[1], ch_sr, "LIBERO Goal Chain (N=1,000)", 52.7),
        ):
            bars = ax.bar(x, vals, width=0.55, color=colors)
            ax.axhline(ref_y, color="#2f855a", ls="--", lw=1.0, label=f"D3 ({ref_y}%)")
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
            ax.set_xticks(x)
            ax.set_xticklabels(lbls, fontsize=8)
            ax.set_ylim(0, max(vals) + 10)
            ax.set_ylabel("Pooled Success Rate (%)")
            ax.set_title(title)
            ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(D11_FIG_DIR / "fig5_closed_loop_paired.png")
        plt.close(fig)


def main() -> None:
    ensure_dirs()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    p = argparse.ArgumentParser(description="D11 Unified Statistical Analysis & Plots")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    # Always verify D10.1 consistency first
    d101 = REPO_ROOT / "exp_d/d10_1"
    d101_chk = assert_d101_report_markdown_consistent(
        report_path=d101 / "REPORT.md",
        audit_json_path=d101 / "outputs/phase0a/phase0a_closed_loop_audit.json",
        combo_csv_path=d101 / "outputs/tables/table_0a_combo_tasks.csv",
    )

    reg = _arm_registry(args.seed)
    baselines = ["lam_base", "d3_cell_reuse", "d10_diff", "d10_relational"]
    d11_arms = ["d11_indep", "d11_group"]
    all_arms = baselines + d11_arms

    summary: Dict[str, Any] = {
        "seed": args.seed,
        "d101_consistency": d101_chk,
        "phase0": _load_json(D11_PHASE0_DIR / "phase0_donor_audit.json"),
        "pretrain_overhead": {arm: _extract_pretrain_summary(reg[arm]["pre"]) for arm in d11_arms},
        "offline": _load_json(D11_DIAG_DIR / "offline" / f"d11_offline_summary_seed{args.seed}.json"),
        "fewshot_reader": _load_json(D11_DIAG_DIR / "fewshot_reader" / f"d11_fewshot_reader_seed{args.seed}.json"),
        "d63": _load_json(D11_DIAG_DIR / "d63" / f"d11_d63_summary_seed{args.seed}.json"),
        "container_probe": _load_json(D11_DIAG_DIR / "container" / f"same_loc_container_probe_seed{args.seed}.json"),
        "d61_probe": _load_json(D11_DIAG_DIR / "d61" / f"d11_d61_probe_summary_seed{args.seed}.json"),
        "phase0f_d11": _load_json(D11_DIAG_DIR / "phase0f" / f"d11_phase0f_seed{args.seed}.json"),
        "phase0f_d101_ref": _load_json(REPO_ROOT / "exp_d/d10_1/outputs/phase0f/phase0f_cond_addressing.json"),
        "wp_breakdown": {
            arm: _load_json(D11_DIAG_DIR / "wp_breakdown" / arm / "wp_refined_summary.json")
            for arm in d11_arms
        },
        "policies": {"combination": {}, "chain": {}},
        "eval": {"combination": {}, "chain": {}},
        "per_task_sr": {"combination": {}, "chain": {}},
        "combo_splits": {},
        "chain_stages": {},
        "paired": {"combination": {}, "chain": {}},
        "deep_paired_combo": {},
        "deep_paired_chain": {},
    }

    for bm in ("combination", "chain"):
        for arm in all_arms:
            pdir = reg[arm]["pol"].get(bm)
            if pdir is not None and (pdir / "metrics.json").is_file():
                summary["policies"][bm][arm] = _summarize_policy_metrics(pdir)
            edir = reg[arm]["eval"].get(bm)
            if edir is not None and _has_eval(edir):
                ev = summarize_eval_dir(bm, edir)
                pt, totals = _extract_per_task_sr_and_assert(bm, edir)
                assert ev["pooled_succ"] == totals["succ"], f"SR mismatch in {bm}/{arm}"
                summary["eval"][bm][arm] = ev
                summary["per_task_sr"][bm][arm] = pt
                if bm == "combination":
                    summary["combo_splits"][arm] = _extract_combo_detailed_splits(edir)
                else:
                    summary["chain_stages"][arm] = _extract_chain_stage_breakdown(edir)

    # Paired comparisons: D11-B vs D11-A, and both D11 arms vs D3 / D10-A / LAM_Base
    pairs = [("d11_group", "d11_indep")] + [(arm, b) for arm in d11_arms for b in ("d3_cell_reuse", "d10_diff", "lam_base")]
    for a, b in pairs:
        ea, eb = reg[a]["eval"]["combination"], reg[b]["eval"]["combination"]
        if ea is not None and eb is not None and _has_eval(ea) and _has_eval(eb):
            res = _compare_pair(_load_combo_map, reg[a]["label"], ea, reg[b]["label"], eb)
            res["bib"] = _paired_combo_subset(ea, eb, bib_only=True)
            res["non_bib"] = _paired_combo_subset(ea, eb, bib_only=False)
            summary["paired"]["combination"][f"{a}_vs_{b}"] = res
            # Deep paired audit (ref=b, target=a -> diff = a - b!)
            summary["deep_paired_combo"][f"{b}_to_{a}"] = _combo_deep_pair_audit(eb, ea, reg[b]["label"], reg[a]["label"])

        ea_c, eb_c = reg[a]["eval"]["chain"], reg[b]["eval"]["chain"]
        if ea_c is not None and eb_c is not None and _has_eval(ea_c) and _has_eval(eb_c):
            summary["paired"]["chain"][f"{a}_vs_{b}"] = _compare_pair(
                _load_chain_map, reg[a]["label"], ea_c, reg[b]["label"], eb_c
            )
            summary["deep_paired_chain"][f"{b}_to_{a}"] = _chain_deep_pair_audit(eb_c, ea_c, reg[b]["label"], reg[a]["label"])

    # Export CSV tables
    for bm in ("combination", "chain"):
        if summary["per_task_sr"][bm]:
            arms_ok = [k for k in all_arms if k in summary["per_task_sr"][bm]]
            tasks = sorted(next(iter(summary["per_task_sr"][bm].values())).keys())
            rows = []
            for t in tasks:
                row: Dict[str, Any] = {"task": t}
                if bm == "combination":
                    row["is_bib"] = summary["per_task_sr"][bm][arms_ok[0]][t]["is_bib"]
                for k in arms_ok:
                    row[f"{k}_sr_pct"] = summary["per_task_sr"][bm][k][t]["sr_pct"]
                rows.append(row)
            _write_csv(TABLES_DIR / f"per_task_{bm}_sr.csv", rows)

    # Paired closed-loop statistical tests CSV
    paired_rows = []
    for bm in ("combination", "chain"):
        for pk, pv in summary["paired"].get(bm, {}).items():
            pl = pv.get("pooled", {})
            paired_rows.append({
                "benchmark": bm,
                "comparison": pk,
                "a_sr_pct": pl.get("a_sr_pct"),
                "b_sr_pct": pl.get("b_sr_pct"),
                "diff_pp": pl.get("diff_pp"),
                "ci95_lo_pp": pl.get("ci95_lo"),
                "ci95_hi_pp": pl.get("ci95_hi"),
                "n10_a_only": pl.get("n10_a_only"),
                "n01_b_only": pl.get("n01_b_only"),
                "mcnemar_p": pl.get("mcnemar_p"),
            })
    _write_csv(TABLES_DIR / "paired_closed_loop_tests.csv", paired_rows)

    # Few-shot frozen-encoder reader CSV
    fs = summary.get("fewshot_reader") or {}
    fs_rows = []
    for mk, mv in fs.items():
        for mode_k, md in mv.get("modes", {}).items():
            mx = md.get("val_splits", {}).get("mixed", {})
            fs_rows.append({
                "model": mk,
                "label": mv.get("label"),
                "train_pool_mode": mode_k,
                "r2_correct_top8": mx.get("r2_correct_top8"),
                "r2_shuffled_top8": mx.get("r2_shuffled_top8"),
                "r2_null_top8": mx.get("r2_null_top8"),
                "r2_qonly_top8": mx.get("r2_qonly_top8"),
                "gain_vs_shuffled": mx.get("gain_vs_shuffled"),
                "gain_vs_qonly": mx.get("gain_vs_qonly"),
                "group_vs_indep_loss_gain": mx.get("group_vs_indep_loss_gain"),
                "pos_mass": mx.get("attn", {}).get("pos_mass"),
                "top1_is_pos": mx.get("attn", {}).get("top1_is_pos"),
            })
    _write_csv(TABLES_DIR / "fewshot_reader_probe.csv", fs_rows)

    # Phase 0F conditional reading CSV
    p0f_rows = []
    for src_d in (summary.get("phase0f_d101_ref") or {}, summary.get("phase0f_d11") or {}):
        for bm in ("combination", "chain"):
            for mk, mv in src_d.get(bm, {}).get("models", {}).items():
                pa = mv.get("protocol_a_full", {})
                pb = mv.get("protocol_b_matched_K2", {})
                ct = mv.get("contrasts", {})
                p0f_rows.append({
                    "benchmark": bm,
                    "model": mk,
                    "c1_mse10": pa.get("C1_correct_full", {}).get("mse10"),
                    "c2_mse10": pa.get("C2_correct_stage_masked", {}).get("mse10"),
                    "c3_mse10": pa.get("C3_wrong_stage_sibling_masked", {}).get("mse10"),
                    "c4_mse10": pa.get("C4_simbg_difftarget_full", {}).get("mse10"),
                    "c5_mse10": pa.get("C5_sameop_diffscene_full", {}).get("mse10"),
                    "c7_mse10": pa.get("C7_random_full", {}).get("mse10"),
                    "c8_mse10": pa.get("C8_nodemo", {}).get("mse10"),
                    "c1_stg_lift": pa.get("C1_correct_full", {}).get("correct_stage_lift"),
                    "c1_goal_lift": pa.get("C1_correct_full", {}).get("goal_cell_lift"),
                    "c5_gain_vs_rand": ct.get("cross_scene_op_reuse_gain_vs_random_full", {}).get("mean"),
                    "c5_gain_place": ct.get("cross_scene_op_reuse_gain_vs_random_place_stages", {}).get("mean"),
                    "bc23_attn_share": pb.get("B_C23_sibling_choice_sym", {}).get("correct_stage_attn_share"),
                    "bc23_top1_acc": pb.get("B_C23_sibling_choice_sym", {}).get("top1_select_acc"),
                    "bc23_mse10": pb.get("B_C23_sibling_choice_sym", {}).get("mse10"),
                    "cf_c4_over_c1": ct.get("counterfactual_following", {}).get("damage_ratio_c4_over_c1"),
                    "cf_cos_toward_c4": ct.get("counterfactual_following", {}).get("cos_shift_toward_c4_gt"),
                })
    _write_csv(TABLES_DIR / "phase0f_cond_reading.csv", p0f_rows)

    summary["phase0e_kv"] = _load_json(D11_DIAG_DIR / "phase0e_kv" / f"d11_phase0e_kv_seed{args.seed}.json")

    out_path = D11_OUTPUT_DIR / "d11_summary.json"
    atomic_write_json(summary, out_path)
    _plot_figures(summary)
    print(f"[D11Analyze] Saved summary -> {out_path} & figures -> {D11_FIG_DIR} (ALL CONSISTENCY ASSERTIONS PASSED)", flush=True)


if __name__ == "__main__":
    main()
