"""E20 Comprehensive Statistical Analysis, Offline-vs-Closed-Loop Correlation & Report Generator.

Produces under `e20/outputs/`:
  - `e20_master_closed_loop.csv` & `e20_master_closed_loop.json`
  - `e20_paired_stats.csv` (10,000 paired bootstrap 95% CI + exact two-sided McNemar test on `init_sha256`-matched trials)
  - `e20_offline_vs_closed_loop_corr.csv` (Pearson r, Spearman rho, p-values across all models & pure-video subset)
  - `figures/fig1..fig5.png`
  - `REPORT.md`
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from . import CORE_MODEL_KEYS, E20_OUTPUT_DIR, MODEL_REGISTRY


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def _load_rollout_map(
    csv_path: Path,
    success_col: str = "demo_following_success",
    key_prefix: str = "",
) -> Dict[Tuple[str, int], Tuple[int, str]]:
    """Load `(task, layout) -> (success_int, init_sha256)` for exact paired testing."""
    out: Dict[Tuple[str, int], Tuple[int, str]] = {}
    if not csv_path.is_file():
        return out
    with open(csv_path, "r", newline="") as f:
        for row in csv.DictReader(f):
            tname = f"{key_prefix}{row['task']}" if key_prefix else row["task"]
            key = (tname, int(row["layout"]))
            val = 1 if str(row[success_col]).strip().lower() in ("true", "1") else 0
            out[key] = (val, row.get("init_sha256", ""))
    return out


def paired_binary_stats(
    map_b: Dict[Tuple[str, int], Tuple[int, str]],
    map_a: Dict[Tuple[str, int], Tuple[int, str]],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Exact paired binary comparison (B vs A) verifying `init_sha256` match."""
    keys = sorted(set(map_b.keys()) & set(map_a.keys()))
    if not keys:
        return {"n": 0}
    b_arr = np.array([map_b[k][0] for k in keys], dtype=np.int32)
    a_arr = np.array([map_a[k][0] for k in keys], dtype=np.int32)
    sha_match = sum(1 for k in keys if map_b[k][1] == map_a[k][1])

    diff = b_arr - a_arr
    wins = int(np.sum(diff == 1))
    losses = int(np.sum(diff == -1))
    ties = int(np.sum(diff == 0))
    delta_pp = float(np.mean(diff) * 100.0)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_deltas = diff[idx].mean(axis=1) * 100.0
    ci_lo, ci_hi = float(np.percentile(boot_deltas, 2.5)), float(np.percentile(boot_deltas, 97.5))

    n_disc = wins + losses
    if n_disc > 0:
        mcnemar_p = float(stats.binomtest(min(wins, losses), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    else:
        mcnemar_p = 1.0

    sig = (ci_lo > 0.0) or (ci_hi < 0.0)
    return {
        "n": len(keys),
        "sha_match": sha_match,
        "sr_b_pct": float(b_arr.mean() * 100.0),
        "sr_a_pct": float(a_arr.mean() * 100.0),
        "delta_pp": delta_pp,
        "ci_lo_pp": ci_lo,
        "ci_hi_pp": ci_hi,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mcnemar_p": mcnemar_p,
        "significant": bool(sig),
    }


def collect_all_runs(out_root: Path) -> List[Dict[str, Any]]:
    """Scan `e20/outputs/policies/<model_key>/<train_mode>/` and collect all train + eval metrics."""
    rows: List[Dict[str, Any]] = []
    pol_root = out_root / "policies"
    eval_root = out_root / "eval"
    if not pol_root.is_dir():
        return rows

    ordered_keys = list(CORE_MODEL_KEYS)
    mode_order = ["joint_action_align", "joint_action_only", "frozen_action_align", "frozen_align_only"]

    for mk in ordered_keys:
        mdir = pol_root / mk
        if not mdir.is_dir():
            continue
        spec = MODEL_REGISTRY[mk]
        for tm in mode_order:
            tdir = mdir / tm
            if not tdir.is_dir():
                continue
            tmetrics = _load_json(tdir / "metrics.json") or {}
            edir = eval_root / mk / tm

            best_ep = tmetrics.get("best_epoch")
            best_val = None
            for h in tmetrics.get("history", []):
                if h.get("epoch") == best_ep:
                    best_val = h.get("val")
                    break

            row: Dict[str, Any] = {
                "model_key": mk,
                "display_name": spec.display_name,
                "group": spec.group,
                "train_mode": tm,
                "is_postvq_lapa": spec.is_postvq_lapa,
                "is_action_supervised": spec.is_action_supervised,
                "best_epoch": best_ep,
                "val_cross_mse10": best_val["ddim"]["cross"]["action10_mse"] if best_val else None,
                "val_no_adp_mse10": best_val["ddim"]["cross_no_adapter"]["action10_mse"] if best_val else None,
                "val_self_mse10": best_val["ddim"]["self"]["action10_mse"] if best_val else None,
                "val_wrong_ratio": best_val["wrong_demo_ratio"] if best_val else None,
                "val_nodemo_ratio": best_val["no_demo_ratio"] if best_val else None,
                "val_align_cos": best_val["losses"]["align_cos_sim"] if best_val else None,
                "val_max_w": best_val["losses"]["max_w"] if best_val else None,
                "val_norm_entropy": best_val["losses"]["norm_entropy"] if best_val else None,
                # Offline reference metrics from E16-E19
                "off_fid_mse10": spec.offline_fid_mse10,
                "off_tier2_arr": spec.offline_tier2_arr,
                "off_op_edit_arr": spec.offline_op_edit_arr,
                "off_r2_a7": spec.offline_r2_a7,
                "off_erank": spec.offline_erank,
                "off_relp_rbf4k": spec.offline_relp_rbf4k,
                "off_unseen_au100": spec.offline_unseen_au100,
                "off_unseen_zs_reuse": spec.offline_unseen_zs_reuse,
            }

            for proto in (
                "default",
                "shifted",
                "oracle_gt",
                "counterfactual",
                "no_demo",
                "oracle_align_oracle_gt",
                "oracle_time_oracle_gt",
            ):
                s = _load_json(edir / proto / "test_summary.json")
                if s is None:
                    row[f"{proto}_n"] = 0
                    row[f"{proto}_dfr"] = None
                    row[f"{proto}_orig_sr"] = None
                    row[f"{proto}_step1"] = None
                    row[f"{proto}_fails"] = {}
                else:
                    row[f"{proto}_n"] = int(s["trials"])
                    row[f"{proto}_dfr"] = float(s["demo_following_rate"])
                    row[f"{proto}_orig_sr"] = float(s["orig_task_rate"])
                    row[f"{proto}_step1"] = float(s["step1_ever_rate"])
                    row[f"{proto}_fails"] = s.get("failure_types", {})

            # Optional pure dec100 (no-adapter) stride-12 diagnostic
            noadp_s = _load_json(eval_root / mk / "frozen_dec100_noadapter_diag" / "oracle_time_oracle_gt" / "test_summary.json")
            row["dec100_noadapter_oracle_time_dfr"] = float(noadp_s["demo_following_rate"]) if noadp_s else None

            # Composite L3 Mean SR across Default, Shifted, Oracle-GT
            sr_vals = [row[f"{p}_dfr"] for p in ("default", "shifted", "oracle_gt") if row[f"{p}_dfr"] is not None]
            row["l3_mean_sr"] = float(np.mean(sr_vals)) if len(sr_vals) == 3 else None
            if row["default_dfr"] is not None and row["no_demo_dfr"] is not None:
                row["icl_margin_vs_nodemo"] = float(row["default_dfr"] - row["no_demo_dfr"])
            else:
                row["icl_margin_vs_nodemo"] = None
            if row["oracle_align_oracle_gt_dfr"] is not None and row["oracle_gt_dfr"] is not None:
                row["oracle_align_gain_pp"] = float((row["oracle_align_oracle_gt_dfr"] - row["oracle_gt_dfr"]) * 100.0)
            else:
                row["oracle_align_gain_pp"] = None
            if row["oracle_time_oracle_gt_dfr"] is not None and row["oracle_gt_dfr"] is not None:
                row["oracle_time_gain_pp"] = float((row["oracle_time_oracle_gt_dfr"] - row["oracle_gt_dfr"]) * 100.0)
            else:
                row["oracle_time_gain_pp"] = None

            rows.append(row)
    return rows


def compute_correlations(main_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compute Pearson r & Spearman rho between offline representation metrics and closed-loop SR."""
    x_specs = [
        ("off_fid_mse10", "Offline Fidelity MSE10 (↓)", False),
        ("neg_log_fid", "-log10(Offline Fidelity) (↑)", True),
        ("off_tier2_arr", "Offline Tier-2 Editability ARR (↑)", True),
        ("off_op_edit_arr", "Offline Op-Edit ARR (↑)", True),
        ("off_r2_a7", "Offline Linear Probe R²(z->a7) (↑)", True),
        ("off_erank", "Effective Rank (erank)", True),
        ("off_relp_rbf4k", "Offline Visual ICL RelP RBF (↓)", False),
        ("off_unseen_au100", "Unseen LIBERO AU-100 (↑)", True),
        ("off_unseen_zs_reuse", "Unseen LIBERO ZS-Reuse (↑)", True),
        ("val_cross_mse10", "Stage-2 Offline Val Cross MSE10 (↓)", False),
        ("val_align_cos", "Stage-2 Offline Latent Align Cosine (↑)", True),
        ("val_wrong_ratio", "Stage-2 Offline Wrong-Demo MSE Ratio (↑)", True),
    ]
    y_specs = [
        ("default_dfr", "Closed-Loop Default SR"),
        ("shifted_dfr", "Closed-Loop Shifted SR"),
        ("oracle_gt_dfr", "Closed-Loop Oracle-GT SR"),
        ("l3_mean_sr", "Closed-Loop 3-Protocol Mean SR"),
        ("counterfactual_dfr", "Same-Init Demo Following Rate (DFR)"),
    ]

    results: List[Dict[str, Any]] = []
    for subset_name, sub_rows in [
        ("all_models", main_rows),
        ("pure_video_only", [r for r in main_rows if not r["is_action_supervised"]]),
        ("continuous_pure_video", [r for r in main_rows if (not r["is_action_supervised"]) and (not r["is_postvq_lapa"])]),
    ]:
        for xk, xlabel, _ in x_specs:
            for yk, ylabel in y_specs:
                xs, ys = [], []
                for r in sub_rows:
                    if xk == "neg_log_fid":
                        xv = -math.log10(r["off_fid_mse10"]) if r.get("off_fid_mse10") else None
                    else:
                        xv = r.get(xk)
                    yv = r.get(yk)
                    if xv is not None and yv is not None and np.isfinite(xv) and np.isfinite(yv):
                        xs.append(float(xv))
                        ys.append(float(yv))
                if len(xs) < 4:
                    continue
                pr, pp = stats.pearsonr(xs, ys)
                sr, sp = stats.spearmanr(xs, ys)
                results.append(
                    {
                        "subset": subset_name,
                        "n": len(xs),
                        "x_metric": xk,
                        "x_label": xlabel,
                        "y_metric": yk,
                        "y_label": ylabel,
                        "pearson_r": float(pr),
                        "pearson_p": float(pp),
                        "spearman_rho": float(sr),
                        "spearman_p": float(sp),
                    }
                )
    return results


def _fmt_pct(v: Optional[float]) -> str:
    return f"{100.0 * v:.2f}%" if v is not None else "—"


def _fmt_num(v: Optional[float], dec: int = 4) -> str:
    return f"{v:.{dec}f}" if v is not None else "—"


def generate_figures(
    main_rows: List[Dict[str, Any]],
    ablation_rows: List[Dict[str, Any]],
    corr_rows: List[Dict[str, Any]],
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 1: Main Closed-Loop Comparison across all 11 models
    valid_main = [r for r in main_rows if r["default_dfr"] is not None]
    if valid_main:
        labels = [r["display_name"] for r in valid_main]
        x = np.arange(len(labels))
        w = 0.18
        fig, ax = plt.subplots(figsize=(15, 6))
        def _vals(k):
            return [100.0 * (r[k] if r[k] is not None else 0.0) for r in valid_main]

        ax.bar(x - 1.5 * w, _vals("default_dfr"), w, label="Default (500)", color="#2563eb")
        ax.bar(x - 0.5 * w, _vals("shifted_dfr"), w, label="Shifted (500)", color="#0891b2")
        ax.bar(x + 0.5 * w, _vals("oracle_gt_dfr"), w, label="Oracle-GT (331)", color="#7c3aed")
        ax.bar(x + 1.5 * w, _vals("counterfactual_dfr"), w, label="Same-Init Demo-Follow (500)", color="#16a34a")
        ax.plot(x, _vals("no_demo_dfr"), "o--", color="#dc2626", lw=1.8, markersize=5, label="No-Demo Control (500)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right")
        ax.set_ylabel("Closed-Loop Success / Demo-Following Rate (%)")
        ax.set_title("E20 Main Closed-Loop 1-Shot ICL Results (LIBERO-Gen Goal Chain, Strictly Unseen Tasks)")
        ax.set_ylim(0, 105)
        ax.legend(ncol=3, loc="upper left")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig1_main_closed_loop_comparison.png", dpi=180)
        plt.close(fig)

    # Fig 2: Supervision & Freezing Ablation
    g2_abl = [r for r in ablation_rows if r["model_key"] == "e19_g2" and r["default_dfr"] is not None]
    if g2_abl:
        mode_names = {
            "joint_action_align": "Joint Dec\nAction+Align (Main)",
            "joint_action_only": "Joint Dec\nAction Only",
            "frozen_action_align": "Frozen dec100\nAction+Align",
            "frozen_align_only": "Frozen dec100\nAlign Only",
        }
        labels = [mode_names.get(r["train_mode"], r["train_mode"]) for r in g2_abl]
        x = np.arange(len(labels))
        w = 0.2
        fig, ax = plt.subplots(figsize=(10, 5.2))
        for offset, key, lbl, col in [
            (-1.5 * w, "default_dfr", "Default (500)", "#2563eb"),
            (-0.5 * w, "shifted_dfr", "Shifted (500)", "#0891b2"),
            (0.5 * w, "oracle_gt_dfr", "Oracle-GT (331)", "#7c3aed"),
            (1.5 * w, "counterfactual_dfr", "Counterfactual DFR (500)", "#16a34a"),
        ]:
            vals = [100.0 * (r[key] or 0.0) for r in g2_abl]
            bars = ax.bar(x + offset, vals, w, label=lbl, color=col)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Closed-Loop Rate (%)")
        ax.set_title("E20 Supervision & Decoder-Freezing Ablation (E19 G2 Encoder)")
        ax.set_ylim(0, 105)
        ax.legend(ncol=2)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig2_supervision_and_freezing_ablation.png", dpi=180)
        plt.close(fig)

    # Fig 3: Strict ICL Controls & Failure-Type Breakdown (Default 500)
    if valid_main:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.8))
        labels = [r["display_name"] for r in valid_main]
        x = np.arange(len(labels))
        w = 0.25
        ax1.bar(x - w, [100 * (r["default_dfr"] or 0) for r in valid_main], w, label="Correct Demo (Goal A)", color="#2563eb")
        ax1.bar(x, [100 * (r["counterfactual_dfr"] or 0) for r in valid_main], w, label="Same-Init Swap (Goal B DFR)", color="#16a34a")
        ax1.bar(x + w, [100 * (r["counterfactual_orig_sr"] or 0) for r in valid_main], w, label="Wrong Demo (Goal A)", color="#f97316")
        ax1.plot(x, [100 * (r["no_demo_dfr"] or 0) for r in valid_main], "o-", color="#dc2626", lw=1.8, label="No Demo (Goal A)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=32, ha="right")
        ax1.set_ylabel("Rate (%)")
        ax1.set_title("Strict ICL Controls (Identical Initial Scenes)")
        ax1.set_ylim(0, 105)
        ax1.legend(fontsize=8)

        ftypes = [
            ("success", "Success", "#16a34a"),
            ("step1_only_timeout", "Step-1 Only Timeout", "#facc15"),
            ("step1_regressed", "Step-1 Regressed", "#fb923c"),
            ("wrong_task_executed", "Wrong Task Executed", "#a855f7"),
            ("grasped_no_subgoal", "Moved Obj / No Subgoal", "#ef4444"),
            ("never_grasped_or_approach_fail", "Never Grasped / Approach Fail", "#64748b"),
        ]
        bottom = np.zeros(len(valid_main))
        for fk, flbl, col in ftypes:
            vals = []
            for r in valid_main:
                n = max(r["default_n"], 1)
                vals.append(100.0 * r["default_fails"].get(fk, 0) / n)
            ax2.bar(x, vals, bottom=bottom, label=flbl, color=col, width=0.65)
            bottom += np.array(vals)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, rotation=32, ha="right")
        ax2.set_ylabel("Percentage of 500 Trials (%)")
        ax2.set_title("Physical Failure-Type Breakdown (Default 500)")
        ax2.set_ylim(0, 105)
        ax2.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig3_strict_icl_controls_and_failure_types.png", dpi=180)
        plt.close(fig)

    # Fig 4: Offline Representation Metrics vs Closed-Loop 3-Protocol Mean SR (Two-Regime Law)
    valid_l3 = [r for r in valid_main if r["l3_mean_sr"] is not None]
    if len(valid_l3) >= 4:
        panels = [
            ("off_r2_a7", "l3_mean_sr", "Offline Linear Probe R²(z→a7) ↑", "all"),
            ("neg_log_fid", "l3_mean_sr", "-log10(Offline Fidelity MSE10) ↑", "all"),
            ("val_wrong_ratio", "l3_mean_sr", "Stage-2 Wrong-Demo MSE Ratio ↑", "all"),
            ("off_erank", "l3_mean_sr", "Effective Rank (erank) — Continuous Pure-Video", "cont_pv"),
            ("val_align_cos", "l3_mean_sr", "Stage-2 Align Cosine — Continuous Pure-Video", "cont_pv"),
            ("off_tier2_arr", "counterfactual_dfr", "Offline Tier-2 Editability ARR vs Same-Init DFR", "cont_pv"),
        ]
        fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.8))
        group_colors = {"baseline": "#64748b", "e16": "#0891b2", "e19": "#2563eb", "oracle": "#dc2626"}
        for ax, (xk, yk, xlabel, mode_sub) in zip(axes.flat, panels):
            xs_all, ys_all, cs_all, ns_all = [], [], [], []
            xs_sub, ys_sub = [], []
            for r in valid_l3:
                xv = -math.log10(r["off_fid_mse10"]) if (xk == "neg_log_fid" and r["off_fid_mse10"]) else r.get(xk)
                yv_raw = r.get(yk)
                if xv is None or yv_raw is None:
                    continue
                yv = 100.0 * yv_raw
                xs_all.append(float(xv))
                ys_all.append(float(yv))
                cs_all.append(group_colors.get(r["group"], "#333333"))
                ns_all.append(r["display_name"].split("(")[0].strip())
                is_cont_pv = (not r["is_action_supervised"]) and (not r["is_postvq_lapa"])
                if mode_sub == "all" or is_cont_pv:
                    xs_sub.append(float(xv))
                    ys_sub.append(float(yv))

            if len(xs_all) >= 3:
                if mode_sub == "cont_pv":
                    # Plot non-subset models faint for context, subset models bold
                    for xi, yi, ci, ni, r in zip(xs_all, ys_all, cs_all, ns_all, valid_l3):
                        is_cpv = (not r["is_action_supervised"]) and (not r["is_postvq_lapa"])
                        ax.scatter(
                            [xi], [yi], c=[ci], s=85 if is_cpv else 45,
                            alpha=0.95 if is_cpv else 0.30,
                            edgecolors="k" if is_cpv else "none", linewidths=0.8, zorder=3 if is_cpv else 2,
                        )
                        if is_cpv:
                            ax.annotate(ni, (xi, yi), xytext=(4, 3), textcoords="offset points", fontsize=7.5)
                else:
                    ax.scatter(xs_all, ys_all, c=cs_all, s=80, edgecolors="k", linewidths=0.7, zorder=3)
                    for xi, yi, ni in zip(xs_all, ys_all, ns_all):
                        ax.annotate(ni, (xi, yi), xytext=(4, 3), textcoords="offset points", fontsize=7.5)
                if len(xs_sub) >= 3:
                    pr, pp = stats.pearsonr(xs_sub, ys_sub)
                    sr, _ = stats.spearmanr(xs_sub, ys_sub)
                    m_slope, b_int = np.polyfit(xs_sub, ys_sub, 1)
                    xline = np.linspace(min(xs_sub), max(xs_sub), 50)
                    ax.plot(xline, m_slope * xline + b_int, "--", color="#2563eb" if mode_sub == "cont_pv" else "#64748b", lw=1.4, zorder=2)
                    tag = f"cont-PV n={len(xs_sub)}" if mode_sub == "cont_pv" else f"all n={len(xs_sub)}"
                    ax.set_title(f"{xlabel}\n[{tag}] r={pr:+.3f} (p={pp:.3g}), ρ={sr:+.3f}", fontsize=9.2)
            ax.set_xlabel(xlabel, fontsize=8.5)
            ax.set_ylabel("Same-Init DFR (%)" if yk == "counterfactual_dfr" else "Closed-Loop 3-Protocol Mean SR (%)", fontsize=8.5)
        fig.suptitle("Two-Regime Law: Offline Representation Properties vs Closed-Loop 1-Shot ICL", fontsize=13)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig4_offline_vs_closed_loop_correlations.png", dpi=180)
        plt.close(fig)

    # Fig 5: Oracle Temporal Alignment Diagnostic
    valid_ora = [
        r for r in valid_main
        if (r.get("oracle_time_oracle_gt_dfr") is not None) or (r.get("oracle_align_oracle_gt_dfr") is not None)
    ]
    if valid_ora:
        labels = [r["display_name"] for r in valid_ora]
        x = np.arange(len(labels))
        has_time = any(r.get("oracle_time_oracle_gt_dfr") is not None for r in valid_ora)
        has_nn = any(r.get("oracle_align_oracle_gt_dfr") is not None for r in valid_ora)
        w = 0.26 if (has_time and has_nn) else 0.34
        fig, ax = plt.subplots(figsize=(12, 5.4))
        v_learned = [100.0 * (r["oracle_gt_dfr"] or 0.0) for r in valid_ora]
        if has_time and has_nn:
            v_time = [100.0 * (r["oracle_time_oracle_gt_dfr"] or 0.0) for r in valid_ora]
            v_nn = [100.0 * (r["oracle_align_oracle_gt_dfr"] or 0.0) for r in valid_ora]
            b1 = ax.bar(x - w, v_learned, w, label="Learned Reader (Official ICL)", color="#7c3aed")
            b2 = ax.bar(x, v_time, w, label="Oracle Stride-12 Time Align (Diagnostic Only)", color="#16a34a")
            b3 = ax.bar(x + w, v_nn, w, label="Naive Nearest-State Hard Slot (Deadlock Diag)", color="#f59e0b")
            for bars in (b1, b2, b3):
                for b in bars:
                    h = b.get_height()
                    if h > 0:
                        ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8)
        elif has_time:
            v_time = [100.0 * (r["oracle_time_oracle_gt_dfr"] or 0.0) for r in valid_ora]
            ax.bar(x - w / 2, v_learned, w, label="Learned Reader (Official ICL)", color="#7c3aed")
            ax.bar(x + w / 2, v_time, w, label="Oracle Stride-12 Time Align (Diagnostic Only)", color="#16a34a")
        else:
            v_nn = [100.0 * (r["oracle_align_oracle_gt_dfr"] or 0.0) for r in valid_ora]
            ax.bar(x - w / 2, v_learned, w, label="Learned Reader (Official ICL)", color="#7c3aed")
            ax.bar(x + w / 2, v_nn, w, label="Oracle Nearest-State Align (Diagnostic Only)", color="#f59e0b")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=22, ha="right")
        ax.set_ylabel("Oracle-GT Closed-Loop SR (%)")
        ax.set_title("Bottleneck Diagnosis: Learned Temporal Alignment vs Oracle Temporal Alignment (Diagnostic Only)")
        ax.set_ylim(0, 105)
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "fig5_oracle_alignment_diagnostic.png", dpi=180)
        plt.close(fig)


def main() -> None:
    out_root = E20_OUTPUT_DIR
    all_rows = collect_all_runs(out_root)
    main_rows = [r for r in all_rows if r["train_mode"] == "joint_action_align"]
    ablation_rows = [r for r in all_rows if r["model_key"] in ("e19_g2", "e9_oracle")]

    # Save master JSON & CSV
    (out_root / "e20_master_closed_loop.json").write_text(json.dumps(all_rows, indent=2))
    csv_cols = [
        "model_key", "display_name", "group", "train_mode", "best_epoch",
        "val_cross_mse10", "val_no_adp_mse10", "val_wrong_ratio", "val_nodemo_ratio", "val_align_cos", "val_max_w",
        "default_dfr", "shifted_dfr", "oracle_gt_dfr", "l3_mean_sr",
        "counterfactual_dfr", "counterfactual_orig_sr", "no_demo_dfr", "icl_margin_vs_nodemo",
        "oracle_time_oracle_gt_dfr", "oracle_time_gain_pp",
        "oracle_align_oracle_gt_dfr", "oracle_align_gain_pp",
        "dec100_noadapter_oracle_time_dfr",
        "off_fid_mse10", "off_tier2_arr", "off_op_edit_arr", "off_r2_a7", "off_erank", "off_relp_rbf4k",
    ]
    with open(out_root / "e20_master_closed_loop.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)

    # Paired statistical tests
    eval_root = out_root / "eval"
    pairs_to_test: List[Tuple[str, Tuple[str, str], Tuple[str, str]]] = [
        # Main models vs CompactLAM (A0) & Pure LAM (E16-D1) & E9
        ("G2_vs_A0_CompactLAM", ("e19_g2", "joint_action_align"), ("a0_compact_lam", "joint_action_align")),
        ("G2_vs_PureLAM_D1", ("e19_g2", "joint_action_align"), ("e16_d1_pure_lam", "joint_action_align")),
        ("G2_vs_LAPA_NSVQ16_PostVQ", ("e19_g2", "joint_action_align"), ("lapa_nsvq16_postvq", "joint_action_align")),
        ("G2_vs_LAPA_VQ256_PostVQ", ("e19_g2", "joint_action_align"), ("lapa_vq256_postvq", "joint_action_align")),
        ("G2_vs_CycleMimic_NCE", ("e19_g2", "joint_action_align"), ("cyclemimic_nce", "joint_action_align")),
        ("G2_vs_E16_D3", ("e19_g2", "joint_action_align"), ("e16_d3_vidrel_op", "joint_action_align")),
        ("G2_vs_E16_D4", ("e19_g2", "joint_action_align"), ("e16_d4_learnreuse_op", "joint_action_align")),
        ("G2_vs_A1_v0Drop", ("e19_g2", "joint_action_align"), ("e19_a1_v0drop", "joint_action_align")),
        ("G2_PreserveRes_vs_G2", ("e19_g2_preserve_res", "joint_action_align"), ("e19_g2", "joint_action_align")),
        ("G2_PreserveRes_vs_A0", ("e19_g2_preserve_res", "joint_action_align"), ("a0_compact_lam", "joint_action_align")),
        ("G2_PreserveRes_vs_PureLAM", ("e19_g2_preserve_res", "joint_action_align"), ("e16_d1_pure_lam", "joint_action_align")),
        ("G2_vs_E9_Oracle", ("e19_g2", "joint_action_align"), ("e9_oracle", "joint_action_align")),
        ("G2_PreserveRes_vs_E9_Oracle", ("e19_g2_preserve_res", "joint_action_align"), ("e9_oracle", "joint_action_align")),
        ("E16_D4_vs_A0", ("e16_d4_learnreuse_op", "joint_action_align"), ("a0_compact_lam", "joint_action_align")),
        ("A1_v0Drop_vs_A0", ("e19_a1_v0drop", "joint_action_align"), ("a0_compact_lam", "joint_action_align")),
        ("E9_Oracle_vs_A0", ("e9_oracle", "joint_action_align"), ("a0_compact_lam", "joint_action_align")),
        # Supervision & Freezing Ablations
        ("G2_JointActAln_vs_JointActOnly", ("e19_g2", "joint_action_align"), ("e19_g2", "joint_action_only")),
        ("G2_JointActAln_vs_FrozenActAln", ("e19_g2", "joint_action_align"), ("e19_g2", "frozen_action_align")),
        ("G2_FrozenActAln_vs_FrozenAlnOnly", ("e19_g2", "frozen_action_align"), ("e19_g2", "frozen_align_only")),
        ("E9_JointActAln_vs_JointActOnly", ("e9_oracle", "joint_action_align"), ("e9_oracle", "joint_action_only")),
        ("E9_JointActAln_vs_FrozenActAln", ("e9_oracle", "joint_action_align"), ("e9_oracle", "frozen_action_align")),
    ]

    paired_records: List[Dict[str, Any]] = []
    for label, (mb, tb), (ma, ta) in pairs_to_test:
        pooled_l3_b: Dict[Tuple[str, int], Tuple[int, str]] = {}
        pooled_l3_a: Dict[Tuple[str, int], Tuple[int, str]] = {}
        pooled_all_b: Dict[Tuple[str, int], Tuple[int, str]] = {}
        pooled_all_a: Dict[Tuple[str, int], Tuple[int, str]] = {}
        have_l3 = True
        have_all = True
        for proto in ("default", "shifted", "oracle_gt", "counterfactual"):
            pb = eval_root / mb / tb / proto / "rollout_results.csv"
            pa = eval_root / ma / ta / proto / "rollout_results.csv"
            if not (pb.is_file() and pa.is_file()):
                if proto in ("default", "shifted", "oracle_gt"):
                    have_l3 = False
                have_all = False
                continue
            mb_map = _load_rollout_map(pb, key_prefix=f"{proto}::")
            ma_map = _load_rollout_map(pa, key_prefix=f"{proto}::")
            st = paired_binary_stats(mb_map, ma_map)
            if st["n"] == 0:
                continue
            paired_records.append({"comparison": label, "protocol": proto, **st})
            pooled_all_b.update(mb_map)
            pooled_all_a.update(ma_map)
            if proto in ("default", "shifted", "oracle_gt"):
                pooled_l3_b.update(mb_map)
                pooled_l3_a.update(ma_map)
        if have_l3 and pooled_l3_b:
            st_l3 = paired_binary_stats(pooled_l3_b, pooled_l3_a)
            paired_records.append({"comparison": label, "protocol": "pooled_l3_1331", **st_l3})
        if have_all and pooled_all_b:
            st_all = paired_binary_stats(pooled_all_b, pooled_all_a)
            paired_records.append({"comparison": label, "protocol": "pooled_all_1831", **st_all})

    if paired_records:
        with open(out_root / "e20_paired_stats.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(paired_records[0].keys()))
            w.writeheader()
            w.writerows(paired_records)

    # Correlations
    corr_rows = compute_correlations(main_rows)
    if corr_rows:
        with open(out_root / "e20_offline_vs_closed_loop_corr.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(corr_rows[0].keys()))
            w.writeheader()
            w.writerows(corr_rows)

    # Figures
    generate_figures(main_rows, ablation_rows, corr_rows, out_root / "figures")

    # Generate REPORT.md
    lines: List[str] = []
    lines.append("# E20 — Closed-Loop In-Context Imitation Validation 实验报告\n")
    lines.append(
        "> **核心目标**：在 strictly Encoder-Unseen & Policy-Unseen 的 LIBERO-Gen Goal Chain（10 个未见 2-step 技能组合任务）上，"
        "使用完全统一的冻结编码器 + 联合训练下游闭环 ICL 策略框架，严格检验 E16–E19 纯视频行为表征能否真正提升闭环 1-shot ICL 成功率，并定量解析离线表征指标与闭环性能的真实相关性。\n"
    )
    lines.append(
        "> **说明**：本机未安装 RLBench / CoppeliaSim / PyRep 仿真器，按指示本轮聚焦 LIBERO-Gen Goal Chain 闭环基准（每模型 `500 Default + 500 Shifted + 331 Oracle-GT + 500 Same-Init Counterfactual + 500 No-Demo = 2,331` 次独立闭环仿真 rollout）。\n"
    )

    lines.append("## 1. 统一闭环框架与公平性核查\n")
    lines.append(
        "- **严格冻结预训练 Encoder（零权重更新）**：全部 11 个模型直接复用 E9/E16/E18/E19 已有 `last_ema.pt`（E9 为 `best.pt`），统一 `num_heads=8`；LAPA 严格经过真实离散 Post-VQ 瓶颈 `PostVQEncoderWrapper`（`LAPA-NSVQ K=16` 与 `LAPA-VQ K=256`）。\n"
        "- **统一下游策略架构（`E20ICLPolicy`）**：`ContextualTemporalReader`（2 层 Demo-side 时序上下文编码 + 严格凸组合读取 $z_c = \\sum_i w_i b_i$，无 `h_ref` 捷径）+ 3 层归一化残差 `SpatialAdapter`（$\\hat{z}_q = z_c + s_c G_\\theta(\\tilde{z}_c, h_q)$）+ `ConditionalUnet1D` 动作扩散解码器（16 步 DDIM，执行前 12 步）。\n"
        "- **公平对齐监督损失**：$L_{\\text{total}} = L_{\\text{action}} + 0.1\\,L_{\\text{align}}$，其中 $L_{\\text{align}} = 0.5\\,\\text{MSE}(\\tilde{\\hat{z}}_q, \\tilde{z}_{\\text{self}}) + 0.5\\,(1 - \\cos(\\tilde{\\hat{z}}_q, \\tilde{z}_{\\text{self}}))$ 在每个编码器各自训练集中心化标准差 $s_c$ 下归一化，消除尺度、均值偏置、有效秩与离散/连续差异。\n"
        "- **零测试泄漏**：测试期仅使用 Demo RGB 视频预编码的 stride-16 潜变量序列与 Query 当前两帧 `[t-1, t]` RGB；严禁 Query 未来帧、GT 动作、GT 进度、任务 ID。\n"
    )

    lines.append("## 2. 核心模型闭环主表（Main Method: `joint_action_align`, 11 模型）\n")
    lines.append("![Main Closed-Loop Comparison](figures/fig1_main_closed_loop_comparison.png)\n")
    lines.append(
        "| 模型 | Val Cross MSE10 ↓ | Default (500) ↑ | Shifted (500) ↑ | Oracle-GT (331) ↑ | **3-Proto Mean ↑** | Same-Init DFR (500) ↑ | Wrong-Demo Orig ↓ | No-Demo Ctrl ↓ | ICL Margin ↑ |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in main_rows:
        lines.append(
            f"| **{r['display_name']}** | {_fmt_num(r['val_cross_mse10'], 5)} | "
            f"{_fmt_pct(r['default_dfr'])} | {_fmt_pct(r['shifted_dfr'])} | {_fmt_pct(r['oracle_gt_dfr'])} | "
            f"**{_fmt_pct(r['l3_mean_sr'])}** | {_fmt_pct(r['counterfactual_dfr'])} | "
            f"{_fmt_pct(r['counterfactual_orig_sr'])} | {_fmt_pct(r['no_demo_dfr'])} | {_fmt_pct(r['icl_margin_vs_nodemo'])} |"
        )
    lines.append("")

    lines.append("## 3. 监督方式与 Decoder 冻结消融\n")
    lines.append("![Supervision & Freezing Ablation](figures/fig2_supervision_and_freezing_ablation.png)\n")
    lines.append(
        "| 模型 | 训练方式 | Decoder 状态 | Val Cross MSE10 ↓ | Default (500) ↑ | Shifted (500) ↑ | Oracle-GT (331) ↑ | **3-Proto Mean ↑** | Same-Init DFR ↑ | No-Demo ↓ |"
    )
    lines.append("| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in ablation_rows:
        dec_st = "Frozen `dec100`" if r["train_mode"].startswith("frozen") else "Joint Train"
        lines.append(
            f"| {r['display_name']} | `{r['train_mode']}` | {dec_st} | {_fmt_num(r['val_cross_mse10'], 5)} | "
            f"{_fmt_pct(r['default_dfr'])} | {_fmt_pct(r['shifted_dfr'])} | {_fmt_pct(r['oracle_gt_dfr'])} | "
            f"**{_fmt_pct(r['l3_mean_sr'])}** | {_fmt_pct(r['counterfactual_dfr'])} | {_fmt_pct(r['no_demo_dfr'])} |"
        )
    lines.append("")

    lines.append("## 4. 严格 ICL 对照与物理失败类型分解\n")
    lines.append("![Strict ICL Controls & Failure Types](figures/fig3_strict_icl_controls_and_failure_types.png)\n")
    lines.append(
        "| 模型 (Default 500) | Success | Step-1 Only Timeout | Step-1 Regressed | Wrong Task | Moved Obj / No Subgoal | Never Grasped / Approach |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in main_rows:
        n = max(r["default_n"], 1)
        fmap = r["default_fails"]
        if not fmap:
            continue
        lines.append(
            f"| {r['display_name']} | "
            f"{100*fmap.get('success',0)/n:.1f}% | "
            f"{100*fmap.get('step1_only_timeout',0)/n:.1f}% | "
            f"{100*fmap.get('step1_regressed',0)/n:.1f}% | "
            f"{100*fmap.get('wrong_task_executed',0)/n:.1f}% | "
            f"{100*fmap.get('grasped_no_subgoal',0)/n:.1f}% | "
            f"{100*fmap.get('never_grasped_or_approach_fail',0)/n:.1f}% |"
        )
    lines.append("")

    lines.append("## 5. 瓶颈诊断：Oracle Temporal Alignment（仅诊断，不计入正式 ICL 成绩）\n")
    lines.append("![Oracle Alignment Diagnostic](figures/fig5_oracle_alignment_diagnostic.png)\n")
    lines.append(
        "| 模型 | Learned Reader Oracle-GT (331) | Oracle Stride-12 Time Align (331) | Time-Align Gap (pp) | Pure `dec100` Replay (`--no-adapter`) | Naive Nearest-State Hard Slot |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for r in main_rows:
        if (
            r.get("oracle_time_oracle_gt_dfr") is None
            and r.get("oracle_align_oracle_gt_dfr") is None
            and r.get("dec100_noadapter_oracle_time_dfr") is None
        ):
            continue
        tgap = f"{r['oracle_time_gain_pp']:+.2f} pp" if r.get("oracle_time_gain_pp") is not None else "—"
        lines.append(
            f"| {r['display_name']} | {_fmt_pct(r['oracle_gt_dfr'])} | "
            f"{_fmt_pct(r.get('oracle_time_oracle_gt_dfr'))} | {tgap} | "
            f"{_fmt_pct(r.get('dec100_noadapter_oracle_time_dfr'))} | "
            f"{_fmt_pct(r.get('oracle_align_oracle_gt_dfr'))} |"
        )
    lines.append("")

    lines.append("## 6. 离线表征性质与闭环成功率的相关性分析\n")
    lines.append("![Offline vs Closed-Loop Correlations](figures/fig4_offline_vs_closed_loop_correlations.png)\n")
    lines.append(
        "| 离线表征指标 | 子集 (n) | vs Default SR (`r` / `ρ`) | vs Shifted SR (`r` / `ρ`) | vs Oracle-GT SR (`r` / `ρ`) | **vs 3-Proto Mean (`r` / `ρ`, p)** | vs Same-Init DFR (`r` / `ρ`) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    # Group corr_rows by (subset, x_metric)
    corr_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {
        (c["subset"], c["x_metric"], c["y_metric"]): c for c in corr_rows
    }
    seen_sx = []
    for c in corr_rows:
        key = (c["subset"], c["x_metric"], c["x_label"], c["n"])
        if key not in seen_sx:
            seen_sx.append(key)
    for sub, xk, xlbl, n in seen_sx:
        def _cell(yk: str, show_p: bool = False) -> str:
            c = corr_map.get((sub, xk, yk))
            if not c:
                return "—"
            if show_p:
                return f"`{c['pearson_r']:+.3f}` / `{c['spearman_rho']:+.3f}` (p={c['pearson_p']:.3g})"
            return f"`{c['pearson_r']:+.3f}` / `{c['spearman_rho']:+.3f}`"
        lines.append(
            f"| {xlbl} | `{sub}` ({n}) | {_cell('default_dfr')} | {_cell('shifted_dfr')} | "
            f"{_cell('oracle_gt_dfr')} | **{_cell('l3_mean_sr', True)}** | {_cell('counterfactual_dfr')} |"
        )
    lines.append("")

    # Per-task breakdown table for key models on Default (500) & Oracle-GT (331)
    key_task_models = [
        ("e19_g2", "E19 G2"),
        ("e16_d3_vidrel_op", "E16-D3"),
        ("e16_d4_learnreuse_op", "E16-D4"),
        ("a0_compact_lam", "CompactLAM"),
        ("e19_a1_v0drop", "A1+v0Drop"),
        ("e16_d1_pure_lam", "Pure LAM"),
        ("e19_g2_preserve_res", "G2-PresRes"),
        ("lapa_vq256_postvq", "LAPA-VQ256"),
        ("e9_oracle", "E9-Oracle"),
    ]
    lines.append("## 6b. 分任务闭环成功率明细（10 个未见 2-step Chain 任务）\n")
    for proto_key, proto_title in [("default", "Default (每任务 50 局)"), ("oracle_gt", "Oracle-GT OOD 运动学 (共 331 局)")]:
        task_summaries: Dict[str, Dict[str, Any]] = {}
        all_tasks: List[str] = []
        for mk, _ in key_task_models:
            s = _load_json(eval_root / mk / "joint_action_align" / proto_key / "test_summary.json")
            if s and "per_task" in s:
                task_summaries[mk] = s["per_task"]
                if not all_tasks:
                    all_tasks = sorted(s["per_task"].keys())
        if all_tasks:
            lines.append(f"### {proto_title}\n")
            hdr = "| 未见任务 | " + " | ".join(lbl for _, lbl in key_task_models) + " |"
            sep = "| :--- | " + " | ".join("---:" for _ in key_task_models) + " |"
            lines.append(hdr)
            lines.append(sep)
            for t in all_tasks:
                short_t = t.replace("_and_then_", " → ").replace("_", " ")
                vals = []
                for mk, _ in key_task_models:
                    pt = task_summaries.get(mk, {}).get(t)
                    vals.append(f"{100.0 * pt['demo_following_rate']:.1f}%" if pt else "—")
                lines.append(f"| {short_t} | " + " | ".join(vals) + " |")
            lines.append("")

    lines.append("## 7. 逐局配对统计显著性检验（10,000 Bootstrap 95% CI & Exact McNemar）\n")
    lines.append(
        "| 配对比较 (B vs A) | 协议 | n (SHA一致) | B vs A | ΔSR [95% CI] (pp) | W / L / T | McNemar p | 显著 |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | ---: | :---: |")
    for p in paired_records:
        star = "★" if p["significant"] else ""
        lines.append(
            f"| `{p['comparison']}` | `{p['protocol']}` | {p['n']} ({p['sha_match']}) | "
            f"{p['sr_b_pct']:.1f}% vs {p['sr_a_pct']:.1f}% | "
            f"`{p['delta_pp']:+.2f}` `[{p['ci_lo_pp']:+.2f}, {p['ci_hi_pp']:+.2f}]` | "
            f"{p['wins']}/{p['losses']}/{p['ties']} | {p['mcnemar_p']:.4g} | {star} |"
        )
    lines.append("")

    (out_root / "REPORT.md").write_text("\n".join(lines))
    print(f"[E20 Report] Wrote {out_root / 'REPORT.md'} ({len(all_rows)} runs, {len(paired_records)} paired tests, {len(corr_rows)} correlations)", flush=True)


if __name__ == "__main__":
    main()
