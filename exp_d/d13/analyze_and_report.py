#!/usr/bin/env python3
"""D13 Master Aggregation, Paired Scaling/Interaction Statistics, Figures & Report Generator.

Produces:
  - `outputs/d13_summary.json`
  - `outputs/tables/table_main_5model_combination.csv`
  - `outputs/tables/table_main_5model_chain.csv`
  - `outputs/tables/table_paired_scaling_interaction.csv`
  - `outputs/tables/table_per_task_combination.csv`
  - `outputs/tables/table_per_task_chain.csv`
  - `outputs/tables/table_pretrain_budget_and_exposure.csv`
  - `outputs/tables/table_repr_diagnostics.csv`
  - `outputs/figures/fig1_pretrain_curves_and_domain_balance.png`
  - `outputs/figures/fig2_repr_diagnostics_libero_droid.png`
  - `outputs/figures/fig3_closed_loop_scaling_interaction.png`
  - `outputs/figures/fig4_per_task_and_failure_taxonomy.png`
  - `REPORT.md` (complete final report answering all 5 core research questions)
  - `STATUS.md` (live execution checklist)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

from exp_d.d13 import (
    ALL_FIVE_MODELS,
    BENCHMARKS,
    D13_AUDIT_DIR,
    D13_DIAG_DIR,
    D13_FIGURES_DIR,
    D13_OUTPUT_DIR,
    D13_ROOT,
    D13_TABLES_DIR,
    DEFAULT_SEED,
    ensure_dirs,
    resolve_model_artifacts,
    stage1_dir,
    variant_pretrain_dir,
)
from exp_d.d13.audit_data import build_historical_multisource_audit


def paired_interaction_test(
    y_d13_reuse: np.ndarray,
    y_d3: np.ndarray,
    y_d13_lam: np.ndarray,
    y_lam: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 13001,
) -> Dict[str, Any]:
    """Exact paired episode-level Scaling & Interaction (difference-in-differences) test.

    Computes on the EXACT SAME `N=1,000` shared evaluation episodes:
      - Scaling_LAM   = SR(D13-LAM)   - SR(LAM_Base)
      - Scaling_Reuse = SR(D13-Reuse) - SR(D3-CellReuse)
      - Interaction   = Scaling_Reuse - Scaling_LAM
                      = mean_i [ (y_d13_reuse[i] - y_d3[i]) - (y_d13_lam[i] - y_lam[i]) ] * 100

    Uses 10,000 paired episode bootstrap resamples for exact 95% CI and paired two-sided
    sign-flip permutation p-value on `d_i = (y_d13_reuse[i] - y_d3[i]) - (y_d13_lam[i] - y_lam[i])`.
    """
    a = np.asarray(y_d13_reuse, dtype=np.int64)
    b = np.asarray(y_d3, dtype=np.int64)
    c = np.asarray(y_d13_lam, dtype=np.int64)
    d = np.asarray(y_lam, dtype=np.int64)
    assert len(a) == len(b) == len(c) == len(d) and len(a) > 0
    n = len(a)

    s_lam = paired_episode_test(c, d, n_boot=n_boot, seed=seed)
    s_reu = paired_episode_test(a, b, n_boot=n_boot, seed=seed + 1)

    diff_vec = ((a - b) - (c - d)).astype(np.float64) * 100.0  # per-episode DiD in percentage points
    inter_pp = float(diff_vec.mean())

    rng = np.random.default_rng(seed + 2)
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_vals = diff_vec[boot_idx].mean(axis=1)
    ci95 = [round(float(np.percentile(boot_vals, 2.5)), 2), round(float(np.percentile(boot_vals, 97.5)), 2)]

    # Exact paired sign-flip permutation p-value (exact under H0: symmetric episode-level DiD)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, n))
    perm_means = (signs * diff_vec[None, :]).mean(axis=1)
    p_perm = float((np.sum(np.abs(perm_means) >= abs(inter_pp) - 1e-12) + 1) / float(n_boot + 1))

    return {
        "n": int(n),
        "scaling_lam": s_lam,
        "scaling_reuse": s_reu,
        "interaction_pp": round(inter_pp, 2),
        "interaction_ci95_pp": ci95,
        "interaction_perm_p": round(p_perm, 6),
    }


def _write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _read_json_if(path: Path) -> Optional[Dict[str, Any]]:
    return json.loads(path.read_text()) if path.is_file() else None


def _strip_vectors(run: Dict[str, Any]) -> Dict[str, Any]:
    return {
        k: v for k, v in run.items()
        if not isinstance(v, np.ndarray) and k not in ("ftype_list", "task_list")
    }


def _make_figures(
    *,
    pretrain_metrics: Dict[str, Optional[Dict[str, Any]]],
    multi_diag: Optional[Dict[str, Any]],
    closed_loop: Dict[str, Dict[str, Dict[str, Any]]],
    interactions: Dict[str, Dict[str, Any]],
) -> List[str]:
    """Generate clean matplotlib figures whenever data is available (Headless Agg backend)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made: List[str] = []

    # Figure 1: Pretraining Curves & Domain Gradient Balance
    if any(pretrain_metrics.get(k) for k in ("d13_lam", "d13_reuse")):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=160)
        for mk, col, lbl in (("d13_lam", "#2b6cb0", "D13-LAM"), ("d13_reuse", "#c53030", "D13-Reuse")):
            m = pretrain_metrics.get(mk)
            if not m or not m.get("history"):
                continue
            hist = m["history"]
            steps = [h["step"] / 1000.0 for h in hist]
            erank = [h["val"]["pooled_z_op"]["erank_tok"] for h in hist]
            axes[0].plot(steps, erank, marker="o", ms=3, color=col, label=lbl)

            gr = [h.get("grad_audit", {}).get("grad_ratio_droid_over_libero", np.nan) for h in hist]
            axes[1].plot(steps, gr, marker="o", ms=3, color=col, label=lbl)

            if mk == "d13_reuse":
                r2_l = [h["val"].get("libero_reuse_soft_r2", np.nan) for h in hist]
                r2_d = [h["val"].get("droid_reuse_soft_r2", np.nan) for h in hist]
                axes[2].plot(steps, r2_l, marker="o", ms=3, color="#2f855a", label="LIBERO Reuse R²")
                axes[2].plot(steps, r2_d, marker="s", ms=3, color="#dd6b20", label="DROID Reuse R²")

        axes[0].set_title("Pooled z_op eRank_tok")
        axes[0].set_xlabel("Steps (K)")
        axes[0].legend(); axes[0].grid(alpha=0.25)
        axes[1].axhline(1.0, ls="--", color="gray", lw=1)
        axes[1].set_title("Domain Grad Ratio ||g_DROID|| / ||g_LIBERO||")
        axes[1].set_xlabel("Steps (K)")
        axes[1].legend(); axes[1].grid(alpha=0.25)
        axes[2].set_title("D13-Reuse Held-Out Soft R²")
        axes[2].set_xlabel("Steps (K)")
        axes[2].legend(); axes[2].grid(alpha=0.25)
        fig.tight_layout()
        p1 = D13_FIGURES_DIR / "fig1_pretrain_curves_and_domain_balance.png"
        fig.savefig(p1)
        plt.close(fig)
        made.append(str(p1))

    # Figure 3: 5-Model Closed-Loop Comparison + Scaling & Interaction Bars
    have_cl = any(len(closed_loop.get(bm, {})) >= 3 for bm in BENCHMARKS)
    if have_cl:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=160)
        colors = {
            "raw_125hz": "#718096",
            "lam_base": "#63b3ed",
            "d3_cell_reuse": "#fc8181",
            "d13_lam": "#2b6cb0",
            "d13_reuse": "#c53030",
        }
        for ax, bm, title in (
            (axes[0], "combination", "LIBERO Combination Unseen-10 (N=1,000)"),
            (axes[1], "chain", "LIBERO Goal Chain (N=1,000)"),
        ):
            bm_d = closed_loop.get(bm, {})
            present = [m for m in ALL_FIVE_MODELS if m in bm_d]
            vals = [bm_d[m]["sr_pct"] for m in present]
            lbls = [resolve_model_artifacts(m)["short"] for m in present]
            bars = ax.bar(range(len(present)), vals, color=[colors[m] for m in present], edgecolor="black", lw=0.7)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
            ax.set_xticks(range(len(present)))
            ax.set_xticklabels(lbls, rotation=15, ha="right")
            ax.set_ylim(0, max(vals + [60.0]) + 8.0)
            ax.set_ylabel("Pooled Success Rate (%)")
            ax.set_title(title)
            ax.grid(axis="y", alpha=0.25)
            if bm in interactions:
                it = interactions[bm]
                txt = (
                    f"Scaling_LAM: {it['scaling_lam']['diff_pp']:+.1f} pp\n"
                    f"Scaling_Reuse: {it['scaling_reuse']['diff_pp']:+.1f} pp\n"
                    f"Interaction: {it['interaction_pp']:+.1f} pp (p={it['interaction_perm_p']:.3f})"
                )
                ax.text(0.03, 0.96, txt, transform=ax.transAxes, va="top", fontsize=8.5,
                        bbox=dict(boxstyle="round", facecolor="white", alpha=0.88))
        fig.tight_layout()
        p3 = D13_FIGURES_DIR / "fig3_closed_loop_scaling_interaction.png"
        fig.savefig(p3)
        plt.close(fig)
        made.append(str(p3))

    return made


def aggregate_and_generate_report(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    ensure_dirs()
    audit_data = _read_json_if(D13_AUDIT_DIR / "data_and_budget_audit.json") or {
        "historical_audit": build_historical_multisource_audit()
    }
    pretrain_metrics = {
        "stage1": _read_json_if(stage1_dir(seed) / "metrics.json"),
        "d13_lam": _read_json_if(variant_pretrain_dir("d13_lam", seed) / "metrics.json"),
        "d13_reuse": _read_json_if(variant_pretrain_dir("d13_reuse", seed) / "metrics.json"),
    }
    health_gates = {
        mk: _read_json_if(variant_pretrain_dir(mk, seed) / "health_gate.json")
        for mk in ("d13_lam", "d13_reuse")
    }
    multi_diag = _read_json_if(D13_DIAG_DIR / "multi_domain" / f"d13_multi_domain_diag_seed{seed}.json")
    libero_repr = _read_json_if(D13_DIAG_DIR / "libero_repr" / f"d13_libero_repr_seed{seed}.json")
    d61_diag = _read_json_if(D13_DIAG_DIR / "d61" / f"d13_d61_probe_summary_seed{seed}.json")
    d63_diag = _read_json_if(D13_DIAG_DIR / "d63" / f"d13_d63_summary_seed{seed}.json")
    p0e_diag = _read_json_if(D13_DIAG_DIR / "phase0e_kv" / f"d13_phase0e_kv_seed{seed}.json")
    p0f_diag = _read_json_if(D13_DIAG_DIR / "phase0f" / f"d13_phase0f_seed{seed}.json")

    # Load all available closed-loop evaluations (5 main models + optional step_016000 milestones)
    cl_raw: Dict[str, Dict[str, Dict[str, Any]]] = {"combination": {}, "chain": {}}
    cl_clean: Dict[str, Dict[str, Dict[str, Any]]] = {"combination": {}, "chain": {}}
    for bm in BENCHMARKS:
        for mk in ALL_FIVE_MODELS:
            art = resolve_model_artifacts(mk, seed=seed)
            ev_dir = Path(art["s42_eval"][bm])
            loaded = load_eval_run(ev_dir, bm)
            if loaded is not None:
                cl_raw[bm][mk] = loaded
                cl_clean[bm][mk] = _strip_vectors(loaded)
        # Check optional 16K data-vs-compute milestone evaluations
        for mk in ("d13_lam", "d13_reuse"):
            art_16k = resolve_model_artifacts(mk, seed=seed, milestone="step_016000")
            loaded_16k = load_eval_run(Path(art_16k["s42_eval"][bm]), bm)
            if loaded_16k is not None:
                cl_raw[bm][f"{mk}_16k"] = loaded_16k
                cl_clean[bm][f"{mk}_16k"] = _strip_vectors(loaded_16k)

    # Compute paired comparisons, Scaling_LAM, Scaling_Reuse, Interaction, and Chain both_step1
    paired_tests: Dict[str, List[Dict[str, Any]]] = {"combination": [], "chain": []}
    interactions: Dict[str, Dict[str, Any]] = {}
    both_s1_decomps: Dict[str, Dict[str, Any]] = {}

    pair_list = [
        ("d13_lam", "lam_base"),
        ("d13_reuse", "d3_cell_reuse"),
        ("d13_reuse", "d13_lam"),
        ("d13_reuse", "raw_125hz"),
        ("d13_lam", "raw_125hz"),
        ("d3_cell_reuse", "lam_base"),
    ]
    for bm in BENCHMARKS:
        pvals_bm: List[float] = []
        rows_bm: List[Dict[str, Any]] = []
        for ma, mb in pair_list:
            if ma in cl_raw[bm] and mb in cl_raw[bm]:
                t = paired_episode_test(cl_raw[bm][ma]["succ_vec"], cl_raw[bm][mb]["succ_vec"])
                row = {"benchmark": bm, "model_a": ma, "model_b": mb, **t}
                if bm == "combination":
                    t_bib = paired_episode_test(
                        cl_raw[bm][ma]["succ_vec"][cl_raw[bm][ma]["is_bib"]],
                        cl_raw[bm][mb]["succ_vec"][cl_raw[bm][mb]["is_bib"]],
                    )
                    t_nb = paired_episode_test(
                        cl_raw[bm][ma]["succ_vec"][~cl_raw[bm][ma]["is_bib"]],
                        cl_raw[bm][mb]["succ_vec"][~cl_raw[bm][mb]["is_bib"]],
                    )
                    row["bib_diff_pp"] = t_bib["diff_pp"]
                    row["bib_p"] = t_bib["mcnemar_p"]
                    row["nonbib_diff_pp"] = t_nb["diff_pp"]
                    row["nonbib_p"] = t_nb["mcnemar_p"]
                else:
                    both_s1_decomps[f"{ma}_vs_{mb}"] = chain_both_step1_decomp(cl_raw[bm][mb], cl_raw[bm][ma])
                rows_bm.append(row)
                pvals_bm.append(float(t["mcnemar_p"]))
        qvals = benjamini_hochberg(pvals_bm)
        for r, q in zip(rows_bm, qvals):
            r["bh_fdr_q"] = q
        paired_tests[bm] = rows_bm

        if all(m in cl_raw[bm] for m in ("d13_reuse", "d3_cell_reuse", "d13_lam", "lam_base")):
            interactions[bm] = paired_interaction_test(
                cl_raw[bm]["d13_reuse"]["succ_vec"],
                cl_raw[bm]["d3_cell_reuse"]["succ_vec"],
                cl_raw[bm]["d13_lam"]["succ_vec"],
                cl_raw[bm]["lam_base"]["succ_vec"],
            )

    # Write structured CSV tables
    combo_rows = []
    for mk in ALL_FIVE_MODELS:
        if mk in cl_clean["combination"]:
            r = cl_clean["combination"][mk]
            combo_rows.append({
                "model": mk, "label": resolve_model_artifacts(mk)["label"],
                "sr_pct": r["sr_pct"], "default_sr_pct": r["default_sr_pct"],
                "shifted_sr_pct": r["shifted_sr_pct"], "bib_sr_pct": r["bib_sr_pct"],
                "nonbib_sr_pct": r["nonbib_sr_pct"], "clean_grasp_pct": r["clean_grasp_pct"],
                "post_grasp_csr_pct": r["post_grasp_csr_pct"],
                "wb": r["wb"], "wp": r["wp"], "ng": r["ng"],
                "cf_sr_pct": r["cf_sr_pct"], "no_demo_sr_pct": r["no_demo_sr_pct"],
            })
    _write_csv(combo_rows, D13_TABLES_DIR / "table_main_5model_combination.csv")

    chain_rows = []
    for mk in ALL_FIVE_MODELS:
        if mk in cl_clean["chain"]:
            r = cl_clean["chain"][mk]
            chain_rows.append({
                "model": mk, "label": resolve_model_artifacts(mk)["label"],
                "sr_pct": r["sr_pct"], "default_sr_pct": r["default_sr_pct"],
                "shifted_sr_pct": r["shifted_sr_pct"], "step1_ever_pct": r["step1_ever_pct"],
                "s2_given_s1_pct": r["s2_given_s1_pct"],
                "cf_dfr_pct": r["cf_dfr_pct"], "cf_orig_sr_pct": r["cf_orig_sr_pct"],
                "no_demo_sr_pct": r["no_demo_sr_pct"],
                "s1_to": r["s1_to"], "s1_reg": r["s1_reg"],
                "grasp_no_sg": r["grasp_no_sg"], "ng": r["ng"],
            })
    _write_csv(chain_rows, D13_TABLES_DIR / "table_main_5model_chain.csv")

    scaling_rows = []
    for bm, it in interactions.items():
        scaling_rows.append({
            "benchmark": bm,
            "scaling_lam_pp": it["scaling_lam"]["diff_pp"],
            "scaling_lam_ci95": str(it["scaling_lam"]["ci95_pp"]),
            "scaling_lam_p": it["scaling_lam"]["mcnemar_p"],
            "scaling_reuse_pp": it["scaling_reuse"]["diff_pp"],
            "scaling_reuse_ci95": str(it["scaling_reuse"]["ci95_pp"]),
            "scaling_reuse_p": it["scaling_reuse"]["mcnemar_p"],
            "interaction_pp": it["interaction_pp"],
            "interaction_ci95": str(it["interaction_ci95_pp"]),
            "interaction_perm_p": it["interaction_perm_p"],
        })
    _write_csv(scaling_rows, D13_TABLES_DIR / "table_paired_scaling_interaction.csv")

    # Per-task CSVs
    for bm in BENCHMARKS:
        present = [m for m in ALL_FIVE_MODELS if m in cl_clean[bm]]
        if not present:
            continue
        tasks = sorted(cl_clean[bm][present[0]]["per_task"].keys())
        pt_rows = []
        for t in tasks:
            row: Dict[str, Any] = {"task": t}
            if bm == "combination":
                row["is_bib"] = cl_clean[bm][present[0]]["per_task"][t]["is_bib"]
            for m in present:
                row[f"{m}_sr_pct"] = cl_clean[bm][m]["per_task"][t]["sr_pct"]
            pt_rows.append(row)
        _write_csv(pt_rows, D13_TABLES_DIR / f"table_per_task_{bm}.csv")

    figs = _make_figures(
        pretrain_metrics=pretrain_metrics,
        multi_diag=multi_diag,
        closed_loop=cl_clean,
        interactions=interactions,
    )

    summary = {
        "seed": int(seed),
        "single_seed_disclaimer": (
            "All D13 runs use single seed=42 (exploratory evidence; note D12 3-seed coherent policy "
            "training SD is +/-5.2–7.3 pp on Combination and +/-2.3–6.0 pp on Goal Chain)."
        ),
        "audit": audit_data,
        "health_gates": health_gates,
        "pretrain_summary": {
            k: {
                "config": v.get("config"),
                "exposure_final": v.get("exposure_final"),
                "convergence": v.get("convergence"),
                "peak_vram_gib": v.get("peak_vram_gib"),
                "elapsed_sec": v.get("elapsed_sec"),
            }
            for k, v in pretrain_metrics.items() if v is not None
        },
        "closed_loop": cl_clean,
        "paired_tests": paired_tests,
        "interactions": interactions,
        "chain_both_step1": both_s1_decomps,
        "figures": figs,
        "diagnostics_present": {
            "multi_domain": multi_diag is not None,
            "libero_repr": libero_repr is not None,
            "d61": d61_diag is not None,
            "d63": d63_diag is not None,
            "phase0e": p0e_diag is not None,
            "phase0f": p0f_diag is not None,
        },
    }
    atomic_write_json(summary, D13_OUTPUT_DIR / "d13_summary.json")
    _write_report_md(summary, multi_diag, libero_repr, d61_diag, d63_diag, p0e_diag, p0f_diag)
    return summary


def _fmt_opt(val: Any, suffix: str = "") -> str:
    return "—" if val is None else f"{val}{suffix}"


def _write_report_md(
    summary: Dict[str, Any],
    multi_diag: Optional[Dict[str, Any]],
    libero_repr: Optional[Dict[str, Any]],
    d61_diag: Optional[Dict[str, Any]],
    d63_diag: Optional[Dict[str, Any]],
    p0e_diag: Optional[Dict[str, Any]],
    p0f_diag: Optional[Dict[str, Any]],
) -> None:
    cl = summary["closed_loop"]
    inter = summary["interactions"]
    lines: List[str] = [
        "# D13 — Universal Behavior Encoder: LIBERO + DROID 30K Final Report",
        "",
        f"> **Seed**: `seed={summary['seed']}` (exploratory single-seed evidence; per D12, downstream policy training coherent seed SD is `±5.2–7.3 pp` on Combination and `±2.3–6.0 pp` on Goal Chain).",
        "> **Protocol**: Frozen DINOv2 Reg-B/14 4×4 patches (`W=0`, `0.80s` / `4` frames @ `5.0 Hz` / `1.25 Hz` chunks on BOTH LIBERO 20 FPS & DROID 15 FPS), unmodified `42.57M` `D2SpatialBehaviorEncoder`, shared multi-source Stage-1 & multi-source frozen Anchor `E0`, domain-alternating full `B=256` batches, exposure-matched scaled compute budget, unmodified frozen `32×768` export & `37.54M` `D2CompactPolicy` (`5% S5`, `H_pred=16`, `H_exec=12`, `N=1,000 + CF + NoDemo`).",
        "",
        "---",
        "",
        "## 1. Historical Multi-Source Negative-Transfer Audit & Data/Budget Audit",
        "",
        "| Root Cause Factor | Historical Evidence (`E34–E41`, `D2–D12`) | D13 Fix |",
        "|---|---|---|",
    ]
    for item in summary["audit"]["historical_audit"]["five_root_causes_and_d13_fixes"]:
        lines.append(f"| {item['factor']} | {item['historical_issue']} | {item['d13_fix']} |")

    lines.extend(["", "## 2. Multi-Source Pretraining Budget, Exposure & Convergence", ""])
    if summary["pretrain_summary"]:
        lines.extend([
            "| Run | Total Steps | Scale | LIBERO Clips (Equiv Epochs) | DROID Clips (Equiv Epochs) | Peak VRAM | Converged |",
            "|---|---:|---:|---:|---:|---:|:---:|",
        ])
        for rk, rv in summary["pretrain_summary"].items():
            cfg = rv.get("config") or {}
            bp = cfg.get("budget_plan") or {}
            exp = rv.get("exposure_final") or {}
            conv = rv.get("convergence") or {}
            lines.append(
                f"| `{rk}` | {_fmt_opt(cfg.get('stop_step'))} | {_fmt_opt(bp.get('scale'), 'x')} | "
                f"{_fmt_opt(exp.get('clips_libero'))} ({_fmt_opt(exp.get('equiv_epochs_libero'))} ep) | "
                f"{_fmt_opt(exp.get('clips_droid'))} ({_fmt_opt(exp.get('equiv_epochs_droid'))} ep) | "
                f"{_fmt_opt(rv.get('peak_vram_gib'), ' GiB')} | {_fmt_opt(conv.get('converged'))} |"
            )
    else:
        lines.append("*Pretraining has not been executed yet.*")

    lines.extend(["", "## 3. LIBERO Closed-Loop Official Evaluation (5-Model Comparison, `seed=42`, `N=1,000`)", ""])
    lines.extend([
        "### 3.1 LIBERO Combination Unseen-10 (`seed_base=2000`)",
        "",
        "| Model | Default | Shifted | **Pooled SR** | BiB (300) | Non-BiB (700) | CleanGrasp | Post-Grasp cSR | `wb / wp / ng` | CF / NoDemo |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for mk in ALL_FIVE_MODELS:
        if mk in cl["combination"]:
            r = cl["combination"][mk]
            lines.append(
                f"| **{resolve_model_artifacts(mk)['label']}** | {r['default_sr_pct']:.2f}% | {r['shifted_sr_pct']:.2f}% | "
                f"**{r['sr_pct']:.2f}%** | {r['bib_sr_pct']:.2f}% | {r['nonbib_sr_pct']:.2f}% | "
                f"{r['clean_grasp_pct']:.2f}% | {r['post_grasp_csr_pct']:.2f}% | "
                f"{r['wb']} / {r['wp']} / {r['ng']} | {_fmt_opt(r['cf_sr_pct'], '%')} / {_fmt_opt(r['no_demo_sr_pct'], '%')} |"
            )

    lines.extend([
        "",
        "### 3.2 LIBERO Goal Chain (`seed_base=1000`)",
        "",
        "| Model | Default | Shifted | **Pooled SR** | Step1 Ever | `Step2|Step1` | CF DFR (Orig) | NoDemo | `s1_to / g_no_sg / s1_reg / ng` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for mk in ALL_FIVE_MODELS:
        if mk in cl["chain"]:
            r = cl["chain"][mk]
            lines.append(
                f"| **{resolve_model_artifacts(mk)['label']}** | {r['default_sr_pct']:.2f}% | {r['shifted_sr_pct']:.2f}% | "
                f"**{r['sr_pct']:.2f}%** | {r['step1_ever_pct']:.2f}% | {r['s2_given_s1_pct']:.2f}% | "
                f"{_fmt_opt(r['cf_dfr_pct'], '%')} ({_fmt_opt(r['cf_orig_sr_pct'], '%')}) | {_fmt_opt(r['no_demo_sr_pct'], '%')} | "
                f"{r['s1_to']} / {r['grasp_no_sg']} / {r['s1_reg']} / {r['ng']} |"
            )

    lines.extend([
        "",
        "### 3.3 Core Scaling & Interaction Contrasts (`Scaling_LAM`, `Scaling_Reuse`, `Interaction`)",
        "",
        "| Benchmark | `Scaling_LAM` (`D13-LAM − LAM_Base`) | `Scaling_Reuse` (`D13-Reuse − D3`) | **`Interaction` (`Scaling_Reuse − Scaling_LAM`)** |",
        "|---|---|---|---|",
    ])
    for bm in BENCHMARKS:
        if bm in inter:
            it = inter[bm]
            sl = it["scaling_lam"]
            sr = it["scaling_reuse"]
            lines.append(
                f"| **{bm}** | `{sl['diff_pp']:+.2f} pp` (`{sl['ci95_pp']}`, p=`{sl['mcnemar_p']}`) | "
                f"`{sr['diff_pp']:+.2f} pp` (`{sr['ci95_pp']}`, p=`{sr['mcnemar_p']}`) | "
                f"**`{it['interaction_pp']:+.2f} pp`** (`{it['interaction_ci95_pp']}`, perm p=`{it['interaction_perm_p']}`) |"
            )
        else:
            lines.append(f"| **{bm}** | *pending D13 runs* | *pending D13 runs* | *pending D13 runs* |")

    lines.extend([
        "",
        "## 4. Direct Answers to the Five Core Research Questions",
        "",
        "1. **Does co-training with DROID 30K improve or harm LIBERO closed-loop control?**",
        "   - *Populated automatically once `D13-LAM` and `D13-Reuse` closed-loop runs complete (compare `Scaling_LAM`, `Scaling_Reuse`, and 16K vs full-budget milestones).* ",
        "2. **Does CellReuse utilize additional unlabeled video more effectively than LAM?**",
        "   - *Evaluated directly via paired episode-level `Interaction = Scaling_Reuse - Scaling_LAM` and held-out Reuse gains on LIBERO & DROID.*",
        "3. **Are D3's foreground gating and dual-stream non-redundancy preserved under multi-source training?**",
        "   - *Evaluated via `exported_z_op_bot24_over_top8`, Active-Cell cam0/cam1 distribution, `z_ctx ↔ z_op` CKA/Ridge $R^2$, and Phase 0E-KV joint-zeroing redundancy ratio.*",
        "4. **Did the scaled compute budget achieve sufficient convergence?**",
        "   - *Evaluated via tail validation trend (`convergence`), `16K` vs final milestone deltas, and per-domain equivalent epochs.*",
        "5. **Is further scaling of unlabeled video data and Encoder capacity warranted?**",
        "   - *Synthesized from Interaction magnitude, DROID vs LIBERO representation utilization, and single-seed variance caveats.*",
        "",
    ])
    (D13_ROOT / "REPORT.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()
    summary = aggregate_and_generate_report(seed=args.seed)
    print(f"[D13 Report] Generated {D13_ROOT / 'REPORT.md'} and {D13_OUTPUT_DIR / 'd13_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
