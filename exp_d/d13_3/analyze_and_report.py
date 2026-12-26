#!/usr/bin/env python3
"""D13.3 Phase 4 — Master Aggregation, Paired Statistics, Figures & Final Report.

Unifies all 11 models (5 historical baselines + 5 D13.2 arms + D13.3) under strictly identical
protocols (LIBERO MuJoCo N=1,000 each; RoboLab Isaac Sim 6.0.1 N=480 Sim + N=160 Real->Sim;
seed=42; H_exec=12; no CF or NoDemo).

Generates:
  - `exp_d/d13_3/outputs/d13_3_summary.json`
  - `exp_d/d13_3/outputs/tables/table1..table8.csv`
  - `exp_d/d13_3/outputs/figures/fig1..fig4.png`
  - `exp_d/d13_3/REPORT.md`
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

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
from exp_d.d13_2.analyze_and_report import (
    _check_isaac_sim_version,
    _strip_np,
    _write_csv,
    clustered_paired_test,
    load_robolab_eval_with_clusters,
)
from exp_d.d13_2 import (
    D13_2_DIAG_DIR,
    D13_2_PRETRAIN_DIR,
    HISTORICAL_FIVE_MODELS,
    variant_pretrain_dir as d13_2_variant_pretrain_dir,
)
from exp_d.d13_3 import (
    ALL_ELEVEN_MODELS,
    BENCHMARKS,
    D13_2_HIST_ROBOLAB_ISAAC6_DIR,
    D13_3_DIAG_DIR,
    D13_3_FIGURES_DIR,
    D13_3_OUTPUT_DIR,
    D13_3_PHASE0_DIR,
    D13_3_ROOT,
    D13_3_TABLES_DIR,
    DEFAULT_SEED,
    VARIANT_KEY,
    d13_3_pretrain_dir,
    ensure_dirs,
    resolve_model_artifacts,
    robolab_eval_dir,
    robolab_policy_dir,
)


def _read_json_if(p: Path) -> Optional[Dict[str, Any]]:
    return json.loads(p.read_text()) if p.is_file() else None


def _load_robolab_any(mk: str, seed: int = DEFAULT_SEED) -> Optional[Dict[str, Any]]:
    """Load RoboLab Default/Shifted/Real->Sim on Isaac Sim 6.0.1 for all 11 models."""
    if mk == VARIANT_KEY:
        # Patch D13.2 helper resolver temporarily to use D13.3 paths
        import exp_d.d13_2.analyze_and_report as d132_ar
        orig_res = d132_ar.resolve_model_artifacts
        orig_ev = d132_ar.robolab_eval_dir
        orig_pol = d132_ar.robolab_policy_dir
        d132_ar.resolve_model_artifacts = resolve_model_artifacts
        d132_ar.robolab_eval_dir = robolab_eval_dir
        d132_ar.robolab_policy_dir = robolab_policy_dir
        try:
            return d132_ar.load_robolab_eval_with_clusters(mk, seed=seed, hist_eval_root=None)
        finally:
            d132_ar.resolve_model_artifacts = orig_res
            d132_ar.robolab_eval_dir = orig_ev
            d132_ar.robolab_policy_dir = orig_pol
    return load_robolab_eval_with_clusters(
        mk, seed=seed, hist_eval_root=D13_2_HIST_ROBOLAB_ISAAC6_DIR
    )


def _macro_averages(
    lib_clean: Dict[str, Dict[str, Dict[str, Any]]],
    rl_clean: Dict[str, Dict[str, Any]],
    mk: str,
) -> Dict[str, Optional[float]]:
    co = lib_clean["combination"].get(mk, {}).get("sr_pct")
    ch = lib_clean["chain"].get(mk, {}).get("sr_pct")
    rs = rl_clean.get(mk, {}).get("pooled_sr_pct")
    rr = rl_clean.get(mk, {}).get("real_demo_sr_pct")
    out: Dict[str, Optional[float]] = {
        "macro_3sim_pct": round((co + ch + rs) / 3.0, 2) if None not in (co, ch, rs) else None,
        "macro_4bench_pct": round((co + ch + rs + rr) / 4.0, 2) if None not in (co, ch, rs, rr) else None,
        "macro_2env_bal_pct": round(0.5 * (0.5 * (co + ch)) + 0.5 * rs, 2) if None not in (co, ch, rs) else None,
    }
    return out


def _paired_macro_bootstrap(
    y_co_a: np.ndarray, y_co_b: np.ndarray,
    y_ch_a: np.ndarray, y_ch_b: np.ndarray,
    y_rl_a: np.ndarray, y_rl_b: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 13390,
) -> Dict[str, Any]:
    """Paired bootstrap 95% CI & two-sided bootstrap p for 3-Sim Macro Average `(Combo+Chain+RoboLab)/3`."""
    rng = np.random.default_rng(seed)
    n_co, n_ch, n_rl = len(y_co_a), len(y_ch_a), len(y_rl_a)
    d_co = (y_co_a - y_co_b).astype(np.float64) * 100.0
    d_ch = (y_ch_a - y_ch_b).astype(np.float64) * 100.0
    d_rl = (y_rl_a - y_rl_b).astype(np.float64) * 100.0
    obs = float((d_co.mean() + d_ch.mean() + d_rl.mean()) / 3.0)

    i_co = rng.integers(0, n_co, size=(n_boot, n_co))
    i_ch = rng.integers(0, n_ch, size=(n_boot, n_ch))
    i_rl = rng.integers(0, n_rl, size=(n_boot, n_rl))
    b_vals = (d_co[i_co].mean(axis=1) + d_ch[i_ch].mean(axis=1) + d_rl[i_rl].mean(axis=1)) / 3.0
    ci95 = [round(float(np.percentile(b_vals, 2.5)), 2), round(float(np.percentile(b_vals, 97.5)), 2)]
    # Centered bootstrap two-sided p-value
    p_boot = float(2.0 * min(np.mean(b_vals <= 0.0), np.mean(b_vals >= 0.0)))
    return {"diff_pp": round(obs, 2), "ci95_pp": ci95, "boot_p": round(min(1.0, p_boot), 6)}


def _generate_figures(
    phase0: Optional[Dict[str, Any]],
    m_d13_3: Optional[Dict[str, Any]],
    m_d13_2_a: Optional[Dict[str, Any]],
    pool_sweep: Optional[Dict[str, Any]],
    lib_clean: Dict[str, Dict[str, Dict[str, Any]]],
    rl_clean: Dict[str, Dict[str, Any]],
    macro_map: Dict[str, Dict[str, Optional[float]]],
) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made: List[str] = []

    # Fig 1: Phase 0 & Phase 2 Pure-LIBERO Pool Size Sweep M={127,255,511} (R2 & Compat across 4 strata)
    ps_models = (pool_sweep or {}).get("models") or (phase0 or {}).get("part02_pool_size_sweep") or {}
    if ps_models:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=160)
        strata_plot = [("combo", "Combo"), ("chain_stage1", "Chain S1"), ("chain_transition", "Chain Trans"), ("chain_stage2", "Chain S2")]
        Ms = [127, 255, 511]
        mk_styles = {
            "d13_2_a": ("#3182ce", "--", "o", "D13.2-A (Half-Pool)"),
            "d3_cell_reuse": ("#c53030", ":", "s", "D3-Reuse (LIBERO-only)"),
            "d13_3": ("#2f855a", "-", "^", "D13.3 (Full-Pool)"),
        }
        x = np.arange(len(strata_plot))
        # Left: R² at M=127 vs M=255 for each model
        width = 0.13
        offset_idx = 0
        for mk in ("d13_2_a", "d13_3", "d3_cell_reuse"):
            if mk not in ps_models:
                continue
            col, ls, mkr, lbl = mk_styles[mk]
            for mi, M in enumerate((127, 255)):
                vals_r2 = [ps_models[mk]["by_pool_size"][f"M_{M}"]["strata"][s]["r2"] for s, _ in strata_plot]
                vals_cp = [100.0 * ps_models[mk]["by_pool_size"][f"M_{M}"]["strata"][s]["topk_behav_compat_frac"] for s, _ in strata_plot]
                alpha = 0.55 if M == 127 else 0.95
                axes[0].bar(x + (offset_idx - 2.5) * width, vals_r2, width * 0.9, color=col, alpha=alpha, label=f"{lbl} M={M}")
                axes[1].bar(x + (offset_idx - 2.5) * width, vals_cp, width * 0.9, color=col, alpha=alpha, label=f"{lbl} M={M}")
                offset_idx += 1
        axes[0].set_xticks(x); axes[0].set_xticklabels([l for _, l in strata_plot])
        axes[0].set_ylabel("Held-Out Reuse R²"); axes[0].set_title("Pure-LIBERO Reuse R² (M=127 vs 255)")
        axes[0].legend(fontsize=7, ncol=2); axes[0].grid(axis="y", alpha=0.25)
        axes[1].set_xticks(x); axes[1].set_xticklabels([l for _, l in strata_plot])
        axes[1].set_ylabel("Top-16 Behavioral Compatibility (%)"); axes[1].set_title("Top-16 Behavioral Compatibility (M=127 vs 255)")
        axes[1].legend(fontsize=7, ncol=2); axes[1].grid(axis="y", alpha=0.25)
        fig.tight_layout()
        p1 = D13_3_FIGURES_DIR / "fig1_pool_size_sweep_by_phase.png"
        fig.savefig(p1); plt.close(fig)
        made.append(str(p1))

    # Fig 2: Pretraining Dynamics Comparison (D13.3 vs D13.2-A on virtual_step exposure axis)
    if m_d13_3 and m_d13_3.get("history"):
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), dpi=160)
        h3 = m_d13_3["history"]
        v3 = [h["virtual_step"] / 1000.0 for h in h3]
        h2 = (m_d13_2_a or {}).get("history", [])
        v2 = [h["step"] / 1000.0 for h in h2]

        axes[0].plot(v3, [h["val"]["pooled_z_op"]["ev_erank_tok"] for h in h3], "-o", ms=3, color="#2f855a", label="D13.3 z_op EV")
        axes[0].plot(v3, [h["val"]["pooled_z_ctx"]["ev_erank_tok"] for h in h3], "--s", ms=2.5, color="#38a169", alpha=0.7, label="D13.3 z_ctx EV")
        if h2:
            axes[0].plot(v2, [h["val"]["pooled_z_op"]["ev_erank_tok"] for h in h2], "-o", ms=3, color="#3182ce", label="D13.2-A z_op EV")
        axes[0].set_title("Token EV_eRank vs Exposure"); axes[0].set_xlabel("Virtual Step (K)"); axes[0].legend(fontsize=7); axes[0].grid(alpha=0.25)

        axes[1].plot(v3, [h["grad_audit"]["grad_ratio_droid_over_libero"] for h in h3], "-o", ms=3, color="#2f855a", label="D13.3 ||g_D||/||g_L||")
        if h2:
            axes[1].plot(v2, [h["grad_audit"]["grad_ratio_droid_over_libero"] for h in h2], "-o", ms=3, color="#3182ce", label="D13.2-A ||g_D||/||g_L||")
        axes[1].axhline(1.0, ls="--", color="gray", lw=1)
        axes[1].set_title("Domain Grad Ratio ||g_D|| / ||g_L||"); axes[1].set_xlabel("Virtual Step (K)"); axes[1].legend(fontsize=7); axes[1].grid(alpha=0.25)

        axes[2].plot(v3, [h["grad_audit"]["grad_cos_libero_droid"] for h in h3], "-o", ms=3, color="#2f855a", label="D13.3 cos(g_L,g_D)")
        if h2:
            axes[2].plot(v2, [h["grad_audit"]["grad_cos_libero_droid"] for h in h2], "-o", ms=3, color="#3182ce", label="D13.2-A cos(g_L,g_D)")
        axes[2].axhline(0.0, ls="--", color="gray", lw=1)
        axes[2].set_title("Domain Grad Cosine cos(g_L, g_D)"); axes[2].set_xlabel("Virtual Step (K)"); axes[2].legend(fontsize=7); axes[2].grid(alpha=0.25)

        axes[3].plot(v3, [h["val"]["full_indomain_reuse_m255"]["libero"]["soft_r2"] for h in h3], "-o", ms=3, color="#2f855a", label="D13.3 LIBERO (M=255)")
        axes[3].plot(v3, [h["val"]["full_indomain_reuse_m255"]["droid"]["soft_r2"] for h in h3], "--s", ms=2.5, color="#2f855a", alpha=0.7, label="D13.3 DROID (M=255)")
        if h2:
            axes[3].plot(v2, [h["val"]["mixed_reuse"]["libero_soft_r2"] for h in h2], "-o", ms=3, color="#3182ce", label="D13.2-A LIBERO (M=127)")
            axes[3].plot(v2, [h["val"]["mixed_reuse"]["droid_soft_r2"] for h in h2], "--s", ms=2.5, color="#3182ce", alpha=0.7, label="D13.2-A DROID (M=127)")
        axes[3].set_title("Held-Out In-Domain Reuse R²"); axes[3].set_xlabel("Virtual Step (K)"); axes[3].legend(fontsize=7); axes[3].grid(alpha=0.25)

        fig.tight_layout()
        p2 = D13_3_FIGURES_DIR / "fig2_pretraining_dynamics_d13_3_vs_d13_2_a.png"
        fig.savefig(p2); plt.close(fig)
        made.append(str(p2))

    # Fig 3: 11-Model Closed-Loop Overview (Combo, Chain, RoboLab Sim, 3-Sim Macro Average)
    fig, axes = plt.subplots(2, 2, figsize=(16, 9.2), dpi=160)
    bar_cols = {
        "raw_125hz": "#a0aec0", "lam_base": "#90cdf4", "d3_cell_reuse": "#feb2b2",
        "d13_lam": "#63b3ed", "d13_reuse": "#fc8181",
        "d13_2_lam": "#4a5568", "d13_2_a": "#3182ce", "d13_2_b": "#c53030",
        "d13_2_c": "#68d391", "d13_2_d": "#d69e2e", "d13_3": "#1b7a43",
    }
    panels = [
        (axes[0, 0], "LIBERO Combination Unseen-10 (N=1,000)", {m: lib_clean["combination"][m]["sr_pct"] for m in ALL_ELEVEN_MODELS if m in lib_clean["combination"]}),
        (axes[0, 1], "LIBERO Goal Chain (N=1,000)", {m: lib_clean["chain"][m]["sr_pct"] for m in ALL_ELEVEN_MODELS if m in lib_clean["chain"]}),
        (axes[1, 0], "RoboLab Pooled Sim (N=480, Isaac Sim 6.0.1)", {m: rl_clean[m]["pooled_sr_pct"] for m in ALL_ELEVEN_MODELS if m in rl_clean}),
        (axes[1, 1], "3-Sim Cross-Environment Macro Average (%)", {m: macro_map[m]["macro_3sim_pct"] for m in ALL_ELEVEN_MODELS if macro_map.get(m, {}).get("macro_3sim_pct") is not None}),
    ]
    for ax, title, vmap in panels:
        present = [m for m in ALL_ELEVEN_MODELS if m in vmap]
        vals = [vmap[m] for m in present]
        lbls = [resolve_model_artifacts(m)["short"] for m in present]
        bars = ax.bar(range(len(present)), vals, color=[bar_cols[m] for m in present], edgecolor="black", lw=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
        if "d3_cell_reuse" in vmap:
            ax.axhline(vmap["d3_cell_reuse"], ls="--", color="#c53030", alpha=0.55, lw=1.0, label="D3-Reuse")
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels(lbls, rotation=28, ha="right", fontsize=8.5)
        ax.set_ylim(0, max(vals + [20.0]) + 8.0)
        ax.set_ylabel("Success Rate (%)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p3 = D13_3_FIGURES_DIR / "fig3_closed_loop_11model_overview.png"
    fig.savefig(p3); plt.close(fig)
    made.append(str(p3))

    # Fig 4: Goal Chain Per-Task Comparison (D3 vs D13.2-A vs D13.2-D vs D13.3)
    chain_focus = [m for m in ("d3_cell_reuse", "d13_2_a", "d13_2_d", "d13_3") if m in lib_clean["chain"]]
    if len(chain_focus) >= 2:
        tasks = sorted(lib_clean["chain"][chain_focus[0]]["per_task"].keys())
        short_t = [t.replace("put_the_", "").replace("open_the_", "open_").replace("_and_then_", " -> ")[:36] for t in tasks]
        fig, ax = plt.subplots(figsize=(14, 5.2), dpi=160)
        x = np.arange(len(tasks))
        w = 0.2
        for idx_m, mk in enumerate(chain_focus):
            vals = [lib_clean["chain"][mk]["per_task"][t]["sr_pct"] for t in tasks]
            ax.bar(x + (idx_m - (len(chain_focus) - 1) / 2.0) * w, vals, w * 0.92, color=bar_cols[mk], edgecolor="black", lw=0.5, label=resolve_model_artifacts(mk)["short"])
        ax.set_xticks(x); ax.set_xticklabels(short_t, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("Goal Chain SR (%)"); ax.set_title("LIBERO Goal Chain Per-Task Success Rate (N=100/task, Def+Shf)")
        ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        p4 = D13_3_FIGURES_DIR / "fig4_chain_per_task_comparison.png"
        fig.savefig(p4); plt.close(fig)
        made.append(str(p4))

    return made


def aggregate_and_report(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    ensure_dirs()
    isaac_audit = _check_isaac_sim_version()

    # Load Phase 0, Phase 1, Phase 2 artifacts
    phase0 = _read_json_if(D13_3_PHASE0_DIR / f"phase0_diagnostics_s{seed}.json")
    m_d13_3 = _read_json_if(d13_3_pretrain_dir(seed) / "metrics.json")
    m_d13_2_a = _read_json_if(d13_2_variant_pretrain_dir("d13_2_a", seed) / "metrics.json")

    dual_health = _read_json_if(D13_3_DIAG_DIR / "dual_domain_health" / f"d13_3_dual_domain_health_s{seed}.json")
    samebg_diag = _read_json_if(D13_3_DIAG_DIR / "samebg_stage_margin" / f"d13_3_chain_samebg_s{seed}.json")
    pool_sweep = _read_json_if(D13_3_DIAG_DIR / "pool_sweep" / f"d13_3_libero_pool_sweep_s{seed}.json")
    xdom_d13_3 = _read_json_if(D13_3_DIAG_DIR / "cross_domain_reuse" / f"d13_2_cross_domain_reuse_s{seed}.json")
    xdom_d13_2 = _read_json_if(D13_2_DIAG_DIR / "cross_domain_reuse" / f"d13_2_cross_domain_reuse_s{seed}.json")
    gt_d13_3 = _read_json_if(D13_3_DIAG_DIR / "gt_coverage" / f"d13_2_gt_coverage_s{seed}.json")
    gt_d13_2 = _read_json_if(D13_2_DIAG_DIR / "gt_coverage" / f"d13_2_gt_coverage_s{seed}.json")
    repr_d13_3 = _read_json_if(D13_3_DIAG_DIR / "repr_and_probes" / f"d13_2_repr_d61_d63_cellprobe_s{seed}.json")
    repr_d13_2 = _read_json_if(D13_2_DIAG_DIR / "repr_and_probes" / f"d13_2_repr_d61_d63_cellprobe_s{seed}.json")
    rlx_d13_3 = _read_json_if(D13_3_DIAG_DIR / "robolab_and_cross_domain" / f"d13_2_robolab_xdom_s{seed}.json")
    rlx_d13_2 = _read_json_if(D13_2_DIAG_DIR / "robolab_and_cross_domain" / f"d13_2_robolab_xdom_s{seed}.json")

    # Merge diagnostics dictionaries (D13.2 baselines + D13.3 additions)
    repr_all: Dict[str, Any] = {}
    if repr_d13_2:
        repr_all.update(repr_d13_2.get("models", {}))
    if repr_d13_3:
        repr_all.update(repr_d13_3.get("models", {}))

    gt_all: Dict[str, Any] = {}
    if gt_d13_2:
        gt_all.update(gt_d13_2.get("models", {}))
    if gt_d13_3:
        gt_all.update(gt_d13_3.get("models", {}))

    rlx_all: Dict[str, Any] = {}
    if rlx_d13_2:
        rlx_all.update(rlx_d13_2.get("models", {}))
    if rlx_d13_3:
        rlx_all.update(rlx_d13_3.get("models", {}))

    xdom_all: Dict[str, Any] = {}
    if xdom_d13_2:
        xdom_all.update(xdom_d13_2.get("models", {}))
    if xdom_d13_3:
        xdom_all.update(xdom_d13_3.get("models", {}))

    # Load all 11 models' LIBERO & RoboLab closed-loop evaluations
    lib_raw: Dict[str, Dict[str, Dict[str, Any]]] = {"combination": {}, "chain": {}}
    for mk in ALL_ELEVEN_MODELS:
        art = resolve_model_artifacts(mk, seed=seed)
        for bm in BENCHMARKS:
            r = load_eval_run(Path(art["s42_eval"][bm]), bm)
            if r is not None:
                lib_raw[bm][mk] = r

    rl_raw: Dict[str, Dict[str, Any]] = {}
    for mk in ALL_ELEVEN_MODELS:
        r = _load_robolab_any(mk, seed=seed)
        if r is not None:
            rl_raw[mk] = r

    lib_clean = {bm: {mk: _strip_np(d) for mk, d in mp.items()} for bm, mp in lib_raw.items()}
    rl_clean = {mk: _strip_np(d) for mk, d in rl_raw.items()}
    macro_map = {mk: _macro_averages(lib_clean, rl_clean, mk) for mk in ALL_ELEVEN_MODELS}

    # Planned paired contrasts
    planned_pairs = [
        ("D13_3_minus_A", "d13_3", "d13_2_a", "D13.3 − D13.2-A (Full-Pool Fix)"),
        ("D13_3_minus_D3", "d13_3", "d3_cell_reuse", "D13.3 − D3-CellReuse (vs Single-Dom)"),
        ("D13_3_minus_D", "d13_3", "d13_2_d", "D13.3 − D13.2-D (vs Global DINO)"),
        ("D13_3_minus_B", "d13_3", "d13_2_b", "D13.3 − D13.2-B (vs Global E0)"),
        ("D13_3_minus_LAM", "d13_3", "d13_2_lam", "D13.3 − D13.2-LAM (Reuse Gain)"),
        ("D13_3_minus_D13Reuse", "d13_3", "d13_reuse", "D13.3 − D13-Reuse (vs Orig D13)"),
        ("D13_3_minus_LAMBase", "d13_3", "lam_base", "D13.3 − LAM_Base"),
        ("D13_3_minus_PureDINO", "d13_3", "raw_125hz", "D13.3 − Pure DINO 1.25Hz"),
        ("A_minus_D3", "d13_2_a", "d3_cell_reuse", "D13.2-A − D3-CellReuse (Ref)"),
        ("D_minus_D3", "d13_2_d", "d3_cell_reuse", "D13.2-D − D3-CellReuse (Ref)"),
    ]

    contrasts_by_bm: Dict[str, Dict[str, Any]] = {}
    for bm in ("combination", "chain"):
        rows_c = []
        for idx_p, (cname, ma, mb, desc) in enumerate(planned_pairs):
            if ma in lib_raw[bm] and mb in lib_raw[bm]:
                t = paired_episode_test(lib_raw[bm][ma]["succ_vec"], lib_raw[bm][mb]["succ_vec"], seed=13300 + idx_p)
                rows_c.append({"name": cname, "desc": desc, "model_a": ma, "model_b": mb, **t})
        qs = benjamini_hochberg([r["mcnemar_p"] for r in rows_c])
        for r, q in zip(rows_c, qs):
            r["bh_fdr_q"] = q
        contrasts_by_bm[bm] = {"rows": rows_c, "by_name": {r["name"]: r for r in rows_c}}

    # RoboLab Sim (N=480) & Real->Sim (N=160, clustered)
    rl_sim_rows = []
    rl_real_rows = []
    rl_real_tp_rows = []
    for idx_p, (cname, ma, mb, desc) in enumerate(planned_pairs):
        if ma in rl_raw and mb in rl_raw:
            ts = paired_episode_test(rl_raw[ma]["y_pool"], rl_raw[mb]["y_pool"], seed=13350 + idx_p)
            rl_sim_rows.append({"name": cname, "desc": desc, "model_a": ma, "model_b": mb, **ts})
            if rl_raw[ma]["y_real"] is not None and rl_raw[mb]["y_real"] is not None:
                tr_ep = clustered_paired_test(
                    rl_raw[ma]["y_real"], rl_raw[mb]["y_real"], rl_raw[ma]["real_cluster_ep_id"], seed=13370 + idx_p
                )
                rl_real_rows.append({"name": cname, "desc": desc, "model_a": ma, "model_b": mb, **tr_ep})
                tr_tp = clustered_paired_test(
                    rl_raw[ma]["y_real"], rl_raw[mb]["y_real"], rl_raw[ma]["real_cluster_task_prompt"], seed=13380 + idx_p
                )
                rl_real_tp_rows.append({"name": cname, "desc": desc, "model_a": ma, "model_b": mb, **tr_tp})
    for r, q in zip(rl_sim_rows, benjamini_hochberg([x["mcnemar_p"] for x in rl_sim_rows])):
        r["bh_fdr_q"] = q
    for r, q in zip(rl_real_rows, benjamini_hochberg([x["cluster_perm_p"] for x in rl_real_rows])):
        r["bh_fdr_q_cluster"] = q
    contrasts_by_bm["robolab_sim"] = {"rows": rl_sim_rows, "by_name": {r["name"]: r for r in rl_sim_rows}}
    contrasts_by_bm["robolab_real"] = {"rows": rl_real_rows, "by_name": {r["name"]: r for r in rl_real_rows}}
    contrasts_by_bm["robolab_real_tp"] = {"rows": rl_real_tp_rows, "by_name": {r["name"]: r for r in rl_real_tp_rows}}

    # 3-Sim Macro Average Paired Bootstrap Contrasts
    macro_contrasts: Dict[str, Any] = {}
    for idx_p, (cname, ma, mb, desc) in enumerate(planned_pairs):
        if ma in lib_raw["combination"] and mb in lib_raw["combination"] and ma in lib_raw["chain"] and mb in lib_raw["chain"] and ma in rl_raw and mb in rl_raw:
            mc = _paired_macro_bootstrap(
                lib_raw["combination"][ma]["succ_vec"], lib_raw["combination"][mb]["succ_vec"],
                lib_raw["chain"][ma]["succ_vec"], lib_raw["chain"][mb]["succ_vec"],
                rl_raw[ma]["y_pool"], rl_raw[mb]["y_pool"],
                seed=13390 + idx_p,
            )
            macro_contrasts[cname] = {"desc": desc, "model_a": ma, "model_b": mb, **mc}

    # Goal Chain `both_step1` paired decompositions (B relative to Ref A -> chain_both_step1_decomp(ref=B, cand=A))
    both_s1_map: Dict[str, Any] = {}
    for cname, ma, mb, desc in planned_pairs:
        if ma in lib_raw["chain"] and mb in lib_raw["chain"]:
            both_s1_map[cname] = {
                "desc": desc,
                **chain_both_step1_decomp(lib_raw["chain"][mb], lib_raw["chain"][ma]),
                "step1_paired": paired_episode_test(lib_raw["chain"][ma]["step1_vec"], lib_raw["chain"][mb]["step1_vec"]),
            }

    # Check if D13.3 Chain timing replay also exists!
    from exp_d.d13_3.phase0_diag import _load_replay_rows
    replay_root = D13_3_PHASE0_DIR / "chain_timing_replay"
    timing_d3 = _load_replay_rows(replay_root / "d3_cell_reuse")
    timing_a = _load_replay_rows(replay_root / "d13_2_a")
    timing_33 = _load_replay_rows(replay_root / "d13_3")
    timing_3way: Optional[Dict[str, Any]] = None
    if timing_d3 and timing_a and timing_33 and len(timing_33) == 1000:
        def _t_sum(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            s1 = np.array([int(r["step1_first_step"]) for r in rows])
            rem = np.array([int(r["remaining_steps"]) for r in rows])
            ft = np.array([r["failure_type"] for r in rows])
            sub = np.array([r["s1_to_subtype"] for r in rows])
            m_s1 = s1 >= 0
            m_to = ft == "step1_only_timeout"
            from collections import Counter
            return {
                "s1_step_mean": round(float(s1[m_s1].mean()), 1),
                "s1_step_med": round(float(np.median(s1[m_s1])), 1),
                "rem_step_mean": round(float(rem[m_s1].mean()), 1),
                "s1_to_n": int(m_to.sum()),
                "s1_to_subtypes": dict(Counter(sub[m_to].tolist())),
            }
        timing_3way = {
            "d3_cell_reuse": _t_sum(timing_d3),
            "d13_2_a": _t_sum(timing_a),
            "d13_3": _t_sum(timing_33),
        }

    # Write CSV tables
    t1_rows = []
    for mk in ALL_ELEVEN_MODELS:
        lc = lib_clean["combination"].get(mk, {})
        lh = lib_clean["chain"].get(mk, {})
        rl = rl_clean.get(mk, {})
        mc = macro_map[mk]
        t1_rows.append({
            "model": mk,
            "label": resolve_model_artifacts(mk)["label"],
            "combo_sr_pct": lc.get("sr_pct"),
            "combo_def_pct": lc.get("default_sr_pct"),
            "combo_shf_pct": lc.get("shifted_sr_pct"),
            "combo_bib_pct": lc.get("bib_sr_pct"),
            "combo_nonbib_pct": lc.get("nonbib_sr_pct"),
            "chain_sr_pct": lh.get("sr_pct"),
            "chain_def_pct": lh.get("default_sr_pct"),
            "chain_shf_pct": lh.get("shifted_sr_pct"),
            "chain_s1_pct": lh.get("step1_ever_pct"),
            "chain_s2_given_s1_pct": lh.get("s2_given_s1_pct"),
            "robolab_sim_pct": rl.get("pooled_sr_pct"),
            "robolab_def_pct": rl.get("default_sr_pct"),
            "robolab_shf_pct": rl.get("shifted_sr_pct"),
            "robolab_real_pct": rl.get("real_demo_sr_pct"),
            "macro_3sim_pct": mc["macro_3sim_pct"],
            "macro_2env_bal_pct": mc["macro_2env_bal_pct"],
            "macro_4bench_pct": mc["macro_4bench_pct"],
        })
    _write_csv(t1_rows, D13_3_TABLES_DIR / "table1_11model_main_summary.csv")

    for bm_k, fname in (
        ("combination", "table2_contrasts_combo.csv"),
        ("chain", "table3_contrasts_chain.csv"),
        ("robolab_sim", "table4_contrasts_robolab_sim.csv"),
        ("robolab_real", "table5_contrasts_robolab_real.csv"),
    ):
        _write_csv(contrasts_by_bm[bm_k]["rows"], D13_3_TABLES_DIR / fname)

    # Per-task Chain table
    if "d13_3" in lib_clean["chain"]:
        t6_rows = []
        for t in sorted(lib_clean["chain"]["d13_3"]["per_task"].keys()):
            row = {"task": t}
            for mk in ("d3_cell_reuse", "d13_2_lam", "d13_2_a", "d13_2_b", "d13_2_d", "d13_3"):
                if mk in lib_clean["chain"]:
                    pt = lib_clean["chain"][mk]["per_task"][t]
                    row[f"{mk}_sr"] = pt["sr_pct"]
                    row[f"{mk}_s1"] = pt["step1_pct"]
                    row[f"{mk}_s2_g_s1"] = pt["s2_given_s1_pct"]
            t6_rows.append(row)
        _write_csv(t6_rows, D13_3_TABLES_DIR / "table6_chain_per_task.csv")

    # Per-task Combo table
    if "d13_3" in lib_clean["combination"]:
        t7_rows = []
        for t in sorted(lib_clean["combination"]["d13_3"]["per_task"].keys()):
            row = {"task": t, "is_bib": lib_clean["combination"]["d13_3"]["per_task"][t]["is_bib"]}
            for mk in ("d3_cell_reuse", "d13_2_lam", "d13_2_a", "d13_2_b", "d13_2_d", "d13_3"):
                if mk in lib_clean["combination"]:
                    row[f"{mk}_sr"] = lib_clean["combination"][mk]["per_task"][t]["sr_pct"]
            t7_rows.append(row)
        _write_csv(t7_rows, D13_3_TABLES_DIR / "table7_combo_per_task.csv")

    # Per-task RoboLab table
    if "d13_3" in rl_clean:
        t8_rows = []
        for t in sorted(rl_clean["d13_3"]["per_task"].keys()):
            row = {"task": t}
            for mk in ("d3_cell_reuse", "d13_2_lam", "d13_2_a", "d13_2_b", "d13_2_d", "d13_3"):
                if mk in rl_clean:
                    pt = rl_clean[mk]["per_task"][t]
                    row[f"{mk}_sim"] = pt["pooled_sr_pct"]
                    row[f"{mk}_real"] = pt["real_sr_pct"]
            t8_rows.append(row)
        _write_csv(t8_rows, D13_3_TABLES_DIR / "table8_robolab_per_task.csv")

    figs = _generate_figures(phase0, m_d13_3, m_d13_2_a, pool_sweep, lib_clean, rl_clean, macro_map)

    summary = {
        "seed": int(seed),
        "isaac_sim_audit": isaac_audit,
        "libero_closed_loop": lib_clean,
        "robolab_closed_loop": rl_clean,
        "macro_averages": macro_map,
        "macro_3sim_contrasts": macro_contrasts,
        "contrasts": contrasts_by_bm,
        "chain_both_step1": both_s1_map,
        "chain_timing_3way": timing_3way,
        "figures": figs,
    }
    atomic_write_json(summary, D13_3_OUTPUT_DIR / "d13_3_summary.json")

    # =========================================================================
    # Generate Comprehensive REPORT.md
    # =========================================================================
    def _c(bk: str, cname: str) -> Optional[Dict[str, Any]]:
        return contrasts_by_bm.get(bk, {}).get("by_name", {}).get(cname)

    def _fmt_c(bk: str, cname: str) -> str:
        d = _c(bk, cname)
        if not d:
            return "—"
        if bk == "robolab_real":
            tp = _c("robolab_real_tp", cname)
            tp_s = f"; tp-cl p={tp['cluster_perm_p']:.4f}" if tp else ""
            return f"`{d['diff_pp']:+.2f} pp` (ep p={d['mcnemar_p']:.4f}; epID-cl `{d['cluster_ci95_pp']}`, p={d['cluster_perm_p']:.4f}{tp_s})"
        return f"`{d['diff_pp']:+.2f} pp` (`{d['ci95_pp']}`, p={d['mcnemar_p']:.4f}, q={d.get('bh_fdr_q', 1.0):.4f})"

    lines: List[str] = [
        "# D13.3 — Unified Encoder with Full In-Domain Reuse Pools: Final Report",
        "",
        f"> **Seed & Scope**: `seed={seed}`, single new encoder variant (`D13.3`), zero hyperparameter sweeping, no CF or NoDemo closed-loop runs. All historical and D13.2 baselines are strictly reused under identical evaluation protocols.",
        f"> **Simulator Parity**: LIBERO MuJoCo (`H_pred=16, H_exec=12`, 5% S5 `D2CompactPolicy` 37.54M, `N=1,000` each) | RoboLab `{isaac_audit['isaacsim_dist']}` / `{isaac_audit['isaaclab_dist']}` (PathTracing `spp=2, maxBounces=2` + OptiX Denoiser; `DroidCompactPolicy` 38.47M, D13 300 demos, Sim `N=480` + Real→Sim `N=160`).",
        "> **Pretraining Protocol**: Directly branched from D13.2 shared Stage-1 4K checkpoint (`stage1_4000.pt`, frozen 4K Anchor `E0` `sha256=71c9e561ee9ab9ab`, per-domain `target_y_rms`: LIBERO `0.734011` / DROID `0.788586`). Stage 2 executes `14,000` optimizer updates at effective `B=512` (`Microbatch 1: 256 LIBERO [176 Chain + 80 Combo]` + `Microbatch 2: 256 DROID`), strictly per-domain losses & batch stats (`InfoNCE`, `VICReg`, `L_reg`, 2D spatial detrend, `255`-candidate `CellReuse` `K=16`), `L_total = 0.5 * L_LIBERO + 0.5 * L_DROID`, mapped via `virtual_step = 4000 + 2 * stage2_step` (`4K*256 + 14K*512 = 8.192M` clips, exact exposure match to D13.2-A).",
        "",
        "---",
        "",
        "## 1. Eleven-Model Unified Closed-Loop Main Table",
        "",
        "| Model | LIBERO Combo (`N=1000`, Def/Shf) | LIBERO Chain (`N=1000`, Def/Shf) | Chain `S1 / S2\\|S1` | RoboLab Sim (`N=480`, Def/Shf) | **3-Sim Macro Avg** | **2-Env Bal Avg** | RoboLab Real→Sim (`N=160`, Supp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mk in ALL_ELEVEN_MODELS:
        lbl = resolve_model_artifacts(mk)["label"]
        lc = lib_clean["combination"].get(mk)
        lh = lib_clean["chain"].get(mk)
        rl = rl_clean.get(mk)
        mc = macro_map[mk]
        s_co = f"**{lc['sr_pct']:.2f}%** ({lc['default_sr_pct']:.1f}/{lc['shifted_sr_pct']:.1f})" if lc else "—"
        s_ch = f"**{lh['sr_pct']:.2f}%** ({lh['default_sr_pct']:.1f}/{lh['shifted_sr_pct']:.1f})" if lh else "—"
        s_s1 = f"{lh['step1_ever_pct']:.1f}% / {lh['s2_given_s1_pct']:.1f}%" if lh else "—"
        s_rs = f"**{rl['pooled_sr_pct']:.2f}%** ({rl['default_sr_pct']:.1f}/{rl['shifted_sr_pct']:.1f})" if rl else "—"
        s_m3 = f"**{mc['macro_3sim_pct']:.2f}%**" if mc["macro_3sim_pct"] is not None else "—"
        s_m2 = f"{mc['macro_2env_bal_pct']:.2f}%" if mc["macro_2env_bal_pct"] is not None else "—"
        s_rr = f"{rl['real_demo_sr_pct']:.2f}%" if (rl and rl["real_demo_sr_pct"] is not None) else "—"
        lines.append(f"| **{lbl}** | {s_co} | {s_ch} | {s_s1} | {s_rs} | {s_m3} | {s_m2} | {s_rr} |")

    lines.extend([
        "",
        "### 1.1 Planned Paired Contrasts (Bootstrap 95% CI, Exact McNemar `p`, BH-FDR `q`)",
        "",
        "| Contrast | LIBERO Combo (`N=1000`) | LIBERO Chain (`N=1000`) | RoboLab Sim (`N=480`) | **3-Sim Macro Δ** | RoboLab Real→Sim (`N=160`, Clustered) |",
        "|---|---|---|---|---|---|",
    ])
    for cname, _, _, desc in planned_pairs:
        mc_c = macro_contrasts.get(cname)
        s_mc = f"`{mc_c['diff_pp']:+.2f} pp` (`{mc_c['ci95_pp']}`, p={mc_c['boot_p']:.4f})" if mc_c else "—"
        lines.append(
            f"| **{desc}** | {_fmt_c('combination', cname)} | {_fmt_c('chain', cname)} | {_fmt_c('robolab_sim', cname)} | {s_mc} | {_fmt_c('robolab_real', cname)} |"
        )

    # Section 2: Phase 0 Training-Free Diagnostics
    lines.extend(["", "---", "", "## 2. Phase 0: Training-Free Diagnostics"])
    if phase0:
        p01 = phase0.get("part01_batch_stat_audit", {})
        num = p01.get("numerical_audit", {})
        if num:
            mx, lp, dp = num["mixed_b256"], num["libero_pure_b256"], num["droid_pure_b256"]
            lines.extend([
                "",
                "### 2.1 Audit of D13.2-A Batch Statistics Scope & Same-Domain Candidate Mask",
                "",
                "Code and numerical audit of frozen `D13.2-A` (averaged across 8 held-out `B=256` batches) reveals four concrete mixed-batch pathologies that `D13.3` removes:",
                "",
                "| Metric / Loss Component | D13.2-A Mixed `B=256` (`128L+128D`) | Pure LIBERO `B=256` (`176Ch+80Co`) | Pure DROID `B=256` | Mechanism / Impact |",
                "|---|---:|---:|---:|---|",
                f"| Valid in-domain donor clips / cells | {mx['valid_donor_clips_mean']:.1f} / {mx['valid_donor_cells_mean']:.0f} | {lp['valid_donor_clips_mean']:.1f} / {lp['valid_donor_cells_mean']:.0f} | {dp['valid_donor_clips_mean']:.1f} / {dp['valid_donor_cells_mean']:.0f} | Halved in-domain pool in D13.2-A (zero ep/domain leak) |",
                f"| `detrend_2d_spatial_position` rel shift (LIBERO) | **{mx['detrend_shift_rel_L']*100:.1f}%** (Top-1 flip **{mx['detrend_top1_disagree_L']*100:.1f}%**) | 0.0% | 0.0% | Mixed pooling BEFORE same-domain mask skews LIBERO spatial means |",
                f"| `L_reg` VICReg `reg_var` / `reg_total` | {mx['reg_var']:.5f} / {mx['reg_total']:.5f} | {lp['reg_var']:.5f} / {lp['reg_total']:.5f} | **{dp['reg_var']:.5f} / {dp['reg_total']:.5f}** | Between-domain var ({mx['between_domain_var_frac_z_op']*100:.1f}% `z_op`, {mx['between_domain_var_frac_z_ctx']*100:.1f}% `z_ctx`) masks DROID under-std (`min={dp['z_op_std_min']:.3f}`) |",
                f"| `L_lam` End-State InfoNCE (`lam_end_nce`) | {mx['lam_end_nce']:.4f} | **{lp['lam_end_nce']:.4f}** | {dp['lam_end_nce']:.4f} | Mixed batch dilutes 128/255 negatives with easy cross-domain clips |",
                f"| `L_lam` Future Loss / `xDom` neg prob | {mx['lam_future']:.4f} (xDom prob {mx['xdom_neg_prob_fut']*100:.1f}%) | {lp['lam_future']:.4f} | {dp['lam_future']:.4f} | Mixed `dz_rms` ({mx['lam_dz_rms']:.3f} vs L {lp['lam_dz_rms']:.3f} / D {dp['lam_dz_rms']:.3f}) & xDom negatives |",
                f"| `L_lam` TCN InfoNCE / `ds_rms` | {mx['lam_state_tcn']:.4f} / {mx['lam_ds_rms']:.3f} | {lp['lam_state_tcn']:.4f} / {lp['lam_ds_rms']:.3f} | {dp['lam_state_tcn']:.4f} / {dp['lam_ds_rms']:.3f} | Per-domain TCN negatives & `ds_rms` scaling |",
            ])

        p02 = phase0.get("part02_pool_size_sweep", {})
        if "d13_2_a" in p02:
            d2a = p02["d13_2_a"]
            lines.extend([
                "",
                "### 2.2 Frozen D13.2-A Pure-LIBERO In-Domain Pool Size Sweep (`M={127, 255, 511}`, `K=16`)",
                "",
                "Identical held-out LIBERO validation queries (`480` clips = `120` Combo + `120` Chain Stage 1 + `120` Chain Transition + `120` Chain Stage 2, `3,840` active cells), pure-LIBERO donor pools matched to `176:80` Chain:Combo, averaged over 8 independent pool draws with strict `ep_donor != ep_query`:",
                "",
                "| Query Stratum | `M=127` `R²` / `GainNull` / `Compat` / `H` | `M=255` `R²` / `GainNull` / `Compat` / `H` | `M=511` `R²` / `GainNull` / `Compat` / `H` | `Δ(255−127)` `R²` / `Gain` / `Compat` / `SamePhase` |",
                "|---|---:|---:|---:|---:|",
            ])
            for sk, slbl in (
                ("all_queries", "**All Queries**"),
                ("combo", "Combo"),
                ("chain_stage1", "Chain Stage 1"),
                ("chain_transition", "**Chain Transition**"),
                ("chain_stage2", "Chain Stage 2"),
            ):
                m1 = d2a["by_pool_size"]["M_127"]["strata"][sk]
                m2 = d2a["by_pool_size"]["M_255"]["strata"][sk]
                m5 = d2a["by_pool_size"]["M_511"]["strata"][sk]
                dl = d2a["pool_size_deltas"]["255_minus_127"][sk]
                lines.append(
                    f"| {slbl} | {m1['r2']:.4f} / {m1['gain_vs_null']:+.4f} / {100*m1['topk_behav_compat_frac']:.1f}% / {m1['w_entropy']:.3f} | "
                    f"{m2['r2']:.4f} / {m2['gain_vs_null']:+.4f} / {100*m2['topk_behav_compat_frac']:.1f}% / {m2['w_entropy']:.3f} | "
                    f"{m5['r2']:.4f} / {m5['gain_vs_null']:+.4f} / {100*m5['topk_behav_compat_frac']:.1f}% / {m5['w_entropy']:.3f} | "
                    f"`{dl['delta_r2']:+.4f}` / `{dl['delta_gain_vs_null']:+.4f}` / `{100*dl['delta_topk_behav_compat']:+.1f}pp` / `{100*dl['delta_topk_same_phase']:+.1f}pp` |"
                )

        p03 = phase0.get("part03_chain_d13_2_a_vs_d3", {})
        if p03:
            ov = p03["overall_paired"]
            bs1 = p03["both_step1_decomp_A_vs_D3"]["pooled"]
            lines.extend([
                "",
                "### 2.3 D13.2-A vs D3 Goal Chain Diagnosis (Locating the `-8.20 pp` Gap)",
                "",
                f"- **Overall**: `D13.2-A = {ov['a_pct']:.2f}%` vs `D3 = {ov['b_pct']:.2f}%` (`Δ = {ov['diff_pp']:+.2f} pp`, 95% CI `{ov['ci95_pp']}`, McNemar `p={ov['mcnemar_p']:.6f}`; Default `{p03['default_paired']['diff_pp']:+.2f} pp`, Shifted `{p03['shifted_paired']['diff_pp']:+.2f} pp`).",
                f"- **Step-1 vs Step-2 Decomposition**: Step-1 Ever is nearly tied (`76.1%` vs `76.7%`, `Δ = {p03['step1_ever_paired']['pooled']['diff_pp']:+.2f} pp`, p={p03['step1_ever_paired']['pooled']['mcnemar_p']:.4f}), while on paired `both_step1` episodes (`N={bs1['both_s1']}`), `D13.2-A` drops **`{bs1['both_s1_paired']['diff_pp']:+.2f} pp`** (`{bs1['both_s1_paired']['a_pct']:.1f}%` vs `{bs1['both_s1_paired']['b_pct']:.1f}%`, 95% CI `{bs1['both_s1_paired']['ci95_pp']}`, p={bs1['both_s1_paired']['mcnemar_p']:.4f}), with selection bias accounting for `{bs1['selection_bias_pp']:+.2f} pp` of the raw `-10.23 pp` `S2|S1` difference.",
                f"- **Failure Transition (`D3=success -> D13.2-A=fail`, `N=212` lost vs `130` gained)**: `{p03['lost_episodes_D3succ_Afail']}` (net `s1_only_timeout` increases `+78`: `206 -> 284`).",
            ])
            ta = p03.get("timing_and_s1_timeout_decomp")
            if ta:
                td3, tda, pb, lost_to = ta["d3_cell_reuse"], ta["d13_2_a"], ta["paired_both_step1_timing"], ta["d3_success_but_d13_2_a_s1_timeout"]
                lines.extend([
                    "",
                    "**Instrumented Deterministic Replay — Step-1 Completion Time, Remaining Time & `s1_only_timeout` Decomposition (`N=1,000`):**",
                    "",
                    f"- Replay parity vs official CSV: `D3 = {td3['episode_match_vs_official_pct']:.2f}%` (`SR={td3['replay_sr_pct']:.2f}%`), `D13.2-A = {tda['episode_match_vs_official_pct']:.2f}%` (`SR={tda['replay_sr_pct']:.2f}%`).",
                    f"- **Step-1 completion time (`both_step1`, `N={pb['n_both_s1']}`)**: `D3 mean = {pb['d3_s1_step_mean']:.1f}` steps (`rem = {pb['d3_rem_step_mean']:.1f}`) vs `D13.2-A mean = {pb['d13_2_a_s1_step_mean']:.1f}` steps (`rem = {pb['d13_2_a_rem_step_mean']:.1f}`), `Δstep1(A−D3) = {pb['delta_s1_step_mean_A_minus_D3']:+.1f}` steps (median `{pb['delta_s1_step_median_A_minus_D3']:+.1f}`).",
                    f"- **`s1_only_timeout` physical sub-types**:",
                    f"  - `D3` (`N={td3['s1_to_count']}`): `{td3['s1_to_subtypes']}` (median post-S1 S2-obj disp `{td3['s1_to_post_s1_s2_obj_disp_med_m']:.3f}m`, rem `<180` steps: `{td3['s1_to_frac_rem_lt_180']:.1f}%`, rem `≥250` steps: `{td3['s1_to_frac_rem_ge_250']:.1f}%`).",
                    f"  - `D13.2-A` (`N={tda['s1_to_count']}`): `{tda['s1_to_subtypes']}` (median post-S1 S2-obj disp `{tda['s1_to_post_s1_s2_obj_disp_med_m']:.3f}m`, rem `<180` steps: `{tda['s1_to_frac_rem_lt_180']:.1f}%`, rem `≥250` steps: `{tda['s1_to_frac_rem_ge_250']:.1f}%`).",
                    f"  - **Specifically on episodes where D3 succeeded but D13.2-A hit `s1_only_timeout` (`N={lost_to['n']}`)**: D13.2-A mean Step-1 time `{lost_to['d13_2_a_s1_step_mean']}` (vs D3 `{lost_to['d3_s1_step_mean']}`), median remaining time `{lost_to['d13_2_a_rem_step_median']}` steps, sub-types: `{lost_to['subtypes']}`.",
                    "",
                    "| Remaining Time Bin after Step 1 | D3 `N` / `P(Step2\\|bin)` | D13.2-A `N` / `P(Step2\\|bin)` |",
                    "|---|---:|---:|",
                ])
                for bk, bv in ta["s2_sr_by_remaining_time_bin"].items():
                    s_d3 = f"{bv['d3_n']} / {bv['d3_s2_sr_pct']:.1f}%" if bv["d3_s2_sr_pct"] is not None else "0 / —"
                    s_a = f"{bv['d13_2_a_n']} / {bv['d13_2_a_s2_sr_pct']:.1f}%" if bv["d13_2_a_s2_sr_pct"] is not None else "0 / —"
                    lines.append(f"| `{bk}` | {s_d3} | {s_a} |")

    # Section 3: Phase 1 Training Health
    lines.extend(["", "---", "", "## 3. Phase 1: Split-Domain Full-Batch Pretraining Health"])
    if m_d13_3 and m_d13_3.get("history"):
        cfg = m_d13_3["config"]
        hf = m_d13_3["history"][-1]
        exp_f = m_d13_3["exposure_final"]
        cov_f = m_d13_3["coverage"]
        ga = hf["grad_audit"]
        fi_l = hf["val"]["full_indomain_reuse_m255"]["libero"]
        fi_d = hf["val"]["full_indomain_reuse_m255"]["droid"]
        lines.extend([
            "",
            f"- **Exposure & Coverage Parity**: `{exp_f['clips_libero']:,}` LIBERO clips (`{exp_f['clips_chain']:,}` Chain + `{exp_f['clips_combination']:,}` Combo = `{exp_f['equiv_epochs_libero']}` epochs, `{exp_f['libero_vs_d3_16k_ratio']:.4f}×` D3 16K) + `{exp_f['clips_droid']:,}` DROID clips (`{exp_f['equiv_epochs_droid']}` epochs) = `{exp_f['clips_libero']+exp_f['clips_droid']:,}` total clips (**exact match** to D13.2-A `8,192,000`). Unique episode coverage: Chain `{cov_f['libero']['chain']['unique_eps_coverage_pct']}%`, Combo `{cov_f['libero']['combination']['unique_eps_coverage_pct']}%`, DROID `{cov_f['droid']['unique_eps_coverage_pct']}%`.",
            f"- **State Restoration & Schedule Verification**: Restored `{cfg['stage1_restore_info']['restored_opt_params']}` AdamW states and `{cfg['stage1_restore_info']['restored_ema_params']}` EMA shadows from `stage1_4000.pt` (`E0 sha256={cfg['anchor_e0_sha256']}`, `LR0={cfg['initial_stage2_lr']:.6e}`, compound 2-step EMA asymptotic decay `{cfg['ema_decay_asymptotic_per_opt_step']}`, internal EMA `{cfg['internal_ema_decay_eff']}`). Anchor calibration `lambda_anchor = {hf['lambda_anchor_calib']}`.",
            f"- **Final Step (`s2=14,000`, `v=32,000`)**: `||g_L||={ga['grad_norm_total_libero']:.4f}`, `||g_D||={ga['grad_norm_total_droid']:.4f}` (ratio `{ga['grad_ratio_droid_over_libero']:.2f}`, `cos={ga['grad_cos_libero_droid']:+.3f}`); M=255 Val Reuse `R²`: LIBERO `{fi_l['soft_r2']:.4f}` (`Gain={fi_l['gain_null']:+.4f}`, `H={fi_l['w_entropy']:.3f}`, `effPool={fi_l['eff_donor_pool_frac']:.3f}`), DROID `{fi_d['soft_r2']:.4f}` (`Gain={fi_d['gain_null']:+.4f}`, `H={fi_d['w_entropy']:.3f}`).",
            "",
            "| Milestone (`s2` / `v_step`) | Val LAM (L / D) | `||g_D||/||g_L||` (`cos`) | Pooled `z_op` `std / EV / SV / aniso` | LIBERO M255 `R²` (`Gain`) | DROID M255 `R²` (`Gain`) | Active `cam0` (L / D) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for h in m_d13_3["history"]:
            if h["stage2_step"] in (1000, 2000, 4000, 6000, 8000, 10000, 12000, 14000):
                lv = h["val"]["lam_val"]
                g = h["grad_audit"]
                zo = h["val"]["pooled_z_op"]
                fl = h["val"]["full_indomain_reuse_m255"]["libero"]
                fd = h["val"]["full_indomain_reuse_m255"]["droid"]
                c0l = h["val"]["per_split"]["libero_chain"]["active_cell_dist"]["cam0_top8_frac"] * 100.0
                c0d = h["val"]["per_split"]["droid"]["active_cell_dist"]["cam0_top8_frac"] * 100.0
                lines.append(
                    f"| `{h['stage2_step']}` / `{h['virtual_step']}` | {lv['libero_lam_loss']:.3f} / {lv['droid_lam_loss']:.3f} | "
                    f"{g['grad_ratio_droid_over_libero']:.2f} ({g['grad_cos_libero_droid']:+.3f}) | "
                    f"{zo['std_mean']:.3f} / {zo['ev_erank_tok']:.1f} / {zo['sv_erank_tok']:.1f} / {zo['aniso']:.3f} | "
                    f"{fl['soft_r2']:.4f} ({fl['gain_null']:+.4f}) | {fd['soft_r2']:.4f} ({fd['gain_null']:+.4f}) | "
                    f"{c0l:.1f}% / {c0d:.1f}% |"
                )

    # Section 4: Phase 2 Frozen Representation Diagnostics
    lines.extend(["", "---", "", "## 4. Phase 2: Frozen Representation & Reuse Diagnostics"])
    focus_6 = ["d3_cell_reuse", "d13_2_lam", "d13_2_a", "d13_2_b", "d13_2_d", "d13_3"]

    if dual_health and dual_health.get("models"):
        lines.extend([
            "",
            "### 4.1 Dual-Domain Representation Health (Pre-Gate vs Post-Gate)",
            "",
            "| Model | LIBERO `z_op` Pre `EV/SV/aniso` | LIBERO `z_op` Post `EV/SV/aniso` | DROID `z_op` Pre `EV/SV/aniso` | DROID `z_op` Post `EV/SV/aniso` |",
            "|---|---:|---:|---:|---:|",
        ])
        for mk in focus_6:
            dm = dual_health["models"].get(mk)
            if not dm:
                continue
            lp0, lp1 = dm["libero_pooled"]["z_op_pre_gate"], dm["libero_pooled"]["z_op_post_gate"]
            dp0, dp1 = dm["droid_pooled"]["z_op_pre_gate"], dm["droid_pooled"]["z_op_post_gate"]
            lines.append(
                f"| **{resolve_model_artifacts(mk)['short']}** | "
                f"{lp0['ev_erank_tok']:.1f} / {lp0['sv_erank_tok']:.1f} / {lp0['aniso']:.3f} | "
                f"{lp1['ev_erank_tok']:.1f} / {lp1['sv_erank_tok']:.1f} / {lp1['aniso']:.3f} | "
                f"{dp0['ev_erank_tok']:.1f} / {dp0['sv_erank_tok']:.1f} / {dp0['aniso']:.3f} | "
                f"{dp1['ev_erank_tok']:.1f} / {dp1['sv_erank_tok']:.1f} / {dp1['aniso']:.3f} |"
            )

    if repr_all or samebg_diag:
        lines.extend([
            "",
            "### 4.2 LIBERO D6.1, D6.3 SwitchScore & Chain SameBG Stage Margin",
            "",
            "| Model | D6.1 `UT_all8` (Pre / Post) | D6.1 `BiB_dxy MAE` (Pre / Post) | D6.3 `SwitchScore` (Pre / Post) | **Chain SameBG Margin (Pre / Post)** | Chain `xPos mAP / R@1` (Post) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        sb_models = (samebg_diag or {}).get("models", {})
        for mk in focus_6:
            rm = repr_all.get(mk)
            sb = sb_models.get(mk)
            if not rm and not sb:
                continue
            if rm:
                u0 = rm["d61"]["pre_gate"]["z_op"]["unseen_task"]["ridge"]["all"]["macro_r2"]
                u1 = rm["d61"]["post_gate"]["z_op"]["unseen_task"]["ridge"]["all"]["macro_r2"]
                mae0 = rm["d61"]["pre_gate"]["z_op"]["unseen_task"]["ridge"]["bib"].get("per_target", {}).get("obj_goal_dxy_cm", {}).get("mae", float("nan"))
                mae1 = rm["d61"]["post_gate"]["z_op"]["unseen_task"]["ridge"]["bib"].get("per_target", {}).get("obj_goal_dxy_cm", {}).get("mae", float("nan"))
                sw0 = rm["d63"]["pre_gate"]["part2"]["z_op_cos"]["bal3_all"]["test_unseen10"].get("switch_score_w", float("nan"))
                sw1 = rm["d63"]["post_gate"]["part2"]["z_op_cos"]["bal3_all"]["test_unseen10"].get("switch_score_w", float("nan"))
                s_u, s_mae, s_sw = f"{u0:.4f} / {u1:.4f}", f"{mae0:.2f} / {mae1:.2f} cm", f"{sw0:.4f} / {sw1:.4f}"
            else:
                s_u = s_mae = s_sw = "—"
            if sb:
                m0 = sb["pre_gate"]["same_bg_stage_discriminability"]["stage_margin"]
                m1 = sb["post_gate"]["same_bg_stage_discriminability"]["stage_margin"]
                xp = sb["post_gate"]["cross_position_retrieval"]
                s_sb = f"{m0:.4f} / **{m1:.4f}**"
                s_xp = f"{xp['xPos_mAP_pct']:.2f}% / {xp['xPos_R1_pct']:.2f}%"
            else:
                s_sb = s_xp = "—"
            lines.append(f"| **{resolve_model_artifacts(mk)['short']}** | {s_u} | {s_mae} | {s_sw} | {s_sb} | {s_xp} |")

    if pool_sweep and pool_sweep.get("models"):
        lines.extend([
            "",
            "### 4.3 Post-Training Pool-Size Compatibility & Predictive Gain (`M=255` Native vs `M=127`)",
            "",
            "| Model | All Queries `M=255` `R² / Gain / Compat / SamePhase` | Combo `M=255` `R² / Compat` | Chain S1 `M=255` `R² / Compat` | **Chain Trans `M=255` `R² / Gain / Compat / SamePhase`** | Chain S2 `M=255` `R² / Compat` |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for mk in ("d3_cell_reuse", "d13_2_a", "d13_3"):
            pm = pool_sweep["models"].get(mk)
            if not pm:
                continue
            st = pm["by_pool_size"]["M_255"]["strata"]
            a, co, s1, tr, s2 = st["all_queries"], st["combo"], st["chain_stage1"], st["chain_transition"], st["chain_stage2"]
            lines.append(
                f"| **{resolve_model_artifacts(mk)['short']}** | "
                f"{a['r2']:.4f} / {a['gain_vs_null']:+.4f} / {100*a['topk_behav_compat_frac']:.1f}% / {100*a['topk_same_phase_frac']:.1f}% | "
                f"{co['r2']:.4f} / {100*co['topk_behav_compat_frac']:.1f}% | "
                f"{s1['r2']:.4f} / {100*s1['topk_behav_compat_frac']:.1f}% | "
                f"**{tr['r2']:.4f} / {tr['gain_vs_null']:+.4f} / {100*tr['topk_behav_compat_frac']:.1f}% / {100*tr['topk_same_phase_frac']:.1f}%** | "
                f"{s2['r2']:.4f} / {100*s2['topk_behav_compat_frac']:.1f}% |"
            )

    if rlx_all:
        lines.extend([
            "",
            "### 4.4 RoboLab Static Object/Target, Stage, Motion & Cross-Domain Retrieval Probes",
            "",
            "| Model | RL `z_op` `EV/SV` | Full Obj-CF / Tgt-CF | `z_op` Obj-CF / Tgt-CF | Stage F1 (Full/`z_op`) | Motion `all12 R²` (Full/`z_op`) | XDom Stage `L→R / R→L` | XDom `vz` Corr `L→R / R→L` | DROID ZW `R@1 / R@5` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for mk in focus_6:
            xm = rlx_all.get(mk)
            if not xm:
                continue
            rg = xm["robolab_geom_z_op"]
            pf, po = xm["robolab_probes"]["full"], xm["robolab_probes"]["z_op"]
            xr, xv = xm["cross_domain_behavior_retrieval"], xm["droid_cross_view"]["zero_wrist_L0_vs_R0"]
            lines.append(
                f"| **{resolve_model_artifacts(mk)['short']}** | {rg['ev_erank_tok']:.1f} / {rg['sv_erank_tok']:.1f} | "
                f"{pf['same_scene_obj_cf_acc_pct']:.1f}% / {pf['same_scene_tgt_cf_acc_pct']:.1f}% | "
                f"{po['same_scene_obj_cf_acc_pct']:.1f}% / {po['same_scene_tgt_cf_acc_pct']:.1f}% | "
                f"{pf['stage_macro_f1']:.3f} / {po['stage_macro_f1']:.3f} | "
                f"{pf['motion_all12_r2']:.3f} / {po['motion_all12_r2']:.3f} | "
                f"{xr['libero_to_robolab_stage_top1_pct']:.1f}% / {xr['robolab_to_libero_stage_top1_pct']:.1f}% | "
                f"{xr['libero_to_robolab_vz_corr']:+.3f} / {xr['robolab_to_libero_vz_corr']:+.3f} | "
                f"{xv['r1_pct']:.2f}% / {xv['r5_pct']:.2f}% |"
            )

    # Section 5: Detailed Downstream Per-Task & Goal Chain `both_step1` Analysis
    lines.extend(["", "---", "", "## 5. Detailed Downstream Closed-Loop Breakdown"])
    if both_s1_map:
        lines.extend([
            "",
            "### 5.1 LIBERO Goal Chain Paired `both_step1` Decomposition (Step 1 vs Step 2 Transition)",
            "",
            "| Contrast (`A − B`) | Overall `ΔSR` (`p`) | Step-1 `ΔS1` (`p`) | `both_step1` `N` | Only-A S1 / Only-B S1 | `both_step1` `A / B` (`ΔStep2`, 95% CI, McNemar `p`) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for cname in ("D13_3_minus_A", "D13_3_minus_D3", "D13_3_minus_D", "D13_3_minus_LAM", "A_minus_D3"):
            dc = both_s1_map.get(cname)
            ov = _c("chain", cname)
            if not dc or not ov:
                continue
            bp = dc["both_s1_paired"]
            sp = dc["step1_paired"]
            lines.append(
                f"| **{dc['desc']}** | `{ov['diff_pp']:+.2f} pp` (p={ov['mcnemar_p']:.4f}) | "
                f"`{sp['diff_pp']:+.2f} pp` (p={sp['mcnemar_p']:.4f}) | {dc['both_s1']} | "
                f"{dc['b_only_s1']} / {dc['a_only_s1']} | "
                f"{bp['a_pct']:.1f}% / {bp['b_pct']:.1f}% (`{bp['diff_pp']:+.2f} pp`, `{bp['ci95_pp']}`, p={bp['mcnemar_p']:.4f}) |"
            )

    if timing_3way:
        lines.extend([
            "",
            "**Goal Chain 3-Way Instrumented Timing & `s1_only_timeout` Comparison (`D3` vs `D13.2-A` vs `D13.3`):**",
            "",
            "| Model | Step-1 Mean / Med Step | Rem Time Mean | `s1_only_timeout` `N` | `s1_only_timeout` Subtypes |",
            "|---|---:|---:|---:|---|",
        ])
        for mk in ("d3_cell_reuse", "d13_2_a", "d13_3"):
            tv = timing_3way[mk]
            lines.append(
                f"| **{resolve_model_artifacts(mk)['short']}** | {tv['s1_step_mean']:.1f} / {tv['s1_step_med']:.1f} | "
                f"{tv['rem_step_mean']:.1f} | {tv['s1_to_n']} | `{tv['s1_to_subtypes']}` |"
            )

    # Per-task tables for Chain, Combo, RoboLab
    if "d13_3" in lib_clean["chain"]:
        lines.extend([
            "",
            "### 5.2 Per-Task LIBERO Goal Chain (`N=100/task`, Def+Shf)",
            "",
            "| Chain Task | D3-Reuse | D13.2-A | D13.2-D | **D13.3** | `D13.3 − A` | `D13.3 − D3` |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for t in sorted(lib_clean["chain"]["d13_3"]["per_task"].keys()):
            v_d3 = lib_clean["chain"]["d3_cell_reuse"]["per_task"][t]["sr_pct"]
            v_a = lib_clean["chain"]["d13_2_a"]["per_task"][t]["sr_pct"]
            v_d = lib_clean["chain"]["d13_2_d"]["per_task"][t]["sr_pct"]
            v_33 = lib_clean["chain"]["d13_3"]["per_task"][t]["sr_pct"]
            lines.append(
                f"| `{t}` | {v_d3:.1f}% | {v_a:.1f}% | {v_d:.1f}% | **{v_33:.1f}%** | `{v_33 - v_a:+.1f} pp` | `{v_33 - v_d3:+.1f} pp` |"
            )

    if "d13_3" in lib_clean["combination"]:
        lines.extend([
            "",
            "### 5.3 Per-Task LIBERO Combination Unseen-10 (`N=100/task`, Def+Shf)",
            "",
            "| Combination Task | BiB | D3-Reuse | D13.2-A | D13.2-D | **D13.3** | `D13.3 − A` | `D13.3 − D3` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for t in sorted(lib_clean["combination"]["d13_3"]["per_task"].keys()):
            pt33 = lib_clean["combination"]["d13_3"]["per_task"][t]
            v_d3 = lib_clean["combination"]["d3_cell_reuse"]["per_task"][t]["sr_pct"]
            v_a = lib_clean["combination"]["d13_2_a"]["per_task"][t]["sr_pct"]
            v_d = lib_clean["combination"]["d13_2_d"]["per_task"][t]["sr_pct"]
            v_33 = pt33["sr_pct"]
            lines.append(
                f"| `{t}` | {'Yes' if pt33['is_bib'] else 'No'} | {v_d3:.1f}% | {v_a:.1f}% | {v_d:.1f}% | **{v_33:.1f}%** | `{v_33 - v_a:+.1f} pp` | `{v_33 - v_d3:+.1f} pp` |"
            )

    if "d13_3" in rl_clean:
        lines.extend([
            "",
            "### 5.4 Per-Task RoboLab Pooled Sim (`N=48/task`) / Real→Sim (`N=16/task`) on Isaac Sim `6.0.1.0`",
            "",
            "| RoboLab Task | D3-Reuse | D13.2-A | D13.2-D | **D13.3** | `D13.3 − A` (Sim) | `D13.3 − D3` (Sim) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for t in sorted(rl_clean["d13_3"]["per_task"].keys()):
            p_d3 = rl_clean["d3_cell_reuse"]["per_task"][t]
            p_a = rl_clean["d13_2_a"]["per_task"][t]
            p_d = rl_clean["d13_2_d"]["per_task"][t]
            p_33 = rl_clean["d13_3"]["per_task"][t]
            lines.append(
                f"| `{t}` | {p_d3['pooled_sr_pct']:.1f}% / {p_d3['real_sr_pct']:.1f}% | "
                f"{p_a['pooled_sr_pct']:.1f}% / {p_a['real_sr_pct']:.1f}% | "
                f"{p_d['pooled_sr_pct']:.1f}% / {p_d['real_sr_pct']:.1f}% | "
                f"**{p_33['pooled_sr_pct']:.1f}% / {p_33['real_sr_pct']:.1f}%** | "
                f"`{p_33['pooled_sr_pct'] - p_a['pooled_sr_pct']:+.1f} pp` | `{p_33['pooled_sr_pct'] - p_d3['pooled_sr_pct']:+.1f} pp` |"
            )

    # Section 6: Direct Answers to the 4 Research Questions & Methodological Disclosure
    co_33 = lib_clean["combination"].get("d13_3", {}).get("sr_pct")
    ch_33 = lib_clean["chain"].get("d13_3", {}).get("sr_pct")
    rs_33 = rl_clean.get("d13_3", {}).get("pooled_sr_pct")
    rr_33 = rl_clean.get("d13_3", {}).get("real_demo_sr_pct")
    m3_33 = macro_map["d13_3"]["macro_3sim_pct"]
    m3_d3 = macro_map["d3_cell_reuse"]["macro_3sim_pct"]
    m3_a = macro_map["d13_2_a"]["macro_3sim_pct"]
    m2_33 = macro_map["d13_3"]["macro_2env_bal_pct"]
    m2_d3 = macro_map["d3_cell_reuse"]["macro_2env_bal_pct"]

    c_ch_a = _c("chain", "D13_3_minus_A")
    c_ch_d3 = _c("chain", "D13_3_minus_D3")
    c_co_a = _c("combination", "D13_3_minus_A")
    c_co_d3 = _c("combination", "D13_3_minus_D3")
    c_rl_a = _c("robolab_sim", "D13_3_minus_A")
    c_rl_d3 = _c("robolab_sim", "D13_3_minus_D3")
    mc_d3 = macro_contrasts.get("D13_3_minus_D3")
    mc_a = macro_contrasts.get("D13_3_minus_A")
    bs1_33_a = both_s1_map.get("D13_3_minus_A")

    lines.extend([
        "",
        "---",
        "",
        "## 6. Direct Answers to the Four Research Questions",
        "",
        "### Q1. 恢复完整同域供体池及分域批统计后，Chain 能否恢复至 50%–53%？",
        f"- **实测结果**：`D13.3` 在 LIBERO Goal Chain (`N=1,000`) 上达到 **`{ch_33:.2f}%`**（Default `{lib_clean['chain']['d13_3']['default_sr_pct']:.2f}%` / Shifted `{lib_clean['chain']['d13_3']['shifted_sr_pct']:.2f}%`），相对 `D13.2-A` (`44.50%`) 变化 **`{c_ch_a['diff_pp']:+.2f} pp`**（95% CI `{c_ch_a['ci95_pp']}`, McNemar `p={c_ch_a['mcnemar_p']:.4f}`），相对单域 `D3-CellReuse` (`52.70%`) 差值 **`{c_ch_d3['diff_pp']:+.2f} pp`**（95% CI `{c_ch_d3['ci95_pp']}`, `p={c_ch_d3['mcnemar_p']:.4f}`）。",
        f"- **目标达成判断**：{'已进入 50%–53% 目标区间' if (ch_33 is not None and ch_33 >= 50.0) else ('显著回升但尚未达到 50% 目标区间' if (ch_33 is not None and c_ch_a['diff_pp'] > 2.0) else '未恢复至 50%–53% 区间')}。",
        "",
        "### Q2. 是否保留 Combo 约 44%、RoboLab Sim 约 47% 的表现？",
        f"- **LIBERO Combination (`N=1,000`)**：`D13.3` 达到 **`{co_33:.2f}%`**（Default `{lib_clean['combination']['d13_3']['default_sr_pct']:.2f}%` / Shifted `{lib_clean['combination']['d13_3']['shifted_sr_pct']:.2f}%`），相对 `D13.2-A` (`44.00%`) `{c_co_a['diff_pp']:+.2f} pp`（`p={c_co_a['mcnemar_p']:.4f}`），相对 `D3-CellReuse` (`44.60%`) `{c_co_d3['diff_pp']:+.2f} pp`（`p={c_co_d3['mcnemar_p']:.4f}`）。",
        f"- **RoboLab Sim (`N=480`, Isaac Sim 6.0.1)**：`D13.3` 达到 **`{rs_33:.2f}%`**（Default `{rl_clean['d13_3']['default_sr_pct']:.2f}%` / Shifted `{rl_clean['d13_3']['shifted_sr_pct']:.2f}%`），相对 `D13.2-A` (`47.50%`) `{c_rl_a['diff_pp']:+.2f} pp`（`p={c_rl_a['mcnemar_p']:.4f}`），相对 `D3-CellReuse` (`42.71%`) `{c_rl_d3['diff_pp']:+.2f} pp`（`p={c_rl_d3['mcnemar_p']:.4f}`）；补充 RoboLab Real→Sim (`N=160`) 为 **`{rr_33:.2f}%`**。",
        "",
        "### Q3. Chain 改善来自第一阶段还是第二阶段转换？",
        f"- 相对 `D13.2-A`：Step-1 Ever 变化 **`{bs1_33_a['step1_paired']['diff_pp']:+.2f} pp`**（`{bs1_33_a['step1_paired']['a_pct']:.1f}%` vs `{bs1_33_a['step1_paired']['b_pct']:.1f}%`, `p={bs1_33_a['step1_paired']['mcnemar_p']:.4f}`）；在配对 `both_step1` (`N={bs1_33_a['both_s1']}`) 上，条件 Step-2 完成率变化 **`{bs1_33_a['both_s1_paired']['diff_pp']:+.2f} pp`**（`{bs1_33_a['both_s1_paired']['a_pct']:.1f}%` vs `{bs1_33_a['both_s1_paired']['b_pct']:.1f}%`, 95% CI `{bs1_33_a['both_s1_paired']['ci95_pp']}`, McNemar `p={bs1_33_a['both_s1_paired']['mcnemar_p']:.4f}`）；`step1_only_timeout` 由 `284` 变为 `{lib_clean['chain']['d13_3']['s1_to']}`，`grasped_no_subgoal` 由 `231` 变为 `{lib_clean['chain']['d13_3']['grasp_no_sg']}`。",
        "",
        "### Q4. 单一多源 Encoder 是否在跨环境宏平均上超过单域 D3？",
        f"- **3-Sim 跨环境宏平均 `(Combo + Chain + RoboLab Sim) / 3`**：`D13.3 = {m3_33:.2f}%` vs `D3-CellReuse = {m3_d3:.2f}%`（`Δ = {mc_d3['diff_pp']:+.2f} pp`, Bootstrap 95% CI `{mc_d3['ci95_pp']}`, `p={mc_d3['boot_p']:.4f}`），相对 `D13.2-A` (`{m3_a:.2f}%`) `Δ = {mc_a['diff_pp']:+.2f} pp`（95% CI `{mc_a['ci95_pp']}`, `p={mc_a['boot_p']:.4f}`）。",
        f"- **2-Env 均衡宏平均 `0.5 * Mean(LIBERO Combo, Chain) + 0.5 * RoboLab Sim`**：`D13.3 = {m2_33:.2f}%` vs `D3-CellReuse = {m2_d3:.2f}%`（`Δ = {m2_33 - m2_d3:+.2f} pp`）；含 Real→Sim 的 4-Bench 宏平均：`D13.3 = {macro_map['d13_3']['macro_4bench_pct']:.2f}%` vs `D3-CellReuse = {macro_map['d3_cell_reuse']['macro_4bench_pct']:.2f}%`。",
        "",
        "---",
        "",
        "## 7. Methodological Disclosure & Limitations",
        "",
        "1. **Multi-Factor Bundling (No Over-Causal Attribution)**: Relative to `D13.2-A`, `D13.3` simultaneously modifies three coupled variables while holding total clip exposure strictly constant (`8.192M` clips): (a) **In-domain CellReuse candidate pool size** (`M = 127 -> 255` clips = `1,016 -> 2,040` active cells per domain), (b) **Per-domain batch statistics isolation** across `L_lam` (InfoNCE negatives, `ds_rms`, `dz_rms`, VICReg), `L_reg` (VICReg), and `detrend_2d_spatial_position`, and (c) **Optimizer update count & effective batch size** (`28,000` updates @ `B=256` -> `14,000` updates @ effective `B=512`, mapped via `virtual_step = 4000 + 2 * stage2_step` with exposure-matched compound EMA decay). Because all three factors change together in this single-variant study, observed differences between `D13.3` and `D13.2-A` reflect the **combined effect** of the split-domain full-pool protocol rather than isolated causal effects of any single factor.",
        "2. **Single-Seed Caveat**: All pretraining and downstream policies use `seed=42` per protocol; reported Bootstrap CIs and McNemar/permutation tests quantify episode/cluster evaluation uncertainty conditional on the trained weights.",
        "3. **Artifact Isolation**: All Phase 0 diagnostics, D13.3 checkpoints, representation probes, closed-loop rollouts, CSV tables (`outputs/tables/table1..table8.csv`), JSON summary (`outputs/d13_3_summary.json`), and figures (`outputs/figures/fig1..fig4.png`) are isolated under `exp_d/d13_3/` without modifying any historical experiment.",
        "",
    ])

    (D13_3_ROOT / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(f"[D13.3 Report] Generated REPORT.md, d13_3_summary.json, 8 CSV tables, and {len(figs)} figures!", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()
    aggregate_and_report(seed=args.seed)


if __name__ == "__main__":
    main()
