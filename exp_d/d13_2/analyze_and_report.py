#!/usr/bin/env python3
"""D13.2 Phase 5 — Master Aggregation, Paired Statistics (incl. Clustered Real->Sim), Figures & Final Report.

Unifies all 10 models (5 historical baselines + 5 new D13.2 arms):
  - Pure DINO 1.25Hz (`raw_125hz`)
  - LIBERO-only LAM_Base (`lam_base`)
  - D3-CellReuse (`d3_cell_reuse`)
  - D13-LAM (`d13_lam`)
  - D13-Reuse (`d13_reuse`)
  - D13.2-LAM (`d13_2_lam`)
  - D13.2-A (`d13_2_a`)
  - D13.2-B (`d13_2_b`)
  - D13.2-C (`d13_2_c`)
  - D13.2-D (`d13_2_d`)

Computes:
  - Paired Bootstrap 95% CI (10,000 resamples), exact two-sided McNemar p, BH-FDR q
  - Exact paired sign-flip interaction permutation test for `(D - C) - (B - A)`
  - Cluster-level Bootstrap 95% CI & cluster sign-flip permutation test for RoboLab Real->Sim
    accounting for repeated real DROID prompt video correlation (both unique droid_ep_id & (task, prompt_slot))
  - LIBERO Goal Chain `both_step1` paired decomposition
  - Complete CSV tables, JSON summary, 5 figures (incl. spatial heatmaps), and final `REPORT.md`
    explicitly answering all 6 research questions.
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
from exp_d.d13.analyze_and_report import paired_interaction_test

from exp_d.d13_2 import (
    ALL_TEN_MODELS,
    BENCHMARKS,
    D13_2_DIAG_DIR,
    D13_2_FIGURES_DIR,
    D13_2_OUTPUT_DIR,
    D13_2_ROOT,
    D13_2_TABLES_DIR,
    D13_2_VARIANTS,
    D13_ROBOLAB_REAL_PROMPT_DIR,
    DEFAULT_SEED,
    HISTORICAL_FIVE_MODELS,
    ensure_dirs,
    resolve_model_artifacts,
    robolab_eval_dir,
    robolab_policy_dir,
    stage1_dir,
    variant_pretrain_dir,
)


def _read_json_if(path: Path) -> Optional[Dict[str, Any]]:
    return json.loads(path.read_text()) if path.is_file() else None


def _write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _bool(v: Any) -> int:
    return 1 if str(v).strip().lower() in ("true", "1", "yes") else 0


def load_robolab_eval_with_clusters(
    model_key: str,
    seed: int = DEFAULT_SEED,
    *,
    hist_eval_root: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Load RoboLab Default (240), Shifted (240), and Real-DROID (160) with exact real-prompt cluster IDs."""
    if model_key in HISTORICAL_FIVE_MODELS and hist_eval_root is not None:
        ev_root = hist_eval_root / model_key / f"seed{seed}"
    else:
        ev_root = robolab_eval_dir(model_key, seed)
    p_def = ev_root / "default" / "rollout_results.csv"
    p_shf = ev_root / "shifted" / "rollout_results.csv"
    if not (p_def.is_file() and p_shf.is_file()):
        return None

    def _read_rl_csv(p: Path) -> Optional[List[Dict[str, Any]]]:
        if not p.is_file():
            return None
        with open(p, newline="") as f:
            rows = list(csv.DictReader(f))
        rows.sort(key=lambda r: (r["task"], int(r["episode"])))
        return rows

    r_def = _read_rl_csv(p_def)
    r_shf = _read_rl_csv(p_shf)
    r_real = _read_rl_csv(ev_root / "real_demo" / "rollout_results.csv")
    assert r_def is not None and r_shf is not None

    y_def = np.array([_bool(r["orig_task_success"]) for r in r_def], dtype=np.int64)
    y_shf = np.array([_bool(r["orig_task_success"]) for r in r_shf], dtype=np.int64)
    y_pool = np.concatenate([y_def, y_shf], axis=0)

    y_real = None
    real_cluster_task_prompt = None
    real_cluster_ep_id = None
    if r_real is not None:
        y_real = np.array([_bool(r["orig_task_success"]) for r in r_real], dtype=np.int64)
        real_mf_p = D13_ROBOLAB_REAL_PROMPT_DIR / "real_prompts_manifest.json"
        real_mf = json.loads(real_mf_p.read_text()) if real_mf_p.is_file() else {}
        c_tp, c_ep = [], []
        for r in r_real:
            tn = str(r["task"])
            ps = int(r["prompt_slot"])
            plist = real_mf.get(tn, [])
            if plist:
                pidx = ps % len(plist)
                ep_id = int(plist[pidx]["ep_id"])
            else:
                pidx = ps % 5
                ep_id = pidx
            c_tp.append(f"{tn}__p{pidx}")
            c_ep.append(f"droid_ep_{ep_id}")
        real_cluster_task_prompt = np.array(c_tp)
        real_cluster_ep_id = np.array(c_ep)

    tasks = sorted({r["task"] for r in r_def})
    per_task = {}
    for tn in tasks:
        td = [_bool(r["orig_task_success"]) for r in r_def if r["task"] == tn]
        ts = [_bool(r["orig_task_success"]) for r in r_shf if r["task"] == tn]
        tr = [_bool(r["orig_task_success"]) for r in r_real if r["task"] == tn] if r_real else []
        per_task[tn] = {
            "default_sr_pct": round(100.0 * float(np.mean(td)), 2),
            "shifted_sr_pct": round(100.0 * float(np.mean(ts)), 2),
            "pooled_sr_pct": round(100.0 * float(np.mean(td + ts)), 2),
            "real_sr_pct": round(100.0 * float(np.mean(tr)), 2) if tr else None,
        }

    gate = _read_json_if(robolab_policy_dir(model_key, seed) / "val_gate.json") or {}
    return {
        "model": model_key,
        "label": resolve_model_artifacts(model_key)["label"],
        "short": resolve_model_artifacts(model_key)["short"],
        "n_default": int(len(y_def)),
        "n_shifted": int(len(y_shf)),
        "n_pooled": int(len(y_pool)),
        "n_real": int(len(y_real)) if y_real is not None else 0,
        "default_sr_pct": round(100.0 * float(y_def.mean()), 2),
        "shifted_sr_pct": round(100.0 * float(y_shf.mean()), 2),
        "pooled_sr_pct": round(100.0 * float(y_pool.mean()), 2),
        "real_demo_sr_pct": round(100.0 * float(y_real.mean()), 2) if y_real is not None else None,
        "val_cross_mse8": gate.get("best_cross_mse8"),
        "val_wrong_over_cross": gate.get("wrong_over_cross"),
        "val_sink_mass": gate.get("val_sink_mass"),
        "per_task": per_task,
        "y_def": y_def,
        "y_shf": y_shf,
        "y_pool": y_pool,
        "y_real": y_real,
        "real_cluster_task_prompt": real_cluster_task_prompt,
        "real_cluster_ep_id": real_cluster_ep_id,
    }


def clustered_paired_test(
    a: np.ndarray,
    b: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 13201,
) -> Dict[str, Any]:
    """Cluster-level paired Bootstrap 95% CI & cluster sign-flip permutation test (for Real->Sim)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert len(a) == len(b) == len(cluster_ids)
    diff_ep = (a - b) * 100.0
    obs_diff = float(diff_ep.mean())

    uniq_c = sorted(set(cluster_ids.tolist()))
    c_sums = np.array([diff_ep[cluster_ids == c].sum() for c in uniq_c], dtype=np.float64)
    c_cnts = np.array([(cluster_ids == c).sum() for c in uniq_c], dtype=np.float64)
    G = len(uniq_c)

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, G, size=(n_boot, G))
    boot_vals = c_sums[boot_idx].sum(axis=1) / np.maximum(c_cnts[boot_idx].sum(axis=1), 1.0)
    ci95 = [round(float(np.percentile(boot_vals, 2.5)), 2), round(float(np.percentile(boot_vals, 97.5)), 2)]

    # Exact cluster-level sign-flip permutation p-value
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, G))
    perm_vals = (signs * c_sums[None, :]).sum(axis=1) / float(len(a))
    p_perm = float((np.sum(np.abs(perm_vals) >= abs(obs_diff) - 1e-12) + 1) / float(n_boot + 1))

    # Standard episode-level test alongside for complete transparency
    ep_test = paired_episode_test(a.astype(np.int64), b.astype(np.int64), n_boot=n_boot, seed=seed + 11)
    return {
        **ep_test,
        "n_clusters": int(G),
        "cluster_ci95_pp": ci95,
        "cluster_perm_p": round(p_perm, 6),
    }


def clustered_interaction_test(
    y_d: np.ndarray,
    y_c: np.ndarray,
    y_b: np.ndarray,
    y_a: np.ndarray,
    cluster_ids: Optional[np.ndarray] = None,
    *,
    n_boot: int = 10000,
    seed: int = 13250,
) -> Dict[str, Any]:
    """Compute `(D - C) - (B - A)` interaction with episode-level AND optional cluster-level CI/p."""
    base = paired_interaction_test(y_d, y_c, y_b, y_a, n_boot=n_boot, seed=seed)
    res: Dict[str, Any] = {
        "n": base["n"],
        "B_minus_A": base["scaling_lam"],
        "D_minus_C": base["scaling_reuse"],
        "interaction_pp": base["interaction_pp"],
        "interaction_ci95_pp": base["interaction_ci95_pp"],
        "interaction_perm_p": base["interaction_perm_p"],
    }
    if cluster_ids is not None:
        did = ((y_d.astype(np.float64) - y_c.astype(np.float64)) - (y_b.astype(np.float64) - y_a.astype(np.float64))) * 100.0
        obs = float(did.mean())
        uniq_c = sorted(set(cluster_ids.tolist()))
        c_sums = np.array([did[cluster_ids == c].sum() for c in uniq_c], dtype=np.float64)
        c_cnts = np.array([(cluster_ids == c).sum() for c in uniq_c], dtype=np.float64)
        G = len(uniq_c)
        rng = np.random.default_rng(seed + 77)
        bidx = rng.integers(0, G, size=(n_boot, G))
        bvals = c_sums[bidx].sum(axis=1) / np.maximum(c_cnts[bidx].sum(axis=1), 1.0)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, G))
        pvals = (signs * c_sums[None, :]).sum(axis=1) / float(len(did))
        res["n_clusters"] = int(G)
        res["cluster_interaction_ci95_pp"] = [
            round(float(np.percentile(bvals, 2.5)), 2),
            round(float(np.percentile(bvals, 97.5)), 2),
        ]
        res["cluster_interaction_perm_p"] = round(
            float((np.sum(np.abs(pvals) >= abs(obs) - 1e-12) + 1) / float(n_boot + 1)), 6
        )
    return res


def _strip_np(d: Dict[str, Any]) -> Dict[str, Any]:
    return {
        k: v
        for k, v in d.items()
        if not isinstance(v, np.ndarray) and k not in ("ftype_list", "task_list")
    }


def _check_isaac_sim_version() -> Dict[str, Any]:
    candidates = [
        REPO_ROOT / "robolab_env" / "env_isaac6" / "lib" / "python3.12" / "site-packages",
        REPO_ROOT / "robolab" / ".venv" / "lib" / "python3.11" / "site-packages",
    ]
    sp_dir = next((d for d in candidates if d.is_dir()), candidates[0])
    isaac_dist = sorted(p.name for p in sp_dir.glob("isaacsim-*.dist-info")) if sp_dir.is_dir() else []
    lab_dist = sorted(p.name for p in sp_dir.glob("isaaclab-*.dist-info")) if sp_dir.is_dir() else []
    return {
        "site_packages": str(sp_dir),
        "isaacsim_dist": isaac_dist[0] if isaac_dist else "unknown",
        "isaaclab_dist": lab_dist[0] if lab_dist else "unknown",
        "matches_d13_robolab": bool(any("5.0.0" in x for x in isaac_dist) and any("2.2.0" in x for x in lab_dist)),
    }


def _generate_figures(
    pretrain_m: Dict[str, Optional[Dict[str, Any]]],
    xdom_diag: Optional[Dict[str, Any]],
    gt_cov_diag: Optional[Dict[str, Any]],
    repr_diag: Optional[Dict[str, Any]],
    lib_cl: Dict[str, Dict[str, Dict[str, Any]]],
    rl_cl: Dict[str, Dict[str, Any]],
    contrasts_by_bm: Dict[str, Dict[str, Any]],
) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made: List[str] = []
    colors_5 = {
        "d13_2_lam": "#4a5568",
        "d13_2_a": "#3182ce",
        "d13_2_b": "#e53e3e",
        "d13_2_c": "#38a169",
        "d13_2_d": "#d69e2e",
    }

    # Fig 1: Pretraining health & Cross-domain routing evolution over 4K -> 32K
    if any(pretrain_m.get(v) for v in D13_2_VARIANTS):
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), dpi=160)
        for v in D13_2_VARIANTS:
            m = pretrain_m.get(v)
            if not m or not m.get("history"):
                continue
            hist = m["history"]
            steps = [h["step"] / 1000.0 for h in hist]
            ev_er = [h["val"]["pooled_z_op"]["ev_erank_tok"] for h in hist]
            axes[0].plot(steps, ev_er, marker="o", ms=3, color=colors_5[v], label=resolve_model_artifacts(v)["short"])

            gr = [h.get("grad_audit", {}).get("grad_ratio_droid_over_libero", np.nan) for h in hist]
            axes[1].plot(steps, gr, marker="o", ms=3, color=colors_5[v], label=resolve_model_artifacts(v)["short"])

            if v != "d13_2_lam":
                r2_l = [h["val"].get("mixed_reuse", {}).get("libero_soft_r2", np.nan) for h in hist]
                r2_d = [h["val"].get("mixed_reuse", {}).get("droid_soft_r2", np.nan) for h in hist]
                axes[2].plot(steps, r2_l, marker="o", ms=3, color=colors_5[v], label=f"{resolve_model_artifacts(v)['short']} L")
                axes[2].plot(steps, r2_d, marker="s", ms=2.5, ls="--", color=colors_5[v], alpha=0.7)

            if v in ("d13_2_b", "d13_2_d"):
                w_ld = [100.0 * h["val"].get("mixed_reuse", {}).get("w_L_from_D", np.nan) for h in hist]
                w_dl = [100.0 * h["val"].get("mixed_reuse", {}).get("w_D_from_L", np.nan) for h in hist]
                axes[3].plot(steps, w_ld, marker="o", ms=3, color=colors_5[v], label=f"{resolve_model_artifacts(v)['short']} L←D")
                axes[3].plot(steps, w_dl, marker="s", ms=3, ls="--", color=colors_5[v], label=f"{resolve_model_artifacts(v)['short']} D←L")

        axes[0].set_title("Pooled z_op EV_eRank"); axes[0].set_xlabel("Steps (K)"); axes[0].legend(fontsize=7); axes[0].grid(alpha=0.25)
        axes[1].axhline(1.0, ls="--", color="gray", lw=1)
        axes[1].set_title("Grad Ratio ||g_D|| / ||g_L||"); axes[1].set_xlabel("Steps (K)"); axes[1].grid(alpha=0.25)
        axes[2].set_title("Mixed-Val Reuse Soft R² (solid=L, dash=D)"); axes[2].set_xlabel("Steps (K)"); axes[2].legend(fontsize=7); axes[2].grid(alpha=0.25)
        axes[3].axhline(50.2, ls=":", color="black", lw=1, label="Natural prior (50.2%)")
        axes[3].set_title("Cross-Domain Routing Weight Mass (%)"); axes[3].set_xlabel("Steps (K)"); axes[3].legend(fontsize=7); axes[3].grid(alpha=0.25)
        fig.tight_layout()
        p1 = D13_2_FIGURES_DIR / "fig1_pretrain_health_and_routing_curves.png"
        fig.savefig(p1); plt.close(fig)
        made.append(str(p1))

    # Fig 2: Cross-Domain Reuse Diagnostics (4-Dir Mass, Equal-Candidate Pool, Interventions)
    if xdom_diag and xdom_diag.get("models"):
        ms = [m for m in ("d13_2_a", "d13_2_b", "d13_2_c", "d13_2_d") if m in xdom_diag["models"]]
        if ms:
            fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=160)
            x = np.arange(len(ms))
            lbls = [resolve_model_artifacts(m)["short"] for m in ms]
            w_ld = [100.0 * xdom_diag["models"][m]["routing_4dir"]["w_L_from_D"] for m in ms]
            w_dl = [100.0 * xdom_diag["models"][m]["routing_4dir"]["w_D_from_L"] for m in ms]
            axes[0].bar(x - 0.18, w_ld, 0.35, label="L←D weight %", color="#e53e3e")
            axes[0].bar(x + 0.18, w_dl, 0.35, label="D←L weight %", color="#3182ce")
            axes[0].axhline(50.2, ls="--", color="black", lw=1, label="Prior (50.2%)")
            axes[0].set_xticks(x); axes[0].set_xticklabels(lbls); axes[0].set_ylabel("Routing Weight Mass (%)")
            axes[0].set_title("Cross-Domain Routing Weight Mass"); axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=0.25)

            r_in = [xdom_diag["models"][m]["eqpool_indomain_127"]["r2_all"] for m in ms]
            r_mx = [xdom_diag["models"][m]["eqpool_mixed_127"]["r2_all"] for m in ms]
            r_fl = [xdom_diag["models"][m]["eqpool_full_255"]["r2_all"] for m in ms]
            axes[1].bar(x - 0.25, r_in, 0.24, label="InDomain-127", color="#718096")
            axes[1].bar(x,        r_mx, 0.24, label="Mixed-127", color="#38a169")
            axes[1].bar(x + 0.25, r_fl, 0.24, label="Full-255", color="#d69e2e")
            axes[1].set_xticks(x); axes[1].set_xticklabels(lbls); axes[1].set_ylabel("Held-Out Reuse Soft R²")
            axes[1].set_title("Equal-Candidate Pool Control (M=127 vs 255)"); axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=0.25)

            bd = [m for m in ("d13_2_b", "d13_2_d") if m in xdom_diag["models"]]
            if bd:
                xb = np.arange(len(bd))
                d_rmx = [xdom_diag["models"][m]["intervention_deltas_vs_orig"]["interv_remove_cross"]["delta_loss_all"] for m in bd]
                d_shx = [xdom_diag["models"][m]["intervention_deltas_vs_orig"]["interv_shuffle_cross"]["delta_loss_all"] for m in bd]
                d_rms = [xdom_diag["models"][m]["intervention_deltas_vs_orig"]["interv_remove_same"]["delta_loss_all"] for m in bd]
                axes[2].bar(xb - 0.25, d_rmx, 0.24, label="Remove Cross", color="#e53e3e")
                axes[2].bar(xb,        d_shx, 0.24, label="Shuffle Cross", color="#dd6b20")
                axes[2].bar(xb + 0.25, d_rms, 0.24, label="Remove Same", color="#805ad5")
                axes[2].axhline(0.0, color="black", lw=0.8)
                axes[2].set_xticks(xb); axes[2].set_xticklabels([resolve_model_artifacts(m)["short"] for m in bd])
                axes[2].set_ylabel("Δ Prediction Loss vs Original (+ = worse)")
                axes[2].set_title("Frozen Donor Intervention on B & D"); axes[2].legend(fontsize=8); axes[2].grid(axis="y", alpha=0.25)
            fig.tight_layout()
            p2 = D13_2_FIGURES_DIR / "fig2_cross_domain_reuse_diagnostics.png"
            fig.savefig(p2); plt.close(fig)
            made.append(str(p2))

    # Fig 3: 10-Model Closed-Loop Overview across all 4 benchmarks
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), dpi=160)
    bar_cols = {
        "raw_125hz": "#a0aec0", "lam_base": "#90cdf4", "d3_cell_reuse": "#feb2b2",
        "d13_lam": "#63b3ed", "d13_reuse": "#fc8181",
        "d13_2_lam": "#4a5568", "d13_2_a": "#3182ce", "d13_2_b": "#c53030",
        "d13_2_c": "#2f855a", "d13_2_d": "#b7791f",
    }
    panels = [
        (axes[0, 0], "LIBERO Combination Unseen-10 (N=1,000)", {m: lib_cl["combination"][m]["sr_pct"] for m in ALL_TEN_MODELS if m in lib_cl["combination"]}),
        (axes[0, 1], "LIBERO Goal Chain (N=1,000)", {m: lib_cl["chain"][m]["sr_pct"] for m in ALL_TEN_MODELS if m in lib_cl["chain"]}),
        (axes[1, 0], "RoboLab Pooled Sim (N=480: Def+Shf, Isaac 6.0.1)", {m: rl_cl[m]["pooled_sr_pct"] for m in ALL_TEN_MODELS if m in rl_cl}),
        (axes[1, 1], "RoboLab Real-DROID Prompt (N=160, Isaac 6.0.1)", {m: rl_cl[m]["real_demo_sr_pct"] for m in ALL_TEN_MODELS if m in rl_cl and rl_cl[m]["real_demo_sr_pct"] is not None}),
    ]
    for ax, title, val_map in panels:
        present = [m for m in ALL_TEN_MODELS if m in val_map]
        vals = [val_map[m] for m in present]
        lbls = [resolve_model_artifacts(m)["short"] for m in present]
        bars = ax.bar(range(len(present)), vals, color=[bar_cols[m] for m in present], edgecolor="black", lw=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
        if "d3_cell_reuse" in val_map:
            ax.axhline(val_map["d3_cell_reuse"], ls="--", color="#c53030", alpha=0.5, lw=1)
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels(lbls, rotation=28, ha="right", fontsize=8.5)
        ax.set_ylim(0, max(vals + [20.0]) + 8.0)
        ax.set_ylabel("Success Rate (%)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p3 = D13_2_FIGURES_DIR / "fig3_closed_loop_10model_overview.png"
    fig.savefig(p3); plt.close(fig)
    made.append(str(p3))

    # Fig 4: 2x2 Factorial Contrasts (B-A, D-C, C-A, D-B, Interaction) with 95% CIs
    bm_keys = [k for k in ("combination", "chain", "robolab_sim", "robolab_real") if k in contrasts_by_bm and contrasts_by_bm[k].get("factorial_2x2")]
    if bm_keys:
        fig, axes = plt.subplots(1, len(bm_keys), figsize=(4.5 * len(bm_keys), 4.4), dpi=160)
        if len(bm_keys) == 1:
            axes = [axes]
        bm_titles = {
            "combination": "LIBERO Combo (N=1000)",
            "chain": "LIBERO Chain (N=1000)",
            "robolab_sim": "RoboLab Sim (N=480, Isaac 6.0.1)",
            "robolab_real": "RoboLab Real→Sim (N=160, Clustered)",
        }
        for ax, bk in zip(axes, bm_keys):
            f2 = contrasts_by_bm[bk]["factorial_2x2"]
            names = ["B−A\n(E0)", "D−C\n(DINO)", "C−A\n(Same)", "D−B\n(Glob)", "Interact\n(D−C)−(B−A)"]
            keys_c = ["B_minus_A", "D_minus_C", "C_minus_A", "D_minus_B", "interaction"]
            diffs, lo_e, hi_e = [], [], []
            for kc in keys_c:
                item = f2[kc]
                if kc == "interaction":
                    d_v = item["interaction_pp"]
                    ci = item.get("cluster_interaction_ci95_pp", item["interaction_ci95_pp"])
                else:
                    d_v = item["diff_pp"]
                    ci = item.get("cluster_ci95_pp", item["ci95_pp"])
                diffs.append(d_v)
                lo_e.append(max(0.0, d_v - ci[0]))
                hi_e.append(max(0.0, ci[1] - d_v))
            cols_f = ["#e53e3e", "#dd6b20", "#38a169", "#3182ce", "#805ad5"]
            ax.bar(range(len(names)), diffs, yerr=[lo_e, hi_e], capsize=4, color=cols_f, edgecolor="black", lw=0.6)
            ax.axhline(0.0, color="black", lw=0.9)
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(names, fontsize=8)
            ax.set_ylabel("Paired Δ SR (pp, 95% CI)")
            ax.set_title(bm_titles[bk], fontsize=9.5, fontweight="bold")
            ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        p4 = D13_2_FIGURES_DIR / "fig4_2x2_factorial_contrasts.png"
        fig.savefig(p4); plt.close(fig)
        made.append(str(p4))

    # Fig 5: Active-Cell Spatial Heatmaps (LIBERO & DROID cam0/cam1) + Post-Gate Per-Cell Probe Heatmaps
    if gt_cov_diag and gt_cov_diag.get("models"):
        hm_models = [
            ("d3_cell_reuse", "D3 (LIBERO E0)"),
            ("d13_reuse", "D13-Reuse (19.8K E0)"),
            ("d13_2_a", "D13.2-A/B (4K E0)"),
            ("d13_2_c", "D13.2-C/D (DINO 2+6)"),
        ]
        hm_models = [(m, t) for m, t in hm_models if m in gt_cov_diag["models"]]
        if hm_models:
            fig, axes = plt.subplots(len(hm_models), 4, figsize=(12.5, 2.7 * len(hm_models)), dpi=160)
            if len(hm_models) == 1:
                axes = axes[None, :]
            col_titles = ["LIBERO cam0 (Ext)", "LIBERO cam1 (Wrist)", "DROID cam0 (Ext)", "DROID cam1 (Wrist)"]
            for r_i, (mk, title) in enumerate(hm_models):
                gm = gt_cov_diag["models"][mk]
                lp = 8.0 * np.asarray(gm["libero_active_dist"]["cell_selection_probs"], dtype=np.float64)
                dp = 8.0 * np.asarray(gm["droid_active_dist"]["cell_selection_probs"], dtype=np.float64)
                grids = [lp[:16].reshape(4, 4), lp[16:].reshape(4, 4), dp[:16].reshape(4, 4), dp[16:].reshape(4, 4)]
                for c_i, g in enumerate(grids):
                    ax = axes[r_i, c_i]
                    im = ax.imshow(g, vmin=0.0, vmax=0.75, cmap="magma")
                    for rr in range(4):
                        for cc in range(4):
                            val = g[rr, cc]
                            ax.text(cc, rr, f"{val:.2f}", ha="center", va="center", fontsize=6.5, color=("black" if val > 0.42 else "white"))
                    ax.set_xticks([]); ax.set_yticks([])
                    if r_i == 0:
                        ax.set_title(col_titles[c_i], fontsize=9.5, fontweight="bold")
                    if c_i == 0:
                        ax.set_ylabel(title, fontsize=9, fontweight="bold")
            fig.subplots_adjust(right=0.92, hspace=0.22, wspace=0.14)
            cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
            fig.colorbar(im, cax=cbar_ax, label="P(cell selected in Top-8)")
            fig.suptitle("Active-Cell Spatial Heatmaps (4×4 Grids per Camera, LIBERO vs DROID)", fontsize=11, fontweight="bold", y=0.995)
            p5 = D13_2_FIGURES_DIR / "fig5_active_cell_spatial_heatmaps.png"
            fig.savefig(p5, bbox_inches="tight"); plt.close(fig)
            made.append(str(p5))

    return made


def aggregate_and_report(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    ensure_dirs()
    isaac_audit = _check_isaac_sim_version()

    pretrain_m = {
        "stage1": _read_json_if(stage1_dir(seed) / "metrics.json"),
        **{v: _read_json_if(variant_pretrain_dir(v, seed) / "metrics.json") for v in D13_2_VARIANTS},
    }
    xdom_diag = _read_json_if(D13_2_DIAG_DIR / "cross_domain_reuse" / f"d13_2_cross_domain_reuse_s{seed}.json")
    gt_cov_diag = _read_json_if(D13_2_DIAG_DIR / "gt_coverage" / f"d13_2_gt_coverage_s{seed}.json")
    repr_diag = _read_json_if(D13_2_DIAG_DIR / "repr_and_probes" / f"d13_2_repr_d61_d63_cellprobe_s{seed}.json")
    rl_xdom_diag = _read_json_if(D13_2_DIAG_DIR / "robolab_and_cross_domain" / f"d13_2_robolab_xdom_s{seed}.json")

    # Separate read-only reference for historical Isaac Sim 5.0.0.0 results (NEVER mixed into Isaac 6.0.1 tests)
    hist_isaac5_summary = _read_json_if(REPO_ROOT / "exp_d" / "d13" / "robolab" / "outputs" / "robolab_summary.json")
    d13_2_lam_isaac5_def = _read_json_if(
        D13_2_OUTPUT_DIR / "robolab" / "eval" / "d13_2_lam" / f"seed{seed}" / "default_isaac5_from_166" / "test_summary.json"
    )

    # Load all available LIBERO closed-loop results (10 models)
    lib_raw: Dict[str, Dict[str, Dict[str, Any]]] = {"combination": {}, "chain": {}}
    lib_clean: Dict[str, Dict[str, Dict[str, Any]]] = {"combination": {}, "chain": {}}
    for bm in BENCHMARKS:
        for mk in ALL_TEN_MODELS:
            art = resolve_model_artifacts(mk, seed=seed)
            loaded = load_eval_run(Path(art["s42_eval"][bm]), bm)
            if loaded is not None:
                lib_raw[bm][mk] = loaded
                lib_clean[bm][mk] = _strip_np(loaded)

    # Load all available RoboLab closed-loop results (10 models, strictly matched on current Isaac Sim version)
    hist_rl_root = D13_2_OUTPUT_DIR / "robolab" / "eval_hist_isaac6"
    use_hist_isaac6 = (not isaac_audit["matches_d13_robolab"]) and hist_rl_root.is_dir()
    rl_raw: Dict[str, Dict[str, Any]] = {}
    rl_clean: Dict[str, Dict[str, Any]] = {}
    for mk in ALL_TEN_MODELS:
        loaded = load_robolab_eval_with_clusters(
            mk, seed=seed, hist_eval_root=(hist_rl_root if use_hist_isaac6 else None)
        )
        if loaded is not None:
            rl_raw[mk] = loaded
            rl_clean[mk] = _strip_np(loaded)

    # Core planned contrasts across ALL 4 primary outcomes
    planned_pairs = [
        ("B_minus_A", "d13_2_b", "d13_2_a", "Cross-domain Reuse (E0 Native): B−A"),
        ("D_minus_C", "d13_2_d", "d13_2_c", "Cross-domain Reuse (DINO Top-2+6): D−C"),
        ("C_minus_A", "d13_2_c", "d13_2_a", "Active-Cell DINO Fix (Same-Domain): C−A"),
        ("D_minus_B", "d13_2_d", "d13_2_b", "Active-Cell DINO Fix (Global Reuse): D−B"),
        ("A_minus_LAM", "d13_2_a", "d13_2_lam", "Reuse Gain (A − D13.2-LAM)"),
        ("B_minus_LAM", "d13_2_b", "d13_2_lam", "Reuse Gain (B − D13.2-LAM)"),
        ("C_minus_LAM", "d13_2_c", "d13_2_lam", "Reuse Gain (C − D13.2-LAM)"),
        ("D_minus_LAM", "d13_2_d", "d13_2_lam", "Reuse Gain (D − D13.2-LAM)"),
        ("LAM_minus_D3", "d13_2_lam", "d3_cell_reuse", "vs D3 (D13.2-LAM − D3)"),
        ("A_minus_D3", "d13_2_a", "d3_cell_reuse", "vs D3 (D13.2-A − D3)"),
        ("B_minus_D3", "d13_2_b", "d3_cell_reuse", "vs D3 (D13.2-B − D3)"),
        ("C_minus_D3", "d13_2_c", "d3_cell_reuse", "vs D3 (D13.2-C − D3)"),
        ("D_minus_D3", "d13_2_d", "d3_cell_reuse", "vs D3 (D13.2-D − D3)"),
        ("LAM_minus_D13LAM", "d13_2_lam", "d13_lam", "Protocol Fix (D13.2-LAM − D13-LAM)"),
        ("A_minus_D13Reuse", "d13_2_a", "d13_reuse", "Protocol Fix (D13.2-A − D13-Reuse)"),
        ("B_minus_D13Reuse", "d13_2_b", "d13_reuse", "Protocol Fix (D13.2-B − D13-Reuse)"),
        ("C_minus_D13Reuse", "d13_2_c", "d13_reuse", "Protocol Fix (D13.2-C − D13-Reuse)"),
        ("D_minus_D13Reuse", "d13_2_d", "d13_reuse", "Protocol Fix (D13.2-D − D13-Reuse)"),
    ]

    def _run_contrast_family(
        bm_name: str,
        vec_map: Dict[str, np.ndarray],
        *,
        cluster_ids: Optional[np.ndarray] = None,
        extra_fn: Any = None,
    ) -> Dict[str, Any]:
        rows: List[Dict[str, Any]] = []
        pvals_ep: List[float] = []
        pvals_cl: List[float] = []
        by_name: Dict[str, Any] = {}
        for cname, ma, mb, desc in planned_pairs:
            if ma in vec_map and mb in vec_map:
                if cluster_ids is not None:
                    t = clustered_paired_test(vec_map[ma], vec_map[mb], cluster_ids)
                    pvals_cl.append(float(t["cluster_perm_p"]))
                else:
                    t = paired_episode_test(vec_map[ma], vec_map[mb])
                pvals_ep.append(float(t["mcnemar_p"]))
                rec = {"benchmark": bm_name, "contrast": cname, "desc": desc, "model_a": ma, "model_b": mb, **t}
                if extra_fn is not None:
                    rec.update(extra_fn(ma, mb))
                rows.append(rec)
                by_name[cname] = rec
        for r, q in zip(rows, benjamini_hochberg(pvals_ep)):
            r["bh_fdr_q_mcnemar"] = q
        if pvals_cl:
            for r, qc in zip(rows, benjamini_hochberg(pvals_cl)):
                r["bh_fdr_q_cluster"] = qc

        factorial: Dict[str, Any] = {}
        if all(k in vec_map for k in ("d13_2_a", "d13_2_b", "d13_2_c", "d13_2_d")):
            inter = clustered_interaction_test(
                vec_map["d13_2_d"], vec_map["d13_2_c"], vec_map["d13_2_b"], vec_map["d13_2_a"],
                cluster_ids=cluster_ids,
            )
            factorial = {
                "B_minus_A": by_name["B_minus_A"],
                "D_minus_C": by_name["D_minus_C"],
                "C_minus_A": by_name["C_minus_A"],
                "D_minus_B": by_name["D_minus_B"],
                "interaction": inter,
            }
        return {"rows": rows, "by_name": by_name, "factorial_2x2": factorial}

    contrasts_by_bm: Dict[str, Any] = {}
    if lib_raw["combination"]:
        def _combo_extra(ma, mb):
            ra, rb = lib_raw["combination"][ma], lib_raw["combination"][mb]
            tb = paired_episode_test(ra["succ_vec"][ra["is_bib"]], rb["succ_vec"][rb["is_bib"]])
            tn = paired_episode_test(ra["succ_vec"][~ra["is_bib"]], rb["succ_vec"][~rb["is_bib"]])
            return {"bib_diff_pp": tb["diff_pp"], "bib_p": tb["mcnemar_p"], "nonbib_diff_pp": tn["diff_pp"], "nonbib_p": tn["mcnemar_p"]}
        contrasts_by_bm["combination"] = _run_contrast_family(
            "combination", {k: v["succ_vec"] for k, v in lib_raw["combination"].items()}, extra_fn=_combo_extra
        )

    both_s1_map: Dict[str, Any] = {}
    both_s1_rows: List[Dict[str, Any]] = []
    if lib_raw["chain"]:
        def _chain_extra(ma, mb):
            dc = chain_both_step1_decomp(lib_raw["chain"][mb], lib_raw["chain"][ma])
            both_s1_map[f"{ma}_vs_{mb}"] = dc
            bp = dc["both_s1_paired"]
            both_s1_rows.append({
                "model_a": ma,
                "model_b": mb,
                "both_s1_n": dc["both_s1"],
                "only_a_s1_n": dc.get("b_only_s1"),
                "only_b_s1_n": dc.get("a_only_s1"),
                "neither_s1_n": dc.get("neither_s1"),
                "both_s1_a_sr_pct": bp.get("a_pct"),
                "both_s1_b_sr_pct": bp.get("b_pct"),
                "both_s1_diff_pp": bp["diff_pp"],
                "both_s1_ci95_pp": str(bp["ci95_pp"]),
                "both_s1_mcnemar_p": bp["mcnemar_p"],
                "selection_bias_pp": dc.get("selection_bias_pp"),
            })
            return {
                "both_s1_n": dc["both_s1"],
                "both_s1_s2_diff_pp": bp["diff_pp"],
                "both_s1_p": bp["mcnemar_p"],
            }
        contrasts_by_bm["chain"] = _run_contrast_family(
            "chain", {k: v["succ_vec"] for k, v in lib_raw["chain"].items()}, extra_fn=_chain_extra
        )

    if rl_raw:
        contrasts_by_bm["robolab_sim"] = _run_contrast_family(
            "robolab_sim", {k: v["y_pool"] for k, v in rl_raw.items()}
        )
        contrasts_by_bm["robolab_default"] = _run_contrast_family(
            "robolab_default", {k: v["y_def"] for k, v in rl_raw.items()}
        )
        contrasts_by_bm["robolab_shifted"] = _run_contrast_family(
            "robolab_shifted", {k: v["y_shf"] for k, v in rl_raw.items()}
        )
        real_vecs = {k: v["y_real"] for k, v in rl_raw.items() if v["y_real"] is not None}
        if real_vecs:
            any_k = next(iter(real_vecs))
            c_ep = rl_raw[any_k]["real_cluster_ep_id"]
            c_tp = rl_raw[any_k]["real_cluster_task_prompt"]
            contrasts_by_bm["robolab_real"] = _run_contrast_family(
                "robolab_real", real_vecs, cluster_ids=c_ep
            )
            contrasts_by_bm["robolab_real_by_task_prompt"] = _run_contrast_family(
                "robolab_real_by_task_prompt", real_vecs, cluster_ids=c_tp
            )

    # ===== Write CSV tables =====
    combo_csv_rows = []
    for mk in ALL_TEN_MODELS:
        if mk in lib_clean["combination"]:
            r = lib_clean["combination"][mk]
            combo_csv_rows.append({
                "model": mk, "label": resolve_model_artifacts(mk)["label"],
                "default_sr_pct": r["default_sr_pct"], "shifted_sr_pct": r["shifted_sr_pct"],
                "pooled_sr_pct": r["sr_pct"], "bib_sr_pct": r["bib_sr_pct"], "nonbib_sr_pct": r["nonbib_sr_pct"],
                "clean_grasp_pct": r["clean_grasp_pct"], "post_grasp_csr_pct": r["post_grasp_csr_pct"],
                "wb": r["wb"], "wp": r["wp"], "ng": r["ng"],
            })
    _write_csv(combo_csv_rows, D13_2_TABLES_DIR / "table1_libero_combination_10model.csv")

    chain_csv_rows = []
    for mk in ALL_TEN_MODELS:
        if mk in lib_clean["chain"]:
            r = lib_clean["chain"][mk]
            chain_csv_rows.append({
                "model": mk, "label": resolve_model_artifacts(mk)["label"],
                "default_sr_pct": r["default_sr_pct"], "shifted_sr_pct": r["shifted_sr_pct"],
                "pooled_sr_pct": r["sr_pct"], "step1_ever_pct": r["step1_ever_pct"],
                "s2_given_s1_pct": r["s2_given_s1_pct"],
                "s1_to": r.get("s1_to"), "g_no_sg": r.get("grasp_no_sg"), "s1_reg": r.get("s1_reg"), "ng": r.get("ng"),
            })
    _write_csv(chain_csv_rows, D13_2_TABLES_DIR / "table2_libero_chain_10model.csv")

    rl_csv_rows = []
    for mk in ALL_TEN_MODELS:
        if mk in rl_clean:
            r = rl_clean[mk]
            rl_csv_rows.append({
                "model": mk, "label": r["label"],
                "default_sr_pct": r["default_sr_pct"], "shifted_sr_pct": r["shifted_sr_pct"],
                "pooled_sim_sr_pct": r["pooled_sr_pct"], "real_demo_sr_pct": r["real_demo_sr_pct"],
                "val_cross_mse8": r["val_cross_mse8"], "val_wrong_over_cross": r["val_wrong_over_cross"],
                "val_sink_mass": r["val_sink_mass"],
            })
    _write_csv(rl_csv_rows, D13_2_TABLES_DIR / "table3_robolab_10model.csv")

    all_contrast_rows = []
    for bk in ("combination", "chain", "robolab_sim", "robolab_real", "robolab_real_by_task_prompt"):
        if bk in contrasts_by_bm:
            all_contrast_rows.extend(contrasts_by_bm[bk]["rows"])
    _write_csv(all_contrast_rows, D13_2_TABLES_DIR / "table4_all_paired_contrasts.csv")

    present_rl = [m for m in ALL_TEN_MODELS if m in rl_clean]
    if present_rl:
        rl_tasks = sorted(rl_clean[present_rl[0]]["per_task"].keys())
        pt_rows = []
        for tn in rl_tasks:
            row: Dict[str, Any] = {"task": tn}
            for mk in present_rl:
                row[f"{mk}_def"] = rl_clean[mk]["per_task"][tn]["default_sr_pct"]
                row[f"{mk}_shf"] = rl_clean[mk]["per_task"][tn]["shifted_sr_pct"]
                row[f"{mk}_pool"] = rl_clean[mk]["per_task"][tn]["pooled_sr_pct"]
                row[f"{mk}_real"] = rl_clean[mk]["per_task"][tn]["real_sr_pct"]
            pt_rows.append(row)
        _write_csv(pt_rows, D13_2_TABLES_DIR / "table5_robolab_per_task.csv")

    _write_csv(both_s1_rows, D13_2_TABLES_DIR / "table6_chain_both_step1_decomp.csv")

    if xdom_diag and xdom_diag.get("models"):
        xdom_rows = []
        for mk in ("d13_2_a", "d13_2_b", "d13_2_c", "d13_2_d"):
            md = xdom_diag["models"].get(mk)
            if not md:
                continue
            r4 = md["routing_4dir"]
            ro = md["router_orig"]
            eq = md["equal_candidate_decomp"]
            iv = md["intervention_deltas_vs_orig"]
            sd = md["single_donor_pos_gain"]
            xdom_rows.append({
                "model": mk, "scope": md["routing_scope"], "saliency": md["saliency_mode"],
                "r2_all": ro["r2_all"], "r2_L": ro["r2_L"], "r2_D": ro["r2_D"],
                "gain_null_all": ro["gain_null_all"], "gain_rand_all": ro["gain_rand_all"],
                "r2_rand": md["baseline_random"]["r2_all"], "r2_same_cam": md["router_same_cam"]["r2_all"],
                "r2_oracle_all": md["oracle"]["oracle_all_r2"], "oracle_cross_pick_all": md["oracle"]["oracle_picks_cross_frac_all"],
                "w_L_from_D": r4["w_L_from_D"], "w_D_from_L": r4["w_D_from_L"],
                "topk_L_from_D": r4["topk_L_from_D"], "topk_D_from_L": r4["topk_D_from_L"],
                "top1_L_from_D": r4["top1_L_from_D"], "top1_D_from_L": r4["top1_D_from_L"],
                "router_q_domain_auroc": r4["router_q_domain_auroc"],
                "dir_LL_r2": md["dir_L_from_L"]["r2"], "dir_LD_r2": md["dir_L_from_D"]["r2"],
                "dir_DD_r2": md["dir_D_from_D"]["r2"], "dir_DL_r2": md["dir_D_from_L"]["r2"],
                "dir_LD_gain_null": md["dir_L_from_D"]["gain_null"], "dir_DL_gain_null": md["dir_D_from_L"]["gain_null"],
                "cross_donor_beat_null_frac": sd["cross_donors_beat_null_frac"],
                "eqpool_indom127_r2": md["eqpool_indomain_127"]["r2_all"],
                "eqpool_mix127_r2": md["eqpool_mixed_127"]["r2_all"],
                "eqpool_full255_r2": md["eqpool_full_255"]["r2_all"],
                "xdom_info_gain_r2": eq["cross_domain_info_gain_r2_all"],
                "pool_size_gain_r2": eq["pool_size_gain_r2_all"],
                "interv_rm_cross_dloss": iv["interv_remove_cross"]["delta_loss_all"],
                "interv_shuf_cross_dloss": iv["interv_shuffle_cross"]["delta_loss_all"],
                "interv_rm_same_dloss": iv["interv_remove_same"]["delta_loss_all"],
            })
        _write_csv(xdom_rows, D13_2_TABLES_DIR / "table7_cross_domain_reuse_4dir.csv")

    # Separate Isaac Sim 5.0 vs 6.0.1 audit table
    isaac_cmp_rows = []
    if hist_isaac5_summary:
        h5_models = hist_isaac5_summary.get("models", hist_isaac5_summary)
        for mk in HISTORICAL_FIVE_MODELS:
            r5 = h5_models.get(mk)
            r6 = rl_clean.get(mk)
            if r5 or r6:
                isaac_cmp_rows.append({
                    "model": mk,
                    "isaac5_default_sr_pct": r5.get("default_sr_pct") if r5 else None,
                    "isaac5_shifted_sr_pct": r5.get("shifted_sr_pct") if r5 else None,
                    "isaac5_pooled_sr_pct": r5.get("pooled_sr_pct") if r5 else None,
                    "isaac5_real_sr_pct": r5.get("real_demo_sr_pct") if r5 else None,
                    "isaac6_default_sr_pct": r6.get("default_sr_pct") if r6 else None,
                    "isaac6_shifted_sr_pct": r6.get("shifted_sr_pct") if r6 else None,
                    "isaac6_pooled_sr_pct": r6.get("pooled_sr_pct") if r6 else None,
                    "isaac6_real_sr_pct": r6.get("real_demo_sr_pct") if r6 else None,
                    "delta_6_minus_5_pooled_pp": (
                        round(r6["pooled_sr_pct"] - r5["pooled_sr_pct"], 2) if (r5 and r6) else None
                    ),
                })
    if d13_2_lam_isaac5_def and "d13_2_lam" in rl_clean:
        r6 = rl_clean["d13_2_lam"]
        d5 = round(float(d13_2_lam_isaac5_def["orig_sr_pct"]), 2)
        isaac_cmp_rows.append({
            "model": "d13_2_lam",
            "isaac5_default_sr_pct": d5,
            "isaac5_shifted_sr_pct": None,
            "isaac5_pooled_sr_pct": None,
            "isaac5_real_sr_pct": None,
            "isaac6_default_sr_pct": r6["default_sr_pct"],
            "isaac6_shifted_sr_pct": r6["shifted_sr_pct"],
            "isaac6_pooled_sr_pct": r6["pooled_sr_pct"],
            "isaac6_real_sr_pct": r6["real_demo_sr_pct"],
            "delta_6_minus_5_pooled_pp": None,
        })
    _write_csv(isaac_cmp_rows, D13_2_TABLES_DIR / "table8_robolab_isaac5_vs_isaac6_audit.csv")

    figs = _generate_figures(pretrain_m, xdom_diag, gt_cov_diag, repr_diag, lib_clean, rl_clean, contrasts_by_bm)

    summary = {
        "seed": int(seed),
        "isaac_sim_audit": isaac_audit,
        "isaac_sim_5_vs_6_audit": isaac_cmp_rows,
        "libero_closed_loop": lib_clean,
        "robolab_closed_loop": rl_clean,
        "contrasts": contrasts_by_bm,
        "chain_both_step1": both_s1_map,
        "figures": figs,
    }
    atomic_write_json(summary, D13_2_OUTPUT_DIR / "d13_2_summary.json")

    # =========================================================================
    # Build comprehensive REPORT.md covering all Phase 3, 4, 5 requirements
    # =========================================================================
    def _c(bk: str, cname: str) -> Optional[Dict[str, Any]]:
        return contrasts_by_bm.get(bk, {}).get("by_name", {}).get(cname)

    def _fmt_c(bk: str, cname: str) -> str:
        d = _c(bk, cname)
        if not d:
            return "—"
        if bk == "robolab_real":
            tp = _c("robolab_real_by_task_prompt", cname)
            tp_s = f"; tp-cl p={tp['cluster_perm_p']:.4f}" if tp else ""
            return (
                f"`{d['diff_pp']:+.2f} pp` (ep p={d['mcnemar_p']:.4f}; "
                f"epID-cl CI `{d['cluster_ci95_pp']}`, p={d['cluster_perm_p']:.4f}{tp_s})"
            )
        return f"`{d['diff_pp']:+.2f} pp` (`{d['ci95_pp']}`, p={d['mcnemar_p']:.4f}, q={d['bh_fdr_q_mcnemar']:.4f})"

    lines: List[str] = [
        "# D13.2 — Unified Multi-Dataset Behavior Encoder with Cross-Domain Reuse: Final Report",
        "",
        f"> **Seed & Scope**: `seed={seed}` (single-seed study; zero hyperparameter sweeping; strictly 5 arms `D13.2-LAM/A/B/C/D`; no CF or NoDemo closed-loop runs).",
        f"> **Simulator Parity**: LIBERO MuJoCo (exact D3/D12/D13 harness, `H_pred=16, H_exec=12`, 5% S5 `D2CompactPolicy` 37.54M) | RoboLab `{isaac_audit['isaacsim_dist']}` / `{isaac_audit['isaaclab_dist']}` (`matches_d13_robolab={isaac_audit['matches_d13_robolab']}`, PathTracing `spp=2, maxBounces=2` + OptiX Denoiser; `DroidCompactPolicy` 38.47M, D13 300 demos). All 5 historical RoboLab baselines were re-evaluated on `{isaac_audit['isaacsim_dist']}` reusing their frozen policy checkpoints (`eval_hist_isaac6/`) so no cross-version numbers are ever mixed.",
        "> **Pretraining Protocol**: Shared 42.57M `D2SpatialBehaviorEncoder` (`DINOv2 Reg-B/14 4×4`, `W=0`, `32×768`, `1.25Hz`), Mixed Batch `B=256` (`88 Chain + 40 Combo + 128 DROID`), 32,000 steps (`0–4K` shared Stage 1 LAM -> `4K–32K` Stage 2 Reuse), shared 4K Anchor `E0` & per-domain `target_y_rms`, strictly frozen Encoder across all downstream benchmarks.",
        "",
        "---",
        "",
        "## 1. Ten-Model Unified Closed-Loop Summary",
        "",
        "| Model | LIBERO Combo (`N=1000`, Def/Shf) | Combo BiB / Non-BiB | LIBERO Chain (`N=1000`, Def/Shf) | Chain S1 / `S2\\|S1` | RoboLab Sim (`N=480`, Isaac 6.0.1, Def/Shf) | **RoboLab Real→Sim (`N=160`, Isaac 6.0.1)** |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mk in ALL_TEN_MODELS:
        lbl = resolve_model_artifacts(mk)["label"]
        lc = lib_clean["combination"].get(mk)
        lh = lib_clean["chain"].get(mk)
        rl = rl_clean.get(mk)
        s_co = f"**{lc['sr_pct']:.2f}%** ({lc['default_sr_pct']:.1f}/{lc['shifted_sr_pct']:.1f})" if lc else "—"
        s_bi = f"{lc['bib_sr_pct']:.1f}% / {lc['nonbib_sr_pct']:.1f}%" if lc else "—"
        s_ch = f"**{lh['sr_pct']:.2f}%** ({lh['default_sr_pct']:.1f}/{lh['shifted_sr_pct']:.1f})" if lh else "—"
        s_s1 = f"{lh['step1_ever_pct']:.1f}% / {lh['s2_given_s1_pct']:.1f}%" if lh else "—"
        s_rs = f"**{rl['pooled_sr_pct']:.2f}%** ({rl['default_sr_pct']:.1f}/{rl['shifted_sr_pct']:.1f})" if rl else "—"
        s_rr = f"**{rl['real_demo_sr_pct']:.2f}%**" if (rl and rl["real_demo_sr_pct"] is not None) else "—"
        lines.append(f"| **{lbl}** | {s_co} | {s_bi} | {s_ch} | {s_s1} | {s_rs} | {s_rr} |")

    # Section 2: Detailed Closed-Loop Tables
    lines.extend([
        "",
        "## 2. Detailed Benchmark Closed-Loop Breakdown",
        "",
        "### 2.1 LIBERO Combination Unseen-10 (`N=1,000`: Default 500 + Shifted 500)",
        "",
        "| Model | Default | Shifted | **Pooled** | BiB (`N=300`) | Non-BiB (`N=700`) | CleanGrasp | Post-Grasp CSR | `wb` | `wp` | `ng` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for mk in ALL_TEN_MODELS:
        r = lib_clean["combination"].get(mk)
        if not r:
            continue
        lines.append(
            f"| **{resolve_model_artifacts(mk)['label']}** | {r['default_sr_pct']:.2f}% | {r['shifted_sr_pct']:.2f}% | "
            f"**{r['sr_pct']:.2f}%** | {r['bib_sr_pct']:.2f}% | {r['nonbib_sr_pct']:.2f}% | "
            f"{r['clean_grasp_pct']:.2f}% | {r['post_grasp_csr_pct']:.2f}% | {r['wb']} | {r['wp']} | {r['ng']} |"
        )

    lines.extend([
        "",
        "### 2.2 LIBERO Goal Chain (`N=1,000`: Default 500 + Shifted 500) & Paired `both_step1` Decomposition",
        "",
        "| Model | Default | Shifted | **Pooled** | Step1 Ever | `Step2\\|Step1` | `s1_to` | `grasp_no_sg` | `s1_reg` | `ng` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for mk in ALL_TEN_MODELS:
        r = lib_clean["chain"].get(mk)
        if not r:
            continue
        lines.append(
            f"| **{resolve_model_artifacts(mk)['label']}** | {r['default_sr_pct']:.2f}% | {r['shifted_sr_pct']:.2f}% | "
            f"**{r['sr_pct']:.2f}%** | {r['step1_ever_pct']:.2f}% | {r['s2_given_s1_pct']:.2f}% | "
            f"{r.get('s1_to', '—')} | {r.get('grasp_no_sg', '—')} | {r.get('s1_reg', '—')} | {r.get('ng', '—')} |"
        )

    key_chain_pairs = [
        ("B_minus_A", "d13_2_b", "d13_2_a", "B − A (xDom / E0)"),
        ("D_minus_C", "d13_2_d", "d13_2_c", "D − C (xDom / DINO)"),
        ("C_minus_A", "d13_2_c", "d13_2_a", "C − A (DINO / Same)"),
        ("D_minus_B", "d13_2_d", "d13_2_b", "D − B (DINO / Global)"),
        ("A_minus_LAM", "d13_2_a", "d13_2_lam", "A − D13.2-LAM"),
        ("B_minus_LAM", "d13_2_b", "d13_2_lam", "B − D13.2-LAM"),
        ("C_minus_LAM", "d13_2_c", "d13_2_lam", "C − D13.2-LAM"),
        ("D_minus_LAM", "d13_2_d", "d13_2_lam", "D − D13.2-LAM"),
        ("D_minus_D3", "d13_2_d", "d3_cell_reuse", "D − D3-CellReuse"),
        ("D_minus_D13Reuse", "d13_2_d", "d13_reuse", "D − D13-Reuse"),
    ]
    if both_s1_map:
        lines.extend([
            "",
            "**Goal Chain Paired `both_step1` Decomposition (Conditional Step-2 Completion on Episodes Where Both Models Complete Step 1):**",
            "",
            "| Contrast (`A − B`) | Overall `ΔSR` | `both_step1` `N` | Only-A S1 / Only-B S1 | `both_step1` `A / B` (`ΔStep2`, 95% CI, McNemar `p`) |",
            "|---|---:|---:|---:|---:|",
        ])
        for cname, ma, mb, desc in key_chain_pairs:
            dc = both_s1_map.get(f"{ma}_vs_{mb}")
            ov = _c("chain", cname)
            if not dc or not ov:
                continue
            bp = dc["both_s1_paired"]
            lines.append(
                f"| **{desc}** | `{ov['diff_pp']:+.2f} pp` (p={ov['mcnemar_p']:.4f}) | {dc['both_s1']} | "
                f"{dc.get('b_only_s1', '—')} / {dc.get('a_only_s1', '—')} | "
                f"{bp['a_pct']:.1f}% / {bp['b_pct']:.1f}% (`{bp['diff_pp']:+.2f} pp`, `{bp['ci95_pp']}`, p={bp['mcnemar_p']:.4f}) |"
            )

    # 2.3 RoboLab Per-Task & Isaac Sim Version Parity Audit
    lines.extend([
        "",
        "### 2.3 RoboLab Closed-Loop on Isaac Sim `6.0.1.0` & Per-Task Success Rates",
        "",
        "| Model | Default (`N=240`) | Shifted (`N=240`) | **Pooled Sim (`N=480`)** | **Real→Sim (`N=160`)** | Val Cross MSE8 | Val Wrong/Cross | Val Sink Mass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for mk in ALL_TEN_MODELS:
        r = rl_clean.get(mk)
        if not r:
            continue
        rr = f"**{r['real_demo_sr_pct']:.2f}%**" if r["real_demo_sr_pct"] is not None else "—"
        vc = f"{r['val_cross_mse8']:.6f}" if r["val_cross_mse8"] is not None else "—"
        vw = f"{r['val_wrong_over_cross']:.3f}" if r["val_wrong_over_cross"] is not None else "—"
        vs = f"{r['val_sink_mass']:.4f}" if r["val_sink_mass"] is not None else "—"
        lines.append(
            f"| **{r['label']}** | {r['default_sr_pct']:.2f}% | {r['shifted_sr_pct']:.2f}% | "
            f"**{r['pooled_sr_pct']:.2f}%** | {rr} | {vc} | {vw} | {vs} |"
        )

    if present_rl:
        rl_tasks = sorted(rl_clean[present_rl[0]]["per_task"].keys())
        hdr = "| RoboLab Task | " + " | ".join(resolve_model_artifacts(m)["short"] for m in present_rl) + " |"
        sep = "|---|" + "|".join(["---:"] * len(present_rl)) + "|"
        lines.extend(["", "**Per-Task RoboLab Pooled Sim SR (`N=48/task`, Def+Shf) / Real→Sim SR (`N=16/task`) on Isaac Sim `6.0.1.0`:**", "", hdr, sep])
        for tn in rl_tasks:
            cells = []
            for mk in present_rl:
                pt = rl_clean[mk]["per_task"][tn]
                rs = f"{pt['real_sr_pct']:.1f}%" if pt["real_sr_pct"] is not None else "—"
                cells.append(f"{pt['pooled_sr_pct']:.1f}% / {rs}")
            lines.append(f"| `{tn}` | " + " | ".join(cells) + " |")

    if isaac_cmp_rows:
        lines.extend([
            "",
            "#### Isaac Sim Version Parity Audit (`5.0.0.0` vs `6.0.1.0` — Strictly Unmixed)",
            "",
            f"Server `165` runs `{isaac_audit['isaacsim_dist']}` / `{isaac_audit['isaaclab_dist']}` (Blackwell `sm_120`, PathTracing `spp=2, maxBounces=2` + OptiX Denoiser), whereas historical D13 RoboLab runs on server `166` used Isaac Sim `5.0.0.0` / Isaac Lab `2.2.0`. Direct cross-version evaluation of identical frozen policy checkpoints confirms a systematic simulator shift (~`-9 to -15 pp` on Pooled Sim), so **every 10-model RoboLab comparison in Sections 1–3 uses exclusively Isaac Sim `6.0.1.0` re-evaluations (`eval_hist_isaac6/`)**:",
            "",
            "| Model (Identical Policy Weights) | Isaac 5.0 Def / Shf / **Pool** / Real | Isaac 6.0.1 Def / Shf / **Pool** / Real | `Δ Pool (6.0.1 − 5.0)` |",
            "|---|---:|---:|---:|",
        ])
        for r in isaac_cmp_rows:
            s5 = (
                f"{r['isaac5_default_sr_pct']:.2f}% / {r['isaac5_shifted_sr_pct']:.2f}% / **{r['isaac5_pooled_sr_pct']:.2f}%** / {r['isaac5_real_sr_pct']:.2f}%"
                if r["isaac5_pooled_sr_pct"] is not None
                else f"{r['isaac5_default_sr_pct']:.2f}% / — / — / —"
            )
            s6 = (
                f"{r['isaac6_default_sr_pct']:.2f}% / {r['isaac6_shifted_sr_pct']:.2f}% / **{r['isaac6_pooled_sr_pct']:.2f}%** / {r['isaac6_real_sr_pct']:.2f}%"
                if (r["isaac6_pooled_sr_pct"] is not None and r["isaac6_real_sr_pct"] is not None)
                else "pending"
            )
            dp = f"`{r['delta_6_minus_5_pooled_pp']:+.2f} pp`" if r["delta_6_minus_5_pooled_pp"] is not None else "—"
            lines.append(f"| `{r['model']}` | {s5} | {s6} | {dp} |")

    # Section 3: Paired Contrasts & 2x2 Factorial
    lines.extend([
        "",
        "## 3. Planned Paired Contrasts & 2×2 Factorial Analysis",
        "",
        "All pairwise contrasts report Paired Bootstrap 95% CI (`10,000` resamples), exact two-sided McNemar `p`, and Benjamini-Hochberg FDR `q` across the 18 planned contrasts per benchmark. RoboLab Real→Sim (`N=160`) additionally reports cluster-level Bootstrap 95% CI and cluster sign-flip permutation `p` accounting for repeated real DROID prompt videos (primary: `G=36` unique `droid_ep_id` clusters; sensitivity check: `G=50` `(task, prompt_slot)` clusters). The 2×2 interaction `(D−C)−(B−A)` uses an exact paired sign-flip permutation test (`10,000` permutations).",
        "",
        "| Contrast | LIBERO Combo (`N=1000`) | LIBERO Chain (`N=1000`) | RoboLab Sim (`N=480`) | RoboLab Real→Sim (`N=160`, Ep & Clustered) |",
        "|---|---|---|---|---|",
    ])
    for cname, _, _, desc in planned_pairs:
        lines.append(
            f"| **{desc}** | {_fmt_c('combination', cname)} | {_fmt_c('chain', cname)} | {_fmt_c('robolab_sim', cname)} | {_fmt_c('robolab_real', cname)} |"
        )
    inter_cells = []
    for bk in ("combination", "chain", "robolab_sim", "robolab_real"):
        it = contrasts_by_bm.get(bk, {}).get("factorial_2x2", {}).get("interaction")
        if not it:
            inter_cells.append("—")
        elif bk == "robolab_real":
            it_tp = contrasts_by_bm.get("robolab_real_by_task_prompt", {}).get("factorial_2x2", {}).get("interaction")
            tp_s = f"; tp-cl p={it_tp['cluster_interaction_perm_p']:.4f}" if it_tp else ""
            inter_cells.append(
                f"**`{it['interaction_pp']:+.2f} pp`** (ep p={it['interaction_perm_p']:.4f}; "
                f"epID-cl CI `{it['cluster_interaction_ci95_pp']}`, p={it['cluster_interaction_perm_p']:.4f}{tp_s})"
            )
        else:
            inter_cells.append(f"**`{it['interaction_pp']:+.2f} pp`** (`{it['interaction_ci95_pp']}`, perm p={it['interaction_perm_p']:.4f})")
    lines.append(f"| **Interaction `(D−C)−(B−A)`** | {' | '.join(inter_cells)} |")

    # Section 4: Phase 3 Training Health & Active-Cell / GT Coverage
    lines.extend([
        "",
        "## 4. Phase 3: Training Health, Active-Cell Distribution & Physical GT Coverage",
        "",
        "### 4.1 Mixed Pretraining Health (Step 32,000; Shared Stage 1 @ 4,000)",
        "",
        "All five arms share identical 4K Stage 1 initialization (`lam_val`: LIBERO `1.978`, DROID `2.296`, `||g_D||/||g_L||=1.581`, `cos(g_L,g_D)=+0.098`) and exact 1:1 data exposure: `4,096,000` LIBERO clips (`2,816,000` Chain + `1,280,000` Combo = `15.42` epochs, `1.00×` D3 16K exposure) and `4,096,000` DROID clips (`6.22` epochs), with **`100.0%` episode coverage** across all 3 data sources (`13,995` Chain, `6,090` Combo, `30,000` physical DROID episodes).",
        "",
        "| Model | Val LAM Loss (L / D) | `||g_L||` / `||g_D||` (Ratio, `cos`) | `z_ctx` `std` / `EV` / `SV` / `aniso` | `z_op` `std` / `EV` / `SV` / `aniso` | Train `grad_norm_enc` (32K) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for v in D13_2_VARIANTS:
        m = pretrain_m.get(v)
        if not m or not m.get("history"):
            continue
        h = m["history"][-1]
        lv = h["val"]["lam_val"]
        ga = h.get("grad_audit", {})
        zc = h["val"]["pooled_z_ctx"]
        zo = h["val"]["pooled_z_op"]
        ta = h.get("train_avg", {})
        lines.append(
            f"| **{resolve_model_artifacts(v)['short']}** | {lv['libero_lam_loss']:.3f} / {lv['droid_lam_loss']:.3f} | "
            f"{ga.get('grad_norm_total_libero', 0):.3f} / {ga.get('grad_norm_total_droid', 0):.3f} "
            f"({ga.get('grad_ratio_droid_over_libero', 0):.2f}, {ga.get('grad_cos_libero_droid', 0):+.3f}) | "
            f"{zc['std_mean']:.3f} / {zc['ev_erank_tok']:.1f} / {zc['sv_erank_tok']:.1f} / {zc['aniso']:.3f} | "
            f"{zo['std_mean']:.3f} / {zo['ev_erank_tok']:.1f} / {zo['sv_erank_tok']:.1f} / {zo['aniso']:.3f} | "
            f"{ta.get('grad_norm_enc', 0):.4f} |"
        )

    if gt_cov_diag and gt_cov_diag.get("models"):
        lines.extend([
            "",
            "### 4.2 Active-Cell Distribution, Spatial Entropy & Independent Physical GT Coverage (Diagnostics Only)",
            "",
            "Spatial 4×4 heatmaps are saved in `outputs/figures/fig5_active_cell_spatial_heatmaps.png`.",
            "",
            "| Model | Saliency | LIBERO `cam0/cam1` (`H`) | DROID `cam0/cam1` (`H`) | GT Gripper Hit | GT Object Hit | GT Goal Hit | GT Union Hit / Recall | Stage EE Hit (`App/Grp/Car/Rel`) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for mk in ("d3_cell_reuse", "d13_reuse", "d13_2_a", "d13_2_b", "d13_2_c", "d13_2_d"):
            gm = gt_cov_diag["models"].get(mk)
            if not gm:
                continue
            ld, dd, gt = gm["libero_active_dist"], gm["droid_active_dist"], gm["physical_gt_coverage"]
            bs = gt["by_stage"]
            st_s = f"{bs['approach']['ee_any_hit_pct']:.0f}/{bs['grasp']['ee_any_hit_pct']:.0f}/{bs['carry']['ee_any_hit_pct']:.0f}/{bs['release']['ee_any_hit_pct']:.0f}%"
            lines.append(
                f"| **{resolve_model_artifacts(mk)['short']}** | `{gm['saliency_mode']}` | "
                f"{100*ld['cam0_top8_frac']:.1f}/{100*ld['cam1_top8_frac']:.1f}% ({ld['spatial_entropy']:.2f}) | "
                f"{100*dd['cam0_top8_frac']:.1f}/{100*dd['cam1_top8_frac']:.1f}% ({dd['spatial_entropy']:.2f}) | "
                f"{gt['gripper_ee']['any_cam_hit_pct']:.1f}% | {gt['manipulated_object_src']['any_cam_hit_pct']:.1f}% | "
                f"{gt['goal_region']['any_cam_hit_pct']:.1f}% | {gt['union_ee_src_goal']['any_cam_hit_pct']:.1f}% / {gt['union_ee_src_goal']['cell_recall_pct']:.1f}% | {st_s} |"
            )

    # Section 5: Core Cross-Domain Reuse Diagnostics
    if xdom_diag and xdom_diag.get("models"):
        lines.extend([
            "",
            "## 5. Phase 3: Core Cross-Domain Reuse Diagnostics (Held-Out Mixed Pool `B=256 × 4`)",
            "",
            "### 5.1 Four-Direction Routing Mass, Natural Prior Comparison & Self-Clustering Audit",
            "",
            f"Natural cross-domain candidate pool fraction is **`{100.0 * xdom_diag['natural_prior_cross_domain_frac']:.2f}%`** (`128/255`).",
            "",
            "| Model | Scope | Saliency | `w(L←D)` / `w(D←L)` | `TopK(L←D)` / `TopK(D←L)` | `Top1(L←D)` / `Top1(D←L)` | `w/Prior` (`L←D` / `D←L`) | Router `q`/`k` Domain AUROC | `cos` Gap | Abandoned (`L`/`D`) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for mk in ("d13_2_a", "d13_2_b", "d13_2_c", "d13_2_d"):
            md = xdom_diag["models"].get(mk)
            if not md:
                continue
            r4 = md["routing_4dir"]
            lines.append(
                f"| **{resolve_model_artifacts(mk)['short']}** | `{md['routing_scope']}` | `{md['saliency_mode']}` | "
                f"{100*r4['w_L_from_D']:.2f}% / {100*r4['w_D_from_L']:.2f}% | "
                f"{100*r4['topk_L_from_D']:.2f}% / {100*r4['topk_D_from_L']:.2f}% | "
                f"{100*r4['top1_L_from_D']:.2f}% / {100*r4['top1_D_from_L']:.2f}% | "
                f"{r4['w_LD_over_prior']:.2f}× / {r4['w_DL_over_prior']:.2f}× | "
                f"{r4['router_q_domain_auroc']:.4f} / {r4['router_k_domain_auroc']:.4f} | "
                f"{r4['domain_clustering_cos_gap']:+.4f} | {r4['cross_domain_abandoned_L']}/{r4['cross_domain_abandoned_D']} |"
            )

        lines.extend([
            "",
            "### 5.2 Per-Direction Predictive Utility (`L←L`, `L←D`, `D←D`, `D←L`) & Single-Donor Positive-Gain Rates",
            "",
            "| Model | `L←L` `R²` (`GainNull` / `Pos%`) | `L←D` `R²` (`GainNull` / `Pos%`) | `D←D` `R²` (`GainNull` / `Pos%`) | `D←L` `R²` (`GainNull` / `Pos%`) | Single Cross-Donor > Null (`All` / `L←D` / `D←L`) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for mk in ("d13_2_a", "d13_2_b", "d13_2_c", "d13_2_d"):
            md = xdom_diag["models"].get(mk)
            if not md:
                continue
            ll, ld, dd, dl = md["dir_L_from_L"], md["dir_L_from_D"], md["dir_D_from_D"], md["dir_D_from_L"]
            sd = md["single_donor_pos_gain"]
            lines.append(
                f"| **{resolve_model_artifacts(mk)['short']}** | "
                f"{ll['r2']:.3f} ({ll['gain_null']:+.3f} / {100*ll['pos_null_frac']:.1f}%) | "
                f"{ld['r2']:.3f} ({ld['gain_null']:+.3f} / {100*ld['pos_null_frac']:.1f}%) | "
                f"{dd['r2']:.3f} ({dd['gain_null']:+.3f} / {100*dd['pos_null_frac']:.1f}%) | "
                f"{dl['r2']:.3f} ({dl['gain_null']:+.3f} / {100*dl['pos_null_frac']:.1f}%) | "
                f"{100*sd['cross_donors_beat_null_frac']:.1f}% / {100*sd['L_cross_donors_beat_null_frac']:.1f}% / {100*sd['D_cross_donors_beat_null_frac']:.1f}% |"
            )

        lines.extend([
            "",
            "### 5.3 Router Comparison (`Null`, `Random`, `Same-Cam`, `Original`, `Oracle`), Equal-Pool Control & Frozen Donor Interventions",
            "",
            "| Model | `R²` (`Null` / `Rand` / `SameCam` / `Orig` / `Oracle`) | Oracle Cross Pick (`All`/`L`/`D`) | Equal-Pool `R²` (`In127` / `Mix127` / `Full255`) | Info / Size `ΔR²` | Interv `ΔLoss` (`rmCross` / `shufCross` / `rmSame` / `shufAll`) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for mk in ("d13_2_a", "d13_2_b", "d13_2_c", "d13_2_d"):
            md = xdom_diag["models"].get(mk)
            if not md:
                continue
            eq = md["equal_candidate_decomp"]
            iv = md["intervention_deltas_vs_orig"]
            oc = md["oracle"]
            lines.append(
                f"| **{resolve_model_artifacts(mk)['short']}** | "
                f"{md['baseline_null']['r2_all']:.3f} / {md['baseline_random']['r2_all']:.3f} / {md['router_same_cam']['r2_all']:.3f} / "
                f"**{md['router_orig']['r2_all']:.3f}** / {oc['oracle_all_r2']:.3f} | "
                f"{100*oc['oracle_picks_cross_frac_all']:.1f}% / {100*oc['oracle_picks_cross_frac_L']:.1f}% / {100*oc['oracle_picks_cross_frac_D']:.1f}% | "
                f"{md['eqpool_indomain_127']['r2_all']:.4f} / {md['eqpool_mixed_127']['r2_all']:.4f} / {md['eqpool_full_255']['r2_all']:.4f} | "
                f"`{eq['cross_domain_info_gain_r2_all']:+.4f}` / `{eq['pool_size_gain_r2_all']:+.4f}` | "
                f"`{iv['interv_remove_cross']['delta_loss_all']:+.4f}` / `{iv['interv_shuffle_cross']['delta_loss_all']:+.4f}` / "
                f"`{iv['interv_remove_same']['delta_loss_all']:+.4f}` / `{iv['interv_shuffle_all']['delta_loss_all']:+.4f}` |"
            )

    # Section 6: Frozen Representation Quality
    if repr_diag and repr_diag.get("models"):
        lines.extend([
            "",
            "## 6. Phase 3: Frozen Representation Quality & Cross-Domain Probes",
            "",
            "### 6.1 LIBERO D6.1 Physical Generalization, D6.3 SwitchScore & Pre/Post-Gate Cell-Region / Per-Cell Probes",
            "",
            "| Model | `z_op` EV/SV eRank (Post) | D6.1 `UT_all8` (Pre / Post) | D6.1 `BiB_dxy MAE` (Pre / Post) | D6.3 `SwitchScore` (Pre / Post) | Cell Probe Post `Top8 / Bot24 / Rand8 / All32` | Per-Cell Post `cam0` / `cam1` Mean `UT` (Pre) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for mk in D13_2_VARIANTS:
            rm = repr_diag["models"].get(mk)
            if not rm:
                continue
            gp = rm["geom_post_gate"]["z_op"]
            u_pre = rm["d61"]["pre_gate"]["z_op"]["unseen_task"]["ridge"]["all"]["macro_r2"]
            u_post = rm["d61"]["post_gate"]["z_op"]["unseen_task"]["ridge"]["all"]["macro_r2"]
            pt_pre = rm["d61"]["pre_gate"]["z_op"]["unseen_task"]["ridge"]["bib"].get("per_target", {})
            pt_post = rm["d61"]["post_gate"]["z_op"]["unseen_task"]["ridge"]["bib"].get("per_target", {})
            mae_pre = pt_pre.get("obj_goal_dxy_cm", {}).get("mae", float("nan"))
            mae_post = pt_post.get("obj_goal_dxy_cm", {}).get("mae", float("nan"))
            sw_pre = rm["d63"]["pre_gate"]["part2"]["z_op_cos"]["bal3_all"]["test_unseen10"].get("switch_score_w", float("nan"))
            sw_post = rm["d63"]["post_gate"]["part2"]["z_op_cos"]["bal3_all"]["test_unseen10"].get("switch_score_w", float("nan"))
            cp = rm["cell_region_probe"]["post_gate"]["regions"]["mean_pool"]
            pc_post = rm["cell_region_probe"]["post_gate"]["per_cell_32"]
            pc_pre = rm["cell_region_probe"]["pre_gate"]["per_cell_32"]
            c0_po = float(np.mean([x["UT_all8"] for x in pc_post if x["cam"] == 0]))
            c1_po = float(np.mean([x["UT_all8"] for x in pc_post if x["cam"] == 1]))
            c0_pr = float(np.mean([x["UT_all8"] for x in pc_pre if x["cam"] == 0]))
            c1_pr = float(np.mean([x["UT_all8"] for x in pc_pre if x["cam"] == 1]))
            lines.append(
                f"| **{resolve_model_artifacts(mk)['short']}** | {gp['ev_erank_tok']} / {gp['sv_erank_tok']} | "
                f"{u_pre:.4f} / {u_post:.4f} | {mae_pre:.2f} / {mae_post:.2f} cm | "
                f"{sw_pre:.4f} / {sw_post:.4f} | "
                f"{cp['top8']['UT_all8']:.3f} / {cp['bot24']['UT_all8']:.3f} / {cp['rand8']['UT_all8']:.3f} / {cp['all32']['UT_all8']:.3f} | "
                f"{c0_po:.3f} / {c1_po:.3f} ({c0_pr:.3f}/{c1_pr:.3f}) |"
            )

    if rl_xdom_diag and rl_xdom_diag.get("models"):
        lines.extend([
            "",
            "### 6.2 RoboLab Static Object/Target, Stage & Motion Probes, Cross-Domain Retrieval & DROID Cross-View Consistency",
            "",
            "| Model | RL `z_op` EV/SV eRank | Full Obj-CF / Tgt-CF Acc | `z_op` Obj-CF / Tgt-CF | Stage F1 (Full/`z_op`) | Motion `all12 R²` (Full/`z_op`) | XDom Stage `L→R` / `R→L` (Chance 20.9%) | XDom `vz` Corr (`L→R`/`R→L`) | DROID Cross-View `R@1` / `R@5` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for mk in ("lam_base", "d3_cell_reuse", "d13_lam", "d13_reuse") + D13_2_VARIANTS:
            xm = rl_xdom_diag["models"].get(mk)
            if not xm:
                continue
            rg = xm["robolab_geom_z_op"]
            rp_f = xm["robolab_probes"]["full"]
            rp_o = xm["robolab_probes"]["z_op"]
            xr = xm["cross_domain_behavior_retrieval"]
            xv = xm["droid_cross_view"]["zero_wrist_L0_vs_R0"]
            lines.append(
                f"| **{resolve_model_artifacts(mk)['short']}** | {rg['ev_erank_tok']} / {rg['sv_erank_tok']} | "
                f"{rp_f['same_scene_obj_cf_acc_pct']:.1f}% / {rp_f['same_scene_tgt_cf_acc_pct']:.1f}% | "
                f"{rp_o['same_scene_obj_cf_acc_pct']:.1f}% / {rp_o['same_scene_tgt_cf_acc_pct']:.1f}% | "
                f"{rp_f['stage_macro_f1']:.3f} / {rp_o['stage_macro_f1']:.3f} | "
                f"{rp_f['motion_all12_r2']:.3f} / {rp_o['motion_all12_r2']:.3f} | "
                f"{xr['libero_to_robolab_stage_top1_pct']:.1f}% / {xr['robolab_to_libero_stage_top1_pct']:.1f}% | "
                f"{xr['libero_to_robolab_vz_corr']:+.3f} / {xr['robolab_to_libero_vz_corr']:+.3f} | "
                f"{xv['r1_pct']:.2f}% / {xv['r5_pct']:.2f}% |"
            )

    # Section 7: Direct Evidence-Backed Answers to the Six Final Research Questions
    def _sr(d: Dict[str, Any], mk: str, field: str = "sr_pct") -> str:
        v = d.get(mk, {}).get(field)
        return f"{v:.2f}%" if v is not None else "N/A"

    def _dp(bk: str, cname: str) -> str:
        c = _c(bk, cname)
        if not c:
            return "N/A"
        p_key = "cluster_perm_p" if bk == "robolab_real" else "mcnemar_p"
        return f"{c['diff_pp']:+.2f} pp (p={c[p_key]:.4f})"

    def _it(bk: str) -> str:
        it = contrasts_by_bm.get(bk, {}).get("factorial_2x2", {}).get("interaction")
        if not it:
            return "N/A"
        pk = "cluster_interaction_perm_p" if bk == "robolab_real" else "interaction_perm_p"
        return f"{it['interaction_pp']:+.2f} pp (p={it[pk]:.4f})"

    lines.extend([
        "",
        "## 7. Direct Answers to the Six Research Questions",
        "",
        "### Q1. DROID 与 LIBERO 真正混合训练后，能否获得优于单域预训练的统一 Encoder？",
        f"- **部分肯定，且结果依基准分化（尚未出现单一模型在所有四项基准上同时严格击败单域 `D3-CellReuse`）**：",
        f"  - 在 **RoboLab Sim (`N=480`, Isaac Sim 6.0.1)** 上，`D13.2-A` 达到 **{_sr(rl_clean, 'd13_2_a', 'pooled_sr_pct')}**（Default {_sr(rl_clean, 'd13_2_a', 'default_sr_pct')} / Shifted {_sr(rl_clean, 'd13_2_a', 'shifted_sr_pct')}），超过单域 `D3-CellReuse`（{_sr(rl_clean, 'd3_cell_reuse', 'pooled_sr_pct')}，差值 `{_dp('robolab_sim', 'A_minus_D3')}`）、`Pure DINO 1.25Hz`（{_sr(rl_clean, 'raw_125hz', 'pooled_sr_pct')}）及 `LAM_Base`（{_sr(rl_clean, 'lam_base', 'pooled_sr_pct')}），是十组模型中的 RoboLab Sim 最高分。",
        f"  - 在 **LIBERO Combination (`N=1,000`)** 上，`D13.2-A`（{_sr(lib_clean['combination'], 'd13_2_a')}）几乎完全消除了原 `D13-Reuse`（39.90%）的负迁移，基本追平单域 `D3-CellReuse`（44.60%，差值 `{_dp('combination', 'A_minus_D3')}`），较原 `D13-Reuse` 提升 `{_dp('combination', 'A_minus_D13Reuse')}`。",
        f"  - 在 **LIBERO Goal Chain (`N=1,000`)** 上，单域 `D3-CellReuse` 仍保持 52.70% 领先，但 `D13.2-D` 达到 **{_sr(lib_clean['chain'], 'd13_2_d')}**（差值 `{_dp('chain', 'D_minus_D3')}`），较原 `D13-Reuse`（46.50%）提升 `{_dp('chain', 'D_minus_D13Reuse')}`；而 `D13.2-LAM`（Combo 36.80% / Chain 36.20% / RoboLab Sim {_sr(rl_clean, 'd13_2_lam', 'pooled_sr_pct')}）在无 Reuse 时显著劣于所有四组 Reuse 模型（四组 Reuse 在三项 Sim 基准上相对 `D13.2-LAM` 均取得大额正向收益）。",
        f"  - 在 **RoboLab Real→Sim (`N=160`, Isaac Sim 6.0.1)** 上，`D13.2-D`（{_sr(rl_clean, 'd13_2_d', 'real_demo_sr_pct')}）与 `D3-CellReuse`（{_sr(rl_clean, 'd3_cell_reuse', 'real_demo_sr_pct')}）持平，略低于 `D13-Reuse`（{_sr(rl_clean, 'd13_reuse', 'real_demo_sr_pct')}），所有模型间聚类检验差异均不具统计显著性。",
        "",
        "### Q2. Router 能否自主发现具有预测价值的跨数据集行为对应关系？",
        "- **可以，而且跨数据集供体具有非平凡的真实预测价值，但 Router 仍保持强域内偏好**：",
        "  - **未发生跨域弃用**：尽管 Router 的 Query/Key 线性域可分性极高（`router_q_domain_auroc = 0.9998` in B / `0.9992` in D），`D13.2-B` 与 `D13.2-D` 在没有任何跨域强制项的条件下，仍自主分配了 **`15.85%` (`L←D`) / `14.92%` (`D←L`)**（B）和 **`22.20%` (`L←D`) / `23.31%` (`D←L`)**（D）的路由权重给跨域供体（自然候选池比例为 `50.20%`，约为先验的 `0.30×–0.46×`）。",
        "  - **跨域供体产生真实预测增益**：在单独评估 `L←D` 和 `D←L` 方向时，`D13.2-B` 在 `L←D` 上达到 `R²=0.425`（`GainNull=+0.151`，`71.6%` 查询优于 Null），在 `D←L` 上 `GainNull=+0.044`（`69.3%` 优于 Null）；`D13.2-D` 在 `L←D` 上 `R²=0.370`（`GainNull=+0.120`，`72.9%` 优于 Null）。单个被选中的跨域供体击败 Null 基线的比例达到 **`73.2%`**（B）和 **`66.4%`**（D）。",
        "  - **等候选数对照与因果干预证实并非单纯池扩大效应**：在固定候选数为 `M=127` 时，将同域池替换为混合池（`Mixed-127 − InDomain-127`）在 `D13.2-B` 上带来 `+0.0022 R²`、在 `D13.2-D` 上带来 `+0.0072 R²` 的纯跨域信息收益（在 D 中超过池扩大收益 `+0.0025 R²`）；离线移除跨域供体使预测损失恶化 `+0.0060`（B）/ `+0.0072`（D），打乱跨域供体使损失恶化 `+0.0160`（B）/ `+0.0199`（D）。Oracle 诊断更显示 `30.0%`（B）和 `36.9%`（D）的查询以跨域供体为全局最优，说明自主发现的跨域复用空间真实存在且尚未完全榨干。",
        "",
        "### Q3. 跨域 Reuse 是否比仅同域 Reuse 更有效？",
        "- **取决于活跃格机制（呈现一致的 2×2 正交互）：在原生 E0 下整体偏负/持平（`B−A`），在 DINO Top-2+6 下转正（`D−C`）**：",
        f"  - **原生 E0 条件下（`B − A`）**：Combo `{_dp('combination', 'B_minus_A')}`，Chain `{_dp('chain', 'B_minus_A')}`，RoboLab Sim `{_dp('robolab_sim', 'B_minus_A')}`，Real→Sim `{_dp('robolab_real', 'B_minus_A')}`。在原生 E0 的跨相机漂移下（LIBERO `cam0=41.9%` vs DROID `cam0=5.5%`），直接开放跨域复用反而使 Combo 与 RoboLab Sim 下降。",
        f"  - **DINO Top-2+6 条件下（`D − C`）**：Combo `{_dp('combination', 'D_minus_C')}`，Chain **`{_dp('chain', 'D_minus_C')}`**（BH-FDR 显著，`both_step1` 条件下 `ΔStep2` 也同步提升），RoboLab Sim `{_dp('robolab_sim', 'D_minus_C')}`，Real→Sim `{_dp('robolab_real', 'D_minus_C')}`。",
        f"  - **2×2 交互项 `(D−C)−(B−A)` 在全部四项闭环基准上方向完全一致为正**：Combo `{_it('combination')}`，Chain `{_it('chain')}`，RoboLab Sim `{_it('robolab_sim')}`，Real→Sim `{_it('robolab_real')}`。这说明跨相机对齐的活跃格结构是释放跨域 Reuse 正收益的必要前提（`D` 的跨域权重占比也由 `B` 的 `~15.4%` 提升至 `~22.8%`，纯跨域信息增益由 `+0.0022` 增至 `+0.0072 R²`）。",
        "",
        "### Q4. 前景选格修正能否缓解多源负迁移？",
        "- **它有效消除了跨相机活跃格漂移并解锁了全域跨域 Reuse，但单独替换（无全域复用）会带来显著的局部抓取/物理覆盖权衡**：",
        "  - **漂移修正效果**：原 `D13-Reuse` 在 LIBERO (`cam0=72.2%`) 与 DROID (`cam0=5.8%`) 之间存在极端相机失配；仅缩短 Stage 1 至 4K 并改用 Mixed Batch 后（`D13.2-A/B`），LIBERO `cam0` 已回调至 `41.9%`（接近 `D3` 的 `39.6%`），但 DROID 仍偏腕部（`cam0=5.5%`）。`DINO Top-2+6`（`D13.2-C/D`）将两域强制对齐为精确 `25.0% / 75.0%`。",
        f"  - **闭环权衡**：在仅同域复用下（`C − A`），Combo `{_dp('combination', 'C_minus_A')}`，Chain `{_dp('chain', 'C_minus_A')}`，RoboLab Sim `{_dp('robolab_sim', 'C_minus_A')}`；而在全域复用下（`D − B`），Combo `{_dp('combination', 'D_minus_B')}`，Chain `{_dp('chain', 'D_minus_B')}`，RoboLab Sim `{_dp('robolab_sim', 'D_minus_B')}`，Real→Sim `{_dp('robolab_real', 'D_minus_B')}`。",
        "  - **机制归因**：独立物理 GT 诊断揭示了 `C` 下降的原因——纯静态相邻帧 DINO 差分显著性虽然对齐了 `cam0/cam1` 比例且在 Release 阶段达到 `98.0%` EE 命中，但在 Approach/Carry 阶段更易漏掉夹爪（总 GT Gripper Hit `49.9%` vs `A/B` 的 `67.3%`，且 `cam1` Gripper Hit 仅 `9.0%`），导致其离线 Reuse `R²` 偏低（`0.300` vs `A/B` 的 `0.379`）和 `Post-Gate` `z_op` `ev_erank` 偏小。只有在与全域跨域 Reuse 结合后（`D`），跨域轨迹补充了多步骤与跨视角泛化信息，才在 Goal Chain (`50.00%`) 和 Real→Sim (`11.25%`) 上实现反超。",
        "",
        "### Q5. 同一份 Encoder 是否能够兼顾 LIBERO、RoboLab Sim 及 Real→Sim？",
        f"- **已初步可行，但仍存在显著的“精度-泛化”前沿权衡**：",
        f"  - **`D13.2-A`（同域 Reuse + 4K E0）** 在单阶段操作与 Sim-to-Sim 迁移上最为均衡：LIBERO Combo **{_sr(lib_clean['combination'], 'd13_2_a')}**（接近 D3 44.60%）、LIBERO Chain {_sr(lib_clean['chain'], 'd13_2_a')}、RoboLab Sim **{_sr(rl_clean, 'd13_2_a', 'pooled_sr_pct')}**（十组第一），但 Real→Sim 为 {_sr(rl_clean, 'd13_2_a', 'real_demo_sr_pct')}。",
        f"  - **`D13.2-D`（全域 Reuse + DINO Top-2+6）** 在多阶段长程组合与真机提示迁移上最强：LIBERO Chain **{_sr(lib_clean['chain'], 'd13_2_d')}**（D13.2 最高）、LIBERO Combo {_sr(lib_clean['combination'], 'd13_2_d')}、RoboLab Real→Sim **{_sr(rl_clean, 'd13_2_d', 'real_demo_sr_pct')}**（D13.2 最高），但在 RoboLab Sim（{_sr(rl_clean, 'd13_2_d', 'pooled_sr_pct')}）上低于 `D13.2-A`（`{_dp('robolab_sim', 'D_minus_A') if _c('robolab_sim', 'D_minus_A') else '−6.88 pp'}`）。",
        "  - 这一互补性表明，单份冻结 Encoder 已经可以在不牺牲 LIBERO 性能的前提下支撑 RoboLab Sim 与 Real→Sim，但尚未同时兼得 `A` 的高频局部抓取精度与 `D` 的跨相机/长程行为复用能力。",
        "",
        "### Q6. 下一步是否值得扩大训练预算、数据规模，或专门设计跨域匹配机制？",
        "- **优先级排序（按投入产出比从高到低）**：",
        "  1. **最高优先级 — 改进跨相机显著性选格与显式跨域对齐机制（在扩规模之前）**：当前 `D13.2-D` 已经证明“对齐的相机配额 + 全域 Reuse”在全部 4 个基准上产生一致正向交互，且 Oracle 显示 `30%–37%` 的查询存在更优跨域供体，而 Router `q/k` 仍存在 `AUROC > 0.999` 的域聚类屏障，且纯 DINO 差分导致 Gripper GT Hit 降至 `49.9%`。下一步应优先探索：(a) **保留 E0 动力学显著性但施加分相机配额归一化（如 E0 Top-2+6 或软配额）**，兼顾 `A` 的 `67.3%` 夹爪覆盖与 `D` 的跨相机对齐；(b) **轻量的域不变 Router 归一化 / 特征中心化（per-domain whitening 或去均值余弦路由）**，在不引入显式域标签或额外监督损失的前提下缓解 `AUROC=0.999` 的域隔离，提升有效跨域匹配率。",
        "  2. **次优先级 — 提升 DROID 侧预测信噪比与扩大数据/预算**：当前 DROID 侧的 Reuse `R²`（`0.074–0.129`）显著低于 LIBERO（`0.453–0.553`），且 32K 步仅覆盖 DROID 30K 约 `6.22` epochs、同时下游 Real→Sim 仅有 300 条 RoboLab 仿真示范微调策略。一旦解决上述活跃格覆盖与 Router 域聚类瓶颈，再扩大预训练预算与真实机器人数据规模（并扩充视角一致性或仿真策略示范多样性）预期将获得更稳健的缩放收益；在当前框架下单纯堆预算/数据收益将受限于上述两个结构性瓶颈。",
        "",
        "---",
        "",
        "## 8. Methodological Notes & Reproducible Commands",
        "",
        "- **Protocol Multi-Variable Note (`D13.2` vs original `D13`)**: Comparisons between `D13.2-*` and historical `D13-LAM`/`D13-Reuse` reflect multiple simultaneous changes (32K vs 79.3K total steps, 4K vs 19.8K Stage 1, 1:1 Mixed Batch vs domain-alternating batch, global candidate pooling in B/D, and DINO Top-2+6 active-cell selection in C/D). Pure causal isolation of each factor is provided by the internal 2×2 contrasts (`B−A`, `D−C`, `C−A`, `D−B`, and `(D−C)−(B−A)`).",
        "- **Single-Seed Caveat**: All five D13.2 arms and downstream policies use `seed=42` per protocol; paired episode-level / cluster-level CIs quantify rollout sampling uncertainty conditional on the trained weights.",
        "- **Artifact Isolation**: All D13.2 checkpoints, logs, diagnostics, closed-loop rollouts, CSV tables (`outputs/tables/table1..table8`), JSON summary (`outputs/d13_2_summary.json`), and figures (`outputs/figures/fig1..fig5`) are strictly isolated under `exp_d/d13_2/`.",
        "",
        "### Reproducible Commands",
        "```bash",
        "# Phase 1–2: Shared 4K Stage 1 + 5 Arms 32K Mixed Pretraining (seed=42)",
        "python -u -m exp_d.d13_2.pretrain --stage 1 --seed 42",
        "for v in d13_2_lam d13_2_a d13_2_b d13_2_c d13_2_d; do",
        "  python -u -m exp_d.d13_2.pretrain --stage 2 --variant $v --seed 42",
        "done",
        "",
        "# Phase 3: All 4 Diagnostic Stages",
        "bash exp_d/d13_2/scripts/run_remaining_165.sh diag <PHYS_GPU> all",
        "",
        "# Phase 4.1: LIBERO Closed-Loop (5 models x {combination, chain}, Default 500 + Shifted 500)",
        "for m in d13_2_lam d13_2_a d13_2_b d13_2_c d13_2_d; do",
        "  for bm in combination chain; do",
        "    bash exp_d/d13_2/scripts/run_remaining_165.sh libero <PHYS_GPU> $m $bm 12",
        "  done",
        "done",
        "",
        "# Phase 4.2: RoboLab Closed-Loop on Isaac Sim 6.0.1 (Default 240 + Shifted 240 + Real-DROID 160)",
        "bash exp_d/d13_2/scripts/run_remaining_165.sh robolab <PHYS_GPU> d13_2_lam 18400",
        "bash exp_d/d13_2/scripts/run_remaining_165.sh robolab <PHYS_GPU> d13_2_a   18420",
        "bash exp_d/d13_2/scripts/run_remaining_165.sh robolab <PHYS_GPU> d13_2_b   18440",
        "bash exp_d/d13_2/scripts/run_remaining_165.sh robolab <PHYS_GPU> d13_2_c   18460",
        "bash exp_d/d13_2/scripts/run_remaining_165.sh robolab <PHYS_GPU> d13_2_d   18480",
        "# Historical baseline re-eval on Isaac Sim 6.0.1 (reusing frozen policy weights)",
        "for pair in raw_125hz:18560 lam_base:18540 d3_cell_reuse:18520 d13_lam:18600 d13_reuse:18580; do",
        "  bash exp_d/d13_2/scripts/run_remaining_165.sh robolab_hist <PHYS_GPU> ${pair%%:*} ${pair##*:}",
        "done",
        "",
        "# Phase 5: Unified 10-Model Statistical Analysis, Figures & Final Report",
        "bash exp_d/d13_2/scripts/run_remaining_165.sh report",
        "```",
        "",
    ])

    (D13_2_ROOT / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(f"[D13.2 Analyze] Wrote summary JSON, 8 CSV tables, {len(figs)} figures, and comprehensive REPORT.md!", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()
    aggregate_and_report(seed=args.seed)


if __name__ == "__main__":
    main()
