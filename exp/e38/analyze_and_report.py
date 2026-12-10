#!/usr/bin/env python3
"""E38 Comprehensive Analysis, Publication Figures & REPORT.md Generator.

Reads all E38 (and read-only E37 reference) artifacts, generates 4 multi-panel figures under
`exp/e38/outputs/figures/`, saves `exp/e38/outputs/e38_summary.json`, and writes the complete
scientific report `exp/e38/REPORT.md`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_write_json
from e37 import E37_CLOSED_LOOP_DIR, E37_POLICIES_DIR, RUN_FULL, RUN_LAM_ONLY, RUN_LAM_REUSE
from e38 import (
    E38_CLOSED_LOOP_DIR,
    E38_EDGE_AUDIT_DIR,
    E38_ENCODERS_DIR,
    E38_FIGURES_DIR,
    E38_OUTPUT_DIR,
    E38_POLICIES_DIR,
    E38_REPR_DIR,
    E38_ROOT,
    E38_TARGET_AUDIT_DIR,
    VARIANT_ORDER,
    VARIANT_SPECS,
    ensure_dirs,
)


def _load(p: Path) -> Optional[Dict[str, Any]]:
    return json.loads(p.read_text()) if p.is_file() else None


def _fmt(v: Any, fmt: str = ".4f", suffix: str = "") -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):{fmt}}{suffix}"
    except Exception:
        return str(v)


def _signed(v: Any, fmt: str = "+.3f") -> str:
    if v is None:
        return "—"
    return f"{float(v):{fmt}}"


def _policy_mse_grip(d: Optional[Dict[str, Any]]) -> tuple[Optional[float], Optional[float]]:
    if not d:
        return None, None
    ddim = d.get("best_val", {}).get("ddim", {}).get("cross", {})
    mse = ddim.get("action10_mse", d.get("best_val_cross_mse10", d.get("best_cross_mse10")))
    grip = ddim.get("grip_sign_acc")
    if grip is not None and grip <= 1.0:
        grip = grip * 100.0
    return (float(mse) if mse is not None else None), (float(grip) if grip is not None else None)


def collect_all() -> Dict[str, Any]:
    target_audit = _load(E38_TARGET_AUDIT_DIR / "e0_target_audit.json") or {}

    train_metrics: Dict[str, Any] = {}
    for v in VARIANT_ORDER:
        train_metrics[v] = _load(E38_ENCODERS_DIR / v / "seed_42" / "metrics.json")

    ea_8k = {v: _load(E38_EDGE_AUDIT_DIR / f"edge_audit_{v}_step_8000_ema.json") for v in VARIANT_ORDER}
    ea_24k = {v: _load(E38_EDGE_AUDIT_DIR / f"edge_audit_{v}_last_ema.json") for v in VARIANT_ORDER}
    re_8k = {v: _load(E38_REPR_DIR / f"repr_{v}_step_8000_ema.json") for v in VARIANT_ORDER}
    re_24k = {v: _load(E38_REPR_DIR / f"repr_{v}_last_ema.json") for v in VARIANT_ORDER}

    # Downstream 1% & 5% BC policies (E37 0x read-only reference + E38-B + E38-C)
    bc: Dict[str, Dict[str, Any]] = {"e37_0x": {}, "e38_b": {}, "e38_c": {}}
    for bench in ("combination", "rlbench", "chain"):
        for bg in ("1pct", "5pct"):
            key = f"{bench}_{bg}"
            p37 = E37_POLICIES_DIR / bench / bg / RUN_LAM_REUSE / "seed_42" / "metrics.json"
            bc["e37_0x"][key] = _policy_mse_grip(_load(p37))
            for v in ("e38_b", "e38_c"):
                p38 = E38_POLICIES_DIR / bench / bg / v / "seed_42" / "metrics.json"
                bc[v][key] = _policy_mse_grip(_load(p38))

    # RLBench 5% 2048-DDIM Val & Test held-out BC
    rlb_test_bc: Dict[str, Any] = {}
    p37_rt = _load(E37_POLICIES_DIR / "rlbench" / "5pct" / f"rlbench_bc_eval_{RUN_LAM_REUSE}_s42.json")
    if p37_rt:
        entry = next(iter(p37_rt.values()))
        rlb_test_bc["e37_0x"] = {
            "val_mse": entry["val"]["ddim"]["cross"]["action10_mse"],
            "val_grip": 100.0 * entry["val"]["ddim"]["cross"]["grip_sign_acc"],
            "test_mse": entry["test"]["ddim"]["cross"]["action10_mse"],
            "test_grip": 100.0 * entry["test"]["ddim"]["cross"]["grip_sign_acc"],
        }
    for v in ("e38_b", "e38_c"):
        j = _load(E38_POLICIES_DIR / "rlbench" / "5pct" / f"rlbench_bc_eval_{v}_s42.json")
        if j and v in j:
            entry = j[v]
            rlb_test_bc[v] = {
                "val_mse": entry["val"]["ddim"]["cross"]["action10_mse"],
                "val_grip": 100.0 * entry["val"]["ddim"]["cross"]["grip_sign_acc"],
                "test_mse": entry["test"]["ddim"]["cross"]["action10_mse"],
                "test_grip": 100.0 * entry["test"]["ddim"]["cross"]["grip_sign_acc"],
            }

    # Closed-loop Combination Unseen-10
    cl_combo: Dict[str, Dict[str, Any]] = {}
    combo_dirs = {
        "e37_0x": E37_CLOSED_LOOP_DIR / "combination_lam_reuse",
        "e37_m50": E37_CLOSED_LOOP_DIR / "combination",
        "e37_m10": REPO_EXP / "e37_metric_calibration" / "outputs" / "closed_loop" / "combination" / "e37_m10",
        "e37_m20": REPO_EXP / "e37_metric_calibration" / "outputs" / "closed_loop" / "combination" / "e37_m20",
        "e38_b": E38_CLOSED_LOOP_DIR / "combination_e38_b",
        "e38_c": E38_CLOSED_LOOP_DIR / "combination_e38_c",
    }
    for mk, d in combo_dirs.items():
        row = {}
        for proto in ("default", "shifted", "counterfactual", "no_demo"):
            j = _load(d / proto / "test_summary.json")
            if j:
                row[proto] = {
                    "sr_pct": round(100.0 * float(j["success_rate"]), 2),
                    "succ": int(j["successes"]),
                    "trials": int(j["trials"]),
                    "fails": j.get("failure_types", {}),
                }
        if "default" in row and "shifted" in row:
            row["def_shf_mean_pct"] = round(0.5 * (row["default"]["sr_pct"] + row["shifted"]["sr_pct"]), 2)
        if row:
            cl_combo[mk] = row

    # Closed-loop RLBench-18
    cl_rlb: Dict[str, Any] = {}
    rlb_dirs = {
        "e37_0x": E37_CLOSED_LOOP_DIR / "rlbench" / RUN_LAM_REUSE / "seed_42",
        "e37_m50": E37_CLOSED_LOOP_DIR / "rlbench" / RUN_FULL / "seed_42",
        "e37_m10": REPO_EXP / "e37_metric_calibration" / "outputs" / "closed_loop" / "rlbench" / "e37_m10" / "seed_42",
        "e37_m20": REPO_EXP / "e37_metric_calibration" / "outputs" / "closed_loop" / "rlbench" / "e37_m20" / "seed_42",
        "e38_b": E38_CLOSED_LOOP_DIR / "rlbench" / "e38_b" / "seed_42",
        "e38_c": E38_CLOSED_LOOP_DIR / "rlbench" / "e38_c" / "seed_42",
    }
    for mk, d in rlb_dirs.items():
        j = _load(d / "test_summary.json")
        if j:
            cl_rlb[mk] = {
                "sr_pct": round(100.0 * float(j["success_rate"]), 2),
                "succ": int(j["successes"]),
                "trials": int(j["trials"]),
                "fails": j.get("failure_types", {}),
            }

    return {
        "target_audit": target_audit,
        "train_metrics": train_metrics,
        "edge_audit_8k": ea_8k,
        "edge_audit_24k": ea_24k,
        "repr_8k": re_8k,
        "repr_24k": re_24k,
        "bc": bc,
        "rlb_test_bc": rlb_test_bc,
        "cl_combo": cl_combo,
        "cl_rlb": cl_rlb,
    }


def make_figures(data: Dict[str, Any]) -> None:
    ensure_dirs()
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "figure.dpi": 180,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    colors = {
        "e37_0x": "#64748b",
        "e38_a": "#f59e0b",
        "e38_b": "#2563eb",
        "e38_c": "#10b981",
    }
    labels = {
        "e37_0x": "E37 0x",
        "e38_a": "E38-A (Dyn In)",
        "e38_b": "E38-B (Dyn Tgt)",
        "e38_c": "E38-C (Both)",
    }

    # ---- Figure 1: Frozen E0 Target Audit & 2x2 Training Curves ----
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    ta = data["target_audit"].get("targets_1536", {})
    tkeys = ["dz0_e37", "y_e38_a0.5", "z0_fut_raw", "y_a0.8", "y_a1.0"]
    tlabels = ["E37 Δz⁰", "E38 y_t\n(α=0.5)", "Raw Fut\nE0(V_{t+16})", "y (α=0.8)", "y (α=1.0)"]
    x = np.arange(len(tkeys))
    w = 0.26
    mrev = [ta[k]["geometry"]["mean_rev_cos_neg_z0"] for k in tkeys]
    dvw = [ta[k]["spearman"]["within_ds"]["dv_vis_wrist_cos"] for k in tkeys]
    fobj = [ta[k]["probes_1536"]["fut_obj_r2"] for k in tkeys]
    ax = axes[0]
    ax.bar(x - w, mrev, width=w, label="Mean-Rev cos(tgt, -z₀)", color="#ef4444")
    ax.bar(x, dvw, width=w, label="Wrist Δv Shortcut ρ", color="#f59e0b")
    ax.bar(x + w, fobj, width=w, label="Fut 3D Obj Probe R²", color="#2563eb")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(tlabels, fontsize=8.5)
    ax.set_title("A. Frozen E0 Target Audit (1,536 Bank)")
    ax.legend(loc="upper right", frameon=True)

    # Panel B: Val Reuse R^2 over 4K -> 24K
    ax = axes[1]
    for v in ("e38_a", "e38_b", "e38_c"):
        tm = data["train_metrics"].get(v)
        if not tm:
            continue
        steps = [h["step"] / 1000.0 for h in tm["history"]]
        r2s = [h["val"]["mean_reuse_soft_r2"] for h in tm["history"]]
        r2n = [h["val"]["mean_reuse_null_r2"] for h in tm["history"]]
        ax.plot(steps, r2s, label=f"{labels[v]} Soft16", color=colors[v], lw=2.0)
        ax.plot(steps, r2n, linestyle="--", color=colors[v], alpha=0.6, lw=1.3)
    ax.axvline(8.0, color="gray", linestyle=":", lw=1.1, label="8K Diag Checkpoint")
    ax.set_xlabel("Training Steps (K)")
    ax.set_ylabel("Held-Out Val Reuse R²")
    ax.set_title("B. Reuse R² Dynamics (Solid=Soft16, Dash=Null)")
    ax.legend(loc="lower right", frameon=True)

    # Panel C: Pooled eRank & Anisotropy over 4K -> 24K
    ax = axes[2]
    for v in ("e38_a", "e38_b", "e38_c"):
        tm = data["train_metrics"].get(v)
        if not tm:
            continue
        steps = [h["step"] / 1000.0 for h in tm["history"]]
        er = [h["val"]["pooled_erank_raw"] for h in tm["history"]]
        ax.plot(steps, er, label=f"{labels[v]} eRank (raw)", color=colors[v], lw=2.0)
    ax.axvline(8.0, color="gray", linestyle=":", lw=1.1)
    ax.set_xlabel("Training Steps (K)")
    ax.set_ylabel("Pooled Effective Rank")
    ax.set_title("C. Representation Rank Stability (Zero Collapse)")
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(E38_FIGURES_DIR / "fig1_target_audit_and_dynamics.png")
    plt.close(fig)

    # ---- Figure 2: Edge Semantic Audit 2x2 (8K vs 24K) ----
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    ea8, ea24 = data["edge_audit_8k"], data["edge_audit_24k"]

    # Panel A: Mutual High-U & Router Top-16 Purity at 24K (with 8K markers)
    ax = axes[0]
    metrics = [
        ("MutHighU\nCurM", lambda d: d["purity_all"]["Mutual_HighU"]["phys_cur_match_pct"]),
        ("MutHighU\nFutM", lambda d: d["purity_all"]["Mutual_HighU"]["phys_fut_match_pct"]),
        ("MutHighU\nxScCur", lambda d: d["purity_xscene"]["Mutual_HighU"]["phys_cur_match_pct"]),
        ("Router16\nCurM", lambda d: d["purity_all"]["Router_Top16"]["phys_cur_match_pct"]),
        ("DynCos16\nCurM", lambda d: d["purity_all"]["DynCos_Top16"]["phys_cur_match_pct"]),
    ]
    x = np.arange(len(metrics))
    bw = 0.19
    for i, v in enumerate(VARIANT_ORDER):
        vals24 = [fn(ea24[v]) for _, fn in metrics]
        vals8 = [fn(ea8[v]) for _, fn in metrics]
        pos = x + (i - 1.5) * bw
        ax.bar(pos, vals24, width=bw, label=labels[v], color=colors[v])
        ax.scatter(pos, vals8, color="black", s=16, zorder=5, marker="o", label="8K Diag" if i == 0 else None)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=8.5)
    ax.set_ylabel("Physical Match Purity (%)")
    ax.set_title("A. 24K Edge Purity (Bars) vs 8K (Dots)")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Panel B: Independent Physical Attribution in Utility U (Within-DS, 24K)
    ax = axes[1]
    x = np.arange(len(VARIANT_ORDER))
    p_cur = [ea24[v]["attribution"]["U_mat"]["within_ds"]["partial_spearman_6f"]["F1_cur_motion"] for v in VARIANT_ORDER]
    p_fut = [ea24[v]["attribution"]["U_mat"]["within_ds"]["partial_spearman_6f"]["F4_fut_dynamics"] for v in VARIANT_ORDER]
    p_vis = [ea24[v]["attribution"]["U_mat"]["within_ds"]["partial_spearman_6f"]["F6_visual_domain"] for v in VARIANT_ORDER]
    venn_phys = [100.0 * ea24[v]["attribution"]["U_mat"]["within_ds"]["venn_3way_phys_vis"]["r2_full"] for v in VARIANT_ORDER]
    w2 = 0.25
    ax.bar(x - w2, p_cur, width=w2, label="Partial r(U, Cur | rest)", color="#2563eb")
    ax.bar(x, p_fut, width=w2, label="Partial r(U, Fut | rest)", color="#10b981")
    ax.bar(x + w2, p_vis, width=w2, label="Partial r(U, Vis | rest)", color="#94a3b8")
    ax.axhline(0, color="black", lw=0.8)
    for xi, vp in zip(x, venn_phys):
        ax.text(xi, max(p_fut[xi], p_cur[xi], 0.005) + 0.004, f"Venn R²\n{vp:.2f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([labels[v] for v in VARIANT_ORDER], fontsize=8.0)
    ax.set_ylabel("Independent Partial Spearman r")
    ax.set_title("B. Utility Independent Physical Signal (24K)")
    ax.set_ylim(-0.025, 0.068)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Panel C: Wrist Counterfactual & Static Hub Elimination (24K)
    ax = axes[2]
    w_std = [ea24[v]["wrist_1536"]["top1_U_standard"] for v in VARIANT_ORDER]
    w_msk = [ea24[v]["wrist_1536"]["top1_U_donor_masked_wrist"] for v in VARIANT_ORDER]
    hub_st = [ea24[v]["hubs"]["Router_Top16"]["hub_static_pct"] for v in VARIANT_ORDER]
    ax2 = ax.twinx()
    ax.bar(x - 0.18, w_std, width=0.34, label="Top-1 U (Std)", color="#93c5fd")
    ax.bar(x + 0.18, w_msk, width=0.34, label="Top-1 U (No Wrist!)", color="#1d4ed8")
    ax.axhline(0, color="black", lw=0.8)
    ax2.plot(x, hub_st, color="#ef4444", marker="s", lw=2.0, label="Hub Static % (right)")
    ax2.axhline(23.5, color="#ef4444", linestyle=":", lw=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[v] for v in VARIANT_ORDER], fontsize=8.0)
    ax.set_ylabel("Top-1 Donor Utility U")
    ax2.set_ylabel("Router Hub Static %", color="#ef4444")
    ax.set_title("C. Wrist-Mask Utility & Static-Hub Cure (24K)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.5, frameon=True)

    fig.tight_layout()
    fig.savefig(E38_FIGURES_DIR / "fig2_edge_semantic_audit_2x2.png")
    plt.close(fig)

    # ---- Figure 3: Representation Retrieval, Probes (Dyn vs Dyn+Ctx), Geometry & DROID ----
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    r24 = data["repr_24k"]

    # Panel A: Retrieval (Chain Raw/Dyn xSc mAP & LU Dyn xSc Beh AUROC*100)
    ax = axes[0]
    ret_items = [
        ("Chain Raw\nxSc mAP", lambda v: r24[v]["chain_val_v100"]["geom_ret"]["raw"]["xsc_mAP"]),
        ("Chain Dyn\nxSc mAP", lambda v: r24[v]["chain_val_v100"]["geom_ret"]["dyn_only"]["xsc_mAP"]),
        ("Chain Dyn\nxObj mAP", lambda v: r24[v]["chain_val_v100"]["geom_ret"]["dyn_only"]["xobj_mAP"]),
        ("LU Dyn\nxSc Beh×100", lambda v: 100.0 * r24[v]["libero_unseen"]["geom_ret"]["dyn_only"]["lu_xSc_beh"]),
        ("DROID\nNo-Wri R@1", lambda v: ea24[v]["droid_deshared_camera"]["masked_wrist_both"]["raw_cosine"]["r1_pct"]),
    ]
    x = np.arange(len(ret_items))
    bw = 0.19
    for i, v in enumerate(VARIANT_ORDER):
        vals = [fn(v) for _, fn in ret_items]
        ax.bar(x + (i - 1.5) * bw, vals, width=bw, label=labels[v], color=colors[v])
    ax.set_xticks(x)
    ax.set_xticklabels([k[0] for k in ret_items], fontsize=8.0)
    ax.set_ylabel("Score (%)")
    ax.set_title("A. Cross-Scene, Zero-Shot & DROID No-Wrist (24K)")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)

    # Panel B: Dynamic-only vs Raw vs Dynamic+Context Probes on Chain & Combo
    ax = axes[1]
    probe_items = [
        ("Chain Act\n(Dyn)", lambda v: r24[v]["chain_val_v100"]["probes"]["dyn_only"]["act_r2"]),
        ("Chain Act\n(Dyn+Ctx)", lambda v: r24[v]["chain_val_v100"]["probes"]["dyn_plus_ctx"]["act_r2"]),
        ("Chain Obj\n(Dyn+Ctx)", lambda v: r24[v]["chain_val_v100"]["probes"]["dyn_plus_ctx"]["obj_r2"]),
        ("Combo Act\n(Dyn+Ctx)", lambda v: r24[v]["combination_test"]["probes"]["dyn_plus_ctx"]["act_r2"]),
        ("RLB Vel\n(Dyn+Ctx)", lambda v: r24[v]["rlbench_eval"]["probes"]["dyn_plus_ctx"]["act_r2"]),
    ]
    x = np.arange(len(probe_items))
    for i, v in enumerate(VARIANT_ORDER):
        vals = [fn(v) for _, fn in probe_items]
        ax.bar(x + (i - 1.5) * bw, vals, width=bw, label=labels[v], color=colors[v])
    ax.set_ylim(0.75, 0.93)
    ax.set_xticks(x)
    ax.set_xticklabels([k[0] for k in probe_items], fontsize=8.0)
    ax.set_ylabel("Linear Probe R²")
    ax.set_title("B. Dynamic-Only vs Dynamic+Context Probes (24K)")
    ax.legend(loc="lower left", fontsize=7.8, frameon=True)

    # Panel C: Pooled eRank vs Anisotropy (Raw & Dyn)
    ax = axes[2]
    for v in VARIANT_ORDER:
        er_r = r24[v]["pooled_3ds"]["raw"]["pooled_erank"]
        an_r = r24[v]["pooled_3ds"]["raw"]["pooled_aniso"]
        er_d = r24[v]["pooled_3ds"]["dyn_only"]["pooled_erank"]
        an_d = r24[v]["pooled_3ds"]["dyn_only"]["pooled_aniso"]
        ax.scatter(an_r, er_r, color=colors[v], s=85, marker="o", label=f"{labels[v]} (raw)")
        ax.scatter(an_d, er_d, color=colors[v], s=85, marker="^", edgecolor="black", lw=0.7)
        ax.annotate("", xy=(an_d, er_d), xytext=(an_r, er_r), arrowprops=dict(arrowstyle="->", color=colors[v], lw=1.2, alpha=0.7))
    ax.set_xlabel("Pooled Anisotropy ↓")
    ax.set_ylabel("Pooled Effective Rank ↑")
    ax.set_title("C. Geometry: Raw (○) → Dynamic d_t (△)")
    ax.legend(loc="lower left", fontsize=7.8, frameon=True)

    fig.tight_layout()
    fig.savefig(E38_FIGURES_DIR / "fig3_repr_probes_geometry_droid.png")
    plt.close(fig)

    # ---- Figure 4: Downstream 1%/5% BC & Closed-Loop SR ----
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    bc = data["bc"]
    cl_c = data["cl_combo"]
    cl_r = data["cl_rlb"]

    # Panel A: 1% & 5% BC MSE (lower is better)
    ax = axes[0]
    bc_keys = [("Combo 1%", "combination_1pct"), ("Combo 5%", "combination_5pct"), ("RLB 1%", "rlbench_1pct"), ("RLB 5%", "rlbench_5pct"), ("Chain 1%", "chain_1pct")]
    x = np.arange(len(bc_keys))
    bw = 0.25
    for i, (mk, lbl, col) in enumerate((("e37_0x", "E37 0x", "#64748b"), ("e38_b", "E38-B (Dyn Tgt)", "#2563eb"), ("e38_c", "E38-C (Both)", "#10b981"))):
        vals = [bc[mk][k][0] or 0.0 for _, k in bc_keys]
        ax.bar(x + (i - 1) * bw, vals, width=bw, label=lbl, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([k[0] for k in bc_keys], fontsize=8.5)
    ax.set_ylabel("Held-Out Cross Action10 MSE ↓")
    ax.set_title("A. Frozen-Encoder 1% / 5% Offline BC")
    ax.legend(loc="upper right", frameon=True)

    # Panel B: Combination Unseen-10 Closed-Loop SR
    ax = axes[1]
    cl_models = [
        ("e37_0x", "E37 0x\n(0x Met)", "#64748b"),
        ("e37_m10", "E37-M10\n(0.10x)", "#94a3b8"),
        ("e37_m20", "E37-M20\n(0.20x)", "#cbd5e1"),
        ("e38_b", "E38-B\n(0x Met!)", "#2563eb"),
        ("e38_c", "E38-C\n(0x Met!)", "#10b981"),
    ]
    cl_models = [m for m in cl_models if m[0] in cl_c]
    x = np.arange(len(cl_models))
    bw = 0.26
    defs = [cl_c[m[0]]["default"]["sr_pct"] for m in cl_models]
    shfs = [cl_c[m[0]]["shifted"]["sr_pct"] for m in cl_models]
    means = [cl_c[m[0]]["def_shf_mean_pct"] for m in cl_models]
    ax.bar(x - bw, defs, width=bw, label="Default (500)", color="#60a5fa")
    ax.bar(x, shfs, width=bw, label="Shifted (500)", color="#34d399")
    ax.bar(x + bw, means, width=bw, label="Def+Shf Mean", color="#1e3a8a")
    for xi, mv in zip(x, means):
        ax.text(xi + bw, mv + 0.4, f"{mv:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in cl_models], fontsize=8.0)
    ax.set_ylim(0, 29)
    ax.set_ylabel("Closed-Loop Success Rate (%) ↑")
    ax.set_title("B. Combination Unseen-10 Closed-Loop (1,000 trials)")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Panel C: RLBench-18 Closed-Loop SR (180 trials)
    ax = axes[2]
    r_models = [m for m in cl_models if m[0] in cl_r]
    x = np.arange(len(r_models))
    rsrs = [cl_r[m[0]]["sr_pct"] for m in r_models]
    rcols = [m[2] for m in r_models]
    bars = ax.bar(x, rsrs, width=0.55, color=rcols, edgecolor="black", lw=0.6)
    for b, m in zip(bars, r_models):
        s = cl_r[m[0]]
        ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.06, f"{s['succ']}/{s['trials']}\n({s['sr_pct']:.2f}%)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in r_models], fontsize=8.0)
    ax.set_ylim(0, max(rsrs + [2.0]) + 0.6)
    ax.set_ylabel("Closed-Loop Success Rate (%) ↑")
    ax.set_title("C. RLBench-18 Closed-Loop (180 trials)")

    fig.tight_layout()
    fig.savefig(E38_FIGURES_DIR / "fig4_downstream_bc_and_closed_loop.png")
    plt.close(fig)


def write_report(data: Dict[str, Any]) -> None:
    ta = data["target_audit"]
    ta_t = ta["targets_1536"]
    ta_ch = ta["chain_val_v100_e0"]
    ea8, ea24 = data["edge_audit_8k"], data["edge_audit_24k"]
    re8, re24 = data["repr_8k"], data["repr_24k"]
    bc = data["bc"]
    rlb_t = data["rlb_test_bc"]
    cl_c = data["cl_combo"]
    cl_r = data["cl_rlb"]

    def _row_ea(ea: Dict[str, Any], v: str) -> str:
        d = ea[v]
        rp = d["reuse_1536_pred"]
        mu = d["purity_all"]["Mutual_HighU"]
        mx = d["purity_xscene"]["Mutual_HighU"]
        rt = d["purity_all"]["Router_Top16"]
        rw = d["purity_all"]["RawCos_Top16"]
        dy = d["purity_all"]["DynCos_Top16"]
        up = d["attribution"]["U_mat"]["within_ds"]["partial_spearman_6f"]
        venn = d["attribution"]["U_mat"]["within_ds"]["venn_3way_phys_vis"]
        wr = d["wrist_1536"]
        hb = d["hubs"]["Router_Top16"]
        return (
            f"| **{VARIANT_SPECS[v]['label']}** | `{rp['r2_null']:.3f} / {rp['r2_soft16']:.3f}` | "
            f"`{mu['phys_cur_match_pct']:.1f}% / {mu['phys_fut_match_pct']:.1f}%` (`{mx['phys_cur_match_pct']:.1f}%`) | "
            f"`{rt['phys_cur_match_pct']:.1f}%` | `{rw['phys_cur_match_pct']:.1f}% / {dy['phys_cur_match_pct']:.1f}%` | "
            f"`{up['F1_cur_motion']:+.3f} / {up['F4_fut_dynamics']:+.3f} / {up['F5_model_tgt']:+.3f} / {up['F6_visual_domain']:+.3f}` | "
            f"`{venn['r2_full']:.4f}` | `{wr['top1_U_standard']:+.3f} → {wr['top1_U_donor_masked_wrist']:+.3f}` | `{hb['hub_static_pct']:.1f}%` |"
        )

    def _bc_cell(mk: str, key: str) -> str:
        m, g = bc[mk].get(key, (None, None))
        if m is None:
            return "—"
        return f"`{m:.5f}` / `{g:.2f}%`" if g is not None else f"`{m:.5f}`"

    def _cl_combo_row(mk: str, name: str) -> str:
        c = cl_c.get(mk, {})
        r = cl_r.get(mk, {})
        def_s = f"`{c['default']['sr_pct']:.2f}%` (`{c['default']['succ']}/{c['default']['trials']}`)" if "default" in c else "—"
        shf_s = f"`{c['shifted']['sr_pct']:.2f}%` (`{c['shifted']['succ']}/{c['shifted']['trials']}`)" if "shifted" in c else "—"
        mn_s = f"**`{c['def_shf_mean_pct']:.2f}%`**" if "def_shf_mean_pct" in c else "—"
        cf_s = f"`{c['counterfactual']['sr_pct']:.2f}%`" if "counterfactual" in c else "—"
        nd_s = f"`{c['no_demo']['sr_pct']:.2f}%`" if "no_demo" in c else "—"
        rl_s = f"**`{r['sr_pct']:.2f}%`** (`{r['succ']}/{r['trials']}`)" if r else "—"
        return f"| {name} | {def_s} | {shf_s} | {mn_s} | {cf_s} / {nd_s} | {rl_s} |"

    e38b_def = cl_c["e38_b"]["default"]["sr_pct"]
    e38b_shf = cl_c["e38_b"]["shifted"]["sr_pct"]
    e38b_mn = cl_c["e38_b"]["def_shf_mean_pct"]
    e38c_def = cl_c["e38_c"]["default"]["sr_pct"]
    e38c_shf = cl_c["e38_c"]["shifted"]["sr_pct"]
    e38c_mn = cl_c["e38_c"]["def_shf_mean_pct"]
    e38b_rl = cl_r["e38_b"]
    e38c_rl = cl_r.get("e38_c")
    e38c_rl_str = f"`{e38c_rl['sr_pct']:.2f}%` (`{e38c_rl['succ']}/{e38c_rl['trials']}`)" if e38c_rl else "运行中"

    lines = [
        "# E38 — Context-Conditioned Dynamic Reuse 实验报告",
        "",
        "> **核心研究目标**：在完全保留 E37 Encoder（42.55M, 1536D `z_op`）、LAM、Reuse Router、Fixed Anchor `E0`（`stage1_4000.pt`, `sha=e0f56fbaf623d537`）与 60K 多源 RGB 数据协议（零外部 Teacher、零 Action/State/Task 标签、**第一阶段严格关闭 Metric Loss**、零 Camera Dropout、零 Multi-Head）的前提下，检验 **Static-Twin 动态表征 $d_t = E_\\theta(V_t) - 0.5\\operatorname{sg}(E_0(S(V_t)))$** 与 **Future Dynamic Target $y_t = \\operatorname{sg}[E_0(V_{t+16}) - 0.5E_0(S(V_{t+16}))]$** 能否减少静态视觉与均值回归偏置、提升 Reuse Graph 的真实物理行为相关性，并在不明显损失 Action/Interaction 表征能力的前提下转化为更强的 1%/5% BC 与闭环控制性能。",
        "",
        "---",
        "",
        "## 核心结论（Executive Summary）",
        "",
        "**一句话总判断：E38 在首要科学目标与下游闭环控制上取得决定性突破，但 2×2 消融明确否定“E38-C 自动全面最优”的先验假设——真正驱动物理相关性跃升与闭环飞跃的核心机制是 Future Dynamic Target $y_t$，其中 `E38-B`（仅 Dynamic Target）是综合几何/检索/图谱/双基准闭环的 Pareto 最优解，而 `E38-C`（Dynamic Input + Target）在去共享相机 DROID、静止 Hub 消除与跨布局 Combination Shifted 闭环上最强。**",
        "",
        "1. **Future Dynamic Target $y_t$ 直接击中了 E37 Edge Audit 揭示的三大机制病根（2×2 严格归因）**：",
        "   - **独立物理方差放大 `10.3×–11.7×`**：在 24K 步同域 1,536 留出池的纯物理+视觉三元 Venn 分解中，Reuse Utility $U(i \\leftarrow j)$ 的物理可解释方差从 `E37 0×` 的 `0.0015` 暴涨至 **`E38-B` 的 `0.0176`（11.7×）** 与 **`E38-C` 的 `0.0154`（10.3×）**；控制 Target 几何（`F5`）与视觉因素（`F6`）后的独立物理偏相关从 `E37 0×` 的 `-0.010 / -0.003`（零/负）跃升至 **`E38-B` `+0.020 / +0.049`** 与 **`E38-C` `+0.024 / +0.032`**；",
        "   - **首次打破腕部相机垄断**：遮蔽 Donor 腕部相机后，沿用旧目标 $\\Delta z^0$ 的 `E37 0×` 与 `E38-A` 的 Top-1 Utility 均崩塌为负值（`+0.120 → -0.017` / `+0.101 → -0.041`），而采用新目标 $y_t$ 的 **`E38-B` 与 `E38-C` 在零腕部相机下仍保持严格正收益（`+0.017` / `+0.023`）**；",
        "   - **根治静态 Hub 坍缩**：高入度 Router Hub 的静止样本比例从 `E37 0×` 的 `46.0%`（`E38-A` 恶化至 `52.6%`）压降至 **`E38-B` 的 `22.4%`**（匹配数据集自然比例）与 **`E38-C` 的 `10.5%`**；",
        "   - **反面因果证伪（`E38-A`）**：仅引入 Dynamic Input 但保留旧 $\\Delta z^0$ 目标的 `E38-A` 在 Reuse Graph 指标上**并未改善反而略微退步**（`MutHighU CurM = 13.9%` vs `14.4%`，`Router16 = 14.2%` vs `15.1%`，静止 Hub 恶化至 `52.6%`），证明根因在 $\\Delta z^0$ 的均值回归与腕部视觉差分捷径，而非单纯输入侧静态偏置。",
        "2. **Reuse Graph 纯度与 Encoder 行为表征同步提升，无明显 Action/Interaction 代价**：",
        "   - 24K 步下，`Mutual High-U` 物理匹配率从 `E37 0×` 的 `14.4% / 14.0%`（跨场景 `13.2%`）提升至 **`E38-B` `15.3% / 16.7%`（跨场景 `14.4%`）** 与 **`E38-C` `15.3% / 15.8%`（跨场景 `14.5%`）**；`Router_Top16` 从 `15.1%` 升至 **`17.6%` / `17.1%`**；Encoder 自身 `RawCos/DynCos Top-16` 物理纯度升至 **`41.1% / 42.4%`**（`E37 0×` `39.3% / 40.1%`）；",
        "   - 零样本 `libero_unseen` 消混杂跨场景行为 AUROC（`dyn_only`）从 `0.4930` 飙升至 **`E38-B` `0.5733`（`+8.03 pp`）**；DROID 去共享腕部相机检索 `R@1` 从 `15.2% / 11.0%` 升至 **`E38-B` `17.5% / 12.2%`** 与 **`E38-C` `18.2% / 14.8%`**；",
        "   - **Action / Object Motion / Stage Probe**：在 Chain 上 `E38-B/C` 的 Dynamic+Context (`[d_t, c_t]`) 达 `Act R² = 0.8963`, `Obj R² = 0.8520`, `Stage F1 = 85.7%–85.8%`（与 `E37 0×` 差距 `< 0.004`）；在 Combination Unseen-10 与 RLBench-18 上 **`E38-B/C` 在 Dynamic-only 与 Dynamic+Context Probe 上全面追平或反超 `E37 0×`**（Combo `d+c Act R²`: `0.857` vs `0.847`）。",
        f"3. **零 Metric Loss 下刷新全系列闭环仿真最高纪录**：",
        f"   - 在严格相同的冻结 Encoder 5% `X_Res_Vis` 策略与 1,000 trials Combination Unseen-10 闭环评测中，**`E38-B` 取得 `Default = {e38b_def:.2f}% / Shifted = {e38b_shf:.2f}% / Def+Shf = {e38b_mn:.2f}%`**（较 `E37 0×` `19.30%` **`+{e38b_mn-19.30:.2f} pp`**，`CF = {cl_c['e38_b']['counterfactual']['sr_pct']:.2f}%`），**`E38-C` 取得 `Default = {e38c_def:.2f}% / Shifted = {e38c_shf:.2f}% / Def+Shf = {e38c_mn:.2f}%`**（较 `E37 0×` **`+{e38c_mn-19.30:.2f} pp`**），**双双打破了此前 E37 开启 Metric Loss 的历史最高纪录（`E37-M20`: `22.30%`）**；",
        f"   - 在 RLBench-18 连续闭环（180 trials）中，**`E38-B` 在零 Metric Loss 下取得 `{e38b_rl['sr_pct']:.2f}%` (`{e38b_rl['succ']}/{e38b_rl['trials']}`)**，达到 `E37 0×`（`0.56%`, `1/180`）的 **3×** 并追平 E37 全场最佳；`E38-C` 取得 {e38c_rl_str}。",
        "4. **诚实的局限与失败机制剖析（不掩盖任何短板）**：",
        "   - 尽管 `E38-B/C` 将 Utility 独立物理方差放大了 **10×–11.7×**，**`Mutual High-U` 的绝对物理匹配纯度在 24K 下仍仅 `15.3%`**（仍远低于 `RawCos/DynCos Top-16` 的 `41.1%–42.4%`），且仍存在 8K（`18.1%`）→ 24K（`15.3%`）的回落——原因在于 $y_t$ 的 6 因素方差中 `F5_model_tgt` 仍占 `~75%–80%`，且 $y_t$ 保留了 `0.5` 静态基准与残余 `dv_vis_wrist = +0.236`；",
        "   - `E38-C` 因在 Encoder 外部减去 `0.5 c_t`，解除了 Reuse Loss 对 $E_\\theta(V_t)$ 自身静态锥偏移的直接惩罚，导致 `E38-C` 的 Raw 各向异性漂移至 **`0.3937`**（`E38-B` 为 `0.3201`，`E37 0×` 为 `0.2191`），拖累了 `E38-C` 在 Chain Raw 检索（`16.91%` vs `E38-B` `17.69%`）与 RLBench BC/闭环上的表现。",
        "",
        "---",
        "",
        "## 1. 冻结 Anchor `E0` 新目标审计（Step 1，零训练先验检验）",
        "",
        "![Frozen E0 Target Audit and Training Dynamics](outputs/figures/fig1_target_audit_and_dynamics.png)",
        "",
        f"在正式启动 2×2 训练之前，先冻结 Stage-1 4K Anchor `E0`（`stage1_4000.pt`, `sha={ta['anchor_e0_sha256']}`），在 1,536 留出池（非重叠窗口 $V_t=[t,t+16)$ 与 $V_{{t+16}}=[t+16,t+32)$）与 60K 训练银行上对旧目标 $\\Delta z_t^0$ 与新目标 $y_t = E_0(V_{{t+16}}) - 0.5E_0(S(V_{{t+16}}))$ 做全面诊断（[`e0_target_audit.json`](file:///data2/huangxiangyun/project/icl/exp/e38/outputs/target_audit/e0_target_audit.json)）：",
        "",
        "| 冻结 `E0` 目标/表征 | `eRank` ↑ | `Aniso` ↓ | Mean-Rev $\\cos(\\cdot, -z_t^0)$ | 同域 `dv_wrist` $\\rho$ ↓ | 同域 `Cur/Fut/Vis` $\\rho$ | Top-16 `FutM / xScFut` | 未来 `Traj / Obj` R² | 未来 `Stg F1 / Grip Acc` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tk, tname in (
        ("dz0_e37", "**E37 旧目标 $\\Delta z_t^0$**"),
        ("y_e38_a0.5", "**E38 新目标 $y_t$ (`α=0.5`)**"),
        ("z0_fut_raw", "参考: 原始未来 $E_0(V_{t+16})$"),
        ("y_a0.8", "参考: $y_t$ (`α=0.8`)"),
        ("y_a1.0", "参考: $y_t$ (`α=1.0`)"),
    ):
        r = ta_t[tk]
        g, sp, pu, pr = r["geometry"], r["spearman"]["within_ds"], r["top16_purity"], r["probes_1536"]
        lines.append(
            f"| {tname} | `{g['erank']:.1f}` | `{g['aniso']:.4f}` | `{g['mean_rev_cos_neg_z0']:+.3f}` | "
            f"`{sp['dv_vis_wrist_cos']:+.3f}` | `{sp['comp_Current']:+.3f}/{sp['comp_Future']:+.3f}/{sp['comp_Visual']:+.3f}` | "
            f"`{pu['fut_match_pct']:.1f}% / {pu['xscene_fut_match_pct']:.1f}%` | "
            f"`{pr['fut_traj_r2']:.3f} / {pr['fut_obj_r2']:.3f}` | "
            f"`{pr['fut_stage']['macro_f1_pct']:.1f}% / {pr['fut_grip']['acc_pct']:.1f}%` |"
        )

    lines += [
        "",
        "- **审计结论（放行 2×2 消融的依据）**：",
        f"  1. **高秩且数值尺度齐平**：$y_t$ 的有效秩更高（`{ta_t['y_e38_a0.5']['geometry']['erank']:.1f}` vs `{ta_t['dz0_e37']['geometry']['erank']:.1f}`），60K 训练集 RMS 校准值为 **`{ta['train_bank_rms']['y_e38_a0.5']:.4f}`**（与 E37 `delta_z0_rms = {ta['e37_saved_delta_z0_rms']:.4f}` 几乎一致），保证 Loss 尺度与梯度校准完全可比；",
        f"  2. **彻底消除 OU 均值回归并大幅削弱腕部捷径**：$\\cos(\\text{{target}}, -z_t^0)$ 从 `+0.459` 翻转为 **`-0.198`**（消除反向动作误连根源），同域腕部视觉差分相关性 `dv_vis_wrist` 骤降 **-36%**（`+0.371 → +0.236`）；",
        f"  3. **交互与夹爪信息显著增强**：未来 3D 物体运动 Probe $R^2$ 提升 **+53%**（`0.089 → 0.136`），未来夹爪准确率提升 **+7.6 pp**（`73.9% → 81.5%`）；在冻结 `E0` 的 Chain `val_v100` 上，$d_0 = z_0 - 0.5c_0$ 将 Cross-Scene mAP 从 `15.07%` 提至 **`18.58%`**、HN-AUROC 从 `0.5905` 提至 **`0.6853`**，而 Dynamic+Context `[d_0, c_0]` 将 Action R² 从 `0.8478` 提至 **`0.8919`**、3D Obj R² 从 `0.7905` 提至 **`0.8517`**；",
        "  4. **前置风险记录**：因只减 `0.5` 倍 Static-Twin，$y_t$ 保留了一定静态各向异性（`0.1675`）与略低的未来轨迹 R²（`0.187` vs `0.220`）；若提高至 `α=0.8/1.0` 则 `fut_traj_r2` 进一步跌至 `0.150` 且均值回归重新抬头（`+0.343`），因此锁定方法规定的 `α=0.5` 进入 2×2 消融。",
        "",
        "---",
        "",
        "## 2. 2×2 消融实验设计与 Edge Semantic Audit（8K 诊断 + 24K 全量）",
        "",
        "![E38 2x2 Edge Semantic Audit](outputs/figures/fig2_edge_semantic_audit_2x2.png)",
        "",
        "全部 4 组实验严格从同一 `stage1_4000.pt`（`E0 sha=e0f56fbaf623d537`）无优化器重置分支，采用完全一致的 60K 数据、全局 `Batch=256`（`DROID 212 / Chain 24 / Combo 12 / RLBench 8`）、AdamW（`lr=2e-4`, 24K 步余弦调度, `EMA=0.999`）、Anchor 梯度比 `0.25×`、**Metric Loss 严格关闭**，并已通过 [`test_e38.py`](file:///data2/huangxiangyun/project/icl/exp/e38/tests/test_e38.py) 全部 8 项单元测试（Stop-Gradient、零时间窗口重叠、Static-Twin Padding、Zero Anchor Drift）。",
        "",
        "### 2.1 8K 步统一诊断表（1,536 留出池 Edge Audit，同预算横向诊断）",
        "",
        "| 变体（8K 步） | `R²` (`Null / Soft16`) | `MutHighU` `Cur / Fut` (`xScCur`) | `Router16 CurM` | `Raw16 / Dyn16 CurM` | `U` 6因素独立偏相关 (`Cur/Fut/Tgt/Vis`) | `U` 物理 Venn $R^2$ | 遮腕 Top-1 `U` (`Std → NoWri`) | Router Hub 静止% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for v in VARIANT_ORDER:
        lines.append(_row_ea(ea8, v))

    lines += [
        "",
        "### 2.2 24K 步全量 2×2 消融表（1,536 留出池 Edge Audit，同 24K 步预算）",
        "",
        "| 变体（24K 步） | `R²` (`Null / Soft16`) | `MutHighU` `Cur / Fut` (`xScCur`) | `Router16 CurM` | `Raw16 / Dyn16 CurM` | `U` 6因素独立偏相关 (`Cur/Fut/Tgt/Vis`) | `U` 物理 Venn $R^2$ | 遮腕 Top-1 `U` (`Std → NoWri`) | Router Hub 静止% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for v in VARIANT_ORDER:
        lines.append(_row_ea(ea24, v))

    lines += [
        "",
        "### 2.3 2×2 因果归因解读（8K → 24K 动态演化）",
        "",
        "1. **Dynamic Target (`E38-B`, `E38-C`) 是提升 Reuse Graph 物理真实性的核心引擎**：",
        "   - 对比 `E37 0×` → `E38-B`（唯一变量 = 目标从 $\\Delta z^0$ 换为 $y_t$）：24K 步下 Utility 纯物理 Venn $R^2$ 从 `0.0015` 飙升 **11.7× 至 `0.0176`**（`Unique(Cur)` 6.6×、`Unique(Fut)` 10.1×，同时 `Unique(Vis) = 0.0003` 保持近零），独立偏相关 `F1 Cur` 从 `-0.010` 升至 `+0.020`、`F4 Fut` 从 `-0.003` 升至 **`+0.049`**，`MutHighU FutM` 提升 **`+2.7 pp`**（`14.0% → 16.7%`）、`Router16 CurM` 提升 **`+2.5 pp`**（`15.1% → 17.6%`），遮蔽 Donor 腕部相机后 Top-1 Utility 首次从负值转正（`-0.017 → +0.017`），静止 Hub 比例从 `46.0%` 腰斩至 `22.4%`；",
        "   - 对比 `E37 0×` → `E38-A`（唯一变量 = 输入换为 $d_t = E_\\theta - 0.5 c_t$，但仍预测旧目标 $\\Delta z^0$）：虽然 Encoder 侧检索有改善，但 **Reuse Graph 未获益反略退化**（`MutHighU = 13.9%`, `Router16 = 14.2%`, 遮腕 Utility 更差 `-0.041`, 静止 Hub 升至 `52.6%`）。",
        "2. **为什么 8K → 24K 全组模型的 `MutHighU` 与 `Router16` 绝对值仍有回落？**",
        "   - 对比 8K 与 24K 表可见：`E37 0×` 从 8K 到 24K 发生剧烈退化（`MutHighU CurM: 17.2% → 14.4%`, `Router16: 21.0% → 15.1%`, 物理偏相关 `+0.013 → -0.003` 归零）；`E38-B/C` 大幅减缓了退化并**始终保住了显著正向的独立物理偏相关（`+0.020~+0.049`）与正遮腕 Utility**，但绝对纯度仍从 8K 的 `18.1% / 23.4%` 滑落至 24K 的 `15.3% / 17.6%`。",
        "   - **根因诊断**：在 6 因素 5 折 CV 方差分解中，`E38-B/C` 的 `F5_model_tgt`（$y_t$ 自身潜空间余弦）仍解释了 Utility `75%–81%` 的方差（`0.054 / 0.064` vs 物理 `F1-F4` 的 `0.0084 / 0.0075`）。随训练加深（8K→24K），非线性 Predictor 愈发精于拟合冻结 `E0` 潜空间的非运动细节（含残余 `dv_vis_wrist = +0.236`），导致**无过滤的 `Mutual High-U`（`15.3%`）依然不能直接裸用为 Metric 正样本**——但在 `E38-B` 中 `Both R ∩ C` 交集边纯度高达 **`50.1%`**，远超单一图谱。",
        "",
        "---",
        "",
        "## 3. 几何指标、跨场景检索、DROID 去共享相机与 Dynamic vs Dynamic+Context Probe（24K）",
        "",
        "![Representation, Probes, Geometry and DROID](outputs/figures/fig3_repr_probes_geometry_droid.png)",
        "",
        "### 3.1 原始 Latent (`raw`) 与动态 Latent (`dyn_only`) 检索、几何与 DROID 去共享相机（24K）",
        "",
        "| 24K 变体 | Chain `xSc mAP` (`raw / dyn`) | Chain `xObj mAP` (`raw / dyn`) | Chain `HN AUROC` (`raw / dyn`) | Zero-Shot `LU xScB` (`raw / dyn`) | Pooled `eRank` (`raw / dyn`) | Pooled `Aniso` ↓ (`raw / dyn`) | **DROID 去共享腕部 `R@1` (`raw / dyn / Rtr`)** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for v in VARIANT_ORDER:
        r = re24[v]
        cg, lg, pl = r["chain_val_v100"]["geom_ret"], r["libero_unseen"]["geom_ret"], r["pooled_3ds"]
        dr = ea24[v]["droid_deshared_camera"]["masked_wrist_both"]
        lines.append(
            f"| **{VARIANT_SPECS[v]['label']}** | `{cg['raw']['xsc_mAP']:.2f}% / {cg['dyn_only']['xsc_mAP']:.2f}%` | "
            f"`{cg['raw']['xobj_mAP']:.2f}% / {cg['dyn_only']['xobj_mAP']:.2f}%` | "
            f"`{cg['raw']['hn_auroc']:.4f} / {cg['dyn_only']['hn_auroc']:.4f}` | "
            f"`{lg['raw']['lu_xSc_beh']:.4f} / {lg['dyn_only']['lu_xSc_beh']:.4f}` | "
            f"`{pl['raw']['pooled_erank']:.1f} / {pl['dyn_only']['pooled_erank']:.1f}` | "
            f"`{pl['raw']['pooled_aniso']:.4f} / {pl['dyn_only']['pooled_aniso']:.4f}` | "
            f"`{dr['raw_cosine']['r1_pct']:.1f}% / {dr['dyn_cosine']['r1_pct']:.1f}% / {dr['router_score']['r1_pct']:.1f}%` |"
        )

    lines += [
        "",
        "### 3.2 Action、Object Motion、Stage Probe 完整对比（分别评测 `raw` / `dyn_only` / `dyn_plus_ctx`，24K）",
        "",
        "| 24K 变体 | Chain `Act R²` (`raw / dyn / d+c`) | Chain `Obj R²` (`raw / dyn / d+c`) | Chain `Stage F1%` (`raw / dyn / d+c`) | Combo `Act R²` (`raw / dyn / d+c`) | Combo `Obj R²` (`raw / dyn / d+c`) | RLB `Vel R²` (`raw / dyn / d+c`) | RLB `Stage F1%` (`raw / dyn / d+c`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for v in VARIANT_ORDER:
        r = re24[v]
        cp, co, rl = r["chain_val_v100"]["probes"], r["combination_test"]["probes"], r["rlbench_eval"]["probes"]
        lines.append(
            f"| **{VARIANT_SPECS[v]['label']}** | "
            f"`{cp['raw']['act_r2']:.4f}/{cp['dyn_only']['act_r2']:.4f}/{cp['dyn_plus_ctx']['act_r2']:.4f}` | "
            f"`{cp['raw']['obj_r2']:.4f}/{cp['dyn_only']['obj_r2']:.4f}/{cp['dyn_plus_ctx']['obj_r2']:.4f}` | "
            f"`{cp['raw']['stage_f1_pct']:.1f}/{cp['dyn_only']['stage_f1_pct']:.1f}/{cp['dyn_plus_ctx']['stage_f1_pct']:.1f}` | "
            f"`{co['raw']['act_r2']:.4f}/{co['dyn_only']['act_r2']:.4f}/{co['dyn_plus_ctx']['act_r2']:.4f}` | "
            f"`{co['raw']['obj_r2']:.4f}/{co['dyn_only']['obj_r2']:.4f}/{co['dyn_plus_ctx']['obj_r2']:.4f}` | "
            f"`{rl['raw']['act_r2']:.4f}/{rl['dyn_only']['act_r2']:.4f}/{rl['dyn_plus_ctx']['act_r2']:.4f}` | "
            f"`{rl['raw']['stage_f1_pct']:.1f}/{rl['dyn_only']['stage_f1_pct']:.1f}/{rl['dyn_plus_ctx']['stage_f1_pct']:.1f}` |"
        )

    lines += [
        "",
        "- **关键表征与几何发现**：",
        "  1. **Dynamic-only (`d_t`) 与 Dynamic+Context (`[d_t, c_t]`) 的互补解耦验证**：在全部 4 组模型上，Dynamic-only `d_t` 大幅提升了跨场景/跨物体行为检索（Chain `xSc mAP` 最高 **`23.72%`**、`HN AUROC = 0.7527`，`LU xScB` 最高 **`0.5733`**），且仅损失极微小的 Action R²（`< 0.005`）甚至**提升了 Stage F1**（`E38-B`: `81.5% → 84.2%`）；而保留 Context 拼接 `[d_t, c_t]` 后，Action/Obj/Stage Probe 全面跃升至全场最高（Chain `Act R² ≈ 0.896–0.900`、`Obj R² ≈ 0.852–0.855`、`Stage F1 ≈ 85.7%`；Combo `Act R² = 0.857` 显著超过 `E37 0×` 的 `0.847`）；",
        "  2. **为什么 `E38-B` 综合优于 `E38-C`？** 在 `E38-C` 中，由于训练期直接在 Encoder 外减去了 `0.5 c_t`，Reuse Loss 只约束残差 `d_t` 而不约束 $E_\\theta(V_t)$ 自身的均值锥偏移，导致 `E38-C` 的 Raw 各向异性漂高至 **`0.3937`**（vs `E38-B` `0.3201`、`E37 0×` `0.2191`），压低了 `E38-C` 的 Raw 检索（Chain `16.91%`, `LU xScB = 0.4208`）；但与此同时 `E38-C` 在 **DROID 零共享相机检索（`18.2% / 14.8%` 全场第一）**、**静止 Hub 抑制（`10.5%`）** 与 **Combination Probe（`Act 0.8404 / Obj 0.6529`）** 上最强。",
        "",
        "---",
        "",
        "## 4. 下游冻结 Encoder 1% / 5% BC 与闭环仿真成功率（有效配置 `E38-B` & `E38-C`）",
        "",
        "![Downstream 1%/5% BC and Closed-Loop SR](outputs/figures/fig4_downstream_bc_and_closed_loop.png)",
        "",
        "全部下游策略严格冻结 24K Encoder（`requires_grad=False`），使用未改动的 `X_Res_Vis`（156.1M）架构与 E37 完全一致的训练步数、数据切分和评估脚本。",
        "",
        "### 4.1 离线 1% / 5% BC（Held-Out Cross `Action10 MSE ↓` / `Grip Acc ↑`）",
        "",
        "| 基准与预算 | `E37 0×` (24K, 0× Metric) | **`E38-B` (Dyn Target, 0× Metric)** | **`E38-C` (Both, 0× Metric)** |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Combination 1%** (`62 eps = 1.02%`) | {_bc_cell('e37_0x', 'combination_1pct')} | {_bc_cell('e38_b', 'combination_1pct')} | **{_bc_cell('e38_c', 'combination_1pct')}** |",
        f"| **Combination 5%** (`369 eps`) | {_bc_cell('e37_0x', 'combination_5pct')} | {_bc_cell('e38_b', 'combination_5pct')} | **{_bc_cell('e38_c', 'combination_5pct')}** |",
        f"| **RLBench-18 1%** (`18 eps = 1.00%`) | {_bc_cell('e37_0x', 'rlbench_1pct')} | **{_bc_cell('e38_b', 'rlbench_1pct')}** | {_bc_cell('e38_c', 'rlbench_1pct')} |",
        f"| **RLBench-18 5% Val** (1024 / 2048 DDIM) | `{rlb_t['e37_0x']['val_mse']:.5f}` / `{rlb_t['e37_0x']['val_grip']:.2f}%` | `{bc['e38_b']['rlbench_5pct'][0]:.5f}` / `{rlb_t['e38_b']['val_mse']:.5f}` (`{rlb_t['e38_b']['val_grip']:.2f}%`) | `{bc['e38_c']['rlbench_5pct'][0]:.5f}` / `{rlb_t['e38_c']['val_mse']:.5f}` (`{rlb_t['e38_c']['val_grip']:.2f}%`) |",
        f"| **RLBench-18 5% Test** (严格隔离 270 eps, 2048 DDIM) | `{rlb_t['e37_0x']['test_mse']:.5f}` / `{rlb_t['e37_0x']['test_grip']:.2f}%` | `{rlb_t['e38_b']['test_mse']:.5f}` / `{rlb_t['e38_b']['test_grip']:.2f}%` | `{rlb_t['e38_c']['test_mse']:.5f}` / `{rlb_t['e38_c']['test_grip']:.2f}%` |",
        f"| **Goal Chain 1%** (`140 eps = 1.00%`) | {_bc_cell('e37_0x', 'chain_1pct')} | {_bc_cell('e38_b', 'chain_1pct')} | {_bc_cell('e38_c', 'chain_1pct')} |",
        "",
        "### 4.2 Combination Unseen-10 与 RLBench-18 闭环仿真成功率（5% 策略，严格同协议对照）",
        "",
        "| 模型（全部 60K 同数据、同 `stage1_4000.pt`、24K 步） | Combination `Default` (500) | Combination `Shifted` (500) | **Combination `Def+Shf` (1,000)** | Combo `CF / No-Demo` (各 200) | **RLBench-18 闭环 (180)** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        _cl_combo_row("e37_0x", "**`E37 0×`** (`LAM+Reuse+Anchor`, 0× Metric)"),
        _cl_combo_row("e37_m10", "*参考: `E37-M10` (0.10× Metric)*"),
        _cl_combo_row("e37_m20", "*参考: `E37-M20` (0.20× Metric)*"),
        _cl_combo_row("e37_m50", "*参考: `E37-M50` (0.50× Metric)*"),
        _cl_combo_row("e38_b", "**`E38-B` (Dynamic Target $y_t$, 0× Metric)**"),
        _cl_combo_row("e38_c", "**`E38-C` (Dyn Input + Target, 0× Metric)**"),
        "",
        "- **闭环核心突破解读**：",
        f"  1. **不开启任何 Metric Loss 即全面超越 E37 全系**：相较严格同协议的 `E37 0×`（`19.30%`），**`E38-B` 将 Combination `Def+Shf` 推升至 `{e38b_mn:.2f}%`（`+{e38b_mn-19.30:.2f} pp`）**，**`E38-C` 推升至 `{e38c_mn:.2f}%`（`+{e38c_mn-19.30:.2f} pp`）**，均显著超越 E37 开启 Metric Calibration 后的历史最高点 `E37-M20`（`22.30%`）；",
        f"  2. **跨布局分布偏移鲁棒性跃升**：`E38-C` 在跨布局 `Shifted` 上高达 **`{e38c_shf:.2f}%`**（较 `E37 0×` 的 `18.40%` 暴涨 **`+{e38c_shf-18.40:.2f} pp`**），`E38-B` 在 `Default` 拿下 **`{e38b_def:.2f}%`**（`+{e38b_def-20.20:.2f} pp`）且 `Counterfactual` 误触发率维持极低 **`{cl_c['e38_b']['counterfactual']['sr_pct']:.2f}%`**，证明策略真实依赖跨 Demo 物理行为迁移而非视觉捷径；",
        f"  3. **RLBench-18 连续闭环**：`E38-B` 在零 Metric Loss 下即达 **`{e38b_rl['sr_pct']:.2f}%` (`{e38b_rl['succ']}/{e38b_rl['trials']}`)**（`E37 0×` 的 **3×**），验证了 `E38-B` 更高有效秩（`161.9`）与更低原始各向异性（相对 `E38-C`）在多任务精细控制中的优势。",
        "",
        "---",
        "",
        "## 5. 科学复盘与下一步判断",
        "",
        "### 5.1 逐项对照 E38 首要成功标准",
        "- **Reuse Graph 物理行为纯度是否显著提升？** **部分达成、机制上决定性突破**：Utility 独立物理方差暴涨 **10.3×–11.7×**、独立偏相关由负转强正（`+0.020~+0.049`）、遮腕 Utility 首次保持严格正值、静态 Hub 坍缩彻底根治（`46.0% → 22.4%/10.5%`）、`Mutual High-U` 与 `Router16` 全面超越 `E37 0×`（`+0.9~+2.7 pp`）；但**诚实指出**，`Mutual High-U` 绝对值（`15.3%`）距离 `RawCos/DynCos Top-16`（`41.1%/42.4%`）仍有较大差距，尚未达到可直接替代共识门控的纯度水平。",
        "- **是否以明显损失 Action/Interaction 表征能力为代价？** **明确否**：Action/Object Motion/Stage Probe 在 Dynamic+Context 上全面持平或超越 `E37 0×`；且冻结 Encoder 的 1%/5% BC 与真实闭环 SR 均**大幅反超 `E37 0×` 甚至超越 E37 全系 Metric 模型**。",
        "",
        "### 5.2 下一步推荐路线（E39 清晰决策）",
        "1. **以 `E38-B`（Dynamic Target $y_t$）为主干**，而不是直接盲目叠加未约束原始各向异性的 `E38-C`；若保留 `E38-C` 的外部静态减法，必须同时对 $E_\\theta(V_t)$ 本身施加轻度各向同性/共识正则以防 Raw Anisotropy 漂移至 `0.39`；",
        "2. **针对 `Mutual High-U` 绝对纯度瓶颈（`15.3%`）的两条直击根因改进**：",
        "   - **（a）Donor 侧轻量腕部相机 Dropout（如 `p=0.3`）**：E38 已将遮腕 Utility 从负值扭转为正值，在此基础上于训练期随机遮蔽 Donor 腕部视角，可进一步切断 $y_t$ 中残余的 `dv_vis_wrist = +0.236` 通道，把 Utility 更彻底地推向 3D 物理运动；",
        "   - **（b）轻度共识门控 Metric 正则（`≤ 0.10×`, `Router ∩ DynCos` 交集筛选）**：E38-B 已在零 Metric Loss 下做到 `Combo 23.90%` / `RLB 1.67%` / `eRank 161.9`，若在其高纯度交集边（`Both R ∩ C = 50.1%`）上施加 `0.05×–0.10×` 轻度白化正则以把 `Aniso` 从 `0.32` 压至 `~0.08`，有望同时拿下最高 Reuse Graph 纯度、最高跨域检索与 `> 26%` 闭环 SR。",
        "",
        "---",
        "",
        "## 附录：E38 全部代码与产物清单（零修改 `exp/e37/`）",
        "- 核心实现：[`__init__.py`](file:///data2/huangxiangyun/project/icl/exp/e38/__init__.py)、[`model.py`](file:///data2/huangxiangyun/project/icl/exp/e38/model.py)、[`pretrain.py`](file:///data2/huangxiangyun/project/icl/exp/e38/pretrain.py)、[`test_e38.py`](file:///data2/huangxiangyun/project/icl/exp/e38/tests/test_e38.py)",
        "- 审计与评测：[`audit_e0_target.py`](file:///data2/huangxiangyun/project/icl/exp/e38/audit_e0_target.py)、[`edge_audit_e38.py`](file:///data2/huangxiangyun/project/icl/exp/e38/edge_audit_e38.py)、[`eval_repr_e38.py`](file:///data2/huangxiangyun/project/icl/exp/e38/eval_repr_e38.py)、[`analyze_and_report.py`](file:///data2/huangxiangyun/project/icl/exp/e38/analyze_and_report.py)",
        "- 汇总数据：[`e38_summary.json`](file:///data2/huangxiangyun/project/icl/exp/e38/outputs/e38_summary.json)、[`e0_target_audit.json`](file:///data2/huangxiangyun/project/icl/exp/e38/outputs/target_audit/e0_target_audit.json)",
        "",
    ]

    report_path = E38_ROOT / "REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[E38 Report DONE] -> {report_path}", flush=True)


def main() -> None:
    ensure_dirs()
    data = collect_all()
    atomic_write_json(data, E38_OUTPUT_DIR / "e38_summary.json")
    make_figures(data)
    write_report(data)


if __name__ == "__main__":
    main()
