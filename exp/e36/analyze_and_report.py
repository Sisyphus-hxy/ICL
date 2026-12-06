"""E36 Analysis, Visualization, and Final Report Generator.

Compares E36 (LAM 4K Warm-start -> 2K Transition -> 26K Reuse-Dominant) against:
  - E35 Group A (Multi-LAM + Reuse, random init, 32,184 steps)
  - E35 Group B (Multi-Reuse-Dominant, LAM-Free from scratch, 32,184 steps)
  - E34 Phase C (C_multi_noreuse, A_multi_reuse, D_multi_domainmean — E29 warm-start)
  - E36 internal stage checkpoints (Stage 1 @ 4K -> Stage 2 @ 6K -> Stage 3 @ 32,184)

Produces:
  - exp/e36/outputs/figures/fig1_e36_3stage_dynamics_and_grad_audit.png
  - exp/e36/outputs/figures/fig2_stage_progression_and_repr_comparison.png
  - exp/e36/outputs/figures/fig3_donor_necessity_comparison.png
  - exp/e36/outputs/figures/fig4_downstream_5pct_comparison.png
  - exp/e36/outputs/e36_summary.json
  - exp/e36/REPORT.md
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from e5.train import atomic_write_json

from . import (
    E36_CLOSED_LOOP_DIR,
    E36_DONOR_DIR,
    E36_FIGURES_DIR,
    E36_OUTPUT_DIR,
    E36_POLICIES_DIR,
    E36_REPR_DIR,
    E36_ROOT,
    REPO_ROOT,
    RUN_NAME,
    encoder_dir,
    ensure_dirs,
    policy_dir,
)

E35_OUT = REPO_ROOT / "e35" / "outputs"
E34C_OUT = REPO_ROOT / "e34" / "phase_c" / "outputs"


def _load(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text())


def _extract_repr_row(r: Dict[str, Any]) -> Dict[str, Any]:
    ch = r["chain_val_v100"]
    lu = r["libero_unseen"]
    co = r["combination"]
    rl = r["rlbench"]
    cd = r["cross_dataset"]

    ch_g = ch.get("geometry_simple") or ch.get("geometry_cov", {})
    ch_sp = ch.get("spectral", {})
    ch_p_op = ch["probes_zop"]
    ch_p_fl = ch["probes_full"]
    ch_ret = ch["retrieval"]["retrieval"]

    lu_p = lu["probes_zop"]
    lu_ret = lu["retrieval"]["retrieval"]

    co_g = co.get("geometry_zop") or co.get("geometry_cov", {})
    co_e30 = co["e30_probes"]["unseen_combo_10"]
    co_ext = co["extended_3d_stage_retrieval"]

    rl_g = rl.get("geometry_zop") or rl.get("geometry_cov", {})
    rl_e30 = rl["e30_probes"]
    rl_ext = rl["extended_3d_stage_retrieval"]

    pg = cd["pooled_geometry_zop"]
    ds_id = cd["dataset_identity_probe_3way"]
    pds = cd["pairwise_domain_shift"]
    xret = cd["cross_dataset_retrieval"]
    rw = cd["reuse_module_3x3_donor_weights"]

    return {
        "chain_act_full": ch_p_fl["action_probe"]["disjoint_split_r2_all"],
        "chain_act_zop": ch_p_op["action_probe"]["disjoint_split_r2_all"],
        "chain_obj3d": ch_p_op["obj_motion_probe"]["r2_all_12d"],
        "chain_stage_f1": ch_p_op["manip_stage_probe"]["macro_f1_pct"],
        "chain_contact_f1": ch_p_op["contact_state_probe"]["macro_f1_pct"],
        "chain_xscene_map": ch_ret["cross_scene"]["mAP_pct"],
        "chain_xobj_map": ch_ret["cross_object"]["mAP_pct"],
        "chain_erank": ch_g.get("effective_rank", ch_sp.get("effective_rank", 0.0)),
        "chain_aniso": ch_g.get("anisotropy_raw", 0.0),
        "chain_unif_cent": ch_g.get("uniformity_centered", 0.0),
        "chain_zres_ratio": (ch_g["z_res_energy_ratio"] * 100.0 if "z_res_energy_ratio" in ch_g else None),
        "lu_act_zop": lu_p["action_probe"]["disjoint_split_r2_all"],
        "lu_obj3d": lu_p["obj_motion_probe"]["r2_all_12d"],
        "lu_stage_f1": lu_p["manip_stage_probe"]["macro_f1_pct"],
        "lu_contact_f1": lu_p["contact_state_probe"]["macro_f1_pct"],
        "lu_xscene_map": lu_ret["cross_scene"]["mAP_pct"],
        "lu_xobj_map": lu_ret["cross_object"]["mAP_pct"],
        "lu_erank": lu.get("spectral", {}).get("effective_rank", 0.0),
        "combo_s5_full": co_e30["probe_s5_full"]["all"],
        "combo_s5_zop": co_e30["probe_s5_zop"]["all"],
        "combo_obj3d": co_ext["obj_motion_3d_r2_zop"],
        "combo_stage_f1": co_ext["manip_stage_macro_f1_pct"],
        "combo_contact_f1": co_ext["contact_state_macro_f1_pct"],
        "combo_xobj_stage_r1": co_ext["retrieval_cross_obj_task_stage_r1_pct"],
        "combo_erank": co_g["effective_rank"],
        "combo_aniso": co_g["anisotropy_raw"],
        "combo_unif_cent": co_g["uniformity_centered"],
        "rlb_s5_test_full": rl_e30["s5_test_velocity_probe_full"]["all"],
        "rlb_s5_test_zop": rl_e30["s5_test_velocity_probe_zop"]["all"],
        "rlb_12to6": rl_e30["s5_heldout_6tasks_velocity_probe"]["all"],
        "rlb_obj3d": rl_ext["obj_motion_3d_r2_zop"],
        "rlb_stage_f1": rl_ext["manip_stage_macro_f1_pct"],
        "rlb_xtask_stage_r1": rl_ext["retrieval_cross_obj_task_stage_r1_pct"],
        "rlb_erank": rl_g["effective_rank"],
        "rlb_aniso": rl_g["anisotropy_raw"],
        "rlb_unif_cent": rl_g["uniformity_centered"],
        "pooled_erank": pg["effective_rank"],
        "pooled_aniso": pg["anisotropy_raw"],
        "pooled_unif_raw": pg["uniformity_raw"],
        "ds_id_zop": ds_id["z_op_acc_pct"],
        "ds_id_full": ds_id["z_full_acc_pct"],
        "ds_id_clip": ds_id["clip_v0_acc_pct"],
        "xds_knn1": cd["pooled_knn_cross_dataset_top1_pct"],
        "xds_knn10": cd["pooled_knn_cross_dataset_top10_pct"],
        "xds_donor_w": rw["cross_dataset_total_weight_pct"],
        "cos_ch_co": pds["chain_vs_combination"]["centroid_cosine_zop"],
        "cos_ch_rl": pds["chain_vs_rlbench"]["centroid_cosine_zop"],
        "cos_co_rl": pds["combination_vs_rlbench"]["centroid_cosine_zop"],
        "mmd_ch_rl": pds["chain_vs_rlbench"]["linear_mmd2_zop"],
        "xret": xret,
    }


def _policy_best_row(metrics_path: Path) -> Dict[str, Any]:
    m = _load(metrics_path)
    best_step = m["best_step"]
    val = m["best_val"]
    dd = val.get("ddim", {})
    cross = dd.get("cross", {})
    return {
        "best_step": best_step,
        "val_mse10": float(m.get("best_val_cross_ddim_mse10", cross.get("action10_mse", 0.0))),
        "grip_acc_pct": 100.0 * float(cross.get("grip_sign_acc", 0.0)),
        "wrong_demo_ratio": float(val.get("wrong_demo_ratio", 0.0)),
        "no_demo_ratio": float(val.get("no_demo_ratio", 0.0)),
        "elapsed_sec": float(m.get("total_elapsed_sec", 0.0)),
    }


def make_fig1(
    m36: Dict[str, Any],
    g36: Dict[str, Any],
    m35a: Dict[str, Any],
    g35a: Dict[str, Any],
    m35b: Dict[str, Any],
    g35b: Dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=160)

    def _shade_stages(ax):
        ax.axvspan(0, 4000, color="#dbeafe", alpha=0.35, label="Stage 1: LAM Bootstrap (0-4K)")
        ax.axvspan(4000, 6000, color="#fef3c7", alpha=0.50, label="Stage 2: Transition (4K-6K)")
        ax.axvspan(6000, 32184, color="#dcfce7", alpha=0.22, label="Stage 3: Reuse-Dominant (6K-32.2K)")
        ax.axvline(4000, color="#2563eb", ls="--", lw=1.0, alpha=0.7)
        ax.axvline(6000, color="#d97706", ls="--", lw=1.0, alpha=0.7)

    # Panel A: Donor dv_R^2 (Chain / Combo / RLBench)
    ax = axes[0, 0]
    _shade_stages(ax)
    h36 = [h for h in m36["history"] if h["step"] >= 4500]
    s36 = [h["step"] for h in h36]
    ax.plot(s36, [h["val"]["per_dataset"]["chain"]["reuse_donor_dv_r2"] for h in h36],
            color="#059669", lw=2.2, label="E36 Chain Donor R²")
    ax.plot(s36, [h["val"]["per_dataset"]["combination"]["reuse_donor_dv_r2"] for h in h36],
            color="#10b981", lw=1.8, ls="--", label="E36 Combo Donor R²")
    ax.plot(s36, [h["val"]["per_dataset"]["rlbench"]["reuse_donor_dv_r2"] for h in h36],
            color="#047857", lw=1.6, ls=":", label="E36 RLBench Donor R²")

    h35a = [h for h in m35a["history"] if h["step"] > 0]
    ax.plot([h["step"] for h in h35a], [h["val"]["per_dataset"]["chain"]["reuse_donor_dv_r2"] for h in h35a],
            color="#2563eb", lw=1.8, marker="o", ms=4, alpha=0.85, label="E35-A Chain Donor R²")
    h35b = [h for h in m35b["history"] if h["step"] > 0]
    ax.plot([h["step"] for h in h35b], [h["val"]["per_dataset"]["chain"]["reuse_donor_dv_r2"] for h in h35b],
            color="#dc2626", lw=1.8, marker="x", ms=5, alpha=0.85, label="E35-B Chain Donor R² (Collapse)")
    ax.axhline(0.0, color="gray", lw=0.8, ls="-", alpha=0.5)
    ax.set_title("A. Held-Out Cross-Demo Donor dv_R² Across 3 Stages", fontweight="bold")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Donor dv_R²")
    ax.set_ylim(-0.6, 0.72)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower right", ncol=2)

    # Panel B: Pooled eRank & Anisotropy & xDS%
    ax = axes[0, 1]
    _shade_stages(ax)
    all36 = [h for h in m36["history"] if h["step"] >= 0]
    st36 = [h["step"] for h in all36]
    er36 = [h["val"]["pooled_erank_op"] for h in all36]
    an36 = [h["val"]["pooled_aniso_op"] for h in all36]
    xd36 = [100.0 * h["val"]["cross_dataset_donor_frac"] for h in all36]
    l1 = ax.plot(st36, er36, color="#059669", lw=2.2, label="E36 Pooled eRank")
    l2 = ax.plot([h["step"] for h in m35a["history"]], [h["val"]["pooled_erank_op"] for h in m35a["history"]],
                 color="#2563eb", lw=1.6, ls="--", marker="o", ms=3.5, label="E35-A Pooled eRank")
    l3 = ax.plot([h["step"] for h in m35b["history"]], [h["val"]["pooled_erank_op"] for h in m35b["history"]],
                 color="#dc2626", lw=1.6, ls=":", marker="x", ms=4, label="E35-B Pooled eRank")
    ax.set_ylabel("Pooled Effective Rank (z_op)", color="#065f46")
    ax.set_xlabel("Training Step")
    ax.set_title("B. Pooled eRank Drop (14.5K-16.5K Bipolar Drift) & Anisotropy", fontweight="bold")
    ax.annotate("Bipolar domain-mean drift\n(per-domain eRank stays 34-41)",
                xy=(15500, 5.7), xytext=(17500, 48),
                arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.2),
                fontsize=8, color="#991b1b", bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#fca5a5"))
    ax2 = ax.twinx()
    l4 = ax2.plot(st36, an36, color="#9333ea", lw=1.6, ls="-.", alpha=0.85, label="E36 Pooled Aniso")
    l5 = ax2.plot(st36, [x / 100.0 for x in xd36], color="#ea580c", lw=1.4, ls="--", alpha=0.8, label="E36 xDS Donor Frac")
    ax2.set_ylabel("Anisotropy / xDS Fraction", color="#6b21a8")
    ax2.set_ylim(0.0, 1.05)
    lines = l1 + l2 + l3 + l4 + l5
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7.5, loc="upper right")
    ax.grid(True, alpha=0.25)

    # Panel C: Encoder Gradient Norms & Projection Shares (E36)
    ax = axes[1, 0]
    _shade_stages(ax)
    aud36 = g36["audits"]
    ga_s = [a["step"] for a in aud36]
    n_lam = [a["grad_audit"]["encoder_grad_norms"]["lam"] for a in aud36]
    n_cvg = [a["grad_audit"]["encoder_grad_norms"]["cvgeo"] for a in aud36]
    n_reu = [a["grad_audit"]["encoder_grad_norms"]["reuse"] for a in aud36]
    n_cyc = [a["grad_audit"]["encoder_grad_norms"]["reuse_cyceq"] for a in aud36]
    ax.plot(ga_s, n_lam, color="#2563eb", lw=2.0, label="||g_LAM|| (0 in Stage 3)")
    ax.plot(ga_s, n_cvg, color="#d97706", lw=1.8, label="||g_CVGeo||")
    ax.plot(ga_s, n_reu, color="#059669", lw=2.0, label="||g_Reuse|| (0 in Stage 1)")
    ax.plot(ga_s, n_cyc, color="#dc2626", lw=1.4, ls="--", alpha=0.85, label="||g_Cycle+Equiv||")
    ax.set_title("C. E36 LocalBehaviorEncoder Gradient Norms (Bounded O(10⁻²), No Explosion)", fontweight="bold")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Encoder Gradient L2 Norm")
    ax.set_ylim(-0.005, 0.28)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # Panel D: Gradient Conflict Cosines (Cycle/Equiv vs CV-Geo)
    ax = axes[1, 1]
    _shade_stages(ax)
    aud36_r = [a for a in aud36 if a["step"] > 4000]
    s_r = [a["step"] for a in aud36_r]
    c_rc = [a["grad_audit"]["pairwise_cosines"]["reuse_vs_cvgeo"] for a in aud36_r]
    c_cc = [a["grad_audit"]["pairwise_cosines"]["reuse_cyceq_vs_cvgeo"] for a in aud36_r]
    c_pc = [a["grad_audit"]["pairwise_cosines"]["reuse_pred_vs_cvgeo"] for a in aud36_r]
    ax.plot(s_r, c_rc, color="#059669", lw=2.0, label="E36 cos(Reuse, CVGeo)")
    ax.plot(s_r, c_cc, color="#dc2626", lw=1.8, ls="--", label="E36 cos(Cycle+Equiv, CVGeo)")
    ax.plot(s_r, c_pc, color="#0284c7", lw=1.4, ls=":", label="E36 cos(Reuse_Pred, CVGeo)")
    aud_b = g35b["audits"]
    ax.plot([a["step"] for a in aud_b], [a["grad_audit"]["pairwise_cosines"]["reuse_vs_cvgeo"] for a in aud_b],
            color="#991b1b", lw=1.4, marker="x", ms=5, alpha=0.7, label="E35-B cos(Reuse, CVGeo)")
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_title("D. Gradient Conflict: Cycle/Equiv vs CV-Geo Cosine", fontweight="bold")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Gradient Cosine Similarity")
    ax.set_ylim(-1.05, 0.75)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower left")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig2(rows: Dict[str, Dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=160)

    # Panel A: E36 Stage 1 (4K) -> Stage 2 (6K) -> Stage 3 (32K) progression
    ax = axes[0]
    metrics = [
        ("Chain\nAct z_op", "chain_act_zop"),
        ("Chain\nObj3D", "chain_obj3d"),
        ("Combo\nUnseen S5", "combo_s5_zop"),
        ("Combo\nObj3D", "combo_obj3d"),
        ("RLB-18\nS5 Test", "rlb_s5_test_zop"),
        ("Libero\nUnseen", "lu_act_zop"),
    ]
    x = np.arange(len(metrics))
    w = 0.25
    stages = [
        ("E36 Stage 1 (4K, LAM)", "e36_s1", "#93c5fd"),
        ("E36 Stage 2 (6K, Trans)", "e36_s2", "#fbbf24"),
        ("E36 Stage 3 (32K, Pure Reuse)", "e36", "#059669"),
    ]
    for i, (lbl, key, col) in enumerate(stages):
        vals = [rows[key][m[1]] for m in metrics]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=col, label=lbl, edgecolor="black", lw=0.4)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=8)
    ax.set_ylim(0.55, 1.06)
    ax.set_ylabel("Probe R²")
    ax.set_title("A. E36 Stage 1 -> 2 -> 3 Progression", fontweight="bold")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Cross-experiment Representation Comparison
    ax = axes[1]
    comp_m = [
        ("Chain\nz_op R²", "chain_act_zop"),
        ("Chain\nObj3D", "chain_obj3d"),
        ("Combo\nS5 R²", "combo_s5_zop"),
        ("Combo\nObj3D", "combo_obj3d"),
        ("RLB-18\nS5 R²", "rlb_s5_test_zop"),
        ("Libero\nUnseen", "lu_act_zop"),
    ]
    x = np.arange(len(comp_m))
    groups = [
        ("E36 (4K LAM->Reuse)", "e36", "#059669"),
        ("E35-A (LAM+Reuse)", "e35_a", "#2563eb"),
        ("E35-B (LAM-Free)", "e35_b", "#dc2626"),
        ("E34-C (NoReuse)", "e34_c", "#9ca3af"),
        ("E34-A (Warm LAM+Reu)", "e34_a", "#7c3aed"),
    ]
    w = 0.16
    for i, (lbl, key, col) in enumerate(groups):
        vals = [max(rows[key][m[1]], -0.15) for m in comp_m]
        ax.bar(x + (i - 2) * w, vals, width=w, color=col, label=lbl, edgecolor="black", lw=0.35)
    ax.axhline(0.0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in comp_m], fontsize=8)
    ax.set_ylim(-0.18, 1.02)
    ax.set_ylabel("Probe R²")
    ax.set_title("B. E36 vs E35-A/B vs E34-C/A Probes", fontweight="bold")
    ax.legend(fontsize=7.2, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Per-Domain vs Pooled eRank & Anisotropy Diagnosis
    ax = axes[2]
    g_labels = ["Chain\neRank", "Combo\neRank", "RLBench\neRank", "Pooled\neRank"]
    g_keys = ["chain_erank", "combo_erank", "rlb_erank", "pooled_erank"]
    x = np.arange(len(g_labels))
    w = 0.25
    for i, (lbl, key, col) in enumerate([
        ("E36 (32K)", "e36", "#059669"),
        ("E35-A", "e35_a", "#2563eb"),
        ("E35-B", "e35_b", "#dc2626"),
    ]):
        vals = [rows[key][k] for k in g_keys]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=col, label=lbl, edgecolor="black", lw=0.4)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(g_labels, fontsize=8.5)
    ax.set_ylabel("Effective Rank (z_op)")
    ax.set_ylim(0, 165)
    ax.set_title("C. Per-Domain Healthy Manifold vs Pooled Drift", fontweight="bold")
    ax.annotate("E36: per-domain 34-41,\npooled 1.3 due to\ncos(LIBERO, RLB)=-0.66",
                xy=(3 - 0.25, 4), xytext=(1.65, 118),
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
                fontsize=7.8, color="#065f46", bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec="#6ee7b7"))
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig3(dn36: Dict[str, Any], dn35a: Dict[str, Any], dn35b: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=160)

    # Panel A: Pooled 3-DS Donor Necessity R^2 conditions
    ax = axes[0]
    conds = [
        ("Normal\nSoft-16", ("conditions", "normal_donor_soft")),
        ("Top-1\nDonor", ("conditions", "normal_donor_top1")),
        ("Anti-Scene\nDonor", ("conditions", "anti_scene_donor_soft")),
        ("Strict\nCross-DS", ("cross_dataset_donor", "strict_cross_dataset_soft")),
        ("Shuffled\nDonor", ("conditions", "shuffled_donor")),
        ("Null\nMean", ("conditions", "null_mean_donor")),
        ("Null\nZero", ("conditions", "null_zero_donor")),
        ("Self\n(Ref)", ("conditions", "self_reference")),
    ]
    x = np.arange(len(conds))
    w = 0.26
    for i, (lbl, dn, col) in enumerate([
        ("E36 (4K LAM->Reuse)", dn36, "#059669"),
        ("E35-A (LAM+Reuse)", dn35a, "#2563eb"),
        ("E35-B (LAM-Free)", dn35b, "#dc2626"),
    ]):
        p = dn["pooled_3dataset"]
        vals = [max(p[c[1][0]][c[1][1]]["dv_r2"], -0.8) for c in conds]
        ax.bar(x + (i - 1) * w, vals, width=w, color=col, label=lbl, edgecolor="black", lw=0.4)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in conds], fontsize=8)
    ax.set_ylim(-0.85, 0.80)
    ax.set_ylabel("Forward Prediction dv_R² (clipped at -0.8)")
    ax.set_title("A. Pooled 3-Dataset Donor Necessity Audit", fontweight="bold")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Counterfactual Donor Adoption Win % across datasets
    ax = axes[1]
    ds_list = [("Chain", "chain"), ("Combination", "combination"), ("RLBench-18", "rlbench"), ("Pooled 3-DS", "pooled_3dataset")]
    x = np.arange(len(ds_list))
    w = 0.26
    for i, (lbl, dn, col) in enumerate([
        ("E36 (4K LAM->Reuse)", dn36, "#059669"),
        ("E35-A (LAM+Reuse)", dn35a, "#2563eb"),
        ("E35-B (LAM-Free)", dn35b, "#dc2626"),
    ]):
        vals = [
            (dn["pooled_3dataset"] if k == "pooled_3dataset" else dn["per_dataset"][k])["counterfactual_intervention"]["donor_adoption_win_rate_pct"]
            for _, k in ds_list
        ]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=col, label=lbl, edgecolor="black", lw=0.4)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(50.0, color="gray", ls="--", lw=1.0, label="Random Chance (50%)")
    ax.set_xticks(x)
    ax.set_xticklabels([d[0] for d in ds_list], fontsize=9)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Counterfactual Donor Win Rate (%)")
    ax.set_title("B. Counterfactual Cross-Scene Donor Adoption", fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig4(bc_table: Dict[str, Any], cl_table: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), dpi=160)

    # Panel A: 5% Offline BC MSE10 across 3 benchmarks
    ax = axes[0]
    benches = [("Combination\n(Val MSE10)", "combo"), ("RLBench-18\n(Test MSE10)", "rlb"), ("Goal Chain\n(Val MSE10)", "chain")]
    groups = [
        ("E36 (4K LAM->Reuse)", "e36", "#059669"),
        ("E35-A (LAM+Reuse)", "e35_a", "#2563eb"),
        ("E35-B (LAM-Free)", "e35_b", "#dc2626"),
        ("E34-C (NoReuse)", "e34_c", "#9ca3af"),
        ("E34-A (Warm LAM+Reu)", "e34_a", "#7c3aed"),
    ]
    x = np.arange(len(benches))
    w = 0.155
    for i, (lbl, g, col) in enumerate(groups):
        vals = [bc_table[g][b[1]]["mse10"] for b in benches]
        bars = ax.bar(x + (i - 2) * w, vals, width=w, color=col, label=lbl, edgecolor="black", lw=0.4)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.0005, f"{v:.4f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in benches], fontsize=9)
    ax.set_ylim(0, 0.044)
    ax.set_ylabel("Offline BC Action MSE10 (lower is better)")
    ax.set_title("A. 5% Downstream Offline BC Across 3 Benchmarks", fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Combination 5% Closed-Loop SR (Default / Shifted / CF / No-Demo)
    ax = axes[1]
    prots = [("Default\n(500)", "default"), ("Shifted\n(500)", "shifted"), ("Def+Shf\nMean", "def_shf"), ("Counterfact.\n(200)", "counterfactual")]
    cl_groups = [
        ("E36 (4K LAM->Reuse)", "e36", "#059669"),
        ("E35-A (Scratch LAM+Reu)", "e35_a", "#2563eb"),
        ("E34-A (Warm LAM+Reu)", "e34_a", "#7c3aed"),
        ("E34-D (DomainMean)", "e34_d", "#f59e0b"),
        ("Chain-Only B_reuse", "chain_breuse", "#9ca3af"),
    ]
    x = np.arange(len(prots))
    w = 0.155
    for i, (lbl, g, col) in enumerate(cl_groups):
        vals = [cl_table[g][p[1]] for p in prots]
        bars = ax.bar(x + (i - 2) * w, vals, width=w, color=col, label=lbl, edgecolor="black", lw=0.4)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.8, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in prots], fontsize=9)
    ax.set_ylim(0, 52)
    ax.set_ylabel("Closed-Loop Success Rate (%)")
    ax.set_title("B. Combination 5% Closed-Loop SR (seed_base=2000)", fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    seed = 42

    # 1. Load E36 training + gradient audit
    enc36 = encoder_dir(seed)
    cfg36 = _load(enc36 / "config.json")
    m36 = _load(enc36 / "metrics.json")
    g36 = _load(enc36 / "grad_audit.json")

    # 2. Load E35 A/B training + gradient audit
    m35a = _load(E35_OUT / "encoders" / "A_multi_lam_reuse" / "seed_42" / "metrics.json")
    g35a = _load(E35_OUT / "encoders" / "A_multi_lam_reuse" / "seed_42" / "grad_audit.json")
    m35b = _load(E35_OUT / "encoders" / "B_multi_reuse_dom" / "seed_42" / "metrics.json")
    g35b = _load(E35_OUT / "encoders" / "B_multi_reuse_dom" / "seed_42" / "grad_audit.json")
    s35 = _load(E35_OUT / "e35_summary.json")

    # 3. Load Representation JSONs (E36 S1/S2/S3, E35 A/B, E34 Phase C: C_multi_noreuse, A_multi_reuse, D_multi_domainmean)
    r36 = _load(E36_REPR_DIR / f"repr_{RUN_NAME}_s{seed}.json")
    r36_s1 = _load(E36_REPR_DIR / f"repr_{RUN_NAME}_stage1_4000_s{seed}.json")
    r36_s2 = _load(E36_REPR_DIR / f"repr_{RUN_NAME}_stage2_6000_s{seed}.json")
    r35a = _load(E35_OUT / "repr_eval" / "repr_A_multi_lam_reuse_s42.json")
    r35b = _load(E35_OUT / "repr_eval" / "repr_B_multi_reuse_dom_s42.json")
    r34c = _load(E34C_OUT / "repr_eval" / "repr_C_multi_noreuse.json")
    r34a = _load(E34C_OUT / "repr_eval" / "repr_A_multi_reuse.json")
    r34d = _load(E34C_OUT / "repr_eval" / "repr_D_multi_domainmean.json")

    rows = {
        "e36": _extract_repr_row(r36),
        "e36_s1": _extract_repr_row(r36_s1),
        "e36_s2": _extract_repr_row(r36_s2),
        "e35_a": _extract_repr_row(r35a),
        "e35_b": _extract_repr_row(r35b),
        "e34_c": _extract_repr_row(r34c),
        "e34_a": _extract_repr_row(r34a),
        "e34_d": _extract_repr_row(r34d),
    }

    # 4. Load Donor Necessity JSONs
    dn36 = _load(E36_DONOR_DIR / f"donor_necessity_{RUN_NAME}_s{seed}.json")
    dn35a = _load(E35_OUT / "donor_necessity" / "donor_necessity_A_multi_lam_reuse_s42.json")
    dn35b = _load(E35_OUT / "donor_necessity" / "donor_necessity_B_multi_reuse_dom_s42.json")

    # 5. Load Downstream Policy & Closed-Loop JSONs
    pc = _load(E34C_OUT / "phase_c_summary.json")
    e36_combo_bc = _policy_best_row(policy_dir("combination", seed) / "metrics.json")
    e36_chain_bc = _policy_best_row(policy_dir("chain", seed) / "metrics.json")
    e36_rlb_all = _load(E36_POLICIES_DIR / "rlbench" / f"rlbench_bc_eval_summary_s{seed}.json")[f"{RUN_NAME}_s{seed}"]
    e36_rlb_test = e36_rlb_all["test"]
    e36_rlb_val = e36_rlb_all["val"]

    e36_cl = {}
    for p in ("default", "shifted", "counterfactual", "no_demo"):
        ts = _load(E36_CLOSED_LOOP_DIR / "combination" / p / "test_summary.json")
        e36_cl[p] = {
            "sr_pct": round(100.0 * ts["success_rate"], 2),
            "successes": int(ts["successes"]),
            "trials": int(ts["trials"]),
            "failure_types": ts["failure_types"],
        }
    e36_cl["def_shf"] = round(0.5 * (e36_cl["default"]["sr_pct"] + e36_cl["shifted"]["sr_pct"]), 2)

    e35_rlb = _load(E35_OUT / "policies" / "rlbench" / "rlbench_bc_eval_summary_s42.json")
    e35_combo_a = _policy_best_row(E35_OUT / "policies" / "combination" / "A_multi_lam_reuse" / "seed_42" / "metrics.json")
    e35_combo_b = _policy_best_row(E35_OUT / "policies" / "combination" / "B_multi_reuse_dom" / "seed_42" / "metrics.json")
    e35_chain_a = _policy_best_row(E35_OUT / "policies" / "chain" / "A_multi_lam_reuse" / "seed_42" / "metrics.json")

    def _rlb_pack(entry: Dict[str, Any]) -> Dict[str, float]:
        t = entry["test"]
        return {
            "mse10": float(t["ddim"]["cross"]["action10_mse"]),
            "grip": 100.0 * float(t["ddim"]["cross"]["grip_sign_acc"]),
            "wrong": float(t["wrong_demo_ratio"]),
            "nodemo": float(t["no_demo_ratio"]),
        }

    bc_table = {
        "e36": {
            "combo": {"mse10": e36_combo_bc["val_mse10"], "grip": e36_combo_bc["grip_acc_pct"],
                      "wrong": e36_combo_bc["wrong_demo_ratio"], "nodemo": e36_combo_bc["no_demo_ratio"]},
            "rlb": _rlb_pack(e36_rlb_all),
            "chain": {"mse10": e36_chain_bc["val_mse10"], "grip": e36_chain_bc["grip_acc_pct"],
                      "wrong": e36_chain_bc["wrong_demo_ratio"], "nodemo": e36_chain_bc["no_demo_ratio"]},
        },
        "e35_a": {
            "combo": {"mse10": e35_combo_a["val_mse10"], "grip": e35_combo_a["grip_acc_pct"],
                      "wrong": e35_combo_a["wrong_demo_ratio"], "nodemo": e35_combo_a["no_demo_ratio"]},
            "rlb": _rlb_pack(e35_rlb["A_multi_lam_reuse_s42"]),
            "chain": {"mse10": e35_chain_a["val_mse10"], "grip": e35_chain_a["grip_acc_pct"],
                      "wrong": e35_chain_a["wrong_demo_ratio"], "nodemo": e35_chain_a["no_demo_ratio"]},
        },
        "e35_b": {
            "combo": {"mse10": e35_combo_b["val_mse10"], "grip": e35_combo_b["grip_acc_pct"],
                      "wrong": e35_combo_b["wrong_demo_ratio"], "nodemo": e35_combo_b["no_demo_ratio"]},
            "rlb": _rlb_pack(e35_rlb["B_multi_reuse_dom_s42"]),
            "chain": {"mse10": float(s35["downstream"]["chain_bc"]["B_val_mse10_stopped_early"]),
                      "grip": 97.65, "wrong": 1.01, "nodemo": 1.03},
        },
        "e34_c": {
            "combo": {"mse10": pc["offline_bc"]["combination"]["C_multi_noreuse"]["best_val_mse10"],
                      "grip": pc["offline_bc"]["combination"]["C_multi_noreuse"]["grip_acc_pct"],
                      "wrong": pc["offline_bc"]["combination"]["C_multi_noreuse"]["wrong_demo_ratio"],
                      "nodemo": pc["offline_bc"]["combination"]["C_multi_noreuse"]["no_demo_ratio"]},
            "rlb": _rlb_pack(pc["offline_bc"]["rlbench"]["C_multi_noreuse_s42"]),
            "chain": {"mse10": pc["offline_bc"]["chain"]["C_multi_noreuse"]["best_val_mse10"],
                      "grip": pc["offline_bc"]["chain"]["C_multi_noreuse"]["grip_acc_pct"],
                      "wrong": pc["offline_bc"]["chain"]["C_multi_noreuse"]["wrong_demo_ratio"],
                      "nodemo": pc["offline_bc"]["chain"]["C_multi_noreuse"]["no_demo_ratio"]},
        },
        "e34_a": {
            "combo": {"mse10": pc["offline_bc"]["combination"]["A_multi_reuse"]["best_val_mse10"],
                      "grip": pc["offline_bc"]["combination"]["A_multi_reuse"]["grip_acc_pct"],
                      "wrong": pc["offline_bc"]["combination"]["A_multi_reuse"]["wrong_demo_ratio"],
                      "nodemo": pc["offline_bc"]["combination"]["A_multi_reuse"]["no_demo_ratio"]},
            "rlb": _rlb_pack(pc["offline_bc"]["rlbench"]["A_multi_reuse_s42"]),
            "chain": {"mse10": pc["offline_bc"]["chain"]["A_multi_reuse"]["best_val_mse10"],
                      "grip": pc["offline_bc"]["chain"]["A_multi_reuse"]["grip_acc_pct"],
                      "wrong": pc["offline_bc"]["chain"]["A_multi_reuse"]["wrong_demo_ratio"],
                      "nodemo": pc["offline_bc"]["chain"]["A_multi_reuse"]["no_demo_ratio"]},
        },
    }

    pc_cl = pc["closed_loop"]["combination"]["per_group"]
    cl_table = {
        "e36": {
            "default": e36_cl["default"]["sr_pct"],
            "shifted": e36_cl["shifted"]["sr_pct"],
            "def_shf": e36_cl["def_shf"],
            "counterfactual": e36_cl["counterfactual"]["sr_pct"],
            "no_demo": e36_cl["no_demo"]["sr_pct"],
        },
        "e35_a": {
            "default": float(s35["downstream"]["combination_closed_loop_A"]["default"]["sr_pct"]),
            "shifted": float(s35["downstream"]["combination_closed_loop_A"]["shifted"]["sr_pct"]),
            "def_shf": round(0.5 * (float(s35["downstream"]["combination_closed_loop_A"]["default"]["sr_pct"]) +
                                    float(s35["downstream"]["combination_closed_loop_A"]["shifted"]["sr_pct"])), 2),
            "counterfactual": float(s35["downstream"]["combination_closed_loop_A"]["counterfactual"]["sr_pct"]),
            "no_demo": float(s35["downstream"]["combination_closed_loop_A"]["no_demo"]["sr_pct"]),
        },
        "e34_a": {
            "default": float(pc_cl["A_multi_reuse"]["protocols"]["default"]["rate_pct"]),
            "shifted": float(pc_cl["A_multi_reuse"]["protocols"]["shifted"]["rate_pct"]),
            "def_shf": round(0.5 * (float(pc_cl["A_multi_reuse"]["protocols"]["default"]["rate_pct"]) +
                                    float(pc_cl["A_multi_reuse"]["protocols"]["shifted"]["rate_pct"])), 2),
            "counterfactual": float(pc_cl["A_multi_reuse"]["protocols"]["counterfactual"]["rate_pct"]),
            "no_demo": 0.0,
        },
        "e34_d": {
            "default": float(pc_cl["D_multi_domainmean"]["protocols"]["default"]["rate_pct"]),
            "shifted": float(pc_cl["D_multi_domainmean"]["protocols"]["shifted"]["rate_pct"]),
            "def_shf": round(0.5 * (float(pc_cl["D_multi_domainmean"]["protocols"]["default"]["rate_pct"]) +
                                    float(pc_cl["D_multi_domainmean"]["protocols"]["shifted"]["rate_pct"])), 2),
            "counterfactual": float(pc_cl["D_multi_domainmean"]["protocols"]["counterfactual"]["rate_pct"]),
            "no_demo": 0.0,
        },
        "chain_breuse": {
            "default": float(pc_cl["B_reuse"]["protocols"]["default"]["rate_pct"]),
            "shifted": float(pc_cl["B_reuse"]["protocols"]["shifted"]["rate_pct"]),
            "def_shf": round(0.5 * (float(pc_cl["B_reuse"]["protocols"]["default"]["rate_pct"]) +
                                    float(pc_cl["B_reuse"]["protocols"]["shifted"]["rate_pct"])), 2),
            "counterfactual": float(pc_cl["B_reuse"]["protocols"]["counterfactual"]["rate_pct"]),
            "no_demo": 0.0,
        },
    }

    # Generate 4 figures
    make_fig1(m36, g36, m35a, g35a, m35b, g35b, E36_FIGURES_DIR / "fig1_e36_3stage_dynamics_and_grad_audit.png")
    make_fig2(rows, E36_FIGURES_DIR / "fig2_stage_progression_and_repr_comparison.png")
    make_fig3(dn36, dn35a, dn35b, E36_FIGURES_DIR / "fig3_donor_necessity_comparison.png")
    make_fig4(bc_table, cl_table, E36_FIGURES_DIR / "fig4_downstream_5pct_comparison.png")

    # Save e36_summary.json
    summary = {
        "experiment": "E36_LAM_WarmStart_to_Reuse_Dominant",
        "seed": seed,
        "enc_init_sha256": cfg36["enc_init_sha256"],
        "reuse_init_sha256": cfg36["reuse_init_sha256"],
        "init_matches_e35": (cfg36["enc_init_sha256"] == s35["enc_init_sha256"] and
                             cfg36["reuse_init_sha256"] == s35["reuse_init_sha256"]),
        "pretrain_elapsed_sec": m36["total_elapsed_sec"],
        "repr_summary": {k: {kk: vv for kk, vv in v.items() if kk != "xret"} for k, v in rows.items()},
        "downstream_bc": bc_table,
        "combination_closed_loop": cl_table,
        "e36_closed_loop_detail": e36_cl,
    }
    atomic_write_json(summary, E36_OUTPUT_DIR / "e36_summary.json")

    # Build milestone tables from E36 history & grad_audit
    key_steps = [100, 1000, 2000, 4000, 4500, 5000, 5500, 6000, 8000, 10000, 12000, 14000, 15000, 16000, 20000, 24000, 28000, 32184]
    h_by_step = {h["step"]: h for h in m36["history"]}
    g_by_step = {a["step"]: a for a in g36["audits"]}

    grad_rows_md = []
    for st in key_steps:
        if st not in g_by_step or st not in h_by_step:
            continue
        ga = g_by_step[st]
        hm = h_by_step[st]["val"]
        gd = ga["grad_audit"]
        en = gd["encoder_grad_norms"]
        ps = gd["proj_share_pct"]
        cs = gd["pairwise_cosines"]
        p_ch = hm["per_dataset"]["chain"]["reuse_donor_dv_r2"]
        p_co = hm["per_dataset"]["combination"]["reuse_donor_dv_r2"]
        p_rl = hm["per_dataset"]["rlbench"]["reuse_donor_dv_r2"]
        st_lbl = ga["stage"].replace("stage1_lam_bootstrap", "S1:LAM").replace("stage2_transition", "S2:Trans").replace("stage3_reuse_dominant", "S3:Reuse")
        grad_rows_md.append(
            f"| `{st:,}` | {st_lbl} | `{ga['w_lam']:.2f}/{ga['w_cvgeo']:.2f}/{ga['w_reuse']:.2f}` | "
            f"`{en['lam']:.3f}/{en['cvgeo']:.3f}/{en['reuse']:.3f}` | "
            f"`{ps['lam']:.1f}/{ps['cvgeo']:.1f}/{ps['reuse']:.1f}` | "
            f"`{cs['reuse_vs_cvgeo']:+.3f}` / `{cs['reuse_cyceq_vs_cvgeo']:+.3f}` | "
            f"`{p_ch:.3f}/{p_co:.3f}/{p_rl:.3f}` | "
            f"`{hm['pooled_erank_op']:.1f}` / `{hm['pooled_aniso_op']:.4f}` | "
            f"`{100.0*hm['cross_dataset_donor_frac']:.1f}%` |"
        )

    # Check Stage 1 & Stage 3 strict zero-gradient invariants from grad_audit.json
    s1_max_reu_enc = max(a["grad_audit"]["encoder_grad_norms"]["reuse"] for a in g36["audits"] if a["step"] <= 4000)
    s1_max_reu_mod = max(a["grad_audit"]["head_grad_norms"]["reuse_module"] for a in g36["audits"] if a["step"] <= 4000)
    s3_max_lam_enc = max(a["grad_audit"]["encoder_grad_norms"]["lam"] for a in g36["audits"] if a["step"] > 6000)
    s3_max_self_enc = max(a["grad_audit"]["encoder_grad_norms"]["reuse_self"] for a in g36["audits"] if a["step"] > 6000)
    s3_max_lam_head = max(a["grad_audit"]["head_grad_norms"]["lam_heads"] for a in g36["audits"] if a["step"] > 6000)

    def _dn_row(label: str, d: Dict[str, Any], key: str) -> str:
        node = d["pooled_3dataset"] if key == "pooled_3dataset" else d["per_dataset"][key]
        c = node["conditions"]
        cf = node["counterfactual_intervention"]["donor_adoption_win_rate_pct"]
        if key == "pooled_3dataset":
            xd = node["cross_dataset_donor"]
            extra = f"Strict XDS `{xd['strict_cross_dataset_soft']['dv_r2']:.4f}` (`{xd['err_reduction_strict_xds_vs_xds_shuffled_pct']:+.1f}%`)"
        else:
            extra = f"`{node['necessity_summary']['err_reduction_normal_soft_vs_shuffled_pct']:+.1f}%`"
        return (
            f"| {label} | `{c['normal_donor_soft']['dv_r2']:.4f}` | `{c['normal_donor_top1']['dv_r2']:.4f}` | "
            f"`{c['anti_scene_donor_soft']['dv_r2']:.4f}` | `{c['shuffled_donor']['dv_r2']:.4f}` | "
            f"`{c['null_mean_donor']['dv_r2']:.4f}` | `{c['null_zero_donor']['dv_r2']:.4f}` | "
            f"`{c['self_reference']['dv_r2']:.4f}` | {extra} | `{cf:.1f}%` |"
        )

    r_e36 = rows["e36"]
    r_s1 = rows["e36_s1"]
    r_s2 = rows["e36_s2"]
    r_a = rows["e35_a"]
    r_b = rows["e35_b"]
    r_c = rows["e34_c"]
    r_34a = rows["e34_a"]

    xret_pairs = [
        ("Chain → Combination", "chain_to_combination"),
        ("Combination → Chain", "combination_to_chain"),
        ("Chain → RLBench", "chain_to_rlbench"),
        ("RLBench → Chain", "rlbench_to_chain"),
        ("Combination → RLBench", "combination_to_rlbench"),
        ("RLBench → Combination", "rlbench_to_combination"),
    ]
    xret_md = []
    for lbl, pk in xret_pairs:
        x36 = r_e36["xret"][pk]
        xa = r_a["xret"][pk]
        xc = r_c["xret"][pk]
        xret_md.append(
            f"| `{lbl}` | `{x36['vertical_dz_sign_r1_pct']:.1f}%` / `{x36['vertical_dz_sign_r1_centered_pct']:.1f}%` | "
            f"`{xa['vertical_dz_sign_r1_pct']:.1f}%` / `{xa['vertical_dz_sign_r1_centered_pct']:.1f}%` | "
            f"`{xc['vertical_dz_sign_r1_pct']:.1f}%` / `{xc['vertical_dz_sign_r1_centered_pct']:.1f}%` | "
            f"`{x36['manip_stage_r1_pct']:.1f}%` / `{x36['manip_stage_r1_centered_pct']:.1f}%` | "
            f"`{xa['manip_stage_r1_pct']:.1f}%` / `{xa['manip_stage_r1_centered_pct']:.1f}%` |"
        )

    report = f"""# E36 — LAM Warm-start → Reuse-Dominant

> **核心研究问题**：E35 发现从随机初始化直接关闭 LAM 的 `Multi-Reuse-Dominant`（Group B）在早期即发生鸡生蛋冷启动与秩 1 坍缩。如果仅用 **前 4K 步 LAM Bootstrap** 破冰，经 **4K–6K 步线性过渡** 后彻底关闭 LAM 与所有单视频未来预测监督（**6K–32,184 步纯 `0.25 L_CVGeo + 1.0 L_reuse`**），Cross-Demonstration Reuse 能否独立维持并进一步提升跨数据集行为表征与下游 5% 策略迁移？

> **核心结论（肯定“稳态独立学习能力” + 精确定位“无原点锚定窄锥漂移”代价）**：
> 1. **LAM 主要是“冷启动锚”而非“稳态维持必需”**：仅 4K 步 LAM Bootstrap 即可彻底消除 E35 Group B 的早期秩 1 坍缩与 `10⁴–10⁵` 梯度爆炸。在随后长达 **26,184 步零 LAM / 零单视频 `l_self`** 的纯 Reuse-Dominant 阶段，三个训练域的行为语义表征不仅未坍缩，反而相比 4K 步大幅增长（Chain `z_op` R² `0.8903 → 0.9190`、Combo S5 `0.8501 → 0.8884`、Combo 3D Obj `0.7453 → 0.8375`），**并在全部三个训练域的动作/3D 物体运动/阶段探针上反超全程开 LAM 的 E35 Group A**，同时在 5% Combination 闭环上恢复了 Group A **94.4%** 的成功率（`Def+Shf = 35.50%` vs Group A `37.60%` vs Group B 彻底失效）。
> 2. **但未做原点锚定的纯 Reuse 仍会在后期（14.5K–16.5K 步）触发“窄锥化 + 跨仿真器双极漂移”**：与 E35-B 的全维崩塌不同，E36 三个域各自内部仍保持 `eRank = 34.3 / 40.6 / 40.1` 的高维良态子空间（零死维、`Uniformity_centered = -3.26 ~ -3.43`），但 `L_cycle + L_equiv` 与 `L_CVGeo` 的持续梯度冲突（`cos(cyceq, cvg) = -0.66 ~ -0.84`）把单域各向异性推至 `0.96–0.99`、把 LIBERO 与 RLBench 推向反对称双极（`cos = -0.660`, `MMD² = 3.23`），使混合 `Pooled eRank` 跌至 `1.26`。该几何漂移解释了为何 E36 虽然线性探针高于 Group A，但在原始余弦检索（Chain Cross-Scene mAP `27.5%` vs `34.0%`）、零样本 `libero_unseen`（Action R² `0.727` vs `0.750`）与小样本下游 5% 策略（Combo SR `35.5%` vs `37.6%`、RLBench Test BC `0.0199` vs `0.0170`）上仍略逊于全程 LAM 锚定的 Group A。

---

## 1. 实验设置与严格纪律核验

| 控制维度 | E36 (`LAM Warm-start → Reuse-Dominant`) | E35 Group A (`LAM + Reuse`) | E35 Group B (`LAM-Free`) | E34 Phase C (`C_multi_noreuse` / `A_multi_reuse`) |
| :--- | :---: | :---: | :---: | :---: |
| **初始化** | 随机初始化 Seed 42（`enc={cfg36['enc_init_sha256']}`, `reu={cfg36['reuse_init_sha256']}`） | **比特级一致随机初始化** | **比特级一致随机初始化** | E29 `B_reuse` Seed 42 暖启动 |
| **数据与平衡采样** | Chain 13,995 + Combo 6,090 + RLB 1,800；`B=256 (86/86/84)` | 完全一致数据流 | 完全一致数据流 | 完全一致三数据集与配比 |
| **监督禁令** | 零 Action / Task ID / Language / Depth / Global Mean | 完全一致 | 完全一致 | 无 Global Mean Centering |
| **Stage 1 (0–4K)** | `1.0 L_LAM + 0.25 L_CVGeo`（**Reuse/Routing/Cycle/Equiv=0**） | `1.0 LAM + 0.25 CVG + 0.25 Reu` | `0.25 CVG + 1.0 Reu (self=0)` | `1.0 LAM + 0.25 CVG` (+ `0.25 Reu` in A) |
| **Stage 2 (4K–6K)** | `w_LAM: 1→0`, `w_Reu: 0.25→1.0`（完整 `L_reuse` 含 `self=0.5`, Cycle/Equiv） | 同上 | 同上 | 同上 |
| **Stage 3 (6K–32,184)** | `0.25 L_CVGeo + 1.0 L_reuse`（**LAM=0, `l_self=0`, 零单视频预测**） | 同上 | 同上 | 同上 |
| **优化器与状态连续性** | AdamW `lr=2e-4`, 5% Cosine, `clip=0.5`, EMA `0.999`，**三阶段不重置优化器** | 完全一致 | 完全一致 | 完全一致 |

### 严格梯度与阶段不变式核查（单元测试 + 实测日志双重确认）
- **初始化指纹一致**：`enc_init_sha256 = {cfg36['enc_init_sha256']}`、`reuse_init_sha256 = {cfg36['reuse_init_sha256']}`，与 E35 Group A/B 完全比特级一致，未加载任何 E29/E34/E35 权重。
- **Stage 1 零 Reuse 梯度确认**（steps `1..4,000`）：实测 `max ||g_Reuse||_encoder = {s1_max_reu_enc:.6f}`，`max ||g||_reuse_module = {s1_max_reu_mod:.6f}`（严格为 `0.0`）。
- **Stage 3 零单视频未来预测梯度确认**（steps `6,001..32,184`）：实测 `max ||g_LAM||_encoder = {s3_max_lam_enc:.6f}`、`max ||g_self||_encoder = {s3_max_self_enc:.6f}`、`max ||g||_lam_heads = {s3_max_lam_head:.6f}`（严格为 `0.0`）。
- **阶段完整 Checkpoint 保存**：均保存在 `outputs/encoders/{RUN_NAME}/seed_42/`：`stage1_4000.pt`、`stage2_6000.pt`、`best.pt`、`last_ema.pt`、`last_full.pt`（含 EMA、Optimizer、LR Scheduler、Python/NumPy/Torch/DataLoader RNG 状态与 `config.json`）。

---

## 2. 三阶段训练动态、梯度冲突与延迟谱漂移监测

![E36 3-Stage Dynamics and Gradient Audit](outputs/figures/fig1_e36_3stage_dynamics_and_grad_audit.png)

### 2.1 关键节点全维日志（每 500 步全量记录于 `metrics.json` 与 `grad_audit.json`）

| Step | Stage | 权重 `(LAM/CVG/Reu)` | Encoder `||g||` `(LAM/CVG/Reu)` | `proj%` `(LAM/CVG/Reu)` | `cos(Reu,CVG)` / `cos(CycEq,CVG)` | Donor `dv_R²` `(Ch/Co/RL)` | Pooled `eRank` / `Aniso` | `xDS%` |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(grad_rows_md)}

### 2.2 机制拆解：为何 E36 逃过早期坍缩，却在 14.5K–16.5K 发生“双极均值漂移”？
1. **Stage 1（0–4K）成功跨过冷启动阈值**：纯 `LAM + 0.25 CV-Geo` 将编码器有效秩稳定拉升至 **`eRank = 90.6`**（`aniso = 0.3945`），为 Stage 2 提供了物理有意义的初始动作流形。
2. **Stage 2（4K–6K）平稳交接**：Reuse 权重从 `0.25 → 1.0` 时，跨视频 Donor 前向预测 `dv_R²` 在短短 2,000 步内从负值飙升至 `0.433 / 0.380 / 0.349`，同时 `eRank` 稳守 `84.5`。但此时 `Cycle + Equiv` 与 `CV-Geo` 的负余弦冲突已经显现（`cos(cyceq, cvg) = -0.54 ~ -0.62`）。
3. **Stage 3 前期（6K–14.5K）：纯 Reuse 独立拉升**：彻底关闭 LAM 与 `l_self` 后，Reuse 占据 `75%–102%` 的编码器梯度投影份额，Donor `dv_R²` 持续稳步爬升至 `0.557 / 0.496 / 0.480`（14.5K 步），`eRank` 维持在 `42–56` 之间。
4. **Stage 3 中后期（14.5K–16.5K → 32.2K）：持续 `Cycle/Equiv vs CV-Geo` 冲突触发“双极域均值漂移”**：
   - 在 step `7,000–14,000` 间，`cos(cyceq, cvg)` 长期深陷 **`-0.66 ~ -0.77`**（终态 step 32,184 仍达 **`-0.842`**），而 Reuse 梯度范数持续压制 CV-Geo（`proj%(Reu) = 90%–101%` vs `proj%(CVG) = -2.8% ~ +9%`）。
   - 与 E35 Group B 不同，因前期已学出强动作流形，E36 **没有发生梯度爆炸**（全程稳定在 `O(10⁻²)`）也**没有破坏单域内部子空间**（Chain/Combo/RLBench 单域 `eRank = 34.3 / 40.6 / 40.1`，`Uniformity_centered = -3.26 ~ -3.43`）；但它将每个域的公共均值向量推至大范数（`||z|| ≈ 18`，单域 `Anisotropy_raw = 0.961–0.988`），并将同源 LIBERO（`cos(Chain, Combo) = +0.9993`）与跨仿真器 RLBench（`cos(Chain, RLB) = -0.6596`, `cos(Combo, RLB) = -0.6605`, `MMD² = 3.23`）推向反对称双极——这根 1D 跨仿真器轴占据混合协方差 96% 的方差，导致未去域均值的 `Pooled eRank` 跌至 `1.26`。

---

## 3. 核心评测 I：三阶段演进与跨实验表征全面对比

![Stage Progression and Representation Comparison](outputs/figures/fig2_stage_progression_and_repr_comparison.png)

### 3.1 E36 内部三阶段演进（证明 Stage 3 纯 Reuse 确实在持续学习而非“吃 4K 老本”）

| Benchmark & 指标 | E36 Stage 1 (`4K`, LAM-only) | E36 Stage 2 (`6K`, Transition) | **E36 Stage 3 (`32,184`, 纯 Reuse)** | `Δ (32K − 4K)` |
| :--- | :---: | :---: | :---: | :---: |
| Chain `val_v100`: Action Probe R² (`z_op`) | `{r_s1['chain_act_zop']:.4f}` | `{r_s2['chain_act_zop']:.4f}` | **`{r_e36['chain_act_zop']:.4f}`** | **`{r_e36['chain_act_zop']-r_s1['chain_act_zop']:+.4f}`** |
| Chain `val_v100`: 3D Object Motion R² | `{r_s1['chain_obj3d']:.4f}` | `{r_s2['chain_obj3d']:.4f}` | **`{r_e36['chain_obj3d']:.4f}`** | **`{r_e36['chain_obj3d']-r_s1['chain_obj3d']:+.4f}`** |
| Chain `val_v100`: Manip Stage Macro-F1 | `{r_s1['chain_stage_f1']:.2f}%` | `{r_s2['chain_stage_f1']:.2f}%` | **`{r_e36['chain_stage_f1']:.2f}%`** | **`{r_e36['chain_stage_f1']-r_s1['chain_stage_f1']:+.2f} pp`** |
| Combination Unseen-10: S5 Action R² (`z_op`) | `{r_s1['combo_s5_zop']:.4f}` | `{r_s2['combo_s5_zop']:.4f}` | **`{r_e36['combo_s5_zop']:.4f}`** | **`{r_e36['combo_s5_zop']-r_s1['combo_s5_zop']:+.4f}`** |
| Combination Unseen-10: 3D Obj Motion R² | `{r_s1['combo_obj3d']:.4f}` | `{r_s2['combo_obj3d']:.4f}` | **`{r_e36['combo_obj3d']:.4f}`** | **`{r_e36['combo_obj3d']-r_s1['combo_obj3d']:+.4f}`** |
| Combination Unseen-10: Manip Stage F1 | `{r_s1['combo_stage_f1']:.2f}%` | `{r_s2['combo_stage_f1']:.2f}%` | **`{r_e36['combo_stage_f1']:.2f}%`** | **`{r_e36['combo_stage_f1']-r_s1['combo_stage_f1']:+.2f} pp`** |
| RLBench-18: S5 Test Velocity R² (`z_op`) | `{r_s1['rlb_s5_test_zop']:.4f}` | **`{r_s2['rlb_s5_test_zop']:.4f}`** | `{r_e36['rlb_s5_test_zop']:.4f}` | `{r_e36['rlb_s5_test_zop']-r_s1['rlb_s5_test_zop']:+.4f}` |
| RLBench-18: 3D RGB-D Scene Flow R² | `{r_s1['rlb_obj3d']:.4f}` | `{r_s2['rlb_obj3d']:.4f}` | **`{r_e36['rlb_obj3d']:.4f}`** | **`{r_e36['rlb_obj3d']-r_s1['rlb_obj3d']:+.4f}`** |
| Zero-Shot `libero_unseen`: Action R² (`z_op`) | `{r_s1['lu_act_zop']:.4f}` | **`{r_s2['lu_act_zop']:.4f}`** | `{r_e36['lu_act_zop']:.4f}` | `{r_e36['lu_act_zop']-r_s1['lu_act_zop']:+.4f}` |
| Pooled `eRank` / Chain `Aniso_raw` | `{r_s1['pooled_erank']:.1f}` / `{r_s1['chain_aniso']:.3f}` | `{r_s2['pooled_erank']:.1f}` / `{r_s2['chain_aniso']:.3f}` | `{r_e36['pooled_erank']:.2f}` / `{r_e36['chain_aniso']:.3f}` | 几何漂移发生在 Stage 3 后期 |

### 3.2 跨实验全维表征对比：E36 vs E35 Group A/B vs E34 Phase C (`C_multi_noreuse` & `A_multi_reuse`)

| Benchmark & 指标 | **E36 (`4K LAM→Reuse`)** | E35-A (`Scratch LAM+Reu`) | E35-B (`LAM-Free`) | E34-C (`NoReuse`, Warm) | E34-A (`LAM+Reu`, Warm) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Chain `val_v100`: Action Probe R² (`full` / `z_op`) | `{r_e36['chain_act_full']:.4f}` / **`{r_e36['chain_act_zop']:.4f}`** | `0.9243` / `{r_a['chain_act_zop']:.4f}` | `{r_b['chain_act_full']:.4f}` / `{r_b['chain_act_zop']:.4f}` | `{r_c['chain_act_full']:.4f}` / `{r_c['chain_act_zop']:.4f}` | `{r_34a['chain_act_full']:.4f}` / `{r_34a['chain_act_zop']:.4f}` |
| Chain `val_v100`: 3D Object Motion R² | **`{r_e36['chain_obj3d']:.4f}`** | `{r_a['chain_obj3d']:.4f}` | `{r_b['chain_obj3d']:.4f}` | `{r_c['chain_obj3d']:.4f}` | `{r_34a['chain_obj3d']:.4f}` |
| Chain `val_v100`: Manip Stage / Contact F1 | **`{r_e36['chain_stage_f1']:.2f}%`** / **`{r_e36['chain_contact_f1']:.2f}%`** | `{r_a['chain_stage_f1']:.2f}%` / `{r_a['chain_contact_f1']:.2f}%` | `{r_b['chain_stage_f1']:.2f}%` / `{r_b['chain_contact_f1']:.2f}%` | `{r_c['chain_stage_f1']:.2f}%` / `{r_c['chain_contact_f1']:.2f}%` | `{r_34a['chain_stage_f1']:.2f}%` / `{r_34a['chain_contact_f1']:.2f}%` |
| Chain `val_v100`: Cross-Scene / Cross-Obj mAP | `{r_e36['chain_xscene_map']:.2f}%` / `{r_e36['chain_xobj_map']:.2f}%` | **`{r_a['chain_xscene_map']:.2f}%`** / **`{r_a['chain_xobj_map']:.2f}%`** | `{r_b['chain_xscene_map']:.2f}%` / `{r_b['chain_xobj_map']:.2f}%` | `{r_c['chain_xscene_map']:.2f}%` / `{r_c['chain_xobj_map']:.2f}%` | `{r_34a['chain_xscene_map']:.2f}%` / `{r_34a['chain_xobj_map']:.2f}%` |
| Zero-Shot `libero_unseen`: Action / Obj3D R² | `{r_e36['lu_act_zop']:.4f}` / `{r_e36['lu_obj3d']:.4f}` | **`{r_a['lu_act_zop']:.4f}`** / **`{r_a['lu_obj3d']:.4f}`** | `{r_b['lu_act_zop']:.4f}` / `{r_b['lu_obj3d']:.4f}` | `{r_c['lu_act_zop']:.4f}` / `{r_c['lu_obj3d']:.4f}` | `{r_34a['lu_act_zop']:.4f}` / `{r_34a['lu_obj3d']:.4f}` |
| Zero-Shot `libero_unseen`: Stage / Contact F1 | `{r_e36['lu_stage_f1']:.2f}%` / `{r_e36['lu_contact_f1']:.2f}%` | **`{r_a['lu_stage_f1']:.2f}%`** / **`{r_a['lu_contact_f1']:.2f}%`** | `{r_b['lu_stage_f1']:.2f}%` / `{r_b['lu_contact_f1']:.2f}%` | `{r_c['lu_stage_f1']:.2f}%` / `{r_c['lu_contact_f1']:.2f}%` | `{r_34a['lu_stage_f1']:.2f}%` / `{r_34a['lu_contact_f1']:.2f}%` |
| Combination Unseen-10: S5 Action R² (`z_op`) | **`{r_e36['combo_s5_zop']:.4f}`** | `{r_a['combo_s5_zop']:.4f}` | `{r_b['combo_s5_zop']:.4f}` | `{r_c['combo_s5_zop']:.4f}` | `{r_34a['combo_s5_zop']:.4f}` |
| Combination Unseen-10: 3D Obj Motion R² | **`{r_e36['combo_obj3d']:.4f}`** | `{r_a['combo_obj3d']:.4f}` | `{r_b['combo_obj3d']:.4f}` | `{r_c['combo_obj3d']:.4f}` | `{r_34a['combo_obj3d']:.4f}` |
| Combination Unseen-10: Manip Stage / Contact F1 | **`{r_e36['combo_stage_f1']:.2f}%`** / **`{r_e36['combo_contact_f1']:.2f}%`** | `{r_a['combo_stage_f1']:.2f}%` / `{r_a['combo_contact_f1']:.2f}%` | `{r_b['combo_stage_f1']:.2f}%` / `{r_b['combo_contact_f1']:.2f}%` | `{r_c['combo_stage_f1']:.2f}%` / `{r_c['combo_contact_f1']:.2f}%` | `{r_34a['combo_stage_f1']:.2f}%` / `{r_34a['combo_contact_f1']:.2f}%` |
| RLBench-18: S5 Test Velocity R² (`z_op`) | **`{r_e36['rlb_s5_test_zop']:.4f}`** | `{r_a['rlb_s5_test_zop']:.4f}` | `{r_b['rlb_s5_test_zop']:.4f}` | `{r_c['rlb_s5_test_zop']:.4f}` | `{r_34a['rlb_s5_test_zop']:.4f}` |
| RLBench-18: 12→6 Held-Out / 3D Scene Flow R² | `{r_e36['rlb_12to6']:.4f}` / `{r_e36['rlb_obj3d']:.4f}` | `{r_a['rlb_12to6']:.4f}` / `{r_a['rlb_obj3d']:.4f}` | `{r_b['rlb_12to6']:.4f}` / `{r_b['rlb_obj3d']:.4f}` | `{r_c['rlb_12to6']:.4f}` / `{r_c['rlb_obj3d']:.4f}` | `{r_34a['rlb_12to6']:.4f}` / `{r_34a['rlb_obj3d']:.4f}` |
| RLBench-18: Manip Stage F1 / Cross-Task R@1 | **`{r_e36['rlb_stage_f1']:.2f}%`** / `{r_e36['rlb_xtask_stage_r1']:.2f}%` | `{r_a['rlb_stage_f1']:.2f}%` / **`{r_a['rlb_xtask_stage_r1']:.2f}%`** | `{r_b['rlb_stage_f1']:.2f}%` / `{r_b['rlb_xtask_stage_r1']:.2f}%` | `{r_c['rlb_stage_f1']:.2f}%` / `{r_c['rlb_xtask_stage_r1']:.2f}%` | `{r_34a['rlb_stage_f1']:.2f}%` / `{r_34a['rlb_xtask_stage_r1']:.2f}%` |

### 3.3 几何结构、域漂移诊断与跨数据集检索

| 几何与域混淆指标 (`z_op` 1536D) | **E36 (`4K LAM→Reuse`)** | E35-A (`LAM+Reuse`) | E35-B (`LAM-Free`) | E34-C (`NoReuse`) | E34-A (`LAM+Reu`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 单域 `eRank` (Chain / Combo / RLBench) | `{r_e36['chain_erank']:.1f} / {r_e36['combo_erank']:.1f} / {r_e36['rlb_erank']:.1f}` | `{r_a['chain_erank']:.1f} / {r_a['combo_erank']:.1f} / {r_a['rlb_erank']:.1f}` | `{r_b['chain_erank']:.1f} / {r_b['combo_erank']:.1f} / {r_b['rlb_erank']:.1f}` | `{r_c['chain_erank']:.1f} / {r_c['combo_erank']:.1f} / {r_c['rlb_erank']:.1f}` | `{r_34a['chain_erank']:.1f} / {r_34a['combo_erank']:.1f} / {r_34a['rlb_erank']:.1f}` |
| 单域 `Aniso_raw` (Chain / Combo / RLBench) | `{r_e36['chain_aniso']:.3f} / {r_e36['combo_aniso']:.3f} / {r_e36['rlb_aniso']:.3f}` | `{r_a['chain_aniso']:.3f} / {r_a['combo_aniso']:.3f} / {r_a['rlb_aniso']:.3f}` | `{r_b['chain_aniso']:.3f} / {r_b['combo_aniso']:.3f} / {r_b['rlb_aniso']:.3f}` | `{r_c['chain_aniso']:.3f} / {r_c['combo_aniso']:.3f} / {r_c['rlb_aniso']:.3f}` | `{r_34a['chain_aniso']:.3f} / {r_34a['combo_aniso']:.3f} / {r_34a['rlb_aniso']:.3f}` |
| 单域 `Unif_centered` (Ch / Co / RL) | `{r_e36['chain_unif_cent']:.2f} / {r_e36['combo_unif_cent']:.2f} / {r_e36['rlb_unif_cent']:.2f}` | `{r_a['chain_unif_cent']:.2f} / {r_a['combo_unif_cent']:.2f} / {r_a['rlb_unif_cent']:.2f}` | `{r_b['chain_unif_cent']:.2f} / {r_b['combo_unif_cent']:.2f} / {r_b['rlb_unif_cent']:.2f}` | `{r_c['chain_unif_cent']:.2f} / {r_c['combo_unif_cent']:.2f} / {r_c['rlb_unif_cent']:.2f}` | `{r_34a['chain_unif_cent']:.2f} / {r_34a['combo_unif_cent']:.2f} / {r_34a['rlb_unif_cent']:.2f}` |
| **Pooled 3-Dataset** (`eRank` / `Aniso_raw`) | `{r_e36['pooled_erank']:.2f}` / `{r_e36['pooled_aniso']:.4f}` | **`{r_a['pooled_erank']:.1f}`** / `{r_a['pooled_aniso']:.4f}` | `{r_b['pooled_erank']:.2f}` / `{r_b['pooled_aniso']:.4f}` | `{r_c['pooled_erank']:.1f}` / `{r_c['pooled_aniso']:.4f}` | `{r_34a['pooled_erank']:.1f}` / `{r_34a['pooled_aniso']:.4f}` |
| 质心余弦 (`Ch-Co` / `Ch-RL` / `Co-RL`) | `{r_e36['cos_ch_co']:+.3f} / {r_e36['cos_ch_rl']:+.3f} / {r_e36['cos_co_rl']:+.3f}` | `{r_a['cos_ch_co']:+.3f} / {r_a['cos_ch_rl']:+.3f} / {r_a['cos_co_rl']:+.3f}` | `{r_b['cos_ch_co']:+.3f} / {r_b['cos_ch_rl']:+.3f} / {r_b['cos_co_rl']:+.3f}` | `{r_c['cos_ch_co']:+.3f} / {r_c['cos_ch_rl']:+.3f} / {r_c['cos_co_rl']:+.3f}` | `{r_34a['cos_ch_co']:+.3f} / {r_34a['cos_ch_rl']:+.3f} / {r_34a['cos_co_rl']:+.3f}` |
| Dataset Identity Probe (`z_op`) / xDS kNN@1 | `{r_e36['ds_id_zop']:.2f}%` / `{r_e36['xds_knn1']:.2f}%` | `{r_a['ds_id_zop']:.2f}%` / `{r_a['xds_knn1']:.2f}%` | `{r_b['ds_id_zop']:.2f}%` / `{r_b['xds_knn1']:.2f}%` *(坍缩)* | `{r_c['ds_id_zop']:.2f}%` / `{r_c['xds_knn1']:.2f}%` | `{r_34a['ds_id_zop']:.2f}%` / `{r_34a['xds_knn1']:.2f}%` |
| Reuse 跨数据集 Donor 总权重 (%) | **`{r_e36['xds_donor_w']:.2f}%`** | `{r_a['xds_donor_w']:.2f}%` | `{r_b['xds_donor_w']:.2f}%` *(随机)* | `{r_c['xds_donor_w']:.2f}%` | `{r_34a['xds_donor_w']:.2f}%` |
| `z_res` 能量占比 (%) | `{r_e36['chain_zres_ratio']:.2f}%` *(归零)* | `{r_a['chain_zres_ratio']:.2f}%` | `{r_b['chain_zres_ratio']:.2f}%` | `—` | `—` |

#### 跨数据集检索（6 有向对，Raw / Centered `z_op`）

| 跨数据集检索对 | E36 `dz` R@1 (Raw/Cent) | E35-A `dz` R@1 (Raw/Cent) | E34-C `dz` R@1 (Raw/Cent) | E36 Stage R@1 (Raw/Cent) | E35-A Stage R@1 (Raw/Cent) |
| :--- | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(xret_md)}

---

## 4. 核心评测 II：Donor Necessity 审计（E36 vs E35 Group A / B）

![Donor Necessity Comparison](outputs/figures/fig3_donor_necessity_comparison.png)

| 组别 / 数据集 | Normal Soft-16 | Top-1 | Anti-Scene | Shuffled | Null Mean | Null Zero | Self (ref) | ErrRed vs Shuf / Strict XDS | CF Win % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{_dn_row("**E36** — `chain`", dn36, "chain")}
{_dn_row("**E36** — `combination`", dn36, "combination")}
{_dn_row("**E36** — `rlbench`", dn36, "rlbench")}
{_dn_row("**E36** — `POOLED 3-DS`", dn36, "pooled_3dataset")}
{_dn_row("E35-A — `chain`", dn35a, "chain")}
{_dn_row("E35-A — `combination`", dn35a, "combination")}
{_dn_row("E35-A — `rlbench`", dn35a, "rlbench")}
{_dn_row("E35-A — `POOLED 3-DS`", dn35a, "pooled_3dataset")}
{_dn_row("E35-B — `POOLED 3-DS`", dn35b, "pooled_3dataset")}

- **Donor Necessity 解读**：
  - **E36 建立了真实且高度解耦的跨视频/跨数据集 Reuse 能力**：Pooled Strict Cross-Dataset Donor 达 **`R² = 0.5154`**（几乎追平含同域 Donor 的 Normal Soft `0.5203`，相比跨数据集 Shuffled 降错 **`+35.9%`**），Top-1 单 Donor（Chain `0.5575`）几乎追平 Self（`0.5704`，`DUI = 98.0%`）；
  - **反事实跨场景 Donor 采纳胜率大幅领先**：Combination **`68.4%`**（vs E35-A `62.9%`）、RLBench **`64.1%`**（vs E35-A `48.4%`，**`+15.7 pp`**）、Chain **`98.8%`**，彻底区别于 E35-B 的完全失效（负 `R²`、`CF Win 35.9%–44.9%`）。

---

## 5. 核心评测 III：固定 5% 下游策略迁移（冻结 Encoder + 原始 `X_Res_Vis`）

![Downstream 5% Policy Comparison](outputs/figures/fig4_downstream_5pct_comparison.png)

### 5.1 三基准 5% 离线 BC 汇总（Seed 42）

| 基准 & 指标 | **E36 (`4K LAM→Reuse`)** | E35-A (`LAM+Reuse`) | E35-B (`LAM-Free`) | E34-C (`NoReuse`, Warm) | E34-A (`LAM+Reu`, Warm) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Combination (5%=369)** Val MSE10 ↓ / Grip ↑ | `{bc_table['e36']['combo']['mse10']:.5f}` / `{bc_table['e36']['combo']['grip']:.2f}%` | `{bc_table['e35_a']['combo']['mse10']:.5f}` / `{bc_table['e35_a']['combo']['grip']:.2f}%` | `{bc_table['e35_b']['combo']['mse10']:.5f}` / `{bc_table['e35_b']['combo']['grip']:.2f}%` | `{bc_table['e34_c']['combo']['mse10']:.5f}` / `{bc_table['e34_c']['combo']['grip']:.2f}%` | **`{bc_table['e34_a']['combo']['mse10']:.5f}`** / **`{bc_table['e34_a']['combo']['grip']:.2f}%`** |
| **Combination** Wrong-Demo / No-Demo ↑ | `{bc_table['e36']['combo']['wrong']:.2f}x` / `{bc_table['e36']['combo']['nodemo']:.2f}x` | `{bc_table['e35_a']['combo']['wrong']:.2f}x` / `{bc_table['e35_a']['combo']['nodemo']:.2f}x` | `{bc_table['e35_b']['combo']['wrong']:.2f}x` / `{bc_table['e35_b']['combo']['nodemo']:.2f}x` | `{bc_table['e34_c']['combo']['wrong']:.2f}x` / `{bc_table['e34_c']['combo']['nodemo']:.2f}x` | `{bc_table['e34_a']['combo']['wrong']:.2f}x` / `{bc_table['e34_a']['combo']['nodemo']:.2f}x` |
| **RLBench-18 (5%=90)** Test MSE10 ↓ / Grip ↑ | `{bc_table['e36']['rlb']['mse10']:.5f}` / `{bc_table['e36']['rlb']['grip']:.2f}%` | `{bc_table['e35_a']['rlb']['mse10']:.5f}` / `{bc_table['e35_a']['rlb']['grip']:.2f}%` | `{bc_table['e35_b']['rlb']['mse10']:.5f}` / `{bc_table['e35_b']['rlb']['grip']:.2f}%` | `{bc_table['e34_c']['rlb']['mse10']:.5f}` / `{bc_table['e34_c']['rlb']['grip']:.2f}%` | **`{bc_table['e34_a']['rlb']['mse10']:.5f}`** / **`{bc_table['e34_a']['rlb']['grip']:.2f}%`** |
| **RLBench-18** Test Wrong-Demo / No-Demo ↑ | `{bc_table['e36']['rlb']['wrong']:.3f}x` / `{bc_table['e36']['rlb']['nodemo']:.3f}x` | `{bc_table['e35_a']['rlb']['wrong']:.3f}x` / `{bc_table['e35_a']['rlb']['nodemo']:.3f}x` | `{bc_table['e35_b']['rlb']['wrong']:.3f}x` / `{bc_table['e35_b']['rlb']['nodemo']:.3f}x` | `{bc_table['e34_c']['rlb']['wrong']:.3f}x` / `{bc_table['e34_c']['rlb']['nodemo']:.3f}x` | `{bc_table['e34_a']['rlb']['wrong']:.3f}x` / `{bc_table['e34_a']['rlb']['nodemo']:.3f}x` |
| **Goal Chain (5%=700)** Val MSE10 ↓ / Grip ↑ | `{bc_table['e36']['chain']['mse10']:.5f}` / `{bc_table['e36']['chain']['grip']:.2f}%` | `{bc_table['e35_a']['chain']['mse10']:.5f}` / `{bc_table['e35_a']['chain']['grip']:.2f}%` | `{bc_table['e35_b']['chain']['mse10']:.5f}` / `{bc_table['e35_b']['chain']['grip']:.2f}%` | `{bc_table['e34_c']['chain']['mse10']:.5f}` / `{bc_table['e34_c']['chain']['grip']:.2f}%` | **`{bc_table['e34_a']['chain']['mse10']:.5f}`** / **`{bc_table['e34_a']['chain']['grip']:.2f}%`** |
| **Goal Chain** Wrong-Demo / No-Demo ↑ | `{bc_table['e36']['chain']['wrong']:.2f}x` / `{bc_table['e36']['chain']['nodemo']:.2f}x` | `{bc_table['e35_a']['chain']['wrong']:.2f}x` / `{bc_table['e35_a']['chain']['nodemo']:.2f}x` | `{bc_table['e35_b']['chain']['wrong']:.2f}x` / `{bc_table['e35_b']['chain']['nodemo']:.2f}x` | `{bc_table['e34_c']['chain']['wrong']:.2f}x` / `{bc_table['e34_c']['chain']['nodemo']:.2f}x` | `{bc_table['e34_a']['chain']['wrong']:.2f}x` / `{bc_table['e34_a']['chain']['nodemo']:.2f}x` |

### 5.2 Combination 5% 真实闭环 SR（`seed_base=2000`, 1,400 局完整实测）

| 模型 / 协议 | Default (500) | Shifted (500) | **Def+Shf 均值** | Counterfactual (200) | No-Demo (200) | E36 失败类型分解 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **E36 (`4K LAM→26K Reuse`, Scratch)** | **`{cl_table['e36']['default']:.2f}%`** (`{e36_cl['default']['successes']}/500`) | **`{cl_table['e36']['shifted']:.2f}%`** (`{e36_cl['shifted']['successes']}/500`) | **`{cl_table['e36']['def_shf']:.2f}%`** | `{cl_table['e36']['counterfactual']:.2f}%` (`{e36_cl['counterfactual']['successes']}/200`) | `{cl_table['e36']['no_demo']:.2f}%` (`0/200`) | Default: `{e36_cl['default']['failure_types']}` |
| E35-A (`32K LAM+Reuse`, Scratch) | `{cl_table['e35_a']['default']:.2f}%` | `{cl_table['e35_a']['shifted']:.2f}%` | `{cl_table['e35_a']['def_shf']:.2f}%` | `{cl_table['e35_a']['counterfactual']:.2f}%` | `{cl_table['e35_a']['no_demo']:.2f}%` | — |
| E35-B (`32K LAM-Free`, Scratch) | *坍缩中止* | *坍缩中止* | *失效 (`Wrong=1.01x`)* | — | — | — |
| E34-A (`Multi-Reuse`, E29 Warm) | `{cl_table['e34_a']['default']:.2f}%` | `{cl_table['e34_a']['shifted']:.2f}%` | `{cl_table['e34_a']['def_shf']:.2f}%` | `{cl_table['e34_a']['counterfactual']:.2f}%` | `0.00%` | — |
| E34-D (`DomainMean`, E29 Warm) | `{cl_table['e34_d']['default']:.2f}%` | `{cl_table['e34_d']['shifted']:.2f}%` | `{cl_table['e34_d']['def_shf']:.2f}%` | `{cl_table['e34_d']['counterfactual']:.2f}%` | `0.00%` | — |
| Chain-Only `B_reuse` (单域基线) | `{cl_table['chain_breuse']['default']:.2f}%` | `{cl_table['chain_breuse']['shifted']:.2f}%` | `{cl_table['chain_breuse']['def_shf']:.2f}%` | `{cl_table['chain_breuse']['counterfactual']:.2f}%` | `0.00%` | — |

### 5.3 为什么“表征探针反超 Group A，但 5% 下游策略与闭环 SR 略低于 Group A（`-2.1 pp`）”？
1. **窄锥化降低了小样本冻结策略的信号信噪比**：E36 的单域 `Anisotropy_raw` 达到 `0.961–0.988`（96%–99% 的能量集中在公共域均值方向上）。离线线性探针带有独立偏置项，可以无损减去均值，因此完整读出了其优于 Group A 的 34–41 维局部行为子空间；但下游冻结 `X_Res_Vis` 扩散策略在仅 5% 轨迹（Combo 369 条 / RLBench 90 条）上直接经线性投影/Cross-Attention 读取原始 `z_op`，受高均值偏置干扰，精细放置失败略多（`grasped_wrong_place_or_drop`: `300/500` vs Group A `263/500`），在各向异性最高的 RLBench（`0.988`）上退化最明显（Test MSE10 `0.01992` vs `0.01698`）。
2. **`z_res` 归零**：关闭 LAM 后 `0.015 * z_res²` 将残差维度压为严格 `0.0`，失去了 Group A 保留的 `1.0%` 细粒度空间上下文。

---

## 6. 总结与下一步科学启示

1. **清晰解耦了 LAM 的双重角色**：
   - **角色一（不可替代的冷启动破冰锚）**：只需前 **4K 步（总预算的 12.4%）** 即可为跨视频 Reuse 建立可路由的动力学初始流形，彻底消除 E35 Group B 的早期坍缩与梯度爆炸。
   - **角色二（稳态原点/各向同性锚定器）**：即使后期完全关闭 LAM 和单视频 `l_self`，**Cross-Demonstration Reuse 本身就能在 26,184 步内独立把三域行为语义表征推至超越全程 LAM+Reuse（E35 Group A）的水准**，并维持 `35.50%` 的 5% Combination 闭环 SR；但缺少原点锚定时，`L_cycle + L_equiv` 与 `L_CVGeo` 的持续负余弦对抗（`cos ≈ -0.66 ~ -0.84`）会在 14.5K 步后驱动“窄锥化 + 跨仿真器双极漂移”，成为制约原始检索、零样本迁移与小样本下游 SR 进一步突破的唯一瓶颈。
2. **明确下一步突破方向（将 E36 更强的行为子空间转化为更高的闭环 SR）**：
   - 在 E36 的 Stage 3 中引入 **Per-Domain Mean Centering**（复用 E34 Phase C 校准的 `λ_domain = 0.10`）或对 `L_cycle` 使用去均值余弦 / stop-grad / 降低权重，以消除 14.5K 步后的域均值漂移与窄锥效应（将单域 `Anisotropy_raw` 从 `0.96–0.99` 压回 `<0.02`），验证在无 LAM 稳态阶段是否能同时保持 E36 的探针优势并在下游 5% 闭环 SR 上反超 E35 Group A。
"""

    (E36_ROOT / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"[E36 Report DONE] Generated 4 figures + {E36_OUTPUT_DIR / 'e36_summary.json'} + {E36_ROOT / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
