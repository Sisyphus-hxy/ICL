#!/usr/bin/env python3
"""D6.3 Publication-Grade Figures (`exp_d/d6_3/outputs/figures/`).

Generates 5 diagnostic figures directly from Part 1-4 JSON summaries:
  1. `fig1_stage_category_structure.png`  — 5-stage cross-task routing Lift & Router vs bare z_op gap
  2. `fig2_stage_switching_curves.png`    — Event-warped SS_DG vs DS_SG trajectory curves, All-vs-Same stage & BiB collapse
  3. `fig3_forced_reuse_and_controls.png` — Forced 4-category Gain, controlled partial regression, BiB asymmetry & physical sensitivity
  4. `fig4_representative_cases.png`      — 4 Unseen-10 Test single-trajectory case timelines
  5. `fig5_repr_channels_and_downstream.png` — Channel comparison heatmap & downstream Non-BiB vs BiB SR association
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_d63")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d6_3 import (
    D63_FIG_DIR,
    D63_PART1_DIR,
    D63_PART2_DIR,
    D63_PART3_DIR,
    D63_PART4_DIR,
    MODEL_ORDER,
    MODEL_SPECS,
    REUSE_MODELS,
    STAGE_NAMES,
    ensure_dirs,
)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

SHORT_LABELS = {
    "raw_125hz": "Raw 1.25Hz",
    "lam_base": "LAM_Base",
    "d2_e38b": "D2 E38-B",
    "d3_cell_reuse": "D3-Cell",
    "d6_proj": "D6-Proj",
    "d6_norm": "D6-Norm",
    "d41_full": "D4.1-Full",
    "d43_unified": "D4.3-Unif",
}

COLORS = {
    "raw_125hz": "#7f7f7f",
    "lam_base": "#1f77b4",
    "d2_e38b": "#ff7f0e",
    "d3_cell_reuse": "#2ca02c",
    "d6_proj": "#9467bd",
    "d6_norm": "#8c564b",
    "d41_full": "#e377c2",
    "d43_unified": "#d62728",
}


def make_fig1(p1: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel A: 5-stage Natural-Pool SS_DG (A->C) and DS_SG (D->B) Lift for key models (bare z_op / raw)
    ax = axes[0]
    x = np.arange(5)
    show_m = [
        ("raw_125hz", "raw_cos", "Raw DINO 1.25Hz", "--"),
        ("lam_base", "z_op_cos", "LAM_Base (z_op)", "-."),
        ("d3_cell_reuse", "z_op_cos", "D3-Cell (z_op)", "-"),
        ("d43_unified", "z_op_cos", "D4.3-Unif (z_op)", "-"),
        ("d3_cell_reuse", "router", "D3-Cell (Router)", ":"),
        ("d43_unified", "router", "D4.3-Unif (Router)", ":"),
    ]
    for mk, cn, lbl, ls in show_m:
        d = p1["models"][mk]["channels"][cn]["nat_all"]["all_heldout"]
        y_ss = [d[s]["categories"]["SS_DG"]["lift_w"] for s in STAGE_NAMES]
        ax.plot(x, y_ss, linestyle=ls, marker="o", ms=4.5, lw=1.8, color=COLORS[mk], label=lbl)
    ax.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(STAGE_NAMES)
    ax.set_ylabel("Routing Weight Lift vs Random (x)")
    ax.set_title("A. Same-Source / Diff-Goal (A→C) Lift by Stage")
    ax.legend(loc="upper right", frameon=True, framealpha=0.85)

    # Panel B: 5-stage Natural-Pool DS_SG (D->B) Lift
    ax = axes[1]
    for mk, cn, lbl, ls in show_m:
        d = p1["models"][mk]["channels"][cn]["nat_all"]["all_heldout"]
        y_ds = [d[s]["categories"]["DS_SG"]["lift_w"] for s in STAGE_NAMES]
        ax.plot(x, y_ds, linestyle=ls, marker="s", ms=4.5, lw=1.8, color=COLORS[mk], label=lbl)
    ax.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(STAGE_NAMES)
    ax.set_ylabel("Routing Weight Lift vs Random (x)")
    ax.set_title("B. Diff-Source / Same-Goal (D→B) Lift by Stage")
    ax.legend(loc="upper left", frameon=True, framealpha=0.85)

    # Panel C: Balanced 3-Way Pool (random=33.3%) Grasp SS_DG vs Release DS_SG — Router vs bare z_op
    ax = axes[2]
    idx = np.arange(len(MODEL_ORDER))
    w_bar = 0.25
    zop_grasp, zop_rel, rtr_grasp, rtr_rel = [], [], [], []
    for mk in MODEL_ORDER:
        zch = "raw_cos" if mk == "raw_125hz" else "z_op_cos"
        db = p1["models"][mk]["channels"][zch]["bal3_all"]["all_heldout"]
        zop_grasp.append(db["grasp"]["categories"]["SS_DG"]["weight_pct"])
        zop_rel.append(db["release"]["categories"]["DS_SG"]["weight_pct"])
        if MODEL_SPECS[mk]["has_router"]:
            dr = p1["models"][mk]["channels"]["router"]["bal3_all"]["all_heldout"]
            rtr_grasp.append(dr["grasp"]["categories"]["SS_DG"]["weight_pct"])
            rtr_rel.append(dr["release"]["categories"]["DS_SG"]["weight_pct"])
        else:
            rtr_grasp.append(np.nan)
            rtr_rel.append(np.nan)

    ax.bar(idx - 1.5 * w_bar, zop_grasp, width=w_bar, color="#1f77b4", alpha=0.88, label="z_op/Raw: Grasp A→C")
    ax.bar(idx - 0.5 * w_bar, zop_rel, width=w_bar, color="#d62728", alpha=0.88, label="z_op/Raw: Release D→B")
    ax.bar(idx + 0.5 * w_bar, np.nan_to_num(rtr_grasp, nan=0.0), width=w_bar, color="#6baed6", hatch="//", edgecolor="#1f77b4", label="Router: Grasp A→C")
    ax.bar(idx + 1.5 * w_bar, np.nan_to_num(rtr_rel, nan=0.0), width=w_bar, color="#fc9272", hatch="//", edgecolor="#d62728", label="Router: Release D→B")
    ax.axhline(33.33, color="black", lw=1.0, ls="--", label="Random (33.3%)")
    ax.set_xticks(idx)
    ax.set_xticklabels([SHORT_LABELS[m] for m in MODEL_ORDER], rotation=28, ha="right")
    ax.set_ylabel("Routing Weight in Bal3 Pool (%)")
    ax.set_ylim(0, 102)
    ax.set_title("C. Balanced Pool: Bare z_op vs Actual Router")
    ax.legend(loc="lower right", ncol=2, fontsize=7.2, frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(D63_FIG_DIR / "fig1_stage_category_structure.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2(p2: Dict[str, Any]) -> None:
    u = np.array(p2["meta"]["u_grid"])
    fig = plt.figure(figsize=(15.5, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.35, wspace=0.25)

    # Top row: Event-warped trajectory curves w(SS_DG) vs w(DS_SG) in Bal3_All
    top_specs = [
        ("Raw DINO 1.25Hz vs LAM_Base (Bal3_All)", [("raw_125hz", "raw_cos", "Raw"), ("lam_base", "z_op_cos", "LAM")]),
        ("D3-CellReuse: Bare z_op vs Active-Cell Router", [("d3_cell_reuse", "z_op_cos", "D3 z_op"), ("d3_cell_reuse", "router", "D3 Router")]),
        ("D4.3-Unified: Bare z_op vs Router & P^z", [("d43_unified", "z_op_cos", "D4.3 z_op"), ("d43_unified", "router", "D4.3 Router"), ("d43_unified", "router_pz", "D4.3 P^z")]),
    ]
    for ci, (title, items) in enumerate(top_specs):
        ax = fig.add_subplot(gs[0, ci])
        lstyles = ["-", "--", ":"]
        for ii, (mk, cn, lbl) in enumerate(items):
            c = p2["models"][mk]["channels"][cn]["bal3_all"]["all_heldout"]["curves"]
            ls = lstyles[ii % len(lstyles)]
            ax.plot(u, np.array(c["warped_u_wss"]) * 100.0, color="#1f77b4", ls=ls, lw=2.0, label=f"{lbl} SS_DG (A→C)")
            ax.plot(u, np.array(c["warped_u_wds"]) * 100.0, color="#d62728", ls=ls, lw=2.0, label=f"{lbl} DS_SG (D→B)")
        ax.axvline(1.0, color="#2ca02c", lw=1.2, ls="--", alpha=0.8)
        ax.axvline(2.0, color="#ff7f0e", lw=1.2, ls="--", alpha=0.8)
        ax.axhline(33.33, color="black", lw=0.8, ls=":", alpha=0.5)
        ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
        ax.set_xticklabels(["0", "App", "Grasp", "Carry", "Rel", "Ret", "End"])
        ax.set_ylim(0, 108)
        ax.set_ylabel("Routing Weight in Bal3 (%)")
        ax.set_title(title)
        ax.legend(loc="upper center", ncol=2, fontsize=6.8, frameon=True, framealpha=0.92)

    # Bottom-left: All-Stage vs Same-Stage SwitchScore_w across models (z_op & Router)
    ax = fig.add_subplot(gs[1, 0:2])
    idx = np.arange(len(MODEL_ORDER))
    wb = 0.19
    za, zs, ra, rs = [], [], [], []
    for mk in MODEL_ORDER:
        zch = "raw_cos" if mk == "raw_125hz" else "z_op_cos"
        za.append(p2["models"][mk]["channels"][zch]["bal3_all"]["all_heldout"]["switch_score_w"])
        zs.append(p2["models"][mk]["channels"][zch]["bal3_same"]["all_heldout"]["switch_score_w"])
        if MODEL_SPECS[mk]["has_router"]:
            ra.append(p2["models"][mk]["channels"]["router"]["bal3_all"]["all_heldout"]["switch_score_w"])
            rs.append(p2["models"][mk]["channels"]["router"]["bal3_same"]["all_heldout"]["switch_score_w"])
        else:
            ra.append(0.0)
            rs.append(0.0)
    ax.bar(idx - 1.5 * wb, za, width=wb, color="#1f77b4", label="z_op/Raw — All-Stage Bal3")
    ax.bar(idx - 0.5 * wb, zs, width=wb, color="#08306b", label="z_op/Raw — Same-Stage Bal3")
    ax.bar(idx + 0.5 * wb, ra, width=wb, color="#fd8d3c", label="Router — All-Stage Bal3")
    ax.bar(idx + 1.5 * wb, rs, width=wb, color="#a63603", label="Router — Same-Stage Bal3")
    ax.set_xticks(idx)
    ax.set_xticklabels([SHORT_LABELS[m] for m in MODEL_ORDER])
    ax.set_ylim(0, 1.92)
    ax.set_ylabel("Switch Score Δw = SrcPref + GoalPref")
    ax.set_title("D. Stage Switch Score: All-Stage vs Same-Stage Candidate Retrieval (Bal3)")
    ax.legend(loc="upper left", ncol=2, fontsize=7.8, frameon=True, framealpha=0.92)

    # Bottom-right: BiB vs Non-BiB switching curves in Natural vs Balanced Pool (D3-CellReuse z_op & Router)
    ax = fig.add_subplot(gs[1, 2])
    for pool_k, ls, tag in (("nat_all", "--", "Natural"), ("bal3_all", "-", "Balanced")):
        c_bib = p2["models"]["d3_cell_reuse"]["channels"]["z_op_cos"][pool_k]["bib_all"]["curves"]
        c_nb = p2["models"]["d3_cell_reuse"]["channels"]["z_op_cos"][pool_k]["non_bib_all"]["curves"]
        ax.plot(u, np.array(c_bib["warped_u_wds"]) * 100.0, color="#d62728", ls=ls, lw=2.0, label=f"BiB DS_SG ({tag})")
        ax.plot(u, np.array(c_nb["warped_u_wds"]) * 100.0, color="#2ca02c", ls=ls, lw=2.0, label=f"Non-BiB DS_SG ({tag})")
    ax.axvline(1.0, color="gray", lw=1.0, ls="--", alpha=0.6)
    ax.axvline(2.0, color="gray", lw=1.0, ls="--", alpha=0.6)
    ax.set_xticks([0.0, 1.0, 2.0, 3.0])
    ax.set_xticklabels(["Start", "Grasp", "Release", "End"])
    ax.set_ylabel("Exact DS_SG (D→B) Weight (%)")
    ax.set_title("E. BiB vs Non-BiB DS_SG Curve (D3 z_op: Natural vs Bal3)")
    ax.legend(loc="upper left", fontsize=7.6)

    fig.savefig(D63_FIG_DIR / "fig2_stage_switching_curves.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3(p3: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))

    # Panel A: Forced Random Same-Stage Replacement Gain vs Null at Grasp & Release across 6 Reuse models
    ax = axes[0]
    idx = np.arange(len(REUSE_MODELS))
    w = 0.18
    g_ssdg = [p3["models"][m]["part3a_forced_replacement"]["rand_same_stage"]["all"]["grasp"]["conditions"]["SS_DG"]["gain_vs_null"] for m in REUSE_MODELS]
    g_dsdg = [p3["models"][m]["part3a_forced_replacement"]["rand_same_stage"]["all"]["grasp"]["conditions"]["DS_DG"]["gain_vs_null"] for m in REUSE_MODELS]
    r_dssg = [p3["models"][m]["part3a_forced_replacement"]["rand_same_stage"]["all"]["release"]["conditions"]["DS_SG"]["gain_vs_null"] for m in REUSE_MODELS]
    r_dsdg = [p3["models"][m]["part3a_forced_replacement"]["rand_same_stage"]["all"]["release"]["conditions"]["DS_DG"]["gain_vs_null"] for m in REUSE_MODELS]

    ax.bar(idx - 1.5 * w, g_ssdg, width=w, color="#1f77b4", label="Grasp: SS_DG (A→C)")
    ax.bar(idx - 0.5 * w, g_dsdg, width=w, color="#aec7e8", label="Grasp: DS_DG (D→E)")
    ax.bar(idx + 0.5 * w, r_dssg, width=w, color="#d62728", label="Release: DS_SG (D→B)")
    ax.bar(idx + 1.5 * w, r_dsdg, width=w, color="#ff9896", label="Release: DS_DG (D→E)")
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xticks(idx)
    ax.set_xticklabels([SHORT_LABELS[m] for m in REUSE_MODELS], rotation=22, ha="right")
    ax.set_ylabel("Forced-Donor Reuse Gain vs Null (ΔLoss)")
    ax.set_title("A. Forced Random Same-Stage Donor Gain (forward_pred)")
    ax.legend(loc="lower left", fontsize=7.6)

    # Panel B: Controlled Partial-Effect Progression M0 -> M1 -> M2 -> M3
    ax = axes[1]
    stages_ctrl = ["M0_unadjusted", "M1_ctrl_visual", "M2_ctrl_vis_motion", "M3_ctrl_full"]
    x_c = np.arange(len(stages_ctrl))
    for mk, ls in (("d2_e38b", "--"), ("d3_cell_reuse", "-"), ("d41_full", "-."), ("d43_unified", "-")):
        b_ss = [p3["models"][mk]["part3b_controlled_regression"]["grasp"][sk]["coefs"]["I_SS"]["beta"] for sk in stages_ctrl]
        b_sg = [p3["models"][mk]["part3b_controlled_regression"]["release"][sk]["coefs"]["I_SG"]["beta"] for sk in stages_ctrl]
        ax.plot(x_c, b_ss, marker="o", ls=ls, lw=1.8, color=COLORS[mk], label=f"{SHORT_LABELS[mk]} β_SS (Grasp)")
        ax.plot(x_c, b_sg, marker="s", ls=":", lw=1.5, color=COLORS[mk], alpha=0.8, label=f"{SHORT_LABELS[mk]} β_SG (Rel)")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x_c)
    ax.set_xticklabels(["M0\nUnadj", "M1\n+Visual", "M2\n+Mot/Spd", "M3\n+Layout"])
    ax.set_ylabel("Within-Query Partial β (ΔReuse Gain)")
    ax.set_title("B. Independent Role Effect After Full Controls")
    ax.legend(loc="upper right", ncol=2, fontsize=6.8, frameon=True, framealpha=0.88)

    # Panel C: BiB vs Non-BiB Same-Goal-Location Release Gain Asymmetry
    ax = axes[2]
    b_b = [p3["models"][m]["part3d_bib_precision_asymmetry"]["release_2x2_same_goal_loc"]["bib_from_bib_exact_DSSG"] for m in REUSE_MODELS]
    b_n = [p3["models"][m]["part3d_bib_precision_asymmetry"]["release_2x2_same_goal_loc"]["bib_from_nb_sameGL"] for m in REUSE_MODELS]
    n_n = [p3["models"][m]["part3d_bib_precision_asymmetry"]["release_2x2_same_goal_loc"]["nb_from_nb_exact_DSSG"] for m in REUSE_MODELS]
    n_b = [p3["models"][m]["part3d_bib_precision_asymmetry"]["release_2x2_same_goal_loc"]["nb_from_bib_sameGL"] for m in REUSE_MODELS]

    ax.bar(idx - 1.5 * w, b_b, width=w, color="#2ca02c", label="BiB ← BiB (Exact)")
    ax.bar(idx - 0.5 * w, b_n, width=w, color="#d62728", label="BiB ← Non-BiB (SameLoc)")
    ax.bar(idx + 0.5 * w, n_n, width=w, color="#1f77b4", label="Non-BiB ← Non-BiB (Exact)")
    ax.bar(idx + 1.5 * w, n_b, width=w, color="#ff7f0e", label="Non-BiB ← BiB (SameLoc)")
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xticks(idx)
    ax.set_xticklabels([SHORT_LABELS[m] for m in REUSE_MODELS], rotation=22, ha="right")
    ax.set_ylabel("Release Reuse Gain vs Null (ΔLoss)")
    ax.set_title("C. BiB vs Non-BiB Same-Goal-Location Asymmetry")
    ax.legend(loc="upper right", fontsize=7.4)

    fig.tight_layout()
    fig.savefig(D63_FIG_DIR / "fig3_forced_reuse_and_controls.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4(p2: Dict[str, Any]) -> None:
    cases = p2["representative_cases"]
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 8.4))

    panels = [
        (axes[0, 0], "non_bib_clean_switch", "Case 1 (Non-BiB Clean Switch, NatAll)", "nat",
         [("d43_unified:z_op_cos", "D4.3 z_op", "-"), ("d43_unified:router", "D4.3 Router", "--"), ("raw_125hz:raw_cos", "Raw DINO", ":")]),
        (axes[0, 1], "non_bib_router_vs_zop_gap", "Case 2 (Non-BiB Router vs z_op Gap, NatAll)", "nat",
         [("d3_cell_reuse:z_op_cos", "D3 z_op", "-"), ("d3_cell_reuse:router", "D3 Router", "--"), ("lam_base:z_op_cos", "LAM_Base", ":")]),
        (axes[1, 0], "bib_balanced_switch", "Case 3 (BiB Balanced-Pool Switch, Bal3_All)", "bal3",
         [("d43_unified:z_op_cos", "D4.3 z_op", "-"), ("d3_cell_reuse:z_op_cos", "D3 z_op", "--"), ("d3_cell_reuse:router", "D3 Router", ":")]),
        (axes[1, 1], "bib_natural_pool_collapse", "Case 4 (BiB Natural-Pool Cross-Container Collapse)", "nat_bib",
         [("d3_cell_reuse:z_op_cos", "D3 z_op", "-"), ("d3_cell_reuse:router", "D3 Router", "--")]),
    ]

    for ax, ckey, title, mode, mlist in panels:
        c = cases[ckey]
        ts = np.array(c["t_mid_s"])
        for m_id, lbl, ls in mlist:
            md = c["models"][m_id]
            if mode == "bal3":
                wss = np.array([v if v is not None else np.nan for v in md["bal3_w_ssdg"]]) * 100.0
                wds = np.array([v if v is not None else np.nan for v in md["bal3_w_dssg"]]) * 100.0
                ax.plot(ts, wss, color="#1f77b4", ls=ls, marker="o", ms=3.5, lw=1.8, label=f"{lbl} SS_DG")
                ax.plot(ts, wds, color="#d62728", ls=ls, marker="s", ms=3.5, lw=1.8, label=f"{lbl} DS_SG")
            elif mode == "nat_bib":
                wss = np.array(md["nat_w_ssdg"]) * 100.0
                wds = np.array(md["nat_w_dssg"]) * 100.0
                wopp = np.array(md["nat_opp_bib_same_gl"]) * 100.0
                ax.plot(ts, wss, color="#1f77b4", ls=ls, marker="o", ms=3.5, lw=1.8, label=f"{lbl} SS_DG")
                ax.plot(ts, wds, color="#2ca02c", ls=ls, marker="s", ms=3.5, lw=1.8, label=f"{lbl} Exact BiB DS_SG")
                ax.plot(ts, wopp, color="#d62728", ls=ls, marker="^", ms=4.0, lw=2.0, label=f"{lbl} Non-BiB SameGoalLoc!")
            else:
                wss = np.array(md["nat_w_ssdg"]) * 100.0
                wds = np.array(md["nat_w_dssg"]) * 100.0
                ax.plot(ts, wss, color="#1f77b4", ls=ls, marker="o", ms=3.5, lw=1.8, label=f"{lbl} SS_DG")
                ax.plot(ts, wds, color="#d62728", ls=ls, marker="s", ms=3.5, lw=1.8, label=f"{lbl} DS_SG")

        ax.axvline(c["t_grasp_s"], color="#2ca02c", lw=1.4, ls="--", alpha=0.85)
        ax.axvline(c["t_release_s"], color="#ff7f0e", lw=1.4, ls="--", alpha=0.85)
        ax.text(c["t_grasp_s"] + 0.08, 92, f"Grasp\n{c['t_grasp_s']:.1f}s", color="#2ca02c", fontsize=7.5, va="top")
        ax.text(c["t_release_s"] + 0.08, 92, f"Release\n{c['t_release_s']:.1f}s", color="#ff7f0e", fontsize=7.5, va="top")
        sub_lbl = f"{c['src_loc']} → {c['goal_exact']} (gid={c['gid']})"
        ax.set_title(f"{title}\n{sub_lbl}", fontsize=9.0)
        ax.set_xlabel("Episode Time (s)")
        ax.set_ylabel("Routing Weight (%)")
        ax.set_ylim(-2, 102)
        ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.5), fontsize=7.0, framealpha=0.85)

    fig.tight_layout()
    fig.savefig(D63_FIG_DIR / "fig4_representative_cases.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5(p4: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel A: Channel comparison bar chart (SwitchScore_w Bal3_All for Router / z_op / z_ctx / full)
    ax = axes[0]
    idx = np.arange(len(MODEL_ORDER))
    w = 0.20
    ch_spec = [
        ("router", "#ff7f0e", "Router"),
        ("z_op_cos", "#1f77b4", "z_op"),
        ("z_ctx_cos", "#2ca02c", "z_ctx"),
        ("full_cos", "#9467bd", "full (policy input)"),
    ]
    for ci, (cname, col, lbl) in enumerate(ch_spec):
        vals = []
        for mk in MODEL_ORDER:
            chs = p4["channel_comparison"][mk]["channels"]
            if cname in chs:
                vals.append(chs[cname]["bal3_all_switch_w"])
            elif mk == "raw_125hz" and cname == "full_cos":
                vals.append(chs["raw_cos"]["bal3_all_switch_w"])
            else:
                vals.append(0.0)
        ax.bar(idx + (ci - 1.5) * w, vals, width=w, color=col, alpha=0.88, label=lbl)
    ax.set_xticks(idx)
    ax.set_xticklabels([SHORT_LABELS[m] for m in MODEL_ORDER], rotation=26, ha="right")
    ax.set_ylim(0, 1.58)
    ax.set_ylabel("Bal3_All Switch Score (Δw)")
    ax.set_title("A. Stage Switching Across Channels (Router / z_op / z_ctx / full)")
    ax.legend(loc="upper left", ncol=2, fontsize=7.4)

    # Panel B & C: Scatter full_cos Release DS_SG W vs Downstream Non-BiB SR & BiB SR
    ds = p4["downstream_combo_n1000"]
    xs = [
        p4["channel_comparison"][m]["channels"]["raw_cos" if m == "raw_125hz" else "full_cos"]["nat_all_rel_dssg_w_pct"]
        for m in MODEL_ORDER
    ]
    ys_nb = [ds[m]["non_bib_sr_pct"] for m in MODEL_ORDER]
    ys_bib = [ds[m]["bib_sr_pct"] for m in MODEL_ORDER]
    rho_nb = p4["correlations_all8_models"]["full_nat_rel_dssg_w"]["non_bib_sr_pct"]["spearman_rho"]
    rho_bib = p4["correlations_all8_models"]["full_nat_rel_dssg_w"]["bib_sr_pct"]["spearman_rho"]

    ax = axes[1]
    for i, mk in enumerate(MODEL_ORDER):
        ax.scatter(xs[i], ys_nb[i], s=75, color=COLORS[mk], edgecolors="black", lw=0.6, zorder=4)
        ax.annotate(SHORT_LABELS[mk], (xs[i], ys_nb[i]), textcoords="offset points", xytext=(5, 4), fontsize=7.8)
    ax.set_xlabel("full_cos NatAll Release DS_SG Weight (%)")
    ax.set_ylabel("Combination Non-BiB SR (%, N=700)")
    ax.set_title(f"B. Release Local Reuse vs Non-BiB SR (ρ = {rho_nb:+.3f}, n=8)")

    ax = axes[2]
    offsets_c = {
        "raw_125hz": (5, 4),
        "lam_base": (5, -2),
        "d2_e38b": (-46, -12),
        "d3_cell_reuse": (-32, 6),
        "d6_proj": (-40, 5),
        "d6_norm": (-42, -10),
        "d41_full": (-46, -3),
        "d43_unified": (-44, 8),
    }
    for i, mk in enumerate(MODEL_ORDER):
        ax.scatter(xs[i], ys_bib[i], s=75, color=COLORS[mk], edgecolors="black", lw=0.6, zorder=4)
        ax.annotate(SHORT_LABELS[mk], (xs[i], ys_bib[i]), textcoords="offset points", xytext=offsets_c[mk], fontsize=7.8)
    ax.set_xlabel("full_cos NatAll Release DS_SG Weight (%)")
    ax.set_ylabel("Combination BiB SR (%, N=300)")
    ax.set_title(f"C. Release Local Reuse vs BiB SR (ρ = {rho_bib:+.3f}, n=8)")

    fig.tight_layout()
    fig.savefig(D63_FIG_DIR / "fig5_repr_channels_and_downstream.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    p1 = json.loads((D63_PART1_DIR / "part1_summary.json").read_text())
    p2 = json.loads((D63_PART2_DIR / "part2_summary.json").read_text())
    p3 = json.loads((D63_PART3_DIR / "part3_summary.json").read_text())
    p4 = json.loads((D63_PART4_DIR / "part4_summary.json").read_text())

    make_fig1(p1)
    make_fig2(p2)
    make_fig3(p3)
    make_fig4(p2)
    make_fig5(p4)
    print(f"[D6.3 Plots DONE] Generated 5 figures in {D63_FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
