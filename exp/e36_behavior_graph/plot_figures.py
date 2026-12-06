"""Step 4: Generate Publication-Quality Diagnostic Figures for E36 Factorized Behavior Space."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import DATASETS, FIGURES_DIR, METRICS_DIR, ensure_dirs


plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.dpi": 180,
    "savefig.dpi": 200,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _to_knn_adj(S: np.ndarray, k: int = 12) -> np.ndarray:
    """Convert similarity matrix (M, M) to symmetric visual kNN adjacency (excluding diagonal)."""
    M = S.shape[0]
    Sm = S.copy()
    np.fill_diagonal(Sm, -1e9)
    idx = np.argpartition(-Sm, k, axis=1)[:, :k]
    A = np.zeros((M, M), dtype=np.float32)
    rows = np.arange(M)[:, None]
    A[rows, idx] = 1.0
    return 0.5 * (A + A.T)


def _draw_group_lines(ax, labels: np.ndarray, color: str = "cyan", lw: float = 0.6) -> None:
    changes = np.flatnonzero(np.diff(labels) != 0) + 0.5
    for c in changes:
        ax.axhline(c, color=color, lw=lw, alpha=0.75)
        ax.axvline(c, color=color, lw=lw, alpha=0.75)


def plot_fig1_adjacency_matrices() -> None:
    """Fig 1A: Factor-sorted kNN Adjacency Matrices on 240 held-out Chain demos; Fig 1B: Pooled 3-Dataset."""
    pv = np.load(METRICS_DIR / "chain_probe_vis_adj240.npz", allow_pickle=False)
    pool_v = np.load(METRICS_DIR / "pooled_vis_adj240.npz", allow_pickle=False)

    # Sort orders for the EXACT SAME 240 held-out Chain demo clips
    ord_motion = np.lexsort((pv["dz"], pv["motion_dir7"]))
    ord_inter = np.lexsort((pv["manip_stage_8"], pv["contact_state"]))
    ord_phase = np.lexsort((pv["contact_state"], pv["manip_stage_8"]))

    rows_spec = [
        ("Sorted by Motion\n(7-class Dir + dz)", ord_motion, pv["motion_dir7"][ord_motion], pv["S_gt_motion"], pv["S_probe_motion"], "Probe Motion"),
        ("Sorted by Interaction\n(7-class Contact)", ord_inter, pv["contact_state"][ord_inter], pv["S_gt_interaction"], pv["S_probe_interaction"], "Probe Interaction"),
        ("Sorted by Phase\n(8-class Manip Stage)", ord_phase, pv["manip_stage_8"][ord_phase], pv["S_gt_phase"], pv["S_probe_phase"], "Probe Phase"),
    ]

    fig, axes = plt.subplots(3, 5, figsize=(17.5, 10.6))
    fig.suptitle(
        "E36 Frozen z_op (1536D): kNN Adjacency Matrices on Identical 240 Held-Out Chain Demos\n"
        "(Top-12 Symmetrized kNN Graphs; Cyan Lines = Class Boundaries for Each Row's Factor)",
        fontsize=12.5, fontweight="bold", y=0.98,
    )

    col_titles = [
        "Ground-Truth Relation",
        "Raw z_op (Unsupervised)",
        "GlobalCent z_op (Unsup)",
        "DomainCent z_op (Unsup)",
        "Factor Linear Subspace",
    ]

    for r, (row_lbl, order, grp_lbl, S_gt, S_pr, pr_name) in enumerate(rows_spec):
        mats = [
            _to_knn_adj(S_gt[np.ix_(order, order)], k=15),
            _to_knn_adj(pv["S_raw"][np.ix_(order, order)], k=12),
            _to_knn_adj(pv["S_global"][np.ix_(order, order)], k=12),
            _to_knn_adj(pv["S_domain"][np.ix_(order, order)], k=12),
            _to_knn_adj(S_pr[np.ix_(order, order)], k=12),
        ]
        for c, A in enumerate(mats):
            ax = axes[r, c]
            ax.imshow(A, cmap="magma", interpolation="nearest", vmin=0.0, vmax=1.0)
            _draw_group_lines(ax, grp_lbl, color="#00E5FF", lw=0.65)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[c], fontsize=10.5, pad=6)
            if c == 0:
                ax.set_ylabel(row_lbl, fontsize=9.5, fontweight="bold")
            # Annotate block-diagonal purity (fraction of kNN edges within same factor class)
            same_blk = (grp_lbl[:, None] == grp_lbl[None, :]).astype(np.float32)
            np.fill_diagonal(same_blk, 0.0)
            purity = float((A * same_blk).sum() / max(A.sum(), 1e-6)) * 100.0
            ax.text(
                0.03, 0.96, f"In-Class: {purity:.1f}%",
                transform=ax.transAxes, va="top", ha="left", fontsize=8.0, fontweight="bold",
                color="white", bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.65, lw=0),
            )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES_DIR / "fig1_factor_knn_adjacency_matrices.png")
    plt.close(fig)

    # Fig 1B: Pooled 3-Dataset Cosine & kNN Adjacency Matrix (Chain 80 | Combo 80 | RLBench 80)
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.6))
    fig.suptitle(
        "Pooled 3-Dataset (Chain | Combination | RLBench; 80 clips/ds sorted by Stage):\n"
        "Raw Bipolar Domain Wall vs Global Mean Centering vs Per-Domain Mean Centering",
        fontsize=12, fontweight="bold", y=0.98,
    )
    ds_ids = pool_v["vis_ds_id"]
    panels = [
        ("Raw z_op", pool_v["S_raw"]),
        ("Global Mean-Centered z_op", pool_v["S_global"]),
        ("Per-Domain Mean-Centered z_op", pool_v["S_domain"]),
    ]
    for c, (title, S) in enumerate(panels):
        # Top row: Cosine similarity matrix
        ax0 = axes[0, c]
        im = ax0.imshow(S, cmap="coolwarm", vmin=-1.0, vmax=1.0, interpolation="nearest")
        _draw_group_lines(ax0, ds_ids, color="black", lw=1.2)
        ax0.set_title(f"{title}\n(Pairwise Cosine Similarity)", fontsize=10)
        ax0.set_xticks([40, 120, 200])
        ax0.set_xticklabels(["Chain", "Combo", "RLBench"])
        ax0.set_yticks([40, 120, 200])
        ax0.set_yticklabels(["Chain", "Combo", "RLBench"])
        if c == 2:
            fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)

        # Bottom row: Top-12 kNN Adjacency Matrix
        ax1 = axes[1, c]
        A = _to_knn_adj(S, k=12)
        ax1.imshow(A, cmap="magma", vmin=0.0, vmax=1.0, interpolation="nearest")
        _draw_group_lines(ax1, ds_ids, color="#00E5FF", lw=1.1)
        xds_mask = (ds_ids[:, None] != ds_ids[None, :]).astype(np.float32)
        xds_edge_pct = 100.0 * float((A * xds_mask).sum() / max(A.sum(), 1e-6))
        ax1.set_title(f"Top-12 kNN Graph (Cross-DS Edges: {xds_edge_pct:.1f}%)", fontsize=10)
        ax1.set_xticks([40, 120, 200])
        ax1.set_xticklabels(["Chain", "Combo", "RLBench"])
        ax1.set_yticks([40, 120, 200])
        ax1.set_yticklabels(["Chain", "Combo", "RLBench"])

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGURES_DIR / "fig1b_pooled_3dataset_adjacency.png")
    plt.close(fig)


def _plot_heatmap(ax, mat: np.ndarray, names: List[str], title: str, cmap: str = "YlGnBu", vmin: float = 0.0, vmax: float = 1.0, fmt: str = ".2f") -> None:
    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=38, ha="right", fontsize=8)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_title(title, fontsize=10, pad=6)
    mid = 0.5 * (vmin + vmax)
    for i in range(len(names)):
        for j in range(len(names)):
            val = mat[i, j]
            col = "white" if (val > mid + 0.15 * (vmax - vmin) or (vmin < 0 and abs(val) > 0.55)) else "black"
            ax.text(j, i, format(val, fmt), ha="center", va="center", fontsize=7.0, color=col)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)


def plot_fig2_overlap_heatmaps(knn_data: Dict[str, Any], sub_data: Dict[str, Any]) -> None:
    """Fig 2: Neighbor Jaccard Overlap@10 & Adjacency Correlation Heatmaps (Chain 10x10 + Pooled 8x8)."""
    ch10 = sub_data["chain_subspace_analysis"]["graph_overlap_10x10"]
    pl8 = knn_data["cross_dataset"]["pooled_graph_overlap"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 13.0))
    fig.suptitle(
        "Multi-Relation Neighbor Jaccard Overlap@10 & Adjacency Matrix Correlation\n"
        "(Top: Chain Held-Out 10x10 incl. Factor Linear Subspaces | Bottom: Pooled 3-Dataset 8x8)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    _plot_heatmap(
        axes[0, 0],
        np.array(ch10["knn10_jaccard"]),
        ch10["names"],
        "A. Chain Held-Out: Top-10 Neighbor Jaccard Overlap",
        cmap="YlGnBu", vmin=0.0, vmax=0.65, fmt=".2f",
    )
    _plot_heatmap(
        axes[0, 1],
        np.array(ch10["adj_spearman"]),
        ch10["names"],
        "B. Chain Held-Out: Adjacency Matrix Spearman Corr",
        cmap="RdBu_r", vmin=-0.4, vmax=1.0, fmt=".2f",
    )
    _plot_heatmap(
        axes[1, 0],
        np.array(pl8["knn10_jaccard"]),
        pl8["names"],
        "C. Pooled 3-Dataset: Top-10 Neighbor Jaccard Overlap",
        cmap="YlGnBu", vmin=0.0, vmax=0.65, fmt=".2f",
    )
    _plot_heatmap(
        axes[1, 1],
        np.array(pl8["adj_spearman"]),
        pl8["names"],
        "D. Pooled 3-Dataset: Adjacency Matrix Spearman Corr",
        cmap="RdBu_r", vmin=-0.4, vmax=1.0, fmt=".2f",
    )

    plt.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(FIGURES_DIR / "fig2_neighbor_overlap_and_corr_heatmaps.png")
    plt.close(fig)


def plot_fig3_cross_dataset_retrieval(knn_data: Dict[str, Any], sub_data: Dict[str, Any]) -> None:
    """Fig 3: Cross-Dataset Retrieval (6 directed pairs) Raw vs GlobalCent vs DomainCent + Zero-Shot Probe Transfer."""
    d6 = knn_data["cross_dataset"]["directed_6pairs"]
    zs = sub_data["pooled_and_cross_dataset_subspaces"]["zero_shot_cross_dataset_probe_transfer"]
    st_evo = knn_data["stage_evolution"]

    pairs = [
        ("chain_to_combination", "Ch→Co"),
        ("combination_to_chain", "Co→Ch"),
        ("chain_to_rlbench", "Ch→RL"),
        ("rlbench_to_chain", "RL→Ch"),
        ("combination_to_rlbench", "Co→RL"),
        ("rlbench_to_combination", "RL→Co"),
    ]
    x = np.arange(len(pairs))
    w = 0.20

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2))
    fig.suptitle(
        "Cross-Dataset Transfer across Chain, Combination & RLBench (6 Directed Pairs):\n"
        "Unsupervised kNN (Raw / GlobalCent / DomainCent) vs Zero-Shot Domain-Centered Linear Probe",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    colors = {"raw": "#D64550", "global_centered": "#E9A03B", "domain_centered": "#2B7BBA", "zs_probe": "#2E9E6B"}

    # Panel A: Motion dz_sign R@1 / Acc
    ax = axes[0, 0]
    for off, key, lbl in [
        (-1.5 * w, "raw", "Raw z_op kNN@1"),
        (-0.5 * w, "global_centered", "GlobalCent kNN@1"),
        (0.5 * w, "domain_centered", "DomainCent kNN@1"),
    ]:
        vals = [d6[pk][key]["motion_dz"]["knn_at_1_pct"] for pk, _ in pairs]
        ax.bar(x + off, vals, width=w, label=lbl, color=colors[key], edgecolor="white", lw=0.4)
    vals_zs = [zs[pk]["domain_centered"]["motion_dz_acc_pct"] for pk, _ in pairs]
    ax.bar(x + 1.5 * w, vals_zs, width=w, label="ZS Linear Probe (DomCent)", color=colors["zs_probe"], edgecolor="white", lw=0.4)
    ax.axhline(50.0, color="gray", ls="--", lw=0.9, label="Chance (~50%)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in pairs])
    ax.set_ylim(35, 102)
    ax.set_ylabel("Accuracy / kNN@1 (%)")
    ax.set_title("A. Motion: Vertical dz Sign Transfer")
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.88)

    # Panel B: Interaction (4-class Contact + Grip) kNN@5 / Probe Acc
    ax = axes[0, 1]
    for off, key, lbl in [
        (-1.5 * w, "raw", "Raw z_op kNN@5"),
        (-0.5 * w, "global_centered", "GlobalCent kNN@5"),
        (0.5 * w, "domain_centered", "DomainCent kNN@5"),
    ]:
        vals = [d6[pk][key]["interaction_4cls"]["knn_at_5_pct"] for pk, _ in pairs]
        ax.bar(x + off, vals, width=w, label=lbl, color=colors[key], edgecolor="white", lw=0.4)
    vals_zs = [zs[pk]["domain_centered"]["inter_4cls_acc_pct"] for pk, _ in pairs]
    ax.bar(x + 1.5 * w, vals_zs, width=w, label="ZS Linear Probe Acc (DomCent)", color=colors["zs_probe"], edgecolor="white", lw=0.4)
    rand_i = float(np.mean([d6[pk]["raw"]["interaction_4cls"]["random_pct"] for pk, _ in pairs]))
    ax.axhline(rand_i, color="gray", ls="--", lw=0.9, label=f"Mean Chance ({rand_i:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in pairs])
    ax.set_ylim(0, 95)
    ax.set_ylabel("kNN@5 / Accuracy (%)")
    ax.set_title("B. Interaction: Contact + Gripper State (4-Class)")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.88)

    # Panel C: Phase (Unified 6-class Manipulation Stage) kNN@5 / Probe Acc
    ax = axes[1, 0]
    for off, key, lbl in [
        (-1.5 * w, "raw", "Raw z_op kNN@5"),
        (-0.5 * w, "global_centered", "GlobalCent kNN@5"),
        (0.5 * w, "domain_centered", "DomainCent kNN@5"),
    ]:
        vals = [d6[pk][key]["phase_stage6"]["knn_at_5_pct"] for pk, _ in pairs]
        ax.bar(x + off, vals, width=w, label=lbl, color=colors[key], edgecolor="white", lw=0.4)
    vals_zs = [zs[pk]["domain_centered"]["phase_stage6_acc_pct"] for pk, _ in pairs]
    ax.bar(x + 1.5 * w, vals_zs, width=w, label="ZS Linear Probe Acc (DomCent)", color=colors["zs_probe"], edgecolor="white", lw=0.4)
    rand_p = float(np.mean([d6[pk]["raw"]["phase_stage6"]["random_pct"] for pk, _ in pairs]))
    ax.axhline(rand_p, color="gray", ls="--", lw=0.9, label=f"Mean Chance ({rand_p:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in pairs])
    ax.set_ylim(0, 88)
    ax.set_ylabel("kNN@5 / Accuracy (%)")
    ax.set_title("C. Phase: Manipulation Stage (Unified 6-Class)")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.88)

    # Panel D: Pooled 3-Dataset Cross-DS Neighbor Fraction & Stage Evolution (4K -> 6K -> 32K)
    ax = axes[1, 1]
    stages = [("stage1_4k", "Stage 1 (4K)\nLAM-Only"), ("stage2_6k", "Stage 2 (6K)\nTransition"), ("stage3_32k", "Stage 3 (32K)\nPure Reuse")]
    xs = np.arange(len(stages))
    raw_xds = [st_evo[sk]["raw"]["pooled_xds_neighbor_at_5_pct"] for sk, _ in stages]
    dom_xds = [st_evo[sk]["domain_centered"]["pooled_xds_neighbor_at_5_pct"] for sk, _ in stages]
    raw_dz = [st_evo[sk]["raw"]["xds_motion_dz_knn5_pct"] for sk, _ in stages]
    dom_dz = [st_evo[sk]["domain_centered"]["xds_motion_dz_knn5_pct"] for sk, _ in stages]

    ax.plot(xs, raw_xds, "o-", color=colors["raw"], lw=2.2, ms=7, label="Pooled xDS Neighbor@5 (Raw)")
    ax.plot(xs, dom_xds, "s-", color=colors["domain_centered"], lw=2.2, ms=7, label="Pooled xDS Neighbor@5 (DomCent)")
    ax.plot(xs, raw_dz, "o--", color="#A8323B", lw=1.6, ms=6, alpha=0.8, label="xDS Motion dz kNN@5 (Raw)")
    ax.plot(xs, dom_dz, "s--", color="#1A5276", lw=1.6, ms=6, alpha=0.8, label="xDS Motion dz kNN@5 (DomCent)")
    for xi, (rv, dv) in enumerate(zip(raw_xds, dom_xds)):
        ax.annotate(f"{rv:.1f}%", (xi, rv), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8, color=colors["raw"], fontweight="bold")
        ax.annotate(f"{dv:.1f}%", (xi, dv), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color=colors["domain_centered"], fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in stages])
    ax.set_ylim(0, 95)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("D. Training Stage Evolution: Domain Wall vs Shared Space")
    ax.legend(loc="center right", frameon=True, framealpha=0.88, fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.935])
    fig.savefig(FIGURES_DIR / "fig3_cross_dataset_retrieval_raw_vs_centered.png")
    plt.close(fig)


def plot_fig4_hard_negative_analysis(knn_data: Dict[str, Any], sub_data: Dict[str, Any]) -> None:
    """Fig 4: Same-Scene Different-Behavior Hard Negative Intrusion, AUROC, Cosine Margin & Rank Gap."""
    ch_w = knn_data["within_dataset"]["chain"]["retrieval_by_repr"]
    cf = sub_data["chain_subspace_analysis"]["cross_factor_knn_eval"]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.0))
    fig.suptitle(
        "Same-Scene Different-Behavior Hard Negative Diagnostics (E36 Frozen z_op)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    factors = [("motion", "Motion"), ("interaction", "Interaction"), ("phase", "Phase")]
    x = np.arange(len(factors))
    w = 0.19
    cols = ["#D64550", "#E9A03B", "#2B7BBA", "#2E9E6B"]

    # Panel A: Chain Held-Out Hard Negative Intrusion@5 (%) — Lower is Better!
    ax = axes[0, 0]
    probe_keys = {"motion": "probe_motion", "interaction": "probe_interaction", "phase": "probe_phase"}
    for off, mkey, lbl, col in [
        (-1.5 * w, "raw", "Raw z_op", cols[0]),
        (-0.5 * w, "global_centered", "GlobalCent", cols[1]),
        (0.5 * w, "domain_centered", "DomainCent", cols[2]),
    ]:
        vals = [cf[mkey][fk]["hard_negative"]["intrusion_at_5_pct"] for fk, _ in factors]
        ax.bar(x + off, vals, width=w, label=lbl, color=col, edgecolor="white")
    vals_pr = [cf[probe_keys[fk]][fk]["hard_negative"]["intrusion_at_5_pct"] for fk, _ in factors]
    ax.bar(x + 1.5 * w, vals_pr, width=w, label="Factor Linear Subspace", color=cols[3], edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels([fl for _, fl in factors])
    ax.set_ylabel("Hard Negative Intrusion @ Top-5 (%)  ↓")
    ax.set_title("A. Chain Held-Out: Same-Scene Diff-Beh Intrusion@5")
    ax.legend(loc="upper right", frameon=True)

    # Panel B: Cross-Scene Positive vs Same-Scene Hard-Negative AUROC across ALL 4 datasets (Phase & Motion)
    ax = axes[0, 1]
    ds_list = [("chain", "Chain\nval_v100"), ("combination", "Combo\nUnseen-10"), ("rlbench", "RLBench\nVal+Test"), ("libero_unseen", "LIBERO\nUnseen-4")]
    xd = np.arange(len(ds_list))
    wd = 0.25
    for off, mkey, lbl, col in [
        (-wd, "raw", "Raw z_op", cols[0]),
        (0.0, "global_centered", "GlobalCent", cols[1]),
        (wd, "domain_centered", "DomainCent", cols[2]),
    ]:
        # Average AUROC across Motion, Interaction, Phase
        vals = [
            np.mean([
                knn_data["within_dataset"][dk]["retrieval_by_repr"][mkey][f]["hard_negative"]["auroc_xscene_pos_vs_samescene_hn"]
                for f in ("motion", "interaction", "phase")
            ])
            for dk, _ in ds_list
        ]
        bars = ax.bar(xd + off, vals, width=wd, label=lbl, color=col, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(0.5, color="gray", ls="--", lw=0.9)
    ax.set_xticks(xd)
    ax.set_xticklabels([dl for _, dl in ds_list])
    ax.set_ylim(0.25, 0.90)
    ax.set_ylabel("Mean AUROC (Cross-Scene Pos vs Hard Neg)  ↑")
    ax.set_title("B. Disentanglement AUROC Across 4 Benchmarks (Mean of 3 Factors)")
    ax.legend(loc="upper right", frameon=True)

    # Panel C: Chain Cosine Similarity Compression (Raw Narrow Cone vs Domain-Centered Margin)
    ax = axes[1, 0]
    cats = ["Motion\n(Raw)", "Motion\n(DomCent)", "Inter\n(Raw)", "Inter\n(DomCent)", "Phase\n(Raw)", "Phase\n(DomCent)"]
    xc = np.arange(len(cats))
    pos_cos, hn_cos, rn_cos = [], [], []
    for fk in ("motion", "interaction", "phase"):
        for mk in ("raw", "domain_centered"):
            hn = ch_w[mk][fk]["hard_negative"]
            pos_cos.append(hn["mean_cos_xscene_pos"])
            hn_cos.append(hn["mean_cos_samescene_hn"])
            rn_cos.append(hn["mean_cos_rand_neg"])
    ax.plot(xc, pos_cos, "o-", color="#2E9E6B", lw=2.2, ms=7, label="Cross-Scene Same-Beh Positive")
    ax.plot(xc, hn_cos, "s--", color="#D64550", lw=2.0, ms=7, label="Same-Scene Diff-Beh Hard Neg")
    ax.plot(xc, rn_cos, "^:", color="#6C757D", lw=1.8, ms=6, label="Random Cross-Episode Neg")
    for i in range(len(cats)):
        gap = pos_cos[i] - hn_cos[i]
        ax.annotate(f"Δ={gap:+.3f}", (i, pos_cos[i]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylim(-0.15, 1.12)
    ax.set_ylabel("Mean Pairwise Cosine Similarity")
    ax.set_title("C. Narrow-Cone Compression in Raw vs Opened Margin after Centering")
    ax.legend(loc="lower left", frameon=True)

    # Panel D: Rate at which Closest Same-Scene Hard Negative Beats Closest Cross-Scene Positive (%)
    ax = axes[1, 1]
    for off, mkey, lbl, col in [
        (-1.5 * w, "raw", "Raw z_op", cols[0]),
        (-0.5 * w, "global_centered", "GlobalCent", cols[1]),
        (0.5 * w, "domain_centered", "DomainCent", cols[2]),
    ]:
        vals = [cf[mkey][fk]["hard_negative"]["hn_beats_first_xscene_pos_pct"] for fk, _ in factors]
        ax.bar(x + off, vals, width=w, label=lbl, color=col, edgecolor="white")
    vals_pr = [cf[probe_keys[fk]][fk]["hard_negative"]["hn_beats_first_xscene_pos_pct"] for fk, _ in factors]
    ax.bar(x + 1.5 * w, vals_pr, width=w, label="Factor Linear Subspace", color=cols[3], edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels([fl for _, fl in factors])
    ax.set_ylim(0, 86)
    ax.set_ylabel("Queries Where Top-1 Hard Neg Beats Top-1 xScene Pos (%)  ↓")
    ax.set_title("D. Hard-Negative Dominance Rate (Lower = Better Scene Invariance)")
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES_DIR / "fig4_hard_negative_analysis.png")
    plt.close(fig)


def plot_fig5_subspace_independence(sub_data: Dict[str, Any]) -> None:
    """Fig 5: Spectral/PC Factor Attribution, 3x3 Cross-Factor Retrieval & Causal Subspace Ablation."""
    ch = sub_data["chain_subspace_analysis"]
    pl = sub_data["pooled_and_cross_dataset_subspaces"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.4))
    fig.suptitle(
        "Factorized Subspace Independence, Dominant-Direction Audit & Causal Projection-Out Ablation",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    # Panel A: Pooled 3-Dataset PC 1..15 Variance vs Domain & Factor R^2
    ax = axes[0, 0]
    p15 = pl["pooled_pc_top15"]
    pcs = [r["pc"] for r in p15]
    vr = [r["var_ratio_pct"] for r in p15]
    dom_r2 = [100.0 * r["domain_r2"] for r in p15]
    mot_r2 = [100.0 * r["motion_dpos_r2"] for r in p15]
    int_r2 = [100.0 * r["inter_cg4_r2"] for r in p15]
    ph_r2 = [100.0 * r["phase_st6_r2"] for r in p15]

    ax.bar(pcs, vr, color="#CBD5E1", edgecolor="#64748B", lw=0.6, label="Pooled PC Variance (%)")
    ax.plot(pcs, dom_r2, "o-", color="#D64550", lw=2.2, ms=6, label="Domain ID R² (%)")
    ax.plot(pcs, mot_r2, "s-", color="#2B7BBA", lw=1.8, ms=5, label="Motion Dir R² (%)")
    ax.plot(pcs, int_r2, "^-", color="#E9A03B", lw=1.8, ms=5, label="Interaction R² (%)")
    ax.plot(pcs, ph_r2, "d-", color="#2E9E6B", lw=1.8, ms=5, label="Phase Stage R² (%)")
    ax.set_xticks(pcs)
    ax.set_xlabel("Pooled Raw z_op Principal Component Index")
    ax.set_ylabel("Explained Variance / 1D Linear R² (%)")
    ax.set_title("A. Pooled Raw PC1-15: One Direction = Domain Shift (Not Behavior!)")
    ax.legend(loc="upper right", frameon=True, fontsize=8)

    # Panel B: Chain Within-Domain Cumulative Top-k PC Probe Curve
    ax = axes[0, 1]
    curve = ch["pc_cumulative_curve"]
    ks = [r["k_pcs"] for r in curve]
    x_pos = np.arange(len(ks))
    ax.plot(x_pos, [100.0 * r["motion_mv_r2"] for r in curve], "s-", color="#2B7BBA", lw=2.2, ms=6, label="Motion Vec R² (%)")
    ax.plot(x_pos, [100.0 * r["inter_obj12_r2"] for r in curve], "^-", color="#E9A03B", lw=2.2, ms=6, label="Interaction Obj3D R² (%)")
    ax.plot(x_pos, [r["inter_cs7_f1_pct"] for r in curve], "v--", color="#C97A16", lw=1.8, ms=5.5, label="Interaction Contact-7 F1 (%)")
    ax.plot(x_pos, [r["phase_st8_f1_pct"] for r in curve], "d-", color="#2E9E6B", lw=2.2, ms=6, label="Phase Stage-8 F1 (%)")
    ax.plot(x_pos, [r["cum_var_pct"] for r in curve], ":", color="#64748B", lw=1.8, label="Cumulative Variance (%)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Number of Within-Domain Top PCs Retained (k)")
    ax.set_ylabel("Held-Out Linear Probe Score / Cum Var (%)")
    ax.set_title("B. Within-Domain Spectral Spread: Multi-Dimensional Factor Encoding")
    ax.set_ylim(0, 103)
    ax.legend(loc="lower right", frameon=True, fontsize=8)

    # Panel C: 3x3 Cross-Factor Retrieval mAP Matrix (Unsupervised vs Linear Subspaces on Chain Held-Out)
    ax = axes[1, 0]
    cf = ch["cross_factor_knn_eval"]
    row_keys = [
        ("raw", "Raw z_op"),
        ("domain_centered", "DomainCent z_op"),
        ("probe_motion", "Probe Motion"),
        ("probe_interaction", "Probe Inter"),
        ("probe_phase", "Probe Phase"),
        ("iso_subspace_motion", "Iso-Sub Motion"),
        ("iso_subspace_interaction", "Iso-Sub Inter"),
        ("iso_subspace_phase", "Iso-Sub Phase"),
    ]
    col_keys = [("motion", "Motion mAP"), ("interaction", "Interaction mAP"), ("phase", "Phase mAP")]
    mat_cf = np.array([[cf[rk][ck]["overall"]["map_pct"] for ck, _ in col_keys] for rk, _ in row_keys])
    im = ax.imshow(mat_cf, cmap="YlGnBu", aspect="auto", vmin=10, vmax=80)
    ax.set_xticks(range(len(col_keys)))
    ax.set_xticklabels([cl for _, cl in col_keys])
    ax.set_yticks(range(len(row_keys)))
    ax.set_yticklabels([rl for _, rl in row_keys])
    ax.set_title("C. Chain Held-Out Retrieval mAP (%): Unsupervised vs Factor Subspaces")
    for i in range(len(row_keys)):
        for j in range(len(col_keys)):
            v = mat_cf[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white" if v > 48 else "black")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel D: Causal Linear Subspace Projection-Out Ablation (incl. INLP on Chain Held-Out)
    ax = axes[1, 1]
    ab = ch["causal_subspace_ablation"]
    ab_order = [
        ("none (full_centered)", "Full Centered\n(Baseline)"),
        ("remove_DomainMean", "- DomainMean\n(r=1)"),
        ("remove_PC1", "- PC1\n(r=1)"),
        ("remove_PC1_5", "- PC1..5\n(r=5)"),
        ("INLP_erase_Motion", "INLP Erase\nMotion"),
        ("INLP_erase_Interaction", "INLP Erase\nInteraction"),
        ("INLP_erase_Phase", "INLP Erase\nPhase"),
        ("remove_Scene_1step", "- Scene Sub\n(r=50)"),
    ]
    xa = np.arange(len(ab_order))
    wa = 0.25
    m_vals = [100.0 * ab[k]["motion_mv11_r2"] for k, _ in ab_order]
    i_vals = [100.0 * ab[k]["inter_obj12_r2"] for k, _ in ab_order]
    p_vals = [ab[k]["phase_st8_f1_pct"] for k, _ in ab_order]
    ax.bar(xa - wa, m_vals, width=wa, label="Motion Vec R² (%)", color="#2B7BBA")
    ax.bar(xa, i_vals, width=wa, label="Interaction Obj3D R² (%)", color="#E9A03B")
    ax.bar(xa + wa, p_vals, width=wa, label="Phase Stage-8 F1 (%)", color="#2E9E6B")
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for _, lbl in ab_order], rotation=22, ha="right", fontsize=8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Retained Held-Out Probe Score (%)")
    ax.set_title("D. Causal Projection-Out Ablation: True Factor Independence Test")
    ax.legend(loc="upper right", ncol=3, frameon=True, fontsize=7.8)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES_DIR / "fig5_subspace_independence_and_ablation.png")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    knn_data = json.loads((METRICS_DIR / "knn_graph_diagnostics.json").read_text())
    sub_data = json.loads((METRICS_DIR / "subspace_probe_diagnostics.json").read_text())

    print("[Plot] Generating Fig 1A/1B (kNN Adjacency Matrices)...", flush=True)
    plot_fig1_adjacency_matrices()
    print("[Plot] Generating Fig 2 (Neighbor Jaccard Overlap & Correlation Heatmaps)...", flush=True)
    plot_fig2_overlap_heatmaps(knn_data, sub_data)
    print("[Plot] Generating Fig 3 (Cross-Dataset Retrieval Raw vs Centered)...", flush=True)
    plot_fig3_cross_dataset_retrieval(knn_data, sub_data)
    print("[Plot] Generating Fig 4 (Hard Negative Analysis)...", flush=True)
    plot_fig4_hard_negative_analysis(knn_data, sub_data)
    print("[Plot] Generating Fig 5 (Subspace Independence & Causal Ablation)...", flush=True)
    plot_fig5_subspace_independence(sub_data)
    print(f"[Plot ALL DONE] Figures saved to {FIGURES_DIR}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
