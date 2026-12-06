"""Generate 6 publication-grade diagnostic figures for E36 Router–Donor Utility Alignment."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

from . import CACHE_DIR, DATASETS, DATASET_LABELS, FIGURES_DIR, METRICS_DIR, ensure_dirs

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 180,
    "savefig.dpi": 200,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

C_BLUE = "#1f77b4"
C_ORANGE = "#e67e22"
C_GREEN = "#2ca02c"
C_RED = "#d62728"
C_PURPLE = "#8e44ad"
C_TEAL = "#16a085"
C_GRAY = "#7f8c8d"
C_DARK = "#2c3e50"


def _save(fig: plt.Figure, name: str) -> Path:
    out = FIGURES_DIR / name
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Plot] Saved -> {out}", flush=True)
    return out


def plot_fig1_score_vs_utility_scatter(mats: dict, g0: dict, fu: dict) -> None:
    S = mats["pre_softmax_score"]
    L_s = mats["L_single"]
    L_rnd = mats["L_rand_single_exact"]
    L_mean = mats["L_null_mean_global"]
    vm = mats["valid_mask"]
    ds = mats["ds_ids"]
    sim = (ds == 2).astype(np.int64)
    U_rand = L_rnd[:, None] - L_s
    t16_idx = mats["top16_idx"]
    N = len(ds)

    fig = plt.figure(figsize=(16.5, 5.1))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.1, 1.15], wspace=0.28)

    # Panel A: All valid pairs hexbin + binned mean + Top-16 overlay
    ax = fig.add_subplot(gs[0])
    rng = np.random.default_rng(42)
    vi, vj = np.where(vm)
    sub = rng.choice(len(vi), size=120_000, replace=False)
    xs = S[vi[sub], vj[sub]]
    ys = U_rand[vi[sub], vj[sub]]

    hb = ax.hexbin(xs, ys, gridsize=55, cmap="Blues", mincnt=1, bins="log", alpha=0.85, extent=(-6.5, 9.0, -0.22, 0.16))
    # Binned mean + IQR
    bins = np.linspace(-5.5, 8.2, 24)
    bx, bm, b25, b75 = [], [], [], []
    for k in range(len(bins) - 1):
        m = (xs >= bins[k]) & (xs < bins[k + 1])
        if m.sum() >= 50:
            bx.append(0.5 * (bins[k] + bins[k + 1]))
            bm.append(np.mean(ys[m]))
            b25.append(np.percentile(ys[m], 25))
            b75.append(np.percentile(ys[m], 75))
    ax.plot(bx, bm, color=C_DARK, lw=2.2, label="Binned Mean U(i,j)")
    ax.fill_between(bx, b25, b75, color=C_DARK, alpha=0.14, label="IQR (25–75%)")

    # Overlay Router Top-16 subsample
    r_rows = np.repeat(np.arange(N), 16)
    r_cols = t16_idx.reshape(-1)
    s_t16 = S[r_rows, r_cols]
    u_t16 = U_rand[r_rows, r_cols]
    t_sub = rng.choice(len(s_t16), size=2500, replace=False)
    ax.scatter(s_t16[t_sub], u_t16[t_sub], s=6, color=C_ORANGE, alpha=0.35, edgecolors="none", label="Router Top-16 Selected")
    ax.axhline(0.0, color=C_RED, ls="--", lw=1.2, label="Baseline U=0 (Exp. Random)")
    mean_line = float((L_rnd - L_mean).mean())
    ax.axhline(mean_line, color=C_PURPLE, ls=":", lw=1.3, label=f"Null-Mean Line (+{mean_line:.3f})")

    rho = g0["alignment"]["single_donor"]["pooled_all"]["spearman"]["mean"]
    tau = g0["alignment"]["single_donor"]["pooled_all"]["kendall"]["mean"]
    ax.text(
        0.03, 0.96,
        f"Per-Query ρ = {rho:.3f} (100% > 0)\nKendall τ = {tau:.3f}\nTop-1 Util Pct = 99.3%",
        transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )
    ax.set_xlabel("Router Pre-Softmax Score  $S_{ij} = (q_i \\cdot k_j)/\\tau$")
    ax.set_ylabel("Single-Donor Utility  $U_{\\mathrm{single}}(i,j)$  (vs Random)")
    ax.set_title("(A) Router Score vs Single-Donor Utility (Pooled 1,536²)")
    ax.set_xlim(-6.2, 8.8)
    ax.set_ylim(-0.20, 0.155)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Panel B: Binned curves by domain relation (Within / Same-Sim Xds / Cross-Simulator)
    ax = fig.add_subplot(gs[1])
    rels = [
        ("Within-Domain (ρ=0.804)", vm & (ds[:, None] == ds[None, :]), C_BLUE),
        ("Same-Sim Cross-DS Ch↔Co (ρ=0.779)", vm & (ds[:, None] != ds[None, :]) & (sim[:, None] == sim[None, :]), C_GREEN),
        ("Cross-Simulator LIB↔RLB (ρ=0.745)", vm & (sim[:, None] != sim[None, :]), C_ORANGE),
    ]
    bins_b = np.linspace(-5.5, 8.0, 22)
    for lbl, rmask, col in rels:
        ri, rj = np.where(rmask)
        sub_r = rng.choice(len(ri), size=min(80_000, len(ri)), replace=False)
        xr = S[ri[sub_r], rj[sub_r]]
        yr = U_rand[ri[sub_r], rj[sub_r]]
        bx, bm, b25, b75 = [], [], [], []
        for k in range(len(bins_b) - 1):
            m = (xr >= bins_b[k]) & (xr < bins_b[k + 1])
            if m.sum() >= 60:
                bx.append(0.5 * (bins_b[k] + bins_b[k + 1]))
                bm.append(np.mean(yr[m]))
                b25.append(np.percentile(yr[m], 25))
                b75.append(np.percentile(yr[m], 75))
        ax.plot(bx, bm, lw=2.3, color=col, label=lbl)
        ax.fill_between(bx, b25, b75, color=col, alpha=0.12)
    ax.axhline(0.0, color=C_RED, ls="--", lw=1.1)
    ax.axhline(mean_line, color=C_PURPLE, ls=":", lw=1.2)
    ax.set_xlabel("Router Pre-Softmax Score  $S_{ij}$")
    ax.set_ylabel("Single-Donor Utility  $U_{\\mathrm{single}}(i,j)$")
    ax.set_title("(B) Score–Utility Curve by Transfer Regime")
    ax.set_xlim(-5.8, 8.3)
    ax.set_ylim(-0.15, 0.13)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Panel C: Rank 1..16 LODO & Soft-16 replacement weight sweep
    ax = fig.add_subplot(gs[2])
    lodo_ranks = g0["lodo_by_rank"]
    ranks = [r["rank"] for r in lodo_ranks]
    w_r = [r["mean_weight"] * 100.0 for r in lodo_ranks]
    u_lodo = [r["mean_u_lodo"] * 1e4 for r in lodo_ranks]
    neg_lodo = [r["neg_u_lodo_pct"] for r in lodo_ranks]

    ax.bar(ranks, u_lodo, color=C_TEAL, alpha=0.75, label="Mean $U_{\\mathrm{LODO}}$ ($\\times 10^{-4}$ MSE)")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xlabel("Router Top-16 Donor Rank $r$")
    ax.set_ylabel("Mean LODO Marginal Utility ($\\times 10^{-4}$ MSE)", color=C_TEAL)
    ax.tick_params(axis="y", labelcolor=C_TEAL)
    ax.set_xticks(ranks)
    ax.set_ylim(-0.15, 2.35)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(ranks, neg_lodo, color=C_RED, marker="o", ms=4.5, lw=1.8, label="% LODO < 0 (Harmful)")
    ax2.plot(ranks, w_r, color=C_PURPLE, marker="s", ms=4, lw=1.5, ls="--", label="Router Weight $w_r$ (%)")
    ax2.set_ylabel("Neg-LODO % / Router Weight (%)", color=C_RED)
    ax2.set_ylim(0, 108)
    ax.set_title("(C) Within-Top-16 LODO Utility & Flat Weighting")

    # Inset: Soft-16 context replacement weight sweep
    ins = ax.inset_axes([0.42, 0.56, 0.54, 0.40])
    ws = fu["soft16_context_weight_sweep"]
    wx = [r["replace_weight_w"] for r in ws]
    wrho = [r["spearman_mean"] for r in ws]
    ins.plot(wx, wrho, color=C_BLUE, marker="o", ms=3.8, lw=1.8)
    ins.axvline(0.086, color=C_ORANGE, ls="--", lw=1.1)
    ins.text(0.14, 0.22, "w₁=.086\nρ=.185", fontsize=7.2, color=C_ORANGE)
    ins.set_title("Ctx-Replace ρ(w)", fontsize=8.3, pad=2)
    ins.set_xlabel("Slot Weight w", fontsize=7.3)
    ins.set_ylabel("Spearman ρ", fontsize=7.3)
    ins.tick_params(labelsize=7.2)
    ins.set_ylim(0.1, 0.90)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", bbox_to_anchor=(0.01, 0.99), fontsize=7.3, frameon=True, framealpha=0.92)

    fig.suptitle("E36 Router Score vs Donor Utility Alignment & Within-Top-16 LODO Audit", fontsize=13, fontweight="bold", y=1.02)
    _save(fig, "fig1_score_vs_utility_scatter.png")


def plot_fig2_per_query_rank_corr_dist(g0: dict, a0: dict) -> None:
    fig = plt.figure(figsize=(16.5, 5.0))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.1, 1.15, 1.1], wspace=0.26)

    # Panel A: Histograms of per-query Spearman rho (Single vs Ctx vs Within-Top16)
    ax = fig.add_subplot(gs[0])
    sp_s = a0["spearman_single_all"]
    kt_s = a0["kendall_single_all"]
    sp_c = a0["spearman_ctx_all"]
    sp_t16 = a0["spearman_within_top16_single"]
    sp_lodo = a0["spearman_within_top16_lodo"]

    bins = np.linspace(-0.6, 1.0, 42)
    ax.hist(sp_s[np.isfinite(sp_s)], bins=bins, density=True, alpha=0.55, color=C_BLUE, label=f"Single-Donor ρ (μ={np.nanmean(sp_s):.3f})")
    ax.hist(kt_s[np.isfinite(kt_s)], bins=bins, density=True, alpha=0.45, color=C_TEAL, label=f"Single-Donor τ (μ={np.nanmean(kt_s):.3f})")
    ax.hist(sp_c[np.isfinite(sp_c)], bins=bins, density=True, alpha=0.45, color=C_ORANGE, label=f"Soft16-Ctx (w₁=.086) ρ (μ={np.nanmean(sp_c):.3f})")
    ax.axvline(np.nanmean(sp_t16), color=C_PURPLE, ls="--", lw=1.8, label=f"Within-Top16 U_single ρ ({np.nanmean(sp_t16):.3f})")
    ax.axvline(np.nanmean(sp_lodo), color=C_RED, ls=":", lw=1.8, label=f"Within-Top16 U_LODO ρ ({np.nanmean(sp_lodo):.3f})")
    ax.axvline(0.0, color="black", lw=0.9, alpha=0.6)
    ax.set_xlabel("Per-Query Rank Correlation (Spearman ρ / Kendall τ)")
    ax.set_ylabel("Density")
    ax.set_title("(A) Per-Query Alignment Distribution (N = 1,536)")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92)

    # Panel B: Box/violin comparison across Query Datasets & Transfer Regimes
    ax = fig.add_subplot(gs[1])
    ds = a0["ds_ids"]
    sp_w = a0["spearman_single_within"]
    sp_x = a0["spearman_single_cross"]
    sp_xs = a0["spearman_single_cross_sim"]

    positions = []
    data_list = []
    colors = []
    tick_pos = []
    for d_idx, d_lbl in enumerate(DATASET_LABELS):
        m = ds == d_idx
        base = d_idx * 4.0
        tick_pos.append(base + 1.0)
        for off, arr, col in [
            (0.0, sp_w[m], C_BLUE),
            (1.0, sp_x[m], C_GREEN),
            (2.0, sp_xs[m], C_ORANGE),
        ]:
            positions.append(base + off)
            data_list.append(arr[np.isfinite(arr)])
            colors.append(col)

    bp = ax.boxplot(data_list, positions=positions, widths=0.68, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=1.6), whiskerprops=dict(lw=1.1))
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.68)
    for pos, d_arr in zip(positions, data_list):
        ax.scatter(pos, np.mean(d_arr), color="white", edgecolor="black", s=22, zorder=5)

    # Custom legend
    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(facecolor=C_BLUE, alpha=0.7, label="Within-Domain"),
            Patch(facecolor=C_GREEN, alpha=0.7, label="Cross-Domain (All)"),
            Patch(facecolor=C_ORANGE, alpha=0.7, label="Cross-Simulator (LIB↔RLB)"),
        ],
        loc="lower left", frameon=True, framealpha=0.9,
    )
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(DATASET_LABELS)
    ax.set_ylabel("Per-Query Single-Donor Spearman ρ")
    ax.set_ylim(0.32, 1.00)
    ax.set_title("(B) Per-Dataset Alignment: Within vs Cross-Domain")

    # Panel C: Top-K Overlap & Recall rates across regimes
    ax = fig.add_subplot(gs[2])
    al = g0["alignment"]["single_donor"]
    reg_keys = ["pooled_all", "within_domain", "same_sim_cross_ds", "cross_simulator"]
    reg_lbls = ["Pooled\nAll", "Within-\nDomain", "Same-Sim\n(Ch↔Co)", "Cross-Sim\n(LIB↔RLB)"]
    metrics = [
        ("Top-1 Exact", "top1_exact_overlap_pct", C_BLUE),
        ("Top-5 Overlap", "top5_overlap_pct", C_TEAL),
        ("Top-16 Overlap", "top16_overlap_pct", C_GREEN),
        ("Util-1 ∈ Router-5", "util_top1_in_router_top5_pct", C_ORANGE),
        ("Util-1 ∈ Router-16", "util_top1_in_router_top16_pct", C_PURPLE),
    ]
    x = np.arange(len(reg_keys))
    w = 0.155
    for idx_m, (mlbl, mkey, col) in enumerate(metrics):
        vals = [al[rk][mkey] for rk in reg_keys]
        bars = ax.bar(x + (idx_m - 2) * w, vals, width=w, color=col, alpha=0.85, label=mlbl)
        for b, v in zip(bars, vals):
            if idx_m in (0, 2, 4):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(reg_lbls)
    ax.set_ylabel("Overlap / Hit Rate (%)")
    ax.set_ylim(0, 122)
    ax.set_title("(C) Router vs Utility Top-K Overlap & Hit Rates")
    ax.legend(loc="upper left", ncol=2, fontsize=7.5, frameon=True, framealpha=0.92)

    fig.suptitle("Per-Query Router–Utility Rank Correlation Distributions & Top-K Overlap", fontsize=13, fontweight="bold", y=1.02)
    _save(fig, "fig2_per_query_rank_corr_dist.png")


def plot_fig3_within_vs_cross_domain(g0: dict, g1: dict) -> None:
    d3 = g1["directed_3x3_domain_matrix"]

    fig = plt.figure(figsize=(17.5, 5.2))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.08, 1.25, 1.05], wspace=0.40)

    # Panel A: 3x3 Directed Spearman rho + weight share + capture ratio heatmap
    ax = fig.add_subplot(gs[0])
    mat_rho = np.zeros((3, 3))
    mat_w = np.zeros((3, 3))
    mat_cap = np.zeros((3, 3))
    for i, qn in enumerate(DATASETS):
        for j, dn in enumerate(DATASETS):
            entry = d3[f"{qn}_from_{dn}"]
            mat_rho[i, j] = entry["spearman_mean"]
            mat_w[i, j] = entry["pooled_router_weight_share_pct"]
            mat_cap[i, j] = entry["top1_capture_pct"]

    im = ax.imshow(mat_rho, cmap="YlGnBu", vmin=0.62, vmax=0.85)
    for i in range(3):
        for j in range(3):
            txt_col = "white" if mat_rho[i, j] > 0.75 else "black"
            ax.text(
                j, i,
                f"ρ = {mat_rho[i, j]:.3f}\nW = {mat_w[i, j]:.1f}%\nCap = {mat_cap[i, j]:.1f}%",
                ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold" if i == j else "normal",
            )
    ax.set_xticks(range(3))
    ax.set_xticklabels(DATASET_LABELS)
    ax.set_yticks(range(3))
    ax.set_yticklabels(DATASET_LABELS)
    ax.set_xlabel("Donor Domain")
    ax.set_ylabel("Query Domain")
    ax.set_title("(A) 3×3 Directed Alignment")
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Spearman ρ", fontsize=8.5)

    # Panel B: 9 directed pairs R^2 comparison (Random vs Router Top-1 vs Soft-16 vs Oracle Top-1)
    ax = fig.add_subplot(gs[1])
    pair_keys = [f"{q}_from_{d}" for q in DATASETS for d in DATASETS]
    pair_lbls = [f"{q[:2].upper()}←{d[:2].upper()}" for q in ["Chain", "Combo", "RLB"] for d in ["Chain", "Combo", "RLB"]]
    r2_rnd = [d3[k]["random_single"]["dv_r2"] for k in pair_keys]
    r2_rt1 = [d3[k]["router_top1"]["dv_r2"] for k in pair_keys]
    r2_rs16 = [d3[k]["router_soft16"]["dv_r2"] for k in pair_keys]
    r2_ora1 = [d3[k]["oracle_top1"]["dv_r2"] for k in pair_keys]
    rels = [d3[k]["relation"] for k in pair_keys]

    x = np.arange(9)
    w = 0.20
    ax.bar(x - 1.5 * w, r2_rnd, width=w, color=C_GRAY, alpha=0.8, label="Random Single")
    ax.bar(x - 0.5 * w, r2_rt1, width=w, color=C_BLUE, alpha=0.88, label="Router Top-1")
    ax.bar(x + 0.5 * w, r2_rs16, width=w, color=C_TEAL, alpha=0.88, label="Router Soft-16")
    ax.bar(x + 1.5 * w, r2_ora1, width=w, color=C_ORANGE, alpha=0.88, label="Oracle Top-1")

    # Shade cross-simulator columns softly
    for idx_p, rl in enumerate(rels):
        if rl == "cross_simulator":
            ax.axvspan(idx_p - 0.45, idx_p + 0.45, color=C_ORANGE, alpha=0.08, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(pair_lbls, rotation=28, ha="right")
    ax.set_ylabel("Forward Prediction  $\\Delta v\\; R^2$")
    ax.set_ylim(0.10, 0.65)
    ax.set_title("(B) 9 Directed Pairs: Δv R² (Shaded = Cross-Sim)")
    ax.legend(loc="upper right", ncol=2, fontsize=7.8, frameon=True, framealpha=0.9)

    # Panel C: Negative Utility Audit by Domain Relation
    ax = fig.add_subplot(gs[2])
    na = g0["negative_utility_audit"]
    rel_blks = [
        ("Pooled All", na["pooled_all"]),
        ("Within-Dom", na["by_donor_relation"]["within_domain"]),
        ("Same-Sim\n(Ch↔Co)", na["by_donor_relation"]["same_sim_cross_ds"]),
        ("Cross-Sim\n(LIB↔RLB)", na["by_donor_relation"]["cross_simulator"]),
    ]
    xr = np.arange(len(rel_blks))
    wb = 0.19
    series = [
        ("Top-16 LODO < 0", [b["top16_all"]["neg_lodo_pct"] for _, b in rel_blks], C_RED),
        ("Top-1 LODO < 0", [b["top1"]["neg_lodo_pct"] for _, b in rel_blks], C_ORANGE),
        ("Top-16 < NullMean", [b["top16_all"]["neg_single_mean_pct"] for _, b in rel_blks], C_PURPLE),
        ("Top-1 < NullMean", [b["top1"]["neg_single_mean_pct"] for _, b in rel_blks], C_BLUE),
    ]
    for s_i, (slbl, svals, scol) in enumerate(series):
        bars = ax.bar(xr + (s_i - 1.5) * wb, svals, width=wb, color=scol, alpha=0.85, label=slbl)
        for b, v in zip(bars, svals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(xr)
    ax.set_xticklabels([n for n, _ in rel_blks])
    ax.set_ylabel("Negative-Utility Donor Fraction (%)")
    ax.set_ylim(0, 69)
    ax.set_title("(C) Negative-Utility Donors by Regime")
    ax.legend(loc="upper left", ncol=2, fontsize=7.3, frameon=True, framealpha=0.92)

    fig.suptitle("Within-Domain vs Cross-Domain & Cross-Simulator Alignment Comparison", fontsize=13, fontweight="bold", y=1.02)
    _save(fig, "fig3_within_vs_cross_domain_alignment.png")


def plot_fig4_query_donor_heatmap(mats: dict, pool_npz: dict, g1: dict) -> None:
    S = mats["pre_softmax_score"]
    L_s = mats["L_single"]
    L_rnd = mats["L_rand_single_exact"]
    U = L_rnd[:, None] - L_s
    ds = mats["ds_ids"]
    stage = pool_npz["manip_stage_u"]
    a7 = pool_npz["a7_phys"]
    dz = a7[:, :, 2].sum(axis=1)

    # Pick balanced 240 clips (80 per dataset) sorted by (domain, stage, dz) for clear block structure
    rng = np.random.default_rng(123)
    sel = []
    for d_idx in range(3):
        idx_d = np.where(ds == d_idx)[0]
        pick = rng.choice(idx_d, size=80, replace=False)
        order = np.lexsort((dz[pick], stage[pick]))
        sel.append(pick[order])
    sel_idx = np.concatenate(sel)

    S_sub = S[np.ix_(sel_idx, sel_idx)].copy()
    U_sub = U[np.ix_(sel_idx, sel_idx)].copy()
    np.fill_diagonal(S_sub, np.nan)
    np.fill_diagonal(U_sub, np.nan)

    # Row+Col centered interaction residual on this 240x240 block
    U_fill = np.where(np.isfinite(U_sub), U_sub, 0.0)
    rm = U_fill.sum(axis=1, keepdims=True) / 239.0
    cm = U_fill.sum(axis=0, keepdims=True) / 239.0
    gm = U_fill.sum() / (240.0 * 239.0)
    R_U_sub = U_sub - rm - cm + gm

    fig = plt.figure(figsize=(17.5, 5.2))
    gs = gridspec.GridSpec(1, 3, wspace=0.32)

    panels = [
        (S_sub, "(A) Router Pre-Softmax Score  $S_{ij}$", "RdBu", -4.5, 6.5, "Score $S_{ij}$ (+ = preferred)"),
        (U_sub, "(B) Single-Donor Utility  $U_{\\mathrm{single}}(i,j)$", "RdBu", -0.10, 0.10, "Utility $U(i,j)$ (+ = helpful)"),
        (R_U_sub, "(C) Pure Query×Donor Interaction  $R^{(U)}_{ij}$", "RdBu", -0.09, 0.09, "Residual Utility $R^{(U)}_{ij}$"),
    ]
    for idx_p, (M, title, cmap, vmin, vmax, clbl) in enumerate(panels):
        ax = fig.add_subplot(gs[idx_p])
        cmap_obj = plt.get_cmap(cmap).copy()
        cmap_obj.set_bad(color="#dddddd")
        im = ax.imshow(M, cmap=cmap_obj, vmin=vmin, vmax=vmax, aspect="equal", interpolation="nearest")
        for b in (80, 160):
            ax.axhline(b - 0.5, color="black", lw=1.2)
            ax.axvline(b - 0.5, color="black", lw=1.2)
        ax.set_xticks([40, 120, 200])
        ax.set_xticklabels(DATASET_LABELS)
        ax.set_yticks([40, 120, 200])
        if idx_p == 0:
            ax.set_yticklabels(DATASET_LABELS)
            ax.set_ylabel("Query Clip (sorted by Domain → Stage → dz)")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Candidate Donor (sorted by Domain → Stage → dz)")
        ax.set_title(title)
        ax.grid(False)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(clbl, fontsize=8.3)

    r_int = g1["query_conditioned"]["two_way_anova"]["interaction_alignment"]["pure_interaction_R_S_vs_R_U_all"]["pearson_r"]
    fig.suptitle(
        f"Query–Donor Matrix Heatmaps (240×240 Balanced Subset, Pure Interaction Corr r(R_S, R_U) = {r_int:.3f})",
        fontsize=13, fontweight="bold", y=1.02,
    )
    _save(fig, "fig4_query_donor_utility_heatmap.png")


def plot_fig5_predictive_gains(g0: dict, g1: dict) -> None:
    pg_all = g0["predictive_gains"]["pooled_all"]["methods"]
    pg_ds = g0["predictive_gains"]["by_query_dataset"]

    fig = plt.figure(figsize=(17.5, 5.4))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.35, 1.1, 1.0], wspace=0.35)

    # Panel A: Comprehensive horizontal bar ladder (Pooled 1,536)
    ax = fig.add_subplot(gs[0])
    order = [
        ("null_zero", "Null-Zero (z = 0)", C_GRAY),
        ("query_shuffled_router_top1", "Query-Shuffled Router Top-1", "#95a5a6"),
        ("random_single_exact", "Random Single Donor", "#95a5a6"),
        ("random_soft16", "Random Soft-16", "#7f8c8d"),
        ("global_best_util_soft16", "Global-Best Utility-16 (Fixed)", C_RED),
        ("null_mean_global", "Null-Mean (Global)", "#b07aa1"),
        ("null_mean_per_domain", "Null-Mean (Per-Domain)", "#9c755f"),
        ("router_top1", "E36 Router Top-1", C_BLUE),
        ("oracle_single_top1", "Oracle Utility Top-1", C_ORANGE),
        ("router_uniform16", "E36 Router Uniform-16", "#5dade2"),
        ("router_soft16", "E36 Router Soft-16 (Actual)", C_TEAL),
        ("self_reference", "Self Reference (z_i)", C_DARK),
        ("oracle_single_soft16_unif", "Oracle Utility Soft-16", "#d35400"),
        ("router_lodo_pruned_soft16", "Router LODO-Pruned Soft-16", C_GREEN),
    ]
    y = np.arange(len(order))
    r2s = [pg_all[k]["dv_r2"] for k, _, _ in order]
    mses = [pg_all[k]["dv_mse"] for k, _, _ in order]
    cols = [c for _, _, c in order]
    lbls = [l for _, l, _ in order]

    bars = ax.barh(y, r2s, color=cols, alpha=0.88, height=0.72)
    for b, r2v, msev in zip(bars, r2s, mses):
        ax.text(r2v + 0.006, b.get_y() + b.get_height() / 2, f"R²={r2v:.4f} (MSE {msev:.4f})", va="center", ha="left", fontsize=7.6)
    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=8.5)
    ax.set_xlabel("Forward State-Change Prediction  $\\Delta v\\; R^2$ ↑")
    ax.set_xlim(0.12, 0.72)
    ax.set_title("(A) Pooled 1,536 Predictive Gains")

    # Panel B: Per-Dataset comparison (Chain, Combination, RLBench, Strict Cross-Sim)
    ax = fig.add_subplot(gs[1])
    alt_xsim = g1["bottleneck_attribution"]["alternative_frozen_routers"]["cross_simulator"]
    groups = ["Chain", "Combination", "RLBench", "Cross-Sim\n(LIB↔RLB)"]
    m_specs = [
        ("Random Single", C_GRAY, [
            pg_ds["chain"]["methods"]["random_single_exact"]["dv_r2"],
            pg_ds["combination"]["methods"]["random_single_exact"]["dv_r2"],
            pg_ds["rlbench"]["methods"]["random_single_exact"]["dv_r2"],
            alt_xsim["random_single"]["dv_r2"],
        ]),
        ("Global-Best U16", C_RED, [
            pg_ds["chain"]["methods"]["global_best_util_soft16"]["dv_r2"],
            pg_ds["combination"]["methods"]["global_best_util_soft16"]["dv_r2"],
            pg_ds["rlbench"]["methods"]["global_best_util_soft16"]["dv_r2"],
            pg_all["global_best_util_soft16"]["dv_r2"],
        ]),
        ("Router Top-1", C_BLUE, [
            pg_ds["chain"]["methods"]["router_top1"]["dv_r2"],
            pg_ds["combination"]["methods"]["router_top1"]["dv_r2"],
            pg_ds["rlbench"]["methods"]["router_top1"]["dv_r2"],
            alt_xsim["routers"]["e36_learned_router"]["top1"]["dv_r2"],
        ]),
        ("Router Soft-16", C_TEAL, [
            pg_ds["chain"]["methods"]["router_soft16"]["dv_r2"],
            pg_ds["combination"]["methods"]["router_soft16"]["dv_r2"],
            pg_ds["rlbench"]["methods"]["router_soft16"]["dv_r2"],
            alt_xsim["routers"]["e36_learned_router"]["unif16"]["dv_r2"],
        ]),
        ("Oracle Top-1", C_ORANGE, [
            pg_ds["chain"]["methods"]["oracle_single_top1"]["dv_r2"],
            pg_ds["combination"]["methods"]["oracle_single_top1"]["dv_r2"],
            pg_ds["rlbench"]["methods"]["oracle_single_top1"]["dv_r2"],
            alt_xsim["routers"]["utility_oracle"]["top1"]["dv_r2"],
        ]),
    ]
    xg = np.arange(len(groups))
    wb = 0.16
    for i_m, (ml, col, vals) in enumerate(m_specs):
        ax.bar(xg + (i_m - 2) * wb, vals, width=wb, color=col, alpha=0.88, label=ml)
    ax.set_xticks(xg)
    ax.set_xticklabels(groups)
    ax.set_ylabel("Forward Prediction  $\\Delta v\\; R^2$ ↑")
    ax.set_ylim(0.15, 0.65)
    ax.set_title("(B) Per-Dataset & Cross-Sim Gains")
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)

    # Panel C: Temperature sweep + Shrinkage-to-Mean test
    ax = fig.add_subplot(gs[2])
    ts = g1["bottleneck_attribution"]["temperature_sharpness_sweep"]
    t_lbls = [r["temp"].replace("_actual", "*").replace("inf_uniform", "∞") for r in ts]
    r2_t16 = [r["top16_pred"]["dv_r2"] for r in ts]
    r2_full = [r["full_pool_pred"]["dv_r2"] for r in ts]
    xt = np.arange(len(t_lbls))
    ax.plot(xt, r2_t16, marker="o", lw=2.2, color=C_TEAL, label="Top-16 Softmax R²")
    ax.plot(xt, r2_full, marker="s", lw=2.0, color=C_PURPLE, ls="--", label="Full-Pool Softmax R²")
    ax.axvline(4, color=C_ORANGE, ls=":", lw=1.6, label="Learned τ = 0.1227*")
    ax.axhline(pg_all["router_top1"]["dv_r2"], color=C_BLUE, ls="-.", lw=1.3, label=f"Router Top-1 ({pg_all['router_top1']['dv_r2']:.4f})")
    ax.axhline(0.5075, color=C_RED, ls=":", lw=1.3, label="Best Top1+Mean Shrink (0.5075)")
    ax.set_xticks(xt)
    ax.set_xticklabels(t_lbls, rotation=28, ha="right", fontsize=8)
    ax.set_xlabel("Softmax Temperature $\\tau$")
    ax.set_ylabel("Forward Prediction  $\\Delta v\\; R^2$")
    ax.set_ylim(0.37, 0.535)
    ax.set_title("(C) Temp Sweep & Ensemble Denoising")
    ax.legend(loc="lower left", fontsize=7.4, frameon=True, framealpha=0.92)

    fig.suptitle("Predictive Utility Gains: Router Top-K vs Random, Global-Best, Mean, and Oracle", fontsize=13, fontweight="bold", y=1.02)
    _save(fig, "fig5_predictive_gains_and_controls.png")


def plot_fig6_query_conditioned_and_bottleneck(g1: dict, a1: dict, fu: dict) -> None:
    fig = plt.figure(figsize=(15.5, 10.2))
    gs = gridspec.GridSpec(2, 2, hspace=0.32, wspace=0.25)

    # Panel A: Fixed-donor sign-flip & column-wise Spearman distribution
    ax = fig.add_subplot(gs[0, 0])
    col_sp_all = a1["col_spearman_single_all"]
    col_sp_w = a1["col_spearman_single_within"]
    col_sp_xs = a1["col_spearman_single_cross_sim"]
    pos_frac = a1["donor_u_rand_pos_frac"] * 100.0

    bins = np.linspace(-0.2, 0.9, 36)
    ax.hist(col_sp_all[np.isfinite(col_sp_all)], bins=bins, density=True, alpha=0.55, color=C_BLUE, label=f"All Queries (μ={np.nanmean(col_sp_all):.3f})")
    ax.hist(col_sp_w[np.isfinite(col_sp_w)], bins=bins, density=True, alpha=0.45, color=C_GREEN, label=f"Within-Dom Queries (μ={np.nanmean(col_sp_w):.3f})")
    ax.hist(col_sp_xs[np.isfinite(col_sp_xs)], bins=bins, density=True, alpha=0.45, color=C_ORANGE, label=f"Cross-Sim Queries (μ={np.nanmean(col_sp_xs):.3f})")
    ax.axvline(0.0, color="black", lw=0.9)
    ax.set_xlabel("Fixed-Donor Column-Wise Spearman $\\rho_{\\mathrm{col}}(j)$ (Varying Query $i$)")
    ax.set_ylabel("Density")
    ax.set_title("(A) Fixed-Donor Query-Conditioned Alignment (1,536 Donors)")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.92)

    ins = ax.inset_axes([0.04, 0.34, 0.36, 0.38])
    ins.hist(pos_frac, bins=22, color=C_TEAL, alpha=0.8)
    ins.set_title("100% Sign-Flip!\n(% Queries U>0)", fontsize=7.5, pad=2)
    ins.set_xlabel("% Queries Helpful", fontsize=7)
    ins.tick_params(labelsize=7)

    # Panel B: Two-Way ANOVA Variance Decomposition + Cross-Query Diversity
    ax = fig.add_subplot(gs[0, 1])
    an = g1["query_conditioned"]["two_way_anova"]
    cats = ["Router Score $S_{ij}$\n(Within-Query Var)", "Donor Utility $U_{ij}$\n(Within-Query Var)"]
    g_var = [an["router_score_S"]["within_query_global_donor_var_pct"], an["utility_single_U"]["within_query_global_donor_var_pct"]]
    i_var = [an["router_score_S"]["within_query_interaction_var_pct"], an["utility_single_U"]["within_query_interaction_var_pct"]]

    x = np.arange(2)
    ax.bar(x, g_var, width=0.48, color=C_GRAY, alpha=0.85, label="Global Donor Main Effect $b_j$")
    ax.bar(x, i_var, bottom=g_var, width=0.48, color=C_BLUE, alpha=0.85, label="Query-Conditioned Interaction $R_{ij}$")
    for idx_b in range(2):
        ax.text(idx_b, g_var[idx_b] / 2, f"{g_var[idx_b]:.1f}%", ha="center", va="center", color="white", fontweight="bold")
        ax.text(idx_b, g_var[idx_b] + i_var[idx_b] / 2, f"{i_var[idx_b]:.1f}%", ha="center", va="center", color="white", fontweight="bold")

    # Add Cross-Query Diversity summary on right half via inset
    ins2 = ax.inset_axes([0.57, 0.14, 0.40, 0.70])
    r_sp = a1["cq_router_sp"]
    u_sp = a1["cq_util_sp"]
    ins2.scatter(r_sp[::2], u_sp[::2], s=6, alpha=0.35, color=C_PURPLE, edgecolors="none")
    ins2.axhline(0, color="gray", lw=0.6)
    ins2.axvline(0, color="gray", lw=0.6)
    r_cq = fu["cross_query_scale_invariant"]["corr_router_rank_sim_vs_util_rank_sim"]
    ins2.set_title(f"Cross-Query Rank Sim\nr = {r_cq:.3f} (Mean ρ=0.10)", fontsize=8.0)
    ins2.set_xlabel("Router Rank Sim(q₁,q₂)", fontsize=7.5)
    ins2.set_ylabel("Utility Rank Sim(q₁,q₂)", fontsize=7.5)
    ins2.tick_params(labelsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_xlim(-0.55, 3.25)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Within-Query Variance Share (%)")
    ax.set_title("(B) Two-Way ANOVA (85–89% Query-Conditioned) & Rank Diversity")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.92)

    # Panel C: Alternative Frozen Routers across Transfer Regimes
    ax = fig.add_subplot(gs[1, 0])
    alt = g1["bottleneck_attribution"]["alternative_frozen_routers"]
    reg_list = [("within_domain", "Within-Domain"), ("same_sim_cross_ds", "Same-Sim\n(Ch↔Co)"), ("cross_simulator", "Cross-Simulator\n(LIB↔RLB)")]
    r_specs = [
        ("Raw z_op Cosine", "raw_zop_cosine", C_RED),
        ("Visual v0 Cosine", "visual_scene_v0_cosine", C_GRAY),
        ("Dom-Centered z_op", "domain_centered_zop_cosine", C_PURPLE),
        ("E36 Learned Router", "e36_learned_router", C_BLUE),
        ("Utility Oracle", "utility_oracle", C_ORANGE),
    ]
    xr = np.arange(len(reg_list))
    wb = 0.155
    for idx_r, (rlbl, rkey, col) in enumerate(r_specs):
        vals = [alt[rk]["routers"][rkey]["top1"]["dv_r2"] for rk, _ in reg_list]
        bars = ax.bar(xr + (idx_r - 2) * wb, vals, width=wb, color=col, alpha=0.88, label=rlbl)
        for b, v in zip(bars, vals):
            if idx_r in (0, 3, 4):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(xr)
    ax.set_xticklabels([l for _, l in reg_list])
    ax.set_ylabel("Top-1 Forward Prediction  $\\Delta v\\; R^2$")
    ax.set_ylim(0.15, 0.59)
    ax.set_title("(C) Router Dissolves Encoder Bipolar Wall (Cross-Sim: 0.226 → 0.483!)")
    ax.legend(loc="lower left", ncol=2, fontsize=7.8, frameon=True, framealpha=0.92)

    # Panel D: Bottleneck Smoking Gun — Prediction R^2 vs Physical Behavior Match (Within vs Cross-Sim)
    ax = fig.add_subplot(gs[1, 1])
    bc = fu["behavioral_alignment_comparison"]
    cats_d = [
        "Within:\nRouter T1", "Within:\nOracle T1", "Within:\nGT-Beh T1",
        "Cross-Sim:\nRouter T1", "Cross-Sim:\nOracle T1", "Cross-Sim:\nGT-Beh T1",
    ]
    entries_d = [
        bc["within_domain"]["router_top1"],
        bc["within_domain"]["utility_oracle_top1"],
        bc["within_domain"]["scale_inv_beh_top1_offline"],
        bc["cross_simulator"]["router_top1"],
        bc["cross_simulator"]["utility_oracle_top1"],
        bc["cross_simulator"]["scale_inv_beh_top1_offline"],
    ]
    r2_d = [e["dv_r2"] for e in entries_d]
    stage_d = [e["stage6_match_pct"] / 100.0 for e in entries_d]
    dir_d = [e["dir_cos_3d"] for e in entries_d]

    xd = np.arange(len(cats_d))
    wd = 0.25
    ax.bar(xd - wd, r2_d, width=wd, color=C_BLUE, alpha=0.88, label="Predictor $\\Delta v\\; R^2$")
    ax.bar(xd, stage_d, width=wd, color=C_TEAL, alpha=0.88, label="Unified Stage-6 Match")
    ax.bar(xd + wd, dir_d, width=wd, color=C_ORANGE, alpha=0.88, label="3D Motion Dir Cosine")
    ax.axvline(2.5, color="black", ls="--", lw=1.1)
    for i_d, (rv, sv, dv) in enumerate(zip(r2_d, stage_d, dir_d)):
        ax.text(i_d - wd, rv + 0.015, f"{rv:.2f}", ha="center", va="bottom", fontsize=7.0, color=C_BLUE, fontweight="bold")
        ax.text(i_d, sv + 0.015, f"{sv*100:.0f}%", ha="center", va="bottom", fontsize=6.8, color=C_TEAL)
    ax.set_xticks(xd)
    ax.set_xticklabels(cats_d, fontsize=8.2)
    ax.set_ylabel("Score / Match Rate (0–1)")
    ax.set_ylim(0.0, 1.22)
    ax.set_title("(D) Bottleneck Diagnosis: Predictor CLIP-Δv vs Physical Behavior Gap")
    ax.legend(loc="upper center", ncol=3, fontsize=7.6, frameon=True, framealpha=0.92)

    fig.suptitle("Query-Conditioned Selection Proof & Encoder / Router / Predictor Bottleneck Attribution", fontsize=13.5, fontweight="bold", y=0.995)
    _save(fig, "fig6_query_conditioned_and_bottleneck.png")


def main() -> None:
    ensure_dirs()
    g0 = json.loads((METRICS_DIR / "gpu0_pooled_diagnostics.json").read_text())
    g1 = json.loads((METRICS_DIR / "gpu1_deep_diagnostics.json").read_text())
    fu = json.loads((METRICS_DIR / "followup_audit.json").read_text())
    mats = dict(np.load(CACHE_DIR / "pooled_1536_matrices.npz", allow_pickle=False))
    pool_npz = dict(np.load(CACHE_DIR / "pooled_512x3_s35042.npz", allow_pickle=False))
    a0 = dict(np.load(CACHE_DIR / "gpu0_plot_arrays.npz", allow_pickle=False))
    a1 = dict(np.load(CACHE_DIR / "gpu1_plot_arrays.npz", allow_pickle=False))

    plot_fig1_score_vs_utility_scatter(mats, g0, fu)
    plot_fig2_per_query_rank_corr_dist(g0, a0)
    plot_fig3_within_vs_cross_domain(g0, g1)
    plot_fig4_query_donor_heatmap(mats, pool_npz, g1)
    plot_fig5_predictive_gains(g0, g1)
    plot_fig6_query_conditioned_and_bottleneck(g1, a1, fu)
    print("[Plot] ALL 6 FIGURES GENERATED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
