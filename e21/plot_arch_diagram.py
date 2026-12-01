"""Generate publication-grade E21 Architecture Comparison Diagram (fig1)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import E21_OUTPUT_DIR


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    fc: str = "#f8fafc",
    ec: str = "#334155",
    tc: str = "#0f172a",
    fs: float = 8.5,
    fw: str = "bold",
    lw: float = 1.4,
    ls: str = "-",
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight=fw,
        color=tc,
        zorder=4,
        linespacing=1.22,
    )


def _arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: str = "#334155",
    lw: float = 1.4,
    ls: str = "-",
    rad: float = 0.0,
    label: str = "",
    lx: float | None = None,
    ly: float | None = None,
    lfs: float = 7.5,
) -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3",
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=5,
    )
    ax.add_patch(arr)
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 if ly is None else ly
        ax.text(
            tx,
            ty,
            label,
            ha="center",
            va="center",
            fontsize=lfs,
            color=color,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
            zorder=6,
        )


def draw_architecture_diagram(out_path: Path | None = None) -> Path:
    if out_path is None:
        out_path = E21_OUTPUT_DIR / "figures" / "fig1_architecture_comparison.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2), dpi=220)
    fig.patch.set_facecolor("white")

    panels = [
        (axes[0, 0], "(A) E20 Baseline: C_Res_Lat (152.3M)", "#eef2ff", "#4f46e5"),
        (axes[0, 1], "(B) Exp 1: 2x2x2 Orthogonal Space (152.3-156.1M)", "#ecfeff", "#0891b2"),
        (axes[1, 0], "(C) Exp 2: Direct Behavior-Conditioned Policy (126-154M)", "#f0fdf4", "#15803d"),
        (axes[1, 1], "(D) Exp 3: BPP-Style From Scratch (154.3M)", "#fff7ed", "#c2410c"),
    ]
    for ax, title, bg, ec in panels:
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.0)
        ax.axis("off")
        border = FancyBboxPatch(
            (0.01, 0.02),
            0.98,
            0.90,
            boxstyle="round,pad=0.01,rounding_size=0.025",
            facecolor=bg,
            edgecolor=ec,
            linewidth=1.6,
            alpha=0.32,
            zorder=1,
        )
        ax.add_patch(border)
        ax.text(0.5, 0.96, title, ha="center", va="center", fontsize=11.0, fontweight="bold", color=ec)

    # --- Panel A: E20 Baseline (C_Res_Lat) ---
    ax = axes[0, 0]
    _box(ax, 0.04, 0.66, 0.22, 0.19, "Demo RGB Clips\nFrozen E19 G2\n{h_mem, b_mem}", fc="#dbeafe", ec="#1d4ed8", fs=7.8)
    _box(ax, 0.04, 0.24, 0.22, 0.16, "Query [t-1, t]\nFrozen CLIP\nh_q (4x768)", fc="#fef3c7", ec="#b45309", fs=7.8)
    _box(ax, 0.31, 0.57, 0.20, 0.26, "Strict Convex\nReader (16.4M)\nw=softmax(QK^T)\nz_c = sum w_i b_i", fc="#ffffff", ec="#4f46e5", fs=7.5)
    _box(ax, 0.56, 0.57, 0.19, 0.26, "Residual Adapter\n3L TransDec (29.0M)\nz_hat = z_c +\nG(z_c, h_q)", fc="#ffffff", ec="#7c3aed", fs=7.4)
    _box(ax, 0.79, 0.57, 0.18, 0.26, "Action UNet\nLatent-Only\n(107.0M)\nglobal=z_hat", fc="#fce7f3", ec="#be185d", fs=7.5)
    _box(ax, 0.31, 0.06, 0.66, 0.15, "Loss: L_action + 0.1 * L_align(z_hat, z_self)\n(Zero-init residual; NO h_q skip to UNet)", fc="#f1f5f9", ec="#64748b", fs=7.5, fw="normal")
    _arrow(ax, 0.26, 0.74, 0.31, 0.72)
    _arrow(ax, 0.26, 0.34, 0.38, 0.57, rad=-0.08)
    _arrow(ax, 0.26, 0.30, 0.62, 0.57, rad=0.06, label="h_q", lx=0.45, ly=0.39)
    _arrow(ax, 0.51, 0.70, 0.56, 0.70, label="z_c", lx=0.535, ly=0.77)
    _arrow(ax, 0.75, 0.70, 0.79, 0.70, label="z_hat", lx=0.77, ly=0.77)
    _arrow(ax, 0.66, 0.57, 0.66, 0.21, ls="--", color="#7c3aed", label="L_align", lx=0.72, ly=0.38)
    _arrow(ax, 0.88, 0.57, 0.88, 0.21, ls="--", color="#be185d", label="L_act", lx=0.93, ly=0.38)

    # --- Panel B: Exp 1 2x2x2 Orthogonal Space ---
    ax = axes[0, 1]
    _box(ax, 0.03, 0.66, 0.18, 0.19, "Frozen E19 G2\n{h_mem, b_mem}", fc="#dbeafe", ec="#1d4ed8", fs=7.6)
    _box(ax, 0.03, 0.24, 0.18, 0.16, "Query [t-1, t]\nh_q (4x768)", fc="#fef3c7", ec="#b45309", fs=7.6)
    _box(ax, 0.25, 0.54, 0.22, 0.33, "Factor 1: Reader\n[C] Convex (16.4M)\n  sum w_i b_i\n[X] Cross-Attn (17.7M)\n  V=b_mem ONLY\n  (0 h_mem/h_q leak)", fc="#ffffff", ec="#0891b2", fs=7.1)
    _box(ax, 0.51, 0.54, 0.22, 0.33, "Factor 2: Adapter\n[Res] Residual (29.0M)\n  z_c + G(z_c, h_q)\n[Dir] Direct (29.0M)\n  G(z_c, h_q)\n  (identical params)", fc="#ffffff", ec="#0284c7", fs=7.1)
    _box(ax, 0.77, 0.54, 0.20, 0.33, "Factor 3: Decoder\n[Lat] Latent-only\n  107.0M UNet\n[Vis] Visual-Skip\n  cat(Pz(z), Ph(h_q))\n  109.4M (+1.5%)", fc="#fce7f3", ec="#be185d", fs=7.1)
    _box(ax, 0.25, 0.06, 0.72, 0.15, "All 8 orthogonal cells trained identically (lam_align=0.1, 6ep, 3 seeds)\n+ E20 Action-Only baseline (C_Res_Lat, lam_align=0.0, 3 seeds)", fc="#f1f5f9", ec="#64748b", fs=7.5, fw="normal")
    _arrow(ax, 0.21, 0.75, 0.25, 0.73)
    _arrow(ax, 0.21, 0.35, 0.34, 0.54, rad=-0.06)
    _arrow(ax, 0.21, 0.32, 0.62, 0.54, rad=0.03)
    _arrow(ax, 0.21, 0.28, 0.87, 0.54, rad=0.06, color="#be185d", ls="--", label="Direct Visual Skip (Vis)", lx=0.61, ly=0.35)
    _arrow(ax, 0.47, 0.70, 0.51, 0.70)
    _arrow(ax, 0.73, 0.70, 0.77, 0.70)

    # --- Panel C: Exp 2 Direct Behavior-Conditioned Policy ---
    ax = axes[1, 0]
    _box(ax, 0.04, 0.65, 0.21, 0.19, "Frozen E19 G2\n{h_mem, b_mem}", fc="#dbeafe", ec="#1d4ed8", fs=7.8)
    _box(ax, 0.04, 0.24, 0.21, 0.16, "Query [t-1, t]\nh_q (4x768)", fc="#fef3c7", ec="#b45309", fs=7.8)
    _box(ax, 0.31, 0.55, 0.28, 0.31, "Behavior Reader ONLY\n- Direct_Convex (16.4M)\n- Direct_XAttn (17.7M)\n- Direct_XAttn_Matched\n  (4L, 44.9M -> 154.3M tot)\nStrictly V=b_mem ONLY", fc="#ffffff", ec="#15803d", fs=7.2)
    _box(ax, 0.67, 0.55, 0.28, 0.31, "Visual-Skip UNet\n(109.4M)\na_t = D(z_ctx, h_q)\nNO SpatialAdapter\nNO L_align", fc="#dcfce7", ec="#15803d", fs=7.5)
    _box(ax, 0.31, 0.06, 0.64, 0.16, "Loss: Pure Action Diffusion Loss L_action ONLY\nTests whether explicit Latent Transfer (SpatialAdapter + L_align) is needed at all", fc="#f1f5f9", ec="#64748b", fs=7.4, fw="normal")
    _arrow(ax, 0.25, 0.74, 0.31, 0.72)
    _arrow(ax, 0.25, 0.34, 0.42, 0.55, rad=-0.08)
    _arrow(ax, 0.25, 0.29, 0.78, 0.55, rad=0.06, color="#15803d", label="Direct h_q -> UNet", lx=0.55, ly=0.38)
    _arrow(ax, 0.59, 0.70, 0.67, 0.70, label="z_ctx", lx=0.63, ly=0.77)
    _arrow(ax, 0.81, 0.55, 0.81, 0.22, ls="--", color="#15803d", label="L_act", lx=0.87, ly=0.38)

    # --- Panel D: Exp 3 BPP-Style From Scratch ---
    ax = axes[1, 1]
    _box(ax, 0.04, 0.65, 0.21, 0.19, "Raw Demo RGB\nFrozen CLIP ONLY\n{h_mem}\n(NO G2 Encoder!)", fc="#ffedd5", ec="#c2410c", fs=7.5)
    _box(ax, 0.04, 0.24, 0.21, 0.16, "Query [t-1, t]\nh_q (4x768)", fc="#fef3c7", ec="#b45309", fs=7.8)
    _box(ax, 0.31, 0.55, 0.28, 0.31, "From-Scratch BPP Reader\n- AnchorPromptPooler (7.1M)\n- 4L ReferenceReader\n  + Attn Sinks (37.9M)\n(44.9M, 0 pretrained wts)", fc="#ffffff", ec="#c2410c", fs=7.2)
    _box(ax, 0.67, 0.55, 0.28, 0.31, "Visual-Skip UNet\n(109.4M)\na_t = D(z_ref, h_q)\nIdentical Decoder &\nParams (154.3M)", fc="#ffedd5", ec="#c2410c", fs=7.5)
    _box(ax, 0.31, 0.06, 0.64, 0.16, "Loss: Pure Action Diffusion Loss L_action ONLY (6 epochs, matched budget)\nOfficial Pretrained BPP RGB-only (215M, 8ep) & Full (347M) kept separate as reference", fc="#f1f5f9", ec="#64748b", fs=7.3, fw="normal")
    _arrow(ax, 0.25, 0.74, 0.31, 0.72)
    _arrow(ax, 0.25, 0.34, 0.42, 0.55, rad=-0.08)
    _arrow(ax, 0.25, 0.29, 0.78, 0.55, rad=0.06, color="#c2410c", label="Direct h_q -> UNet", lx=0.55, ly=0.38)
    _arrow(ax, 0.59, 0.70, 0.67, 0.70, label="z_ref", lx=0.63, ly=0.77)
    _arrow(ax, 0.81, 0.55, 0.81, 0.22, ls="--", color="#c2410c", label="L_act", lx=0.87, ly=0.38)

    fig.suptitle(
        "E21 Architecture Ablation: Parameter-Matched Downstream ICL Policy Designs (~152–156M Trainable Params)",
        fontsize=13.0,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[E21Plot] Saved architecture diagram to {out_path}", flush=True)
    return out_path


if __name__ == "__main__":
    draw_architecture_diagram()
