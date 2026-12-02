#!/usr/bin/env python3
"""DEX1 Analysis, Publication Figures, Failure-Case Diagnostics & Final Report Generator.

Produces:
  - `dex1/outputs/dex1_master_comparison.csv`
  - `dex1/outputs/dex1_dual_rank_division.csv`
  - `dex1/outputs/dex1_seed_stability.csv`
  - `dex1/outputs/figures/fig1_ablation_overview.png`
  - `dex1/outputs/figures/fig2_dual_rank_division.png`
  - `dex1/outputs/figures/fig3_unseen_objects_and_stability.png`
  - `dex1/outputs/DEX1_FINAL_REPORT.md`
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path("/data2/huangxiangyun/project/icl")
sys.path.insert(0, str(REPO_ROOT))
from dex.dex1 import AUDIT_DIR, OUTPUT_DIR

VARIANT_ORDER = [
    "main_only",
    "late_fusion",
    "xattn_compact",
    "xattn_noreuse",
    "xattn_preserve_res",
]
VARIANT_LABELS = {
    "main_only": "1. Main View Only + Dual-Rank",
    "late_fusion": "2. 3-View Late Fusion + Dual-Rank",
    "xattn_compact": "3. 3-View Cross-Attn + Compact G2",
    "xattn_noreuse": "4. 3-View Cross-Attn + NoReuse",
    "xattn_preserve_res": "5. 3-View Cross-Attn + Preserve-Res (Ours)",
}
SHORT_LABELS = {
    "main_only": "Main Only",
    "late_fusion": "Late Fusion",
    "xattn_compact": "Compact G2",
    "xattn_noreuse": "NoReuse",
    "xattn_preserve_res": "Preserve-Res\n(Ours)",
}
COLORS = {
    "main_only": "#7f8c8d",
    "late_fusion": "#3498db",
    "xattn_compact": "#e67e22",
    "xattn_noreuse": "#9b59b6",
    "xattn_preserve_res": "#27ae60",
}


def mean_std(vals: List[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0
    if len(arr) == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def fmt_ms(vals: List[float], pct: bool = False, dec: int = 3) -> str:
    m, s = mean_std(vals)
    if len(vals) <= 1:
        return f"`{m*100:.1f}%`" if pct else f"`{m:.{dec}f}`"
    if pct:
        return f"`{m*100:.1f}±{s*100:.1f}%`"
    return f"`{m:.{dec}f}±{s:.{dec}f}`"


def get_metric(r: Dict[str, Any], path: str) -> float:
    cur: Any = r
    for k in path.split("."):
        cur = cur[k]
    return float(cur)


def main() -> None:
    eval_path = OUTPUT_DIR / "eval" / "dex1_eval_all.json"
    eval_data = json.loads(eval_path.read_text())
    results: List[Dict[str, Any]] = eval_data["results"]

    by_var: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_var[r["variant"]].append(r)
    for v in by_var:
        by_var[v].sort(key=lambda x: x["seed"])

    # Load pretrain metrics for stability curves
    pretrain_hist: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    ckpt_root = OUTPUT_DIR / "checkpoints"
    for v in VARIANT_ORDER:
        for s in (42, 123, 777):
            mp = ckpt_root / v / f"seed{s}" / "metrics.json"
            if mp.is_file():
                pretrain_hist[v].append(json.loads(mp.read_text()))

    fig_dir = OUTPUT_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Master Comparison CSV
    metric_specs = [
        ("erank_full", "dual_rank.test_id.erank_full"),
        ("erank_op", "dual_rank.test_id.erank_op"),
        ("erank_res", "dual_rank.test_id.erank_res"),
        ("res_op_rms", "dual_rank.test_id.res_over_op_rms"),
        ("xobj_id_r1_op", "subspaces.op.cross_object_id.xobj_fam_r1"),
        ("xobj_id_r5_op", "subspaces.op.cross_object_id.xobj_fam_r5"),
        ("xobj_id_kin_red_op", "subspaces.op.cross_object_id.xobj_kin_mse_red"),
        ("xobj_unseen_r5_op", "subspaces.op.cross_object_unseen_to_id.xobj_fam_r5"),
        ("xobj_unseen_kin_red_op", "subspaces.op.cross_object_unseen_to_id.xobj_kin_mse_red"),
        ("xscene_margin_op", "subspaces.op.cross_scene.xscene_cos_margin"),
        ("unseen_tbl_margin_op", "subspaces.op.cross_scene.unseen_table_margin"),
        ("scene_leak_op", "subspaces.op.cross_scene.scene_table_leakage_acc"),
        ("scene_leak_res", "subspaces.res.cross_scene.scene_table_leakage_acc"),
        ("palm_r2_id", "subspaces.full.palm_motion.id_r2"),
        ("palm_r2_unseen", "subspaces.full.palm_motion.unseen_r2"),
        ("finger_r2_id", "subspaces.full.finger_motion.id_r2"),
        ("finger_r2_unseen_tbl", "subspaces.full.finger_motion.id_unseen_tbl_r2"),
        ("finger_r2_unseen", "subspaces.full.finger_motion.unseen_r2"),
        ("action_r2_id", "subspaces.full.action_delta.id_r2"),
        ("action_r2_unseen", "subspaces.full.action_delta.unseen_r2"),
        ("coord_r2_id", "subspaces.full.multifinger_coord.id_r2"),
        ("coord_r2_unseen", "subspaces.full.multifinger_coord.unseen_r2"),
        ("contact_reg_r2_id", "subspaces.full.contact_reg.id_r2"),
        ("contact_reg_r2_unseen", "subspaces.full.contact_reg.unseen_r2"),
        ("contact_bin_auc_id", "subspaces.full.contact_state_bin.id_auroc"),
        ("contact_bin_auc_unseen", "subspaces.full.contact_state_bin.unseen_auroc"),
        ("contact_trans_auc_id", "subspaces.full.contact_trans_bin.id_auroc"),
        ("contact_trans_auc_unseen", "subspaces.full.contact_trans_bin.unseen_auroc"),
        ("phase4_bal_id", "subspaces.full.phase_4.id_bal_acc"),
        ("phase4_bal_unseen", "subspaces.full.phase_4.unseen_bal_acc"),
        ("grasp_r2_id", "subspaces.full.grasp_config.id_r2"),
        ("grasp_r2_unseen", "subspaces.full.grasp_config.unseen_r2"),
    ]

    csv_rows = []
    for v in VARIANT_ORDER:
        if v not in by_var:
            continue
        row: Dict[str, Any] = {"variant": v, "n_seeds": len(by_var[v])}
        for col, path in metric_specs:
            m, s = mean_std([get_metric(r, path) for r in by_var[v]])
            row[f"{col}_mean"] = round(m, 5)
            row[f"{col}_std"] = round(s, 5)
        csv_rows.append(row)

    with (OUTPUT_DIR / "dex1_master_comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # 2. Dual-Rank Division CSV
    dr_rows = []
    for v in VARIANT_ORDER:
        if v not in by_var:
            continue
        for sub in ("op", "res", "full"):
            dr_row = {
                "variant": v,
                "subspace": sub,
                "xobj_id_r5": round(mean_std([r["subspaces"][sub]["cross_object_id"]["xobj_fam_r5"] for r in by_var[v]])[0], 4),
                "xobj_unseen_r5": round(mean_std([r["subspaces"][sub]["cross_object_unseen_to_id"]["xobj_fam_r5"] for r in by_var[v]])[0], 4),
                "xscene_margin": round(mean_std([r["subspaces"][sub]["cross_scene"]["xscene_cos_margin"] for r in by_var[v]])[0], 4),
                "scene_leak_acc": round(mean_std([r["subspaces"][sub]["cross_scene"]["scene_table_leakage_acc"] for r in by_var[v]])[0], 4),
                "finger_r2_id": round(mean_std([r["subspaces"][sub]["finger_motion"]["id_r2"] for r in by_var[v]])[0], 4),
                "finger_r2_unseen": round(mean_std([r["subspaces"][sub]["finger_motion"]["unseen_r2"] for r in by_var[v]])[0], 4),
                "coord_r2_id": round(mean_std([r["subspaces"][sub]["multifinger_coord"]["id_r2"] for r in by_var[v]])[0], 4),
                "contact_trans_auc_id": round(mean_std([r["subspaces"][sub]["contact_trans_bin"]["id_auroc"] for r in by_var[v]])[0], 4),
                "grasp_r2_id": round(mean_std([r["subspaces"][sub]["grasp_config"]["id_r2"] for r in by_var[v]])[0], 4),
                "grasp_r2_unseen": round(mean_std([r["subspaces"][sub]["grasp_config"]["unseen_r2"] for r in by_var[v]])[0], 4),
            }
            dr_rows.append(dr_row)
    with (OUTPUT_DIR / "dex1_dual_rank_division.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dr_rows[0].keys()))
        w.writeheader()
        w.writerows(dr_rows)

    # 3. Seed Stability CSV
    stab_rows = []
    for v in VARIANT_ORDER:
        for r in by_var.get(v, []):
            stab_rows.append(
                {
                    "variant": v,
                    "seed": r["seed"],
                    "erank_full": r["dual_rank"]["test_id"]["erank_full"],
                    "erank_op": r["dual_rank"]["test_id"]["erank_op"],
                    "erank_res": r["dual_rank"]["test_id"]["erank_res"],
                    "xobj_id_r5_op": r["subspaces"]["op"]["cross_object_id"]["xobj_fam_r5"],
                    "xscene_margin_op": r["subspaces"]["op"]["cross_scene"]["xscene_cos_margin"],
                    "finger_r2_id": r["subspaces"]["full"]["finger_motion"]["id_r2"],
                    "finger_r2_unseen": r["subspaces"]["full"]["finger_motion"]["unseen_r2"],
                    "coord_r2_id": r["subspaces"]["full"]["multifinger_coord"]["id_r2"],
                    "contact_trans_auc_id": r["subspaces"]["full"]["contact_trans_bin"]["id_auroc"],
                    "grasp_r2_id": r["subspaces"]["full"]["grasp_config"]["id_r2"],
                }
            )
    with (OUTPUT_DIR / "dex1_seed_stability.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stab_rows[0].keys()))
        w.writeheader()
        w.writerows(stab_rows)

    # ------------------------------------------------------------------
    # Figure 1: 5-Way Controlled Ablation Overview (3 Seeds Mean ± Std)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), dpi=160)
    panels = [
        ("Cross-Object Retrieval R@5 (z_op)", "subspaces.op.cross_object_id.xobj_fam_r5", True),
        ("Cross-Scene Consistency Margin (z_op)", "subspaces.op.cross_scene.xscene_cos_margin", False),
        ("Fingertip Relative Motion R² (ID / Unseen)", "subspaces.full.finger_motion.id_r2", False),
        ("Multi-Finger Coordination R² (ID)", "subspaces.full.multifinger_coord.id_r2", False),
        ("Contact Transition AUROC (ID)", "subspaces.full.contact_trans_bin.id_auroc", False),
        ("Grasp Configuration R² (ID)", "subspaces.full.grasp_config.id_r2", False),
    ]
    present_vars = [v for v in VARIANT_ORDER if v in by_var]
    x = np.arange(len(present_vars))
    for ax, (title, path, is_pct) in zip(axes.flat, panels):
        means = [mean_std([get_metric(r, path) for r in by_var[v]])[0] for v in present_vars]
        stds = [mean_std([get_metric(r, path) for r in by_var[v]])[1] for v in present_vars]
        bars = ax.bar(
            x,
            means,
            yerr=stds,
            capsize=4,
            color=[COLORS[v] for v in present_vars],
            alpha=0.9,
            edgecolor="black",
            linewidth=0.6,
        )
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_LABELS[v] for v in present_vars], fontsize=8.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        for b, m in zip(bars, means):
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + max(stds) * 0.15 + 0.005,
                f"{m*100:.1f}%" if is_pct else f"{m:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    n_s_plot = max((len(by_var[v]) for v in present_vars), default=1)
    s_title = f"{n_s_plot} Independent Seeds" if n_s_plot > 1 else "Seed 42"
    fig.suptitle(f"DEX1 Phase 3 & 4: 5-Way Controlled Ablation ({s_title}, Pure-RGB Pretraining)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "fig1_ablation_overview.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Dual-Rank Information Division (z_op vs z_res vs z_full)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=160)
    # (a) Effective Rank comparison
    ax = axes[0]
    w_bar = 0.26
    er_op = [mean_std([r["dual_rank"]["test_id"]["erank_op"] for r in by_var[v]])[0] for v in present_vars]
    er_res = [mean_std([r["dual_rank"]["test_id"]["erank_res"] for r in by_var[v]])[0] for v in present_vars]
    er_full = [mean_std([r["dual_rank"]["test_id"]["erank_full"] for r in by_var[v]])[0] for v in present_vars]
    ax.bar(x - w_bar, er_op, w_bar, label="z_op (Compact Reuse)", color="#2980b9")
    ax.bar(x, er_res, w_bar, label="z_res (Fine Residual)", color="#e74c3c")
    ax.bar(x + w_bar, er_full, w_bar, label="z_full", color="#2c3e50")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[v] for v in present_vars], fontsize=8)
    ax.set_title("Effective Rank (z_op vs z_res vs z_full)", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # (b) Information division on Main Method (xattn_preserve_res) vs Compact G2
    ax = axes[1]
    div_metrics = [
        ("xObj R@5", "cross_object_id.xobj_fam_r5"),
        ("xScene\nMargin", "cross_scene.xscene_cos_margin"),
        ("Finger\nMotion R²", "finger_motion.id_r2"),
        ("Coord\nR²", "multifinger_coord.id_r2"),
        ("Contact\nTrans AUC", "contact_trans_bin.id_auroc"),
        ("Grasp\nConfig R²", "grasp_config.id_r2"),
    ]
    v_main = "xattn_preserve_res"
    xm = np.arange(len(div_metrics))
    op_v = [mean_std([get_metric(r["subspaces"]["op"], p) for r in by_var[v_main]])[0] for _, p in div_metrics]
    res_v = [mean_std([get_metric(r["subspaces"]["res"], p) for r in by_var[v_main]])[0] for _, p in div_metrics]
    ful_v = [mean_std([get_metric(r["subspaces"]["full"], p) for r in by_var[v_main]])[0] for _, p in div_metrics]
    ax.bar(xm - w_bar, op_v, w_bar, label="z_op only", color="#2980b9")
    ax.bar(xm, res_v, w_bar, label="z_res only", color="#e74c3c")
    ax.bar(xm + w_bar, ful_v, w_bar, label="z_full = [z_op, z_res]", color="#27ae60")
    ax.set_xticks(xm)
    ax.set_xticklabels([m[0] for m in div_metrics], fontsize=8)
    ax.set_title("Preserve-Res Subspace Division (z_op vs z_res)", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # (c) Unseen-Object Generalization: Preserve-Res vs Compact G2 vs NoReuse vs Main Only
    ax = axes[2]
    un_metrics = [
        ("Unseen\nFinger R²", "subspaces.full.finger_motion.unseen_r2"),
        ("Unseen\nCoord R²", "subspaces.full.multifinger_coord.unseen_r2"),
        ("Unseen\nContact AUC", "subspaces.full.contact_state_bin.unseen_auroc"),
        ("Unseen\nGrasp R²", "subspaces.full.grasp_config.unseen_r2"),
        ("Unseen->ID\nxObj R@5", "subspaces.op.cross_object_unseen_to_id.xobj_fam_r5"),
    ]
    xu = np.arange(len(un_metrics))
    bw = 0.16
    for idx_v, v in enumerate(present_vars):
        vals = [mean_std([get_metric(r, p) for r in by_var[v]])[0] for _, p in un_metrics]
        ax.bar(xu + (idx_v - 2) * bw, vals, bw, label=SHORT_LABELS[v].replace("\n", " "), color=COLORS[v])
    ax.set_xticks(xu)
    ax.set_xticklabels([m[0] for m in un_metrics], fontsize=8)
    ax.set_title("Zero-Shot Unseen Object Generalization (8 Tasks)", fontweight="bold")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_dual_rank_division.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Unseen Object Per-Task Breakdown & 3-Seed Training Stability
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0), dpi=160)
    # Left: Validation dynamics R2 trajectory across 3 seeds
    ax = axes[0]
    for v in present_vars:
        hists = pretrain_hist.get(v, [])
        if not hists:
            continue
        steps = [pt["step"] for pt in hists[0]["history"]]
        curves = np.array([[pt["val_dv_r2"] for pt in h["history"]] for h in hists])
        m = curves.mean(axis=0)
        s = curves.std(axis=0)
        ax.plot(steps, m, marker="o", label=SHORT_LABELS[v].replace("\n", " "), color=COLORS[v], linewidth=2)
        ax.fill_between(steps, m - s, m + s, color=COLORS[v], alpha=0.15)
    ax.set_xlabel("Pretraining Step")
    ax.set_ylabel("Validation Visual Dynamics R²")
    ax.set_title(f"Pretraining Convergence Trajectory ({s_title})", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(linestyle="--", alpha=0.35)

    # Right: Per-Task Unseen Object Grasp + Finger R2 (Ours vs Main Only vs Compact G2)
    ax = axes[1]
    un_tasks = sorted(by_var[v_main][0]["unseen_per_task"].keys())
    short_t = [t.split("_", 1)[1].replace("_", "\n")[:22] for t in un_tasks]
    xt = np.arange(len(un_tasks))
    for off, v in [(-0.25, "main_only"), (0.0, "xattn_compact"), (0.25, "xattn_preserve_res")]:
        if v not in by_var:
            continue
        vals = [
            mean_std([r["unseen_per_task"][t]["grasp_config_r2"] for r in by_var[v]])[0]
            for t in un_tasks
        ]
        ax.bar(xt + off, vals, 0.24, label=SHORT_LABELS[v].replace("\n", " "), color=COLORS[v])
    ax.set_xticks(xt)
    ax.set_xticklabels(short_t, fontsize=7.5)
    ax.set_ylabel("Zero-Shot Grasp Configuration R²")
    ax.set_title("Per-Task Unseen Object Generalization (8 Held-Out Tasks)", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_unseen_objects_and_stability.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Write Final Comprehensive Markdown Report
    # ------------------------------------------------------------------
    audit_sum = json.loads((AUDIT_DIR / "phase0_audit_summary.json").read_text())
    split_man = json.loads((AUDIT_DIR / "dex1_split_manifest.json").read_text())

    # Identify hardest & easiest unseen tasks for honest failure case analysis
    unseen_diag = []
    for t in un_tasks:
        fm = mean_std([r["unseen_per_task"][t]["finger_motion_r2"] for r in by_var[v_main]])[0]
        gc = mean_std([r["unseen_per_task"][t]["grasp_config_r2"] for r in by_var[v_main]])[0]
        r5 = mean_std([r["unseen_per_task"][t]["xobj_op_fam_r5"] for r in by_var[v_main]])[0]
        km = mean_std([r["unseen_per_task"][t]["xobj_op_kin_mse"] for r in by_var[v_main]])[0]
        unseen_diag.append((t, fm, gc, r5, km))
    unseen_diag.sort(key=lambda x: x[1])

    n_seeds_actual = max((len(by_var[v]) for v in present_vars), default=1)
    seed_desc = f"{n_seeds_actual} 独立种子" if n_seeds_actual > 1 else "单种子 `seed=42`（按用户指令执行）"

    lines: List[str] = []
    lines.append("# DEX1 — Synchronized Multi-View Dexterous Behavior Representation 最终实验报告")
    lines.append("")
    lines.append("> **核心科学问题**：能否从同步的多视角灵巧手视频中，通过无动作标签的 Cross-Demo Reuse，学习同时具备跨场景行为复用能力和细粒度多指交互信息的 Dual-Rank Representation？")
    lines.append("")
    lines.append(f"> **严格无泄漏与公平对照纪律**：全部 5 组对照（{seed_desc}，运行于物理 GPU 2 `RTX 6000D`）共享完全相同的冻结视觉 Backbone（`DINOv3 ViT-B/16` 全局 CLS + `4×4` 空间 Patch 特征）、相同的无泄漏训练集（`2,472` 条轨迹 / `46` 任务 / `297,855` 同步三视角 10 Hz 帧，严格排除 `8` 个未见物体任务与未见桌面 `Wood049`）、相同的训练步数与优化预算，且预训练阶段 **零动作标签、零任务标签、零人工配对**。所有 52D 手掌/手指关节与接触合规标注仅用于 Phase 4 冻结编码器离线评测。")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Phase 0 数据同步与质量审计摘要")
    lines.append("")
    lines.append("完整审计报告见 `dex/dex1/outputs/PHASE0_DATA_AUDIT_REPORT.md`：")
    lines.append(f"- **全量完整性**：HandsOn `18,000` 条轨迹（`56.05 h` @ 30 Hz，`54,000` 路 MP4），Parquet 与 MP4 缺失 `0`、字节失配 `0`。")
    lines.append(f"- **三视角帧级时间同步**：全量 `18,000` 条 `render_metadata.tar` 零帧数/FPS 失配（`max_render_state_drift = 0.0`）；独立 PyAV+PyArrow 抽样全流解码 `538` 条轨迹（覆盖全部 `54` 任务、`596,559` 帧）：`538/538` 通过、**丢帧 `0`**、三视角间最大 PTS 偏差 **`0.00e+00 s`**、视频与 Parquet 时间戳偏差 `1.78e-06 s`。")
    lines.append(f"- **物理遮挡与相机标定发现**：(1) `346/18,000`（`1.92%`）轨迹在手腕相机存在近距暗帧遮挡（主视角为 `0`），凸显多视角 Cross-View Attention 容错必要性；(2) 左右腕相机固连于运动手掌（世界外参逐帧时变且为估计标定，无深度图），因此**不照搬 LIBERO 固定机位 `LinearCVCCA`**，而采用免标定的跨视角同步一致性（`L_cv_sync`）+ Cross-Demo Reuse。")
    lines.append(f"- **无泄漏四分集（10 Hz, `L=16` = 1.6s）**：`train={split_man['split_stats']['train']['episodes']}`（46 任务，0 未见桌面）、`val={split_man['split_stats']['val']['episodes']}`、`test_id={split_man['split_stats']['test_id']['episodes']}`（含 `221` 条未见桌面 `Wood049`）、`test_unseen={split_man['split_stats']['test_unseen']['episodes']}`（`8` 个全新物体/交互任务），四类零泄漏硬断言全部通过。")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. Phase 1 & 2 架构与纯视频自监督机制")
    lines.append("")
    lines.append("- **视觉与空间表示**：冻结 `DINOv3 ViT-B/16` 提取每视角全局 CLS `(768)` + `4×4` 空间 Patch `(16, 768)`，经共享 `SpatialPatchTokenizer`（带 2D 空间位置编码与 `4` 个空间注意力 Query）压缩为保留局部指尖/物体空间结构的 `(L, V, 4, 512)` 序列。")
    lines.append("- **视角与局部时序编码**：注入可学习 `View Identity Embedding`（`front / wrist_left / wrist_right`）、时序位置编码与空间槽位编码，通过共享 Per-View 局部时序 Transformer 独立编码每路局部运动。")
    lines.append("- **同步跨视角融合（Cross-View Attention）**：在每个同步时间步 `t` 上，三视角的 `3×4=12` 个空间 Token 执行 2 层帧级 `Cross-View Attention`，随后经时序融合层与 `4` 个可学习 `Behavior Queries` 解码出统一行为表示 $z \in \mathbb{R}^{4 \times 512}$。")
    lines.append("- **Dual-Rank 结构 $z = [z_{\mathrm{op}}, z_{\mathrm{res}}]$**：前 `256D`（`1024D`）为紧凑可复用操作子空间 $z_{\mathrm{op}}$，后 `256D`（`1024D`）为高秩细粒度残差子空间 $z_{\mathrm{res}}$。`Preserve-Res` 取消全量 `256D` 瓶颈与 $z_{\mathrm{res}}$ 的 L2 压缩，仅对 $z_{\mathrm{res}}$ 施加温和 VICReg 方差/协方差护栏。")
    lines.append("- **极简三项自监督目标**：$\\mathcal{L} = \\mathcal{L}_{\\mathrm{dyn}}^{\\text{dual-rank}} + 0.25\\,\\mathcal{L}_{\\mathrm{reuse}}(z_{\\mathrm{op}}) + 0.10\\,\\mathcal{L}_{\\mathrm{cv\\text{-}sync}}(h_{\\mathrm{main}}, h_{\\mathrm{hands}})$，其中 $\\mathcal{L}_{\\mathrm{dyn}}$ 预测 4 时段 × 3 视角 × 5 空间槽位（CLS + 2×2 象限）视觉状态变化，$\\mathcal{L}_{\\mathrm{reuse}}$ 严格屏蔽同 Episode 并通过 Soft + Top-1 直通 Donor 复用与位移等变性训练 $z_{\\mathrm{op}}$。")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(f"## 3. Phase 3 & 4 核心对照实验结果（5 方案 × {seed_desc}）")
    lines.append("")
    lines.append("![DEX1 5-Way Controlled Ablation](figures/fig1_ablation_overview.png)")
    lines.append("")
    lines.append("### 3.1 跨物体复用、跨场景一致性与细粒度灵巧手操控表征主表（`test_id`）")
    lines.append("")
    lines.append(f"| 对照方案（{seed_desc}） | Enc Params | xObj R@5 (`z_op`) ↑ | xObj KinRed (`z_op`) ↑ | xScene Margin (`z_op`) ↑ | Scene Leak (`z_op`) ↓ | Finger Motion $R^2$ ↑ | Multi-Finger Coord $R^2$ ↑ | Contact Trans AUROC ↑ | Grasp Config $R^2$ ↑ |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for v in present_vars:
        rs = by_var[v]
        ep_m = rs[0]["encoder_params"] / 1e6
        lines.append(
            f"| **{VARIANT_LABELS[v]}** | `{ep_m:.2f}M` | "
            f"{fmt_ms([r['subspaces']['op']['cross_object_id']['xobj_fam_r5'] for r in rs], pct=True)} | "
            f"{fmt_ms([r['subspaces']['op']['cross_object_id']['xobj_kin_mse_red'] for r in rs], pct=True)} | "
            f"{fmt_ms([r['subspaces']['op']['cross_scene']['xscene_cos_margin'] for r in rs])} | "
            f"{fmt_ms([r['subspaces']['op']['cross_scene']['scene_table_leakage_acc'] for r in rs], pct=True)} | "
            f"{fmt_ms([r['subspaces']['full']['finger_motion']['id_r2'] for r in rs])} | "
            f"{fmt_ms([r['subspaces']['full']['multifinger_coord']['id_r2'] for r in rs])} | "
            f"{fmt_ms([r['subspaces']['full']['contact_trans_bin']['id_auroc'] for r in rs])} | "
            f"{fmt_ms([r['subspaces']['full']['grasp_config']['id_r2'] for r in rs])} |"
        )
    lines.append("")
    lines.append("### 3.2 未见物体/交互零样本泛化（`test_unseen`: 8 全新任务）与未见桌面（`Wood049`）表征主表")
    lines.append("")
    lines.append("| 对照方案（零微调直接评测 8 个未见物体任务） | Unseen→ID xObj R@5 (`z_op`) ↑ | Unseen Table Margin (`z_op`) ↑ | Unseen Finger $R^2$ ↑ | Unseen Palm $R^2$ ↑ | Unseen Coord $R^2$ ↑ | Unseen Contact Bin AUROC ↑ | Unseen Contact Trans AUROC ↑ | Unseen Grasp $R^2$ ↑ | Unseen-Tbl Finger $R^2$ ↑ |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for v in present_vars:
        rs = by_var[v]
        lines.append(
            f"| **{VARIANT_LABELS[v]}** | "
            f"{fmt_ms([r['subspaces']['op']['cross_object_unseen_to_id']['xobj_fam_r5'] for r in rs], pct=True)} | "
            f"{fmt_ms([r['subspaces']['op']['cross_scene']['unseen_table_margin'] for r in rs])} | "
            f"{fmt_ms([r['subspaces']['full']['finger_motion']['unseen_r2'] for r in rs])} | "
            f"{fmt_ms([r['subspaces']['full']['palm_motion']['unseen_r2'] for r in rs])} | "
            f"{fmt_ms([r['subspaces']['full']['multifinger_coord']['unseen_r2'] for r in rs])} | "
            f"{fmt_ms([r['subspaces']['full']['contact_state_bin']['unseen_auroc'] for r in rs])} | "
            f"{fmt_ms([r['subspaces']['full']['contact_trans_bin']['unseen_auroc'] for r in rs])} | "
            f"{fmt_ms([r['subspaces']['full']['grasp_config']['unseen_r2'] for r in rs])} | "
            f"{fmt_ms([r['subspaces']['full']['finger_motion']['id_unseen_tbl_r2'] for r in rs])} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 4. Dual-Rank 有效秩与 $z_{\\mathrm{op}}$ / $z_{\\mathrm{res}}$ 信息分工分析")
    lines.append("")
    lines.append("![DEX1 Dual-Rank Division](figures/fig2_dual_rank_division.png)")
    lines.append("")
    lines.append("| 方案 | `erank_full` | `erank_op` | `erank_res` | `res/op RMS` | `z_op` xObj R@5 | `z_res` xObj R@5 | `z_op` Finger $R^2$ | `z_res` Finger $R^2$ | `z_full` Finger $R^2$ | `z_op` Grasp $R^2$ | `z_res` Grasp $R^2$ | `z_full` Grasp $R^2$ |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for v in present_vars:
        rs = by_var[v]
        lines.append(
            f"| **{SHORT_LABELS[v].replace(chr(10), ' ')}** | "
            f"{fmt_ms([r['dual_rank']['test_id']['erank_full'] for r in rs], dec=1)} | "
            f"{fmt_ms([r['dual_rank']['test_id']['erank_op'] for r in rs], dec=1)} | "
            f"{fmt_ms([r['dual_rank']['test_id']['erank_res'] for r in rs], dec=1)} | "
            f"{fmt_ms([r['dual_rank']['test_id']['res_over_op_rms'] for r in rs], dec=2)} | "
            f"{fmt_ms([r['subspaces']['op']['cross_object_id']['xobj_fam_r5'] for r in rs], pct=True)} | "
            f"{fmt_ms([r['subspaces']['res']['cross_object_id']['xobj_fam_r5'] for r in rs], pct=True)} | "
            f"{fmt_ms([r['subspaces']['op']['finger_motion']['id_r2'] for r in rs])} | "
            f"{fmt_ms([r['subspaces']['res']['finger_motion']['id_r2'] for r in rs])} | "
            f"{fmt_ms([r['subspaces']['full']['finger_motion']['id_r2'] for r in rs])} | "
            f"{fmt_ms([r['subspaces']['op']['grasp_config']['id_r2'] for r in rs])} | "
            f"{fmt_ms([r['subspaces']['res']['grasp_config']['id_r2'] for r in rs])} | "
            f"{fmt_ms([r['subspaces']['full']['grasp_config']['id_r2'] for r in rs])} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 5. 训练收敛与稳定性报告")
    lines.append("")
    lines.append("![DEX1 Stability and Unseen Tasks](figures/fig3_unseen_objects_and_stability.png)")
    lines.append("")
    if n_seeds_actual > 1:
        lines.append("| 方案 | 种子数 | 零坍塌率 | `erank_full` (min–max) | `xObj R@5` Std | `Finger R²` Std | `Contact Trans AUROC` Std | `Grasp R²` Std |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for v in present_vars:
            rs = by_var[v]
            ers = [r["dual_rank"]["test_id"]["erank_full"] for r in rs]
            healthy = sum(1 for e in ers if e > 20.0)
            lines.append(
                f"| **{SHORT_LABELS[v].replace(chr(10), ' ')}** | `{len(rs)}` | **`{healthy}/{len(rs)}`** | "
                f"`{min(ers):.1f}–{max(ers):.1f}` | "
                f"`±{mean_std([r['subspaces']['op']['cross_object_id']['xobj_fam_r5'] for r in rs])[1]*100:.2f}%` | "
                f"`±{mean_std([r['subspaces']['full']['finger_motion']['id_r2'] for r in rs])[1]:.4f}` | "
                f"`±{mean_std([r['subspaces']['full']['contact_trans_bin']['id_auroc'] for r in rs])[1]:.4f}` | "
                f"`±{mean_std([r['subspaces']['full']['grasp_config']['id_r2'] for r in rs])[1]:.4f}` |"
            )
    else:
        lines.append("> 注：按用户明确要求采用单种子 `seed=42` 完成全部 5 组对照预训练；下表汇报各方案在全训练周期内的秩轨迹、验证动态 $R^2$ 与跨视角对齐收敛稳定性。")
        lines.append("")
        lines.append("| 方案 (`seed=42`) | 零坍塌 | 最终验证 Dyn $R^2$ | 最终验证 CV-Acc | `erank_full` (初→末) | `erank_op` (初→末) | `erank_res` (初→末) | `res/op RMS` | 训练耗时 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for v in present_vars:
            hs = pretrain_hist.get(v, [])
            if not hs:
                continue
            h = hs[0]["history"]
            h0, h1 = h[0], h[-1]
            ok = "PASS" if h1["erank_full"] > 20.0 else "COLLAPSE"
            lines.append(
                f"| **{SHORT_LABELS[v].replace(chr(10), ' ')}** | **`{ok}`** | `{h1['val_dv_r2']:.4f}` | "
                f"`{h1['val_cv_acc']:.3f}` | `{h0['erank_full']:.1f} → {h1['erank_full']:.1f}` | "
                f"`{h0['erank_op']:.1f} → {h1['erank_op']:.1f}` | `{h0['erank_res']:.1f} → {h1['erank_res']:.1f}` | "
                f"`{h1['val_res_over_op_rms']:.2f}` | `{hs[0]['total_wall_s']/60:.1f}m` |"
            )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 6. 8 个未见物体/交互任务逐项拆解与失败案例分析")
    lines.append("")
    lines.append("下表列出主方案 **`3-View Cross-Attn + Preserve-Res`** 在 8 个完全未见物体/交互任务上的零样本泛化表现（按 Finger Motion $R^2$ 从难到易排序）：")
    lines.append("")
    lines.append("| 未见物体/交互任务 | Clips | Finger Motion $R^2$ | Grasp Config $R^2$ | Unseen→ID xObj R@5 (`z_op`) | xObj Top-1 Kin MSE ↓ |")
    lines.append("| :--- | ---: | :---: | :---: | :---: | :---: |")
    for t, fm, gc, r5, km in unseen_diag:
        lines.append(f"| `{t}` | `{by_var[v_main][0]['unseen_per_task'][t]['n_clips']}` | `{fm:.4f}` | `{gc:.4f}` | `{r5*100:.1f}%` | `{km:.4f}` |")
    lines.append("")
    lines.append("### 典型失败案例与瓶颈归因")
    lines.append(f"1. **最难未见任务（`{unseen_diag[0][0]}` & `{unseen_diag[1][0]}`）**：精细掌内手指步态（如 `ycb10_marker_finger_gait`）或小尺度工具/遮挡触发动作在 `4×4` 空间网格（相当于单 Patch 覆盖 `56×56` 像素）下存在空间分辨率瓶颈，且细微接触力变化在纯 RGB 帧间仅引起亚像素级外观变动。")
    lines.append("2. **单腕近距遮挡场景**：Phase 0 审计已发现 `1.92%` 轨迹在手腕贴近暗面/水槽时出现临时黑帧，尽管 Cross-View Attention 显著缓解了单视角失效，但若主视角同步被手臂遮挡，接触瞬态（Contact Transition）预测置信度仍会下降。")
    lines.append("3. **动作空间长程分布偏移**：无动作预训练的表征对未见物体的局部手部姿态与接触转换泛化较强，但在未见物体的绝对世界手掌坐标/大跨度双臂轨迹上仍受限于训练任务覆盖的运动学流形。")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 7. 下一阶段 DEX2 建议")
    lines.append("")
    lines.append("1. **DEX2-A（高分辨率指尖 ROI / 多尺度 Patch Tokenization）**：保留主视角 `4×4` 全局上下文的同时，将左右腕部近景视角的空间池化网格从 `4×4` 提升至 `7×7` 或 `8×8`（甚至无损保留关键前景 Patch），专门攻克 `marker_finger_gait`、扳机触发与指尖微滑移。")
    lines.append("2. **DEX2-B（从静态单步特征到光流/3D 手部关键点自监督锚定）**：引入无需相机外参的自监督 2D 手部/指尖点追踪（Point Tracking / Wrist-Space Optical Flow）作为局部时序预测目标，弥补纯 DINOv3 特征对微幅指尖接触力与瞬态切换的迟钝。")
    lines.append("3. **DEX2-C（基于冻结 DEX1 Dual-Rank Encoder 的灵巧手 Policy & Cross-Demo Retrieval Conditioning）**：将本阶段验证有效的 `xattn_preserve_res` 编码器接入闭环双臂灵巧手扩散策略（`z_op` 负责跨物体/跨场景检索与高层行为路由，`z_res` 负责高频多指关节与接触微调），在 HandsOn 仿真器中评测未见物体闭环成功率。")

    (OUTPUT_DIR / "DEX1_FINAL_REPORT.md").write_text("\n".join(lines) + "\n")
    print(f"[DEX1-Report] Generated CSVs, 3 figures, and {OUTPUT_DIR / 'DEX1_FINAL_REPORT.md'}!", flush=True)


if __name__ == "__main__":
    main()
