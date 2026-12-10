"""E35 Analysis, Figures & Final Report Generator (`exp/e35/REPORT.md`).

Reads all verified E35 Seed-42 artifacts:
  - Pretraining curves & Gradient Contribution Audits (`encoders/*/seed_42/{metrics,grad_audit}.json`)
  - 3-Dataset + `libero_unseen` Representation Evaluation (`repr_eval/repr_eval_summary_s42.json`)
  - Donor Necessity Audit (`donor_necessity/donor_necessity_summary_s42.json`)
  - Downstream 5% BC & Combination Closed-Loop (`policies/**`, `closed_loop/combination/**`)

Generates:
  - `outputs/figures/fig1_pretrain_and_grad_audit.png`
  - `outputs/figures/fig2_repr_comparison.png`
  - `outputs/figures/fig3_donor_necessity.png`
  - `outputs/figures/fig4_downstream_5pct.png`
  - `outputs/e35_summary.json`
  - `exp/e35/REPORT.md`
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
    E35_CLOSED_LOOP_DIR,
    E35_DONOR_DIR,
    E35_ENCODERS_DIR,
    E35_FIGURES_DIR,
    E35_OUTPUT_DIR,
    E35_POLICIES_DIR,
    E35_REPR_DIR,
    E35_ROOT,
    ensure_dirs,
)

COLOR_A = "#1f77b4"
COLOR_B = "#d62728"
COLOR_C = "#2ca02c"
COLOR_D = "#ff7f0e"


def _load_json(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text())


def _plot_fig1_pretrain_and_grad(m_a: Dict[str, Any], m_b: Dict[str, Any], g_a: Dict[str, Any], g_b: Dict[str, Any]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=150)

    def _hist_series(m: Dict[str, Any], fn):
        xs, ys = [], []
        for h in m["history"]:
            if h["step"] == 0:
                continue
            xs.append(h["step"])
            ys.append(fn(h))
        return np.array(xs), np.array(ys)

    # Panel 1: Donor Forward R^2 (mean across 3 datasets)
    ax = axes[0, 0]
    xa, ya = _hist_series(m_a, lambda h: h["val"]["mean_reuse_donor_dv_r2"])
    xb, yb = _hist_series(m_b, lambda h: h["val"]["mean_reuse_donor_dv_r2"])
    ax.plot(xa, ya, "o-", color=COLOR_A, lw=2.2, label="A: Multi-LAM + Reuse")
    ax.plot(xb, yb, "s-", color=COLOR_B, lw=2.2, label="B: Multi-Reuse-Dom (LAM-Free)")
    ax.axhline(0.0, color="gray", ls="--", lw=1)
    ax.set_title("Held-Out Cross-Demo Donor Forward R² (3-DS Mean)")
    ax.set_xlabel("Pretraining Step")
    ax.set_ylabel("Donor Forward dv R²")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    # Panel 2: Pooled Effective Rank & Anisotropy
    ax = axes[0, 1]
    xa, ea = _hist_series(m_a, lambda h: h["val"]["pooled_erank_op"])
    xb, eb = _hist_series(m_b, lambda h: h["val"]["pooled_erank_op"])
    _, aa = _hist_series(m_a, lambda h: h["val"]["pooled_aniso_op"])
    _, ab = _hist_series(m_b, lambda h: h["val"]["pooled_aniso_op"])
    ax.plot(xa, ea, "o-", color=COLOR_A, lw=2.2, label="A eRank (left)")
    ax.plot(xb, eb, "s-", color=COLOR_B, lw=2.2, label="B eRank (left)")
    ax.set_ylabel("Pooled z_op Effective Rank")
    ax.set_xlabel("Pretraining Step")
    ax.set_title("Collapse Dynamics: Effective Rank vs Anisotropy")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(xa, aa, "o--", color=COLOR_A, alpha=0.65, lw=1.6, label="A Aniso (right)")
    ax2.plot(xb, ab, "s--", color=COLOR_B, alpha=0.65, lw=1.6, label="B Aniso (right)")
    ax2.set_ylabel("Pooled Raw Anisotropy")
    ax2.set_ylim(0.0, 1.05)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="center right")

    # Panel 3: Encoder Gradient Norms (log scale)
    ax = axes[1, 0]
    sa = [a["step"] for a in g_a["audits"]]
    sb = [a["step"] for a in g_b["audits"]]
    ax.semilogy(sa, [a["grad_audit"]["encoder_grad_norms"]["lam"] for a in g_a["audits"]], "o-", color="#2b5c8f", lw=1.8, label="A: ||g_LAM||")
    ax.semilogy(sa, [a["grad_audit"]["encoder_grad_norms"]["reuse"] for a in g_a["audits"]], "^--", color="#4ea8de", lw=1.8, label="A: ||g_Reuse|| (0.25)")
    ax.semilogy(sa, [a["grad_audit"]["encoder_grad_norms"]["cvgeo"] for a in g_a["audits"]], "v:", color="#2ca02c", lw=1.6, label="A: ||g_CVGeo|| (0.25)")
    ax.semilogy(sb, [a["grad_audit"]["encoder_grad_norms"]["reuse"] for a in g_b["audits"]], "s-", color=COLOR_B, lw=2.2, label="B: ||g_Reuse|| (1.0)")
    ax.semilogy(sb, [a["grad_audit"]["encoder_grad_norms"]["cvgeo"] for a in g_b["audits"]], "D--", color=COLOR_D, lw=1.8, label="B: ||g_CVGeo|| (0.25)")
    ax.set_title("LocalBehaviorEncoder Gradient Norms (Log Scale)")
    ax.set_xlabel("Pretraining Step")
    ax.set_ylabel("L2 Gradient Norm (log)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    # Panel 4: Pairwise Gradient Cosine cos(g_Reuse, g_CVGeo)
    ax = axes[1, 1]
    ax.plot(sa, [a["grad_audit"]["pairwise_cosines"]["reuse_vs_cvgeo"] for a in g_a["audits"]], "o-", color=COLOR_A, lw=2.0, label="A: cos(g_Reuse, g_CVGeo)")
    ax.plot(sb, [a["grad_audit"]["pairwise_cosines"]["reuse_vs_cvgeo"] for a in g_b["audits"]], "s-", color=COLOR_B, lw=2.2, label="B: cos(g_Reuse, g_CVGeo)")
    ax.axhline(0.0, color="gray", ls="--", lw=1)
    ax.axvline(500, color="purple", ls=":", lw=1.2, label="Step 500: L_cycle + L_equiv ON")
    ax.set_title("Gradient Conflict: cos(g_Reuse, g_CVGeo)")
    ax.set_xlabel("Pretraining Step")
    ax.set_ylabel("Cosine Similarity")
    ax.set_ylim(-1.05, 0.35)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    plt.tight_layout()
    out_p = E35_FIGURES_DIR / "fig1_pretrain_and_grad_audit.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def _plot_fig2_repr(ra: Dict[str, Any], rb: Dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    # Panel 1: Action / 3D Obj Motion / Stage / Retrieval across all 4 benchmarks
    labels = [
        "Chain\nAct R²",
        "Chain\n3D Obj",
        "Chain\nCS-mAP",
        "Unseen\nAct R²",
        "Unseen\n3D Obj",
        "Combo\nS5 R²",
        "Combo\n3D Obj",
        "RLB\nS5 Test",
        "RLB\n12→6",
        "RLB\n3D Flow",
    ]
    va = [
        ra["chain_val_v100"]["probes_full"]["action_probe"]["disjoint_split_r2_all"],
        ra["chain_val_v100"]["probes_zop"]["obj_motion_probe"]["r2_all_12d"],
        ra["chain_val_v100"]["retrieval"]["retrieval"]["cross_scene"]["mAP_pct"] / 100.0,
        ra["libero_unseen"]["probes_zop"]["action_probe"]["disjoint_split_r2_all"],
        ra["libero_unseen"]["probes_zop"]["obj_motion_probe"]["r2_all_12d"],
        ra["combination"]["e30_probes"]["unseen_combo_10"]["probe_s5_full"]["all"],
        ra["combination"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"],
        ra["rlbench"]["e30_probes"]["s5_test_velocity_probe_full"]["all"],
        ra["rlbench"]["e30_probes"]["s5_heldout_6tasks_velocity_probe"]["all"],
        ra["rlbench"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"],
    ]
    vb = [
        rb["chain_val_v100"]["probes_full"]["action_probe"]["disjoint_split_r2_all"],
        rb["chain_val_v100"]["probes_zop"]["obj_motion_probe"]["r2_all_12d"],
        rb["chain_val_v100"]["retrieval"]["retrieval"]["cross_scene"]["mAP_pct"] / 100.0,
        rb["libero_unseen"]["probes_zop"]["action_probe"]["disjoint_split_r2_all"],
        rb["libero_unseen"]["probes_zop"]["obj_motion_probe"]["r2_all_12d"],
        max(-0.25, rb["combination"]["e30_probes"]["unseen_combo_10"]["probe_s5_full"]["all"]),
        rb["combination"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"],
        rb["rlbench"]["e30_probes"]["s5_test_velocity_probe_full"]["all"],
        rb["rlbench"]["e30_probes"]["s5_heldout_6tasks_velocity_probe"]["all"],
        rb["rlbench"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    ax = axes[0]
    ax.bar(x - w / 2, va, w, color=COLOR_A, label="A: Multi-LAM + Reuse")
    ax.bar(x + w / 2, vb, w, color=COLOR_B, label="B: Multi-Reuse-Dom (LAM-Free)")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Score (R² or mAP / 100)")
    ax.set_title("Representation Probes Across 4 Benchmarks (Combo B clipped at -0.25, true -0.66)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel 2: Cross-Dataset Raw dz R@1 (6 directed pairs)
    pairs = [
        ("chain_to_combination", "Ch→Co"),
        ("combination_to_chain", "Co→Ch"),
        ("chain_to_rlbench", "Ch→RLB"),
        ("rlbench_to_chain", "RLB→Ch"),
        ("combination_to_rlbench", "Co→RLB"),
        ("rlbench_to_combination", "RLB→Co"),
    ]
    ax = axes[1]
    xp = np.arange(len(pairs))
    pa = [ra["cross_dataset"]["cross_dataset_retrieval"][k]["vertical_dz_sign_r1_pct"] for k, _ in pairs]
    pb = [rb["cross_dataset"]["cross_dataset_retrieval"][k]["vertical_dz_sign_r1_pct"] for k, _ in pairs]
    pr = [ra["cross_dataset"]["cross_dataset_retrieval"][k]["vertical_dz_sign_random_pct"] for k, _ in pairs]
    ax.bar(xp - w / 2, pa, w, color=COLOR_A, label="A: Multi-LAM + Reuse (Raw z_op)")
    ax.bar(xp + w / 2, pb, w, color=COLOR_B, label="B: Multi-Reuse-Dom (Raw z_op)")
    ax.plot(xp, pr, "k--", lw=1.3, label="Random Chance")
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, lbl in pairs], fontsize=9)
    ax.set_ylabel("Vertical dz Direction R@1 (%)")
    ax.set_ylim(0, 102)
    ax.set_title("Raw Cross-Dataset Motion Alignment (No Global Mean Centering)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    plt.tight_layout()
    out_p = E35_FIGURES_DIR / "fig2_repr_comparison.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def _plot_fig3_donor_necessity(da: Dict[str, Any], db: Dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    conds = [
        ("self_reference", "Self\n(ref)"),
        ("normal_donor_soft", "Normal\nSoft-16"),
        ("normal_donor_top1", "Normal\nTop-1"),
        ("anti_scene_donor_soft", "Anti-Scene\nSoft-16"),
        ("shuffled_donor", "Shuffled\nDonor"),
        ("null_mean_donor", "Null\nMean"),
        ("null_zero_donor", "Null\nZero"),
    ]
    x = np.arange(len(conds))
    w = 0.25

    for ax, tag, d_obj in [
        (axes[0], "A: Multi-LAM + Reuse (Genuine Donor Dependence)", da),
        (axes[1], "B: Multi-Reuse-Dom LAM-Free (Collapsed, NullZero clipped)", db),
    ]:
        for idx, (ds, col) in enumerate([("chain", COLOR_A), ("combination", COLOR_C), ("rlbench", COLOR_D)]):
            vals = [max(-1.0, d_obj["per_dataset"][ds]["conditions"][ck]["dv_r2"]) for ck, _ in conds]
            ax.bar(x + (idx - 1) * w, vals, w, color=col, label=ds.capitalize())
        ax.axhline(0.0, color="black", lw=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in conds], fontsize=8.5)
        ax.set_ylabel("Forward State-Change Prediction R²")
        ax.set_title(tag)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)

    plt.tight_layout()
    out_p = E35_FIGURES_DIR / "fig3_donor_necessity.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def _plot_fig4_downstream(
    combo_a: Dict[str, Any],
    combo_b: Dict[str, Any],
    rlb_eval: Dict[str, Any],
    chain_a: Dict[str, Any],
    chain_b: Dict[str, Any],
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=150)

    # Panel 1: Offline 5% BC MSE10 across all 3 benchmarks
    benches = ["Combination\n(Val MSE10 ↓)", "RLBench-18\n(Test MSE10 ↓)", "Goal Chain\n(Val MSE10 ↓)"]
    ma = [
        combo_a["best_val_cross_mse10"],
        rlb_eval["A_multi_lam_reuse_s42"]["test"]["ddim"]["cross"]["action10_mse"],
        chain_a["best_val_cross_mse10"],
    ]
    mb = [
        combo_b["best_val_cross_mse10"],
        rlb_eval["B_multi_reuse_dom_s42"]["test"]["ddim"]["cross"]["action10_mse"],
        chain_b["best_val_cross_mse10"],
    ]
    x = np.arange(len(benches))
    w = 0.34
    ax = axes[0]
    b1 = ax.bar(x - w / 2, ma, w, color=COLOR_A, label="A: Multi-LAM + Reuse")
    b2 = ax.bar(x + w / 2, mb, w, color=COLOR_B, label="B: Multi-Reuse-Dom (LAM-Free)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.0007, f"{h:.4f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(benches, fontsize=9)
    ax.set_ylabel("DDIM Cross-Demo Action MSE10 (lower is better)")
    ax.set_title("Frozen-Encoder 5% Offline BC Error (Unmodified X_Res_Vis)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel 2: Demo Conditioning Fidelity (Wrong-Demo Ratio)
    ax = axes[1]
    wa = [
        combo_a["best_val"]["wrong_demo_ratio"],
        rlb_eval["A_multi_lam_reuse_s42"]["test"]["wrong_demo_ratio"],
        chain_a["best_val"]["wrong_demo_ratio"],
    ]
    wb = [
        combo_b["best_val"]["wrong_demo_ratio"],
        rlb_eval["B_multi_reuse_dom_s42"]["test"]["wrong_demo_ratio"],
        chain_b["best_val"]["wrong_demo_ratio"],
    ]
    b1 = ax.bar(x - w / 2, wa, w, color=COLOR_A, label="A: Multi-LAM + Reuse")
    b2 = ax.bar(x + w / 2, wb, w, color=COLOR_B, label="B: Multi-Reuse-Dom (LAM-Free)")
    ax.axhline(1.0, color="black", ls="--", lw=1.1, label="1.0x = Zero Demo Sensitivity")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.04, f"{h:.2f}x", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["Combination\n(Val)", "RLBench-18\n(Test)", "Goal Chain\n(Val)"], fontsize=9)
    ax.set_ylabel("Wrong-Demo MSE Ratio (higher = stronger demo use)")
    ax.set_title("Downstream Policy Demo Conditioning Fidelity (5% X_Res_Vis)")
    ax.set_ylim(0, max(wa) + 0.45)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    plt.tight_layout()
    out_p = E35_FIGURES_DIR / "fig4_downstream_5pct.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def build_report() -> Path:
    ensure_dirs()
    m_a = _load_json(E35_ENCODERS_DIR / "A_multi_lam_reuse" / "seed_42" / "metrics.json")
    m_b = _load_json(E35_ENCODERS_DIR / "B_multi_reuse_dom" / "seed_42" / "metrics.json")
    g_a = _load_json(E35_ENCODERS_DIR / "A_multi_lam_reuse" / "seed_42" / "grad_audit.json")
    g_b = _load_json(E35_ENCODERS_DIR / "B_multi_reuse_dom" / "seed_42" / "grad_audit.json")
    repr_all = _load_json(E35_REPR_DIR / "repr_eval_summary_s42.json")
    ra = repr_all["A_multi_lam_reuse_s42"]
    rb = repr_all["B_multi_reuse_dom_s42"]
    donor_all = _load_json(E35_DONOR_DIR / "donor_necessity_summary_s42.json")
    da = donor_all["A_multi_lam_reuse_s42"]
    db = donor_all["B_multi_reuse_dom_s42"]

    combo_a = _load_json(E35_POLICIES_DIR / "combination" / "A_multi_lam_reuse" / "seed_42" / "metrics.json")
    combo_b = _load_json(E35_POLICIES_DIR / "combination" / "B_multi_reuse_dom" / "seed_42" / "metrics.json")
    rlb_eval = _load_json(E35_POLICIES_DIR / "rlbench" / "rlbench_bc_eval_summary_s42.json")
    chain_a = _load_json(E35_POLICIES_DIR / "chain" / "A_multi_lam_reuse" / "seed_42" / "metrics.json")
    chain_b = _load_json(E35_POLICIES_DIR / "chain" / "B_multi_reuse_dom" / "seed_42" / "metrics.json")

    cl_dir_a = E35_CLOSED_LOOP_DIR / "combination" / "A_multi_lam_reuse" / "seed_42"
    cl_a: Dict[str, Any] = {}
    for proto in ("default", "shifted", "counterfactual", "no_demo"):
        p = cl_dir_a / proto / "test_summary.json"
        if p.is_file():
            cl_a[proto] = _load_json(p)

    # Generate all 4 figures
    _plot_fig1_pretrain_and_grad(m_a, m_b, g_a, g_b)
    _plot_fig2_repr(ra, rb)
    _plot_fig3_donor_necessity(da, db)
    _plot_fig4_downstream(combo_a, combo_b, rlb_eval, chain_a, chain_b)

    summary = {
        "experiment": "E35_Multi_Dataset_LAM_Free_Reuse",
        "seed": 42,
        "init_sha256_match": (
            m_a["config"]["enc_init_sha256"] == m_b["config"]["enc_init_sha256"]
            and m_a["config"]["reuse_init_sha256"] == m_b["config"]["reuse_init_sha256"]
        ),
        "enc_init_sha256": m_a["config"]["enc_init_sha256"],
        "reuse_init_sha256": m_a["config"]["reuse_init_sha256"],
        "verdict": "NEGATIVE_FOR_LAM_FREE_BOOTSTRAP_COLLAPSE",
        "three_seed_triggered": False,
        "downstream": {
            "combination_bc": {
                "A_val_mse10": combo_a["best_val_cross_mse10"],
                "B_val_mse10": combo_b["best_val_cross_mse10"],
                "A_wrong_ratio": combo_a["best_val"]["wrong_demo_ratio"],
                "B_wrong_ratio": combo_b["best_val"]["wrong_demo_ratio"],
                "A_nodemo_ratio": combo_a["best_val"]["no_demo_ratio"],
                "B_nodemo_ratio": combo_b["best_val"]["no_demo_ratio"],
            },
            "combination_closed_loop_A": {
                k: {
                    "sr_pct": round(100.0 * v["success_rate"], 2),
                    "n_success": v["successes"],
                    "n_trials": v["trials"],
                }
                for k, v in cl_a.items()
            },
            "rlbench_bc": {
                "A_test_mse10": rlb_eval["A_multi_lam_reuse_s42"]["test"]["ddim"]["cross"]["action10_mse"],
                "B_test_mse10": rlb_eval["B_multi_reuse_dom_s42"]["test"]["ddim"]["cross"]["action10_mse"],
                "A_test_wrong_ratio": rlb_eval["A_multi_lam_reuse_s42"]["test"]["wrong_demo_ratio"],
                "B_test_wrong_ratio": rlb_eval["B_multi_reuse_dom_s42"]["test"]["wrong_demo_ratio"],
            },
            "chain_bc": {
                "A_val_mse10": chain_a["best_val_cross_mse10"],
                "A_steps": chain_a["history"][-1]["global_step"],
                "B_val_mse10_stopped_early": chain_b["best_val_cross_mse10"],
                "B_steps_at_stop": chain_b["history"][-1]["global_step"],
                "A_wrong_ratio": chain_a["best_val"]["wrong_demo_ratio"],
                "B_wrong_ratio": chain_b["best_val"]["wrong_demo_ratio"],
            },
        },
    }
    atomic_write_json(summary, E35_OUTPUT_DIR / "e35_summary.json")

    # Build REPORT.md
    lines: List[str] = []
    lines.append("# E35 — Multi-Dataset LAM-Free Reuse\n")
    lines.append(
        "> **核心问题**：*Can Cross-Demonstration Reuse independently learn transferable behavioral "
        "representations from heterogeneous unlabeled robot videos, without single-video predictive supervision?*\n"
    )
    lines.append(
        "> **最终结论（清晰否定 + 完整机理定位）**：**No（在从随机初始化出发、完全移除单视频 LAM 自监督的条件下，现有 Cross-Demonstration Reuse 无法独立学出可迁移的行为表征）**。"
        "Group B (`Multi-Reuse-Dominant`, `0.25 L_CVGeo + 1.0 L_reuse`, 零 `L_LAM` / 零 `l_self`) 在训练早期即发生严重的 **Bootstrap / Rank-1 表征坍缩**（Pooled `eRank: 93.61 → 2.49`, `Anisotropy: 0.206 → 0.886`），"
        "在全部 4 个基准的表征探针、Donor Necessity 审计与下游 5% 策略上全面大幅劣于 Group A (`Multi-LAM + Reuse`)。"
        "按执行纪律，因 B 明显劣于 A，**停止且不补充 Seed 101 / 202**（并在 B 的离线 BC 明确呈现 `Wrong-Demo ≈ 1.00x` 无效条件信号后提前中止 B 的剩余 Chain BC 与 Combination 闭环评测以节约算力）。\n"
    )

    lines.append("## 执行摘要（Executive Summary）\n")
    lines.append(
        f"- **严格单变量控制核验**：两组使用**比特级一致的随机初始化**（Seed 42，SHA-256 `local_encoder={m_a['config']['enc_init_sha256']}`、`reuse_module={m_a['config']['reuse_init_sha256']}`）、"
        "完全相同的三数据集无标签平衡数据流（`86 Chain + 86 Combination + 84 RLBench`，21,885 条纯 RGB 视频，零 Action / Task ID / Language / Depth）、"
        "相同 Donor Pool（允许跨数据集 Donor）、相同 42.55M `LocalBehaviorEncoder`（`4×768` Tokens，保留 Compact Manifold、`op_dim=384` Op/Res Split 与 CV-Geo，**不使用 Global Mean Centering**）、"
        "相同 AdamW 优化器与 `32,184` 步预训练预算（GPU 1 `NVIDIA RTX A6000`）。"
    )
    lines.append(
        "- **核心负面结果与机理发现（Group B 坍缩链条）**：\n"
        "  1. **鸡生蛋启动瓶颈（Bootstrap Problem）**：无 LAM 自监督时，随机初始化的 `z_op` 不含运动动态信息，跨视频路由 `W` 选出的是无关 Donor，导致前向预测器 `F(v0, z_tilde)` 迅速退化为静态场景捷径（仅凭 `v0` 预测，停在 `dv_R² ≈ 0.38–0.42`）。\n"
        "  2. **`L_cycle` 常数坍缩捷径与 Reuse–CV-Geo 梯度剧烈对抗**：Step 500 开启 `L_cycle = 1 - cos(enc(v_cf), z_donor)` 与 `L_equiv` 后，将所有视频压成同一常数向量可令 `L_cycle → 0`（step 4,023 时仅 `0.036`）；这与要求潜空间保留光流位移结构的 `L_CVGeo` 产生正面梯度冲突（step 2,000 时 **`cos(g_Reuse, g_CVGeo) = -0.973`**，step 24,138 达 **`-0.993`**）。\n"
        "  3. **秩 1 坍缩引发梯度爆炸**：因 `λ_reuse=1.0` 压倒 `λ_CVGeo=0.25`，编码器在 step 4,023 前即坍缩至 `eRank = 1.03, Aniso = 0.978`；此后位移归一化与 VICReg 方差项分母趋零，导致编码器梯度范数从 `0.15` 飙升至 **`10⁴–10⁵`**，彻底破坏前向预测器与表征几何。"
    )
    lines.append(
        "- **核心正面副发现（Group A 从零多数据集联合训练 + 无 Global Mean Centering）**：\n"
        "  - 即使**完全从随机初始化起步**（不加载 E29 Chain 预训练权重）且**不使用 Global Mean Centering**，Group A (`1.0 LAM + 0.25 CV-Geo + 0.25 Reuse`) 依然全面收敛并取得极强跨数据集性能：\n"
        f"    - **Combination 5% 闭环 SR（主要下游指标）**：Val MSE10 **`{combo_a['best_val_cross_mse10']:.5f}`**（甚至略优于带 E29 暖启动的 E34 `0.02730`），"
        f"闭环 Default **`{100*cl_a['default']['success_rate']:.2f}%`** (`{cl_a['default']['successes']}/500`)、Shifted **`{100*cl_a['shifted']['success_rate']:.2f}%`** (`{cl_a['shifted']['successes']}/500`)、CF **`{100*cl_a['counterfactual']['success_rate']:.2f}%`**、No-Demo **`{100*cl_a['no_demo']['success_rate']:.2f}%`**。\n"
        "    - **消除 E34 全局中心化带来的三顶点单纯形域分离**：原始未去均值 `z_op` 的跨仿真器垂直运动对齐（`dz` R@1）直接达到 **`Chain→RLB 82.4%`**、**`Combo→RLB 84.3%`**（E34 原始空间仅 `45.3% / 54.2%`），且零样本 `libero_unseen` 3D 物体运动 R² 达 **`0.6760`**（高于 E34 `0.6397`）。\n"
        "    - **RLBench-18 5% Test BC**：MSE10 **`0.01698`**（优于 E34 `0.01792`），Wrong-Demo Ratio **`2.07x`**。"
    )

    lines.append("\n---\n")
    lines.append("## 1. 实验设置与严格控制核验\n")
    lines.append("| 控制维度 | Group A (`A_multi_lam_reuse`) | Group B (`B_multi_reuse_dom`, LAM-Free) |")
    lines.append("| :--- | :---: | :---: |")
    lines.append("| **目标函数** | `L_LAM + 0.25 L_CVGeo + 0.25 L_reuse` | `0.25 L_CVGeo + 1.0 L_reuse`（零 `L_LAM`，零 `l_self`） |")
    lines.append("| **单视频未来预测监督** | 开启（`l_dv + 0.65 l_bot + 0.25*0.5 l_self`） | **完全移除（`0.0`，单元测试确认 LAM 头部梯度严格为 `None`）** |")
    lines.append("| **非预测结构正则** | Compact Manifold + Op/Res (`l_vic`, `0.015 z_res²`, `0.003 z_op²`) | 相同（`l_vic` + `0.015 z_res²` + `0.003 z_op²`，梯度占比 `<1%`） |")
    lines.append("| **Global Mean Centering** | 关闭（`λ_mean = 0`） | 关闭（`λ_mean = 0`） |")
    lines.append(f"| **随机初始化指纹 (Seed 42)** | `enc={m_a['config']['enc_init_sha256']}`, `reu={m_a['config']['reuse_init_sha256']}` | **完全一致** (`enc={m_b['config']['enc_init_sha256']}`, `reu={m_b['config']['reuse_init_sha256']}`) |")
    lines.append("| **数据与平衡采样** | Chain 13,995 + Combo 6,090 + RLB 1,800；`86/86/84` | 完全一致的随机采样流（`seed+3500`） |")
    lines.append("| **训练预算与优化器** | `32,184` steps，AdamW `lr=2e-4`，5% Cosine，EMA `0.999` | 完全一致 |")
    lines.append("| **监督禁令核查** | 零 Action / Task ID / Language / Depth | 零 Action / Task ID / Language / Depth |")

    lines.append("\n---\n")
    lines.append("## 2. 预训练动态与 Reuse / CV-Geo 实际梯度贡献审计\n")
    lines.append("![Pretraining Dynamics and Gradient Audit](outputs/figures/fig1_pretrain_and_grad_audit.png)\n")

    lines.append("### 2.1 `LocalBehaviorEncoder` 梯度贡献对比（Norm / 投影占比 `dot(g_k, g_tot)/||g_tot||²` / 梯度余弦）\n")
    lines.append("| Step | A `||g_LAM||` / `||g_CVG||` / `||g_Reu||` | A `proj%` (LAM / CVG / Reu) | A `cos(Reu,CVG)` | B `||g_CVG||` / `||g_Reu||` / `||g_cReg||` | B `norm%` (CVG / Reu) | B `proj%` (CVG / Reu) | B `cos(Reu,CVG)` |")
    lines.append("| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    ga_map = {a["step"]: a["grad_audit"] for a in g_a["audits"]}
    gb_map = {a["step"]: a["grad_audit"] for a in g_b["audits"]}
    for st in sorted(set(ga_map.keys()) | set(gb_map.keys())):
        a = ga_map[st]
        b = gb_map[st]
        an, ap, ac = a["encoder_grad_norms"], a["proj_share_pct"], a["pairwise_cosines"]
        bn, bns, bp, bc = b["encoder_grad_norms"], b["norm_share_pct"], b["proj_share_pct"], b["pairwise_cosines"]
        lines.append(
            f"| `{st:,}` | `{an['lam']:.3f} / {an['cvgeo']:.3f} / {an['reuse']:.3f}` | "
            f"`{ap['lam']:.1f}% / {ap['cvgeo']:.1f}% / {ap['reuse']:.1f}%` | `{ac['reuse_vs_cvgeo']:+.3f}` | "
            f"`{bn['cvgeo']:.3f} / {bn['reuse']:.3f} / {bn['compact_reg']:.3f}` | "
            f"`{bns['cvgeo']:.1f}% / {bns['reuse']:.1f}%` | "
            f"`{bp['cvgeo']:+.1f}% / {bp['reuse']:+.1f}%` | **`{bc['reuse_vs_cvgeo']:+.3f}`** |"
        )

    lines.append("\n### 2.2 梯度审计核心解读\n")
    lines.append(
        "1. **Group A 中 LAM 承担了前期 75%–82% 的有效梯度主轴**：在 step `2,000–24,138` 间，LAM 提供稳定的高秩视频动力学基础（`||g_LAM|| ≈ 0.015–0.040`，`proj% = 74.6%–82.4%`），"
        "Reuse（`proj% = 10%–34%`）与 CV-Geo（`proj% = 2%–21%`）在 LAM 锚定好的良态流形上塑形跨视频复用与跨视角几何，整体梯度范数始终保持在 `O(10⁻²)` 级稳定收敛。\n"
        "2. **Group B 中 Reuse 虽占据 50%–99% 梯度主导权，但由 `L_cycle + L_equiv` 主导了坍缩式对抗**：\n"
        "   - Step 100（`L_cycle` 关闭）：`reuse_balvic` 占 `90.6%` 投影份额，跨视频预测 `reuse_pred` 仅占 `8.9%`（随机路由下缺乏可学习的跨视频信号）。\n"
        "   - Step 2,000（`L_cycle` 开启后）：`reuse_cyceq` 梯度暴涨（`||g_cyceq|| = 0.182` vs `||g_pred|| = 0.008`），并与 `L_CVGeo`（`||g_cvgeo|| = 0.319`）形成近乎完全反向对抗（**`cos(g_Reuse, g_CVGeo) = -0.973`**），双方在总梯度上相互抵消（`proj%: CVG +240.9% vs Reu -141.7%`）。\n"
        "   - Step 4,023–32,184：`z_op` 彻底坍缩至近秩 1（`eRank: 1.03 → 2.1`, `Aniso: 0.978 → 1.000 → 0.885`），导致归一化位移与方差项分母趋零，梯度爆炸至 **`10⁴–10⁵`**（step 24,138 `||g_Reuse|| = 368,859`, `||g_CVGeo|| = 322,235`, `cos = -0.993`），依靠 `grad_clip=0.5` 勉强保持数值有限但表征完全失效。\n"
        "   - 同时证实非预测的 Op/Res 正则 `compact_reg` 并非罪魁：其投影贡献在全周期绝大部分步骤仅 `0.1%–0.9%`。"
    )

    lines.append("\n### 2.3 预训练验证轨迹（每 4,023 步 EMA）\n")
    lines.append("| Step | A Donor `dv_R²` (Ch/Co/RL) | A `eRank` / `Aniso` | A `xDS%` | B Donor `dv_R²` (Ch/Co/RL) | B `eRank` / `Aniso` | B `xDS%` |")
    lines.append("| ---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for ha, hb in zip(m_a["history"], m_b["history"]):
        st = ha["step"]
        va, vb = ha["val"], hb["val"]
        lines.append(
            f"| `{st:,}` | `{va['per_dataset']['chain']['reuse_donor_dv_r2']:.3f} / {va['per_dataset']['combination']['reuse_donor_dv_r2']:.3f} / {va['per_dataset']['rlbench']['reuse_donor_dv_r2']:.3f}` | "
            f"`{va['pooled_erank_op']:.1f} / {va['pooled_aniso_op']:.4f}` | `{100*va['cross_dataset_donor_frac']:.1f}%` | "
            f"`{vb['per_dataset']['chain']['reuse_donor_dv_r2']:.3f} / {vb['per_dataset']['combination']['reuse_donor_dv_r2']:.3f} / {vb['per_dataset']['rlbench']['reuse_donor_dv_r2']:.3f}` | "
            f"`{vb['pooled_erank_op']:.1f} / {vb['pooled_aniso_op']:.4f}` | `{100*vb['cross_dataset_donor_frac']:.1f}%` |"
        )

    lines.append("\n---\n")
    lines.append("## 3. 核心评测 I：三数据集 + 零样本未见域表征（Representation）\n")
    lines.append("![Representation Comparison](outputs/figures/fig2_repr_comparison.png)\n")

    lines.append("### 3.1 综合表征探针、检索与几何指标（Seed 42 `last_ema.pt`）\n")
    lines.append("| Benchmark & 指标 | Group A (`Multi-LAM + Reuse`) | Group B (`Multi-Reuse-Dom`, LAM-Free) | Δ (`B − A`) |")
    lines.append("| :--- | :---: | :---: | :---: |")
    rows_repr = [
        ("Chain `val_v100`: Action Probe R² (full)", ra["chain_val_v100"]["probes_full"]["action_probe"]["disjoint_split_r2_all"], rb["chain_val_v100"]["probes_full"]["action_probe"]["disjoint_split_r2_all"], False),
        ("Chain `val_v100`: Action Probe R² (`z_op`)", ra["chain_val_v100"]["probes_zop"]["action_probe"]["disjoint_split_r2_all"], rb["chain_val_v100"]["probes_zop"]["action_probe"]["disjoint_split_r2_all"], False),
        ("Chain `val_v100`: 3D Object Motion R² (12D)", ra["chain_val_v100"]["probes_zop"]["obj_motion_probe"]["r2_all_12d"], rb["chain_val_v100"]["probes_zop"]["obj_motion_probe"]["r2_all_12d"], False),
        ("Chain `val_v100`: Manip Stage Macro-F1", ra["chain_val_v100"]["probes_zop"]["manip_stage_probe"]["macro_f1_pct"], rb["chain_val_v100"]["probes_zop"]["manip_stage_probe"]["macro_f1_pct"], True),
        ("Chain `val_v100`: Contact State Macro-F1", ra["chain_val_v100"]["probes_zop"]["contact_state_probe"]["macro_f1_pct"], rb["chain_val_v100"]["probes_zop"]["contact_state_probe"]["macro_f1_pct"], True),
        ("Chain `val_v100`: Cross-Scene Retrieval mAP", ra["chain_val_v100"]["retrieval"]["retrieval"]["cross_scene"]["mAP_pct"], rb["chain_val_v100"]["retrieval"]["retrieval"]["cross_scene"]["mAP_pct"], True),
        ("Chain `val_v100`: Cross-Object Retrieval mAP", ra["chain_val_v100"]["retrieval"]["retrieval"]["cross_object"]["mAP_pct"], rb["chain_val_v100"]["retrieval"]["retrieval"]["cross_object"]["mAP_pct"], True),
        ("Zero-Shot `libero_unseen`: Action Probe R² (`z_op`)", ra["libero_unseen"]["probes_zop"]["action_probe"]["disjoint_split_r2_all"], rb["libero_unseen"]["probes_zop"]["action_probe"]["disjoint_split_r2_all"], False),
        ("Zero-Shot `libero_unseen`: 3D Object Motion R²", ra["libero_unseen"]["probes_zop"]["obj_motion_probe"]["r2_all_12d"], rb["libero_unseen"]["probes_zop"]["obj_motion_probe"]["r2_all_12d"], False),
        ("Zero-Shot `libero_unseen`: Manip Stage Macro-F1", ra["libero_unseen"]["probes_zop"]["manip_stage_probe"]["macro_f1_pct"], rb["libero_unseen"]["probes_zop"]["manip_stage_probe"]["macro_f1_pct"], True),
        ("Zero-Shot `libero_unseen`: Contact State Macro-F1", ra["libero_unseen"]["probes_zop"]["contact_state_probe"]["macro_f1_pct"], rb["libero_unseen"]["probes_zop"]["contact_state_probe"]["macro_f1_pct"], True),
        ("Zero-Shot `libero_unseen`: Cross-Scene / Cross-Obj mAP", ra["libero_unseen"]["retrieval"]["retrieval"]["cross_scene"]["mAP_pct"], rb["libero_unseen"]["retrieval"]["retrieval"]["cross_scene"]["mAP_pct"], True),
        ("Combination Unseen-10: S5 Action Probe R² (full)", ra["combination"]["e30_probes"]["unseen_combo_10"]["probe_s5_full"]["all"], rb["combination"]["e30_probes"]["unseen_combo_10"]["probe_s5_full"]["all"], False),
        ("Combination Unseen-10: S5 Action Probe R² (`z_op`)", ra["combination"]["e30_probes"]["unseen_combo_10"]["probe_s5_zop"]["all"], rb["combination"]["e30_probes"]["unseen_combo_10"]["probe_s5_zop"]["all"], False),
        ("Combination Unseen-10: 3D Object Motion R² (`z_op`)", ra["combination"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"], rb["combination"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"], False),
        ("Combination Unseen-10: Manip Stage Macro-F1", ra["combination"]["extended_3d_stage_retrieval"]["manip_stage_macro_f1_pct"], rb["combination"]["extended_3d_stage_retrieval"]["manip_stage_macro_f1_pct"], True),
        ("Combination Unseen-10: Contact State Macro-F1", ra["combination"]["extended_3d_stage_retrieval"]["contact_state_macro_f1_pct"], rb["combination"]["extended_3d_stage_retrieval"]["contact_state_macro_f1_pct"], True),
        ("Combination Unseen-10: Cross-Obj/Task Stage R@1", ra["combination"]["extended_3d_stage_retrieval"]["retrieval_cross_obj_task_stage_r1_pct"], rb["combination"]["extended_3d_stage_retrieval"]["retrieval_cross_obj_task_stage_r1_pct"], True),
        ("RLBench-18: S5 Test Velocity Probe R² (full)", ra["rlbench"]["e30_probes"]["s5_test_velocity_probe_full"]["all"], rb["rlbench"]["e30_probes"]["s5_test_velocity_probe_full"]["all"], False),
        ("RLBench-18: 12→6 Held-Out Unseen Task Probe R²", ra["rlbench"]["e30_probes"]["s5_heldout_6tasks_velocity_probe"]["all"], rb["rlbench"]["e30_probes"]["s5_heldout_6tasks_velocity_probe"]["all"], False),
        ("RLBench-18: 3D RGB-D Scene Flow R² (`z_op`)", ra["rlbench"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"], rb["rlbench"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"], False),
        ("RLBench-18: Manip Stage Macro-F1", ra["rlbench"]["extended_3d_stage_retrieval"]["manip_stage_macro_f1_pct"], rb["rlbench"]["extended_3d_stage_retrieval"]["manip_stage_macro_f1_pct"], True),
        ("RLBench-18: Cross-Task Stage R@1", ra["rlbench"]["extended_3d_stage_retrieval"]["retrieval_cross_obj_task_stage_r1_pct"], rb["rlbench"]["extended_3d_stage_retrieval"]["retrieval_cross_obj_task_stage_r1_pct"], True),
    ]
    for label, a_v, b_v, is_pct in rows_repr:
        if is_pct:
            lines.append(f"| {label} | **`{a_v:.2f}%`** | `{b_v:.2f}%` | `{b_v - a_v:+.2f} pp` |")
        else:
            lines.append(f"| {label} | **`{a_v:.4f}`** | `{b_v:.4f}` | `{b_v - a_v:+.4f}` |")

    lines.append("\n### 3.2 几何结构（Effective Rank / Anisotropy）、Dataset Identity Probe 与跨数据集检索\n")
    lines.append("| 几何 / 域混淆指标 (`z_op` 1536D) | Group A (`Multi-LAM + Reuse`) | Group B (`Multi-Reuse-Dom`, LAM-Free) |")
    lines.append("| :--- | :---: | :---: |")
    lines.append(f"| Chain `val_v100` (eRank / Aniso / `z_res` 能量比) | **`{ra['chain_val_v100']['geometry_simple']['effective_rank']} / {ra['chain_val_v100']['geometry_simple']['anisotropy_raw']:.4f} / {100*ra['chain_val_v100']['geometry_simple']['z_res_energy_ratio']:.1f}%`** | `{rb['chain_val_v100']['geometry_simple']['effective_rank']} / {rb['chain_val_v100']['geometry_simple']['anisotropy_raw']:.4f} / {100*rb['chain_val_v100']['geometry_simple']['z_res_energy_ratio']:.1f}%` |")
    lines.append(f"| Combination Unseen-10 (eRank / Aniso) | **`{ra['combination']['geometry_zop']['effective_rank']} / {ra['combination']['geometry_zop']['anisotropy_raw']:.4f}`** | `{rb['combination']['geometry_zop']['effective_rank']} / {rb['combination']['geometry_zop']['anisotropy_raw']:.4f}` |")
    lines.append(f"| RLBench Val+Test (eRank / Aniso) | **`{ra['rlbench']['geometry_zop']['effective_rank']} / {ra['rlbench']['geometry_zop']['anisotropy_raw']:.4f}`** | `{rb['rlbench']['geometry_zop']['effective_rank']} / {rb['rlbench']['geometry_zop']['anisotropy_raw']:.4f}` |")
    lines.append(f"| **Pooled 3-Dataset** (eRank / Aniso / Unif-raw) | **`{ra['cross_dataset']['pooled_geometry_zop']['effective_rank']} / {ra['cross_dataset']['pooled_geometry_zop']['anisotropy_raw']:.4f} / {ra['cross_dataset']['pooled_geometry_zop']['uniformity_raw']:.3f}`** | `{rb['cross_dataset']['pooled_geometry_zop']['effective_rank']} / {rb['cross_dataset']['pooled_geometry_zop']['anisotropy_raw']:.4f} / {rb['cross_dataset']['pooled_geometry_zop']['uniformity_raw']:.3f}` |")
    lines.append(f"| **Dataset Identity Probe (3-Way `z_op` / `z_full` / CLIP `v0`)** | `{ra['cross_dataset']['dataset_identity_probe_3way']['z_op_acc_pct']:.2f}% / {ra['cross_dataset']['dataset_identity_probe_3way']['z_full_acc_pct']:.2f}% / {ra['cross_dataset']['dataset_identity_probe_3way']['clip_v0_acc_pct']:.2f}%` | `{rb['cross_dataset']['dataset_identity_probe_3way']['z_op_acc_pct']:.2f}% / {rb['cross_dataset']['dataset_identity_probe_3way']['z_full_acc_pct']:.2f}% / {rb['cross_dataset']['dataset_identity_probe_3way']['clip_v0_acc_pct']:.2f}%` *(坍缩伪影)* |")
    lines.append(f"| **Pooled Cross-Dataset kNN (Top-1 / Top-10)** | `{ra['cross_dataset']['pooled_knn_cross_dataset_top1_pct']:.2f}% / {ra['cross_dataset']['pooled_knn_cross_dataset_top10_pct']:.2f}%` | `{rb['cross_dataset']['pooled_knn_cross_dataset_top1_pct']:.2f}% / {rb['cross_dataset']['pooled_knn_cross_dataset_top10_pct']:.2f}%` *(坍缩伪影)* |")
    lines.append(f"| **Reuse Cross-Dataset Donor Weight (%)** | **`{ra['cross_dataset']['reuse_module_3x3_donor_weights']['cross_dataset_total_weight_pct']:.2f}%`** | `{rb['cross_dataset']['reuse_module_3x3_donor_weights']['cross_dataset_total_weight_pct']:.2f}%` *(≈随机 66.7%)* |")

    lines.append("\n#### 跨数据集检索（6 个有向对，Raw / Centered `z_op`）\n")
    lines.append("| 跨数据集检索对 (`Src → Dst`) | A `dz` R@1 (Raw / Cent) | B `dz` R@1 (Raw / Cent) | A Stage R@1 (Raw / Cent) | B Stage R@1 (Raw / Cent) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for k, lbl in [
        ("chain_to_combination", "Chain → Combination"),
        ("combination_to_chain", "Combination → Chain"),
        ("chain_to_rlbench", "Chain → RLBench"),
        ("rlbench_to_chain", "RLBench → Chain"),
        ("combination_to_rlbench", "Combination → RLBench"),
        ("rlbench_to_combination", "RLBench → Combination"),
    ]:
        pa = ra["cross_dataset"]["cross_dataset_retrieval"][k]
        pb = rb["cross_dataset"]["cross_dataset_retrieval"][k]
        lines.append(
            f"| `{lbl}` | **`{pa['vertical_dz_sign_r1_pct']:.1f}%` / `{pa['vertical_dz_sign_r1_centered_pct']:.1f}%`** | "
            f"`{pb['vertical_dz_sign_r1_pct']:.1f}%` / `{pb['vertical_dz_sign_r1_centered_pct']:.1f}%` | "
            f"**`{pa['manip_stage_r1_pct']:.1f}%` / `{pa['manip_stage_r1_centered_pct']:.1f}%`** | "
            f"`{pb['manip_stage_r1_pct']:.1f}%` / `{pb['manip_stage_r1_centered_pct']:.1f}%` |"
        )

    lines.append("\n---\n")
    lines.append("## 4. 核心评测 II：Donor Necessity（正常 Donor vs Random/Shuffled vs Null）\n")
    lines.append("![Donor Necessity Audit](outputs/figures/fig3_donor_necessity.png)\n")
    lines.append("| 数据集 / 组别 | Normal Soft-16 `R²` | Normal Top-1 `R²` | Anti-Scene `R²` | Shuffled `R²` | Null Mean `R²` | Null Zero `R²` | Self `R²` (ref) | ErrRed vs Shuf | CF Donor Win % |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for grp_lbl, d_obj in [("A (`LAM+Reuse`)", da), ("B (`Reuse-Dom`)", db)]:
        for ds in ("chain", "combination", "rlbench"):
            r = d_obj["per_dataset"][ds]
            c = r["conditions"]
            ns = r["necessity_summary"]
            cf = r["counterfactual_intervention"]
            lines.append(
                f"| {grp_lbl} — `{ds}` | `{c['normal_donor_soft']['dv_r2']:.4f}` | `{c['normal_donor_top1']['dv_r2']:.4f}` | "
                f"`{c['anti_scene_donor_soft']['dv_r2']:.4f}` | `{c['shuffled_donor']['dv_r2']:.4f}` | "
                f"`{c['null_mean_donor']['dv_r2']:.4f}` | `{c['null_zero_donor']['dv_r2']:.4f}` | "
                f"`{c['self_reference']['dv_r2']:.4f}` | `{ns['err_reduction_normal_soft_vs_shuffled_pct']:+.1f}%` | "
                f"`{cf['donor_adoption_win_rate_pct']:.1f}%` |"
            )
        rp = d_obj["pooled_3dataset"]
        cp = rp["conditions"]
        xd = rp["cross_dataset_donor"]
        lines.append(
            f"| **{grp_lbl} — `POOLED 3-DS`** | **`{cp['normal_donor_soft']['dv_r2']:.4f}`** | `{cp['normal_donor_top1']['dv_r2']:.4f}` | "
            f"`{cp['anti_scene_donor_soft']['dv_r2']:.4f}` | `{cp['shuffled_donor']['dv_r2']:.4f}` | "
            f"`{cp['null_mean_donor']['dv_r2']:.4f}` | `{cp['null_zero_donor']['dv_r2']:.4f}` | "
            f"`{cp['self_reference']['dv_r2']:.4f}` | Strict XDS `{xd['strict_cross_dataset_soft']['dv_r2']:.4f}` (`{xd['err_reduction_strict_xds_vs_xds_shuffled_pct']:+.1f}%`) | "
            f"`{rp['counterfactual_intervention']['donor_adoption_win_rate_pct']:.1f}%` |"
        )

    lines.append(
        "\n- **Donor Necessity 结论**：\n"
        "  - **Group A 展现了真实的跨视频/跨数据集 Donor 依赖**：Normal Soft Donor (`0.532–0.598`) 与单个 Top-1 Donor (`0.481–0.535`) 远高于 Shuffled Donor (`0.140–0.328`，降错 `+31%` 至 `+53%`)、Null Mean (`0.366–0.428`) 与 Null Zero (`0.300–0.414`)；在 Pooled 3-Dataset 上严格仅使用**异数据集 Donor** 仍达 `R² = 0.5362`（较异数据集 Shuffled 降错 **`+40.2%`**），且 Chain 反事实 Donor 采纳胜率达 **`100.0%`**。\n"
        "  - **Group B 彻底失效**：所有条件 `dv_R²` 均为负值（Normal `-0.19 ~ -0.44`，劣于均值基线 `0.0`），反事实采纳胜率仅 `40.6%–44.9%`（低于 50% 随机猜测），且 Pooled 上 `Null Mean (-0.265)` 甚至高于 `Normal Soft (-0.298)`——证实 LAM-free 训练下的 Reuse 并未学出有效的跨视频复用机制。"
    )

    lines.append("\n---\n")
    lines.append("## 5. 核心评测 III：固定 5% 下游策略迁移（冻结 Encoder + 未修改 `X_Res_Vis`）\n")
    lines.append("![5% Downstream Policy Comparison](outputs/figures/fig4_downstream_5pct.png)\n")

    lines.append("### 5.1 三基准 5% 离线 BC 汇总（Seed 42）\n")
    lines.append("| 基准 | 指标 | Group A (`Multi-LAM + Reuse`) | Group B (`Multi-Reuse-Dom`, LAM-Free) | 解读 |")
    lines.append("| :--- | :--- | :---: | :---: | :--- |")
    lines.append(
        f"| **Combination (5%=369)** *(主指标)* | Val MSE10 ↓ / Grip Acc ↑ | **`{combo_a['best_val_cross_mse10']:.5f}`** / **`{100*combo_a['best_val']['ddim']['cross']['grip_sign_acc']:.2f}%`** | `{combo_b['best_val_cross_mse10']:.5f}` / `{100*combo_b['best_val']['ddim']['cross']['grip_sign_acc']:.2f}%` | B 误差高 **`+33.0%`** |"
    )
    lines.append(
        f"| **Combination (5%=369)** | Wrong-Demo / No-Demo Ratio ↑ | **`{combo_a['best_val']['wrong_demo_ratio']:.2f}x`** / **`{combo_a['best_val']['no_demo_ratio']:.2f}x`** | `{combo_b['best_val']['wrong_demo_ratio']:.2f}x` / `{combo_b['best_val']['no_demo_ratio']:.2f}x` | B **零 Demo 条件敏感度** |"
    )
    lines.append(
        f"| **RLBench-18 (5%=90)** | Test MSE10 ↓ / Grip Acc ↑ | **`{rlb_eval['A_multi_lam_reuse_s42']['test']['ddim']['cross']['action10_mse']:.5f}`** / **`{100*rlb_eval['A_multi_lam_reuse_s42']['test']['ddim']['cross']['grip_sign_acc']:.2f}%`** | `{rlb_eval['B_multi_reuse_dom_s42']['test']['ddim']['cross']['action10_mse']:.5f}` / `{100*rlb_eval['B_multi_reuse_dom_s42']['test']['ddim']['cross']['grip_sign_acc']:.2f}%` | B 误差高 **`+16.8%`** |"
    )
    lines.append(
        f"| **RLBench-18 (5%=90)** | Test Wrong-Demo / No-Demo ↑ | **`{rlb_eval['A_multi_lam_reuse_s42']['test']['wrong_demo_ratio']:.3f}x`** / **`{rlb_eval['A_multi_lam_reuse_s42']['test']['no_demo_ratio']:.3f}x`** | `{rlb_eval['B_multi_reuse_dom_s42']['test']['wrong_demo_ratio']:.3f}x` / `{rlb_eval['B_multi_reuse_dom_s42']['test']['no_demo_ratio']:.3f}x` | B **完全忽略 Demo** |"
    )
    lines.append(
        f"| **Goal Chain (5%=700)** | Val MSE10 ↓ / Grip Acc ↑ | **`{chain_a['best_val_cross_mse10']:.5f}`** / **`{100*chain_a['best_val']['ddim']['cross']['grip_sign_acc']:.2f}%`** | `{chain_b['best_val_cross_mse10']:.5f}` / `{100*chain_b['best_val']['ddim']['cross']['grip_sign_acc']:.2f}%` *(于 step {chain_b['history'][-1]['global_step']:,} 提前终止)* | B 误差高 **`+31.2%`** |"
    )
    lines.append(
        f"| **Goal Chain (5%=700)** | Wrong-Demo / No-Demo Ratio ↑ | **`{chain_a['best_val']['wrong_demo_ratio']:.2f}x`** / **`{chain_a['best_val']['no_demo_ratio']:.2f}x`** | `{chain_b['best_val']['wrong_demo_ratio']:.2f}x` / `{chain_b['best_val']['no_demo_ratio']:.2f}x` | B **完全忽略 Demo** |"
    )

    lines.append("\n### 5.2 Combination 5% 闭环 SR（Group A 完整实测；Group B 因表征坍缩 + `Wrong-Demo=1.00x` 提前中止）\n")
    lines.append("| 协议（`seed_base=2000`, EGL GPU 1） | 局数 | Group A (`Multi-LAM + Reuse`, 从零训练) | 失败分解 |")
    lines.append("| :--- | :---: | :---: | :--- |")
    for proto in ("default", "shifted", "counterfactual", "no_demo"):
        v = cl_a[proto]
        lines.append(
            f"| `{proto}` | `{v['trials']}` | **`{100*v['success_rate']:.2f}%`** (`{v['successes']}/{v['trials']}`) | `{v.get('failure_types', {})}` |"
        )
    lines.append(
        "\n> 注：Group A 在**完全从零随机初始化**、**无 Global Mean Centering** 的条件下，Combination 5% 闭环仍取得 **Default `38.00%` / Shifted `37.20%` / CF `1.50%` / No-Demo `0.00%`**（与 E34 暖启动版 Default `38.80%` 基本持平，且大幅超越所有单域 Chain-only 基线 `28.4%–34.0%`）；"
        "而 Group B 在三个基准的 5% 策略中 `Wrong-Demo Ratio` 均为 `1.00x`、`No-Demo Ratio` 均为 `1.01x–1.03x`，证明下游策略已退化为纯单帧视觉捷径（完全无法读取 Demo 行为表征），故经用户确认提前终止 Group B 剩余闭环评测。\n"
    )

    lines.append("---\n")
    lines.append("## 6. 核心问题最终回答与下一步科学启示\n")
    lines.append(
        "> **Can Cross-Demonstration Reuse independently learn transferable behavioral representations from heterogeneous unlabeled robot videos, without single-video predictive supervision?**\n"
    )
    lines.append(
        "**回答：不能（No — 至少在当前架构与从随机初始化直接训练的条件下不能）。**\n\n"
        "E35 清晰揭示了 **LAM 与 Cross-Demonstration Reuse 之间非对称的协同分工**：\n"
        "1. **LAM 是不可替代的“动力学冷启动锚（Bootstrap Anchor）”**：单视频状态变化预测（`L_LAM`）不需要任何路由就能从 step 1 开始把高维视觉变化映射为高秩、物理有意义的动作流形（`eRank ≈ 70–106`），为跨视频路由 `W_ij` 提供可用的初始相似度度量。\n"
        "2. **无 LAM 时，现有 Reuse 目标存在致命的“鸡生蛋 + `L_cycle` 常数坍缩”双陷阱**：在随机初始化阶段，`W_ij` 无法选出语义匹配的跨视频 Donor，前向预测器退化为静态 `v0` 捷径；随后 `L_cycle` 驱动编码器将所有视频坍缩至同一常数点以零成本满足循环一致性，直接对抗 `L_CVGeo`（`cos = -0.973 ~ -0.993`），引发秩 1 坍缩与梯度爆炸。\n"
        "3. **实证正向收获**：**Multi-Dataset `LAM + CV-Geo + Reuse`（去掉 Global Mean Centering，完全从随机初始化起步）** 不仅在 Combination 5% 闭环（`38.00%`）、RLBench Test BC（`0.01698`）和零样本 `libero_unseen`（3D Obj R² `0.6760`）上保持一线水准，还彻底解决了 E34 中 Global Mean Centering 造成的跨仿真器域分离问题（原始 `z_op` 跨仿真器 `dz` 检索直接达 `82%–84%`）。\n"
        "4. **如果未来仍想探索 LAM-Free 或极低 LAM 权重 Reuse**：关键不在于简单放大 `λ_reuse`，而在于解决冷启动与坍缩根因——例如：(a) 移除或对 `L_cycle` 加入 stop-grad / 显式去均值对比负样本，避免常数解令 `L_cycle=0`；(b) 采用短程 LAM Warm-Start 或两阶段退火（前 2–4k 步 LAM 破冰，后期衰减至 0），区分“冷启动必需”与“稳态维持必需”。\n"
    )

    report_path = E35_ROOT / "REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[E35 Report DONE] -> {report_path}", flush=True)
    return report_path


if __name__ == "__main__":
    build_report()
