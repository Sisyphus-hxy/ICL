"""Paired statistical comparison & Markdown report generator for E20 8ep & Minimal-Architecture ablations.

Compares on identical LIBERO-Gen Goal Chain rollouts (same initial states, demos, DDIM seeds):
  1. `E20 (E19 G2, 6ep)`             — original E20 baseline (45.3M ICL head + 107.0M pure-z UNet)
  2. `E20 (E19 G2, 8ep)`             — Exp 1: identical pure-bottleneck E20 trained 8 epochs (BPP optim)
  3. `E20-Minimal (E19 G2, 8ep)`     — Exp 2: 4.7M 0-layer Reader + 5.6M 2L-384d Adapter (10.4M ICL head) + 107.0M pure-z UNet, 8 epochs
  4. `E20_1 (E19 G2, 8ep, 247M)`     — heavy BPP-aligned reference (66.8M pretrained Reader + 151.1M UNet w/ direct h_q)
  5. `E20 (E9 Action-Sup, 6ep)`      — action-supervised local-encoder upper bound in E20
  6. `BPP RGB-only End-to-End`       — end-to-end RGB baseline (no frozen repr bottleneck)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from e20_1.analyze_and_report import _fmt_p, _load_rollout_csv, _paired_stats, _short_task

from . import E20_OUTPUT_DIR, REPO_ROOT


def _sr(rows: Dict[Tuple[str, int], Dict[str, Any]]) -> float:
    return 100.0 * sum(1 for r in rows.values() if r["ok"]) / max(len(rows), 1)


def _orig_sr(rows: Dict[Tuple[str, int], Dict[str, Any]]) -> float:
    return 100.0 * sum(1 for r in rows.values() if r["orig_ok"]) / max(len(rows), 1)


def _mean3(protos: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]]) -> float:
    return (_sr(protos["default"]) + _sr(protos["shifted"]) + _sr(protos["oracle_gt"])) / 3.0


def _pool(
    protos: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]],
    names: List[str],
) -> Dict[Tuple[str, int], Dict[str, Any]]:
    out: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for p in names:
        for (t, l), v in protos[p].items():
            out[(f"{p}::{t}", l)] = v
    return out


def _load_5proto(eval_root: Path) -> Dict[str, Dict[Tuple[str, int], Dict[str, Any]]]:
    protos: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]] = {
        "default": _load_rollout_csv(eval_root / "default/rollout_results.csv"),
        "shifted": _load_rollout_csv(eval_root / "shifted/rollout_results.csv"),
        "oracle_gt": _load_rollout_csv(eval_root / "oracle_gt/rollout_results.csv"),
        "counterfactual": _load_rollout_csv(eval_root / "counterfactual/rollout_results.csv", use_dfr=True),
    }
    nd_csv = eval_root / "no_demo/rollout_results.csv"
    if nd_csv.is_file():
        protos["no_demo"] = _load_rollout_csv(nd_csv)
    return protos


def _best_val_info(policy_dir: Path) -> Dict[str, Any]:
    cfg = json.loads((policy_dir / "config.json").read_text())
    metrics = json.loads((policy_dir / "metrics.json").read_text())
    best_ep = int(metrics["best_epoch"])
    hist = next(h for h in metrics["history"] if int(h["epoch"]) == best_ep)
    return {"cfg": cfg, "metrics": metrics, "best_ep": best_ep, "best_hist": hist}


def generate_report(ablation_root: Path) -> Path:
    exp1_pol = ablation_root / "policies/e19_g2_e20_8ep"
    exp2_pol = ablation_root / "policies/e19_g2_minimal_8ep"
    exp1_eval = ablation_root / "eval/e19_g2_e20_8ep"
    exp2_eval = ablation_root / "eval/e19_g2_minimal_8ep"

    exp1_info = _best_val_info(exp1_pol)
    exp2_info = _best_val_info(exp2_pol)
    e20_6ep_info = _best_val_info(REPO_ROOT / "e20/outputs/policies/e19_g2/joint_action_align")
    e20_1_info = _best_val_info(REPO_ROOT / "e20_1/outputs/policies/e19_g2_aligned")
    e9_info = _best_val_info(REPO_ROOT / "e20/outputs/policies/e9_oracle/joint_action_align")

    protos: Dict[str, Dict[str, Dict[Tuple[str, int], Dict[str, Any]]]] = {
        "e20_6ep": _load_5proto(REPO_ROOT / "e20/outputs/eval/e19_g2/joint_action_align"),
        "exp1_e20_8ep": _load_5proto(exp1_eval),
        "exp2_minimal_8ep": _load_5proto(exp2_eval),
        "e20_1_8ep": _load_5proto(REPO_ROOT / "e20_1/outputs/eval/e19_g2_aligned"),
        "e20_e9": _load_5proto(REPO_ROOT / "e20/outputs/eval/e9_oracle/joint_action_align"),
        "bpp_rgb": {
            "default": _load_rollout_csv(
                REPO_ROOT / "e5/outputs/evaluation/bpp_rgb_only_fullpass/liberogen_goal_chain/rollout_results.csv"
            ),
            "shifted": _load_rollout_csv(
                REPO_ROOT / "e6/outputs/demoswap/shifted/bpp_rgb_only/rollout_results.csv"
            ),
            "oracle_gt": _load_rollout_csv(
                REPO_ROOT / "e6/outputs/demoswap/oracle_gt/bpp_rgb_only/rollout_results.csv"
            ),
        },
    }

    def _scores(key: str) -> Dict[str, Optional[float]]:
        p = protos[key]
        return {
            "default": _sr(p["default"]),
            "shifted": _sr(p["shifted"]),
            "oracle_gt": _sr(p["oracle_gt"]),
            "mean3": _mean3(p),
            "counterfactual_dfr": _sr(p["counterfactual"]) if "counterfactual" in p else None,
            "wrong_demo_orig": _orig_sr(p["counterfactual"]) if "counterfactual" in p else None,
            "no_demo": _sr(p["no_demo"]) if "no_demo" in p else None,
        }

    # Key paired comparisons
    pair_specs = [
        ("Exp1 (E20 8ep) vs E20 (6ep)", "exp1_e20_8ep", "e20_6ep", True),
        ("Exp2 (Minimal 8ep) vs E20 (6ep)", "exp2_minimal_8ep", "e20_6ep", True),
        ("Exp2 (Minimal 8ep) vs Exp1 (E20 8ep)", "exp2_minimal_8ep", "exp1_e20_8ep", True),
        ("Exp1 (E20 8ep) vs E20_1 (247M 8ep)", "exp1_e20_8ep", "e20_1_8ep", True),
        ("Exp2 (Minimal 8ep) vs E20_1 (247M 8ep)", "exp2_minimal_8ep", "e20_1_8ep", True),
        ("Exp1 (E20 8ep) vs E20 (E9 Oracle)", "exp1_e20_8ep", "e20_e9", True),
        ("Exp2 (Minimal 8ep) vs E20 (E9 Oracle)", "exp2_minimal_8ep", "e20_e9", True),
        ("Exp1 (E20 8ep) vs BPP RGB-only", "exp1_e20_8ep", "bpp_rgb", False),
        ("Exp2 (Minimal 8ep) vs BPP RGB-only", "exp2_minimal_8ep", "bpp_rgb", False),
    ]
    comparisons: List[Dict[str, Any]] = []
    for label, kb, ka, has_cf in pair_specs:
        proto_list = ["default", "shifted", "oracle_gt"] + (["counterfactual"] if has_cf else [])
        for pr in proto_list:
            st = _paired_stats(protos[kb][pr], protos[ka][pr])
            comparisons.append({"pair": label, "protocol": pr, **st})
        st_l3 = _paired_stats(
            _pool(protos[kb], ["default", "shifted", "oracle_gt"]),
            _pool(protos[ka], ["default", "shifted", "oracle_gt"]),
        )
        comparisons.append({"pair": label, "protocol": "pooled_l3_1331", **st_l3})
        if has_cf:
            st_all = _paired_stats(
                _pool(protos[kb], ["default", "shifted", "oracle_gt", "counterfactual"]),
                _pool(protos[ka], ["default", "shifted", "oracle_gt", "counterfactual"]),
            )
            comparisons.append({"pair": label, "protocol": "pooled_all_1831", **st_all})

    summary = {
        "scores": {k: _scores(k) for k in protos},
        "params": {
            "exp1_e20_8ep": exp1_info["cfg"].get("parameter_summary"),
            "exp2_minimal_8ep": exp2_info["cfg"].get("parameter_summary"),
        },
        "offline_best": {
            "e20_6ep": {
                "best_epoch": e20_6ep_info["best_ep"],
                "val_cross_mse10": e20_6ep_info["metrics"]["best_val_cross_ddim_mse10"],
                "wrong_demo_ratio": e20_6ep_info["best_hist"]["val"]["wrong_demo_ratio"],
                "no_demo_ratio": e20_6ep_info["best_hist"]["val"]["no_demo_ratio"],
                "max_w": e20_6ep_info["best_hist"]["val"]["losses"]["max_w"],
                "norm_entropy": e20_6ep_info["best_hist"]["val"]["losses"]["norm_entropy"],
                "align_cos": e20_6ep_info["best_hist"]["val"]["losses"]["align_cos_sim"],
            },
            "exp1_e20_8ep": {
                "best_epoch": exp1_info["best_ep"],
                "val_cross_mse10": exp1_info["metrics"]["best_val_cross_ddim_mse10"],
                "wrong_demo_ratio": exp1_info["best_hist"]["val"]["wrong_demo_ratio"],
                "no_demo_ratio": exp1_info["best_hist"]["val"]["no_demo_ratio"],
                "max_w": exp1_info["best_hist"]["val"]["losses"]["max_w"],
                "norm_entropy": exp1_info["best_hist"]["val"]["losses"]["norm_entropy"],
                "align_cos": exp1_info["best_hist"]["val"]["losses"]["align_cos_sim"],
            },
            "exp2_minimal_8ep": {
                "best_epoch": exp2_info["best_ep"],
                "val_cross_mse10": exp2_info["metrics"]["best_val_cross_ddim_mse10"],
                "wrong_demo_ratio": exp2_info["best_hist"]["val"]["wrong_demo_ratio"],
                "no_demo_ratio": exp2_info["best_hist"]["val"]["no_demo_ratio"],
                "max_w": exp2_info["best_hist"]["val"]["losses"]["max_w"],
                "norm_entropy": exp2_info["best_hist"]["val"]["losses"]["norm_entropy"],
                "align_cos": exp2_info["best_hist"]["val"]["losses"]["align_cos_sim"],
            },
            "e20_1_8ep": {
                "best_epoch": e20_1_info["best_ep"],
                "val_cross_mse10": e20_1_info["metrics"]["best_val_cross_ddim_mse10"],
                "wrong_demo_ratio": e20_1_info["best_hist"]["val"]["wrong_demo_ratio"],
                "no_demo_ratio": e20_1_info["best_hist"]["val"]["no_demo_ratio"],
                "max_w": e20_1_info["best_hist"]["val"]["losses"]["max_w"],
                "norm_entropy": e20_1_info["best_hist"]["val"]["losses"]["norm_entropy"],
                "align_cos": e20_1_info["best_hist"]["val"]["losses"]["align_cos_sim"],
            },
        },
        "paired_comparisons": comparisons,
    }
    ablation_root.mkdir(parents=True, exist_ok=True)
    (ablation_root / "comparison_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    def _fmt_opt(v: Optional[float]) -> str:
        return f"{v:.2f}%" if v is not None else "—"

    p1 = exp1_info["cfg"]["parameter_summary"]
    p2 = exp2_info["cfg"]["parameter_summary"]

    lines: List[str] = [
        "# E20 简化纯瓶颈架构 & 8-Epoch 训练对照报告（基于冻结 `E19 G2`）",
        "",
        "## 1. 实验设计（严格单变量对照）",
        "",
        "全部实验严格复用同一冻结纯视频编码器 **`E19 G2 (CV-Geo URBE)`**（`e18/outputs/p2_g2_crossview_geo/last_ema.pt`，零权重更新）与同一标准 3072D `ConditionalUnet1D`（**严格不直连 $h_q$，零外部 BPP 预训练权重**），并在物理 GPU 0 & GPU 1（2× RTX A6000）上以完全一致的 8-epoch BPP 扩散优化超参（`42,904 steps`, `bs=256`, `lr=1e-4` cosine→0, `warmup=5%`, `betas=(0.95, 0.999)`, `wd=1e-6`, `clip=0.3`, `EMA=0.9998`, `λ_align=0.1`）训练与评测：",
        "",
        f"- **Exp 1 (`E20 8ep`)**：原版 E20 纯瓶颈架构（2 层 `ContextualTemporalReader` `{p1['modules']['reader']['trainable']/1e6:.2f}M` + 3 层 `SpatialAdapter` `{p1['modules']['spatial_adapter']['trainable']/1e6:.2f}M` = **`{p1['icl_head_trainable']/1e6:.2f}M` ICL 头** + `107.04M` 纯 $z$ UNet），仅补齐 8 epochs + 稳定优化超参。",
        f"- **Exp 2 (`E20-Minimal 8ep`)**：极简纯瓶颈架构（0 层线性 Q/K `SimpleConvexReader` **`{p2['modules']['reader']['trainable']/1e6:.2f}M`** + 轻量 2 层 `d=384` `LightweightResidualAdapter` **`{p2['modules']['spatial_adapter']['trainable']/1e6:.2f}M`** = **`{p2['icl_head_trainable']/1e6:.2f}M` ICL 头**，比 E20 轻 **4.4×**、比 E20_1 轻 **9.2×** + 同款 `107.04M` 纯 $z$ UNet）。",
        "",
        "## 2. 闭环主表（LIBERO-Gen Goal Chain 10 个未见 2-step 任务）",
        "",
        "| 模型 | ICL 头 / UNet (条件) | Epochs | Val MSE10 ↓ | Default (500) ↑ | Shifted (500) ↑ | Oracle-GT (331) ↑ | **3-Proto Mean ↑** | Counterfactual DFR ↑ | Wrong Orig ↓ | No-Demo ↓ |",
        "| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    table_rows = [
        ("E20 (`E19 G2`, 原版 6ep)", "45.3M / 107M (纯 z)", "6", e20_6ep_info["metrics"]["best_val_cross_ddim_mse10"], "e20_6ep"),
        (
            "**Exp 1: E20 (`E19 G2`, 8ep)**",
            f"**{p1['icl_head_trainable']/1e6:.1f}M / 107M (纯 z)**",
            "8",
            exp1_info["metrics"]["best_val_cross_ddim_mse10"],
            "exp1_e20_8ep",
        ),
        (
            "**Exp 2: E20-Minimal (`E19 G2`, 8ep)**",
            f"**{p2['icl_head_trainable']/1e6:.1f}M / 107M (纯 z)**",
            "8",
            exp2_info["metrics"]["best_val_cross_ddim_mse10"],
            "exp2_minimal_8ep",
        ),
        ("E20_1 (`E19 G2`, BPP-Aligned)", "95.8M(预训练) / 151M (z+h_q)", "8", e20_1_info["metrics"]["best_val_cross_ddim_mse10"], "e20_1_8ep"),
        ("E20 (`E9` Action-Supervised)", "45.3M / 107M (纯 z)", "6", e9_info["metrics"]["best_val_cross_ddim_mse10"], "e20_e9"),
        ("BPP RGB-only (End-to-End)", "无冻结瓶颈 / 151M (z+h_q)", "8", None, "bpp_rgb"),
    ]
    for name, arch, ep, vmse, key in table_rows:
        sc = _scores(key)
        vm_str = f"{vmse:.5f}" if vmse is not None else "—"
        lines.append(
            f"| {name} | {arch} | {ep} | {vm_str} | {sc['default']:.2f}% | {sc['shifted']:.2f}% | "
            f"{sc['oracle_gt']:.2f}% | **{sc['mean3']:.2f}%** | {_fmt_opt(sc['counterfactual_dfr'])} | "
            f"{_fmt_opt(sc['wrong_demo_orig'])} | {_fmt_opt(sc['no_demo'])} |"
        )

    lines.extend([
        "",
        "## 3. 离线诊断指标对比（Best EMA Checkpoint）",
        "",
        "| 模型 | Best Ep | Val Cross MSE10 ↓ | 7D MAE ↓ | Grip Acc ↑ | Align Cos ↑ | Wrong Ratio ↑ | No-Demo Ratio ↑ | Reader `max_w` / `Hn` |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for name, info in [
        ("E20 (`E19 G2`, 6ep)", e20_6ep_info),
        ("**Exp 1: E20 (`E19 G2`, 8ep)**", exp1_info),
        ("**Exp 2: E20-Minimal (`E19 G2`, 8ep)**", exp2_info),
        ("E20_1 (`E19 G2`, 247M 8ep)", e20_1_info),
    ]:
        v = info["best_hist"]["val"]
        lines.append(
            f"| {name} | Ep {info['best_ep']} | {v['ddim']['cross']['action10_mse']:.5f} | "
            f"{v['ddim']['cross']['action7_mae']:.5f} | {100*v['ddim']['cross']['grip_sign_acc']:.2f}% | "
            f"{v['losses']['align_cos_sim']:.4f} | {v['wrong_demo_ratio']:.2f}× | {v['no_demo_ratio']:.2f}× | "
            f"{v['losses']['max_w']:.3f} / {v['losses']['norm_entropy']:.3f} |"
        )

    lines.extend([
        "",
        "## 4. 逐局配对统计显著性检验（10,000 Bootstrap 95% CI & Exact McNemar）",
        "",
        "| 配对比较 (B vs A) | 协议 | n (SHA一致) | B vs A | ΔSR [95% CI] (pp) | W / L / T | McNemar p | 显著 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | ---: | :---: |",
    ])
    for c in comparisons:
        sig = "★" if c["significant"] else ""
        lines.append(
            f"| {c['pair']} | `{c['protocol']}` | {c['n']} ({c['sha_match']}) | "
            f"{100*c['sr_b']:.1f}% vs {100*c['sr_a']:.1f}% | "
            f"`{c['delta_pp']:+.2f}` `[{c['ci_lo_pp']:+.2f}, {c['ci_hi_pp']:+.2f}]` | "
            f"{c['wins']}/{c['losses']}/{c['ties']} | {_fmt_p(c['mcnemar_p'])} | {sig} |"
        )

    # Per-task breakdown for Default & Oracle-GT
    tasks = sorted({t for (t, _) in protos["exp1_e20_8ep"]["default"].keys()})
    for proto_key, proto_title in [("default", "Default (每任务 50 局)"), ("oracle_gt", "Oracle-GT (331 局)")]:
        lines.extend([
            "",
            f"## 5. 分任务明细：{proto_title}",
            "",
            "| 未见任务 | E20 6ep | **Exp1 E20 8ep** | **Exp2 Minimal 8ep** | E20_1 247M | E9 Oracle |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for t in tasks:
            vals = []
            for mk in ("e20_6ep", "exp1_e20_8ep", "exp2_minimal_8ep", "e20_1_8ep", "e20_e9"):
                sub = [v for (tk, _), v in protos[mk][proto_key].items() if tk == t]
                vals.append(f"{100*sum(1 for r in sub if r['ok'])/len(sub):.1f}%" if sub else "—")
            lines.append(f"| {_short_task(t)} | " + " | ".join(vals) + " |")

    report_path = ablation_root / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n")
    print(f"[Analyze] Wrote {report_path} and {ablation_root / 'comparison_summary.json'}", flush=True)
    return report_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ablation-root", type=Path, default=E20_OUTPUT_DIR / "ablation_simple")
    args = p.parse_args()
    generate_report(args.ablation_root)


if __name__ == "__main__":
    main()
