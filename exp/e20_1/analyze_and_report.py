"""E20_1 Paired Statistical Comparison & Markdown Report Generator.

Compares `E20_1 (E19 G2 BPP-Aligned)` against:
  - `E20 (E19 G2 Original)` across all 5 protocols (`default`, `shifted`, `oracle_gt`,
    `counterfactual`, `no_demo`)
  - `BPP RGB-only End-to-End (81.2%)` across `default`, `shifted`, `oracle_gt`
  - `E20 (E9 Action-Supervised Oracle)` across all 5 protocols
with 10,000-sample paired bootstrap 95% CIs and exact two-sided McNemar tests.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import binomtest

from . import E20_1_OUTPUT_DIR, REPO_ROOT


def _to_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("true", "1", "yes")


def _load_rollout_csv(path: Path, *, use_dfr: bool = False) -> Dict[Tuple[str, int], Dict[str, Any]]:
    rows: Dict[Tuple[str, int], Dict[str, Any]] = {}
    with path.open("r", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["task"], int(r["layout"]))
            ok = _to_bool(r["demo_following_success"]) if (use_dfr and "demo_following_success" in r) else _to_bool(r["success"])
            rows[key] = {
                "ok": ok,
                "orig_ok": _to_bool(r["orig_task_success"]) if "orig_task_success" in r else ok,
                "failure_type": r.get("failure_type", ""),
                "steps": int(r["steps"]) if r.get("steps") else 0,
                "init_sha256": r.get("init_sha256", ""),
            }
    return rows


def _paired_stats(
    rows_b: Dict[Tuple[str, int], Dict[str, Any]],
    rows_a: Dict[Tuple[str, int], Dict[str, Any]],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    keys = sorted(set(rows_b.keys()) & set(rows_a.keys()))
    if not keys:
        raise ValueError("No overlapping (task, layout) trials for paired comparison")
    b = np.array([1 if rows_b[k]["ok"] else 0 for k in keys], dtype=np.int32)
    a = np.array([1 if rows_a[k]["ok"] else 0 for k in keys], dtype=np.int32)
    n = len(keys)
    wins = int(np.sum((b == 1) & (a == 0)))
    losses = int(np.sum((b == 0) & (a == 1)))
    ties = n - wins - losses

    sr_b = float(b.mean())
    sr_a = float(a.mean())
    diff = sr_b - sr_a

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diffs = (b[idx] - a[idx]).mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])

    disc = wins + losses
    p_val = float(binomtest(min(wins, losses), disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0

    sha_match = sum(
        1
        for k in keys
        if rows_b[k]["init_sha256"] and rows_a[k]["init_sha256"] and rows_b[k]["init_sha256"] == rows_a[k]["init_sha256"]
    )
    return {
        "n": n,
        "sha_match": sha_match,
        "sr_b": sr_b,
        "sr_a": sr_a,
        "delta_pp": 100.0 * diff,
        "ci_lo_pp": 100.0 * float(ci_lo),
        "ci_hi_pp": 100.0 * float(ci_hi),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mcnemar_p": p_val,
        "significant": p_val < 0.05,
    }


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _short_task(t: str) -> str:
    return t.replace("_and_then_", " → ").replace("_", " ")


def generate_report(
    *,
    policy_dir: Path,
    eval_root: Path,
    out_dir: Path,
) -> Path:
    cfg = json.loads((policy_dir / "config.json").read_text())
    metrics = json.loads((policy_dir / "metrics.json").read_text())

    e20_1_protos = {
        "default": _load_rollout_csv(eval_root / "default/rollout_results.csv"),
        "shifted": _load_rollout_csv(eval_root / "shifted/rollout_results.csv"),
        "oracle_gt": _load_rollout_csv(eval_root / "oracle_gt/rollout_results.csv"),
        "counterfactual": _load_rollout_csv(eval_root / "counterfactual/rollout_results.csv", use_dfr=True),
        "no_demo": _load_rollout_csv(eval_root / "no_demo/rollout_results.csv"),
    }

    e20_g2_root = REPO_ROOT / "e20/outputs/eval/e19_g2/joint_action_align"
    e20_g2_protos = {
        "default": _load_rollout_csv(e20_g2_root / "default/rollout_results.csv"),
        "shifted": _load_rollout_csv(e20_g2_root / "shifted/rollout_results.csv"),
        "oracle_gt": _load_rollout_csv(e20_g2_root / "oracle_gt/rollout_results.csv"),
        "counterfactual": _load_rollout_csv(e20_g2_root / "counterfactual/rollout_results.csv", use_dfr=True),
        "no_demo": _load_rollout_csv(e20_g2_root / "no_demo/rollout_results.csv"),
    }

    e20_e9_root = REPO_ROOT / "e20/outputs/eval/e9_oracle/joint_action_align"
    e20_e9_protos = {
        "default": _load_rollout_csv(e20_e9_root / "default/rollout_results.csv"),
        "shifted": _load_rollout_csv(e20_e9_root / "shifted/rollout_results.csv"),
        "oracle_gt": _load_rollout_csv(e20_e9_root / "oracle_gt/rollout_results.csv"),
        "counterfactual": _load_rollout_csv(e20_e9_root / "counterfactual/rollout_results.csv", use_dfr=True),
        "no_demo": _load_rollout_csv(e20_e9_root / "no_demo/rollout_results.csv"),
    }

    bpp_protos = {
        "default": _load_rollout_csv(
            REPO_ROOT / "e5/outputs/evaluation/bpp_rgb_only_fullpass/liberogen_goal_chain/rollout_results.csv"
        ),
        "shifted": _load_rollout_csv(
            REPO_ROOT / "e6/outputs/demoswap/shifted/bpp_rgb_only/rollout_results.csv"
        ),
        "oracle_gt": _load_rollout_csv(
            REPO_ROOT / "e6/outputs/demoswap/oracle_gt/bpp_rgb_only/rollout_results.csv"
        ),
    }

    def _sr(rows: Dict[Tuple[str, int], Dict[str, Any]]) -> float:
        return 100.0 * sum(1 for r in rows.values() if r["ok"]) / max(len(rows), 1)

    def _orig_sr(rows: Dict[Tuple[str, int], Dict[str, Any]]) -> float:
        return 100.0 * sum(1 for r in rows.values() if r["orig_ok"]) / max(len(rows), 1)

    def _mean3(protos: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]]) -> float:
        return (_sr(protos["default"]) + _sr(protos["shifted"]) + _sr(protos["oracle_gt"])) / 3.0

    def _pool(protos: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]], names: List[str]) -> Dict[Tuple[str, int], Dict[str, Any]]:
        out: Dict[Tuple[str, int], Dict[str, Any]] = {}
        for p in names:
            for (t, l), v in protos[p].items():
                out[(f"{p}::{t}", l)] = v
        return out

    # Paired comparisons
    comparisons: List[Tuple[str, str, Dict[str, Any]]] = []
    for p in ("default", "shifted", "oracle_gt", "counterfactual"):
        comparisons.append(("E20_1 vs E20 (E19 G2)", p, _paired_stats(e20_1_protos[p], e20_g2_protos[p])))
    comparisons.append(
        ("E20_1 vs E20 (E19 G2)", "pooled_l3_1331", _paired_stats(_pool(e20_1_protos, ["default", "shifted", "oracle_gt"]), _pool(e20_g2_protos, ["default", "shifted", "oracle_gt"])))
    )
    comparisons.append(
        ("E20_1 vs E20 (E19 G2)", "pooled_all_1831", _paired_stats(_pool(e20_1_protos, ["default", "shifted", "oracle_gt", "counterfactual"]), _pool(e20_g2_protos, ["default", "shifted", "oracle_gt", "counterfactual"])))
    )

    for p in ("default", "shifted", "oracle_gt"):
        comparisons.append(("E20_1 vs BPP RGB-only", p, _paired_stats(e20_1_protos[p], bpp_protos[p])))
    comparisons.append(
        ("E20_1 vs BPP RGB-only", "pooled_l3_1331", _paired_stats(_pool(e20_1_protos, ["default", "shifted", "oracle_gt"]), _pool(bpp_protos, ["default", "shifted", "oracle_gt"])))
    )

    for p in ("default", "shifted", "oracle_gt", "counterfactual"):
        comparisons.append(("E20_1 vs E20 (E9 Oracle)", p, _paired_stats(e20_1_protos[p], e20_e9_protos[p])))
    comparisons.append(
        ("E20_1 vs E20 (E9 Oracle)", "pooled_l3_1331", _paired_stats(_pool(e20_1_protos, ["default", "shifted", "oracle_gt"]), _pool(e20_e9_protos, ["default", "shifted", "oracle_gt"])))
    )

    # Save structured summary JSON
    summary_payload = {
        "e20_1_scores": {
            "default": _sr(e20_1_protos["default"]),
            "shifted": _sr(e20_1_protos["shifted"]),
            "oracle_gt": _sr(e20_1_protos["oracle_gt"]),
            "mean3": _mean3(e20_1_protos),
            "counterfactual_dfr": _sr(e20_1_protos["counterfactual"]),
            "wrong_demo_orig": _orig_sr(e20_1_protos["counterfactual"]),
            "no_demo": _sr(e20_1_protos["no_demo"]),
        },
        "e20_g2_scores": {
            "default": _sr(e20_g2_protos["default"]),
            "shifted": _sr(e20_g2_protos["shifted"]),
            "oracle_gt": _sr(e20_g2_protos["oracle_gt"]),
            "mean3": _mean3(e20_g2_protos),
            "counterfactual_dfr": _sr(e20_g2_protos["counterfactual"]),
            "wrong_demo_orig": _orig_sr(e20_g2_protos["counterfactual"]),
            "no_demo": _sr(e20_g2_protos["no_demo"]),
        },
        "bpp_rgb_only_scores": {
            "default": _sr(bpp_protos["default"]),
            "shifted": _sr(bpp_protos["shifted"]),
            "oracle_gt": _sr(bpp_protos["oracle_gt"]),
            "mean3": _mean3(bpp_protos),
        },
        "paired_comparisons": [
            {"pair": pair, "protocol": proto, **st} for pair, proto, st in comparisons
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n")

    # Failure type breakdown on Default 500
    fail_counts = Counter(r["failure_type"] for r in e20_1_protos["default"].values())
    g2_fail_counts = Counter(r["failure_type"] for r in e20_g2_protos["default"].values())

    best_ep = metrics["best_epoch"]
    best_hist = next(h for h in metrics["history"] if h["epoch"] == best_ep)
    val_b = best_hist["val"]

    lines: List[str] = []
    lines.append("# E20_1 — BPP-Aligned Closed-Loop ICL 实验报告（基于 E20 最佳表征 `E19 G2`）")
    lines.append("")
    lines.append("## 1. 实验动机与对齐设置")
    lines.append("")
    lines.append(
        "将 E20 主方法 **`E19 G2 (CV-Geo URBE)`**（严格冻结 `e18/outputs/p2_g2_crossview_geo/last_ema.pt`，零权重更新）的下游闭环策略，"
        "在**保持冻结行为表征凸包瓶颈（`z_c = sum_i w_i b_i`）**的前提下，按审计出的 3 项关键差异向端到端 **`BPP RGB-only (81.2%)`** 对齐："
    )
    lines.append(
        "1. **对齐点 1（UNet 直连 `h_q`）**：`ActionDecoder`（`ConditionalUnet1D`，`151,075,722` 参数）的 `global_cond` 改为 `cat([h_q, z_hat_norm])`（`6144` 维），与 `bpp_rgb_only_fullpass` 逐位一致。"
    )
    lines.append(
        "2. **对齐点 2（预训练 BPP 6 层 Reader）**：用 `AnchorPromptPooler`（`7.09M`）+ 加载官方 BPP checkpoint 预训练权重（`56.71M`，108 张量）的 6 层 `ReferenceReader` 计算凸组合权重 `w_i`，严格仅输出标量权重对冻结 `{b_i}` 做凸组合 `z_c = sum_i w_i b_i`（Demo 原始特征绝不绕过 `{b_i}` 进入 Adapter 或 UNet）。"
    )
    lines.append(
        f"3. **对齐点 3（容量 + 训练预算与优化超参）**：可训练参数 **`{cfg['parameter_summary']['policy_trainable']:,}`**（`bpp_rgb_only`: `214.92M`, `e5_fullpass`: `243.87M`），在物理 GPU 0 & 1（2× RTX A6000）上以 DDP 训练 **{cfg['epochs']} epochs / {cfg['total_steps']:,} steps**（`global_batch={cfg['global_batch']}`, `lr={cfg['lr']:.1e}`, 5% warmup cosine, `betas=(0.95, 0.999)`, `wd={cfg['weight_decay']:.1e}`, `clip={cfg['clip_grad_norm']}`, `EMA={cfg['ema_decay']}`），保留 E20 的公平对齐监督 `L_action + 0.1 L_align`。"
    )
    lines.append("")
    lines.append("## 2. 核心闭环主表（LIBERO-Gen Goal Chain 10 个未见 2-step 任务）")
    lines.append("")
    lines.append(
        "| 模型 | Trainable / Steps | Val Cross MSE10 ↓ | Default (500) ↑ | Shifted (500) ↑ | Oracle-GT (331) ↑ | **3-Proto Mean ↑** | Same-Init DFR (500) ↑ | Wrong-Demo Orig ↓ | No-Demo Ctrl ↓ |"
    )
    lines.append("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    lines.append(
        f"| **E20_1 (`E19 G2` BPP-Aligned)** | 246.8M / 8 ep (42.9k) | `{val_b['ddim']['cross']['action10_mse']:.5f}` | **{summary_payload['e20_1_scores']['default']:.2f}%** | **{summary_payload['e20_1_scores']['shifted']:.2f}%** | **{summary_payload['e20_1_scores']['oracle_gt']:.2f}%** | **{summary_payload['e20_1_scores']['mean3']:.2f}%** | **{summary_payload['e20_1_scores']['counterfactual_dfr']:.2f}%** | {summary_payload['e20_1_scores']['wrong_demo_orig']:.2f}% | {summary_payload['e20_1_scores']['no_demo']:.2f}% |"
    )
    lines.append(
        f"| **E20 (`E19 G2` Original)** | 152.3M / 6 ep (32.2k) | `0.00878` | {summary_payload['e20_g2_scores']['default']:.2f}% | {summary_payload['e20_g2_scores']['shifted']:.2f}% | {summary_payload['e20_g2_scores']['oracle_gt']:.2f}% | **{summary_payload['e20_g2_scores']['mean3']:.2f}%** | {summary_payload['e20_g2_scores']['counterfactual_dfr']:.2f}% | {summary_payload['e20_g2_scores']['wrong_demo_orig']:.2f}% | {summary_payload['e20_g2_scores']['no_demo']:.2f}% |"
    )
    lines.append(
        f"| **BPP RGB-only (End-to-End)** | 214.9M / 8 ep (42.9k) | `0.00774` | {summary_payload['bpp_rgb_only_scores']['default']:.2f}% | {summary_payload['bpp_rgb_only_scores']['shifted']:.2f}% | {summary_payload['bpp_rgb_only_scores']['oracle_gt']:.2f}% | **{summary_payload['bpp_rgb_only_scores']['mean3']:.2f}%** | — | — | — |"
    )
    lines.append(
        f"| **E20 (`E9` Action-Supervised)** | 152.3M / 6 ep (32.2k) | `0.00804` | {_sr(e20_e9_protos['default']):.2f}% | {_sr(e20_e9_protos['shifted']):.2f}% | {_sr(e20_e9_protos['oracle_gt']):.2f}% | **{_mean3(e20_e9_protos):.2f}%** | {_sr(e20_e9_protos['counterfactual']):.2f}% | {_orig_sr(e20_e9_protos['counterfactual']):.2f}% | {_sr(e20_e9_protos['no_demo']):.2f}% |"
    )
    lines.append("")

    lines.append("## 3. 逐局配对统计显著性检验（10,000 Bootstrap 95% CI & Exact McNemar）")
    lines.append("")
    lines.append("| 配对比较 (B vs A) | 协议 | n | B vs A | ΔSR [95% CI] (pp) | W / L / T | McNemar p | 显著 |")
    lines.append("| :--- | :---: | ---: | :---: | :---: | :---: | ---: | :---: |")
    for pair, proto, st in comparisons:
        sig = "★" if st["significant"] else ""
        lines.append(
            f"| `{pair}` | `{proto}` | {st['n']} | {100*st['sr_b']:.2f}% vs {100*st['sr_a']:.2f}% | "
            f"`{st['delta_pp']:+.2f}` `[{st['ci_lo_pp']:+.2f}, {st['ci_hi_pp']:+.2f}]` | "
            f"{st['wins']}/{st['losses']}/{st['ties']} | {_fmt_p(st['mcnemar_p'])} | {sig} |"
        )
    lines.append("")

    lines.append("## 4. 训练曲线与离线指标轨迹（8 Epochs，2× RTX A6000 DDP）")
    lines.append("")
    lines.append("| Epoch | Steps | Train Loss | Val Cross MSE10 ↓ | Val Grip Acc ↑ | Align Cos ↑ | Wrong Ratio ↑ | No-Demo Ratio ↑ | Max W | Time (s) |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for h in metrics["history"]:
        v = h["val"]
        star = " ★" if h["epoch"] == best_ep else ""
        lines.append(
            f"| {h['epoch']}{star} | {h['global_step']:,} | {h['train_loss']:.5f} | "
            f"{v['ddim']['cross']['action10_mse']:.5f} | {100*v['ddim']['cross']['grip_sign_acc']:.2f}% | "
            f"{v['losses']['align_cos_sim']:.4f} | {v['wrong_demo_ratio']:.2f}× | "
            f"{v['no_demo_ratio']:.2f}× | {v['losses']['max_w']:.3f} | {h['train_sec']:.0f} |"
        )
    lines.append("")

    lines.append("## 5. 分任务闭环成功率对比（Default 500 & Oracle-GT 331）")
    lines.append("")
    tasks = sorted({t for t, _ in e20_1_protos["default"].keys()})
    lines.append("| 未见任务 | Default: E20_1 | Default: E20 G2 | Default: BPP RGB | Oracle-GT: E20_1 | Oracle-GT: E20 G2 | Oracle-GT: BPP RGB |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for t in tasks:
        def _tsr(protos_map: Dict[Tuple[str, int], Dict[str, Any]], task_name: str) -> str:
            sub = [v["ok"] for (tk, _), v in protos_map.items() if tk == task_name]
            if not sub:
                return "—"
            return f"{100.0 * sum(sub) / len(sub):.1f}%"

        lines.append(
            f"| {_short_task(t)} | **{_tsr(e20_1_protos['default'], t)}** | {_tsr(e20_g2_protos['default'], t)} | {_tsr(bpp_protos['default'], t)} | "
            f"**{_tsr(e20_1_protos['oracle_gt'], t)}** | {_tsr(e20_g2_protos['oracle_gt'], t)} | {_tsr(bpp_protos['oracle_gt'], t)} |"
        )
    lines.append("")

    lines.append("## 6. Default (500 局) 物理失败类型分解")
    lines.append("")
    ftypes = [
        ("success", "Success"),
        ("step1_only_timeout", "Step-1 Only Timeout"),
        ("step1_regressed", "Step-1 Regressed"),
        ("wrong_task_executed", "Wrong Task"),
        ("grasped_no_subgoal", "Moved Obj / No Subgoal"),
        ("never_grasped_or_approach_fail", "Never Grasped / Approach"),
    ]
    lines.append("| 模型 | " + " | ".join(lbl for _, lbl in ftypes) + " |")
    lines.append("| :--- | " + " | ".join("---:" for _ in ftypes) + " |")
    lines.append(
        "| **E20_1 (`E19 G2` Aligned)** | "
        + " | ".join(f"{100.0 * fail_counts[k] / 500:.1f}%" for k, _ in ftypes)
        + " |"
    )
    lines.append(
        "| E20 (`E19 G2` Original) | "
        + " | ".join(f"{100.0 * g2_fail_counts[k] / 500:.1f}%" for k, _ in ftypes)
        + " |"
    )
    lines.append("")

    report_path = out_dir / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n")
    print(f"[E20_1 Report] Wrote {report_path} and {out_dir / 'summary.json'}", flush=True)
    return report_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--policy-dir",
        type=Path,
        default=E20_1_OUTPUT_DIR / "policies" / "e19_g2_aligned",
    )
    p.add_argument(
        "--eval-root",
        type=Path,
        default=E20_1_OUTPUT_DIR / "eval" / "e19_g2_aligned",
    )
    p.add_argument("--out-dir", type=Path, default=E20_1_OUTPUT_DIR)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_report(policy_dir=args.policy_dir, eval_root=args.eval_root, out_dir=args.out_dir)
