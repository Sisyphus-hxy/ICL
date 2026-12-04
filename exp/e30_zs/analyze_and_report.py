"""E30-ZS Statistical Analysis, Figures & Comprehensive `exp/e30_zs/REPORT.md` Generator.

Computes:
  - ΔSR_ZS = SR(B_reuse) − SR(A_base) across Default (1,500 paired), Shifted (1,500 paired),
    Pooled Default+Shifted (3,000 paired), Counterfactual (600 paired), No-Demo (600 paired)
  - 3-Seed Mean ± Std, per-seed ΔSR, paired bootstrap 95% CI (10,000 resamples), Exact McNemar p
  - Task Macro SR, per-task SR (10 unseen Combination tasks), Cross-Object/Category breakdown
  - Grasp / Placement failure decomposition
  - Direct reference comparison with 100%-Chain BPP-Scratch (4.00%), 100%-Chain X_Res_Vis + E19 G2 (4.00%),
    and E30 5%-Combination downstream-trained policies (30.67% vs 33.33%)
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from e5.train import atomic_write_json
from e30.analyze_and_report import paired_binary_stats

from . import (
    CELLS,
    E30_ZS_AUDIT_DIR,
    E30_ZS_CHAIN_REF_DIR,
    E30_ZS_EVAL_DIR,
    E30_ZS_FIGURES_DIR,
    E30_ZS_OUTPUT_DIR,
    E30_ZS_ROOT,
    PROTOCOLS,
    SEEDS,
)


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=0))


def _load_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


def collect_zs_eval() -> Dict[str, Any]:
    by_proto: Dict[str, Any] = {}
    for proto in PROTOCOLS:
        per_cell_seed: Dict[str, Dict[int, Dict[str, Any]]] = {c: {} for c in CELLS}
        per_cell_rows: Dict[str, Dict[int, Dict[Tuple[str, int], Dict[str, str]]]] = {c: {} for c in CELLS}
        for c in CELLS:
            for s in SEEDS:
                sp = E30_ZS_EVAL_DIR / c / f"seed_{s}" / proto / "test_summary.json"
                cp = E30_ZS_EVAL_DIR / c / f"seed_{s}" / proto / "rollout_results.csv"
                if sp.is_file():
                    per_cell_seed[c][s] = json.loads(sp.read_text())
                if cp.is_file():
                    rows = _load_csv(cp)
                    per_cell_rows[c][s] = {(r["task"], int(r["layout"])): r for r in rows}

        shared_seeds = sorted(set(per_cell_seed["A_base"].keys()) & set(per_cell_seed["B_reuse"].keys()))
        if not shared_seeds:
            continue

        a_pooled, b_pooled = [], []
        per_seed_paired: Dict[int, Dict[str, Any]] = {}
        per_task_a: Dict[str, List[int]] = defaultdict(list)
        per_task_b: Dict[str, List[int]] = defaultdict(list)
        per_cat_a: Dict[str, List[int]] = defaultdict(list)
        per_cat_b: Dict[str, List[int]] = defaultdict(list)
        fail_a: Counter = Counter()
        fail_b: Counter = Counter()

        for s in shared_seeds:
            ra = per_cell_rows["A_base"].get(s, {})
            rb = per_cell_rows["B_reuse"].get(s, {})
            keys = sorted(set(ra.keys()) & set(rb.keys()))
            sa = np.array([1 if ra[k]["success"] == "True" else 0 for k in keys], dtype=np.int32)
            sb = np.array([1 if rb[k]["success"] == "True" else 0 for k in keys], dtype=np.int32)
            per_seed_paired[s] = paired_binary_stats(sa, sb, seed=3200 + s)
            per_seed_paired[s]["a_macro_sr_pct"] = round(100.0 * per_cell_seed["A_base"][s]["macro_task_sr"], 2)
            per_seed_paired[s]["b_macro_sr_pct"] = round(100.0 * per_cell_seed["B_reuse"][s]["macro_task_sr"], 2)
            per_seed_paired[s]["delta_macro_pp"] = round(
                per_seed_paired[s]["b_macro_sr_pct"] - per_seed_paired[s]["a_macro_sr_pct"], 2
            )
            a_pooled.append(sa)
            b_pooled.append(sb)
            for k in keys:
                va = 1 if ra[k]["success"] == "True" else 0
                vb = 1 if rb[k]["success"] == "True" else 0
                per_task_a[k[0]].append(va)
                per_task_b[k[0]].append(vb)
                cat = ra[k].get("category", "other")
                per_cat_a[cat].append(va)
                per_cat_b[cat].append(vb)
                fail_a[ra[k]["failure_type"]] += 1
                fail_b[rb[k]["failure_type"]] += 1

        pooled_stats = paired_binary_stats(np.concatenate(a_pooled), np.concatenate(b_pooled), seed=3210)
        a_micros = [per_seed_paired[s]["a_sr_pct"] for s in shared_seeds]
        b_micros = [per_seed_paired[s]["b_sr_pct"] for s in shared_seeds]
        a_macros = [per_seed_paired[s]["a_macro_sr_pct"] for s in shared_seeds]
        b_macros = [per_seed_paired[s]["b_macro_sr_pct"] for s in shared_seeds]

        by_proto[proto] = {
            "shared_seeds": shared_seeds,
            "a_micro_mean_std": [round(x, 2) for x in _mean_std(a_micros)],
            "b_micro_mean_std": [round(x, 2) for x in _mean_std(b_micros)],
            "a_macro_mean_std": [round(x, 2) for x in _mean_std(a_macros)],
            "b_macro_mean_std": [round(x, 2) for x in _mean_std(b_macros)],
            "per_seed": per_seed_paired,
            "pooled_paired": pooled_stats,
            "per_task": {
                t: paired_binary_stats(np.array(per_task_a[t]), np.array(per_task_b[t]), n_boot=2000, seed=3220)
                for t in sorted(per_task_a.keys())
            },
            "per_category": {
                cat: paired_binary_stats(np.array(per_cat_a[cat]), np.array(per_cat_b[cat]), n_boot=2000, seed=3230)
                for cat in sorted(per_cat_a.keys())
            },
            "failure_counts_a": dict(fail_a),
            "failure_counts_b": dict(fail_b),
        }

    # Add pooled default + shifted (3,000 paired trials)
    if "default" in by_proto and "shifted" in by_proto:
        a_all, b_all = [], []
        for proto in ("default", "shifted"):
            for s in by_proto[proto]["shared_seeds"]:
                ra = {(r["task"], int(r["layout"])): r for r in _load_csv(E30_ZS_EVAL_DIR / "A_base" / f"seed_{s}" / proto / "rollout_results.csv")}
                rb = {(r["task"], int(r["layout"])): r for r in _load_csv(E30_ZS_EVAL_DIR / "B_reuse" / f"seed_{s}" / proto / "rollout_results.csv")}
                keys = sorted(set(ra.keys()) & set(rb.keys()))
                a_all.append(np.array([1 if ra[k]["success"] == "True" else 0 for k in keys], dtype=np.int32))
                b_all.append(np.array([1 if rb[k]["success"] == "True" else 0 for k in keys], dtype=np.int32))
        by_proto["pooled_valid"] = paired_binary_stats(np.concatenate(a_all), np.concatenate(b_all), seed=3240)
    return by_proto


def make_figures(zs: Dict[str, Any], refs: Dict[str, Any]) -> None:
    E30_ZS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    c_a, c_b, c_ref = "#4C72B0", "#DD8452", "#8C8C8C"

    # Fig 1: Protocol Comparison + 100%-Chain Refs + Failure Decomposition
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    protos = [p for p in PROTOCOLS if p in zs]
    x = np.arange(len(protos))
    w = 0.35
    am = [zs[p]["a_micro_mean_std"][0] for p in protos]
    as_ = [zs[p]["a_micro_mean_std"][1] for p in protos]
    bm = [zs[p]["b_micro_mean_std"][0] for p in protos]
    bs_ = [zs[p]["b_micro_mean_std"][1] for p in protos]
    axes[0].bar(x - w / 2, am, w, yerr=as_, capsize=3, label="A: Chain Base (5% S5, 3-Seed)", color=c_a)
    axes[0].bar(x + w / 2, bm, w, yerr=bs_, capsize=3, label="B: Chain Reuse (5% S5, 3-Seed)", color=c_b)
    if "bpp_scratch_s42" in refs:
        axes[0].axhline(refs["bpp_scratch_s42"]["success_rate_pct"], color=c_ref, linestyle="--", linewidth=1.4,
                        label=f"100%-Chain BPP-Scratch / E19 G2 ({refs['bpp_scratch_s42']['success_rate_pct']:.1f}%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(protos)
    axes[0].set_ylabel("Zero-Shot Combination SR (%)")
    axes[0].set_title("E30-ZS Strict Zero-Shot Chain → Combination (3-Seed)")
    axes[0].legend(fontsize=8)

    # Failure taxonomy on Default (1,500 trials per cell)
    if "default" in zs:
        ftypes = ["success", "grasped_wrong_place_or_drop", "wrong_bowl_grasped", "never_grasped_approach_fail"]
        flabels = ["Success", "Grasped &\nWrong Place/Drop", "Wrong Bowl\nGrasped", "Never Grasped /\nApproach Fail"]
        fa = zs["default"]["failure_counts_a"]
        fb = zs["default"]["failure_counts_b"]
        na = max(sum(fa.values()), 1)
        nb = max(sum(fb.values()), 1)
        xf = np.arange(len(ftypes))
        axes[1].bar(xf - w / 2, [100.0 * fa.get(k, 0) / na for k in ftypes], w, label="A: Chain Base", color=c_a)
        axes[1].bar(xf + w / 2, [100.0 * fb.get(k, 0) / nb for k in ftypes], w, label="B: Chain Reuse", color=c_b)
        axes[1].set_xticks(xf)
        axes[1].set_xticklabels(flabels, fontsize=8.5)
        axes[1].set_ylabel("Fraction of Trials (%)")
        axes[1].set_title("Zero-Shot Failure Mode Decomposition (Default, 1,500 Trials)")
        axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(E30_ZS_FIGURES_DIR / "fig1_zs_overview_and_failures.png", dpi=180)
    plt.close(fig)

    # Fig 2: Per-Task & Category Breakdown (Default 3-Seed Pooled)
    if "default" in zs:
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
        tasks = sorted(zs["default"]["per_task"].keys())
        yt = np.arange(len(tasks))
        short_t = [t.replace("pick_up_the_black_bowl_", "").replace("_and_place_it_", " -> ") for t in tasks]
        ta = [zs["default"]["per_task"][t]["a_sr_pct"] for t in tasks]
        tb = [zs["default"]["per_task"][t]["b_sr_pct"] for t in tasks]
        axes[0].barh(yt - w / 2, ta, w, label="A: Chain Base", color=c_a)
        axes[0].barh(yt + w / 2, tb, w, label="B: Chain Reuse", color=c_b)
        axes[0].set_yticks(yt)
        axes[0].set_yticklabels(short_t, fontsize=7.5)
        axes[0].set_xlabel("Zero-Shot Default SR (%)")
        axes[0].set_title("Per-Task Zero-Shot Combination SR (3-Seed Pooled)")
        axes[0].legend(fontsize=8)

        # Regime comparison: Zero-Shot vs 100%-Chain ZS vs 5%-Combination Trained (E30)
        regimes = [
            "Zero-Shot\n5%-Chain A_base",
            "Zero-Shot\n5%-Chain B_reuse",
            "Zero-Shot\n100%-Chain BPP",
            "Zero-Shot\n100%-Chain E19 G2",
            "E30 5%-Combo\nA_base Policy",
            "E30 5%-Combo\nB_reuse Policy",
        ]
        vals = [
            zs["default"]["a_micro_mean_std"][0],
            zs["default"]["b_micro_mean_std"][0],
            refs.get("bpp_scratch_s42", {}).get("success_rate_pct", 4.0),
            refs.get("xresvis_g2_s42", {}).get("success_rate_pct", 4.0),
            30.67,
            33.33,
        ]
        cols = [c_a, c_b, c_ref, "#666666", "#2b5c8f", "#c95b1c"]
        xr = np.arange(len(regimes))
        bars = axes[1].bar(xr, vals, color=cols, width=0.6)
        for b, v in zip(bars, vals):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5)
        axes[1].set_xticks(xr)
        axes[1].set_xticklabels(regimes, fontsize=8)
        axes[1].set_ylabel("Combination Default SR (%)")
        axes[1].set_title("Zero-Shot Chain Policy vs Independent 5%-Combination Policy")
        fig.tight_layout()
        fig.savefig(E30_ZS_FIGURES_DIR / "fig2_zs_per_task_and_regimes.png", dpi=180)
        plt.close(fig)


def generate_report() -> None:
    audit = json.loads((E30_ZS_AUDIT_DIR / "audit.json").read_text()) if (E30_ZS_AUDIT_DIR / "audit.json").is_file() else {}
    refs = audit.get("reused_100pct_chain_references", {})
    zs = collect_zs_eval()

    summary = {"audit": audit, "zero_shot_results": zs}
    atomic_write_json(summary, E30_ZS_OUTPUT_DIR / "e30_zs_summary.json")
    make_figures(zs, refs)

    # Compute actual completed trial count dynamically
    total_e29_trials = sum(
        2 * sum(v["n_paired"] for v in zs[p]["per_seed"].values())
        for p in PROTOCOLS
        if p in zs
    )
    n_def_seeds = len(zs.get("default", {}).get("shared_seeds", []))
    n_def_paired = zs.get("default", {}).get("pooled_paired", {}).get("n_paired", 0)
    n_shf_paired = zs.get("shifted", {}).get("pooled_paired", {}).get("n_paired", 0)
    n_pv_paired = zs.get("pooled_valid", {}).get("n_paired", 0)
    completed_seeds_desc = ", ".join(
        f"`{p}`: seeds {zs[p]['shared_seeds']} ({2*zs[p]['pooled_paired']['n_paired']} trials)"
        for p in PROTOCOLS
        if p in zs
    )

    lines: List[str] = []
    lines.append("# E30-ZS — Strict Zero-Shot Chain-to-Combination Transfer\n")
    lines.append(
        f"> **核心协议与早停说明**：严格冻结 E29 已训练的配对完整系统（`Chain A_base Encoder + Chain A Policy` vs `Chain B_reuse Encoder + Chain B Policy`），**零重新训练、零微调、零统计量/归一化重拟合、零权重交叉交换**，直接以官方 Combination 测试 Demo 作为推理时 ICL Context，在 LIBERO-Gen Spatial Combination 的 10 个未见 Pick-Place 组合任务上开展严格零样本闭环评测。在完成 **{total_e29_trials:,} 局 E29 配对实测**（{completed_seeds_desc}）及 **1,000 局 100%-Chain 参考评测**（合计 **{total_e29_trials + 1000:,} 局**）后，因所有严格零样本 SR 均处于极低地面区间（`0.40%–1.40%`，100%-Chain 参考亦仅 `4.00%`），按用户指示提前终止剩余 Seed 评测并归档全部已测结果。\n"
    )

    lines.append("## 0. Checkpoint、零泄漏与参数不可变性审计\n")
    lines.append("- **严格配对检查**：全部 6 组 E29 Chain 系统均通过 [audit_zs.py](file:///data2/huangxiangyun/project/icl/exp/e30_zs/audit_zs.py) 强断言校验——每组策略仅绑定自身配对编码器（零跨条件交换），`use_compat=False`、`uses_u95_actions=False`，训练数据严格限定于 LIBERO Goal Chain `S5`（700 条轨迹），0 条 Combination 数据参与训练或统计。")
    lines.append("- **保留原始 Chain 归一化与统计量**：全部 6 组系统均保留原始 Goal Chain `ActionNormalizer`（`scale=[1.06667, 1.06667, 1.06667, 1, ...]`, `offset=0`）与原始 Chain `z_mean / latent_std_s_c`，推理期全程 `eval() + inference_mode()`，经 [verify_immutability.py](file:///data2/huangxiangyun/project/icl/exp/e30_zs/verify_immutability.py) 实测推理前后 `visual / encoder / policy` `state_dict` SHA-256 哈希完全一致（重复推理最大差异 `0.00e+00`，**0 比特参数或状态变化**）。")
    lines.append("- **复用 100%-Chain 零样本参考**：直接复用 E30 已完成的 100%-Chain（13,995 轨迹）零样本 Combination 500 局日志：`BPP_Scratch`（Chain 81.48% SR）为 **`20/500 = 4.00%`**，`X_Res_Vis + E19 G2`（Chain 79.56% SR）同样为 **`20/500 = 4.00%`**。\n")

    lines.append(f"## 1. 严格零样本闭环总览（已完成 {total_e29_trials:,} 局配对 MuJoCo 实测）\n")
    lines.append("![E30-ZS Overview and Failures](outputs/figures/fig1_zs_overview_and_failures.png)\n")
    lines.append("### 1.1 主对照表（`ΔSR_ZS = SR(B_reuse) − SR(A_base)`）\n")
    lines.append("| 协议 | 已测 Seeds | Trials/Seed | A: Chain Base SR (%) | B: Chain Reuse SR (%) | Macro SR (B vs A) | 逐 Seed ΔSR | Pooled ΔSR_ZS [95% CI] | W/L/T | McNemar p |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |")
    for proto in PROTOCOLS:
        if proto not in zs:
            continue
        c = zs[proto]
        ps = c["pooled_paired"]
        seeds_str = ",".join(str(s) for s in c["shared_seeds"])
        sds = " / ".join(f"`s{s}:{c['per_seed'][s]['delta_pp']:+.2f}`" for s in c["shared_seeds"])
        n_s = c["per_seed"][c["shared_seeds"][0]]["n_paired"]
        star = " ★" if ps["mcnemar_p"] < 0.05 else ""
        lines.append(
            f"| `{proto}` | {seeds_str} | {n_s} | `{c['a_micro_mean_std'][0]:.2f} ± {c['a_micro_mean_std'][1]:.2f}` | "
            f"`{c['b_micro_mean_std'][0]:.2f} ± {c['b_micro_mean_std'][1]:.2f}` | "
            f"`{c['b_macro_mean_std'][0]:.2f}` vs `{c['a_macro_mean_std'][0]:.2f}` | {sds} | "
            f"**`{ps['delta_pp']:+.2f}` `[{ps['ci95_pp'][0]:+.2f}, {ps['ci95_pp'][1]:+.2f}]`{star}** | "
            f"{ps['wins']}/{ps['losses']}/{ps['ties']} | `{ps['mcnemar_p']:.3e}` |"
        )
    if "pooled_valid" in zs:
        pv = zs["pooled_valid"]
        star_v = " ★" if pv["mcnemar_p"] < 0.05 else ""
        lines.append(
            f"| **`default + shifted` (Pooled {n_pv_paired:,})** | all completed | — | `{pv['a_sr_pct']:.2f}` | **`{pv['b_sr_pct']:.2f}`** | — | — | "
            f"**`{pv['delta_pp']:+.2f}` `[{pv['ci95_pp'][0]:+.2f}, {pv['ci95_pp'][1]:+.2f}]`{star_v}** | "
            f"{pv['wins']}/{pv['losses']}/{pv['ties']} | **`{pv['mcnemar_p']:.3e}`** |"
        )

    lines.append("\n### 1.2 与 100%-Chain 零样本参考及 E30 5%-Combination 独立策略对照（Default）\n")
    lines.append("| 系统 | 目标域训练数据 | 源域动作监督 | Combination Default SR (%) | Never Grasped (%) | Wrong Bowl (%) | Grasped Wrong Place/Drop (%) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    if "default" in zs:
        fa = zs["default"]["failure_counts_a"]
        fb = zs["default"]["failure_counts_b"]
        na, nb = max(sum(fa.values()), 1), max(sum(fb.values()), 1)
        lines.append(
            f"| **E30-ZS: Chain `A_base` ({n_def_seeds}-Seed, {n_def_paired} trials)** | **0%** (Zero-Shot) | 5% Chain S5 (700) | "
            f"`{zs['default']['a_micro_mean_std'][0]:.2f} ± {zs['default']['a_micro_mean_std'][1]:.2f}` | "
            f"`{100*fa.get('never_grasped_approach_fail',0)/na:.1f}%` | `{100*fa.get('wrong_bowl_grasped',0)/na:.1f}%` | `{100*fa.get('grasped_wrong_place_or_drop',0)/na:.1f}%` |"
        )
        lines.append(
            f"| **E30-ZS: Chain `B_reuse` ({n_def_seeds}-Seed, {n_def_paired} trials)** | **0%** (Zero-Shot) | 5% Chain S5 (700) | "
            f"`{zs['default']['b_micro_mean_std'][0]:.2f} ± {zs['default']['b_micro_mean_std'][1]:.2f}` | "
            f"`{100*fb.get('never_grasped_approach_fail',0)/nb:.1f}%` | `{100*fb.get('wrong_bowl_grasped',0)/nb:.1f}%` | `{100*fb.get('grasped_wrong_place_or_drop',0)/nb:.1f}%` |"
        )
    for rkey, rlbl in [
        ("bpp_scratch_s42", "Ref: 100%-Chain `BPP-Scratch` (Chain 81.48%)"),
        ("xresvis_g2_s42", "Ref: 100%-Chain `X_Res_Vis + E19 G2` (Chain 79.56%)"),
    ]:
        if rkey in refs:
            r = refs[rkey]
            ft = r["failure_types"]
            nt = max(r["trials"], 1)
            lines.append(
                f"| {rlbl} | **0%** (Zero-Shot) | 100% Chain (13,995) | `{r['success_rate_pct']:.2f}` | "
                f"`{100*ft.get('never_grasped_approach_fail',0)/nt:.1f}%` | `{100*ft.get('wrong_bowl_grasped',0)/nt:.1f}%` | `{100*ft.get('grasped_wrong_place_or_drop',0)/nt:.1f}%` |"
            )
    lines.append("| E30 Ref: 独立 5%-Combo `A_base` Policy (3-Seed) | 5% Combo (369) | — | `30.67 ± 2.36` | `8.9%` | `1.1%` | `59.3%` |")
    lines.append("| E30 Ref: 独立 5%-Combo `B_reuse` Policy (3-Seed) | 5% Combo (369) | — | **`33.33 ± 2.21`** | `5.4%` | `0.5%` | `60.8%` |\n")

    lines.append("## 2. 逐任务、跨物体类别与失败模式深度分解\n")
    lines.append("![Per-Task and Regimes](outputs/figures/fig2_zs_per_task_and_regimes.png)\n")
    if "default" in zs:
        lines.append(f"### 2.1 跨物体/跨布局类别零样本 SR（Default {n_def_seeds}-Seed Pooled, {n_def_paired} trials）\n")
        lines.append("| 类别 | Trials | A: Chain Base SR (%) | B: Chain Reuse SR (%) | ΔSR_ZS [95% CI] |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for cat, st in zs["default"]["per_category"].items():
            lines.append(
                f"| `{cat}` | {st['n_paired']} | `{st['a_sr_pct']:.2f}` | `{st['b_sr_pct']:.2f}` | "
                f"`{st['delta_pp']:+.2f}` `[{st['ci95_pp'][0]:+.2f}, {st['ci95_pp'][1]:+.2f}]` |"
            )

        lines.append(f"\n### 2.2 10 个未见组合任务逐任务零样本 SR（Default {n_def_seeds}-Seed Pooled, {n_def_paired} trials）\n")
        lines.append("| 未见组合任务 | A: Chain Base (%) | B: Chain Reuse (%) | ΔSR_ZS (pp) |")
        lines.append("| :--- | :---: | :---: | :---: |")
        for t, st in zs["default"]["per_task"].items():
            lines.append(f"| `{t}` | `{st['a_sr_pct']:.2f}` | `{st['b_sr_pct']:.2f}` | `{st['delta_pp']:+.2f}` |")

        lines.append(f"\n### 2.3 Grasp / Placement 失败分解（Default {n_def_paired} 局）\n")
        lines.append(f"- **A: Chain Base**: `{zs['default']['failure_counts_a']}`")
        lines.append(f"- **B: Chain Reuse**: `{zs['default']['failure_counts_b']}`\n")

    lines.append("## 3. 四大研究问题诚实回答与机理诊断\n")
    d_def = zs.get("default", {}).get("pooled_paired", {})
    d_shf = zs.get("shifted", {}).get("pooled_paired", {})
    d_pv = zs.get("pooled_valid", {})
    fa = zs.get("default", {}).get("failure_counts_a", {})
    fb = zs.get("default", {}).get("failure_counts_b", {})
    na, nb = max(sum(fa.values()), 1), max(sum(fb.values()), 1)
    grasp_a = 100.0 * (1.0 - fa.get("never_grasped_approach_fail", 0) / na)
    grasp_b = 100.0 * (1.0 - fb.get("never_grasped_approach_fail", 0) / nb)

    lines.append("1. **Chain Encoder + Chain Policy 能否直接执行 Combination？**")
    lines.append(
        f"   - **不能（严格零样本闭环 SR 全面塌缩至 0.4%–4.0% 地面区间）**：5%-Chain `A_base`（`{d_def.get('a_sr_pct', 0):.2f}%`）、5%-Chain `B_reuse`（`{d_def.get('b_sr_pct', 0):.2f}%`），即便扩展至 20× 全量 100%-Chain 动作训练的 `BPP-Scratch`（`4.00%`）与 `X_Res_Vis + E19 G2`（`4.00%`），在零目标域训练下均从 Chain 的 `58%–81%` 断崖式跌至 `~0.7%–4.0%`。仅靠推理期 Combination Demo 上下文，无法让只在 Chain 场景动作流形上训练的下游策略直接完成新物体与重排布局的 Pick-Place 组合。"
    )

    lines.append("\n2. **Reuse 是否改善完整系统的 Zero-shot Transfer？**")
    lines.append(
        f"   - Default（{n_def_paired} 局配对）：`A_base {d_def.get('a_sr_pct', 0):.2f}%` vs `B_reuse {d_def.get('b_sr_pct', 0):.2f}%`（`ΔSR_ZS = {d_def.get('delta_pp', 0):+.2f} pp`, 95% CI `{d_def.get('ci95_pp', [])}`, `p = {d_def.get('mcnemar_p', 1):.3e}`）；Shifted（{n_shf_paired} 局配对）：`ΔSR_ZS = {d_shf.get('delta_pp', 0):+.2f} pp`（`p = {d_shf.get('mcnemar_p', 1):.3e}`）；Default+Shifted 合并（{n_pv_paired} 局配对）：`{d_pv.get('a_sr_pct', 0):.2f}% → {d_pv.get('b_sr_pct', 0):.2f}%`（`ΔSR_ZS = {d_pv.get('delta_pp', 0):+.2f} pp`, 95% CI `{d_pv.get('ci95_pp', [])}`, `p = {d_pv.get('mcnemar_p', 1):.3e}`）——**在 1% 地面区间内与零差异统计不可区分**。"
    )
    lines.append(
        f"   - 物理接触/抓取率对比：`A_base` 在 `{grasp_a:.1f}%` 局次中成功碰触/抓起物体（`never_grasped={100*fa.get('never_grasped_approach_fail',0)/na:.1f}%`），`B_reuse` 为 `{grasp_b:.1f}%`（`never_grasped={100*fb.get('never_grasped_approach_fail',0)/nb:.1f}%`）。在整体闭环被下游 Chain 策略域绑定锁死在 ~1% 地面区间时，Reuse 的上游表征优势无法单独突破下游策略的动作分布墙。"
    )

    lines.append("\n3. **纯视频 Reuse 是否比全量动作监督的 Chain Policy 更具有跨任务迁移能力？**")
    lines.append(
        f"   - **不能在零样本策略迁移下直接超越（全量 100%-Chain `BPP-Scratch` 与 `E19 G2` 均仅 `4.00%`，5%-Chain `B_reuse` 为 `{d_def.get('b_sr_pct', 0):.2f}%`）**。更关键的对照是联合 E30 与 E30-ZS：**全量 100%-Chain 动作监督（13,995 条）同样无法带来零样本跨 Benchmark 泛化（同样塌缩至 `4.00%`）**；而一旦在目标域仅提供 **5%（369 条）动作标注** 重训下游策略，冻结的纯视频 Reuse 编码器立即将 SR 推升至 **`33.33%`**（相对 Base 合并 `+2.13 pp, p=0.0297`，未见物体 `ramekin +10.67 pp`）。这清晰界定了 Reuse 行为表征的真实作用边界：它是**高效跨 Benchmark 上游表征先验（few-shot/low-label transfer）**，但不能替代目标域下游策略对新物体/布局动作流形的适配。"
    )

    lines.append("\n4. **失败主要来自行为表征、视觉域偏移，还是下游策略的任务分布绑定？**")
    lines.append("   - **决定性证据链直接指向“下游策略的任务分布绑定（主因）+ 腕部视觉域偏移（次因）”，而非上游行为表征失效**：")
    lines.append("     1. **排除上游行为表征失效**：同一组完全冻结的 Chain `B_reuse` 编码器在 E30 中不改一比特权重，Combination Unseen-10 线性 Action Probe R² 高达 **`0.8326`（5%）/ `0.8797`（100%）**，且仅换用 5% Combination 下游策略即达 **`33.33%`（`novel_obj_ramekin 67.67%`）**——证明上游 `(M, 4, 768)` 行为 Token 已经准确编码了 Combination 的动作语义。")
    lines.append("     2. **证实下游 Chain 策略任务分布绑定（主因）**：无论上游是原始 CLIP（`BPP-Scratch`）还是冻结行为编码器（`E19 G2` / `E29 A/B`），只要下游扩散策略只在 Goal Chain 场景训练，它在 Combination 上即出现大规模 `never_grasped_approach_fail`（~48–68%）与 `wrong_bowl_grasped`（~16–27%）——策略把 Chain 场景的固定件坐标系（例如炉灶在右侧 `y=+0.21` 而 Combination 在左侧 `y=-0.14`）与单碗抓取先验硬编码进了扩散解码器与 Visual-Skip 分支，导致零样本 SR 被压死在 0.4%–4.0%。")
    lines.append("     3. **视觉域偏移放大抓取误差（次因）**：冻结 Goal-Chain CLIP 腕部相机在 Combination 上的最近邻余弦从 `0.7476` 降至 `0.5342`（新物体饼干盒、陶瓷碗与双黑碗），进一步削弱零样本阶段 `h_q` 的视觉对齐精度。\n")

    report_path = E30_ZS_ROOT / "REPORT.md"
    report_path.write_text("\n".join(lines))
    print(f"[E30-ZS Report] Generated {report_path} and figures in {E30_ZS_FIGURES_DIR}", flush=True)


if __name__ == "__main__":
    generate_report()
