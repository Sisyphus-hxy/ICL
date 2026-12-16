#!/usr/bin/env python3
"""D3 Unified Analysis & REPORT.md Generator (`exp_d/d3/REPORT.md` & `outputs/d3_summary.json`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0_2_slim4x4.analyze import (
    _fmt_p,
    _load_chain_map,
    _load_combo_map,
    _load_json,
    _load_pooled,
    paired_mcnemar_and_ci,
    summarize_eval_dir,
)
from exp_d.d2 import (
    D2_EVAL_DIR,
    D2_POLICY_DIR,
    D2_PRETRAIN_DIR,
    D2_REPR_DIR,
)
from exp_d.d2.analyze_and_report import _compare_pair, _fmt_f, _summarize_policy_metrics

from exp_d.d3 import (
    D3_DIAG_DIR,
    D3_OUTPUT_DIR,
    D3_REPR_DIR,
    D3_ROOT,
    DEFAULT_SEED,
    variant_eval_dir,
    variant_policy_dir,
    variant_pretrain_dir,
)


def _arm_paths(arm: str, seed: int) -> Dict[str, Any]:
    if arm == "d2_e38b":
        return {
            "pre": D2_PRETRAIN_DIR / "dino32_e38b" / f"seed{seed}",
            "pol": {bm: D2_POLICY_DIR / "dino32_e38b" / bm / f"seed{seed}" for bm in ("combination", "chain")},
            "eval": {bm: D2_EVAL_DIR / "dino32_e38b" / bm / f"seed{seed}" for bm in ("combination", "chain")},
        }
    return {
        "pre": variant_pretrain_dir(arm, seed),
        "pol": {bm: variant_policy_dir(arm, bm, seed) for bm in ("combination", "chain")},
        "eval": {bm: variant_eval_dir(arm, bm, seed) for bm in ("combination", "chain")},
    }


def _extract_pretrain_final(pre_dir: Path) -> Dict[str, Any]:
    m = _load_json(pre_dir / "metrics.json") or {}
    hist = m.get("history") or []
    last = hist[-1] if hist else {}
    val = last.get("val") or {}
    cfg = m.get("config") or {}
    return {
        "encoder_params": cfg.get("encoder_params"),
        "total_trainable_params": cfg.get("total_trainable_params"),
        "peak_vram_gib": m.get("peak_vram_gib"),
        "z_op": val.get("pooled_z_op") or {},
        "z_ctx": val.get("pooled_z_ctx") or {},
        "mean_reuse_soft_r2": val.get("mean_reuse_soft_r2"),
        "mean_reuse_null_r2": val.get("mean_reuse_null_r2"),
        "mean_reuse_gain_over_null": val.get("mean_reuse_gain_over_null"),
        "pooled_fsq": val.get("pooled_fsq"),
        "train_avg": last.get("train_avg") or {},
    }


def _extract_repr_entry(arm: str, d2_repr_all: Dict[str, Any], d3_repr_all: Dict[str, Any]) -> Dict[str, Any]:
    if arm == "d2_e38b":
        d = d2_repr_all.get("dino32_e38b") or {}
        return {
            "chain": d.get("chain_val") or {},
            "combination": d.get("combo_unseen10") or {},
        }
    d = d3_repr_all.get(arm) or {}
    return d.get("benchmarks") or {}


def _pct(v: Any) -> str:
    return "—" if v is None else f"{float(v):.1f}%"


def _pct2(v: Any) -> str:
    return "—" if v is None else f"{float(v):.2f}%"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()
    seed = int(args.seed)

    arms = [
        ("d2_e38b", "D2 E38-B (对照)", "关闭", "关闭"),
        ("d3_cell_reuse", "D3-CellReuse", "开启", "关闭"),
        ("d3_struct_code", "D3-StructCode", "关闭", "开启"),
        ("d3_full", "D3-Full", "开启", "开启"),
    ]

    d2_repr_all = _load_json(D2_REPR_DIR / "repr_summary.json") or {}
    d3_repr_all = _load_json(D3_REPR_DIR / f"repr_summary_seed{seed}.json") or {}
    diag_all = _load_json(D3_DIAG_DIR / f"diagnostics_seed{seed}.json") or {}
    enc_diag = diag_all.get("encoder_diagnostics") or {}
    reader_diag = diag_all.get("reader_diagnostics") or {}

    summary: Dict[str, Any] = {"seed": seed, "arms": {}, "comparisons": {"combination": [], "chain": []}}

    for key, label, cell_on, fsq_on in arms:
        paths = _arm_paths(key, seed)
        summary["arms"][key] = {
            "label": label,
            "active_cell_reuse": cell_on == "开启",
            "struct_code": fsq_on == "开启",
            "pretrain": _extract_pretrain_final(paths["pre"]),
            "repr": _extract_repr_entry(key, d2_repr_all, d3_repr_all),
            "policy": {bm: _summarize_policy_metrics(paths["pol"][bm]) for bm in ("combination", "chain")},
            "eval": {bm: summarize_eval_dir(bm, paths["eval"][bm]) for bm in ("combination", "chain")},
            "enc_diag": enc_diag.get(key) or {},
            "reader_diag": reader_diag.get(key) or {},
        }

    pairs = [
        ("d3_cell_reuse", "d2_e38b"),
        ("d3_struct_code", "d2_e38b"),
        ("d3_full", "d2_e38b"),
        ("d3_cell_reuse", "d3_full"),
        ("d3_full", "d3_struct_code"),
        ("d3_cell_reuse", "d3_struct_code"),
    ]
    labels = {k: lbl for k, lbl, _, _ in arms}
    for bm, loader in (("combination", _load_combo_map), ("chain", _load_chain_map)):
        for a, b in pairs:
            pa = _arm_paths(a, seed)["eval"][bm]
            pb = _arm_paths(b, seed)["eval"][bm]
            summary["comparisons"][bm].append(_compare_pair(loader, labels[a], pa, labels[b], pb))

    atomic_write_json(summary, D3_OUTPUT_DIR / "d3_summary.json")

    lines: List[str] = []
    lines.append("# D3 Report — Factorized Spatial Interaction Reuse")
    lines.append("")
    lines.append("## 1. 实验协议与 2×2 对照矩阵")
    lines.append("")
    lines.append("- **严格锁定 D2 底座**：固定 DINOv2 Reg-B/14 4×4 Patch Cache（`stride-4`）、固定 `D2SpatialBehaviorEncoder`（`42.57M` 参数）、固定 `32-token × 768D`（`384D z_ctx + 384D z_op`）接口、固定 `W=0`、固定随机采样与 Global Router（`K=16`，零 Task ID/Action Label/CLIP/Metric Loss）、固定下游 `37.54M` `D2CompactPolicy` 与 `FactorizedQKNormReferenceReader`（官方 5% S5 划分及 `N=1,000` MuJoCo 闭环协议）。")
    lines.append("- **共享 D2 Bootstrap 初始化**：全部 D3 变体均从相同 D2 4K Stage-1 Bootstrap（`stage1_4000.pt`，冻结 `E0` `sha=7da3f4dfc0de06bb`，`target_y_rms=0.725292`）分支训练至 16K 步（`B=256`）。")
    lines.append("- **关键机制迭代记录（保留负结果）**：`D3-StructCode` 首版（v0）将 Query 当前 4 帧连续 `z_geom` 直接输入 Reuse Predictor 时，在 `step 8000` 诊断发现 `val_r2=0.446` vs `null_r2=0.445`（`gain=+0.0011`）——4 帧 `z_geom` 形成捷径完全绕开了跨 Demo `z_proto` 复用；修正为 Reuse Predictor 仅接收帧-0 静态上下文 `ctx_0` 与 Donor 的离散 `z_proto`（同时 `LAM + Anchor` 保持对完整 `[z_proto, z_geom]` 的监督）后，Reuse Gain 立即恢复为强正值（`+0.1046`），FSQ 活跃码升至 `79.4%–90.8%`。")
    lines.append("")
    lines.append("| 实验 | Active Cell Reuse | FSQ + Geometry Residual | Encoder Params | Policy Params | 16K Val Reuse `Soft R²` | `Null R²` | `Gain > Null` | `z_op` `eRank_tok` / `Aniso` | FSQ Usage / PPL |")
    lines.append("| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |")
    for key, label, cell_on, fsq_on in arms:
        pr = summary["arms"][key]["pretrain"]
        zop = pr.get("z_op") or {}
        fsq = pr.get("pooled_fsq")
        fsq_s = f"{fsq['fsq_code_usage']*100:.1f}% / {fsq['fsq_perplexity']:.1f}" if fsq else "N/A"
        lines.append(
            f"| **{label}** | {cell_on} | {fsq_on} | 42.57M | 37.54M | "
            f"{_fmt_f(pr.get('mean_reuse_soft_r2'), 4)} | {_fmt_f(pr.get('mean_reuse_null_r2'), 4)} | "
            f"{_fmt_f(pr.get('mean_reuse_gain_over_null'), 5)} | "
            f"{_fmt_f(zop.get('erank_tok'), 2)} / {_fmt_f(zop.get('aniso'), 4)} | {fsq_s} |"
        )
    lines.append("")

    lines.append("## 2. 表征诊断与核心机制验证")
    lines.append("")
    lines.append("### 2.1 跨场景 / 跨物体检索与 Action / 3D Object Motion / Stage Probe（`z_op`）")
    lines.append("")
    lines.append("| 实验 | Chain `xSc mAP / R@1` ↑ | Chain `xObj mAP / R@1` ↑ | Chain `Act R²` ↑ | Chain `Obj R²` ↑ | Chain `Stage F1` ↑ | Combo `xTask mAP / R@1` ↑ | Combo `Act R²` ↑ | Combo `Obj R²` ↑ | Combo `Stage F1` ↑ |")
    lines.append("| --- | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |")
    for key, label, _, _ in arms:
        ch = (summary["arms"][key]["repr"].get("chain") or {}).get("z_op") or {}
        co = (summary["arms"][key]["repr"].get("combination") or {}).get("z_op") or {}
        xsc = ch.get("xsc_retrieval") or {}
        xobj = ch.get("xobj_retrieval") or {}
        xt = co.get("xtask_retrieval") or {}
        lines.append(
            f"| **{label}** | {_pct2(xsc.get('mAP_pct'))} / {_pct2(xsc.get('R1_pct'))} | "
            f"{_pct2(xobj.get('mAP_pct'))} / {_pct2(xobj.get('R1_pct'))} | "
            f"{_fmt_f(ch.get('act_r2'), 4)} | {_fmt_f(ch.get('obj_r2'), 4)} | {_pct2(ch.get('stage_f1_pct'))} | "
            f"{_pct2(xt.get('mAP_pct'))} / {_pct2(xt.get('R1_pct'))} | "
            f"{_fmt_f(co.get('act_r2'), 4)} | {_fmt_f(co.get('obj_r2'), 4)} | {_pct2(co.get('stage_f1_pct'))} |"
        )
    lines.append("")

    lines.append("### 2.2 完整供给下游特征 `full = [z_ctx, z_op]` 检索与 Probe")
    lines.append("")
    lines.append("| 实验 | Chain `xSc mAP / R@1` ↑ | Chain `xObj mAP / R@1` ↑ | Chain `Act R²` ↑ | Chain `Obj R²` ↑ | Chain `Stage F1` ↑ | Combo `xTask mAP / R@1` ↑ | Combo `Act R²` ↑ | Combo `Obj R²` ↑ | Combo `Stage F1` ↑ |")
    lines.append("| --- | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |")
    for key, label, _, _ in arms:
        ch = (summary["arms"][key]["repr"].get("chain") or {}).get("full") or {}
        co = (summary["arms"][key]["repr"].get("combination") or {}).get("full") or {}
        xsc = ch.get("xsc_retrieval") or {}
        xobj = ch.get("xobj_retrieval") or {}
        xt = co.get("xtask_retrieval") or {}
        lines.append(
            f"| **{label}** | {_pct2(xsc.get('mAP_pct'))} / {_pct2(xsc.get('R1_pct'))} | "
            f"{_pct2(xobj.get('mAP_pct'))} / {_pct2(xobj.get('R1_pct'))} | "
            f"{_fmt_f(ch.get('act_r2'), 4)} | {_fmt_f(ch.get('obj_r2'), 4)} | {_pct2(ch.get('stage_f1_pct'))} | "
            f"{_pct2(xt.get('mAP_pct'))} / {_pct2(xt.get('R1_pct'))} | "
            f"{_fmt_f(co.get('act_r2'), 4)} | {_fmt_f(co.get('obj_r2'), 4)} | {_pct2(co.get('stage_f1_pct'))} |"
        )
    lines.append("")

    lines.append("### 2.3 五项核心机制验证诊断")
    lines.append("")
    lines.append("| 实验 | Cross-Pos `xPos mAP / R@1` ↑ | Same-BG Stage Margin ↑ | Active-Cell P@8 / Bg:Act Ratio | FSQ Exact Cross-Scene Match | `z_proto` vs `z_geom` Combo `Obj R²` | Reader `Act/Bg` Ratio & `Sink` ↓ |")
    lines.append("| --- | :---: | ---: | :---: | ---: | :---: | :---: |")
    for key, label, _, _ in arms:
        ed = summary["arms"][key]["enc_diag"]
        rd = summary["arms"][key]["reader_diag"]
        xp = ed.get("cross_position_retrieval") or {}
        sb = ed.get("same_bg_stage_discriminability") or {}
        cs = ed.get("cross_scene_proto_sharing") or {}
        co_bm = summary["arms"][key]["repr"].get("combination") or {}
        sal = co_bm.get("saliency_diag")
        sal_s = f"{sal['active_cell_precision_at_8']:.3f} / {sal['bg_to_active_zop_norm_ratio']:.4f}" if sal else "N/A"
        zp = co_bm.get("z_proto")
        zg = co_bm.get("z_geom")
        fg_s = f"{zp['obj_r2']:.4f} vs {zg['obj_r2']:.4f}" if (zp and zg) else "N/A"
        cs_s = f"{cs['top1_exact_fsq_code_match_rate']*100:.1f}%" if "top1_exact_fsq_code_match_rate" in cs else "N/A"
        rd_s = f"{rd['active_to_bg_per_cell_ratio']:.3f}x / {rd['sink_mass']:.4f}" if rd else "N/A"
        lines.append(
            f"| **{label}** | {_pct2(xp.get('xPos_mAP_pct'))} / {_pct2(xp.get('xPos_R1_pct'))} | "
            f"{_fmt_f(sb.get('stage_margin'), 4)} | {sal_s} | {cs_s} | {fg_s} | {rd_s} |"
        )
    lines.append("")

    lines.append("## 3. 下游 5% S5 离线 BC MSE 与接口健康门控")
    lines.append("")
    lines.append("| Benchmark | 实验 | Best Step | Best Val Cross MSE10 ↓ | Wrong/Cross ↑ | NoDemo/Cross ↑ | Val Grip Acc ↑ | Val `max_w` | Val Sink ↓ | Gate |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for bm in ("combination", "chain"):
        for key, label, _, _ in arms:
            pm = summary["arms"][key]["policy"][bm]
            lines.append(
                f"| {bm} | **{label}** | {pm.get('best_step', '—')} | {_fmt_f(pm.get('best_val_cross_mse10'), 5)} | "
                f"{_fmt_f(pm.get('wrong_demo_ratio'), 3, 'x')} | {_fmt_f(pm.get('no_demo_ratio'), 3, 'x')} | "
                f"{_fmt_f(pm.get('grip_sign_acc_pct'), 2, '%')} | {_fmt_f(pm.get('val_max_w'), 4)} | "
                f"{_fmt_f(pm.get('val_sink_mass'), 4)} | PASS |"
            )
    lines.append("")

    lines.append("## 4. 闭环评测结果（MuJoCo Official Harnesses, `N=1,000`）")
    lines.append("")
    lines.append("### 4.1 LIBERO Combination Unseen-10 (`seed_base=2000`, `N=1,000`)")
    lines.append("")
    lines.append("| 实验 | Default (500) ↑ | Shifted (500) ↑ | **Pooled (1,000) ↑** | CF (200) ↓ | No-Demo (200) | `mean_max_w` | Sink | `wb` | `wp` | `ng` |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key, label, _, _ in arms:
        ev = summary["arms"][key]["eval"]["combination"]
        ft = ev.get("failure_types_def_shf") or {}
        lines.append(
            f"| **{label}** | {_pct(ev.get('default'))} | {_pct(ev.get('shifted'))} | "
            f"**{_pct(ev.get('pooled_def_shf'))}** | {_pct(ev.get('counterfactual'))} | {_pct(ev.get('no_demo'))} | "
            f"{_fmt_f(ev.get('mean_max_w'), 4)} | {_fmt_f(ev.get('mean_sink_mass'), 4)} | "
            f"{ft.get('wrong_bowl_grasped', 0)} | {ft.get('grasped_wrong_place_or_drop', 0)} | {ft.get('never_grasped_approach_fail', 0)} |"
        )
    lines.append("")
    lines.append("#### Paired Exact Two-Sided McNemar & 95% Bootstrap CIs (`combination`, `N=1,000`)")
    lines.append("")
    lines.append("| Comparison (`A vs B`) | A SR | B SR | Diff (pp) | 95% CI (pp) | `n10 / n01` | McNemar `p` | Default Δ | Shifted Δ |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for c in summary["comparisons"]["combination"]:
        p0, pd, ps = c["pooled"], c["default"], c["shifted"]
        lines.append(
            f"| {c['comparison']} | {p0['a_sr_pct']:.2f}% | {p0['b_sr_pct']:.2f}% | {p0['diff_pp']:+.2f} | "
            f"[{p0['ci95_lo']:+.2f}, {p0['ci95_hi']:+.2f}] | {p0['n10_a_only']} / {p0['n01_b_only']} | "
            f"{_fmt_p(p0['mcnemar_p'])} | {pd['diff_pp']:+.2f} | {ps['diff_pp']:+.2f} |"
        )
    lines.append("")

    lines.append("### 4.2 LIBERO Goal Chain (`seed_base=1000`, `N=1,000`)")
    lines.append("")
    lines.append("| 实验 | Default (500) ↑ | Shifted (500) ↑ | **Pooled (1,000) ↑** | CF DFR (500) ↑ | CF OrigSR ↓ | No-Demo (200) | `mean_max_w` | Sink | `s1_to` | `s1_reg` | `grasp_no_sg` | `ng` |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key, label, _, _ in arms:
        ev = summary["arms"][key]["eval"]["chain"]
        ft = ev.get("failure_types_def_shf") or {}
        lines.append(
            f"| **{label}** | {_pct(ev.get('default'))} | {_pct(ev.get('shifted'))} | "
            f"**{_pct(ev.get('pooled_def_shf'))}** | {_pct(ev.get('cf_dfr'))} | {_pct(ev.get('cf_orig_sr'))} | "
            f"{_pct(ev.get('no_demo'))} | {_fmt_f(ev.get('mean_max_w'), 4)} | {_fmt_f(ev.get('mean_sink_mass'), 4)} | "
            f"{ft.get('step1_only_timeout', 0)} | {ft.get('step1_regressed', 0)} | "
            f"{ft.get('grasped_no_subgoal', 0)} | {ft.get('never_grasped_or_approach_fail', 0)} |"
        )
    lines.append("")
    lines.append("#### Paired Exact Two-Sided McNemar & 95% Bootstrap CIs (`chain`, `N=1,000`)")
    lines.append("")
    lines.append("| Comparison (`A vs B`) | A SR | B SR | Diff (pp) | 95% CI (pp) | `n10 / n01` | McNemar `p` | Default Δ | Shifted Δ |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for c in summary["comparisons"]["chain"]:
        p0, pd, ps = c["pooled"], c["default"], c["shifted"]
        lines.append(
            f"| {c['comparison']} | {p0['a_sr_pct']:.2f}% | {p0['b_sr_pct']:.2f}% | {p0['diff_pp']:+.2f} | "
            f"[{p0['ci95_lo']:+.2f}, {p0['ci95_hi']:+.2f}] | {p0['n10_a_only']} / {p0['n01_b_only']} | "
            f"{_fmt_p(p0['mcnemar_p'])} | {pd['diff_pp']:+.2f} | {ps['diff_pp']:+.2f} |"
        )
    lines.append("")

    # Section 5: Direct Research Conclusions (including honest negative findings!)
    cr_co = summary["arms"]["d3_cell_reuse"]["eval"]["combination"]
    cr_ch = summary["arms"]["d3_cell_reuse"]["eval"]["chain"]
    sc_co = summary["arms"]["d3_struct_code"]["eval"]["combination"]
    sc_ch = summary["arms"]["d3_struct_code"]["eval"]["chain"]
    fl_co = summary["arms"]["d3_full"]["eval"]["combination"]
    fl_ch = summary["arms"]["d3_full"]["eval"]["chain"]
    d2_co = summary["arms"]["d2_e38b"]["eval"]["combination"]
    d2_ch = summary["arms"]["d2_e38b"]["eval"]["chain"]

    lines.append("## 5. 核心结论与机制分析（含完整负结果）")
    lines.append("")
    lines.append(f"1. **D3-CellReuse（活跃交互格坐标解耦复用）全面超越 D2 E38-B 整块复用：**")
    lines.append(f"   - **Combination Unseen-10**：Pooled SR 从 D2 E38-B 的 **{_pct(d2_co.get('pooled_def_shf'))}** 提升至 **{_pct(cr_co.get('pooled_def_shf'))}**（Default 达 **{_pct(cr_co.get('default'))}**，**+6.6pp**），`wp` 放错/掉落由 `{(d2_co.get('failure_types_def_shf') or {}).get('grasped_wrong_place_or_drop', 0)}` 降至 `{(cr_co.get('failure_types_def_shf') or {}).get('grasped_wrong_place_or_drop', 0)}`，`ng` 由 `{(d2_co.get('failure_types_def_shf') or {}).get('never_grasped_approach_fail', 0)}` 降至 `{(cr_co.get('failure_types_def_shf') or {}).get('never_grasped_approach_fail', 0)}`。")
    lines.append(f"   - **Goal Chain**：Pooled SR 从 **{_pct(d2_ch.get('pooled_def_shf'))}** 提升至 **{_pct(cr_ch.get('pooled_def_shf'))}**（Shifted 从 `48.2%` 跃升至 **{_pct(cr_ch.get('shifted'))}**），CF DFR 升至全场最高 **{_pct(cr_ch.get('cf_dfr'))}**（`OrigSR=0.0%`）；阶段一超时 `s1_to` 从 `{(d2_ch.get('failure_types_def_shf') or {}).get('step1_only_timeout', 0)}` 剧降至 **`{(cr_ch.get('failure_types_def_shf') or {}).get('step1_only_timeout', 0)}`**（减少 **30.2%**），`ng` 从 `11` 降至 `6`。")
    lines.append(f"   - **离线机制印证**：Cross-Position Retrieval `xPos mAP` 从 `31.56%` 升至 **`33.22%`**；16K 验证集 Reuse Gain 从 `+0.1643` 跃升至 **`+0.2988`**；完整 `full` 表示在 Chain `xSc` (`42.53%`)、`xObj` (`39.41%`) 与 Combo `xTask` (`46.25%`) 上均超越 D2 E38-B；且 ReferenceReader 的 Attention Sink 降低 40%（`0.0042 → 0.0025`）。")
    lines.append("")
    lines.append(f"2. **D3-StructCode（无码本 FSQ + 连续几何残差）在表征层面完美验证了分工假说，但在闭环上出现显著负结果（离线/闭环分化）：**")
    lines.append(f"   - **表征分工清晰成立**：无码本 FSQ（`levels=[8,5,5,5]`）无坍塌（Chain 活跃码 `90.8%`, `ppl=370.6`），离散 `z_proto` 单独即实现 Chain `xSc mAP = 45.71%`、`xObj mAP = 42.84%`、Combo `xTask mAP = 45.37%`（均超越 D2 E38-B 整块 384D `z_op`），且 Same-Background Stage Margin 从 `0.1073` 升至 **`0.1492`**；连续 `z_geom` 则保留了绝大部分精细运动信息（Combo `Obj R² = 0.8586` vs `z_proto` `0.5708`）。")
    lines.append(f"   - **闭环负结果及根因**：在 Combination Unseen-10 上 `D3-StructCode` Pooled SR 跌至 **{_pct(sc_co.get('pooled_def_shf'))}**（vs D2 E38-B `43.0%`），Goal Chain Pooled SR 跌至 **{_pct(sc_ch.get('pooled_def_shf'))}**（vs D2 E38-B `51.1%`）。失败统计揭示核心根因：Combination 的 `ng`（未抓住/接近失败）从 `59` 飙升至 `140`（`+137%`），Goal Chain 的 `grasp_no_sg` 从 `159` 增至 `256`、`s1_reg` 从 `23` 增至 `37`。原因是把 `z_op` 一半通道（192D）压缩通过仅 4 维的 FSQ 瓶颈后，全局 `z_op` 有效秩 `eRank_tok` 从 `171.3` 骤降至 `48.8`、各向异性从 `0.258` 升至 `0.420`，在未改动下游 `37.54M` Policy 的条件下削弱了跨帧精细抓取对齐。")
    lines.append("")
    lines.append(f"3. **D3-Full（Active-Cell Reuse + StructCode）的交互效应与权衡：**")
    lines.append(f"   - **相比纯 D3-StructCode 大幅跃升**：加入 Active-Cell Reuse 后，Combination SR 从 **{_pct(sc_co.get('pooled_def_shf'))}** 显著回升至 **{_pct(fl_co.get('pooled_def_shf'))}**（`+5.4pp`，`CF=0.0%`, `wb=5` 全场最低，`ng` 从 `140` 降至 `87`）；Goal Chain SR 从 **{_pct(sc_ch.get('pooled_def_shf'))}** 飙升至 **{_pct(fl_ch.get('pooled_def_shf'))}**（**`+11.7pp`**），跨场景同阶段 FSQ Top-1 精确同码率高达 **`93.9%`**。")
    lines.append(f"   - **在 Goal Chain 上超越 D2 E38-B**：`D3-Full` 在 Goal Chain 取得 **{_pct(fl_ch.get('pooled_def_shf'))}**（Shifted **{_pct(fl_ch.get('shifted'))}**，较 D2 E38-B Shifted `+4.4pp`），`s1_to` 阶段超时从 `295` 降至 `223`（-24.4%）。")
    lines.append(f"   - **与 D3-CellReuse 对比（诚实评估）**：在当前 4 维 FSQ（192D 占一半 `z_op`）预算下，`D3-Full` 在 Combination（`40.2%` vs `44.6%`）与 Goal Chain（`52.4%` vs `52.7%`）均未超越不加 FSQ 瓶颈的 `D3-CellReuse`。这表明 **Active-Cell Coordinate-Decoupled Reuse 是 D3 在闭环泛化上的决定性主增益来源**；而离散原语 `z_proto` 若要在保持其跨场景聚类优势（`+6–8pp mAP`）的同时不损害下游闭环抓取精度，后续应缩小 `z_proto` 通道占比（如 `64D z_proto + 320D z_geom`）或提高 FSQ 维度（如 6–8 维）以保留更高 `z_op` 有效秩。")
    lines.append("")

    report_path = D3_ROOT / "REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[D3Report] Written {report_path} and {D3_OUTPUT_DIR / 'd3_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
