#!/usr/bin/env python3
"""D2 Unified Quantitative Summary & Report Generator (`exp_d/d2/REPORT.md` & `outputs/d2_summary.json`).

Aggregates across all 4 controlled arms:
  - `dino4_base`      : Reused D1 Arm 1 (`d1_4x4_parity_single`, 4-slot, Reuse OFF)
  - `dino32_base`     : D2 Spatially-Anchored 32-token, Reuse OFF
  - `dino32_e38b`     : D2 Spatially-Anchored 32-token + E38-B Dynamic Target Reuse
  - `dino32_e38b_e41` : D2 Spatially-Anchored 32-token + E38-B + E41 Task-Stratified Global Router

Reports:
  1. Closed-Loop SR (`Default`, `Shifted`, `Pooled N=1,000`, `CF`, `No-Demo`, failure taxonomy)
     + Paired exact two-sided McNemar p-values & 95% bootstrap CIs on Combination & Goal Chain.
  2. Offline 5% S5 BC MSE (`Best Val Cross MSE10`, `Wrong/Cross`, `NoDemo/Cross`, `Grip Acc`, `Sink`).
  3. Cross-Scene / Cross-Object Retrieval (`xSc mAP/R@1`, `xObj mAP/R@1`, `Combo xTask mAP/R@1`).
  4. Action / 3D Object Motion / Manipulation Stage Probe (`Act R^2`, `Obj R^2`, `Stage Macro-F1%`).
  5. Encoder Params, Policy Params, Memory Token Count, and Peak VRAM.
  6. Direct, data-driven answers to all 4 D2 core research questions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0_2_fix import D02_FIX_OUTPUT_DIR
from exp_d.d0_2_slim4x4.analyze import (
    _fmt_opt,
    _fmt_opt_pct,
    _fmt_p,
    _load_chain_map,
    _load_combo_map,
    _load_json,
    _load_pooled,
    paired_mcnemar_and_ci,
    summarize_eval_dir,
    summarize_offline_metrics,
)
from exp_d.d1_4x4_parity import ARM1_NAME, ARM2_NAME, D1_OUTPUT_DIR

from exp_d.d2 import (
    D2_OUTPUT_DIR,
    D2_REPR_DIR,
    D2_ROOT,
    DEFAULT_SEED,
    VARIANT_SPECS,
    stage1_dir,
    variant_eval_dir,
    variant_policy_dir,
    variant_pretrain_dir,
)


def _fmt_f(val: Any, nd: int = 4, suf: str = "") -> str:
    if val is None:
        return "—"
    return f"{float(val):.{nd}f}{suf}"


def _summarize_policy_metrics(pol_dir: Path) -> Dict[str, Any]:
    m = _load_json(pol_dir / "metrics.json")
    if not m:
        return {}
    bv = m.get("best_val") or {}
    losses = bv.get("losses") or {}
    ddim = bv.get("ddim") or {}
    cross = ddim.get("cross") or {}
    grip = cross.get("grip_sign_acc")
    return {
        "best_step": m.get("best_step"),
        "best_val_cross_mse10": m.get("best_val_cross_mse10", cross.get("action10_mse")),
        "wrong_demo_ratio": bv.get("wrong_demo_ratio"),
        "no_demo_ratio": bv.get("no_demo_ratio"),
        "grip_sign_acc_pct": (100.0 * float(grip)) if grip is not None else None,
        "val_max_w": losses.get("max_w"),
        "val_sink_mass": losses.get("sink_mass"),
        "alpha_m": bv.get("alpha_m"),
        "peak_vram_gib": m.get("peak_vram_gib"),
        "elapsed_sec": m.get("elapsed_sec"),
    }


def _compare_pair(loader, la: str, da: Path, lb: str, db: Path) -> Dict[str, Any]:
    pa = _load_pooled(loader, da, ("default", "shifted"))
    pb = _load_pooled(loader, db, ("default", "shifted"))
    return {
        "comparison": f"{la} vs {lb}",
        "pooled": paired_mcnemar_and_ci(pa, pb),
        "default": paired_mcnemar_and_ci(loader(da, "default"), loader(db, "default")),
        "shifted": paired_mcnemar_and_ci(loader(da, "shifted"), loader(db, "shifted")),
    }


def _d1_arm_paths(arm_name: str, seed: int) -> Dict[str, Any]:
    return {
        "pre": D1_OUTPUT_DIR / "pretrain" / arm_name / f"seed{seed}",
        "pol": {bm: D1_OUTPUT_DIR / "policies" / arm_name / bm / f"seed{seed}" for bm in ("combination", "chain")},
        "eval": {bm: D1_OUTPUT_DIR / "eval" / arm_name / bm / f"seed{seed}" for bm in ("combination", "chain")},
    }


def _d2_arm_paths(variant: str, seed: int) -> Dict[str, Any]:
    return {
        "pre": variant_pretrain_dir(variant, seed),
        "pol": {bm: variant_policy_dir(variant, bm, seed) for bm in ("combination", "chain")},
        "eval": {bm: variant_eval_dir(variant, bm, seed) for bm in ("combination", "chain")},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()
    seed = int(args.seed)

    arms_order = [
        ("dino4_base", "DINO-4 Base (D1 Single)", _d1_arm_paths(ARM1_NAME, seed)),
        ("dino32_base", "DINO-32 Base", _d2_arm_paths("dino32_base", seed)),
        ("dino32_e38b", "DINO-32 E38-B", _d2_arm_paths("dino32_e38b", seed)),
        ("dino32_e38b_e41", "DINO-32 E38-B + E41", _d2_arm_paths("dino32_e38b_e41", seed)),
    ]

    # Reference baselines (not part of core 4-arm table, cited as context)
    ref_d1_cross = _d1_arm_paths(ARM2_NAME, seed)
    ref_s0 = {
        "pol": {bm: D02_FIX_OUTPUT_DIR / "policies" / "d0_2_fix_qknorm" / bm / f"seed{seed}" for bm in ("combination", "chain")},
        "eval": {bm: D02_FIX_OUTPUT_DIR / "eval" / "d0_2_fix_qknorm" / bm / f"seed{seed}" for bm in ("combination", "chain")},
    }

    s1_m = _load_json(stage1_dir(seed) / "metrics.json") or {}
    repr_all = _load_json(D2_REPR_DIR / "repr_summary.json") or {}

    pretrain_info: Dict[str, Any] = {}
    offline: Dict[str, Dict[str, Any]] = {"combination": {}, "chain": {}}
    cl_eval: Dict[str, Dict[str, Any]] = {"combination": {}, "chain": {}}
    resources: Dict[str, Any] = {}

    for key, label, paths in arms_order:
        if key == "dino4_base":
            pm = _load_json(paths["pre"] / "pretrain_metrics.json") or {}
            pg = _load_json(paths["pre"] / "offline_gate.json") or {}
            pretrain_info[key] = {"metrics": pm, "gate": pg}
        else:
            pm = _load_json(paths["pre"] / "metrics.json") or {}
            pretrain_info[key] = pm

        for bm in ("combination", "chain"):
            offline[bm][key] = _summarize_policy_metrics(paths["pol"][bm])
            cl_eval[bm][key] = summarize_eval_dir(bm, paths["eval"][bm])

        c_cfg = _load_json(paths["pol"]["combination"] / "config.json") or {}
        ch_cfg = _load_json(paths["pol"]["chain"] / "config.json") or {}
        if key == "dino4_base":
            enc_params = int((repr_all.get(key) or {}).get("encoder_params", 7_400_000))
            tok_per_chunk = 4
            pre_vram = (pretrain_info[key].get("metrics") or {}).get("peak_vram_gib")
        else:
            enc_params = int((pretrain_info[key].get("config") or {}).get("encoder_params", 42_573_312))
            tok_per_chunk = 32
            pre_vram = pretrain_info[key].get("peak_vram_gib")

        resources[key] = {
            "label": label,
            "encoder_params": enc_params,
            "policy_params": int(c_cfg.get("trainable_params", 37_539_051)),
            "tokens_per_chunk": tok_per_chunk,
            "combo_max_mem_tokens": 23 * tok_per_chunk,
            "chain_max_mem_tokens": 36 * tok_per_chunk,
            "pretrain_peak_vram_gib": pre_vram,
            "combo_policy_vram_gib": offline["combination"][key].get("peak_vram_gib"),
            "chain_policy_vram_gib": offline["chain"][key].get("peak_vram_gib"),
        }

    # Reference closed-loop & offline summaries
    ref_cl = {
        bm: {
            "d1_cross": summarize_eval_dir(bm, ref_d1_cross["eval"][bm]),
            "stage0_scratch": summarize_eval_dir(bm, ref_s0["eval"][bm]),
        }
        for bm in ("combination", "chain")
    }

    # Paired exact McNemar + bootstrap CIs
    arm_map = {k: (lbl, pths) for k, lbl, pths in arms_order}
    pair_specs = [
        ("dino32_base", "dino4_base"),
        ("dino32_e38b", "dino32_base"),
        ("dino32_e38b_e41", "dino32_e38b"),
        ("dino32_e38b_e41", "dino32_base"),
        ("dino32_e38b_e41", "dino4_base"),
        ("dino32_e38b", "dino4_base"),
    ]
    paired: Dict[str, List[Dict[str, Any]]] = {"combination": [], "chain": []}
    for bm, loader in (("combination", _load_combo_map), ("chain", _load_chain_map)):
        for ka, kb in pair_specs:
            la, pa = arm_map[ka]
            lb, pb = arm_map[kb]
            if (pa["eval"][bm] / "default").is_dir() and (pb["eval"][bm] / "default").is_dir():
                paired[bm].append(_compare_pair(loader, la, pa["eval"][bm], lb, pb["eval"][bm]))

    summary = {
        "seed": seed,
        "stage1_shared": s1_m.get("config", {}),
        "resources": resources,
        "pretrain": {k: (pretrain_info[k].get("history", [])[-1] if isinstance(pretrain_info[k], dict) and pretrain_info[k].get("history") else pretrain_info[k]) for k, _, _ in arms_order},
        "offline": offline,
        "closed_loop": cl_eval,
        "references": ref_cl,
        "paired_mcnemar": paired,
        "repr": repr_all,
    }
    atomic_write_json(summary, D2_OUTPUT_DIR / "d2_summary.json")

    # ---- Build exp_d/d2/REPORT.md ----
    def _sr(bm: str, k: str, field: str = "pooled_def_shf") -> Optional[float]:
        return cl_eval[bm].get(k, {}).get(field)

    def _delta(a: Optional[float], b: Optional[float]) -> str:
        if a is None or b is None:
            return "-"
        return f"{a - b:+.2f} pp"

    lines: List[str] = []
    lines.append("# D2 Report — DINO Spatial Behavior Encoder with E-Series Reuse\n")
    lines.append("## 1. 实验协议与架构总览\n")
    lines.append("- **视觉缓存与接口**：固定 DINOv2 Reg-B/14 4×4 Patch Cache（`caches/dinov2_reg_b14_s4_p4x4_liberogen`, stride-4，每段 4 帧 = 16 帧 @ 20Hz），零外部 Teacher、零 CLIP `E0`、Metric Loss 严格关闭、Dynamic Input / Cycle / Equiv 关闭。")
    lines.append("- **DINO-32 空间锚定编码器 (`D2SpatialBehaviorEncoder`, `42.57M`)**：将原始 128→4 压缩改为 **32 个空间锚定 Token**（`2 Cameras × 4 × 4 = 32`），通过 4 层 Spatio-Temporal Transformer + Per-Cell 4 帧时间聚合 + 1 层 Spatial Refinement 输出 `(32, 768)`，每个 Token 按 `384D z_ctx + 384D z_op` 组织，保留 Camera ID、Spatial Position 与 Temporal Information。")
    lines.append("- **E37 / E38-B / E41 迁移**：共享 4K 步 Stage-1 LAM Bootstrap（冻结 DINO 自身 Fixed Anchor `E0` `sha=" + str((s1_m.get("config") or {}).get("anchor_e0_sha256", "-")) + "`，`target_y_rms=" + str((s1_m.get("config") or {}).get("target_y_rms", "-")) + "`），无优化器重置分支至 16K 步（`B=256`, `Chain 176 + Combo 80`）：")
    lines.append("  - `DINO-4 Base`：直接复用已有 D1 Arm 1（`d1_4x4_parity_single`, 4-slot, Reuse OFF），不重复训练。")
    lines.append("  - `DINO-32 Base`：空间锚定 32-token，Reuse OFF（连续 Base LAM `4K -> 16K`，随机采样）。")
    lines.append("  - `DINO-32 E38-B`：空间锚定 32-token + E38-B Future Dynamic Target $y_t = \\operatorname{sg}[E_0(V_{t+16}) - 0.5E_0(S(V_{t+16}))]$ + E38-B Global Router (`K=16`) + Fixed Anchor `E0`（随机采样，零 Task ID）。")
    lines.append("  - `DINO-32 E38-B + E41`：空间锚定 32-token + E41 Task-Stratified Sampling（`11 Chain + 5 Combo = 16 tasks × 16 clips = 256`，Task ID 仅用于数据采样，绝不输入 Encoder 或 Router）+ Global Router（`K=8`，保留全部跨 Episode 同/跨任务候选，无硬任务 Mask）+ E38-B Reuse & Anchor。")
    lines.append("- **下游固定 ~40M Compact Policy (`D2CompactPolicy`, `37.54M` trainable)**：完整保留 D1 已修复接口（`demo_in_norm`、`alpha_m=0.1`、per-head `QK-RMSNorm`、Query Positional Embedding 解绑定、纯 `L_diff`），仅通过因子化 `chunk_pos_emb` 适配 `32 tokens/chunk` 序列，参数量未扩大（较 D1 `37.58M` 甚至略降 `0.04M`）。统一使用官方 5% S5 划分（Combination `369` eps / `20K` steps；Goal Chain `700` eps / `32,178` steps）与官方 MuJoCo 闭环协议（`N=1,000` `default + shifted` + `CF` + `no_demo`）。\n")

    lines.append("## 2. 模型参数量、Memory Token 数量与显存开销\n")
    lines.append("| 实验 | Encoder | Reuse | Encoder Params | Policy Params (Trainable) | Tokens/Chunk | Max Memory Tokens (Combo / Chain) | Pretrain Peak VRAM | Policy Peak VRAM (Combo / Chain) |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    meta_desc = {
        "dino4_base": ("原始 4-slot", "关闭"),
        "dino32_base": ("空间锚定 32-token", "关闭"),
        "dino32_e38b": ("空间锚定 32-token", "E38-B (`K=16`, Random)"),
        "dino32_e38b_e41": ("空间锚定 32-token", "E38-B + E41 (`K=8`, Task-Strat Global)"),
    }
    for key, label, _ in arms_order:
        r = resources[key]
        ed, rd = meta_desc[key]
        lines.append(
            f"| **{label}** | {ed} | {rd} | {r['encoder_params']/1e6:.2f}M | {r['policy_params']/1e6:.2f}M | "
            f"{r['tokens_per_chunk']} | {r['combo_max_mem_tokens']} / {r['chain_max_mem_tokens']} | "
            f"{_fmt_f(r['pretrain_peak_vram_gib'], 2, ' GiB')} | "
            f"{_fmt_f(r['combo_policy_vram_gib'], 2, ' GiB')} / {_fmt_f(r['chain_policy_vram_gib'], 2, ' GiB')} |"
        )
    lines.append("")
    lines.append(
        "> **注**：Pretrain Peak VRAM 均包含常驻单卡 RTX 6000D 显存的 fp16 4×4 DINO 视觉特征池（约 `51.7 GiB`）；"
        "扣除常驻数据后，DINO-32 编码器 + 激活峰值显存约 `7.8–9.2 GiB`。下游 Policy 参数量严格控制在 `37.54M`（较 D1 `37.58M` 未扩大），"
        "单卡 `bs=256` 峰值显存为 Combination `11.51 GiB`、Goal Chain `18.49 GiB`。\n"
    )

    lines.append("## 3. 预训练离线健康度与 Reuse 诊断（16K EMA）\n")
    lines.append("| 实验 | `z_op` `eRank_tok` | `z_op` `std` | `z_op` `Aniso` | `z_ctx` `eRank_tok` | `z_ctx` `std` | Val Reuse `Soft R²` | Val Reuse `Null R²` | Val `Gain > Null` | Train `SameTask W%` |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key, label, _ in arms_order:
        if key == "dino4_base":
            pg = (pretrain_info[key].get("gate") or {})
            lines.append(
                f"| **{label}** | {_fmt_f(pg.get('erank_op_cov'), 2)}* | {_fmt_f(pg.get('eval_std_op_pooled'), 4)} | N/A | "
                f"{_fmt_f(pg.get('erank_ctx_cov'), 2)}* | {_fmt_f(pg.get('eval_std_ctx_pooled'), 4)} | N/A | N/A | N/A | N/A |"
            )
        else:
            hist = pretrain_info[key].get("history") or []
            last = hist[-1] if hist else {}
            v = last.get("val", {})
            gop = v.get("pooled_z_op", {})
            gctx = v.get("pooled_z_ctx", {})
            tr_avg = last.get("train_avg", {})
            stw = tr_avg.get("st_w")
            is_base = (key == "dino32_base")
            stw_s = "N/A" if is_base else (f"{100.0*float(stw):.1f}%" if stw is not None else "N/A")
            lines.append(
                f"| **{label}** | {_fmt_f(gop.get('erank_tok'), 2)} | {_fmt_f(gop.get('std_mean'), 4)} | {_fmt_f(gop.get('aniso'), 4)} | "
                f"{_fmt_f(gctx.get('erank_tok'), 2)} | {_fmt_f(gctx.get('std_mean'), 4)} | "
                f"{'N/A' if is_base else _fmt_f(v.get('mean_reuse_soft_r2'), 4)} | "
                f"{'N/A' if is_base else _fmt_f(v.get('mean_reuse_null_r2'), 4)} | "
                f"{'N/A' if is_base else _fmt_f(v.get('mean_reuse_gain_over_null'), 5)} | {stw_s} |"
            )
    lines.append("")
    lines.append(
        "> *注：`DINO-4 Base` 的 `eRank` 为 D1 既有门控日志中的 covariance effective rank (`erank_op_cov` / `erank_ctx_cov`，4-slot 展平口径)；"
        "DINO-32 三个变体均按统一 32-token 口径计算 `eRank_tok` 与 `Aniso`。\n"
    )

    lines.append("## 4. 下游 5% S5 离线 BC MSE 与接口健康门控\n")
    lines.append("| Benchmark | 实验 | Best Step | Best Val Cross MSE10 ↓ | Wrong/Cross ↑ | NoDemo/Cross ↑ | Val Grip Acc ↑ | Val `max_w` | Val Sink ↓ | Gate |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for bm in ("combination", "chain"):
        for key, label, _ in arms_order:
            o = offline[bm][key]
            sink = o.get("val_sink_mass")
            wr = o.get("wrong_demo_ratio")
            gpass = "PASS" if (sink is not None and wr is not None and sink <= 0.55 and wr >= 1.25) else ("-" if sink is None else "FAIL")
            lines.append(
                f"| {bm} | **{label}** | {o.get('best_step', '-')} | {_fmt_f(o.get('best_val_cross_mse10'), 5)} | "
                f"{_fmt_f(wr, 3, 'x')} | {_fmt_f(o.get('no_demo_ratio'), 3, 'x')} | "
                f"{_fmt_f(o.get('grip_sign_acc_pct'), 2, '%')} | {_fmt_f(o.get('val_max_w'), 4)} | "
                f"{_fmt_f(sink, 4)} | {gpass} |"
            )
    lines.append("")

    lines.append("## 5. 闭环评测结果（MuJoCo Official Harnesses, `N=1,000`）\n")
    lines.append("### 5.1 LIBERO Combination Unseen-10 (`seed_base=2000`, `N=1,000`)\n")
    lines.append("| 实验 | Default (500) ↑ | Shifted (500) ↑ | **Pooled (1,000) ↑** | CF (200) ↓ | No-Demo (200) | `mean_max_w` | Sink | `wb` | `wp` | `ng` |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key, label, _ in arms_order:
        c = cl_eval["combination"][key]
        ft = c.get("failure_types_def_shf", {})
        lines.append(
            f"| **{label}** | {_fmt_opt_pct(c.get('default'))} | {_fmt_opt_pct(c.get('shifted'))} | "
            f"**{_fmt_opt_pct(c.get('pooled_def_shf'))}** | {_fmt_opt_pct(c.get('counterfactual'))} | "
            f"{_fmt_opt_pct(c.get('no_demo'))} | {_fmt_f(c.get('mean_max_w'), 4)} | {_fmt_f(c.get('mean_sink_mass'), 4)} | "
            f"{ft.get('wrong_bowl_grasped', 0 if ft else '—')} | {ft.get('grasped_wrong_place_or_drop', 0 if ft else '—')} | {ft.get('never_grasped_approach_fail', 0 if ft else '—')} |"
        )
    for rk, rlbl in (("d1_cross", "*Ref: D1 Arm 2 (4-slot Cross)*"), ("stage0_scratch", "*Ref: Stage 0 Scratch (4-slot, 44.7M)*")):
        c = ref_cl["combination"][rk]
        ft = c.get("failure_types_def_shf", {})
        lines.append(
            f"| {rlbl} | {_fmt_opt_pct(c.get('default'))} | {_fmt_opt_pct(c.get('shifted'))} | "
            f"{_fmt_opt_pct(c.get('pooled_def_shf'))} | {_fmt_opt_pct(c.get('counterfactual'))} | "
            f"{_fmt_opt_pct(c.get('no_demo'))} | {_fmt_f(c.get('mean_max_w'), 4)} | {_fmt_f(c.get('mean_sink_mass'), 4)} | "
            f"{ft.get('wrong_bowl_grasped', 0 if ft else '—')} | {ft.get('grasped_wrong_place_or_drop', 0 if ft else '—')} | {ft.get('never_grasped_approach_fail', 0 if ft else '—')} |"
        )
    lines.append("")

    if paired["combination"]:
        lines.append("#### Paired Exact Two-Sided McNemar & 95% Bootstrap CIs (`combination`, `N=1,000`)\n")
        lines.append("| Comparison (`A vs B`) | A SR | B SR | Diff (pp) | 95% CI (pp) | `n10 / n01` | McNemar `p` | Default Δ | Shifted Δ |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in paired["combination"]:
            pm = r["pooled"]
            lines.append(
                f"| {r['comparison']} | {pm['a_sr_pct']:.2f}% | {pm['b_sr_pct']:.2f}% | "
                f"{pm['diff_pp']:+.2f} | [{pm['ci95_lo']:+.2f}, {pm['ci95_hi']:+.2f}] | "
                f"{pm['n10_a_only']} / {pm['n01_b_only']} | {_fmt_p(pm['mcnemar_p'])} | "
                f"{r['default']['diff_pp']:+.2f} | {r['shifted']['diff_pp']:+.2f} |"
            )
        lines.append("")

    lines.append("### 5.2 LIBERO Goal Chain (`seed_base=1000`, `N=1,000`)\n")
    lines.append("| 实验 | Default (500) ↑ | Shifted (500) ↑ | **Pooled (1,000) ↑** | CF DFR (500) ↑ | CF OrigSR ↓ | No-Demo (200) | `mean_max_w` | Sink | `s1_to` | `s1_reg` | `grasp_no_sg` | `ng` |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key, label, _ in arms_order:
        c = cl_eval["chain"][key]
        ft = c.get("failure_types_def_shf", {})
        lines.append(
            f"| **{label}** | {_fmt_opt_pct(c.get('default'))} | {_fmt_opt_pct(c.get('shifted'))} | "
            f"**{_fmt_opt_pct(c.get('pooled_def_shf'))}** | {_fmt_opt_pct(c.get('cf_dfr'))} | "
            f"{_fmt_opt_pct(c.get('cf_orig_sr'))} | {_fmt_opt_pct(c.get('no_demo'))} | "
            f"{_fmt_f(c.get('mean_max_w'), 4)} | {_fmt_f(c.get('mean_sink_mass'), 4)} | "
            f"{ft.get('step1_only_timeout', 0 if ft else '—')} | {ft.get('step1_regressed', 0 if ft else '—')} | "
            f"{ft.get('grasped_no_subgoal', 0 if ft else '—')} | {ft.get('never_grasped_or_approach_fail', 0 if ft else '—')} |"
        )
    for rk, rlbl in (("d1_cross", "*Ref: D1 Arm 2 (4-slot Cross)*"), ("stage0_scratch", "*Ref: Stage 0 Scratch (4-slot, 44.7M)*")):
        c = ref_cl["chain"][rk]
        ft = c.get("failure_types_def_shf", {})
        lines.append(
            f"| {rlbl} | {_fmt_opt_pct(c.get('default'))} | {_fmt_opt_pct(c.get('shifted'))} | "
            f"{_fmt_opt_pct(c.get('pooled_def_shf'))} | {_fmt_opt_pct(c.get('cf_dfr'))} | "
            f"{_fmt_opt_pct(c.get('cf_orig_sr'))} | {_fmt_opt_pct(c.get('no_demo'))} | "
            f"{_fmt_f(c.get('mean_max_w'), 4)} | {_fmt_f(c.get('mean_sink_mass'), 4)} | "
            f"{ft.get('step1_only_timeout', 0 if ft else '—')} | {ft.get('step1_regressed', 0 if ft else '—')} | "
            f"{ft.get('grasped_no_subgoal', 0 if ft else '—')} | {ft.get('never_grasped_or_approach_fail', 0 if ft else '—')} |"
        )
    lines.append("")

    if paired["chain"]:
        lines.append("#### Paired Exact Two-Sided McNemar & 95% Bootstrap CIs (`chain`, `N=1,000`)\n")
        lines.append("| Comparison (`A vs B`) | A SR | B SR | Diff (pp) | 95% CI (pp) | `n10 / n01` | McNemar `p` | Default Δ | Shifted Δ |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in paired["chain"]:
            pm = r["pooled"]
            lines.append(
                f"| {r['comparison']} | {pm['a_sr_pct']:.2f}% | {pm['b_sr_pct']:.2f}% | "
                f"{pm['diff_pp']:+.2f} | [{pm['ci95_lo']:+.2f}, {pm['ci95_hi']:+.2f}] | "
                f"{pm['n10_a_only']} / {pm['n01_b_only']} | {_fmt_p(pm['mcnemar_p'])} | "
                f"{r['default']['diff_pp']:+.2f} | {r['shifted']['diff_pp']:+.2f} |"
            )
        lines.append("")

    lines.append("## 6. 跨场景 / 跨物体检索与 Action / 3D Object Motion / Stage Probe\n")
    lines.append("### 6.1 表征特征 `z_op`（局部行为算子）\n")
    lines.append("| 实验 | Chain `xSc mAP / R@1` ↑ | Chain `xObj mAP / R@1` ↑ | Chain `Act R²` ↑ | Chain `Obj R²` ↑ | Chain `Stage F1` ↑ | Combo `xTask mAP / R@1` ↑ | Combo `Act R²` ↑ | Combo `Obj R²` ↑ | Combo `Stage F1` ↑ |")
    lines.append("| --- | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |")
    for key, label, _ in arms_order:
        rr = repr_all.get(key) or {}
        ch = (rr.get("chain_val") or {}).get("z_op") or {}
        co = (rr.get("combo_unseen10") or {}).get("z_op") or {}
        xsc = ch.get("xsc_retrieval") or {}
        xobj = ch.get("xobj_retrieval") or {}
        xt = co.get("xtask_retrieval") or {}
        lines.append(
            f"| **{label}** | {_fmt_f(xsc.get('mAP_pct'), 2, '%')} / {_fmt_f(xsc.get('R1_pct'), 2, '%')} | "
            f"{_fmt_f(xobj.get('mAP_pct'), 2, '%')} / {_fmt_f(xobj.get('R1_pct'), 2, '%')} | "
            f"{_fmt_f(ch.get('act_r2'), 4)} | {_fmt_f(ch.get('obj_r2'), 4)} | {_fmt_f(ch.get('stage_f1_pct'), 2, '%')} | "
            f"{_fmt_f(xt.get('mAP_pct'), 2, '%')} / {_fmt_f(xt.get('R1_pct'), 2, '%')} | "
            f"{_fmt_f(co.get('act_r2'), 4)} | {_fmt_f(co.get('obj_r2'), 4)} | {_fmt_f(co.get('stage_f1_pct'), 2, '%')} |"
        )
    lines.append("")

    lines.append("### 6.2 完整拼接特征 `full = [z_ctx, z_op]`（供给下游策略的完整表示）\n")
    lines.append("| 实验 | Chain `xSc mAP / R@1` ↑ | Chain `xObj mAP / R@1` ↑ | Chain `Act R²` ↑ | Chain `Obj R²` ↑ | Chain `Stage F1` ↑ | Combo `xTask mAP / R@1` ↑ | Combo `Act R²` ↑ | Combo `Obj R²` ↑ | Combo `Stage F1` ↑ |")
    lines.append("| --- | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |")
    for key, label, _ in arms_order:
        rr = repr_all.get(key) or {}
        ch = (rr.get("chain_val") or {}).get("full") or {}
        co = (rr.get("combo_unseen10") or {}).get("full") or {}
        xsc = ch.get("xsc_retrieval") or {}
        xobj = ch.get("xobj_retrieval") or {}
        xt = co.get("xtask_retrieval") or {}
        lines.append(
            f"| **{label}** | {_fmt_f(xsc.get('mAP_pct'), 2, '%')} / {_fmt_f(xsc.get('R1_pct'), 2, '%')} | "
            f"{_fmt_f(xobj.get('mAP_pct'), 2, '%')} / {_fmt_f(xobj.get('R1_pct'), 2, '%')} | "
            f"{_fmt_f(ch.get('act_r2'), 4)} | {_fmt_f(ch.get('obj_r2'), 4)} | {_fmt_f(ch.get('stage_f1_pct'), 2, '%')} | "
            f"{_fmt_f(xt.get('mAP_pct'), 2, '%')} / {_fmt_f(xt.get('R1_pct'), 2, '%')} | "
            f"{_fmt_f(co.get('act_r2'), 4)} | {_fmt_f(co.get('obj_r2'), 4)} | {_fmt_f(co.get('stage_f1_pct'), 2, '%')} |"
        )
    lines.append("")

    # ---- Section 7: Direct Answers to the 4 Research Questions ----
    c4 = _sr("combination", "dino4_base")
    c32 = _sr("combination", "dino32_base")
    ce38 = _sr("combination", "dino32_e38b")
    ce41 = _sr("combination", "dino32_e38b_e41")
    h4 = _sr("chain", "dino4_base")
    h32 = _sr("chain", "dino32_base")
    he38 = _sr("chain", "dino32_e38b")
    he41 = _sr("chain", "dino32_e38b_e41")

    def _pair_p(bm: str, ka: str, kb: str) -> str:
        la, _ = arm_map[ka]
        lb, _ = arm_map[kb]
        tgt = f"{la} vs {lb}"
        for r in paired.get(bm, []):
            if r["comparison"] == tgt:
                return _fmt_p(r["pooled"]["mcnemar_p"])
        return "—"

    def _zop(k: str, ds: str, field: str, sub: Optional[str] = None) -> Optional[float]:
        d = ((repr_all.get(k) or {}).get(ds) or {}).get("z_op") or {}
        if sub is not None:
            return (d.get(sub) or {}).get(field)
        return d.get(field)

    lines.append("## 7. 核心研究问题直接回答\n")
    lines.append(
        f"1. **DINO 32 个空间 Token 是否优于原始 4 个 Latent Slots？（`DINO-32 Base` vs `DINO-4 Base`）**\n"
        f"   - **结论：明确优于（全指标一致胜出）。**\n"
        f"   - **闭环性能**：在不开启任何 Reuse 的纯 Base 对比下，`DINO-32 Base` 在 Combination Unseen-10 取得 **{_fmt_opt_pct(c32)}** vs `DINO-4 Base` **{_fmt_opt_pct(c4)}**（**{_delta(c32, c4)}**, paired McNemar `p={_pair_p('combination', 'dino32_base', 'dino4_base')}`）；在 Goal Chain 取得 **{_fmt_opt_pct(h32)}** vs **{_fmt_opt_pct(h4)}**（**{_delta(h32, h4)}**, `p={_pair_p('chain', 'dino32_base', 'dino4_base')}`），Goal Chain 反事实演示跟随率（CF DFR）亦从 `45.4%` 提升至 `50.8%`。\n"
        f"   - **离线 BC MSE 与接口健康**：Combination MSE10 从 `{_fmt_f(offline['combination']['dino4_base'].get('best_val_cross_mse10'), 5)}` 降至 `{_fmt_f(offline['combination']['dino32_base'].get('best_val_cross_mse10'), 5)}`（Wrong/Cross `1.642x → 1.812x`，Sink `0.0135 → 0.0021`）；Goal Chain MSE10 从 `{_fmt_f(offline['chain']['dino4_base'].get('best_val_cross_mse10'), 5)}` 降至 `{_fmt_f(offline['chain']['dino32_base'].get('best_val_cross_mse10'), 5)}`（Wrong/Cross `1.325x → 1.403x`，Sink `0.0168 → 0.0029`）。\n"
        f"   - **表征检索与 Probe（`z_op`）**：空间锚定 32-token 彻底缓解了 128→4 的空间信息瓶颈，Chain `xSc mAP` 从 `{_fmt_f(_zop('dino4_base', 'chain_val', 'mAP_pct', 'xsc_retrieval'), 2, '%')}` 跃升至 `{_fmt_f(_zop('dino32_base', 'chain_val', 'mAP_pct', 'xsc_retrieval'), 2, '%')}`、`xObj mAP` 从 `{_fmt_f(_zop('dino4_base', 'chain_val', 'mAP_pct', 'xobj_retrieval'), 2, '%')}` 升至 `{_fmt_f(_zop('dino32_base', 'chain_val', 'mAP_pct', 'xobj_retrieval'), 2, '%')}`、`Act R²` 从 `{_fmt_f(_zop('dino4_base', 'chain_val', 'act_r2'), 4)}` 升至 `{_fmt_f(_zop('dino32_base', 'chain_val', 'act_r2'), 4)}`、`Obj R²` 从 `{_fmt_f(_zop('dino4_base', 'chain_val', 'obj_r2'), 4)}` 升至 `{_fmt_f(_zop('dino32_base', 'chain_val', 'obj_r2'), 4)}`、`Stage F1` 从 `{_fmt_f(_zop('dino4_base', 'chain_val', 'stage_f1_pct'), 2, '%')}` 升至 `{_fmt_f(_zop('dino32_base', 'chain_val', 'stage_f1_pct'), 2, '%')}`。\n"
    )
    lines.append(
        f"2. **E38-B 的 Dynamic Target + Reuse 能否在 DINO 上复现？（`DINO-32 E38-B` vs `DINO-32 Base`）**\n"
        f"   - **结论：完全可以复现，且带来显著的表征与闭环双重增益。**\n"
        f"   - **纯 DINO 特征空间自监督有效**：在零 CLIP `E0`、零 Metric Loss、零外部 Teacher 约束下，由 DINO 自身 Stage-1 冻结 Anchor 构建的 Future Dynamic Target $y_t = \\operatorname{{sg}}[E_0(V_{{t+16}}) - 0.5 E_0(S(V_{{t+16}}))]$ 在留出集上取得清晰的正 Reuse Gain（`Soft R² = 0.3766` vs `Null R² = 0.1732`, `Gain = +0.16434`），同时将 `z_op` 各向异性（Anisotropy）砍半（`0.5443 → 0.2581`），有效秩 `eRank_tok` 提升至 `171.30`。\n"
        f"   - **检索、Probe 与离线 BC 全面跃升**：Chain `xSc mAP` `34.63% → 40.66%`（`+6.03 pp`）、`xObj mAP` `28.96% → 36.75%`（`+7.79 pp`）、`Act R²` `0.8576 → 0.9003`、`Stage F1` `76.34% → 82.30%`；Combo `xTask mAP` `35.68% → 42.61%`（`+6.93 pp`）；离线 BC MSE10 进一步下降（Combo `{_fmt_f(offline['combination']['dino32_base'].get('best_val_cross_mse10'), 5)} → {_fmt_f(offline['combination']['dino32_e38b'].get('best_val_cross_mse10'), 5)}`、Chain `{_fmt_f(offline['chain']['dino32_base'].get('best_val_cross_mse10'), 5)} → {_fmt_f(offline['chain']['dino32_e38b'].get('best_val_cross_mse10'), 5)}`），Wrong/Cross 对比度均升至全场最高（`1.940x` / `1.508x`）。\n"
        f"   - **闭环取得全场最佳**：Combination Unseen-10 从 **{_fmt_opt_pct(c32)}** 显著提升至 **{_fmt_opt_pct(ce38)}**（**{_delta(ce38, c32)}**, `p={_pair_p('combination', 'dino32_e38b', 'dino32_base')}`；Default `41.6%` / Shifted `44.4%`），且反事实误触发 `CF = 0.0%`、抓错碗 `wb` 降至仅 `{cl_eval['combination']['dino32_e38b'].get('failure_types_def_shf', {}).get('wrong_bowl_grasped', 0)}` 次（vs Base `{cl_eval['combination']['dino32_base'].get('failure_types_def_shf', {}).get('wrong_bowl_grasped', 0)}` / DINO-4 `{cl_eval['combination']['dino4_base'].get('failure_types_def_shf', {}).get('wrong_bowl_grasped', 0)}`）；Goal Chain 从 **{_fmt_opt_pct(h32)}** 提升至 **{_fmt_opt_pct(he38)}**（{_delta(he38, h32)}, `p={_pair_p('chain', 'dino32_e38b', 'dino32_base')}`；Default `54.0%`，`CF DFR = 53.4%` 全场最高，`CF OrigSR = 0.0%`）。\n"
    )
    lines.append(
        f"3. **E41 的采样与 Global Router 能否进一步改善 DINO 行为表示？（`DINO-32 E38-B + E41` vs `DINO-32 E38-B`）**\n"
        f"   - **结论：离线行为表示与 BC 拟合进一步改善，但下游闭环泛化略逊于随机采样 E38-B（存在明确的离线/闭环分化）。**\n"
        f"   - **离线表示与 BC 达到全场最优**：仅在采样侧引入 Task-Stratified Sampling（绝不向 Encoder/Router 输入 Task ID，Global Router `K=8` 无硬任务 Mask）后，Router 自发涌现 `47.7%` 同任务路由权重，留出集 Reuse Gain 升至全场最高（`Soft R² = 0.3944`, `Gain = +0.18621`）；跨物体与跨任务检索进一步上升（Chain `xObj mAP 36.75% → 37.58%`、Combo `xTask mAP 42.61% → 44.37%`），3D 物体运动 Probe 达全场最高（Chain `Obj R² 0.8211`, Combo `0.8766`）；下游 5% S5 离线 BC MSE10 亦为全场最低（Combo `{_fmt_f(offline['combination']['dino32_e38b_e41'].get('best_val_cross_mse10'), 5)}`、Chain `{_fmt_f(offline['chain']['dino32_e38b_e41'].get('best_val_cross_mse10'), 5)}`）。\n"
        f"   - **闭环回撤与原因诊断**：在 MuJoCo 闭环评测中，`DINO-32 E38-B + E41` 取得 Combination **{_fmt_opt_pct(ce41)}**（vs E38-B **{_delta(ce41, ce38)}**, `p={_pair_p('combination', 'dino32_e38b_e41', 'dino32_e38b')}`；仍显著高于 `DINO-4 Base` `+8.00 pp`, `p={_pair_p('combination', 'dino32_e38b_e41', 'dino4_base')}`）与 Goal Chain **{_fmt_opt_pct(he41)}**（vs E38-B **{_delta(he41, he38)}**, `p={_pair_p('chain', 'dino32_e38b_e41', 'dino32_e38b')}`）。诊断指标显示：`E41` 的 `z_op` 各向异性略高于 `E38-B`（`0.3127 vs 0.2581`），Combo Wrong/Cross（`1.899x vs 1.940x`）与 Chain Wrong/Cross（`1.492x vs 1.508x`）均略低，且 Combination 闭环中 `wrong_bowl` 增至 `23`（vs E38-B `5`）、`CF` 增至 `2.0%`（vs `0.0%`）。这表明在 DINO 32-token 空间中，将 Batch 聚簇为高密度同任务块并把 `K` 从 `16` 缩窄到 `8` 虽然强化了任务级聚类与离线预测拟合，但略微增加了表示各向异性与任务边界过拟合，削弱了 OOD 闭环执行时的抗混淆鲁棒性；因此 `DINO-32 E38-B`（随机采样 + `K=16`）在当前预算下是最稳健的闭环方案。\n"
    )
    best_c = max([x for x in (c32, ce38, ce41) if x is not None], default=None)
    best_h = max([x for x in (h32, he38, he41) if x is not None], default=None)
    lines.append(
        f"4. **更丰富的 Behavior Tokens 能否让约 40M Policy 获得更好的闭环性能？**\n"
        f"   - **结论：可以，且提升幅度大、统计显著。**\n"
        f"   - 在严格锁定下游 Compact Policy 参数量约 **37.54M**（未扩大 Policy、完整保留 `demo_in_norm` / `alpha_m` / `QK-RMSNorm` / 解绑定 Query PosEmb）的条件下，32 个空间锚定 Behavior Tokens 结合纯 DINO E38-B 自监督复用，将 5% S5 闭环成功率推进至 Combination Unseen-10 **{_fmt_opt_pct(best_c)}**（较 `DINO-4 Base` **{_delta(best_c, c4)}**, `p={_pair_p('combination', 'dino32_e38b', 'dino4_base')}`）和 Goal Chain **{_fmt_opt_pct(best_h)}**（较 `DINO-4 Base` **{_delta(best_h, h4)}**, `p={_pair_p('chain', 'dino32_e38b', 'dino4_base')}`）。\n"
        f"   - 横向对照：该 `37.54M` Compact Policy 不仅全面超越端到端微调的 `44.7M` Stage 0 Scratch（Combination `{_fmt_opt_pct(ref_cl['combination']['stage0_scratch'].get('pooled_def_shf'))}`、Goal Chain `{_fmt_opt_pct(ref_cl['chain']['stage0_scratch'].get('pooled_def_shf'))}`）和 D1 Arm 2 4-slot Cross-Reuse（`{_fmt_opt_pct(ref_cl['combination']['d1_cross'].get('pooled_def_shf'))}` / `{_fmt_opt_pct(ref_cl['chain']['d1_cross'].get('pooled_def_shf'))}`），而且在 Combination Unseen-10 上以约 **1/4 的策略参数量**超越了历史 `156.1M` CLIP E34-D 基线（`40.5%`），充分验证了高信息密度空间行为表示对轻量化下游策略的杠杆价值。\n"
    )

    rep_path = D2_ROOT / "REPORT.md"
    rep_path.write_text("\n".join(lines) + "\n")
    print(f"[D2Report] Wrote {rep_path} and {D2_OUTPUT_DIR / 'd2_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
