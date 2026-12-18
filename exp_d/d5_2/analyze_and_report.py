#!/usr/bin/env python3
"""D5.2 Comprehensive Statistical Analysis & Report Generator (`exp_d/d5_2/analyze_and_report.py`).

Computes and aggregates all required metrics across D5.2-A (Execution Horizon H=12/8/4) and
D5.2-B (Event-Balanced Sampling, H=12) on both Combination (N=1,000 + CF + NoDemo) and
Goal Chain (N=1,000 + CF + NoDemo):
  1. Absolute Pooled / Default / Shifted SR, CF / CF_DFR, NoDemo.
  2. Paired self-delta ΔSR vs own original config (H=12 Uniform), exact two-sided McNemar p,
     and 95% paired Bootstrap CI (N_boot=10,000).
  3. Same-condition absolute gap (pp) vs `Base (Q4x4)` and vs `LAM_Base` (with McNemar p & 95% CI).
  4. Paired Bootstrap ΔGap:
       [SR(model, new) - SR(ref, new)] - [SR(model, orig) - SR(ref, orig)]
     with 95% CI and two-sided bootstrap p-value, for both ref = `base_q4` and ref = `lam_base`.
  5. Combination breakdown: `wb / wp / ng`, correct-grasp conditional SR `succ / (succ + wp)`,
     Bowl-in-Bowl (N=300) & Non-Bowl-in-Bowl (N=700) SR / cSR.
  6. Goal Chain breakdown: `CF_DFR`, `CF OrigSR`, `s1_to`, `s1_reg`, `grasp_no_sg`, `ng`.
  7. D5.2-A inference frequency (`mean_replans / ep`, Hz), B=1 latency, and wall-clock overhead.
  8. D5.2-B empirical stage sampling proportions and Val-1024 stage-wise action error & gripper accuracy.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json

from exp_d.d5_2 import (
    D52_DIAG_DIR,
    D52_OUTPUT_DIR,
    D52_ROOT,
    DEFAULT_SEED,
    DUAL_SCALE_GROUP_MODELS,
    HORIZON_GRID,
    MODEL_ORDER,
    MODEL_SPECS,
    Q4_GROUP_MODELS,
    ensure_dirs,
    eval_a_dir,
    eval_b_dir,
    policy_dir,
)


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def _is_bowl_in_bowl(task_name: str) -> bool:
    t = task_name.lower()
    return ("place_it_in_the_black_bowl" in t) or ("in_the_bowl" in t) or ("in the black bowl" in t)


def _load_eval_rows(eval_root: Path, benchmark: str) -> Dict[str, List[Dict[str, Any]]]:
    """Load per-trial rows for default, shifted, counterfactual, no_demo from rollout_results.csv."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for proto in ("default", "shifted", "counterfactual", "no_demo"):
        pdir = eval_root / proto
        csv_p = pdir / "rollout_results.csv"
        if not csv_p.is_file():
            csv_p = pdir / "episodes.csv"
        if not csv_p.is_file():
            continue
        rows = []
        with open(csv_p, "r") as f:
            for r in csv.DictReader(f):
                rows.append(r)
        out[proto] = rows
    return out


def _row_success(row: Dict[str, Any], benchmark: str, proto: str) -> int:
    if benchmark == "chain":
        key = "demo_following_success" if "demo_following_success" in row else "success"
    else:
        key = "success"
    return 1 if str(row.get(key, "")).strip().lower() in ("1", "true") else 0


def _paired_binary_map(eval_root: Path, benchmark: str) -> Dict[Tuple[str, str, int], int]:
    """Map `(proto, task, layout) -> {0, 1}` across `default` + `shifted` (N=1,000)."""
    rows_by_proto = _load_eval_rows(eval_root, benchmark)
    m: Dict[Tuple[str, str, int], int] = {}
    for proto in ("default", "shifted"):
        for r in rows_by_proto.get(proto, []):
            key = (proto, str(r["task"]), int(r["layout"]))
            m[key] = _row_success(r, benchmark, proto)
    return m


def paired_mcnemar_and_ci(
    map_a: Dict[Tuple[str, str, int], int],
    map_b: Dict[Tuple[str, str, int], int],
    *,
    n_boot: int = 10000,
    seed: int = 42,
    subset_filter=None,
) -> Optional[Dict[str, Any]]:
    keys = sorted(set(map_a.keys()) & set(map_b.keys()))
    if subset_filter is not None:
        keys = [k for k in keys if subset_filter(k)]
    if not keys:
        return None
    a = np.array([map_a[k] for k in keys], dtype=np.int32)
    b = np.array([map_b[k] for k in keys], dtype=np.int32)
    n = len(keys)
    sr_a = 100.0 * float(a.mean())
    sr_b = 100.0 * float(b.mean())
    diff = sr_a - sr_b
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    p_val = float(binomtest(n10, n10 + n01, 0.5, alternative="two-sided").pvalue) if (n10 + n01) > 0 else 1.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    d_boot = 100.0 * (a[idx].mean(axis=1) - b[idx].mean(axis=1))
    ci_lo, ci_hi = np.percentile(d_boot, [2.5, 97.5])
    return {
        "n": n,
        "sr_a": round(sr_a, 2),
        "sr_b": round(sr_b, 2),
        "diff_pp": round(diff, 2),
        "ci95_pp": [round(float(ci_lo), 2), round(float(ci_hi), 2)],
        "n10": n10,
        "n01": n01,
        "mcnemar_p": p_val,
    }


def paired_bootstrap_delta_gap(
    m_new: Dict[Tuple[str, str, int], int],
    r_new: Dict[Tuple[str, str, int], int],
    m_orig: Dict[Tuple[str, str, int], int],
    r_orig: Dict[Tuple[str, str, int], int],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> Optional[Dict[str, Any]]:
    """Paired bootstrap for ΔGap = [SR(m_new) - SR(r_new)] - [SR(m_orig) - SR(r_orig)]."""
    keys = sorted(set(m_new) & set(r_new) & set(m_orig) & set(r_orig))
    if not keys:
        return None
    a1 = np.array([m_new[k] for k in keys], dtype=np.float64)
    b1 = np.array([r_new[k] for k in keys], dtype=np.float64)
    a0 = np.array([m_orig[k] for k in keys], dtype=np.float64)
    b0 = np.array([r_orig[k] for k in keys], dtype=np.float64)
    n = len(keys)

    gap_new = 100.0 * float((a1 - b1).mean())
    gap_orig = 100.0 * float((a0 - b0).mean())
    dgap = gap_new - gap_orig

    # Per-trial paired difference-in-differences vector
    did = 100.0 * ((a1 - b1) - (a0 - b0))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_vals = did[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_vals, [2.5, 97.5])
    p_pos = float(np.mean(boot_vals >= 0.0))
    p_neg = float(np.mean(boot_vals <= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "n": n,
        "gap_new_pp": round(gap_new, 2),
        "gap_orig_pp": round(gap_orig, 2),
        "delta_gap_pp": round(dgap, 2),
        "ci95_pp": [round(float(ci_lo), 2), round(float(ci_hi), 2)],
        "boot_p": round(p_two, 5),
    }


def summarize_eval_condition(eval_root: Path, benchmark: str) -> Optional[Dict[str, Any]]:
    """Summarize one `(model, benchmark, condition)` evaluation directory."""
    if not ((eval_root / "default" / "test_summary.json").is_file() and (eval_root / "shifted" / "test_summary.json").is_file()):
        return None

    rows_by_proto = _load_eval_rows(eval_root, benchmark)
    def_sum = _load_json(eval_root / "default" / "test_summary.json") or {}
    shf_sum = _load_json(eval_root / "shifted" / "test_summary.json") or {}
    cf_sum = _load_json(eval_root / "counterfactual" / "test_summary.json")
    nd_sum = _load_json(eval_root / "no_demo" / "test_summary.json")
    def_diag = _load_json(eval_root / "default" / "server_diagnostics.json") or {}
    shf_diag = _load_json(eval_root / "shifted" / "server_diagnostics.json") or {}

    pooled_rows = rows_by_proto.get("default", []) + rows_by_proto.get("shifted", [])
    n_def = len(rows_by_proto.get("default", []))
    n_shf = len(rows_by_proto.get("shifted", []))
    n_pool = len(pooled_rows)
    if n_pool == 0:
        return None

    def_sr = 100.0 * sum(_row_success(r, benchmark, "default") for r in rows_by_proto["default"]) / n_def
    shf_sr = 100.0 * sum(_row_success(r, benchmark, "shifted") for r in rows_by_proto["shifted"]) / n_shf
    pool_sr = 100.0 * sum(_row_success(r, benchmark, "default") for r in pooled_rows) / n_pool

    # Inference frequency & latency stats
    def_steps = [int(r["steps"]) for r in pooled_rows if "steps" in r]
    mean_steps = float(np.mean(def_steps)) if def_steps else None
    if pooled_rows and "replans" in pooled_rows[0]:
        mean_replans = float(np.mean([int(r["replans"]) for r in pooled_rows]))
    elif def_diag.get("total_requests") and shf_diag.get("total_requests"):
        mean_replans = (int(def_diag["total_requests"]) + int(shf_diag["total_requests"])) / n_pool
    else:
        mean_replans = None

    total_wall_def_shf = float(def_sum.get("wall_seconds", 0.0)) + float(shf_sum.get("wall_seconds", 0.0))
    total_reqs_def_shf = int(def_diag.get("total_requests", 0)) + int(shf_diag.get("total_requests", 0))

    res: Dict[str, Any] = {
        "eval_dir": str(eval_root),
        "n_default": n_def,
        "n_shifted": n_shf,
        "n_pooled": n_pool,
        "default_sr": round(def_sr, 2),
        "shifted_sr": round(shf_sr, 2),
        "pooled_sr": round(pool_sr, 2),
        "mean_steps": round(mean_steps, 2) if mean_steps is not None else None,
        "mean_replans": round(mean_replans, 2) if mean_replans is not None else None,
        "total_requests_1000": total_reqs_def_shf if total_reqs_def_shf > 0 else None,
        "wall_sec_1000": round(total_wall_def_shf, 1) if total_wall_def_shf > 0 else None,
        "b1_bench": def_diag.get("b1_bench"),
        "avg_batch_dinov2_ms": def_diag.get("avg_batch_dinov2_ms"),
        "avg_batch_policy_ms": def_diag.get("avg_batch_policy_ms"),
        "avg_batch_total_ms": def_diag.get("avg_batch_total_ms"),
        "mean_max_w": def_diag.get("mean_max_w"),
        "mean_sink_mass": def_diag.get("mean_sink_mass"),
        "gpu_name": def_diag.get("gpu_name"),
    }

    if benchmark == "combination":
        wb = sum(1 for r in pooled_rows if r.get("failure_type") == "wrong_bowl_grasped")
        wp = sum(1 for r in pooled_rows if r.get("failure_type") == "grasped_wrong_place_or_drop")
        ng = sum(1 for r in pooled_rows if r.get("failure_type") == "never_grasped_approach_fail")
        succ = sum(_row_success(r, benchmark, "default") for r in pooled_rows)
        corr_grasp = succ + wp
        csr_correct = 100.0 * succ / max(1, corr_grasp)
        csr_any = 100.0 * succ / max(1, n_pool - ng)

        bib_rows = [r for r in pooled_rows if _is_bowl_in_bowl(str(r["task"]))]
        nbib_rows = [r for r in pooled_rows if not _is_bowl_in_bowl(str(r["task"]))]

        def _sub(sub_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            sn = len(sub_rows)
            ss = sum(_row_success(r, benchmark, "default") for r in sub_rows)
            swp = sum(1 for r in sub_rows if r.get("failure_type") == "grasped_wrong_place_or_drop")
            sng = sum(1 for r in sub_rows if r.get("failure_type") == "never_grasped_approach_fail")
            return {
                "n": sn,
                "sr": round(100.0 * ss / max(1, sn), 2),
                "csr_correct_grasp": round(100.0 * ss / max(1, ss + swp), 2),
                "csr_any_grasp": round(100.0 * ss / max(1, sn - sng), 2),
            }

        res.update(
            {
                "wb": wb,
                "wp": wp,
                "ng": ng,
                "succ": succ,
                "correct_grasp_count": corr_grasp,
                "csr_correct_grasp": round(csr_correct, 2),
                "csr_any_grasp": round(csr_any, 2),
                "bowl_in_bowl": _sub(bib_rows),
                "non_bowl_in_bowl": _sub(nbib_rows),
                "cf_sr": round(100.0 * float(cf_sum["success_rate"]), 2) if cf_sum else None,
                "no_demo_sr": round(100.0 * float(nd_sum["success_rate"]), 2) if nd_sum else None,
            }
        )
    else:
        s1_to = sum(1 for r in pooled_rows if r.get("failure_type") == "step1_only_timeout")
        s1_reg = sum(1 for r in pooled_rows if r.get("failure_type") == "step1_regressed")
        g_nosg = sum(1 for r in pooled_rows if r.get("failure_type") == "grasped_no_subgoal")
        ng = sum(1 for r in pooled_rows if r.get("failure_type") == "never_grasped_or_approach_fail")
        w_task = sum(1 for r in pooled_rows if r.get("failure_type") == "wrong_task_executed")
        res.update(
            {
                "cf_dfr": round(100.0 * float(cf_sum["demo_following_rate"]), 2) if cf_sum else None,
                "cf_orig_sr": round(100.0 * float(cf_sum["orig_task_rate"]), 2) if cf_sum else None,
                "no_demo_sr": round(100.0 * float(nd_sum["demo_following_rate"]), 2) if nd_sum else None,
                "s1_to": s1_to,
                "s1_reg": s1_reg,
                "grasp_no_sg": g_nosg,
                "ng": ng,
                "wrong_task": w_task,
            }
        )
    return res


def _fmt_p(p: Optional[float]) -> str:
    if p is None:
        return "—"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _fmt_pp(v: Optional[float]) -> str:
    if v is None:
        return "—"
    return f"{v:+.2f}"


def _fmt_pct(v: Optional[float]) -> str:
    if v is None:
        return "—"
    return f"{v:.1f}%"


def _fmt_ci(ci: Optional[List[float]]) -> str:
    if not ci:
        return "—"
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


def collect_all_results(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    ensure_dirs()
    conditions = ["h12", "h8", "h4", "eb_h12"]
    summary: Dict[str, Any] = {
        "models": {k: {fk: str(fv) if isinstance(fv, Path) else fv for fk, fv in v.items()} for k, v in MODEL_SPECS.items()},
        "benchmarks": {},
        "stage_metrics": _load_json(D52_DIAG_DIR / "stage_action_metrics.json") or {},
    }

    for bm in ("combination", "chain"):
        bm_data: Dict[str, Any] = {
            "metrics": {},
            "training": {},
            "self_deltas": {},
            "vs_base": {},
            "vs_lam_base": {},
            "delta_gap_base": {},
            "delta_gap_lam_base": {},
        }
        bin_maps: Dict[Tuple[str, str], Dict[Tuple[str, str, int], int]] = {}

        for mk in MODEL_ORDER:
            bm_data["metrics"][mk] = {}
            bm_data["training"][mk] = {}
            # Load training summaries (uniform if d5_2 trained, plus event_balanced)
            for samp in ("uniform", "event_balanced"):
                pdir = policy_dir(mk, bm, samp, seed)
                ts = _load_json(pdir / "train_summary.json") or _load_json(pdir / "metrics.json")
                sa = _load_json(pdir / "sampling_audit.json")
                if ts or sa:
                    bm_data["training"][mk][samp] = {"train_summary": ts, "sampling_audit": sa}

            cond_dirs = {
                "h12": eval_a_dir(mk, bm, 12, seed),
                "h8": eval_a_dir(mk, bm, 8, seed),
                "h4": eval_a_dir(mk, bm, 4, seed),
                "eb_h12": eval_b_dir(mk, bm, seed),
            }
            for cond, edir in cond_dirs.items():
                m = summarize_eval_condition(edir, bm)
                if m is not None:
                    bm_data["metrics"][mk][cond] = m
                    bin_maps[(mk, cond)] = _paired_binary_map(edir, bm)

        # Paired comparisons
        for cond in ("h8", "h4", "eb_h12"):
            bm_data["self_deltas"][cond] = {}
            for mk in MODEL_ORDER:
                if (mk, cond) in bin_maps and (mk, "h12") in bin_maps:
                    d = paired_mcnemar_and_ci(bin_maps[(mk, cond)], bin_maps[(mk, "h12")])
                    if bm == "combination" and d is not None:
                        d["bowl_in_bowl"] = paired_mcnemar_and_ci(
                            bin_maps[(mk, cond)], bin_maps[(mk, "h12")], subset_filter=lambda k: _is_bowl_in_bowl(k[1])
                        )
                        d["non_bowl_in_bowl"] = paired_mcnemar_and_ci(
                            bin_maps[(mk, cond)], bin_maps[(mk, "h12")], subset_filter=lambda k: not _is_bowl_in_bowl(k[1])
                        )
                    bm_data["self_deltas"][cond][mk] = d

        for cond in conditions:
            bm_data["vs_base"][cond] = {}
            bm_data["vs_lam_base"][cond] = {}
            for mk in MODEL_ORDER:
                if (mk, cond) in bin_maps and ("base_q4", cond) in bin_maps and mk != "base_q4":
                    bm_data["vs_base"][cond][mk] = paired_mcnemar_and_ci(bin_maps[(mk, cond)], bin_maps[("base_q4", cond)])
                if (mk, cond) in bin_maps and ("lam_base", cond) in bin_maps and mk != "lam_base":
                    bm_data["vs_lam_base"][cond][mk] = paired_mcnemar_and_ci(bin_maps[(mk, cond)], bin_maps[("lam_base", cond)])

        for cond in ("h8", "h4", "eb_h12"):
            bm_data["delta_gap_base"][cond] = {}
            bm_data["delta_gap_lam_base"][cond] = {}
            for mk in MODEL_ORDER:
                if (
                    mk != "base_q4"
                    and (mk, cond) in bin_maps
                    and ("base_q4", cond) in bin_maps
                    and (mk, "h12") in bin_maps
                    and ("base_q4", "h12") in bin_maps
                ):
                    bm_data["delta_gap_base"][cond][mk] = paired_bootstrap_delta_gap(
                        bin_maps[(mk, cond)], bin_maps[("base_q4", cond)],
                        bin_maps[(mk, "h12")], bin_maps[("base_q4", "h12")],
                    )
                if (
                    mk != "lam_base"
                    and (mk, cond) in bin_maps
                    and ("lam_base", cond) in bin_maps
                    and (mk, "h12") in bin_maps
                    and ("lam_base", "h12") in bin_maps
                ):
                    bm_data["delta_gap_lam_base"][cond][mk] = paired_bootstrap_delta_gap(
                        bin_maps[(mk, cond)], bin_maps[("lam_base", cond)],
                        bin_maps[(mk, "h12")], bin_maps[("lam_base", "h12")],
                    )

        summary["benchmarks"][bm] = bm_data

    atomic_write_json(summary, D52_OUTPUT_DIR / "d5_2_summary.json")
    return summary


def generate_markdown_report(summary: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# D5.2 — Execution Horizon & Event-Balanced Policy Learning 实验报告\n")
    lines.append("## 1. 历史基线核查与公平分组配置\n")
    lines.append("- **原始控制配置核查**（[`exp/e5/__init__.py`](file:///data2/huangxiangyun/project/icl/exp/e5/__init__.py)、[`exp/e5/eval_libero_chain.py`](file:///data2/huangxiangyun/project/icl/exp/e5/eval_libero_chain.py)）：`ACTION_HORIZON = 16`、`EXEC_HORIZON = 12`、DDIM-16、`QUERY_HISTORY = 2`、`WARMUP_STEPS = 12`、`MAX_STEPS = 550`（20Hz）。")
    lines.append("- **`Base`（无 Behavior Encoder）历史审计与同架构补齐**：历史上仅有 `D5-Base`（`exp_d/d5/outputs/policies/d5_base/`）采用无 Behavior Encoder 的原始 stride-4 4×4 DINO 帧作为 Demo，但其 Query 侧为 `16×16`（Combo `20.7%`，Chain 早停于 18.5K），而 `D0_2_fix`（Scratch）包含端到端训练的 4-slot `AnchorPromptPooler4x4`（并非无编码器原始 DINO）。为确保与全部 Q4×4 预训练模型严格公平对照，本实验在 `Q4×4` 查询侧（`64` tokens，与 Demo 相同的 4×4 DINO，**不使用 16×16**）补齐了同架构 **`Base (Q4×4)`**（`Q4RawS4Policy`，`37,540,587` 参数，仅增加 `1,536` 参数的 `subframe_pos_emb`，其余 `SlimSpatialVisualSkipConditioner`、4 层 QK-RMSNorm `ReferenceReader`、`ConditionalUnet1D` 27.34M 与 `D2CompactPolicy` `37,539,051` 完全一致）。")
    lines.append("- **`LAM_Base` 历史核查**：对应 `D2 DINO-32 Base`（`exp_d/d2/outputs/policies/dino32_base/`，32-token 空间锚定编码器连续 Base LAM `4K→16K`、关闭 Reuse，`Q4×4` `D2CompactPolicy` `37.54M`）。")
    lines.append("- **架构分组**：")
    lines.append("  - **Group 1（统一 Q4×4 架构，`D2CompactPolicy` / `Q4RawS4Policy`）**：`Base (Q4×4)`、`LAM_Base`、`D2 E38-B`、`D3-CellReuse`、`D4.3-Unified`、`D4.4 Arm A`。")
    lines.append("  - **Group 2（双尺度 Dual-Scale 架构，`D51DualScalePolicy` `37.69M`）**：`D5.1-C`（冻结 `D3-CellReuse` 编码器 + 64D 局部高频残差），与 Group 1 分组报告并同步对照其同编码器 Q4 基线 `D3-CellReuse` 及 `Base (Q4×4)` / `LAM_Base`。\n")

    # Helper to render benchmark tables
    for bm, bm_title in (("combination", "LIBERO Combination Unseen-10 (N=1,000 + CF 200 + NoDemo 200)"), ("chain", "LIBERO Goal Chain (N=1,000 + CF 500 + NoDemo 200)")):
        bd = summary["benchmarks"][bm]
        lines.append(f"---\n\n## 2.{'1' if bm=='combination' else '2'} {bm_title}\n")

        # Part A main table
        lines.append("### D5.2-A — Execution Horizon 闭环主表（零训练，H=12 历史对照 vs H=8 vs H=4）\n")
        if bm == "combination":
            lines.append("| 组别 | 模型 | H=12 SR (Def/Shf) | H=8 SR (Def/Shf) | ΔSR(H8-H12) [95% CI, p] | H=4 SR (Def/Shf) | ΔSR(H4-H12) [95% CI, p] | H12/H8/H4 cSR(正抓) | H12/H8/H4 套碗 SR | H12/H8/H4 非套碗 SR | H12/H8/H4 `wb/wp/ng` |")
            lines.append("|---|---|---:|---:|---|---:|---|---:|---:|---:|---|")
        else:
            lines.append("| 组别 | 模型 | H=12 SR (Def/Shf) | H=8 SR (Def/Shf) | ΔSR(H8-H12) [95% CI, p] | H=4 SR (Def/Shf) | ΔSR(H4-H12) [95% CI, p] | H12/H8/H4 CF_DFR | H12/H8/H4 `s1_to` | H12/H8/H4 `s1_reg` | H12/H8/H4 `grasp_no_sg / ng` |")
            lines.append("|---|---|---:|---:|---|---:|---|---:|---:|---:|---|")

        for mk in MODEL_ORDER:
            grp = "Q4" if mk in Q4_GROUP_MODELS else "Dual"
            lbl = MODEL_SPECS[mk]["label"]
            m12 = bd["metrics"][mk].get("h12")
            m8 = bd["metrics"][mk].get("h8")
            m4 = bd["metrics"][mk].get("h4")
            d8 = bd["self_deltas"]["h8"].get(mk)
            d4 = bd["self_deltas"]["h4"].get(mk)

            def _sr_str(m):
                return f"**{m['pooled_sr']:.1f}%** ({m['default_sr']:.1f}/{m['shifted_sr']:.1f})" if m else "—"

            d8_s = f"{_fmt_pp(d8['diff_pp'])} {_fmt_ci(d8['ci95_pp'])}, p={_fmt_p(d8['mcnemar_p'])}" if d8 else "—"
            d4_s = f"{_fmt_pp(d4['diff_pp'])} {_fmt_ci(d4['ci95_pp'])}, p={_fmt_p(d4['mcnemar_p'])}" if d4 else "—"

            if bm == "combination":
                csr = " / ".join(_fmt_pct(m["csr_correct_grasp"]) if m else "—" for m in (m12, m8, m4))
                bib = " / ".join(_fmt_pct(m["bowl_in_bowl"]["sr"]) if m else "—" for m in (m12, m8, m4))
                nbib = " / ".join(_fmt_pct(m["non_bowl_in_bowl"]["sr"]) if m else "—" for m in (m12, m8, m4))
                f3 = " ; ".join(f"{m['wb']}/{m['wp']}/{m['ng']}" if m else "—" for m in (m12, m8, m4))
                lines.append(f"| {grp} | {lbl} | {_sr_str(m12)} | {_sr_str(m8)} | {d8_s} | {_sr_str(m4)} | {d4_s} | {csr} | {bib} | {nbib} | `{f3}` |")
            else:
                cf = " / ".join(_fmt_pct(m["cf_dfr"]) if m else "—" for m in (m12, m8, m4))
                s1t = " / ".join(str(m["s1_to"]) if m else "—" for m in (m12, m8, m4))
                s1r = " / ".join(str(m["s1_reg"]) if m else "—" for m in (m12, m8, m4))
                gng = " ; ".join(f"{m['grasp_no_sg']}/{m['ng']}" if m else "—" for m in (m12, m8, m4))
                lines.append(f"| {grp} | {lbl} | {_sr_str(m12)} | {_sr_str(m8)} | {d8_s} | {_sr_str(m4)} | {d4_s} | {cf} | {s1t} | {s1r} | `{gng}` |")

        # Part B main table
        lines.append("\n### D5.2-B — Event-Balanced Sampling 闭环主表（重训下游，严格 H=12）\n")
        if bm == "combination":
            lines.append("| 组别 | 模型 | 原 Uniform SR (Def/Shf) | EB SR (Def/Shf) | ΔSR [95% CI, p] | cSR(正抓) U→EB | 套碗 SR U→EB | 非套碗 SR U→EB | `wb/wp/ng` U → EB | CF / NoDemo (EB) |")
            lines.append("|---|---|---:|---:|---|---:|---:|---:|---|---|")
        else:
            lines.append("| 组别 | 模型 | 原 Uniform SR (Def/Shf) | EB SR (Def/Shf) | ΔSR [95% CI, p] | CF_DFR U→EB | CF OrigSR (EB) | NoDemo (EB) | `s1_to / s1_reg` U→EB | `grasp_no_sg / ng` U→EB |")
            lines.append("|---|---|---:|---:|---|---:|---:|---:|---|---|")

        for mk in MODEL_ORDER:
            grp = "Q4" if mk in Q4_GROUP_MODELS else "Dual"
            lbl = MODEL_SPECS[mk]["label"]
            m12 = bd["metrics"][mk].get("h12")
            meb = bd["metrics"][mk].get("eb_h12")
            deb = bd["self_deltas"]["eb_h12"].get(mk)
            u_s = f"{m12['pooled_sr']:.1f}% ({m12['default_sr']:.1f}/{m12['shifted_sr']:.1f})" if m12 else "—"
            e_s = f"**{meb['pooled_sr']:.1f}%** ({meb['default_sr']:.1f}/{meb['shifted_sr']:.1f})" if meb else "—"
            d_s = f"{_fmt_pp(deb['diff_pp'])} {_fmt_ci(deb['ci95_pp'])}, p={_fmt_p(deb['mcnemar_p'])}" if deb else "—"
            if bm == "combination":
                csr = f"{m12['csr_correct_grasp']:.1f}%→{meb['csr_correct_grasp']:.1f}%" if (m12 and meb) else "—"
                bib = f"{m12['bowl_in_bowl']['sr']:.1f}%→{meb['bowl_in_bowl']['sr']:.1f}%" if (m12 and meb) else "—"
                nbib = f"{m12['non_bowl_in_bowl']['sr']:.1f}%→{meb['non_bowl_in_bowl']['sr']:.1f}%" if (m12 and meb) else "—"
                f_s = f"`{m12['wb']}/{m12['wp']}/{m12['ng']}` → `{meb['wb']}/{meb['wp']}/{meb['ng']}`" if (m12 and meb) else "—"
                cfnd = f"{_fmt_pct(meb['cf_sr'])} / {_fmt_pct(meb['no_demo_sr'])}" if meb else "—"
                lines.append(f"| {grp} | {lbl} | {u_s} | {e_s} | {d_s} | {csr} | {bib} | {nbib} | {f_s} | {cfnd} |")
            else:
                cf = f"{_fmt_pct(m12['cf_dfr'])}→{_fmt_pct(meb['cf_dfr'])}" if (m12 and meb) else "—"
                cfo = _fmt_pct(meb["cf_orig_sr"]) if meb else "—"
                nd = _fmt_pct(meb["no_demo_sr"]) if meb else "—"
                s1 = f"`{m12['s1_to']}/{m12['s1_reg']}` → `{meb['s1_to']}/{meb['s1_reg']}`" if (m12 and meb) else "—"
                gn = f"`{m12['grasp_no_sg']}/{m12['ng']}` → `{meb['grasp_no_sg']}/{meb['ng']}`" if (m12 and meb) else "—"
                lines.append(f"| {grp} | {lbl} | {u_s} | {e_s} | {d_s} | {cf} | {cfo} | {nd} | {s1} | {gn} |")

        # Gap & ΔGap table vs Base (Q4x4) and vs LAM_Base
        for ref_key, ref_name, vs_field, dgap_field in (
            ("base_q4", "Base (Q4×4)", "vs_base", "delta_gap_base"),
            ("lam_base", "LAM_Base", "vs_lam_base", "delta_gap_lam_base"),
        ):
            lines.append(f"\n### 相对于同配置 {ref_name} 的绝对差值（Gap, pp）与增益变化（ΔGap, Paired Bootstrap）\n")
            lines.append("| 组别 | 模型 | Gap@H12 (p) | Gap@H8 (p) | ΔGap(H8) [95% CI, p] | Gap@H4 (p) | ΔGap(H4) [95% CI, p] | Gap@EB (p) | ΔGap(EB) [95% CI, p] |")
            lines.append("|---|---|---:|---:|---|---:|---|---:|---|")
            for mk in MODEL_ORDER:
                if mk == ref_key:
                    continue
                grp = "Q4" if mk in Q4_GROUP_MODELS else "Dual*"
                lbl = MODEL_SPECS[mk]["label"]

                def _gap_s(cond):
                    v = bd[vs_field][cond].get(mk)
                    return f"{_fmt_pp(v['diff_pp'])} (p={_fmt_p(v['mcnemar_p'])})" if v else "—"

                def _dg_s(cond):
                    v = bd[dgap_field][cond].get(mk)
                    return f"{_fmt_pp(v['delta_gap_pp'])} {_fmt_ci(v['ci95_pp'])}, p={_fmt_p(v['boot_p'])}" if v else "—"

                lines.append(
                    f"| {grp} | {lbl} | {_gap_s('h12')} | {_gap_s('h8')} | {_dg_s('h8')} | "
                    f"{_gap_s('h4')} | {_dg_s('h4')} | {_gap_s('eb_h12')} | {_dg_s('eb_h12')} |"
                )

    # Inference frequency, latency & compute overhead
    lines.append("\n---\n\n## 3. D5.2-A 实际推理频次、延迟与计算开销\n")
    lines.append("| 基准 | 模型 | H=12 Replans/ep (Wall s) | H=8 Replans/ep (Wall s, 倍率) | H=4 Replans/ep (Wall s, 倍率) | B=1 DINO / Policy / Total (ms) |")
    lines.append("|---|---|---:|---:|---:|---|")
    for bm in ("combination", "chain"):
        bd = summary["benchmarks"][bm]
        for mk in MODEL_ORDER:
            m12 = bd["metrics"][mk].get("h12")
            m8 = bd["metrics"][mk].get("h8")
            m4 = bd["metrics"][mk].get("h4")
            b1 = (m8 or m4 or m12 or {}).get("b1_bench")
            b1_s = f"{b1['b1_dinov2_ms']:.2f} / {b1['b1_policy_ms']:.2f} / **{b1['b1_total_ms']:.2f}**" if b1 else "—"
            r12 = m12.get("mean_replans") if m12 else None
            r8 = m8.get("mean_replans") if m8 else None
            r4 = m4.get("mean_replans") if m4 else None
            w12 = m12.get("wall_sec_1000") if m12 else None
            w8 = m8.get("wall_sec_1000") if m8 else None
            w4 = m4.get("wall_sec_1000") if m4 else None
            s12 = f"{r12:.1f} ({w12:.0f}s)" if (r12 and w12) else (f"— ({w12:.0f}s)" if w12 else "—")
            s8 = f"{r8:.1f} ({w8:.0f}s, {r8/r12:.2f}×)" if (r8 and r12 and w8) else (f"{r8:.1f} ({w8:.0f}s)" if (r8 and w8) else "—")
            s4 = f"{r4:.1f} ({w4:.0f}s, {r4/r12:.2f}×)" if (r4 and r12 and w4) else (f"{r4:.1f} ({w4:.0f}s)" if (r4 and w4) else "—")
            lines.append(f"| {bm} | {MODEL_SPECS[mk]['label']} | {s12} | {s8} | {s4} | {b1_s} |")

    # D5.2-B Sampling Audit & Stage-Wise Action Error / Gripper Accuracy
    lines.append("\n---\n\n## 4. D5.2-B 事件采样统计与分阶段动作误差 / 夹爪准确率\n")
    lines.append("### 4.1 实际各阶段采样比例核查（保持任务及轨迹分布不变）\n")
    lines.append("| 基准 | 采样方式 | Grasp-Near | Release-Near | Carry | Approach/Retreat | Grasp∈H16 | Release∈H16 | Ep L1 Drift | Task L1 Drift |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for bm in ("combination", "chain"):
        bd = summary["benchmarks"][bm]
        sa = None
        for mk in MODEL_ORDER:
            tr = bd["training"].get(mk, {}).get("event_balanced", {})
            if tr.get("sampling_audit"):
                sa = tr["sampling_audit"]
                break
        if sa:
            uf = sa["uniform_phase_frac"]
            ef = sa["empirical_phase_frac"] or sa["expected_eb_phase_frac"]
            lines.append(f"| {bm} | Uniform (原始) | {uf['grasp_near']*100:.1f}% | {uf['release_near']*100:.1f}% | {uf['carry']*100:.1f}% | {uf['approach_retreat']*100:.1f}% | — | — | 0.00000 | 0.00000 |")
            lines.append(
                f"| {bm} | Event-Balanced (50/25/25) | **{ef['grasp_near']*100:.1f}%** | **{ef['release_near']*100:.1f}%** | "
                f"{ef['carry']*100:.1f}% | {ef['approach_retreat']*100:.1f}% | {sa['empirical_grasp_in_h16_frac']*100:.1f}% | "
                f"{sa['empirical_release_in_h16_frac']*100:.1f}% | `{sa['episode_dist_l1_drift']:.5f}` | `{sa['task_dist_l1_drift']:.5f}` |"
            )

    lines.append("\n### 4.2 Val-1024 抓取 / 搬运 / 释放阶段动作误差（MSE10）及夹爪准确率（Uniform → Event-Balanced）\n")
    sm = summary.get("stage_metrics", {})
    for bm in ("combination", "chain"):
        if bm not in sm:
            continue
        lines.append(f"\n#### {bm.upper()} Held-Out Val-1024\n")
        lines.append("| 模型 | 总体 MSE10 (U→EB) | 总体 GripAcc (U→EB) | 抓取 MSE10 (U→EB) | 抓取 GripAcc / TransAcc (U→EB) | 搬运 MSE10 (U→EB) | 搬运 GripAcc (U→EB) | 释放 MSE10 (U→EB) | 释放 GripAcc / TransAcc (U→EB) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for mk in MODEL_ORDER:
            entry = sm[bm].get(mk, {})
            u = entry.get("uniform", {}).get("stages")
            e = entry.get("event_balanced", {}).get("stages")
            if not (u and e):
                continue

            def _pair_f(ph, key, pct=False):
                v0 = u[ph].get(key)
                v1 = e[ph].get(key)
                if v0 is None or v1 is None:
                    return "—"
                if pct:
                    return f"{v0*100:.2f}%→{v1*100:.2f}%"
                return f"{v0:.5f}→{v1:.5f}"

            lines.append(
                f"| {MODEL_SPECS[mk]['label']} | {_pair_f('overall','mse10_h16')} | {_pair_f('overall','grip_acc_h16',True)} | "
                f"{_pair_f('grasp_near','mse10_h16')} | {_pair_f('grasp_near','grip_acc_h16',True)} / {_pair_f('grasp_near','grip_trans_acc',True)} | "
                f"{_pair_f('carry','mse10_h16')} | {_pair_f('carry','grip_acc_h16',True)} | "
                f"{_pair_f('release_near','mse10_h16')} | {_pair_f('release_near','grip_acc_h16',True)} / {_pair_f('release_near','grip_trans_acc',True)} |"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--write-report", action="store_true")
    args = p.parse_args()

    summary = collect_all_results(seed=args.seed)
    print(f"[D5.2 Analyze] Wrote {D52_OUTPUT_DIR / 'd5_2_summary.json'}", flush=True)
    if args.write_report:
        md = generate_markdown_report(summary)
        (D52_ROOT / "REPORT.md").write_text(md)
        print(f"[D5.2 Analyze] Wrote {D52_ROOT / 'REPORT.md'} ({len(md)} bytes)", flush=True)


if __name__ == "__main__":
    main()
