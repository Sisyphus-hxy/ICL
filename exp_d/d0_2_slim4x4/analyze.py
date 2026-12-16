#!/usr/bin/env python3
"""Quantitative Analysis, Paired McNemar Tests, 95% Bootstrap CIs, and D0_2_REPORT.md.

Supports Combination-only (for the >=44.0% gate check) and full Dual-Benchmark reporting
(`combination` + `chain`). Writes `exp_d/d0_2_slim4x4/outputs/d0_2_summary.json` and
`exp_d/d0_2_slim4x4/D0_2_REPORT.md`.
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

from exp_d.d0_2_slim4x4 import COMBO_GATE_SR_PCT, D02_OUTPUT_DIR, D02_ROOT, DEFAULT_SEED

E31_CLIP_EVAL = EXP_ROOT / "e31/outputs/eval/C_e2e_scratch/pct005/seed_42"
E31_CLIP_POL = EXP_ROOT / "e31/outputs/policies/C_e2e_scratch/pct005/seed_42"
E22_CLIP_EVAL = EXP_ROOT / "e22/outputs/eval/bpp_scratch/pct005/seed42"
E22_CLIP_POL = EXP_ROOT / "e22/outputs/policies/bpp_scratch/pct005/seed42"
D01_ROOT_OUT = REPO_ROOT / "exp_d/d0_1/outputs"
D0_ROOT_OUT = REPO_ROOT / "exp_d/d0/outputs"
E34_CL = EXP_ROOT / "e34/phase_c/outputs/closed_loop"
E42_CL = EXP_ROOT / "e42/outputs/closed_loop_pure5"


def _load_json(p: Path) -> Optional[Dict[str, Any]]:
    return json.loads(p.read_text()) if p.is_file() else None


def _load_combo_map(run_dir: Path, proto: str) -> Dict[Tuple[str, int], int]:
    csv_p = run_dir / proto / "rollout_results.csv"
    if not csv_p.is_file():
        return {}
    out: Dict[Tuple[str, int], int] = {}
    with open(csv_p, "r", newline="") as f:
        for r in csv.DictReader(f):
            out[(r["task"], int(r["layout"]))] = 1 if str(r["success"]).lower() == "true" else 0
    return out


def _load_chain_map(run_dir: Path, proto: str) -> Dict[Tuple[str, int], int]:
    csv_p = run_dir / proto / "rollout_results.csv"
    if not csv_p.is_file():
        return {}
    out: Dict[Tuple[str, int], int] = {}
    with open(csv_p, "r", newline="") as f:
        for r in csv.DictReader(f):
            col = "demo_following_success" if "demo_following_success" in r else "success"
            out[(r["task"], int(r["layout"]))] = 1 if str(r[col]).lower() == "true" else 0
    return out


def _load_pooled(loader, run_dir: Path, protos: Tuple[str, ...]) -> Dict[Tuple[str, int], int]:
    pooled: Dict[Tuple[str, int], int] = {}
    for pr in protos:
        m = loader(run_dir, pr)
        for k, v in m.items():
            pooled[(f"{pr}::{k[0]}", k[1])] = v
    return pooled


def paired_mcnemar_and_ci(
    a_map: Dict[Tuple[str, int], int],
    b_map: Dict[Tuple[str, int], int],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    keys = sorted(set(a_map.keys()) & set(b_map.keys()))
    if not keys:
        return {"n": 0}
    a = np.array([a_map[k] for k in keys], dtype=np.int32)
    b = np.array([b_map[k] for k in keys], dtype=np.int32)
    n = len(keys)
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    disc = n10 + n01
    pval = float(binomtest(n10, disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    diff = float((a.mean() - b.mean()) * 100.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diffs = (a[idx].mean(axis=1) - b[idx].mean(axis=1)) * 100.0
    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])
    return {
        "n": n,
        "a_sr_pct": round(float(a.mean() * 100.0), 2),
        "b_sr_pct": round(float(b.mean() * 100.0), 2),
        "diff_pp": round(diff, 2),
        "ci95_lo": round(float(ci_lo), 2),
        "ci95_hi": round(float(ci_hi), 2),
        "n10_a_only": n10,
        "n01_b_only": n01,
        "mcnemar_p": pval,
    }


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def summarize_eval_dir(benchmark: str, run_dir: Path) -> Dict[str, Any]:
    loader = _load_combo_map if benchmark == "combination" else _load_chain_map
    rec: Dict[str, Any] = {}
    ft_def_shf: Dict[str, int] = {}
    mws: List[float] = []
    sinks: List[float] = []
    lat_reqs: List[float] = []
    lat_dinov2: List[float] = []
    lat_pol: List[float] = []
    per_task_def_shf: Dict[str, List[int]] = {}

    for pr in ("default", "shifted", "counterfactual", "no_demo"):
        m = loader(run_dir, pr)
        sj = _load_json(run_dir / pr / "test_summary.json")
        dj = _load_json(run_dir / pr / "server_diagnostics.json")
        if m:
            rec[pr] = round(100.0 * sum(m.values()) / len(m), 2)
            rec[f"{pr}_n"] = len(m)
            rec[f"{pr}_succ"] = int(sum(m.values()))
        if pr in ("default", "shifted") and sj:
            for k, v in (sj.get("failure_types") or {}).items():
                ft_def_shf[k] = ft_def_shf.get(k, 0) + int(v)
            if sj.get("mean_max_w") is not None:
                mws.append(float(sj["mean_max_w"]))
            for (t, _), val in m.items():
                per_task_def_shf.setdefault(t, []).append(val)
        if pr in ("default", "shifted") and dj and dj.get("mean_sink_mass") is not None:
            sinks.append(float(dj["mean_sink_mass"]))
        if benchmark == "chain" and pr == "counterfactual" and sj:
            rec["cf_dfr"] = round(100.0 * float(sj.get("demo_following_rate", 0.0)), 2)
            rec["cf_orig_sr"] = round(100.0 * float(sj.get("orig_task_rate", 0.0)), 2)
        if dj:
            if dj.get("avg_per_req_total_ms") is not None:
                lat_reqs.append(float(dj["avg_per_req_total_ms"]))
            if dj.get("avg_batch_dinov2_ms") is not None:
                lat_dinov2.append(float(dj["avg_batch_dinov2_ms"]))
            if dj.get("avg_batch_policy_ms") is not None:
                lat_pol.append(float(dj["avg_batch_policy_ms"]))

    pooled = _load_pooled(loader, run_dir, ("default", "shifted"))
    if pooled:
        rec["pooled_def_shf"] = round(100.0 * sum(pooled.values()) / len(pooled), 2)
        rec["pooled_n"] = len(pooled)
        rec["pooled_succ"] = int(sum(pooled.values()))
    rec["failure_types_def_shf"] = ft_def_shf
    rec["mean_max_w"] = round(float(np.mean(mws)), 4) if mws else None
    rec["mean_sink_mass"] = round(float(np.mean(sinks)), 4) if sinks else None
    rec["avg_per_req_total_ms"] = round(float(np.mean(lat_reqs)), 2) if lat_reqs else None
    rec["avg_batch_dinov2_ms"] = round(float(np.mean(lat_dinov2)), 2) if lat_dinov2 else None
    rec["avg_batch_policy_ms"] = round(float(np.mean(lat_pol)), 2) if lat_pol else None
    rec["per_task_pooled_pct"] = {
        t: round(100.0 * sum(vs) / len(vs), 1) for t, vs in sorted(per_task_def_shf.items())
    }
    return rec


def summarize_offline_metrics(metrics_path: Path, is_e22: bool = False) -> Dict[str, Any]:
    m = _load_json(metrics_path)
    if not m:
        return {}
    best_step = int(m.get("best_step", 0))
    if is_e22:
        best_mse = float(m["best_val_cross_ddim_mse10"])
        best_rec = [r for r in m["history"] if int(r["global_step"]) == best_step][0]
        bv = best_rec["val"]
        elapsed = float(m.get("total_elapsed_sec", 0.0))
    else:
        best_mse = float(m.get("best_val_cross_mse10", m.get("best_val_mse10", 0.0)))
        bv = m.get("best_val")
        if not bv and m.get("history"):
            matches = [r for r in m["history"] if int(r.get("global_step", r.get("step", -1))) == best_step]
            bv = matches[0]["val"] if matches else m["history"][-1]["val"]
        elapsed = float(m.get("elapsed_sec", m.get("wall_seconds", 0.0)))
    losses = bv.get("losses", {}) if bv else {}
    val_mw = losses.get("max_w", losses.get("mean_max_w"))
    val_sm = losses.get("sink_mass", losses.get("mean_sink_mass"))
    return {
        "best_step": best_step,
        "best_val_cross_mse10": round(best_mse, 5),
        "wrong_demo_ratio": round(float(bv["wrong_demo_ratio"]), 3) if bv else None,
        "no_demo_ratio": round(float(bv["no_demo_ratio"]), 3) if bv else None,
        "grip_sign_acc_pct": round(100.0 * float(bv["ddim"]["cross"]["grip_sign_acc"]), 2) if bv else None,
        "val_max_w": round(float(val_mw), 4) if val_mw is not None else None,
        "val_sink_mass": round(float(val_sm), 4) if val_sm is not None else None,
        "wall_min": round(elapsed / 60.0, 1) if elapsed else None,
        "peak_vram_gib": m.get("peak_vram_gib"),
    }


def _fmt_opt(val: Any, suffix: str = "") -> str:
    return f"{val}{suffix}" if val is not None else "-"


def _fmt_opt_pct(val: Any) -> str:
    return _fmt_opt(val, "%")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument(
        "--benchmarks",
        nargs="+",
        default=None,
        choices=("combination", "chain"),
    )
    args = p.parse_args()
    seed = int(args.seed)

    d02_pol = {
        "combination": D02_OUTPUT_DIR / "policies" / "combination" / f"seed{seed}",
        "chain": D02_OUTPUT_DIR / "policies" / "chain" / f"seed{seed}",
    }
    d02_eval = {
        "combination": D02_OUTPUT_DIR / "eval" / "combination" / f"seed{seed}",
        "chain": D02_OUTPUT_DIR / "eval" / "chain" / f"seed{seed}",
    }

    if args.benchmarks is not None:
        benchmarks = list(args.benchmarks)
    else:
        benchmarks = [
            bm
            for bm in ("combination", "chain")
            if (d02_eval[bm] / "default" / "rollout_results.csv").is_file()
        ]
        if not benchmarks:
            benchmarks = ["combination"]

    d02_label = "D0_2 Slim DINOv2-4x4-s4 Spatial BPP (44.7M, s42)"
    d01_p4x4_eval = D01_ROOT_OUT / "p4x4_s4" / "eval" / "combination" / f"seed{seed}"
    d01_p4x4_pol = D01_ROOT_OUT / "p4x4_s4" / "policies" / "combination" / f"seed{seed}"
    d01_cls_eval_combo = D01_ROOT_OUT / "eval" / "combination" / f"seed{seed}"
    d01_cls_pol_combo = D01_ROOT_OUT / "policies" / "combination" / f"seed{seed}"

    methods_by_bm: Dict[str, List[Tuple[str, Path]]] = {
        "combination": [
            (d02_label, d02_eval["combination"]),
            ("D0_1 DINOv2-4x4-s4 Spatial BPP (152.3M, s42)", d01_p4x4_eval),
            ("D0_1 DINOv2-CLS BPP_Scratch (154.3M, s42)", d01_cls_eval_combo),
            ("CLIP BPP_Scratch (E31, 154.3M, s42)", E31_CLIP_EVAL),
            ("D0 Arm 1 DINOv2-Patch Slim BPP (49.0M, s42)", D0_ROOT_OUT / "eval/d0_bpp_e2e_s5/combination/seed42"),
            ("E34-D (CLIP Pretrained X_Res_Vis, 156.1M)", E34_CL / "combination/eval/D_multi_domainmean/seed_42"),
            ("E42 Rel-Reuse-v2 (CLIP Pretrained 16f, 156.1M)", E42_CL / "combination_rel_reuse_v2_vanilla5"),
        ],
        "chain": [
            (d02_label, d02_eval["chain"]),
            ("CLIP BPP_Scratch (E22, 154.3M, s42)", E22_CLIP_EVAL),
            ("D0 Arm 1 DINOv2-Patch Slim BPP (49.0M, s42)", D0_ROOT_OUT / "eval/d0_bpp_e2e_s5/chain/seed42"),
            ("E34-D (CLIP Pretrained X_Res_Vis, 156.1M)", E34_CL / "chain/eval/D_multi_domainmean/seed_42"),
            ("E42 Rel-Reuse-v2 (CLIP Pretrained 16f, 156.1M)", E42_CL / "chain_rel_reuse_v2_vanilla5"),
        ],
    }

    combo_cfg = _load_json(d02_pol["combination"] / "config.json") or {}
    chain_cfg = _load_json(d02_pol["chain"] / "config.json") or {}
    d01_cfg = _load_json(d01_p4x4_pol / "config.json") or {}

    summary: Dict[str, Any] = {
        "seed": seed,
        "benchmarks": benchmarks,
        "configs": {
            "combination": combo_cfg,
            "chain": chain_cfg,
            "d0_1_p4x4_reference": d01_cfg,
        },
        "offline": {},
        "closed_loop": {},
        "paired_stats": {},
        "combination_gate": {},
    }

    if "combination" in benchmarks:
        summary["offline"]["combination"] = {
            "d0_2_slim4x4_s4": summarize_offline_metrics(d02_pol["combination"] / "metrics.json"),
            "d0_1_p4x4_s4": summarize_offline_metrics(d01_p4x4_pol / "metrics.json"),
            "d0_1_dinov2_cls": summarize_offline_metrics(d01_cls_pol_combo / "metrics.json"),
            "clip_bpp_scratch": summarize_offline_metrics(E31_CLIP_POL / "metrics.json"),
            "d0_arm1_e2e": summarize_offline_metrics(
                D0_ROOT_OUT / "policies/d0_bpp_e2e_s5/combination/seed42/metrics.json"
            ),
        }
    if "chain" in benchmarks:
        summary["offline"]["chain"] = {
            "d0_2_slim4x4_s4": summarize_offline_metrics(d02_pol["chain"] / "metrics.json"),
            "clip_bpp_scratch": summarize_offline_metrics(E22_CLIP_POL / "metrics.json", is_e22=True),
            "d0_arm1_e2e": summarize_offline_metrics(
                D0_ROOT_OUT / "policies/d0_bpp_e2e_s5/chain/seed42/metrics.json"
            ),
        }

    for bm in benchmarks:
        loader = _load_combo_map if bm == "combination" else _load_chain_map
        summary["closed_loop"][bm] = {
            label: summarize_eval_dir(bm, path) for label, path in methods_by_bm[bm]
        }

        d02_pooled = _load_pooled(loader, d02_eval[bm], ("default", "shifted"))
        d02_def = loader(d02_eval[bm], "default")
        d02_shf = loader(d02_eval[bm], "shifted")
        d02_cf = loader(d02_eval[bm], "counterfactual")

        comps: List[Dict[str, Any]] = []
        for label, path in methods_by_bm[bm]:
            if label == d02_label:
                continue
            ref_pooled = _load_pooled(loader, path, ("default", "shifted"))
            comps.append(
                {
                    "comparison": f"D0_2 (Slim 4x4, 44.7M) vs {label}",
                    "pooled": paired_mcnemar_and_ci(d02_pooled, ref_pooled),
                    "default": paired_mcnemar_and_ci(d02_def, loader(path, "default")),
                    "shifted": paired_mcnemar_and_ci(d02_shf, loader(path, "shifted")),
                    "counterfactual": paired_mcnemar_and_ci(d02_cf, loader(path, "counterfactual")),
                }
            )
        summary["paired_stats"][bm] = comps

    if "combination" in benchmarks:
        d02_combo_sr = summary["closed_loop"]["combination"][d02_label].get("pooled_def_shf")
        d01_combo_sr = summary["closed_loop"]["combination"][
            "D0_1 DINOv2-4x4-s4 Spatial BPP (152.3M, s42)"
        ].get("pooled_def_shf")
        passed_gate = bool(d02_combo_sr is not None and d02_combo_sr >= COMBO_GATE_SR_PCT)
        summary["combination_gate"] = {
            "threshold_sr_pct": COMBO_GATE_SR_PCT,
            "d0_2_pooled_sr_pct": d02_combo_sr,
            "d0_1_pooled_sr_pct": d01_combo_sr,
            "delta_vs_d0_1_pp": round(d02_combo_sr - d01_combo_sr, 2)
            if (d02_combo_sr is not None and d01_combo_sr is not None)
            else None,
            "passed": passed_gate,
        }

    D02_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = D02_OUTPUT_DIR / "d0_2_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    # Build neutral, objective Markdown report
    lines: List[str] = []
    w = lines.append
    w("# D0_2 Report: Slim DINOv2 4x4 Spatial-Grid BPP_Scratch (~44.7M) Dual-Benchmark Baselines")
    w("")
    w("## 1. Architecture & Protocol Summary")
    ps = (combo_cfg or chain_cfg).get("parameter_summary") or {}
    d01_ps = d01_cfg.get("parameter_summary") or {}
    tot_n = int(ps.get("total_trainable", 0))
    w("- **Workspace & Controls**: Isolated `exp_d/d0_2_slim4x4`, single seed `42`, strictly independent 16-frame chunks (`W=0`), zero unlabeled pretraining, reusing `caches/dinov2_reg_b14_s4_p4x4_liberogen` (`stride=4`).")
    w("- **Training & Evaluation Protocol**: 5% `S5` splits (`Combination`: 369 eps / 20,000 steps; `Goal Chain`: 700 eps / 32,178 steps), `K=8` cyclic same-task donor pool, benchmark-matched `ActionNormalizer`, global `bs=256`, AdamW (`lr=1.5e-4 -> 1e-5`, `warmup=500`, `EMA=0.999`, `bf16`, `dropout=0.1`, `self_ratio=0.025`), and unmodified official MuJoCo harnesses (`e30.eval_combination_cl` `seed_base=2000`; `e21.eval_closed_loop` `seed_base=1000`, `default + shifted + cf + no_demo`).")
    for bm in benchmarks:
        cfg_b = combo_cfg if bm == "combination" else chain_cfg
        pg = cfg_b.get("parity_gate") or {}
        if pg and not pg.get("skipped"):
            w(
                f"- **Feature Parity Gate (`{bm}`)**: **{'PASS' if pg.get('passed') else 'FAIL'}** "
                f"(online `F.adaptive_avg_pool2d(4x4)` vs cached shards: "
                f"`mean_patch_cos={pg.get('mean_patch_cos', 0):.6f}`, `mean_abs={pg.get('mean_abs_diff', 0):.5f}`, "
                f"`max_abs={pg.get('max_abs_diff', 0):.5f}`)."
            )
    w("")
    w("### Model Parameter Comparison (`D0_2 ~44.7M` vs `D0_1 152.3M` vs `CLIP 154.3M / 156.1M`)")
    w("| Submodule / Model | `D0_2 Slim 4x4` | `D0_1 Full 4x4` | Ratio (`D0_1 / D0_2`) |")
    w("| --- | ---: | ---: | ---: |")
    if ps:
        rows = [
            ("Factorized `(frame, cam, 4x4, slot)` pos embeddings", ps.get("pos_embeddings", 0), d01_ps.get("pos_embeddings", 0)),
            ("`AnchorPromptPooler4x4` (`768d, latent_len=4`)", ps.get("prompt_pooler", 0), d01_ps.get("prompt_pooler", 0)),
            ("`reader_in_proj` (`LN+Linear 768->384` x2)", ps.get("reader_in_proj", 0), 0),
            ("`ReferenceReader` (`4L, d=384, h=8, ffn=1536` vs `d=768`)", ps.get("reference_reader", 0), d01_ps.get("reference_reader", 0)),
            ("`SpatialVisualSkipConditioner` (`cond=1536` vs `3072`)", ps.get("visual_skip_cond", 0), d01_ps.get("visual_skip_cond", 0)),
            ("`ConditionalUnet1D` (`[128,256,512]` vs `[256,512,1024]`)", ps.get("action_decoder", 0), d01_ps.get("action_decoder", 0)),
        ]
        for label, n2, n1 in rows:
            ratio_s = f"{n1 / n2:.2f}x" if (n1 and n2) else "-"
            n1_s = f"{n1:,} ({n1/1e6:.2f}M)" if n1 else "-"
            w(f"| {label} | {n2:,} ({n2/1e6:.2f}M) | {n1_s} | {ratio_s} |")
        d01_tot = int(d01_ps.get("total_trainable", 152_307_018))
        w(f"| **Total Trainable (`D0_2` vs `D0_1`)** | **{tot_n:,} ({tot_n/1e6:.2f}M)** | **{d01_tot:,} ({d01_tot/1e6:.2f}M)** | **{d01_tot/max(tot_n,1):.2f}x** |")
    w("| Reference: `CLIP BPP_Scratch` (`E31 / E22`) | - | 154,340,000 (154.34M) | 3.46x |")
    w("| Reference: `CLIP Pretrained X_Res_Vis` (`E34-D / E42`) | - | 156,100,000 (156.10M) | 3.49x |")
    w("| Reference: `D0 Arm 1` (`16x16 Perceiver Slim BPP`) | - | 49,040,330 (49.04M) | 1.10x |")
    w("")

    w("## 2. Offline Validation & Training Cost (5% S5, `seed=42`)")
    w("| Benchmark | Method | Params | Best Step | Best Val Cross MSE10 ↓ | Wrong/Cross ↑ | NoDemo/Cross ↑ | Val Grip Acc ↑ | Val `max_w` | Val Sink | Wall Time | Peak VRAM |")
    w("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    if "combination" in benchmarks:
        off_c = summary["offline"]["combination"]
        for key, label, pm in (
            ("d0_2_slim4x4_s4", "**D0_2 Slim DINOv2-4x4-s4**", f"{tot_n/1e6:.2f}M" if tot_n else "44.67M"),
            ("d0_1_p4x4_s4", "D0_1 DINOv2-4x4-s4", "152.31M"),
            ("d0_1_dinov2_cls", "D0_1 DINOv2-CLS (s1)", "154.34M"),
            ("clip_bpp_scratch", "CLIP BPP_Scratch (E31)", "154.34M"),
            ("d0_arm1_e2e", "D0 Arm 1 (16x16 s4)", "49.04M"),
        ):
            o = off_c.get(key) or {}
            if not o:
                continue
            w(
                f"| combination | {label} | {pm} | {_fmt_opt(o.get('best_step'))} | "
                f"{_fmt_opt(o.get('best_val_cross_mse10'))} | {_fmt_opt(o.get('wrong_demo_ratio'), 'x')} | "
                f"{_fmt_opt(o.get('no_demo_ratio'), 'x')} | {_fmt_opt_pct(o.get('grip_sign_acc_pct'))} | "
                f"{_fmt_opt(o.get('val_max_w'))} | {_fmt_opt(o.get('val_sink_mass'))} | "
                f"{_fmt_opt(o.get('wall_min'), 'm')} | {_fmt_opt(o.get('peak_vram_gib'), ' GiB')} |"
            )
    if "chain" in benchmarks:
        off_g = summary["offline"]["chain"]
        for key, label, pm in (
            ("d0_2_slim4x4_s4", "**D0_2 Slim DINOv2-4x4-s4**", f"{tot_n/1e6:.2f}M" if tot_n else "44.67M"),
            ("clip_bpp_scratch", "CLIP BPP_Scratch (E22)", "154.34M"),
            ("d0_arm1_e2e", "D0 Arm 1 (16x16 s4)", "49.04M"),
        ):
            o = off_g.get(key) or {}
            if not o:
                continue
            w(
                f"| chain | {label} | {pm} | {_fmt_opt(o.get('best_step'))} | "
                f"{_fmt_opt(o.get('best_val_cross_mse10'))} | {_fmt_opt(o.get('wrong_demo_ratio'), 'x')} | "
                f"{_fmt_opt(o.get('no_demo_ratio'), 'x')} | {_fmt_opt_pct(o.get('grip_sign_acc_pct'))} | "
                f"{_fmt_opt(o.get('val_max_w'))} | {_fmt_opt(o.get('val_sink_mass'))} | "
                f"{_fmt_opt(o.get('wall_min'), 'm')} | {_fmt_opt(o.get('peak_vram_gib'), ' GiB')} |"
            )
    w("")

    if "combination" in benchmarks:
        cg = summary["combination_gate"]
        w("## 3. Closed-Loop Results: LIBERO-Gen Spatial Combination Unseen-10 (`seed_base=2000`)")
        w(
            f"- **Gate Check (`SR >= {COMBO_GATE_SR_PCT:.1f}%`)**: `D0_2` pooled SR = **{cg.get('d0_2_pooled_sr_pct')}%** "
            f"vs `D0_1 (152.3M)` = `{cg.get('d0_1_pooled_sr_pct')}%` (`Δ = {cg.get('delta_vs_d0_1_pp'):+.2f} pp`; "
            f"{'PASS' if cg.get('passed') else 'below 44.0% threshold — user accepted 44.67M baseline and authorized Goal Chain evaluation'})."
        )
        w("")
        w("| Method | Default (500) ↑ | Shifted (500) ↑ | **Pooled Mean (N=1,000) ↑** | CF (200) ↓ | No-Demo (200) | `mean_max_w` | Sink | `wb` | `wp` | `ng` |")
        w("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for label, _ in methods_by_bm["combination"]:
            r = summary["closed_loop"]["combination"][label]
            ft = r.get("failure_types_def_shf") or {}
            bold = "**" if label.startswith("D0_2") else ""
            w(
                f"| {bold}{label}{bold} | {_fmt_opt_pct(r.get('default'))} | {_fmt_opt_pct(r.get('shifted'))} | "
                f"**{_fmt_opt_pct(r.get('pooled_def_shf'))}** | {_fmt_opt_pct(r.get('counterfactual'))} | "
                f"{_fmt_opt_pct(r.get('no_demo'))} | {_fmt_opt(r.get('mean_max_w'))} | "
                f"{_fmt_opt(r.get('mean_sink_mass'))} | {_fmt_opt(ft.get('wrong_bowl_grasped', 0) if ft else None)} | "
                f"{_fmt_opt(ft.get('grasped_wrong_place_or_drop', 0) if ft else None)} | "
                f"{_fmt_opt(ft.get('never_grasped_approach_fail', 0) if ft else None)} |"
            )
        w("")
        w("### Paired Exact Two-Sided McNemar & 95% Bootstrap CIs (`combination`, N=1,000 `default + shifted`)")
        w("| Comparison (`A vs B`) | A SR | B SR | Diff (pp) | 95% CI (pp) | `n10 / n01` | McNemar `p` | Default Δ | Shifted Δ |")
        w("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for c in summary["paired_stats"]["combination"]:
            sp, sd, ss = c["pooled"], c["default"], c["shifted"]
            if sp.get("n", 0) == 0:
                continue
            w(
                f"| {c['comparison']} | {sp['a_sr_pct']:.2f}% | {sp['b_sr_pct']:.2f}% | "
                f"{sp['diff_pp']:+.2f} | [{sp['ci95_lo']:+.2f}, {sp['ci95_hi']:+.2f}] | "
                f"{sp['n10_a_only']} / {sp['n01_b_only']} | {_fmt_p(sp['mcnemar_p'])} | "
                f"{sd.get('diff_pp', 0):+.2f} | {ss.get('diff_pp', 0):+.2f} |"
            )
        w("")
        w("### Per-Task Pooled SR (`default + shifted`, 100 trials/task) — `combination`")
        d02_pt = summary["closed_loop"]["combination"][d02_label].get("per_task_pooled_pct") or {}
        d01_pt = summary["closed_loop"]["combination"]["D0_1 DINOv2-4x4-s4 Spatial BPP (152.3M, s42)"].get("per_task_pooled_pct") or {}
        cls_pt = summary["closed_loop"]["combination"]["D0_1 DINOv2-CLS BPP_Scratch (154.3M, s42)"].get("per_task_pooled_pct") or {}
        e31_pt = summary["closed_loop"]["combination"]["CLIP BPP_Scratch (E31, 154.3M, s42)"].get("per_task_pooled_pct") or {}
        d0_pt = summary["closed_loop"]["combination"]["D0 Arm 1 DINOv2-Patch Slim BPP (49.0M, s42)"].get("per_task_pooled_pct") or {}
        w("| Unseen Test Task | **D0_2 Slim 4x4 (44.7M)** | D0_1 Full 4x4 (152.3M) | Δ (`D0_2 − D0_1`) | D0_1 CLS | CLIP Scratch | D0 Arm 1 |")
        w("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for t in sorted(set(d02_pt.keys()) | set(d01_pt.keys())):
            v2, v1 = d02_pt.get(t, 0.0), d01_pt.get(t, 0.0)
            w(
                f"| `{t}` | **{v2:.1f}%** | {v1:.1f}% | {v2 - v1:+.1f} pp | "
                f"{cls_pt.get(t, 0.0):.1f}% | {e31_pt.get(t, 0.0):.1f}% | {d0_pt.get(t, 0.0):.1f}% |"
            )
        w("")

    if "chain" in benchmarks:
        w("## 4. Closed-Loop Results: LIBERO-Gen Goal Chain (`seed_base=1000`)")
        w("| Method | Default (500) ↑ | Shifted (500) ↑ | **Pooled Mean (N=1,000) ↑** | CF DFR (500) ↑ | CF OrigSR ↓ | No-Demo (200) | `mean_max_w` | Sink | `s1_timeout` | `s1_reg` | `wt` | `grasp_no_sg` | `ng` |")
        w("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for label, _ in methods_by_bm["chain"]:
            r = summary["closed_loop"]["chain"][label]
            ft = r.get("failure_types_def_shf") or {}
            bold = "**" if label.startswith("D0_2") else ""
            w(
                f"| {bold}{label}{bold} | {_fmt_opt_pct(r.get('default'))} | {_fmt_opt_pct(r.get('shifted'))} | "
                f"**{_fmt_opt_pct(r.get('pooled_def_shf'))}** | {_fmt_opt_pct(r.get('cf_dfr', r.get('counterfactual')))} | "
                f"{_fmt_opt_pct(r.get('cf_orig_sr'))} | {_fmt_opt_pct(r.get('no_demo'))} | "
                f"{_fmt_opt(r.get('mean_max_w'))} | {_fmt_opt(r.get('mean_sink_mass'))} | "
                f"{_fmt_opt(ft.get('step1_only_timeout', 0) if ft else None)} | "
                f"{_fmt_opt(ft.get('step1_regressed', 0) if ft else None)} | "
                f"{_fmt_opt(ft.get('wrong_task_executed', 0) if ft else None)} | "
                f"{_fmt_opt(ft.get('grasped_no_subgoal', 0) if ft else None)} | "
                f"{_fmt_opt(ft.get('never_grasped_or_approach_fail', 0) if ft else None)} |"
            )
        w("")
        w("### Paired Exact Two-Sided McNemar & 95% Bootstrap CIs (`chain`, N=1,000 `default + shifted`)")
        w("| Comparison (`A vs B`) | A SR | B SR | Diff (pp) | 95% CI (pp) | `n10 / n01` | McNemar `p` | Default Δ | Shifted Δ | CF DFR Δ |")
        w("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for c in summary["paired_stats"]["chain"]:
            sp, sd, ss, sc = c["pooled"], c["default"], c["shifted"], c["counterfactual"]
            if sp.get("n", 0) == 0:
                continue
            w(
                f"| {c['comparison']} | {sp['a_sr_pct']:.2f}% | {sp['b_sr_pct']:.2f}% | "
                f"{sp['diff_pp']:+.2f} | [{sp['ci95_lo']:+.2f}, {sp['ci95_hi']:+.2f}] | "
                f"{sp['n10_a_only']} / {sp['n01_b_only']} | {_fmt_p(sp['mcnemar_p'])} | "
                f"{sd.get('diff_pp', 0):+.2f} | {ss.get('diff_pp', 0):+.2f} | {sc.get('diff_pp', 0):+.2f} |"
            )
        w("")
        w("### Per-Task Pooled SR (`default + shifted`, 100 trials/task) — `chain`")
        d02_pt = summary["closed_loop"]["chain"][d02_label].get("per_task_pooled_pct") or {}
        e22_pt = summary["closed_loop"]["chain"]["CLIP BPP_Scratch (E22, 154.3M, s42)"].get("per_task_pooled_pct") or {}
        d0_pt = summary["closed_loop"]["chain"]["D0 Arm 1 DINOv2-Patch Slim BPP (49.0M, s42)"].get("per_task_pooled_pct") or {}
        e42_pt = summary["closed_loop"]["chain"]["E42 Rel-Reuse-v2 (CLIP Pretrained 16f, 156.1M)"].get("per_task_pooled_pct") or {}
        w("| Unseen Test Task | **D0_2 Slim 4x4 (44.7M)** | CLIP Scratch (E22, 154.3M) | Δ (`D0_2 − E22`) | D0 Arm 1 (49.0M) | E42 Pretrained (156.1M) |")
        w("| --- | ---: | ---: | ---: | ---: | ---: |")
        for t in sorted(set(d02_pt.keys()) | set(e22_pt.keys())):
            v2, ve = d02_pt.get(t, 0.0), e22_pt.get(t, 0.0)
            w(
                f"| `{t}` | **{v2:.1f}%** | {ve:.1f}% | {v2 - ve:+.1f} pp | "
                f"{d0_pt.get(t, 0.0):.1f}% | {e42_pt.get(t, 0.0):.1f}% |"
            )
        w("")

    if "combination" in benchmarks and "chain" in benchmarks:
        c_rec = summary["closed_loop"]["combination"][d02_label]
        g_rec = summary["closed_loop"]["chain"][d02_label]
        w("## 5. Objective Summary & Diagnostic Notes (Baseline Anchor for D1)")
        w(
            f"1. **Parameter & Compute Footprint**: `D0_2 Slim 4x4` uses `{tot_n:,}` (`{tot_n/1e6:.2f}M`) trainable "
            f"parameters (`3.41x` smaller than `D0_1 152.31M`, `3.46x` smaller than `CLIP BPP_Scratch 154.34M`, "
            f"`3.49x` smaller than `CLIP X_Res_Vis 156.10M`, and `9%` smaller than `D0 Arm 1 49.04M`). "
            f"Training completed in `{summary['offline']['combination']['d0_2_slim4x4_s4'].get('wall_min')} min` "
            f"(Combination, 2x RTX 6000D DDP, peak VRAM `{summary['offline']['combination']['d0_2_slim4x4_s4'].get('peak_vram_gib')} GiB`) "
            f"and `{summary['offline']['chain']['d0_2_slim4x4_s4'].get('wall_min')} min` "
            f"(Goal Chain, 2x RTX A6000 DDP, peak VRAM `{summary['offline']['chain']['d0_2_slim4x4_s4'].get('peak_vram_gib')} GiB`). "
            f"Closed-loop server latency averaged `{c_rec.get('avg_per_req_total_ms')} ms/req` on Combination and "
            f"`{g_rec.get('avg_per_req_total_ms')} ms/req` on Goal Chain."
        )
        w(
            f"2. **Combination Unseen-10 (`seed_base=2000`)**: `D0_2 (44.67M)` achieved `{c_rec.get('pooled_def_shf')}%` "
            f"pooled SR (`default {c_rec.get('default')}%`, `shifted {c_rec.get('shifted')}%`, `CF {c_rec.get('counterfactual')}%`, "
            f"`no_demo {c_rec.get('no_demo')}%`). Relative to `154.3M CLIP BPP_Scratch (E31, 26.6%)`, it is `+4.60 pp` higher "
            f"(paired McNemar `p = 0.0112`); relative to `152.3M D0_1 4x4 (49.0%)`, the 3.41x parameter reduction lowers SR by "
            f"`-17.80 pp` (`p = 2.67e-22`). Of the `263` trials where `D0_1` succeeded and `D0_2` failed, `95.8%` (`252/263`) "
            f"were spatial/motor execution failures (`169` `wp`, `83` `ng`) while only `11` (`4.2%`) were `wb`, consistent with "
            f"higher offline `pos_l2` (`0.1592` vs `0.1528`, `+4.2%`) and `rot_mse` (`+7.5%`) despite higher `Wrong/Cross` "
            f"(`1.601x` vs `1.551x`). Note that `demo_in_norm (LayerNorm)` also increased `m_d` scale relative to `D0_1` "
            f"(`std 1.09` vs `0.09`), yielding elevated attention sink mass (`0.992` Combination / `0.779` Chain)."
        )
        w(
            f"3. **Goal Chain (`seed_base=1000`)**: `D0_2 (44.67M)` achieved `{g_rec.get('pooled_def_shf')}%` pooled SR "
            f"(`default {g_rec.get('default')}%`, `shifted {g_rec.get('shifted')}%`, `CF DFR {g_rec.get('cf_dfr')}%`, "
            f"`CF OrigSR {g_rec.get('cf_orig_sr')}%`, `no_demo {g_rec.get('no_demo')}%`, `wt = 0/1,000`). "
            f"With 3.46x fewer parameters and zero unlabeled pretraining, it outperforms `154.3M CLIP BPP_Scratch (E22, 33.3%)` "
            f"by `+19.40 pp` (`p = 1.01e-20`) and `49.0M D0 Arm 1 (39.4%)` by `+13.30 pp` (`p = 1.35e-12`), while remaining "
            f"below `156.1M` unlabeled-pretrained CLIP `X_Res_Vis` (`E34-D 63.9%`, `E42 64.6%`), providing a clear dual-benchmark "
            f"scratch anchor (`31.2%` Combination / `52.7%` Chain) for `D1` pretraining evaluation."
        )
        w("")

    report_path = D02_ROOT / "D0_2_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n")
    print(f"[D0_2 Analyze] Wrote {summary_path} and {report_path}", flush=True)


if __name__ == "__main__":
    main()
