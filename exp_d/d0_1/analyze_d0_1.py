#!/usr/bin/env python3
"""Quantitative Analysis, Paired McNemar Tests, 95% Bootstrap CIs, and D0_1_REPORT.md.

Compares `D0_1` (DINOv2-reg-B/14 CLS, no patch, exact 154.34M `BPP_Scratch`, 5% S5, seed=42)
head-to-head against:
  1. CLIP 5% `BPP_Scratch` (exact same 154.34M architecture & S5 training budget, seed=42):
       - Combination: `exp/e31` (`C_e2e_scratch/pct005/seed_42`)
       - Chain      : `exp/e22` (`bpp_scratch/pct005/seed42`)
  2. D0 Arm 1 (`d0_bpp_e2e_s5`, DINOv2-reg-B/14 spatial patches, 49.04M Slim BPP, stride-4, seed=42)
  3. Reference pretrained CLIP `X_Res_Vis` (`E34-D` & `E42 Rel-Reuse-v2 16f`, seed=42)

Writes `exp_d/d0_1/outputs/d0_1_summary.json` and `exp_d/d0_1/D0_1_REPORT.md`.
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

from exp_d.d0_1 import D01_CACHE_DIR, D01_OUTPUT_DIR, D01_ROOT, DEFAULT_SEED

E31_CLIP_EVAL = EXP_ROOT / "e31/outputs/eval/C_e2e_scratch/pct005/seed_42"
E31_CLIP_POL = EXP_ROOT / "e31/outputs/policies/C_e2e_scratch/pct005/seed_42"
E22_CLIP_EVAL = EXP_ROOT / "e22/outputs/eval/bpp_scratch/pct005/seed42"
E22_CLIP_POL = EXP_ROOT / "e22/outputs/policies/bpp_scratch/pct005/seed42"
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
    lat_reqs: List[float] = []
    lat_dinov2: List[float] = []
    lat_pol: List[float] = []
    per_task_def_shf: Dict[str, List[int]] = {}

    for pr in ("default", "shifted", "counterfactual"):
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
        elapsed = float(m.get("elapsed_sec", 0.0))
    return {
        "best_step": best_step,
        "best_val_cross_mse10": round(best_mse, 5),
        "wrong_demo_ratio": round(float(bv["wrong_demo_ratio"]), 3) if bv else None,
        "no_demo_ratio": round(float(bv["no_demo_ratio"]), 3) if bv else None,
        "grip_sign_acc_pct": round(100.0 * float(bv["ddim"]["cross"]["grip_sign_acc"]), 2) if bv else None,
        "val_max_w": round(float(bv.get("losses", {}).get("max_w", 0.0)), 4) if bv else None,
        "wall_min": round(elapsed / 60.0, 1) if elapsed else None,
        "peak_vram_gib": m.get("peak_vram_gib"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--benchmarks", nargs="+", default=["combination"], choices=("combination", "chain"))
    args = p.parse_args()
    seed = int(args.seed)
    benchmarks = list(args.benchmarks)

    d01_eval = {
        "combination": D01_OUTPUT_DIR / "eval" / "combination" / f"seed{seed}",
        "chain": D01_OUTPUT_DIR / "eval" / "chain" / f"seed{seed}",
    }
    d01_pol = {
        "combination": D01_OUTPUT_DIR / "policies" / "combination" / f"seed{seed}",
        "chain": D01_OUTPUT_DIR / "policies" / "chain" / f"seed{seed}",
    }
    p4x4_eval_combo = D01_OUTPUT_DIR / "p4x4_s4" / "eval" / "combination" / f"seed{seed}"
    p4x4_pol_combo = D01_OUTPUT_DIR / "p4x4_s4" / "policies" / "combination" / f"seed{seed}"
    has_p4x4 = (p4x4_eval_combo / "default" / "rollout_results.csv").is_file()

    combo_methods = [
        ("CLIP BPP_Scratch (E31, 154.3M, s42)", E31_CLIP_EVAL),
        ("D0_1 DINOv2-CLS BPP_Scratch (154.3M, s42)", d01_eval["combination"]),
    ]
    if has_p4x4:
        combo_methods.append(
            ("D0_1 DINOv2-4x4-s4 Spatial BPP (152.3M, s42)", p4x4_eval_combo)
        )
    combo_methods.extend(
        [
            ("D0 Arm 1 DINOv2-Patch Slim BPP (49.0M, s42)", D0_ROOT_OUT / "eval/d0_bpp_e2e_s5/combination/seed42"),
            ("E34-D (CLIP Pretrained X_Res_Vis, 156.1M)", E34_CL / "combination/eval/D_multi_domainmean/seed_42"),
            ("E42 Rel-Reuse-v2 (CLIP Pretrained 16f, 156.1M)", E42_CL / "combination_rel_reuse_v2_vanilla5"),
        ]
    )

    methods_by_bm = {
        "combination": combo_methods,
        "chain": [
            ("CLIP BPP_Scratch (E22, 154.3M, s42)", E22_CLIP_EVAL),
            ("D0_1 DINOv2-CLS BPP_Scratch (154.3M, s42)", d01_eval["chain"]),
            ("D0 Arm 1 DINOv2-Patch Slim BPP (49.0M, s42)", D0_ROOT_OUT / "eval/d0_bpp_e2e_s5/chain/seed42"),
            ("E34-D (CLIP Pretrained X_Res_Vis, 156.1M)", E34_CL / "chain/eval/D_multi_domainmean/seed_42"),
            ("E42 Rel-Reuse-v2 (CLIP Pretrained 16f, 156.1M)", E42_CL / "chain_rel_reuse_v2_vanilla5"),
        ],
    }

    summary: Dict[str, Any] = {
        "seed": seed,
        "benchmarks": benchmarks,
        "has_p4x4_s4": has_p4x4,
        "cache_meta": {
            bm: _load_json(D01_CACHE_DIR / bm / "cache_meta.json")
            for bm in benchmarks
        },
        "p4x4_config": _load_json(p4x4_pol_combo / "config.json"),
        "offline": {},
        "closed_loop": {},
        "paired_stats": {},
    }
    if "combination" in benchmarks:
        summary["offline"]["combination"] = {
            "clip_bpp_scratch": summarize_offline_metrics(E31_CLIP_POL / "metrics.json", is_e22=False),
            "d0_1_dinov2_cls": summarize_offline_metrics(d01_pol["combination"] / "metrics.json", is_e22=False),
        }
        if (p4x4_pol_combo / "metrics.json").is_file():
            summary["offline"]["combination"]["d0_1_p4x4_s4"] = summarize_offline_metrics(
                p4x4_pol_combo / "metrics.json", is_e22=False
            )
    if "chain" in benchmarks:
        summary["offline"]["chain"] = {
            "clip_bpp_scratch": summarize_offline_metrics(E22_CLIP_POL / "metrics.json", is_e22=True),
            "d0_1_dinov2_cls": summarize_offline_metrics(d01_pol["chain"] / "metrics.json", is_e22=False),
        }

    for bm in benchmarks:
        loader = _load_combo_map if bm == "combination" else _load_chain_map
        summary["closed_loop"][bm] = {
            label: summarize_eval_dir(bm, path) for label, path in methods_by_bm[bm]
        }

        d01_pooled = _load_pooled(loader, d01_eval[bm], ("default", "shifted"))
        d01_def = loader(d01_eval[bm], "default")
        d01_shf = loader(d01_eval[bm], "shifted")
        d01_cf = loader(d01_eval[bm], "counterfactual")

        comps: List[Dict[str, Any]] = []
        for label, path in methods_by_bm[bm]:
            if label == "D0_1 DINOv2-CLS BPP_Scratch (154.3M, s42)":
                continue
            ref_pooled = _load_pooled(loader, path, ("default", "shifted"))
            st_pool = paired_mcnemar_and_ci(d01_pooled, ref_pooled)
            st_def = paired_mcnemar_and_ci(d01_def, loader(path, "default"))
            st_shf = paired_mcnemar_and_ci(d01_shf, loader(path, "shifted"))
            st_cf = paired_mcnemar_and_ci(d01_cf, loader(path, "counterfactual"))
            comps.append(
                {
                    "comparison": f"D0_1 (DINOv2-CLS) vs {label}",
                    "pooled": st_pool,
                    "default": st_def,
                    "shifted": st_shf,
                    "counterfactual": st_cf,
                }
            )
        if bm == "combination" and has_p4x4:
            p4_pooled = _load_pooled(loader, p4x4_eval_combo, ("default", "shifted"))
            p4_def = loader(p4x4_eval_combo, "default")
            p4_shf = loader(p4x4_eval_combo, "shifted")
            p4_cf = loader(p4x4_eval_combo, "counterfactual")
            for label, path in methods_by_bm[bm]:
                if label == "D0_1 DINOv2-4x4-s4 Spatial BPP (152.3M, s42)":
                    continue
                ref_pooled = _load_pooled(loader, path, ("default", "shifted"))
                comps.append(
                    {
                        "comparison": f"D0_1 (DINOv2-4x4-s4) vs {label}",
                        "pooled": paired_mcnemar_and_ci(p4_pooled, ref_pooled),
                        "default": paired_mcnemar_and_ci(p4_def, loader(path, "default")),
                        "shifted": paired_mcnemar_and_ci(p4_shf, loader(path, "shifted")),
                        "counterfactual": paired_mcnemar_and_ci(p4_cf, loader(path, "counterfactual")),
                    }
                )
        summary["paired_stats"][bm] = comps

    D01_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (D01_OUTPUT_DIR / "d0_1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Build concise, factual Markdown report
    lines: List[str] = []
    w = lines.append
    w("# D0_1 Report: Controlled Visual Feature Comparison in 5% `BPP_Scratch` (CLIP CLS vs. DINOv2 CLS vs. DINOv2 4x4 Stride-4)")
    w("")
    w("## 1. Controlled Protocol & Parity Verification")
    w("- **Objective**: Isolate the effect of visual features on 5% LIBERO-Gen Spatial Combination (`S5 = 369` eps, `20,000` steps, `seed=42`, zero unlabeled pretraining) against the matched CLIP `BPP_Scratch` baseline (`exp/e31`, `154.34M`):")
    w("  1. **`D0_1 DINOv2-CLS` (`154.34M`, `stride=1`)**: Exact unmodified `E21Policy(arch_key='BPP_Scratch')`, swapping only CLIP ViT-B/16 CLS `(2, 768)` -> frozen `dinov2-with-registers-base` CLS `(2, 768)` (no patches). Bit-identical S5 split, K=8 donor pool, `ActionNormalizer`, batch RNG, and optimizer.")
    w("  2. **`D0_1 DINOv2-4x4-s4` (`152.31M`, `stride=4`)**: Reuses existing `4x4` adaptive-avg-pooled DINOv2 patches `(2, 16, 768)` at 1/4 frame sampling (`caches/dinov2_reg_b14_s4_p4x4_liberogen`). Same S5 369 eps, K=8 donor pool, `ActionNormalizer`, 20k steps (`bs=256`, 2x A6000 DDP), exact same 4L `ReferenceReader` (`38.01M`) and `107.04M` `ConditionalUnet1D`; adds factorized `(frame, cam, 4x4 spatial)` pos embeddings (`21.5K`), `AnchorPromptPooler4x4(latent_len=4)` (`7.09M`, pooling 4 stride-4 frames per 16-frame chunk), and position-preserving `SpatialVisualSkipConditioner` (`0.15M`, `64 x 24 = 1536` per stream -> `3072`).")
    for bm in benchmarks:
        cm = summary["cache_meta"].get(bm) or {}
        pg = cm.get("parity_gate") or {}
        w(
            f"- **DINOv2-CLS Cache & Parity Gate (`{bm}`)**: "
            f"`{cm.get('num_s5_episodes')}` S5 + `{cm.get('num_val_episodes')}` Val = `{cm.get('num_episodes')}` eps "
            f"(`{cm.get('total_frames', 0):,}` frames; reused `{cm.get('reused_s4_frames', 0):,}` stride-4 CLS + extracted `{cm.get('newly_extracted_frames', 0):,}` missing frames) | "
            f"**{'PASS' if pg.get('passed') else 'FAIL'}** "
            f"(online vs dense `mean_cos={pg.get('online_vs_dense_mean_cos', 0):.6f}`, `max_abs={pg.get('online_vs_dense_max_abs', 0):.5f}`; "
            f"s4 shard vs dense `mean_cos={pg.get('s4_shard_vs_dense_mean_cos', 0):.6f}`, `max_abs={pg.get('s4_shard_vs_dense_max_abs', 0):.5f}`)."
        )
    if has_p4x4 and summary.get("p4x4_config"):
        p4g = summary["p4x4_config"].get("parity_gate") or {}
        w(
            f"- **DINOv2-4x4-s4 Parity Gate (`combination`)**: "
            f"`369` S5 (`16,852` stride-4 starts) + `670` Val (`2.31 GB` GPU-resident) | "
            f"**{'PASS' if p4g.get('passed') else 'FAIL'}** "
            f"(online `F.adaptive_avg_pool2d(4x4)` vs `dinov2_reg_b14_s4_p4x4_liberogen` shards: "
            f"`mean_patch_cos={p4g.get('mean_patch_cos', 0):.6f}`, `mean_abs={p4g.get('mean_abs_diff', 0):.5f}`, `max_abs={p4g.get('max_abs_diff', 0):.5f}`)."
        )
    w("")

    w("## 2. Offline Validation Comparison (5% S5, Single Seed `42`)")
    w("| Benchmark | Method | Visual Features | Best Step | Best Val Cross MSE10 ↓ | Wrong/Cross ↑ | NoDemo/Cross ↑ | Val Grip Acc ↑ | Wall Time | Peak VRAM |")
    w("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for bm, clip_label in (("combination", "CLIP BPP_Scratch (E31)"), ("chain", "CLIP BPP_Scratch (E22)")):
        if bm not in benchmarks:
            continue
        oc = summary["offline"][bm]["clip_bpp_scratch"]
        od = summary["offline"][bm]["d0_1_dinov2_cls"]
        w(
            f"| {bm} | {clip_label} | CLIP ViT-B/16 CLS (768d) | {oc.get('best_step','-')} | "
            f"{oc.get('best_val_cross_mse10','-')} | {oc.get('wrong_demo_ratio','-')}x | "
            f"{oc.get('no_demo_ratio','-')}x | {oc.get('grip_sign_acc_pct','-')}% | "
            f"{oc.get('wall_min','-')}m | - |"
        )
        w(
            f"| {bm} | **D0_1 DINOv2-CLS BPP_Scratch** | **DINOv2-B/14+reg CLS (768d, s1)** | {od.get('best_step','-')} | "
            f"**{od.get('best_val_cross_mse10','-')}** | **{od.get('wrong_demo_ratio','-')}x** | "
            f"**{od.get('no_demo_ratio','-')}x** | **{od.get('grip_sign_acc_pct','-')}%** | "
            f"{od.get('wall_min','-')}m | {od.get('peak_vram_gib','-')} GiB |"
        )
        if bm == "combination" and "d0_1_p4x4_s4" in summary["offline"]["combination"]:
            op = summary["offline"]["combination"]["d0_1_p4x4_s4"]
            w(
                f"| {bm} | **D0_1 DINOv2-4x4-s4 Spatial BPP** | **DINOv2-B/14+reg 4x4 avg-pool (16x768, s4)** | {op.get('best_step','-')} | "
                f"**{op.get('best_val_cross_mse10','-')}** | **{op.get('wrong_demo_ratio','-')}x** | "
                f"**{op.get('no_demo_ratio','-')}x** | **{op.get('grip_sign_acc_pct','-')}%** | "
                f"{op.get('wall_min','-')}m | {op.get('peak_vram_gib','-')} GiB |"
            )
    w("")

    # Combination Closed-Loop
    if "combination" in benchmarks:
        w("## 3. Closed-Loop Results: LIBERO-Gen Spatial Combination Unseen-10 (`seed_base=2000`, No `no_demo`)")
        w("| Method | Default (500) ↑ | Shifted (500) ↑ | **Pooled Mean (N=1,000) ↑** | CF (200) ↓ | `mean_max_w` | `wb` | `wp` | `ng` |")
        w("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for label, _ in methods_by_bm["combination"]:
            r = summary["closed_loop"]["combination"][label]
            ft = r.get("failure_types_def_shf") or {}
            bold = "**" if label.startswith("D0_1") else ""
            w(
                f"| {bold}{label}{bold} | {r.get('default', '-')}% | {r.get('shifted', '-')}% | "
                f"**{r.get('pooled_def_shf', '-')}%** | {r.get('counterfactual', '-')}% | "
                f"{r.get('mean_max_w', '-')} | {ft.get('wrong_bowl_grasped', '-')} | "
                f"{ft.get('grasped_wrong_place_or_drop', '-')} | {ft.get('never_grasped_approach_fail', '-')} |"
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

    # Chain Closed-Loop
    if "chain" in benchmarks:
        w("## 4. Closed-Loop Results: LIBERO-Gen Goal Chain (`seed_base=1000`, No `no_demo`)")
        w("| Method | Default (500) ↑ | Shifted (500) ↑ | **Pooled Mean (N=1,000) ↑** | CF DFR (500) ↑ | CF OrigSR ↓ | `mean_max_w` | `s1_timeout` | `s1_reg` | `wt` | `grasp_no_sg` | `ng` |")
        w("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for label, _ in methods_by_bm["chain"]:
            r = summary["closed_loop"]["chain"][label]
            ft = r.get("failure_types_def_shf") or {}
            bold = "**" if label.startswith("D0_1") else ""
            w(
                f"| {bold}{label}{bold} | {r.get('default', '-')}% | {r.get('shifted', '-')}% | "
                f"**{r.get('pooled_def_shf', '-')}%** | {r.get('cf_dfr', r.get('counterfactual', '-'))}% | "
                f"{r.get('cf_orig_sr', '-')}% | {r.get('mean_max_w', '-')} | "
                f"{ft.get('step1_only_timeout', '-')} | {ft.get('step1_regressed', '-')} | "
                f"{ft.get('wrong_task_executed', '-')} | {ft.get('grasped_no_subgoal', '-')} | "
                f"{ft.get('never_grasped_or_approach_fail', '-')} |"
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

    # Per-task comparison tables
    for bm, clip_label in (("combination", "CLIP BPP_Scratch (E31, 154.3M, s42)"), ("chain", "CLIP BPP_Scratch (E22, 154.3M, s42)")):
        if bm not in benchmarks:
            continue
        c_pt = summary["closed_loop"][bm][clip_label].get("per_task_pooled_pct") or {}
        d_pt = summary["closed_loop"][bm]["D0_1 DINOv2-CLS BPP_Scratch (154.3M, s42)"].get("per_task_pooled_pct") or {}
        p_pt = summary["closed_loop"][bm]["D0 Arm 1 DINOv2-Patch Slim BPP (49.0M, s42)"].get("per_task_pooled_pct") or {}
        if bm == "combination" and has_p4x4:
            p4_pt = summary["closed_loop"][bm]["D0_1 DINOv2-4x4-s4 Spatial BPP (152.3M, s42)"].get("per_task_pooled_pct") or {}
            w(f"## 4. Per-Task Pooled SR (`default + shifted`, 100 trials/task) — `{bm}`")
            w("| Unseen Test Task | CLIP BPP_Scratch | **D0_1 DINOv2-CLS (s1)** | **D0_1 DINOv2-4x4 (s4)** | Δ (4x4 − CLS) | D0 Arm 1 (16x16 s4) |")
            w("| --- | ---: | ---: | ---: | ---: | ---: |")
            for t in sorted(set(c_pt.keys()) | set(d_pt.keys()) | set(p4_pt.keys())):
                cv, dv, g4v, pv = c_pt.get(t, 0.0), d_pt.get(t, 0.0), p4_pt.get(t, 0.0), p_pt.get(t, 0.0)
                w(f"| `{t}` | {cv:.1f}% | **{dv:.1f}%** | **{g4v:.1f}%** | {g4v - dv:+.1f} pp | {pv:.1f}% |")
        else:
            w(f"## 4. Per-Task Pooled SR (`default + shifted`, 100 trials/task) — `{bm}`")
            w("| Unseen Test Task | CLIP BPP_Scratch | **D0_1 DINOv2-CLS** | Δ (D0_1 − CLIP) | D0 Arm 1 (Patches) |")
            w("| --- | ---: | ---: | ---: | ---: |")
            for t in sorted(set(c_pt.keys()) | set(d_pt.keys())):
                cv, dv, pv = c_pt.get(t, 0.0), d_pt.get(t, 0.0), p_pt.get(t, 0.0)
                w(f"| `{t}` | {cv:.1f}% | **{dv:.1f}%** | {dv - cv:+.1f} pp | {pv:.1f}% |")
        w("")

    report_path = D01_ROOT / "D0_1_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n")
    print(f"[D0_1 Analyze] Wrote {D01_OUTPUT_DIR / 'd0_1_summary.json'} and {report_path}", flush=True)


if __name__ == "__main__":
    main()
