#!/usr/bin/env python3
"""Step 3: D0 Quantitative Analysis, Paired McNemar Tests, 95% Bootstrap CIs, eRank, and D0_REPORT.md.

Computes:
  1. Exact submodule parameter breakdown (~49.04M vs old 156.1M), training wall-clock time,
     peak VRAM, and live per-step inference latency (both B=1 standalone microbenchmark & server logs).
  2. Offline latent eRank of `p_m` for both Arm 1's learned ChunkEncoder and Arm 2's pretrained
     ChunkEncoder on identical held-out validation chunks, plus Val MSE10 / grip metrics.
  3. Closed-loop SR, exact two-sided McNemar p-values & 10,000-resample 95% bootstrap CIs
     (Arm 2 vs Arm 1, and both vs CLIP E34-D and E42 Rel-Reuse-v2 16f), failure breakdown,
     and prompt `mean_max_w` + attention sink mass.
  4. Writes `outputs/d0_summary.json` and neutral, factual `D0_REPORT.md`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d0 import (
    CHUNK_FRAMES_S4,
    D0_OUTPUT_DIR,
    D0_ROOT,
    DEFAULT_SEED,
    DINOV2_CACHE_DIR,
    MODEL_DIM,
    NUM_SLOTS,
)
from exp_d.d0.data_bank import DINOv2ShardIndex
from exp_d.d0.eval_closed_loop import load_d0_policy_from_ckpt
from exp_d.d0.online_dinov2 import OnlineDINOv2RegEncoder
from exp_d.d0.pretrain_singlevid import compute_erank

E34_CL = EXP_ROOT / "e34" / "phase_c" / "outputs" / "closed_loop"
E42_CL = EXP_ROOT / "e42" / "outputs" / "closed_loop_pure5"

BASELINES = {
    "combination": {
        "E34-D (CLIP)": E34_CL / "combination/eval/D_multi_domainmean/seed_42",
        "E42 Rel-Reuse-v2 (16f, CLIP)": E42_CL / "combination_rel_reuse_v2_vanilla5",
    },
    "chain": {
        "E34-D (CLIP)": E34_CL / "chain/eval/D_multi_domainmean/seed_42",
        "E42 Rel-Reuse-v2 (16f, CLIP)": E42_CL / "chain_rel_reuse_v2_vanilla5",
    },
}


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


def _load_chain_orig_map(run_dir: Path, proto: str) -> Dict[Tuple[str, int], int]:
    csv_p = run_dir / proto / "rollout_results.csv"
    if not csv_p.is_file():
        return {}
    out: Dict[Tuple[str, int], int] = {}
    with open(csv_p, "r", newline="") as f:
        for r in csv.DictReader(f):
            col = "orig_task_success" if "orig_task_success" in r else "success"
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


def _load_json(p: Path) -> Optional[Dict[str, Any]]:
    return json.loads(p.read_text()) if p.is_file() else None


def summarize_eval_dir(benchmark: str, run_dir: Path) -> Dict[str, Any]:
    loader = _load_combo_map if benchmark == "combination" else _load_chain_map
    rec: Dict[str, Any] = {}
    ft_def_shf: Dict[str, int] = {}
    mws: List[float] = []
    sinks: List[float] = []
    lat_reqs: List[float] = []

    for pr in ("default", "shifted", "counterfactual", "no_demo"):
        m = loader(run_dir, pr)
        sj = _load_json(run_dir / pr / "test_summary.json")
        dj = _load_json(run_dir / pr / "server_diagnostics.json")
        if m:
            rec[pr] = round(100.0 * sum(m.values()) / len(m), 2)
            rec[f"{pr}_n"] = len(m)
            if benchmark == "chain" and pr == "counterfactual":
                om = _load_chain_orig_map(run_dir, pr)
                if om:
                    rec["cf_orig_sr"] = round(100.0 * sum(om.values()) / len(om), 2)
        if sj:
            if sj.get("mean_max_w") is not None:
                rec[f"{pr}_mean_max_w"] = round(float(sj["mean_max_w"]), 4)
                if pr in ("default", "shifted"):
                    mws.append(float(sj["mean_max_w"]))
            if "failure_types" in sj:
                rec[f"{pr}_failure_types"] = sj["failure_types"]
                if pr in ("default", "shifted"):
                    for fk, fv in sj["failure_types"].items():
                        ft_def_shf[fk] = ft_def_shf.get(fk, 0) + int(fv)
            if benchmark == "chain" and sj.get("step1_ever_rate") is not None:
                rec[f"{pr}_step1_ever"] = round(100.0 * float(sj["step1_ever_rate"]), 2)
        if dj:
            if dj.get("mean_sink_mass") is not None:
                rec[f"{pr}_sink_mass"] = round(float(dj["mean_sink_mass"]), 4)
                if pr in ("default", "shifted"):
                    sinks.append(float(dj["mean_sink_mass"]))
            if dj.get("avg_per_req_total_ms") is not None and pr in ("default", "shifted"):
                lat_reqs.append(float(dj["avg_per_req_total_ms"]))
            rec[f"{pr}_server_diag"] = dj

    if "default" in rec and "shifted" in rec:
        rec["def_shf_mean"] = round(0.5 * (rec["default"] + rec["shifted"]), 2)
    if ft_def_shf:
        rec["def_shf_failure_types"] = ft_def_shf
    if mws:
        rec["def_shf_mean_max_w"] = round(float(np.mean(mws)), 4)
    if sinks:
        rec["def_shf_sink_mass"] = round(float(np.mean(sinks)), 4)
    if lat_reqs:
        rec["def_shf_avg_req_ms"] = round(float(np.mean(lat_reqs)), 3)
    return rec


@torch.inference_mode()
def compute_chunk_encoder_eranks(
    ckpts: Dict[str, Path],
    *,
    device: torch.device,
    max_val_eps_per_bm: int = 80,
) -> Dict[str, Dict[str, float]]:
    """Compute exact offline latent eRank of `p_m` (flattened `8*384=3072`) on identical val chunks."""
    shard_index = DINOv2ShardIndex(cache_dir=DINOV2_CACHE_DIR)
    val_chunks_by_bm: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

    for bm in ("combination", "chain"):
        val_eids = shard_index.benchmark_ep_ids(bm, splits=("val",))
        avail = [eid for eid in val_eids if eid in shard_index.shard_records]
        if not avail:
            continue
        pick = [avail[int(i)] for i in np.linspace(0, len(avail) - 1, min(max_val_eps_per_bm, len(avail)), dtype=int)]
        buf, loc_map = shard_index.load_episodes_sequentially(pick, label=f"erank_val_{bm}")
        c_list, p_list = [], []
        for eid in pick:
            off, ln = loc_map[eid]
            m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
            base = np.arange(m, dtype=np.int64)[:, None] * CHUNK_FRAMES_S4 + np.arange(CHUNK_FRAMES_S4)[None, :]
            fpad = base >= ln
            safe = np.minimum(base, ln - 1) + off
            c_list.append(buf[torch.from_numpy(safe)])
            p_list.append(torch.from_numpy(fpad))
        val_chunks_by_bm[bm] = (torch.cat(c_list, dim=0), torch.cat(p_list, dim=0))

    results: Dict[str, Dict[str, float]] = {}
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )
    for label, ckpt_p in ckpts.items():
        if not ckpt_p.is_file():
            continue
        policy, _ = load_d0_policy_from_ckpt(ckpt_p, device=device)
        ce = policy.chunk_encoder.eval()
        results[label] = {}
        for bm, (c_all, p_all) in val_chunks_by_bm.items():
            zs = []
            for s in range(0, len(c_all), 128):
                e = min(s + 128, len(c_all))
                with amp_ctx:
                    z = ce(c_all[s:e].to(device), p_all[s:e].to(device), use_checkpoint=False)
                zs.append(z.float().cpu())
            z_cat = torch.cat(zs, dim=0).reshape(-1, NUM_SLOTS * MODEL_DIM)
            results[label][bm] = {
                "erank": round(compute_erank(z_cat), 2),
                "eval_std": round(float(z_cat.std(dim=0, unbiased=False).mean().item()), 4),
            }
        del policy
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results


@torch.inference_mode()
def benchmark_b1_inference_latency(ckpt_path: Path, device: torch.device, n_iters: int = 50) -> Dict[str, float]:
    """Measure standalone B=1 per-step closed-loop inference latency (Online DINOv2 + Policy DDIM-16)."""
    if not ckpt_path.is_file():
        return {}
    visual = OnlineDINOv2RegEncoder(device=device)
    policy, _ = load_d0_policy_from_ckpt(ckpt_path, device=device)
    M = 16
    p_mem = torch.randn(1, M, NUM_SLOTS, MODEL_DIM, device=device)
    pad = torch.zeros(1, M, device=device, dtype=torch.bool)
    av = np.random.randint(0, 255, size=(2, 128, 128, 3), dtype=np.uint8)
    eh = np.random.randint(0, 255, size=(2, 128, 128, 3), dtype=np.uint8)
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )

    # Warmup
    for _ in range(5):
        obs = visual.encode_dual_camera_uint8(av, eh, convention="opengl", out_dtype=torch.float16).unsqueeze(0)
        with amp_ctx:
            policy.predict_action(obs, p_mem=p_mem, chunk_pad_mask=pad, need_weights=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    dino_ms, pol_ms, tot_ms = [], [], []
    for _ in range(n_iters):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        obs = visual.encode_dual_camera_uint8(av, eh, convention="opengl", out_dtype=torch.float16).unsqueeze(0)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        with amp_ctx:
            policy.predict_action(obs, p_mem=p_mem, chunk_pad_mask=pad, need_weights=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t2 = time.perf_counter()
        dino_ms.append((t1 - t0) * 1000.0)
        pol_ms.append((t2 - t1) * 1000.0)
        tot_ms.append((t2 - t0) * 1000.0)

    return {
        "batch_size": 1,
        "prompt_chunks_M": M,
        "dinov2_median_ms": round(float(np.median(dino_ms)), 2),
        "policy_ddim16_median_ms": round(float(np.median(pol_ms)), 2),
        "total_replan_median_ms": round(float(np.median(tot_ms)), 2),
        "amortized_per_env_step_ms": round(float(np.median(tot_ms)) / 12.0, 2),
    }


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def generate_markdown_report(summary: Dict[str, Any], out_md: Path) -> None:
    lines: List[str] = []
    lines.append("# D0 Baseline Report: Video-Only DINOv2-Patch Slim BPP on 5% LIBERO-Gen (`S5`)")
    lines.append("")
    lines.append("## 1. Protocol & Feature Parity Gate (Step 0)")
    par = summary.get("parity_check") or {}
    lines.append(f"- Workspace: `exp_d/d0` | Seed: `42` | Chunk grid: `stride=16` (`W=0`, strictly independent 16-frame chunks)")
    lines.append("- Video-only prompt contract: prompt chunks consume only cached DINOv2 spatial patches `(4, 2, 256, 768)` (no actions, no proprioception).")
    lines.append("- Note on live MuJoCo query history: offline training uses stride-4 cached `[t-4, t]`; unmodified official harnesses (`e30.eval_combination_cl`, `e21.eval_closed_loop`) send `[t-1, t]` over the Unix socket.")
    if par:
        lines.append(
            f"- Step 0 Parity Gate (`Dinov2WithRegistersModel` `bfloat16` online vs offline FP16 cache): "
            f"**{par.get('overall_status')}** | overall `mean_patch_cos = {par.get('overall_mean_patch_cos')}` "
            f"(gate `> 0.999`) | `max_abs_diff = {par.get('overall_max_abs_diff')}` (gate `< 0.02`)."
        )
        for bm, binfo in (par.get("benchmarks") or {}).items():
            lines.append(
                f"  - `{bm}`: `{binfo.get('status')}` (eps={binfo.get('episodes_checked')}, "
                f"mean_cos={binfo.get('mean_patch_cos')}, max_abs={binfo.get('max_abs_diff')})"
            )
    lines.append("")

    lines.append("## 2. Model Parameter Breakdown, Training Wall-Clock Time & Inference Latency")
    ps = summary.get("parameter_summary") or {}
    if ps:
        subs = ps.get("submodules", {})
        lines.append("| Submodule | Parameters | Share |")
        lines.append("| --- | ---: | ---: |")
        tot = max(int(ps.get("total_params", 1)), 1)
        rows = [
            ("FactorizedPatchTokenizer (shared 768->384)", ps.get("shared_tokenizer", {}).get("total", 0)),
            ("ChunkEncoder (3-layer Perceiver, excl. tokenizer)", subs.get("chunk_encoder_excl_tokenizer", {}).get("total", 0)),
            ("CurObsEncoder (2-layer Perceiver, excl. tokenizer)", subs.get("cur_obs_encoder_excl_tokenizer", {}).get("total", 0)),
            ("PromptReader (4-layer TransformerDecoder + 4 sinks + cond proj)", subs.get("prompt_reader", {}).get("total", 0)),
            ("Slim ActionDecoder (ConditionalUnet1D [128,256,512])", subs.get("action_decoder", {}).get("total", 0)),
        ]
        for name, cnt in rows:
            lines.append(f"| {name} | {cnt:,} ({cnt/1e6:.2f}M) | {100.0*cnt/tot:.1f}% |")
        lines.append(f"| **Total D0 Slim BPP** | **{tot:,} ({tot/1e6:.2f}M)** | **100.0%** |")
        lines.append(f"| Prior CLIP `X_Res_Vis` (`down_dims=[256,512,1024]`) | 156,100,000 (156.10M) | {156.1e6/tot:.2f}x larger |")
    lines.append("")

    lat = summary.get("b1_latency") or {}
    if lat:
        lines.append(
            f"- Standalone `B=1` inference latency (`M={lat.get('prompt_chunks_M')}` chunks, RTX 6000D, BF16): "
            f"Online DINOv2 (2 frames x 2 views) = `{lat.get('dinov2_median_ms')} ms`, "
            f"Policy + DDIM-16 = `{lat.get('policy_ddim16_median_ms')} ms`, "
            f"**Total per replan = `{lat.get('total_replan_median_ms')} ms`** "
            f"(`{lat.get('amortized_per_env_step_ms')} ms` amortized per 20Hz env step over 12 executed actions)."
        )
    lines.append("")

    lines.append("## 3. Offline Diagnostics: Training Cost, Latent `eRank(p_m)` / `eval_std`, and `Val MSE10 / Grip`")
    eranks = summary.get("erank_p_m") or {}
    pre_info = summary.get("arm2_pretrain") or {}
    if pre_info:
        lines.append(
            f"- Arm 2 Orig `ChunkEncoder` 16K-step pretraining (`B=64, dropout=0.1, detach_target=True, lambda_cov=0.04`): "
            f"wall={pre_info.get('wall_min', '?')} min, final `pred_loss={pre_info.get('final_pred_loss', '?')}`, "
            f"`var_loss={pre_info.get('final_var_loss', '?')}`, `cov_loss={pre_info.get('final_cov_loss', '?')}`, "
            f"`train_std_mean={pre_info.get('final_std_mean', '?')}`."
        )
    pre_v2 = summary.get("arm2_pretrain_v2") or {}
    if pre_v2:
        lines.append(
            f"- Arm 2 v2 `ChunkEncoder` 16K-step pretraining (`B=512, dropout=0.0, detach_target=False, lambda_cov=0.02`): "
            f"wall={pre_v2.get('wall_min', '?')} min, final `pred_loss={pre_v2.get('final_pred_loss', '?')}` "
            f"(vs zero-pred `sl1_zero={pre_v2.get('final_sl1_zero', '?')}`), `var_loss={pre_v2.get('final_var_loss', '?')}`, "
            f"`cov_loss={pre_v2.get('final_cov_loss', '?')}`, `eval_std={pre_v2.get('final_eval_std', '?')}`, "
            f"`consec_cos={pre_v2.get('final_consec_cos', '?')}`."
        )
    lines.append("")
    lines.append("| Arm | Benchmark | Steps | Wall Time | Peak VRAM | `eRank(p_m)` | `eval_std` | Best Val Cross MSE10 | Wrong/Cross | NoDemo/Cross | Val Grip Acc | Val `max_w` | Val Sink |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in ("d0_bpp_e2e_s5", "d0_bpp_singlevid_s5", "d0_bpp_singlevid_v2_s5"):
        for bm in ("combination", "chain"):
            tr = (summary.get("training") or {}).get(f"{arm}/{bm}")
            if not tr:
                continue
            er_obj = (eranks.get(f"{arm}/{bm}") or {}).get(bm)
            if isinstance(er_obj, dict):
                er_s = f"{er_obj['erank']:.2f}"
                std_s = f"{er_obj['eval_std']:.4f}"
            elif er_obj is not None:
                er_s = f"{er_obj:.2f}"
                std_s = "N/A"
            else:
                er_s = "N/A"
                std_s = "N/A"
            lines.append(
                f"| `{arm}` | {bm} | {tr['total_steps']:,} | {tr['wall_min']:.1f}m | {tr['peak_vram_gib']:.1f} GiB | "
                f"{er_s} | {std_s} | {tr['best_val_mse10']:.5f} (@{tr['best_step']}) | "
                f"{tr['wrong_demo_ratio']:.2f}x | {tr['no_demo_ratio']:.2f}x | "
                f"{100.0*tr['grip_sign_acc']:.2f}% | {tr['val_mean_max_w']:.4f} | {tr['val_sink_mass']:.4f} |"
            )
    lines.append("")

    for bm, title in (
        ("combination", "4. Closed-Loop Results: LIBERO-Gen Spatial Combination Unseen-10 (`seed_base=2000`)"),
        ("chain", "5. Closed-Loop Results: LIBERO-Gen Goal Chain (`seed_base=1000`)"),
    ):
        lines.append(f"## {title}")
        bm_res = (summary.get("closed_loop") or {}).get(bm) or {}
        if bm == "combination":
            lines.append("| Method | Default (500) | Shifted (500) | **Mean (N=1,000)** | CF (200) | No-Demo (200) | `mean_max_w` | Sink Mass | `wb` | `wp` | `ng` |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for name, r in bm_res.items():
                ft = r.get("def_shf_failure_types") or {}
                wb = ft.get("wrong_bowl_grasped", "-")
                wp = ft.get("grasped_wrong_place_or_drop", "-")
                ng = ft.get("never_grasped_approach_fail", "-")
                lines.append(
                    f"| {name} | {r.get('default', '-')}% | {r.get('shifted', '-')}% | "
                    f"**{r.get('def_shf_mean', '-')}%** | {r.get('counterfactual', '-')}% | "
                    f"{r.get('no_demo', '-')}% | {r.get('def_shf_mean_max_w', '-')} | "
                    f"{r.get('def_shf_sink_mass', '-')} | {wb} | {wp} | {ng} |"
                )
        else:
            lines.append("| Method | Default (500) | Shifted (500) | **Mean (N=1,000)** | CF DFR (500) | CF OrigSR | No-Demo (200) | `mean_max_w` | Sink Mass | `s1_timeout` | `s1_reg` | `wt` | `grasp_no_sg` | `ng` |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for name, r in bm_res.items():
                ft = r.get("def_shf_failure_types") or {}
                lines.append(
                    f"| {name} | {r.get('default', '-')}% | {r.get('shifted', '-')}% | "
                    f"**{r.get('def_shf_mean', '-')}%** | {r.get('counterfactual', '-')}% | "
                    f"{r.get('cf_orig_sr', '-')}% | {r.get('no_demo', '-')}% | "
                    f"{r.get('def_shf_mean_max_w', '-')} | {r.get('def_shf_sink_mass', '-')} | "
                    f"{ft.get('step1_only_timeout', '-')} | {ft.get('step1_regressed', '-')} | "
                    f"{ft.get('wrong_task_executed', '-')} | {ft.get('grasped_no_subgoal', '-')} | "
                    f"{ft.get('never_grasped_or_approach_fail', '-')} |"
                )
        lines.append("")

        ptests = (summary.get("paired_tests") or {}).get(bm) or {}
        if ptests:
            lines.append(f"### Paired Exact Two-Sided McNemar & 95% Bootstrap CIs (`{bm}`, N=1,000 `default + shifted`)")
            lines.append("| Comparison (`A vs B`) | A SR | B SR | Diff (pp) | 95% CI (pp) | `n10` / `n01` | McNemar `p` |")
            lines.append("| --- | ---: | ---: | ---: | --- | ---: | ---: |")
            for cname, pr in ptests.items():
                if pr.get("n", 0) == 0:
                    continue
                lines.append(
                    f"| {cname} | {pr['a_sr_pct']:.2f}% | {pr['b_sr_pct']:.2f}% | "
                    f"{pr['diff_pp']:+.2f} | [{pr['ci95_lo']:+.2f}, {pr['ci95_hi']:+.2f}] | "
                    f"{pr['n10_a_only']} / {pr['n01_b_only']} | {_fmt_p(pr['mcnemar_p'])} |"
                )
            lines.append("")

    out_md.write_text("\n".join(lines) + "\n")
    print(f"[AnalyzeD0] Wrote report to {out_md}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--skip-erank", action="store_true")
    p.add_argument("--skip-latency", action="store_true")
    p.add_argument("--out-json", type=Path, default=D0_OUTPUT_DIR / "d0_summary.json")
    p.add_argument("--out-md", type=Path, default=D0_ROOT / "D0_REPORT.md")
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary: Dict[str, Any] = {
        "parity_check": _load_json(D0_OUTPUT_DIR / "parity_check.json"),
        "parameter_summary": None,
        "b1_latency": {},
        "arm2_pretrain": {},
        "training": {},
        "erank_p_m": {},
        "closed_loop": {"combination": {}, "chain": {}},
        "paired_tests": {"combination": {}, "chain": {}},
    }

    # Pretraining metrics (Arm 2 Orig & Arm 2 v2)
    pre_m = _load_json(D0_OUTPUT_DIR / "pretrain_singlevid" / "pretrain_metrics.json")
    if pre_m and pre_m.get("history"):
        last = pre_m["history"][-1]
        summary["arm2_pretrain"] = {
            "steps": last["step"],
            "wall_min": round(float(last["elapsed_sec"]) / 60.0, 1),
            "final_pred_loss": last["pred_loss"],
            "final_var_loss": last["var_loss"],
            "final_cov_loss": last["cov_loss"],
            "final_std_mean": last["std_mean"],
            "final_batch_erank": last["batch_erank"],
        }
    pre_v2 = _load_json(D0_OUTPUT_DIR / "pretrain_singlevid_v2" / "pretrain_metrics.json")
    if pre_v2 and pre_v2.get("history"):
        last2 = pre_v2["history"][-1]
        summary["arm2_pretrain_v2"] = {
            "steps": last2["step"],
            "wall_min": round(float(last2["elapsed_sec"]) / 60.0, 1),
            "final_pred_loss": last2["pred_loss"],
            "final_sl1_zero": last2.get("sl1_zero"),
            "final_var_loss": last2["var_loss"],
            "final_cov_loss": last2["cov_loss"],
            "final_std_mean": last2["std_mean"],
            "final_eval_std": last2.get("eval_std"),
            "final_consec_cos": last2.get("consec_cos"),
            "final_batch_erank": last2["batch_erank"],
        }

    # Policy training metrics & checkpoint list
    ckpt_map: Dict[str, Path] = {}
    for arm in ("d0_bpp_e2e_s5", "d0_bpp_singlevid_s5", "d0_bpp_singlevid_v2_s5"):
        for bm in ("combination", "chain"):
            pdir = D0_OUTPUT_DIR / "policies" / arm / bm / f"seed{args.seed}"
            mj = _load_json(pdir / "metrics.json")
            if mj:
                cfg = mj.get("config", {})
                if summary["parameter_summary"] is None and cfg.get("parameter_summary"):
                    summary["parameter_summary"] = cfg["parameter_summary"]
                best_step = mj.get("best_step", 0)
                best_rec = None
                for h in mj.get("history", []):
                    if h["step"] == best_step:
                        best_rec = h
                        break
                if best_rec is None and mj.get("history"):
                    best_rec = mj["history"][-1]
                vm = best_rec["val"] if best_rec else {}
                summary["training"][f"{arm}/{bm}"] = {
                    "total_steps": cfg.get("total_steps", 0),
                    "wall_min": round(float(mj.get("wall_seconds", 0.0)) / 60.0, 1),
                    "peak_vram_gib": mj.get("peak_vram_gib", 0.0),
                    "best_step": best_step,
                    "best_val_mse10": float(mj.get("best_val_mse10", 0.0)),
                    "wrong_demo_ratio": float(vm.get("wrong_demo_ratio", 0.0)),
                    "no_demo_ratio": float(vm.get("no_demo_ratio", 0.0)),
                    "grip_sign_acc": float(vm.get("ddim", {}).get("cross", {}).get("grip_sign_acc", 0.0)),
                    "val_mean_max_w": float(vm.get("losses", {}).get("mean_max_w", 0.0)),
                    "val_sink_mass": float(vm.get("losses", {}).get("sink_mass", 0.0)),
                }
            bp = pdir / "best.pt"
            if bp.is_file():
                ckpt_map[f"{arm}/{bm}"] = bp

    if not args.skip_erank and ckpt_map:
        summary["erank_p_m"] = compute_chunk_encoder_eranks(ckpt_map, device=dev)

    if not args.skip_latency and ckpt_map:
        first_ckpt = next(iter(ckpt_map.values()))
        summary["b1_latency"] = benchmark_b1_inference_latency(first_ckpt, device=dev)

    # Closed-loop summaries + paired tests
    for bm in ("combination", "chain"):
        loader = _load_combo_map if bm == "combination" else _load_chain_map
        candidates: Dict[str, Path] = dict(BASELINES[bm])
        for arm, disp in (
            ("d0_bpp_e2e_s5", "D0 Arm 1: `d0_bpp_e2e_s5` (DINOv2)"),
            ("d0_bpp_singlevid_s5", "D0 Arm 2: `d0_bpp_singlevid_s5` (DINOv2, orig B=64/drop=0.1)"),
            ("d0_bpp_singlevid_v2_s5", "D0 Arm 2-v2: `d0_bpp_singlevid_v2_s5` (DINOv2, B=512/drop=0/no-detach)"),
        ):
            edir = D0_OUTPUT_DIR / "eval" / arm / bm / f"seed{args.seed}"
            if edir.is_dir():
                candidates[disp] = edir

        pooled_maps: Dict[str, Dict[Tuple[str, int], int]] = {}
        for name, edir in candidates.items():
            rec = summarize_eval_dir(bm, edir)
            if rec:
                summary["closed_loop"][bm][name] = rec
                pooled_maps[name] = _load_pooled(loader, edir, ("default", "shifted"))

        a1 = "D0 Arm 1: `d0_bpp_e2e_s5` (DINOv2)"
        a2 = "D0 Arm 2: `d0_bpp_singlevid_s5` (DINOv2, orig B=64/drop=0.1)"
        a2v2 = "D0 Arm 2-v2: `d0_bpp_singlevid_v2_s5` (DINOv2, B=512/drop=0/no-detach)"
        e34 = "E34-D (CLIP)"
        e42 = "E42 Rel-Reuse-v2 (16f, CLIP)"
        pairs = [
            (a2, a1),
            (a2v2, a1),
            (a2v2, a2),
            (a1, e34),
            (a1, e42),
            (a2, e34),
            (a2, e42),
            (a2v2, e34),
            (a2v2, e42),
        ]
        for x, y in pairs:
            if x in pooled_maps and y in pooled_maps:
                summary["paired_tests"][bm][f"{x} vs {y}"] = paired_mcnemar_and_ci(
                    pooled_maps[x], pooled_maps[y]
                )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
    generate_markdown_report(summary, args.out_md)


if __name__ == "__main__":
    main()
