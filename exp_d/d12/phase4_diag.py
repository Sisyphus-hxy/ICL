#!/usr/bin/env python3
"""D12 Phase 4 Offline 0E-KV & 0F Conditional Reading Diagnostics.

Evaluates Phase 4 distilled `seed=42` policies against their exact matched `seed=42`
original policies on the shared Val-1024 Phase 0F (`C1, C2, C4, C5, B_C23_sym, StgLift, GoalCellLift`)
and Phase 0E-KV (`z_op/z_ctx/both` zeroing) protocols, and checks the automatic trigger for
official N=1,000 MuJoCo closed-loop evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0_2_slim4x4.train import _action_metrics
from exp_d.d2 import ACTION_DIM_10D, ACTION_HORIZON, CTX_DIM, DEFAULT_SEED
from exp_d.d2.downstream_bank import D2FrozenChunkS5Bank
from exp_d.d2.policy import load_d2_policy_from_ckpt
from exp_d.d10_1 import phase0f_cond_addressing as p0f_mod
from exp_d.d10_1.phase0e_policy_interv import forward_policy_kv_split

from exp_d.d12 import (
    CORE_MODELS,
    D12_PHASE4_DIR,
    MODEL_SPECS,
    ensure_dirs,
    phase1_policy_ckpt,
)
from exp_d.d12.phase1_diag import build_shared_p0f_setup


def run_0e_kv_for_ckpt(
    model_key: str,
    bm: str,
    ckpt: Path,
    device: torch.device,
    n_val: int = 1024,
) -> Dict[str, Any]:
    bank = D2FrozenChunkS5Bank(
        benchmark=bm,
        chunk_cache_path=Path(MODEL_SPECS[model_key]["chunk_cache"]),
        device=device,
        seed=DEFAULT_SEED,
    )
    policy, _ = load_d2_policy_from_ckpt(ckpt, device=device)
    policy.eval()

    n_use = min(n_val, bank.num_val_cross_samples())
    valid_idx = bank._val_eval_order[:n_use]
    q_eps = bank.val_episodes[valid_idx]
    q_ks = bank.val_ks[valid_idx]
    d_c1 = bank.val_cross_a[valid_idx]

    cross_b = bank._gather_batch(q_eps, q_ks, d_c1)
    obs_all = cross_b["obs_4x4"]
    gt_all_np = cross_b["actions_10d"].float().cpu().numpy()
    demo_full = cross_b["precomputed_demo_768"]
    pad_full = cross_b["chunk_pad_mask"]

    z_no_op = demo_full.clone()
    z_no_op[..., CTX_DIM:] = 0.0
    z_no_ctx = demo_full.clone()
    z_no_ctx[..., :CTX_DIM] = 0.0
    z_no_both = torch.zeros_like(demo_full)

    gen = torch.Generator(device="cpu").manual_seed(12345)
    all_noise = torch.randn((n_use, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)

    modes = {
        "E0_orig": (demo_full, demo_full, False),
        "KV_zero_zop": (z_no_op, z_no_op, False),
        "K_only_zero_zop": (z_no_op, demo_full, False),
        "KV_zero_zctx": (z_no_ctx, z_no_ctx, False),
        "K_only_zero_zctx": (z_no_ctx, demo_full, False),
        "KV_zero_both": (z_no_both, z_no_both, False),
        "NoDemo": (None, None, True),
    }

    out: Dict[str, Any] = {}
    bs = 128
    for mname, (dk_all, dv_all, is_nd) in modes.items():
        preds, sinks = [], []
        for s in range(0, n_use, bs):
            e = min(s + bs, n_use)
            res = forward_policy_kv_split(
                policy,
                obs_all[s:e],
                None if is_nd else dk_all[s:e],
                None if is_nd else dv_all[s:e],
                None if is_nd else pad_full[s:e],
                all_noise[s:e].to(device=device, dtype=torch.float32),
                no_demo=is_nd,
            )
            preds.append(res["action_10d"].float().cpu().numpy())
            sinks.append(res["sink_mass"].float().cpu())
        am = _action_metrics(np.concatenate(preds, axis=0), gt_all_np[:n_use])
        out[mname] = {
            "mse10": round(float(am["action10_mse"]), 5),
            "grip_acc_pct": round(float(am["grip_sign_acc"]) * 100.0, 2),
            "sink_mass": round(float(torch.cat(sinks).mean().item()), 5),
        }
    e0 = out["E0_orig"]["mse10"]
    for mv in out.values():
        mv["delta_mse10"] = round(mv["mse10"] - e0, 5)
    del bank, policy, cross_b, obs_all, demo_full, pad_full, z_no_op, z_no_ctx, z_no_both
    torch.cuda.empty_cache()
    return out


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-tag", type=str, required=True)
    p.add_argument("--models", nargs="+", default=list(CORE_MODELS), choices=list(CORE_MODELS))
    p.add_argument("--benchmarks", nargs="+", default=["combination", "chain"], choices=("combination", "chain"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-val", type=int, default=1024)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    diag_dir = D12_PHASE4_DIR / "diagnostics" / args.run_tag
    diag_dir.mkdir(parents=True, exist_ok=True)
    out_path = diag_dir / f"phase4_0e0f_s{args.seed}.json"
    all_out: Dict[str, Any] = json.loads(out_path.read_text()) if (out_path.is_file() and not args.overwrite) else {
        "run_tag": args.run_tag,
        "seed": int(args.seed),
        "benchmarks": {},
    }

    orig_models = dict(p0f_mod.MODELS)
    try:
        for bm in args.benchmarks:
            bm_dict = all_out["benchmarks"].setdefault(bm, {})
            todo = []
            for mk in args.models:
                p4_ckpt = D12_PHASE4_DIR / "policies" / args.run_tag / mk / bm / f"seed{args.seed}" / "best.pt"
                if not p4_ckpt.is_file():
                    print(f"[P4 Diag] Missing ckpt: {p4_ckpt}", flush=True)
                    continue
                if mk in bm_dict and not args.overwrite:
                    print(f"[P4 Diag] Skipping completed {args.run_tag}/{mk}/{bm}", flush=True)
                    continue
                todo.append((mk, p4_ckpt))
            if not todo:
                continue

            shared_setup = build_shared_p0f_setup(bm, n_val=args.n_val)
            for mk, p4_ckpt in todo:
                base_ckpt = phase1_policy_ckpt(mk, bm, args.seed)
                reg_p4 = f"p4_{args.run_tag}_{mk}"
                reg_base = f"base_{mk}"
                for rk, ck in ((reg_base, base_ckpt), (reg_p4, p4_ckpt)):
                    p0f_mod.MODELS[rk] = {
                        "label": rk,
                        "short": rk,
                        "chunk_cache": Path(MODEL_SPECS[mk]["chunk_cache"]),
                        "combo_policy_ckpt": ck if bm == "combination" else Path("/nonexistent"),
                        "chain_policy_ckpt": ck if bm == "chain" else Path("/nonexistent"),
                    }
                p0f_base = p0f_mod._eval_model_benchmark(reg_base, bm, shared_setup, device)
                p0f_p4 = p0f_mod._eval_model_benchmark(reg_p4, bm, shared_setup, device)
                p0e_p4 = run_0e_kv_for_ckpt(mk, bm, p4_ckpt, device, n_val=args.n_val)

                # Extract concise deltas
                c1_b = p0f_base["protocol_a_full"]["C1_correct_full"]["mse10"]
                c1_p = p0f_p4["protocol_a_full"]["C1_correct_full"]["mse10"]
                c5_b = p0f_base["protocol_a_full"]["C5_sameop_diffscene_full"]["mse10"]
                c5_p = p0f_p4["protocol_a_full"]["C5_sameop_diffscene_full"]["mse10"]
                c7_b = p0f_base["protocol_a_full"]["C7_random_full"]["mse10"]
                c7_p = p0f_p4["protocol_a_full"]["C7_random_full"]["mse10"]
                sl_b = p0f_base["protocol_a_full"]["C1_correct_full"]["correct_stage_lift"]
                sl_p = p0f_p4["protocol_a_full"]["C1_correct_full"]["correct_stage_lift"]
                bc_b = p0f_base["protocol_b_matched_K2"]["B_C23_sibling_choice_sym"]["correct_stage_attn_share"] * 100.0
                bc_p = p0f_p4["protocol_b_matched_K2"]["B_C23_sibling_choice_sym"]["correct_stage_attn_share"] * 100.0
                bt_b = p0f_base["protocol_b_matched_K2"]["B_C23_sibling_choice_sym"]["top1_select_acc"] * 100.0
                bt_p = p0f_p4["protocol_b_matched_K2"]["B_C23_sibling_choice_sym"]["top1_select_acc"] * 100.0
                gl_b = p0f_base["protocol_a_full"]["C1_correct_full"].get("goal_cell_lift")
                gl_p = p0f_p4["protocol_a_full"]["C1_correct_full"].get("goal_cell_lift")

                bm_dict[mk] = {
                    "base_ckpt": str(base_ckpt),
                    "p4_ckpt": str(p4_ckpt),
                    "p0f_base": p0f_base,
                    "p0f_p4": p0f_p4,
                    "p0e_kv_p4": p0e_p4,
                    "deltas_p4_minus_base": {
                        "delta_C1_mse10": round(c1_p - c1_b, 5),
                        "delta_C5_mse10": round(c5_p - c5_b, 5),
                        "delta_C5_gain_vs_C7": round((c7_p - c5_p) - (c7_b - c5_b), 5),
                        "delta_C1_StgLift": round(sl_p - sl_b, 4),
                        "delta_B_C23_sym_attn_pct": round(bc_p - bc_b, 2),
                        "delta_B_C23_sym_top1_pct": round(bt_p - bt_b, 2),
                        "delta_GoalCellLift": round(gl_p - gl_b, 4) if (gl_p is not None and gl_b is not None) else None,
                    },
                }
                print(
                    f"  [P4 0E/0F {bm:11s} | {mk:13s}] C1: {c1_b:.5f}->{c1_p:.5f} ({c1_p-c1_b:+.5f}) | "
                    f"C5: {c5_b:.5f}->{c5_p:.5f} ({c5_p-c5_b:+.5f}, gainVsC7 {c7_b-c5_b:.5f}->{c7_p-c5_p:.5f}) | "
                    f"StgLift: {sl_b:.3f}->{sl_p:.3f} | B_C23_sym: {bc_b:.1f}%->{bc_p:.1f}% (top1 {bt_b:.1f}%->{bt_p:.1f}%) | "
                    f"GoalCellLift: {gl_b}->{gl_p}",
                    flush=True,
                )
                atomic_write_json(all_out, out_path)
    finally:
        p0f_mod.MODELS.clear()
        p0f_mod.MODELS.update(orig_models)

    print(f"[P4 0E/0F DONE] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
