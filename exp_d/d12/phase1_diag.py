#!/usr/bin/env python3
"""D12 Phase 1 Offline Conditional Reading Diagnostics (Phase 0F: C5, B_C23_sym, GoalCellLift).

Runs the exact D10.1/D11 Phase 0F shared Val-1024 protocol on any Phase 1 policy checkpoint
(including seeds 42, 43, 44 for `lam_base`, `d3_cell_reuse`, `d11_indep`), saving per-seed
results to `exp_d/d12/outputs/phase1/diagnostics/phase0f_<model>_<benchmark>_s<seed>.json`.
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
from exp_d.d2 import DEFAULT_SEED
from exp_d.d2.downstream_bank import D2FrozenChunkS5Bank
from exp_d.d10_1 import phase0f_cond_addressing as p0f_mod

from exp_d.d12 import (
    ALL_SEEDS,
    CORE_MODELS,
    D12_PHASE1_DIR,
    MODEL_SPECS,
    ensure_dirs,
    phase1_policy_ckpt,
)


def build_shared_p0f_setup(bm: str, n_val: int = 1024) -> Dict[str, Any]:
    ref_bank = D2FrozenChunkS5Bank(
        benchmark=bm,
        chunk_cache_path=Path(MODEL_SPECS["d3_cell_reuse"]["chunk_cache"]),
        device=torch.device("cpu"),
        seed=DEFAULT_SEED,
    )
    ep_gt = p0f_mod._load_stage_and_goal_gt(bm, ref_bank)
    meta = p0f_mod._load_rich_metadata(bm, ref_bank)

    n_use = min(n_val, ref_bank.num_val_cross_samples())
    valid_idx = ref_bank._val_eval_order[:n_use]
    q_eps = ref_bank.val_episodes[valid_idx].astype(np.int64)
    q_ks = ref_bank.val_ks[valid_idx].astype(np.int64)
    d_c1 = ref_bank.val_cross_a[valid_idx].astype(np.int64)
    d_wrong = ref_bank.val_wrong_demos[valid_idx].astype(np.int64)
    cond_idx = p0f_mod._build_condition_episode_indices(bm, ref_bank, ep_gt, meta, q_eps, q_ks, d_c1, d_wrong)

    q_macro_stage = np.zeros(n_use, dtype=np.int64)
    q_fine_stage = np.zeros(n_use, dtype=np.int64)
    q_is_trans = np.zeros(n_use, dtype=bool)
    q_rel_pos = np.zeros(n_use, dtype=np.float64)
    for i in range(n_use):
        qe, qk = int(q_eps[i]), int(q_ks[i])
        cm = qk // 4
        qgt = ep_gt[qe]
        Mq = len(qgt["chunk_stage"])
        q_macro_stage[i] = int(qgt["chunk_stage"][min(cm, Mq - 1)])
        q_fine_stage[i] = int(qgt["chunk_fine_stage"][min(cm, Mq - 1)])
        c_prev = int(qgt["chunk_stage"][max(0, min(cm - 1, Mq - 1))])
        c_next = int(qgt["chunk_stage"][min(cm + 1, Mq - 1)])
        q_is_trans[i] = (c_prev != q_macro_stage[i]) or (c_next != q_macro_stage[i])
        q_rel_pos[i] = float(cm) / max(Mq - 1, 1)

    c1_lens = ref_bank.chunk_lengths[torch.from_numpy(d_c1)].numpy()
    M_c1_max = int(c1_lens.max())
    c2_orig_mask = np.zeros((n_use, M_c1_max), dtype=bool)
    c3_orig_mask = np.zeros((n_use, M_c1_max), dtype=bool)

    rng_ch = np.random.default_rng(10602)
    k2_idx = {k: np.zeros((n_use, 2), dtype=np.int64) for k in ("c2", "c3", "c4", "c5", "c6_far", "c6_near", "c7")}
    for i in range(n_use):
        de1 = int(d_c1[i])
        st1 = ep_gt[de1]["chunk_stage"]
        qs = int(q_macro_stage[i])
        qr = float(q_rel_pos[i])
        pos_pool = np.where(st1 == qs)[0]
        neg_pool = np.where(st1 != qs)[0]
        k_m = max(1, min(len(pos_pool), len(neg_pool), 2))
        p_sel, _ = p0f_mod._pick_chunk_indices_for_query(st1, qs, qr, True, k_m, rng_ch)
        n_sel, _ = p0f_mod._pick_chunk_indices_for_query(st1, qs, qr, False, k_m, rng_ch)
        c2_orig_mask[i, p_sel] = True
        c3_orig_mask[i, n_sel] = True
        k2_idx["c2"][i], _ = p0f_mod._pick_chunk_indices_for_query(st1, qs, qr, True, 2, rng_ch)
        k2_idx["c3"][i], _ = p0f_mod._pick_chunk_indices_for_query(st1, qs, qr, False, 2, rng_ch)
        k2_idx["c4"][i], _ = p0f_mod._pick_chunk_indices_for_query(ep_gt[int(cond_idx["d_c4"][i])]["chunk_stage"], qs, qr, True, 2, rng_ch)
        k2_idx["c5"][i], _ = p0f_mod._pick_chunk_indices_for_query(ep_gt[int(cond_idx["d_c5"][i])]["chunk_stage"], qs, qr, True, 2, rng_ch)
        k2_idx["c6_far"][i], _ = p0f_mod._pick_chunk_indices_for_query(ep_gt[int(cond_idx["d_c6_far"][i])]["chunk_stage"], qs, qr, True, 2, rng_ch)
        k2_idx["c6_near"][i], _ = p0f_mod._pick_chunk_indices_for_query(ep_gt[int(cond_idx["d_c6_near"][i])]["chunk_stage"], qs, qr, True, 2, rng_ch)
        k2_idx["c7"][i], _ = p0f_mod._pick_chunk_indices_for_query(ep_gt[int(cond_idx["d_c7"][i])]["chunk_stage"], qs, qr, True, 2, rng_ch)

    a_c4_gt = p0f_mod._gather_counterfactual_gt_actions(ref_bank, ep_gt, cond_idx["d_c4"], q_macro_stage, q_rel_pos)
    gen = torch.Generator(device="cpu").manual_seed(12345)
    all_noise = torch.randn((n_use, 16, 10), generator=gen)
    del ref_bank
    return {
        "q_eps": q_eps,
        "q_ks": q_ks,
        "d_c1": d_c1,
        "d_c4": cond_idx["d_c4"],
        "d_c5": cond_idx["d_c5"],
        "d_c6_far": cond_idx["d_c6_far"],
        "d_c6_near": cond_idx["d_c6_near"],
        "d_c7": cond_idx["d_c7"],
        "q_macro_stage": q_macro_stage,
        "q_fine_stage": q_fine_stage,
        "q_is_trans": q_is_trans,
        "ep_gt": ep_gt,
        "c2_orig_mask": c2_orig_mask,
        "c3_orig_mask": c3_orig_mask,
        "k2_idx": k2_idx,
        "a_c4_gt": a_c4_gt,
        "all_noise": all_noise,
    }


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", default=list(CORE_MODELS), choices=list(CORE_MODELS))
    p.add_argument("--benchmarks", nargs="+", default=["combination", "chain"], choices=("combination", "chain"))
    p.add_argument("--seeds", nargs="+", type=int, default=list(ALL_SEEDS))
    p.add_argument("--n-val", type=int, default=1024)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out_dir = D12_PHASE1_DIR / "diagnostics" / "phase0f"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    orig_models = dict(p0f_mod.MODELS)

    try:
        for bm in args.benchmarks:
            # Check which (model, seed) items need running
            todo = []
            for mk in args.models:
                for sd in args.seeds:
                    ckpt = phase1_policy_ckpt(mk, bm, sd)
                    out_p = out_dir / f"phase0f_{mk}_{bm}_s{sd}.json"
                    if not ckpt.is_file():
                        print(f"[D12 P1-0F] Skipping missing ckpt: {ckpt}", flush=True)
                        continue
                    if out_p.is_file() and not args.overwrite:
                        print(f"[D12 P1-0F] Skipping completed {out_p.name}", flush=True)
                        continue
                    todo.append((mk, sd, ckpt, out_p))
            if not todo:
                continue

            print(f"\n=== [D12 P1-0F] Building shared Val setup for {bm} ({len(todo)} items) ===", flush=True)
            shared_setup = build_shared_p0f_setup(bm, n_val=args.n_val)
            for mk, sd, ckpt, out_p in todo:
                t0 = time.monotonic()
                reg_k = f"{mk}_s{sd}"
                p0f_mod.MODELS[reg_k] = {
                    "label": f"{MODEL_SPECS[mk]['label']} s{sd}",
                    "short": f"{MODEL_SPECS[mk]['short']}_s{sd}",
                    "chunk_cache": Path(MODEL_SPECS[mk]["chunk_cache"]),
                    "combo_policy_ckpt": ckpt if bm == "combination" else Path("/nonexistent"),
                    "chain_policy_ckpt": ckpt if bm == "chain" else Path("/nonexistent"),
                }
                res = p0f_mod._eval_model_benchmark(reg_k, bm, shared_setup, device)
                payload = {
                    "model": mk,
                    "benchmark": bm,
                    "seed": int(sd),
                    "checkpoint": str(ckpt),
                    "n_val": int(args.n_val),
                    "elapsed_sec": round(time.monotonic() - t0, 1),
                    "metrics": res,
                }
                atomic_write_json(payload, out_p)
                torch.cuda.empty_cache()
    finally:
        p0f_mod.MODELS.clear()
        p0f_mod.MODELS.update(orig_models)


if __name__ == "__main__":
    main()
