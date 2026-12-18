#!/usr/bin/env python3
"""Offline Held-Out Val-1024 Stage-Wise Action Error & Gripper Accuracy Evaluator for D5.2-B.

Compares original Uniform checkpoints vs D5.2-B Event-Balanced checkpoints on the exact same
held-out Val-1024 cross-demo queries (`val_seed=12345`), broken down by manipulation stage:
  - `grasp_near`       : start within `[t_g - 16, t_g + 4]` of a debounced grasp (-1 -> +1)
  - `carry`            : closed gripper (`g > 0`) outside event windows
  - `release_near`     : start within `[t_r - 16, t_r + 4]` of a debounced release (+1 -> -1)
  - `approach_retreat` : open gripper (`g <= 0`) outside event windows
  - `overall`          : all 1,024 held-out queries
Also computes gripper sign accuracy specifically on transition frames (frames within `[t_e-2, t_e+2]`
inside the predicted 16-step horizon).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json

from exp_d.d2.downstream_bank import D2FrozenChunkS5Bank
from exp_d.d5.data_bank import D5AsymmetricS5Bank

from exp_d.d5_2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    D52_DIAG_DIR,
    DEFAULT_SEED,
    DEFAULT_VAL_DDIM_SAMPLES,
    DEFAULT_VAL_SEED,
    DINOV2_P4X4_CACHE_DIR,
    EXEC_HORIZON,
    MODEL_ORDER,
    MODEL_SPECS,
    TEMPORAL_STRIDE_S4,
    ensure_dirs,
    policy_dir,
)
from exp_d.d5_2.event_bank import PHASE_NAMES, Q4RawS4S5Bank, classify_episode_starts
from exp_d.d5_2.policy import load_d52_policy_from_ckpt


def _stage_metrics_from_arrays(
    pred: np.ndarray,
    gt: np.ndarray,
    phases: List[str],
    trans_mask: np.ndarray,
) -> Dict[str, Any]:
    """Compute per-phase MSE10 (H=16 & H=12), pos L2, rot MSE, and gripper accuracy."""
    assert pred.shape == gt.shape and pred.ndim == 3 and pred.shape[-1] == ACTION_DIM_10D
    phases_arr = np.asarray(phases)
    out: Dict[str, Any] = {}

    def _calc(mask: np.ndarray) -> Dict[str, Any]:
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return {"n": 0}
        p = pred[idx]
        g = gt[idx]
        diff = p - g
        mse10_h16 = float(np.mean(diff**2))
        mse10_h12 = float(np.mean(diff[:, :EXEC_HORIZON, :] ** 2))
        pos_l2_h16 = float(np.mean(np.linalg.norm(diff[:, :, :3], axis=-1)))
        pos_l2_h12 = float(np.mean(np.linalg.norm(diff[:, :EXEC_HORIZON, :3], axis=-1)))
        rot_mse_h16 = float(np.mean(diff[:, :, 3:9] ** 2))
        grip_acc_h16 = float(np.mean((p[:, :, 9] > 0.0) == (g[:, :, 9] > 0.0)))
        grip_acc_h12 = float(np.mean((p[:, :EXEC_HORIZON, 9] > 0.0) == (g[:, :EXEC_HORIZON, 9] > 0.0)))
        tm = trans_mask[idx]
        if tm.any():
            grip_trans_acc = float(np.mean((p[:, :, 9][tm] > 0.0) == (g[:, :, 9][tm] > 0.0)))
            n_trans_frames = int(tm.sum())
        else:
            grip_trans_acc = None
            n_trans_frames = 0
        return {
            "n": int(len(idx)),
            "mse10_h16": round(mse10_h16, 6),
            "mse10_h12": round(mse10_h12, 6),
            "pos_l2_h16": round(pos_l2_h16, 6),
            "pos_l2_h12": round(pos_l2_h12, 6),
            "rot_mse_h16": round(rot_mse_h16, 6),
            "grip_acc_h16": round(grip_acc_h16, 6),
            "grip_acc_h12": round(grip_acc_h12, 6),
            "grip_trans_acc": round(grip_trans_acc, 6) if grip_trans_acc is not None else None,
            "n_trans_frames": n_trans_frames,
        }

    out["overall"] = _calc(np.ones(len(phases_arr), dtype=bool))
    for ph in PHASE_NAMES:
        out[ph] = _calc(phases_arr == ph)
    return out


def _annotate_val_queries(bank: Any, n_val: int) -> Tuple[List[str], np.ndarray]:
    """Classify each of the `n_val` held-out Val queries into its phase & mark transition frames."""
    act_np = bank.actions_10d.detach().cpu().numpy()
    act_offs = bank.action_offsets.detach().cpu().numpy()
    ep_lens20 = bank.ep_lengths_20hz.detach().cpu().numpy()

    ep_cache: Dict[int, Dict[str, Any]] = {}
    valid_idx = bank._val_eval_order[:n_val]
    phases: List[str] = []
    trans_mask = np.zeros((n_val, ACTION_HORIZON), dtype=bool)

    for row_i, idx_v in enumerate(valid_idx):
        ep = int(bank.val_episodes[idx_v])
        k = int(bank.val_ks[idx_v])
        if ep not in ep_cache:
            T20 = int(ep_lens20[ep])
            a_off = int(act_offs[ep])
            g = act_np[a_off : a_off + T20, 9]
            fs = np.arange(0, max(1, T20 - 1), TEMPORAL_STRIDE_S4, dtype=np.int32)
            ep_cache[ep] = classify_episode_starts(g, fs)
        info = ep_cache[ep]
        phases.append(info["phases"][k])
        t0 = k * TEMPORAL_STRIDE_S4
        all_ev = info["grasps"] + info["releases"]
        for te in all_ev:
            for h in range(ACTION_HORIZON):
                if abs((t0 + h) - te) <= 2:
                    trans_mask[row_i, h] = True
    return phases, trans_mask


@torch.inference_mode()
def evaluate_checkpoint_stage_metrics(
    model_key: str,
    benchmark: str,
    sampling: str,
    ckpt_path: Path,
    bank: Any,
    phases: List[str],
    trans_mask: np.ndarray,
    *,
    batch_size: int = 64,
    ddim_max_samples: int = DEFAULT_VAL_DDIM_SAMPLES,
    val_seed: int = DEFAULT_VAL_SEED,
) -> Dict[str, Any]:
    device = bank.device
    policy, pl = load_d52_policy_from_ckpt(model_key, ckpt_path, device=device)
    is_d51 = (MODEL_SPECS[model_key]["policy_kind"] == "d51_arm_c")
    n_val = min(int(ddim_max_samples), bank.num_val_cross_samples())

    gen = torch.Generator(device="cpu").manual_seed(val_seed)
    all_init_noise = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )

    preds_cross, preds_wrong, preds_nodemo, gts = [], [], [], []
    cur = 0
    for bc, bw in zip(
        bank.iter_val_batches("cross_a", batch_size, max_samples=n_val),
        bank.iter_val_batches("wrong_demo", batch_size, max_samples=n_val),
    ):
        B = len(bc["actions_10d"])
        z0 = all_init_noise[cur : cur + B].to(device, non_blocking=True)
        cur += B
        with amp_ctx:
            if is_d51:
                oc = policy.predict_action(
                    bc["obs_16x16"],
                    precomputed_demo_768=bc["precomputed_demo_768"],
                    demo_pad_mask=bc["demo_pad_mask"],
                    init_noise=z0,
                )
                ow = policy.predict_action(
                    bw["obs_16x16"],
                    precomputed_demo_768=bw["precomputed_demo_768"],
                    demo_pad_mask=bw["demo_pad_mask"],
                    init_noise=z0,
                )
                on = policy.predict_action(
                    bc["obs_16x16"],
                    precomputed_demo_768=bc["precomputed_demo_768"],
                    demo_pad_mask=bc["demo_pad_mask"],
                    init_noise=z0,
                    no_demo=True,
                )
            else:
                oc = policy.predict_action(
                    bc["obs_4x4"],
                    precomputed_demo_768=bc["precomputed_demo_768"],
                    chunk_pad_mask=bc["chunk_pad_mask"],
                    init_noise=z0,
                )
                ow = policy.predict_action(
                    bw["obs_4x4"],
                    precomputed_demo_768=bw["precomputed_demo_768"],
                    chunk_pad_mask=bw["chunk_pad_mask"],
                    init_noise=z0,
                )
                on = policy.predict_action(
                    bc["obs_4x4"],
                    precomputed_demo_768=bc["precomputed_demo_768"],
                    chunk_pad_mask=bc["chunk_pad_mask"],
                    init_noise=z0,
                    no_demo=True,
                )
        preds_cross.append(oc["action_10d"].float().cpu().numpy())
        preds_wrong.append(ow["action_10d"].float().cpu().numpy())
        preds_nodemo.append(on["action_10d"].float().cpu().numpy())
        gts.append(bc["actions_10d"].float().cpu().numpy())

    p_c = np.concatenate(preds_cross, axis=0)
    p_w = np.concatenate(preds_wrong, axis=0)
    p_n = np.concatenate(preds_nodemo, axis=0)
    g_a = np.concatenate(gts, axis=0)

    stages = _stage_metrics_from_arrays(p_c, g_a, phases, trans_mask)
    w_mse = float(np.mean((p_w - g_a) ** 2))
    n_mse = float(np.mean((p_n - g_a) ** 2))
    c_mse = stages["overall"]["mse10_h16"]

    del policy
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model_key": model_key,
        "benchmark": benchmark,
        "sampling": sampling,
        "checkpoint": str(ckpt_path),
        "best_step": int(pl.get("step", -1)),
        "wrong_over_cross": round(w_mse / max(c_mse, 1e-12), 4),
        "no_demo_over_cross": round(n_mse / max(c_mse, 1e-12), 4),
        "stages": stages,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmarks", nargs="+", default=["combination", "chain"])
    p.add_argument("--models", nargs="+", default=list(MODEL_ORDER))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--out", type=Path, default=D52_DIAG_DIR / "stage_action_metrics.json")
    args = p.parse_args()

    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    results: Dict[str, Any] = {}
    if args.out.is_file():
        results = json.loads(args.out.read_text())

    t0 = time.monotonic()
    for bm in args.benchmarks:
        results.setdefault(bm, {})
        for mk in args.models:
            spec = MODEL_SPECS[mk]
            ckpts = {
                "uniform": policy_dir(mk, bm, "uniform", args.seed) / "best.pt",
                "event_balanced": policy_dir(mk, bm, "event_balanced", args.seed) / "best.pt",
            }
            avail = {s: c for s, c in ckpts.items() if c.is_file()}
            if not avail:
                print(f"[StageMetrics] Skip {mk}/{bm}: no checkpoints yet", flush=True)
                continue

            # Build bank once for both uniform and event_balanced checkpoints
            kind = spec["policy_kind"]
            if kind == "q4_raw_s4":
                bank = Q4RawS4S5Bank(benchmark=bm, device=device, p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR)
            elif kind == "d2_q4":
                bank = D2FrozenChunkS5Bank(
                    benchmark=bm,
                    chunk_cache_path=spec["chunk_cache"],
                    device=device,
                    p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR,
                )
            else:
                bank = D5AsymmetricS5Bank(
                    benchmark=bm,
                    demo_mode="chunk_32",
                    chunk_cache_path=spec["chunk_cache"],
                    device=device,
                    p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR,
                )

            n_val = min(DEFAULT_VAL_DDIM_SAMPLES, bank.num_val_cross_samples())
            phases, trans_mask = _annotate_val_queries(bank, n_val)

            results[bm].setdefault(mk, {})
            for samp, cpath in avail.items():
                res = evaluate_checkpoint_stage_metrics(
                    mk, bm, samp, cpath, bank, phases, trans_mask
                )
                results[bm][mk][samp] = res
                st = res["stages"]
                print(
                    f"[StageMetrics] {bm:11s} {mk:13s} {samp:14s} | "
                    f"all={st['overall']['mse10_h16']:.5f}({st['overall']['grip_acc_h16']*100:.2f}%) "
                    f"grasp={st['grasp_near']['mse10_h16']:.5f}({st['grasp_near']['grip_acc_h16']*100:.2f}%) "
                    f"carry={st['carry']['mse10_h16']:.5f}({st['carry']['grip_acc_h16']*100:.2f}%) "
                    f"rel={st['release_near']['mse10_h16']:.5f}({st['release_near']['grip_acc_h16']*100:.2f}%)",
                    flush=True,
                )
            del bank
            if device.type == "cuda":
                torch.cuda.empty_cache()
            atomic_write_json(results, args.out)

    print(f"[StageMetrics DONE] Saved to {args.out} in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
