#!/usr/bin/env python3
"""Mechanistic diagnostic of Arm C's `DemoConditionedLocalDetailReader` on Combination Val-1024."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0_2_slim4x4.train import _action_metrics
from exp_d.d5.data_bank import D5AsymmetricS5Bank

from exp_d.d5_1 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    D3_CELL_REUSE_CHUNK_CACHE,
    D51_DIAG_DIR,
    DEFAULT_VAL_SEED,
    QUERY_VIEWS,
    NUM_PATCHES_4X4,
    arm_policy_dir,
    ensure_dirs,
)
from exp_d.d5_1.policy import load_d51_policy_from_ckpt


@torch.inference_mode()
def main() -> None:
    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = arm_policy_dir("arm_c", "combination", 42) / "best.pt"
    pol, _ = load_d51_policy_from_ckpt(ckpt, device=device)
    bank = D5AsymmetricS5Bank(
        benchmark="combination",
        demo_mode="chunk_32",
        chunk_cache_path=D3_CELL_REUSE_CHUNK_CACHE,
        device=device,
    )

    n_val = 1024
    gen = torch.Generator(device="cpu").manual_seed(DEFAULT_VAL_SEED)
    all_init_noise = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)

    # 1. Measure spatial cosine similarity of z_ref and projected local Q across the 16 cells per view
    z_cos_within, q_cos_within = [], []
    z_cos_wrong, q_cos_wrong = [], []
    modes = ["baseline", "disable_detail", "shuffle_cell", "view_mean_q", "wrong_demo_q"]
    preds: Dict[str, List[np.ndarray]] = {m: [] for m in modes}
    gts: List[np.ndarray] = []

    ldr = pol.local_detail_reader
    assert ldr is not None

    it_c = bank.iter_val_batches("cross_a", 64, max_samples=n_val)
    it_w = bank.iter_val_batches("wrong_demo", 64, max_samples=n_val)
    cur = 0
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for bc, bw in zip(it_c, it_w):
            B = len(bc["obs_16x16"])
            z0 = all_init_noise[cur : cur + B].to(device, non_blocking=True)
            cur += B
            o16 = bc["obs_16x16"]
            h_skip, h_r = pol.encode_query(o16)
            z_true, _, _ = pol.read_demo(
                h_r, demo_pad_mask=bc["demo_pad_mask"], precomputed_demo_768=bc["precomputed_demo_768"]
            )
            z_wrong, _, _ = pol.read_demo(
                h_r, demo_pad_mask=bw["demo_pad_mask"], precomputed_demo_768=bw["precomputed_demo_768"]
            )

            # Cosine sim statistics
            zt_v = z_true.float().view(B, QUERY_VIEWS, NUM_PATCHES_4X4, -1)
            zw_v = z_wrong.float().view(B, QUERY_VIEWS, NUM_PATCHES_4X4, -1)
            qt = ldr.q_proj(ldr.q_norm(z_true)).float().view(B, QUERY_VIEWS, NUM_PATCHES_4X4, -1)
            qw = ldr.q_proj(ldr.q_norm(z_wrong)).float().view(B, QUERY_VIEWS, NUM_PATCHES_4X4, -1)

            zt_n = F.normalize(zt_v, dim=-1)
            qt_n = F.normalize(qt, dim=-1)
            zw_n = F.normalize(zw_v, dim=-1)
            qw_n = F.normalize(qw, dim=-1)
            # Off-diagonal mean within-view pairwise cosine sim
            z_gram = torch.matmul(zt_n, zt_n.transpose(-2, -1))
            q_gram = torch.matmul(qt_n, qt_n.transpose(-2, -1))
            off_mask = ~torch.eye(NUM_PATCHES_4X4, device=device, dtype=torch.bool)
            z_cos_within.append(float(z_gram[..., off_mask].mean().item()))
            q_cos_within.append(float(q_gram[..., off_mask].mean().item()))
            z_cos_wrong.append(float((zt_n * zw_n).sum(dim=-1).mean().item()))
            q_cos_wrong.append(float((qt_n * qw_n).sum(dim=-1).mean().item()))

            # Compute gated_delta under all 5 local-query modes while keeping z_true in the main residual!
            d_base, _ = ldr(z_true, o16)
            d_zero = torch.zeros_like(z_true)
            d_shuf, _ = ldr(z_true, o16, shuffle_query="cell")
            z_view_mean = (
                z_true.view(B, QUERY_VIEWS, NUM_PATCHES_4X4, -1)
                .mean(dim=2, keepdim=True)
                .expand(B, QUERY_VIEWS, NUM_PATCHES_4X4, -1)
                .reshape(B, 64, -1)
            )
            d_vmean, _ = ldr(z_view_mean, o16)
            d_wdemo, _ = ldr(z_wrong, o16)

            deltas = {
                "baseline": d_base,
                "disable_detail": d_zero,
                "shuffle_cell": d_shuf,
                "view_mean_q": d_vmean,
                "wrong_demo_q": d_wdemo,
            }
            for m_name, dlt in deltas.items():
                gc = pol.visual_skip_cond((z_true + dlt).to(dtype=h_skip.dtype), h_skip)
                traj = z0.clone()
                pol.noise_scheduler.set_timesteps(pol.num_inference_steps, device=device)
                for t in pol.noise_scheduler.timesteps:
                    t_b = t.expand(B) if t.ndim == 0 else t
                    eps = pol.action_decoder(traj.to(dtype=gc.dtype), t_b, global_cond=gc).float()
                    traj = pol.noise_scheduler.step(eps, t, traj).prev_sample
                act = pol.action_normalizer.unnormalize(traj)
                preds[m_name].append(act.float().cpu().numpy())
            gts.append(bc["actions_10d"].float().cpu().numpy())

    gt_cat = np.concatenate(gts, axis=0)
    res_modes = {}
    base_mse = None
    for m in modes:
        am = _action_metrics(np.concatenate(preds[m], axis=0), gt_cat)
        if m == "baseline":
            base_mse = am["action10_mse"]
        res_modes[m] = {
            "action10_mse": round(float(am["action10_mse"]), 5),
            "rel_to_baseline_pct": round(100.0 * (am["action10_mse"] / base_mse - 1.0), 2) if base_mse else 0.0,
            "grip_sign_acc_pct": round(100.0 * float(am["grip_sign_acc"]), 2),
        }

    out = {
        "within_view_cell_cos_sim": {
            "z_ref_16cells_mean_cos": round(float(np.mean(z_cos_within)), 4),
            "q_local_16cells_mean_cos": round(float(np.mean(q_cos_within)), 4),
        },
        "same_cell_true_vs_wrong_demo_cos_sim": {
            "z_ref_true_vs_wrong_cos": round(float(np.mean(z_cos_wrong)), 4),
            "q_local_true_vs_wrong_cos": round(float(np.mean(q_cos_wrong)), 4),
        },
        "val1024_local_query_ablations": res_modes,
    }
    out_p = D51_DIAG_DIR / "arm_c_local_query_mech.json"
    atomic_write_json(out, out_p)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
