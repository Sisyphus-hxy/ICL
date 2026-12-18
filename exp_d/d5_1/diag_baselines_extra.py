#!/usr/bin/env python3
"""Measure matched B=1 latency for D3-CellReuse (Combo) and Goal Chain `h/z` std ratios for D3 & D5."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0_1.p4x4_policy import OnlineDINOv2P4x4Encoder
from exp_d.d2.policy import load_d2_policy_from_ckpt
from exp_d.d5 import HISTORICAL_4X4_REGISTRY, variant_policy_dir
from exp_d.d5.data_bank import D5AsymmetricS5Bank
from exp_d.d5.policy import load_d5_policy_from_ckpt
from exp_d.d5_1 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    D3_CELL_REUSE_CHUNK_CACHE,
    D3_CELL_REUSE_COMBO_CKPT,
    D51_DIAG_DIR,
    DINO_DIM,
    NUM_PATCHES_4X4,
    ensure_dirs,
)
from exp_d.d5_1.policy import pool_16x16_to_4x4


@torch.inference_mode()
def main() -> None:
    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Matched B=1 latency for D3-CellReuse on Combination (med_demo_steps=13 -> 416 tokens)
    d3_combo, _ = load_d2_policy_from_ckpt(D3_CELL_REUSE_COMBO_CKPT, device=device)
    vis4 = OnlineDINOv2P4x4Encoder(device=device)
    mem = torch.randn((1, 13, 32, 384), device=device, dtype=torch.float32)
    mask = torch.zeros((1, 13), device=device, dtype=torch.bool)
    dummy_rgb = np.zeros((2, 128, 128, 3), dtype=np.uint8)
    z0 = torch.zeros((1, ACTION_HORIZON, ACTION_DIM_10D), device=device, dtype=torch.float32)
    d_ms, p_ms, t_ms = [], [], []
    for it in range(30):
        torch.cuda.synchronize()
        t0 = time.monotonic()
        obs_flat = vis4.encode_dual_camera_uint8(
            dummy_rgb, dummy_rgb, convention="opengl", batch_size=8, out_dtype=torch.float16
        )
        obs_4 = obs_flat.view(1, 2, 2, NUM_PATCHES_4X4, DINO_DIM).float()
        torch.cuda.synchronize()
        t1 = time.monotonic()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _ = d3_combo.predict_action(
                obs_4, chunk_pad_mask=mask, precomputed_demo=mem, init_noise=z0, no_demo=False, need_weights=False
            )
        torch.cuda.synchronize()
        t2 = time.monotonic()
        if it >= 5:
            d_ms.append((t1 - t0) * 1000.0)
            p_ms.append((t2 - t1) * 1000.0)
            t_ms.append((t2 - t0) * 1000.0)
    d3_b1 = {
        "med_demo_steps": 13,
        "med_demo_tokens": 416,
        "b1_dinov2_median_ms": round(float(np.median(d_ms)), 3),
        "b1_policy_median_ms": round(float(np.median(p_ms)), 3),
        "b1_total_median_ms": round(float(np.median(t_ms)), 3),
    }
    del d3_combo, vis4
    torch.cuda.empty_cache()

    # 2. Goal Chain h/z std ratio for D3-CellReuse and D5-CellReuse
    bank = D5AsymmetricS5Bank(
        benchmark="chain",
        demo_mode="chunk_32",
        chunk_cache_path=D3_CELL_REUSE_CHUNK_CACHE,
        device=device,
    )
    d3_chain_ckpt = Path(HISTORICAL_4X4_REGISTRY["d3_cell_reuse"]["policy_dir"]["chain"]) / "best.pt"
    d5_chain_ckpt = variant_policy_dir("d5_cell_reuse", "chain", 42) / "best.pt"
    d3_ch, _ = load_d2_policy_from_ckpt(d3_chain_ckpt, device=device)
    d5_ch, _ = load_d5_policy_from_ckpt(d5_chain_ckpt, device=device)

    def _hz(model, is_d5: bool):
        zs, hs, rs = [], [], []
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for bc in bank.iter_val_batches("cross_a", batch_size=32, max_samples=512):
                o16 = bc["obs_16x16"]
                dem = bc["precomputed_demo_768"]
                msk = bc["demo_pad_mask"]
                if is_d5:
                    hq_raw, hq_r = model.encode_query(o16)
                    zr, _, _ = model.read_demo(hq_r, demo_pad_mask=msk, precomputed_demo_768=dem)
                    gc = model.visual_skip_cond(zr.to(dtype=hq_raw.dtype), hq_raw)
                else:
                    o4 = pool_16x16_to_4x4(o16)
                    hq_raw, hq_r = model.encode_query(o4)
                    zr, _, _ = model.read_demo(hq_r, chunk_pad_mask=msk, precomputed_demo_768=dem)
                    gc = model.visual_skip_cond(zr.to(dtype=hq_raw.dtype), hq_raw)
                z_s = float(gc[:, :768].float().std().item())
                h_s = float(gc[:, 768:].float().std().item())
                zs.append(z_s)
                hs.append(h_s)
                rs.append(h_s / max(z_s, 1e-8))
        return {
            "z_part_std": round(float(np.mean(zs)), 5),
            "h_part_std": round(float(np.mean(hs)), 5),
            "h_to_z_std_ratio": round(float(np.mean(rs)), 5),
        }

    out = {
        "d3_combo_b1_benchmark": d3_b1,
        "chain_hz_ratios": {
            "d3_cell_reuse": _hz(d3_ch, is_d5=False),
            "d5_cell_reuse": _hz(d5_ch, is_d5=True),
        },
    }
    out_p = D51_DIAG_DIR / "baselines_extra.json"
    atomic_write_json(out, out_p)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
