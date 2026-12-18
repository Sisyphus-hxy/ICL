#!/usr/bin/env python3
"""Unit & Parity Tests for Equal-5Hz Sliding-Window Reuse Encoder Study (`exp_d/d5_2/tests/test_dense_5hz.py`)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.actions import ActionNormalizer
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2.eval_cl import load_frozen_d2_encoder
from exp_d.d3.model import load_frozen_d3_encoder
from exp_d.d5_2 import DINOV2_P4X4_CACHE_DIR, MODEL_SPECS
from exp_d.d5_2.dense_5hz_bank import encode_s4_episode_to_5hz, pool_s4_episode_to_1_25hz
from exp_d.d5_2.dense_5hz_policy import Q4RawS4DualStreamPolicy, load_dense_5hz_policy_from_ckpt


def test_5hz_chunk_parity(device: torch.device) -> None:
    idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    rec = next(iter(idx.test_by_task_demo.values()))
    mm = np.load(DINOV2_P4X4_CACHE_DIR / rec["patches_file"], mmap_mode="r")
    off, ln = int(rec["offset"]), int(rec["length"])
    ep_s4 = torch.from_numpy(np.array(mm[off : off + ln], dtype=np.float16, copy=True))

    # 1. Check 1.25Hz pool shape
    pooled = pool_s4_episode_to_1_25hz(ep_s4)
    exp_m = (ln + 3) // 4
    assert pooled.shape == (exp_m, 32, 768), f"Unexpected pooled shape {pooled.shape}"

    # 2. Check D3-CellReuse parity at t = 4m
    d3_enc, _ = load_frozen_d3_encoder(MODEL_SPECS["d3_cell_reuse"]["encoder_ckpt"], device=device)
    ref_d3 = d3_enc.encode_s4_episode_to_chunks(ep_s4, batch_chunks=128, use_bf16=True)
    dense_d3 = encode_s4_episode_to_5hz(d3_enc, "d3", ep_s4, batch_windows=256, use_bf16=True)
    assert dense_d3.shape == (ln, 32, 768)
    sub_d3 = dense_d3[0::4]
    assert sub_d3.shape == ref_d3.shape
    diff_d3_max = float((sub_d3 - ref_d3).abs().max().item())
    diff_d3_mean = float((sub_d3 - ref_d3).abs().mean().item())
    print(
        f"[PASS] D3-CellReuse 5Hz[0::4] vs 1.25Hz chunk parity: "
        f"mean_abs={diff_d3_mean:.6e}, max_abs={diff_d3_max:.6e}, len={ln}->{exp_m}"
    )
    assert diff_d3_mean < 5e-3 and diff_d3_max < 5e-2, f"D3 parity diff too large: mean={diff_d3_mean}, max={diff_d3_max}"
    del d3_enc

    # 3. Check D4.3-Unified parity at t = 4m
    d43_enc = load_frozen_d2_encoder(MODEL_SPECS["d43_unified"]["encoder_ckpt"], device=device)
    ref_d43 = d43_enc.encode_s4_episode_to_chunks(ep_s4, batch_chunks=128, use_bf16=True)
    dense_d43 = encode_s4_episode_to_5hz(d43_enc, "d2", ep_s4, batch_windows=256, use_bf16=True)
    assert dense_d43.shape == (ln, 32, 768)
    sub_d43 = dense_d43[0::4]
    assert sub_d43.shape == ref_d43.shape
    diff_d43_max = float((sub_d43 - ref_d43).abs().max().item())
    diff_d43_mean = float((sub_d43 - ref_d43).abs().mean().item())
    print(
        f"[PASS] D4.3-Unified 5Hz[0::4] vs 1.25Hz chunk parity: "
        f"mean_abs={diff_d43_mean:.6e}, max_abs={diff_d43_max:.6e}, len={ln}->{exp_m}"
    )
    assert diff_d43_mean < 5e-3 and diff_d43_max < 5e-2, f"D4.3 parity diff too large: mean={diff_d43_mean}, max={diff_d43_max}"
    del d43_enc
    if device.type == "cuda":
        torch.cuda.empty_cache()


def test_dual_stream_policy(device: torch.device) -> None:
    norm = ActionNormalizer(scale=torch.ones(10, dtype=torch.float32), offset=torch.zeros(10, dtype=torch.float32))
    pol = Q4RawS4DualStreamPolicy(action_normalizer=norm).to(device)
    ps = pol.parameter_summary()
    print(f"[PASS] Q4RawS4DualStreamPolicy params={ps['total_trainable']:,} (breakdown={ps})")
    assert ps["total_trainable"] == 37_701_099, f"Unexpected param count {ps['total_trainable']}"

    pol.eval()
    B, L = 2, 12
    obs = torch.randn(B, 2, 2, 16, 768, device=device)
    demo = torch.randn(B, L, 32, 1152, device=device)
    mask = torch.zeros(B, L, dtype=torch.bool, device=device)
    mask[1, 9:] = True
    act = torch.randn(B, 16, 10, device=device)
    z0 = torch.randn(B, 16, 10, device=device)

    out_loss = pol.compute_loss(obs_4x4=obs, precomputed_demo_768=demo, chunk_pad_mask=mask, actions_10d=act)
    assert torch.isfinite(out_loss["loss"]).item()

    with torch.inference_mode():
        p1 = pol.predict_action(obs, precomputed_demo_768=demo, chunk_pad_mask=mask, init_noise=z0)
        pre = pol.project_demo_tokens(demo, chunk_pad_mask=mask)
        p2 = pol.predict_action(obs, precomputed_demo=pre, chunk_pad_mask=mask, init_noise=z0)
    diff = float((p1["action_10d"] - p2["action_10d"]).abs().max().item())
    print(f"[PASS] Q4RawS4DualStreamPolicy precomputed parity: max_abs={diff:.6e}")
    assert diff < 1e-5, f"Precomputed parity failed: {diff}"

    # Save & reload check
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ckpt.pt"
        torch.save(
            {
                "config": {"latent_slots": 32, "reader_dim": 384},
                "action_normalizer": {"scale": norm.scale.tolist(), "offset": norm.offset.tolist()},
                "policy_state_dict": pol.state_dict(),
            },
            p,
        )
        pol2, _ = load_dense_5hz_policy_from_ckpt("enc_5hz_rawctx", p, device=device)
        with torch.inference_mode():
            p3 = pol2.predict_action(obs, precomputed_demo_768=demo, chunk_pad_mask=mask, init_noise=z0)
        diff_rl = float((p1["action_10d"] - p3["action_10d"]).abs().max().item())
        print(f"[PASS] Q4RawS4DualStreamPolicy reload parity: max_abs={diff_rl:.6e}")
        assert diff_rl < 1e-6


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[TestDense5Hz] Running on {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'})")
    test_5hz_chunk_parity(device)
    test_dual_stream_policy(device)
    print("[TestDense5Hz] ALL PASSED")


if __name__ == "__main__":
    main()
