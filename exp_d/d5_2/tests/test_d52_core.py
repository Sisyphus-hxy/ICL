#!/usr/bin/env python3
"""Unit tests for D5.2 (`Q4RawS4Policy`, Event-Balanced Sampling, and H=12 Parity)."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.actions import ActionNormalizer
from exp_d.d2.policy import D2CompactPolicy
from exp_d.d5_2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    DINO_DIM,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
)
from exp_d.d5_2.event_bank import (
    EventBalancedBatchIterator,
    Q4RawS4S5Bank,
    classify_episode_starts,
    detect_gripper_events,
)
from exp_d.d5_2.policy import Q4RawS4Policy


def test_q4_raw_s4_policy_architecture_and_forward() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    norm = ActionNormalizer()
    d2_pol = D2CompactPolicy(action_normalizer=norm).to(device).eval()
    raw_pol = Q4RawS4Policy(action_normalizer=norm).to(device).eval()

    n_d2 = d2_pol.parameter_summary()["total_trainable"]
    n_raw = raw_pol.parameter_summary()["total_trainable"]
    assert n_d2 == 37_539_051, f"Unexpected D2 params: {n_d2}"
    assert n_raw == n_d2 + 4 * 384, f"Expected exact +1,536 subframe_pos_emb params, got {n_raw - n_d2}"
    assert raw_pol.reference_reader.num_query_tokens == 64, "Must strictly use Q4x4 (64 tokens), NOT 16x16!"

    B, L = 2, 60
    obs_4x4 = torch.randn(B, 2, 2, NUM_PATCHES_4X4, DINO_DIM, device=device)
    demo_768 = torch.randn(B, L, NUM_SPATIAL_TOKENS, DINO_DIM, device=device)
    pad_mask = torch.zeros(B, L, device=device, dtype=torch.bool)
    pad_mask[1, 45:] = True
    act = torch.randn(B, ACTION_HORIZON, ACTION_DIM_10D, device=device)

    with torch.no_grad():
        loss_out = raw_pol.compute_loss(
            obs_4x4=obs_4x4,
            precomputed_demo_768=demo_768,
            chunk_pad_mask=pad_mask,
            actions_10d=act,
            need_weights=True,
        )
        assert torch.isfinite(loss_out["loss"])
        assert loss_out["weights"].shape == (B, L)

        z0 = torch.randn(B, ACTION_HORIZON, ACTION_DIM_10D, device=device)
        pred = raw_pol.predict_action(
            obs_4x4=obs_4x4,
            precomputed_demo_768=demo_768,
            chunk_pad_mask=pad_mask,
            init_noise=z0,
            no_demo=False,
        )
        pred_nd = raw_pol.predict_action(
            obs_4x4=obs_4x4,
            precomputed_demo_768=demo_768,
            chunk_pad_mask=pad_mask,
            init_noise=z0,
            no_demo=True,
        )
        assert pred["action_10d"].shape == (B, ACTION_HORIZON, ACTION_DIM_10D)
        assert pred_nd["action_10d"].shape == (B, ACTION_HORIZON, ACTION_DIM_10D)

        # Verify project_demo_tokens path matches direct demo_768 path
        pre = raw_pol.project_demo_tokens(demo_768, chunk_pad_mask=pad_mask)
        pred_pre = raw_pol.predict_action(
            obs_4x4=obs_4x4,
            precomputed_demo=pre,
            chunk_pad_mask=pad_mask,
            init_noise=z0,
            no_demo=False,
        )
        max_diff = float((pred["action_10d"] - pred_pre["action_10d"]).abs().max().item())
        assert max_diff < 1e-5, f"precomputed_demo parity mismatch: {max_diff}"
    print(f"[PASS] test_q4_raw_s4_policy_architecture_and_forward (params={n_raw:,}, diff={max_diff:.2e})")


def test_gripper_event_detection_and_debouncing() -> None:
    # Synthetic trajectory with:
    #   - 2-frame glitch at t=20 (must be ignored!)
    #   - real grasp at t=60 (open -> closed)
    #   - 1-frame open glitch at t=90 (must be ignored!)
    #   - real release at t=150 (closed -> open)
    #   - second real grasp at t=210 and release at t=260
    g = np.full(300, -1.0, dtype=np.float32)
    g[20:22] = 1.0      # 2-frame glitch (< min_hold=4)
    g[60:150] = 1.0     # grasp @60, release @150
    g[90:91] = -1.0     # 1-frame open glitch
    g[210:260] = 1.0    # grasp @210, release @260

    grasps, releases = detect_gripper_events(g, min_hold=4, min_sep=12)
    assert grasps == [60, 210], f"Expected grasps [60, 210], got {grasps}"
    assert releases == [150, 260], f"Expected releases [150, 260], got {releases}"

    # Zero-event trajectory (all open)
    g0 = np.full(100, -1.0, dtype=np.float32)
    g0_gr, g0_rl = detect_gripper_events(g0)
    assert g0_gr == [] and g0_rl == []

    # Check window coverage ensures key action falls inside H=16 window and is pre-event heavy
    fs = np.arange(0, 299, 4, dtype=np.int32)
    info = classify_episode_starts(g, fs, pre_frames=16, post_frames=4)
    w0 = info["grasp_windows"][0]
    ts = fs[w0]
    assert np.all((ts >= 44) & (ts <= 64)), f"Unexpected window frames: {ts}"
    assert float(np.mean(ts <= 60)) >= 0.75, "Window must prioritize pre-event approach/alignment!"
    assert float(np.mean((ts <= 60) & (ts + 16 > 60))) >= 0.65, "Key action must fall inside H=16 window!"
    print(f"[PASS] test_gripper_event_detection_and_debouncing (w0_frames={ts.tolist()})")


def test_event_balanced_sampler_real_s5_bank() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = Q4RawS4S5Bank(benchmark="combination", device=device)
    eb = EventBalancedBatchIterator(bank)

    # Verify 1 full pass preserves EXACT episode & task multiset (0.0 drift!)
    eps, ks_out, demos, stats = eb.sample_epoch_schedule(pass_idx=0)
    assert Counter(eps.tolist()) == Counter(bank.train_episodes.tolist()), "Episode multiset drifted!"
    n = len(eps)
    u_frac = stats["pass_modes"].get("uniform", 0) / n
    g_frac = stats["pass_modes"].get("grasp", 0) / n
    r_frac = stats["pass_modes"].get("release", 0) / n
    assert abs(u_frac - 0.50) < 0.02, f"Uniform mode frac {u_frac}"
    assert abs(g_frac - 0.25) < 0.02, f"Grasp mode frac {g_frac}"
    assert abs(r_frac - 0.25) < 0.02, f"Release mode frac {r_frac}"

    # Verify batch iteration runs cleanly and shapes match
    for step, _p, batch in eb.iter_fixed_step_batches(total_steps=3, batch_size=32):
        assert batch["obs_4x4"].shape == (32, 2, 2, 16, 768)
        assert batch["actions_10d"].shape == (32, 16, 10)
        assert batch["precomputed_demo_768"].shape[0] == 32
        assert batch["precomputed_demo_768"].shape[2:] == (32, 768)
        assert batch["chunk_pad_mask"].shape == batch["precomputed_demo_768"].shape[:2]

    audit = eb.get_sampling_audit()
    assert audit["expected_eb_phase_frac"]["grasp_near"] > 0.28
    assert audit["expected_eb_phase_frac"]["release_near"] > 0.28
    print(
        f"[PASS] test_event_balanced_sampler_real_s5_bank "
        f"(modes: u={u_frac:.3f}, g={g_frac:.3f}, r={r_frac:.3f}; "
        f"eb_phases={audit['expected_eb_phase_frac']})"
    )


if __name__ == "__main__":
    test_q4_raw_s4_policy_architecture_and_forward()
    test_gripper_event_detection_and_debouncing()
    test_event_balanced_sampler_real_s5_bank()
    print("=== ALL D5.2 UNIT TESTS PASSED ===")
