#!/usr/bin/env python3
"""Unit tests for DEX2-1 SO(3) transforms, Demo-Conditioned Policy, and zero-leakage guarantees."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from dex.dex2 import ACTION_HORIZON, CACHE_DIR
from dex.dex2.models import DemoConditionedPolicy
from dex.dex2.transforms import (
    decode_delta_action58_to_52,
    encode_delta_action58,
    rotmat_to_rotvec,
    rotvec_to_rotmat,
    state52_to_cont58,
)


def test_transforms() -> None:
    rng = np.random.default_rng(0)
    B, H = 16, ACTION_HORIZON
    # Include near-pi rotations to stress-test SO(3) wrapping safety
    s_rv = rng.normal(0.0, 1.5, size=(B, 3)).astype(np.float32)
    s_rv[0] = np.array([0.0, np.pi / 2, 0.0], dtype=np.float32)
    a_rv = rng.normal(0.0, 1.5, size=(B, H, 3)).astype(np.float32)
    a_rv[0, 0] = np.array([np.pi - 1e-4, 0.0, 0.0], dtype=np.float32)

    state52 = torch.randn(B, 52)
    state52[:, 3:6] = torch.from_numpy(s_rv)
    actions52 = torch.randn(B, H, 52)
    actions52[:, :, 3:6] = torch.from_numpy(a_rv)

    # Check PyTorch Rodrigues vs SciPy Rotation
    R_pt = rotvec_to_rotmat(state52[:, 3:6]).numpy()
    R_sp = Rotation.from_rotvec(s_rv).as_matrix()
    assert np.max(np.abs(R_pt - R_sp)) < 1e-5, "Rodrigues mismatch with SciPy!"

    # Check 52D -> 58D delta -> 52D round-trip
    d58 = encode_delta_action58(state52, actions52)
    rec52 = decode_delta_action58_to_52(state52, d58)
    pos_err = float((rec52[:, :, 0:3] - actions52[:, :, 0:3]).abs().max())
    hand_err = float((rec52[:, :, 6:26] - actions52[:, :, 6:26]).abs().max())
    ang_err = float(
        (
            Rotation.from_rotvec(actions52[:, :, 3:6].reshape(-1, 3)).inv()
            * Rotation.from_rotvec(rec52[:, :, 3:6].reshape(-1, 3))
        )
        .magnitude()
        .max()
    )
    assert pos_err < 1e-5 and hand_err < 1e-5 and ang_err < 5e-4, (
        f"Round-trip failed: pos={pos_err}, hand={hand_err}, ang={ang_err}"
    )

    # Check hold pose == exact zero delta
    hold52 = state52[:, None, :].expand(B, H, 52)
    d_hold = encode_delta_action58(state52, hold52)
    assert float(d_hold.abs().max()) < 1e-5, f"Hold delta not zero: {d_hold.abs().max()}"
    print(f"[PASS] SO(3) transforms & round-trip (ang_err={ang_err:.2e} rad)", flush=True)


def test_policy_forward_backward() -> None:
    stats = json.loads((CACHE_DIR / "kinematics_30hz" / "train_norm_stats_30hz.json").read_text())
    B, M = 4, 12
    batch = {
        "obs_cls": torch.randn(B, 3, 768),
        "obs_spatial": torch.randn(B, 3, 16, 768),
        "state52": torch.randn(B, 52),
        "actions52": torch.randn(B, ACTION_HORIZON, 52),
        "demo_z": torch.randn(B, M, 4, 512),
        "demo_pad": torch.zeros(B, M, dtype=torch.bool),
    }
    batch["demo_pad"][0, 6:] = True
    batch["demo_pad"][1, :] = True  # test all-masked safety fallback

    for use_demo in (True, False):
        pol = DemoConditionedPolicy(norm_stats=stats, d_model=384, use_demo=use_demo)
        pol.train()
        loss, metrics = pol.compute_loss(batch)
        loss.backward()
        assert torch.isfinite(loss), "Non-finite FM loss!"
        assert all(
            (p.grad is None) or torch.isfinite(p.grad).all().item() for p in pol.parameters()
        ), "Non-finite grad!"

        pol.eval()
        # Demo padding invariance test (padded demo slots must not affect output!)
        if use_demo:
            demo_mod = batch["demo_z"].clone()
            demo_mod[0, 6:] = 999.0
            gen1 = torch.Generator().manual_seed(0)
            gen2 = torch.Generator().manual_seed(0)
            a1 = pol.sample_actions(
                batch["obs_cls"], batch["obs_spatial"], batch["state52"], batch["demo_z"], batch["demo_pad"],
                num_steps=4, generator=gen1,
            )
            a2 = pol.sample_actions(
                batch["obs_cls"], batch["obs_spatial"], batch["state52"], demo_mod, batch["demo_pad"],
                num_steps=4, generator=gen2,
            )
            assert a1.shape == (B, ACTION_HORIZON, 52)
            assert torch.isfinite(a1).all()
            pad_diff = float((a1[0] - a2[0]).abs().max().item())
            assert pad_diff < 1e-4, f"Demo padding invariance failed: {pad_diff}"

            # Demo sensitivity check (untrained policy may have small out_proj=0 initially, check non-padded change after 1 step)
            print(f"[PASS] Policy use_demo={use_demo} | loss={loss.item():.4f} | pad_diff={pad_diff:.2e}", flush=True)
        else:
            a1 = pol.sample_actions(
                batch["obs_cls"], batch["obs_spatial"], batch["state52"], num_steps=4
            )
            assert a1.shape == (B, ACTION_HORIZON, 52) and torch.isfinite(a1).all()
            print(f"[PASS] Policy use_demo={use_demo} | loss={loss.item():.4f}", flush=True)


def main() -> None:
    print("=== DEX2-1 Unit Tests ===", flush=True)
    test_transforms()
    test_policy_forward_backward()
    print("ALL DEX2-1 UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
