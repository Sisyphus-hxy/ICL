#!/usr/bin/env python3
"""Unit & Contract Tests for Native-5Hz Behavior Encoders (`exp_d/d5_2/native5hz/tests/test_native5hz.py`)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d5_2.native5hz.model import (
    Native5HzBehaviorModel,
    Native5HzSpatialBehaviorEncoder,
    load_frozen_native5hz_encoder,
)
from exp_d.d5_2.native5hz.pretrain import _save_native5hz_encoder_ema


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[TestNative5Hz] Running on {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'})")

    # 1. Encoder shape & temporal aggregation contract
    enc = Native5HzSpatialBehaviorEncoder().to(device).eval()
    x = torch.randn(4, 4, 2, 16, 768, device=device)
    bf = enc.forward_frames(x)
    bc = enc(x)
    assert bf.shape == (4, 4, 32, 768), f"Bad bf shape: {bf.shape}"
    assert bc.shape == (4, 32, 768), f"Bad bc shape: {bc.shape}"
    assert (bf.mean(dim=1) - bc).abs().max().item() < 1e-5

    # L=1 static context compatibility
    bc1 = enc(x[:, :1])
    assert bc1.shape == (4, 32, 768)
    print(f"[PASS] Native5HzSpatialBehaviorEncoder shapes & L=1 compat (params={sum(p.numel() for p in enc.parameters()):,})")

    # 2. Full Native5HzBehaviorModel forward & backward (both LAM and CellReuse) + FrameDynAuxHead independence
    for active_cell in (False, True):
        model = Native5HzBehaviorModel(active_cell_reuse=active_cell).to(device)
        model.freeze_anchor_from_encoder(model.local_encoder.state_dict())

        # Verify FrameDynAuxHead has zero cross-frame leakage
        z_test = torch.randn(2, 4, 32, 384, device=device)
        z_pert = z_test.clone()
        z_pert[:, 1:] += 10.0
        o1 = model.frame_dyn_head(z_test)
        o2 = model.frame_dyn_head(z_pert)
        assert (o1[:, 0] - o2[:, 0]).abs().max().item() == 0.0, "FrameDynAuxHead leaked across frames!"

        B = 8
        cc = torch.randn(B, 4, 2, 16, 768, device=device)
        cf = torch.randn(B, 4, 2, 16, 768, device=device)
        cn = torch.randn(B, 4, 2, 16, 768, device=device)
        ep = torch.arange(B, device=device)
        out = model(
            clip_curr=cc, pad_curr=None,
            clip_fut=cf, pad_fut=None,
            clip_neg=cn, pad_neg=None,
            ep_local=ep, task_local_diag=ep % 2,
            w_lam=1.0, w_reuse=(1.0 if active_cell else 0.0),
            reuse_active=active_cell, reuse_self_weight=0.0,
            w_anchor=(0.5 if active_cell else 0.0), w_reg=0.05, w_frame_dyn=0.25,
        )
        assert torch.isfinite(out["total_loss"]).item()
        out["total_loss"].backward()
        print(
            f"[PASS] Native5HzBehaviorModel(active_cell={active_cell}) fwd+bwd "
            f"loss={out['total_loss'].item():.4f} fdyn={out['raw_fdyn'].item():.4f}"
        )

        # 3. Export checkpoint discards frame_dyn_head & non-overlapping export matches arbitrary L_s4
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "encoder_ema.pt"
            cfg = {"active_cell_reuse": active_cell, "top_k_active_cells": 8}
            _save_native5hz_encoder_ema(model, cfg, 100, {}, ckpt)
            pl = torch.load(ckpt, map_location="cpu", weights_only=False)
            assert not any("frame_dyn" in k for k in pl.keys())
            assert not any("frame_dyn" in k for k in pl["encoder_state_dict"].keys())

            f_enc, _ = load_frozen_native5hz_encoder(ckpt, device=device)
            for L_s4 in (23, 46, 55, 64):
                ep_s4 = torch.randn(L_s4, 2, 16, 768, dtype=torch.float16)
                out_5hz = f_enc.encode_s4_episode_to_5hz(ep_s4)
                assert out_5hz.shape == (L_s4, 32, 768), f"Bad export shape for L={L_s4}: {out_5hz.shape}"
                assert torch.isfinite(out_5hz).all().item()
        print(f"[PASS] Export discards aux head & non-overlapping L_s4 parity (active_cell={active_cell})")

    print("[TestNative5Hz] ALL PASSED")


if __name__ == "__main__":
    main()
