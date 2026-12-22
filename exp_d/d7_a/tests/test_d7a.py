#!/usr/bin/env python3
"""Unit tests & GPU 2 speed/VRAM verification for D7.A (`exp_d/d7_a/`)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import seed_everything
from exp_d.d2 import CHUNK_FRAMES_S4, DINO_DIM, NUM_CAMERAS, NUM_PATCHES_4X4, PRETRAIN_LR, PRETRAIN_WEIGHT_DECAY
from exp_d.d2.model import D2SpatialBehaviorEncoder, module_sha256
from exp_d.d3 import D2_STAGE1_CKPT
from exp_d.d7_a.model import (
    D7ABehaviorModel,
    D7AFrozenBehaviorEncoder,
    D7ASpatialBehaviorEncoder,
    apply_masked_history,
    build_history_window_indices_np,
    build_history_window_indices_torch,
)
from exp_d.d7_a.pretrain import load_d2_stage1_into_d7a


def test_history_indices_and_causality() -> None:
    starts = np.array([0, 1, 3, 4, 7, 8, 15], dtype=np.int64)
    lens = np.array([20, 20, 20, 20, 20, 20, 18], dtype=np.int64)

    for W in (1, 2):
        safe_np, pad_np = build_history_window_indices_np(starts, lens, history_chunks=W)
        safe_pt, pad_pt = build_history_window_indices_torch(
            torch.from_numpy(starts), torch.from_numpy(lens), history_chunks=W
        )
        assert np.array_equal(safe_np, safe_pt.numpy())
        assert np.array_equal(pad_np, pad_pt.numpy())
        L = 4 * (W + 1)
        assert safe_np.shape == (len(starts), L)
        # Current 4 frames NEVER padded and match [k, k+1, k+2, k+3] clamped to ln-1
        assert not pad_np[:, -4:].any()
        for b in range(len(starts)):
            k, ln = int(starts[b]), int(lens[b])
            expected_curr = [min(k + f, ln - 1) for f in range(4)]
            assert safe_np[b, -4:].tolist() == expected_curr
            # History frames strictly < k (no future frame leakage, no cross-episode!)
            for h_pos in range(4 * W):
                raw = k - 4 * W + h_pos
                if raw < 0:
                    assert pad_np[b, h_pos] is np.bool_(True)
                    assert safe_np[b, h_pos] == 0
                else:
                    assert pad_np[b, h_pos] is np.bool_(False)
                    assert safe_np[b, h_pos] == raw
                    assert raw < k
    print("[PASS] test_history_indices_and_causality")


def test_stage1_masked_parity_and_pad_invariance(device: torch.device) -> None:
    pl = torch.load(D2_STAGE1_CKPT, map_location="cpu", weights_only=False)
    d2_enc = D2SpatialBehaviorEncoder(dropout=0.0).to(device).eval()
    d2_sd = {k[len("local_encoder."):]: v for k, v in pl["model"].items() if k.startswith("local_encoder.")}
    d2_enc.load_state_dict(d2_sd, strict=True)

    torch.manual_seed(123)
    B = 8
    curr_4 = torch.randn(B, 4, 2, 16, 768, device=device)
    with torch.no_grad():
        y_d2 = d2_enc(curr_4)

    for W in (1, 2):
        enc_w = D7ASpatialBehaviorEncoder(history_chunks=W, dropout=0.0).to(device).eval()
        # Load Stage-1 weights into enc_w (current 4 slots aligned to end)
        filtered = {k: v for k, v in d2_sd.items() if k != "temporal_pos_emb"}
        enc_w.load_state_dict(filtered, strict=False)
        with torch.no_grad():
            enc_w.temporal_pos_emb[:, -4:].copy_(d2_sd["temporal_pos_emb"].to(device))

            # 1. Exact parity when ALL history slots are masked out (even if filled with huge garbage!)
            hist_garbage = torch.randn(B, 4 * W, 2, 16, 768, device=device) * 1e4
            clip_full = torch.cat([hist_garbage, curr_4], dim=1)
            pad_all_hist = torch.zeros(B, 4 * (W + 1), device=device, dtype=torch.bool)
            pad_all_hist[:, : 4 * W] = True

            y_masked = enc_w(clip_full, clip_pad_mask=pad_all_hist)
            max_diff = float((y_masked - y_d2).abs().max().item())
            assert max_diff < 1e-4, f"W={W} masked-history parity mismatch: {max_diff}"

            # 2. Exact parity when passing L=4 directly (as in LAM temporal reversal)
            y_l4 = enc_w(curr_4, clip_pad_mask=None)
            max_diff_l4 = float((y_l4 - y_d2).abs().max().item())
            assert max_diff_l4 < 1e-4, f"W={W} L=4 parity mismatch: {max_diff_l4}"

            # 3. Zero sensitivity to padded slots in partial-history case
            pad_partial = torch.zeros(B, 4 * (W + 1), device=device, dtype=torch.bool)
            pad_partial[:4, : 4 * W - 2] = True
            clip_a = torch.randn(B, 4 * (W + 1), 2, 16, 768, device=device)
            clip_b = clip_a.clone()
            clip_b[pad_partial] = 9999.0
            ya = enc_w(clip_a, clip_pad_mask=pad_partial)
            yb = enc_w(clip_b, clip_pad_mask=pad_partial)
            diff_pad = float((ya - yb).abs().max().item())
            assert diff_pad == 0.0, f"W={W} padded slot leaked into output: {diff_pad}"

    print("[PASS] test_stage1_masked_parity_and_pad_invariance (W=1, W=2)")


def test_query_ctx_isolation_and_stage1_load(device: torch.device) -> None:
    for W in (1, 2):
        seed_everything(42)
        m = D7ABehaviorModel(history_chunks=W, init_seed=42).to(device)
        tp = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(tp, lr=PRETRAIN_LR, betas=(0.95, 0.999), weight_decay=PRETRAIN_WEIGHT_DECAY)
        sched = get_cosine_schedule_with_warmup(opt, 800, 16000)
        ema = EMAModel(tp, decay=0.999, foreach=True).to(device)

        start_step, lam_anc, sha = load_d2_stage1_into_d7a(m, tp, ema, opt, sched, D2_STAGE1_CKPT, device)
        assert start_step == 4000
        assert sha == "7da3f4dfc0de06bb", f"Unexpected E0 sha: {sha}"
        assert abs(float(m.target_y_rms.item()) - 0.725292) < 1e-4
        assert m.anchor_encoder.max_frames == 4
        assert m.local_encoder.max_frames == 4 * (W + 1)

        # Verify ctx_reuse depends ONLY on current chunk frame 0 (independent of history & frames 1..3!)
        B = 4
        L = 4 * (W + 1)
        cc1 = torch.randn(B, L, 2, 16, 768, device=device)
        cc2 = cc1.clone()
        cc2[:, :-4] = torch.randn_like(cc2[:, :-4]) * 50.0        # perturb all history
        cc2[:, -3:] = torch.randn_like(cc2[:, -3:]) * 50.0        # perturb current frames 1,2,3
        cf = torch.randn(B, L, 2, 16, 768, device=device)

        anc1 = m.encode_e38b_anchor_signals(cc1[:, -4:], None, cf[:, -4:], None)
        anc2 = m.encode_e38b_anchor_signals(cc2[:, -4:], None, cf[:, -4:], None)
        ctx_diff = float((anc1["ctx_reuse"] - anc2["ctx_reuse"]).abs().max().item())
        assert ctx_diff == 0.0, f"ctx_reuse leaked non-frame0 info: {ctx_diff}"

        # Verify D7AFrozenBehaviorEncoder.encode_s4_episode_to_chunks matches direct forward_chunks
        s4_ep = torch.randn(23, 2, 16, 768)  # 6 chunks (last chunk partial)
        frozen = D7AFrozenBehaviorEncoder(
            local_encoder=m.local_encoder,
            history_chunks=W,
            active_cell_reuse=True,
            anchor_encoder=m.anchor_encoder,
            target_y_rms=float(m.target_y_rms.item()),
        ).to(device).eval()
        out_ep = frozen.encode_s4_episode_to_chunks(s4_ep, batch_chunks=4)
        assert out_ep.shape == (6, 32, 768)
        assert not torch.isnan(out_ep).any()

        # Verify masked history gives different output on chunks m>=1 (with real history) and SAME output on m=0
        out_ep_m = frozen.encode_s4_episode_to_chunks(s4_ep, batch_chunks=4, mask_history=True)
        diff_m0 = float((out_ep[0] - out_ep_m[0]).abs().max().item())
        diff_m2 = float((out_ep[2] - out_ep_m[2]).abs().max().item())
        assert diff_m0 < 1e-5, f"Chunk m=0 has no history so real vs masked must match, got {diff_m0}"
        assert diff_m2 > 1e-3, f"Chunk m=2 should reflect history, got diff={diff_m2}"
        del m, opt, ema, frozen
        torch.cuda.empty_cache()

    print("[PASS] test_query_ctx_isolation_and_stage1_load (W=1, W=2)")


def benchmark_gpu2_full_step(device: torch.device) -> None:
    """Test full B=256 Stage-3 training step with cuDNN FlashAttention + simulated 50.0 GiB GPU pool."""
    # Reserve 50.0 GiB to mirror GPU-resident D2P4x4DataPool
    pool_dummy = torch.empty((int(50.0 * (1024 ** 3) // 2),), dtype=torch.float16, device=device)
    print(f"[Bench] Reserved 50.0 GiB dummy GPU pool (alloc={torch.cuda.memory_allocated(device)/1024**3:.2f} GiB)")

    for W in (1, 2):
        L = 4 * (W + 1)
        seed_everything(42)
        m = D7ABehaviorModel(history_chunks=W, init_seed=42).to(device)
        tp = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(tp, lr=PRETRAIN_LR, betas=(0.95, 0.999), weight_decay=PRETRAIN_WEIGHT_DECAY)
        sched = get_cosine_schedule_with_warmup(opt, 800, 16000)
        ema = EMAModel(tp, decay=0.999, foreach=True).to(device)
        load_d2_stage1_into_d7a(m, tp, ema, opt, sched, D2_STAGE1_CKPT, device)

        B = 256
        cc = torch.randn(B, L, 2, 16, 768, device=device, dtype=torch.float16)
        cf = torch.randn(B, L, 2, 16, 768, device=device, dtype=torch.float16)
        cn = torch.randn(B, L, 2, 16, 768, device=device, dtype=torch.float16)
        pc = torch.zeros(B, L, device=device, dtype=torch.bool)
        pc[:24, : 4 * W] = True
        pc[24:48, : max(1, 4 * W - 2)] = True
        pf = torch.zeros(B, L, device=device, dtype=torch.bool)
        pn = torch.zeros(B, L, device=device, dtype=torch.bool)
        pn[:16, : 4 * W] = True
        ep = torch.arange(B, device=device, dtype=torch.long)
        tid = torch.arange(B, device=device, dtype=torch.long) % 20

        torch.cuda.reset_peak_memory_stats(device)
        backends_tested = None
        for bname, b_list in [
            ("CUDNN+EFF", [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]),
        ]:
            try:
                with sdpa_kernel(b_list):
                    # Warmup 2 steps
                    for _ in range(2):
                        opt.zero_grad(set_to_none=True)
                        out = m(
                            clip_curr=cc, pad_curr=pc, clip_fut=cf, pad_fut=pf, clip_neg=cn, pad_neg=pn,
                            ep_local=ep, task_local_diag=tid,
                            w_lam=0.25, w_reuse=1.0, reuse_active=True, reuse_self_weight=0.0,
                            w_anchor=0.25, w_reg=0.05, use_ddp_gather=False,
                        )
                        loss = out["total_loss"]
                        assert torch.isfinite(loss), f"Non-finite loss: {loss}"
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(tp, 1.0)
                        opt.step()
                        ema.step(tp)
                        m.update_internal_ema(0.996)
                    torch.cuda.synchronize()
                    t0 = time.monotonic()
                    n_it = 8
                    for _ in range(n_it):
                        opt.zero_grad(set_to_none=True)
                        out = m(
                            clip_curr=cc, pad_curr=pc, clip_fut=cf, pad_fut=pf, clip_neg=cn, pad_neg=pn,
                            ep_local=ep, task_local_diag=tid,
                            w_lam=0.25, w_reuse=1.0, reuse_active=True, reuse_self_weight=0.0,
                            w_anchor=0.25, w_reg=0.05, use_ddp_gather=False,
                        )
                        out["total_loss"].backward()
                        torch.nn.utils.clip_grad_norm_(tp, 1.0)
                        opt.step()
                        ema.step(tp)
                        m.update_internal_ema(0.996)
                    torch.cuda.synchronize()
                    dt = (time.monotonic() - t0) / n_it
                    peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    est_min = 12000 * dt / 60.0
                    print(
                        f"[Bench W={W} L={L:2d} {bname:10s}] {1.0/dt:.2f} it/s ({dt*1000:.1f} ms/step) | "
                        f"peak={peak:.2f} GiB (incl 50G pool) | est 12K={est_min:.1f} min"
                    )
                    backends_tested = bname
                    break
            except Exception as e:
                print(f"[Bench W={W} {bname}] FAIL: {type(e).__name__}: {e}")
        assert backends_tested is not None, f"All SDPA backends failed for W={W}"
        del m, opt, ema, cc, cf, cn, pc, pf, pn
        torch.cuda.empty_cache()

    del pool_dummy
    torch.cuda.empty_cache()
    print("[PASS] benchmark_gpu2_full_step")


if __name__ == "__main__":
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Testing on {dev}: {torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'}")
    test_history_indices_and_causality()
    test_stage1_masked_parity_and_pad_invariance(dev)
    test_query_ctx_isolation_and_stage1_load(dev)
    if dev.type == "cuda":
        benchmark_gpu2_full_step(dev)
    print("ALL D7.A TESTS PASSED!")
