#!/usr/bin/env python3
"""Unit tests for D8.1 strict causality, DTW invariance, D3 fallback, param parity & gradient flow."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d3.model import D3BehaviorModel, D3CellReuseModule
from exp_d.d8_1.causal_context import (
    compute_all_causal_prefixes_fast,
    compute_causal_d42_context_for_prefix,
)
from exp_d.d8_1.context_matching import (
    compute_context_compat_dtw,
    compute_context_compat_rigid,
    symmetric_p0_dtw_gpu,
)
from exp_d.d8_1.model import D81BehaviorModel


def test_causal_boundary_fast_equivalence_and_zero_future_leakage() -> None:
    rng = np.random.default_rng(1234)
    for ep_i in range(8):
        L = int(rng.integers(25, 65))
        # Realistic smooth visual trajectory with sharp turning points
        base = rng.normal(0, 1, size=(1, 2, 16, 768)).astype(np.float32)
        vel = rng.normal(0, 0.25, size=(4, 2, 16, 768)).astype(np.float32)
        frames = [base[0].copy()]
        for t in range(1, L):
            stage = min(3, (4 * t) // L)
            frames.append(frames[-1] + vel[stage] + rng.normal(0, 0.03, size=(2, 16, 768)).astype(np.float32))
        ep = np.stack(frames, axis=0).astype(np.float32)

        fast = compute_all_causal_prefixes_fast(ep, device=torch.device("cpu"))

        # 1. Exact equivalence between fast all-prefix and naive prefix-by-prefix
        check_Ps = sorted(set([4, 8, 9, 12, 16, 20, L // 2, L - 1, L]))
        for P in check_Ps:
            if P < 1 or P > L:
                continue
            ref = compute_causal_d42_context_for_prefix(ep[:P])
            t_end = P - 1
            assert int(fast["a_clamp"][t_end]) == int(ref["a_clamp"]), (
                f"a_clamp mismatch ep={ep_i} P={P}: {fast['a_clamp'][t_end]} != {ref['a_clamp']}"
            )
            assert abs(float(fast["conf_clamp"][t_end]) - float(ref["conf_clamp"])) < 5e-3, (
                f"conf_clamp mismatch ep={ep_i} P={P}"
            )
            assert int(fast["a_vsplit"][t_end]) == int(ref["a_vsplit"]), (
                f"a_vsplit mismatch ep={ep_i} P={P}: {fast['a_vsplit'][t_end]} != {ref['a_vsplit']}"
            )

        # 2. Strict zero future leakage: corrupt ALL frames >= P with extreme Gaussian noise
        for P in [10, L // 2, L - 5]:
            if P < 5 or P >= L:
                continue
            ep_corrupt = ep.copy()
            ep_corrupt[P:] = rng.normal(0, 100.0, size=ep_corrupt[P:].shape).astype(np.float32)
            fast_c = compute_all_causal_prefixes_fast(ep_corrupt, device=torch.device("cpu"))
            assert np.array_equal(fast["a_clamp"][:P], fast_c["a_clamp"][:P]), f"LEAKAGE in a_clamp @P={P}!"
            assert np.array_equal(fast["conf_clamp"][:P], fast_c["conf_clamp"][:P]), f"LEAKAGE in conf_clamp @P={P}!"
            assert np.array_equal(fast["a_vsplit"][:P], fast_c["a_vsplit"][:P]), f"LEAKAGE in a_vsplit @P={P}!"
            assert np.array_equal(fast["conf_vsplit"][:P], fast_c["conf_vsplit"][:P]), f"LEAKAGE in conf_vsplit @P={P}!"
    print("[PASS] test_causal_boundary_fast_equivalence_and_zero_future_leakage")


def test_dtw_speed_warping_invariance_and_directionality() -> None:
    torch.manual_seed(7)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D = 64
    # Construct 4 distinct orthonormal basis motion steps
    Q, _ = torch.linalg.qr(torch.randn(D, 6))
    u = Q[:, :5].T  # (5, D)

    # Seq 0: [u0, u1, u2, u3, u4] (len 5)
    # Seq 1: 2x slower [u0, u0, u1, u1, u2, u2, u3, u3, u4, u4] (len 10)
    # Seq 2: non-uniform warp [u0, u0, u0, u0, u1, u2, u3, u4] (len 8, slow start fast end!)
    # Seq 3: time-reversed [u4, u3, u2, u1, u0] (len 5)
    T_max = 10
    seqs = torch.zeros((4, T_max, D), device=dev)
    seqs[0, :5] = u
    seqs[1, :10] = u.repeat_interleave(2, dim=0)
    seqs[2, :8] = torch.stack([u[0], u[0], u[0], u[0], u[1], u[2], u[3], u[4]], dim=0)
    seqs[3, :5] = torch.flip(u, dims=[0])
    lens = torch.tensor([5, 10, 8, 5], device=dev)

    flat = seqs.reshape(4 * T_max, D)
    sim = (flat @ flat.T).view(4, T_max, 4, T_max).permute(0, 2, 1, 3)
    cost = (1.0 - sim).clamp(0.0, 2.0)

    dtw_sim = symmetric_p0_dtw_gpu(cost, lens, start_slack=0)
    assert abs(float(dtw_sim[0, 0]) - 1.0) < 1e-5
    assert abs(float(dtw_sim[0, 1]) - 1.0) < 1e-5, f"2x speed warp failed: {dtw_sim[0, 1]}"
    assert abs(float(dtw_sim[0, 2]) - 1.0) < 1e-5, f"non-uniform warp failed: {dtw_sim[0, 2]}"
    assert float(dtw_sim[0, 3]) < 0.35, f"time-reversed should have low DTW sim, got {dtw_sim[0, 3]}"

    # Also verify rigid vs DTW on actual ctx_clips tensor with static background added!
    B = 4
    L_max = 12
    bg = torch.randn(1, 1, 2, 16, 768, device=dev) * 5.0  # Huge static background
    # Distinct dynamic trajectories
    step_d = torch.randn(5, 2, 16, 768, device=dev) * 0.5
    clips = torch.zeros(B, L_max, 2, 16, 768, device=dev)
    # Clip 0 (len 6): cumsum of step_d on top of bg_0
    bg0 = torch.randn(1, 2, 16, 768, device=dev) * 10.0
    bg1 = torch.randn(1, 2, 16, 768, device=dev) * 10.0  # Completely different static background!
    clips[0, 0] = bg0
    for t in range(5):
        clips[0, t + 1] = clips[0, t] + step_d[t]
    # Clip 1 (len 11): 2x slower execution of SAME dynamics on DIFFERENT static background!
    clips[1, 0] = bg1
    for t in range(10):
        clips[1, t + 1] = clips[1, t] + 0.5 * step_d[t // 2]
    # Clip 2 (len 9): non-uniform slow-start / fast-finish on DIFFERENT background!
    clips[2, 0] = -bg0
    plan = [0, 0, 0, 0, 1, 2, 3, 4]
    for t, pi in enumerate(plan):
        clips[2, t + 1] = clips[2, t] + step_d[pi]
    # Clip 3 (len 6): reversed dynamics
    clips[3, 0] = bg0
    for t in range(5):
        clips[3, t + 1] = clips[3, t] - step_d[4 - t]
    clens = torch.tensor([6, 11, 9, 6], device=dev)

    c_rigid, _ = compute_context_compat_rigid(clips, clens)
    c_dtw, _ = compute_context_compat_dtw(clips, clens, start_slack=0)
    # Static background must cancel completely, so Clip 0 vs Clip 1 & 2 have very high DTW sim
    assert float(c_dtw[0, 1]) > 0.90, f"Background-cancelled 2x DTW too low: {c_dtw[0, 1]}"
    assert float(c_dtw[0, 2]) > float(c_rigid[0, 2]) + 0.05, (
        f"DTW should beat rigid on non-uniform warp: dtw={c_dtw[0,2]:.4f} vs rigid={c_rigid[0,2]:.4f}"
    )
    assert float(c_dtw[0, 3]) < 0.0, f"Reversed dynamics should have negative sim: {c_dtw[0, 3]}"
    print(
        f"[PASS] test_dtw_speed_warping_invariance_and_directionality "
        f"(non-uniform warp: rigid={c_rigid[0,2]:.3f} -> dtw={c_dtw[0,2]:.3f}, rev={c_dtw[0,3]:.3f})"
    )


def test_model_param_parity_fallback_and_grad_flow() -> None:
    torch.manual_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_d3 = D3BehaviorModel(active_cell_reuse=True, struct_code=False, init_seed=42).to(dev)
    m_d81 = D81BehaviorModel(init_seed=42, shortlist_m=16, rerank_beta=0.55).to(dev)

    # 1. Exact parameter name, shape, and count parity (+0 trainable params vs D3-CellReuse!)
    p_d3 = [(n, tuple(p.shape)) for n, p in m_d3.named_parameters() if p.requires_grad]
    p_d81 = [(n, tuple(p.shape)) for n, p in m_d81.named_parameters() if p.requires_grad]
    assert p_d3 == p_d81, "Trainable parameter mismatch between D8.1 and D3-CellReuse!"
    assert sum(p.numel() for p in m_d81.local_encoder.parameters()) == 42_573_312
    assert sum(p.numel() for p in m_d81.parameters() if p.requires_grad) == 53_933_377
    assert m_d81.top_k_active_cells == 8
    assert abs(m_d81.bg_floor - 0.05) < 1e-9
    assert m_d81.reuse_module.top_k_donors == 16

    # Copy exact weights & freeze anchor E0
    m_d81.load_state_dict(m_d3.state_dict(), strict=True)
    m_d3.freeze_anchor_from_encoder(m_d3.local_encoder.state_dict())
    m_d81.freeze_anchor_from_encoder(m_d81.local_encoder.state_dict())

    # 2. Exact fallback equivalence when ctx_compat is None OR ctx_rel == 0
    B = 12
    clip_curr = torch.randn(B, 4, 2, 16, 768, device=dev)
    clip_fut = torch.randn(B, 4, 2, 16, 768, device=dev)
    clip_neg = torch.randn(B, 4, 2, 16, 768, device=dev)
    ep_ids = torch.arange(B, device=dev)

    m_d3.eval()
    m_d81.eval()
    with torch.no_grad():
        o_d3 = m_d3(
            clip_curr=clip_curr, pad_curr=None, clip_fut=clip_fut, pad_fut=None,
            clip_neg=clip_neg, pad_neg=None, ep_local=ep_ids,
            w_lam=0.0, w_reuse=1.0, reuse_active=True, reuse_self_weight=0.0, w_anchor=0.0, w_reg=0.0,
        )
        o_none = m_d81(
            clip_curr=clip_curr, pad_curr=None, clip_fut=clip_fut, pad_fut=None,
            clip_neg=clip_neg, pad_neg=None, ep_local=ep_ids,
            w_lam=0.0, w_reuse=1.0, reuse_active=True, reuse_self_weight=0.0, w_anchor=0.0, w_reg=0.0,
            ctx_compat=None, ctx_rel=None,
        )
        o_zero = m_d81(
            clip_curr=clip_curr, pad_curr=None, clip_fut=clip_fut, pad_fut=None,
            clip_neg=clip_neg, pad_neg=None, ep_local=ep_ids,
            w_lam=0.0, w_reuse=1.0, reuse_active=True, reuse_self_weight=0.0, w_anchor=0.0, w_reg=0.0,
            ctx_compat=torch.randn(B, B, device=dev), ctx_rel=torch.zeros(B, device=dev),
        )
        assert abs(float(o_d3["raw_reu"]) - float(o_none["raw_reu"])) < 1e-6
        assert abs(float(o_d3["raw_reu"]) - float(o_zero["raw_reu"])) < 1e-6

    # 3. Verify active context re-ranking changes donors AND preserves full gradient flow to encoder + router
    m_d81.train()
    m_d81.zero_grad(set_to_none=True)
    ctx_mat = torch.randn(B, B, device=dev)
    ctx_rel = torch.ones(B, device=dev)
    out = m_d81(
        clip_curr=clip_curr, pad_curr=None, clip_fut=clip_fut, pad_fut=None,
        clip_neg=clip_neg, pad_neg=None, ep_local=ep_ids,
        w_lam=0.0, w_reuse=1.0, reuse_active=True, reuse_self_weight=0.0, w_anchor=0.0, w_reg=0.0,
        ctx_compat=ctx_mat, ctx_rel=ctx_rel,
    )
    out["total_loss"].backward()

    enc_grad_norm = sum(float(p.grad.norm().item()) for p in m_d81.local_encoder.parameters() if p.grad is not None)
    q_grad_norm = sum(float(p.grad.norm().item()) for p in m_d81.reuse_module.q_proj.parameters() if p.grad is not None)
    k_grad_norm = sum(float(p.grad.norm().item()) for p in m_d81.reuse_module.k_proj.parameters() if p.grad is not None)
    assert enc_grad_norm > 0.0, "Zero gradient to local_encoder!"
    assert q_grad_norm > 0.0 and k_grad_norm > 0.0, "Zero gradient to Router q_proj/k_proj!"
    assert float(out["reu_stats"]["donor_change_top1_frac"]) > 0.0
    print(
        f"[PASS] test_model_param_parity_fallback_and_grad_flow "
        f"(enc_g={enc_grad_norm:.3f}, q_g={q_grad_norm:.3f}, k_g={k_grad_norm:.3f}, "
        f"top1_chg={float(out['reu_stats']['donor_change_top1_frac']):.2f})"
    )


def test_gpu_batch256_latency() -> None:
    import time
    if not torch.cuda.is_available():
        return
    dev = torch.device("cuda")
    B, L_max = 256, 12
    clips = torch.randn(B, L_max, 2, 16, 768, device=dev, dtype=torch.float16)
    clens = torch.randint(4, L_max + 1, (B,), device=dev)
    # Warmup
    compute_context_compat_rigid(clips, clens)
    compute_context_compat_dtw(clips, clens, start_slack=1)
    torch.cuda.synchronize()

    t0 = time.monotonic()
    for _ in range(10):
        compute_context_compat_rigid(clips, clens)
    torch.cuda.synchronize()
    ms_rigid = (time.monotonic() - t0) * 100.0

    t0 = time.monotonic()
    for _ in range(10):
        compute_context_compat_dtw(clips, clens, start_slack=1)
    torch.cuda.synchronize()
    ms_dtw = (time.monotonic() - t0) * 100.0
    print(f"[PASS] test_gpu_batch256_latency (B=256, L<=12): Arm A rigid={ms_rigid:.2f}ms, Arm B DTW(slack=1)={ms_dtw:.2f}ms")


if __name__ == "__main__":
    test_causal_boundary_fast_equivalence_and_zero_future_leakage()
    test_dtw_speed_warping_invariance_and_directionality()
    test_model_param_parity_fallback_and_grad_flow()
    test_gpu_batch256_latency()
    print("[ALL D8.1 CORE TESTS PASSED]")
