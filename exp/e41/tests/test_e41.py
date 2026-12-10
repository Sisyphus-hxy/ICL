#!/usr/bin/env python3
"""Unit tests verifying all E41 Task-Constrained Cross-Demo Reuse invariants."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO_EXP = Path(__file__).resolve().parent.parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e37.model import module_sha256
from e41 import CLIPS_PER_TASK, GLOBAL_BATCH_SIZE, STATIC_ALPHA, TASKS_PER_BATCH, TOP_K_DONORS
from e41.model import E41BehaviorModel


def _make_synthetic_batch(B: int = 32, M: int = 16, device: torch.device = torch.device("cpu")):
    # 2 tasks x 16 distinct episodes each -> 15 same-task cross-ep donors per query (>= K=8)
    assert B == 2 * M
    task_ids = torch.cat([torch.full((M,), 10, dtype=torch.long), torch.full((M,), 20, dtype=torch.long)]).to(device)
    ep_ids = torch.arange(B, dtype=torch.long, device=device)
    ds_ids = torch.zeros(B, dtype=torch.long, device=device)
    g = torch.Generator(device=device).manual_seed(1234)
    clip_curr = torch.randn((B, 16, 2, 768), generator=g, device=device) * 0.2
    clip_fut = torch.randn((B, 16, 2, 768), generator=g, device=device) * 0.2
    clip_neg = torch.randn((B, 16, 2, 768), generator=g, device=device) * 0.2
    pad = torch.zeros((B, 16), dtype=torch.bool, device=device)
    return {
        "clip_curr": clip_curr,
        "pad_curr": pad,
        "clip_fut": clip_fut,
        "pad_fut": pad,
        "clip_neg": clip_neg,
        "pad_neg": pad,
        "ep_ids": ep_ids,
        "task_ids": task_ids,
        "ds_ids": ds_ids,
    }


def test_group_masks_and_exact_k() -> None:
    torch.manual_seed(42)
    B, M = 32, 16
    b = _make_synthetic_batch(B=B, M=M)
    z = torch.randn((B, 1536))
    ep = b["ep_ids"]
    tid = b["task_ids"]
    same_ep = ep[:, None] == ep[None, :]
    cross_task = tid[:, None] != tid[None, :]

    for mode in ("global_router", "group_router", "group_cos", "group_random"):
        model = E41BehaviorModel(reuse_mode=mode, top_k_donors=TOP_K_DONORS)
        W, W_st, valid, l_bal, top1 = model.compute_e41_relation_weights(
            z, z, ep, ep, tid, tid, strict_min_donors=True
        )
        # 1. Row sums = 1
        assert torch.allclose(W.sum(dim=-1), torch.ones(B), atol=1e-5), f"{mode}: W row sum != 1"
        assert torch.allclose(W_st.sum(dim=-1), torch.ones(B), atol=1e-5), f"{mode}: W_st row sum != 1"
        # 2. Exact K nonzero donors per query
        nnz = (W > 0).sum(dim=-1)
        assert bool((nnz == TOP_K_DONORS).all().item()), f"{mode}: nnz={nnz.tolist()} != {TOP_K_DONORS}"
        # 3. Zero same-episode weight
        assert float(W[same_ep].max().item()) == 0.0, f"{mode}: same-ep weight > 0!"
        assert bool((ep[top1] != ep).all().item()), f"{mode}: top1 selected same episode!"
        # 4. Strict zero cross-task weight for group modes
        if mode.startswith("group_"):
            assert float(W[cross_task].max().item()) == 0.0, f"{mode}: cross-task weight > 0!"
            assert bool((tid[top1] == tid).all().item()), f"{mode}: top1 crossed task boundary!"
        else:
            # Global router is allowed to attend across tasks
            assert bool((valid == (~same_ep)).all().item())
        # 5. Finite l_bal
        assert torch.isfinite(l_bal), f"{mode}: non-finite l_bal"
        # 6. Exact uniform 1/K weights for group_random
        if mode == "group_random":
            nz_vals = W[W > 0]
            assert torch.allclose(nz_vals, torch.full_like(nz_vals, 1.0 / TOP_K_DONORS), atol=1e-6)
    print("PASS: test_group_masks_and_exact_k")


def test_no_silent_fallback() -> None:
    B = 16
    z = torch.randn((B, 1536))
    ep = torch.arange(B, dtype=torch.long)
    # Give query 0 a unique task with ZERO same-task donors!
    tid = torch.ones(B, dtype=torch.long)
    tid[0] = 999
    for mode in ("group_router", "group_cos", "group_random"):
        model = E41BehaviorModel(reuse_mode=mode, top_k_donors=TOP_K_DONORS)
        raised = False
        try:
            model.compute_e41_relation_weights(z, z, ep, ep, tid, tid, strict_min_donors=True)
        except AssertionError:
            raised = True
        assert raised, f"{mode}: failed to reject missing-donor task (silent fallback risk!)"

    # Also test task with only 5 cross-ep donors (< K=8) -> MUST reject during training!
    tid2 = torch.cat([torch.full((6,), 1, dtype=torch.long), torch.full((10,), 2, dtype=torch.long)])
    model = E41BehaviorModel(reuse_mode="group_router", top_k_donors=TOP_K_DONORS)
    raised2 = False
    try:
        model.compute_e41_relation_weights(z, z, ep, ep, tid2, tid2, strict_min_donors=True)
    except AssertionError:
        raised2 = True
    assert raised2, "group_router failed to reject task with < K valid donors!"
    print("PASS: test_no_silent_fallback")


def test_cov2_balanced_episodes() -> None:
    """Verify 2-episode train_cov2 task sampled as 8+8 clips yields exactly 8 cross-ep donors per clip."""
    M = 16
    z = torch.randn((M, 1536))
    tid = torch.full((M,), 1042, dtype=torch.long)
    ep = torch.cat([torch.full((8,), 2000010, dtype=torch.long), torch.full((8,), 2000011, dtype=torch.long)])
    for mode in ("group_router", "group_cos", "group_random"):
        model = E41BehaviorModel(reuse_mode=mode, top_k_donors=TOP_K_DONORS)
        W, _, valid, _, top1 = model.compute_e41_relation_weights(
            z, z, ep, ep, tid, tid, strict_min_donors=True
        )
        assert bool((valid.sum(dim=-1) == 8).all().item())
        assert bool(((W > 0).sum(dim=-1) == 8).all().item())
        assert bool((ep[top1] != ep).all().item())
    print("PASS: test_cov2_balanced_episodes")


def test_forward_backward_anchor_frozen_and_e38b_fidelity() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    b = _make_synthetic_batch(B=32, M=16, device=dev)
    for mode in ("none", "global_router", "group_random", "group_router", "group_cos"):
        model = E41BehaviorModel(reuse_mode=mode, top_k_donors=TOP_K_DONORS).to(dev)
        assert model.dynamic_input is False
        assert model.dynamic_target is True
        assert abs(model.static_alpha - STATIC_ALPHA) < 1e-6
        sha_before = module_sha256(model.anchor_encoder)

        # Metric loss MUST raise if enabled
        met_blocked = False
        try:
            model(
                clip_curr=b["clip_curr"], pad_curr=b["pad_curr"],
                clip_fut=b["clip_fut"], pad_fut=b["pad_fut"],
                clip_neg=b["clip_neg"], pad_neg=b["pad_neg"],
                ep_local=b["ep_ids"], task_local=b["task_ids"], ds_local=b["ds_ids"],
                w_lam=0.1, w_reuse=1.0, reuse_active=(mode != "none"), reuse_self_weight=0.0,
                w_anchor=0.25, w_reg=0.05, w_metric=0.1, metric_active=True,
            )
        except AssertionError:
            met_blocked = True
        assert met_blocked, f"{mode}: Metric loss was not blocked!"

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        opt.zero_grad()
        out = model(
            clip_curr=b["clip_curr"], pad_curr=b["pad_curr"],
            clip_fut=b["clip_fut"], pad_fut=b["pad_fut"],
            clip_neg=b["clip_neg"], pad_neg=b["pad_neg"],
            ep_local=b["ep_ids"], task_local=b["task_ids"], ds_local=b["ds_ids"],
            w_lam=(1.0 if mode == "none" else 0.1),
            w_reuse=(0.0 if mode == "none" else 1.0),
            reuse_active=(mode != "none"),
            reuse_self_weight=0.0,
            w_anchor=(0.0 if mode == "none" else 0.25),
            w_reg=(0.0 if mode == "none" else 0.05),
            w_metric=0.0,
            metric_active=False,
        )
        assert torch.isfinite(out["total_loss"]), f"{mode}: non-finite total_loss"
        if mode == "none":
            assert float(out["raw_reu"].item()) == 0.0
        else:
            assert float(out["raw_reu"].item()) > 0.0
            assert abs(float(out["reu_stats"]["eff_donors_k"].item()) - TOP_K_DONORS) < 1e-4
            if mode.startswith("group_"):
                assert abs(float(out["reu_stats"]["same_task_w_frac"].item()) - 1.0) < 1e-5
                assert abs(float(out["reu_stats"]["same_task_top1_frac"].item()) - 1.0) < 1e-5
        out["total_loss"].backward()
        # Verify local_encoder receives nonzero grad in all 5 arms
        enc_grad = sum(
            float(p.grad.abs().sum().item())
            for p in model.local_encoder.parameters()
            if p.grad is not None
        )
        assert enc_grad > 0.0, f"{mode}: local_encoder got zero gradient!"
        # Verify anchor_encoder receives ZERO grad
        for p in model.anchor_encoder.parameters():
            assert p.grad is None, f"{mode}: anchor_encoder received gradient!"
        opt.step()
        sha_after = module_sha256(model.anchor_encoder)
        assert sha_before == sha_after, f"{mode}: anchor_encoder mutated!"
    print("PASS: test_forward_backward_anchor_frozen_and_e38b_fidelity")


if __name__ == "__main__":
    test_group_masks_and_exact_k()
    test_no_silent_fallback()
    test_cov2_balanced_episodes()
    test_forward_backward_anchor_frozen_and_e38b_fidelity()
    print("ALL E41 UNIT TESTS PASSED!")
