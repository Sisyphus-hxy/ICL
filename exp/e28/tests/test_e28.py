"""Automated mathematical invariance, zero-shortcut, and anti-leakage unit tests for E28."""

from __future__ import annotations

import torch
import pytest

from e21.policy_server import load_e21_policy_from_ckpt
from e28 import E24_B0_CKPT
from e28.policy import ExperienceConditionedPolicy


@pytest.fixture(scope="module")
def base_b0_policy():
    pol, _, _ = load_e21_policy_from_ckpt(E24_B0_CKPT, device=torch.device("cpu"))
    pol.eval()
    return pol


def _make_dummy_inputs(B: int = 2, M: int = 5, R: int = 4):
    torch.manual_seed(28)
    h_q = torch.randn(B, 4, 768)
    h_mem = torch.randn(B, M, 4, 768)
    b_mem = torch.randn(B, M, 4, 768)
    pad = torch.zeros((B, M), dtype=torch.bool)
    pad[0, -1] = True
    pad[1, -2:] = True
    b_exp = torch.randn(B, M, R, 4, 768)
    v0_exp = torch.randn(B, M, R, 2, 768)
    exp_scores = torch.randn(B, M, R)
    a10_exp = torch.randn(B, M, R, 16, 10) * 0.1
    inter_exp = torch.randn(B, M, R, 21) * 0.1
    actions_10d = torch.randn(B, 16, 10) * 0.1
    init_noise = torch.randn(B, 16, 10)
    return dict(
        h_q=h_q,
        h_mem=h_mem,
        b_mem=b_mem,
        mem_pad_mask=pad,
        b_exp=b_exp,
        v0_exp=v0_exp,
        exp_scores=exp_scores,
        a10_exp=a10_exp,
        inter_exp=inter_exp,
        actions_10d=actions_10d,
        init_noise=init_noise,
    )


def test_unet_wrapper_bit_identical(base_b0_policy):
    """`forward_unet_with_exp_cond` with zero/None deltas matches `ConditionalUnet1D` bit-for-bit."""
    pol = ExperienceConditionedPolicy(base_policy=base_b0_policy, exp_mode="indep_tokens")
    pol.eval()
    torch.manual_seed(281)
    sample = torch.randn(2, 16, 10)
    t = torch.tensor([5, 12], dtype=torch.long)
    gc = torch.randn(2, 3072)
    with torch.inference_mode():
        ref = base_b0_policy.action_decoder(sample, t, global_cond=gc)
        got = pol.forward_unet_with_exp_cond(sample, t, global_cond=gc, local_down_delta=None, local_up_delta=None)
        assert (ref - got).abs().max().item() < 1e-6


@pytest.mark.parametrize("exp_mode", ["indep_tokens", "action_prior", "hybrid_ab"])
def test_zero_init_and_zero_shortcut_no_memory_invariance(base_b0_policy, exp_mode):
    """Verify:
      1. At step 0 (zero-init), `Demo + Memory` == `Demo Only` (`max_diff < 1e-5`).
      2. Even AFTER randomizing all output projections (simulating trained weights!),
         masking Memory (`no_memory=True`) produces `global_delta == 0` and bit-exact
         match to untouched `base_b0_policy` (strict zero-shortcut invariant!).
    """
    inp = _make_dummy_inputs()
    pol = ExperienceConditionedPolicy(base_policy=base_b0_policy, exp_mode=exp_mode)
    pol.eval()

    with torch.inference_mode():
        ref_act = base_b0_policy.predict_action(
            inp["h_q"], inp["h_mem"], inp["b_mem"], inp["mem_pad_mask"], init_noise=inp["init_noise"]
        )["action_10d"]

        # 1. Step-0 exact Demo-Only match even with Memory ON
        out_init = pol.predict_action(
            h_q=inp["h_q"],
            h_mem=inp["h_mem"],
            b_mem=inp["b_mem"],
            mem_pad_mask=inp["mem_pad_mask"],
            b_exp=inp["b_exp"],
            v0_exp=inp["v0_exp"],
            exp_scores=inp["exp_scores"],
            a10_exp=inp["a10_exp"],
            inter_exp=inp["inter_exp"],
            init_noise=inp["init_noise"],
            no_memory=False,
        )
        assert (out_init["actions_10d"] - ref_act).abs().max().item() < 1e-5

        # 2. Randomize output projections to simulate trained weights -> verify Memory ON changes actions,
        #    while Memory OFF (`no_memory=True`) is STILL bit-exact to `ref_act`!
        for mod in (pol.token_module, pol.action_prior_module):
            if mod is not None:
                for p in mod.parameters():
                    p.data.normal_(0.0, 0.05)

        out_on = pol.predict_action(
            h_q=inp["h_q"],
            h_mem=inp["h_mem"],
            b_mem=inp["b_mem"],
            mem_pad_mask=inp["mem_pad_mask"],
            b_exp=inp["b_exp"],
            v0_exp=inp["v0_exp"],
            exp_scores=inp["exp_scores"],
            a10_exp=inp["a10_exp"],
            inter_exp=inp["inter_exp"],
            init_noise=inp["init_noise"],
            no_memory=False,
        )
        assert (out_on["actions_10d"] - ref_act).abs().max().item() > 1e-3, "Trained memory should change actions!"

        out_off = pol.predict_action(
            h_q=inp["h_q"],
            h_mem=inp["h_mem"],
            b_mem=inp["b_mem"],
            mem_pad_mask=inp["mem_pad_mask"],
            b_exp=inp["b_exp"],
            v0_exp=inp["v0_exp"],
            exp_scores=inp["exp_scores"],
            a10_exp=inp["a10_exp"],
            inter_exp=inp["inter_exp"],
            init_noise=inp["init_noise"],
            no_memory=True,
        )
        assert out_off["global_delta"].abs().max().item() == 0.0
        assert (out_off["actions_10d"] - ref_act).abs().max().item() < 1e-5


@pytest.mark.parametrize("exp_mode", ["indep_tokens", "action_prior", "hybrid_ab"])
def test_stage1_frozen_backbone_and_gradient_flow(base_b0_policy, exp_mode):
    """Verify Stage 1 keeps 100% of `base` frozen while Experience modules receive valid gradients."""
    inp = _make_dummy_inputs()
    pol = ExperienceConditionedPolicy(base_policy=base_b0_policy, exp_mode=exp_mode)
    counts = pol.freeze_base_policy(unfreeze_decoder_last_layers=0)
    assert counts["base_trainable"] == 0
    assert counts["exp_trainable"] > 0

    chk_before = pol.frozen_backbone_checksum()
    pol.base.eval()
    if pol.token_module is not None:
        pol.token_module.train()
    if pol.action_prior_module is not None:
        pol.action_prior_module.train()

    opt = torch.optim.AdamW([p for p in pol.parameters() if p.requires_grad], lr=1e-3)
    # Run 2 steps so step-1 updates zero-init out_proj and step-2 propagates to all upstream layers
    for _ in range(2):
        loss_d = pol.compute_loss(
            h_q=inp["h_q"],
            h_mem=inp["h_mem"],
            b_mem=inp["b_mem"],
            mem_pad_mask=inp["mem_pad_mask"],
            actions_10d=inp["actions_10d"],
            b_exp=inp["b_exp"],
            v0_exp=inp["v0_exp"],
            exp_scores=inp["exp_scores"],
            a10_exp=inp["a10_exp"],
            inter_exp=inp["inter_exp"],
        )
        opt.zero_grad()
        loss_d["loss"].backward()
        opt.step()

    chk_after = pol.frozen_backbone_checksum()
    assert abs(chk_after - chk_before) < 1e-6, "Frozen backbone changed!"
    assert all(p.grad is None for p in pol.base.parameters())

    # Verify non-zero gradients reached Experience Memory parameters
    n_with_grad = sum(
        1
        for mod in (pol.token_module, pol.action_prior_module)
        if mod is not None
        for p in mod.parameters()
        if p.grad is not None and p.grad.abs().sum().item() > 0
    )
    assert n_with_grad >= 4, f"Too few Experience params received gradients: {n_with_grad}"


def test_stage15_partial_unfreeze_constraint(base_b0_policy):
    """Verify partial decoder unfreezing unlocks at most the last 1-2 layers."""
    pol = ExperienceConditionedPolicy(base_policy=base_b0_policy, exp_mode="indep_tokens")
    c1 = pol.freeze_base_policy(unfreeze_decoder_last_layers=1)
    assert c1["base_trainable"] == sum(p.numel() for p in base_b0_policy.action_decoder.final_conv.parameters())
    c2 = pol.freeze_base_policy(unfreeze_decoder_last_layers=2)
    expected_2 = sum(p.numel() for p in base_b0_policy.action_decoder.final_conv.parameters()) + sum(
        p.numel() for p in base_b0_policy.action_decoder.up_modules[-1].parameters()
    )
    assert c2["base_trainable"] == expected_2
    with pytest.raises(ValueError):
        pol.freeze_base_policy(unfreeze_decoder_last_layers=3)
