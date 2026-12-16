"""Unit tests for D4.2 core invariants (strict lock, zero grad leakage, stage target, process CF)."""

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

from exp_d.d2.model import module_sha256
from exp_d.d4_2.model import D42BehaviorModel
from exp_d.d4_2.stage_boundaries import compute_episode_stage_boundaries


def _make_dummy_batch(B: int = 8, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return {
        "clip_curr": torch.randn(B, 4, 2, 16, 768, generator=g),
        "clip_fut": torch.randn(B, 4, 2, 16, 768, generator=g),
        "clip_neg": torch.randn(B, 4, 2, 16, 768, generator=g),
        "clip_stage": torch.randn(B, 4, 2, 16, 768, generator=g),
        "stage_conf": torch.tensor([0.9, 0.8, 0.0, 0.7, 0.85, 0.6, 0.0, 0.95], dtype=torch.float32),
        "clip_bg_neg": torch.randn(B, 4, 2, 16, 768, generator=g),
        "clip_bg_neg_fut": torch.randn(B, 4, 2, 16, 768, generator=g),
        "bg_neg_valid": torch.tensor([True, True, False, True, True, True, True, False], dtype=torch.bool),
        "ep_ids": torch.arange(B, dtype=torch.long),
    }


def test_stage_boundary_detector_invariants():
    rng = np.random.default_rng(123)
    # Synthetic episode with 3 distinct velocity regimes (sharp turns at k=12 and k=26)
    L = 40
    feats = np.zeros((L, 2, 16, 768), dtype=np.float32)
    v1 = rng.standard_normal((2, 16, 768)).astype(np.float32)
    v2 = -v1 + 0.5 * rng.standard_normal((2, 16, 768)).astype(np.float32)
    v3 = -v2 + 0.5 * rng.standard_normal((2, 16, 768)).astype(np.float32)
    for k in range(1, L):
        v = v1 if k <= 12 else (v2 if k <= 26 else v3)
        scale = 0.1 if k in (12, 26) else 1.0
        feats[k] = feats[k - 1] + scale * v
    res = compute_episode_stage_boundaries(feats)
    bks = res["boundary_ks"]
    assert any(abs(b - 12) <= 2 for b in bks), f"Missed boundary near 12: {bks}"
    assert any(abs(b - 26) <= 2 for b in bks), f"Missed boundary near 26: {bks}"
    # Every valid stage target must start strictly beyond local k+4
    for k in range(L):
        if float(res["stage_conf"][k]) > 0.0:
            assert int(res["k_stage_start"][k]) >= k + 5, f"Stage target collapsed to <= t+16 at k={k}"


def test_d42_architecture_and_gradient_invariants():
    model = D42BehaviorModel(
        init_seed=42,
        rel_distill_enabled=True,
        stage_enabled=True,
        stage_bilinear_enabled=True,
        stage_horizon_cond=True,
        cf_enabled=True,
        cf_pos_min_u=-10.0,  # allow random dummy batch to produce valid triplets
        cf_compat_u_max=10.0,
        cf_compat_tgt_cos_max=1.0,
        cf_margin=2.0,
    )
    # Freeze anchor E0
    model.freeze_anchor_from_encoder(model.local_encoder.state_dict())
    model.sync_all_internal_ema()
    anchor_sha_before = module_sha256(model.anchor_encoder)

    # 1. Exact D2 encoder parameter lock
    enc_params_n = sum(p.numel() for p in model.local_encoder.parameters())
    assert enc_params_n == 42_573_312, f"Encoder param drift! {enc_params_n}"

    batch = _make_dummy_batch(B=8, seed=7)
    stage_dt = torch.linspace(0.4, 1.0, 8, dtype=torch.float32)
    enc_params = [p for p in model.local_encoder.parameters() if p.requires_grad]
    router_params = list(model.reuse_module.q_proj.parameters()) + list(model.reuse_module.k_proj.parameters())
    pred_params = list(model.reuse_module.forward_pred.parameters()) + list(model.stage_pred.parameters())

    out = model(
        clip_curr=batch["clip_curr"],
        pad_curr=None,
        clip_fut=batch["clip_fut"],
        pad_fut=None,
        clip_neg=batch["clip_neg"],
        pad_neg=None,
        ep_local=batch["ep_ids"],
        clip_stage=batch["clip_stage"],
        stage_conf=batch["stage_conf"],
        stage_dt=stage_dt,
        stage_u_beta=0.35,
        clip_bg_neg=batch["clip_bg_neg"],
        clip_bg_neg_fut=batch["clip_bg_neg_fut"],
        bg_neg_valid=batch["bg_neg_valid"],
        w_lam=0.1,
        w_reuse=1.0,
        w_stage=0.12,
        w_bilin=1.0,
        w_rel=0.03,
        w_cf=0.25,
        w_anchor=0.25,
        w_reg=0.05,
    )

    # 2. Bilinear predictor MUST have ZERO gradient into local_encoder
    g_bilin_enc = torch.autograd.grad(out["weighted_bilin"], enc_params, retain_graph=True, allow_unused=True)
    assert all(g is None or float(g.abs().max().item()) == 0.0 for g in g_bilin_enc), "Bilinear leaked grad into encoder!"

    # 3. L_stage MUST have non-zero finite grad into BOTH local_encoder AND router (q_proj/k_proj)
    g_stage_enc = torch.autograd.grad(out["weighted_stage"], enc_params, retain_graph=True, allow_unused=True)
    g_stage_rtr = torch.autograd.grad(out["weighted_stage"], router_params, retain_graph=True, allow_unused=True)
    assert any(g is not None and float(g.abs().max().item()) > 0.0 for g in g_stage_enc), "L_stage missing encoder grad!"
    assert any(g is not None and float(g.abs().max().item()) > 0.0 for g in g_stage_rtr), "L_stage missing router grad!"
    assert all(torch.isfinite(g).all() for g in g_stage_enc if g is not None)

    # 4. L_cf MUST have non-zero grad into local_encoder AND ZERO grad into online predictors (anti-shortcut!)
    g_cf_enc = torch.autograd.grad(out["weighted_cf"], enc_params, retain_graph=True, allow_unused=True)
    g_cf_pred = torch.autograd.grad(out["weighted_cf"], pred_params, retain_graph=True, allow_unused=True)
    assert any(g is not None and float(g.abs().max().item()) > 0.0 for g in g_cf_enc), "L_cf missing encoder grad!"
    assert all(g is None or float(g.abs().max().item()) == 0.0 for g in g_cf_pred), "L_cf leaked grad into predictors!"

    # 5. Full backward + step preserves frozen E0 SHA
    out["total_loss"].backward()
    assert all(p.grad is None for p in model.anchor_encoder.parameters()), "Frozen E0 got grad!"
    assert module_sha256(model.anchor_encoder) == anchor_sha_before
    print("ALL D4.2 CORE TESTS PASSED!")


if __name__ == "__main__":
    test_stage_boundary_detector_invariants()
    test_d42_architecture_and_gradient_invariants()
