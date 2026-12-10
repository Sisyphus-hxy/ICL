"""Unit tests for E37 model, Stage 1-3 schedule, Anchor immutability, Reuse masking, and Behavioral Metric Learning."""

from __future__ import annotations

import torch

from e37 import OP_DIM, Z_OP_DIM
from e37.model import E37BehaviorMetricModel, module_sha256
from e37.pretrain import get_e37_schedule, measure_e37_gradient_audit


def test_interface_and_stage1_isolation() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = E37BehaviorMetricModel(init_seed=42, dropout=0.0).to(device)
    B = 16
    cc = torch.randn(B, 16, 2, 768, device=device)
    cf = torch.randn(B, 16, 2, 768, device=device)
    cn = torch.randn(B, 16, 2, 768, device=device)
    pad = torch.zeros(B, 16, dtype=torch.bool, device=device)
    ep = torch.arange(B, device=device)
    ds = torch.zeros(B, dtype=torch.long, device=device)

    sched = get_e37_schedule(100, mode="full")
    assert sched.w_lam == 1.0 and not sched.reuse_active and not sched.metric_active

    out = model(
        clip_curr=cc, pad_curr=pad, clip_fut=cf, pad_fut=pad, clip_neg=cn, pad_neg=pad,
        ep_local=ep, ds_local=ds,
        w_lam=sched.w_lam, w_reuse=sched.w_reuse, reuse_active=sched.reuse_active,
        reuse_self_weight=sched.reuse_self_weight, w_anchor=sched.w_anchor,
        w_reg=sched.w_reg, w_metric=sched.w_metric, metric_active=sched.metric_active,
        use_fixed_anchor=True,
    )
    assert out["b_curr"].shape == (B, 4, 768)
    assert model.extract_z_op(out["b_curr"]).shape == (B, Z_OP_DIM)

    gd = measure_e37_gradient_audit(
        model, out["b_curr"],
        lam_term=out["weighted_lam"], reuse_term=out["weighted_reu"],
        anchor_term=out["weighted_anc"], raw_anchor_loss=out["raw_anc"],
        reg_term=out["weighted_reg"], metric_term=out["weighted_met"],
    )
    assert gd["encoder_grad_norms"]["lam"] > 0.0
    assert gd["encoder_grad_norms"]["reuse"] == 0.0
    assert gd["encoder_grad_norms"]["anchor"] == 0.0
    assert gd["encoder_grad_norms"]["metric"] == 0.0
    assert gd["head_grad_norms"]["reuse_module"] == 0.0


def test_fixed_anchor_immutability_and_same_ep_masking() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = E37BehaviorMetricModel(init_seed=42, dropout=0.0).to(device)
    e0_sha = model.freeze_anchor_from_encoder(model.local_encoder.state_dict())
    assert bool(model.anchor_frozen_ready.item())

    # DROID L/R pairs share exact same ep_id: [0, 0, 1, 1, 2, 2, ...]
    B = 24
    ep = torch.arange(B // 2, device=device).repeat_interleave(2)
    z = torch.randn(B, Z_OP_DIM, device=device)
    W, valid, _ = model.reuse_module.compute_relation_weights(z, z, ep, ep)
    same_ep = ep[:, None] == ep[None, :]
    assert not (valid & same_ep).any(), "Same underlying episode (e.g. DROID L/R) leaked into valid donors!"
    assert float(W[same_ep].abs().max().item()) < 1e-6

    # Stage 3 full forward + optimizer step must leave Fixed Anchor E0 bit-identical!
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-3)
    cc = torch.randn(B, 16, 2, 768, device=device)
    cf = torch.randn(B, 16, 2, 768, device=device)
    cn = torch.randn(B, 16, 2, 768, device=device)
    pad = torch.zeros(B, 16, dtype=torch.bool, device=device)
    ds = torch.tensor([i % 4 for i in range(B)], dtype=torch.long, device=device)

    sched = get_e37_schedule(7500, mode="full")
    out = model(
        clip_curr=cc, pad_curr=pad, clip_fut=cf, pad_fut=pad, clip_neg=cn, pad_neg=pad,
        ep_local=ep, ds_local=ds,
        w_lam=sched.w_lam, w_reuse=sched.w_reuse, reuse_active=sched.reuse_active,
        reuse_self_weight=sched.reuse_self_weight, w_anchor=sched.w_anchor,
        w_reg=sched.w_reg, w_metric=sched.w_metric, metric_active=sched.metric_active,
        use_fixed_anchor=True, metric_subpool=24,
    )
    gd = measure_e37_gradient_audit(
        model, out["b_curr"],
        lam_term=out["weighted_lam"], reuse_term=out["weighted_reu"],
        anchor_term=out["weighted_anc"], raw_anchor_loss=out["raw_anc"],
        reg_term=out["weighted_reg"], metric_term=out["weighted_met"],
    )
    assert gd["encoder_grad_norms"]["reuse"] > 0.0
    assert gd["encoder_grad_norms"]["lam"] > 0.0
    assert gd["encoder_grad_norms"]["anchor"] >= 0.0

    opt.zero_grad(set_to_none=True)
    out["total_loss"].backward()
    for p in model.anchor_encoder.parameters():
        assert p.grad is None
    opt.step()
    assert module_sha256(model.anchor_encoder) == e0_sha, "Fixed Anchor E0 mutated!"


def test_schedules() -> None:
    s1 = get_e37_schedule(4000, mode="full")
    assert s1.w_lam == 1.0 and s1.w_reuse == 0.0 and s1.w_anchor == 0.0 and s1.w_metric == 0.0
    s2m = get_e37_schedule(5000, mode="full", lambda_anchor=0.4)
    assert abs(s2m.w_lam - 0.55) < 1e-6 and abs(s2m.w_reuse - 0.625) < 1e-6 and abs(s2m.w_anchor - 0.2) < 1e-6
    s3 = get_e37_schedule(7000, mode="full", lambda_anchor=0.4, lambda_metric=0.5)
    assert abs(s3.w_lam - 0.1) < 1e-6 and s3.w_reuse == 1.0 and abs(s3.w_anchor - 0.4) < 1e-6 and abs(s3.w_metric - 0.5) < 1e-6
    s3_nr = get_e37_schedule(7000, mode="lam_reuse", lambda_anchor=0.4, lambda_metric=0.5)
    assert s3_nr.w_metric == 0.0 and not s3_nr.metric_active
    s3_na = get_e37_schedule(7000, mode="no_anchor", lambda_anchor=0.4, lambda_metric=0.5)
    assert s3_na.w_anchor == 0.0 and s3_na.metric_active
    s3_lo = get_e37_schedule(7000, mode="lam_only")
    assert s3_lo.w_lam == 1.0 and s3_lo.w_reuse == 0.0 and s3_lo.w_metric == 0.0


if __name__ == "__main__":
    test_schedules()
    test_interface_and_stage1_isolation()
    test_fixed_anchor_immutability_and_same_ep_masking()
    print("[E37 UNIT TESTS] ALL PASSED!", flush=True)
