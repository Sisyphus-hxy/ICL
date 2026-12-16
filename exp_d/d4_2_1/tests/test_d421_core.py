"""Unit tests for D4.2.1 core invariants (Mods A, B, C, strict arch lock, zero E0 drift)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d2.model import module_sha256
from exp_d.d4_2_1.model import D421BehaviorModel


def _make_dummy_batch(B: int = 8, seed: int = 11):
    g = torch.Generator().manual_seed(seed)
    return {
        "clip_curr": torch.randn(B, 4, 2, 16, 768, generator=g),
        "clip_fut": torch.randn(B, 4, 2, 16, 768, generator=g),
        "clip_neg": torch.randn(B, 4, 2, 16, 768, generator=g),
        "clip_stage": torch.randn(B, 4, 2, 16, 768, generator=g),
        "stage_conf": torch.tensor([0.9, 0.85, 0.0, 0.8, 0.9, 0.75, 0.88, 0.92], dtype=torch.float32),
        "stage_dt": torch.linspace(0.4, 1.0, B, dtype=torch.float32),
        "stage_id": torch.tensor([0, 1, 2, 1, 0, 2, 3, 1], dtype=torch.long),
        # First 4 = Combination (False), last 4 = 2 short Chain (False) + 2 long Chain >=3 hi-bnd (True)
        "stage_route_mask": torch.tensor([False, False, False, False, False, False, True, True], dtype=torch.bool),
        "clip_bg_neg": torch.randn(B, 4, 2, 16, 768, generator=g),
        "clip_bg_neg_fut": torch.randn(B, 4, 2, 16, 768, generator=g),
        "bg_neg_valid": torch.tensor([True, True, False, True, True, True, True, False], dtype=torch.bool),
        "ep_ids": torch.arange(B, dtype=torch.long),
    }


def test_mod_a_pure_pred_cf_zero_cos_grad():
    """Verify w_cos=0.0 produces non-zero encoder grad strictly from L_cf_pred and ZERO cos dependence."""
    batch = _make_dummy_batch(B=8, seed=17)
    m1 = D421BehaviorModel(
        init_seed=42,
        rel_distill_enabled=True,
        stage_enabled=True,
        stage_bilinear_enabled=True,
        stage_horizon_cond=True,
        cf_enabled=True,
        cf_margin=2.5,
        cf_cos_margin=0.05,
        cf_cos_weight=0.0,
        cf_pos_min_u=-10.0,
        cf_compat_u_max=10.0,
        cf_compat_tgt_cos_max=1.0,
        cf_obj_div_filter=True,
        cf_obj_u_max=10.0,
        cf_obj_loc_cos_max=1.0,
        cf_obj_stage_cos_max=1.0,
        cf_obj_min_ctx_sim=-1.0,
    )
    m1.freeze_anchor_from_encoder(m1.local_encoder.state_dict())
    m1.sync_all_internal_ema()
    anchor_sha_before = module_sha256(m1.anchor_encoder)

    # Exact D2 encoder parameter lock
    enc_params_n = sum(p.numel() for p in m1.local_encoder.parameters())
    assert enc_params_n == 42_573_312, f"Encoder param drift: {enc_params_n}"

    m1.eval()
    enc_params = [p for p in m1.local_encoder.parameters() if p.requires_grad]
    pred_params = list(m1.reuse_module.forward_pred.parameters()) + list(m1.stage_pred.parameters())

    out1 = m1(
        clip_curr=batch["clip_curr"], pad_curr=None,
        clip_fut=batch["clip_fut"], pad_fut=None,
        clip_neg=batch["clip_neg"], pad_neg=None,
        ep_local=batch["ep_ids"],
        clip_stage=batch["clip_stage"],
        stage_conf=batch["stage_conf"],
        stage_dt=batch["stage_dt"],
        stage_id=batch["stage_id"],
        stage_u_beta=0.75,
        stage_route_mask=batch["stage_route_mask"],
        clip_bg_neg=batch["clip_bg_neg"],
        clip_bg_neg_fut=batch["clip_bg_neg_fut"],
        bg_neg_valid=batch["bg_neg_valid"],
        w_lam=0.1, w_reuse=1.0, w_stage=0.05, w_bilin=1.0, w_rel=0.03, w_cf=0.25, w_anchor=0.25, w_reg=0.05,
    )
    g_cf_enc_1 = torch.autograd.grad(out1["weighted_cf"], enc_params, retain_graph=True, allow_unused=True)
    g_cf_pred = torch.autograd.grad(out1["weighted_cf"], pred_params, retain_graph=True, allow_unused=True)
    g_bilin_enc = torch.autograd.grad(out1["weighted_bilin"], enc_params, retain_graph=True, allow_unused=True)

    assert any(g is not None and float(g.abs().max().item()) > 0.0 for g in g_cf_enc_1), "Pure L_cf_pred missing encoder grad!"
    assert all(g is None or float(g.abs().max().item()) == 0.0 for g in g_cf_pred), "L_cf leaked grad into online predictors!"
    assert all(g is None or float(g.abs().max().item()) == 0.0 for g in g_bilin_enc), "Bilinear leaked grad into encoder!"

    # Changing cf_cos_margin MUST have ZERO effect on raw_cf and encoder grad when w_cos=0.0
    m1.cf_cos_margin = 0.99
    out2 = m1(
        clip_curr=batch["clip_curr"], pad_curr=None,
        clip_fut=batch["clip_fut"], pad_fut=None,
        clip_neg=batch["clip_neg"], pad_neg=None,
        ep_local=batch["ep_ids"],
        clip_stage=batch["clip_stage"],
        stage_conf=batch["stage_conf"],
        stage_dt=batch["stage_dt"],
        stage_id=batch["stage_id"],
        stage_u_beta=0.75,
        stage_route_mask=batch["stage_route_mask"],
        clip_bg_neg=batch["clip_bg_neg"],
        clip_bg_neg_fut=batch["clip_bg_neg_fut"],
        bg_neg_valid=batch["bg_neg_valid"],
        w_lam=0.0, w_reuse=1.0, w_stage=0.05, w_bilin=0.0, w_rel=0.03, w_cf=0.25, w_anchor=0.0, w_reg=0.0,
    )
    assert torch.allclose(out1["raw_cf"].detach(), out2["raw_cf"].detach(), atol=1e-6), "w_cos=0.0 still depended on cf_cos_margin!"

    out1["total_loss"].backward()
    assert all(p.grad is None for p in m1.anchor_encoder.parameters()), "Frozen E0 received grad!"
    assert module_sha256(m1.anchor_encoder) == anchor_sha_before
    print("[PASS] test_mod_a_pure_pred_cf_zero_cos_grad")


def test_mod_b_conditional_stage_routing():
    """Verify beta=0 bit-exactness for False rows (Combo / short eps) and active beta>0 for True rows."""
    batch = _make_dummy_batch(B=8, seed=23)
    model = D421BehaviorModel(
        init_seed=42, rel_distill_enabled=True, stage_enabled=True,
        stage_bilinear_enabled=True, stage_horizon_cond=True, cf_enabled=False,
    )
    model.freeze_anchor_from_encoder(model.local_encoder.state_dict())
    model.sync_all_internal_ema()
    model.eval()

    with torch.no_grad():
        anc = model.encode_e38b_anchor_signals(batch["clip_curr"], None, batch["clip_fut"], None)
        tgt_st = model.encode_stage_anchor_target(batch["clip_stage"])
        rm = batch["stage_route_mask"]

        sig_b0 = model.compute_ema_phase_dynamics_and_teacher(
            anc["ctx_reuse"], anc["tgt_reuse"], batch["clip_curr"], None, batch["ep_ids"],
            tgt_stage=tgt_st, stage_conf=batch["stage_conf"], stage_dt=batch["stage_dt"],
            stage_u_beta=0.0, stage_route_mask=rm,
        )
        sig_b75 = model.compute_ema_phase_dynamics_and_teacher(
            anc["ctx_reuse"], anc["tgt_reuse"], batch["clip_curr"], None, batch["ep_ids"],
            tgt_stage=tgt_st, stage_conf=batch["stage_conf"], stage_dt=batch["stage_dt"],
            stage_u_beta=0.75, stage_route_mask=rm,
        )

        # Masked-out rows (Combination + short episodes) MUST be BIT-IDENTICAL to beta=0.0!
        assert torch.equal(sig_b75["u_ij_ema"][~rm], sig_b0["u_ij_ema"][~rm]), "Non-routed rows changed when beta>0!"
        assert torch.equal(sig_b75["p_teach"][~rm], sig_b0["p_teach"][~rm]), "Non-routed P_teach changed when beta>0!"
        # Routed rows (long multi-stage episodes with valid stage_conf > 0) MUST incorporate u_stage!
        diff_routed = (sig_b75["u_ij_ema"][rm] - sig_b0["u_ij_ema"][rm]).abs().max().item()
        assert diff_routed > 1e-6, f"Routed rows did not receive stage affinity! diff={diff_routed}"
    print(f"[PASS] test_mod_b_conditional_stage_routing (routed max diff={diff_routed:.5f})")


def test_mod_c_neg_obj_divergence_filtering():
    """Verify neg_obj strictly blocks stage_id==0, missing stage_conf, compatible stage targets, and weak u."""
    B = 8
    g = torch.Generator().manual_seed(31)
    model = D421BehaviorModel(
        init_seed=42, rel_distill_enabled=True, stage_enabled=True,
        stage_bilinear_enabled=True, stage_horizon_cond=True, cf_enabled=True,
        cf_margin=0.45, cf_cos_weight=0.0,
        cf_pos_min_u=0.05, cf_compat_u_max=0.05, cf_compat_tgt_cos_max=0.45,
        cf_obj_div_filter=True, cf_obj_min_stage_id=1, cf_obj_u_max=-0.10,
        cf_obj_loc_cos_max=0.25, cf_obj_stage_cos_max=0.25, cf_obj_min_ctx_sim=0.50,
    )
    model.freeze_anchor_from_encoder(model.local_encoder.state_dict())
    model.sync_all_internal_ema()
    model.eval()

    z_op = torch.randn(B, 32, 384, generator=g, requires_grad=True)
    # Identical ctx across all rows so ctx_sim == 1.0 >= 0.50
    ctx = torch.randn(1, 32, 384, generator=g).expand(B, 32, 384).clone()
    # Orthogonal local & stage targets (tgt_cos == 0.0 <= 0.25) except pair (1, 2) shares stage target
    tgt_loc = torch.zeros(B, 32, 384)
    tgt_st = torch.zeros(B, 32, 384)
    for i in range(B):
        tgt_loc[i, i, 0] = 1.0
        tgt_st[i, i, 0] = 1.0
    # Make row 1 & row 2 share stage target (cos=1.0 -> compatible stage!)
    tgt_st[2] = tgt_st[1].clone()

    ep = torch.arange(B)
    valid = ep[:, None] != ep[None, :]
    # Positive donor is (i+1)%B with u=+0.5; all others have u=-0.25 EXCEPT row 3 has u=-0.02 (weak incompat)
    u_loc = torch.full((B, B), -0.25)
    p_teach = torch.zeros(B, B + 1)
    for i in range(B):
        j_pos = (i + 1) % B
        u_loc[i, j_pos] = 0.50
        p_teach[i, j_pos] = 0.90
        p_teach[i, B] = 0.10
    u_loc[3, :] = -0.02
    u_loc[3, 4] = 0.50
    s_beh = torch.zeros(B, B)

    # Row 0: stage_id=0 (BLOCKED: pre-divergence prefix)
    # Row 1: stage_id=1, stage_conf=0.8 (VALID: candidate j=3..7 have orthogonal stage & u=-0.25)
    # Row 2: stage_id=1, stage_conf=0.0 (BLOCKED: no high-conf stage target)
    # Row 3: stage_id=2, stage_conf=0.9, u=-0.02 > -0.10 (BLOCKED: not high-conf incompat)
    # Rows 4..7: stage_id>=1, stage_conf>=0.8, u=-0.25 (VALID)
    stage_id = torch.tensor([0, 1, 1, 2, 1, 2, 2, 1], dtype=torch.long)
    stage_conf = torch.tensor([0.9, 0.8, 0.0, 0.9, 0.85, 0.85, 0.85, 0.85], dtype=torch.float32)

    _, stats = model.compute_process_cf_loss(
        z_op_local=z_op, ctx_local=ctx, tgt_local=tgt_loc, tgt_stage=tgt_st,
        stage_conf=stage_conf, stage_dt=None, stage_id=stage_id, ep_local=ep,
        u_ij_ema=u_loc, u_loc_ema=u_loc, p_teach=p_teach, s_beh=s_beh, valid_cross=valid,
    )
    # Exactly 5 of 8 rows (rows 1, 4, 5, 6, 7) MUST be valid neg_obj -> 5/8 = 0.625!
    vf = float(stats["cf_obj_valid_frac"].item())
    assert abs(vf - 5.0 / 8.0) < 1e-6, f"Expected neg_obj valid_frac=0.625 (rows 1,4,5,6,7), got {vf}"

    # Verify when ALL rows have stage_id=0, neg_obj is strictly 0.0!
    _, stats_early = model.compute_process_cf_loss(
        z_op_local=z_op, ctx_local=ctx, tgt_local=tgt_loc, tgt_stage=tgt_st,
        stage_conf=stage_conf, stage_dt=None, stage_id=torch.zeros(B, dtype=torch.long), ep_local=ep,
        u_ij_ema=u_loc, u_loc_ema=u_loc, p_teach=p_teach, s_beh=s_beh, valid_cross=valid,
    )
    assert float(stats_early["cf_obj_valid_frac"].item()) == 0.0, "neg_obj fired when stage_id==0!"
    assert float(stats_early["cf_loss_obj"].item()) == 0.0, "cf_loss_obj non-zero when stage_id==0!"
    # Meanwhile neg_exec MUST still be active (double FN filter preserved!)
    assert float(stats_early["cf_exec_valid_frac"].item()) == 1.0, "neg_exec broken when stage_id==0!"
    print(f"[PASS] test_mod_c_neg_obj_divergence_filtering (valid_frac={vf:.3f}, early=0.000)")


def test_tangent_proj_zero_radial_grad():
    """Verify cf_tangent_proj=True preserves exact forward loss and gives strictly zero radial gradient."""
    B = 8
    g = torch.Generator().manual_seed(41)
    m_base = D421BehaviorModel(
        init_seed=42, rel_distill_enabled=True, stage_enabled=True,
        stage_bilinear_enabled=True, stage_horizon_cond=True, cf_enabled=True,
        cf_margin=2.5, cf_cos_weight=0.0, cf_pos_min_u=-10.0,
        cf_compat_u_max=10.0, cf_compat_tgt_cos_max=1.0, cf_obj_div_filter=False,
        cf_tangent_proj=False,
    )
    m_tan = D421BehaviorModel(
        init_seed=42, rel_distill_enabled=True, stage_enabled=True,
        stage_bilinear_enabled=True, stage_horizon_cond=True, cf_enabled=True,
        cf_margin=2.5, cf_cos_weight=0.0, cf_pos_min_u=-10.0,
        cf_compat_u_max=10.0, cf_compat_tgt_cos_max=1.0, cf_obj_div_filter=False,
        cf_tangent_proj=True,
    )
    m_tan.load_state_dict(m_base.state_dict(), strict=True)
    m_base.eval(); m_tan.eval()

    z_op1 = torch.randn(B, 32, 384, generator=g, requires_grad=True)
    z_op2 = z_op1.detach().clone().requires_grad_(True)
    ctx = torch.randn(B, 32, 384, generator=g)
    tgt = torch.randn(B, 32, 384, generator=g)
    ep = torch.arange(B)
    valid = ep[:, None] != ep[None, :]
    u = torch.full((B, B), -0.5)
    p = torch.zeros(B, B + 1)
    for i in range(B):
        u[i, (i + 1) % B] = 0.5
        p[i, (i + 1) % B] = 0.9
        p[i, B] = 0.1
    s_beh = torch.zeros(B, B)

    l1, _ = m_base.compute_process_cf_loss(
        z_op_local=z_op1, ctx_local=ctx, tgt_local=tgt, tgt_stage=None, stage_conf=None,
        ep_local=ep, u_ij_ema=u, u_loc_ema=u, p_teach=p, s_beh=s_beh, valid_cross=valid,
    )
    l2, _ = m_tan.compute_process_cf_loss(
        z_op_local=z_op2, ctx_local=ctx, tgt_local=tgt, tgt_stage=None, stage_conf=None,
        ep_local=ep, u_ij_ema=u, u_loc_ema=u, p_teach=p, s_beh=s_beh, valid_cross=valid,
    )
    assert torch.allclose(l1.detach(), l2.detach(), atol=1e-6), f"Forward mismatch: {l1.item()} vs {l2.item()}"
    g2 = torch.autograd.grad(l2, z_op2)[0]
    assert float(g2.abs().max().item()) > 1e-6, "Tangent grad vanished!"
    radial = (g2 * z_op2.detach()).sum(dim=-1).abs().max().item()
    assert radial < 1e-5, f"Non-zero radial gradient: {radial}"
    print(f"[PASS] test_tangent_proj_zero_radial_grad (loss={l2.item():.4f}, max_radial={radial:.2e})")


if __name__ == "__main__":
    test_mod_a_pure_pred_cf_zero_cos_grad()
    test_mod_b_conditional_stage_routing()
    test_mod_c_neg_obj_divergence_filtering()
    test_tangent_proj_zero_radial_grad()
    print("ALL D4.2.1 CORE TESTS PASSED!")
