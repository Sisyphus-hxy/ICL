#!/usr/bin/env python3
"""Comprehensive Unit & Synthetic Integration Tests for D13.2 (`exp_d/d13_2/`).

Verifies all architectural, data, routing, saliency, schedule, and export invariants
BEFORE launching any Slurm GPU pretraining job!
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e37.pretrain import get_e37_schedule
from exp_d.d2.model import module_sha256
from exp_d.d13_2 import (
    ANCHOR_CALIB_STEPS,
    BG_SALIENCY_FLOOR,
    D13_2_VARIANTS,
    D13_2_VARIANT_SPECS,
    DINO_DIM,
    DINO_TOP_K_CAM0,
    DINO_TOP_K_CAM1,
    DOMAIN_DROID,
    DOMAIN_LIBERO,
    DROID_EP_ID_BASE,
    EXPECTED_ENCODER_PARAMS,
    MILESTONE_STEPS,
    MIXED_CHAIN_PER_BATCH,
    MIXED_COMBO_PER_BATCH,
    MIXED_DROID_PER_BATCH,
    MIXED_LIBERO_PER_BATCH,
    PRETRAIN_BATCH_SIZE,
    STAGE1_END,
    STAGE2_END,
    TOTAL_STEPS,
    WARMUP_STEPS,
)
from exp_d.d13_2.model import (
    D13_2CellReuseModule,
    D13_2MultiSourceModel,
    compute_dino_motion_saliency,
    compute_token_geom_full,
    load_d13_2_frozen_encoder,
    save_d13_2_encoder_ema,
)


def test_1_encoder_params_and_matrix_specs() -> None:
    assert PRETRAIN_BATCH_SIZE == 256
    assert MIXED_CHAIN_PER_BATCH == 88 and MIXED_COMBO_PER_BATCH == 40 and MIXED_DROID_PER_BATCH == 128
    assert MIXED_LIBERO_PER_BATCH == 128
    assert TOTAL_STEPS == 32_000 and STAGE1_END == 4_000 and STAGE2_END == 8_000 and WARMUP_STEPS == 1_600
    assert ANCHOR_CALIB_STEPS == (4_250, 5_000, 8_500)
    assert MILESTONE_STEPS == (2_000, 4_000, 8_000, 16_000, 24_000, 32_000)
    assert len(D13_2_VARIANTS) == 5

    for v in D13_2_VARIANTS:
        sp = D13_2_VARIANT_SPECS[v]
        m = D13_2MultiSourceModel(
            active_cell_reuse=sp["active_cell_reuse"],
            routing_scope=sp["routing_scope"],
            saliency_mode=sp["saliency_mode"],
            init_seed=42,
        )
        n_enc = sum(p.numel() for p in m.local_encoder.parameters())
        assert n_enc == EXPECTED_ENCODER_PARAMS, f"{v}: {n_enc} != {EXPECTED_ENCODER_PARAMS}"
    print("[PASS] test_1_encoder_params_and_matrix_specs")


def test_2_dino_top2_6_saliency_invariants() -> None:
    torch.manual_seed(0)
    B = 16
    clip = torch.randn(B, 4, 2, 16, DINO_DIM)
    # Deliberately scale cam1 motion 100x larger than cam0 motion to test per-camera normalization!
    clip[:, 1:, 1] *= 100.0

    gate, top_idx, is_top, s_norm = compute_dino_motion_saliency(
        clip, top_k_cam0=DINO_TOP_K_CAM0, top_k_cam1=DINO_TOP_K_CAM1, bg_floor=BG_SALIENCY_FLOOR
    )
    assert gate.shape == (B, 32) and top_idx.shape == (B, 8) and is_top.shape == (B, 32)
    # Exact 2 cells from cam0 (0..15) and exact 6 cells from cam1 (16..31)
    assert (is_top[:, :16].sum(dim=-1) == 2).all(), "cam0 must pick exact Top-2"
    assert (is_top[:, 16:].sum(dim=-1) == 6).all(), "cam1 must pick exact Top-6"
    assert (top_idx[:, :2] < 16).all() and (top_idx[:, 2:] >= 16).all()
    # Per-camera max normalization: BOTH cam0 max and cam1 max must be 1.0 despite 100x scale gap!
    assert torch.allclose(s_norm[:, :16].max(dim=-1).values, torch.ones(B), atol=1e-5)
    assert torch.allclose(s_norm[:, 16:].max(dim=-1).values, torch.ones(B), atol=1e-5)
    # Soft gating with exact bg_floor=0.05
    expected_gate = torch.where(is_top, s_norm, BG_SALIENCY_FLOOR * s_norm)
    assert torch.allclose(gate, expected_gate, atol=1e-6)
    print("[PASS] test_2_dino_top2_6_saliency_invariants")


def test_3_same_domain_vs_global_routing_and_ep_isolation() -> None:
    torch.manual_seed(42)
    rm = D13_2CellReuseModule(router_dim=384, top_k_donors=16)
    B = 32  # 16 LIBERO (8 chain + 8 combo) + 16 DROID
    K_act = 8
    Q = B * K_act
    z = torch.randn(Q, 384)
    cells = torch.randint(0, 32, (Q,))
    # Distinct episode IDs: LIBERO 0..7 (combo), 100000..100007 (chain), DROID 10000000..10000015
    ep_base = torch.tensor(
        [0, 10_000_000, 1, 10_000_001, 2, 10_000_002, 3, 10_000_003,
         100_000, 10_000_004, 100_001, 10_000_005, 100_002, 10_000_006, 100_003, 10_000_007,
         4, 10_000_008, 5, 10_000_009, 6, 10_000_010, 7, 10_000_011,
         100_004, 10_000_012, 100_005, 10_000_013, 100_006, 10_000_014, 100_007, 10_000_015],
        dtype=torch.long,
    )
    dom_base = torch.tensor([DOMAIN_LIBERO if e < DROID_EP_ID_BASE else DOMAIN_DROID for e in ep_base.tolist()])
    ep_c = ep_base[:, None].expand(B, K_act).reshape(Q)
    dom_c = dom_base[:, None].expand(B, K_act).reshape(Q)
    ctx = torch.randn(Q, 384)
    tgt = torch.randn(Q, 384)

    # A/C: same_domain -> ZERO cross-domain weight, ZERO same-ep match, Chain<->Combo allowed!
    _, st_same = rm.forward_loss(
        z, z, cells, cells, ep_c, ep_c, ctx, tgt,
        domain_local=dom_c, domain_global=dom_c, routing_scope="same_domain",
    )
    assert float(st_same["w_L_from_D"].item()) == 0.0
    assert float(st_same["w_D_from_L"].item()) == 0.0
    assert float(st_same["topk_L_from_D"].item()) == 0.0
    assert float(st_same["topk_D_from_L"].item()) == 0.0

    # Verify Chain <-> Combo reuse IS permitted inside LIBERO under same_domain
    W_s, _, valid_s, _, top1_s = rm.compute_relation_weights(
        z, z, cells, cells, ep_c, ep_c, domain_query=dom_c, domain_donor=dom_c, routing_scope="same_domain"
    )
    is_chain = (ep_c >= 100_000) & (ep_c < DROID_EP_ID_BASE)
    is_combo = ep_c < 100_000
    assert bool(valid_s[is_chain][:, is_combo].all().item()), "Chain->Combo must be valid in same_domain!"
    assert bool(valid_s[is_combo][:, is_chain].all().item()), "Combo->Chain must be valid in same_domain!"
    assert int((ep_c == ep_c[top1_s]).sum().item()) == 0, "Same episode match in same_domain!"

    # B/D: global -> BOTH L<-D and D<-L non-zero on random init, ZERO same-ep match!
    _, st_glob = rm.forward_loss(
        z, z, cells, cells, ep_c, ep_c, ctx, tgt,
        domain_local=dom_c, domain_global=dom_c, routing_scope="global",
    )
    assert float(st_glob["w_L_from_D"].item()) > 0.10, f"Expected >10% L<-D on random global router, got {st_glob['w_L_from_D']}"
    assert float(st_glob["w_D_from_L"].item()) > 0.10, f"Expected >10% D<-L on random global router, got {st_glob['w_D_from_L']}"
    W_g, _, valid_g, _, top1_g = rm.compute_relation_weights(
        z, z, cells, cells, ep_c, ep_c, domain_query=dom_c, domain_donor=dom_c, routing_scope="global"
    )
    assert int((ep_c == ep_c[top1_g]).sum().item()) == 0, "Same episode match in global!"
    assert int(st_glob["pool_size_global"].item()) == Q

    # Multi-rank global pool simulation (local Q=64 queries against global D=256 donors)
    W_mr, _, _, _, top1_mr = rm.compute_relation_weights(
        z[:64], z, cells[:64], cells, ep_c[:64], ep_c,
        domain_query=dom_c[:64], domain_donor=dom_c, routing_scope="global"
    )
    assert W_mr.shape == (64, Q)
    assert int((ep_c[:64] == ep_c[top1_mr]).sum().item()) == 0
    print("[PASS] test_3_same_domain_vs_global_routing_and_ep_isolation")


def test_4_per_domain_y_rms_and_export_parity() -> None:
    torch.manual_seed(7)
    B = 8
    cc = torch.randn(B, 4, 2, 16, DINO_DIM)
    cf = torch.randn(B, 4, 2, 16, DINO_DIM)
    cn = torch.randn(B, 4, 2, 16, DINO_DIM)
    ep = torch.tensor([1, 10_000_001, 2, 10_000_002, 3, 10_000_003, 4, 10_000_004], dtype=torch.long)
    dom = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)

    with tempfile.TemporaryDirectory() as td:
        for v in ("d13_2_lam", "d13_2_a", "d13_2_b", "d13_2_c", "d13_2_d"):
            sp = D13_2_VARIANT_SPECS[v]
            m = D13_2MultiSourceModel(
                active_cell_reuse=sp["active_cell_reuse"],
                routing_scope=sp["routing_scope"],
                saliency_mode=sp["saliency_mode"],
                init_seed=42,
                dropout=0.0,
            )
            m.freeze_anchor_from_encoder(m.local_encoder.state_dict())
            m.set_calibrated_y_rms(rms_libero=0.50, rms_droid=2.00)

            # Verify per-sample per-domain y_rms normalization
            anc = m.encode_e38b_anchor_signals_mixed(cc, None, cf, None, domain_ids=dom)
            expected_l = anc["y_raw"][dom == 0] / 0.50
            expected_d = anc["y_raw"][dom == 1] / 2.00
            assert torch.allclose(anc["tgt_reuse"][dom == 0], expected_l, atol=1e-5)
            assert torch.allclose(anc["tgt_reuse"][dom == 1], expected_d, atol=1e-5)

            # Verify forward + backward runs cleanly with finite grads
            out = m(
                clip_curr=cc, pad_curr=None, clip_fut=cf, pad_fut=None, clip_neg=cn, pad_neg=None,
                ep_local=ep, domain_local=dom, task_local_diag=None,
                w_lam=0.5, w_reuse=1.0 if sp["reuse_active"] else 0.0,
                reuse_active=sp["reuse_active"], reuse_self_weight=0.1,
                w_anchor=0.25 if sp["reuse_active"] else 0.0,
                w_reg=0.05 if sp["reuse_active"] else 0.0,
                use_ddp_gather=False,
            )
            assert torch.isfinite(out["total_loss"]), f"Non-finite loss for {v}"
            out["total_loss"].backward()
            m.zero_grad(set_to_none=True)

            # Save encoder_ema.pt, reload via load_d13_2_frozen_encoder, verify EXACT export parity!
            m.eval()
            cfg = {
                "active_cell_reuse": sp["active_cell_reuse"],
                "routing_scope": sp["routing_scope"],
                "saliency_mode": sp["saliency_mode"],
                "static_alpha": 0.5,
                "top_k_active_cells": 8,
                "dino_top_k_cam0": 2,
                "dino_top_k_cam1": 6,
                "bg_floor_export": 0.05,
            }
            p_ema = Path(td) / f"{v}_encoder_ema.pt"
            save_d13_2_encoder_ema(m, cfg, step=32000, val_metrics={}, out_path=p_ema)
            fenc, pl = load_d13_2_frozen_encoder(p_ema, device="cpu")
            assert fenc.saliency_mode == sp["saliency_mode"], f"{v}: {fenc.saliency_mode} != {sp['saliency_mode']}"

            res = fenc.forward_chunks(cc, cf)
            with torch.no_grad():
                b_raw = m.local_encoder(cc).float()
            assert torch.allclose(res["z_ctx"], b_raw[:, :, :384], atol=1e-5)
            if sp["saliency_mode"] == "none":
                assert res["gate"] is None
                assert torch.allclose(res["z_op"], b_raw[:, :, 384:], atol=1e-5)
            elif sp["saliency_mode"] == "dino_top2_6":
                g_ref, t_ref, _, _ = compute_dino_motion_saliency(cc)
                assert torch.equal(res["top_idx"], t_ref)
                assert torch.allclose(res["gate"], g_ref, atol=1e-6)
                assert torch.allclose(res["z_op"], b_raw[:, :, 384:] * g_ref.unsqueeze(-1), atol=1e-5)
                # Confirm DINO export does NOT depend on clip_fut!
                res_nofut = fenc.forward_chunks(cc, None)
                assert torch.allclose(res["b_full"], res_nofut["b_full"], atol=1e-6)
            elif sp["saliency_mode"] == "e0_native":
                assert res["gate"] is not None and res["top_idx"].shape == (B, 8)
                assert torch.allclose(res["z_op"], b_raw[:, :, 384:] * res["gate"].unsqueeze(-1), atol=1e-5)
    print("[PASS] test_4_per_domain_y_rms_and_export_parity")


def test_5_schedule_and_geom() -> None:
    # Check 32K schedule: w_lam 1.0->0.1 over 4K..8K then 0.1; LAM stays 1.0
    s_4k = get_e37_schedule(4000, mode="lam_reuse", stage1_end=STAGE1_END, stage2_end=STAGE2_END)
    s_6k = get_e37_schedule(6000, mode="lam_reuse", stage1_end=STAGE1_END, stage2_end=STAGE2_END)
    s_8k = get_e37_schedule(8000, mode="lam_reuse", stage1_end=STAGE1_END, stage2_end=STAGE2_END)
    s_32k = get_e37_schedule(32000, mode="lam_reuse", stage1_end=STAGE1_END, stage2_end=STAGE2_END)
    assert s_4k.w_lam == 1.0 and not s_4k.reuse_active
    assert abs(s_6k.w_lam - 0.55) < 1e-6 and abs(s_6k.w_reuse - 0.625) < 1e-6 and abs(s_6k.reuse_self_weight - 0.125) < 1e-6
    assert abs(s_8k.w_lam - 0.10) < 1e-6 and abs(s_8k.w_reuse - 1.0) < 1e-6 and abs(s_8k.reuse_self_weight - 0.0) < 1e-6
    assert abs(s_32k.w_lam - 0.10) < 1e-6 and abs(s_32k.w_reuse - 1.0) < 1e-6

    s_lam = get_e37_schedule(20000, mode="lam_only", stage1_end=STAGE1_END, stage2_end=STAGE2_END)
    assert s_lam.w_lam == 1.0 and s_lam.w_reuse == 0.0 and not s_lam.reuse_active

    # Check SV_eRank >= EV_eRank mathematically for any non-isotropic spectrum
    z = torch.randn(64, 32, 384) * torch.linspace(0.1, 2.0, 384)
    g = compute_token_geom_full(z)
    assert g["sv_erank_tok"] > g["ev_erank_tok"] > 10.0
    assert g["erank_tok"] == g["ev_erank_tok"]
    print("[PASS] test_5_schedule_and_geom")


if __name__ == "__main__":
    test_1_encoder_params_and_matrix_specs()
    test_2_dino_top2_6_saliency_invariants()
    test_3_same_domain_vs_global_routing_and_ep_isolation()
    test_4_per_domain_y_rms_and_export_parity()
    test_5_schedule_and_geom()
    print("\nALL 5 D13.2 CORE UNIT TESTS PASSED!")
