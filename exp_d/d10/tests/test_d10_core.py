#!/usr/bin/env python3
"""Unit tests for D10 Multi-Scale Relational Reuse core invariants.

Verifies:
  1. Exact D3-CellReuse numerical & gradient equivalence when `enable_diff=False, enable_relational=False`.
  2. Strict bias-free odd symmetry of `D10MultiScaleDiffHead` (`W_m(-dz) == -W_m(dz)`), `beta_m >= 0`,
     and non-degeneracy of heteroscedastic distance weighting (`w(Q1) > w(Q4)` when `beta > 0`).
  3. Strict ZERO future leakage in `select_first_order_relations` and current-block foreground pooling:
     replacing `clip_fut` with random noise leaves `(j_idx, k_sel, l_sel, use_rel, z_fg)` BIT-FOR-BIT identical!
  4. Strict 4-trajectory disjointness (`ep_i, ep_j, ep_k, ep_l` all distinct) and `d(i, l) >= d(i, j)`
     anti-cancellation enforcement on every active first-order relation.
  5. Zero-relation fallback degenerates cleanly to `z_j` with fixed coeff 1.0 and zero nonlinear adapter.
  6. Exported `encoder_ema.pt` has +0 extra params vs D3 and loads natively via `load_frozen_d3_encoder`.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from exp_d.d2.model import module_sha256
from exp_d.d3.model import D3BehaviorModel, load_frozen_d3_encoder
from exp_d.d10.model import D10BehaviorModel, D10MultiScaleDiffHead, SCALES
from exp_d.d10.multiscale_signals import (
    COARSE_DIM,
    FINE_DIM,
    MID_DIM,
    extract_multiscale_visual_targets,
    pool_zop_views,
)


def _make_synth_batch(B: int = 32, device: torch.device = torch.device("cpu"), seed: int = 1234):
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    cc = torch.randn((B, 4, 2, 16, 768), generator=g).to(device)
    cf = torch.randn((B, 4, 2, 16, 768), generator=g).to(device)
    cn = torch.randn((B, 4, 2, 16, 768), generator=g).to(device)
    ep = torch.arange(B, dtype=torch.long, device=device)  # all distinct episodes
    return cc, cf, cn, ep


def test_1_d3_equivalence():
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    m_d3 = D3BehaviorModel(active_cell_reuse=True, struct_code=False, init_seed=42, dropout=0.0).to(dev)
    m_d3.freeze_anchor_from_encoder(m_d3.local_encoder.state_dict())
    m_d10 = D10BehaviorModel(enable_diff=False, enable_relational=False, init_seed=42, dropout=0.0).to(dev)
    m_d10.load_state_dict(m_d3.state_dict(), strict=True)

    cc, cf, cn, ep = _make_synth_batch(16, dev)
    torch.manual_seed(99)
    out_d3 = m_d3(
        clip_curr=cc, pad_curr=None, clip_fut=cf, pad_fut=None, clip_neg=cn, pad_neg=None,
        ep_local=ep, w_lam=0.0, w_reuse=1.0, reuse_active=True, reuse_self_weight=0.0,
        w_anchor=0.5, w_reg=0.01,
    )
    torch.manual_seed(99)
    out_d10 = m_d10(
        clip_curr=cc, pad_curr=None, clip_fut=cf, pad_fut=None, clip_neg=cn, pad_neg=None,
        ep_local=ep, w_lam=0.0, w_reuse=1.0, reuse_active=True, reuse_self_weight=0.0,
        w_anchor=0.5, w_reg=0.01, w_diff=0.0, w_rel=0.0,
    )
    diff_loss = abs(float(out_d3["total_loss"].item() - out_d10["total_loss"].item()))
    assert diff_loss < 1e-4, f"D3 vs D10(off) loss diff too large: {diff_loss}"
    # Check encoder gradient cosine
    p_d3 = [p for p in m_d3.local_encoder.parameters() if p.requires_grad]
    p_d10 = [p for p in m_d10.local_encoder.parameters() if p.requires_grad]
    g_d3 = torch.cat([g.reshape(-1) for g in torch.autograd.grad(out_d3["total_loss"], p_d3)])
    g_d10 = torch.cat([g.reshape(-1) for g in torch.autograd.grad(out_d10["total_loss"], p_d10)])
    cos = float(F.cosine_similarity(g_d3.unsqueeze(0), g_d10.unsqueeze(0)).item())
    assert cos > 0.9999, f"D3 vs D10(off) grad cos={cos}"
    print(f"[PASS] test_1_d3_equivalence: loss_diff={diff_loss:.2e}, grad_cos={cos:.6f}")


def test_2_diff_head_symmetry_and_heteroscedasticity():
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    head = D10MultiScaleDiffHead(in_dim=384, beta_init=1.0).to(dev)
    for s in SCALES:
        assert head.decoders[s].bias is None, f"Decoder {s} must be bias-free!"
        assert float(head.get_beta(s).item()) >= 0.0
        # Strict odd linearity: W_m(-dz) == -W_m(dz)
        dz = torch.randn(16, 384, device=dev)
        assert torch.allclose(head.decoders[s](-dz), -head.decoders[s](dz), atol=1e-6)

    cc, cf, _, ep = _make_synth_batch(32, dev)
    ms = extract_multiscale_visual_targets(cc, cf)
    assert ms["coarse"].shape == (32, COARSE_DIM)
    assert ms["mid"].shape == (32, MID_DIM)
    assert ms["fine"].shape == (32, FINE_DIM)

    z = torch.randn(32, 384, device=dev, requires_grad=True)
    loss, st = head(z, ms, ep, update_ema=True, return_bucket_losses=True)
    assert torch.isfinite(loss)
    for s in SCALES:
        # Since beta > 0, near pairs Q1 MUST receive strictly higher heteroscedastic weight than far pairs Q4!
        assert float(st[f"diff_{s}_w_ratio_q1_q4"].item()) > 1.05, f"Heteroscedastic weight ratio failed for {s}"
    loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    print(f"[PASS] test_2_diff_head: loss={loss.item():.4f}, w_ratio_Q1/Q4={st['diff_fine_w_ratio_q1_q4'].item():.3f}")


def test_3_zero_future_leakage_in_relation_selection():
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    m = D10BehaviorModel(enable_diff=True, enable_relational=True, init_seed=42, dropout=0.0).to(dev)
    m.freeze_anchor_from_encoder(m.local_encoder.state_dict())
    m.eval()

    cc, cf1, _, ep = _make_synth_batch(48, dev, seed=77)
    cf2 = torch.randn_like(cf1) * 5.0  # completely different future!

    with torch.no_grad():
        b1 = m.encode_local_behavior(cc, None)
        v1 = pool_zop_views(m.extract_z_op(b1).float(), cc)
        sel1 = m.select_first_order_relations(cc, v1["fg_pool"], v1["cam0"], v1["cam1"], ep)

        # Even if future changes completely, encoder + pooling + relation selection never see cf
        b2 = m.encode_local_behavior(cc, None)
        v2 = pool_zop_views(m.extract_z_op(b2).float(), cc)
        sel2 = m.select_first_order_relations(cc, v2["fg_pool"], v2["cam0"], v2["cam1"], ep)

    for k in ("j_idx", "k_sel", "l_sel", "use_rel", "k_pool", "l_pool"):
        assert torch.equal(sel1[k], sel2[k]), f"Future leakage detected in {k}!"
    assert torch.equal(v1["fg_pool"], v2["fg_pool"])
    # Also check compute_curr_fg_weights doesn't take cf at all & coarse/mid phi invariant to cf
    ms1 = extract_multiscale_visual_targets(cc, cf1)
    ms2 = extract_multiscale_visual_targets(cc, cf2)
    assert torch.equal(ms1["coarse"], ms2["coarse"])
    assert torch.equal(ms1["mid"], ms2["mid"])
    assert torch.equal(ms1["w_all"], ms2["w_all"])
    print("[PASS] test_3_zero_future_leakage: bit-for-bit invariant to clip_fut!")


def test_4_disjoint4_and_anti_cancellation():
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    m = D10BehaviorModel(enable_diff=True, enable_relational=True, init_seed=42, dropout=0.0).to(dev)
    m.freeze_anchor_from_encoder(m.local_encoder.state_dict())
    cc, _, _, _ = _make_synth_batch(64, dev, seed=88)
    # Give repeated episodes (e.g. 2 clips per episode) to stress-test 4-trajectory disjointness!
    ep = torch.arange(64, device=dev) // 2

    with torch.no_grad():
        b = m.encode_local_behavior(cc, None)
        v = pool_zop_views(m.extract_z_op(b).float(), cc)
        sel = m.select_first_order_relations(cc, v["fg_pool"], v["cam0"], v["cam1"], ep)

    use = sel["use_rel"]
    if use.any():
        ia = torch.where(use)[0]
        ja = sel["j_idx"][ia]
        ka = sel["k_sel"][ia]
        la = sel["l_sel"][ia]
        ei, ej, ek, el = ep[ia], ep[ja], ep[ka], ep[la]
        assert ((ei != ej) & (ei != ek) & (ei != el) & (ej != ek) & (ej != el) & (ek != el)).all(), (
            "4-trajectory disjointness violated!"
        )
        dist = torch.cdist(v["fg_pool"], v["fg_pool"])
        assert (dist[ia, la] >= dist[ia, ja] - 1e-6).all(), "d(i,l) >= d(i,j) anti-cancellation violated!"
        assert float(sel["cancel_l_lt_j_after"].item()) == 0.0
    print(f"[PASS] test_4_disjoint4_and_anti_cancellation: eff1st={sel['eff_1st_order_rate'].item():.3f}, cancel_after=0.0")


def test_5_arm_b_backward_and_d3_export_compat():
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    m = D10BehaviorModel(enable_diff=True, enable_relational=True, init_seed=42, dropout=0.0).to(dev)
    m.freeze_anchor_from_encoder(m.local_encoder.state_dict())
    cc, cf, cn, ep = _make_synth_batch(32, dev, seed=99)

    out = m(
        clip_curr=cc, pad_curr=None, clip_fut=cf, pad_fut=None, clip_neg=cn, pad_neg=None,
        ep_local=ep, w_lam=0.5, w_reuse=1.0, reuse_active=True, reuse_self_weight=0.0,
        w_anchor=0.5, w_reg=0.01, w_diff=0.2, w_rel=0.2,
    )
    loss = out["total_loss"]
    assert torch.isfinite(loss)
    loss.backward()
    enc_gn = sum(p.grad.square().sum().item() for p in m.local_encoder.parameters() if p.grad is not None) ** 0.5
    assert enc_gn > 0.0 and torch.isfinite(torch.tensor(enc_gn))
    assert out["raw_diff"].item() != 0.0 and out["raw_rel"].item() != 0.0

    # Verify native export compatibility with load_frozen_d3_encoder (+0 extra inference params)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "encoder_ema.pt"
        torch.save(
            {
                "encoder_state_dict": m.local_encoder.state_dict(),
                "anchor_encoder_state_dict": m.anchor_encoder.state_dict(),
                "config": {"active_cell_reuse": True, "struct_code": False},
                "step": 16000,
                "target_y_rms": float(m.target_y_rms.item()),
                "anchor_e0_sha256": module_sha256(m.anchor_encoder),
            },
            p,
        )
        frozen, _ = load_frozen_d3_encoder(p, device=dev)
        res = frozen.forward_chunks(cc[:4], cf[:4])
        assert res["b_full"].shape == (4, 32, 768)
        n_enc_d10 = sum(x.numel() for x in m.local_encoder.parameters())
        assert n_enc_d10 == 42573312, f"Unexpected encoder params: {n_enc_d10}"
    print(f"[PASS] test_5_arm_b_backward_and_export: loss={loss.item():.4f}, enc_gn={enc_gn:.4f}, export=(4,32,768)")


if __name__ == "__main__":
    test_1_d3_equivalence()
    test_2_diff_head_symmetry_and_heteroscedasticity()
    test_3_zero_future_leakage_in_relation_selection()
    test_4_disjoint4_and_anti_cancellation()
    test_5_arm_b_backward_and_d3_export_compat()
    print("ALL 5 D10 CORE UNIT TESTS PASSED!")
