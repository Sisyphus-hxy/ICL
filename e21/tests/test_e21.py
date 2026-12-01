"""Unit tests for E21 modular policy architectures, anti-leakage, and checkpoint round-trip."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from e5.actions import ActionNormalizer
from e21 import ARCH_REGISTRY, EXP1_ARCH_KEYS
from e21.policy import CrossAttnBehaviorReader, DirectLatentAdapter, build_e21_policy
from e21.policy_server import load_e21_policy_from_ckpt
from e21.train import _save_e21_checkpoint


def _dummy_batch(B: int = 2, M: int = 7):
    h_q = torch.randn(B, 4, 768)
    h_mem = torch.randn(B, M, 4, 768)
    b_mem = torch.randn(B, M, 4, 768) * 0.4
    pad = torch.zeros(B, M, dtype=torch.bool)
    pad[1, -2:] = True
    actions = torch.randn(B, 16, 10) * 0.2
    z_self = torch.randn(B, 4, 768) * 0.4
    return h_q, h_mem, b_mem, pad, actions, z_self


def test_parameter_fairness_across_all_architectures():
    zm = torch.zeros(1, 4, 768)
    an = ActionNormalizer()
    counts = {}
    for k in ARCH_REGISTRY:
        pol = build_e21_policy(arch_key=k, z_mean=zm, latent_std_s_c=0.4, action_normalizer=an)
        counts[k] = pol.parameter_summary()["policy_trainable"]

    base = counts["C_Res_Lat"]
    # All 8 orthogonal cells + Direct_XAttn_Matched + BPP_Scratch within +-3% of E20 baseline
    for k in EXP1_ARCH_KEYS + ["Direct_XAttn_Matched", "BPP_Scratch", "C_Res_Lat_ActOnly"]:
        rel = abs(counts[k] - base) / base
        assert rel <= 0.03, f"{k} param count {counts[k]:,} deviates {100*rel:.2f}% from {base:,}"
    # Residual vs Direct adapters must be bit-for-bit parameter identical
    assert counts["C_Res_Lat"] == counts["C_Dir_Lat"]
    assert counts["C_Res_Vis"] == counts["C_Dir_Vis"]
    assert counts["X_Res_Lat"] == counts["X_Dir_Lat"]
    assert counts["X_Res_Vis"] == counts["X_Dir_Vis"]


def test_cross_attn_reader_strict_zero_value_and_query_leakage():
    """Prove mathematically that when `b_mem_norm == 0`, CrossAttnBehaviorReader has
    EXACTLY ZERO gradient w.r.t. BOTH `h_q` and `h_mem` (zero h_mem value leakage and
    zero h_q residual shortcut!)."""
    reader = CrossAttnBehaviorReader(demo_context_layers=1, cross_layers=2, ffn_dim=1024, dropout=0.0)
    reader.eval()
    h_q = torch.randn(2, 4, 768, requires_grad=True)
    h_mem = torch.randn(2, 6, 4, 768, requires_grad=True)
    b_zero = torch.zeros(2, 6, 4, 768, requires_grad=True)
    pad = torch.zeros(2, 6, dtype=torch.bool)
    pad[1, -1:] = True

    z_c, w = reader(h_q, h_mem, b_zero, mem_pad_mask=pad)
    assert torch.allclose(w.sum(dim=-1), torch.ones(2), atol=1e-5)
    assert (w[1, -1:] == 0.0).all()

    loss = (z_c * torch.randn_like(z_c)).sum()
    loss.backward()
    assert h_q.grad is not None and h_q.grad.abs().max().item() == 0.0
    assert h_mem.grad is not None and h_mem.grad.abs().max().item() == 0.0
    assert b_zero.grad is not None and b_zero.grad.abs().max().item() > 0.0


def test_residual_vs_direct_adapter_init_semantics():
    zm = torch.zeros(1, 4, 768)
    an = ActionNormalizer()
    h_q, h_mem, b_mem, pad, _, _ = _dummy_batch()

    pol_res = build_e21_policy(arch_key="C_Res_Lat", z_mean=zm, latent_std_s_c=0.4, action_normalizer=an)
    pol_dir = build_e21_policy(arch_key="C_Dir_Lat", z_mean=zm, latent_std_s_c=0.4, action_normalizer=an)
    pol_res.eval()
    pol_dir.eval()
    with torch.no_grad():
        lat_res = pol_res.predict_latent(h_q, h_mem, b_mem, pad)
        lat_dir = pol_dir.predict_latent(h_q, h_mem, b_mem, pad)
    # Residual starts strictly at identity z_hat == z_c
    assert torch.allclose(lat_res["z_hat_norm"], lat_res["z_c_norm"], atol=1e-6)
    # Direct does NOT start at z_c and produces non-zero output immediately
    assert not torch.allclose(lat_dir["z_hat_norm"], lat_dir["z_c_norm"], atol=1e-3)
    assert lat_dir["z_hat_norm"].abs().mean().item() > 0.05


@pytest.mark.parametrize("arch_key", list(ARCH_REGISTRY.keys()))
def test_forward_backward_precompute_and_nodemo(arch_key: str):
    zm = torch.randn(1, 4, 768) * 0.1
    an = ActionNormalizer()
    pol = build_e21_policy(arch_key=arch_key, z_mean=zm, latent_std_s_c=0.4, action_normalizer=an)
    h_q, h_mem, b_mem, pad, actions, z_self = _dummy_batch()
    b_in = b_mem if pol.uses_behavior_encoder else None

    # 1. Forward + backward
    pol.train()
    out = pol.compute_loss(
        h_q=h_q, h_mem=h_mem, b_mem=b_in, mem_pad_mask=pad, actions_10d=actions, z_self=z_self
    )
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    # 2. Precompute equivalence in eval mode
    pol.eval()
    with torch.no_grad():
        pre = pol.precompute_demo(h_mem, b_in, mem_pad_mask=pad)
        lat_full = pol.predict_latent(h_q, h_mem, b_in, mem_pad_mask=pad, need_weights=True)
        lat_pre = pol.predict_latent(
            h_q, h_mem, b_in, mem_pad_mask=pad, precomputed_demo=pre, need_weights=True
        )
        assert torch.allclose(lat_full["z_hat_norm"], lat_pre["z_hat_norm"], atol=1e-4)

        # 3. No-Demo zeroes z_c_norm
        lat_nd = pol.predict_latent(h_q, h_mem, b_in, mem_pad_mask=pad, no_demo=True)
        assert lat_nd["z_c_norm"].abs().max().item() == 0.0

        # 4. Action sampling output shape (use 2 DDIM steps for fast CPU unit test)
        pol.num_inference_steps = 2
        z0 = torch.randn(2, 16, 10)
        act_out = pol.predict_action(h_q, h_mem, b_in, mem_pad_mask=pad, init_noise=z0)
        assert act_out["action_10d"].shape == (2, 16, 10)
        assert torch.isfinite(act_out["action_10d"]).all()


def test_checkpoint_save_and_reload(tmp_path: Path):
    zm = torch.randn(1, 4, 768) * 0.1
    an = ActionNormalizer()
    for arch_key in ("X_Dir_Vis", "Direct_XAttn_Matched", "BPP_Scratch"):
        pol = build_e21_policy(arch_key=arch_key, z_mean=zm, latent_std_s_c=0.4, action_normalizer=an)
        pol.eval()
        ckpt = tmp_path / f"{arch_key}.pt"
        _save_e21_checkpoint(
            ckpt,
            arch_key=arch_key,
            model_key="e19_g2",
            policy=pol,
            epoch=1,
            global_step=10,
            config={"lambda_align": pol.lambda_align, "dropout": 0.1},
            latent_stats={},
            val_metrics={},
        )
        loaded, enc, payload = load_e21_policy_from_ckpt(ckpt, device="cpu")
        assert payload["arch_key"] == arch_key
        assert (enc is None) == (not pol.uses_behavior_encoder)
        h_q, h_mem, b_mem, pad, _, _ = _dummy_batch()
        b_in = b_mem if pol.uses_behavior_encoder else None
        with torch.no_grad():
            a = pol.predict_latent(h_q, h_mem, b_in, pad)["z_hat_norm"]
            b = loaded.predict_latent(h_q, h_mem, b_in, pad)["z_hat_norm"]
        assert torch.allclose(a, b, atol=1e-6)
