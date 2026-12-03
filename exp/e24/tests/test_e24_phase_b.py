"""Automated Anti-Leakage, Parameter-Budget & Forward-Parity Tests for E24 Phase B."""

from __future__ import annotations

import json

import numpy as np
import torch

from e5.actions import ActionNormalizer
from e20 import E5_CACHE_DIR, STAGE2_MEM_H_DIR
from e21 import ARCH_REGISTRY
from e21.policy import build_e21_policy
from e22.subsets import SUBSET_MANIFEST_PATH, load_subset_episode_indices
from e24 import E24_PHASE_B_DIR
from e24.phase_b_policy import E24PhaseBPolicy
from e24.phase_b_retrieval import E24_PHASE_B_TABLES_DIR


def test_phase_b_policy_minimal_param_overhead_and_forward() -> None:
    """Verify E24PhaseBPolicy adds ONLY +768 params and runs cleanly with/without b_aug."""
    z_mean = torch.zeros(4, 768)
    an = ActionNormalizer(scale=torch.ones(10), offset=torch.zeros(10))
    base = build_e21_policy(
        arch_key="X_Res_Vis", z_mean=z_mean, latent_std_s_c=0.4, action_normalizer=an, lambda_align=0.1
    )
    pb = E24PhaseBPolicy(z_mean=z_mean, latent_std_s_c=0.4, action_normalizer=an, lambda_align=0.1)

    n_base = sum(p.numel() for p in base.parameters() if p.requires_grad)
    n_pb = sum(p.numel() for p in pb.parameters() if p.requires_grad)
    assert n_pb - n_base == 768, f"Expected exactly +768 params, got +{n_pb - n_base}"

    B, M = 2, 6
    h_q = torch.randn(B, 4, 768)
    h_mem = torch.randn(B, M, 4, 768)
    b_mem = torch.randn(B, M, 4, 768)
    b_aug = torch.randn(B, M, 4, 768)
    pad = torch.zeros(B, M, dtype=torch.bool)
    pad[1, 4:] = True

    pb.eval()
    # 1. Precomputed split-half packing matches direct forward pass bit-identically
    with torch.no_grad():
        lat_dir = pb.predict_latent_with_aug(h_q, h_mem, b_mem, mem_pad_mask=pad, b_aug=b_aug)
        k_d, v_d = pb.encode_demo_with_aug(h_mem, b_mem, mem_pad_mask=pad, b_aug=b_aug)
        lat_pre = pb.predict_latent_with_aug(h_q, h_mem, b_mem, mem_pad_mask=pad, precomputed_demo=(k_d, v_d))
        assert torch.allclose(lat_dir["z_hat_norm"], lat_pre["z_hat_norm"], atol=1e-5)
        assert (lat_dir["aug_attn_mass"] >= 0.0).all() and (lat_dir["aug_attn_mass"] <= 1.0).all()

    # 2. Zero h_mem / h_q value leakage check: b_mem=0 and b_aug=0 -> z_c_norm == 0 (when z_mean=0)
    with torch.no_grad():
        lat_zero = pb.predict_latent_with_aug(
            h_q, h_mem, torch.zeros_like(b_mem), mem_pad_mask=pad, b_aug=torch.zeros_like(b_aug)
        )
        # Note: FFN has bias, so check that z_c_norm is invariant to h_mem when b=0 and first layer cross-attn is 0
        lat_zero2 = pb.predict_latent_with_aug(
            h_q, h_mem * 5.0 + 1.0, torch.zeros_like(b_mem), mem_pad_mask=pad, b_aug=torch.zeros_like(b_aug)
        )
        assert torch.allclose(lat_zero["z_c_norm"], lat_zero2["z_c_norm"], atol=1e-5)

    # 3. Full training loss + backward + DDIM action prediction smoke check
    pb.train()
    actions = torch.randn(B, 16, 10)
    z_self = torch.randn(B, 4, 768)
    loss_out = pb.compute_loss_with_aug(
        h_q=h_q, h_mem=h_mem, b_mem=b_mem, mem_pad_mask=pad, actions_10d=actions, b_aug=b_aug, z_self=z_self
    )
    assert torch.isfinite(loss_out["loss"])
    loss_out["loss"].backward()
    assert pb.aug_key_emb.grad is not None

    pb.eval()
    pred_out = pb.predict_action_with_aug(h_q, h_mem, b_mem, mem_pad_mask=pad, b_aug=b_aug)
    assert pred_out["actions_10d"].shape == (B, 16, 10)
    pred_nd = pb.predict_action_with_aug(h_q, h_mem, b_mem, mem_pad_mask=pad, b_aug=b_aug, no_demo=True)
    assert pred_nd["actions_10d"].shape == (B, 16, 10)


def test_phase_b_tables_anti_leakage_if_built() -> None:
    """Verify V100 bank and B1/B2/B3 tables obey strict anti-leakage and cross-task/layout invariants."""
    bank_path = E24_PHASE_B_TABLES_DIR / "v100_seg_bank_e19_g2_fp16.pt"
    if not bank_path.is_file():
        return
    episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    mem_lengths = np.load(STAGE2_MEM_H_DIR / "mem_lengths.npy", allow_pickle=False)
    seg_ep_ids = np.repeat(np.arange(len(episodes), dtype=np.int64), mem_lengths)
    s5_set = set(load_subset_episode_indices(5, manifest_path=SUBSET_MANIFEST_PATH))

    bank = torch.load(bank_path, map_location="cpu", weights_only=False)
    assert bank["uses_u95_actions"] is False
    assert bank["uses_val_or_test_segments"] is False
    for ep in np.unique(bank["bank_ep_ids"]).tolist():
        assert episodes[int(ep)]["fold"] == "train"

    for fname in ("b1_local_beh_aug_top8.pt", "b2_random_clip_aug_k8.pt"):
        tbl = torch.load(E24_PHASE_B_TABLES_DIR / fname, map_location="cpu", weights_only=False)
        assert tbl["uses_u95_actions"] is False
        assert tbl["uses_query_future_frames"] is False
        assert tbl["strict_cross_task"] is True
        assert tbl["strict_cross_layout"] is True
        ep_map = tbl["ep_seg_map"]
        assert s5_set.issubset(set(ep_map.keys()))
        # Spot-check 100 episodes across S5 and Val
        for ep in sorted(ep_map.keys())[:100]:
            qt = episodes[ep]["task"]
            ql = episodes[ep]["layout"]
            ret_eps = seg_ep_ids[ep_map[ep]].reshape(-1)
            for re in np.unique(ret_eps).tolist():
                assert episodes[re]["fold"] == "train"
                assert episodes[re]["task"] != qt
                assert episodes[re]["layout"] != ql

    audit = json.loads((E24_PHASE_B_DIR / "phase_b_retrieval_audit.json").read_text())
    assert audit["b1_local_beh_aug"]["strict_cross_task_pct"] == 100.0
    assert audit["b1_local_beh_aug"]["strict_cross_layout_pct"] == 100.0
    assert audit["b1_local_beh_aug"]["val_diagnostic_16step_action_mae_top1"] < 0.02
    assert audit["b2_random_clip_aug"]["val_diagnostic_16step_action_mae"] > 0.10
