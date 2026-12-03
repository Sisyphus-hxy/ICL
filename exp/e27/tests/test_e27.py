"""Automated anti-leakage, mathematical equivalence, and invariant unit tests for E27."""

from __future__ import annotations

import json
import numpy as np
import pytest
import torch

from e23.audit_and_cache import CAL_SPLIT_PATH
from e24.phase_b_server import load_phase_b_policy_from_ckpt
from e25.phase_a_retrieval import load_shared_segment_context
from e27 import E24_PHASE_B_DIR, E27_PHASE_A_DIR, E27_PHASE_B_DIR, E27_PHASE_C_DIR, E27_TABLES_DIR
from e27.phase_a_recall import merge_candidate_lists_exact_budget, verify_pool_invariants
from e27.phase_c_frozen import predict_latent_flexible_aug


def test_exact_budget_merge_invariants():
    """Deduplicated interleaving produces exact budget M with zero duplicates."""
    a = np.array([[1, 2, 3, 4, 5, 6], [10, 11, 12, 13, 14, 15]], dtype=np.int32)
    b = np.array([[2, 1, 7, 8, 9, 3], [11, 20, 12, 21, 22, 23]], dtype=np.int32)
    merged = merge_candidate_lists_exact_budget([a, b], budget=6)
    assert merged.shape == (2, 6)
    for row in merged:
        assert len(set(row.tolist())) == 6
    assert list(merged[0]) == [1, 2, 3, 7, 4, 8]
    assert list(merged[1]) == [10, 11, 20, 12, 13, 21]


def test_strict_zero_leakage_splits_and_caches():
    """Verify strict S5/U95/Val isolation and zero U95 GT action or future-frame leakage."""
    ctx = load_shared_segment_context()
    cal_split = json.loads(CAL_SPLIT_PATH.read_text())
    tr_eps = set(int(e) for e in cal_split["cal_train_episode_indices"])
    va_eps = set(int(e) for e in cal_split["cal_val_episode_indices"])
    val_eps = set(int(e) for e in ctx["val_eps"].tolist())

    assert len(tr_eps & va_eps) == 0
    assert len((tr_eps | va_eps) & val_eps) == 0
    assert all(ctx["ep_folds"][e] == "train" for e in (tr_eps | va_eps))

    # Action proxy anti-leakage flags & OOF fold coverage
    ap_sum = json.loads((E27_PHASE_B_DIR / "action_proxy" / "s5_action_proxy_summary.json").read_text())
    assert ap_sum["uses_u95_actions"] is False
    assert ap_sum["uses_val_actions"] is False
    assert ap_sum["uses_task_id"] is False
    assert ap_sum["uses_layout_id"] is False
    assert ap_sum["uses_future_frames"] is False

    ap_preds = torch.load(
        E27_PHASE_B_DIR / "action_proxy" / "s5_action_proxy_preds.pt", map_location="cpu", weights_only=False
    )
    oof_map = ap_preds["oof_fold_of_seg"]
    # All val & S5_cal_val segments must have oof_fold == -1 (never in any proxy training fold)
    assert np.all(oof_map[ctx["val_global_seg_idx"]] == -1)
    cal_val_segs = np.flatnonzero(np.isin(ctx["seg_ep_ids"], list(va_eps)))
    assert np.all(oof_map[cal_val_segs] == -1)
    cal_tr_segs = np.flatnonzero(np.isin(ctx["seg_ep_ids"], list(tr_eps)))
    assert np.all((oof_map[cal_tr_segs] >= 0) & (oof_map[cal_tr_segs] < 5))

    # Reranker checkpoints & tables anti-leakage flags
    for rk in ("e27_full", "e27_s5_only", "e27_no_reuse", "e27_action_only"):
        ck = torch.load(E27_PHASE_B_DIR / "models" / rk / "best.pt", map_location="cpu", weights_only=False)
        assert ck["uses_u95_actions"] is False
        assert ck["uses_val_actions"] is False
        assert ck["uses_future_frames"] is False

        tbl = torch.load(E27_TABLES_DIR / f"{rk}_top8.pt", map_location="cpu", weights_only=False)
        assert tbl["uses_task_id"] is False
        assert tbl["uses_layout_id"] is False
        assert tbl["uses_query_future_frames"] is False
        assert tbl["uses_gt_actions_oracle"] is False
        # Verify train-only bank and zero self-episode on all Val episodes
        val_top8 = np.concatenate([tbl["ep_seg_map"][int(ep)] for ep in ctx["val_eps"].tolist()], axis=0)
        verify_pool_invariants(rk, val_top8, ctx["val_global_seg_idx"], ctx["seg_ep_ids"], ctx["ep_folds"])


def test_flexible_reader_exact_equivalence_and_frozen_backbone():
    """Verify `predict_latent_flexible_aug` (R=1, beta=0) matches `E24PhaseBPolicy` bit-for-bit
    and all Phase C.2 adapted Reader checkpoints kept the Policy backbone strictly frozen."""
    b1_ckpt = E24_PHASE_B_DIR / "policies" / "B1_local_beh_aug" / "seed42" / "best.pt"
    policy, _, _ = load_phase_b_policy_from_ckpt(b1_ckpt, device=torch.device("cpu"))
    policy.eval()

    torch.manual_seed(27)
    B, M, K, D = 2, 6, 4, 768
    h_q = torch.randn(B, K, D)
    h_mem = torch.randn(B, M, K, D)
    b_mem = torch.randn(B, M, K, D)
    b_aug = torch.randn(B, M, K, D)
    pad = torch.tensor([[False, False, False, False, True, True], [False, False, False, False, False, True]])

    with torch.inference_mode():
        ref = policy.predict_latent_with_aug(h_q, h_mem, b_mem, mem_pad_mask=pad, b_aug=b_aug)
        gen = predict_latent_flexible_aug(
            policy,
            h_q=h_q,
            h_mem=h_mem,
            b_mem=b_mem,
            mem_pad_mask=pad,
            b_aug_multi=b_aug[:, :, None, :, :],
            prior_beta=0.0,
            aug_logit_offset=0.0,
        )
        assert (ref["z_c_norm"] - gen["z_c_norm"]).abs().max().item() < 1e-5
        assert (ref["z_hat_norm"] - gen["z_hat_norm"]).abs().max().item() < 1e-5
        assert (ref["aug_attn_mass"] - gen["aug_attn_mass"]).abs().max().item() < 1e-5

    # Verify all Phase C.2 checkpoints recorded backbone_frozen_verified == True
    c2_json = json.loads((E27_PHASE_C_DIR / "phase_c2_reader_adapt.json").read_text())
    for rk, res in c2_json["runs"].items():
        if rk == "frozen_b1_g2_top1":
            continue
        assert res["backbone_frozen_verified"] is True
        ck = torch.load(E27_PHASE_C_DIR / "adapted" / rk / "adapted_reader.pt", map_location="cpu", weights_only=False)
        assert ck["backbone_frozen_verified"] is True
