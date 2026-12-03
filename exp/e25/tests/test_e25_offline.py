"""Automated anti-leakage, protocol alignment, and invariant tests for E25 Phase A & B."""

from __future__ import annotations

import json
import numpy as np
import torch

from e25 import ALL_METHOD_KEYS, CORE_METHOD_KEYS, E25_DIAG_DIR, E25_TABLES_DIR, LOCAL_TOP_K, LOCAL_WINDOW_LEN
from e25.phase_a_retrieval import load_shared_segment_context


def test_e25_checkpoint_and_code_audit_passed() -> None:
    audit_path = E25_DIAG_DIR / "checkpoint_and_code_audit.json"
    assert audit_path.is_file(), f"Missing audit file {audit_path}"
    audit = json.loads(audit_path.read_text())
    assert audit["status"] == "PASSED_AUDIT_READY_FOR_ZERO_TRAINING_RETRIEVAL"
    assert audit["checkpoints"]["g2_full"]["has_reuse_module"] is True
    assert audit["checkpoints"]["g2_full"]["reuse_module_matches_model_sd"] is True
    assert audit["checkpoints"]["g2_full"]["cache_reuse_qk_matches_ckpt"] is True
    assert audit["checkpoints"]["g2_full"]["uses_task_metadata"] is False
    assert audit["checkpoints"]["g2_full"]["action_supervision"] is False
    assert audit["checkpoints"]["g2_no_reuse"]["has_reuse_module"] is False
    assert audit["v100_pool_audit"]["num_train_bank_segments"] == 210701
    assert audit["v100_pool_audit"]["episodes_with_adjacent_stride_lt_16"] == 0


def test_e25_phase_a_zero_metadata_and_zero_leakage() -> None:
    ctx = load_shared_segment_context()
    seg_ep_ids = ctx["seg_ep_ids"]
    anchor_steps = ctx["anchor_steps"]
    ep_folds = ctx["ep_folds"]
    target_eps = ctx["target_eps"]
    mem_lengths = ctx["mem_lengths"]

    ref_eps = None
    for mk in ALL_METHOD_KEYS:
        p = E25_TABLES_DIR / f"{mk}_top8.pt"
        assert p.is_file(), f"Missing Phase A table {p}"
        tbl = torch.load(p, map_location="cpu", weights_only=False)
        assert tbl["uses_task_id"] is False
        assert tbl["uses_layout_id"] is False
        assert tbl["uses_query_future_frames"] is False
        assert tbl["local_top_k"] == LOCAL_TOP_K
        if mk != "oracle_action":
            assert tbl["uses_gt_actions_oracle"] is False
        else:
            assert tbl["uses_gt_actions_oracle"] is True

        ep_map = tbl["ep_seg_map"]
        eps_sorted = sorted(ep_map.keys())
        if ref_eps is None:
            ref_eps = eps_sorted
            assert eps_sorted == sorted(int(e) for e in target_eps.tolist())
        else:
            assert eps_sorted == ref_eps, f"Query episode mismatch in {mk}!"

        for ep in eps_sorted:
            arr = ep_map[ep]
            assert arr.shape == (int(mem_lengths[ep]), LOCAL_TOP_K)
            ret_eps = seg_ep_ids[arr]
            assert np.all(ep_folds[ret_eps] == "train"), f"Val/test leaked in {mk}"
            assert np.all(ret_eps != ep), f"Self-episode leaked in {mk}"
            # Verify zero overlapping windows within Top-8
            for row in arr:
                r_eps = seg_ep_ids[row]
                if len(set(r_eps.tolist())) < LOCAL_TOP_K:
                    r_st = anchor_steps[row]
                    for i in range(LOCAL_TOP_K):
                        for j in range(i + 1, LOCAL_TOP_K):
                            if r_eps[i] == r_eps[j]:
                                assert abs(int(r_st[i]) - int(r_st[j])) >= LOCAL_WINDOW_LEN


def test_e25_core_methods_complete() -> None:
    expected = {
        "g2_full_cos",
        "g2_zop_cos",
        "e19_reuse_qk",
        "noreuse_zop_cos",
        "clip_16f_cos",
        "oracle_action",
    }
    assert set(CORE_METHOD_KEYS) == expected
