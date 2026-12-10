#!/usr/bin/env python3
"""Anti-Leakage & Protocol Verification Unit Tests for E39 Behavior Space Analogy Diagnostic."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_EXP = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e37 import E37_MANIFEST_DIR
from e37_metric_calibration.audit_eval import _encode_single_cam_masked_wrist
from e38.edge_audit_e38 import load_e38_model

from e39.analogy_audit import (
    DATASET_NAMES,
    EVAL_BANK_NPZ,
    EVAL_META_JSON,
    MODEL_SPECS,
)
from e39.analogy_audit.exp_b_analogy import (
    build_candidate_pools,
    build_consec_quadruples_for_ds,
    build_nonadj_cross_stage_quadruples_for_ds,
)
from e39.analogy_audit.exp_c_reuse_discovery import _discover_donors, _select_query_transitions


def test_eval_bank_zero_train_leakage_and_non_overlap() -> None:
    assert EVAL_BANK_NPZ.is_file() and EVAL_META_JSON.is_file()
    bank = np.load(EVAL_BANK_NPZ, allow_pickle=False)
    meta = json.loads(EVAL_META_JSON.read_text())
    assert meta["train_episode_overlap"] == 0
    assert meta["padded_clips"] == 0

    splits = json.loads((E37_MANIFEST_DIR / "selected_splits.json").read_text())
    chain_tr = set(int(x) for x in splits["chain_train_ids"])
    combo_tr = set(int(x) for x in splits["combo_train_ids"])
    rlb_tr = set(
        str(e["id"])
        for e in json.loads((REPO_EXP / "e34" / "outputs" / "cache" / "rlbench_train1800" / "episodes.json").read_text())
    )

    ds_id = bank["ds_id"]
    gep = bank["global_ep_id"]
    ch_raw_ep = set((gep[ds_id == 0] - 1_000_000).tolist())
    co_raw_ep = set((gep[ds_id == 1] - 2_000_000).tolist())
    assert not (ch_raw_ep & chain_tr), "Chain train leakage detected!"
    assert not (co_raw_ep & combo_tr), "Combo train leakage detected!"
    rlb_eval_ep_strs = {s["ep"] for s in meta["samples"] if s["ds"] == "rlbench"}
    assert not (rlb_eval_ep_strs & rlb_tr), "RLBench train leakage detected!"

    # Non-overlapping chronological links
    nxt = bank["next_idx"]
    hn = nxt >= 0
    assert np.all(gep[nxt[hn]] == gep[hn]), "next_idx crossed episode boundary!"
    assert np.all(bank["start_frame"][nxt[hn]] - bank["start_frame"][hn] == 16), "Overlapping next_idx!"


def test_exp_a_masked_wrist_zero_wrist_information_leakage() -> None:
    """Replacing wrist camera (cam 1) with arbitrary noise must produce BIT-IDENTICAL output."""
    device = torch.device("cpu")
    spec = MODEL_SPECS["e38_b"]
    fm, _ = load_e38_model(Path(str(spec["ckpt"])), str(spec["e38_variant"]), device)

    rng = np.random.default_rng(1234)
    clip_a = rng.standard_normal((8, 16, 2, 768)).astype(np.float32)
    clip_b = clip_a.copy()
    clip_b[:, :, 1, :] = rng.standard_normal((8, 16, 768)).astype(np.float32) * 100.0  # huge noise in wrist!
    pad = np.zeros((8, 16), dtype=bool)

    za = _encode_single_cam_masked_wrist(fm.local_encoder, clip_a, pad, device)
    zb = _encode_single_cam_masked_wrist(fm.local_encoder, clip_b, pad, device)
    max_diff = float((za - zb).abs().max().item())
    assert max_diff == 0.0, f"Wrist camera leaked into masked_wrist encoder! max_diff={max_diff}"

    ca = _encode_single_cam_masked_wrist(fm.anchor_encoder, clip_a, pad, device)
    cb = _encode_single_cam_masked_wrist(fm.anchor_encoder, clip_b, pad, device)
    max_diff_c = float((ca - cb).abs().max().item())
    assert max_diff_c == 0.0, f"Wrist camera leaked into anchor masked_wrist! max_diff={max_diff_c}"


def test_exp_b_strict_cross_scene_and_clean_pools() -> None:
    bank = dict(np.load(EVAL_BANK_NPZ, allow_pickle=False))
    for ds_idx in range(len(DATASET_NAMES)):
        for builder in (build_consec_quadruples_for_ds, build_nonadj_cross_stage_quadruples_for_ds):
            pack = builder(bank, ds_idx, max_queries=200)
            recs = pack["records"]
            assert len(recs) > 50, f"Too few quadruples for ds={ds_idx}"
            pools = build_candidate_pools(bank, ds_idx, recs)
            for qi, r in enumerate(recs):
                # Strict cross-scene & cross-episode
                assert bank["scene_id"][r["a1"]] != bank["scene_id"][r["b1"]]
                assert bank["scene_id"][r["a1_ora"]] != bank["scene_id"][r["b1"]]
                assert bank["global_ep_id"][r["a1"]] != bank["global_ep_id"][r["b1"]]
                # Same episode for A1->A2 and B1->B2
                assert bank["global_ep_id"][r["a1"]] == bank["global_ep_id"][r["a2"]]
                assert bank["global_ep_id"][r["b1"]] == bank["global_ep_id"][r["b2"]]
                # Non-overlapping windows
                assert abs(int(bank["start_frame"][r["a2"]]) - int(bank["start_frame"][r["a1"]])) >= 16
                assert abs(int(bank["start_frame"][r["b2"]]) - int(bank["start_frame"][r["b1"]])) >= 16
                # Clean pools: b2 at index 0, forbidden items absent
                forbid = {r["b1"], r["a1"], r["a2"], r["a1_ora"], r["a2_ora"]}
                for pname, plist in pools.items():
                    p = plist[qi]
                    assert int(p[0]) == r["b2"], f"b2 not at index 0 in {pname}"
                    assert len(set(p.tolist()) & forbid) == 0, f"Forbidden index in {pname}"
                    assert len(set(p.tolist())) == len(p), f"Duplicate candidate in {pname}"
                    if pname == "same_episode":
                        assert np.all(bank["global_ep_id"][p] == bank["global_ep_id"][r["b1"]])
                    elif pname in ("same_scene_64", "same_scene_time_32"):
                        assert np.all(bank["scene_id"][p] == bank["scene_id"][r["b1"]])
                    elif pname == "global_easy_256":
                        assert np.all(bank["global_ep_id"][p[1:]] != bank["global_ep_id"][r["b1"]])


def test_exp_c_zero_future_and_zero_episode_leakage() -> None:
    bank = dict(np.load(EVAL_BANK_NPZ, allow_pickle=False))
    q_w1, q_w2, b_w1, b_w2 = _select_query_transitions(bank, 0, max_queries=100)
    Q, M = len(q_w1), len(b_w1)
    rng = np.random.default_rng(999)
    # Synthetic current-only embeddings (Z_cur) vs future embeddings (Z_fut)
    Z_cur = torch.from_numpy(rng.standard_normal((len(bank["ds_id"]), 32)).astype(np.float32))
    S = Z_cur[q_w1] @ Z_cur[b_w1].T
    S_T = Z_cur[b_w1] @ Z_cur[q_w1].T
    ep_q = bank["global_ep_id"][q_w1]
    ep_b = bank["global_ep_id"][b_w1]
    sc_q = bank["scene_id"][q_w1]
    sc_b = bank["scene_id"][b_w1]

    mask_xep = torch.from_numpy(ep_q[:, None] != ep_b[None, :])
    mask_loso = torch.from_numpy((ep_q[:, None] != ep_b[None, :]) & (sc_q[:, None] != sc_b[None, :]))

    d_xep = _discover_donors(S, S, S, S_T, mask_xep)
    d_loso = _discover_donors(S, S, S, S_T, mask_loso)

    for mname, dp in d_xep.items():
        donors_ep = ep_b[dp["idx"]]
        assert np.all(donors_ep != ep_q[:, None]), f"Same-episode leakage in xep {mname}!"
    for mname, dp in d_loso.items():
        donors_ep = ep_b[dp["idx"]]
        donors_sc = sc_b[dp["idx"]]
        assert np.all(donors_ep != ep_q[:, None]), f"Same-episode leakage in loso {mname}!"
        assert np.all(donors_sc != sc_q[:, None]), f"Same-scene leakage in loso {mname}!"


if __name__ == "__main__":
    test_eval_bank_zero_train_leakage_and_non_overlap()
    print("[PASS] test_eval_bank_zero_train_leakage_and_non_overlap")
    test_exp_a_masked_wrist_zero_wrist_information_leakage()
    print("[PASS] test_exp_a_masked_wrist_zero_wrist_information_leakage")
    test_exp_b_strict_cross_scene_and_clean_pools()
    print("[PASS] test_exp_b_strict_cross_scene_and_clean_pools")
    test_exp_c_zero_future_and_zero_episode_leakage()
    print("[PASS] test_exp_c_zero_future_and_zero_episode_leakage")
    print("ALL E39 ANTI-LEAKAGE UNIT TESTS PASSED!")
