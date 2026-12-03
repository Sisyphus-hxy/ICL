"""Automated Anti-Leakage, Slot-Permutation & Retrieval-Parity Tests for E24-C."""

from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F

from e20 import DENSE_CACHE_DIR, E5_CACHE_DIR, STAGE2_MEM_H_DIR
from e22.subsets import SUBSET_MANIFEST_PATH, load_subset_episode_indices
from e23 import E23_CACHE_DIR
from e24.phase_b_retrieval import E24_PHASE_B_TABLES_DIR
from e24_c import E24_C_TABLES_DIR


def test_e24_c_banks_and_tables_anti_leakage() -> None:
    episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    mem_lengths = np.load(STAGE2_MEM_H_DIR / "mem_lengths.npy", allow_pickle=False)
    seg_ep_ids = np.repeat(np.arange(len(episodes), dtype=np.int64), mem_lengths)
    s5_set = set(load_subset_episode_indices(5, manifest_path=SUBSET_MANIFEST_PATH))

    full_bank = torch.load(
        E24_PHASE_B_TABLES_DIR / "v100_seg_bank_e19_g2_fp16.pt", map_location="cpu", weights_only=False
    )
    for bname in ("v100_seg_bank_g2_no_reuse_fp16.pt", "v100_seg_bank_clip_16f_mean_fp16.pt"):
        bk = torch.load(E24_C_TABLES_DIR / bname, map_location="cpu", weights_only=False)
        assert bk["uses_u95_actions"] is False
        assert bk["uses_val_or_test_segments"] is False
        assert np.array_equal(bk["train_global_seg_idx"], full_bank["train_global_seg_idx"])
        assert np.array_equal(bk["bank_ep_ids"], full_bank["bank_ep_ids"])

    for fname, expect_cross in (
        ("b3_noreuse_top8.pt", True),
        ("b4_clip_16f_mean_top8.pt", True),
        ("b1_nometa_top8.pt", False),
    ):
        tbl = torch.load(E24_C_TABLES_DIR / fname, map_location="cpu", weights_only=False)
        assert tbl["uses_u95_actions"] is False
        assert tbl["uses_query_future_frames"] is False
        assert tbl["strict_cross_task"] is expect_cross
        assert tbl["strict_cross_layout"] is expect_cross
        ep_map = tbl["ep_seg_map"]
        assert s5_set.issubset(set(ep_map.keys()))
        for ep in sorted(ep_map.keys())[:100]:
            qt = episodes[ep]["task"]
            ql = episodes[ep]["layout"]
            ret_eps = seg_ep_ids[ep_map[ep]].reshape(-1)
            for re in np.unique(ret_eps).tolist():
                assert episodes[re]["fold"] == "train"
                assert int(re) != int(ep)
                if expect_cross:
                    assert episodes[re]["task"] != qt
                    assert episodes[re]["layout"] != ql


def test_b5_slot_permutation_preserves_multiset_and_padding() -> None:
    """Verify B5 permutation keeps exact multiset of B1 clips in 0..ml-1 and zero padding beyond ml."""
    from e24_c.train_phase_c import E24CTransferBank

    # Test `_permute_valid_slots` logic with a minimal mock
    class _Dummy:
        def __init__(self) -> None:
            self.mem_lengths_np = np.array([5, 3], dtype=np.int32)

        _permute_valid_slots = E24CTransferBank._permute_valid_slots

    dummy = _Dummy()
    B, M_max = 2, 6
    b_aug = torch.zeros(B, M_max, 4, 768)
    for m in range(5):
        b_aug[0, m] = float(m + 1)
    for m in range(3):
        b_aug[1, m] = float(10 + m)
    rng = np.random.default_rng(24555)
    shuf = dummy._permute_valid_slots(b_aug, np.array([0, 1]), rng)

    # Padding positions must remain strictly 0
    assert torch.all(shuf[0, 5:] == 0.0)
    assert torch.all(shuf[1, 3:] == 0.0)
    # Valid multisets must match exactly
    assert sorted(shuf[0, :5, 0, 0].tolist()) == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert sorted(shuf[1, :3, 0, 0].tolist()) == [10.0, 11.0, 12.0]


def test_clip_16f_mean_retrieval_parity() -> None:
    """Verify online clip_16f_mean computation matches cached bank vectors on a training episode."""
    episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    frame_feats = np.load(DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    frame_offs = np.load(DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    ep_lens = np.load(DENSE_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    mem_offs = np.load(STAGE2_MEM_H_DIR / "mem_offsets.npy", allow_pickle=False)
    mem_lens = np.load(STAGE2_MEM_H_DIR / "mem_lengths.npy", allow_pickle=False)
    anc_steps = np.load(STAGE2_MEM_H_DIR / "mem_anchor_steps.npy", allow_pickle=False)

    bank = torch.load(
        E24_C_TABLES_DIR / "v100_seg_bank_clip_16f_mean_fp16.pt", map_location="cpu", weights_only=False
    )
    ep = int(bank["bank_ep_ids"][0])
    assert episodes[ep]["fold"] == "train"
    T = int(ep_lens[ep])
    feats = torch.from_numpy(frame_feats[int(frame_offs[ep]) : int(frame_offs[ep]) + T].copy()).float()
    lo, ln = int(mem_offs[ep]), int(mem_lens[ep])
    anc = anc_steps[lo : lo + ln]
    offs = torch.arange(16, dtype=torch.long)[None, :]
    idx16 = torch.from_numpy(anc.astype(np.int64))[:, None] + offs
    pad = idx16 >= T
    f16 = feats[idx16.clamp_max(T - 1)]
    vm = (~pad).float()[:, :, None, None]
    q_feat = (f16 * vm).sum(dim=1) / vm.sum(dim=1).clamp_min(1.0)
    q_u = F.normalize((q_feat - bank["z_mean"].unsqueeze(0)).reshape(ln, -1), dim=-1).half()

    # Exact self-segment should achieve cosine ~ 1.0 against its own bank row
    g_idxs = np.arange(lo, lo + ln)
    bank_rows = np.searchsorted(bank["train_global_seg_idx"], g_idxs)
    self_cos = (q_u.float() * bank["b_bank_unit_fp16"][bank_rows].float()).sum(dim=-1)
    assert torch.all(self_cos > 0.999)
