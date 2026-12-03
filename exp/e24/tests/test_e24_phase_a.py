"""Automated Anti-Leakage, Donor-Identicality & Protocol-Invariant Tests for E24 Phase A."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pytest
import torch

from e5.eval_libero_chain import get_chain_tasks
from e20 import E5_CACHE_DIR
from e22.encoders import load_e22_frozen_encoder
from e22.subsets import SUBSET_MANIFEST_PATH, load_subset_episode_indices
from e23.donor_diagnosis import E23_DIAG_TABLES_DIR
from e24 import (
    E24_PHASE_A_DIR,
    E24_TABLES_DIR,
    FIXED_DONOR_K,
    PHASE_A_CONDITIONS,
)


def _load_table(fname: str):
    path = E24_TABLES_DIR / fname
    assert path.is_file(), f"Missing E24 donor table {path}; run python -m e24.donor_tables"
    return torch.load(path, map_location="cpu", weights_only=False)


def test_donor_tables_anti_leakage_and_fixed_k() -> None:
    """Verify zero U95% action usage, zero val/test leakage, zero self-matches, exact K=8 slots."""
    episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    s5_eps = load_subset_episode_indices(5, manifest_path=SUBSET_MANIFEST_PATH)
    s5_set = set(s5_eps)
    test_tasks = set(get_chain_tasks())

    for row in episodes:
        t = str(row["task"])
        assert t not in test_tasks and t.split("/")[-1] not in test_tasks

    for fname in ("s5_oracle_task_k8.pt", "v100_oracle_task_k8.pt", "v100_oracle_task_matchu_k8.pt"):
        tbl = _load_table(fname)
        assert tbl["uses_u95_actions"] is False
        assert tbl["uses_task_id"] is True
        assert tbl["diagnostic_oracle"] is True
        assert int(tbl["fixed_slot_k"]) == FIXED_DONOR_K
        assert set(int(x) for x in tbl["query_ep_ids"].tolist()) == s5_set

        dmap = tbl["donor_map"]
        assert set(int(k) for k in dmap.keys()) == s5_set
        for q, donors in dmap.items():
            assert len(donors) == FIXED_DONOR_K, f"{fname} q={q} len={len(donors)} != {FIXED_DONOR_K}"
            assert not np.any(donors == int(q)), f"Self-match in {fname} for query {q}"
            qt = episodes[int(q)]["task"]
            for dep in donors.tolist():
                assert episodes[int(dep)]["fold"] == "train", f"Non-train donor {dep} in {fname}"
                assert episodes[int(dep)]["task"] == qt, f"Task mismatch in Oracle-Task table {fname}"
                if fname == "s5_oracle_task_k8.pt":
                    assert int(dep) in s5_set, f"Non-S5 donor {dep} leaked into S5 table!"


def test_exact_parity_with_e23_otask_top8() -> None:
    """Verify V100 donor IDs and slot order are bit-identical to E23 O_task_top8.pt."""
    v100 = _load_table("v100_oracle_task_k8.pt")
    e23 = torch.load(E23_DIAG_TABLES_DIR / "O_task_top8.pt", map_location="cpu", weights_only=False)
    assert set(v100["donor_map"].keys()) == set(e23["donor_map"].keys())
    for q, arr in e23["donor_map"].items():
        assert np.array_equal(v100["donor_map"][int(q)], np.asarray(arr, dtype=np.int32))
        assert len(set(arr.tolist())) == FIXED_DONOR_K


def test_identical_donors_across_encoders_per_pool() -> None:
    """Verify G2-NoReuse and G2 Full reference the exact same donor table under each pool."""
    assert PHASE_A_CONDITIONS["A_noreuse_s5_k8"].table_filename == PHASE_A_CONDITIONS["C_full_s5_k8"].table_filename
    assert PHASE_A_CONDITIONS["B_noreuse_v100_k8"].table_filename == PHASE_A_CONDITIONS["D_full_v100_k8"].table_filename
    assert (
        PHASE_A_CONDITIONS["B_ctrl_noreuse_v100_matchu"].table_filename
        == PHASE_A_CONDITIONS["D_ctrl_full_v100_matchu"].table_filename
    )


def test_matched_unique_donor_control_exact_parity_with_s5() -> None:
    """Verify V100-MatchedU matches S5's exact per-query unique donor count u(q) and repetition rate."""
    s5 = _load_table("s5_oracle_task_k8.pt")
    v100 = _load_table("v100_oracle_task_k8.pt")
    ctrl = _load_table("v100_oracle_task_matchu_k8.pt")

    s5_set = set(int(x) for x in s5["query_ep_ids"].tolist())
    n_u95_pairs = 0
    n_tot_pairs = 0
    for q in sorted(s5_set):
        u_s5 = len(set(s5["donor_map"][q].tolist()))
        u_ctrl = len(set(ctrl["donor_map"][q].tolist()))
        assert u_ctrl == u_s5, f"Unique donor count mismatch for query {q}: ctrl={u_ctrl} vs s5={u_s5}"
        # Verify ctrl unique donors are exact top-u prefix of V100 table
        assert np.array_equal(ctrl["unique_donor_map"][q], v100["donor_map"][q][:u_s5])
        # Verify exact uniform weights in the K=8 slots
        cnt_s5 = Counter(s5["donor_map"][q].tolist())
        cnt_ctrl = Counter(ctrl["donor_map"][q].tolist())
        assert sorted(cnt_s5.values()) == sorted(cnt_ctrl.values())
        for d in ctrl["donor_map"][q].tolist():
            n_tot_pairs += 1
            if int(d) not in s5_set:
                n_u95_pairs += 1

    assert s5["repetition_stats"]["slot_repetition_rate_mean_pct"] == ctrl["repetition_stats"]["slot_repetition_rate_mean_pct"]
    assert s5["repetition_stats"]["unique_donors_per_query_mean"] == ctrl["repetition_stats"]["unique_donors_per_query_mean"]
    assert n_u95_pairs / n_tot_pairs > 0.90, "V100-MatchedU should draw >90% pairs from U95%!"


def test_identical_rng_slot_sampling_across_pools() -> None:
    """Verify fixed K=8 yields identical RNG draw indices across all pools in sample_epoch_schedule."""
    s5 = _load_table("s5_oracle_task_k8.pt")["donor_map"]
    v100 = _load_table("v100_oracle_task_k8.pt")["donor_map"]
    ctrl = _load_table("v100_oracle_task_matchu_k8.pt")["donor_map"]

    q_list = sorted(s5.keys())
    def _sim_slot_indices(dmap, seed=42, epoch=1):
        rng = np.random.default_rng([seed, epoch, 6262])
        order = rng.permutation(len(q_list))
        is_self = rng.random(len(q_list)) < 0.025
        slots = [int(rng.integers(0, len(dmap[q_list[i]]))) if not is_self[k] else -1 for k, i in enumerate(order)]
        return order, is_self, slots

    o1, s1, sl1 = _sim_slot_indices(s5)
    o2, s2, sl2 = _sim_slot_indices(v100)
    o3, s3, sl3 = _sim_slot_indices(ctrl)
    assert np.array_equal(o1, o2) and np.array_equal(o2, o3)
    assert np.array_equal(s1, s2) and np.array_equal(s2, s3)
    assert sl1 == sl2 == sl3


def test_frozen_encoders_load_and_have_zero_trainable_params() -> None:
    """Verify both E22 frozen encoders load strictly frozen with 0 trainable params."""
    for mkey in ("e19_g2", "g2_no_reuse"):
        enc = load_e22_frozen_encoder(mkey, device="cpu")
        assert enc is not None
        assert sum(p.numel() for p in enc.parameters() if p.requires_grad) == 0
        assert sum(p.numel() for p in enc.parameters()) > 40_000_000


def test_donor_audit_json_exists_and_clean() -> None:
    audit_path = E24_PHASE_A_DIR / "donor_audit.json"
    assert audit_path.is_file()
    audit = json.loads(audit_path.read_text())
    assert audit["s5_num_queries"] == 700
    assert audit["v100_num_train_videos"] == 13995
    assert audit["u95_num_unlabeled_videos"] == 13295
    assert audit["ranking_transparency"]["e23_otask_top8_bit_exact_parity"] is True
    assert audit["tables"]["s5_oracle_task_k8"]["u95_donor_fraction_pct"] == 0.0
    assert audit["tables"]["v100_oracle_task_k8"]["exact_task_purity_pct"] == 100.0
    assert audit["tables"]["v100_oracle_task_matchu_k8"]["exact_task_purity_pct"] == 100.0


def test_trainer_hyperparameter_parity_with_e22_e23() -> None:
    """Verify E24 Phase A training & validation defaults match E22/E23 bit-identically."""
    import sys
    from e23.train_donor_diag import parse_args as parse_e23
    from e24.train_phase_a import parse_args as parse_e24

    orig_argv = list(sys.argv)
    try:
        sys.argv = ["prog", "--condition", "O_task_top8"]
        a23 = vars(parse_e23())
        sys.argv = ["prog", "--condition", "D_full_v100_k8"]
        a24 = vars(parse_e24())
    finally:
        sys.argv = orig_argv

    for key in (
        "total_steps",
        "val_every_steps",
        "batch_size",
        "val_batch_size",
        "val_ddim_samples",
        "val_seed",
        "lr",
        "min_lr",
        "warmup_steps",
        "beta1",
        "beta2",
        "weight_decay",
        "grad_clip",
        "ema_decay",
        "self_ratio",
        "dropout",
        "seed",
    ):
        assert a24[key] == a23[key], f"Hyperparameter mismatch on {key}: e24={a24[key]} vs e23={a23[key]}"

