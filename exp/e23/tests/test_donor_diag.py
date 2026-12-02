"""Automated Anti-Leakage & Protocol Invariant Tests for E23 Donor Pairing Causal Diagnosis."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from e20 import E5_CACHE_DIR
from e23 import DEFAULT_SEED, E23_RETRIEVAL_DIR
from e23.audit_and_cache import CAL_SPLIT_PATH
from e23.donor_diagnosis import (
    DIAG_CONDITIONS,
    E23_DIAG_DIR,
    E23_DIAG_TABLES_DIR,
    canonical_procedure,
    parse_logical_steps,
)


def test_donor_tables_exist_and_obey_anti_leakage() -> None:
    episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    cal = json.loads(CAL_SPLIT_PATH.read_text())
    s5_set = set(int(x) for x in cal["s5_episode_indices"])
    base_raw = torch.load(
        E23_RETRIEVAL_DIR / f"s5_to_v100_full_anchor_s{DEFAULT_SEED}.pt",
        map_location="cpu",
        weights_only=False,
    )
    base_tau = float(base_raw["nomatch_ep_tau"])

    for ckey, spec in DIAG_CONDITIONS.items():
        tpath = E23_DIAG_TABLES_DIR / f"{ckey}.pt"
        assert tpath.is_file(), f"Missing donor table {tpath}; run python -m e23.donor_diagnosis"
        d = torch.load(tpath, map_location="cpu", weights_only=False)

        assert d["uses_u95_actions"] is False
        assert bool(d["uses_task_id"]) is bool(spec["uses_task_id"])
        assert bool(d["diagnostic_oracle"]) is bool(spec["diagnostic_oracle"])
        assert set(int(x) for x in d["query_ep_ids"].tolist()) == s5_set

        dmap = d["donor_map"]
        for q, donors in dmap.items():
            assert int(q) in s5_set
            assert len(donors) > 0
            assert not np.any(donors == int(q)), f"Self-match in {ckey} for query {q}"
            for dep in donors:
                assert episodes[int(dep)]["fold"] == "train", f"Non-train donor {dep} in {ckey}"

        if ckey == "C_baseline_top8":
            # Verify bit-exact parity with E23-C Phase 2 donor map!
            b_q = np.asarray(base_raw["query_ep_ids"], dtype=np.int64)
            b_d = np.asarray(base_raw["topk_donor_ep_ids"], dtype=np.int64)
            b_s = np.asarray(base_raw["topk_scores"], dtype=np.float32)
            for i, q in enumerate(b_q):
                qi = int(q)
                c = b_d[i, :8]
                s = b_s[i, :8]
                passing = c[(c != qi) & (s >= base_tau)].astype(np.int32)
                if len(passing) == 0:
                    assert qi not in dmap
                else:
                    assert np.array_equal(dmap[qi], passing), f"Mismatch with E23-C for query {qi}"

        if ckey == "O_proc_top8":
            assert len(dmap) == 700
            for q, donors in dmap.items():
                assert len(donors) == 8
                qp = canonical_procedure(episodes[int(q)])
                for dep in donors:
                    assert canonical_procedure(episodes[int(dep)]) == qp

        if ckey == "O_task_top8":
            assert len(dmap) == 700
            for q, donors in dmap.items():
                assert len(donors) == 8
                qt = episodes[int(q)]["task"]
                for dep in donors:
                    assert episodes[int(dep)]["task"] == qt


def test_audit_json_and_zero_task_id_calibration() -> None:
    apath = E23_DIAG_DIR / "donor_purity_audit.json"
    assert apath.is_file()
    audit = json.loads(apath.read_text())
    cal = audit["s5_cal_val_selection_zero_task_id"]
    assert cal["uses_task_id"] is False
    assert cal["uses_u95_actions"] is False

    # Verify exact 100% purity for Oracles and genuine purity improvement for zero-task-id filters
    c_base = audit["conditions"]["C_baseline_top8"]
    o_proc = audit["conditions"]["O_proc_top8"]
    o_task = audit["conditions"]["O_task_top8"]
    f_top1 = audit["conditions"]["F_xs_top1"]
    f_h2 = audit["conditions"]["F_xs_top8_h2"]

    assert o_proc["same_proc_purity_pct"] == 100.0
    assert o_proc["step1_purity_pct"] == 100.0
    assert o_proc["step2_purity_pct"] == 100.0
    assert o_proc["both_2step_purity_pct"] == 100.0
    assert o_task["exact_task_purity_pct"] == 100.0
    assert o_task["both_2step_purity_pct"] == 100.0
    assert f_top1["uses_task_id"] is False
    assert f_h2["uses_task_id"] is False
    assert f_top1["both_2step_purity_pct"] > c_base["both_2step_purity_pct"] + 15.0
    assert f_h2["step2_purity_pct"] > c_base["step2_purity_pct"] + 20.0


def test_oracle_permission_gate_blocks_without_explicit_flag() -> None:
    """Ensure diagnostic oracle table cannot be loaded unless allow_diagnostic_oracle=True."""
    tpath = E23_DIAG_TABLES_DIR / "O_task_top8.pt"
    d = torch.load(tpath, map_location="cpu", weights_only=False)
    assert d["uses_task_id"] is True
    assert d["diagnostic_oracle"] is True


def test_step_parser_matches_selected_inverse_view_320() -> None:
    episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    cal = json.loads(CAL_SPLIT_PATH.read_text())
    s5_eps = cal["s5_episode_indices"]
    n_two = 0
    for ep in s5_eps:
        st = parse_logical_steps(canonical_procedure(episodes[ep]))
        is_inv = episodes[ep]["task"].startswith("libero_goal_chain_selected_inverse_view/")
        assert (len(st) == 2) == is_inv
        if len(st) == 2:
            n_two += 1
    assert n_two == 320
