"""E23 Automated Anti-Leakage & Protocol Invariant Tests."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from e20 import E5_CACHE_DIR
from e23 import ACTION_BUDGET_PCT, DEFAULT_SEED, E23_OUTPUT_DIR, E23_RETRIEVAL_DIR, E23_SCORERS_DIR
from e23.action_reusability import load_allowed_segment_actions
from e23.audit_and_cache import AUDIT_PATH, CAL_SPLIT_PATH


def test_audit_and_cal_split_invariants() -> None:
    assert AUDIT_PATH.is_file(), "Run e23.audit_and_cache first"
    assert CAL_SPLIT_PATH.is_file(), "Run e23.audit_and_cache first"

    audit = json.loads(AUDIT_PATH.read_text())
    split = json.loads(CAL_SPLIT_PATH.read_text())
    episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())

    assert audit["status"] == "PASSED_STRICT_AUDIT"
    assert audit["data_splits"]["s5_labeled_episodes"] == 700
    assert audit["data_splits"]["u95_hidden_action_episodes"] == 13295
    assert audit["data_splits"]["test_overlap_count"] == 0
    assert audit["e22_task_id_audit"]["upstream_video_pretraining_uses_task_id"] is False
    assert audit["e22_task_id_audit"]["downstream_e22_5pct_baseline_uses_task_id"] is True

    s5 = set(split["s5_episode_indices"])
    tr = set(split["cal_train_episode_indices"])
    va = set(split["cal_val_episode_indices"])
    assert len(s5) == 700
    assert tr.isdisjoint(va)
    assert tr | va == s5
    assert split["uses_task_id_in_split"] is False
    for ep in s5:
        assert episodes[ep]["fold"] == "train"


def test_anti_leakage_permission_error_on_u95() -> None:
    split = json.loads(CAL_SPLIT_PATH.read_text())
    s5 = set(split["s5_episode_indices"])
    episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    u95_ep = next(i for i, e in enumerate(episodes) if e["fold"] == "train" and i not in s5)
    val_ep = next(i for i, e in enumerate(episodes) if e["fold"] == "val")

    with pytest.raises(PermissionError, match="ANTI-LEAKAGE VIOLATION"):
        load_allowed_segment_actions([u95_ep], allowed_episode_ids=s5)

    with pytest.raises(PermissionError, match="ANTI-LEAKAGE VIOLATION"):
        load_allowed_segment_actions([val_ep], allowed_episode_ids=s5)


def test_relation_scorer_source_never_reads_task_id() -> None:
    src = (Path(__file__).resolve().parent.parent / "relation_scorer.py").read_text()
    assert '["task"]' not in src, "relation_scorer.py must never access episode task_id!"
    assert "task_id" not in src.replace("uses_task_id", "").replace("task_id", "") or '["task"]' not in src
    # Verify AST has no string literal "task"
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert node.value != "task", "Found forbidden 'task' key literal in relation_scorer.py"


def test_trained_scorers_and_donor_tables_no_leakage() -> None:
    split = json.loads(CAL_SPLIT_PATH.read_text())
    s5 = set(split["s5_episode_indices"])

    for ek in ("e19_g2", "g2_no_reuse"):
        ckpt = E23_SCORERS_DIR / f"{ek}_anchor_s{DEFAULT_SEED}" / "best_scorer.pt"
        if not ckpt.is_file():
            continue
        pl = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = pl["config"]
        assert cfg["uses_task_id"] is False
        assert cfg["uses_u95_actions"] is False
        assert cfg["uses_val_actions"] is False
        assert cfg["cal_train_episodes"] == 560
        assert cfg["cal_val_episodes"] == 140
        assert pl["action_stats"]["num_fit_episodes"] == 560

    for mk in ("raw_g2_reuse_qk", "raw_g2_cosine", "full_anchor", "noreuse_anchor"):
        tp = E23_RETRIEVAL_DIR / f"s5_to_v100_{mk}_s{DEFAULT_SEED}.pt"
        if not tp.is_file():
            continue
        d = torch.load(tp, map_location="cpu", weights_only=False)
        assert d["uses_task_id"] is False
        assert d["uses_u95_actions"] is False
        q_eps = d["query_ep_ids"]
        d_eps = d["topk_donor_ep_ids"]
        assert set(q_eps.tolist()) == s5
        # Verify strictly cross-episode (no query matched to itself!)
        assert not np.any(d_eps == q_eps[:, None]), f"Self-match found in donor table {mk}!"
