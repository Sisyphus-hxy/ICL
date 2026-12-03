"""Automated anti-leakage, mathematical equivalence, and protocol invariant tests for E26."""

from __future__ import annotations

import json
import numpy as np
import torch

from e23.audit_and_cache import CAL_SPLIT_PATH
from e25.phase_a_retrieval import load_shared_segment_context
from e26 import (
    ALL_METHOD_KEYS,
    CORE_METHOD_KEYS,
    E26_CACHE_DIR,
    E26_EVAL_DIR,
    E26_MODELS_DIR,
    E26_TABLES_DIR,
    LOCAL_TOP_K,
    LOCAL_WINDOW_LEN,
)
from e26.eval_offline import E25_REUSED_KEYS, E26_TRAINED_RUN_KEYS
from e26.model import load_e26_scorer


def test_e26_zero_leakage_caches_and_models() -> None:
    """Verify PCA, S5 compatibility pools, V100 reuse pool, and all checkpoints strictly obey anti-leakage."""
    ctx = load_shared_segment_context()
    ep_folds = ctx["ep_folds"]
    cal_split = json.loads(CAL_SPLIT_PATH.read_text())
    s5_set = set(int(e) for e in cal_split["s5_episode_indices"])

    pca = torch.load(E26_CACHE_DIR / "v100_zop_pca512.pt", map_location="cpu", weights_only=False)
    assert pca["uses_val_or_test"] is False
    assert pca["uses_labels"] is False
    assert pca["num_fit_train_segments"] == 210701
    assert pca["explained_var_512"] > 0.99

    s5 = torch.load(E26_CACHE_DIR / "s5_compat_cache.pt", map_location="cpu", weights_only=False)
    assert s5["uses_u95_actions"] is False
    assert s5["uses_val_actions"] is False
    tr_eps = set(int(e) for e in s5["cal_train"]["seg_ep_ids"].unique().tolist())
    va_eps = set(int(e) for e in s5["cal_val"]["seg_ep_ids"].unique().tolist())
    assert tr_eps.issubset(s5_set)
    assert va_eps.issubset(s5_set)
    assert len(tr_eps & va_eps) == 0
    assert all(ep_folds[e] == "train" for e in tr_eps | va_eps)

    pool = torch.load(E26_CACHE_DIR / "v100_reuse_pool.pt", map_location="cpu", weights_only=False)
    assert pool["uses_actions"] is False
    assert pool["uses_task_or_layout"] is False
    assert pool["uses_val_or_test"] is False
    assert all(ep_folds[int(e)] == "train" for e in pool["seg_ep_ids"].unique().tolist())

    for rk in E26_TRAINED_RUN_KEYS:
        pl = torch.load(E26_MODELS_DIR / rk / "best.pt", map_location="cpu", weights_only=False)
        assert pl["uses_g2_frozen"] is True
        assert pl["uses_u95_actions"] is False
        assert pl["uses_val_actions"] is False


def test_e26_factorized_retrieval_exact_equivalence_and_directionality() -> None:
    """Verify Q_ret @ K_ret.T == R_theta(h_A, h_B) to fp32 precision and genuine directionality."""
    dev = torch.device("cpu")
    model, _ = load_e26_scorer(E26_MODELS_DIR / "e26_compat" / "best.pt", device=dev)
    torch.manual_seed(26)
    x = torch.nn.functional.normalize(torch.randn(32, model.proj_dim), dim=-1)
    hq, hk = model.project_from_x(x)
    s_direct = model.score_matrix(hq, hk)
    qr, kr = model.pack_retrieval_vectors(hq, hk)
    s_fact = qr @ kr.T
    max_diff = float((s_direct - s_fact).abs().max().item())
    assert max_diff < 1e-5, f"Factorized retrieval score mismatch: {max_diff}"

    # Verify directional scorer is genuinely non-symmetric (s(A<-B) != s(B<-A))
    asym = float((s_direct - s_direct.T).abs().mean().item())
    assert asym > 1e-4, f"Expected genuinely directional scorer, got mean |S - S^T| = {asym}"

    # Verify symmetric ablation IS strictly symmetric
    sym_model, _ = load_e26_scorer(E26_MODELS_DIR / "e26_sym" / "best.pt", device=dev)
    hq_s, hk_s = sym_model.project_from_x(x)
    s_sym = sym_model.score_matrix(hq_s, hk_s)
    assert float((s_sym - s_sym.T).abs().max().item()) < 1e-6


def test_e26_retrieval_tables_zero_leakage_and_no_overlap() -> None:
    """Verify all newly generated E26 tables obey zero metadata, zero val/test bank, zero self/overlap."""
    ctx = load_shared_segment_context()
    seg_ep_ids = ctx["seg_ep_ids"]
    anchor_steps = ctx["anchor_steps"]
    ep_folds = ctx["ep_folds"]
    target_eps = sorted(int(e) for e in ctx["target_eps"].tolist())
    mem_lengths = ctx["mem_lengths"]

    e26_new_keys = [k for k in ALL_METHOD_KEYS if k not in E25_REUSED_KEYS]
    for mk in e26_new_keys:
        p = E26_TABLES_DIR / f"{mk}_top8.pt"
        assert p.is_file(), f"Missing E26 retrieval table {p}"
        tbl = torch.load(p, map_location="cpu", weights_only=False)
        assert tbl["uses_task_id"] is False
        assert tbl["uses_layout_id"] is False
        assert tbl["uses_query_future_frames"] is False
        assert tbl["uses_gt_actions_oracle"] is False
        assert tbl["local_top_k"] == LOCAL_TOP_K

        ep_map = tbl["ep_seg_map"]
        assert sorted(ep_map.keys()) == target_eps
        for ep in target_eps:
            arr = ep_map[ep]
            assert arr.shape == (int(mem_lengths[ep]), LOCAL_TOP_K)
            ret_eps = seg_ep_ids[arr]
            assert np.all(ep_folds[ret_eps] == "train"), f"Non-train leaked in {mk}"
            assert np.all(ret_eps != ep), f"Self-episode leaked in {mk}"
            for row in arr:
                r_eps = seg_ep_ids[row]
                if len(set(r_eps.tolist())) < LOCAL_TOP_K:
                    r_st = anchor_steps[row]
                    for i in range(LOCAL_TOP_K):
                        for j in range(i + 1, LOCAL_TOP_K):
                            if r_eps[i] == r_eps[j]:
                                assert abs(int(r_st[i]) - int(r_st[j])) >= LOCAL_WINDOW_LEN


def test_e26_eval_results_complete() -> None:
    res_p = E26_EVAL_DIR / "e26_offline_results.json"
    assert res_p.is_file(), f"Missing evaluation JSON {res_p}"
    res = json.loads(res_p.read_text())
    for mk in CORE_METHOD_KEYS:
        assert mk in res["val_retrieval_metrics"]
        assert mk in res["within_query_spearman"]["methods"]
        assert mk in res["frozen_b1_policy_val"]
    assert "closed_loop_gate" in res
