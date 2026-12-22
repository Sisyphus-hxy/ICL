#!/usr/bin/env python3
"""D12 Statistical Analysis, Consistency Assertions & Multi-Seed Variance Decomposition Utilities.

Strictly distinguishes:
  - Within-seed episode sampling uncertainty (paired Bootstrap & Exact McNemar on N=1,000 shared episodes)
  - Policy training seed variance (Mean +/- Sample Std [ddof=1] across S=3 independent training seeds)
Never pools 3 seeds x 1,000 episodes as 3,000 independent observations.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest


def benjamini_hochberg(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        idx = int(order[rank])
        val = min(prev, float(pvals[idx]) * m / float(rank + 1))
        q[idx] = val
        prev = val
    return [round(float(x), 6) for x in q]


def paired_episode_test(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 12001,
) -> Dict[str, Any]:
    """Exact two-sided McNemar test + paired Bootstrap 95% CI on identical episodes."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    assert len(a) == len(b) and len(a) > 0
    n = len(a)
    diff_pp = float((a.mean() - b.mean()) * 100.0)
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    p_mcn = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    db = (a[idx].mean(axis=1) - b[idx].mean(axis=1)) * 100.0
    ci95 = [round(float(np.percentile(db, 2.5)), 2), round(float(np.percentile(db, 97.5)), 2)]
    return {
        "n": int(n),
        "a_pct": round(float(a.mean() * 100.0), 2),
        "b_pct": round(float(b.mean() * 100.0), 2),
        "diff_pp": round(diff_pp, 2),
        "ci95_pp": ci95,
        "n10": n10,
        "n01": n01,
        "mcnemar_p": round(p_mcn, 6),
    }


def load_eval_run(eval_dir: Path, benchmark: str) -> Optional[Dict[str, Any]]:
    """Load & strictly verify one N=1,000 + CF + NoDemo eval directory."""
    eval_dir = Path(eval_dir)
    if not (eval_dir / "default" / "rollout_results.csv").is_file() or not (
        eval_dir / "shifted" / "rollout_results.csv"
    ).is_file():
        return None

    def _read_csv(proto: str) -> List[Dict[str, Any]]:
        p = eval_dir / proto / "rollout_results.csv"
        if not p.is_file():
            return []
        with open(p) as f:
            rows = list(csv.DictReader(f))
        rows.sort(key=lambda r: (r["task"], int(r["layout"])))
        return rows

    def _read_json(proto: str) -> Optional[Dict[str, Any]]:
        p = eval_dir / proto / "test_summary.json"
        return json.loads(p.read_text()) if p.is_file() else None

    rows_def = _read_csv("default")
    rows_shf = _read_csv("shifted")
    rows_cf = _read_csv("counterfactual")
    rows_nd = _read_csv("no_demo")
    sum_def = _read_json("default")
    sum_shf = _read_json("shifted")
    sum_cf = _read_json("counterfactual")
    sum_nd = _read_json("no_demo")

    rows_pooled = [("default", r) for r in rows_def] + [("shifted", r) for r in rows_shf]
    N = len(rows_pooled)
    assert N == 1000, f"Expected N=1000 pooled trials in {eval_dir}, got {N}"

    if benchmark == "combination":
        succ = np.array([1 if str(r["success"]).lower() == "true" else 0 for _, r in rows_pooled], dtype=np.int64)
        ftypes = [r["failure_type"] for _, r in rows_pooled]
        fc = Counter(ftypes)
        tasks = [r["task"] for _, r in rows_pooled]
        is_bib = np.array(["bowl_in_bowl" in str(r.get("category", "")) for _, r in rows_pooled], dtype=bool)
        is_def = np.array([p == "default" for p, _ in rows_pooled], dtype=bool)

        # Consistency assertions
        assert sum(fc.values()) == N, f"Failure count sum mismatch in {eval_dir}"
        assert fc["success"] == int(succ.sum()), f"Success count mismatch in {eval_dir}"
        assert int(is_bib.sum()) == 300 and int((~is_bib).sum()) == 700, f"BiB/Non-BiB split mismatch in {eval_dir}"
        if sum_def is not None:
            assert int(sum_def["successes"]) == int(succ[is_def].sum())
        if sum_shf is not None:
            assert int(sum_shf["successes"]) == int(succ[~is_def].sum())

        per_task: Dict[str, Dict[str, Any]] = {}
        uniq_tasks = sorted(set(tasks))
        for t in uniq_tasks:
            m = np.array([x == t for x in tasks], dtype=bool)
            tc = Counter(ft for ft, fl in zip(ftypes, m) if fl)
            per_task[t] = {
                "n": int(m.sum()),
                "succ": int(succ[m].sum()),
                "sr_pct": round(float(succ[m].mean() * 100.0), 2),
                "is_bib": bool(is_bib[m][0]),
                "wb": int(tc["wrong_bowl_grasped"]),
                "wp": int(tc["grasped_wrong_place_or_drop"]),
                "ng": int(tc["never_grasped_approach_fail"]),
            }
        assert sum(v["succ"] for v in per_task.values()) == int(succ.sum())
        assert sum(v["succ"] for v in per_task.values() if v["is_bib"]) == int(succ[is_bib].sum())

        clean_grasp = int(fc["success"] + fc["grasped_wrong_place_or_drop"])
        post_grasp_csr = 100.0 * int(succ.sum()) / max(clean_grasp, 1)

        cf_sr = round(100.0 * sum(1 for r in rows_cf if str(r["success"]).lower() == "true") / max(len(rows_cf), 1), 2) if rows_cf else None
        nd_sr = round(100.0 * sum(1 for r in rows_nd if str(r["success"]).lower() == "true") / max(len(rows_nd), 1), 2) if rows_nd else None

        return {
            "benchmark": "combination",
            "eval_dir": str(eval_dir),
            "n": N,
            "succ_vec": succ,
            "ftype_list": ftypes,
            "task_list": tasks,
            "is_bib": is_bib,
            "is_def": is_def,
            "sr_pct": round(float(succ.mean() * 100.0), 2),
            "default_sr_pct": round(float(succ[is_def].mean() * 100.0), 2),
            "shifted_sr_pct": round(float(succ[~is_def].mean() * 100.0), 2),
            "def_minus_shf_pp": round(float((succ[is_def].mean() - succ[~is_def].mean()) * 100.0), 2),
            "bib_sr_pct": round(float(succ[is_bib].mean() * 100.0), 2),
            "nonbib_sr_pct": round(float(succ[~is_bib].mean() * 100.0), 2),
            "bib_succ": int(succ[is_bib].sum()),
            "nonbib_succ": int(succ[~is_bib].sum()),
            "clean_grasp_pct": round(100.0 * clean_grasp / N, 2),
            "post_grasp_csr_pct": round(post_grasp_csr, 2),
            "wb": int(fc["wrong_bowl_grasped"]),
            "wp": int(fc["grasped_wrong_place_or_drop"]),
            "ng": int(fc["never_grasped_approach_fail"]),
            "cf_sr_pct": cf_sr,
            "no_demo_sr_pct": nd_sr,
            "per_task": per_task,
        }

    # Goal Chain
    succ = np.array([1 if str(r["demo_following_success"]).lower() == "true" else 0 for _, r in rows_pooled], dtype=np.int64)
    step1 = np.array([1 if str(r["step1_ever"]).lower() == "true" else 0 for _, r in rows_pooled], dtype=np.int64)
    ftypes = [r["failure_type"] for _, r in rows_pooled]
    fc = Counter(ftypes)
    tasks = [r["task"] for _, r in rows_pooled]
    is_def = np.array([p == "default" for p, _ in rows_pooled], dtype=bool)

    assert sum(fc.values()) == N, f"Failure count sum mismatch in {eval_dir}"
    assert fc["success"] == int(succ.sum()), f"Success count mismatch in {eval_dir}"
    if sum_def is not None:
        assert int(sum_def["demo_following_successes"]) == int(succ[is_def].sum())
    if sum_shf is not None:
        assert int(sum_shf["demo_following_successes"]) == int(succ[~is_def].sum())

    per_task = {}
    for t in sorted(set(tasks)):
        m = np.array([x == t for x in tasks], dtype=bool)
        s1_t = int(step1[m].sum())
        per_task[t] = {
            "n": int(m.sum()),
            "succ": int(succ[m].sum()),
            "sr_pct": round(float(succ[m].mean() * 100.0), 2),
            "step1_ever": s1_t,
            "step1_pct": round(float(step1[m].mean() * 100.0), 2),
            "s2_given_s1_pct": round(100.0 * int(succ[m].sum()) / max(s1_t, 1), 2),
        }
    assert sum(v["succ"] for v in per_task.values()) == int(succ.sum())

    n_s1 = int(step1.sum())
    s2_given_s1 = 100.0 * int(succ.sum()) / max(n_s1, 1)
    cf_dfr = round(100.0 * sum(1 for r in rows_cf if str(r["demo_following_success"]).lower() == "true") / max(len(rows_cf), 1), 2) if rows_cf else None
    cf_orig = round(100.0 * sum(1 for r in rows_cf if str(r["orig_task_success"]).lower() == "true") / max(len(rows_cf), 1), 2) if rows_cf else None
    nd_sr = round(100.0 * sum(1 for r in rows_nd if str(r["demo_following_success"]).lower() == "true") / max(len(rows_nd), 1), 2) if rows_nd else None

    return {
        "benchmark": "chain",
        "eval_dir": str(eval_dir),
        "n": N,
        "succ_vec": succ,
        "step1_vec": step1,
        "ftype_list": ftypes,
        "task_list": tasks,
        "is_def": is_def,
        "sr_pct": round(float(succ.mean() * 100.0), 2),
        "default_sr_pct": round(float(succ[is_def].mean() * 100.0), 2),
        "shifted_sr_pct": round(float(succ[~is_def].mean() * 100.0), 2),
        "def_minus_shf_pp": round(float((succ[is_def].mean() - succ[~is_def].mean()) * 100.0), 2),
        "step1_ever_pct": round(float(step1.mean() * 100.0), 2),
        "s2_given_s1_pct": round(s2_given_s1, 2),
        "s1_to": int(fc["step1_only_timeout"]),
        "s1_reg": int(fc["step1_regressed"]),
        "grasp_no_sg": int(fc["grasped_no_subgoal"]),
        "ng": int(fc["never_grasped_or_approach_fail"]),
        "cf_dfr_pct": cf_dfr,
        "cf_orig_sr_pct": cf_orig,
        "no_demo_sr_pct": nd_sr,
        "per_task": per_task,
    }


def chain_both_step1_decomp(run_a: Dict[str, Any], run_b: Dict[str, Any]) -> Dict[str, Any]:
    """Exact 2x2 Step-1 selection-bias decomposition for Goal Chain (B relative to Ref A)."""
    s1_a = run_a["step1_vec"]
    s1_b = run_b["step1_vec"]
    y_a = run_a["succ_vec"]
    y_b = run_b["succ_vec"]

    both = (s1_a == 1) & (s1_b == 1)
    a_only = (s1_a == 1) & (s1_b == 0)
    b_only = (s1_a == 0) & (s1_b == 1)
    neither = (s1_a == 0) & (s1_b == 0)
    assert int(both.sum() + a_only.sum() + b_only.sum() + neither.sum()) == len(y_a)

    raw_a = float(y_a[s1_a == 1].mean() * 100.0)
    raw_b = float(y_b[s1_b == 1].mean() * 100.0)
    raw_diff = raw_b - raw_a

    paired_both = paired_episode_test(y_b[both], y_a[both])
    true_diff = paired_both["diff_pp"]
    sel_bias = raw_diff - true_diff
    return {
        "both_s1": int(both.sum()),
        "a_only_s1": int(a_only.sum()),
        "b_only_s1": int(b_only.sum()),
        "neither_s1": int(neither.sum()),
        "raw_s2_given_s1_a_pct": round(raw_a, 2),
        "raw_s2_given_s1_b_pct": round(raw_b, 2),
        "raw_s2_given_s1_diff_pp": round(raw_diff, 2),
        "both_s1_paired": paired_both,
        "selection_bias_pp": round(sel_bias, 2),
    }


def multiseed_summary(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    se = std / math.sqrt(len(arr)) if len(arr) > 1 else 0.0
    return {
        "n_seeds": int(len(arr)),
        "mean": round(mean, 2),
        "std": round(std, 2),
        "se": round(se, 2),
        "min": round(float(arr.min()), 2),
        "max": round(float(arr.max()), 2),
    }


def decompose_episode_vs_seed_variance(succ_matrix: np.ndarray) -> Dict[str, float]:
    """Decompose S x N binary rollout matrix into episode sampling vs policy training seed variance.

    succ_matrix: shape (S, N) where S = number of training seeds (e.g. 3), N = 1,000 shared episodes.
    """
    S, N = succ_matrix.shape
    seed_means = succ_matrix.mean(axis=1) * 100.0  # (S,)
    ep_means = succ_matrix.mean(axis=0)            # (N,)
    grand_p = float(succ_matrix.mean())

    # 1. Observed between-seed SD across the S training seeds
    seed_sd_pp = float(seed_means.std(ddof=1)) if S > 1 else 0.0
    # 2. Expected single-seed binomial episode sampling SE: sqrt(p(1-p)/N) * 100
    ep_binom_se_pp = math.sqrt(grand_p * (1.0 - grand_p) / max(N, 1)) * 100.0
    # 3. Pairwise cross-seed episode disagreement rate on identical episodes (captures seed sensitivity!)
    disagree = []
    for i in range(S):
        for j in range(i + 1, S):
            disagree.append(float(np.mean(succ_matrix[i] != succ_matrix[j]) * 100.0))
    mean_disagree_pp = float(np.mean(disagree)) if disagree else 0.0
    # 4. Random-effects ANOVA decomposition:
    #    Within-episode cross-seed variance (average Bernoulli variance across seeds for fixed episode)
    ep_within_var = float(np.mean(np.var(succ_matrix, axis=0, ddof=1))) if S > 1 else 0.0
    #    Expected random fluctuation of seed mean from episode-level policy flip noise alone: sqrt(ep_within_var / N)*100
    #    Excess coherent seed-level shift variance: max(0, Var(seed_means) - ep_within_var/N * 10000)
    seed_var_obs = float(seed_means.var(ddof=1)) if S > 1 else 0.0
    flip_noise_var = ep_within_var / max(N, 1) * 10000.0
    true_seed_shift_sd_pp = math.sqrt(max(0.0, seed_var_obs - flip_noise_var))
    # Fraction of episodes always-succeed, always-fail, or seed-sensitive
    always_succ = float(np.mean(ep_means == 1.0) * 100.0)
    always_fail = float(np.mean(ep_means == 0.0) * 100.0)
    seed_sensitive = float(np.mean((ep_means > 0.0) & (ep_means < 1.0)) * 100.0)

    return {
        "n_seeds": int(S),
        "n_episodes": int(N),
        "grand_sr_pct": round(grand_p * 100.0, 2),
        "between_seed_sd_pp": round(seed_sd_pp, 2),
        "true_coherent_seed_sd_pp": round(true_seed_shift_sd_pp, 2),
        "within_seed_binom_se_pp": round(ep_binom_se_pp, 2),
        "pairwise_ep_disagreement_pct": round(mean_disagree_pp, 2),
        "ep_always_succ_pct": round(always_succ, 2),
        "ep_always_fail_pct": round(always_fail, 2),
        "ep_seed_sensitive_pct": round(seed_sensitive, 2),
    }
