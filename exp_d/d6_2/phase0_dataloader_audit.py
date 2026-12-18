#!/usr/bin/env python3
"""D6.2 Phase 0.1: Audit Actual S5 DataLoader Demo-Query Pairing & Sampling Distribution.

Reproduces the EXACT 20,000-step Combination S5 training schedule of `D2FrozenChunkS5Bank`
(`exp_d/d2/downstream_bank.py`, `seed=42`, `batch_size=256`, `self_ratio=0.025`, K=8 cyclic pad)
and reports:
  1. Exact self / cross counts & ratios (overall, BiB vs Non-BiB, per macro stage 0..4)
  2. Same-task candidate count `u(q)` distribution (episode-level & start-weighted) and slot repetition
  3. Pairing diversity (unique ordered/undirected cross pairs, repetition counts over 20K steps, entropy)
  4. Initial layout differences (physical `p_src`, `p_goal`, `p_src - p_goal`, and DINOv2 `v0_cos`)
     for real S5 cross pairs vs official test protocols (`default`, `shifted`)
  5. Comparison with Goal Chain S5 DataLoader & Combination V100 unlabeled pool candidate counts
"""

from __future__ import annotations

import json
import math
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from e24.donor_tables import cyclic_pad_to_k
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    COMBO_CLIP_CACHE_DIR,
    COMBO_TOTAL_STEPS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_SEED,
    DEFAULT_SELF_RATIO,
    DINOV2_P4X4_CACHE_DIR,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d6_1 import is_bib_task
from exp_d.d6_2 import D62_GT_DIR, D62_PHASE0_DIR, MACRO_STAGE_NAMES, ensure_dirs


def _quantiles(vals: np.ndarray) -> Dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    if len(a) == 0:
        return {"mean": float("nan"), "std": float("nan"), "p10": float("nan"), "p50": float("nan"), "p90": float("nan")}
    return {
        "mean": round(float(a.mean()), 4),
        "std": round(float(a.std()), 4),
        "p10": round(float(np.percentile(a, 10)), 4),
        "p50": round(float(np.percentile(a, 50)), 4),
        "p90": round(float(np.percentile(a, 90)), 4),
    }


def _cosine_patch_mean(f_a: np.ndarray, f_b: np.ndarray) -> float:
    """Mean per-patch cosine similarity between two `(2, 16, 768)` frame feature arrays."""
    a = f_a.reshape(-1, f_a.shape[-1]).astype(np.float32)
    b = f_b.reshape(-1, f_b.shape[-1]).astype(np.float32)
    na = np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8
    nb = np.linalg.norm(b, axis=-1, keepdims=True) + 1e-8
    return float(((a / na) * (b / nb)).sum(axis=-1).mean())


def main() -> None:
    ensure_dirs()
    t0 = time.monotonic()

    # 1. Load metadata + GT
    bm = load_benchmark_metadata_and_actions("combination")
    episodes = bm["episodes"]
    ep_base = int(bm["ep_id_base"])
    s5_eps = list(bm["s5_local_eps"])
    kept_set = set(s5_eps)
    ep_lengths_20hz = bm["ep_lengths"]

    with open(D62_GT_DIR / "combo_fine_gt_aug.pkl", "rb") as f:
        gt_all: Dict[int, Dict[str, Any]] = pickle.load(f)

    # Load initial DINOv2 4x4 frame features (frame 0) for S5 + Test episodes
    idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    test_gids = sorted(g for g, e in gt_all.items() if e["split"] == "test")
    s5_gids = sorted(ep_base + e for e in s5_eps)
    all_need_gids = sorted(set(s5_gids) | set(test_gids))
    s4_feats, loc_gid = idx.load_episodes_to_gpu(all_need_gids, device=torch.device("cpu"))
    v0_by_gid: Dict[int, np.ndarray] = {}
    for gid in all_need_gids:
        off, _ = loc_gid[gid]
        v0_by_gid[gid] = s4_feats[off].float().numpy()  # (2, 16, 768)
    del s4_feats

    # 2. Reproduce exact D2FrozenChunkS5Bank donor table & train starts
    s5_split = json.loads((COMBO_CLIP_CACHE_DIR / "s5_split.json").read_text())
    train_cross_donors: Dict[int, np.ndarray] = {}
    unique_donors: Dict[int, List[int]] = {}
    for _, ep_list in s5_split["s5_by_task"].items():
        ep_sorted = sorted(int(x) for x in ep_list)
        for q in ep_sorted:
            others = np.array([d for d in ep_sorted if d != q], dtype=np.int32)
            assert len(others) >= 1 and all(int(d) in kept_set for d in others)
            train_cross_donors[q] = cyclic_pad_to_k(others, k=8)
            unique_donors[q] = others.tolist()
    assert set(train_cross_donors.keys()) == kept_set

    tr_ep_l, tr_k_l, tr_stage_l, tr_bib_l = [], [], [], []
    ep_start_counts: Dict[int, int] = {}
    for ep in s5_eps:
        T20 = int(ep_lengths_20hz[ep])
        fs = np.arange(0, max(1, T20 - 1), TEMPORAL_STRIDE_S4, dtype=np.int32)
        ks = (fs // TEMPORAL_STRIDE_S4).astype(np.int32)
        ep_start_counts[ep] = len(ks)
        gt_ep = gt_all[ep_base + ep]
        M = int(gt_ep["M"])
        ms = np.clip(ks // CHUNK_FRAMES_S4, 0, M - 1)
        stages = np.array([int(gt_ep["chunks"][int(m)]["macro_stage"]) for m in ms], dtype=np.int32)
        tr_ep_l.append(np.full(len(ks), ep, dtype=np.int32))
        tr_k_l.append(ks)
        tr_stage_l.append(stages)
        tr_bib_l.append(np.full(len(ks), int(gt_ep["is_bib"]), dtype=np.int32))

    train_episodes = np.concatenate(tr_ep_l)
    train_ks = np.concatenate(tr_k_l)
    train_stages = np.concatenate(tr_stage_l)
    train_is_bib = np.concatenate(tr_bib_l)
    n_starts = len(train_episodes)
    assert n_starts == 16852, f"Expected 16852 starts, got {n_starts}"

    # 3. Replay EXACT 20,000-step training schedule (seed=42, bs=256, self_ratio=0.025)
    total_steps = COMBO_TOTAL_STEPS
    batch_size = DEFAULT_BATCH_SIZE
    self_ratio = DEFAULT_SELF_RATIO
    seed = DEFAULT_SEED

    pair_counts = Counter()
    triple_counts_sample = Counter()  # Track exact (q_ep, q_k, d_ep) repetition
    total_samples = 0
    self_samples = 0
    cross_samples = 0
    bib_total = 0
    bib_self = 0
    nbib_total = 0
    nbib_self = 0
    stage_total = Counter()
    stage_self = Counter()
    dropped_per_pass = 0
    step = 0
    pass_idx = 0

    while step < total_steps:
        rng = np.random.default_rng([seed, int(pass_idx), 6262])
        order = rng.permutation(n_starts)
        eps = train_episodes[order]
        is_self = rng.random(n_starts) < self_ratio
        demos = np.empty(n_starts, dtype=np.int32)
        for i in range(n_starts):
            ep = int(eps[i])
            if is_self[i] or (ep not in train_cross_donors):
                demos[i] = ep
            else:
                pool = train_cross_donors[ep]
                demos[i] = int(pool[rng.integers(0, len(pool))])

        n_full = n_starts // batch_size
        n_steps_this_pass = min(n_full, total_steps - step)
        used = n_steps_this_pass * batch_size
        if n_steps_this_pass == n_full:
            dropped_per_pass = n_starts - used

        used_order = order[:used]
        used_q = train_episodes[used_order]
        used_k = train_ks[used_order]
        used_d = demos[:used]
        used_self = used_q == used_d
        used_bib = train_is_bib[used_order] == 1
        used_st = train_stages[used_order]

        total_samples += used
        n_s = int(used_self.sum())
        self_samples += n_s
        cross_samples += used - n_s
        bib_total += int(used_bib.sum())
        bib_self += int((used_bib & used_self).sum())
        nbib_total += int((~used_bib).sum())
        nbib_self += int(((~used_bib) & used_self).sum())
        for st_id in range(5):
            m_st = used_st == st_id
            stage_total[st_id] += int(m_st.sum())
            stage_self[st_id] += int((m_st & used_self).sum())

        # Pair counts via fast bincount on encoded (q, d)
        cross_mask = ~used_self
        cq = used_q[cross_mask].astype(np.int64)
        cd = used_d[cross_mask].astype(np.int64)
        keys = cq * 10000 + cd
        uniq, cnts = np.unique(keys, return_counts=True)
        for k_val, c_val in zip(uniq.tolist(), cnts.tolist()):
            pair_counts[(k_val // 10000, k_val % 10000)] += c_val

        # Exact triple count on cross samples
        ck = used_k[cross_mask].astype(np.int64)
        tkeys = (cq * 10000 + cd) * 1000 + ck
        tuniq, tcnts = np.unique(tkeys, return_counts=True)
        for tk, tc in zip(tuniq.tolist(), tcnts.tolist()):
            triple_counts_sample[tk] += tc

        step += n_steps_this_pass
        pass_idx += 1

    # 4. Candidate count & diversity statistics
    u_all = [len(unique_donors[e]) for e in s5_eps]
    u_bib = [len(unique_donors[e]) for e in s5_eps if gt_all[ep_base + e]["is_bib"]]
    u_nbib = [len(unique_donors[e]) for e in s5_eps if not gt_all[ep_base + e]["is_bib"]]
    u_starts = np.array([len(unique_donors[int(e)]) for e in train_episodes], dtype=np.float64)
    u_starts_bib = np.array(
        [len(unique_donors[int(e)]) for e, b in zip(train_episodes, train_is_bib) if b == 1], dtype=np.float64
    )
    u_starts_nbib = np.array(
        [len(unique_donors[int(e)]) for e, b in zip(train_episodes, train_is_bib) if b == 0], dtype=np.float64
    )

    slot_rep = [float(8 - len(unique_donors[e])) / 8.0 for e in s5_eps]
    ent_bits = [math.log2(len(unique_donors[e])) for e in s5_eps]
    undirected_pairs = set((min(q, d), max(q, d)) for q, d in pair_counts.keys())
    pair_rep_vals = np.array(list(pair_counts.values()), dtype=np.float64)
    triple_rep_vals = np.array(list(triple_counts_sample.values()), dtype=np.float64)

    # Check V100 unlabeled pool candidate counts for the same 369 S5 queries
    tr_by_t = defaultdict(list)
    for e in bm["train_local_eps"]:
        tr_by_t[episodes[e]["task"]].append(e)
    u_v100_all = [len(tr_by_t[episodes[e]["task"]]) - 1 for e in s5_eps]
    u_v100_bib = [len(tr_by_t[episodes[e]["task"]]) - 1 for e in s5_eps if gt_all[ep_base + e]["is_bib"]]
    u_v100_nbib = [len(tr_by_t[episodes[e]["task"]]) - 1 for e in s5_eps if not gt_all[ep_base + e]["is_bib"]]

    # 5. Layout difference statistics on real S5 cross pairs (unique ordered & sample-weighted)
    def _layout_stats_for_pairs(pairs: List[tuple[int, int]], weights: np.ndarray | None = None) -> Dict[str, Any]:
        d_src_xy, d_goal_xy, d_rel_xy, d_rel_3d, d_ee_src_3d, v0_cos = [], [], [], [], [], []
        for qg, dg in pairs:
            eq, ed = gt_all[qg], gt_all[dg]
            d_src_xy.append(float(np.linalg.norm(eq["p_src_0_cm"][:2] - ed["p_src_0_cm"][:2])))
            d_goal_xy.append(float(np.linalg.norm(eq["p_goal_0_cm"][:2] - ed["p_goal_0_cm"][:2])))
            d_rel_xy.append(float(np.linalg.norm(eq["init_rel_xyz_cm"][:2] - ed["init_rel_xyz_cm"][:2])))
            d_rel_3d.append(float(np.linalg.norm(eq["init_rel_xyz_cm"] - ed["init_rel_xyz_cm"])))
            d_ee_src_3d.append(float(np.linalg.norm(eq["init_ee_src_xyz_cm"] - ed["init_ee_src_xyz_cm"])))
            v0_cos.append(_cosine_patch_mean(v0_by_gid[qg], v0_by_gid[dg]))
        out = {}
        for name, arr in [
            ("delta_src_xy_cm", d_src_xy),
            ("delta_goal_xy_cm", d_goal_xy),
            ("delta_init_rel_xy_cm", d_rel_xy),
            ("delta_init_rel_3d_cm", d_rel_3d),
            ("delta_ee_src_3d_cm", d_ee_src_3d),
            ("init_dino_v0_cos", v0_cos),
        ]:
            a = np.asarray(arr, dtype=np.float64)
            qstats = _quantiles(a)
            if weights is not None and len(a) > 0:
                w = weights / np.sum(weights)
                qstats["weighted_mean"] = round(float(np.sum(w * a)), 4)
            out[name] = qstats
        return out

    all_s5_pairs = sorted((ep_base + q, ep_base + d) for q, d in pair_counts.keys())
    all_s5_weights = np.array([pair_counts[(qg - ep_base, dg - ep_base)] for qg, dg in all_s5_pairs], dtype=np.float64)
    bib_idx = [i for i, (qg, _) in enumerate(all_s5_pairs) if gt_all[qg]["is_bib"]]
    nbib_idx = [i for i, (qg, _) in enumerate(all_s5_pairs) if not gt_all[qg]["is_bib"]]

    # Official test pair layout differences (`default`: qi -> demo_{qi%10}, `shifted`: qi -> demo_{(qi%10)+10})
    test_by_task_demo: Dict[tuple[str, int], int] = {}
    test_tasks = sorted(set(gt_all[g]["task"] for g in test_gids))
    for g in test_gids:
        test_by_task_demo[(gt_all[g]["task"], int(gt_all[g]["demo_idx"]))] = g
    test_default_pairs, test_shifted_pairs = [], []
    for t in test_tasks:
        for qi in range(50):
            qg = test_by_task_demo.get((t, qi))
            dg_def = test_by_task_demo.get((t, qi % 10))
            dg_shf = test_by_task_demo.get((t, (qi % 10) + 10))
            if qg is not None and dg_def is not None and qg != dg_def:
                test_default_pairs.append((qg, dg_def))
            if qg is not None and dg_shf is not None and qg != dg_shf:
                test_shifted_pairs.append((qg, dg_shf))

    # 6. Brief Goal Chain S5 comparison (metadata-only)
    bm_chain = load_benchmark_metadata_and_actions("chain")
    chain_by_t = defaultdict(list)
    for e in bm_chain["s5_local_eps"]:
        chain_by_t[bm_chain["episodes"][e]["task"]].append(e)
    chain_u = [len(chain_by_t[bm_chain["episodes"][e]["task"]]) - 1 for e in bm_chain["s5_local_eps"]]

    report = {
        "benchmark": "combination",
        "dataloader_class": "exp_d.d2.downstream_bank.D2FrozenChunkS5Bank",
        "replay_config": {
            "seed": seed,
            "batch_size": batch_size,
            "total_steps": total_steps,
            "self_ratio_cfg": self_ratio,
            "num_s5_episodes": len(s5_eps),
            "num_s5_tasks": len(s5_split["s5_by_task"]),
            "num_s5_bib_tasks": sum(1 for t in s5_split["s5_by_task"] if is_bib_task(t)),
            "num_s5_bib_episodes": sum(1 for e in s5_eps if gt_all[ep_base + e]["is_bib"]),
            "num_s5_non_bib_episodes": sum(1 for e in s5_eps if not gt_all[ep_base + e]["is_bib"]),
            "num_starts_per_pass": n_starts,
            "full_batches_per_pass": n_starts // batch_size,
            "dropped_starts_per_pass": dropped_per_pass,
            "num_passes_executed": pass_idx,
            "total_training_samples": total_samples,
        },
        "self_cross_ratio": {
            "overall": {
                "self_samples": self_samples,
                "cross_samples": cross_samples,
                "self_pct": round(100.0 * self_samples / total_samples, 4),
                "cross_pct": round(100.0 * cross_samples / total_samples, 4),
            },
            "bib": {
                "total": bib_total,
                "share_of_train_pct": round(100.0 * bib_total / total_samples, 3),
                "self_pct": round(100.0 * bib_self / max(bib_total, 1), 4),
            },
            "non_bib": {
                "total": nbib_total,
                "share_of_train_pct": round(100.0 * nbib_total / total_samples, 3),
                "self_pct": round(100.0 * nbib_self / max(nbib_total, 1), 4),
            },
            "by_stage": {
                MACRO_STAGE_NAMES[s]: {
                    "samples": stage_total[s],
                    "share_pct": round(100.0 * stage_total[s] / total_samples, 3),
                    "self_pct": round(100.0 * stage_self[s] / max(stage_total[s], 1), 4),
                }
                for s in range(5)
            },
        },
        "candidate_pool_s5": {
            "task_size_hist": {str(k): int(v) for k, v in sorted(Counter(len(v) for v in s5_split["s5_by_task"].values()).items())},
            "ep_u_hist_all": {str(k): int(v) for k, v in sorted(Counter(u_all).items())},
            "ep_u_hist_bib": {str(k): int(v) for k, v in sorted(Counter(u_bib).items())},
            "ep_u_hist_non_bib": {str(k): int(v) for k, v in sorted(Counter(u_nbib).items())},
            "ep_u_mean_all": round(float(np.mean(u_all)), 4),
            "ep_u_mean_bib": round(float(np.mean(u_bib)), 4),
            "ep_u_mean_non_bib": round(float(np.mean(u_nbib)), 4),
            "ep_frac_u1_all_pct": round(100.0 * sum(x == 1 for x in u_all) / len(u_all), 2),
            "ep_frac_u1_bib_pct": round(100.0 * sum(x == 1 for x in u_bib) / len(u_bib), 2),
            "ep_frac_u1_non_bib_pct": round(100.0 * sum(x == 1 for x in u_nbib) / len(u_nbib), 2),
            "start_weighted_u_mean_all": round(float(u_starts.mean()), 4),
            "start_weighted_u_mean_bib": round(float(u_starts_bib.mean()), 4),
            "start_weighted_u_mean_non_bib": round(float(u_starts_nbib.mean()), 4),
            "start_weighted_frac_u1_all_pct": round(100.0 * float((u_starts == 1).mean()), 2),
            "k8_cyclic_slot_repetition_pct": round(100.0 * float(np.mean(slot_rep)), 2),
        },
        "candidate_pool_v100_unlabeled_ref": {
            "ep_u_hist_all": {str(k): int(v) for k, v in sorted(Counter(u_v100_all).items())},
            "ep_u_hist_bib": {str(k): int(v) for k, v in sorted(Counter(u_v100_bib).items())},
            "ep_u_mean_all": round(float(np.mean(u_v100_all)), 4),
            "ep_u_mean_bib": round(float(np.mean(u_v100_bib)), 4),
            "ep_u_mean_non_bib": round(float(np.mean(u_v100_nbib)), 4),
        },
        "pairing_diversity_20k": {
            "unique_ordered_cross_ep_pairs": len(pair_counts),
            "unique_undirected_cross_ep_pairs": len(undirected_pairs),
            "repeats_per_ordered_ep_pair": _quantiles(pair_rep_vals),
            "unique_cross_triples_q_k_d": len(triple_counts_sample),
            "repeats_per_cross_triple": _quantiles(triple_rep_vals),
            "per_query_donor_entropy_bits_mean": round(float(np.mean(ent_bits)), 4),
            "per_query_zero_entropy_pct": round(100.0 * sum(x == 0.0 for x in ent_bits) / len(ent_bits), 2),
        },
        "layout_diff_real_s5_cross": {
            "all": _layout_stats_for_pairs(all_s5_pairs, all_s5_weights),
            "bib": _layout_stats_for_pairs([all_s5_pairs[i] for i in bib_idx], all_s5_weights[bib_idx]),
            "non_bib": _layout_stats_for_pairs([all_s5_pairs[i] for i in nbib_idx], all_s5_weights[nbib_idx]),
        },
        "layout_diff_official_test_ref": {
            "default_cross_only_n": len(test_default_pairs),
            "default_cross_only": _layout_stats_for_pairs(test_default_pairs),
            "shifted_n": len(test_shifted_pairs),
            "shifted": _layout_stats_for_pairs(test_shifted_pairs),
        },
        "goal_chain_s5_ref": {
            "num_s5_episodes": len(bm_chain["s5_local_eps"]),
            "num_s5_tasks": len(chain_by_t),
            "ep_u_hist": {str(k): int(v) for k, v in sorted(Counter(chain_u).items())},
            "ep_u_mean": round(float(np.mean(chain_u)), 4),
            "ep_frac_u1_pct": round(100.0 * sum(x == 1 for x in chain_u) / len(chain_u), 2),
        },
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }

    out_path = D62_PHASE0_DIR / "phase0_1_dataloader_audit.json"
    atomic_write_json(report, out_path)
    print(f"[D6.2 Phase 0.1 DONE] Saved -> {out_path} ({report['elapsed_sec']}s)", flush=True)
    print(json.dumps(
        {
            "self_cross": report["self_cross_ratio"]["overall"],
            "candidate_pool_s5": report["candidate_pool_s5"],
            "diversity": {
                "unique_ordered_pairs": report["pairing_diversity_20k"]["unique_ordered_cross_ep_pairs"],
                "repeats_per_ep_pair_mean": report["pairing_diversity_20k"]["repeats_per_ordered_ep_pair"]["mean"],
                "repeats_per_triple_mean": report["pairing_diversity_20k"]["repeats_per_cross_triple"]["mean"],
                "entropy_bits_mean": report["pairing_diversity_20k"]["per_query_donor_entropy_bits_mean"],
            },
            "layout_s5_all_d_src_xy": report["layout_diff_real_s5_cross"]["all"]["delta_src_xy_cm"]["weighted_mean"],
            "layout_s5_all_d_rel_xy": report["layout_diff_real_s5_cross"]["all"]["delta_init_rel_xy_cm"]["weighted_mean"],
            "layout_s5_bib_d_rel_xy": report["layout_diff_real_s5_cross"]["bib"]["delta_init_rel_xy_cm"]["weighted_mean"],
            "layout_test_shifted_d_rel_xy": report["layout_diff_official_test_ref"]["shifted"]["delta_init_rel_xy_cm"]["mean"],
        },
        indent=2,
    ), flush=True)


if __name__ == "__main__":
    main()
