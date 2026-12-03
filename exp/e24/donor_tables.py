"""E24 Phase A Donor Table Construction & Comprehensive Audit.

Builds three strictly controlled, fixed-K (K=8) Oracle-Task diagnostic donor tables
shared bit-identically between G2-NoReuse and G2 Full:
  1. `s5_oracle_task_k8.pt`:
       Same-task donors exclusively from S_5% (700 labeled train videos, excluding self),
       ranked by E23 `full_anchor` similarity and cyclically padded to fixed length K=8.
       Per-query unique donor count u(q) in {1, 2} (mean 1.3343), slot repetition rate 83.32%.
  2. `v100_oracle_task_k8.pt`:
       BIT-IDENTICAL donor IDs and ordering to E23's `O_task_top8.pt` (same-task donors from
       V_100% = 13,995 train videos, excluding self, ranked by E23 `full_anchor`, Top-8).
       Per-query unique donor count u(q) = 8.000, slot repetition rate 0.00%, 97.25% U_95% pairs.
  3. `v100_oracle_task_matchu_k8.pt`:
       Control isolating Pool Expansion / Selection Quality from Unique Donor Count:
       for every query q in S_5%, takes the top u(q) donors from `v100_oracle_task_k8.pt`
       (matching S_5%'s exact per-query unique count u(q) in {1, 2}) and cyclically pads to K=8.
       Per-query unique donor count u(q) = 1.3343 (exact match to S_5%), slot repetition rate
       83.32% (exact match to S_5%), 95.92% unique donors from U_95%.

Also audits encoder-ranking overlap (`full_anchor` vs `noreuse_anchor` inside same-task V_100%)
for full transparency in `REPORT.md`.

STRICT ANTI-LEAKAGE:
  - ZERO U_95% action labels are ever accessed.
  - ZERO val or test episodes ever enter queries or donors.
  - Explicit `uses_task_id=True, diagnostic_oracle=True` tags on every table.
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.train import atomic_write_json
from e20 import E5_CACHE_DIR
from e22.subsets import SUBSET_MANIFEST_PATH, load_subset_episode_indices
from e23 import DEFAULT_SEED, E23_CACHE_DIR
from e23.action_reusability import load_segment_metadata
from e23.donor_diagnosis import (
    E23_DIAG_TABLES_DIR,
    audit_donor_map,
    compute_valid_starts_per_episode,
)
from e23.retrieval import (
    build_episode_repr,
    build_matcher,
    encode_segments_repr,
    load_encoder_cache,
)

from . import E24_PHASE_A_DIR, E24_TABLES_DIR, FIXED_DONOR_K


def cyclic_pad_to_k(unique_donors: np.ndarray, k: int = FIXED_DONOR_K) -> np.ndarray:
    """Deterministically tile unique donors to fixed slot length `k` preserving exact uniform probabilities."""
    u = len(unique_donors)
    if u <= 0:
        raise ValueError("Cannot pad empty donor array")
    if u >= k:
        return np.asarray(unique_donors[:k], dtype=np.int32)
    reps = (k + u - 1) // u
    return np.tile(np.asarray(unique_donors, dtype=np.int32), reps)[:k].astype(np.int32)


def _compute_slot_repetition_stats(
    donor_map: Dict[int, np.ndarray],
    s5_eps: np.ndarray,
    k_fixed: int = FIXED_DONOR_K,
) -> Dict[str, Any]:
    """Compute exact per-query unique donor counts, slot repetition rates, and sampling distribution stats."""
    u_counts: List[int] = []
    rep_rates: List[float] = []
    slot_lens: List[int] = []
    exact_uniform_check = True
    for q_raw in s5_eps:
        q = int(q_raw)
        arr = np.asarray(donor_map[q], dtype=np.int64)
        slot_lens.append(len(arr))
        cnt = Counter(arr.tolist())
        u = len(cnt)
        u_counts.append(u)
        rep_rates.append(float(len(arr) - u) / float(max(len(arr), 1)))
        # Check whether cyclic padding produces exact uniform weights (for u dividing k_fixed)
        if len(set(cnt.values())) != 1:
            exact_uniform_check = False

    u_arr = np.array(u_counts, dtype=np.float64)
    r_arr = np.array(rep_rates, dtype=np.float64)
    u_hist = {str(k): int(v) for k, v in sorted(Counter(u_counts).items())}
    return {
        "fixed_slot_k": int(k_fixed),
        "slot_len_min": int(min(slot_lens)),
        "slot_len_max": int(max(slot_lens)),
        "unique_donors_per_query_mean": round(float(u_arr.mean()), 4),
        "unique_donors_per_query_median": round(float(np.median(u_arr)), 2),
        "unique_donors_per_query_min": int(u_arr.min()),
        "unique_donors_per_query_max": int(u_arr.max()),
        "unique_donors_per_query_hist": u_hist,
        "slot_repetition_rate_mean_pct": round(100.0 * float(r_arr.mean()), 3),
        "slot_repetition_rate_min_pct": round(100.0 * float(r_arr.min()), 3),
        "slot_repetition_rate_max_pct": round(100.0 * float(r_arr.max()), 3),
        "exact_uniform_over_unique_donors": bool(exact_uniform_check),
    }


def _compute_s5_anchor_scores(
    s5_eps: np.ndarray,
    v100_eps: np.ndarray,
    matcher_key: str,
    encoder_key: str,
    device: torch.device,
) -> np.ndarray:
    """Compute `(len(s5_eps), len(v100_eps))` E23 Anchor similarity matrix on `device` (zero U_95% actions)."""
    meta = load_segment_metadata()
    caches = {encoder_key: load_encoder_cache(encoder_key)}
    bundle = build_matcher(matcher_key, seed=DEFAULT_SEED, device=device, encoder_caches=caches)
    seg_repr = encode_segments_repr(bundle, caches[encoder_key]["mem_b"], device=device, out_device=torch.device("cpu"))
    q_repr = build_episode_repr(seg_repr, meta["mem_offsets"], meta["mem_lengths"], s5_eps, ep_bins=16)
    p_repr = build_episode_repr(seg_repr, meta["mem_offsets"], meta["mem_lengths"], v100_eps, ep_bins=16)

    Nq, G, D = q_repr["Q"].shape
    Np = p_repr["Q"].shape[0]
    beta_ep = float(bundle.scorer.beta_ep.item())
    q_t = torch.from_numpy(s5_eps).to(device)
    p_t = torch.from_numpy(v100_eps).to(device)

    qq = q_repr["Q"].to(device, dtype=torch.float32).reshape(Nq, G * D)
    kp = p_repr["K"].to(device, dtype=torch.float32).reshape(Np, G * D)
    pq = q_repr["phi_hat"].to(device, dtype=torch.float32).reshape(Nq, -1) / np.sqrt(G)
    pp = p_repr["phi_hat"].to(device, dtype=torch.float32).reshape(Np, -1) / np.sqrt(G)
    sim = (qq @ kp.T) / float(G) - beta_ep * torch.cdist(pq, pp, p=2)
    sim = sim.masked_fill(q_t[:, None] == p_t[None, :], -1e9)
    return sim.cpu().numpy()


def _save_e24_donor_table(
    out_path: Path,
    *,
    table_key: str,
    description: str,
    pool_name: str,
    s5_eps: np.ndarray,
    donor_map: Dict[int, np.ndarray],
    unique_donor_map: Dict[int, np.ndarray],
    audit_metrics: Dict[str, Any],
    rep_stats: Dict[str, Any],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "e24_phase_a",
        "table_key": table_key,
        "description": description,
        "pool_name": pool_name,
        "matcher_protocol": "e23_oracle_task_top8_full_anchor",
        "scorer_seed": DEFAULT_SEED,
        "fixed_slot_k": FIXED_DONOR_K,
        "uses_task_id": True,
        "diagnostic_oracle": True,
        "uses_u95_actions": False,
        "nomatch_policy": "drop",
        "query_ep_ids": s5_eps.astype(np.int64),
        "donor_map": {int(k): np.asarray(v, dtype=np.int32) for k, v in donor_map.items()},
        "unique_donor_map": {int(k): np.asarray(v, dtype=np.int32) for k, v in unique_donor_map.items()},
        "audit_metrics": audit_metrics,
        "repetition_stats": rep_stats,
    }
    torch.save(payload, out_path)


@torch.inference_mode()
def build_e24_phase_a_tables(device: torch.device = torch.device("cuda")) -> Dict[str, Any]:
    """Build and audit all three E24 Phase A shared donor tables."""
    t0 = time.monotonic()
    E24_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    E24_PHASE_A_DIR.mkdir(parents=True, exist_ok=True)

    episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    s5_eps = np.array(load_subset_episode_indices(5, manifest_path=SUBSET_MANIFEST_PATH), dtype=np.int64)
    v100_eps = np.array([i for i, e in enumerate(episodes) if e["fold"] == "train"], dtype=np.int64)
    ep_tasks = np.array([str(e["task"]) for e in episodes], dtype=object)
    ep_nstarts = compute_valid_starts_per_episode(len(episodes))

    v0_raw = torch.load(E23_CACHE_DIR / "segment_v0_fp16.pt", map_location="cpu", weights_only=False)["ep_v0"]
    v0_norm_cpu = F.normalize(v0_raw.float().reshape(len(episodes), -1), dim=-1)

    # Compute full_anchor and noreuse_anchor similarities (to verify exact E23 O_task_top8 parity + rank S5 + audit overlap)
    sim_full = _compute_s5_anchor_scores(s5_eps, v100_eps, "full_anchor", "e19_g2", device)
    sim_noreuse = _compute_s5_anchor_scores(s5_eps, v100_eps, "noreuse_anchor", "g2_no_reuse", device)

    v100_pos = {int(ep): idx for idx, ep in enumerate(v100_eps.tolist())}

    # Verify exact bit-parity with E23 O_task_top8.pt
    e23_otask_path = E23_DIAG_TABLES_DIR / "O_task_top8.pt"
    e23_otask = torch.load(e23_otask_path, map_location="cpu", weights_only=False)
    e23_dmap: Dict[int, np.ndarray] = e23_otask["donor_map"]

    dm_s5_k8: Dict[int, np.ndarray] = {}
    um_s5: Dict[int, np.ndarray] = {}

    dm_v100_k8: Dict[int, np.ndarray] = {}
    um_v100: Dict[int, np.ndarray] = {}

    dm_v100_matchu_k8: Dict[int, np.ndarray] = {}
    um_v100_matchu: Dict[int, np.ndarray] = {}

    # Also track overlap between full_anchor Top-8 and noreuse_anchor Top-8 within same-task V100
    top8_overlaps: List[float] = []
    top1_same_cnt = 0

    s5_by_task: Dict[str, List[int]] = {}
    for ep in s5_eps.tolist():
        s5_by_task.setdefault(str(ep_tasks[int(ep)]), []).append(int(ep))

    v100_by_task: Dict[str, List[int]] = {}
    for ep in v100_eps.tolist():
        v100_by_task.setdefault(str(ep_tasks[int(ep)]), []).append(int(ep))

    for i, q_raw in enumerate(s5_eps):
        q = int(q_raw)
        task = str(ep_tasks[q])

        # 1. S5 same-task candidates (excluding self), ranked by full_anchor score, padded to K=8
        s5_cands = [d for d in s5_by_task[task] if d != q]
        s5_scores = [float(sim_full[i, v100_pos[d]]) for d in s5_cands]
        s5_order = np.argsort([-s for s in s5_scores], kind="mergesort")
        s5_unique = np.array([s5_cands[j] for j in s5_order], dtype=np.int32)
        u_q = len(s5_unique)
        assert u_q in (1, 2), f"Unexpected S5 unique donor count {u_q} for query {q}"

        um_s5[q] = s5_unique
        dm_s5_k8[q] = cyclic_pad_to_k(s5_unique, FIXED_DONOR_K)

        # 2. V100 same-task candidates (excluding self), exact E23 O_task_top8 ranking & IDs
        v100_cands = [d for d in v100_by_task[task] if d != q]
        v100_idx = np.array([v100_pos[d] for d in v100_cands], dtype=np.int64)
        full_ord = np.argsort(-sim_full[i, v100_idx], kind="mergesort")
        nr_ord = np.argsort(-sim_noreuse[i, v100_idx], kind="mergesort")

        v100_top8_recomputed = np.array([v100_cands[j] for j in full_ord[:FIXED_DONOR_K]], dtype=np.int32)
        v100_top8_nr = np.array([v100_cands[j] for j in nr_ord[:FIXED_DONOR_K]], dtype=np.int32)
        # Use exact E23 O_task_top8 array and verify 100% set/order parity
        e23_arr = np.asarray(e23_dmap[q], dtype=np.int32)
        assert np.array_equal(v100_top8_recomputed, e23_arr), (
            f"Parity mismatch vs E23 O_task_top8 on query {q}: "
            f"{v100_top8_recomputed.tolist()} vs {e23_arr.tolist()}"
        )
        um_v100[q] = e23_arr.copy()
        dm_v100_k8[q] = e23_arr.copy()

        # Track full_anchor vs noreuse_anchor agreement inside same-task V100
        top8_overlaps.append(len(set(e23_arr.tolist()) & set(v100_top8_nr.tolist())) / float(FIXED_DONOR_K))
        if int(e23_arr[0]) == int(v100_top8_nr[0]):
            top1_same_cnt += 1

        # 3. V100-MatchedU control: top u_q from V100 Oracle-Task, cyclically padded to K=8
        v100_topu = e23_arr[:u_q].astype(np.int32)
        um_v100_matchu[q] = v100_topu
        dm_v100_matchu_k8[q] = cyclic_pad_to_k(v100_topu, FIXED_DONOR_K)

    specs: List[Tuple[str, str, str, str, Dict[int, np.ndarray], Dict[int, np.ndarray]]] = [
        (
            "s5_oracle_task_k8",
            "s5_oracle_task_k8.pt",
            "S5",
            "E24 Phase A S5 Pool Oracle-Task (u(q) in {1,2}, cyclic-padded to K=8)",
            dm_s5_k8,
            um_s5,
        ),
        (
            "v100_oracle_task_k8",
            "v100_oracle_task_k8.pt",
            "V100",
            "E24 Phase A V100 Pool Oracle-Task (exact E23 O_task_top8, u(q)=8, K=8)",
            dm_v100_k8,
            um_v100,
        ),
        (
            "v100_oracle_task_matchu_k8",
            "v100_oracle_task_matchu_k8.pt",
            "V100-MatchedU",
            "E24 Phase A Control: V100 Oracle-Task restricted to exact S5 unique count u(q), cyclic-padded to K=8",
            dm_v100_matchu_k8,
            um_v100_matchu,
        ),
    ]

    audit_rows: List[Dict[str, Any]] = []
    audit_by_key: Dict[str, Dict[str, Any]] = {}
    for tkey, fname, pname, desc, dmap_k8, umap in specs:
        # Audit both the K=8 training slot table and the unique donor set
        base_audit = audit_donor_map(
            name=tkey,
            donor_map=dmap_k8,
            s5_eps=s5_eps,
            episodes=episodes,
            ep_nstarts=ep_nstarts,
            v0_norm_cpu=v0_norm_cpu,
            nomatch_policy="drop",
            uses_task_id=True,
            diagnostic_oracle=True,
        )
        rep_stats = _compute_slot_repetition_stats(dmap_k8, s5_eps, k_fixed=FIXED_DONOR_K)
        # Pair-level U95% fraction across the K=8 training slots (= exact expected training step U95% exposure)
        s5_set = set(s5_eps.tolist())
        pair_u95 = [
            int(d) not in s5_set
            for q in s5_eps.tolist()
            for d in dmap_k8[int(q)].tolist()
        ]
        merged = {
            **base_audit,
            "pool_name": pname,
            "pair_u95_exposure_pct": round(100.0 * float(np.mean(pair_u95)), 2),
            **{k: v for k, v in rep_stats.items() if not isinstance(v, dict)},
            "unique_donors_per_query_hist": rep_stats["unique_donors_per_query_hist"],
        }
        _save_e24_donor_table(
            E24_TABLES_DIR / fname,
            table_key=tkey,
            description=desc,
            pool_name=pname,
            s5_eps=s5_eps,
            donor_map=dmap_k8,
            unique_donor_map=umap,
            audit_metrics=merged,
            rep_stats=rep_stats,
        )
        audit_by_key[tkey] = merged
        audit_rows.append(merged)
        print(
            f"[E24 DonorAudit] {tkey:28s} | K={rep_stats['slot_len_min']}-{rep_stats['slot_len_max']} "
            f"u/Q={rep_stats['unique_donors_per_query_mean']:.4f} "
            f"rep={rep_stats['slot_repetition_rate_mean_pct']:.2f}% | "
            f"uniqD={merged['unique_donors_used']:4d} (U95={merged['u95_donor_fraction_pct']:5.1f}%, "
            f"pairU95={merged['pair_u95_exposure_pct']:5.1f}%) | "
            f"ET={merged['exact_task_purity_pct']:.1f}% v0={merged['mean_v0_scene_cos']:.4f}",
            flush=True,
        )

    ranking_transparency = {
        "e23_otask_top8_bit_exact_parity": True,
        "within_same_task_full_vs_noreuse_top8_jaccard_mean": round(float(np.mean(top8_overlaps)), 4),
        "within_same_task_full_vs_noreuse_top1_match_pct": round(100.0 * top1_same_cnt / len(s5_eps), 2),
        "note": (
            "E24 Phase A shares bit-identical Donor IDs between G2-NoReuse and G2 Full under every Pool, "
            "reusing E23's exact O_task_top8 (full_anchor) Oracle-Task matching protocol for direct "
            "reproduction parity with E23 (67.89% Pooled SR)."
        ),
    }
    full_audit = {
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "s5_num_queries": int(len(s5_eps)),
        "v100_num_train_videos": int(len(v100_eps)),
        "u95_num_unlabeled_videos": int(len(v100_eps) - len(s5_eps)),
        "ranking_transparency": ranking_transparency,
        "tables": audit_by_key,
    }
    atomic_write_json(full_audit, E24_PHASE_A_DIR / "donor_audit.json")

    csv_path = E24_PHASE_A_DIR / "donor_audit.csv"
    scalar_fields = [k for k in audit_rows[0].keys() if not isinstance(audit_rows[0][k], dict)]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=scalar_fields)
        w.writeheader()
        for r in audit_rows:
            w.writerow({k: r[k] for k in scalar_fields})

    print(
        f"[E24 DonorAudit] Saved {E24_PHASE_A_DIR / 'donor_audit.json'} & {csv_path} "
        f"(full vs noreuse within-task Top-8 overlap={ranking_transparency['within_same_task_full_vs_noreuse_top8_jaccard_mean']:.3f}, "
        f"Top-1 agreement={ranking_transparency['within_same_task_full_vs_noreuse_top1_match_pct']:.1f}%) "
        f"in {full_audit['elapsed_sec']}s",
        flush=True,
    )
    return full_audit


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    build_e24_phase_a_tables(device=dev)
