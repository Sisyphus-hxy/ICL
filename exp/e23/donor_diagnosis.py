"""E23 Donor Pairing Quality Causal Diagnosis — Donor Table Construction & Purity Audit.

Builds and audits controlled training-time donor tables over the exact same S_5%
action-labeled query set (700 episodes, 68,648 valid starts) and V_100% full video pool
(13,995 episodes), fixing the frozen G2 Full encoder (`e19_g2`) and Phase 1 Action-Anchored
Relation Scorer (`full_anchor`, seed=42).

Diagnostic & Formal Conditions:
  1. `C_baseline_top8`  : E23-C current full-pool Top-8 + Anchor + S5_cal_val No-Match (tau=-3.188).
  2. `O_proc_top8`      : [DIAGNOSTIC ORACLE ONLY] Full-pool Anchor ranked, filtered by GT Canonical
                          Procedure, keeping Top-8 (100% SameProc / Step-1 / Step-2 / Both).
  3. `O_task_top8`      : [DIAGNOSTIC ORACLE ONLY] Full-pool Anchor ranked, filtered by GT `task_id`,
                          keeping Top-8 (100% ExactTask / SameProc / Step-1 / Step-2 / Both).
  4. `F_xs_top1`        : [ZERO task_id] Cross-scene (v0_cos <= 0.98) Top-1 + S5_cal_val No-Match
                          (tau=-3.188), dropping unmatched queries (selected by lowest S5_cal_val
                          full-episode action distance).
  5. `F_xs_top8_h2`     : [ZERO task_id] Cross-scene (v0_cos <= 0.98) Top-8 + late-phase H2
                          consistency (H2 >= max_H2 - 0.20) + S5_cal_val No-Match (tau=-3.188),
                          dropping unmatched queries (selected by lowest S5_cal_val H2 action dist).
  6. `F_xs_top1_strict` : [ZERO task_id] Cross-scene (v0_cos <= 0.98) Top-1 + stricter S5_cal_val
                          med_d F1 threshold (tau=-1.6678), dropping unmatched queries (included in
                          audit to expose the purity vs. 2-step sample-coverage tradeoff).

Strict Anti-Leakage Boundary:
  - Oracle conditions (`O_proc_top8`, `O_task_top8`) are explicitly tagged
    `uses_task_id=True, diagnostic_oracle=True` and are ONLY for causal diagnosis.
  - All Confidence Filtering conditions (`F_*`) use ZERO `task_id`, ZERO `procedure` labels,
    and ZERO `U_95%` action labels; their thresholds and selection rely exclusively on
    `S5_cal_val` action distances and initial-frame visual similarity `v0_cos`.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.train import atomic_write_json
from e20 import E5_CACHE_DIR

from . import DEFAULT_SEED, E23_CACHE_DIR, E23_OUTPUT_DIR, E23_RETRIEVAL_DIR, E23_SCORERS_DIR
from .action_reusability import (
    ActionReusabilityStats,
    build_episode_binned_action_phi,
    compute_pairwise_episode_action_dist,
    extract_weighted_action_phi,
    load_allowed_segment_actions,
    load_segment_metadata,
)
from .audit_and_cache import CAL_SPLIT_PATH
from .retrieval import (
    build_episode_repr,
    build_matcher,
    encode_segments_repr,
    load_encoder_cache,
)

E23_DIAG_DIR = E23_OUTPUT_DIR / "donor_diagnosis"
E23_DIAG_TABLES_DIR = E23_DIAG_DIR / "tables"
E23_DIAG_POLICIES_DIR = E23_DIAG_DIR / "policies"
E23_DIAG_EVAL_DIR = E23_DIAG_DIR / "eval"
E23_DIAG_FIGURES_DIR = E23_DIAG_DIR / "figures"

DIAG_SEEDS: Tuple[int, ...] = (42, 123, 777)

# Registry of trainable conditions in the causal diagnosis study
DIAG_CONDITIONS: Dict[str, Dict[str, Any]] = {
    "C_baseline_top8": {
        "display_name": "1. Baseline (E23-C FullPool Top-8 + Anchor)",
        "short_name": "Baseline (E23-C)",
        "uses_task_id": False,
        "diagnostic_oracle": False,
        "nomatch_policy": "self_fallback",
        "method_key": "e19_g2",
    },
    "O_proc_top8": {
        "display_name": "2. Oracle-Procedure (FullPool Anchor + GT Proc Top-8)",
        "short_name": "Oracle-Proc",
        "uses_task_id": True,
        "diagnostic_oracle": True,
        "nomatch_policy": "drop",
        "method_key": "e19_g2",
    },
    "O_task_top8": {
        "display_name": "3. Oracle-Task (FullPool Anchor + GT TaskID Top-8)",
        "short_name": "Oracle-Task",
        "uses_task_id": True,
        "diagnostic_oracle": True,
        "nomatch_policy": "drop",
        "method_key": "e19_g2",
    },
    "F_xs_top1": {
        "display_name": "4a. ConfFilter-XS-Top1 (v0<=0.98, Top-1, No-Match Drop)",
        "short_name": "ConfFilter (XS-Top1)",
        "uses_task_id": False,
        "diagnostic_oracle": False,
        "nomatch_policy": "drop",
        "method_key": "e19_g2",
    },
    "F_xs_top8_h2": {
        "display_name": "4b. ConfFilter-XS-H2 (v0<=0.98, Top-8 + Late-Phase H2, No-Match Drop)",
        "short_name": "ConfFilter (XS-H2)",
        "uses_task_id": False,
        "diagnostic_oracle": False,
        "nomatch_policy": "drop",
        "method_key": "e19_g2",
    },
}


def canonical_procedure(ep_row: Dict[str, Any]) -> str:
    """Return canonical physical procedure string (stripping view/closure suffix)."""
    return str(ep_row["procedure"]).split(" | ")[0].strip()


def parse_logical_steps(proc_str: str) -> List[str]:
    """Parse canonical procedure into logical manipulation steps (1-step or 2-step chain).

    Groups `Grasp X > Place X Y` and `Touch X > Place X Y` as single logical pick/push-place steps;
    matches `libero_goal_chain_selected_inverse_view` (320/320 two-step S_5% episodes) with 0 diffs.
    """
    parts = [p.strip() for p in proc_str.split(" > ")]
    steps: List[str] = []
    i = 0
    while i < len(parts):
        if (
            (parts[i].startswith("Grasp ") or parts[i].startswith("Touch "))
            and i + 1 < len(parts)
            and parts[i + 1].startswith("Place ")
        ):
            steps.append(f"{parts[i]} > {parts[i + 1]}")
            i += 2
        else:
            steps.append(parts[i])
            i += 1
    return steps


def compute_valid_starts_per_episode(num_episodes: int) -> np.ndarray:
    """Exact valid query start counts per episode matching E20TransferBank._collect_valid_starts."""
    ep_off = np.load(E5_CACHE_DIR / "query_ep_offsets.npy", allow_pickle=False).astype(np.int64)
    f_nums = np.load(E5_CACHE_DIR / "query_frame_nums.npy", allow_pickle=False).astype(np.int32)
    counts = np.zeros(num_episodes, dtype=np.int64)
    for ep_idx in range(num_episodes):
        lo, hi = int(ep_off[ep_idx]), int(ep_off[ep_idx + 1])
        ef = f_nums[lo:hi]
        if len(ef) == 0:
            continue
        prev_f = np.maximum(ef - 1, 0)
        p0 = np.searchsorted(ef, prev_f)
        valid = (p0 < len(ef)) & (ef[np.minimum(p0, len(ef) - 1)] == prev_f)
        counts[ep_idx] = int(valid.sum())
    return counts


def audit_donor_map(
    *,
    name: str,
    donor_map: Dict[int, np.ndarray],
    s5_eps: np.ndarray,
    episodes: List[Dict[str, Any]],
    ep_nstarts: np.ndarray,
    v0_norm_cpu: torch.Tensor,
    nomatch_policy: str = "drop",
    base_self_ratio: float = 0.025,
    uses_task_id: bool = False,
    diagnostic_oracle: bool = False,
) -> Dict[str, Any]:
    """Compute complete purity, donor-pool, and effective-training-sample audit for a donor map."""
    s5_set = set(int(x) for x in s5_eps.tolist())
    ep_tasks = np.array([str(e["task"]) for e in episodes], dtype=object)
    ep_procs = np.array([canonical_procedure(e) for e in episodes], dtype=object)
    ep_layouts = np.array([int(e["layout"]) for e in episodes], dtype=np.int64)
    ep_steps = [parse_logical_steps(p) for p in ep_procs]
    ep_is_2step = np.array([len(st) == 2 for st in ep_steps], dtype=bool)
    ep_s1 = np.array([st[0] if len(st) >= 1 else "" for st in ep_steps], dtype=object)
    ep_s2 = np.array([st[1] if len(st) >= 2 else "" for st in ep_steps], dtype=object)

    total_s5_starts = int(ep_nstarts[s5_eps].sum())
    total_2step_queries = int(ep_is_2step[s5_eps].sum())

    # Start-weighted (exact training gradient exposure) AND pair-weighted (uniform over donor pairs)
    w_tot = w_et = w_sp = 0.0
    w_2tot = w_s1 = w_s2 = w_both = 0.0
    p_tot = p_et = p_sp = 0
    p_2tot = p_s1 = p_s2 = p_both = 0
    v0_vals: List[float] = []
    same_lay_vals: List[float] = []

    matched_q = 0
    matched_2step_q = 0
    nomatch_q = 0
    eff_starts = 0
    matched_starts = 0
    self_fallback_starts = 0
    pool_sizes_all: List[int] = []
    pool_sizes_matched: List[int] = []
    uniq_donors: set[int] = set()
    uniq_u95: set[int] = set()

    for q_raw in s5_eps:
        q = int(q_raw)
        w = int(ep_nstarts[q])
        donors = np.asarray(donor_map.get(q, np.array([], dtype=np.int64)), dtype=np.int64)
        # Hard invariant: no self-match and strictly train-fold donors
        if len(donors) > 0:
            if np.any(donors == q):
                raise RuntimeError(f"Self-match detected for query {q} in {name}!")
            for d in donors:
                if episodes[int(d)]["fold"] != "train":
                    raise RuntimeError(f"Non-train donor {int(d)} leaked into {name}!")

        if len(donors) == 0:
            nomatch_q += 1
            pool_sizes_all.append(0)
            if nomatch_policy == "self_fallback":
                eff_starts += w
                self_fallback_starts += w
            continue

        matched_q += 1
        matched_starts += w
        eff_starts += w
        if ep_is_2step[q]:
            matched_2step_q += 1
        pool_sizes_all.append(len(donors))
        pool_sizes_matched.append(len(donors))

        for d in donors:
            di = int(d)
            uniq_donors.add(di)
            if di not in s5_set:
                uniq_u95.add(di)

        et_arr = ep_tasks[donors] == ep_tasks[q]
        sp_arr = ep_procs[donors] == ep_procs[q]
        w_tot += w
        w_et += w * float(et_arr.mean())
        w_sp += w * float(sp_arr.mean())
        p_tot += len(donors)
        p_et += int(et_arr.sum())
        p_sp += int(sp_arr.sum())

        v0_c = (v0_norm_cpu[q : q + 1] @ v0_norm_cpu[donors].T).squeeze(0).numpy()
        v0_vals.extend(v0_c.tolist())
        same_lay_vals.extend((ep_layouts[donors] == ep_layouts[q]).astype(np.float64).tolist())

        if ep_is_2step[q]:
            m1 = ep_s1[donors] == ep_s1[q]
            m2 = ep_s2[donors] == ep_s2[q]
            mb = m1 & m2
            w_2tot += w
            w_s1 += w * float(m1.mean())
            w_s2 += w * float(m2.mean())
            w_both += w * float(mb.mean())
            p_2tot += len(donors)
            p_s1 += int(m1.sum())
            p_s2 += int(m2.sum())
            p_both += int(mb.sum())

    # Effective self-demo fraction in training batches
    if eff_starts > 0:
        eff_self_frac = (
            base_self_ratio * matched_starts + 1.0 * self_fallback_starts
        ) / float(eff_starts)
    else:
        eff_self_frac = 0.0

    # Unique tasks & procedures covered among matched queries
    kept_q = [int(q) for q in s5_eps if len(donor_map.get(int(q), [])) > 0]
    kept_tasks = len({ep_tasks[q] for q in kept_q})
    kept_procs = len({ep_procs[q] for q in kept_q})

    return {
        "name": name,
        "uses_task_id": bool(uses_task_id),
        "diagnostic_oracle": bool(diagnostic_oracle),
        "nomatch_policy": nomatch_policy,
        "num_queries_total": int(len(s5_eps)),
        "num_queries_matched": int(matched_q),
        "num_queries_nomatch": int(nomatch_q),
        "query_coverage_pct": round(100.0 * matched_q / max(len(s5_eps), 1), 2),
        "num_2step_total": int(total_2step_queries),
        "num_2step_matched": int(matched_2step_q),
        "two_step_coverage_pct": round(100.0 * matched_2step_q / max(total_2step_queries, 1), 2),
        "kept_unique_tasks": int(kept_tasks),
        "kept_unique_procs": int(kept_procs),
        "effective_train_starts": int(eff_starts),
        "effective_starts_pct": round(100.0 * eff_starts / max(total_s5_starts, 1), 2),
        "effective_self_ratio_pct": round(100.0 * eff_self_frac, 3),
        "mean_donors_per_query_all": round(float(np.mean(pool_sizes_all)), 3),
        "mean_donors_per_matched_query": round(float(np.mean(pool_sizes_matched)), 3) if pool_sizes_matched else 0.0,
        "median_donors_per_matched_query": round(float(np.median(pool_sizes_matched)), 2) if pool_sizes_matched else 0.0,
        "min_donors_per_matched_query": int(min(pool_sizes_matched)) if pool_sizes_matched else 0,
        "max_donors_per_matched_query": int(max(pool_sizes_matched)) if pool_sizes_matched else 0,
        "unique_donors_used": int(len(uniq_donors)),
        "unique_u95_donors_used": int(len(uniq_u95)),
        "u95_donor_fraction_pct": round(100.0 * len(uniq_u95) / max(len(uniq_donors), 1), 2),
        # Start-weighted purity (= exact expected fraction of training cross-demo steps)
        "exact_task_purity_pct": round(100.0 * w_et / max(w_tot, 1.0), 2),
        "same_proc_purity_pct": round(100.0 * w_sp / max(w_tot, 1.0), 2),
        "step1_purity_pct": round(100.0 * w_s1 / max(w_2tot, 1.0), 2),
        "step2_purity_pct": round(100.0 * w_s2 / max(w_2tot, 1.0), 2),
        "both_2step_purity_pct": round(100.0 * w_both / max(w_2tot, 1.0), 2),
        # Pair-weighted purity (uniform over query-donor pairs)
        "pair_exact_task_pct": round(100.0 * p_et / max(p_tot, 1), 2),
        "pair_same_proc_pct": round(100.0 * p_sp / max(p_tot, 1), 2),
        "pair_step1_pct": round(100.0 * p_s1 / max(p_2tot, 1), 2),
        "pair_step2_pct": round(100.0 * p_s2 / max(p_2tot, 1), 2),
        "pair_both_2step_pct": round(100.0 * p_both / max(p_2tot, 1), 2),
        # Scene similarity & layout diversity
        "mean_v0_scene_cos": round(float(np.mean(v0_vals)), 4) if v0_vals else 0.0,
        "v0_gt_098_pct": round(100.0 * float(np.mean(np.array(v0_vals) > 0.98)), 2) if v0_vals else 0.0,
        "same_layout_pct": round(100.0 * float(np.mean(same_lay_vals)), 2) if same_lay_vals else 0.0,
    }


def _calibrate_cal_val_diagnostics(
    *,
    seg_repr: Dict[str, Optional[torch.Tensor]],
    meta: Dict[str, Any],
    v0_norm: torch.Tensor,
    beta_ep: float,
    s5_eps: np.ndarray,
    cal_tr: np.ndarray,
    cal_va: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """Strictly zero-task-id S5_cal_val -> S5_cal_train calibration for Confidence Filtering."""
    scorer_pl = torch.load(
        E23_SCORERS_DIR / f"e19_g2_anchor_s{DEFAULT_SEED}" / "best_scorer.pt",
        map_location="cpu",
        weights_only=False,
    )
    stats = ActionReusabilityStats.from_dict(scorer_pl["action_stats"])
    tr_act = load_allowed_segment_actions(cal_tr, allowed_episode_ids=s5_eps)
    va_act = load_allowed_segment_actions(cal_va, allowed_episode_ids=s5_eps)
    tr_phi = build_episode_binned_action_phi(
        extract_weighted_action_phi(tr_act["actions_7d"], stats).to(device),
        tr_act["ep_local_offsets"],
        ep_bins=stats.ep_bins,
    )
    va_phi = build_episode_binned_action_phi(
        extract_weighted_action_phi(va_act["actions_7d"], stats).to(device),
        va_act["ep_local_offsets"],
        ep_bins=stats.ep_bins,
    )
    gt_d_full = compute_pairwise_episode_action_dist(va_phi, tr_phi).cpu().numpy()
    gt_d_h2 = compute_pairwise_episode_action_dist(va_phi[:, 8:], tr_phi[:, 8:]).cpu().numpy()

    va_r = build_episode_repr(seg_repr, meta["mem_offsets"], meta["mem_lengths"], cal_va, ep_bins=16)
    tr_r = build_episode_repr(seg_repr, meta["mem_offsets"], meta["mem_lengths"], cal_tr, ep_bins=16)

    def _sim_slice(sl: slice) -> np.ndarray:
        g = len(range(16)[sl])
        qq = va_r["Q"][:, sl, :].to(device, dtype=torch.float32).reshape(len(cal_va), -1)
        kp = tr_r["K"][:, sl, :].to(device, dtype=torch.float32).reshape(len(cal_tr), -1)
        pq = va_r["phi_hat"][:, sl, :].to(device, dtype=torch.float32).reshape(len(cal_va), -1) / np.sqrt(g)
        pp = tr_r["phi_hat"][:, sl, :].to(device, dtype=torch.float32).reshape(len(cal_tr), -1) / np.sqrt(g)
        return ((qq @ kp.T) / float(g) - beta_ep * torch.cdist(pq, pp, p=2)).cpu().numpy()

    sc_full = _sim_slice(slice(0, 16))
    sc_h2 = _sim_slice(slice(8, 16))
    v0_cal = (v0_norm[cal_va] @ v0_norm[cal_tr].T).cpu().numpy()
    sc_xs = np.where(v0_cal > 0.98, -1e9, sc_full)
    ord_xs = np.argsort(-sc_xs, axis=1)

    # Calibrate med_d F1 strict threshold strictly on S5_cal_val XS Top-1
    top1_idx = ord_xs[:, 0]
    top1_sc = sc_xs[np.arange(len(cal_va)), top1_idx]
    top1_d = gt_d_full[np.arange(len(cal_va)), top1_idx]
    med_d = float(np.median(top1_d))
    is_good_med = top1_d <= med_d
    best_f1 = -1.0
    strict_tau = float(np.median(top1_sc))
    for tau in np.unique(np.quantile(top1_sc, np.linspace(0.05, 0.80, 76))):
        acc = top1_sc >= tau
        tp = float(np.sum(acc & is_good_med))
        fp = float(np.sum(acc & (~is_good_med)))
        fn = float(np.sum((~acc) & is_good_med))
        p = tp / max(tp + fp, 1.0)
        r = tp / max(tp + fn, 1.0)
        f1 = 2.0 * p * r / max(p + r, 1e-8)
        if f1 > best_f1:
            best_f1 = f1
            strict_tau = float(tau)

    cal_summary: Dict[str, Any] = {
        "uses_task_id": False,
        "uses_u95_actions": False,
        "cal_val_med_d_thresh": round(med_d, 5),
        "strict_med_d_f1_tau": round(strict_tau, 5),
        "candidates": {},
    }
    for cname, fn in [
        ("Raw_Top8", lambda i: np.argsort(-sc_full[i])[:8]),
        ("XS_Top8", lambda i: ord_xs[i, :8]),
        ("XS_Top4", lambda i: ord_xs[i, :4]),
        ("XS_Top2", lambda i: ord_xs[i, :2]),
        ("XS_Top1", lambda i: ord_xs[i, :1]),
        (
            "XS_Top8_H2_020",
            lambda i: ord_xs[i, :8][
                sc_h2[i, ord_xs[i, :8]] >= sc_h2[i, ord_xs[i, :8]].max() - 0.20
            ],
        ),
    ]:
        df, dh2 = [], []
        for i in range(len(cal_va)):
            idx = fn(i)
            df.append(float(gt_d_full[i, idx].mean()))
            dh2.append(float(gt_d_h2[i, idx].mean()))
        cal_summary["candidates"][cname] = {
            "cal_val_full_d": round(float(np.mean(df)), 5),
            "cal_val_h2_d": round(float(np.mean(dh2)), 5),
        }
    return cal_summary


def _save_donor_table(
    out_path: Path,
    *,
    condition_key: str,
    description: str,
    s5_eps: np.ndarray,
    donor_map: Dict[int, np.ndarray],
    score_map: Dict[int, np.ndarray],
    uses_task_id: bool,
    diagnostic_oracle: bool,
    nomatch_policy: str,
    nomatch_ep_tau: float,
    audit_metrics: Dict[str, Any],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Save ragged donor lists cleanly as dict[int, np.ndarray] plus metadata
    payload = {
        "condition_key": condition_key,
        "description": description,
        "encoder_key": "e19_g2",
        "matcher_key": "full_anchor",
        "scorer_seed": DEFAULT_SEED,
        "uses_task_id": bool(uses_task_id),
        "diagnostic_oracle": bool(diagnostic_oracle),
        "uses_u95_actions": False,
        "nomatch_policy": str(nomatch_policy),
        "nomatch_ep_tau": float(nomatch_ep_tau),
        "query_ep_ids": s5_eps.astype(np.int64),
        "donor_map": {int(k): np.asarray(v, dtype=np.int32) for k, v in donor_map.items()},
        "score_map": {int(k): np.asarray(v, dtype=np.float32) for k, v in score_map.items()},
        "audit_metrics": audit_metrics,
    }
    torch.save(payload, out_path)


@torch.inference_mode()
def build_all_diagnostic_tables_and_audit(device: torch.device = torch.device("cuda")) -> Dict[str, Any]:
    """Build all causal-diagnosis donor tables + full offline purity & pool-size audit."""
    t0 = time.monotonic()
    E23_DIAG_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    cal = json.loads(CAL_SPLIT_PATH.read_text())
    s5_eps = np.array(cal["s5_episode_indices"], dtype=np.int64)
    cal_tr = np.array(cal["cal_train_episode_indices"], dtype=np.int64)
    cal_va = np.array(cal["cal_val_episode_indices"], dtype=np.int64)
    v100_eps = np.array([i for i, e in enumerate(episodes) if e["fold"] == "train"], dtype=np.int64)

    ep_tasks = np.array([str(e["task"]) for e in episodes], dtype=object)
    ep_procs = np.array([canonical_procedure(e) for e in episodes], dtype=object)
    ep_nstarts = compute_valid_starts_per_episode(len(episodes))

    v0_raw = torch.load(E23_CACHE_DIR / "segment_v0_fp16.pt", map_location="cpu", weights_only=False)["ep_v0"]
    v0_norm_cpu = F.normalize(v0_raw.float().reshape(len(episodes), -1), dim=-1)
    v0_norm_gpu = v0_norm_cpu.to(device)
    v0_sim = (v0_norm_gpu[s5_eps] @ v0_norm_gpu[v100_eps].T).cpu().numpy()

    meta = load_segment_metadata()
    caches = {"e19_g2": load_encoder_cache("e19_g2")}
    bundle = build_matcher("full_anchor", seed=DEFAULT_SEED, device=device, encoder_caches=caches)
    seg_repr = encode_segments_repr(bundle, caches["e19_g2"]["mem_b"], device=device, out_device=torch.device("cpu"))
    q_repr = build_episode_repr(seg_repr, meta["mem_offsets"], meta["mem_lengths"], s5_eps, ep_bins=16)
    p_repr = build_episode_repr(seg_repr, meta["mem_offsets"], meta["mem_lengths"], v100_eps, ep_bins=16)

    Nq, G, D = q_repr["Q"].shape
    Np = p_repr["Q"].shape[0]
    beta_ep = float(bundle.scorer.beta_ep.item())
    q_t = torch.from_numpy(s5_eps).to(device)
    p_t = torch.from_numpy(v100_eps).to(device)

    def _compute_sim(sl: slice) -> np.ndarray:
        g = len(range(16)[sl])
        qq = q_repr["Q"][:, sl, :].to(device, dtype=torch.float32).reshape(Nq, g * D)
        kp = p_repr["K"][:, sl, :].to(device, dtype=torch.float32).reshape(Np, g * D)
        pq = q_repr["phi_hat"][:, sl, :].to(device, dtype=torch.float32).reshape(Nq, -1) / np.sqrt(g)
        pp = p_repr["phi_hat"][:, sl, :].to(device, dtype=torch.float32).reshape(Np, -1) / np.sqrt(g)
        s = (qq @ kp.T) / float(g) - beta_ep * torch.cdist(pq, pp, p=2)
        return s.masked_fill(q_t[:, None] == p_t[None, :], -1e9).cpu().numpy()

    sim_full = _compute_sim(slice(0, 16))
    sim_h2 = _compute_sim(slice(8, 16))

    # Strictly zero-task-id S5_cal_val calibration summary
    cal_val_summary = _calibrate_cal_val_diagnostics(
        seg_repr=seg_repr,
        meta=meta,
        v0_norm=v0_norm_gpu,
        beta_ep=beta_ep,
        s5_eps=s5_eps,
        cal_tr=cal_tr,
        cal_va=cal_va,
        device=device,
    )
    strict_tau = float(cal_val_summary["strict_med_d_f1_tau"])

    # Exact baseline table & base S5_cal_val tau from E23 Phase 1
    base_tbl = torch.load(
        E23_RETRIEVAL_DIR / f"s5_to_v100_full_anchor_s{DEFAULT_SEED}.pt",
        map_location="cpu",
        weights_only=False,
    )
    base_tau = float(base_tbl["nomatch_ep_tau"])

    # Sorted full-pool & cross-scene (v0 <= 0.98) rankings
    ord_raw = np.argsort(-sim_full, axis=1)
    sc_raw = np.take_along_axis(sim_full, ord_raw, axis=1)
    ep_raw = v100_eps[ord_raw]

    sim_xs = np.where(v0_sim > 0.98, -1e9, sim_full)
    ord_xs = np.argsort(-sim_xs, axis=1)
    sc_xs = np.take_along_axis(sim_xs, ord_xs, axis=1)
    ep_xs = v100_eps[ord_xs]

    # --- Build all donor maps for the 5 trainable conditions + reference/ablation audit entries ---
    # 0. E22-A reference (S_5% task_id)
    dm_e22_a: Dict[int, np.ndarray] = {}
    for q in s5_eps:
        qi = int(q)
        dm_e22_a[qi] = np.array(
            [int(d) for d in s5_eps if int(d) != qi and ep_tasks[int(d)] == ep_tasks[qi]],
            dtype=np.int32,
        )

    # 1. C_baseline_top8 (EXACT match to E23-C Phase 2 donor map)
    dm_base: Dict[int, np.ndarray] = {}
    sm_base: Dict[int, np.ndarray] = {}
    b_q = np.asarray(base_tbl["query_ep_ids"], dtype=np.int64)
    b_d = np.asarray(base_tbl["topk_donor_ep_ids"], dtype=np.int64)
    b_s = np.asarray(base_tbl["topk_scores"], dtype=np.float32)
    for i, q in enumerate(b_q):
        qi = int(q)
        c = b_d[i, :8]
        s = b_s[i, :8]
        m = (c != qi) & (s >= base_tau)
        if np.any(m):
            dm_base[qi] = c[m].astype(np.int32)
            sm_base[qi] = s[m].astype(np.float32)

    # 2. O_proc_top8 (Diagnostic Oracle: full-pool Anchor ranked, GT Canonical Procedure filtered, Top-8)
    dm_oproc: Dict[int, np.ndarray] = {}
    sm_oproc: Dict[int, np.ndarray] = {}
    for i, q in enumerate(s5_eps):
        qi = int(q)
        mask = ep_procs[ep_raw[i]] == ep_procs[qi]
        dm_oproc[qi] = ep_raw[i][mask][:8].astype(np.int32)
        sm_oproc[qi] = sc_raw[i][mask][:8].astype(np.float32)

    # 3. O_task_top8 (Diagnostic Oracle: full-pool Anchor ranked, GT task_id filtered, Top-8)
    dm_otask: Dict[int, np.ndarray] = {}
    sm_otask: Dict[int, np.ndarray] = {}
    for i, q in enumerate(s5_eps):
        qi = int(q)
        mask = ep_tasks[ep_raw[i]] == ep_tasks[qi]
        dm_otask[qi] = ep_raw[i][mask][:8].astype(np.int32)
        sm_otask[qi] = sc_raw[i][mask][:8].astype(np.float32)

    # 4a. F_xs_top1 (Zero task_id: v0<=0.98, Top-1, base S5_cal_val tau=-3.188, drop No-Match)
    dm_xs_top1: Dict[int, np.ndarray] = {}
    sm_xs_top1: Dict[int, np.ndarray] = {}
    for i, q in enumerate(s5_eps):
        qi = int(q)
        if sc_xs[i, 0] >= base_tau:
            dm_xs_top1[qi] = ep_xs[i, :1].astype(np.int32)
            sm_xs_top1[qi] = sc_xs[i, :1].astype(np.float32)

    # 4b. F_xs_top8_h2 (Zero task_id: v0<=0.98, Top-8 + H2>=maxH2-0.20 + base tau=-3.188, drop No-Match)
    dm_xs_h2: Dict[int, np.ndarray] = {}
    sm_xs_h2: Dict[int, np.ndarray] = {}
    for i, q in enumerate(s5_eps):
        qi = int(q)
        idx8 = ord_xs[i, :8]
        sf = sim_full[i, idx8]
        sh2 = sim_h2[i, idx8]
        keep = (sf >= base_tau) & (sh2 >= np.max(sh2) - 0.20)
        if np.any(keep):
            dm_xs_h2[qi] = v100_eps[idx8[keep]].astype(np.int32)
            sm_xs_h2[qi] = sf[keep].astype(np.float32)

    # Additional offline audit-only ablations (to fully document Top-1/Top-K, threshold & No-Match behavior!)
    def _topk_dm(ep_arr: np.ndarray, sc_arr: np.ndarray, k: int, tau: float) -> Dict[int, np.ndarray]:
        out: Dict[int, np.ndarray] = {}
        for i, q in enumerate(s5_eps):
            qi = int(q)
            m = sc_arr[i, :k] >= tau
            if np.any(m):
                out[qi] = ep_arr[i, :k][m].astype(np.int32)
        return out

    audit_entries_spec = [
        ("A_e22_s5_taskid", dm_e22_a, "drop", True, True),
        ("C_baseline_top8", dm_base, "self_fallback", False, False),
        ("ablation_raw_top4", _topk_dm(ep_raw, sc_raw, 4, base_tau), "drop", False, False),
        ("ablation_raw_top2", _topk_dm(ep_raw, sc_raw, 2, base_tau), "drop", False, False),
        ("ablation_raw_top1", _topk_dm(ep_raw, sc_raw, 1, base_tau), "drop", False, False),
        ("ablation_raw_top1_strict_tau", _topk_dm(ep_raw, sc_raw, 1, strict_tau), "drop", False, False),
        ("ablation_xs_top8", _topk_dm(ep_xs, sc_xs, 8, base_tau), "drop", False, False),
        ("ablation_xs_top4", _topk_dm(ep_xs, sc_xs, 4, base_tau), "drop", False, False),
        ("ablation_xs_top2", _topk_dm(ep_xs, sc_xs, 2, base_tau), "drop", False, False),
        ("F_xs_top1", dm_xs_top1, "drop", False, False),
        ("ablation_xs_top1_strict_tau", _topk_dm(ep_xs, sc_xs, 1, strict_tau), "drop", False, False),
        ("F_xs_top8_h2", dm_xs_h2, "drop", False, False),
        ("O_proc_top8", dm_oproc, "drop", True, True),
        ("O_task_top8", dm_otask, "drop", True, True),
    ]

    audit_rows: List[Dict[str, Any]] = []
    audit_by_name: Dict[str, Dict[str, Any]] = {}
    for aname, dmap, nm_pol, uses_tid, is_ora in audit_entries_spec:
        row = audit_donor_map(
            name=aname,
            donor_map=dmap,
            s5_eps=s5_eps,
            episodes=episodes,
            ep_nstarts=ep_nstarts,
            v0_norm_cpu=v0_norm_cpu,
            nomatch_policy=nm_pol,
            uses_task_id=uses_tid,
            diagnostic_oracle=is_ora,
        )
        audit_rows.append(row)
        audit_by_name[aname] = row
        print(
            f"[DonorAudit] {aname:28s} | Q={row['num_queries_matched']:3d}(2st={row['num_2step_matched']:3d}) "
            f"st={row['effective_train_starts']:5d}({row['effective_starts_pct']:5.1f}%) "
            f"K={row['mean_donors_per_matched_query']:4.2f} uD={row['unique_donors_used']:4d} | "
            f"ET={row['exact_task_purity_pct']:5.1f}% SP={row['same_proc_purity_pct']:5.1f}% | "
            f"S1={row['step1_purity_pct']:5.1f}% S2={row['step2_purity_pct']:5.1f}% Both={row['both_2step_purity_pct']:5.1f}% | "
            f"v0>0.98={row['v0_gt_098_pct']:4.1f}%",
            flush=True,
        )

    # Save the 5 trainable donor tables
    trainable_tables = [
        ("C_baseline_top8", dm_base, sm_base, base_tau),
        ("O_proc_top8", dm_oproc, sm_oproc, -1e9),
        ("O_task_top8", dm_otask, sm_otask, -1e9),
        ("F_xs_top1", dm_xs_top1, sm_xs_top1, base_tau),
        ("F_xs_top8_h2", dm_xs_h2, sm_xs_h2, base_tau),
    ]
    for ckey, dmap, smap, tau_val in trainable_tables:
        spec = DIAG_CONDITIONS[ckey]
        _save_donor_table(
            E23_DIAG_TABLES_DIR / f"{ckey}.pt",
            condition_key=ckey,
            description=spec["display_name"],
            s5_eps=s5_eps,
            donor_map=dmap,
            score_map=smap,
            uses_task_id=spec["uses_task_id"],
            diagnostic_oracle=spec["diagnostic_oracle"],
            nomatch_policy=spec["nomatch_policy"],
            nomatch_ep_tau=tau_val,
            audit_metrics=audit_by_name[ckey],
        )

    # Also record the same-scene clone diagnostic (explaining why Raw Top-1 fails!)
    q2_idx = [i for i, q in enumerate(s5_eps) if len(parse_logical_steps(ep_procs[int(q)])) == 2]
    rank1_v0 = np.array(
        [float((v0_norm_cpu[int(s5_eps[i])] * v0_norm_cpu[int(ep_raw[i, 0])]).sum()) for i in q2_idx]
    )
    rank1_sp = np.array([ep_procs[int(s5_eps[i])] == ep_procs[int(ep_raw[i, 0])] for i in q2_idx])
    clone_diag = {
        "n_2step_queries": len(q2_idx),
        "raw_rank1_v0_gt_099_pct": round(100.0 * float(np.mean(rank1_v0 > 0.99)), 2),
        "raw_rank1_sp_when_v0_gt_099_pct": round(100.0 * float(rank1_sp[rank1_v0 > 0.99].mean()), 2),
        "raw_rank1_sp_when_v0_le_099_pct": round(100.0 * float(rank1_sp[rank1_v0 <= 0.99].mean()), 2),
        "raw_rank1_v0_gt_098_pct": round(100.0 * float(np.mean(rank1_v0 > 0.98)), 2),
        "raw_rank1_sp_when_v0_gt_098_pct": round(100.0 * float(rank1_sp[rank1_v0 > 0.98].mean()), 2),
        "raw_rank1_sp_when_v0_le_098_pct": round(100.0 * float(rank1_sp[rank1_v0 <= 0.98].mean()), 2),
    }

    full_audit = {
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "s5_cal_val_selection_zero_task_id": cal_val_summary,
        "same_scene_clone_mechanism": clone_diag,
        "conditions": audit_by_name,
        "ordered_rows": audit_rows,
    }
    atomic_write_json(full_audit, E23_DIAG_DIR / "donor_purity_audit.json")

    csv_path = E23_DIAG_DIR / "donor_purity_audit.csv"
    fieldnames = list(audit_rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in audit_rows:
            w.writerow(r)

    print(f"[DonorAudit] Saved {E23_DIAG_DIR / 'donor_purity_audit.json'} & {csv_path} in {full_audit['elapsed_sec']}s", flush=True)
    return full_audit


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    build_all_diagnostic_tables_and_audit(device=dev)
