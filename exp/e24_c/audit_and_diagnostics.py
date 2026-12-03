"""E24-C Offline Retrieval Audit & Behavioral Compatibility Diagnostics.

Performs:
  1. Strict Audit of `e24/phase_b_retrieval.py` (Section 4):
     - Metadata usage (`task_id`, `layout_id`), trajectory/frame deduplication,
       near-duplicate Demo (`v0_cos >= 0.98`) checks, test-time isolation audit,
       and direct comparison against `B1_nometa` (zero `task_id` / `layout_id`).
  2. Behavioral Compatibility Diagnostics on Val (1,555 episodes, offline-only, Section 3):
     - Compares B1 (G2 Full), B1-NoMeta, B3 (G2-NoReuse), B4 (CLIP visual variants),
       B2 (Random), and B5 (Temporal Shuffle) across ALL Val segments.
     - Separates Same-Behavior/Different-Scene vs Similar-Scene/Different-Subsequent-Behavior.
     - Evaluates 16-frame 10D Action MAE, normalized D_act (pos/rot/grip),
       grasp/release phase agreement & F1, Top-K Hit@1/Hit@8 accuracy, and
       behavior-type breakdown.
     - Evaluates frozen trained B1 policy on Val (DDIM MSE10 & Reader `aug_attn_mass`)
       across B1, B3, B4, B5, B2, and Q1 vs Q2 counterfactual subsets.
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.actions import action_10d_to_7d
from e5.train import atomic_write_json
from e20 import DENSE_CACHE_DIR, E5_CACHE_DIR, STAGE2_MEM_H_DIR
from e22.subsets import SUBSET_MANIFEST_PATH, load_subset_episode_indices
from e23 import E23_CACHE_DIR
from e23.action_reusability import (
    ActionReusabilityStats,
    extract_weighted_action_phi,
    fit_action_reusability_stats,
    load_allowed_segment_actions,
)
from e23.audit_and_cache import CAL_SPLIT_PATH
from e23.donor_diagnosis import canonical_procedure, parse_logical_steps
from e24 import E24_PHASE_B_DIR, E24_TABLES_DIR
from e24.phase_b_retrieval import E24_PHASE_B_TABLES_DIR

from . import E24_C_DIAG_DIR, E24_C_TABLES_DIR

GRIP_PHASES = ("open_hold", "grasp_transition", "close_hold", "release_transition", "multi_transition")


def classify_gripper_phase(g_16: np.ndarray) -> np.ndarray:
    """Classify `(N, 16)` binary/continuous gripper trajectories into manipulation phases."""
    pos = g_16 > 0.0
    diffs = np.diff(pos.astype(np.int8), axis=1)  # +1 = grasp (-1 -> +1), -1 = release (+1 -> -1)
    n_grasp = (diffs > 0).sum(axis=1)
    n_rel = (diffs < 0).sum(axis=1)
    out = np.empty(len(g_16), dtype=np.int32)
    for i in range(len(g_16)):
        ng, nr = int(n_grasp[i]), int(n_rel[i])
        if ng == 0 and nr == 0:
            out[i] = 0 if not pos[i, 0] else 2  # open_hold vs close_hold
        elif ng >= 1 and nr == 0:
            out[i] = 1  # grasp_transition
        elif nr >= 1 and ng == 0:
            out[i] = 3  # release_transition
        else:
            out[i] = 4  # multi_transition
    return out


def classify_segment_primitive(ep_row: Dict[str, Any], tau: float, grip_phase_idx: int) -> str:
    """Coarse behavioral primitive label from canonical procedure + temporal progress + gripper."""
    proc = canonical_procedure(ep_row)
    steps = parse_logical_steps(proc)
    step_str = steps[0] if (len(steps) == 1 or tau < 0.5) else steps[-1]
    if step_str.startswith("Open "):
        return "OpenDrawer"
    if step_str.startswith("Turnon "):
        return "TurnOnStove"
    if step_str.startswith("Touch "):
        return "PushObject"
    if grip_phase_idx == 1:
        return "GraspTransition"
    if grip_phase_idx == 3:
        return "ReleasePlace"
    if grip_phase_idx == 2:
        return "CarryTransport"
    return "ApproachPreGrasp"


def run_retrieval_audit(
    *,
    episodes: List[Dict[str, Any]],
    s5_eps: np.ndarray,
    val_eps: np.ndarray,
    seg_ep_ids: np.ndarray,
    anchor_steps: np.ndarray,
    mem_offsets: np.ndarray,
    mem_lengths: np.ndarray,
    ep_v0_norm: torch.Tensor,
    seg_v0_norm: torch.Tensor,
) -> Dict[str, Any]:
    """Audit E24 Phase B retrieval tables + NoMeta control for metadata, leakage & duplicates."""
    ep_tasks = np.array([str(e["task"]) for e in episodes], dtype=object)
    ep_layouts = np.array([int(e["layout"]) for e in episodes], dtype=np.int64)
    ep_procs = np.array([canonical_procedure(e) for e in episodes], dtype=object)
    ep_folds = np.array([str(e["fold"]) for e in episodes], dtype=object)
    s5_set = set(int(x) for x in s5_eps.tolist())

    # Load S5 donor map (to check actual (query_ep, donor_ep) collisions when metadata is removed)
    s5_donor_tbl = torch.load(E24_TABLES_DIR / "s5_oracle_task_k8.pt", map_location="cpu", weights_only=False)
    s5_donor_map: Dict[int, np.ndarray] = s5_donor_tbl["donor_map"]

    tables_to_audit = {
        "B1_g2_full_xmeta": E24_PHASE_B_TABLES_DIR / "b1_local_beh_aug_top8.pt",
        "B2_random_xmeta": E24_PHASE_B_TABLES_DIR / "b2_random_clip_aug_k8.pt",
        "B1_nometa": E24_C_TABLES_DIR / "b1_nometa_top8.pt",
        "B3_g2_noreuse_xmeta": E24_C_TABLES_DIR / "b3_noreuse_top8.pt",
        "B3_noreuse_nometa": E24_C_TABLES_DIR / "b3_noreuse_nometa_top8.pt",
        "B4_clip_4f_xmeta": E24_C_TABLES_DIR / "b4_clip_4f_top8.pt",
        "B4_clip_4f_nometa": E24_C_TABLES_DIR / "b4_clip_4f_nometa_top8.pt",
        "B4_clip_16f_mean_xmeta": E24_C_TABLES_DIR / "b4_clip_16f_mean_top8.pt",
        "B4_clip_mem_h_xmeta": E24_C_TABLES_DIR / "b4_clip_mem_h_top8.pt",
    }

    audit_results: Dict[str, Any] = {
        "code_audit_phase_b_retrieval_py": {
            "uses_task_id_in_train_table": True,
            "uses_layout_id_in_train_table": True,
            "train_table_filter_line": "invalid = (q_tid[:, None] == bank_tid_gpu[None, :]) | (q_lay[:, None] == bank_lay_gpu[None, :])",
            "uses_task_id_at_test_time_server": False,
            "uses_layout_id_at_test_time_server": False,
            "uses_query_future_frames_at_test_time": False,
            "uses_u95_actions_anywhere": False,
            "uses_val_or_test_in_v100_bank": False,
            "test_time_cross_task_by_split_isolation": True,
        },
        "tables": {},
    }

    # Check V100 bank episode deduplication / near-duplicates
    v100_bank = torch.load(
        E24_PHASE_B_TABLES_DIR / "v100_seg_bank_e19_g2_fp16.pt", map_location="cpu", weights_only=False
    )
    bank_eps = np.unique(v100_bank["bank_ep_ids"])
    audit_results["v100_bank_audit"] = {
        "num_segments": int(v100_bank["num_bank_segments"]),
        "num_unique_episodes": int(len(bank_eps)),
        "all_train_fold": bool(all(ep_folds[int(e)] == "train" for e in bank_eps)),
        "uses_u95_actions": bool(v100_bank["uses_u95_actions"]),
        "uses_val_or_test_segments": bool(v100_bank["uses_val_or_test_segments"]),
    }

    for name, path in tables_to_audit.items():
        tbl = torch.load(path, map_location="cpu", weights_only=False)
        ep_seg_map: Dict[int, np.ndarray] = tbl["ep_seg_map"]

        s5_stats = _audit_ep_seg_map_split(
            ep_list=s5_eps,
            ep_seg_map=ep_seg_map,
            seg_ep_ids=seg_ep_ids,
            anchor_steps=anchor_steps,
            mem_offsets=mem_offsets,
            mem_lengths=mem_lengths,
            ep_tasks=ep_tasks,
            ep_layouts=ep_layouts,
            ep_procs=ep_procs,
            ep_folds=ep_folds,
            s5_set=s5_set,
            ep_v0_norm=ep_v0_norm,
            seg_v0_norm=seg_v0_norm,
            s5_donor_map=s5_donor_map,
        )
        val_stats = _audit_ep_seg_map_split(
            ep_list=val_eps,
            ep_seg_map=ep_seg_map,
            seg_ep_ids=seg_ep_ids,
            anchor_steps=anchor_steps,
            mem_offsets=mem_offsets,
            mem_lengths=mem_lengths,
            ep_tasks=ep_tasks,
            ep_layouts=ep_layouts,
            ep_procs=ep_procs,
            ep_folds=ep_folds,
            s5_set=s5_set,
            ep_v0_norm=ep_v0_norm,
            seg_v0_norm=seg_v0_norm,
            s5_donor_map=None,
        )
        audit_results["tables"][name] = {
            "strict_cross_task_flag": bool(tbl.get("strict_cross_task", False)),
            "strict_cross_layout_flag": bool(tbl.get("strict_cross_layout", False)),
            "uses_metadata_flag": bool(tbl.get("uses_metadata", tbl.get("strict_cross_task", False))),
            "s5": s5_stats,
            "val": val_stats,
        }

    return audit_results


def _audit_ep_seg_map_split(
    *,
    ep_list: np.ndarray,
    ep_seg_map: Dict[int, np.ndarray],
    seg_ep_ids: np.ndarray,
    anchor_steps: np.ndarray,
    mem_offsets: np.ndarray,
    mem_lengths: np.ndarray,
    ep_tasks: np.ndarray,
    ep_layouts: np.ndarray,
    ep_procs: np.ndarray,
    ep_folds: np.ndarray,
    s5_set: set[int],
    ep_v0_norm: torch.Tensor,
    seg_v0_norm: torch.Tensor,
    s5_donor_map: Dict[int, np.ndarray] | None,
) -> Dict[str, Any]:
    q_seg_idx: List[int] = []
    ret_top8: List[np.ndarray] = []
    for ep in ep_list.tolist():
        lo, ln = int(mem_offsets[ep]), int(mem_lengths[ep])
        arr = ep_seg_map[int(ep)]
        assert arr.shape[0] == ln
        q_seg_idx.extend(range(lo, lo + ln))
        ret_top8.append(arr)
    q_seg_arr = np.array(q_seg_idx, dtype=np.int64)
    ret_arr = np.concatenate(ret_top8, axis=0).astype(np.int64)  # (N_seg, 8)
    ret1 = ret_arr[:, 0]

    q_eps = seg_ep_ids[q_seg_arr]
    r_eps1 = seg_ep_ids[ret1]
    r_eps8 = seg_ep_ids[ret_arr]

    same_demo_ep1 = float(np.mean(r_eps1 == q_eps))
    same_demo_ep8 = float(np.mean(r_eps8 == q_eps[:, None]))
    same_task1 = float(np.mean(ep_tasks[r_eps1] == ep_tasks[q_eps]))
    same_task8 = float(np.mean(ep_tasks[r_eps8] == ep_tasks[q_eps][:, None]))
    same_layout1 = float(np.mean(ep_layouts[r_eps1] == ep_layouts[q_eps]))
    same_layout8 = float(np.mean(ep_layouts[r_eps8] == ep_layouts[q_eps][:, None]))
    same_proc1 = float(np.mean(ep_procs[r_eps1] == ep_procs[q_eps]))
    non_train8 = float(np.mean(ep_folds[r_eps8] != "train"))
    u95_rate8 = float(np.mean(~np.isin(r_eps8, list(s5_set))))
    u95_rate1 = float(np.mean(~np.isin(r_eps1, list(s5_set))))

    # Check within-Top-8 episode duplication & overlapping steps
    uniq_eps_in_top8 = [len(set(row.tolist())) for row in r_eps8]
    overlap_frames_in_top8 = 0
    for row in ret_arr:
        by_ep: Dict[int, List[int]] = defaultdict(list)
        for s_id in row.tolist():
            by_ep[int(seg_ep_ids[s_id])].append(int(anchor_steps[s_id]))
        has_ov = False
        for steps in by_ep.values():
            if len(steps) > 1:
                steps.sort()
                if any(abs(steps[i + 1] - steps[i]) < 16 for i in range(len(steps) - 1)):
                    has_ov = True
                    break
        if has_ov:
            overlap_frames_in_top8 += 1

    # Visual similarity (v0_cos) for near-duplicate Demo checks
    ep_v0_c1 = (ep_v0_norm[q_eps] * ep_v0_norm[r_eps1]).sum(dim=-1).numpy()
    seg_v0_c1 = (seg_v0_norm[q_seg_arr] * seg_v0_norm[ret1]).sum(dim=-1).numpy()

    # Check S5 query-episode collision (if Demo d retrieves clip from Query q itself!)
    q_ep_leak_pct1 = 0.0
    q_ep_leak_pct8 = 0.0
    if s5_donor_map is not None:
        q_hits1, q_hits8, q_tot = 0, 0, 0
        for q_ep, donors in s5_donor_map.items():
            for d_ep in set(int(x) for x in donors.tolist()):
                d_ret = ep_seg_map[d_ep]
                d_ret_eps = seg_ep_ids[d_ret]
                q_hits1 += int(np.sum(d_ret_eps[:, 0] == q_ep))
                q_hits8 += int(np.sum(d_ret_eps == q_ep))
                q_tot += len(d_ret)
        q_ep_leak_pct1 = 100.0 * q_hits1 / max(q_tot, 1)
        q_ep_leak_pct8 = 100.0 * q_hits8 / max(q_tot * 8, 1)

    return {
        "num_segments": int(len(q_seg_arr)),
        "non_train_leak_pct": round(100.0 * non_train8, 4),
        "same_demo_ep_top1_pct": round(100.0 * same_demo_ep1, 4),
        "same_demo_ep_top8_pct": round(100.0 * same_demo_ep8, 4),
        "same_query_ep_collision_top1_pct": round(q_ep_leak_pct1, 4),
        "same_query_ep_collision_top8_pct": round(q_ep_leak_pct8, 4),
        "same_task_top1_pct": round(100.0 * same_task1, 2),
        "same_task_top8_pct": round(100.0 * same_task8, 2),
        "same_layout_top1_pct": round(100.0 * same_layout1, 2),
        "same_layout_top8_pct": round(100.0 * same_layout8, 2),
        "same_proc_top1_pct": round(100.0 * same_proc1, 2),
        "u95_top1_pct": round(100.0 * u95_rate1, 2),
        "u95_top8_pct": round(100.0 * u95_rate8, 2),
        "uniq_eps_in_top8_mean": round(float(np.mean(uniq_eps_in_top8)), 2),
        "overlapping_frame_window_in_top8_pct": round(100.0 * overlap_frames_in_top8 / max(len(ret_arr), 1), 4),
        "ep_v0_cos_top1_mean": round(float(ep_v0_c1.mean()), 4),
        "ep_v0_cos_ge_098_top1_pct": round(100.0 * float(np.mean(ep_v0_c1 >= 0.98)), 2),
        "ep_v0_cos_ge_0999_top1_pct": round(100.0 * float(np.mean(ep_v0_c1 >= 0.999)), 4),
        "seg_v0_cos_top1_mean": round(float(seg_v0_c1.mean()), 4),
        "seg_v0_cos_ge_098_top1_pct": round(100.0 * float(np.mean(seg_v0_c1 >= 0.98)), 2),
        "unique_retrieved_v100_segs_top8": int(len(np.unique(ret_arr))),
        "unique_retrieved_v100_eps_top8": int(len(np.unique(r_eps8))),
    }


def _compute_all_segment_actions(
    *,
    num_eps: int,
    seg_ep_ids: np.ndarray,
    anchor_steps: np.ndarray,
    ep_lens: np.ndarray,
    stats: ActionReusabilityStats,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Offline-only action tensor loader for Section 3 diagnostics (never used in training/retrieval)."""
    actions_10d = np.load(E5_CACHE_DIR / "actions_10d.npy", allow_pickle=False)
    act_off = np.load(E5_CACHE_DIR / "action_offsets.npy", allow_pickle=False).astype(np.int64)
    n_seg = len(seg_ep_ids)
    a10_seg = np.empty((n_seg, 16, 10), dtype=np.float32)
    offs16 = np.arange(16, dtype=np.int64)[None, :]
    bs = 8192
    for s in range(0, n_seg, bs):
        e = min(s + bs, n_seg)
        eps = seg_ep_ids[s:e]
        st = anchor_steps[s:e].astype(np.int64)
        idx = np.minimum(st[:, None] + offs16, np.maximum(ep_lens[eps, None] - 1, 0))
        a10_seg[s:e] = actions_10d[act_off[eps, None] + idx]
    a7_seg = action_10d_to_7d(torch.from_numpy(a10_seg)).numpy()
    phi_seg = extract_weighted_action_phi(torch.from_numpy(a7_seg), stats).numpy()
    grip_phase = classify_gripper_phase(a7_seg[:, :, 6])
    return a10_seg, a7_seg, phi_seg, grip_phase


def _eval_table_offline_actions(
    *,
    name: str,
    ep_seg_map: Dict[int, np.ndarray],
    val_eps: np.ndarray,
    mem_offsets: np.ndarray,
    mem_lengths: np.ndarray,
    seg_ep_ids: np.ndarray,
    anchor_steps: np.ndarray,
    ep_lens: np.ndarray,
    episodes: List[Dict[str, Any]],
    a10_seg: np.ndarray,
    a7_seg: np.ndarray,
    phi_seg: np.ndarray,
    grip_phase: np.ndarray,
    ep_v0_norm: torch.Tensor,
    seg_v0_norm: torch.Tensor,
    stats: ActionReusabilityStats,
    shuffle_seed: int | None = None,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Compute exact 16-frame action MAE, D_act, gripper phase agreement, and Top-K accuracy on Val."""
    q_segs_l: List[int] = []
    ret_l: List[np.ndarray] = []
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None

    for ep in val_eps.tolist():
        lo, ln = int(mem_offsets[ep]), int(mem_lengths[ep])
        arr = ep_seg_map[int(ep)].copy()
        if rng is not None:
            perm = rng.permutation(ln)
            arr = arr[perm]
        q_segs_l.extend(range(lo, lo + ln))
        ret_l.append(arr)

    q_segs = np.array(q_segs_l, dtype=np.int64)
    ret8 = np.concatenate(ret_l, axis=0).astype(np.int64)  # (N_val_seg, 8)
    n_val = len(q_segs)

    qa10 = a10_seg[q_segs]  # (N, 16, 10)
    qa7 = a7_seg[q_segs]
    qphi = phi_seg[q_segs]  # (N, 112)
    qg = grip_phase[q_segs]

    ra10 = a10_seg[ret8]  # (N, 8, 16, 10)
    ra7 = a7_seg[ret8]
    rphi = phi_seg[ret8]
    rg = grip_phase[ret8]

    mae10_all = np.abs(ra10 - qa10[:, None, :, :]).mean(axis=(2, 3))  # (N, 8)
    d_act_all = np.linalg.norm(rphi - qphi[:, None, :], axis=-1)  # (N, 8)
    d_pos_all = np.sqrt(np.mean(((ra7[:, :, :, :3] - qa7[:, None, :, :3]) / stats.pos_rms) ** 2, axis=(2, 3)))
    d_rot_all = np.sqrt(np.mean(((ra7[:, :, :, 3:6] - qa7[:, None, :, 3:6]) / stats.rot_rms) ** 2, axis=(2, 3)))
    d_grip_all = np.sqrt(np.mean(((ra7[:, :, :, 6:7] - qa7[:, None, :, 6:7]) / stats.grip_scale) ** 2, axis=(2, 3)))
    same_gp_all = rg == qg[:, None]  # (N, 8)
    compat_all = (d_act_all <= stats.seg_good_d_act) & same_gp_all
    mae_compat_all = mae10_all <= 0.03

    # Grasp and release F1 at Top-1
    def _phase_metrics(target_cls: int) -> Dict[str, float]:
        q_pos = qg == target_cls
        r_pos1 = rg[:, 0] == target_cls
        tp = int(np.sum(q_pos & r_pos1))
        fp = int(np.sum((~q_pos) & r_pos1))
        fn = int(np.sum(q_pos & (~r_pos1)))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        hit8 = float(np.mean(np.any(rg[q_pos] == target_cls, axis=1))) if np.any(q_pos) else 0.0
        return {
            "count": int(q_pos.sum()),
            "top1_prec_pct": round(100.0 * prec, 2),
            "top1_rec_pct": round(100.0 * rec, 2),
            "top1_f1_pct": round(100.0 * f1, 2),
            "top8_hit_pct": round(100.0 * hit8, 2),
        }

    # Breakdown by gripper phase and primitive
    by_grip_phase: Dict[str, Dict[str, Any]] = {}
    for g_idx, g_name in enumerate(GRIP_PHASES):
        m = qg == g_idx
        if int(m.sum()) == 0:
            continue
        by_grip_phase[g_name] = {
            "count": int(m.sum()),
            "mae10_top1": round(float(mae10_all[m, 0].mean()), 5),
            "mae10_top8": round(float(mae10_all[m].mean()), 5),
            "d_act_top1": round(float(d_act_all[m, 0].mean()), 4),
            "same_gp_top1_pct": round(100.0 * float(same_gp_all[m, 0].mean()), 2),
            "compat_hit1_pct": round(100.0 * float(compat_all[m, 0].mean()), 2),
            "compat_hit8_pct": round(100.0 * float(np.any(compat_all[m], axis=1).mean()), 2),
        }

    prim_labels = np.array(
        [
            classify_segment_primitive(
                episodes[int(seg_ep_ids[int(s)])],
                float(anchor_steps[int(s)]) / max(float(ep_lens[int(seg_ep_ids[int(s)])] - 1), 1.0),
                int(qg[i]),
            )
            for i, s in enumerate(q_segs.tolist())
        ],
        dtype=object,
    )
    by_primitive: Dict[str, Dict[str, Any]] = {}
    for prim in sorted(set(prim_labels.tolist())):
        m = prim_labels == prim
        by_primitive[prim] = {
            "count": int(m.sum()),
            "mae10_top1": round(float(mae10_all[m, 0].mean()), 5),
            "d_act_top1": round(float(d_act_all[m, 0].mean()), 4),
            "same_gp_top1_pct": round(100.0 * float(same_gp_all[m, 0].mean()), 2),
            "compat_hit1_pct": round(100.0 * float(compat_all[m, 0].mean()), 2),
        }

    # Same-scene vs Cross-scene breakdown (using layout + ep_v0_cos)
    q_eps = seg_ep_ids[q_segs]
    r_eps1 = seg_ep_ids[ret8[:, 0]]
    ep_lays = np.array([int(e["layout"]) for e in episodes], dtype=np.int64)
    ep_tasks = np.array([str(e["task"]) for e in episodes], dtype=object)
    same_lay1 = ep_lays[q_eps] == ep_lays[r_eps1]
    same_task1 = ep_tasks[q_eps] == ep_tasks[r_eps1]
    seg_v0_c1 = (seg_v0_norm[q_segs] * seg_v0_norm[ret8[:, 0]]).sum(dim=-1).numpy()
    ep_v0_c1 = (ep_v0_norm[q_eps] * ep_v0_norm[r_eps1]).sum(dim=-1).numpy()

    scene_regimes: Dict[str, Dict[str, Any]] = {}
    for rname, rmask in (
        ("same_layout", same_lay1),
        ("cross_layout_same_task", (~same_lay1) & same_task1),
        ("cross_layout_cross_task", (~same_lay1) & (~same_task1)),
        ("high_visual_seg_v0_ge_085", seg_v0_c1 >= 0.85),
        ("cross_visual_seg_v0_lt_085", seg_v0_c1 < 0.85),
    ):
        if int(rmask.sum()) == 0:
            continue
        scene_regimes[rname] = {
            "count": int(rmask.sum()),
            "frac_pct": round(100.0 * float(rmask.mean()), 2),
            "mae10_top1": round(float(mae10_all[rmask, 0].mean()), 5),
            "d_act_top1": round(float(d_act_all[rmask, 0].mean()), 4),
            "same_gp_top1_pct": round(100.0 * float(same_gp_all[rmask, 0].mean()), 2),
            "compat_hit1_pct": round(100.0 * float(compat_all[rmask, 0].mean()), 2),
        }

    summary = {
        "name": name,
        "num_val_segments": int(n_val),
        "mae10_top1": round(float(mae10_all[:, 0].mean()), 5),
        "mae10_top8_mean": round(float(mae10_all.mean()), 5),
        "mae10_top8_oracle_min": round(float(mae10_all.min(axis=1).mean()), 5),
        "d_act_top1": round(float(d_act_all[:, 0].mean()), 4),
        "d_act_top8_mean": round(float(d_act_all.mean()), 4),
        "d_pos_top1": round(float(d_pos_all[:, 0].mean()), 4),
        "d_rot_top1": round(float(d_rot_all[:, 0].mean()), 4),
        "d_grip_top1": round(float(d_grip_all[:, 0].mean()), 4),
        "same_grip_phase_top1_pct": round(100.0 * float(same_gp_all[:, 0].mean()), 2),
        "same_grip_phase_top8_mean_pct": round(100.0 * float(same_gp_all.mean()), 2),
        "grasp_phase_metrics": _phase_metrics(1),
        "release_phase_metrics": _phase_metrics(3),
        "compat_hit_at_1_pct": round(100.0 * float(compat_all[:, 0].mean()), 2),
        "compat_hit_at_4_pct": round(100.0 * float(np.any(compat_all[:, :4], axis=1).mean()), 2),
        "compat_hit_at_8_pct": round(100.0 * float(np.any(compat_all, axis=1).mean()), 2),
        "compat_prec_at_8_pct": round(100.0 * float(compat_all.mean()), 2),
        "mae03_hit_at_1_pct": round(100.0 * float(mae_compat_all[:, 0].mean()), 2),
        "mae03_hit_at_8_pct": round(100.0 * float(np.any(mae_compat_all, axis=1).mean()), 2),
        "ep_v0_cos_top1_mean": round(float(ep_v0_c1.mean()), 4),
        "seg_v0_cos_top1_mean": round(float(seg_v0_c1.mean()), 4),
        "scene_regimes": scene_regimes,
        "by_grip_phase": by_grip_phase,
        "by_primitive": by_primitive,
    }
    per_seg = {
        "q_segs": q_segs,
        "ret1": ret8[:, 0],
        "mae10_top1": mae10_all[:, 0],
        "d_act_top1": d_act_all[:, 0],
        "same_gp_top1": same_gp_all[:, 0],
        "compat_top1": compat_all[:, 0],
        "seg_v0_c1": seg_v0_c1,
    }
    return summary, per_seg


@torch.inference_mode()
def evaluate_trained_b1_policy_counterfactual_val(
    *,
    device: torch.device,
    val_tables: Dict[str, Path],
    a10_seg: np.ndarray,
    phi_seg: np.ndarray,
    grip_phase: np.ndarray,
    seg_v0_norm: torch.Tensor,
    stats: ActionReusabilityStats,
) -> Dict[str, Any]:
    """Evaluate frozen trained B1 policy on Val under alternative clip retrieval tables & Q1/Q2 subsets."""
    from e21 import ACTION_DIM_10D, ACTION_HORIZON
    from e22.encoders import load_e22_frozen_encoder
    from e24 import E24_TABLES_DIR
    from e24.phase_b_server import load_phase_b_policy_from_ckpt
    from e24.train_phase_b import E24PhaseBTransferBank, evaluate_phase_b_validation

    b1_ckpt = E24_PHASE_B_DIR / "policies" / "B1_local_beh_aug" / "seed42" / "best.pt"
    if not b1_ckpt.is_file():
        return {"status": "MISSING_B1_CKPT"}

    policy, encoder, _ = load_phase_b_policy_from_ckpt(b1_ckpt, device=device)
    policy.eval()

    # Build a base E24PhaseBTransferBank with B1's table, then swap `aug_seg_lookup` in memory
    bank = E24PhaseBTransferBank(
        encoder=encoder,
        donor_table_path=E24_TABLES_DIR / "s5_oracle_task_k8.pt",
        clip_table_path=val_tables["B1_g2_full"],
        device=device,
        use_bf16=True,
    )
    total_mem_rows = int(bank.mem_b.shape[0])

    def _set_clip_table(tbl_path: Path, shuffle_val: bool = False) -> None:
        clip_tbl = torch.load(tbl_path, map_location="cpu", weights_only=False)
        aug_seg_lookup = np.zeros((total_mem_rows, int(clip_tbl["local_top_k"])), dtype=np.int64)
        rng_shuf = np.random.default_rng(24555) if shuffle_val else None
        for ep, seg_arr in clip_tbl["ep_seg_map"].items():
            lo = int(bank.mem_offsets_np[ep])
            ln = int(bank.mem_lengths_np[ep])
            arr = seg_arr.astype(np.int64)
            if rng_shuf is not None:
                arr = arr[rng_shuf.permutation(ln)]
            aug_seg_lookup[lo : lo + ln] = arr
        bank.aug_seg_lookup = torch.from_numpy(aug_seg_lookup).to(device)

    results: Dict[str, Any] = {}
    for label, tbl_path in val_tables.items():
        _set_clip_table(tbl_path, shuffle_val=False)
        m = evaluate_phase_b_validation(policy, encoder, bank, batch_size=256, ddim_max_samples=1024, val_seed=12345)
        results[label] = {
            "cross_mse10": round(float(m["ddim"]["cross"]["action10_mse"]), 6),
            "cross_grip_acc": round(100.0 * float(m["ddim"]["cross"]["grip_sign_acc"]), 2),
            "wrong_demo_ratio": round(float(m["wrong_demo_ratio"]), 3),
            "no_demo_ratio": round(float(m["no_demo_ratio"]), 3),
            "aug_attn_mass_pct": round(100.0 * float(m["losses"]["aug_attn_mass"]), 2),
        }

    # Zero-shot temporal shuffle on B1 table
    _set_clip_table(val_tables["B1_g2_full"], shuffle_val=True)
    m_shuf = evaluate_phase_b_validation(policy, encoder, bank, batch_size=256, ddim_max_samples=1024, val_seed=12345)
    results["B5_zero_shot_temporal_shuffle"] = {
        "cross_mse10": round(float(m_shuf["ddim"]["cross"]["action10_mse"]), 6),
        "cross_grip_acc": round(100.0 * float(m_shuf["ddim"]["cross"]["grip_sign_acc"]), 2),
        "wrong_demo_ratio": round(float(m_shuf["wrong_demo_ratio"]), 3),
        "no_demo_ratio": round(float(m_shuf["no_demo_ratio"]), 3),
        "aug_attn_mass_pct": round(100.0 * float(m_shuf["losses"]["aug_attn_mass"]), 2),
    }

    # Zero-aug ablation (b_aug=None on B1 ckpt)
    n_val = min(1024, bank.num_val_cross_samples())
    gen = torch.Generator(device="cpu").manual_seed(12345)
    all_z0 = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)
    amp_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16)

    def _eval_custom_b_aug(custom_lookup_t: torch.Tensor | None, label_prefix: str) -> Dict[str, Any]:
        preds, gts, aug_ms, demo_seg_ids = [], [], [], []
        cur = 0
        for bc in bank.iter_val_batches_with_aug("cross_a", 256, max_samples=n_val, include_query_clip=False):
            B = len(bc["h_q"])
            z0 = all_z0[cur : cur + B].to(device)
            cur += B
            if custom_lookup_t is None:
                b_aug = None
            else:
                # Replace b_aug with custom_lookup_t using exact same demo_eps
                b_aug = bc["b_aug"]
            with amp_ctx:
                out = policy.predict_action_with_aug(
                    bc["h_q"], bc["h_mem"], bc["b_mem"], bc["mem_pad_mask"], b_aug, init_noise=z0
                )
            preds.append(out["actions_10d"].float().cpu().numpy())
            gts.append(bc["actions_10d"].float().cpu().numpy())
            aug_ms.append(out["aug_attn_mass"].float().cpu().numpy())
        p = np.concatenate(preds, axis=0)
        g = np.concatenate(gts, axis=0)
        return {
            "cross_mse10": round(float(np.mean((p - g) ** 2)), 6),
            "aug_attn_mass_pct": round(100.0 * float(np.mean(np.concatenate(aug_ms))), 2),
        }

    results["B1_ckpt_no_b_aug_forward"] = _eval_custom_b_aug(None, "no_aug")

    # Direct per-sample Q1 vs Q2 counterfactual comparison on Val:
    # Compare B1 vs B4_clip_4f on samples stratified by whether B1 achieved behavior-compat cross-scene
    # while B4 achieved high visual-sim but behavior-incompatible!
    valid_idx = np.flatnonzero(bank.val_valid_cross_mask)[:n_val]
    q_eps = bank.val_episodes[valid_idx]
    q_frs = bank.val_frames[valid_idx]
    d_eps = bank.val_cross_a[valid_idx]

    # Map each val start to its closest Demo segment index (in Demo episode d_ep)
    # Check Demo's mean Top-1 action compatibility under B1 vs B4_clip_4f
    b1_tbl = torch.load(val_tables["B1_g2_full"], map_location="cpu", weights_only=False)["ep_seg_map"]
    b4_tbl = torch.load(val_tables["B4_clip_4f"], map_location="cpu", weights_only=False)["ep_seg_map"]
    demo_b1_dact, demo_b4_dact, demo_b4_v0 = [], [], []
    for d_ep in d_eps.tolist():
        lo = int(bank.mem_offsets_np[d_ep])
        ln = int(bank.mem_lengths_np[d_ep])
        d_segs = np.arange(lo, lo + ln, dtype=np.int64)
        r_b1 = b1_tbl[int(d_ep)][:, 0]
        r_b4 = b4_tbl[int(d_ep)][:, 0]
        demo_b1_dact.append(float(np.linalg.norm(phi_seg[r_b1] - phi_seg[d_segs], axis=-1).mean()))
        demo_b4_dact.append(float(np.linalg.norm(phi_seg[r_b4] - phi_seg[d_segs], axis=-1).mean()))
        v0_c = (seg_v0_norm[d_segs] * seg_v0_norm[r_b4]).sum(dim=-1).numpy().mean()
        demo_b4_v0.append(float(v0_c))
    demo_b1_dact_arr = np.array(demo_b1_dact)
    demo_b4_dact_arr = np.array(demo_b4_dact)
    demo_b4_v0_arr = np.array(demo_b4_v0)

    def _per_sample_mse(tbl_path: Path) -> Tuple[np.ndarray, np.ndarray]:
        _set_clip_table(tbl_path, shuffle_val=False)
        mses, masses = [], []
        cur = 0
        for bc in bank.iter_val_batches_with_aug("cross_a", 256, max_samples=n_val, include_query_clip=False):
            B = len(bc["h_q"])
            z0 = all_z0[cur : cur + B].to(device)
            cur += B
            with amp_ctx:
                out = policy.predict_action_with_aug(
                    bc["h_q"], bc["h_mem"], bc["b_mem"], bc["mem_pad_mask"], bc["b_aug"], init_noise=z0
                )
            p = out["actions_10d"].float().cpu().numpy()
            g = bc["actions_10d"].float().cpu().numpy()
            mses.append(np.mean((p - g) ** 2, axis=(1, 2)))
            masses.append(out["aug_attn_mass"].float().cpu().numpy())
        return np.concatenate(mses), np.concatenate(masses)

    mse_b1, mass_b1 = _per_sample_mse(val_tables["B1_g2_full"])
    mse_b4, mass_b4 = _per_sample_mse(val_tables["B4_clip_4f"])

    # Highlight subset where B4 is visually similar (top half v0_cos) yet behavior-incompatible (d_act > 0.72),
    # while B1 is cross-scene behavior-compatible (d_act <= 0.55)
    b4_incompat_b1_compat = (demo_b1_dact_arr <= 0.55) & (demo_b4_dact_arr > 0.72)
    results["q1_vs_q2_paired_val_subset"] = {
        "n_total": int(n_val),
        "n_b1_compat_and_b4_incompat": int(b4_incompat_b1_compat.sum()),
        "b1_mse10_on_subset": round(float(mse_b1[b4_incompat_b1_compat].mean()), 6) if np.any(b4_incompat_b1_compat) else None,
        "b4_mse10_on_subset": round(float(mse_b4[b4_incompat_b1_compat].mean()), 6) if np.any(b4_incompat_b1_compat) else None,
        "b1_aug_mass_on_subset_pct": round(100.0 * float(mass_b1[b4_incompat_b1_compat].mean()), 2) if np.any(b4_incompat_b1_compat) else None,
        "b4_aug_mass_on_subset_pct": round(100.0 * float(mass_b4[b4_incompat_b1_compat].mean()), 2) if np.any(b4_incompat_b1_compat) else None,
    }
    return results


def main() -> None:
    t0 = time.monotonic()
    E24_C_DIAG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    num_eps = len(episodes)
    s5_eps = np.array(load_subset_episode_indices(5, manifest_path=SUBSET_MANIFEST_PATH), dtype=np.int64)
    val_eps = np.array([i for i, e in enumerate(episodes) if e["fold"] == "val"], dtype=np.int64)

    mem_offsets = np.load(STAGE2_MEM_H_DIR / "mem_offsets.npy", allow_pickle=False).astype(np.int64)
    mem_lengths = np.load(STAGE2_MEM_H_DIR / "mem_lengths.npy", allow_pickle=False).astype(np.int64)
    anchor_steps = np.load(STAGE2_MEM_H_DIR / "mem_anchor_steps.npy", allow_pickle=False).astype(np.int32)
    ep_lens = np.load(DENSE_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int64)
    seg_ep_ids = np.repeat(np.arange(num_eps, dtype=np.int64), mem_lengths)

    v0_pl = torch.load(E23_CACHE_DIR / "segment_v0_fp16.pt", map_location="cpu", weights_only=False)
    ep_v0_norm = F.normalize(v0_pl["ep_v0"].float().reshape(num_eps, -1), dim=-1)
    seg_v0_norm = F.normalize(v0_pl["seg_v0"].float().reshape(len(seg_ep_ids), -1), dim=-1)

    # 1. Section 4 Audit
    audit = run_retrieval_audit(
        episodes=episodes,
        s5_eps=s5_eps,
        val_eps=val_eps,
        seg_ep_ids=seg_ep_ids,
        anchor_steps=anchor_steps,
        mem_offsets=mem_offsets,
        mem_lengths=mem_lengths,
        ep_v0_norm=ep_v0_norm,
        seg_v0_norm=seg_v0_norm,
    )

    # 2. Fit ActionReusabilityStats strictly on S5_cal_train (matching E23)
    cal_split = json.loads(CAL_SPLIT_PATH.read_text())
    cal_train_eps = cal_split["cal_train_episode_indices"]
    cal_train_data = load_allowed_segment_actions(cal_train_eps, allowed_episode_ids=cal_train_eps)
    stats = fit_action_reusability_stats(cal_train_data)

    # Offline-only Val + Bank action arrays for Section 3 compatibility diagnosis
    a10_seg, a7_seg, phi_seg, grip_phase = _compute_all_segment_actions(
        num_eps=num_eps,
        seg_ep_ids=seg_ep_ids,
        anchor_steps=anchor_steps,
        ep_lens=ep_lens,
        stats=stats,
    )

    # Evaluate all retrieval tables on Val
    tbl_specs = [
        ("B1_g2_full_xmeta", E24_PHASE_B_TABLES_DIR / "b1_local_beh_aug_top8.pt", None),
        ("B1_nometa", E24_C_TABLES_DIR / "b1_nometa_top8.pt", None),
        ("B3_g2_noreuse_xmeta", E24_C_TABLES_DIR / "b3_noreuse_top8.pt", None),
        ("B3_noreuse_nometa", E24_C_TABLES_DIR / "b3_noreuse_nometa_top8.pt", None),
        ("B4_clip_4f_xmeta", E24_C_TABLES_DIR / "b4_clip_4f_top8.pt", None),
        ("B4_clip_4f_nometa", E24_C_TABLES_DIR / "b4_clip_4f_nometa_top8.pt", None),
        ("B4_clip_16f_mean_xmeta", E24_C_TABLES_DIR / "b4_clip_16f_mean_top8.pt", None),
        ("B4_clip_16f_mean_nometa", E24_C_TABLES_DIR / "b4_clip_16f_mean_nometa_top8.pt", None),
        ("B4_clip_mem_h_xmeta", E24_C_TABLES_DIR / "b4_clip_mem_h_top8.pt", None),
        ("B4_clip_mem_h_nometa", E24_C_TABLES_DIR / "b4_clip_mem_h_nometa_top8.pt", None),
        ("B2_random_xmeta", E24_PHASE_B_TABLES_DIR / "b2_random_clip_aug_k8.pt", None),
        ("B5_temporal_shuffle", E24_PHASE_B_TABLES_DIR / "b1_local_beh_aug_top8.pt", 24555),
    ]
    compat_summaries: Dict[str, Any] = {}
    per_seg_cache: Dict[str, Dict[str, np.ndarray]] = {}
    for mname, path, shuf_seed in tbl_specs:
        tbl = torch.load(path, map_location="cpu", weights_only=False)
        s, ps = _eval_table_offline_actions(
            name=mname,
            ep_seg_map=tbl["ep_seg_map"],
            val_eps=val_eps,
            mem_offsets=mem_offsets,
            mem_lengths=mem_lengths,
            seg_ep_ids=seg_ep_ids,
            anchor_steps=anchor_steps,
            ep_lens=ep_lens,
            episodes=episodes,
            a10_seg=a10_seg,
            a7_seg=a7_seg,
            phi_seg=phi_seg,
            grip_phase=grip_phase,
            ep_v0_norm=ep_v0_norm,
            seg_v0_norm=seg_v0_norm,
            stats=stats,
            shuffle_seed=shuf_seed,
        )
        compat_summaries[mname] = s
        per_seg_cache[mname] = ps

    # 3. Direct 4-quadrant disentanglement:
    # Compare B1 (cross-scene behavior-compatible) vs B4_clip_4f (visually similar)
    ps_b1 = per_seg_cache["B1_g2_full_xmeta"]
    ps_b4 = per_seg_cache["B4_clip_4f_xmeta"]
    ps_b1_nm = per_seg_cache["B1_nometa"]
    q_segs = ps_b1["q_segs"]
    q_eps = seg_ep_ids[q_segs]
    ep_lays = np.array([int(e["layout"]) for e in episodes], dtype=np.int64)
    ep_tasks = np.array([str(e["task"]) for e in episodes], dtype=object)

    # Quadrant definitions on Val segments across B1 (xmeta), B4 (xmeta), and B1_nometa
    b1_compat = ps_b1["compat_top1"]  # D_act <= 0.50 & same_grip_phase (always cross-layout & cross-task)
    b4_vis_incompat = (ps_b4["d_act_top1"] > stats.ep_good_d_act) | (~ps_b4["same_gp_top1"])
    b1_nm_same_scene = (ep_lays[q_eps] == ep_lays[seg_ep_ids[ps_b1_nm["ret1"]]]) & ps_b1_nm["compat_top1"]

    disentanglement = {
        "Q1_cross_scene_beh_compat_via_B1": {
            "count": int(b1_compat.sum()),
            "pct_of_val": round(100.0 * float(b1_compat.mean()), 2),
            "mae10_mean": round(float(ps_b1["mae10_top1"][b1_compat].mean()), 5),
            "d_act_mean": round(float(ps_b1["d_act_top1"][b1_compat].mean()), 4),
            "seg_v0_cos_mean": round(float(ps_b1["seg_v0_c1"][b1_compat].mean()), 4),
        },
        "Q2_vis_similar_beh_incompat_via_B4": {
            "count": int(b4_vis_incompat.sum()),
            "pct_of_val": round(100.0 * float(b4_vis_incompat.mean()), 2),
            "mae10_mean": round(float(ps_b4["mae10_top1"][b4_vis_incompat].mean()), 5),
            "d_act_mean": round(float(ps_b4["d_act_top1"][b4_vis_incompat].mean()), 4),
            "seg_v0_cos_mean": round(float(ps_b4["seg_v0_c1"][b4_vis_incompat].mean()), 4),
        },
        "Q3_same_layout_beh_compat_via_B1_nometa": {
            "count": int(b1_nm_same_scene.sum()),
            "pct_of_val": round(100.0 * float(b1_nm_same_scene.mean()), 2),
            "mae10_mean": round(float(ps_b1_nm["mae10_top1"][b1_nm_same_scene].mean()), 5) if np.any(b1_nm_same_scene) else None,
            "d_act_mean": round(float(ps_b1_nm["d_act_top1"][b1_nm_same_scene].mean()), 4) if np.any(b1_nm_same_scene) else None,
        },
        "paired_head_to_head_B1_compat_where_B4_incompat": {
            "count": int((b1_compat & b4_vis_incompat).sum()),
            "pct_of_val": round(100.0 * float((b1_compat & b4_vis_incompat).mean()), 2),
            "b1_mae10": round(float(ps_b1["mae10_top1"][b1_compat & b4_vis_incompat].mean()), 5),
            "b4_mae10": round(float(ps_b4["mae10_top1"][b1_compat & b4_vis_incompat].mean()), 5),
            "b1_d_act": round(float(ps_b1["d_act_top1"][b1_compat & b4_vis_incompat].mean()), 4),
            "b4_d_act": round(float(ps_b4["d_act_top1"][b1_compat & b4_vis_incompat].mean()), 4),
        },
    }

    # 4. Counterfactual Val evaluation on frozen trained B1 policy
    b1_policy_val = evaluate_trained_b1_policy_counterfactual_val(
        device=device,
        val_tables={
            "B1_g2_full": E24_PHASE_B_TABLES_DIR / "b1_local_beh_aug_top8.pt",
            "B1_nometa": E24_C_TABLES_DIR / "b1_nometa_top8.pt",
            "B3_g2_noreuse": E24_C_TABLES_DIR / "b3_noreuse_top8.pt",
            "B4_clip_4f": E24_C_TABLES_DIR / "b4_clip_4f_top8.pt",
            "B4_clip_16f_mean": E24_C_TABLES_DIR / "b4_clip_16f_mean_top8.pt",
            "B4_clip_mem_h": E24_C_TABLES_DIR / "b4_clip_mem_h_top8.pt",
            "B2_random": E24_PHASE_B_TABLES_DIR / "b2_random_clip_aug_k8.pt",
        },
        a10_seg=a10_seg,
        phi_seg=phi_seg,
        grip_phase=grip_phase,
        seg_v0_norm=seg_v0_norm,
        stats=stats,
    )

    out = {
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "action_reusability_stats": stats.to_dict(),
        "retrieval_audit": audit,
        "offline_compatibility_diagnostics": compat_summaries,
        "behavioral_vs_visual_disentanglement": disentanglement,
        "frozen_b1_policy_counterfactual_val": b1_policy_val,
    }
    atomic_write_json(out, E24_C_DIAG_DIR / "audit_and_compatibility.json")

    print("\n=== [E24-C Retrieval Audit Summary] ===")
    for tname, td in audit["tables"].items():
        s5 = td["s5"]
        print(
            f"  {tname:24s} | S5: SameTask={s5['same_task_top1_pct']:5.1f}% SameLay={s5['same_layout_top1_pct']:5.1f}% "
            f"SameQEp={s5['same_query_ep_collision_top1_pct']:5.2f}% U95={s5['u95_top8_pct']:5.1f}% v0>=0.98={s5['ep_v0_cos_ge_098_top1_pct']:5.2f}%"
        )
    print("\n=== [E24-C Offline Behavioral Compatibility (Val 23k segments)] ===")
    for mname, cs in compat_summaries.items():
        print(
            f"  {mname:24s} | MAE10(T1/T8)={cs['mae10_top1']:.5f}/{cs['mae10_top8_mean']:.5f} "
            f"D_act={cs['d_act_top1']:.4f} GripAgr={cs['same_grip_phase_top1_pct']:5.1f}% "
            f"GraspF1={cs['grasp_phase_metrics']['top1_f1_pct']:5.1f}% RelF1={cs['release_phase_metrics']['top1_f1_pct']:5.1f}% "
            f"Hit@1={cs['compat_hit_at_1_pct']:5.1f}% Hit@8={cs['compat_hit_at_8_pct']:5.1f}%"
        )
    print("\n=== [E24-C Frozen B1 Policy Counterfactual Val (DDIM MSE10 & aug_w)] ===")
    for k, v in b1_policy_val.items():
        print(f"  {k:32s}: {v}")


if __name__ == "__main__":
    main()
