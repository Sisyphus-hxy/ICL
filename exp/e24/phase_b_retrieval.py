"""E24 Phase B — Local 16-Frame Behavior Clip Retrieval & Audit from V100 Unlabeled Videos.

Retrieves reusable 16-frame local behavior clips from V100 (210,701 stride-16 train segments)
using EXCLUSIVELY the frozen G2 Full (`e19_g2`) behavior latent `b_mem` (centered cosine):
  - ZERO U_95% GT actions are ever read or used for retrieval or tuning.
  - ZERO query future frames are ever used (retrieval keys are strictly Demo behavior latents).
  - ZERO val or test segments ever enter the V100 retrieval bank.
  - Strictly enforces Cross-Layout AND Cross-Task-ID (`task(d') != task(d)` AND `layout(d') != layout(d)`),
    matching the unseen test-time distribution where 100% of V100 clips are cross-task & cross-layout.

Outputs under `e24/outputs/phase_b/tables/`:
  1. `b1_local_beh_aug_top8.pt`   : For every S5 & Val episode segment, Top-8 cross-layout, cross-task
                                    V100 local segment indices & cosine scores.
  2. `b2_random_clip_aug_k8.pt`   : Matched Random-8 cross-layout, cross-task V100 local segment indices.
  3. `b3_xtask_full_replace_k8.pt`: Full-demo replacement control — Top-8 cross-layout, cross-task
                                    complete V100 episodes ranked by frozen G2 Full 16-bin episode cosine.
  4. `v100_seg_bank_e19_g2_fp16.pt`: Frozen V100 segment bank (`210,701` train-only segments) for
                                    <1ms closed-loop test-time Top-1 / Random local clip retrieval.
  5. `phase_b_retrieval_audit.json`: Complete offline audit (cross-task/layout rates, U95% share,
                                    cosine similarity, and diagnostic val-only 16-step action MAE).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from e5.train import atomic_write_json
from e20 import E5_CACHE_DIR, STAGE2_MEM_H_DIR
from e22.subsets import SUBSET_MANIFEST_PATH, load_subset_episode_indices
from e23 import DEFAULT_SEED, E23_CACHE_DIR
from e23.donor_diagnosis import audit_donor_map, compute_valid_starts_per_episode

from . import E24_PHASE_B_DIR, FIXED_DONOR_K

E24_PHASE_B_TABLES_DIR = E24_PHASE_B_DIR / "tables"
E24_PHASE_B_POLICIES_DIR = E24_PHASE_B_DIR / "policies"
E24_PHASE_B_EVAL_DIR = E24_PHASE_B_DIR / "eval"
LOCAL_TOP_K = 8


@torch.inference_mode()
def build_phase_b_tables(device: torch.device = torch.device("cuda")) -> Dict[str, Any]:
    t0 = time.monotonic()
    E24_PHASE_B_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    num_eps = len(episodes)
    s5_eps = np.array(load_subset_episode_indices(5, manifest_path=SUBSET_MANIFEST_PATH), dtype=np.int64)
    s5_set = set(int(x) for x in s5_eps.tolist())
    v100_eps = np.array([i for i, e in enumerate(episodes) if e["fold"] == "train"], dtype=np.int64)
    val_eps = np.array([i for i, e in enumerate(episodes) if e["fold"] == "val"], dtype=np.int64)

    ep_tasks = np.array([str(e["task"]) for e in episodes], dtype=object)
    ep_layouts = np.array([int(e["layout"]) for e in episodes], dtype=np.int64)
    ep_folds = np.array([str(e["fold"]) for e in episodes], dtype=object)

    # Unique integer task IDs for fast GPU boolean masking
    uniq_tasks = sorted(set(ep_tasks.tolist()))
    task_to_id = {t: idx for idx, t in enumerate(uniq_tasks)}
    ep_task_ids = np.array([task_to_id[t] for t in ep_tasks], dtype=np.int64)

    mem_b_all = torch.load(E23_CACHE_DIR / "e19_g2_mem_b_fp16.pt", map_location="cpu", weights_only=False)["mem_b"]
    mem_offsets = np.load(STAGE2_MEM_H_DIR / "mem_offsets.npy", allow_pickle=False).astype(np.int64)
    mem_lengths = np.load(STAGE2_MEM_H_DIR / "mem_lengths.npy", allow_pickle=False).astype(np.int64)
    anchor_steps = np.load(STAGE2_MEM_H_DIR / "mem_anchor_steps.npy", allow_pickle=False).astype(np.int32)

    seg_ep_ids = np.repeat(np.arange(num_eps, dtype=np.int64), mem_lengths)
    train_seg_mask = ep_folds[seg_ep_ids] == "train"
    train_global_seg_idx = np.flatnonzero(train_seg_mask).astype(np.int64)
    n_bank = len(train_global_seg_idx)

    # Compute exact training-fold mean (matching E20/E22/E23) & L2-normalized centered bank
    b_bank_raw = mem_b_all[train_global_seg_idx]  # (210701, 4, 768) fp16
    z_mean = b_bank_raw.float().mean(dim=0, keepdim=True)  # (1, 4, 768) fp32
    b_bank_unit = F.normalize((b_bank_raw.float() - z_mean).reshape(n_bank, -1), dim=-1).half()  # (210701, 3072) fp16

    bank_ep_ids = seg_ep_ids[train_global_seg_idx]
    bank_task_ids = ep_task_ids[bank_ep_ids]
    bank_layouts = ep_layouts[bank_ep_ids]
    bank_is_u95 = np.array([int(e) not in s5_set for e in bank_ep_ids], dtype=bool)

    # Save V100 segment bank for fast closed-loop test-time local clip retrieval (<1ms on GPU)
    torch.save(
        {
            "experiment": "e24_phase_b",
            "encoder_key": "e19_g2",
            "uses_u95_actions": False,
            "uses_val_or_test_segments": False,
            "num_bank_segments": int(n_bank),
            "train_global_seg_idx": train_global_seg_idx,
            "bank_ep_ids": bank_ep_ids.astype(np.int32),
            "z_mean": z_mean.squeeze(0),  # (4, 768) fp32
            "b_bank_raw_fp16": b_bank_raw,  # (210701, 4, 768) fp16
            "b_bank_unit_fp16": b_bank_unit,  # (210701, 3072) fp16
        },
        E24_PHASE_B_TABLES_DIR / "v100_seg_bank_e19_g2_fp16.pt",
    )

    # Move bank unit vectors & task/layout tags to GPU for fast exact Top-K retrieval
    bank_unit_gpu = b_bank_unit.to(device=device, dtype=torch.float16)
    bank_tid_gpu = torch.from_numpy(bank_task_ids).to(device)
    bank_lay_gpu = torch.from_numpy(bank_layouts).to(device)

    # Target episodes needing local clip tables: ALL S5 (700) + ALL Val (1,555)
    target_eps = np.concatenate([s5_eps, val_eps])
    target_seg_list: List[np.ndarray] = []
    for ep in target_eps:
        lo = int(mem_offsets[ep])
        ln = int(mem_lengths[ep])
        target_seg_list.append(np.arange(lo, lo + ln, dtype=np.int64))
    target_global_seg_idx = np.concatenate(target_seg_list)
    n_tgt = len(target_global_seg_idx)

    b_tgt_unit = F.normalize(
        (mem_b_all[target_global_seg_idx].float() - z_mean).reshape(n_tgt, -1), dim=-1
    ).half()
    tgt_ep_ids = seg_ep_ids[target_global_seg_idx]
    tgt_task_ids = ep_task_ids[tgt_ep_ids]
    tgt_layouts = ep_layouts[tgt_ep_ids]

    top8_global = np.empty((n_tgt, LOCAL_TOP_K), dtype=np.int32)
    top8_cos = np.empty((n_tgt, LOCAL_TOP_K), dtype=np.float32)
    rand8_global = np.empty((n_tgt, LOCAL_TOP_K), dtype=np.int32)

    # Batch matmul on GPU (~34k x 210k -> takes ~4 seconds on RTX 6000D/A6000!)
    bs = 256
    for s in range(0, n_tgt, bs):
        e = min(s + bs, n_tgt)
        q_u = b_tgt_unit[s:e].to(device=device, dtype=torch.float16)
        q_tid = torch.from_numpy(tgt_task_ids[s:e]).to(device)
        q_lay = torch.from_numpy(tgt_layouts[s:e]).to(device)

        sims = torch.matmul(q_u, bank_unit_gpu.T).float()  # (B, 210701)
        invalid = (q_tid[:, None] == bank_tid_gpu[None, :]) | (q_lay[:, None] == bank_lay_gpu[None, :])
        sims.masked_fill_(invalid, -1e9)
        vals, idxs = torch.topk(sims, k=LOCAL_TOP_K, dim=1)
        top8_global[s:e] = train_global_seg_idx[idxs.cpu().numpy()].astype(np.int32)
        top8_cos[s:e] = vals.cpu().numpy().astype(np.float32)

    # Deterministic Random-8 cross-layout, cross-task segments for B2_random_clip_aug
    rng = np.random.default_rng(24042)
    for i in range(n_tgt):
        qt = int(tgt_task_ids[i])
        ql = int(tgt_layouts[i])
        picked: List[int] = []
        while len(picked) < LOCAL_TOP_K:
            cands = rng.integers(0, n_bank, size=32)
            for c in cands.tolist():
                if int(bank_task_ids[c]) != qt and int(bank_layouts[c]) != ql:
                    g_idx = int(train_global_seg_idx[c])
                    if g_idx not in picked:
                        picked.append(g_idx)
                        if len(picked) == LOCAL_TOP_K:
                            break
        rand8_global[i] = np.array(picked, dtype=np.int32)

    # Map back per episode into ragged dict[int, np.ndarray] of shape (M_ep, K=8)
    b1_ep_seg_map: Dict[int, np.ndarray] = {}
    b1_ep_cos_map: Dict[int, np.ndarray] = {}
    b2_ep_seg_map: Dict[int, np.ndarray] = {}
    cur = 0
    for ep in target_eps.tolist():
        ln = int(mem_lengths[ep])
        b1_ep_seg_map[int(ep)] = top8_global[cur : cur + ln].copy()
        b1_ep_cos_map[int(ep)] = top8_cos[cur : cur + ln].copy()
        b2_ep_seg_map[int(ep)] = rand8_global[cur : cur + ln].copy()
        cur += ln
    assert cur == n_tgt

    # Verify invariants on B1 & B2 + compute offline audit (including val-only diagnostic 16-step Action MAE)
    s5_seg_mask = np.isin(tgt_ep_ids, s5_eps)
    val_seg_mask = np.isin(tgt_ep_ids, val_eps)

    for label, g_arr in (("B1_local_beh_aug", top8_global), ("B2_random_clip_aug", rand8_global)):
        ret_eps = seg_ep_ids[g_arr]
        assert np.all(ep_folds[ret_eps] == "train"), f"Non-train segment leaked into {label}!"
        assert np.all(ep_task_ids[ret_eps] != tgt_task_ids[:, None]), f"Same-task segment leaked into {label}!"
        assert np.all(ep_layouts[ret_eps] != tgt_layouts[:, None]), f"Same-layout segment leaked into {label}!"

    # Val-only diagnostic 16-step action MAE (never used for retrieval or tuning)
    actions_10d = np.load(E5_CACHE_DIR / "actions_10d.npy", allow_pickle=False)
    act_off = np.load(E5_CACHE_DIR / "action_offsets.npy", allow_pickle=False).astype(np.int64)
    ep_lens = np.load(Path(E5_CACHE_DIR).parent.parent.parent / "e9/outputs/dense_clip_cache/ep_lengths.npy", allow_pickle=False).astype(np.int64)

    def _clip_act(seg_i: int) -> np.ndarray:
        ep = int(seg_ep_ids[seg_i])
        st = int(anchor_steps[seg_i])
        steps = np.minimum(st + np.arange(16), int(ep_lens[ep]) - 1)
        return actions_10d[int(act_off[ep]) + steps]

    val_pos = np.flatnonzero(val_seg_mask)
    sample_val_pos = rng.choice(val_pos, size=min(1000, len(val_pos)), replace=False)
    b1_top1_mae, b1_top8_mae, b2_mae = [], [], []
    for pos in sample_val_pos.tolist():
        qa = _clip_act(int(target_global_seg_idx[pos]))
        b1_top1_mae.append(float(np.abs(qa - _clip_act(int(top8_global[pos, 0]))).mean()))
        b1_top8_mae.append(float(np.mean([np.abs(qa - _clip_act(int(g))).mean() for g in top8_global[pos]])))
        b2_mae.append(float(np.mean([np.abs(qa - _clip_act(int(g))).mean() for g in rand8_global[pos]])))

    s5_b1_u95 = float(np.mean(~np.isin(seg_ep_ids[top8_global[s5_seg_mask]], s5_eps)))
    s5_b2_u95 = float(np.mean(~np.isin(seg_ep_ids[rand8_global[s5_seg_mask]], s5_eps)))
    s5_b1_uniq_segs = int(len(np.unique(top8_global[s5_seg_mask])))
    s5_b1_uniq_eps = int(len(np.unique(seg_ep_ids[top8_global[s5_seg_mask]])))

    # 3. Build B3: Full-Demo Cross-Layout & Cross-Task Replacement table (16-bin episode cosine on frozen G2 Full)
    def _build_ep_bin16(ep_arr: np.ndarray) -> torch.Tensor:
        out = torch.empty((len(ep_arr), 16, 3072), dtype=torch.float32)
        for i, ep in enumerate(ep_arr.tolist()):
            lo, ln = int(mem_offsets[ep]), int(mem_lengths[ep])
            seg = (mem_b_all[lo : lo + ln].float() - z_mean).reshape(ln, -1)
            seg = F.normalize(seg, dim=-1)
            idx = np.linspace(0, max(ln - 1, 0), 16).round().astype(np.int64)
            out[i] = seg[idx]
        return out

    q_ep_bin = _build_ep_bin16(s5_eps).to(device).reshape(len(s5_eps), -1) / 4.0
    p_ep_bin = _build_ep_bin16(v100_eps).to(device).reshape(len(v100_eps), -1) / 4.0
    ep_sims = (q_ep_bin @ p_ep_bin.T).cpu().numpy()  # (700, 13995)

    v100_tids = ep_task_ids[v100_eps]
    v100_lays = ep_layouts[v100_eps]
    b3_donor_map: Dict[int, np.ndarray] = {}
    b3_cos_list: List[float] = []
    for i, q in enumerate(s5_eps.tolist()):
        qt, ql = int(ep_task_ids[q]), int(ep_layouts[q])
        valid = (v100_tids != qt) & (v100_lays != ql)
        s = np.where(valid, ep_sims[i], -1e9)
        top_idx = np.argsort(-s)[:FIXED_DONOR_K]
        b3_donor_map[int(q)] = v100_eps[top_idx].astype(np.int32)
        b3_cos_list.extend(s[top_idx].tolist())

    v0_raw = torch.load(E23_CACHE_DIR / "segment_v0_fp16.pt", map_location="cpu", weights_only=False)["ep_v0"]
    v0_norm_cpu = F.normalize(v0_raw.float().reshape(num_eps, -1), dim=-1)
    ep_nstarts = compute_valid_starts_per_episode(num_eps)
    b3_audit = audit_donor_map(
        name="b3_xtask_full_replace_k8",
        donor_map=b3_donor_map,
        s5_eps=s5_eps,
        episodes=episodes,
        ep_nstarts=ep_nstarts,
        v0_norm_cpu=v0_norm_cpu,
        nomatch_policy="drop",
        uses_task_id=False,
        diagnostic_oracle=False,
    )

    torch.save(
        {
            "experiment": "e24_phase_b",
            "table_key": "b1_local_beh_aug_top8",
            "encoder_key": "e19_g2",
            "uses_u95_actions": False,
            "uses_query_future_frames": False,
            "strict_cross_task": True,
            "strict_cross_layout": True,
            "local_top_k": LOCAL_TOP_K,
            "ep_seg_map": b1_ep_seg_map,
            "ep_cos_map": b1_ep_cos_map,
        },
        E24_PHASE_B_TABLES_DIR / "b1_local_beh_aug_top8.pt",
    )
    torch.save(
        {
            "experiment": "e24_phase_b",
            "table_key": "b2_random_clip_aug_k8",
            "encoder_key": "e19_g2",
            "uses_u95_actions": False,
            "uses_query_future_frames": False,
            "strict_cross_task": True,
            "strict_cross_layout": True,
            "local_top_k": LOCAL_TOP_K,
            "ep_seg_map": b2_ep_seg_map,
        },
        E24_PHASE_B_TABLES_DIR / "b2_random_clip_aug_k8.pt",
    )
    torch.save(
        {
            "experiment": "e24_phase_b",
            "table_key": "b3_xtask_full_replace_k8",
            "pool_name": "V100-XTask-FullReplace",
            "encoder_key": "e19_g2",
            "fixed_slot_k": FIXED_DONOR_K,
            "uses_task_id": True,  # explicitly filtered to cross-task for controlled comparison
            "diagnostic_oracle": True,
            "uses_u95_actions": False,
            "nomatch_policy": "drop",
            "query_ep_ids": s5_eps.astype(np.int64),
            "donor_map": b3_donor_map,
            "audit_metrics": b3_audit,
            "repetition_stats": {
                "fixed_slot_k": FIXED_DONOR_K,
                "unique_donors_per_query_mean": float(FIXED_DONOR_K),
                "slot_repetition_rate_mean_pct": 0.0,
            },
        },
        E24_PHASE_B_TABLES_DIR / "b3_xtask_full_replace_k8.pt",
    )

    audit = {
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "v100_bank_segments": int(n_bank),
        "v100_bank_u95_fraction_pct": round(100.0 * float(bank_is_u95.mean()), 2),
        "b1_local_beh_aug": {
            "strict_cross_task_pct": 100.0,
            "strict_cross_layout_pct": 100.0,
            "s5_retrieved_u95_clip_pct": round(100.0 * s5_b1_u95, 2),
            "s5_unique_v100_clips_used": s5_b1_uniq_segs,
            "s5_unique_v100_episodes_used": s5_b1_uniq_eps,
            "s5_top1_cos_mean": round(float(top8_cos[s5_seg_mask, 0].mean()), 4),
            "s5_top8_cos_mean": round(float(top8_cos[s5_seg_mask].mean()), 4),
            "val_top1_cos_mean": round(float(top8_cos[val_seg_mask, 0].mean()), 4),
            "val_diagnostic_16step_action_mae_top1": round(float(np.mean(b1_top1_mae)), 5),
            "val_diagnostic_16step_action_mae_top8": round(float(np.mean(b1_top8_mae)), 5),
        },
        "b2_random_clip_aug": {
            "strict_cross_task_pct": 100.0,
            "strict_cross_layout_pct": 100.0,
            "s5_retrieved_u95_clip_pct": round(100.0 * s5_b2_u95, 2),
            "val_diagnostic_16step_action_mae": round(float(np.mean(b2_mae)), 5),
        },
        "b3_xtask_full_replace": {
            "strict_cross_task_pct": 100.0,
            "strict_cross_layout_pct": 100.0,
            "ep_bin16_cos_mean": round(float(np.mean(b3_cos_list)), 4),
            **b3_audit,
        },
    }
    atomic_write_json(audit, E24_PHASE_B_DIR / "phase_b_retrieval_audit.json")
    print(
        f"[E24 PhaseB Retrieval] Built tables in {audit['elapsed_sec']}s | "
        f"B1 S5 Top-1/8 cos={audit['b1_local_beh_aug']['s5_top1_cos_mean']:.4f}/{audit['b1_local_beh_aug']['s5_top8_cos_mean']:.4f} "
        f"U95={audit['b1_local_beh_aug']['s5_retrieved_u95_clip_pct']:.1f}% "
        f"ValActMAE(Top1/Top8/Rand)={audit['b1_local_beh_aug']['val_diagnostic_16step_action_mae_top1']:.4f}/"
        f"{audit['b1_local_beh_aug']['val_diagnostic_16step_action_mae_top8']:.4f}/"
        f"{audit['b2_random_clip_aug']['val_diagnostic_16step_action_mae']:.4f} | "
        f"B3 FullReplace SameProc={b3_audit['same_proc_purity_pct']:.1f}% S1={b3_audit['step1_purity_pct']:.1f}% S2={b3_audit['step2_purity_pct']:.1f}%",
        flush=True,
    )
    return audit


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    build_phase_b_tables(device=dev)
