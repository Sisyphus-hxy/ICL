"""E24-C Retrieval Table Construction & V100 Segment Banks.

Builds all retrieval tables and V100 banks needed for E24-C mechanism validation:
  1. B3 (`b3_noreuse_top8.pt` + `v100_seg_bank_g2_no_reuse_fp16.pt`):
       Uses frozen `G2-NoReuse` (`g2_no_reuse`) centered cosine similarity.
       Matches B1's exact cross-task & cross-layout training table construction, while
       the downstream Policy & latent tokens (`b_mem`, `b_aug`, `z_self`) remain `G2 Full`.
  2. B1-NoMeta (`b1_nometa_top8.pt`, plus `b3_noreuse_nometa_top8.pt`):
       Removes ALL `task_id` and `layout_id` metadata filtering during retrieval
       (excludes ONLY self-episode `seg_ep != demo_ep`).
  3. B4 (`b4_clip_*_top8.pt` + V100 CLIP banks):
       Uses raw frozen BPP CLIP visual features (`clip_4f`, `clip_16f_mean`, `clip_mem_h`)
       without any behavior encoder, testing visual-appearance similarity vs behavior match.

Strict Anti-Leakage Invariants:
  - ZERO U95% action labels are ever read or used for retrieval.
  - ZERO query future frames are ever used (retrieval keys are strictly Demo segments).
  - ZERO val or test segments ever enter any V100 retrieval bank.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.train import atomic_write_json
from e20 import DENSE_CACHE_DIR, E5_CACHE_DIR, STAGE2_MEM_H_DIR
from e22.subsets import SUBSET_MANIFEST_PATH, load_subset_episode_indices
from e23 import E23_CACHE_DIR
from e24.phase_b_retrieval import E24_PHASE_B_TABLES_DIR

from . import E24_C_OUTPUT_DIR, E24_C_TABLES_DIR, LOCAL_TOP_K


def _topk_retrieve(
    *,
    feat_all: torch.Tensor,
    train_global_seg_idx: np.ndarray,
    target_global_seg_idx: np.ndarray,
    seg_ep_ids: np.ndarray,
    ep_task_ids: np.ndarray,
    ep_layouts: np.ndarray,
    mem_lengths: np.ndarray,
    target_eps: np.ndarray,
    use_metadata_cross_filter: bool,
    device: torch.device,
    top_k: int = LOCAL_TOP_K,
    batch_size: int = 256,
) -> Dict[str, Any]:
    """Centered-cosine Top-K retrieval from V100 train-only bank."""
    n_bank = len(train_global_seg_idx)
    n_tgt = len(target_global_seg_idx)

    bank_raw = feat_all[train_global_seg_idx].float()
    z_mean = bank_raw.mean(dim=0, keepdim=True)
    bank_unit = F.normalize((bank_raw - z_mean).reshape(n_bank, -1), dim=-1).half()

    bank_ep_ids = seg_ep_ids[train_global_seg_idx]
    bank_task_ids = ep_task_ids[bank_ep_ids]
    bank_layouts = ep_layouts[bank_ep_ids]

    tgt_raw = feat_all[target_global_seg_idx].float()
    tgt_unit = F.normalize((tgt_raw - z_mean).reshape(n_tgt, -1), dim=-1).half()

    tgt_ep_ids = seg_ep_ids[target_global_seg_idx]
    tgt_task_ids = ep_task_ids[tgt_ep_ids]
    tgt_layouts = ep_layouts[tgt_ep_ids]

    bank_unit_gpu = bank_unit.to(device=device, dtype=torch.float16)
    bank_ep_gpu = torch.from_numpy(bank_ep_ids).to(device)
    bank_tid_gpu = torch.from_numpy(bank_task_ids).to(device)
    bank_lay_gpu = torch.from_numpy(bank_layouts).to(device)

    top_global = np.empty((n_tgt, top_k), dtype=np.int32)
    top_cos = np.empty((n_tgt, top_k), dtype=np.float32)

    for s in range(0, n_tgt, batch_size):
        e = min(s + batch_size, n_tgt)
        q_u = tgt_unit[s:e].to(device=device, dtype=torch.float16)
        q_ep = torch.from_numpy(tgt_ep_ids[s:e]).to(device)
        sims = torch.matmul(q_u, bank_unit_gpu.T).float()
        if use_metadata_cross_filter:
            q_tid = torch.from_numpy(tgt_task_ids[s:e]).to(device)
            q_lay = torch.from_numpy(tgt_layouts[s:e]).to(device)
            invalid = (q_tid[:, None] == bank_tid_gpu[None, :]) | (q_lay[:, None] == bank_lay_gpu[None, :])
        else:
            # Zero task_id, zero layout_id: exclude ONLY the exact same Demo episode
            invalid = q_ep[:, None] == bank_ep_gpu[None, :]
        sims.masked_fill_(invalid, -1e9)
        vals, idxs = torch.topk(sims, k=top_k, dim=1)
        top_global[s:e] = train_global_seg_idx[idxs.cpu().numpy()].astype(np.int32)
        top_cos[s:e] = vals.cpu().numpy().astype(np.float32)

    ep_seg_map: Dict[int, np.ndarray] = {}
    ep_cos_map: Dict[int, np.ndarray] = {}
    cur = 0
    for ep in target_eps.tolist():
        ln = int(mem_lengths[ep])
        ep_seg_map[int(ep)] = top_global[cur : cur + ln].copy()
        ep_cos_map[int(ep)] = top_cos[cur : cur + ln].copy()
        cur += ln
    assert cur == n_tgt

    return {
        "z_mean": z_mean.squeeze(0).cpu(),
        "bank_unit_fp16": bank_unit.cpu(),
        "top_global": top_global,
        "top_cos": top_cos,
        "ep_seg_map": ep_seg_map,
        "ep_cos_map": ep_cos_map,
    }


def _compute_clip_segment_features(
    *,
    frame_features_np: np.ndarray,
    frame_offsets_np: np.ndarray,
    ep_lengths_np: np.ndarray,
    seg_ep_ids: np.ndarray,
    anchor_steps: np.ndarray,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute (N_seg, 2, 768) 16-frame mean CLIP and (N_seg, 4, 2, 768) 4-frame subsampled CLIP."""
    n_seg = len(seg_ep_ids)
    clip_16f_mean = torch.empty((n_seg, 2, 768), dtype=torch.float16)
    clip_4f = torch.empty((n_seg, 4, 2, 768), dtype=torch.float16)

    offs16 = np.arange(16, dtype=np.int64)[None, :]
    sub4 = np.array([0, 5, 10, 15], dtype=np.int64)[None, :]

    bs = 4096
    for s in range(0, n_seg, bs):
        e = min(s + bs, n_seg)
        eps = seg_ep_ids[s:e]
        st = anchor_steps[s:e].astype(np.int64)
        ep_off = frame_offsets_np[eps]
        ep_len = ep_lengths_np[eps]

        idx16 = st[:, None] + offs16
        pad = idx16 >= ep_len[:, None]
        safe16 = np.minimum(idx16, np.maximum(ep_len[:, None] - 1, 0))
        g16 = ep_off[:, None] + safe16
        f16 = torch.from_numpy(frame_features_np[g16]).float()  # (B, 16, 2, 768)
        valid_mask = torch.from_numpy(~pad).float()[:, :, None, None]
        denom = valid_mask.sum(dim=1).clamp_min(1.0)
        mean_f = (f16 * valid_mask).sum(dim=1) / denom
        clip_16f_mean[s:e] = mean_f.half()

        idx4 = st[:, None] + sub4
        safe4 = np.minimum(idx4, np.maximum(ep_len[:, None] - 1, 0))
        g4 = ep_off[:, None] + safe4
        clip_4f[s:e] = torch.from_numpy(frame_features_np[g4]).half()

    return clip_16f_mean, clip_4f


@torch.inference_mode()
def build_e24_c_tables(device: torch.device = torch.device("cuda")) -> Dict[str, Any]:
    t0 = time.monotonic()
    E24_C_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    num_eps = len(episodes)
    s5_eps = np.array(load_subset_episode_indices(5, manifest_path=SUBSET_MANIFEST_PATH), dtype=np.int64)
    val_eps = np.array([i for i, e in enumerate(episodes) if e["fold"] == "val"], dtype=np.int64)
    target_eps = np.concatenate([s5_eps, val_eps])

    ep_tasks = np.array([str(e["task"]) for e in episodes], dtype=object)
    ep_layouts = np.array([int(e["layout"]) for e in episodes], dtype=np.int64)
    ep_folds = np.array([str(e["fold"]) for e in episodes], dtype=object)
    uniq_tasks = sorted(set(ep_tasks.tolist()))
    task_to_id = {t: idx for idx, t in enumerate(uniq_tasks)}
    ep_task_ids = np.array([task_to_id[t] for t in ep_tasks], dtype=np.int64)

    mem_offsets = np.load(STAGE2_MEM_H_DIR / "mem_offsets.npy", allow_pickle=False).astype(np.int64)
    mem_lengths = np.load(STAGE2_MEM_H_DIR / "mem_lengths.npy", allow_pickle=False).astype(np.int64)
    anchor_steps = np.load(STAGE2_MEM_H_DIR / "mem_anchor_steps.npy", allow_pickle=False).astype(np.int32)
    seg_ep_ids = np.repeat(np.arange(num_eps, dtype=np.int64), mem_lengths)

    train_global_seg_idx = np.flatnonzero(ep_folds[seg_ep_ids] == "train").astype(np.int64)
    bank_ep_ids = seg_ep_ids[train_global_seg_idx]

    target_seg_list: List[np.ndarray] = []
    for ep in target_eps:
        lo, ln = int(mem_offsets[ep]), int(mem_lengths[ep])
        target_seg_list.append(np.arange(lo, lo + ln, dtype=np.int64))
    target_global_seg_idx = np.concatenate(target_seg_list)

    # Load frozen latent caches
    g2_full_b = torch.load(E23_CACHE_DIR / "e19_g2_mem_b_fp16.pt", map_location="cpu", weights_only=False)["mem_b"]
    g2_nr_b = torch.load(E23_CACHE_DIR / "g2_no_reuse_mem_b_fp16.pt", map_location="cpu", weights_only=False)["mem_b"]

    # Load raw CLIP visual caches
    mem_h = torch.from_numpy(np.load(STAGE2_MEM_H_DIR / "mem_h.npy", allow_pickle=False))
    frame_feats = np.load(DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    frame_offs = np.load(DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
    ep_lens = np.load(DENSE_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int64)
    clip_16f_mean, clip_4f = _compute_clip_segment_features(
        frame_features_np=frame_feats,
        frame_offsets_np=frame_offs,
        ep_lengths_np=ep_lens,
        seg_ep_ids=seg_ep_ids,
        anchor_steps=anchor_steps,
    )

    summary: Dict[str, Any] = {}

    # 1. B3: G2-NoReuse retrieval (cross-task & cross-layout, matching B1 protocol)
    b3_res = _topk_retrieve(
        feat_all=g2_nr_b,
        train_global_seg_idx=train_global_seg_idx,
        target_global_seg_idx=target_global_seg_idx,
        seg_ep_ids=seg_ep_ids,
        ep_task_ids=ep_task_ids,
        ep_layouts=ep_layouts,
        mem_lengths=mem_lengths,
        target_eps=target_eps,
        use_metadata_cross_filter=True,
        device=device,
    )
    torch.save(
        {
            "experiment": "e24_c",
            "encoder_key": "g2_no_reuse",
            "uses_u95_actions": False,
            "uses_val_or_test_segments": False,
            "num_bank_segments": int(len(train_global_seg_idx)),
            "train_global_seg_idx": train_global_seg_idx,
            "bank_ep_ids": bank_ep_ids.astype(np.int32),
            "z_mean": b3_res["z_mean"],
            "b_bank_unit_fp16": b3_res["bank_unit_fp16"],
        },
        E24_C_TABLES_DIR / "v100_seg_bank_g2_no_reuse_fp16.pt",
    )
    torch.save(
        {
            "experiment": "e24_c",
            "table_key": "b3_noreuse_top8",
            "retrieval_encoder_key": "g2_no_reuse",
            "policy_encoder_key": "e19_g2",
            "uses_u95_actions": False,
            "uses_query_future_frames": False,
            "strict_cross_task": True,
            "strict_cross_layout": True,
            "uses_metadata": True,
            "local_top_k": LOCAL_TOP_K,
            "ep_seg_map": b3_res["ep_seg_map"],
            "ep_cos_map": b3_res["ep_cos_map"],
        },
        E24_C_TABLES_DIR / "b3_noreuse_top8.pt",
    )
    summary["b3_noreuse_top8"] = {"top1_cos_mean": round(float(b3_res["top_cos"][:, 0].mean()), 4)}

    # 2. B1-NoMeta & B3-NoMeta (ZERO task_id, ZERO layout_id filtering)
    for label, feat_t, enc_k in (
        ("b1_nometa_top8", g2_full_b, "e19_g2"),
        ("b3_noreuse_nometa_top8", g2_nr_b, "g2_no_reuse"),
    ):
        res = _topk_retrieve(
            feat_all=feat_t,
            train_global_seg_idx=train_global_seg_idx,
            target_global_seg_idx=target_global_seg_idx,
            seg_ep_ids=seg_ep_ids,
            ep_task_ids=ep_task_ids,
            ep_layouts=ep_layouts,
            mem_lengths=mem_lengths,
            target_eps=target_eps,
            use_metadata_cross_filter=False,
            device=device,
        )
        torch.save(
            {
                "experiment": "e24_c",
                "table_key": label,
                "retrieval_encoder_key": enc_k,
                "policy_encoder_key": "e19_g2",
                "uses_u95_actions": False,
                "uses_query_future_frames": False,
                "strict_cross_task": False,
                "strict_cross_layout": False,
                "uses_metadata": False,
                "local_top_k": LOCAL_TOP_K,
                "ep_seg_map": res["ep_seg_map"],
                "ep_cos_map": res["ep_cos_map"],
            },
            E24_C_TABLES_DIR / f"{label}.pt",
        )
        summary[label] = {"top1_cos_mean": round(float(res["top_cos"][:, 0].mean()), 4)}

    # 3. B4: CLIP visual retrieval variants (cross-task & cross-layout + nometa diagnostic)
    for clip_name, clip_feat in (
        ("clip_16f_mean", clip_16f_mean),
        ("clip_4f", clip_4f),
        ("clip_mem_h", mem_h),
    ):
        res_x = _topk_retrieve(
            feat_all=clip_feat,
            train_global_seg_idx=train_global_seg_idx,
            target_global_seg_idx=target_global_seg_idx,
            seg_ep_ids=seg_ep_ids,
            ep_task_ids=ep_task_ids,
            ep_layouts=ep_layouts,
            mem_lengths=mem_lengths,
            target_eps=target_eps,
            use_metadata_cross_filter=True,
            device=device,
        )
        torch.save(
            {
                "experiment": "e24_c",
                "table_key": f"b4_{clip_name}_top8",
                "retrieval_encoder_key": clip_name,
                "policy_encoder_key": "e19_g2",
                "uses_u95_actions": False,
                "uses_query_future_frames": False,
                "strict_cross_task": True,
                "strict_cross_layout": True,
                "uses_metadata": True,
                "local_top_k": LOCAL_TOP_K,
                "ep_seg_map": res_x["ep_seg_map"],
                "ep_cos_map": res_x["ep_cos_map"],
            },
            E24_C_TABLES_DIR / f"b4_{clip_name}_top8.pt",
        )
        torch.save(
            {
                "experiment": "e24_c",
                "clip_mode": clip_name,
                "uses_u95_actions": False,
                "uses_val_or_test_segments": False,
                "num_bank_segments": int(len(train_global_seg_idx)),
                "train_global_seg_idx": train_global_seg_idx,
                "bank_ep_ids": bank_ep_ids.astype(np.int32),
                "z_mean": res_x["z_mean"],
                "b_bank_unit_fp16": res_x["bank_unit_fp16"],
            },
            E24_C_TABLES_DIR / f"v100_seg_bank_{clip_name}_fp16.pt",
        )
        res_nm = _topk_retrieve(
            feat_all=clip_feat,
            train_global_seg_idx=train_global_seg_idx,
            target_global_seg_idx=target_global_seg_idx,
            seg_ep_ids=seg_ep_ids,
            ep_task_ids=ep_task_ids,
            ep_layouts=ep_layouts,
            mem_lengths=mem_lengths,
            target_eps=target_eps,
            use_metadata_cross_filter=False,
            device=device,
        )
        torch.save(
            {
                "experiment": "e24_c",
                "table_key": f"b4_{clip_name}_nometa_top8",
                "retrieval_encoder_key": clip_name,
                "policy_encoder_key": "e19_g2",
                "uses_u95_actions": False,
                "uses_query_future_frames": False,
                "strict_cross_task": False,
                "strict_cross_layout": False,
                "uses_metadata": False,
                "local_top_k": LOCAL_TOP_K,
                "ep_seg_map": res_nm["ep_seg_map"],
                "ep_cos_map": res_nm["ep_cos_map"],
            },
            E24_C_TABLES_DIR / f"b4_{clip_name}_nometa_top8.pt",
        )
        summary[f"b4_{clip_name}_top8"] = {"top1_cos_mean": round(float(res_x["top_cos"][:, 0].mean()), 4)}
        summary[f"b4_{clip_name}_nometa_top8"] = {"top1_cos_mean": round(float(res_nm["top_cos"][:, 0].mean()), 4)}

    summary["elapsed_sec"] = round(time.monotonic() - t0, 2)
    atomic_write_json(summary, E24_C_TABLES_DIR / "tables_build_summary.json")
    print(f"[E24-C Retrieval] Built all tables in {summary['elapsed_sec']}s: {summary}", flush=True)
    return summary


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    build_e24_c_tables(device=dev)
