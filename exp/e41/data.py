"""E41 3-Dataset Task-Grouped RGB Data Bank (LIBERO Chain + Combination + RLBench-18; NO DROID).

Reuses E37/E38's exact splits (`selected_splits.json`) and CLIP feature memmaps, strictly
excluding DROID, and recovers verified `task_id` for every episode from original metadata:
  - LIBERO Chain      : `exp/e5/outputs/cache/episodes.json`  -> 5,714 train / 1,555 val, 311 tasks (IDs 0..310)
  - LIBERO Combination: `exp/e30/outputs/cache/combination/episodes.json` -> 2,486 train / 670 val, 164 train tasks (IDs 1000..1163; 0 overlap with Unseen-10 test tasks!)
  - RLBench-18        : `exp/e34/outputs/cache/rlbench_train1800/episodes.json` & `exp/e18/.../episodes.json`
                        -> 1,800 train / 270 val, 18 tasks (IDs 2000..2017)

Every training batch (`B = 256`) uses Task-Grouped Stratified Sampling:
  - 16 distinct tasks x 16 clips/task = 256 (9 Chain + 4 Combo + 3 RLBench = 144 + 64 + 48)
  - Tasks are drawn without replacement weighted proportionally to episode count so every
    episode in a dataset has uniform expected draw rate.
  - Within each task group (`M = 16`):
      * Tasks with >= 16 episodes (463/493 tasks, 99.4% of eps): 16 distinct episodes -> 15 cross-ep donors/query.
      * Tasks with 2..15 episodes (30 Combination `train_cov2` tasks, 0.6% of eps): balanced across
        the task's distinct episodes (e.g. 8 + 8 for 2 eps) -> >= 8 cross-ep donors/query.
      * Tasks with < 2 episodes: strictly forbidden (hard assertion, zero silent fallback).
  - ALL 5 ablation arms consume the EXACT same batch stream & RNG sequence!
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from e34 import (
    E9_DENSE_CACHE_DIR,
    E18_RLBENCH_CACHE_DIR,
    E30_COMBO_CACHE_DIR,
)
from e34.build_multidata_cache import RLBENCH_TRAIN1800_DIR
from e37 import E37_MANIFEST_DIR
from e37.data import (
    _gather_windows_from_mm,
    _open_feat_memmap,
    _sample_triplets_for_episodes,
)

from . import (
    CLIPS_PER_TASK,
    DATASET_NAMES,
    REPO_ROOT,
    TASKS_PER_BATCH,
    TOP_K_DONORS,
)

E5_CHAIN_EPISODES_JSON = REPO_ROOT / "e5" / "outputs" / "cache" / "episodes.json"
COMBO_EPISODES_JSON = E30_COMBO_CACHE_DIR / "episodes.json"
RLB_TRAIN_EPISODES_JSON = RLBENCH_TRAIN1800_DIR / "episodes.json"
RLB_VAL_EPISODES_JSON = E18_RLBENCH_CACHE_DIR / "episodes.json"


def _load_task_metadata() -> Dict[str, Any]:
    """Load and cross-verify episode->task mappings for all 3 datasets against E37 splits."""
    splits_path = E37_MANIFEST_DIR / "selected_splits.json"
    assert splits_path.is_file(), f"Missing E37 splits manifest: {splits_path}"
    splits = json.loads(splits_path.read_text())

    # ---- 1. LIBERO Chain (task IDs 0 .. 310) ----
    e5_eps = json.loads(E5_CHAIN_EPISODES_JSON.read_text())
    ch_lens = np.load(E9_DENSE_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int64)
    assert len(e5_eps) == len(ch_lens), f"Chain ep count mismatch: {len(e5_eps)} vs {len(ch_lens)}"

    ch_tr = np.asarray(splits["chain_train_ids"], dtype=np.int64)
    ch_va = np.asarray(splits["chain_val_ids"], dtype=np.int64)
    assert not (set(ch_tr.tolist()) & set(ch_va.tolist())), "Chain Train/Val episode leakage!"

    ch_task_names_sorted = sorted({str(e5_eps[i]["task"]) for i in ch_tr} | {str(e5_eps[i]["task"]) for i in ch_va})
    ch_task2id = {t: idx for idx, t in enumerate(ch_task_names_sorted)}

    ch_tr_tids = np.empty(len(ch_tr), dtype=np.int64)
    ch_tr_layouts = np.empty(len(ch_tr), dtype=np.int64)
    for pos, ei in enumerate(ch_tr):
        rec = e5_eps[int(ei)]
        assert rec["fold"] == "train", f"Chain train ep {ei} has fold={rec['fold']}"
        assert int(rec["frames"]) == int(ch_lens[ei]), f"Chain len mismatch at ep {ei}"
        t = str(rec.get("task", "")).strip()
        assert t, f"Missing Chain task at ep {ei}"
        ch_tr_tids[pos] = ch_task2id[t]
        ch_tr_layouts[pos] = int(rec.get("layout", -1))

    ch_va_tids = np.empty(len(ch_va), dtype=np.int64)
    for pos, ei in enumerate(ch_va):
        rec = e5_eps[int(ei)]
        assert rec["fold"] == "val", f"Chain val ep {ei} has fold={rec['fold']}"
        assert int(rec["frames"]) == int(ch_lens[ei]), f"Chain val len mismatch at ep {ei}"
        t = str(rec.get("task", "")).strip()
        assert t, f"Missing Chain val task at ep {ei}"
        ch_va_tids[pos] = ch_task2id[t]

    # ---- 2. LIBERO Combination (task IDs 1000 .. 1163) ----
    co_eps = json.loads(COMBO_EPISODES_JSON.read_text())
    co_lens = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int64)
    assert len(co_eps) == len(co_lens), f"Combo ep count mismatch: {len(co_eps)} vs {len(co_lens)}"

    co_tr = np.asarray(splits["combo_train_ids"], dtype=np.int64)
    co_va = np.asarray(splits["combo_val_ids"], dtype=np.int64)
    assert not (set(co_tr.tolist()) & set(co_va.tolist())), "Combo Train/Val episode leakage!"

    co_test_tasks = {str(e["task"]) for e in co_eps if e.get("fold") == "test"}
    co_tr_task_set = {str(co_eps[i]["task"]) for i in co_tr}
    co_va_task_set = {str(co_eps[i]["task"]) for i in co_va}
    assert not (co_tr_task_set & co_test_tasks), "Combo Train/Test Unseen-10 task leakage!"
    assert not (co_va_task_set & co_test_tasks), "Combo Val/Test Unseen-10 task leakage!"

    co_task_names_sorted = sorted(co_tr_task_set | co_va_task_set)
    co_task2id = {t: 1000 + idx for idx, t in enumerate(co_task_names_sorted)}

    co_tr_tids = np.empty(len(co_tr), dtype=np.int64)
    co_tr_groups: List[str] = []
    for pos, ei in enumerate(co_tr):
        rec = co_eps[int(ei)]
        assert rec["fold"] == "train", f"Combo train ep {ei} has fold={rec['fold']}"
        assert int(rec["frames"]) == int(co_lens[ei]), f"Combo len mismatch at ep {ei}"
        t = str(rec.get("task", "")).strip()
        assert t, f"Missing Combo task at ep {ei}"
        co_tr_tids[pos] = co_task2id[t]
        co_tr_groups.append(str(rec.get("split_group", "")))

    co_va_tids = np.empty(len(co_va), dtype=np.int64)
    for pos, ei in enumerate(co_va):
        rec = co_eps[int(ei)]
        assert rec["fold"] == "val", f"Combo val ep {ei} has fold={rec['fold']}"
        assert int(rec["frames"]) == int(co_lens[ei]), f"Combo val len mismatch at ep {ei}"
        t = str(rec.get("task", "")).strip()
        assert t, f"Missing Combo val task at ep {ei}"
        co_va_tids[pos] = co_task2id[t]

    # ---- 3. RLBench-18 (task IDs 2000 .. 2017) ----
    rl_tr_eps = json.loads(RLB_TRAIN_EPISODES_JSON.read_text())
    rl_tr_lens = np.load(RLBENCH_TRAIN1800_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int64)
    assert len(rl_tr_eps) == len(rl_tr_lens)

    rl_va_eps = json.loads(RLB_VAL_EPISODES_JSON.read_text())
    rl_va_lens = np.load(E18_RLBENCH_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int64)
    assert len(rl_va_eps) == len(rl_va_lens)

    rl_tr = np.asarray(splits["rlbench_train_ids"], dtype=np.int64)
    rl_va = np.asarray(splits["rlbench_val_ids"], dtype=np.int64)

    rl_task_names_sorted = sorted(
        {str(rl_tr_eps[i]["task"]) for i in rl_tr} | {str(rl_va_eps[i]["task"]) for i in rl_va}
    )
    assert len(rl_task_names_sorted) == 18, f"Expected 18 RLBench tasks, got {len(rl_task_names_sorted)}"
    rl_task2id = {t: 2000 + idx for idx, t in enumerate(rl_task_names_sorted)}

    rl_tr_tids = np.empty(len(rl_tr), dtype=np.int64)
    for pos, ei in enumerate(rl_tr):
        rec = rl_tr_eps[int(ei)]
        assert rec["fold"] == "train", f"RLB train ep {ei} has fold={rec['fold']}"
        assert int(rec["frames"]) == int(rl_tr_lens[ei]), f"RLB train len mismatch at ep {ei}"
        t = str(rec.get("task", "")).strip()
        assert t, f"Missing RLB train task at ep {ei}"
        rl_tr_tids[pos] = rl_task2id[t]

    rl_va_tids = np.empty(len(rl_va), dtype=np.int64)
    for pos, ei in enumerate(rl_va):
        rec = rl_va_eps[int(ei)]
        sp = rec.get("split", rec.get("fold"))
        assert sp == "val", f"RLB val ep {ei} has split={sp}"
        assert int(rec["frames"]) == int(rl_va_lens[ei]), f"RLB val len mismatch at ep {ei}"
        t = str(rec.get("task", "")).strip()
        assert t, f"Missing RLB val task at ep {ei}"
        rl_va_tids[pos] = rl_task2id[t]

    # Verify global task_id namespaces are strictly disjoint across the 3 datasets
    s_ch = set(ch_task2id.values())
    s_co = set(co_task2id.values())
    s_rl = set(rl_task2id.values())
    assert not (s_ch & s_co) and not (s_ch & s_rl) and not (s_co & s_rl), "Cross-dataset task_id collision!"

    return {
        "chain": {
            "train_local_ep": ch_tr,
            "train_global_ep": 1_000_000 + ch_tr,
            "train_task_ids": ch_tr_tids,
            "train_layouts": ch_tr_layouts,
            "val_local_ep": ch_va,
            "val_global_ep": 1_000_000 + ch_va,
            "val_task_ids": ch_va_tids,
            "task2id": ch_task2id,
            "id2task": {v: k for k, v in ch_task2id.items()},
        },
        "combination": {
            "train_local_ep": co_tr,
            "train_global_ep": 2_000_000 + co_tr,
            "train_task_ids": co_tr_tids,
            "train_split_groups": co_tr_groups,
            "val_local_ep": co_va,
            "val_global_ep": 2_000_000 + co_va,
            "val_task_ids": co_va_tids,
            "task2id": co_task2id,
            "id2task": {v: k for k, v in co_task2id.items()},
            "unseen_test_tasks": sorted(co_test_tasks),
        },
        "rlbench": {
            "train_local_ep": rl_tr,
            "train_global_ep": 3_000_000 + rl_tr,
            "train_task_ids": rl_tr_tids,
            "val_local_ep": rl_va,
            "val_global_ep": 3_500_000 + rl_va,
            "val_task_ids": rl_va_tids,
            "task2id": rl_task2id,
            "id2task": {v: k for k, v in rl_task2id.items()},
        },
    }


class TaskGroupedSourceBank:
    """Single-dataset memory-mapped RGB feature bank with verified task-grouped sampling."""

    def __init__(
        self,
        *,
        name: str,
        ds_id: int,
        feats_path: Path,
        offsets_path: Path,
        lengths_path: Path,
        train_local_ep_idx: np.ndarray,
        train_global_ep_id: np.ndarray,
        train_task_id: np.ndarray,
        val_feats_path: Optional[Path] = None,
        val_offsets_path: Optional[Path] = None,
        val_lengths_path: Optional[Path] = None,
        val_local_ep_idx: np.ndarray,
        val_global_ep_id: np.ndarray,
        val_task_id: np.ndarray,
        id2task: Dict[int, str],
        warm_page_cache: bool = False,
        gpu_resident_device: Optional[torch.device] = None,
    ):
        self.name = str(name)
        self.ds_id = int(ds_id)
        self.feats_mm = _open_feat_memmap(feats_path)
        self.offsets = np.load(offsets_path, allow_pickle=False).astype(np.int64)
        self.lengths = np.load(lengths_path, allow_pickle=False).astype(np.int64)

        self.train_local_ep = np.asarray(train_local_ep_idx, dtype=np.int64)
        self.train_global_ep = np.asarray(train_global_ep_id, dtype=np.int64)
        self.train_task_id = np.asarray(train_task_id, dtype=np.int64)
        self.num_train_samples = int(len(self.train_local_ep))
        self.train_draw_counts = np.zeros(self.num_train_samples, dtype=np.int64)
        self.id2task = dict(id2task)

        if val_feats_path is not None:
            self.val_feats_mm = _open_feat_memmap(val_feats_path)
            self.val_offsets = np.load(val_offsets_path, allow_pickle=False).astype(np.int64)
            self.val_lengths = np.load(val_lengths_path, allow_pickle=False).astype(np.int64)
        else:
            self.val_feats_mm = self.feats_mm
            self.val_offsets = self.offsets
            self.val_lengths = self.lengths

        self.val_local_ep = np.asarray(val_local_ep_idx, dtype=np.int64)
        self.val_global_ep = np.asarray(val_global_ep_id, dtype=np.int64)
        self.val_task_id = np.asarray(val_task_id, dtype=np.int64)
        self.num_val_samples = int(len(self.val_local_ep))

        # Anti-leakage verification
        assert not (set(self.train_global_ep.tolist()) & set(self.val_global_ep.tolist())), (
            f"Train/Val episode overlap in {self.name}!"
        )
        assert len(self.train_task_id) == self.num_train_samples
        assert len(self.val_task_id) == self.num_val_samples

        # Build task -> sample index arrays for Task-Grouped Stratified Sampling
        by_task: Dict[int, List[int]] = defaultdict(list)
        for s_i, tid in enumerate(self.train_task_id.tolist()):
            by_task[int(tid)].append(int(s_i))

        self.unique_train_tasks = np.array(sorted(by_task.keys()), dtype=np.int64)
        self.task_to_samples: Dict[int, np.ndarray] = {
            tid: np.asarray(by_task[tid], dtype=np.int64) for tid in self.unique_train_tasks.tolist()
        }
        self.task_sizes = np.array(
            [len(self.task_to_samples[int(tid)]) for tid in self.unique_train_tasks], dtype=np.int64
        )
        # Hard check: every training task MUST have >= 2 distinct episodes so every query has valid
        # cross-episode same-task donors (zero silent fallback!).
        single_ep_tasks = [
            (int(tid), self.id2task.get(int(tid), str(tid)))
            for tid, sz in zip(self.unique_train_tasks.tolist(), self.task_sizes.tolist())
            if sz < 2
        ]
        assert not single_ep_tasks, (
            f"{self.name}: found {len(single_ep_tasks)} single-episode tasks without cross-episode donor: "
            f"{single_ep_tasks[:5]}"
        )
        # Verify episode uniqueness inside each task
        for tid in self.unique_train_tasks.tolist():
            s_arr = self.task_to_samples[tid]
            geps = self.train_global_ep[s_arr]
            assert len(np.unique(geps)) == len(geps), f"{self.name} task {tid} has duplicate global_ep_id!"

        # Sampling probability proportional to task episode count -> exact uniform per-episode draw rate!
        self.task_probs = self.task_sizes.astype(np.float64) / float(self.task_sizes.sum())

        if warm_page_cache and gpu_resident_device is None:
            with open(feats_path, "rb") as _f:
                while _f.read(64 * 1024 * 1024):
                    pass

        self.gpu_resident_device: Optional[torch.device] = None
        self.train_feats_gpu: Optional[torch.Tensor] = None
        self.train_compact_offsets: Optional[np.ndarray] = None
        self.train_compact_lengths: Optional[np.ndarray] = None
        if gpu_resident_device is not None and gpu_resident_device.type == "cuda":
            self._build_gpu_resident_cache(gpu_resident_device)

    def _build_gpu_resident_cache(self, device: torch.device) -> None:
        """Compact active training episodes into contiguous fp16 VRAM (bit-identical to memmap)."""
        lens = self.lengths[self.train_local_ep]
        total_frames = int(lens.sum())
        buf = np.empty((total_frames, 2, 768), dtype=np.float16)
        c_offs = np.empty(self.num_train_samples, dtype=np.int64)
        cur = 0
        # Read episodes in ascending disk-offset order for fast sequential IO!
        order = np.argsort(self.offsets[self.train_local_ep])
        for pos in order.tolist():
            loc_ep = int(self.train_local_ep[pos])
            off = int(self.offsets[loc_ep])
            ln = int(self.lengths[loc_ep])
            buf[cur : cur + ln] = self.feats_mm[off : off + ln]
            c_offs[pos] = cur
            cur += ln
        self.train_feats_gpu = torch.from_numpy(buf).to(device=device, non_blocking=False)
        self.train_compact_offsets = c_offs
        self.train_compact_lengths = lens.astype(np.int64)
        self.gpu_resident_device = device

    def _gather_windows_gpu(
        self,
        s_idx: np.ndarray,
        starts: np.ndarray,
        win_len: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.train_feats_gpu is not None and self.train_compact_offsets is not None and self.train_compact_lengths is not None
        c_len = self.train_compact_lengths[s_idx]
        c_off = self.train_compact_offsets[s_idx]
        win = np.arange(win_len, dtype=np.int64)[None, :]
        raw = starts[:, None] + win
        pad = raw >= c_len[:, None]
        clamped = np.minimum(raw, np.maximum(c_len - 1, 0)[:, None])
        g_idx = torch.from_numpy(c_off[:, None] + clamped).to(device=self.gpu_resident_device, non_blocking=True)
        pad_t = torch.from_numpy(pad).to(device=self.gpu_resident_device, non_blocking=True)
        raw_f = self.train_feats_gpu[g_idx]
        if pad.any():
            raw_f = raw_f.masked_fill(pad_t[:, :, None, None], 0.0)
        return raw_f, pad_t

    def sample_task_grouped_batch(
        self,
        n_tasks: int,
        clips_per_task: int,
        rng: np.random.Generator,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """Sample `n_tasks` distinct tasks x `clips_per_task` clips each.

        For tasks with `N_t >= clips_per_task`: draws `clips_per_task` distinct episodes without
        replacement -> every clip has `clips_per_task - 1` distinct cross-episode same-task donors.
        For tasks with `2 <= N_t < clips_per_task` (e.g. Combo `train_cov2` with 2 episodes):
        distributes `clips_per_task` evenly across the `N_t` episodes (e.g. 8 + 8) with independent
        random timestamps -> every clip has `>= clips_per_task // 2` cross-episode same-task donors.
        """
        assert n_tasks <= len(self.unique_train_tasks), (
            f"{self.name}: requested {n_tasks} tasks > {len(self.unique_train_tasks)}"
        )
        chosen_t_idx = rng.choice(
            len(self.unique_train_tasks), size=n_tasks, replace=False, p=self.task_probs
        )
        chosen_tids = self.unique_train_tasks[chosen_t_idx]

        s_idx_parts: List[np.ndarray] = []
        for tid in chosen_tids.tolist():
            pool = self.task_to_samples[int(tid)]
            n_pool = len(pool)
            if n_pool >= clips_per_task:
                sel = rng.choice(pool, size=clips_per_task, replace=False)
            else:
                # Balanced allocation across all distinct episodes of this task (zero single-ep dominance)
                q, r = divmod(clips_per_task, n_pool)
                perm = rng.permutation(pool)
                reps = np.concatenate([np.tile(perm, q), perm[:r]])
                rng.shuffle(reps)
                sel = reps
            s_idx_parts.append(sel.astype(np.int64))

        s_idx = np.concatenate(s_idx_parts, axis=0)
        np.add.at(self.train_draw_counts, s_idx, 1)

        loc_ep = self.train_local_ep[s_idx]
        glob_ep = self.train_global_ep[s_idx]
        t_ids = self.train_task_id[s_idx]
        lens = self.lengths[loc_ep]

        t_curr, t_fut, t_neg = _sample_triplets_for_episodes(lens, rng)
        B = len(s_idx)
        if self.train_feats_gpu is not None:
            cc_t, pc_t = self._gather_windows_gpu(s_idx, t_curr)
            cf_t, pf_t = self._gather_windows_gpu(s_idx, t_fut)
            cn_t, pn_t = self._gather_windows_gpu(s_idx, t_neg)
            return {
                "clip_curr": cc_t,
                "pad_curr": pc_t,
                "clip_fut": cf_t,
                "pad_fut": pf_t,
                "clip_neg": cn_t,
                "pad_neg": pn_t,
                "ep_ids": torch.from_numpy(glob_ep).to(self.gpu_resident_device, non_blocking=True),
                "task_ids": torch.from_numpy(t_ids).to(self.gpu_resident_device, non_blocking=True),
                "ds_ids": torch.full((B,), self.ds_id, dtype=torch.long, device=self.gpu_resident_device),
                "sample_ids": torch.from_numpy(s_idx).to(self.gpu_resident_device, non_blocking=True),
            }

        c_curr, p_curr = _gather_windows_from_mm(
            self.feats_mm, self.offsets, self.lengths, loc_ep, t_curr, cam_sel=None
        )
        c_fut, p_fut = _gather_windows_from_mm(
            self.feats_mm, self.offsets, self.lengths, loc_ep, t_fut, cam_sel=None
        )
        c_neg, p_neg = _gather_windows_from_mm(
            self.feats_mm, self.offsets, self.lengths, loc_ep, t_neg, cam_sel=None
        )

        return {
            "clip_curr": torch.from_numpy(c_curr).to(device, non_blocking=True),
            "pad_curr": torch.from_numpy(p_curr).to(device, non_blocking=True),
            "clip_fut": torch.from_numpy(c_fut).to(device, non_blocking=True),
            "pad_fut": torch.from_numpy(p_fut).to(device, non_blocking=True),
            "clip_neg": torch.from_numpy(c_neg).to(device, non_blocking=True),
            "pad_neg": torch.from_numpy(p_neg).to(device, non_blocking=True),
            "ep_ids": torch.from_numpy(glob_ep).to(device, non_blocking=True),
            "task_ids": torch.from_numpy(t_ids).to(device, non_blocking=True),
            "ds_ids": torch.full((B,), self.ds_id, dtype=torch.long, device=device),
            "sample_ids": torch.from_numpy(s_idx).to(device, non_blocking=True),
        }

    def gather_val_clips(
        self,
        max_clips: int = 512,
        seed: int = 41123,
        device: torch.device = torch.device("cpu"),
    ) -> Dict[str, torch.Tensor]:
        """Gather deterministic held-out validation clips preserving task_ids for BOTH global
        and within-task validation reuse diagnostics."""
        rng = np.random.default_rng(seed + self.ds_id * 97)
        # Group validation episodes by task so every sampled val task has >= 2 distinct val episodes!
        by_t: Dict[int, List[int]] = defaultdict(list)
        for i, tid in enumerate(self.val_task_id.tolist()):
            by_t[int(tid)].append(int(i))
        valid_tids = [t for t, arr in sorted(by_t.items()) if len(arr) >= 2]
        rng.shuffle(valid_tids)

        sel_idx: List[int] = []
        # Take complete val tasks up to max_clips (gives 5 eps/task on Chain/Combo, 15 eps/task on RLB!)
        for tid in valid_tids:
            arr = list(by_t[tid])
            rng.shuffle(arr)
            if len(sel_idx) + len(arr) <= max_clips:
                sel_idx.extend(arr)
            elif len(sel_idx) == 0:
                sel_idx.extend(arr[:max_clips])
                break
            else:
                # Only add partial task if >= 4 eps remain so every val task has multiple donors
                rem = max_clips - len(sel_idx)
                if rem >= 4:
                    sel_idx.extend(arr[:rem])
                break

        s_idx = np.asarray(sel_idx, dtype=np.int64)
        loc_ep = self.val_local_ep[s_idx]
        glob_ep = self.val_global_ep[s_idx]
        t_ids = self.val_task_id[s_idx]
        lens = self.val_lengths[loc_ep]
        t_curr, t_fut, t_neg = _sample_triplets_for_episodes(lens, rng)

        c_curr, p_curr = _gather_windows_from_mm(
            self.val_feats_mm, self.val_offsets, self.val_lengths, loc_ep, t_curr, cam_sel=None
        )
        c_fut, p_fut = _gather_windows_from_mm(
            self.val_feats_mm, self.val_offsets, self.val_lengths, loc_ep, t_fut, cam_sel=None
        )
        c_neg, p_neg = _gather_windows_from_mm(
            self.val_feats_mm, self.val_offsets, self.val_lengths, loc_ep, t_neg, cam_sel=None
        )
        return {
            "clip_curr": torch.from_numpy(c_curr).to(device),
            "pad_curr": torch.from_numpy(p_curr).to(device),
            "clip_fut": torch.from_numpy(c_fut).to(device),
            "pad_fut": torch.from_numpy(p_fut).to(device),
            "clip_neg": torch.from_numpy(c_neg).to(device),
            "pad_neg": torch.from_numpy(p_neg).to(device),
            "ep_ids": torch.from_numpy(glob_ep).to(device),
            "task_ids": torch.from_numpy(t_ids).to(device),
            "ds_ids": torch.full((len(loc_ep),), self.ds_id, dtype=torch.long, device=device),
        }

    def sampling_stats(self) -> Dict[str, Any]:
        total_draws = int(self.train_draw_counts.sum())
        unique_seen = int((self.train_draw_counts > 0).sum())
        return {
            "num_samples": self.num_train_samples,
            "num_tasks": int(len(self.unique_train_tasks)),
            "total_draws": total_draws,
            "unique_seen": unique_seen,
            "coverage_pct": round(100.0 * unique_seen / max(self.num_train_samples, 1), 2),
            "mean_repeat_rate": round(total_draws / max(self.num_train_samples, 1), 4),
            "max_draws_single_sample": int(self.train_draw_counts.max()) if self.num_train_samples > 0 else 0,
        }


class E41ThreeDatasetDataBank:
    """Unified 10K 3-Dataset Task-Grouped RGB Data Bank (LIBERO Chain + Combination + RLBench-18)."""

    def __init__(self, *, warm_page_cache: bool = False, gpu_resident_device: Optional[torch.device] = None):
        t0 = time.monotonic()
        meta = _load_task_metadata()
        self.meta = meta

        ch = meta["chain"]
        self.bank_chain = TaskGroupedSourceBank(
            name="libero_chain",
            ds_id=0,
            feats_path=E9_DENSE_CACHE_DIR / "frame_features.npy",
            offsets_path=E9_DENSE_CACHE_DIR / "frame_offsets.npy",
            lengths_path=E9_DENSE_CACHE_DIR / "ep_lengths.npy",
            train_local_ep_idx=ch["train_local_ep"],
            train_global_ep_id=ch["train_global_ep"],
            train_task_id=ch["train_task_ids"],
            val_local_ep_idx=ch["val_local_ep"],
            val_global_ep_id=ch["val_global_ep"],
            val_task_id=ch["val_task_ids"],
            id2task=ch["id2task"],
            warm_page_cache=warm_page_cache,
            gpu_resident_device=gpu_resident_device,
        )

        co = meta["combination"]
        self.bank_combo = TaskGroupedSourceBank(
            name="libero_combination",
            ds_id=1,
            feats_path=E30_COMBO_CACHE_DIR / "frame_features.npy",
            offsets_path=E30_COMBO_CACHE_DIR / "frame_offsets.npy",
            lengths_path=E30_COMBO_CACHE_DIR / "ep_lengths.npy",
            train_local_ep_idx=co["train_local_ep"],
            train_global_ep_id=co["train_global_ep"],
            train_task_id=co["train_task_ids"],
            val_local_ep_idx=co["val_local_ep"],
            val_global_ep_id=co["val_global_ep"],
            val_task_id=co["val_task_ids"],
            id2task=co["id2task"],
            warm_page_cache=warm_page_cache,
            gpu_resident_device=gpu_resident_device,
        )

        rl = meta["rlbench"]
        self.bank_rlb = TaskGroupedSourceBank(
            name="rlbench",
            ds_id=2,
            feats_path=RLBENCH_TRAIN1800_DIR / "frame_features.npy",
            offsets_path=RLBENCH_TRAIN1800_DIR / "frame_offsets.npy",
            lengths_path=RLBENCH_TRAIN1800_DIR / "ep_lengths.npy",
            train_local_ep_idx=rl["train_local_ep"],
            train_global_ep_id=rl["train_global_ep"],
            train_task_id=rl["train_task_ids"],
            val_feats_path=E18_RLBENCH_CACHE_DIR / "frame_features.npy",
            val_offsets_path=E18_RLBENCH_CACHE_DIR / "frame_offsets.npy",
            val_lengths_path=E18_RLBENCH_CACHE_DIR / "ep_lengths.npy",
            val_local_ep_idx=rl["val_local_ep"],
            val_global_ep_id=rl["val_global_ep"],
            val_task_id=rl["val_task_ids"],
            id2task=rl["id2task"],
            warm_page_cache=warm_page_cache,
            gpu_resident_device=gpu_resident_device,
        )

        self.banks: List[TaskGroupedSourceBank] = [
            self.bank_chain,
            self.bank_combo,
            self.bank_rlb,
        ]
        self.total_train_samples = sum(b.num_train_samples for b in self.banks)
        self.total_train_tasks = sum(len(b.unique_train_tasks) for b in self.banks)
        assert self.total_train_samples == 10_000, f"Expected 10,000, got {self.total_train_samples}"
        assert self.total_train_tasks == 493, f"Expected 493 tasks, got {self.total_train_tasks}"
        self.load_elapsed_sec = round(time.monotonic() - t0, 2)

    def sample_batch(
        self,
        tasks_per_ds: Tuple[int, int, int] = TASKS_PER_BATCH,
        clips_per_task: int = CLIPS_PER_TASK,
        rngs: Optional[List[np.random.Generator]] = None,
        device: torch.device = torch.device("cpu"),
    ) -> Dict[str, torch.Tensor]:
        assert rngs is not None and len(rngs) == 3
        parts = [
            b.sample_task_grouped_batch(nt, clips_per_task, r, device)
            for b, nt, r in zip(self.banks, tasks_per_ds, rngs)
            if nt > 0
        ]
        batch = {
            k: torch.cat([p[k] for p in parts], dim=0)
            for k in parts[0].keys()
        }
        # Hard invariant check: EVERY query in the batch has >= TOP_K_DONORS valid same-task cross-ep donors!
        tids = batch["task_ids"]
        eids = batch["ep_ids"]
        valid_group = (tids[:, None] == tids[None, :]) & (eids[:, None] != eids[None, :])
        min_donors = int(valid_group.sum(dim=1).min().item())
        assert min_donors >= TOP_K_DONORS, (
            f"Batch violated min same-task cross-ep donor count: {min_donors} < {TOP_K_DONORS}"
        )
        return batch

    def sampling_summary(self) -> Dict[str, Any]:
        return {b.name: b.sampling_stats() for b in self.banks}
