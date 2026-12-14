"""D2 Shared-Memory DINOv2 4x4 Patch Data Pool with Random & E41 Task-Stratified Sampling.

Loads all 20,085 LIBERO-Gen train episodes (`combination` train 6,090 + `chain` train 13,995)
sequentially from `caches/dinov2_reg_b14_s4_p4x4_liberogen` into ONE shared-memory FP16 CPU RAM
tensor (`~53.7 GB`) so 2-GPU DDP workers share the exact same physical memory (zero RAM duplication,
completely immune to OS page-cache eviction).

Supports two controlled batch samplers with identical dataset mix (`Chain 176 + Combo 80 = 256`):
  - `sampling="random"`          : 176 distinct Chain eps + 80 distinct Combo eps (Stage-1, Base, E38-B).
  - `sampling="task_stratified"` : E41 Task-Stratified Sampling — 11 distinct Chain tasks x 16 +
                                   5 distinct Combo tasks x 16 = 256 (tasks drawn w/o replacement
                                   proportional to episode count; >= 16 eps -> 16 distinct eps,
                                   2..15 eps -> balanced 8+8 across distinct eps). Task ID is used
                                   strictly inside sampling and NEVER fed into Encoder or Router!
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex

from . import (
    CHAIN_CLIPS_PER_BATCH,
    CHAIN_TASKS_PER_BATCH,
    CHUNK_FRAMES_S4,
    CLIPS_PER_TASK,
    COMBO_CLIPS_PER_BATCH,
    COMBO_TASKS_PER_BATCH,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
)


def _sample_s4_triplets(
    lens: np.ndarray,
    rng: np.random.Generator,
    chunk_len: int = CHUNK_FRAMES_S4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample strictly non-overlapping `(k_curr, k_fut = k_curr + 4, k_neg)` s4 start indices."""
    B = len(lens)
    # Valid k_curr range so V_{t+16} (`k_curr + 4`) has at least 1 real frame before tail repeat
    max_curr = np.maximum(lens - chunk_len - 1, 0)
    k_curr = (rng.random(B) * (max_curr + 1)).astype(np.int64)
    k_fut = np.minimum(k_curr + chunk_len, np.maximum(lens - 1, 0))

    # Distant same-episode negative clip (at least `chunk_len` s4-frames away from k_curr)
    max_any = np.maximum(lens - chunk_len, 0)
    k_neg = (rng.random(B) * (max_any + 1)).astype(np.int64)
    too_close = np.abs(k_neg - k_curr) < chunk_len
    if too_close.any():
        alt = (k_curr + np.maximum(lens // 2, chunk_len)) % np.maximum(max_any + 1, 1)
        k_neg = np.where(too_close, alt, k_neg)
    return k_curr, k_fut, k_neg


class D2P4x4DataPool:
    """Shared-memory resident pool of 100% unlabeled LIBERO-Gen train videos + held-out val pack."""

    def __init__(
        self,
        *,
        p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
        s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
        val_clips_per_bm: int = 512,
        val_seed: int = 42123,
        share_memory: bool = True,
        storage_device: str = "cpu",
    ):
        self.p4x4_cache_dir = Path(p4x4_cache_dir)
        self.benchmarks = ("chain", "combination")
        self.storage_device = torch.device(storage_device)
        t0 = time.monotonic()

        train_recs: Dict[int, Dict[str, Any]] = {}
        val_recs_by_bm: Dict[str, List[Dict[str, Any]]] = {bm: [] for bm in self.benchmarks}
        train_gids_by_bm: Dict[str, List[int]] = {bm: [] for bm in self.benchmarks}

        for bm in self.benchmarks:
            idx = P4x4ShardIndex(
                p4x4_cache_dir=self.p4x4_cache_dir,
                s4_cache_dir=s4_cache_dir,
                benchmark=bm,
            )
            for gid, rec in idx.records_by_gid.items():
                ln = int(rec["length"])
                if ln < CHUNK_FRAMES_S4 + 1:
                    continue
                if rec["split"] == "train":
                    train_recs[gid] = rec
                    train_gids_by_bm[bm].append(gid)
                elif rec["split"] == "val":
                    val_recs_by_bm[bm].append(rec)

        ordered = sorted(
            train_recs.keys(),
            key=lambda g: (train_recs[g]["patches_file"], int(train_recs[g]["offset"])),
        )
        total_frames = sum(int(train_recs[g]["length"]) for g in ordered)
        total_gb = total_frames * NUM_CAMERAS * NUM_PATCHES_4X4 * DINO_DIM * 2 / 1e9
        print(
            f"[D2DataPool] Loading {len(ordered):,} train eps "
            f"({total_frames:,} s4-frames, {total_gb:.2f} GB FP16) into {self.storage_device}...",
            flush=True,
        )

        self.feats = torch.empty(
            (total_frames, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM),
            dtype=torch.float16,
            device=self.storage_device,
        )
        if share_memory and self.storage_device.type == "cpu":
            self.feats.share_memory_()

        by_shard: Dict[str, List[int]] = defaultdict(list)
        for g in ordered:
            by_shard[train_recs[g]["patches_file"]].append(g)

        loc: Dict[int, Tuple[int, int]] = {}
        cur = 0
        for pf in sorted(by_shard.keys()):
            sgids = by_shard[pf]
            mm = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
            i = 0
            n_g = len(sgids)
            while i < n_g:
                g0 = sgids[i]
                r_off = int(train_recs[g0]["offset"])
                r_end = r_off + int(train_recs[g0]["length"])
                run_gs = [g0]
                i += 1
                while i < n_g:
                    gn = sgids[i]
                    n_off = int(train_recs[gn]["offset"])
                    n_len = int(train_recs[gn]["length"])
                    if n_off == r_end and (n_off + n_len - r_off) <= 2048:
                        r_end = n_off + n_len
                        run_gs.append(gn)
                        i += 1
                    else:
                        break
                span = r_end - r_off
                arr = np.array(mm[r_off:r_end], dtype=np.float16, copy=True)
                self.feats[cur : cur + span].copy_(torch.from_numpy(arr))
                del arr
                for rg in run_gs:
                    rl = int(train_recs[rg]["length"])
                    loc[rg] = (cur, rl)
                    cur += rl
            del mm
        assert cur == total_frames

        # Build per-benchmark arrays & verified task-group structures (disjoint task IDs: Chain 0..310, Combo 1000..1163)
        self.bm_meta: Dict[str, Dict[str, Any]] = {}
        task_base = {"chain": 0, "combination": 1000}
        for bm in self.benchmarks:
            gids = sorted(train_gids_by_bm[bm])
            offs = np.array([loc[g][0] for g in gids], dtype=np.int64)
            lens = np.array([loc[g][1] for g in gids], dtype=np.int64)
            task_names = sorted({str(train_recs[g]["task"]) for g in gids})
            t2id = {t: task_base[bm] + i for i, t in enumerate(task_names)}
            tids = np.array([t2id[str(train_recs[g]["task"])] for g in gids], dtype=np.int64)

            by_task: Dict[int, List[int]] = defaultdict(list)
            for s_i, tid in enumerate(tids.tolist()):
                by_task[tid].append(s_i)
            uniq_tasks = np.array(sorted(by_task.keys()), dtype=np.int64)
            task_to_samples = {
                int(t): np.asarray(by_task[int(t)], dtype=np.int64) for t in uniq_tasks.tolist()
            }
            task_sizes = np.array(
                [len(task_to_samples[int(t)]) for t in uniq_tasks.tolist()], dtype=np.int64
            )
            assert int(task_sizes.min()) >= 2, f"{bm}: found task with < 2 episodes!"
            task_probs = task_sizes.astype(np.float64) / float(task_sizes.sum())

            self.bm_meta[bm] = {
                "gids": np.array(gids, dtype=np.int64),
                "offs": offs,
                "lens": lens,
                "tids": tids,
                "unique_tasks": uniq_tasks,
                "task_to_samples": task_to_samples,
                "task_sizes": task_sizes,
                "task_probs": task_probs,
            }

        # Build compact read-only held-out validation packs (Chain val + Combo val; ZERO train overlap)
        self.val_packs: Dict[str, Dict[str, torch.Tensor]] = {}
        vrng = np.random.default_rng(val_seed)
        for bm in self.benchmarks:
            vrecs = sorted(val_recs_by_bm[bm], key=lambda r: int(r["ep_id"]))
            # Verify strict disjointness from train gids
            assert not (set(int(r["ep_id"]) for r in vrecs) & set(train_recs.keys())), (
                f"Train/Val gid overlap in {bm}!"
            )
            chosen_idx = vrng.choice(
                len(vrecs), size=min(int(val_clips_per_bm), len(vrecs)), replace=False
            )
            chosen = [vrecs[i] for i in sorted(chosen_idx.tolist())]
            v_task_names = sorted({str(r["task"]) for r in chosen})
            vt2id = {t: task_base[bm] + 5000 + i for i, t in enumerate(v_task_names)}
            N_v = len(chosen)
            cc = torch.empty((N_v, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
            cf = torch.empty((N_v, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
            vep = torch.empty((N_v,), dtype=torch.long)
            vtid = torch.empty((N_v,), dtype=torch.long)

            mm_cache: Dict[str, np.ndarray] = {}
            lens_v = np.array([int(r["length"]) for r in chosen], dtype=np.int64)
            kc_v, kf_v, _ = _sample_s4_triplets(lens_v, vrng)
            step_offs = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)
            for i, rec in enumerate(chosen):
                pf = rec["patches_file"]
                if pf not in mm_cache:
                    mm_cache[pf] = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
                off, ln = int(rec["offset"]), int(rec["length"])
                idx_c = np.minimum(kc_v[i] + step_offs, ln - 1)
                idx_f = np.minimum(kf_v[i] + step_offs, ln - 1)
                cc[i] = torch.from_numpy(np.array(mm_cache[pf][off + idx_c], dtype=np.float16, copy=True))
                cf[i] = torch.from_numpy(np.array(mm_cache[pf][off + idx_f], dtype=np.float16, copy=True))
                vep[i] = int(rec["ep_id"])
                vtid[i] = int(vt2id[str(rec["task"])])
            mm_cache.clear()
            if share_memory:
                cc.share_memory_()
                cf.share_memory_()
            self.val_packs[bm] = {
                "clip_curr": cc,
                "clip_fut": cf,
                "ep_ids": vep,
                "task_ids": vtid,
            }

        dt = max(time.monotonic() - t0, 1e-6)
        print(
            f"[D2DataPool] Ready in {dt:.1f}s ({total_gb/dt:.2f} GB/s) | "
            f"chain={len(self.bm_meta['chain']['gids']):,} eps ({len(self.bm_meta['chain']['unique_tasks'])} tasks) | "
            f"combo={len(self.bm_meta['combination']['gids']):,} eps ({len(self.bm_meta['combination']['unique_tasks'])} tasks)",
            flush=True,
        )

    def _gather_clips(
        self,
        offs: np.ndarray,
        lens: np.ndarray,
        starts: np.ndarray,
    ) -> torch.Tensor:
        step = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)[None, :]
        safe = np.minimum(starts[:, None] + step, np.maximum(lens - 1, 0)[:, None])
        flat_idx = torch.from_numpy((offs[:, None] + safe).reshape(-1)).to(
            device=self.storage_device, non_blocking=(self.storage_device.type == "cuda")
        )
        return self.feats[flat_idx].reshape(
            len(offs), CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM
        )

    def sample_global_batch_spec(
        self,
        sampling: str,
        rng: np.random.Generator,
        *,
        chain_clips: int = CHAIN_CLIPS_PER_BATCH,
        combo_clips: int = COMBO_CLIPS_PER_BATCH,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sample global batch arrays `(offs, lens, k_curr, k_fut, k_neg, gids, tids)` (len=256)."""
        assert sampling in ("random", "task_stratified"), f"Unsupported sampling={sampling!r}"
        parts_off, parts_len, parts_gid, parts_tid = [], [], [], []

        if sampling == "random":
            for bm, n_c in (("chain", chain_clips), ("combination", combo_clips)):
                m = self.bm_meta[bm]
                sel = rng.choice(len(m["gids"]), size=int(n_c), replace=False)
                parts_off.append(m["offs"][sel])
                parts_len.append(m["lens"][sel])
                parts_gid.append(m["gids"][sel])
                parts_tid.append(m["tids"][sel])
        else:
            # E41 Task-Stratified Sampling: 11 Chain tasks x 16 + 5 Combo tasks x 16 = 256
            assert chain_clips % CLIPS_PER_TASK == 0 and combo_clips % CLIPS_PER_TASK == 0
            bm_tasks = (
                ("chain", chain_clips // CLIPS_PER_TASK),
                ("combination", combo_clips // CLIPS_PER_TASK),
            )
            for bm, n_t in bm_tasks:
                m = self.bm_meta[bm]
                chosen_ti = rng.choice(
                    len(m["unique_tasks"]), size=int(n_t), replace=False, p=m["task_probs"]
                )
                chosen_tids = m["unique_tasks"][chosen_ti]
                s_parts: List[np.ndarray] = []
                for tid in chosen_tids.tolist():
                    pool = m["task_to_samples"][int(tid)]
                    n_pool = len(pool)
                    if n_pool >= CLIPS_PER_TASK:
                        sel = rng.choice(pool, size=CLIPS_PER_TASK, replace=False)
                    else:
                        # Balanced allocation across distinct episodes (e.g., 8+8 for train_cov2)
                        q, r = divmod(CLIPS_PER_TASK, n_pool)
                        perm = rng.permutation(pool)
                        reps = np.concatenate([np.tile(perm, q), perm[:r]])
                        rng.shuffle(reps)
                        sel = reps
                    s_parts.append(sel.astype(np.int64))
                s_idx = np.concatenate(s_parts, axis=0)
                parts_off.append(m["offs"][s_idx])
                parts_len.append(m["lens"][s_idx])
                parts_gid.append(m["gids"][s_idx])
                parts_tid.append(m["tids"][s_idx])

        offs = np.concatenate(parts_off, axis=0)
        lens = np.concatenate(parts_len, axis=0)
        gids = np.concatenate(parts_gid, axis=0)
        tids = np.concatenate(parts_tid, axis=0)

        # Permute order so DDP rank shards get balanced mix across benchmarks & tasks
        perm = rng.permutation(len(offs))
        offs, lens, gids, tids = offs[perm], lens[perm], gids[perm], tids[perm]
        kc, kf, kn = _sample_s4_triplets(lens, rng)
        return offs, lens, kc, kf, kn, gids, tids

    def gather_rank_batch(
        self,
        sampling: str,
        rng: np.random.Generator,
        *,
        rank: int = 0,
        world_size: int = 1,
        chain_clips: int = CHAIN_CLIPS_PER_BATCH,
        combo_clips: int = COMBO_CLIPS_PER_BATCH,
    ) -> Dict[str, torch.Tensor]:
        """Deterministically sample the exact global batch on all ranks, then gather only this rank's slice."""
        offs, lens, kc, kf, kn, gids, tids = self.sample_global_batch_spec(
            sampling, rng, chain_clips=chain_clips, combo_clips=combo_clips
        )
        B_g = len(offs)
        assert B_g % world_size == 0
        per_r = B_g // world_size
        lo = rank * per_r
        hi = lo + per_r

        cc = self._gather_clips(offs[lo:hi], lens[lo:hi], kc[lo:hi])
        cf = self._gather_clips(offs[lo:hi], lens[lo:hi], kf[lo:hi])
        cn = self._gather_clips(offs[lo:hi], lens[lo:hi], kn[lo:hi])
        return {
            "clip_curr": cc,
            "clip_fut": cf,
            "clip_neg": cn,
            "ep_ids": torch.from_numpy(gids[lo:hi]),
            "task_ids_diag": torch.from_numpy(tids[lo:hi]),
        }
