"""D8 GPU-Resident Variable-Duration Segment Data Pool for Pretraining & Validation.

Loads all 20,085 unlabeled LIBERO-Gen train episodes (`chain` 13,995 + `combination` 6,090) into
GPU VRAM (`--gpu-resident`, ~53.7 GB FP16) or CPU RAM, paired with frozen purely-visual variable-duration
segment spans from `FrozenSegmentLookup` (`d42_mid_cap12_all.npz`).

Strict guarantees:
  - Identical `B = 256` random episode sampling (`176` distinct Chain + `80` distinct Combo).
  - Every sampled training unit is a COMPLETE precomputed variable-duration behavior segment `[a, b)`
    with `b < ep_len` (so fixed-16 `clip_fut = [b, b+1, b+2, b+3]` is strictly disjoint & strictly
    after segment end -> ZERO future leakage!).
  - Exact boolean `pad_curr: (B, L_batch)` mask (`True` = padded frame, padded frames zero-filled).
  - Held-out `val_packs` drawn strictly from `val` episodes (zero train overlap, zero test episodes).
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    CHAIN_CLIPS_PER_BATCH,
    CHUNK_FRAMES_S4,
    COMBO_CLIPS_PER_BATCH,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
)
from exp_d.d8.segmenters import FrozenSegmentLookup


class D8VariableSegmentDataPool:
    """Resident pool of unlabeled LIBERO-Gen videos + frozen variable-duration segment spans."""

    def __init__(
        self,
        *,
        seg_cache_path: Path,
        p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
        s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
        val_clips_per_bm: int = 512,
        val_seed: int = 42123,
        storage_device: str = "cpu",
    ):
        self.p4x4_cache_dir = Path(p4x4_cache_dir)
        self.benchmarks = ("chain", "combination")
        self.storage_device = torch.device(storage_device)
        t0 = time.monotonic()

        self.seg_lookup = FrozenSegmentLookup(seg_cache_path)
        self.max_seg_frames = int(self.seg_lookup.max_seg_len_s4)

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
            f"[D8DataPool] Loading {len(ordered):,} train eps "
            f"({total_frames:,} s4-frames, {total_gb:.2f} GB FP16) into {self.storage_device} "
            f"| seg_cache={seg_cache_path.name} (max_seg_s4={self.max_seg_frames})...",
            flush=True,
        )

        self.feats = torch.empty(
            (total_frames, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM),
            dtype=torch.float16,
            device=self.storage_device,
        )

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

        # Build compact flat segment tables per benchmark for O(1) vectorized batch sampling
        self.bm_meta: Dict[str, Dict[str, Any]] = {}
        task_base = {"chain": 0, "combination": 1000}
        for bm in self.benchmarks:
            gids = sorted(train_gids_by_bm[bm])
            offs = np.array([loc[g][0] for g in gids], dtype=np.int64)
            lens = np.array([loc[g][1] for g in gids], dtype=np.int64)
            task_names = sorted({str(train_recs[g]["task"]) for g in gids})
            t2id = {t: task_base[bm] + i for i, t in enumerate(task_names)}
            tids = np.array([t2id[str(train_recs[g]["task"])] for g in gids], dtype=np.int64)

            # Collect valid pretraining segments (b < ln so fixed-16 future exists strictly after segment end)
            seg_offs = np.empty(len(gids), dtype=np.int64)
            seg_cnts = np.empty(len(gids), dtype=np.int32)
            all_st: List[int] = []
            all_en: List[int] = []
            for i, g in enumerate(gids):
                ln = int(lens[i])
                st_a, en_a = self.seg_lookup.get_arrays(g)
                assert int(en_a[-1]) == ln, f"Segment cache len mismatch gid={g}: {en_a[-1]} != {ln}"
                valid_m = en_a < ln
                if not valid_m.any():
                    # Fallback if episode had only 1 segment: split at half so future exists
                    mid = max(1, ln - CHUNK_FRAMES_S4)
                    st_v = np.array([0], dtype=np.int16)
                    en_v = np.array([mid], dtype=np.int16)
                else:
                    st_v = st_a[valid_m]
                    en_v = en_a[valid_m]
                seg_offs[i] = len(all_st)
                seg_cnts[i] = len(st_v)
                all_st.extend(st_v.tolist())
                all_en.extend(en_v.tolist())

            self.bm_meta[bm] = {
                "gids": np.array(gids, dtype=np.int64),
                "offs": offs,
                "lens": lens,
                "tids": tids,
                "seg_offs": seg_offs,
                "seg_cnts": seg_cnts,
                "seg_starts": np.asarray(all_st, dtype=np.int64),
                "seg_ends": np.asarray(all_en, dtype=np.int64),
            }

        # Build held-out variable-duration validation packs (strictly Val ONLY, zero train/test overlap)
        self.val_packs: Dict[str, Dict[str, torch.Tensor]] = {}
        vrng = np.random.default_rng(val_seed)
        L_v = self.max_seg_frames
        for bm in self.benchmarks:
            vrecs = sorted(val_recs_by_bm[bm], key=lambda r: int(r["ep_id"]))
            assert not (set(int(r["ep_id"]) for r in vrecs) & set(train_recs.keys()))
            chosen_idx = vrng.choice(
                len(vrecs), size=min(int(val_clips_per_bm), len(vrecs)), replace=False
            )
            chosen = [vrecs[i] for i in sorted(chosen_idx.tolist())]
            v_task_names = sorted({str(r["task"]) for r in chosen})
            vt2id = {t: task_base[bm] + 5000 + i for i, t in enumerate(v_task_names)}
            N_v = len(chosen)

            cc = torch.zeros((N_v, L_v, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
            pc = torch.ones((N_v, L_v), dtype=torch.bool)
            cf = torch.empty((N_v, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
            slens = torch.empty((N_v,), dtype=torch.long)
            vep = torch.empty((N_v,), dtype=torch.long)
            vtid = torch.empty((N_v,), dtype=torch.long)

            mm_cache: Dict[str, np.ndarray] = {}
            step4 = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)
            for i, rec in enumerate(chosen):
                g = int(rec["ep_id"])
                pf = rec["patches_file"]
                if pf not in mm_cache:
                    mm_cache[pf] = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
                off, ln = int(rec["offset"]), int(rec["length"])
                st_a, en_a = self.seg_lookup.get_arrays(g)
                vm = en_a < ln
                valid_ids = np.flatnonzero(vm)
                pick = int(valid_ids[vrng.integers(0, len(valid_ids))]) if len(valid_ids) > 0 else 0
                a = int(st_a[pick])
                b = int(en_a[pick]) if len(valid_ids) > 0 else max(1, ln - CHUNK_FRAMES_S4)
                sl = b - a
                assert 1 <= sl <= L_v
                cc[i, :sl] = torch.from_numpy(np.array(mm_cache[pf][off + a : off + b], dtype=np.float16, copy=True))
                pc[i, :sl] = False
                idx_f = np.minimum(b + step4, ln - 1)
                cf[i] = torch.from_numpy(np.array(mm_cache[pf][off + idx_f], dtype=np.float16, copy=True))
                slens[i] = sl
                vep[i] = g
                vtid[i] = int(vt2id[str(rec["task"])])
            mm_cache.clear()
            self.val_packs[bm] = {
                "clip_curr": cc,
                "pad_curr": pc,
                "clip_fut": cf,
                "seg_lens": slens,
                "ep_ids": vep,
                "task_ids": vtid,
            }

        dt = max(time.monotonic() - t0, 1e-6)
        c_lens = self.bm_meta["chain"]["seg_ends"] - self.bm_meta["chain"]["seg_starts"]
        k_lens = self.bm_meta["combination"]["seg_ends"] - self.bm_meta["combination"]["seg_starts"]
        print(
            f"[D8DataPool] Ready in {dt:.1f}s ({total_gb/dt:.2f} GB/s) | "
            f"chain={len(self.bm_meta['chain']['gids']):,} eps (mean_seg={c_lens.mean():.2f} s4) | "
            f"combo={len(self.bm_meta['combination']['gids']):,} eps (mean_seg={k_lens.mean():.2f} s4)",
            flush=True,
        )

    def _gather_var_clips(
        self,
        offs: np.ndarray,
        starts: np.ndarray,
        ends: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather padded variable-length clips `(B, L_batch, 2, 16, 768)` + bool `pad_mask (B, L_batch)`."""
        B = len(offs)
        slens = (ends - starts).astype(np.int64)
        L_batch = int(slens.max())
        pos = np.arange(L_batch, dtype=np.int64)[None, :]  # (1, L_batch)
        pad_np = pos >= slens[:, None]                      # (B, L_batch)
        safe_pos = np.minimum(pos, (slens - 1)[:, None])
        flat_idx = torch.from_numpy((offs[:, None] + starts[:, None] + safe_pos).reshape(-1)).to(
            device=self.storage_device, non_blocking=(self.storage_device.type == "cuda")
        )
        clips = self.feats[flat_idx].reshape(B, L_batch, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM)
        pad_t = torch.from_numpy(pad_np).to(
            device=self.storage_device, non_blocking=(self.storage_device.type == "cuda")
        )
        clips = clips.masked_fill(pad_t[:, :, None, None, None], 0.0)
        return clips, pad_t, torch.from_numpy(slens)

    def _gather_fixed4(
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

    def gather_batch(
        self,
        rng: np.random.Generator,
        *,
        chain_clips: int = CHAIN_CLIPS_PER_BATCH,
        combo_clips: int = COMBO_CLIPS_PER_BATCH,
    ) -> Dict[str, torch.Tensor]:
        """Sample B=256 (176 Chain + 80 Combo) complete variable-duration segments + fixed-16 futures."""
        parts_off, parts_len, parts_gid, parts_tid = [], [], [], []
        parts_sa, parts_sb, parts_neg = [], [], []

        for bm, n_c in (("chain", chain_clips), ("combination", combo_clips)):
            m = self.bm_meta[bm]
            sel = rng.choice(len(m["gids"]), size=int(n_c), replace=False)
            offs_s = m["offs"][sel]
            lens_s = m["lens"][sel]
            gids_s = m["gids"][sel]
            tids_s = m["tids"][sel]

            s_offs = m["seg_offs"][sel]
            s_cnts = m["seg_cnts"][sel]
            local_pick = (rng.random(len(sel)) * s_cnts).astype(np.int64)
            seg_flat = s_offs + local_pick
            sa = m["seg_starts"][seg_flat]
            sb = m["seg_ends"][seg_flat]

            # Same-episode distant negative clip (at least 4 s4-frames away from [sa, sb))
            max_any = np.maximum(lens_s - CHUNK_FRAMES_S4, 0)
            k_neg = (rng.random(len(sel)) * (max_any + 1)).astype(np.int64)
            # Check overlap with [sa, sb)
            overlaps = (k_neg < sb) & ((k_neg + CHUNK_FRAMES_S4) > sa)
            if overlaps.any():
                # Shift to distant half of episode
                alt = (sb + np.maximum(lens_s // 2, CHUNK_FRAMES_S4)) % np.maximum(max_any + 1, 1)
                k_neg = np.where(overlaps, alt, k_neg)

            parts_off.append(offs_s)
            parts_len.append(lens_s)
            parts_gid.append(gids_s)
            parts_tid.append(tids_s)
            parts_sa.append(sa)
            parts_sb.append(sb)
            parts_neg.append(k_neg)

        offs = np.concatenate(parts_off, axis=0)
        lens = np.concatenate(parts_len, axis=0)
        gids = np.concatenate(parts_gid, axis=0)
        tids = np.concatenate(parts_tid, axis=0)
        sa = np.concatenate(parts_sa, axis=0)
        sb = np.concatenate(parts_sb, axis=0)
        k_neg = np.concatenate(parts_neg, axis=0)

        perm = rng.permutation(len(offs))
        offs, lens, gids, tids = offs[perm], lens[perm], gids[perm], tids[perm]
        sa, sb, k_neg = sa[perm], sb[perm], k_neg[perm]

        cc, pad_c, seg_lens = self._gather_var_clips(offs, sa, sb)
        # Strict fixed-16 future immediately after segment end (`sb` == exclusive end of segment)
        cf = self._gather_fixed4(offs, lens, sb)
        cn = self._gather_fixed4(offs, lens, k_neg)

        return {
            "clip_curr": cc,
            "pad_curr": pad_c,
            "clip_fut": cf,
            "clip_neg": cn,
            "seg_lens": seg_lens,
            "ep_ids": torch.from_numpy(gids),
            "task_ids_diag": torch.from_numpy(tids),
        }
