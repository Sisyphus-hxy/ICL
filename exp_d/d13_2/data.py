"""D13.2 Mixed-Batch Multi-Source Data Pool (LIBERO Goal Chain 88 + Combination 40 + DROID 128 = 256).

Key invariants:
  1. Reuses exact D13 LIBERO + DROID 30K train/val/test splits (`train_ids_sha256=1588bc2220ec70ed`,
     `val_ids_sha256=82b544e3cd49bbab`, `test_ids_sha256=38de3b75ca477d34`), 0.80s behavior windows
     (LIBERO 20Hz stride=4, DROID 15Hz stride=3 -> 5.0Hz, 4 frames = 0.80s, 1.25Hz chunks).
  2. Every single global batch (`B = 256`) from step 1 mixes:
       - 88 LIBERO Goal Chain clips  (`domain_id = 0`, `source_id = 0`)
       - 40 LIBERO Combination clips (`domain_id = 0`, `source_id = 1`)
       - 128 DROID clips from 128 DISTINCT physical trajectories (`domain_id = 1`, `source_id = 2`)
  3. Interleaves LIBERO and DROID after shuffling each half (`[L0, D0, L1, D1, ...]`) so
     `compute_lam_loss(..., n_rev=48)` reverses an exact 24 LIBERO + 24 DROID mix every step,
     and multi-GPU DDP splits each sub-source evenly across ranks.
  4. Strict deterministic slab rotation on DROID: rotates strictly at `slab_refresh_steps`
     (independent of disk thread jitter!) and supports full state checkpointing/resume so all
     5 arms (`LAM`, `A`, `B`, `C`, `D`) see the BIT-FOR-BIT identical batch sequence at steps 4K..32K.
  5. Strict zero same-trajectory leakage: DROID physical episode IDs share `DROID_EP_ID_BASE + phys_id`
     across both exterior camera views, and every batch draws 128 distinct physical trajectories.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from exp_d.d13 import D13_AUDIT_DIR, LIBERO_P4X4_CACHE_DIR, LIBERO_S4_CACHE_DIR
from exp_d.d13.data import (
    DroidP4x4Index,
    DroidTrainBank,
    LiberoTrainBank,
    _sample_strided_triplets,
    build_droid_val_packs,
)

from . import (
    CHUNK_FRAMES_S4,
    DINO_DIM,
    DOMAIN_DROID,
    DOMAIN_LIBERO,
    DROID_EP_ID_BASE,
    MIXED_CHAIN_PER_BATCH,
    MIXED_COMBO_PER_BATCH,
    MIXED_DROID_PER_BATCH,
    MIXED_LIBERO_PER_BATCH,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    PRETRAIN_BATCH_SIZE,
    SOURCE_DROID,
    SOURCE_LIBERO_CHAIN,
    SOURCE_LIBERO_COMBO,
)


class DeterministicDroidTrainBank(DroidTrainBank):
    """DroidTrainBank with strictly deterministic step-locked slab rotation and HDD-friendly direct reads."""

    def close(self) -> None:
        self._closing = True
        super().close()

    def _fill_records_into_tensor(
        self,
        recs: List[Any],
        buf: torch.Tensor,
        rec_loc_out: Dict[Tuple[str, int], Tuple[int, int]],
    ) -> int:
        """HDD-optimized direct seek+read into `buf` (avoids mmap 4KB fault & kernel readahead bloat)."""
        if not recs:
            return 0
        if recs[0].cam_files is None:
            return super()._fill_records_into_tensor(recs, buf, rec_loc_out)

        from collections import defaultdict
        from exp_d.d13.data import _fadvise_dontneed, _open_array_memmap

        cur = 0
        rec_slots: List[Tuple[Any, int]] = []
        for r in recs:
            rec_loc_out[(r.patches_file, r.offset)] = (cur, r.length)
            rec_slots.append((r, cur))
            cur += r.length
        total_frames = cur
        assert total_frames <= buf.shape[0]

        row_elems = NUM_PATCHES_4X4 * DINO_DIM
        row_bytes = row_elems * 2  # float16

        for c_idx in range(self.num_stored_cams):
            if getattr(self, "_closing", False):
                return total_frames
            by_file: Dict[str, List[Tuple[int, int, int]]] = defaultdict(list)
            for r, dst_off in rec_slots:
                by_file[r.cam_files[c_idx]].append((r.cam_offsets[c_idx], r.length, dst_off))

            for pf in sorted(by_file.keys()):
                if getattr(self, "_closing", False):
                    return total_frames
                pp = self.index.cache_dir / pf
                # Inspect exact numpy header byte offset cleanly once per shard
                mm = _open_array_memmap(pp)
                hdr_off = int(getattr(mm, "offset", 128))
                del mm

                items = sorted(by_file[pf], key=lambda x: x[0])
                with open(pp, "rb", buffering=0) as f:
                    i = 0
                    while i < len(items):
                        if getattr(self, "_closing", False):
                            return total_frames
                        s0, l0, d0 = items[i]
                        run_start = s0
                        run_end = s0 + l0
                        run = [(s0, l0, d0)]
                        i += 1
                        while i < len(items):
                            sn, ln, dn = items[i]
                            # Coalesce only tiny gaps (<=16 frames = 0.39 MB) so we never over-read unused eps
                            if (sn - run_end) <= 16 and (sn + ln - run_start) <= 4096:
                                run_end = max(run_end, sn + ln)
                                run.append((sn, ln, dn))
                                i += 1
                            else:
                                break
                        n_read = run_end - run_start
                        f.seek(hdr_off + run_start * row_bytes)
                        raw = f.read(n_read * row_bytes)
                        arr = np.frombuffer(raw, dtype=np.float16).reshape(n_read, NUM_PATCHES_4X4, DINO_DIM)
                        for sr, lr, dr in run:
                            rel = sr - run_start
                            buf[dr : dr + lr, c_idx].copy_(torch.from_numpy(arr[rel : rel + lr].copy()))
                # Intentionally keep recently-read DROID shards in reclaimable OS page cache
                # so concurrent D13.2 variants reading the same deterministic slab share HDD I/O!
        return total_frames

    def _maybe_rotate_slab(self) -> None:
        if self.storage != "slab":
            return
        self._slab_steps_used += 1
        # Strictly wait at exact refresh cadence so slab contents depend ONLY on step count & seed!
        if self._slab_steps_used >= self._slab_refresh_steps and self._next_slab_fut is not None:
            nxt = self._next_slab_fut.result()
            self._slab_steps_used = 0
            assert self._slab_ex is not None
            if self.slab_device == "cuda":
                assert self._gpu_slab is not None and self._cpu_staging is not None
                torch.cuda.synchronize(self.device)
                n_f = int(nxt["n_frames"])
                self._gpu_slab[:n_f].copy_(self._cpu_staging[:n_f], non_blocking=False)
                nxt["feats"] = self._gpu_slab[:n_f]
                self._active_slab = nxt
                self._next_slab_fut = self._slab_ex.submit(self._load_next_slab_sync, self._cpu_staging)
            else:
                self._active_slab = nxt
                self._next_slab_fut = self._slab_ex.submit(self._load_next_slab_sync, None)

    def get_slab_state(self) -> Dict[str, Any]:
        return {
            "slab_steps_used": int(self._slab_steps_used),
            "block_cursor": int(self._block_cursor),
            "num_rotations": int(getattr(self, "_num_rotations", 0)),
        }

    def fast_forward_rotations(self, n_steps: int) -> None:
        """Advance slab rotation counter deterministically to match resume step when needed."""
        if self.storage != "slab" or n_steps <= 0:
            return
        n_rot = int(n_steps) // self._slab_refresh_steps
        rem = int(n_steps) % self._slab_refresh_steps
        if n_rot > 0:
            assert self._slab_ex is not None
            # In __init__, Slab 0 is active and _next_slab_fut is prefetching Slab 1.
            slab1 = self._next_slab_fut.result() if self._next_slab_fut is not None else None
            if n_rot == 1 and slab1 is not None:
                if self.slab_device == "cuda":
                    assert self._gpu_slab is not None and self._cpu_staging is not None
                    torch.cuda.synchronize(self.device)
                    n_f = int(slab1["n_frames"])
                    self._gpu_slab[:n_f].copy_(self._cpu_staging[:n_f], non_blocking=False)
                    slab1["feats"] = self._gpu_slab[:n_f]
                    self._active_slab = slab1
                    self._next_slab_fut = self._slab_ex.submit(self._load_next_slab_sync, self._cpu_staging)
                else:
                    self._active_slab = slab1
                    self._next_slab_fut = self._slab_ex.submit(self._load_next_slab_sync, None)
            else:
                # Cursor is at start of Slab 2 (if slab1 ran) or Slab 1 (if not).
                skips = (n_rot - 2) if slab1 is not None else (n_rot - 1)
                for _ in range(max(0, skips)):
                    self._advance_block_cursor_dry()
                if self.slab_device == "cuda":
                    assert self._gpu_slab is not None and self._cpu_staging is not None
                    meta = self._load_next_slab_sync(into_buf=self._cpu_staging)
                    n_f = int(meta["n_frames"])
                    self._gpu_slab[:n_f].copy_(self._cpu_staging[:n_f], non_blocking=False)
                    meta["feats"] = self._gpu_slab[:n_f]
                    self._active_slab = meta
                    self._next_slab_fut = self._slab_ex.submit(self._load_next_slab_sync, self._cpu_staging)
                else:
                    self._active_slab = self._load_next_slab_sync(into_buf=None)
                    self._next_slab_fut = self._slab_ex.submit(self._load_next_slab_sync, None)
        self._slab_steps_used = rem

    def _advance_block_cursor_dry(self) -> None:
        """Advance `_block_cursor` and `_slab_rng` identically to `_load_next_slab_sync` with zero disk I/O."""
        max_frames = int(self._slab_max_frames)
        chosen_n = 0
        frame_budget = 0
        with self._slab_lock:
            n_blocks = len(self._macro_blocks)
            blocks_taken = 0
            while blocks_taken < n_blocks:
                if self._block_cursor >= n_blocks:
                    self._slab_rng.shuffle(self._macro_blocks)
                    self._block_cursor = 0
                blk = self._macro_blocks[self._block_cursor]
                blk_frames = sum(r.length for pid in blk for r in self.phys_groups[pid])
                if chosen_n > 0 and (frame_budget + blk_frames > max_frames):
                    break
                self._block_cursor += 1
                blocks_taken += 1
                if frame_budget + blk_frames <= max_frames:
                    chosen_n += len(blk)
                    frame_budget += blk_frames
                else:
                    for pid in blk:
                        pf_n = sum(r.length for r in self.phys_groups[pid])
                        if chosen_n > 0 and (frame_budget + pf_n > max_frames):
                            break
                        chosen_n += 1
                        frame_budget += pf_n
                    break
                if chosen_n >= self.num_physical_eps:
                    break


class MixedBatchDataPool:
    """Unified LIBERO + DROID 30K Mixed-Batch Pool (`88 Chain + 40 Combo + 128 DROID = 256`)."""

    def __init__(
        self,
        *,
        libero_p4x4_dir: Path = LIBERO_P4X4_CACHE_DIR,
        libero_s4_dir: Path = LIBERO_S4_CACHE_DIR,
        droid_cache_dir: Optional[Path] = None,
        libero_storage: str = "auto",
        droid_storage: str = "auto",
        device: torch.device = torch.device("cpu"),
        droid_slab_gb: float = 14.0,
        droid_slab_refresh_steps: int = 256,
        droid_slab_device: str = "auto",
        droid_slab_seed: int = 13100,
        droid_max_train_eps: Optional[int] = 30_000,
        val_clips_per_split: int = 512,
        verify_d13_split_sha: bool = True,
    ):
        self.device = device
        # Keep LIBERO (53.7 GB) warm in OS page cache across all 5 variant runs!
        import exp_d.d13.data as _d13_data_mod
        _orig_fadvise = _d13_data_mod._fadvise_dontneed
        _d13_data_mod._fadvise_dontneed = lambda _p: None
        try:
            self.libero = LiberoTrainBank(
                p4x4_cache_dir=libero_p4x4_dir,
                s4_cache_dir=libero_s4_dir,
                storage=libero_storage,
                device=device,
                val_clips_per_bm=val_clips_per_split,
            )
        finally:
            _d13_data_mod._fadvise_dontneed = _orig_fadvise
        self.droid_index = DroidP4x4Index(
            droid_cache_dir,
            max_train_phys_eps=droid_max_train_eps,
        )

        # Verify exact bit-for-bit match with D13's DROID 30K split manifest when full 30K is loaded
        if verify_d13_split_sha and droid_max_train_eps == 30_000:
            d13_mf = D13_AUDIT_DIR / "droid30k_split_manifest.json"
            if d13_mf.is_file():
                ref = json.loads(d13_mf.read_text()).get("split_sha256", {})
                for sp in ("train", "val", "test"):
                    got = self.droid_index.split_stats(sp).get("phys_ids_sha256")
                    exp = ref.get(sp)
                    if exp and got != exp:
                        raise RuntimeError(
                            f"DROID split SHA mismatch on {sp}: got {got}, expected D13 {exp}!"
                        )

        self.droid = DeterministicDroidTrainBank(
            self.droid_index,
            storage=droid_storage,
            device=device,
            slab_gb=droid_slab_gb,
            slab_refresh_steps=droid_slab_refresh_steps,
            slab_device=droid_slab_device,
            slab_seed=droid_slab_seed,
        )

        # Validation packs: reuse exact D13 prepacked DROID val pack if 512 clips
        self.val_packs: Dict[str, Dict[str, torch.Tensor]] = {}
        self.val_packs.update(self.libero.val_packs)
        prepacked_droid_val = D13_AUDIT_DIR / "droid_val_packs.pt"
        if prepacked_droid_val.is_file() and int(val_clips_per_split) == 512:
            self.val_packs.update(torch.load(prepacked_droid_val, map_location="cpu", weights_only=False))
        else:
            self.val_packs.update(build_droid_val_packs(self.droid_index, max_clips=val_clips_per_split))

        self.n_libero_chunks = self.libero.num_chunks_total
        self.n_droid_chunks = int(self.droid_index.split_stats("train")["num_physical_chunks_0p8s"])

    def sample_mixed_batch(
        self,
        rng: np.random.Generator,
        *,
        chain_clips: int = MIXED_CHAIN_PER_BATCH,
        combo_clips: int = MIXED_COMBO_PER_BATCH,
        droid_clips: int = MIXED_DROID_PER_BATCH,
        rank: int = 0,
        world_size: int = 1,
    ) -> Dict[str, Any]:
        """Sample ONE global mixed batch `(chain_clips + combo_clips) LIBERO + droid_clips DROID`.

        Multi-GPU DDP safe:
          - Splits Chain, Combo, and DROID evenly across ranks (`assert % world_size == 0`).
          - Interleaves LIBERO and DROID `[L0, D0, L1, D1, ...]` inside every rank so
            `clip_curr[:48]` in LAM temporal reversal ALWAYS has exact 50/50 LIBERO/DROID!
        """
        n_lib = int(chain_clips) + int(combo_clips)
        n_dro = int(droid_clips)
        assert n_lib == n_dro, f"Expected 1:1 LIBERO:DROID mix, got {n_lib}:{n_dro}"
        assert chain_clips % world_size == 0 and combo_clips % world_size == 0 and droid_clips % world_size == 0, (
            f"Sub-batch sizes ({chain_clips}, {combo_clips}, {droid_clips}) must be divisible by world_size={world_size}"
        )

        # 1. Sample LIBERO (88 Chain + 40 Combo) with exact source tracking
        lib_off_l, lib_len_l, lib_gid_l, lib_tid_l, lib_src_l, lib_pf_l = [], [], [], [], [], []
        for bm, n_c, src_id in (
            ("chain", chain_clips, SOURCE_LIBERO_CHAIN),
            ("combination", combo_clips, SOURCE_LIBERO_COMBO),
        ):
            m = self.libero.bm_meta[bm]
            replace = len(m["gids"]) < int(n_c)
            sel = rng.choice(len(m["gids"]), size=int(n_c), replace=replace)
            np.add.at(m["draw_counts"], sel, 1)
            lib_off_l.append(m["offs"][sel])
            lib_len_l.append(m["lens"][sel])
            lib_gid_l.append(m["gids"][sel])
            lib_tid_l.append(m["tids"][sel])
            lib_src_l.append(np.full(int(n_c), src_id, dtype=np.int64))
            lib_pf_l.extend([m["pfiles"][int(i)] for i in sel.tolist()])

        # Shuffle within each sub-source then stratify cleanly across ranks
        # For world_size==1, just permute all 128 LIBERO clips; for world_size>1,
        # interleave sub-source chunks so every rank has exact (chain/ws, combo/ws).
        if world_size == 1:
            l_offs = np.concatenate(lib_off_l, axis=0)
            l_lens = np.concatenate(lib_len_l, axis=0)
            l_gids = np.concatenate(lib_gid_l, axis=0)
            l_tids = np.concatenate(lib_tid_l, axis=0)
            l_srcs = np.concatenate(lib_src_l, axis=0)
            l_pfs = lib_pf_l
            l_perm = rng.permutation(n_lib)
            l_offs, l_lens, l_gids, l_tids, l_srcs = (
                l_offs[l_perm], l_lens[l_perm], l_gids[l_perm], l_tids[l_perm], l_srcs[l_perm]
            )
            l_pfs = [l_pfs[int(i)] for i in l_perm.tolist()]
            kc_l, kf_l, kn_l = _sample_strided_triplets(l_lens, rng, frame_step=1)
            cc_l = self.libero._gather_clips(l_offs, l_lens, kc_l, l_pfs)
            cf_l = self.libero._gather_clips(l_offs, l_lens, kf_l, l_pfs)
            cn_l = self.libero._gather_clips(l_offs, l_lens, kn_l, l_pfs)
            ep_l = torch.from_numpy(l_gids)
            tid_l = torch.from_numpy(l_tids)
            src_l = torch.from_numpy(l_srcs)
        else:
            c_per = chain_clips // world_size
            k_per = combo_clips // world_size
            c_lo, c_hi = rank * c_per, (rank + 1) * c_per
            k_lo, k_hi = rank * k_per, (rank + 1) * k_per
            # Global triplets sampled on full 128 for RNG parity across ranks
            all_lens_l = np.concatenate(lib_len_l, axis=0)
            kc_all, kf_all, kn_all = _sample_strided_triplets(all_lens_l, rng, frame_step=1)
            r_offs = np.concatenate([lib_off_l[0][c_lo:c_hi], lib_off_l[1][k_lo:k_hi]], axis=0)
            r_lens = np.concatenate([lib_len_l[0][c_lo:c_hi], lib_len_l[1][k_lo:k_hi]], axis=0)
            r_gids = np.concatenate([lib_gid_l[0][c_lo:c_hi], lib_gid_l[1][k_lo:k_hi]], axis=0)
            r_tids = np.concatenate([lib_tid_l[0][c_lo:c_hi], lib_tid_l[1][k_lo:k_hi]], axis=0)
            r_srcs = np.concatenate([lib_src_l[0][c_lo:c_hi], lib_src_l[1][k_lo:k_hi]], axis=0)
            r_pfs = lib_pf_l[c_lo:c_hi] + lib_pf_l[chain_clips + k_lo : chain_clips + k_hi]
            r_kc = np.concatenate([kc_all[c_lo:c_hi], kc_all[chain_clips + k_lo : chain_clips + k_hi]], axis=0)
            r_kf = np.concatenate([kf_all[c_lo:c_hi], kf_all[chain_clips + k_lo : chain_clips + k_hi]], axis=0)
            r_kn = np.concatenate([kn_all[c_lo:c_hi], kn_all[chain_clips + k_lo : chain_clips + k_hi]], axis=0)
            p_r = rng.permutation(len(r_offs))
            r_offs, r_lens, r_gids, r_tids, r_srcs, r_kc, r_kf, r_kn = (
                r_offs[p_r], r_lens[p_r], r_gids[p_r], r_tids[p_r], r_srcs[p_r], r_kc[p_r], r_kf[p_r], r_kn[p_r]
            )
            r_pfs = [r_pfs[int(i)] for i in p_r.tolist()]
            cc_l = self.libero._gather_clips(r_offs, r_lens, r_kc, r_pfs)
            cf_l = self.libero._gather_clips(r_offs, r_lens, r_kf, r_pfs)
            cn_l = self.libero._gather_clips(r_offs, r_lens, r_kn, r_pfs)
            ep_l = torch.from_numpy(r_gids)
            tid_l = torch.from_numpy(r_tids)
            src_l = torch.from_numpy(r_srcs)

        # 2. Sample DROID (128 DISTINCT physical trajectories!)
        dro_b = self.droid.sample_batch(n_dro, rng, rank=rank, world_size=world_size)
        cc_d = dro_b["clip_curr"]
        cf_d = dro_b["clip_fut"]
        cn_d = dro_b["clip_neg"]
        ep_d = dro_b["ep_ids"]
        tid_d = dro_b["task_ids_diag"]
        src_d = torch.full_like(ep_d, SOURCE_DROID)

        # Ensure matching device before interleaving (prefer CUDA if either half is already GPU-resident)
        if cc_l.device == cc_d.device:
            target_dev = cc_l.device
        elif cc_l.device.type == "cuda":
            target_dev = cc_l.device
        elif cc_d.device.type == "cuda":
            target_dev = cc_d.device
        else:
            target_dev = torch.device("cpu")
        if cc_l.device != target_dev:
            cc_l = cc_l.to(target_dev, non_blocking=True)
            cf_l = cf_l.to(target_dev, non_blocking=True)
            cn_l = cn_l.to(target_dev, non_blocking=True)
        if cc_d.device != target_dev:
            cc_d = cc_d.to(target_dev, non_blocking=True)
            cf_d = cf_d.to(target_dev, non_blocking=True)
            cn_d = cn_d.to(target_dev, non_blocking=True)

        # 3. Deterministic exact 1:1 interleaving [L0, D0, L1, D1, ...]
        # Guarantees `clip_curr[:48]` in LAM reversal has exact 24 LIBERO + 24 DROID every step!
        half_r = int(cc_l.shape[0])
        assert int(cc_d.shape[0]) == half_r
        B_r = 2 * half_r

        cc = torch.empty((B_r, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=cc_l.dtype, device=target_dev)
        cf = torch.empty_like(cc)
        cn = torch.empty_like(cc)
        cc[0::2], cc[1::2] = cc_l, cc_d
        cf[0::2], cf[1::2] = cf_l, cf_d
        cn[0::2], cn[1::2] = cn_l, cn_d

        ep_ids = torch.empty((B_r,), dtype=torch.long)
        ep_ids[0::2], ep_ids[1::2] = ep_l, ep_d

        task_ids = torch.empty((B_r,), dtype=torch.long)
        task_ids[0::2], task_ids[1::2] = tid_l, tid_d

        domain_ids = torch.empty((B_r,), dtype=torch.long)
        domain_ids[0::2] = DOMAIN_LIBERO
        domain_ids[1::2] = DOMAIN_DROID

        source_ids = torch.empty((B_r,), dtype=torch.long)
        source_ids[0::2], source_ids[1::2] = src_l, src_d

        return {
            "clip_curr": cc,
            "clip_fut": cf,
            "clip_neg": cn,
            "ep_ids": ep_ids,
            "task_ids_diag": task_ids,
            "domain_ids": domain_ids,
            "source_ids": source_ids,
            "chain_clips": int(chain_clips),
            "combo_clips": int(combo_clips),
            "droid_clips": int(droid_clips),
        }

    def sample_single_domain_batch(
        self,
        domain: str,
        rng: np.random.Generator,
        *,
        batch_size: int = PRETRAIN_BATCH_SIZE,
    ) -> Dict[str, Any]:
        """Sample single-domain batch (used ONLY for Stage-1 per-domain target_y_rms calibration & grad audit)."""
        if domain == "libero":
            n_ch = int(round(batch_size * (MIXED_CHAIN_PER_BATCH / float(MIXED_LIBERO_PER_BATCH))))
            n_co = int(batch_size) - n_ch
            b = self.libero.sample_batch(rng, chain_clips=n_ch, combo_clips=n_co, rank=0, world_size=1)
            b["domain_ids"] = torch.full((batch_size,), DOMAIN_LIBERO, dtype=torch.long)
            return b
        if domain == "droid":
            b = self.droid.sample_batch(batch_size, rng, rank=0, world_size=1)
            b["domain_ids"] = torch.full((batch_size,), DOMAIN_DROID, dtype=torch.long)
            return b
        raise ValueError(f"Unknown domain={domain!r}")

    def build_mixed_val_pack(self, *, n_per_domain: int = 512) -> Dict[str, torch.Tensor]:
        """Build deterministic balanced mixed validation pack (`n_per_domain` LIBERO + `n_per_domain` DROID)."""
        ch = self.val_packs["libero_chain"]
        co = self.val_packs["libero_combination"]
        dr = self.val_packs["droid"]
        n_ch = min(n_per_domain // 2, int(ch["clip_curr"].shape[0]))
        n_co = min(n_per_domain - n_ch, int(co["clip_curr"].shape[0]))
        n_lib = n_ch + n_co
        n_dr = min(n_lib, int(dr["clip_curr"].shape[0]))
        n_use = min(n_lib, n_dr)

        # Interleave Chain & Combo in LIBERO half, then interleave LIBERO & DROID
        cc_l = torch.cat([ch["clip_curr"][:n_ch], co["clip_curr"][:n_co]], dim=0)[:n_use]
        cf_l = torch.cat([ch["clip_fut"][:n_ch], co["clip_fut"][:n_co]], dim=0)[:n_use]
        cn_l = torch.cat([ch["clip_neg"][:n_ch], co["clip_neg"][:n_co]], dim=0)[:n_use]
        ep_l = torch.cat([ch["ep_ids"][:n_ch], co["ep_ids"][:n_co]], dim=0)[:n_use]
        tid_l = torch.cat([ch["task_ids"][:n_ch], co["task_ids"][:n_co]], dim=0)[:n_use]
        src_l = torch.cat(
            [
                torch.full((n_ch,), SOURCE_LIBERO_CHAIN, dtype=torch.long),
                torch.full((n_co,), SOURCE_LIBERO_COMBO, dtype=torch.long),
            ],
            dim=0,
        )[:n_use]

        cc_d = dr["clip_curr"][:n_use]
        cf_d = dr["clip_fut"][:n_use]
        cn_d = dr["clip_neg"][:n_use]
        ep_d = dr["ep_ids"][:n_use]
        tid_d = dr["task_ids"][:n_use]
        src_d = torch.full((n_use,), SOURCE_DROID, dtype=torch.long)

        N_tot = 2 * n_use
        cc = torch.empty((N_tot, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=cc_l.dtype)
        cf = torch.empty_like(cc)
        cn = torch.empty_like(cc)
        cc[0::2], cc[1::2] = cc_l, cc_d
        cf[0::2], cf[1::2] = cf_l, cf_d
        cn[0::2], cn[1::2] = cn_l, cn_d

        ep_ids = torch.empty((N_tot,), dtype=torch.long)
        ep_ids[0::2], ep_ids[1::2] = ep_l, ep_d

        task_ids = torch.empty((N_tot,), dtype=torch.long)
        task_ids[0::2], task_ids[1::2] = tid_l, tid_d

        domain_ids = torch.empty((N_tot,), dtype=torch.long)
        domain_ids[0::2] = DOMAIN_LIBERO
        domain_ids[1::2] = DOMAIN_DROID

        source_ids = torch.empty((N_tot,), dtype=torch.long)
        source_ids[0::2], source_ids[1::2] = src_l, src_d

        return {
            "clip_curr": cc,
            "clip_fut": cf,
            "clip_neg": cn,
            "ep_ids": ep_ids,
            "task_ids": task_ids,
            "domain_ids": domain_ids,
            "source_ids": source_ids,
        }

    def close(self) -> None:
        self.libero.close()
        self.droid.close()
