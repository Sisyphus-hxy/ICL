"""D4.2 Shared-Memory Data Pool with Unsupervised Stage Pseudo-Labels & Same-BG Diff-Stage Mining.

Strictly wraps `D2P4x4DataPool` so the primary batch stream `(offs, lens, kc, kf, kn, gids, tids)`
is 100% BIT-IDENTICAL to D2 E38-B and D4.1-Full at every step (same `rng` consumption!).
Any auxiliary random sampling (e.g., same-episode different-pseudo-stage clip `k_bg_neg` for
Phase 2 `D4.2-LN`) uses a strictly separate `aux_rng`.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2.data import D2P4x4DataPool, _sample_s4_triplets

from . import (
    CHAIN_CLIPS_PER_BATCH,
    CHUNK_FRAMES_S4,
    COMBO_CLIPS_PER_BATCH,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    STAGE_PSEUDO_CACHE_PATH,
)


class StagePseudoLabelTable:
    """Fast compact lookup table for precomputed unsupervised stage pseudo-labels."""

    def __init__(self, cache_path: Path = STAGE_PSEUDO_CACHE_PATH):
        self.cache_path = Path(cache_path)
        if not self.cache_path.is_file():
            raise FileNotFoundError(
                f"Missing stage pseudo-label cache: {self.cache_path}. "
                "Run `python exp_d/d4_2/stage_boundaries.py` first."
            )
        d = np.load(self.cache_path, allow_pickle=False)
        self.ep_gids: np.ndarray = d["ep_gids"].astype(np.int64)
        self.ep_offs: np.ndarray = d["ep_offs"].astype(np.int64)
        self.ep_lens: np.ndarray = d["ep_lens"].astype(np.int32)
        self.ep_n_bnd: np.ndarray = d["ep_n_bnd"].astype(np.uint8)
        self.stage_id: np.ndarray = d["stage_id"].astype(np.uint8)
        self.k_stage_start: np.ndarray = d["k_stage_start"].astype(np.int16)
        self.stage_conf: np.ndarray = d["stage_conf"].astype(np.float32)

        max_gid = int(self.ep_gids.max()) + 1
        self.gid_to_off = np.full(max_gid, -1, dtype=np.int64)
        self.gid_to_len = np.zeros(max_gid, dtype=np.int32)
        self.gid_to_off[self.ep_gids] = self.ep_offs
        self.gid_to_len[self.ep_gids] = self.ep_lens

    def lookup_batch(
        self,
        gids: np.ndarray,
        k_curr: np.ndarray,
        *,
        min_conf: float = 0.0,
        max_horizon_s4: int = 999,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(k_stage_start, stage_conf, stage_id, stage_dt)` arrays of shape `(B,)`."""
        s_offs = self.gid_to_off[gids]
        if (s_offs < 0).any():
            bad = gids[s_offs < 0][:5].tolist()
            raise KeyError(f"Missing gids in stage pseudo-label table: {bad}")
        flat = s_offs + k_curr
        ks = self.k_stage_start[flat].astype(np.int64)
        sc = self.stage_conf[flat].astype(np.float32).copy()
        sid = self.stage_id[flat].astype(np.int64)
        hor = np.maximum(ks - k_curr, 0).astype(np.float32)
        if min_conf > 0.0:
            sc = np.where(sc >= float(min_conf), sc, 0.0)
        if max_horizon_s4 < 999:
            sc = np.where((hor >= 5.0) & (hor <= float(max_horizon_s4)), sc, 0.0)
        denom = float(min(max_horizon_s4, 24)) if max_horizon_s4 < 999 else 24.0
        dt = np.clip(hor / max(denom, 1.0), 0.0, 1.5).astype(np.float32)
        return ks, sc, sid, dt

    def sample_same_bg_diff_stage(
        self,
        gids: np.ndarray,
        lens: np.ndarray,
        k_curr: np.ndarray,
        aux_rng: np.random.Generator,
        *,
        min_gap_s4: int = CHUNK_FRAMES_S4,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For each sample `i`, pick a same-episode non-overlapping clip from a DIFFERENT pseudo-stage.

        Returns:
            k_bg_neg    : `(B,)` int64 start index of same-bg different-stage clip
            k_bg_neg_fut: `(B,)` int64 `min(k_bg_neg + 4, L - 1)` for E0 target compatibility filter
            bg_valid    : `(B,)` bool (`True` iff a different-stage non-overlapping clip exists)
        """
        B = len(gids)
        k_bg = np.zeros(B, dtype=np.int64)
        k_bg_fut = np.zeros(B, dtype=np.int64)
        valid = np.zeros(B, dtype=bool)

        s_offs = self.gid_to_off[gids]
        for i in range(B):
            ln = int(lens[i])
            max_curr = max(ln - CHUNK_FRAMES_S4 - 1, 0)
            if max_curr < min_gap_s4:
                continue
            off = int(s_offs[i])
            kc = int(k_curr[i])
            st_ep = self.stage_id[off : off + max_curr + 1]
            cur_st = int(st_ep[min(kc, max_curr)])
            ks = np.arange(max_curr + 1, dtype=np.int64)
            cand = ks[(st_ep != cur_st) & (np.abs(ks - kc) >= min_gap_s4)]
            if len(cand) > 0:
                pick = int(cand[aux_rng.integers(0, len(cand))])
                k_bg[i] = pick
                k_bg_fut[i] = min(pick + CHUNK_FRAMES_S4, max(ln - 1, 0))
                valid[i] = True
        return k_bg, k_bg_fut, valid


class D42DataPool(D2P4x4DataPool):
    """D2P4x4DataPool augmented with unsupervised stage-endpoint targets & same-bg diff-stage clips."""

    def __init__(
        self,
        *,
        p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
        s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
        stage_cache_path: Optional[Path] = STAGE_PSEUDO_CACHE_PATH,
        stage_min_conf: float = 0.0,
        stage_max_horizon_s4: int = 999,
        val_clips_per_bm: int = 512,
        val_seed: int = 42123,
        share_memory: bool = True,
        storage_device: str = "cpu",
    ):
        self.stage_min_conf = float(stage_min_conf)
        self.stage_max_horizon_s4 = int(stage_max_horizon_s4)
        super().__init__(
            p4x4_cache_dir=p4x4_cache_dir,
            s4_cache_dir=s4_cache_dir,
            val_clips_per_bm=val_clips_per_bm,
            val_seed=val_seed,
            share_memory=share_memory,
            storage_device=storage_device,
        )
        self.stage_table: Optional[StagePseudoLabelTable] = None
        if stage_cache_path is not None and Path(stage_cache_path).is_file():
            self.stage_table = StagePseudoLabelTable(Path(stage_cache_path))
            self._attach_val_stage_targets(
                p4x4_cache_dir=Path(p4x4_cache_dir),
                s4_cache_dir=Path(s4_cache_dir),
                val_clips_per_bm=val_clips_per_bm,
                val_seed=val_seed,
                share_memory=share_memory,
            )

    def _attach_val_stage_targets(
        self,
        *,
        p4x4_cache_dir: Path,
        s4_cache_dir: Path,
        val_clips_per_bm: int,
        val_seed: int,
        share_memory: bool,
    ) -> None:
        """Attach `clip_stage`, `stage_conf`, `stage_id` to `self.val_packs` aligned 1-to-1 with D2 val_packs."""
        assert self.stage_table is not None
        t0 = time.monotonic()
        vrng = np.random.default_rng(val_seed)
        step_offs = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)

        for bm in self.benchmarks:
            idx = P4x4ShardIndex(p4x4_cache_dir=p4x4_cache_dir, s4_cache_dir=s4_cache_dir, benchmark=bm)
            vrecs = sorted(
                [r for r in idx.records_by_gid.values() if r["split"] == "val" and int(r["length"]) >= CHUNK_FRAMES_S4 + 1],
                key=lambda r: int(r["ep_id"]),
            )
            chosen_idx = vrng.choice(len(vrecs), size=min(int(val_clips_per_bm), len(vrecs)), replace=False)
            chosen = [vrecs[i] for i in sorted(chosen_idx.tolist())]
            lens_v = np.array([int(r["length"]) for r in chosen], dtype=np.int64)
            kc_v, _, _ = _sample_s4_triplets(lens_v, vrng)
            gids_v = np.array([int(r["ep_id"]) for r in chosen], dtype=np.int64)

            # Verify 100% alignment with parent D2P4x4DataPool val_packs
            assert torch.equal(self.val_packs[bm]["ep_ids"], torch.from_numpy(gids_v)), (
                f"Val pack ep_ids mismatch in {bm}!"
            )

            ks_v, sc_v, sid_v, dt_v = self.stage_table.lookup_batch(
                gids_v, kc_v, min_conf=self.stage_min_conf, max_horizon_s4=self.stage_max_horizon_s4
            )
            N_v = len(chosen)
            cs = torch.empty_like(self.val_packs[bm]["clip_curr"])
            mm_cache: Dict[str, np.ndarray] = {}
            for i, rec in enumerate(chosen):
                pf = rec["patches_file"]
                if pf not in mm_cache:
                    mm_cache[pf] = np.load(p4x4_cache_dir / pf, mmap_mode="r")
                off, ln = int(rec["offset"]), int(rec["length"])
                idx_s = np.minimum(ks_v[i] + step_offs, ln - 1)
                cs[i] = torch.from_numpy(np.array(mm_cache[pf][off + idx_s], dtype=np.float16, copy=True))
            mm_cache.clear()
            if share_memory:
                cs.share_memory_()
            self.val_packs[bm]["clip_stage"] = cs
            self.val_packs[bm]["stage_conf"] = torch.from_numpy(sc_v)
            self.val_packs[bm]["stage_id"] = torch.from_numpy(sid_v)
            self.val_packs[bm]["stage_dt"] = torch.from_numpy(dt_v)

        print(f"[D42DataPool] Attached stage targets to val_packs in {time.monotonic()-t0:.1f}s", flush=True)

    def gather_rank_batch(
        self,
        sampling: str,
        rng: np.random.Generator,
        *,
        rank: int = 0,
        world_size: int = 1,
        chain_clips: int = CHAIN_CLIPS_PER_BATCH,
        combo_clips: int = COMBO_CLIPS_PER_BATCH,
        include_stage: bool = False,
        include_bg_neg: bool = False,
        aux_rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        """Sample exact same primary batch as D2/D4.1 (`rng` unchanged!), plus optional stage & bg_neg."""
        offs, lens, kc, kf, kn, gids, tids = self.sample_global_batch_spec(
            sampling, rng, chain_clips=chain_clips, combo_clips=combo_clips
        )
        B_g = len(offs)
        assert B_g % world_size == 0
        per_r = B_g // world_size
        lo = rank * per_r
        hi = lo + per_r

        offs_r, lens_r = offs[lo:hi], lens[lo:hi]
        kc_r, kf_r, kn_r = kc[lo:hi], kf[lo:hi], kn[lo:hi]
        gids_r, tids_r = gids[lo:hi], tids[lo:hi]

        out: Dict[str, torch.Tensor] = {
            "clip_curr": self._gather_clips(offs_r, lens_r, kc_r),
            "clip_fut": self._gather_clips(offs_r, lens_r, kf_r),
            "clip_neg": self._gather_clips(offs_r, lens_r, kn_r),
            "ep_ids": torch.from_numpy(gids_r),
            "task_ids_diag": torch.from_numpy(tids_r),
        }

        if include_stage:
            assert self.stage_table is not None, "Stage pseudo-label table not loaded!"
            ks_r, sc_r, sid_r, dt_r = self.stage_table.lookup_batch(
                gids_r, kc_r, min_conf=self.stage_min_conf, max_horizon_s4=self.stage_max_horizon_s4
            )
            out["clip_stage"] = self._gather_clips(offs_r, lens_r, ks_r)
            out["stage_conf"] = torch.from_numpy(sc_r)
            out["stage_id"] = torch.from_numpy(sid_r)
            out["stage_dt"] = torch.from_numpy(dt_r)

        if include_bg_neg:
            assert self.stage_table is not None, "Stage pseudo-label table not loaded!"
            assert aux_rng is not None, "Separate aux_rng required for bg_neg sampling!"
            k_bg, k_bg_fut, bg_val = self.stage_table.sample_same_bg_diff_stage(gids_r, lens_r, kc_r, aux_rng)
            out["clip_bg_neg"] = self._gather_clips(offs_r, lens_r, k_bg)
            out["clip_bg_neg_fut"] = self._gather_clips(offs_r, lens_r, k_bg_fut)
            out["bg_neg_valid"] = torch.from_numpy(bg_val)

        return out
