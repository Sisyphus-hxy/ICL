"""D4.2.1 Shared-Memory Data Pool with Conditional Stage-Routing Metadata.

Strictly wraps `D42DataPool` (which wraps `D2P4x4DataPool`) so BOTH:
  - the primary batch stream `(offs, lens, kc, kf, kn, gids, tids)` is 100% BIT-IDENTICAL to
    D2 E38-B, D4.1-Full, and D4.2 at every step (zero changes to `rng` consumption);
  - the auxiliary `bg_neg` stream is 100% BIT-IDENTICAL to D4.2 (zero changes to `aux_rng`).

Adds deterministic per-episode metadata lookups from `ep_stage_boundary_meta.npz`:
  - `is_combo`        : `(B,)` bool (`True` iff episode belongs to Combination single-stage dataset)
  - `ep_n_hi_bnd`     : `(B,)` int64 exact count of high-confidence (`conf >= 0.72`) interior boundaries
  - `stage_route_mask`: `(B,)` bool (`(~is_combo) & (ep_n_hi_bnd >= stage_route_min_hi_bnd)`)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from exp_d.d4_2.data import D42DataPool

from . import (
    CHAIN_CLIPS_PER_BATCH,
    COMBO_CLIPS_PER_BATCH,
    D421_ROUTE_MIN_HI_BND,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    STAGE_BOUNDARY_META_PATH,
    STAGE_PSEUDO_CACHE_PATH,
)


class StageBoundaryMetaTable:
    """Fast O(1) lookup table for per-episode dataset type and exact high-confidence boundary counts."""

    def __init__(self, meta_path: Path = STAGE_BOUNDARY_META_PATH):
        self.meta_path = Path(meta_path)
        if not self.meta_path.is_file():
            raise FileNotFoundError(
                f"Missing D4.2.1 stage boundary metadata: {self.meta_path}. "
                "Run `python exp_d/d4_2_1/stage_meta.py` first."
            )
        d = np.load(self.meta_path, allow_pickle=False)
        ep_gids = d["ep_gids"].astype(np.int64)
        ep_is_combo = d["ep_is_combo"].astype(np.bool_)
        ep_n_hi_bnd = d["ep_n_hi_bnd"].astype(np.int64)

        max_gid = int(ep_gids.max()) + 1
        self.gid_valid = np.zeros(max_gid, dtype=np.bool_)
        self.gid_is_combo = np.zeros(max_gid, dtype=np.bool_)
        self.gid_n_hi_bnd = np.zeros(max_gid, dtype=np.int64)

        self.gid_valid[ep_gids] = True
        self.gid_is_combo[ep_gids] = ep_is_combo
        self.gid_n_hi_bnd[ep_gids] = ep_n_hi_bnd

    def lookup_route_mask(
        self,
        gids: np.ndarray,
        *,
        min_hi_bnd: int = D421_ROUTE_MIN_HI_BND,
        cond_enabled: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(stage_route_mask, is_combo, n_hi_bnd)` arrays of shape `(B,)`."""
        gids_i = np.asarray(gids, dtype=np.int64)
        if not self.gid_valid[gids_i].all():
            bad = gids_i[~self.gid_valid[gids_i]][:5].tolist()
            raise KeyError(f"Missing gids in D4.2.1 stage boundary meta table: {bad}")
        is_combo = self.gid_is_combo[gids_i].copy()
        n_hi = self.gid_n_hi_bnd[gids_i].copy()
        if cond_enabled:
            route_mask = (~is_combo) & (n_hi >= int(min_hi_bnd))
        else:
            route_mask = np.ones_like(is_combo, dtype=np.bool_)
        return route_mask, is_combo, n_hi


class D421DataPool(D42DataPool):
    """D42DataPool augmented with deterministic conditional stage-routing masks (zero RNG changes)."""

    def __init__(
        self,
        *,
        p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
        s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
        stage_cache_path: Optional[Path] = STAGE_PSEUDO_CACHE_PATH,
        stage_meta_path: Optional[Path] = STAGE_BOUNDARY_META_PATH,
        stage_min_conf: float = 0.72,
        stage_max_horizon_s4: int = 14,
        stage_route_cond: bool = True,
        stage_route_min_hi_bnd: int = D421_ROUTE_MIN_HI_BND,
        val_clips_per_bm: int = 512,
        val_seed: int = 42123,
        share_memory: bool = True,
        storage_device: str = "cpu",
    ):
        self.stage_route_cond = bool(stage_route_cond)
        self.stage_route_min_hi_bnd = int(stage_route_min_hi_bnd)
        super().__init__(
            p4x4_cache_dir=p4x4_cache_dir,
            s4_cache_dir=s4_cache_dir,
            stage_cache_path=stage_cache_path,
            stage_min_conf=stage_min_conf,
            stage_max_horizon_s4=stage_max_horizon_s4,
            val_clips_per_bm=val_clips_per_bm,
            val_seed=val_seed,
            share_memory=share_memory,
            storage_device=storage_device,
        )
        self.stage_meta: Optional[StageBoundaryMetaTable] = None
        if stage_meta_path is not None and Path(stage_meta_path).is_file():
            self.stage_meta = StageBoundaryMetaTable(Path(stage_meta_path))
            for bm, pack in self.val_packs.items():
                rm, ic, nh = self.stage_meta.lookup_route_mask(
                    pack["ep_ids"].numpy(),
                    min_hi_bnd=self.stage_route_min_hi_bnd,
                    cond_enabled=self.stage_route_cond,
                )
                pack["stage_route_mask"] = torch.from_numpy(rm)
                pack["is_combo"] = torch.from_numpy(ic)
                pack["ep_n_hi_bnd"] = torch.from_numpy(nh)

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
        out = super().gather_rank_batch(
            sampling=sampling,
            rng=rng,
            rank=rank,
            world_size=world_size,
            chain_clips=chain_clips,
            combo_clips=combo_clips,
            include_stage=include_stage,
            include_bg_neg=include_bg_neg,
            aux_rng=aux_rng,
        )
        if self.stage_meta is not None:
            rm, ic, nh = self.stage_meta.lookup_route_mask(
                out["ep_ids"].numpy(),
                min_hi_bnd=self.stage_route_min_hi_bnd,
                cond_enabled=self.stage_route_cond,
            )
            out["stage_route_mask"] = torch.from_numpy(rm)
            out["is_combo"] = torch.from_numpy(ic)
            out["ep_n_hi_bnd"] = torch.from_numpy(nh)
        return out
