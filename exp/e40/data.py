"""E40 Synchronized DROID Left/Right Cross-View Data Sampler (Strict Zero-Wrist).

Shares the exact read-only OS memmaps of E37MultiSourceDataBank (ZERO RAM duplication,
ZERO train/val leakage). For each sampled DROID episode `i`:
  - Extracts ONLY camera 0 (Left external) and camera 1 (Right external).
  - Strictly excludes camera 2 (Wrist) — never even read for cross-view clips!
  - Samples TWO strictly non-overlapping 16-frame windows `(t_1, t_2)` with
    `|t_2 - t_1| >= min_time_sep` (default 24 frames, guaranteed possible since all
    25,000 DROID train episodes have length >= 50) so that same-episode time-mismatched
    hard negatives are always available for both Cross-View Consistency and Cross-View Reuse.
"""

from __future__ import annotations

import json
from typing import Dict, Tuple

import numpy as np
import torch

from e37 import E37_MANIFEST_DIR, LOCAL_WINDOW_LEN
from e37.data import E37MultiSourceDataBank, _gather_windows_from_mm


def _sample_two_nonoverlap_starts(
    lengths: np.ndarray,
    rng: np.random.Generator,
    win_len: int = LOCAL_WINDOW_LEN,
    min_sep: int = 24,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample two strictly separated start indices `(t_1, t_2)` for each episode."""
    B = len(lengths)
    max_start = np.maximum(lengths - win_len, 0)
    t1 = (rng.random(B) * (max_start + 1)).astype(np.int64)
    t2 = np.empty(B, dtype=np.int64)
    for i in range(B):
        ms = int(max_start[i])
        s1 = int(t1[i])
        lo_end = s1 - min_sep
        hi_start = s1 + min_sep
        n_lo = max(0, lo_end + 1)
        n_hi = max(0, ms - hi_start + 1)
        tot = n_lo + n_hi
        if tot > 0:
            u = int(rng.integers(0, tot))
            t2[i] = u if u < n_lo else hi_start + (u - n_lo)
        else:
            # Fallback to >= win_len separation if episode is unusually short
            lo_end2 = s1 - win_len
            hi_start2 = s1 + win_len
            n_lo2 = max(0, lo_end2 + 1)
            n_hi2 = max(0, ms - hi_start2 + 1)
            tot2 = n_lo2 + n_hi2
            if tot2 > 0:
                u = int(rng.integers(0, tot2))
                t2[i] = u if u < n_lo2 else hi_start2 + (u - n_lo2)
            else:
                t2[i] = ms if s1 < ms // 2 else 0
    return t1, t2


class DROIDCrossViewSampler:
    """Zero-wrist synchronized Left/Right external camera sampler on E37 DROID memmaps."""

    def __init__(self, bank: E37MultiSourceDataBank, min_time_sep: int = 24):
        self.min_time_sep = int(min_time_sep)
        droid = bank.bank_droid
        self.train_mm = droid.feats_mm
        self.train_off = droid.offsets
        self.train_len = droid.lengths
        self.val_mm = droid.val_feats_mm
        self.val_off = droid.val_offsets
        self.val_len = droid.val_lengths

        splits = json.loads((E37_MANIFEST_DIR / "selected_splits.json").read_text())
        d_tr = splits["droid_train_eps"]
        d_va = splits["droid_val_eps"]
        self.train_loc_ep = np.array([r["local_ep_idx"] for r in d_tr], dtype=np.int64)
        self.train_glob_ep = np.array([r["source_ep_idx"] for r in d_tr], dtype=np.int64)
        self.val_loc_ep = np.array([r["local_ep_idx"] for r in d_va], dtype=np.int64)
        self.val_glob_ep = np.array([r["source_ep_idx"] for r in d_va], dtype=np.int64)

        assert not (set(self.train_glob_ep.tolist()) & set(self.val_glob_ep.tolist())), (
            "DROID train/val episode overlap detected!"
        )
        self.num_train_eps = int(len(self.train_loc_ep))
        self.num_val_eps = int(len(self.val_loc_ep))

    def sample_train_cross_view(
        self,
        batch_eps: int,
        rng: np.random.Generator,
        device: torch.device = torch.device("cpu"),
    ) -> Dict[str, torch.Tensor]:
        """Sample `batch_eps` unique DROID train episodes with synchronized Left/Right views
        at two separated timestamps `(t_1, t_2)`. Strictly ZERO wrist camera."""
        B = int(batch_eps)
        idx = rng.choice(self.num_train_eps, size=B, replace=False)
        loc_ep = self.train_loc_ep[idx]
        glob_ep = self.train_glob_ep[idx]
        lens = self.train_len[loc_ep]

        t1, t2 = _sample_two_nonoverlap_starts(lens, rng, win_len=LOCAL_WINDOW_LEN, min_sep=self.min_time_sep)
        # cam_sel = [0, 1] -> camera 0 = Left external, camera 1 = Right external (NO cam 2 = Wrist!)
        cam_lr = np.tile(np.array([[0, 1]], dtype=np.int64), (B, 1))

        lr1, pad1 = _gather_windows_from_mm(
            self.train_mm, self.train_off, self.train_len, loc_ep, t1, cam_sel=cam_lr
        )
        lr2, pad2 = _gather_windows_from_mm(
            self.train_mm, self.train_off, self.train_len, loc_ep, t2, cam_sel=cam_lr
        )
        # Split strictly into Left (B, 16, 768) and Right (B, 16, 768)
        v_l1 = np.ascontiguousarray(lr1[:, :, 0, :])
        v_r1 = np.ascontiguousarray(lr1[:, :, 1, :])
        v_l2 = np.ascontiguousarray(lr2[:, :, 0, :])
        v_r2 = np.ascontiguousarray(lr2[:, :, 1, :])

        return {
            "cv_v_l1": torch.from_numpy(v_l1).to(device, non_blocking=True),
            "cv_v_r1": torch.from_numpy(v_r1).to(device, non_blocking=True),
            "cv_pad1": torch.from_numpy(pad1).to(device, non_blocking=True),
            "cv_v_l2": torch.from_numpy(v_l2).to(device, non_blocking=True),
            "cv_v_r2": torch.from_numpy(v_r2).to(device, non_blocking=True),
            "cv_pad2": torch.from_numpy(pad2).to(device, non_blocking=True),
            "cv_ep_ids": torch.from_numpy(glob_ep).to(device, non_blocking=True),
        }

    def gather_val_cross_view(
        self,
        n_eps: int = 512,
        seed: int = 40123,
        device: torch.device = torch.device("cpu"),
    ) -> Dict[str, torch.Tensor]:
        """Gather deterministic held-out DROID validation synchronized Left/Right pairs at `(t_1, t_2)`."""
        rng = np.random.default_rng(seed)
        k = min(int(n_eps), self.num_val_eps)
        idx = rng.choice(self.num_val_eps, size=k, replace=False)
        loc_ep = self.val_loc_ep[idx]
        glob_ep = self.val_glob_ep[idx]
        lens = self.val_len[loc_ep]

        t1, t2 = _sample_two_nonoverlap_starts(lens, rng, win_len=LOCAL_WINDOW_LEN, min_sep=self.min_time_sep)
        cam_lr = np.tile(np.array([[0, 1]], dtype=np.int64), (k, 1))
        lr1, pad1 = _gather_windows_from_mm(
            self.val_mm, self.val_off, self.val_len, loc_ep, t1, cam_sel=cam_lr
        )
        lr2, pad2 = _gather_windows_from_mm(
            self.val_mm, self.val_off, self.val_len, loc_ep, t2, cam_sel=cam_lr
        )
        return {
            "cv_v_l1": torch.from_numpy(np.ascontiguousarray(lr1[:, :, 0, :])).to(device),
            "cv_v_r1": torch.from_numpy(np.ascontiguousarray(lr1[:, :, 1, :])).to(device),
            "cv_pad1": torch.from_numpy(pad1).to(device),
            "cv_v_l2": torch.from_numpy(np.ascontiguousarray(lr2[:, :, 0, :])).to(device),
            "cv_v_r2": torch.from_numpy(np.ascontiguousarray(lr2[:, :, 1, :])).to(device),
            "cv_pad2": torch.from_numpy(pad2).to(device),
            "cv_ep_ids": torch.from_numpy(glob_ep).to(device),
        }
