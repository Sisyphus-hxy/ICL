#!/usr/bin/env python3
"""D8 Purely-Visual Video Segmenters (Phase 0 & Frozen Preprocessing Cache).

Strictly video-only (ZERO actions, ZERO gripper states, ZERO Task IDs, ZERO sim states, ZERO labels):
  1. Fixed windows: 16 / 24 / 32 / 48 raw frames (= 4 / 6 / 8 / 12 s4-frames @ 5Hz).
  2. D4.2 unsupervised boundary detector: reuses `exp_d/d4_2/stage_boundaries.py` & existing cache
     (`stage_pseudo_labels.npz`) plus controlled granularity / max-length variants.
  3. UVD (Universal Visual Decomposer, https://github.com/zcczhang/UVD): official recursive backward
     Nadaraya-Watson RBF kernel regression + local-maxima monotonicity-break detection on frozen
     DINOv2 CLS (`dinov2_reg_b14_s4_liberogen`) and 4x4 patch (`dinov2_reg_b14_s4_p4x4_liberogen`) features.
  4. Matched Random controls: matches per-episode segment count AND empirical length distribution
     of any adaptive reference segmenter.

Every segmenter outputs contiguous, non-overlapping s4-frame half-open spans:
  `spans = [(a_0, b_0), (a_1, b_1), ..., (a_{N-1}, b_{N-1})]`
with `a_0 = 0`, `b_{N-1} = L_s4`, `a_{n+1} = b_n`, and `b_n > a_n`.
Interior boundaries in s4-frame coordinates are `[b_0, b_1, ..., b_{N-2}]` (in raw 20Hz frames: `4 * b_n`).
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import argrelextrema
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d4_2 import (
    STAGE_MARGIN,
    STAGE_MAX_PEAKS,
    STAGE_MIN_DIST,
    STAGE_TURN_SCALES,
    STAGE_WEIGHT_DWELL,
    STAGE_WEIGHT_TURN_CAM0,
    STAGE_WEIGHT_TURN_CAM1,
    STAGE_Z_THRESH,
)
from exp_d.d4_2.stage_boundaries import _znorm_interior, compute_episode_stage_boundaries

from exp_d.d8 import (
    D42_STAGE_PSEUDO_CACHE,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
)


def boundaries_to_spans(length_s4: int, interior_bnds: Sequence[int]) -> List[Tuple[int, int]]:
    """Convert sorted interior boundary s4-frame indices into contiguous half-open spans covering [0, length_s4)."""
    L = int(length_s4)
    assert L >= 1
    clean = sorted({int(b) for b in interior_bnds if 0 < int(b) < L})
    pts = [0] + clean + [L]
    return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]


def spans_to_boundaries(spans: Sequence[Tuple[int, int]]) -> List[int]:
    """Extract sorted interior s4-frame boundary indices from contiguous spans."""
    if len(spans) <= 1:
        return []
    return [int(spans[i][1]) for i in range(len(spans) - 1)]


# ---------------------------------------------------------------------------
# 1. Fixed Window Segmenters (16 / 24 / 32 / 48 raw frames = 4 / 6 / 8 / 12 s4)
# ---------------------------------------------------------------------------

def segment_fixed(length_s4: int, win_s4: int) -> List[Tuple[int, int]]:
    """Standard non-overlapping fixed-window segmentation in s4 frames (tail keeps remainder >= 1)."""
    L = int(length_s4)
    W = int(win_s4)
    assert L >= 1 and W >= 1
    bnds = list(range(W, L, W))
    return boundaries_to_spans(L, bnds)


# ---------------------------------------------------------------------------
# 2. D4.2 Unsupervised Visual Boundary Detector (reusing stage_boundaries.py & cache)
# ---------------------------------------------------------------------------

class D42CachedBoundaryLookup:
    """Fast read-only loader for existing `exp_d/d4_2/outputs/stage_pseudo/stage_pseudo_labels.npz`."""

    def __init__(self, cache_path: Path = D42_STAGE_PSEUDO_CACHE):
        self.cache_path = Path(cache_path)
        assert self.cache_path.is_file(), f"Missing D4.2 stage pseudo cache: {self.cache_path}"
        z = np.load(self.cache_path, allow_pickle=False)
        self.ep_gids = z["ep_gids"]
        self.ep_offs = z["ep_offs"]
        self.ep_lens = z["ep_lens"]
        self.stage_id = z["stage_id"]
        self.gid_to_idx: Dict[int, int] = {int(g): i for i, g in enumerate(self.ep_gids.tolist())}

    def has_gid(self, gid: int) -> bool:
        return int(gid) in self.gid_to_idx

    def get_boundaries_and_spans(self, gid: int) -> Tuple[List[int], List[Tuple[int, int]]]:
        idx = self.gid_to_idx[int(gid)]
        off = int(self.ep_offs[idx])
        ln = int(self.ep_lens[idx])
        st = self.stage_id[off : off + ln]
        # stage_id = searchsorted(b_ks, arange(L), side="right") -> increments exactly at k == b
        bnds = (np.flatnonzero(st[1:] != st[:-1]) + 1).astype(int).tolist()
        return bnds, boundaries_to_spans(ln, bnds)


def compute_d42_visual_score(
    ep_feats: np.ndarray | torch.Tensor,
    *,
    w_cam0: float = STAGE_WEIGHT_TURN_CAM0,
    w_cam1: float = STAGE_WEIGHT_TURN_CAM1,
    w_dwell: float = STAGE_WEIGHT_DWELL,
    scales: Tuple[int, ...] = STAGE_TURN_SCALES,
) -> np.ndarray:
    """Exact per-frame visual boundary score `S[k]` from `exp_d/d4_2/stage_boundaries.py`."""
    if isinstance(ep_feats, np.ndarray):
        xf = torch.from_numpy(np.asarray(ep_feats, dtype=np.float32))
    else:
        xf = ep_feats.detach().float().cpu()
    L = int(xf.shape[0])

    turn_c0 = np.zeros(L, dtype=np.float32)
    turn_c1 = np.zeros(L, dtype=np.float32)
    n_sc = float(len(scales))
    for w in scales:
        if L <= 2 * w + 1:
            continue
        dp = xf[w : L - w] - xf[: L - 2 * w]
        dq = xf[2 * w :] - xf[w : L - w]
        c0 = F.cosine_similarity(dp[:, 0].flatten(1), dq[:, 0].flatten(1), dim=-1, eps=1e-6).numpy()
        c1 = F.cosine_similarity(dp[:, 1].flatten(1), dq[:, 1].flatten(1), dim=-1, eps=1e-6).numpy()
        turn_c0[w : L - w] += (1.0 - c0) / n_sc
        turn_c1[w : L - w] += (1.0 - c1) / n_sc

    if L >= 2:
        dv0 = torch.norm(xf[1:, 0] - xf[:-1, 0], dim=-1).mean(dim=-1).numpy()
        dv1 = torch.norm(xf[1:, 1] - xf[:-1, 1], dim=-1).mean(dim=-1).numpy()
        dv = 0.5 * (dv0 / max(float(dv0.mean()), 1e-6) + dv1 / max(float(dv1.mean()), 1e-6))
    else:
        dv = np.zeros(max(L - 1, 1), dtype=np.float32)
    vel = np.zeros(L, dtype=np.float32)
    if L >= 3:
        vel[1:-1] = 0.5 * (dv[:-1] + dv[1:])
        vel[0], vel[-1] = dv[0], dv[-1]
    elif L == 2:
        vel[0], vel[1] = dv[0], dv[0]

    dwell = np.zeros(L, dtype=np.float32)
    for k in range(3, L - 3):
        loc_m = float(vel[k - 3 : k + 4].mean())
        dwell[k] = max(0.0, 1.0 - vel[k] / max(loc_m, 1e-5))

    score = (
        float(w_cam0) * _znorm_interior(turn_c0, margin=3)
        + float(w_cam1) * _znorm_interior(turn_c1, margin=3)
        + float(w_dwell) * _znorm_interior(dwell, margin=3)
    )
    return score


def _cap_long_spans_visually(
    spans: List[Tuple[int, int]],
    score_curve: Optional[np.ndarray],
    max_seg_s4: int,
    min_seg_s4: int = 3,
) -> List[Tuple[int, int]]:
    """Purely visual recursive subdivision of any segment exceeding `max_seg_s4` at peak visual score."""
    out: List[Tuple[int, int]] = []
    queue = list(spans)
    while queue:
        a, b = queue.pop(0)
        ln = b - a
        if ln <= max_seg_s4 or ln < 2 * min_seg_s4:
            out.append((a, b))
            continue
        # Search interior split point respecting min_seg_s4 on both sides (and preferring balanced if flat)
        lo = a + min_seg_s4
        hi = b - min_seg_s4
        if score_curve is not None and hi >= lo:
            sub = score_curve[lo : hi + 1]
            # Mild centering tie-breaker only if scores are very close/invalid (-10 margin)
            if float(sub.max()) > -5.0:
                mid = lo + int(np.argmax(sub))
            else:
                mid = (a + b) // 2
        else:
            mid = (a + b) // 2
        queue.insert(0, (mid, b))
        queue.insert(0, (a, mid))
    return out


def segment_d42(
    ep_feats: np.ndarray | torch.Tensor,
    *,
    z_thresh: float = STAGE_Z_THRESH,
    min_dist: int = STAGE_MIN_DIST,
    margin: int = STAGE_MARGIN,
    max_peaks: int = STAGE_MAX_PEAKS,
    max_seg_s4: Optional[int] = None,
    min_seg_s4: int = 3,
    cached_bnds: Optional[Sequence[int]] = None,
) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """Segment one episode with D4.2 visual boundary detector (+ optional visual max-length cap)."""
    L = int(ep_feats.shape[0])
    if (
        cached_bnds is not None
        and z_thresh == STAGE_Z_THRESH
        and min_dist == STAGE_MIN_DIST
        and margin == STAGE_MARGIN
        and max_peaks == STAGE_MAX_PEAKS
    ):
        bnds = list(cached_bnds)
        score = compute_d42_visual_score(ep_feats) if max_seg_s4 is not None else np.zeros(L, dtype=np.float32)
    else:
        res = compute_episode_stage_boundaries(
            ep_feats,
            z_thresh=z_thresh,
            min_dist=min_dist,
            margin=margin,
            max_peaks=max_peaks,
        )
        bnds = list(res["boundary_ks"])
        score = compute_d42_visual_score(ep_feats) if max_seg_s4 is not None else np.zeros(L, dtype=np.float32)

    spans = boundaries_to_spans(L, bnds)
    if max_seg_s4 is not None:
        spans = _cap_long_spans_visually(spans, score, max_seg_s4=int(max_seg_s4), min_seg_s4=int(min_seg_s4))
    return spans, score


# ---------------------------------------------------------------------------
# 3. UVD (Universal Visual Decomposer, https://github.com/zcczhang/UVD)
# ---------------------------------------------------------------------------

def _nadaraya_watson_rbf(y: np.ndarray, gamma: float) -> np.ndarray:
    """Official UVD Nadaraya-Watson kernel regression smoother with RBF kernel `exp(-gamma * (i - j)^2)`."""
    n = len(y)
    if n <= 2:
        return y.astype(np.float64, copy=True)
    idx = np.arange(n, dtype=np.float64)
    diff = idx[:, None] - idx[None, :]
    K = np.exp(-float(gamma) * (diff * diff))
    denom = np.maximum(K.sum(axis=1), 1e-12)
    return (K @ y.astype(np.float64)) / denom


def compute_uvd_boundaries(
    embeddings: np.ndarray,
    *,
    gamma: float = 0.08,
    min_interval: int = 4,
    normalize_emb: bool = True,
    normalize_curve: bool = True,
    min_prominence: float = 0.0,
    max_seg_s4: Optional[int] = None,
) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """Official UVD recursive backward monotonicity-break decomposition (Zhang et al., ICRA 2024).

    Args:
        embeddings: `(L, D)` frozen visual embeddings (e.g. DINOv2 CLS or 4x4 patch flattened).
        gamma: RBF bandwidth in s4-frame index units (`K(i, j) = exp(-gamma * (i - j)^2)`).
        min_interval: minimum segment length in s4-frames (`4` s4 = `16` raw frames @ 20Hz).
        normalize_emb: L2-normalize per-frame embeddings before computing L2 distance.
        normalize_curve: min-max normalize distance curve to [0, 1] before/after smoothing.
        min_prominence: optional minimum local-maximum drop filter (0.0 = exact Algorithm 1).
        max_seg_s4: optional purely-visual max segment length cap (splits long segments using
                    local visual embedding speed/turning peak).
    Returns:
        spans: contiguous half-open `(a, b)` spans covering `[0, L)`.
        first_curve: smoothed distance curve to final frame (for visualization).
    """
    emb = np.asarray(embeddings, dtype=np.float32)
    L = int(emb.shape[0])
    assert L >= 1
    if normalize_emb:
        nrm = np.linalg.norm(emb, axis=-1, keepdims=True)
        emb = emb / np.maximum(nrm, 1e-6)

    cur_goal = L - 1
    interior_bnds: List[int] = []
    first_curve = np.zeros(L, dtype=np.float32)
    min_iv = max(int(min_interval), 2)

    step_i = 0
    while cur_goal >= 2 * min_iv:
        cur_emb = emb[: cur_goal + 1]
        d = np.linalg.norm(cur_emb - cur_emb[-1:], axis=-1).astype(np.float64)
        if normalize_curve:
            d_min, d_max = float(d.min()), float(d.max())
            if d_max - d_min > 1e-8:
                d = (d - d_min) / (d_max - d_min)
        d_sm = _nadaraya_watson_rbf(d, gamma=float(gamma))
        if step_i == 0:
            first_curve = d_sm.astype(np.float32)
        step_i += 1

        # Official UVD: local maxima of smoothed distance curve = monotonicity breaks
        extremas = argrelextrema(d_sm, np.greater)[0]
        valid_e: List[int] = []
        for e in extremas.tolist():
            # Ensure both resulting sub-segments have length >= min_iv
            b_cand = e  # boundary index separating [0..b_cand) and [b_cand..cur_goal+1)
            if b_cand < min_iv or (cur_goal + 1 - b_cand) < min_iv:
                continue
            if min_prominence > 0.0:
                # Check drop to the left of peak `e`
                left_min = float(d_sm[: e + 1].min())
                if float(d_sm[e]) - left_min < float(min_prominence):
                    continue
            valid_e.append(b_cand)

        if valid_e:
            # Official UVD picks the latest monotonicity break before cur_goal
            new_bnd = int(valid_e[-1])
            interior_bnds.append(new_bnd)
            cur_goal = new_bnd - 1
        else:
            break

    spans = boundaries_to_spans(L, sorted(interior_bnds))

    if max_seg_s4 is not None:
        # Purely visual local novelty score from the same UVD embeddings for splitting overlong segments
        nov = np.zeros(L, dtype=np.float32)
        if L >= 5:
            dp = emb[2:] - emb[:-2]
            for k in range(2, L - 2):
                v1 = emb[k] - emb[k - 2]
                v2 = emb[k + 2] - emb[k]
                c = float(np.dot(v1, v2) / max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), 1e-6))
                nov[k] = 1.0 - c
        spans = _cap_long_spans_visually(spans, nov, max_seg_s4=int(max_seg_s4), min_seg_s4=min(min_iv, 3))

    return spans, first_curve


def prepare_uvd_embeddings(
    *,
    cls_feats: Optional[np.ndarray] = None,
    p4x4_feats: Optional[np.ndarray] = None,
    feat_mode: str = "cls_dual",
) -> np.ndarray:
    """Construct `(L, D)` frame embeddings from existing frozen DINOv2 caches."""
    if feat_mode == "cls_dual":
        assert cls_feats is not None
        x = np.asarray(cls_feats, dtype=np.float32)  # (L, 2, 768)
        c0 = x[:, 0] / np.maximum(np.linalg.norm(x[:, 0], axis=-1, keepdims=True), 1e-6)
        c1 = x[:, 1] / np.maximum(np.linalg.norm(x[:, 1], axis=-1, keepdims=True), 1e-6)
        return np.concatenate([c0, c1], axis=-1)  # (L, 1536)
    if feat_mode == "cls_cam0":
        assert cls_feats is not None
        x = np.asarray(cls_feats[:, 0], dtype=np.float32)  # (L, 768)
        return x
    if feat_mode == "cls_cam1":
        assert cls_feats is not None
        x = np.asarray(cls_feats[:, 1], dtype=np.float32)  # (L, 768)
        return x
    if feat_mode == "p4x4_dual":
        assert p4x4_feats is not None
        x = np.asarray(p4x4_feats, dtype=np.float32)  # (L, 2, 16, 768)
        L = x.shape[0]
        c0 = x[:, 0].reshape(L, -1)
        c1 = x[:, 1].reshape(L, -1)
        c0 = c0 / np.maximum(np.linalg.norm(c0, axis=-1, keepdims=True), 1e-6)
        c1 = c1 / np.maximum(np.linalg.norm(c1, axis=-1, keepdims=True), 1e-6)
        return np.concatenate([c0, c1], axis=-1)
    if feat_mode == "p4x4_mean":
        assert p4x4_feats is not None
        x = np.asarray(p4x4_feats, dtype=np.float32).mean(axis=2)  # (L, 2, 768)
        c0 = x[:, 0] / np.maximum(np.linalg.norm(x[:, 0], axis=-1, keepdims=True), 1e-6)
        c1 = x[:, 1] / np.maximum(np.linalg.norm(x[:, 1], axis=-1, keepdims=True), 1e-6)
        return np.concatenate([c0, c1], axis=-1)
    raise ValueError(f"Unsupported UVD feat_mode={feat_mode!r}")


# ---------------------------------------------------------------------------
# 4. Matched Random Segmentation Control (Exact Count + Matched Length Distribution)
# ---------------------------------------------------------------------------

def build_matched_random_segments(
    ref_spans_list: Sequence[Sequence[Tuple[int, int]]],
    rng: np.random.Generator,
) -> List[List[Tuple[int, int]]]:
    """Generate random segmentations matching exact per-episode count N_i AND empirical length distribution.

    For each episode `i` with length `L_i` and reference segment count `N_i`:
      - Draws `N_i` segment lengths from the benchmark-wide empirical pool of reference lengths
        (never copying episode `i`'s own boundary locations),
      - Scales and integer-rounds them with `min_len` floor to sum exactly to `L_i`,
      - Randomly permutes their order and converts to contiguous spans.
    """
    all_ref_lens = np.array(
        [b - a for spans in ref_spans_list for (a, b) in spans], dtype=np.int64
    )
    min_len = max(1, int(all_ref_lens.min()))
    max_len = int(all_ref_lens.max())

    out: List[List[Tuple[int, int]]] = []
    for spans in ref_spans_list:
        L = int(spans[-1][1])
        N = len(spans)
        if N <= 1:
            out.append([(0, L)])
            continue

        eff_min = min(min_len, max(1, L // N))
        # Draw N lengths from empirical distribution and proportionally fit to L
        drawn = rng.choice(all_ref_lens, size=N, replace=True).astype(np.float64)
        # Allocate floor eff_min to each segment, distribute remaining `rem` proportionally
        rem = L - N * eff_min
        weights = np.maximum(drawn - eff_min + 0.5, 0.1)
        probs = weights / weights.sum()
        raw_add = probs * rem
        add_int = np.floor(raw_add).astype(np.int64)
        leftover = int(rem - add_int.sum())
        if leftover > 0:
            frac = raw_add - add_int
            order = np.argsort(-frac)
            add_int[order[:leftover]] += 1
        lens = (eff_min + add_int).astype(np.int64)

        # Gentle clamp so random lengths also respect reference max_len when feasible
        if max_len * N >= L:
            for _ in range(8):
                over = np.flatnonzero(lens > max_len)
                if len(over) == 0:
                    break
                under = np.flatnonzero(lens < max_len)
                if len(under) == 0:
                    break
                oi = int(over[0])
                excess = int(lens[oi] - max_len)
                lens[oi] = max_len
                for ui in rng.permutation(under):
                    cap = int(max_len - lens[ui])
                    give = min(excess, cap)
                    lens[ui] += give
                    excess -= give
                    if excess == 0:
                        break

        assert int(lens.sum()) == L and int(lens.min()) >= 1
        rng.shuffle(lens)
        pts = np.concatenate([[0], np.cumsum(lens)])
        out.append([(int(pts[k]), int(pts[k + 1])) for k in range(N)])
    return out


# ---------------------------------------------------------------------------
# Fast CLS Shard Loader (reusing caches/dinov2_reg_b14_s4_liberogen)
# ---------------------------------------------------------------------------

class S4ClsShardIndex:
    """Fast indexed loader for frozen DINOv2 CLS features `(L_s4, 2, 768)` keyed by global `ep_id`."""

    def __init__(self, s4_cache_dir: Path = DINOV2_S4_CACHE_DIR, benchmark: Optional[str] = None):
        self.s4_cache_dir = Path(s4_cache_dir)
        manifest = json.loads((self.s4_cache_dir / "episodes_manifest.json").read_text())
        man_by_key = {
            (e["benchmark"], e["split"], e["task"], e["demo_key"]): e
            for e in manifest["episodes"]
            if (benchmark is None or e["benchmark"] == benchmark)
        }
        self.records_by_gid: Dict[int, Dict[str, Any]] = {}
        shards_dir = self.s4_cache_dir / "shards"
        for mf in sorted(shards_dir.glob("*_meta.json")):
            if benchmark is not None and not mf.name.startswith(f"{benchmark}_"):
                continue
            meta = json.loads(mf.read_text())
            npy_name = mf.name.replace("_meta.json", "_cls.npy")
            for ep in meta["episodes"]:
                key = (ep["benchmark"], ep["split"], ep["task"], ep["demo_key"])
                me = man_by_key[key]
                assert int(me["length"]) == int(ep["length"])
                rec = dict(ep)
                rec["ep_id"] = int(me["ep_id"])
                rec["cls_file"] = f"shards/{npy_name}"
                self.records_by_gid[int(me["ep_id"])] = rec

    def load_episodes(self, gids: Sequence[int]) -> Dict[int, np.ndarray]:
        by_file: Dict[str, List[int]] = defaultdict(list)
        for g in gids:
            by_file[self.records_by_gid[int(g)]["cls_file"]].append(int(g))
        out: Dict[int, np.ndarray] = {}
        for cf, gl in sorted(by_file.items()):
            mm = np.load(self.s4_cache_dir / cf, mmap_mode="r")
            for g in gl:
                rec = self.records_by_gid[g]
                o, ln = int(rec["offset"]), int(rec["length"])
                out[g] = np.array(mm[o : o + ln], dtype=np.float16, copy=True)
            del mm
        return out


# ---------------------------------------------------------------------------
# Unified Frozen Segment Cache Builder (for Phase 1 & Phase 2 across all splits)
# ---------------------------------------------------------------------------

def segment_episode_by_spec(
    spec: Dict[str, Any],
    *,
    gid: int,
    length_s4: int,
    p4x4_feats: Optional[np.ndarray] = None,
    cls_feats: Optional[np.ndarray] = None,
    d42_cache: Optional[D42CachedBoundaryLookup] = None,
) -> List[Tuple[int, int]]:
    """Run any frozen purely-visual segmenter spec on a single episode."""
    method = str(spec["method"])
    if method == "fixed":
        return segment_fixed(length_s4, int(spec["win_s4"]))
    if method == "d42":
        cached_bnds = (
            d42_cache.get_boundaries_and_spans(gid)[0]
            if (d42_cache is not None and d42_cache.has_gid(gid) and spec.get("use_cache", True))
            else None
        )
        assert p4x4_feats is not None or cached_bnds is not None
        if cached_bnds is not None and spec.get("max_seg_s4") is None and spec.get("z_thresh", STAGE_Z_THRESH) == STAGE_Z_THRESH and spec.get("min_dist", STAGE_MIN_DIST) == STAGE_MIN_DIST and spec.get("max_peaks", STAGE_MAX_PEAKS) == STAGE_MAX_PEAKS:
            return boundaries_to_spans(length_s4, cached_bnds)
        assert p4x4_feats is not None
        spans, _ = segment_d42(
            p4x4_feats,
            z_thresh=float(spec.get("z_thresh", STAGE_Z_THRESH)),
            min_dist=int(spec.get("min_dist", STAGE_MIN_DIST)),
            margin=int(spec.get("margin", STAGE_MARGIN)),
            max_peaks=int(spec.get("max_peaks", STAGE_MAX_PEAKS)),
            max_seg_s4=spec.get("max_seg_s4"),
            min_seg_s4=int(spec.get("min_seg_s4", 3)),
            cached_bnds=cached_bnds,
        )
        return spans
    if method == "uvd":
        emb = prepare_uvd_embeddings(
            cls_feats=cls_feats,
            p4x4_feats=p4x4_feats,
            feat_mode=str(spec.get("feat_mode", "cls_dual")),
        )
        spans, _ = compute_uvd_boundaries(
            emb,
            gamma=float(spec.get("gamma", 0.08)),
            min_interval=int(spec.get("min_interval", 4)),
            normalize_emb=bool(spec.get("normalize_emb", True)),
            normalize_curve=bool(spec.get("normalize_curve", True)),
            min_prominence=float(spec.get("min_prominence", 0.0)),
            max_seg_s4=spec.get("max_seg_s4"),
        )
        return spans
    raise ValueError(f"Unknown segmenter method={method!r}")


def build_frozen_segment_cache(
    spec: Dict[str, Any],
    out_path: Path,
    *,
    splits: Tuple[str, ...] = ("train", "val", "test"),
    p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
    s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
) -> Dict[str, Any]:
    """Precompute and save frozen variable-duration segment spans for all requested episodes.

    Strictly visual-only! Saved `.npz` contains compact flat arrays indexed by `ep_gids`:
      - `ep_gids`: `(E,)` int64
      - `ep_lens`: `(E,)` int32 (s4 frame lengths)
      - `ep_seg_offs`: `(E,)` int64
      - `ep_seg_counts`: `(E,)` int32 (N_i per episode)
      - `seg_starts`: `(S_tot,)` int16 (inclusive s4 start within episode)
      - `seg_ends`: `(S_tot,)` int16 (exclusive s4 end within episode)
      - `spec_json`: str
    """
    t0 = time.monotonic()
    recs: Dict[int, Dict[str, Any]] = {}
    for bm in ("chain", "combination"):
        idx = P4x4ShardIndex(p4x4_cache_dir=p4x4_cache_dir, s4_cache_dir=s4_cache_dir, benchmark=bm)
        for gid, rec in idx.records_by_gid.items():
            if rec["split"] in splits:
                recs[int(gid)] = rec

    ordered_gids = sorted(
        recs.keys(),
        key=lambda g: (recs[g]["patches_file"], int(recs[g]["offset"])),
    )
    E = len(ordered_gids)
    method = str(spec["method"])
    need_p4x4 = (method == "d42") or (method == "uvd" and str(spec.get("feat_mode", "")).startswith("p4x4"))
    need_cls = (method == "uvd") and str(spec.get("feat_mode", "")).startswith("cls")

    d42_cache = D42CachedBoundaryLookup() if (method == "d42" and spec.get("use_cache", True)) else None
    cls_idx = S4ClsShardIndex(s4_cache_dir=s4_cache_dir) if need_cls else None

    # Preload CLS if needed (only 3.7 GB total, very fast per-shard streaming!)
    ep_gids = np.empty(E, dtype=np.int64)
    ep_lens = np.empty(E, dtype=np.int32)
    ep_seg_offs = np.empty(E, dtype=np.int64)
    ep_seg_counts = np.empty(E, dtype=np.int32)
    all_starts: List[int] = []
    all_ends: List[int] = []

    if need_p4x4:
        by_shard: Dict[str, List[int]] = defaultdict(list)
        for g in ordered_gids:
            by_shard[recs[g]["patches_file"]].append(g)
        cur_e = 0
        for s_i, pf in enumerate(sorted(by_shard.keys()), start=1):
            sgids = by_shard[pf]
            mm = np.load(p4x4_cache_dir / pf, mmap_mode="r")
            i = 0
            n_g = len(sgids)
            while i < n_g:
                g0 = sgids[i]
                r_off = int(recs[g0]["offset"])
                r_end = r_off + int(recs[g0]["length"])
                run_gs = [g0]
                i += 1
                while i < n_g:
                    gn = sgids[i]
                    n_off = int(recs[gn]["offset"])
                    n_len = int(recs[gn]["length"])
                    if n_off == r_end and (n_off + n_len - r_off) <= 4096:
                        r_end = n_off + n_len
                        run_gs.append(gn)
                        i += 1
                    else:
                        break
                block = np.array(mm[r_off:r_end], dtype=np.float16, copy=True)
                b_cur = 0
                for rg in run_gs:
                    ln = int(recs[rg]["length"])
                    ep_x = block[b_cur : b_cur + ln]
                    b_cur += ln
                    spans = segment_episode_by_spec(
                        spec, gid=rg, length_s4=ln, p4x4_feats=ep_x, d42_cache=d42_cache
                    )
                    ep_gids[cur_e] = rg
                    ep_lens[cur_e] = ln
                    ep_seg_offs[cur_e] = len(all_starts)
                    ep_seg_counts[cur_e] = len(spans)
                    for a, b in spans:
                        all_starts.append(a)
                        all_ends.append(b)
                    cur_e += 1
                del block
            del mm
            if s_i % 5 == 0 or s_i == len(by_shard):
                print(
                    f"[SegCache] Shard {s_i}/{len(by_shard)} | eps={cur_e:,}/{E:,} ({time.monotonic()-t0:.1f}s)",
                    flush=True,
                )
    elif need_cls:
        assert cls_idx is not None
        by_cls: Dict[str, List[int]] = defaultdict(list)
        for g in ordered_gids:
            by_cls[cls_idx.records_by_gid[g]["cls_file"]].append(g)
        cur_e = 0
        for cf, gl in sorted(by_cls.items()):
            mm = np.load(s4_cache_dir / cf, mmap_mode="r")
            for rg in gl:
                crec = cls_idx.records_by_gid[rg]
                o, ln = int(crec["offset"]), int(crec["length"])
                cx = np.array(mm[o : o + ln], dtype=np.float16, copy=True)
                spans = segment_episode_by_spec(spec, gid=rg, length_s4=ln, cls_feats=cx)
                ep_gids[cur_e] = rg
                ep_lens[cur_e] = ln
                ep_seg_offs[cur_e] = len(all_starts)
                ep_seg_counts[cur_e] = len(spans)
                for a, b in spans:
                    all_starts.append(a)
                    all_ends.append(b)
                cur_e += 1
            del mm
    else:
        for cur_e, rg in enumerate(ordered_gids):
            ln = int(recs[rg]["length"])
            spans = segment_episode_by_spec(spec, gid=rg, length_s4=ln, d42_cache=d42_cache)
            ep_gids[cur_e] = rg
            ep_lens[cur_e] = ln
            ep_seg_offs[cur_e] = len(all_starts)
            ep_seg_counts[cur_e] = len(spans)
            for a, b in spans:
                all_starts.append(a)
                all_ends.append(b)

    seg_starts = np.asarray(all_starts, dtype=np.int16)
    seg_ends = np.asarray(all_ends, dtype=np.int16)
    seg_lens = seg_ends - seg_starts

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        ep_gids=ep_gids,
        ep_lens=ep_lens,
        ep_seg_offs=ep_seg_offs,
        ep_seg_counts=ep_seg_counts,
        seg_starts=seg_starts,
        seg_ends=seg_ends,
        spec_json=np.array(json.dumps(spec, sort_keys=True)),
    )
    tmp.replace(out_path)

    stats = {
        "n_episodes": int(E),
        "total_segments": int(len(seg_starts)),
        "mean_segs_per_ep": round(float(ep_seg_counts.mean()), 3),
        "max_segs_per_ep": int(ep_seg_counts.max()),
        "seg_len_s4_min": int(seg_lens.min()),
        "seg_len_s4_med": round(float(np.median(seg_lens)), 2),
        "seg_len_s4_mean": round(float(seg_lens.mean()), 2),
        "seg_len_s4_p95": round(float(np.percentile(seg_lens, 95)), 2),
        "seg_len_s4_max": int(seg_lens.max()),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "out_path": str(out_path),
    }
    print(f"[SegCache] Saved {out_path.name} | {stats}", flush=True)
    return stats


class FrozenSegmentLookup:
    """Fast O(1) lookup for precomputed variable-duration segment spans by episode `gid`."""

    def __init__(self, cache_path: Path):
        self.cache_path = Path(cache_path)
        assert self.cache_path.is_file(), f"Missing segment cache: {self.cache_path}"
        z = np.load(self.cache_path, allow_pickle=False)
        self.ep_gids = z["ep_gids"]
        self.ep_lens = z["ep_lens"]
        self.ep_seg_offs = z["ep_seg_offs"]
        self.ep_seg_counts = z["ep_seg_counts"]
        self.seg_starts = z["seg_starts"]
        self.seg_ends = z["seg_ends"]
        self.spec = json.loads(str(z["spec_json"].item())) if "spec_json" in z.files else {}
        self.gid_to_idx: Dict[int, int] = {int(g): i for i, g in enumerate(self.ep_gids.tolist())}
        self.max_seg_len_s4 = int((self.seg_ends - self.seg_starts).max())
        self.max_segs_per_ep = int(self.ep_seg_counts.max())

    def get_spans(self, gid: int) -> List[Tuple[int, int]]:
        idx = self.gid_to_idx[int(gid)]
        off = int(self.ep_seg_offs[idx])
        cnt = int(self.ep_seg_counts[idx])
        st = self.seg_starts[off : off + cnt]
        en = self.seg_ends[off : off + cnt]
        return [(int(a), int(b)) for a, b in zip(st.tolist(), en.tolist())]

    def get_arrays(self, gid: int) -> Tuple[np.ndarray, np.ndarray]:
        idx = self.gid_to_idx[int(gid)]
        off = int(self.ep_seg_offs[idx])
        cnt = int(self.ep_seg_counts[idx])
        return self.seg_starts[off : off + cnt], self.seg_ends[off : off + cnt]
