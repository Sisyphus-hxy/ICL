#!/usr/bin/env python3
"""D8.1 Strictly Causal D4.2 Visual Boundary Detector & Context Span Cache.

Strict Anti-Leakage Invariant:
  For any fixed-16 local chunk `[k_curr, k_curr+1, k_curr+2, k_curr+3]` ending at
  `t_end = min(k_curr + 3, L - 1)` (prefix length `P = t_end + 1 = min(k_curr + 4, L)`):
    - The visual boundary detector sees EXCLUSIVELY `ep_feats[:P]` (frames `0 .. t_end`).
    - ZERO frames at index `>= P` (i.e. `k_fut = k_curr + 4` and beyond) are EVER read,
      normalized against, or used for peak NMS / capping.
    - Reuses D8's verified D4.2 (`d42_mid_cap12`) visual boundary parameters:
      `w_cam0=0.325, w_cam1=0.325, w_dwell=0.350, scales=(2,3,4), z_thresh=0.15,
       min_dist=4, margin=4, max_peaks=16, max_seg_s4=12, min_seg_s4=3`.
    - Resulting causal context span `[a_ctx, P)` ALWAYS satisfies:
        `0 <= a_ctx <= k_curr` and `4 <= P - a_ctx <= 12` (`16 .. 48` raw frames).
    - Outputs boundary confidence `bnd_conf` and context reliability so insufficient
      context or unreliable boundaries cleanly fall back to original D3 pairing.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d4_2.stage_boundaries import _znorm_interior
from exp_d.d8.segmenters import _cap_long_spans_visually, boundaries_to_spans

from exp_d.d8_1 import (
    CHUNK_FRAMES_S4,
    D42_CAUSAL_PARAMS,
    DEFAULT_CAUSAL_CTX_CACHE,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    MAX_CTX_FRAMES_S4,
    MIN_BND_CONF,
    MIN_CTX_FRAMES_S4,
    ensure_dirs,
)


def _detect_d42_peaks_from_score(
    score: np.ndarray,
    *,
    z_thresh: float,
    min_dist: int,
    margin: int,
    max_peaks: int,
) -> Tuple[List[int], List[float]]:
    """Exact D4.2 greedy NMS peak detector on `score[0..P-1]`."""
    P = len(score)
    if P <= 2 * margin:
        return [], []
    cands: List[Tuple[float, int]] = []
    hi_lim = P - margin
    for k in range(margin, hi_lim):
        v = float(score[k])
        if v <= z_thresh:
            continue
        w0 = max(margin, k - 2)
        w1 = min(hi_lim, k + 3)
        if v >= float(np.max(score[w0:w1])):
            if v > float(score[k - 1]) or v > float(score[k + 1]):
                cands.append((v, k))
    cands.sort(reverse=True)

    chosen: List[Tuple[int, float]] = []
    for val, k in cands:
        if all(abs(k - ck) >= min_dist for ck, _ in chosen):
            conf = float(1.0 / (1.0 + np.exp(-1.5 * (val - 0.35))))
            chosen.append((k, conf))
            if len(chosen) >= max_peaks:
                break
    chosen.sort(key=lambda t: t[0])
    return [c[0] for c in chosen], [c[1] for c in chosen]


def _resolve_causal_span_from_peaks(
    P: int,
    score: np.ndarray,
    b_ks: List[int],
    b_cs: List[float],
    *,
    max_seg_s4: int = MAX_CTX_FRAMES_S4,
    min_seg_s4: int = 3,
    chunk_frames_s4: int = CHUNK_FRAMES_S4,
) -> Tuple[int, float, int, float, int]:
    """Map prefix `P` and causal D4.2 peaks to context start `a_ctx` and boundary confidence.

    Returns:
        a_clamp     : causal start using direct 48f window cap (`max(last_bnd, P - max_seg_s4)`).
        conf_clamp  : confidence in `[0, 1]` for `a_clamp`.
        a_vsplit    : causal start using D8's `_cap_long_spans_visually` (clamped `<= P - chunk_frames_s4`).
        conf_vsplit : confidence in `[0, 1]` for `a_vsplit`.
        flags       : bitmask (bit0=has_interior_bnd, bit1=was_capped_at_max_seg).
    """
    k_curr = max(0, P - chunk_frames_s4)
    flags = 0
    if b_ks:
        flags |= 1
        a_raw = int(b_ks[-1])
        c_raw = float(b_cs[-1])
    else:
        a_raw = 0
        c_raw = 1.0  # Exact episode start boundary

    # Mode 1: Direct causal cap at max_seg_s4 (never splits a smooth ongoing stage unnecessarily)
    if P - a_raw <= max_seg_s4:
        a_clamp = min(a_raw, k_curr)
        conf_clamp = c_raw
    else:
        flags |= 2
        a_clamp = min(max(a_raw, P - max_seg_s4), k_curr)
        # Capped ongoing stage (no boundary inside last 48f): reduced confidence (0.65)
        conf_clamp = 0.65

    # Mode 2: Exact D8 `_cap_long_spans_visually` on the causal prefix `ep_feats[:P]`
    spans = boundaries_to_spans(P, b_ks)
    spans_cap = _cap_long_spans_visually(spans, score, max_seg_s4=int(max_seg_s4), min_seg_s4=int(min_seg_s4))
    a_vs = int(spans_cap[-1][0])
    # Ensure current 16-frame chunk [k_curr, P) is fully contained in context span
    if a_vs > k_curr:
        a_vs = k_curr
    if P - a_vs > max_seg_s4:
        a_vs = P - max_seg_s4
    if a_vs == a_raw:
        conf_vsplit = c_raw
    else:
        sc_vs = float(score[a_vs]) if 0 <= a_vs < P else -10.0
        if sc_vs > -5.0:
            conf_vsplit = 0.5 * float(1.0 / (1.0 + np.exp(-1.5 * (sc_vs - 0.35)))) + 0.35
        else:
            conf_vsplit = 0.50

    return a_clamp, conf_clamp, a_vs, conf_vsplit, flags


def compute_causal_d42_context_for_prefix(
    ep_feats_prefix: np.ndarray | torch.Tensor,
    *,
    params: Dict[str, Any] = D42_CAUSAL_PARAMS,
) -> Dict[str, Any]:
    """Reference (strictly prefix-only) causal D4.2 detector. ONLY receives `ep_feats[:P]`!"""
    if isinstance(ep_feats_prefix, np.ndarray):
        xf = torch.from_numpy(np.asarray(ep_feats_prefix, dtype=np.float32))
    else:
        xf = ep_feats_prefix.detach().float().cpu()
    P = int(xf.shape[0])
    assert P >= 1

    scales = tuple(int(w) for w in params["scales"])
    w_cam0 = float(params["w_cam0"])
    w_cam1 = float(params["w_cam1"])
    w_dwell = float(params["w_dwell"])
    z_thresh = float(params["z_thresh"])
    min_dist = int(params["min_dist"])
    margin = int(params["margin"])
    max_peaks = int(params["max_peaks"])
    max_seg_s4 = int(params["max_seg_s4"])
    min_seg_s4 = int(params["min_seg_s4"])

    turn_c0 = np.zeros(P, dtype=np.float32)
    turn_c1 = np.zeros(P, dtype=np.float32)
    n_sc = float(len(scales))
    for w in scales:
        if P <= 2 * w + 1:
            continue
        dp = xf[w : P - w] - xf[: P - 2 * w]
        dq = xf[2 * w :] - xf[w : P - w]
        c0 = F.cosine_similarity(dp[:, 0].flatten(1), dq[:, 0].flatten(1), dim=-1, eps=1e-6).numpy()
        c1 = F.cosine_similarity(dp[:, 1].flatten(1), dq[:, 1].flatten(1), dim=-1, eps=1e-6).numpy()
        turn_c0[w : P - w] += (1.0 - c0) / n_sc
        turn_c1[w : P - w] += (1.0 - c1) / n_sc

    if P >= 2:
        dv0 = torch.norm(xf[1:, 0] - xf[:-1, 0], dim=-1).mean(dim=-1).numpy()
        dv1 = torch.norm(xf[1:, 1] - xf[:-1, 1], dim=-1).mean(dim=-1).numpy()
        dv = 0.5 * (dv0 / max(float(dv0.mean()), 1e-6) + dv1 / max(float(dv1.mean()), 1e-6))
    else:
        dv = np.zeros(1, dtype=np.float32)
    vel = np.zeros(P, dtype=np.float32)
    if P >= 3:
        vel[1:-1] = 0.5 * (dv[:-1] + dv[1:])
        vel[0], vel[-1] = dv[0], dv[-1]
    elif P == 2:
        vel[0], vel[1] = dv[0], dv[0]

    dwell = np.zeros(P, dtype=np.float32)
    for k in range(3, P - 3):
        loc_m = float(vel[k - 3 : k + 4].mean())
        dwell[k] = max(0.0, 1.0 - vel[k] / max(loc_m, 1e-5))

    score = (
        w_cam0 * _znorm_interior(turn_c0, margin=3)
        + w_cam1 * _znorm_interior(turn_c1, margin=3)
        + w_dwell * _znorm_interior(dwell, margin=3)
    )
    b_ks, b_cs = _detect_d42_peaks_from_score(
        score, z_thresh=z_thresh, min_dist=min_dist, margin=margin, max_peaks=max_peaks
    )
    a_clamp, conf_clamp, a_vs, conf_vs, flags = _resolve_causal_span_from_peaks(
        P, score, b_ks, b_cs, max_seg_s4=max_seg_s4, min_seg_s4=min_seg_s4
    )
    return {
        "P": P,
        "a_clamp": a_clamp,
        "conf_clamp": conf_clamp,
        "a_vsplit": a_vs,
        "conf_vsplit": conf_vs,
        "flags": flags,
        "boundary_ks": b_ks,
        "boundary_conf": b_cs,
    }


def compute_all_causal_prefixes_fast(
    ep_feats: np.ndarray | torch.Tensor,
    *,
    params: Dict[str, Any] = D42_CAUSAL_PARAMS,
    device: Optional[torch.device] = None,
) -> Dict[str, np.ndarray]:
    """Compute exact causal D4.2 context span for EVERY prefix `P in [1..L]` (indexed by `t_end = P - 1`).

    Mathematically IDENTICAL to calling `compute_causal_d42_context_for_prefix(ep_feats[:P])`
    for every `P = 1 .. L`, while computing cosine similarities and frame diffs only ONCE per episode.

    For a fixed-16 chunk `[k_curr .. k_curr+3]` ending at `t_end = min(k_curr + 3, L - 1)`,
    look up index `t_end` in the returned arrays of length `L`.
    """
    if isinstance(ep_feats, np.ndarray):
        xf = torch.from_numpy(np.asarray(ep_feats, dtype=np.float32))
    else:
        xf = ep_feats.detach().float()
    if device is not None:
        xf = xf.to(device=device, non_blocking=True)

    L = int(xf.shape[0])
    scales = tuple(int(w) for w in params["scales"])
    w_cam0 = float(params["w_cam0"])
    w_cam1 = float(params["w_cam1"])
    w_dwell = float(params["w_dwell"])
    z_thresh = float(params["z_thresh"])
    min_dist = int(params["min_dist"])
    margin = int(params["margin"])
    max_peaks = int(params["max_peaks"])
    max_seg_s4 = int(params["max_seg_s4"])
    min_seg_s4 = int(params["min_seg_s4"])
    n_sc = float(len(scales))

    # Precompute scale-wise local turning terms (depend ONLY on [k-w, k, k+w])
    c0_by_w: Dict[int, np.ndarray] = {}
    c1_by_w: Dict[int, np.ndarray] = {}
    with torch.no_grad():
        for w in scales:
            if L > 2 * w + 1:
                dp = xf[w : L - w] - xf[: L - 2 * w]
                dq = xf[2 * w :] - xf[w : L - w]
                c0 = F.cosine_similarity(dp[:, 0].flatten(1), dq[:, 0].flatten(1), dim=-1, eps=1e-6)
                c1 = F.cosine_similarity(dp[:, 1].flatten(1), dq[:, 1].flatten(1), dim=-1, eps=1e-6)
                t0 = np.zeros(L, dtype=np.float32)
                t1 = np.zeros(L, dtype=np.float32)
                t0[w : L - w] = (1.0 - c0.cpu().numpy()) / n_sc
                t1[w : L - w] = (1.0 - c1.cpu().numpy()) / n_sc
                c0_by_w[w] = t0
                c1_by_w[w] = t1

        if L >= 2:
            dv0 = torch.norm(xf[1:, 0] - xf[:-1, 0], dim=-1).mean(dim=-1).cpu().numpy().astype(np.float32)
            dv1 = torch.norm(xf[1:, 1] - xf[:-1, 1], dim=-1).mean(dim=-1).cpu().numpy().astype(np.float32)
        else:
            dv0 = np.zeros(1, dtype=np.float32)
            dv1 = np.zeros(1, dtype=np.float32)

    dv0_cs = np.concatenate([[0.0], np.cumsum(dv0, dtype=np.float64)])
    dv1_cs = np.concatenate([[0.0], np.cumsum(dv1, dtype=np.float64)])

    a_clamp_arr = np.zeros(L, dtype=np.int16)
    conf_clamp_arr = np.zeros(L, dtype=np.float16)
    a_vsplit_arr = np.zeros(L, dtype=np.int16)
    conf_vsplit_arr = np.zeros(L, dtype=np.float16)
    flags_arr = np.zeros(L, dtype=np.uint8)

    for P in range(1, L + 1):
        t_end = P - 1
        if P <= 2 * margin:
            # No interior peaks possible since range(margin, P - margin) is empty
            a_clamp_arr[t_end] = 0
            conf_clamp_arr[t_end] = np.float16(1.0)
            a_vsplit_arr[t_end] = 0
            conf_vsplit_arr[t_end] = np.float16(1.0)
            flags_arr[t_end] = 0
            continue

        turn_c0 = np.zeros(P, dtype=np.float32)
        turn_c1 = np.zeros(P, dtype=np.float32)
        for w in scales:
            if P > 2 * w + 1 and w in c0_by_w:
                turn_c0[w : P - w] += c0_by_w[w][w : P - w]
                turn_c1[w : P - w] += c1_by_w[w][w : P - w]

        m0 = max(float(dv0_cs[P - 1] / (P - 1)), 1e-6)
        m1 = max(float(dv1_cs[P - 1] / (P - 1)), 1e-6)
        dv = 0.5 * (dv0[: P - 1] / m0 + dv1[: P - 1] / m1)

        vel = np.zeros(P, dtype=np.float32)
        vel[1:-1] = 0.5 * (dv[:-1] + dv[1:])
        vel[0], vel[-1] = dv[0], dv[-1]

        vel_cs = np.concatenate([[0.0], np.cumsum(vel, dtype=np.float64)])
        dwell = np.zeros(P, dtype=np.float32)
        ks = np.arange(3, P - 3, dtype=np.int64)
        if len(ks) > 0:
            loc_m = (vel_cs[ks + 4] - vel_cs[ks - 3]) / 7.0
            dwell[ks] = np.maximum(0.0, 1.0 - vel[ks] / np.maximum(loc_m, 1e-5)).astype(np.float32)

        score = (
            w_cam0 * _znorm_interior(turn_c0, margin=3)
            + w_cam1 * _znorm_interior(turn_c1, margin=3)
            + w_dwell * _znorm_interior(dwell, margin=3)
        )
        b_ks, b_cs = _detect_d42_peaks_from_score(
            score, z_thresh=z_thresh, min_dist=min_dist, margin=margin, max_peaks=max_peaks
        )
        ac, cc, av, cv, fl = _resolve_causal_span_from_peaks(
            P, score, b_ks, b_cs, max_seg_s4=max_seg_s4, min_seg_s4=min_seg_s4
        )
        a_clamp_arr[t_end] = ac
        conf_clamp_arr[t_end] = np.float16(cc)
        a_vsplit_arr[t_end] = av
        conf_vsplit_arr[t_end] = np.float16(cv)
        flags_arr[t_end] = fl

    return {
        "a_clamp": a_clamp_arr,
        "conf_clamp": conf_clamp_arr,
        "a_vsplit": a_vsplit_arr,
        "conf_vsplit": conf_vsplit_arr,
        "flags": flags_arr,
    }


def compute_context_reliability(
    ctx_len_s4: np.ndarray,
    bnd_conf: np.ndarray,
    *,
    min_ctx_s4: int = MIN_CTX_FRAMES_S4,
    min_bnd_conf: float = MIN_BND_CONF,
) -> np.ndarray:
    """Compute scalar context reliability in `[0, 1]` with clean fallback (`0.0`) when insufficient/unreliable.

    - `ctx_len_s4 < min_ctx_s4` (e.g. `< 6` s4 = `< 24` raw frames, insufficient context): `0.0` (pure D3 fallback).
    - `bnd_conf < min_bnd_conf` (unreliable weak D4.2 peak): `0.0` (pure D3 fallback).
    - Otherwise smooth confidence in `(0, 1]` combining length ramp (`[min_ctx_s4, min_ctx_s4 + 2]`) and `bnd_conf`.
    """
    ln = np.asarray(ctx_len_s4, dtype=np.float32)
    cf = np.asarray(bnd_conf, dtype=np.float32)
    ok = (ln >= float(min_ctx_s4)) & (cf >= float(min_bnd_conf))
    len_ramp = np.clip(0.75 + 0.25 * (ln - float(min_ctx_s4)) / 2.0, 0.75, 1.0)
    conf_ramp = np.clip(0.80 + 0.20 * (cf - float(min_bnd_conf)) / 0.30, 0.80, 1.0)
    rel = np.where(ok, len_ramp * conf_ramp, 0.0).astype(np.float32)
    return rel


class CausalContextLookup:
    """Fast O(1) lookup of strictly-causal D4.2 context spans for all LIBERO-Gen episodes."""

    def __init__(self, cache_path: Path = DEFAULT_CAUSAL_CTX_CACHE, mode: str = "clamp"):
        self.cache_path = Path(cache_path)
        assert self.cache_path.is_file(), f"Missing causal context cache: {self.cache_path}"
        assert mode in ("clamp", "vsplit"), f"Unsupported causal span mode={mode!r}"
        self.mode = mode
        z = np.load(self.cache_path, allow_pickle=False)
        self.ep_gids = z["ep_gids"].astype(np.int64)
        self.ep_offs = z["ep_offs"].astype(np.int64)
        self.ep_lens = z["ep_lens"].astype(np.int64)
        self.a_clamp = z["a_clamp"].astype(np.int16)
        self.conf_clamp = z["conf_clamp"].astype(np.float16)
        self.a_vsplit = z["a_vsplit"].astype(np.int16)
        self.conf_vsplit = z["conf_vsplit"].astype(np.float16)
        self.flags = z["flags"].astype(np.uint8)
        self.spec = json.loads(str(z["spec_json"].item()))
        self.gid_to_idx: Dict[int, int] = {int(g): i for i, g in enumerate(self.ep_gids.tolist())}

    def get_active_arrays(self, mode: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        m = mode or self.mode
        if m == "clamp":
            return self.a_clamp, self.conf_clamp
        return self.a_vsplit, self.conf_vsplit

    def lookup_batch(
        self,
        gids: np.ndarray,
        k_curr: np.ndarray,
        ep_lens: np.ndarray,
        *,
        mode: Optional[str] = None,
        min_ctx_s4: int = MIN_CTX_FRAMES_S4,
        min_bnd_conf: float = MIN_BND_CONF,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized batch lookup for fixed-16 chunks `[k_curr .. k_curr+3]`.

        Returns:
            a_ctx   : `(B,)` int64 causal start index (`0 <= a_ctx <= k_curr`)
            t_end   : `(B,)` int64 causal end index (`min(k_curr + 3, L - 1)`)
            ctx_len : `(B,)` int64 length `t_end - a_ctx + 1` in `[4, 12]`
            ctx_rel : `(B,)` float32 reliability in `[0, 1]` (`0.0` = pure D3 fallback)
        """
        a_arr, c_arr = self.get_active_arrays(mode)
        B = len(gids)
        t_end = np.minimum(k_curr + CHUNK_FRAMES_S4 - 1, ep_lens - 1).astype(np.int64)
        a_out = np.empty(B, dtype=np.int64)
        c_out = np.empty(B, dtype=np.float32)
        for i in range(B):
            idx = self.gid_to_idx[int(gids[i])]
            off = int(self.ep_offs[idx])
            ln = int(self.ep_lens[idx])
            assert ln == int(ep_lens[i]), f"Length mismatch gid={gids[i]}: {ln} != {ep_lens[i]}"
            te = int(t_end[i])
            a_out[i] = int(a_arr[off + te])
            c_out[i] = float(c_arr[off + te])
        ctx_len = t_end - a_out + 1
        ctx_rel = compute_context_reliability(ctx_len, c_out, min_ctx_s4=min_ctx_s4, min_bnd_conf=min_bnd_conf)
        return a_out, t_end, ctx_len, ctx_rel


def build_causal_context_cache(
    out_path: Path = DEFAULT_CAUSAL_CTX_CACHE,
    *,
    p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
    s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
    device_str: str = "cuda",
) -> Dict[str, Any]:
    """Build strictly-causal D4.2 context cache across ALL 23,310 LIBERO-Gen episodes (purely visual)."""
    ensure_dirs()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")

    t0 = time.monotonic()
    recs: Dict[int, Dict[str, Any]] = {}
    for bm in ("chain", "combination"):
        idx = P4x4ShardIndex(p4x4_cache_dir=p4x4_cache_dir, s4_cache_dir=s4_cache_dir, benchmark=bm)
        for gid, rec in idx.records_by_gid.items():
            recs[int(gid)] = rec

    ordered_gids = sorted(recs.keys(), key=lambda g: (recs[g]["patches_file"], int(recs[g]["offset"])))
    total_frames = sum(int(recs[g]["length"]) for g in ordered_gids)
    n_eps = len(ordered_gids)
    print(
        f"[D8.1CausalCache] Computing strictly-causal D4.2 context spans for {n_eps:,} eps "
        f"({total_frames:,} s4-frames) on {device}...",
        flush=True,
    )

    ep_gids = np.empty(n_eps, dtype=np.int64)
    ep_offs = np.empty(n_eps, dtype=np.int64)
    ep_lens = np.empty(n_eps, dtype=np.int64)
    a_clamp = np.empty(total_frames, dtype=np.int16)
    conf_clamp = np.empty(total_frames, dtype=np.float16)
    a_vsplit = np.empty(total_frames, dtype=np.int16)
    conf_vsplit = np.empty(total_frames, dtype=np.float16)
    flags = np.empty(total_frames, dtype=np.uint8)

    by_shard: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    cur = 0
    for ep_i, g in enumerate(ordered_gids):
        ln = int(recs[g]["length"])
        ep_gids[ep_i] = g
        ep_offs[ep_i] = cur
        ep_lens[ep_i] = ln
        by_shard[recs[g]["patches_file"]].append((ep_i, g))
        cur += ln
    assert cur == total_frames

    done = 0
    for pf in sorted(by_shard.keys()):
        mm = np.load(p4x4_cache_dir / pf, mmap_mode="r")
        for ep_i, g in by_shard[pf]:
            rec = recs[g]
            off_src = int(rec["offset"])
            ln = int(rec["length"])
            off_dst = int(ep_offs[ep_i])
            arr = np.array(mm[off_src : off_src + ln], dtype=np.float16, copy=True)
            res = compute_all_causal_prefixes_fast(arr, params=D42_CAUSAL_PARAMS, device=device)
            a_clamp[off_dst : off_dst + ln] = res["a_clamp"]
            conf_clamp[off_dst : off_dst + ln] = res["conf_clamp"]
            a_vsplit[off_dst : off_dst + ln] = res["a_vsplit"]
            conf_vsplit[off_dst : off_dst + ln] = res["conf_vsplit"]
            flags[off_dst : off_dst + ln] = res["flags"]
            done += 1
            if done % 3000 == 0 or done == n_eps:
                dt = time.monotonic() - t0
                print(f"[D8.1CausalCache] {done:,}/{n_eps:,} eps ({done/max(dt,1e-6):.0f} ep/s, {dt:.1f}s)", flush=True)
        del mm

    spec = {
        "method": "d42_strict_causal_prefix",
        "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in D42_CAUSAL_PARAMS.items()},
        "strictly_causal": True,
        "uses_actions": False,
        "uses_task_ids": False,
        "uses_sim_states": False,
        "n_episodes": n_eps,
        "total_s4_frames": total_frames,
    }
    tmp_path = out_path.with_name(out_path.name + ".tmp.npz")
    np.savez_compressed(
        tmp_path,
        ep_gids=ep_gids,
        ep_offs=ep_offs,
        ep_lens=ep_lens,
        a_clamp=a_clamp,
        conf_clamp=conf_clamp,
        a_vsplit=a_vsplit,
        conf_vsplit=conf_vsplit,
        flags=flags,
        spec_json=np.array(json.dumps(spec)),
    )
    tmp_path.replace(out_path)
    dt = time.monotonic() - t0

    # Summary statistics over valid training positions (t_end in [3 .. L-2])
    lens_clamp, lens_vsplit, rels_clamp, rels_vsplit = [], [], [], []
    for ep_i in range(n_eps):
        o = int(ep_offs[ep_i])
        ln = int(ep_lens[ep_i])
        if ln < CHUNK_FRAMES_S4 + 1:
            continue
        te = np.arange(CHUNK_FRAMES_S4 - 1, ln - 1, dtype=np.int64)
        lc = te - a_clamp[o + te].astype(np.int64) + 1
        lv = te - a_vsplit[o + te].astype(np.int64) + 1
        rc = compute_context_reliability(lc, conf_clamp[o + te])
        rv = compute_context_reliability(lv, conf_vsplit[o + te])
        lens_clamp.append(lc)
        lens_vsplit.append(lv)
        rels_clamp.append(rc)
        rels_vsplit.append(rv)
    lc_all = np.concatenate(lens_clamp)
    lv_all = np.concatenate(lens_vsplit)
    rc_all = np.concatenate(rels_clamp)
    rv_all = np.concatenate(rels_vsplit)

    summary = {
        "cache_path": str(out_path),
        "size_mb": round(out_path.stat().st_size / 1e6, 2),
        "elapsed_sec": round(dt, 1),
        "n_episodes": n_eps,
        "total_s4_frames": total_frames,
        "clamp": {
            "mean_ctx_s4": round(float(lc_all.mean()), 3),
            "median_ctx_s4": float(np.median(lc_all)),
            "p95_ctx_s4": float(np.percentile(lc_all, 95)),
            "min_ctx_s4": int(lc_all.min()),
            "max_ctx_s4": int(lc_all.max()),
            "active_ctx_frac": round(float((rc_all > 0.0).mean()), 4),
            "fallback_d3_frac": round(float((rc_all == 0.0).mean()), 4),
            "mean_rel": round(float(rc_all.mean()), 4),
        },
        "vsplit": {
            "mean_ctx_s4": round(float(lv_all.mean()), 3),
            "median_ctx_s4": float(np.median(lv_all)),
            "p95_ctx_s4": float(np.percentile(lv_all, 95)),
            "min_ctx_s4": int(lv_all.min()),
            "max_ctx_s4": int(lv_all.max()),
            "active_ctx_frac": round(float((rv_all > 0.0).mean()), 4),
            "fallback_d3_frac": round(float((rv_all == 0.0).mean()), 4),
            "mean_rel": round(float(rv_all.mean()), 4),
        },
    }
    atomic_write_json(summary, out_path.with_suffix(".summary.json"))
    print(f"[D8.1CausalCache] Saved {out_path} ({summary['size_mb']} MB) in {dt:.1f}s", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Build strictly-causal D4.2 context cache for D8.1")
    p.add_argument("--out", type=Path, default=DEFAULT_CAUSAL_CTX_CACHE)
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()
    build_causal_context_cache(out_path=args.out, device_str=args.device)


if __name__ == "__main__":
    main()
