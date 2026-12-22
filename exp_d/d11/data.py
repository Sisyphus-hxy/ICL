"""D11 64x4 Multi-Trajectory Multi-Stage Data Pool & Dual-Arm Candidate Pool Constructor.

Strictly pure visual self-supervision: ZERO action, task, object, stage, or simulator
labels ever enter sampling, donor selection, or candidate pool construction (`task_ids_diag`
and `bm_ids_diag` are strictly for read-only logging/diagnostics).

Key design invariants:
  1. 64 trajectories x 4 time-dispersed chunks per step = 256 chunks:
       - Exact D2/D3 dataset mix: 44 Chain trajectories (176 chunks) + 20 Combo trajectories (80 chunks).
       - Each trajectory is partitioned into 4 relative-time quartiles over valid starts `[0, ln - 5]`,
         sampling 1 chunk per quartile so early, mid-early, mid-late, and late/goal-interaction
         regions are all covered without using stage labels.
       - Every chunk also provides its causal 2-frame downstream-aligned Query `query_2f` =
         `[s4[max(k_curr - 1, 0)], s4[k_curr]]` (ZERO frames after `t`, exact match to
         `D2FrozenChunkS5Bank.obs_4x4`).
  2. Strict Dual-Arm Candidate Pool Construction (`build_dual_arm_pools`):
       - Positive donor `j*(i)` is chosen strictly from current 16-frame `clip_curr` via
         frozen Stage-1 `E0` 2D-detrended foreground-pooled view descriptor `e0_view_detrend`
         (Phase 0 verified: 78.3% Combo stage / 73.7% Chain stage / 82.0% Chain obj / 93.3% same-BM,
         62.8% Combo cross-layout / 98.1% Chain cross-layout, bit-identical across Arm A & Arm B!).
       - Arm B (`trajectory_group`): `[j*, its 3 cross-stage sibling chunks from same donor ep e_d]`.
       - Arm A (`independent`): `[j*, 3 distribution-matched chunks from 3 OTHER distinct trajectories]`
         matching Arm B's 3 siblings on `(rel_time, vis_sim_q, motion_energy, beh_sim_q)` so
         positive donor `j*` cannot be identified via order, relative time, motion, or visual anomaly.
       - Random per-query candidate permutation (identical permutation seed for both arms).
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
)
from exp_d.d2.data import D2P4x4DataPool
from exp_d.d3.model import detrend_2d_spatial_position
from exp_d.d10.multiscale_signals import (
    compute_curr_fg_weights,
    extract_curr_context_descriptor,
    pool_zop_views,
)

from . import (
    CHAIN_EPS_PER_BATCH,
    CHUNKS_PER_EPISODE,
    COMBO_EPS_PER_BATCH,
    EPISODES_PER_BATCH,
)


def sample_4_quartile_starts(
    lens: np.ndarray,
    rng: np.random.Generator,
    chunk_len: int = CHUNK_FRAMES_S4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample 4 time-dispersed `(k_curr, k_fut, k_neg, rel_time, quartile_id)` per episode.

    Args:
        lens: `(E,)` episode lengths in s4 frames (`>= chunk_len + 1`).
    Returns:
        Each array has shape `(E, 4)`:
          k_curr     : start s4 frame index in `[0, max(ln - chunk_len - 1, 0)]`
          k_fut      : `min(k_curr + chunk_len, ln - 1)`
          k_neg      : distant same-episode s4 start (`|k_neg - k_curr| >= chunk_len`)
          rel_time   : normalized relative progress in `[0.0, 1.0]`
          quartile_id: `{0, 1, 2, 3}`
    """
    E = len(lens)
    max_curr = np.maximum(lens - chunk_len - 1, 0)  # inclusive upper bound
    max_any = np.maximum(lens - chunk_len, 0)

    k_curr = np.empty((E, 4), dtype=np.int64)
    rel_time = np.empty((E, 4), dtype=np.float32)
    q_ids = np.tile(np.arange(4, dtype=np.int64)[None, :], (E, 1))

    # Vectorized 4-quartile boundaries over `[0, max_curr + 1)`
    n_pos = max_curr + 1  # >= 1
    edges = np.round(np.linspace(0.0, 1.0, 5)[None, :] * n_pos[:, None]).astype(np.int64)  # (E, 5)
    for q in range(4):
        lo = edges[:, q]
        hi = np.maximum(edges[:, q + 1], lo + 1)
        hi = np.minimum(hi, n_pos)
        lo = np.minimum(lo, hi - 1)
        span = np.maximum(hi - lo, 1)
        off = (rng.random(E) * span).astype(np.int64)
        kq = lo + off
        k_curr[:, q] = kq
        rel_time[:, q] = kq.astype(np.float32) / np.maximum(max_curr.astype(np.float32), 1.0)

    k_fut = np.minimum(k_curr + chunk_len, np.maximum(lens[:, None] - 1, 0))

    # Distant same-episode negative clip for LAM
    k_neg = (rng.random((E, 4)) * (max_any[:, None] + 1)).astype(np.int64)
    too_close = np.abs(k_neg - k_curr) < chunk_len
    if too_close.any():
        alt = (k_curr + np.maximum(lens[:, None] // 2, chunk_len)) % np.maximum(max_any[:, None] + 1, 1)
        k_neg = np.where(too_close, alt, k_neg)

    return k_curr, k_fut, k_neg, rel_time, q_ids


class D11DataPool(D2P4x4DataPool):
    """D11 Data Pool extending D2P4x4DataPool with 64x4 multi-stage sampling & 64x4 Val packs."""

    def __init__(
        self,
        *,
        p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
        s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
        val_batches_per_bm: int = 8,
        val_seed: int = 42111,
        share_memory: bool = False,
        storage_device: str = "cpu",
    ):
        super().__init__(
            p4x4_cache_dir=p4x4_cache_dir,
            s4_cache_dir=s4_cache_dir,
            val_clips_per_bm=512,
            val_seed=42123,
            share_memory=share_memory,
            storage_device=storage_device,
        )
        # Build held-out 64x4 Val packs (strictly Val-only, 0 train overlap) with causal query_2f
        self.d11_val_packs = self._build_d11_64x4_val_packs(
            p4x4_cache_dir=Path(p4x4_cache_dir),
            s4_cache_dir=Path(s4_cache_dir),
            n_batches_per_bm=int(val_batches_per_bm),
            seed=int(val_seed),
        )

    def _build_d11_64x4_val_packs(
        self,
        *,
        p4x4_cache_dir: Path,
        s4_cache_dir: Path,
        n_batches_per_bm: int = 8,
        seed: int = 42111,
    ) -> Dict[str, List[Dict[str, torch.Tensor]]]:
        """Build deterministic 64x4 held-out Val batches for Chain, Combo, and Mixed (44+20)."""
        t0 = time.monotonic()
        rng = np.random.default_rng(seed)
        val_ep_feats: Dict[str, Dict[int, Dict[str, Any]]] = {}
        task_base = {"chain": 5000, "combination": 6000}

        for bm in self.benchmarks:
            idx = P4x4ShardIndex(
                p4x4_cache_dir=p4x4_cache_dir,
                s4_cache_dir=s4_cache_dir,
                benchmark=bm,
            )
            train_set = set(self.bm_meta[bm]["gids"].tolist())
            vrecs = [
                r for r in idx.records_by_gid.values()
                if r["split"] == "val" and int(r["length"]) >= CHUNK_FRAMES_S4 + 1
            ]
            vrecs.sort(key=lambda r: (r["patches_file"], int(r["offset"])))
            assert not (set(int(r["ep_id"]) for r in vrecs) & train_set), f"Train/Val overlap in {bm}!"

            v_tasks = sorted({str(r["task"]) for r in vrecs})
            vt2id = {t: task_base[bm] + i for i, t in enumerate(v_tasks)}
            ep_map: Dict[int, Dict[str, Any]] = {}
            mm_cache: Dict[str, np.ndarray] = {}
            for rec in vrecs:
                pf = rec["patches_file"]
                if pf not in mm_cache:
                    mm_cache[pf] = np.load(p4x4_cache_dir / pf, mmap_mode="r")
                off, ln = int(rec["offset"]), int(rec["length"])
                arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
                gid = int(rec["ep_id"])
                ep_map[gid] = {
                    "feats": torch.from_numpy(arr),
                    "length": ln,
                    "task_id": int(vt2id[str(rec["task"])]),
                    "bm_id": 0 if bm == "chain" else 1,
                }
            mm_cache.clear()
            val_ep_feats[bm] = ep_map

        def _make_one_batch(ep_specs: List[Tuple[str, int]]) -> Dict[str, torch.Tensor]:
            E = len(ep_specs)
            lens = np.array([val_ep_feats[bm][g]["length"] for bm, g in ep_specs], dtype=np.int64)
            kc, kf, kn, rtime, qid = sample_4_quartile_starts(lens, rng)
            B = E * CHUNKS_PER_EPISODE
            cc = torch.empty((B, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
            cf = torch.empty((B, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
            q2f = torch.empty((B, 2, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
            ep_ids = torch.empty((B,), dtype=torch.long)
            tids = torch.empty((B,), dtype=torch.long)
            bm_ids = torch.empty((B,), dtype=torch.long)
            step = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)
            for ei, (bm, g) in enumerate(ep_specs):
                ed = val_ep_feats[bm][g]
                f = ed["feats"]
                ln = ed["length"]
                for ci in range(CHUNKS_PER_EPISODE):
                    bi = ei * CHUNKS_PER_EPISODE + ci
                    k0 = int(kc[ei, ci])
                    k1 = int(kf[ei, ci])
                    kp = max(k0 - 1, 0)
                    cc[bi] = f[np.minimum(k0 + step, ln - 1)]
                    cf[bi] = f[np.minimum(k1 + step, ln - 1)]
                    q2f[bi, 0] = f[kp]
                    q2f[bi, 1] = f[k0]
                    ep_ids[bi] = int(g)
                    tids[bi] = int(ed["task_id"])
                    bm_ids[bi] = int(ed["bm_id"])
            return {
                "clip_curr": cc,
                "clip_fut": cf,
                "query_2f": q2f,
                "rel_time": torch.from_numpy(rtime.reshape(B)),
                "quartile_id": torch.from_numpy(qid.reshape(B)),
                "ep_ids": ep_ids,
                "task_ids_diag": tids,
                "bm_ids_diag": bm_ids,
            }

        packs: Dict[str, List[Dict[str, torch.Tensor]]] = {"chain": [], "combination": [], "mixed": []}
        ch_gids = sorted(val_ep_feats["chain"].keys())
        co_gids = sorted(val_ep_feats["combination"].keys())

        for _ in range(n_batches_per_bm):
            sel_ch = rng.choice(ch_gids, size=EPISODES_PER_BATCH, replace=False)
            packs["chain"].append(_make_one_batch([("chain", int(g)) for g in sel_ch]))
            sel_co = rng.choice(co_gids, size=EPISODES_PER_BATCH, replace=False)
            packs["combination"].append(_make_one_batch([("combination", int(g)) for g in sel_co]))
            sel_mx_ch = rng.choice(ch_gids, size=CHAIN_EPS_PER_BATCH, replace=False)
            sel_mx_co = rng.choice(co_gids, size=COMBO_EPS_PER_BATCH, replace=False)
            mx_specs = [("chain", int(g)) for g in sel_mx_ch] + [("combination", int(g)) for g in sel_mx_co]
            packs["mixed"].append(_make_one_batch(mx_specs))

        del val_ep_feats
        print(
            f"[D11DataPool] Built 64x4 held-out Val packs ({n_batches_per_bm} batches x 3 splits) "
            f"in {time.monotonic()-t0:.1f}s",
            flush=True,
        )
        return packs

    def _gather_query_2f(
        self,
        offs: np.ndarray,
        starts: np.ndarray,
    ) -> torch.Tensor:
        """Gather causal 2-frame downstream-aligned Query `[s4[max(k-1, 0)], s4[k]]` -> `(B, 2, 2, 16, 768)`."""
        k_prev = np.maximum(starts - 1, 0)
        pair = np.stack([offs + k_prev, offs + starts], axis=1)  # (B, 2)
        flat_idx = torch.from_numpy(pair.reshape(-1)).to(
            device=self.storage_device, non_blocking=(self.storage_device.type == "cuda")
        )
        return self.feats[flat_idx].reshape(
            len(offs), 2, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM
        )

    def sample_64x4_batch(
        self,
        rng: np.random.Generator,
        *,
        chain_eps: int = CHAIN_EPS_PER_BATCH,
        combo_eps: int = COMBO_EPS_PER_BATCH,
    ) -> Dict[str, torch.Tensor]:
        """Sample 64 distinct trajectories (44 Chain + 20 Combo) x 4 time-dispersed chunks = 256.

        Chunks are ordered cleanly by episode (`b = 4*e + c`, `c in 0..3`) so episode siblings
        live at contiguous slices `[4*e : 4*e+4]`. Episode order is randomly permuted.
        """
        parts_off, parts_len, parts_gid, parts_tid, parts_bm = [], [], [], [], []
        for bm_i, (bm, n_e) in enumerate((("chain", chain_eps), ("combination", combo_eps))):
            m = self.bm_meta[bm]
            sel = rng.choice(len(m["gids"]), size=int(n_e), replace=False)
            parts_off.append(m["offs"][sel])
            parts_len.append(m["lens"][sel])
            parts_gid.append(m["gids"][sel])
            parts_tid.append(m["tids"][sel])
            parts_bm.append(np.full(int(n_e), bm_i, dtype=np.int64))

        offs_e = np.concatenate(parts_off, axis=0)
        lens_e = np.concatenate(parts_len, axis=0)
        gids_e = np.concatenate(parts_gid, axis=0)
        tids_e = np.concatenate(parts_tid, axis=0)
        bms_e = np.concatenate(parts_bm, axis=0)

        E = len(offs_e)
        perm_e = rng.permutation(E)
        offs_e, lens_e, gids_e, tids_e, bms_e = (
            offs_e[perm_e], lens_e[perm_e], gids_e[perm_e], tids_e[perm_e], bms_e[perm_e]
        )

        kc, kf, kn, rtime, qid = sample_4_quartile_starts(lens_e, rng)

        # Expand episode arrays to (E * 4,) keeping contiguous 4-chunk episode groups
        B = E * CHUNKS_PER_EPISODE
        offs = np.repeat(offs_e, CHUNKS_PER_EPISODE)
        lens = np.repeat(lens_e, CHUNKS_PER_EPISODE)
        gids = np.repeat(gids_e, CHUNKS_PER_EPISODE)
        tids = np.repeat(tids_e, CHUNKS_PER_EPISODE)
        bms = np.repeat(bms_e, CHUNKS_PER_EPISODE)

        kc_f = kc.reshape(B)
        kf_f = kf.reshape(B)
        kn_f = kn.reshape(B)

        cc = self._gather_clips(offs, lens, kc_f)
        cf = self._gather_clips(offs, lens, kf_f)
        cn = self._gather_clips(offs, lens, kn_f)
        q2f = self._gather_query_2f(offs, kc_f)

        return {
            "clip_curr": cc,
            "clip_fut": cf,
            "clip_neg": cn,
            "query_2f": q2f,
            "rel_time": torch.from_numpy(rtime.reshape(B)),
            "quartile_id": torch.from_numpy(qid.reshape(B)),
            "ep_ids": torch.from_numpy(gids),
            "task_ids_diag": torch.from_numpy(tids),
            "bm_ids_diag": torch.from_numpy(bms),
        }


# ---------------------------------------------------------------------------
# Pure-Visual Label-Free Donor Matcher & Strict Dual-Arm Candidate Pool Builder
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_frozen_e0_matcher_features(
    z0_curr: torch.Tensor,
    clip_curr: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Compute strictly current-block (`clip_curr` ONLY) pure-visual descriptors for pool building.

    Args:
        z0_curr  : `(B, 32, 384)` frozen Stage-1 Anchor `E0(clip_curr).z_op` (stop-grad!).
        clip_curr: `(B, 4, 2, 16, 768)` current 16-frame frozen DINO chunk (ZERO `clip_fut`!).
    Returns:
        dict with:
          `beh_desc`      : `(B, 768)` L2-normalized `e0_view_detrend` (Phase 0 winner!)
          `vis_ctx_desc`  : `(B, 2304)` L2-normalized frame-0 static DINO context descriptor
          `motion_energy` : `(B,)` standardized current-block DINO motion intensity
          `fg_w_all`      : `(B, 32)` current-block foreground weights (for BG-dependence audit)
    """
    B = clip_curr.shape[0]
    dev = clip_curr.device
    cc = clip_curr.detach().float()
    w_all, w_c0, w_c1 = compute_curr_fg_weights(cc)

    # 2D-detrended frozen Stage-1 E0 z_op pooled per camera (Phase 0 best label-free matcher!)
    sp32 = torch.arange(NUM_SPATIAL_TOKENS, device=dev) % NUM_PATCHES_4X4
    sp_b = sp32.unsqueeze(0).expand(B, -1).reshape(B * NUM_SPATIAL_TOKENS)
    z_det = detrend_2d_spatial_position(
        z0_curr.detach().float().reshape(B * NUM_SPATIAL_TOKENS, OP_DIM), sp_b
    ).reshape(B, NUM_SPATIAL_TOKENS, OP_DIM)
    v = pool_zop_views(z_det, cc, w_all=w_all, w_cam0=w_c0, w_cam1=w_c1)
    c0 = F.normalize(v["cam0"], dim=-1, eps=1e-6)
    c1 = F.normalize(v["cam1"], dim=-1, eps=1e-6)
    beh_desc = F.normalize(torch.cat([c0, c1], dim=-1), dim=-1, eps=1e-6)

    # Frame-0 static context descriptor (for Arm A visual similarity distribution matching)
    vis_ctx_desc = extract_curr_context_descriptor(cc)

    # Standardized current-block DINO motion energy
    x_n = F.normalize(cc, dim=-1, eps=1e-6)
    step_e = (x_n[:, 1:] - x_n[:, :-1]).norm(dim=-1).mean(dim=(1, 2, 3))
    net_e = (x_n[:, 3] - x_n[:, 0]).norm(dim=-1).mean(dim=(1, 2))
    me_raw = 0.5 * step_e + 0.5 * net_e
    me_std = (me_raw - me_raw.mean()) / me_raw.std(unbiased=False).clamp_min(1e-4)

    return {
        "beh_desc": beh_desc,
        "vis_ctx_desc": vis_ctx_desc,
        "motion_energy": me_std,
        "fg_w_all": w_all,
    }


@torch.no_grad()
def build_dual_arm_pools(
    z0_curr: torch.Tensor,
    clip_curr: torch.Tensor,
    ep_ids: torch.Tensor,
    rel_time: torch.Tensor,
    quartile_id: torch.Tensor,
    *,
    perm_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Construct STRICTLY matched Arm B (`trajectory_group`) & Arm A (`independent`) 4-chunk pools.

    Assumes 64x4 batch structure where each trajectory has 4 contiguous chunks (`B = 4 * E`),
    OR handles arbitrary episodes with 4 chunks each via `ep_ids`.
    Both arms receive:
      - The EXACT same cross-trajectory positive donor `pos_idx (B,)`.
      - The EXACT same random candidate-slot permutation `perm (B, 4)` so positive donor slot
        is uniformly distributed across `{0, 1, 2, 3}` with zero order leakage.
    Arm A's 3 independent candidates come from 3 distinct trajectories (all `!= ep_q` and `!= ep_pos`)
    and are chosen greedily per sibling slot `s != q_pos` to jointly match Arm B sibling `b_s` on:
      (1) relative time `rel_time` (exact same quartile `s`),
      (2) static visual context similarity to Query `vis_sim_q`,
      (3) dynamic motion intensity `motion_energy`,
      (4) behavior similarity to Query `beh_sim_q` (keeping identical margin below `pos_idx`).
    """
    B = clip_curr.shape[0]
    dev = clip_curr.device
    assert B % CHUNKS_PER_EPISODE == 0, f"Expected B divisible by 4, got {B}"
    E = B // CHUNKS_PER_EPISODE

    # Verify contiguous 4-chunk episode grouping (fast vectorized sibling indexing!)
    ep_e = ep_ids.view(E, CHUNKS_PER_EPISODE)
    assert bool((ep_e == ep_e[:, :1]).all().item()), "Expected contiguous 4-chunk episode groups!"

    feats = compute_frozen_e0_matcher_features(z0_curr, clip_curr)
    beh = feats["beh_desc"]         # (B, 768)
    vis = feats["vis_ctx_desc"]     # (B, 2304)
    me = feats["motion_energy"]     # (B,)
    rt = rel_time.to(device=dev, dtype=torch.float32)
    qid = quartile_id.to(device=dev, dtype=torch.long)

    # 1. Select cross-trajectory positive donor j*(i) via frozen E0 e0_view_detrend
    beh_sim = beh @ beh.T  # (B, B)
    vis_sim = vis @ vis.T  # (B, B)
    diff_ep = ep_ids[:, None] != ep_ids[None, :]
    pos_idx = beh_sim.masked_fill(~diff_ep, -1e9).argmax(dim=-1)  # (B,)

    q_ep_grp = torch.arange(B, device=dev) // CHUNKS_PER_EPISODE
    d_ep_grp = pos_idx // CHUNKS_PER_EPISODE
    d_slot = pos_idx % CHUNKS_PER_EPISODE  # (B,) in {0,1,2,3}

    # 2. Arm B (Trajectory-Group): [pos_idx, 3 siblings from same donor trajectory d_ep_grp]
    # Canonical ordering before permutation: slot 0 = positive donor, slots 1..3 = the 3 siblings
    # ordered by quartile 0..3 excluding d_slot
    all_slots = torch.arange(CHUNKS_PER_EPISODE, device=dev)[None, :].expand(B, -1)  # (B, 4)
    sib_mask = all_slots != d_slot[:, None]  # (B, 4), exactly 3 True per row
    sib_slots = all_slots[sib_mask].view(B, 3)  # (B, 3)
    sib_idx_group = d_ep_grp[:, None] * CHUNKS_PER_EPISODE + sib_slots  # (B, 3)
    canon_group = torch.cat([pos_idx[:, None], sib_idx_group], dim=1)  # (B, 4), col 0 = pos

    # 3. Arm A (Independent-Pool): [pos_idx, 3 distribution-matched candidates from 3 OTHER eps]
    # For each of the 3 sibling positions m in {0, 1, 2}, pick one chunk from a distinct trajectory
    # (ep != q_ep, ep != d_ep, ep != previously chosen independent eps) with same quartile `sib_slots[:, m]`
    # minimizing joint distribution discrepancy on (rel_time, vis_sim_q, motion_energy, beh_sim_q).
    used_ep = torch.zeros((B, E), device=dev, dtype=torch.bool)
    row_ar = torch.arange(B, device=dev)
    used_ep[row_ar, q_ep_grp] = True
    used_ep[row_ar, d_ep_grp] = True

    cand_ep_grp = torch.arange(B, device=dev) // CHUNKS_PER_EPISODE  # (B,)
    indep_cols: List[torch.Tensor] = []

    for m in range(3):
        bs = sib_idx_group[:, m]        # (B,) Arm B's m-th sibling
        target_q = qid[bs]              # (B,) quartile of b_s
        target_rt = rt[bs]              # (B,)
        target_me = me[bs]              # (B,)
        target_vs = vis_sim[row_ar, bs] # (B,)
        target_bs = beh_sim[row_ar, bs] # (B,)

        # Valid candidates: unused episode AND matching quartile
        ep_avail = ~used_ep[:, cand_ep_grp]  # (B, B)
        same_q = qid[None, :] == target_q[:, None]  # (B, B)
        valid_c = ep_avail & same_q
        # Fallback to any unused episode if quartile mask ever empty (should never happen in 64x4)
        empty = ~valid_c.any(dim=1)
        if empty.any():
            valid_c = torch.where(empty[:, None], ep_avail, valid_c)

        # Normalized L2 matching cost across (rel_time, vis_sim_q, motion_energy, beh_sim_q)
        c_rt = ((rt[None, :] - target_rt[:, None]) / 0.15).square()
        c_vs = ((vis_sim - target_vs[:, None]) / 0.08).square()
        c_me = ((me[None, :] - target_me[:, None]) / 0.60).square()
        c_bs = ((beh_sim - target_bs[:, None]) / 0.10).square()
        # Prevent picking a chunk that beats or ties pos_idx in behavior similarity
        pos_bs = beh_sim[row_ar, pos_idx][:, None]
        c_margin = F.relu(beh_sim - (pos_bs - 0.02)).square() * 25.0

        cost = c_rt + 1.5 * c_vs + 0.8 * c_me + 1.2 * c_bs + c_margin
        cost = cost.masked_fill(~valid_c, 1e9)
        chosen = cost.argmin(dim=-1)  # (B,)
        indep_cols.append(chosen)
        used_ep[row_ar, chosen // CHUNKS_PER_EPISODE] = True

    sib_idx_indep = torch.stack(indep_cols, dim=1)  # (B, 3)
    canon_indep = torch.cat([pos_idx[:, None], sib_idx_indep], dim=1)  # (B, 4), col 0 = pos

    # 4. Random candidate-slot permutation (identical for BOTH arms -> zero order leakage!)
    gen = torch.Generator(device=dev)
    if perm_seed is not None:
        gen.manual_seed(int(perm_seed))
    else:
        gen.manual_seed(int(torch.randint(0, 2**31 - 1, (1,)).item()))
    rand_keys = torch.rand((B, CHUNKS_PER_EPISODE), generator=gen, device=dev)
    perm = rand_keys.argsort(dim=-1)  # (B, 4)

    pool_group = torch.gather(canon_group, 1, perm)  # (B, 4)
    pool_indep = torch.gather(canon_indep, 1, perm)  # (B, 4)
    # Track where canonical col 0 (positive donor j*) landed after permutation (diagnostics ONLY!)
    pos_slot_in_pool = (perm == 0).long().argmax(dim=-1)  # (B,) in {0, 1, 2, 3}

    # Shuffled control pool: 4 random chunks from 4 distinct episodes != q_ep
    shuf_cols: List[torch.Tensor] = []
    used_sh = torch.zeros((B, E), device=dev, dtype=torch.bool)
    used_sh[row_ar, q_ep_grp] = True
    for m in range(CHUNKS_PER_EPISODE):
        ep_av = ~used_sh[:, cand_ep_grp]
        rnd_sc = torch.rand((B, B), generator=gen, device=dev).masked_fill(~ep_av, -1.0)
        ch_m = rnd_sc.argmax(dim=-1)
        shuf_cols.append(ch_m)
        used_sh[row_ar, ch_m // CHUNKS_PER_EPISODE] = True
    pool_shuffled = torch.stack(shuf_cols, dim=1)  # (B, 4)

    # Distribution-matching audit stats (Arm A distractors vs Arm B siblings)
    dist_audit = {
        "abs_diff_rel_time": float((rt[sib_idx_indep] - rt[sib_idx_group]).abs().mean().item()),
        "abs_diff_vis_sim_q": float((vis_sim[row_ar[:, None], sib_idx_indep] - vis_sim[row_ar[:, None], sib_idx_group]).abs().mean().item()),
        "abs_diff_motion_e": float((me[sib_idx_indep] - me[sib_idx_group]).abs().mean().item()),
        "abs_diff_beh_sim_q": float((beh_sim[row_ar[:, None], sib_idx_indep] - beh_sim[row_ar[:, None], sib_idx_group]).abs().mean().item()),
        "pos_beh_sim_mean": float(beh_sim[row_ar, pos_idx].mean().item()),
        "group_sib_beh_sim_mean": float(beh_sim[row_ar[:, None], sib_idx_group].mean().item()),
        "indep_sib_beh_sim_mean": float(beh_sim[row_ar[:, None], sib_idx_indep].mean().item()),
        "pos_vis_sim_mean": float(vis_sim[row_ar, pos_idx].mean().item()),
        "group_sib_vis_sim_mean": float(vis_sim[row_ar[:, None], sib_idx_group].mean().item()),
        "indep_sib_vis_sim_mean": float(vis_sim[row_ar[:, None], sib_idx_indep].mean().item()),
    }

    return {
        "pos_idx": pos_idx,
        "pool_group": pool_group,
        "pool_indep": pool_indep,
        "pool_shuffled": pool_shuffled,
        "pos_slot_in_pool": pos_slot_in_pool,
        "perm": perm,
        "vis_sim_mat": vis_sim,
        "fg_w_all": feats["fg_w_all"],
        "dist_audit": dist_audit,
    }
