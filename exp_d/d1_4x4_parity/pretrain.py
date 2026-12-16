#!/usr/bin/env python3
"""Stage 1 (`D1`) 100% Unlabeled Video Pretraining, Mandatory Offline Gate, and Frozen `(4, 768)` Cache Export.

Pretrains `ParityAnchorPromptPooler4x4` strictly on 100% unlabeled LIBERO-Gen train videos
(`combination` train 6,090 eps + `chain` train 13,995 eps = 20,085 eps; ZERO val/test, ZERO actions,
ZERO task labels) for `16,000` steps (`B = 256` distinct trajectories x 2 adjacent chunks `(m, m+1)`
= `N = 512` chunks/step, `BF16` forward + `FP32` loss, `dropout = 0.0`):
  - Arm 1 (`d1_4x4_parity_single`): `L_vic + L_self_dyn + L_inv_dyn`
  - Arm 2 (`d1_4x4_parity_cross`) : Arm 1 + `L_x_reuse + 0.1 * L_proj_nce` (disposable `g_phi` discarded at export)

Data streaming:
  - Loads all 20,085 train episodes sequentially by `(patches_file, offset)` ONCE into anonymous CPU
    RAM (`53.71 GB` FP16; immune to file-backed page-cache eviction) and uses a background thread with
    double-buffered pinned staging tensors (`100 MB` each) to overlap CPU gather & H2D copy with GPU
    compute. Supports `--arms single cross` to reuse the single RAM load across both arms.
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.diffusion import EMAModel
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e7.train import get_cosine_schedule_with_min_ratio

from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d1_4x4_parity import (
    ARM1_NAME,
    ARM2_NAME,
    CHUNK_FRAMES_S4,
    D1_OUTPUT_DIR,
    DEFAULT_BETA1,
    DEFAULT_BETA2,
    DEFAULT_SEED,
    DEMO_LATENT_SLOTS,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    DYN_HIDDEN_DIM,
    GATE_MAX_PARITY_ERR,
    GATE_MIN_ERANK_OP,
    GATE_MIN_EVAL_STD,
    LAMBDA_COV,
    LAMBDA_INV_DYN,
    LAMBDA_NEG_MARGIN,
    LAMBDA_PROJ_NCE,
    LAMBDA_SELF_DYN,
    LAMBDA_VAR,
    LAMBDA_X_REUSE,
    NEG_MARGIN,
    NEG_MAX_COS_Q,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    PARITY_HALF_DIM,
    POOLER_HEADS,
    PRETRAIN_BATCH_TRAJS,
    PRETRAIN_EMA_DECAY,
    PRETRAIN_GRAD_CLIP,
    PRETRAIN_LR,
    PRETRAIN_MIN_LR,
    PRETRAIN_TOTAL_STEPS,
    PRETRAIN_WARMUP_STEPS,
    PRETRAIN_WEIGHT_DECAY,
    PROJ_HIDDEN_DIM,
    PROJ_OUT_DIM,
    QUEUE_SIZE,
    RETR_TEMP,
    TOP_K_BORROW,
    Z_FLAT_DIM,
)
from exp_d.d1_4x4_parity.parity_encoder import (
    CrossDemoFIFOQueue,
    DisposableOpProjector,
    InverseDynamicsHead,
    ParityAnchorPromptPooler4x4,
    ZeroGatedForwardHead,
    compute_cross_reuse_losses,
    compute_d1_vicreg_loss,
    compute_erank_cov,
    compute_erank_svd,
)


def parse_combo_ab(task: str) -> Tuple[str, str]:
    t_name = str(task).split("/")[-1]
    a, b = t_name.split("_and_place_it_")
    return a.replace("pick_up_the_black_bowl_", ""), b


class UnlabeledP4x4TrainPool:
    """Resident pool of 100% unlabeled LIBERO-Gen train videos (`combination` + `chain`).

    Supports direct GPU VRAM residency (`storage_device = cuda`, ~50.0 GiB on 85.6 GB RTX 6000D,
    <1 GB host CPU RAM, zero PCIe transfer during training) or anonymous CPU RAM fallback.

    Guarantees:
      - Strictly `split == "train"` episodes ONLY (ZERO val, ZERO test, ZERO actions, ZERO task labels).
      - Sequential shard reads coalesced by `(patches_file, offset)` in bounded slabs (`<= 2048` frames
        = `~100 MB` temporary CPU buffer).
      - Balanced trajectory sampling: each step draws `B/2` distinct Combination trajectories +
        `B/2` distinct Chain trajectories (all `B` trajectories strictly distinct per step) and
        one random consecutive chunk pair `(m, m+1)` per trajectory.
      - Last-frame repeat for tail chunks (zero artificial zero-vectors -> exact parity on all chunks).
    """

    def __init__(
        self,
        *,
        p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
        s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
        benchmarks: Tuple[str, ...] = ("combination", "chain"),
        storage_device: torch.device = torch.device("cpu"),
    ):
        self.p4x4_cache_dir = Path(p4x4_cache_dir)
        self.benchmarks = tuple(benchmarks)
        self.storage_device = torch.device(storage_device)
        t0 = time.monotonic()

        all_recs: Dict[int, Dict[str, Any]] = {}
        ep_ids_by_bm: Dict[str, List[int]] = {bm: [] for bm in self.benchmarks}

        for bm in self.benchmarks:
            idx = P4x4ShardIndex(
                p4x4_cache_dir=self.p4x4_cache_dir,
                s4_cache_dir=s4_cache_dir,
                benchmark=bm,
            )
            for gid, rec in idx.records_by_gid.items():
                if rec["split"] != "train":
                    continue
                ln = int(rec["length"])
                n_chunks = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
                if n_chunks < 2:
                    continue
                all_recs[gid] = rec
                ep_ids_by_bm[bm].append(gid)

        ordered = sorted(
            all_recs.keys(),
            key=lambda g: (all_recs[g]["patches_file"], int(all_recs[g]["offset"])),
        )
        total_frames = sum(int(all_recs[g]["length"]) for g in ordered)
        total_gb = total_frames * NUM_CAMERAS * NUM_PATCHES_4X4 * DINO_DIM * 2 / 1e9
        dst_lbl = str(self.storage_device)
        print(
            f"[D1TrainPool] Loading {len(ordered):,} unlabeled train eps "
            f"({total_frames:,} s4-frames, {total_gb:.2f} GB FP16) sequentially into {dst_lbl}...",
            flush=True,
        )

        self.feats = torch.empty(
            (total_frames, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM),
            dtype=torch.float16,
            device=self.storage_device,
        )

        by_shard: Dict[str, List[int]] = defaultdict(list)
        for g in ordered:
            by_shard[all_recs[g]["patches_file"]].append(g)

        loc: Dict[int, Tuple[int, int]] = {}
        cur = 0
        for pf in sorted(by_shard.keys()):
            sgids = by_shard[pf]
            mm = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
            i = 0
            n_g = len(sgids)
            while i < n_g:
                g0 = sgids[i]
                r_off = int(all_recs[g0]["offset"])
                r_end = r_off + int(all_recs[g0]["length"])
                run_gs = [g0]
                i += 1
                while i < n_g:
                    gn = sgids[i]
                    n_off = int(all_recs[gn]["offset"])
                    n_len = int(all_recs[gn]["length"])
                    if n_off == r_end and (n_off + n_len - r_off) <= 2048:
                        r_end = n_off + n_len
                        run_gs.append(gn)
                        i += 1
                    else:
                        break
                span = r_end - r_off
                arr = np.array(mm[r_off:r_end], dtype=np.float16, copy=True)
                self.feats[cur : cur + span].copy_(torch.from_numpy(arr), non_blocking=False)
                del arr
                for rg in run_gs:
                    rl = int(all_recs[rg]["length"])
                    loc[rg] = (cur, rl)
                    cur += rl
            del mm
        assert cur == total_frames

        # Per-benchmark episode lookup arrays for fast vectorized sampling
        self.bm_data: Dict[str, Dict[str, np.ndarray]] = {}
        total_pairs = 0
        for bm in self.benchmarks:
            gids = sorted(ep_ids_by_bm[bm])
            offs = np.array([loc[g][0] for g in gids], dtype=np.int64)
            lens = np.array([loc[g][1] for g in gids], dtype=np.int64)
            n_chunks = (lens + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
            n_pairs = n_chunks - 1
            total_pairs += int(n_pairs.sum())
            self.bm_data[bm] = {
                "gids": np.array(gids, dtype=np.int64),
                "offs": offs,
                "lens": lens,
                "n_pairs": n_pairs,
            }
        self.total_eps = len(ordered)
        self.total_pairs = total_pairs
        dt = max(time.monotonic() - t0, 1e-6)
        print(
            f"[D1TrainPool] Ready in {dt:.1f}s ({total_gb/dt:.2f} GB/s) | "
            + " | ".join(
                f"{bm}: {len(self.bm_data[bm]['gids']):,} eps ({int(self.bm_data[bm]['n_pairs'].sum()):,} pairs)"
                for bm in self.benchmarks
            ),
            flush=True,
        )

    def sample_batch_indices(
        self, batch_trajs: int, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample `batch_trajs` distinct trajectories (balanced across benchmarks) & consecutive pairs `(m, m+1)`."""
        n_bm = len(self.benchmarks)
        counts = [batch_trajs // n_bm] * n_bm
        counts[-1] += batch_trajs - sum(counts)

        f_m_parts, f_n_parts, ep_parts = [], [], []
        f_offs = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)[None, :]  # (1, 4)

        for bm, cnt in zip(self.benchmarks, counts):
            bd = self.bm_data[bm]
            n_ep = len(bd["gids"])
            sel = rng.choice(n_ep, size=cnt, replace=(cnt > n_ep))
            gids = bd["gids"][sel]
            offs = bd["offs"][sel]
            lens = bd["lens"][sel]
            n_pairs = bd["n_pairs"][sel]
            # Uniform random pair index `m in [0, n_pairs - 1]` for each selected trajectory
            m_idx = (rng.random(cnt) * n_pairs).astype(np.int64)
            m_idx = np.minimum(m_idx, n_pairs - 1)

            f_m = np.minimum(m_idx[:, None] * CHUNK_FRAMES_S4 + f_offs, (lens - 1)[:, None]) + offs[:, None]
            f_n = np.minimum((m_idx + 1)[:, None] * CHUNK_FRAMES_S4 + f_offs, (lens - 1)[:, None]) + offs[:, None]
            f_m_parts.append(f_m)
            f_n_parts.append(f_n)
            ep_parts.append(gids)

        return (
            np.concatenate(f_m_parts, axis=0),  # (B, 4)
            np.concatenate(f_n_parts, axis=0),  # (B, 4)
            np.concatenate(ep_parts, axis=0),  # (B,)
        )

    def iter_prefetched_batches(
        self,
        total_steps: int,
        batch_trajs: int,
        seed: int,
        *,
        pin_memory: bool = True,
    ):
        """Yield `(step, chunks, ep_ids)`: direct GPU gather when GPU-resident, else pinned prefetch."""
        if self.storage_device.type == "cuda":
            rng = np.random.default_rng(seed)
            for step in range(1, total_steps + 1):
                fm_np, fn_np, ep_np = self.sample_batch_indices(batch_trajs, rng)
                idx_all = torch.from_numpy(
                    np.concatenate([fm_np, fn_np], axis=0).reshape(-1)
                ).to(device=self.storage_device, non_blocking=True)
                gathered = self.feats.index_select(0, idx_all).view(
                    2 * batch_trajs, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM
                )
                ep_t = torch.from_numpy(ep_np).to(device=self.storage_device, non_blocking=True)
                yield step, gathered, ep_t
            return

        q_out: "queue.Queue[Any]" = queue.Queue(maxsize=3)
        stop_evt = threading.Event()
        err_box: List[BaseException] = []

        def _producer() -> None:
            try:
                rng = np.random.default_rng(seed)
                for step in range(1, total_steps + 1):
                    if stop_evt.is_set():
                        break
                    fm_np, fn_np, ep_np = self.sample_batch_indices(batch_trajs, rng)
                    idx_all = torch.from_numpy(np.concatenate([fm_np, fn_np], axis=0).reshape(-1))
                    gathered = self.feats.index_select(0, idx_all).view(
                        2 * batch_trajs, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM
                    )
                    if pin_memory:
                        gathered = gathered.pin_memory()
                    ep_t = torch.from_numpy(ep_np)
                    if pin_memory:
                        ep_t = ep_t.pin_memory()
                    q_out.put((step, gathered, ep_t))
            except BaseException as exc:
                err_box.append(exc)
            finally:
                q_out.put(None)

        th = threading.Thread(target=_producer, daemon=True)
        th.start()
        try:
            while True:
                item = q_out.get()
                if item is None:
                    if err_box:
                        raise err_box[0]
                    break
                yield item
        finally:
            stop_evt.set()
            # Drain to unblock producer if exiting early
            while not q_out.empty():
                try:
                    q_out.get_nowait()
                except queue.Empty:
                    break
            th.join(timeout=5.0)


@torch.inference_mode()
def evaluate_offline_encoder_gate(
    *,
    arm_name: str,
    encoder: ParityAnchorPromptPooler4x4,
    fwd_head: ZeroGatedForwardHead,
    projector: Optional[DisposableOpProjector],
    device: torch.device,
    p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
    s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
    train_tail_reuse_stats: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Mandatory Gate 1 (16K `.eval()`):
      1. Exact parity assertion: `max ||z_op(V) + z_op(V_rev)||_2 < 1e-4` & static `||z_op||_2 < 1e-4`.
      2. `eval_std(z_ctx) >= 0.80`, `eval_std(z_op) >= 0.80`, `eRank(z_op) >= 60.0`.
      3. Combination Zero-Shot X-Ray (`Pick->A@1`, `Trans->B@1/@5`, `Trans A_leak`, `Place->B@1`)
         on `z_ctx`, `z_op`, and (Arm 2) `q_m` — both standard E42/E43 `test -> val` and `val -> val` LOO.
      4. Arm 2 held-out validation `u_mean`, `u > 0.05` fraction, and `DD = mean(err_neg) / mean(err_cross)`.
    """
    t0 = time.monotonic()
    encoder.eval()
    fwd_head.eval()
    if projector is not None:
        projector.eval()

    combo_idx = P4x4ShardIndex(
        p4x4_cache_dir=p4x4_cache_dir, s4_cache_dir=s4_cache_dir, benchmark="combination"
    )
    chain_idx = P4x4ShardIndex(
        p4x4_cache_dir=p4x4_cache_dir, s4_cache_dir=s4_cache_dir, benchmark="chain"
    )

    combo_val_gids = sorted(g for g, r in combo_idx.records_by_gid.items() if r["split"] == "val")
    combo_test_gids = sorted(g for g, r in combo_idx.records_by_gid.items() if r["split"] == "test")
    chain_val_gids = sorted(g for g, r in chain_idx.records_by_gid.items() if r["split"] == "val")[:400]

    # Helper to encode a set of episodes cleanly in FP32 eval mode
    def _encode_eps(
        shard_idx: P4x4ShardIndex, gids: Sequence[int]
    ) -> Dict[int, Dict[str, torch.Tensor]]:
        buf, loc = shard_idx.load_episodes_to_gpu(list(gids), device=device)
        out: Dict[int, Dict[str, torch.Tensor]] = {}
        f_offs = torch.arange(CHUNK_FRAMES_S4, device=device, dtype=torch.long)[None, :]

        # Batch episodes together into chunks of 512 for fast FP32 eval
        ep_chunks_meta: List[Tuple[int, int]] = []
        chunk_tensors: List[torch.Tensor] = []
        for g in gids:
            off, ln = loc[g]
            m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
            f_idx = (
                torch.arange(m, device=device, dtype=torch.long)[:, None] * CHUNK_FRAMES_S4 + f_offs
            ).clamp_max(ln - 1) + off
            chunk_tensors.append(buf[f_idx])  # (m, 4, 2, 16, 768) fp16
            ep_chunks_meta.append((g, m))

        all_c = torch.cat(chunk_tensors, dim=0)
        tot_c = int(all_c.shape[0])
        zc_list, zo_list, q_list = [], [], []
        for s in range(0, tot_c, 512):
            e = min(s + 512, tot_c)
            ct = all_c[s:e].float()
            zc, zo, _ = encoder(ct)
            zc_list.append(zc.float().cpu())
            zo_list.append(zo.float().cpu())
            if projector is not None:
                q_list.append(projector(zo.float()).float().cpu())
        zc_cat = torch.cat(zc_list, dim=0)
        zo_cat = torch.cat(zo_list, dim=0)
        q_cat = torch.cat(q_list, dim=0) if projector is not None else None

        # Exact antisymmetry & static-clip invariance check on first 256 chunks
        n_chk = min(256, tot_c)
        sample_v = all_c[:n_chk].float()
        _, zo_f, _ = encoder(sample_v)
        _, zo_r, _ = encoder(torch.flip(sample_v, dims=[1]))
        max_parity_err = float((zo_f + zo_r).reshape(n_chk, -1).norm(dim=-1).max().item())

        sample_static = sample_v[:, :1].expand(-1, CHUNK_FRAMES_S4, -1, -1, -1).contiguous()
        _, zo_static, _ = encoder(sample_static)
        max_static_err = float(zo_static.reshape(n_chk, -1).norm(dim=-1).max().item())

        cur = 0
        for g, m in ep_chunks_meta:
            d_ep = {
                "z_ctx": zc_cat[cur : cur + m],
                "z_op": zo_cat[cur : cur + m],
            }
            if q_cat is not None:
                d_ep["q_m"] = q_cat[cur : cur + m]
            out[g] = d_ep
            cur += m
        del buf, all_c, chunk_tensors
        return out, max_parity_err, max_static_err

    combo_val_enc, par_err_c, stat_err_c = _encode_eps(combo_idx, combo_val_gids)
    combo_test_enc, _, _ = _encode_eps(combo_idx, combo_test_gids)
    chain_val_enc, par_err_g, stat_err_g = _encode_eps(chain_idx, chain_val_gids)

    max_parity_err = max(par_err_c, par_err_g)
    max_static_err = max(stat_err_c, stat_err_g)

    # 1. Held-out std & eRank (both Combination val and pooled Combo+Chain val)
    zc_combo_all = torch.cat([combo_val_enc[g]["z_ctx"] for g in combo_val_gids], dim=0)
    zo_combo_all = torch.cat([combo_val_enc[g]["z_op"] for g in combo_val_gids], dim=0)
    zc_pool_all = torch.cat(
        [zc_combo_all] + [chain_val_enc[g]["z_ctx"] for g in chain_val_gids], dim=0
    )
    zo_pool_all = torch.cat(
        [zo_combo_all] + [chain_val_enc[g]["z_op"] for g in chain_val_gids], dim=0
    )

    eval_std_ctx_pool = float(zc_pool_all.std(dim=0, correction=1).mean().item())
    eval_std_op_pool = float(zo_pool_all.std(dim=0, correction=1).mean().item())
    eval_std_ctx_combo = float(zc_combo_all.std(dim=0, correction=1).mean().item())
    eval_std_op_combo = float(zo_combo_all.std(dim=0, correction=1).mean().item())

    # Subsample up to 8192 chunks deterministically for exact covariance-eigenvalue eRank on GPU
    rng_er = np.random.default_rng(42)
    n_p = len(zo_pool_all)
    sel_p = rng_er.choice(n_p, size=min(8192, n_p), replace=False)
    zo_er_t = zo_pool_all[sel_p].reshape(-1, Z_FLAT_DIM).to(device)
    zc_er_t = zc_pool_all[sel_p].reshape(-1, Z_FLAT_DIM).to(device)
    erank_op_cov = compute_erank_cov(zo_er_t)
    erank_op_svd = compute_erank_svd(zo_er_t)
    erank_ctx_cov = compute_erank_cov(zc_er_t)
    erank_op_combo_cov = compute_erank_cov(zo_combo_all.reshape(-1, Z_FLAT_DIM).to(device))

    # 2. Zero-Shot Combination X-Ray (`Pick->A@1`, `Trans->B@1/@5`, `Trans A_leak`, `Place->B@1`)
    phases = (("pick", 0.20), ("trans", 0.52), ("place", 0.78))

    def _run_xray(
        rep_key: str,
        query_enc: Dict[int, Dict[str, torch.Tensor]],
        query_gids: Sequence[int],
        gal_enc: Dict[int, Dict[str, torch.Tensor]],
        gal_gids: Sequence[int],
        *,
        exclude_self: bool = False,
    ) -> Dict[str, float]:
        qa, qb = zip(*(parse_combo_ab(combo_idx.records_by_gid[g]["task"]) for g in query_gids))
        ga, gb = zip(*(parse_combo_ab(combo_idx.records_by_gid[g]["task"]) for g in gal_gids))
        res: Dict[str, float] = {}
        for pn, frac in phases:
            q_vecs = []
            for g in query_gids:
                t = query_enc[g][rep_key]
                m_len = int(t.shape[0])
                mi = min(max(0, int(round(frac * (m_len - 1)))), m_len - 1)
                q_vecs.append(t[mi].reshape(-1))
            g_vecs = []
            for g in gal_gids:
                t = gal_enc[g][rep_key]
                m_len = int(t.shape[0])
                mi = min(max(0, int(round(frac * (m_len - 1)))), m_len - 1)
                g_vecs.append(t[mi].reshape(-1))
            qz = F.normalize(torch.stack(q_vecs, dim=0).float(), dim=-1, eps=1e-6)
            gz = F.normalize(torch.stack(g_vecs, dim=0).float(), dim=-1, eps=1e-6)
            sim = qz @ gz.T
            if exclude_self:
                sim.fill_diagonal_(-1e9)
            top1 = sim.argmax(dim=-1).numpy()
            top5 = sim.topk(5, dim=-1).indices.numpy()
            if pn == "pick":
                res["pick_a_at1"] = round(float(np.mean([ga[j] == qa[i] for i, j in enumerate(top1)]) * 100.0), 2)
                res["pick_a_at5"] = round(
                    float(np.mean([any(ga[j] == qa[i] for j in top5[i]) for i in range(len(top1))]) * 100.0), 2
                )
            else:
                res[f"{pn}_b_at1"] = round(float(np.mean([gb[j] == qb[i] for i, j in enumerate(top1)]) * 100.0), 2)
                res[f"{pn}_b_at5"] = round(
                    float(np.mean([any(gb[j] == qb[i] for j in top5[i]) for i in range(len(top1))]) * 100.0), 2
                )
                res[f"{pn}_a_leak"] = round(float(np.mean([ga[j] == qa[i] for i, j in enumerate(top1)]) * 100.0), 2)
        return res

    rep_keys = ["z_ctx", "z_op"] + (["q_m"] if projector is not None else [])
    xray_test_to_val: Dict[str, Dict[str, float]] = {}
    xray_val_loo: Dict[str, Dict[str, float]] = {}
    for rk in rep_keys:
        xray_test_to_val[rk] = _run_xray(
            rk, combo_test_enc, combo_test_gids, combo_val_enc, combo_val_gids, exclude_self=False
        )
        xray_val_loo[rk] = _run_xray(
            rk, combo_val_enc, combo_val_gids, combo_val_enc, combo_val_gids, exclude_self=True
        )

    # 3. Arm 2 held-out val reuse utility & DD = mean(err_neg) / mean(err_cross)
    val_reuse_metrics: Optional[Dict[str, float]] = None
    if projector is not None:
        zc_m_l, zc_n_l, zo_m_l, q_m_l, ep_l = [], [], [], [], []
        for g in combo_val_gids:
            d = combo_val_enc[g]
            m = int(d["z_ctx"].shape[0])
            if m < 2:
                continue
            zc_m_l.append(d["z_ctx"][:-1].reshape(m - 1, -1))
            zc_n_l.append(d["z_ctx"][1:].reshape(m - 1, -1))
            zo_m_l.append(d["z_op"][:-1].reshape(m - 1, -1))
            q_m_l.append(d["q_m"][:-1])
            ep_l.append(torch.full((m - 1,), g, dtype=torch.long))
        zc_mv = torch.cat(zc_m_l, dim=0).to(device)
        zc_nv = torch.cat(zc_n_l, dim=0).to(device)
        zo_mv = torch.cat(zo_m_l, dim=0).to(device)
        q_mv = torch.cat(q_m_l, dim=0).to(device)
        ep_v = torch.cat(ep_l, dim=0).to(device)

        # Subsample up to 4096 val pairs for clean cross-episode evaluation
        n_vp = int(zc_mv.shape[0])
        sel_v = torch.from_numpy(np.random.default_rng(123).choice(n_vp, size=min(4096, n_vp), replace=False)).to(device)
        zc_mv = zc_mv[sel_v]
        zc_nv = zc_nv[sel_v]
        zo_mv = zo_mv[sel_v]
        q_mv = q_mv[sel_v]
        ep_v = ep_v[sel_v]
        zc_mv_n = F.normalize(zc_mv, dim=-1, eps=1e-6)

        ec_all, en_all, enull_all, u_all = [], [], [], []
        for s in range(0, len(sel_v), 256):
            e = min(s + 256, len(sel_v))
            _, _, st = compute_cross_reuse_losses(
                z_ctx_m=zc_mv[s:e],
                z_ctx_next=zc_nv[s:e],
                z_op_m=zo_mv[s:e],
                q_m=q_mv[s:e],
                ep_ids=ep_v[s:e],
                fwd_head=fwd_head,
                queue_q=q_mv,
                queue_z_op=zo_mv,
                queue_z_ctx_n=zc_mv_n,
                queue_ep=ep_v,
            )
            w_b = e - s
            ec_all.append(st["err_cross"] * w_b)
            en_all.append(st["err_neg"] * w_b)
            enull_all.append(st["err_null"] * w_b)
            u_all.append((st["u_mean"] * w_b, st["u_gt_005"] * w_b, w_b))
        tot_w = sum(x[2] for x in u_all)
        mean_ec = sum(ec_all) / tot_w
        mean_en = sum(en_all) / tot_w
        mean_enull = sum(enull_all) / tot_w
        val_reuse_metrics = {
            "val_err_cross": round(mean_ec, 5),
            "val_err_null": round(mean_enull, 5),
            "val_err_neg": round(mean_en, 5),
            "val_u_mean": round(sum(x[0] for x in u_all) / tot_w, 4),
            "val_u_gt_005": round(sum(x[1] for x in u_all) / tot_w, 4),
            "val_dd": round(mean_en / max(mean_ec, 1e-6), 4),
            "train_tail_reuse_stats": train_tail_reuse_stats,
        }

    gate_checks = {
        "parity_err_ok": max_parity_err < GATE_MAX_PARITY_ERR,
        "static_err_ok": max_static_err < GATE_MAX_PARITY_ERR,
        "std_ctx_ok": eval_std_ctx_pool >= GATE_MIN_EVAL_STD,
        "std_op_ok": eval_std_op_pool >= GATE_MIN_EVAL_STD,
        "erank_op_ok": erank_op_cov >= GATE_MIN_ERANK_OP,
    }
    all_passed = all(gate_checks.values())

    report: Dict[str, Any] = {
        "arm_name": arm_name,
        "all_gates_passed": all_passed,
        "gate_checks": gate_checks,
        "max_parity_err_l2": max_parity_err,
        "max_static_err_l2": max_static_err,
        "eval_std_ctx_pooled": round(eval_std_ctx_pool, 4),
        "eval_std_op_pooled": round(eval_std_op_pool, 4),
        "eval_std_ctx_combo": round(eval_std_ctx_combo, 4),
        "eval_std_op_combo": round(eval_std_op_combo, 4),
        "erank_op_cov": round(erank_op_cov, 2),
        "erank_op_svd": round(erank_op_svd, 2),
        "erank_ctx_cov": round(erank_ctx_cov, 2),
        "erank_op_combo_cov": round(erank_op_combo_cov, 2),
        "xray_combo_test_to_val": xray_test_to_val,
        "xray_combo_val_loo": xray_val_loo,
        "arm2_reuse_diagnostics": val_reuse_metrics,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }

    print("=" * 80)
    print(f"[D1 Gate 1 | {arm_name}] PASS={all_passed} ({report['elapsed_sec']}s)")
    print(
        f"  Parity: max||z_op(V)+z_op(V_rev)||_2={max_parity_err:.2e} (<{GATE_MAX_PARITY_ERR:.0e}) | "
        f"static={max_static_err:.2e}"
    )
    print(
        f"  Spread: eval_std(z_ctx)={eval_std_ctx_pool:.4f} (combo={eval_std_ctx_combo:.4f}) | "
        f"eval_std(z_op)={eval_std_op_pool:.4f} (combo={eval_std_op_combo:.4f}) | "
        f"eRank_cov(z_op)={erank_op_cov:.2f} (svd={erank_op_svd:.2f}, combo={erank_op_combo_cov:.2f}, ctx={erank_ctx_cov:.2f})"
    )
    for rk in rep_keys:
        x = xray_test_to_val[rk]
        xv = xray_val_loo[rk]
        print(
            f"  X-Ray ({rk:5s}) [test->val]: Pick->A@1={x['pick_a_at1']:5.1f}% | "
            f"Trans->B@1={x['trans_b_at1']:5.1f}% (@5={x['trans_b_at5']:5.1f}%, A_lk={x['trans_a_leak']:5.1f}%) | "
            f"Place->B@1={x['place_b_at1']:5.1f}%"
        )
        print(
            f"  X-Ray ({rk:5s}) [val LOO  ]: Pick->A@1={xv['pick_a_at1']:5.1f}% | "
            f"Trans->B@1={xv['trans_b_at1']:5.1f}% (@5={xv['trans_b_at5']:5.1f}%, A_lk={xv['trans_a_leak']:5.1f}%) | "
            f"Place->B@1={xv['place_b_at1']:5.1f}%"
        )
    if val_reuse_metrics is not None:
        print(
            f"  Arm 2 Reuse [Val]: u_mean={val_reuse_metrics['val_u_mean']:.4f} | "
            f"u>0.05={100*val_reuse_metrics['val_u_gt_005']:.1f}% | "
            f"DD={val_reuse_metrics['val_dd']:.4f} "
            f"(err_cross={val_reuse_metrics['val_err_cross']:.5f}, err_neg={val_reuse_metrics['val_err_neg']:.5f}, "
            f"err_null={val_reuse_metrics['val_err_null']:.5f})"
        )
    print("=" * 80, flush=True)
    return report


@torch.inference_mode()
def export_frozen_chunk_cache(
    encoder: ParityAnchorPromptPooler4x4,
    out_path: Path,
    *,
    device: torch.device,
    p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
    s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
    benchmarks: Tuple[str, ...] = ("combination", "chain"),
    batch_chunks: int = 512,
) -> Dict[str, Any]:
    """Stream all 14 shards sequentially and export frozen `(4, 768)` FP16 `p_m = [z_ctx, z_op]` for ALL episodes."""
    t0 = time.monotonic()
    encoder = encoder.to(device).eval()

    ep_chunk_spans: Dict[int, Tuple[int, int]] = {}
    all_chunks_cpu: List[torch.Tensor] = []
    cur_c = 0
    f_offs = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)[None, :]

    for bm in benchmarks:
        idx = P4x4ShardIndex(
            p4x4_cache_dir=p4x4_cache_dir, s4_cache_dir=s4_cache_dir, benchmark=bm
        )
        by_shard: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for rec in idx.records_by_gid.values():
            by_shard[rec["patches_file"]].append(rec)

        for pf in sorted(by_shard.keys()):
            recs = sorted(by_shard[pf], key=lambda r: int(r["offset"]))
            mm = np.load(p4x4_cache_dir / pf, mmap_mode="r")
            slab_c: List[np.ndarray] = []
            slab_meta: List[Tuple[int, int]] = []
            slab_n = 0

            def _flush() -> None:
                nonlocal cur_c, slab_c, slab_meta, slab_n
                if not slab_meta:
                    return
                c_np = np.concatenate(slab_c, axis=0)
                n_tot = len(c_np)
                out_slab = torch.empty((n_tot, DEMO_LATENT_SLOTS, DINO_DIM), dtype=torch.float16)
                for s in range(0, n_tot, batch_chunks):
                    e = min(s + batch_chunks, n_tot)
                    ct = torch.from_numpy(c_np[s:e]).to(device=device, dtype=torch.float32)
                    _, _, p_m = encoder(ct)
                    out_slab[s:e] = p_m.to(dtype=torch.float16).cpu()
                all_chunks_cpu.append(out_slab)
                for gid, m in slab_meta:
                    ep_chunk_spans[gid] = (cur_c, m)
                    cur_c += m
                slab_c, slab_meta, slab_n = [], [], 0

            for rec in recs:
                gid = int(rec["ep_id"])
                off, ln = int(rec["offset"]), int(rec["length"])
                arr = np.array(mm[off : off + ln], dtype=np.float16, copy=True)
                m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
                safe = np.minimum(
                    np.arange(m, dtype=np.int64)[:, None] * CHUNK_FRAMES_S4 + f_offs, ln - 1
                )
                slab_c.append(arr[safe])
                slab_meta.append((gid, m))
                slab_n += m
                if slab_n >= 2048:
                    _flush()
            _flush()
            del mm
            print(
                f"[D1 Export] {pf} done | cumulative chunks={cur_c:,} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    chunk_latents = torch.cat(all_chunks_cpu, dim=0).contiguous()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(
        {
            "chunk_latents": chunk_latents,
            "ep_chunk_spans": ep_chunk_spans,
            "benchmarks": list(benchmarks),
            "shape_per_chunk": [DEMO_LATENT_SLOTS, DINO_DIM],
            "dtype": "float16",
        },
        out_path,
    )
    info = {
        "out_path": str(out_path),
        "num_episodes": len(ep_chunk_spans),
        "num_chunks": int(chunk_latents.shape[0]),
        "size_mb": round(chunk_latents.nbytes / 1e6, 2),
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    print(f"[D1 Export DONE] {json.dumps(info)}", flush=True)
    return info


def run_arm_pretraining(
    *,
    arm: str,
    pool: UnlabeledP4x4TrainPool,
    device: torch.device,
    args: argparse.Namespace,
) -> Path:
    assert arm in ("single", "cross")
    use_cross = arm == "cross"
    arm_name = ARM2_NAME if use_cross else ARM1_NAME
    out_dir = Path(args.output_dir) / arm_name / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    enc_ckpt = out_dir / "encoder_ema.pt"
    full_ckpt = out_dir / "full_ema.pt"
    gate_json = out_dir / "offline_gate.json"
    cache_path = out_dir / "chunk_cache_4x768.pt"

    if args.skip_if_done and enc_ckpt.is_file() and gate_json.is_file() and cache_path.is_file():
        print(f"[D1 Pretrain] Skipping completed arm {arm_name} in {out_dir}", flush=True)
        return cache_path

    t_start = time.monotonic()
    seed_everything(args.seed)

    encoder = ParityAnchorPromptPooler4x4(
        embed_dim=DINO_DIM,
        half_dim=PARITY_HALF_DIM,
        num_heads=POOLER_HEADS,
        mlp_ratio=4.0,
        latent_len=DEMO_LATENT_SLOTS,
    ).to(device)
    fwd_head = ZeroGatedForwardHead(flat_dim=Z_FLAT_DIM, hidden_dim=DYN_HIDDEN_DIM).to(device)
    inv_head = InverseDynamicsHead(flat_dim=Z_FLAT_DIM, hidden_dim=DYN_HIDDEN_DIM).to(device)
    projector: Optional[DisposableOpProjector] = (
        DisposableOpProjector(
            in_dim=Z_FLAT_DIM, hidden_dim=PROJ_HIDDEN_DIM, out_dim=PROJ_OUT_DIM
        ).to(device)
        if use_cross
        else None
    )

    # Assert G_psi(s, 0) == 0 algebraically at initialization
    with torch.no_grad():
        s_test = torch.randn(4, Z_FLAT_DIM, device=device)
        z_zero = torch.zeros(4, Z_FLAT_DIM, device=device)
        g0_err = float(fwd_head(s_test, z_zero).abs().max().item())
        assert g0_err == 0.0, f"ZeroGatedForwardHead violated G_psi(s, 0) == 0: max={g0_err}"

    enc_params = list(encoder.parameters())
    aux_params = list(fwd_head.parameters()) + list(inv_head.parameters())
    if projector is not None:
        aux_params += list(projector.parameters())
    all_params = enc_params + aux_params

    optimizer = torch.optim.AdamW(
        all_params,
        lr=args.lr,
        betas=(DEFAULT_BETA1, DEFAULT_BETA2),
        weight_decay=args.weight_decay,
    )
    total_steps = int(args.total_steps)
    warmup_steps = min(int(args.warmup_steps), max(1, total_steps // 10))
    scheduler = get_cosine_schedule_with_min_ratio(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
        min_lr_ratio=float(args.min_lr) / max(float(args.lr), 1e-12),
    )
    ema = EMAModel(
        all_params,
        decay=args.ema_decay,
        min_decay=0.0,
        update_after_step=0,
        foreach=True,
    ).to(device)

    fifo_q: Optional[CrossDemoFIFOQueue] = (
        CrossDemoFIFOQueue(
            queue_size=args.queue_size,
            proj_dim=PROJ_OUT_DIM,
            flat_dim=Z_FLAT_DIM,
            device=device,
        )
        if use_cross
        else None
    )

    config: Dict[str, Any] = {
        "arm": arm,
        "arm_name": arm_name,
        "use_cross_reuse": use_cross,
        "seed": int(args.seed),
        "total_steps": total_steps,
        "batch_trajs": int(args.batch_trajs),
        "chunks_per_step": int(2 * args.batch_trajs),
        "dropout": 0.0,
        "lr": float(args.lr),
        "min_lr": float(args.min_lr),
        "warmup_steps": warmup_steps,
        "weight_decay": float(args.weight_decay),
        "grad_clip": float(args.grad_clip),
        "ema_decay": float(args.ema_decay),
        "lambda_var": LAMBDA_VAR,
        "lambda_cov": LAMBDA_COV,
        "lambda_self_dyn": LAMBDA_SELF_DYN,
        "lambda_inv_dyn": LAMBDA_INV_DYN,
        "lambda_x_reuse": LAMBDA_X_REUSE if use_cross else 0.0,
        "lambda_neg_margin": LAMBDA_NEG_MARGIN if use_cross else 0.0,
        "lambda_proj_nce": LAMBDA_PROJ_NCE if use_cross else 0.0,
        "queue_size": int(args.queue_size) if use_cross else 0,
        "top_k_borrow": TOP_K_BORROW if use_cross else 0,
        "retr_temp": RETR_TEMP if use_cross else 0.0,
        "neg_max_cos_q": NEG_MAX_COS_Q if use_cross else 0.0,
        "neg_margin": NEG_MARGIN if use_cross else 0.0,
        "encoder_params": int(sum(p.numel() for p in enc_params)),
        "aux_params": int(sum(p.numel() for p in aux_params)),
        "total_train_eps": int(pool.total_eps),
        "total_train_pairs": int(pool.total_pairs),
        "uses_actions": False,
        "uses_task_labels": False,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    atomic_write_json(config, out_dir / "pretrain_config.json")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )

    print(
        f"[D1 Pretrain START | {arm_name}] steps={total_steps} B={args.batch_trajs} (N={2*args.batch_trajs}) "
        f"enc_params={config['encoder_params']/1e6:.3f}M aux_params={config['aux_params']/1e6:.3f}M "
        f"cross_reuse={use_cross} dev={config['device_name']}",
        flush=True,
    )

    acc: Dict[str, float] = defaultdict(float)
    acc_n = 0
    reuse_n = 0
    history: List[Dict[str, Any]] = []
    last_tail_reuse: Dict[str, float] = {}
    t_win = time.monotonic()

    encoder.train()
    fwd_head.train()
    inv_head.train()
    if projector is not None:
        projector.train()

    for step, gathered_cpu, ep_cpu in pool.iter_prefetched_batches(
        total_steps, args.batch_trajs, seed=args.seed + 7100, pin_memory=(device.type == "cuda")
    ):
        B = int(args.batch_trajs)
        chunks_gpu = gathered_cpu.to(device=device, non_blocking=True)  # (2B, 4, 2, 16, 768) fp16
        ep_ids = ep_cpu.to(device=device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # BF16 encoder forward on all N = 2B = 512 chunks
        with amp_ctx:
            z_ctx_all, z_op_all, _ = encoder(chunks_gpu)  # (2B, 4, 384) each

        # Strictly FP32 losses & auxiliary heads
        z_ctx_m = z_ctx_all[:B].float()
        z_ctx_next = z_ctx_all[B:].float()
        z_op_m = z_op_all[:B].float()
        z_op_next = z_op_all[B:].float()

        l_vic, st_vic = compute_d1_vicreg_loss(z_ctx_m, z_ctx_next, z_op_m, z_op_next)

        pred_next = z_ctx_m + fwd_head(z_ctx_m.detach(), z_op_m)
        l_self_dyn = F.smooth_l1_loss(pred_next, z_ctx_next)

        pred_op = inv_head(z_ctx_m, z_ctx_next)
        l_inv_dyn = F.smooth_l1_loss(pred_op, z_op_m.detach())

        total_loss = l_vic + LAMBDA_SELF_DYN * l_self_dyn + LAMBDA_INV_DYN * l_inv_dyn

        q_m: Optional[torch.Tensor] = None
        if use_cross and projector is not None and fifo_q is not None:
            q_m = projector(z_op_m)  # (B, 256), L2-normalized
            if fifo_q.filled >= B:
                qf = fifo_q.filled
                l_x_reuse, l_proj_nce, st_r = compute_cross_reuse_losses(
                    z_ctx_m=z_ctx_m,
                    z_ctx_next=z_ctx_next,
                    z_op_m=z_op_m,
                    q_m=q_m,
                    ep_ids=ep_ids,
                    fwd_head=fwd_head,
                    queue_q=fifo_q.q[:qf],
                    queue_z_op=fifo_q.z_op[:qf],
                    queue_z_ctx_n=fifo_q.z_ctx_n[:qf],
                    queue_ep=fifo_q.ep_id[:qf],
                )
                total_loss = (
                    total_loss
                    + LAMBDA_X_REUSE * l_x_reuse
                    + LAMBDA_PROJ_NCE * l_proj_nce
                )
                for k, v in st_r.items():
                    acc[k] += v
                reuse_n += 1

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, args.grad_clip)
        optimizer.step()
        scheduler.step()
        ema.step(all_params)

        if use_cross and q_m is not None and fifo_q is not None:
            fifo_q.enqueue(q_m, z_op_m, z_ctx_m, ep_ids)

        acc["total"] += float(total_loss.item())
        acc["l_self_dyn"] += float(l_self_dyn.item())
        acc["l_inv_dyn"] += float(l_inv_dyn.item())
        for k, v in st_vic.items():
            acc[k] += v
        acc_n += 1

        if (step % args.log_every == 0) or (step == total_steps):
            dt = max(time.monotonic() - t_win, 1e-6)
            its = acc_n / dt
            peak_gb = (
                torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                if device.type == "cuda"
                else 0.0
            )
            rec: Dict[str, Any] = {
                "step": step,
                "elapsed_sec": round(time.monotonic() - t_start, 1),
                "it_per_sec": round(its, 2),
                "lr": scheduler.get_last_lr()[0],
                "peak_vram_gib": round(peak_gb, 2),
                "total": round(acc["total"] / acc_n, 5),
                "l_vic": round(acc["l_vic"] / acc_n, 5),
                "l_self_dyn": round(acc["l_self_dyn"] / acc_n, 5),
                "l_inv_dyn": round(acc["l_inv_dyn"] / acc_n, 5),
                "std_ctx": round(acc["std_ctx"] / acc_n, 4),
                "std_op": round(acc["std_op"] / acc_n, 4),
            }
            extra = ""
            if use_cross and reuse_n > 0:
                r_avg = {
                    k: round(acc[k] / reuse_n, 5)
                    for k in (
                        "l_x_reuse",
                        "l_proj_nce",
                        "err_cross",
                        "err_null",
                        "err_neg",
                        "u_mean",
                        "u_gt_005",
                        "dd_ratio",
                        "neg_valid_frac",
                    )
                }
                rec.update(r_avg)
                last_tail_reuse = r_avg
                extra = (
                    f" xreu={r_avg['l_x_reuse']:.4f} pnce={r_avg['l_proj_nce']:.4f} "
                    f"u={r_avg['u_mean']:.3f} (>{0.05}:{100*r_avg['u_gt_005']:.1f}%) "
                    f"DD={r_avg['dd_ratio']:.3f}"
                )
            history.append(rec)
            atomic_write_json(
                {
                    "config": config,
                    "elapsed_sec": round(time.monotonic() - t_start, 1),
                    "peak_vram_gib": round(peak_gb, 2),
                    "history": history,
                },
                out_dir / "pretrain_metrics.json",
            )
            print(
                f"[D1 {arm_name} {step:5d}/{total_steps}] tot={rec['total']:.4f} "
                f"vic={rec['l_vic']:.4f} self={rec['l_self_dyn']:.4f} inv={rec['l_inv_dyn']:.4f} "
                f"std(c/o)={rec['std_ctx']:.3f}/{rec['std_op']:.3f}{extra} "
                f"| {its:.2f} it/s ({rec['elapsed_sec']:.0f}s, {peak_gb:.1f} GiB)",
                flush=True,
            )
            acc.clear()
            acc_n = 0
            reuse_n = 0
            t_win = time.monotonic()

    # Copy EMA weights into modules for saving, Gate 1 evaluation, and cache export
    ema.copy_to(all_params)
    encoder.eval()
    fwd_head.eval()
    inv_head.eval()
    if projector is not None:
        projector.eval()

    # 1. Save pure encoder checkpoint (auxiliary heads strictly discarded!)
    atomic_torch_save(
        {
            "arm": arm,
            "arm_name": arm_name,
            "step": total_steps,
            "wall_seconds": round(time.monotonic() - t_start, 1),
            "config": config,
            "encoder_state_dict": {k: v.detach().cpu() for k, v in encoder.state_dict().items()},
        },
        enc_ckpt,
    )
    # 2. Save full EMA state (for offline Arm 2 diagnostics / reproducibility only; never loaded by policy)
    full_payload: Dict[str, Any] = {
        "arm": arm,
        "arm_name": arm_name,
        "step": total_steps,
        "config": config,
        "encoder_state_dict": {k: v.detach().cpu() for k, v in encoder.state_dict().items()},
        "fwd_head_state_dict": {k: v.detach().cpu() for k, v in fwd_head.state_dict().items()},
        "inv_head_state_dict": {k: v.detach().cpu() for k, v in inv_head.state_dict().items()},
    }
    if projector is not None:
        full_payload["projector_state_dict"] = {
            k: v.detach().cpu() for k, v in projector.state_dict().items()
        }
    atomic_torch_save(full_payload, full_ckpt)

    # 3. Mandatory Gate 1 offline evaluation
    gate_report = evaluate_offline_encoder_gate(
        arm_name=arm_name,
        encoder=encoder,
        fwd_head=fwd_head,
        projector=projector,
        device=device,
        p4x4_cache_dir=args.p4x4_cache_dir,
        s4_cache_dir=args.s4_cache_dir,
        train_tail_reuse_stats=last_tail_reuse if use_cross else None,
    )
    atomic_write_json(gate_report, gate_json)
    if not gate_report["all_gates_passed"]:
        raise RuntimeError(
            f"D1 Gate 1 FAILED for {arm_name}: {json.dumps(gate_report['gate_checks'])}"
        )

    # 4. Freeze and export `(4, 768)` FP16 chunk cache across all 14 shards (g_phi discarded!)
    export_info = export_frozen_chunk_cache(
        encoder,
        cache_path,
        device=device,
        p4x4_cache_dir=args.p4x4_cache_dir,
        s4_cache_dir=args.s4_cache_dir,
    )
    atomic_write_json(export_info, out_dir / "export_info.json")
    print(
        f"[D1 Pretrain+Gate+Export COMPLETE | {arm_name}] total={(time.monotonic()-t_start)/60:.1f} min -> {cache_path}",
        flush=True,
    )
    return cache_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+", default=["single", "cross"], choices=("single", "cross"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--p4x4-cache-dir", type=Path, default=DINOV2_P4X4_CACHE_DIR)
    p.add_argument("--s4-cache-dir", type=Path, default=DINOV2_S4_CACHE_DIR)
    p.add_argument("--output-dir", type=Path, default=D1_OUTPUT_DIR / "pretrain")
    p.add_argument("--total-steps", type=int, default=PRETRAIN_TOTAL_STEPS)
    p.add_argument("--batch-trajs", type=int, default=PRETRAIN_BATCH_TRAJS)
    p.add_argument("--queue-size", type=int, default=QUEUE_SIZE)
    p.add_argument("--lr", type=float, default=PRETRAIN_LR)
    p.add_argument("--min-lr", type=float, default=PRETRAIN_MIN_LR)
    p.add_argument("--warmup-steps", type=int, default=PRETRAIN_WARMUP_STEPS)
    p.add_argument("--weight-decay", type=float, default=PRETRAIN_WEIGHT_DECAY)
    p.add_argument("--grad-clip", type=float, default=PRETRAIN_GRAD_CLIP)
    p.add_argument("--ema-decay", type=float, default=PRETRAIN_EMA_DECAY)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--gpu-resident", action="store_true", help="Store all 53.7 GB train features directly in GPU VRAM (requires >=75 GB VRAM, <1 GB CPU RAM)")
    p.add_argument("--skip-if-done", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Skip load if all requested arms are already finished
    pending_arms = []
    for arm in args.arms:
        arm_name = ARM2_NAME if arm == "cross" else ARM1_NAME
        od = Path(args.output_dir) / arm_name / f"seed{args.seed}"
        done = (
            args.skip_if_done
            and (od / "encoder_ema.pt").is_file()
            and (od / "offline_gate.json").is_file()
            and (od / "chunk_cache_4x768.pt").is_file()
        )
        if not done:
            pending_arms.append(arm)
        else:
            print(f"[D1 Pretrain] Already complete: {arm_name}", flush=True)

    if not pending_arms:
        return

    # Auto-enable GPU-resident storage on >=75 GB GPUs (e.g., 85.6 GB RTX 6000D) to avoid host RAM OOM
    use_gpu_pool = bool(args.gpu_resident)
    if (not use_gpu_pool) and device.type == "cuda":
        tot_vram_gb = torch.cuda.get_device_properties(device).total_memory / 1e9
        if tot_vram_gb >= 75.0:
            use_gpu_pool = True
            print(f"[D1 Pretrain] Detected {tot_vram_gb:.1f} GB VRAM -> enabling direct GPU-resident train pool.", flush=True)

    pool = UnlabeledP4x4TrainPool(
        p4x4_cache_dir=args.p4x4_cache_dir,
        s4_cache_dir=args.s4_cache_dir,
        storage_device=device if use_gpu_pool else torch.device("cpu"),
    )
    for arm in pending_arms:
        run_arm_pretraining(arm=arm, pool=pool, device=device, args=args)


if __name__ == "__main__":
    main()
