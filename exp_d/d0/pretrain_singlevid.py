#!/usr/bin/env python3
"""Step 2 Arm 2: 100% Unlabeled Single-Video ChunkEncoder Pretraining & Latent Pre-Caching.

Protocol:
  - Pretrain `ChunkEncoder` (3-layer Pre-LN Perceiver, 8 slots x 384) for 16,000 steps
    (B=64, BF16 forward + FP32 loss) on 100% unlabeled LIBERO-Gen train videos
    (`Combination` train 6,090 eps + `Chain` train 13,995 eps = 20,085 videos; ZERO val/test,
    ZERO actions, ZERO task labels).
  - Objective: 2-layer predictor `P_psi(p_m) -> p_{m+1}` with single-video SmoothL1 latent
    prediction + standard VICReg variance-covariance regularization on flattened `p_m`
    (hinge `std >= 1.0` + off-diagonal covariance penalty, preventing collapse without
    cross-demo InfoNCE).
  - Double-buffered multi-shard sequential RAM streamer: reads ~40 GB stratified slices
    sequentially across all 14 train shards in a background thread while the GPU trains
    ~4 epochs per buffer -> visits 100% of all 20,085 train videos uniformly in ~1.0x total
    disk read, with every minibatch of B=64 mixing diverse Combination & Chain episodes.
  - After pretraining (or via `--precache-only`), freezes `ChunkEncoder` and pre-caches
    `(8, 384)` FP16 chunk latents for all episodes into `chunk_latents_all.pt`.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

from exp_d.d0 import (
    CHUNK_FRAMES_S4,
    D0_OUTPUT_DIR,
    DEFAULT_BETA1,
    DEFAULT_BETA2,
    DEFAULT_DROPOUT,
    DEFAULT_EMA_DECAY,
    DEFAULT_GRAD_CLIP,
    DEFAULT_SEED,
    DEFAULT_WEIGHT_DECAY,
    DINO_DIM,
    DINOV2_CACHE_DIR,
    FFN_DIM,
    MODEL_DIM,
    NUM_CAMERAS,
    NUM_HEADS,
    NUM_PATCHES,
    NUM_SLOTS,
    PATCH_GRID,
)
from exp_d.d0.bpp_dinov2_policy import ChunkEncoder, FactorizedPatchTokenizer
from exp_d.d0.data_bank import DINOv2ShardIndex


class TwoLayerLatentPredictor(nn.Module):
    """2-layer MLP predictor `P_psi(p_m) -> p_{m+1}` over flattened `(8 * 384 = 3072)` chunk latents."""

    def __init__(self, flat_dim: int = NUM_SLOTS * MODEL_DIM, hidden_dim: int = 1536):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(flat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, flat_dim),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, p_m: torch.Tensor) -> torch.Tensor:
        B, S, D = p_m.shape
        return self.net(p_m.reshape(B, S * D)).reshape(B, S, D)


def vicreg_var_cov_loss(z: torch.Tensor, gamma: float = 1.0, eps: float = 1e-4) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Standard VICReg variance (hinge std >= gamma) and off-diagonal covariance penalty in FP32.

    Args:
        z: `(B, D)` float32 flattened latent matrix (`D = 8 * 384 = 3072`).
    """
    z = z.float()
    B, D = z.shape
    z_c = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z_c.pow(2).mean(dim=0) + eps)
    var_loss = F.relu(gamma - std).mean()

    cov = (z_c.T @ z_c) / float(max(B - 1, 1))
    # Subtract diagonal efficiently
    diag_sq = cov.diagonal().pow(2).sum()
    cov_loss = (cov.pow(2).sum() - diag_sq) / float(D)

    stats = {
        "std_mean": float(std.mean().item()),
        "std_min": float(std.min().item()),
        "off_diag_rms": float(torch.sqrt(((cov.pow(2).sum() - diag_sq) / float(max(D * (D - 1), 1))).clamp_min(0.0)).item()),
    }
    return var_loss, cov_loss, stats


def compute_erank(z: torch.Tensor) -> float:
    """Effective rank (exp of Shannon entropy of singular values of centered `z`: `(N, D)`)."""
    x = z.float()
    x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    s = s[s > 1e-8]
    if s.numel() == 0:
        return 0.0
    p = s / s.sum()
    ent = -(p * torch.log(p.clamp_min(1e-12))).sum()
    return float(torch.exp(ent).item())


class SequentialMultiShardPool:
    """Double-buffered multi-shard sequential episode reader for 100% unlabeled train videos.

    Partitions all train episodes (Combination + Chain) into `num_buckets` stratified disjoint
    buckets (each bucket spans EVERY shard uniformly) and reads each bucket strictly
    sequentially by `(shard_file, offset)` in a background thread while the GPU trains on the
    current bucket. Total disk read across 16K steps ~ 1.0x dataset size.
    """

    def __init__(
        self,
        shard_index: DINOv2ShardIndex,
        *,
        benchmarks: Tuple[str, ...] = ("combination", "chain"),
        num_buckets: int = 18,
        seed: int = 42,
    ):
        self.shard_index = shard_index
        self.num_buckets = int(num_buckets)
        rng = np.random.default_rng(seed)

        # Collect all unlabeled TRAIN episodes with >= 2 chunks (length > 4 s4-frames)
        by_shard: Dict[str, List[int]] = defaultdict(list)
        total_eps = 0
        total_pairs = 0
        for e in shard_index.manifest_episodes:
            if e["benchmark"] not in benchmarks or e["split"] != "train":
                continue
            eid = int(e["ep_id"])
            if eid not in shard_index.shard_records:
                raise RuntimeError(f"Train episode ep_id={eid} ({e['benchmark']}) missing from completed shards!")
            ln = int(shard_index.shard_records[eid]["length"])
            n_chunks = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
            if n_chunks < 2:
                continue
            sf = shard_index.shard_records[eid]["shard_file"]
            by_shard[sf].append(eid)
            total_eps += 1
            total_pairs += n_chunks - 1

        self.total_eps = total_eps
        self.total_pairs = total_pairs

        # Partition each shard's episodes into `num_buckets` contiguous-block buckets (preserving disk locality!)
        # We split each shard into `num_buckets` contiguous blocks, then randomly permute block->bucket per shard
        # so every bucket mixes ALL 14 shards while each shard read within a bucket is a single contiguous span!
        self.buckets: List[List[int]] = [[] for _ in range(self.num_buckets)]
        for sf in sorted(by_shard.keys()):
            eids = sorted(by_shard[sf], key=lambda eid: int(shard_index.shard_records[eid]["offset"]))
            blocks = np.array_split(np.asarray(eids, dtype=np.int64), self.num_buckets)
            perm = rng.permutation(self.num_buckets)
            for b_idx, blk_idx in enumerate(perm):
                self.buckets[b_idx].extend(blocks[int(blk_idx)].tolist())

        self._lock = threading.Lock()
        self._prefetch_thread: Optional[threading.Thread] = None
        self._prefetched: Optional[Tuple[int, Dict[str, Any]]] = None
        self._prefetch_err: Optional[BaseException] = None

        print(
            f"[SingleVidPool] Indexed {total_eps:,} train eps ({total_pairs:,} consecutive chunk pairs) "
            f"across {len(by_shard)} shards into {self.num_buckets} contiguous multi-shard buckets.",
            flush=True,
        )

    def _load_bucket_sync(self, bucket_idx: int, *, to_device: Optional[torch.device] = None) -> Dict[str, Any]:
        eids = self.buckets[bucket_idx % self.num_buckets]
        buf, loc_map = self.shard_index.load_episodes_sequentially(
            eids,
            to_device=to_device,
            pin_memory=False,
            label=f"pretrain_bucket_{bucket_idx:02d}",
        )
        # Precompute consecutive chunk pair index tables: (f_idx_m, f_pad_m, f_idx_next, f_pad_next)
        f_m_list, p_m_list, f_n_list, p_n_list = [], [], [], []
        for eid in eids:
            off, ln = loc_map[eid]
            m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
            if m < 2:
                continue
            c_idx = np.arange(m, dtype=np.int64)[:, None] * CHUNK_FRAMES_S4 + np.arange(
                CHUNK_FRAMES_S4, dtype=np.int64
            )[None, :]
            c_pad = c_idx >= ln
            c_safe = np.minimum(c_idx, ln - 1) + off
            f_m_list.append(c_safe[:-1])
            p_m_list.append(c_pad[:-1])
            f_n_list.append(c_safe[1:])
            p_n_list.append(c_pad[1:])

        return {
            "bucket_idx": bucket_idx,
            "buf": buf,  # CPU float16 tensor (~40-50 GB)
            "f_m": np.concatenate(f_m_list, axis=0),
            "p_m": np.concatenate(p_m_list, axis=0),
            "f_n": np.concatenate(f_n_list, axis=0),
            "p_n": np.concatenate(p_n_list, axis=0),
        }

    def start_prefetch(self, bucket_idx: int) -> None:
        self._prefetch_err = None
        self._prefetched = None

        def _worker() -> None:
            try:
                data = self._load_bucket_sync(bucket_idx)
                with self._lock:
                    self._prefetched = (bucket_idx, data)
            except BaseException as exc:
                with self._lock:
                    self._prefetch_err = exc

        self._prefetch_thread = threading.Thread(target=_worker, daemon=True)
        self._prefetch_thread.start()

    def get_prefetched(self) -> Dict[str, Any]:
        assert self._prefetch_thread is not None
        self._prefetch_thread.join()
        if self._prefetch_err is not None:
            raise self._prefetch_err
        assert self._prefetched is not None
        _, data = self._prefetched
        self._prefetched = None
        self._prefetch_thread = None
        return data


@torch.inference_mode()
def precache_all_chunk_latents(
    chunk_encoder: ChunkEncoder,
    cache_dir: Path,
    out_path: Path,
    *,
    device: torch.device,
    benchmarks: Tuple[str, ...] = ("combination", "chain"),
    batch_chunks: int = 256,
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """Stream sequentially through every completed shard and cache `(8, 384)` FP16 chunk latents for ALL episodes."""
    t0 = time.monotonic()
    shard_index = DINOv2ShardIndex(cache_dir=cache_dir)
    chunk_encoder = chunk_encoder.to(device).eval()

    target_shards = [
        sm for sm in shard_index.completed_shards if sm["benchmark"] in benchmarks
    ]
    if not target_shards:
        raise RuntimeError(f"No completed shards found for benchmarks={benchmarks}")

    ep_chunk_spans: Dict[int, Tuple[int, int]] = {}
    all_latents_cpu: List[torch.Tensor] = []
    val_latents_by_bm: Dict[str, List[torch.Tensor]] = {bm: [] for bm in benchmarks}
    cur_c = 0
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )

    for sm in target_shards:
        bm = sm["benchmark"]
        sf = sm["patches_file"]
        mm = np.load(cache_dir / sf, mmap_mode="r")
        eps = sorted(sm["episodes"], key=lambda r: int(r["offset"]))
        # Read shard in sequential ~2048-frame slabs (~1.6 GB) and encode chunks on GPU
        slab_c_list: List[np.ndarray] = []
        slab_p_list: List[np.ndarray] = []
        slab_ep_meta: List[Tuple[int, str, int]] = []  # (ep_id, split, n_chunks)
        slab_chunks = 0

        def _flush_slab() -> None:
            nonlocal cur_c, slab_c_list, slab_p_list, slab_ep_meta, slab_chunks
            if not slab_ep_meta:
                return
            c_np = np.concatenate(slab_c_list, axis=0)
            p_np = np.concatenate(slab_p_list, axis=0)
            n_tot = len(c_np)
            out_slab = torch.empty((n_tot, NUM_SLOTS, MODEL_DIM), dtype=torch.float16)
            for s in range(0, n_tot, batch_chunks):
                e = min(s + batch_chunks, n_tot)
                ct = torch.from_numpy(c_np[s:e]).to(device=device, non_blocking=True)
                pt = torch.from_numpy(p_np[s:e]).to(device=device, non_blocking=True)
                with amp_ctx:
                    z = chunk_encoder(ct, pt, use_checkpoint=False)
                out_slab[s:e] = z.to(dtype=torch.float16).cpu()
            all_latents_cpu.append(out_slab)

            loc = 0
            for eid, sp, nc in slab_ep_meta:
                ep_chunk_spans[eid] = (cur_c, nc)
                if sp == "val" and len(val_latents_by_bm[bm]) < 500:
                    val_latents_by_bm[bm].append(out_slab[loc : loc + nc].float())
                cur_c += nc
                loc += nc
            slab_c_list, slab_p_list, slab_ep_meta, slab_chunks = [], [], [], 0

        for rec in eps:
            eid = int(rec["ep_id"])
            sp = str(rec["split"])
            off, ln = int(rec["offset"]), int(rec["length"])
            arr = np.array(mm[off : off + ln], dtype=np.float16, copy=True)
            m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
            base = np.arange(m, dtype=np.int64)[:, None] * CHUNK_FRAMES_S4 + np.arange(
                CHUNK_FRAMES_S4, dtype=np.int64
            )[None, :]
            fpad = base >= ln
            safe = np.minimum(base, ln - 1)
            slab_c_list.append(arr[safe])
            slab_p_list.append(fpad)
            slab_ep_meta.append((eid, sp, m))
            slab_chunks += m
            if slab_chunks >= 512:
                _flush_slab()
        _flush_slab()
        del mm
        print(
            f"[Precache] Done shard {sf} | cumulative chunks={cur_c:,} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )

    chunk_latents = torch.cat(all_latents_cpu, dim=0).contiguous()
    erank_stats: Dict[str, float] = {}
    for bm, vlist in val_latents_by_bm.items():
        if vlist:
            z_val = torch.cat(vlist, dim=0)[:4096].reshape(-1, NUM_SLOTS * MODEL_DIM)
            erank_stats[bm] = round(compute_erank(z_val), 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(
        {
            "chunk_latents": chunk_latents,
            "ep_chunk_spans": ep_chunk_spans,
            "benchmarks": list(benchmarks),
            "erank_val_p_m": erank_stats,
        },
        out_path,
    )
    info = {
        "out_path": str(out_path),
        "num_episodes": len(ep_chunk_spans),
        "num_chunks": int(chunk_latents.shape[0]),
        "size_mb": round(chunk_latents.nbytes / 1e6, 2),
        "erank_val_p_m": erank_stats,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    print(f"[Precache DONE] {json.dumps(info)}", flush=True)
    return info


def run_pretrain(args: argparse.Namespace) -> Path:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "chunk_encoder_last_ema.pt"

    if args.skip_if_done and ckpt_path.is_file():
        print(f"[SingleVidPretrain] Skipping completed pretrain: {ckpt_path}", flush=True)
        return ckpt_path

    seed_everything(args.seed)
    shard_index = DINOv2ShardIndex(cache_dir=args.cache_dir)
    benchmarks = tuple(args.benchmarks)
    for bm in benchmarks:
        present, needed = shard_index.check_benchmark_ready(bm, splits=("train",))
        if present < needed:
            raise RuntimeError(
                f"Benchmark {bm!r} train shards incomplete ({present}/{needed} eps). "
                f"Wait for shard transfer before Arm 2 pretraining."
            )

    tokenizer = FactorizedPatchTokenizer(
        in_dim=DINO_DIM, embed_dim=MODEL_DIM, patch_grid=PATCH_GRID, num_cameras=NUM_CAMERAS
    )
    chunk_encoder = ChunkEncoder(
        tokenizer=tokenizer,
        embed_dim=MODEL_DIM,
        num_slots=NUM_SLOTS,
        num_layers=3,
        num_heads=NUM_HEADS,
        ffn_dim=FFN_DIM,
        chunk_frames=CHUNK_FRAMES_S4,
        dropout=args.dropout,
    ).to(device)
    predictor = TwoLayerLatentPredictor(flat_dim=NUM_SLOTS * MODEL_DIM, hidden_dim=1536).to(device)

    enc_params = list(chunk_encoder.parameters())
    all_params = enc_params + list(predictor.parameters())
    optimizer = torch.optim.AdamW(
        all_params,
        lr=args.lr,
        betas=(DEFAULT_BETA1, DEFAULT_BETA2),
        weight_decay=args.weight_decay,
    )
    lr_scheduler = get_cosine_schedule_with_min_ratio(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=args.total_steps,
        min_lr_ratio=float(args.min_lr) / max(float(args.lr), 1e-12),
    )
    ema = EMAModel(
        enc_params,
        decay=args.ema_decay,
        min_decay=0.0,
        update_after_step=0,
        use_ema_warmup=False,
        inv_gamma=1.0,
        power=0.75,
        foreach=True,
    ).to(device)

    pool = SequentialMultiShardPool(
        shard_index,
        benchmarks=benchmarks,
        num_buckets=args.num_buckets,
        seed=args.seed,
    )

    use_bf16 = (not args.no_bf16) and (device.type == "cuda")
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if use_bf16
        else torch.autocast(device_type="cpu", enabled=False)
    )
    rng = np.random.default_rng(args.seed + 7700)

    # Distribute total_steps evenly across all `num_buckets` buckets (~1 full dataset pass)
    steps_per_bucket = max(1, (args.total_steps + args.num_buckets - 1) // args.num_buckets)
    config: Dict[str, Any] = {
        "experiment": "d0_arm2_singlevid_pretrain",
        "benchmarks": list(benchmarks),
        "seed": int(args.seed),
        "total_steps": int(args.total_steps),
        "batch_size": int(args.batch_size),
        "num_buckets": int(args.num_buckets),
        "steps_per_bucket": int(steps_per_bucket),
        "lr": float(args.lr),
        "min_lr": float(args.min_lr),
        "warmup_steps": int(args.warmup_steps),
        "lambda_pred": float(args.lambda_pred),
        "lambda_var": float(args.lambda_var),
        "lambda_cov": float(args.lambda_cov),
        "dropout": float(args.dropout),
        "detach_target": bool(not args.no_detach_target),
        "chunk_encoder_params": int(sum(p.numel() for p in enc_params)),
        "predictor_params": int(sum(p.numel() for p in predictor.parameters())),
        "total_train_eps": int(pool.total_eps),
        "total_train_pairs": int(pool.total_pairs),
    }
    atomic_write_json(config, out_dir / "pretrain_config.json")

    t_start = time.monotonic()
    history: List[Dict[str, Any]] = []
    step = 0
    bucket_cursor = 0

    # Resume support if `pretrain_resume.pt` exists
    resume_p = out_dir / "pretrain_resume.pt"
    if args.auto_resume and resume_p.is_file():
        rpl = torch.load(resume_p, map_location="cpu", weights_only=False)
        chunk_encoder.load_state_dict(rpl["chunk_encoder"], strict=True)
        predictor.load_state_dict(rpl["predictor"], strict=True)
        optimizer.load_state_dict(rpl["optimizer"])
        lr_scheduler.load_state_dict(rpl["lr_scheduler"])
        ema.load_state_dict(rpl["ema"])
        ema.to(device)
        step = int(rpl["step"])
        bucket_cursor = int(rpl["bucket_cursor"])
        pm_p = out_dir / "pretrain_metrics.json"
        if pm_p.is_file():
            try:
                history = [h for h in json.loads(pm_p.read_text()).get("history", []) if int(h["step"]) <= step]
            except Exception:
                pass
        print(f"[SingleVidPretrain RESUME] Resuming @step={step}/{args.total_steps} bucket={bucket_cursor}", flush=True)

    use_gpu_bucket = bool(args.bucket_gpu_resident and device.type == "cuda")
    use_prefetch = (not args.no_prefetch) and (not use_gpu_bucket) and (args.num_buckets > 1)

    if use_prefetch:
        pool.start_prefetch(bucket_cursor)
        cur_bucket = pool.get_prefetched()
        if step + steps_per_bucket < args.total_steps:
            pool.start_prefetch(bucket_cursor + 1)
    else:
        cur_bucket = pool._load_bucket_sync(bucket_cursor, to_device=device if use_gpu_bucket else None)

    print(
        f"[SingleVidPretrain START] steps={step}->{args.total_steps} B={args.batch_size} "
        f"buckets={args.num_buckets} ({steps_per_bucket} steps/bucket) gpu_bucket={use_gpu_bucket} "
        f"prefetch={use_prefetch} enc_params={config['chunk_encoder_params']/1e6:.3f}M",
        flush=True,
    )

    acc = {"total": 0.0, "pred": 0.0, "var": 0.0, "cov": 0.0, "std_mean": 0.0, "std_min": 0.0, "off_rms": 0.0, "n": 0}
    t_log = time.monotonic()

    while step < args.total_steps:
        n_pairs = len(cur_bucket["f_m"])
        buf = cur_bucket["buf"]
        f_m = cur_bucket["f_m"]
        p_m_arr = cur_bucket["p_m"]
        f_n = cur_bucket["f_n"]
        p_n_arr = cur_bucket["p_n"]

        steps_this_bucket = min(steps_per_bucket, args.total_steps - step)
        for _ in range(steps_this_bucket):
            step += 1
            idx = rng.integers(0, n_pairs, size=args.batch_size)
            fm_t = torch.from_numpy(f_m[idx]).to(device=buf.device, non_blocking=True)
            pm_mask = torch.from_numpy(p_m_arr[idx]).to(device=device, non_blocking=True)
            fn_t = torch.from_numpy(f_n[idx]).to(device=buf.device, non_blocking=True)
            pn_mask = torch.from_numpy(p_n_arr[idx]).to(device=device, non_blocking=True)

            chunk_encoder.train()
            predictor.train()
            optimizer.zero_grad(set_to_none=True)

            with amp_ctx:
                if use_gpu_bucket:
                    z_m = chunk_encoder.encode_indexed(
                        buf,
                        fm_t,
                        pm_mask,
                        use_checkpoint=args.use_checkpoint,
                        checkpoint_group_size=args.checkpoint_group_size,
                    )
                    z_n = chunk_encoder.encode_indexed(
                        buf,
                        fn_t,
                        pn_mask,
                        use_checkpoint=args.use_checkpoint,
                        checkpoint_group_size=args.checkpoint_group_size,
                    )
                else:
                    c_m = buf[fm_t].to(device=device, non_blocking=True)
                    c_n = buf[fn_t].to(device=device, non_blocking=True)
                    z_m = chunk_encoder(
                        c_m,
                        pm_mask,
                        use_checkpoint=args.use_checkpoint,
                        checkpoint_group_size=args.checkpoint_group_size,
                    )  # (B, 8, 384)
                    z_n = chunk_encoder(
                        c_n,
                        pn_mask,
                        use_checkpoint=args.use_checkpoint,
                        checkpoint_group_size=args.checkpoint_group_size,
                    )  # (B, 8, 384)
                pred_n = predictor(z_m)

            # Strictly FP32 losses (SmoothL1 + VICReg var/cov on flattened p_m & p_{m+1})
            tgt_n = z_n.detach().float() if (not args.no_detach_target) else z_n.float()
            l_pred = F.smooth_l1_loss(pred_n.float(), tgt_n, beta=1.0)
            v_m, c_m_loss, st_m = vicreg_var_cov_loss(z_m.float().reshape(args.batch_size, -1))
            v_n, c_n_loss, _ = vicreg_var_cov_loss(z_n.float().reshape(args.batch_size, -1))
            l_var = 0.5 * (v_m + v_n)
            l_cov = 0.5 * (c_m_loss + c_n_loss)
            total_loss = (
                args.lambda_pred * l_pred + args.lambda_var * l_var + args.lambda_cov * l_cov
            )

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, args.grad_clip_norm)
            optimizer.step()
            lr_scheduler.step()
            ema.step(enc_params)

            acc["total"] += float(total_loss.item())
            acc["pred"] += float(l_pred.item())
            acc["var"] += float(l_var.item())
            acc["cov"] += float(l_cov.item())
            acc["std_mean"] += st_m["std_mean"]
            acc["std_min"] += st_m["std_min"]
            acc["off_rms"] += st_m["off_diag_rms"]
            acc["n"] += 1

            if step % args.log_every == 0 or step == args.total_steps:
                n_a = max(acc["n"], 1)
                dt = max(time.monotonic() - t_log, 1e-6)
                with torch.no_grad():
                    zm_flat = z_m.detach().float().reshape(args.batch_size, -1)
                    zn_flat = z_n.detach().float().reshape(args.batch_size, -1)
                    er_b = compute_erank(zm_flat)
                    # Evaluate deterministic eval()-mode std on a 128-sample slice to catch any dropout collapse
                    n_chk = min(128, args.batch_size)
                    chunk_encoder.eval()
                    with amp_ctx:
                        if use_gpu_bucket:
                            zm_ev = chunk_encoder.encode_indexed(
                                buf, fm_t[:n_chk], pm_mask[:n_chk], use_checkpoint=False
                            )
                        else:
                            zm_ev = chunk_encoder(
                                buf[fm_t[:n_chk]].to(device=device, non_blocking=True),
                                pm_mask[:n_chk],
                                use_checkpoint=False,
                            )
                    chunk_encoder.train()
                    zm_ev_f = zm_ev.float().reshape(n_chk, -1)
                    eval_std = float(zm_ev_f.std(dim=0, unbiased=False).mean().item())
                    # Centered consecutive cosine similarity, identity & zero-prediction SmoothL1 baselines
                    zm_c = zm_flat - zm_flat.mean(dim=0, keepdim=True)
                    zn_c = zn_flat - zn_flat.mean(dim=0, keepdim=True)
                    consec_cos = float(F.cosine_similarity(zm_c, zn_c, dim=-1).mean().item())
                    sl1_zero = float(F.smooth_l1_loss(torch.zeros_like(zn_c), zn_c, beta=1.0).item())
                    sl1_id = float(F.smooth_l1_loss(zm_flat, zn_flat, beta=1.0).item())
                    mean_abs = float(zm_flat.mean(dim=0).abs().mean().item())
                rec = {
                    "step": step,
                    "bucket": bucket_cursor,
                    "elapsed_sec": round(time.monotonic() - t_start, 1),
                    "total_loss": round(acc["total"] / n_a, 5),
                    "pred_loss": round(acc["pred"] / n_a, 5),
                    "var_loss": round(acc["var"] / n_a, 5),
                    "cov_loss": round(acc["cov"] / n_a, 5),
                    "std_mean": round(acc["std_mean"] / n_a, 4),
                    "std_min": round(acc["std_min"] / n_a, 4),
                    "eval_std": round(eval_std, 4),
                    "mean_abs": round(mean_abs, 4),
                    "consec_cos": round(consec_cos, 4),
                    "sl1_id": round(sl1_id, 4),
                    "sl1_zero": round(sl1_zero, 4),
                    "off_diag_rms": round(acc["off_rms"] / n_a, 4),
                    "batch_erank": round(er_b, 2),
                    "lr": optimizer.param_groups[0]["lr"],
                }
                history.append(rec)
                print(
                    f"[SingleVid step {step:5d}/{args.total_steps} b={bucket_cursor:02d}] "
                    f"loss={rec['total_loss']:.4f} (pred={rec['pred_loss']:.4f}/id={rec['sl1_id']:.3f}/z0={rec['sl1_zero']:.3f}, "
                    f"var={rec['var_loss']:.4f}, cov={rec['cov_loss']:.4f}) "
                    f"std={rec['std_mean']:.3f}/{rec['std_min']:.3f} ev_std={rec['eval_std']:.3f} "
                    f"mabs={rec['mean_abs']:.3f} ccos={rec['consec_cos']:+.3f} erankB={rec['batch_erank']:.1f} "
                    f"({n_a/dt:.1f} it/s)",
                    flush=True,
                )
                atomic_write_json({"config": config, "history": history}, out_dir / "pretrain_metrics.json")
                acc = {k: 0.0 for k in acc}
                acc["n"] = 0
                t_log = time.monotonic()

            if step % 4000 == 0 and step < args.total_steps:
                ema.store(enc_params)
                ema.copy_to(enc_params)
                atomic_torch_save(
                    {
                        "step": step,
                        "config": config,
                        "chunk_encoder": {k: v.detach().cpu() for k, v in chunk_encoder.state_dict().items()},
                    },
                    out_dir / f"chunk_encoder_step{step}.pt",
                )
                ema.restore(enc_params)

        if step < args.total_steps:
            # Save aligned resume checkpoint every 2 buckets (~668 steps) right at bucket boundary
            if (bucket_cursor + 1) % 2 == 0:
                atomic_torch_save(
                    {
                        "step": step,
                        "bucket_cursor": bucket_cursor + 1,
                        "chunk_encoder": {k: v.detach().cpu() for k, v in chunk_encoder.state_dict().items()},
                        "predictor": {k: v.detach().cpu() for k, v in predictor.state_dict().items()},
                        "optimizer": optimizer.state_dict(),
                        "lr_scheduler": lr_scheduler.state_dict(),
                        "ema": ema.state_dict(),
                    },
                    resume_p,
                )
            # Free current bucket memory immediately before loading next bucket
            del cur_bucket, buf, f_m, p_m_arr, f_n, p_n_arr
            if use_gpu_bucket:
                torch.cuda.empty_cache()
            bucket_cursor += 1
            if use_prefetch:
                cur_bucket = pool.get_prefetched()
                if step + steps_per_bucket < args.total_steps:
                    pool.start_prefetch(bucket_cursor + 1)
            else:
                cur_bucket = pool._load_bucket_sync(bucket_cursor, to_device=device if use_gpu_bucket else None)

    # Save final EMA ChunkEncoder
    ema.store(enc_params)
    ema.copy_to(enc_params)
    atomic_torch_save(
        {
            "step": step,
            "wall_seconds": round(time.monotonic() - t_start, 1),
            "config": config,
            "chunk_encoder": {k: v.detach().cpu() for k, v in chunk_encoder.state_dict().items()},
        },
        ckpt_path,
    )
    ema.restore(enc_params)
    print(f"[SingleVidPretrain DONE] Saved {ckpt_path} in {(time.monotonic()-t_start)/60:.1f}min", flush=True)
    return ckpt_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", type=Path, default=DINOV2_CACHE_DIR)
    p.add_argument("--output-dir", type=Path, default=D0_OUTPUT_DIR / "pretrain_singlevid")
    p.add_argument("--benchmarks", nargs="+", default=["combination", "chain"])
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--total-steps", type=int, default=16000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-buckets", type=int, default=18)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    p.add_argument("--grad-clip-norm", type=float, default=DEFAULT_GRAD_CLIP)
    p.add_argument("--ema-decay", type=float, default=DEFAULT_EMA_DECAY)
    p.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    p.add_argument("--no-detach-target", action="store_true")
    p.add_argument("--lambda-pred", type=float, default=1.0)
    p.add_argument("--lambda-var", type=float, default=1.0)
    p.add_argument("--lambda-cov", type=float, default=0.04)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--use-checkpoint", action="store_true")
    p.add_argument("--checkpoint-group-size", type=int, default=128)
    p.add_argument("--bucket-gpu-resident", action="store_true")
    p.add_argument("--no-prefetch", action="store_true")
    p.add_argument("--auto-resume", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    p.add_argument("--precache-only", action="store_true")
    p.add_argument("--also-precache", action="store_true")
    p.add_argument("--precache-out", type=Path, default=None)
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    ckpt_path = out_dir / "chunk_encoder_last_ema.pt"
    if not args.precache_only:
        ckpt_path = run_pretrain(args)

    if args.precache_only or args.also_precache:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        tokenizer = FactorizedPatchTokenizer(
            in_dim=DINO_DIM, embed_dim=MODEL_DIM, patch_grid=PATCH_GRID, num_cameras=NUM_CAMERAS
        )
        ce = ChunkEncoder(
            tokenizer=tokenizer,
            embed_dim=MODEL_DIM,
            num_slots=NUM_SLOTS,
            num_layers=3,
            num_heads=NUM_HEADS,
            ffn_dim=FFN_DIM,
            chunk_frames=CHUNK_FRAMES_S4,
            dropout=args.dropout,
        )
        pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ce.load_state_dict(pl["chunk_encoder"], strict=True)
        precache_out = args.precache_out or (out_dir / "chunk_latents_all.pt")
        info = precache_all_chunk_latents(
            ce,
            cache_dir=args.cache_dir,
            out_path=precache_out,
            device=dev,
            benchmarks=tuple(args.benchmarks),
            use_bf16=not args.no_bf16,
        )
        atomic_write_json(info, out_dir / "precache_info.json")


if __name__ == "__main__":
    main()
