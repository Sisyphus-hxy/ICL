"""E34 Phase B Step 2: Three-Dataset Shared Behavior Encoder Pretraining (`E34_multi_B_mean`).

Strict Adherence to E33 Group B (`B_mean`) & E34 Experimental Discipline:
  - Architecture: Unmodified 42.55M `LocalBehaviorEncoder`, 4x768 behavior token interface,
    `URBEModel(compact_manifold=True, op_dim=384, use_reuse=True)`, frozen CLIP ViT-B/16.
  - Initialization: Loaded strictly from E29 `B_reuse` Seed 42 (`last_ema.pt`).
  - Objective: `L_LAM + 0.25 * L_CVGeo + 0.25 * L_reuse + 0.15 * L_mean` (exact E33 `B_mean`).
  - Data: Strictly Train-only unlabeled RGB videos from all 3 datasets:
      * Dataset 0: LIBERO Goal Chain (13,995 train eps)
      * Dataset 1: LIBERO Spatial Combination (6,090 unique train eps)
      * Dataset 2: RLBench-18 PerAct (1,800 train eps)
    ZERO Val/Test videos, ZERO Depth, ZERO GT Actions, ZERO Task IDs, ZERO Layout IDs,
    ZERO manual pairs.
  - Sampling: Dataset-balanced paired sampling (86 Chain + 86 Combination + 84 RLBench = 256)
    with globally unique `ep_ids` so `UnifiedReuseModule` naturally allows cross-dataset donors.
  - Training budget: 32,184 steps, Seed 42, exact E33-B AdamW + Cosine LR + EMA (0.999).
  - Evaluates & saves `last_ema.pt` (zero test-set checkpoint selection).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e16.video_relations import compute_clip_state_change_targets
from e18.geometry_relations import LinearCVCCAEncoder, compute_weighted_displacement_loss
from e29.model import E29BehaviorModel
from e33.regularizers import compute_mean_centering_loss

from . import (
    E5_CACHE_DIR,
    E9_DENSE_CACHE_DIR,
    E16_MOTION_CACHE_DIR,
    E18_RLBENCH_CACHE_DIR,
    E30_COMBO_CACHE_DIR,
    FULL_PRETRAIN_STEPS,
    LOCAL_WINDOW_LEN,
    OP_DIM,
    e29_breuse_ckpt,
    e34_multi_encoder_dir,
    ensure_dirs,
)
from .build_multidata_cache import (
    COMBO_MOTION_DIR,
    CV_GEO_CCA_MULTI_CKPT,
    RLBENCH_TRAIN1800_DIR,
)


class UnlabeledVideoDatasetBank:
    """Strictly unlabeled (RGB CLIP + 2D optical flow only, ZERO actions) single-dataset bank."""

    def __init__(
        self,
        *,
        name: str,
        dataset_id: int,
        ep_id_offset: int,
        episodes_json: Path,
        frame_features_npy: Path,
        frame_offsets_npy: Path,
        ep_lengths_npy: Path,
        motion_features_npy: Path,
        motion_mean_npy: Path,
        motion_std_npy: Path,
        device: torch.device,
        resident_on_device: bool = True,
        val_episodes_json: Optional[Path] = None,
        val_frame_features_npy: Optional[Path] = None,
        val_frame_offsets_npy: Optional[Path] = None,
        val_ep_lengths_npy: Optional[Path] = None,
    ):
        self.name = str(name)
        self.dataset_id = int(dataset_id)
        self.ep_id_offset = int(ep_id_offset)
        self.device = device
        self.storage_device = device if resident_on_device else torch.device("cpu")

        eps = json.loads(episodes_json.read_text())
        self.episodes = eps
        ep_lengths_np = np.load(ep_lengths_npy, allow_pickle=False).astype(np.int64)
        frame_offsets_np = np.load(frame_offsets_npy, allow_pickle=False).astype(np.int64)

        # Load strictly RGB CLIP features and 2D optical flow — NEVER load any action array!
        ff_np = np.load(frame_features_npy, allow_pickle=False)
        mf_np = np.load(motion_features_npy, allow_pickle=False)
        m_mean = np.load(motion_mean_npy, allow_pickle=False).astype(np.float32)
        m_std = np.load(motion_std_npy, allow_pickle=False).astype(np.float32)

        self.frame_features = torch.from_numpy(ff_np).to(self.storage_device)
        self.motion_features = torch.from_numpy(mf_np).to(self.storage_device)
        self.ep_lengths = torch.from_numpy(ep_lengths_np).to(self.storage_device)
        self.frame_offsets = torch.from_numpy(frame_offsets_np).to(self.storage_device)
        self.motion_mean = torch.from_numpy(m_mean).to(device=self.device, dtype=torch.float32)
        self.motion_std = torch.from_numpy(m_std).to(device=self.device, dtype=torch.float32)

        # Collect strictly `fold == "train"` start frames (stride 16 / all valid starts matching E9/E16)
        train_ep_ids = [i for i, e in enumerate(eps) if e["fold"] == "train"]
        self.num_train_episodes = len(train_ep_ids)
        tr_eps_l, tr_frs_l = [], []
        self.multi_eps: List[np.ndarray] = []
        self.multi_frames: List[np.ndarray] = []
        running_idx = 0
        for ei in train_ep_ids:
            T = int(ep_lengths_np[ei])
            # Valid clip starts: stride 4 (dense coverage, matching E9 LocalClipFeatureBank)
            fs = np.arange(0, max(1, T - 1), 4, dtype=np.int64)
            tr_eps_l.append(np.full(len(fs), ei, dtype=np.int64))
            tr_frs_l.append(fs)
            if len(fs) >= 2 and int(fs[-1] - fs[0]) >= 16:
                idxs = np.arange(running_idx, running_idx + len(fs), dtype=np.int64)
                self.multi_eps.append(idxs)
                self.multi_frames.append(fs)
            running_idx += len(fs)
        self.train_episodes = np.concatenate(tr_eps_l)
        self.train_frames = np.concatenate(tr_frs_l)
        self.num_train_starts = int(len(self.train_episodes))
        self.num_multi_eps = len(self.multi_eps)

        # Build compact read-only validation clip index (never enters training!)
        if val_episodes_json is not None:
            v_eps = json.loads(val_episodes_json.read_text())
            v_el = np.load(val_ep_lengths_npy, allow_pickle=False).astype(np.int64)
            v_fo = np.load(val_frame_offsets_npy, allow_pickle=False).astype(np.int64)
            v_ff = np.load(val_frame_features_npy, allow_pickle=False)
            self.val_frame_features = torch.from_numpy(v_ff).to(torch.device("cpu"))
            self.val_ep_lengths = torch.from_numpy(v_el)
            self.val_frame_offsets = torch.from_numpy(v_fo)
            val_ids = [i for i, e in enumerate(v_eps) if e.get("fold", e.get("split")) == "val"]
        else:
            self.val_frame_features = None
            self.val_ep_lengths = None
            self.val_frame_offsets = None
            val_ids = [i for i, e in enumerate(eps) if e["fold"] == "val"]

        v_ep_l, v_fr_l = [], []
        el_src = v_el if val_episodes_json is not None else ep_lengths_np
        for ei in val_ids:
            T = int(el_src[ei])
            fs = np.arange(0, max(1, T - LOCAL_WINDOW_LEN + 1), 16, dtype=np.int64)
            v_ep_l.append(np.full(len(fs), ei, dtype=np.int64))
            v_fr_l.append(fs)
        self.val_episodes = np.concatenate(v_ep_l) if v_ep_l else np.zeros(0, dtype=np.int64)
        self.val_frames = np.concatenate(v_fr_l) if v_fr_l else np.zeros(0, dtype=np.int64)

    def sample_paired_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        within_ep_frac: float = 0.5,
    ) -> Dict[str, Any]:
        assert batch_size % 2 == 0
        M = batch_size // 2
        n_within = int(round(M * within_ep_frac)) if self.num_multi_eps > 0 else 0
        n_cross = M - n_within

        idx_a = np.empty(M, dtype=np.int64)
        idx_b = np.empty(M, dtype=np.int64)
        if n_within > 0:
            ep_choices = rng.choice(
                self.num_multi_eps, size=n_within, replace=(n_within > self.num_multi_eps)
            )
            for k, e_i in enumerate(ep_choices):
                arr = self.multi_eps[e_i]
                frs = self.multi_frames[e_i]
                i0 = int(rng.integers(len(arr)))
                f0 = int(frs[i0])
                far = np.flatnonzero(np.abs(frs - f0) >= 16)
                i1 = int(far[rng.integers(len(far))]) if len(far) > 0 else int(rng.integers(len(arr)))
                idx_a[k] = arr[i0]
                idx_b[k] = arr[i1]
        if n_cross > 0:
            idx_a[n_within:] = rng.integers(0, self.num_train_starts, size=n_cross)
            idx_b[n_within:] = rng.integers(0, self.num_train_starts, size=n_cross)

        interleaved = np.empty(batch_size, dtype=np.int64)
        interleaved[0::2] = idx_a
        interleaved[1::2] = idx_b

        ep_np = self.train_episodes[interleaved]
        fr_np = self.train_frames[interleaved]
        return self._gather(ep_np, fr_np)

    def _gather(self, ep_np: np.ndarray, fr_np: np.ndarray) -> Dict[str, Any]:
        dev = self.storage_device
        c_ep = torch.as_tensor(ep_np, dtype=torch.long, device=dev)
        c_fr = torch.as_tensor(fr_np, dtype=torch.long, device=dev)
        c_len = self.ep_lengths[c_ep]
        c_off = self.frame_offsets[c_ep]
        win = torch.arange(LOCAL_WINDOW_LEN, device=dev, dtype=torch.long)[None, :]
        raw_steps = c_fr[:, None] + win
        pad_mask = raw_steps >= c_len[:, None]
        clamped = torch.minimum(raw_steps, (c_len - 1).clamp_min(0)[:, None])
        g_idx = c_off[:, None] + clamped

        clip_rgb = self.frame_features[g_idx].to(dtype=torch.float32)
        clip_rgb = clip_rgb.masked_fill(pad_mask[:, :, None, None], 0.0)
        clip_motion = self.motion_features[g_idx].to(dtype=torch.float32)
        clip_motion = clip_motion.masked_fill(pad_mask[:, :, None, None], 0.0)

        if dev != self.device:
            clip_rgb = clip_rgb.to(self.device, non_blocking=True)
            clip_motion = clip_motion.to(self.device, non_blocking=True)
            pad_mask = pad_mask.to(self.device, non_blocking=True)

        clip_motion = ((clip_motion - self.motion_mean[None, None]) / self.motion_std[None, None]).clamp(-8.0, 8.0)
        clip_motion = clip_motion.masked_fill(pad_mask[:, :, None, None], 0.0)

        global_ep_ids = torch.as_tensor(ep_np + self.ep_id_offset, dtype=torch.long, device=self.device)
        ds_ids = torch.full((len(ep_np),), self.dataset_id, dtype=torch.long, device=self.device)
        return {
            "clip_rgb": clip_rgb,
            "clip_pad_mask": pad_mask,
            "clip_motion": clip_motion,
            "ep_ids": global_ep_ids,
            "ds_ids": ds_ids,
            "actions_10d": None,
        }

    def gather_val_clips(self, max_clips: int = 2048, seed: int = 12345) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(seed + self.dataset_id)
        n = min(int(max_clips), len(self.val_episodes))
        idx = rng.choice(len(self.val_episodes), size=n, replace=False) if n < len(self.val_episodes) else np.arange(n)
        ep_np = self.val_episodes[idx]
        fr_np = self.val_frames[idx]

        ff = self.val_frame_features if self.val_frame_features is not None else self.frame_features
        el = self.val_ep_lengths if self.val_ep_lengths is not None else self.ep_lengths
        fo = self.val_frame_offsets if self.val_frame_offsets is not None else self.frame_offsets
        src_dev = ff.device

        c_ep = torch.as_tensor(ep_np, dtype=torch.long, device=src_dev)
        c_fr = torch.as_tensor(fr_np, dtype=torch.long, device=src_dev)
        c_len = el[c_ep]
        c_off = fo[c_ep]
        win = torch.arange(LOCAL_WINDOW_LEN, device=src_dev, dtype=torch.long)[None, :]
        raw = c_fr[:, None] + win
        pad = raw >= c_len[:, None]
        clamped = torch.minimum(raw, (c_len - 1).clamp_min(0)[:, None])
        g_idx = c_off[:, None] + clamped
        rgb = ff[g_idx].to(dtype=torch.float32)
        rgb = rgb.masked_fill(pad[:, :, None, None], 0.0)
        global_ep = torch.as_tensor(ep_np + self.ep_id_offset, dtype=torch.long, device=self.device)
        return rgb.to(self.device), pad.to(self.device), global_ep


@torch.inference_mode()
def evaluate_multidata_validation(
    model: E29BehaviorModel,
    banks: List[UnlabeledVideoDatasetBank],
    device: torch.device,
    val_clips_per_ds: int = 1536,
) -> Dict[str, Any]:
    """Read-only held-out validation across all 3 datasets + 3x3 cross-dataset donor routing matrix."""
    model.eval()
    per_ds: Dict[str, Any] = {}
    all_zop = []
    all_ep = []
    all_ds = []
    all_v0 = []

    def _erank(x: torch.Tensor) -> float:
        xc = x.float() - x.float().mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(xc)
        p = (s * s) / (s * s).sum().clamp_min(1e-12)
        return float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item())

    for bank in banks:
        rgb, pad, ep_ids = bank.gather_val_clips(max_clips=val_clips_per_ds, seed=12345)
        N = rgb.shape[0]
        bs_l = []
        sq_err = 0.0
        dv_sum = 0.0
        dv_sq = 0.0
        n_elem = 0.0
        for s in range(0, N, 256):
            e = min(s + 256, N)
            r_b, p_b = rgb[s:e], pad[s:e]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_t = model.encode_local_behavior(r_b, p_b)
                tg = compute_clip_state_change_targets(r_b, p_b, None)
                pdv, _ = model.predict_state_change_from_b(tg["v0"], b_t)
            bs_l.append(b_t.float())
            w = tg["seg_valid"].float()[:, :, None, None]
            diff = (pdv.float() - tg["delta_v_seg"].float()) * w
            sq_err += float(diff.square().sum().item())
            dv_w = tg["delta_v_seg"].float() * w
            dv_sum += float(dv_w.sum().item())
            dv_sq += float(dv_w.square().sum().item())
            n_elem += float(w.sum().item()) * 2.0 * 768.0
            if s == 0:
                all_v0.append(tg["v0"].float()[:128])

        B_all = torch.cat(bs_l, dim=0)
        z_full = B_all.reshape(N, -1)
        z_op = B_all[:, :, :OP_DIM].reshape(N, -1)
        z_res = B_all[:, :, OP_DIM:].reshape(N, -1)

        zn = F.normalize(z_op, dim=-1, eps=1e-6)
        aniso = float((zn.mean(dim=0).square().sum().item() * N - 1.0) / max(N - 1, 1))
        mse = sq_err / max(n_elem, 1.0)
        mean_dv = dv_sum / max(n_elem, 1.0)
        var_dv = max(dv_sq / max(n_elem, 1.0) - mean_dv * mean_dv, 1e-12)
        r2 = 1.0 - mse / var_dv

        per_ds[bank.name] = {
            "val_dv_mse": round(mse, 6),
            "val_dv_r2": round(r2, 4),
            "erank_full": round(_erank(z_full), 2),
            "erank_op": round(_erank(z_op), 2),
            "erank_res": round(_erank(z_res), 2),
            "aniso_op": round(aniso, 5),
        }
        all_zop.append(z_op[:128])
        all_ep.append(ep_ids[:128])
        all_ds.append(torch.full((min(128, N),), bank.dataset_id, dtype=torch.long, device=device))

    # Pooled geometry & 3x3 cross-dataset donor routing diagnostic (384 balanced val clips)
    z_pool = torch.cat(all_zop, dim=0)
    ep_pool = torch.cat(all_ep, dim=0)
    ds_pool = torch.cat(all_ds, dim=0)
    v0_pool = torch.cat(all_v0, dim=0)
    Np = z_pool.shape[0]
    zpn = F.normalize(z_pool, dim=-1, eps=1e-6)
    pooled_aniso = float((zpn.mean(dim=0).square().sum().item() * Np - 1.0) / max(Np - 1, 1))
    pooled_erank_op = _erank(z_pool)

    donor_matrix = np.zeros((3, 3), dtype=np.float64)
    if model.reuse_module is not None:
        valid_mask = ep_pool[:, None] != ep_pool[None, :]
        W, _, _ = model.reuse_module.compute_relation_weights(z_pool, valid_mask)
        for qd in range(3):
            qm = ds_pool == qd
            for dd in range(3):
                dm = ds_pool == dd
                donor_matrix[qd, dd] = float(W[qm][:, dm].sum(dim=-1).mean().item())

    cross_ds_frac = float(1.0 - np.trace(donor_matrix) / 3.0)
    mean_dv_mse = float(np.mean([per_ds[b.name]["val_dv_mse"] for b in banks]))
    mean_dv_r2 = float(np.mean([per_ds[b.name]["val_dv_r2"] for b in banks]))

    return {
        "per_dataset": per_ds,
        "mean_val_dv_mse": round(mean_dv_mse, 6),
        "mean_val_dv_r2": round(mean_dv_r2, 4),
        "pooled_erank_op": round(pooled_erank_op, 2),
        "pooled_aniso_op": round(pooled_aniso, 5),
        "cross_dataset_donor_matrix": [[round(float(x), 4) for x in row] for row in donor_matrix.tolist()],
        "cross_dataset_donor_frac": round(cross_ds_frac, 4),
    }


def _save_e34_snapshot(
    model: E29BehaviorModel,
    config: Dict[str, Any],
    step: int,
    val_m: Dict[str, Any],
    out_path: Path,
) -> None:
    payload: Dict[str, Any] = {
        "stage": f"e34_multi_B_mean_s{config['seed']}",
        "step": int(step),
        "local_encoder": {k: v.detach().cpu() for k, v in model.local_encoder.state_dict().items()},
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": config,
        "val_metrics": val_m,
    }
    if model.reuse_module is not None:
        payload["reuse_module"] = {
            k: v.detach().cpu()
            for k, v in model.reuse_module.state_dict().items()
            if not k.startswith("queue_")
        }
    atomic_torch_save(payload, out_path)


def run_e34_multidata_pretraining(args: argparse.Namespace) -> Path:
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.output_dir) if args.output_dir is not None else e34_multi_encoder_dir(args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (run_dir / "last_ema.pt").is_file() and (run_dir / "metrics.json").is_file():
        print(f"[E34 Pretrain] Skipping completed run: {run_dir}", flush=True)
        return run_dir / "last_ema.pt"

    seed_everything(args.seed)
    t0 = time.monotonic()

    # Load all 3 unlabeled train-only dataset banks
    bank_chain = UnlabeledVideoDatasetBank(
        name="chain",
        dataset_id=0,
        ep_id_offset=0,
        episodes_json=E5_CACHE_DIR / "episodes.json",
        frame_features_npy=E9_DENSE_CACHE_DIR / "frame_features.npy",
        frame_offsets_npy=E9_DENSE_CACHE_DIR / "frame_offsets.npy",
        ep_lengths_npy=E9_DENSE_CACHE_DIR / "ep_lengths.npy",
        motion_features_npy=E16_MOTION_CACHE_DIR / "motion_features.npy",
        motion_mean_npy=E16_MOTION_CACHE_DIR / "motion_mean.npy",
        motion_std_npy=E16_MOTION_CACHE_DIR / "motion_std.npy",
        device=device,
        resident_on_device=bool(args.gpu_resident_cache),
    )
    bank_combo = UnlabeledVideoDatasetBank(
        name="combination",
        dataset_id=1,
        ep_id_offset=100_000,
        episodes_json=E30_COMBO_CACHE_DIR / "episodes.json",
        frame_features_npy=E30_COMBO_CACHE_DIR / "frame_features.npy",
        frame_offsets_npy=E30_COMBO_CACHE_DIR / "frame_offsets.npy",
        ep_lengths_npy=E30_COMBO_CACHE_DIR / "ep_lengths.npy",
        motion_features_npy=COMBO_MOTION_DIR / "motion_features.npy",
        motion_mean_npy=COMBO_MOTION_DIR / "motion_mean.npy",
        motion_std_npy=COMBO_MOTION_DIR / "motion_std.npy",
        device=device,
        resident_on_device=bool(args.gpu_resident_cache),
    )
    bank_rlb = UnlabeledVideoDatasetBank(
        name="rlbench",
        dataset_id=2,
        ep_id_offset=200_000,
        episodes_json=RLBENCH_TRAIN1800_DIR / "episodes.json",
        frame_features_npy=RLBENCH_TRAIN1800_DIR / "frame_features.npy",
        frame_offsets_npy=RLBENCH_TRAIN1800_DIR / "frame_offsets.npy",
        ep_lengths_npy=RLBENCH_TRAIN1800_DIR / "ep_lengths.npy",
        motion_features_npy=RLBENCH_TRAIN1800_DIR / "motion_features.npy",
        motion_mean_npy=RLBENCH_TRAIN1800_DIR / "motion_mean.npy",
        motion_std_npy=RLBENCH_TRAIN1800_DIR / "motion_std.npy",
        device=device,
        resident_on_device=bool(args.gpu_resident_cache),
        # Strictly read-only held-out val split from E18 cache for monitoring
        val_episodes_json=E18_RLBENCH_CACHE_DIR / "episodes.json",
        val_frame_features_npy=E18_RLBENCH_CACHE_DIR / "frame_features.npy",
        val_frame_offsets_npy=E18_RLBENCH_CACHE_DIR / "frame_offsets.npy",
        val_ep_lengths_npy=E18_RLBENCH_CACHE_DIR / "ep_lengths.npy",
    )
    banks = [bank_chain, bank_combo, bank_rlb]
    batch_splits = (86, 86, 84)  # sum = 256, all even for paired displacement loss!
    assert sum(batch_splits) == args.batch_size

    print(
        f"[E34 Pretrain] Loaded 3 unlabeled banks in {time.monotonic()-t0:.1f}s: "
        f"Chain={bank_chain.num_train_episodes:,} eps ({bank_chain.num_train_starts:,} starts), "
        f"Combo={bank_combo.num_train_episodes:,} eps ({bank_combo.num_train_starts:,} starts), "
        f"RLBench={bank_rlb.num_train_episodes:,} eps ({bank_rlb.num_train_starts:,} starts) | "
        f"dev={torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}",
        flush=True,
    )

    # Load shared 3-dataset LinearCVCCAEncoder (unlabeled optical flow only)
    cv_ckpt = Path(args.cv_geo_ckpt)
    assert cv_ckpt.is_file(), f"Missing CV-Geo CCA checkpoint: {cv_ckpt}"
    cv_pl = torch.load(cv_ckpt, map_location="cpu", weights_only=False)
    cv_geo_enc = LinearCVCCAEncoder(**cv_pl["config"]).to(device).eval()
    cv_geo_enc.load_state_dict(cv_pl["state_dict"], strict=True)
    for p in cv_geo_enc.parameters():
        p.requires_grad_(False)

    # Instantiate exact E29/E33 E29BehaviorModel and initialize from E29 B_reuse Seed 42!
    init_ckpt = Path(args.init_ckpt)
    assert init_ckpt.is_file(), f"Missing E29 B_reuse init checkpoint: {init_ckpt}"
    model = E29BehaviorModel(
        use_reuse=True,
        use_compat=False,
        init_seed=args.seed,
        top_k_donors=16,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        max_skew_alpha=0.06,
        dropout=0.10,
    ).to(device)
    init_pl = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(init_pl["model"], strict=True)
    assert not missing and not unexpected
    assert model.compat_head is None
    assert model.reuse_module is not None
    print(
        f"[E34 Pretrain] Initialized cleanly from {init_ckpt} (step={init_pl.get('step')}) | "
        f"enc_params={sum(p.numel() for p in model.local_encoder.parameters())/1e6:.2f}M",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.95, 0.999),
        weight_decay=args.weight_decay,
    )
    total_steps = int(args.total_steps)
    warmup_steps = max(1, int(args.lr_warmup_proportion * total_steps))
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    ema = EMAModel(
        model.parameters(),
        decay=args.ema_decay,
        min_decay=0.0,
        update_after_step=0,
        use_ema_warmup=False,
        inv_gamma=1.0,
        power=0.75,
        foreach=True,
    ).to(device)

    config: Dict[str, Any] = {
        "experiment": "e34_multi_dataset_behavior_encoder",
        "method": "E33_B_mean_multi_dataset",
        "init_ckpt": str(init_ckpt.resolve()),
        "cv_geo_ckpt": str(cv_ckpt.resolve()),
        "reg_type": "mean_centering",
        "lambda_vid": float(args.lambda_vid),
        "lambda_reuse": float(args.lambda_reuse),
        "lambda_mean": float(args.lambda_mean),
        "use_reuse": True,
        "use_compat": False,
        "uses_actions": False,
        "uses_task_or_layout_ids": False,
        "uses_depth": False,
        "uses_manual_pairs": False,
        "dataset_balanced_sampling": True,
        "batch_size": int(args.batch_size),
        "batch_splits": {"chain": batch_splits[0], "combination": batch_splits[1], "rlbench": batch_splits[2]},
        "allow_cross_dataset_donors": True,
        "train_episodes": {
            "chain": bank_chain.num_train_episodes,
            "combination": bank_combo.num_train_episodes,
            "rlbench": bank_rlb.num_train_episodes,
            "total": sum(b.num_train_episodes for b in banks),
        },
        "total_steps": total_steps,
        "eval_every": int(args.eval_every),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "lr_warmup_proportion": float(args.lr_warmup_proportion),
        "rel_warmup_steps": int(args.rel_warmup_steps),
        "clip_grad_norm": float(args.clip_grad_norm),
        "ema_decay": float(args.ema_decay),
        "seed": int(args.seed),
        "encoder_params": sum(p.numel() for p in model.local_encoder.parameters()),
        "total_pretrain_params": sum(p.numel() for p in model.parameters()),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    atomic_write_json(config, run_dir / "config.json")

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type=device.type, enabled=False)
    )

    # Step 0 initial validation snapshot (right from E29 B_reuse init before multi-dataset updates)
    init_val = evaluate_multidata_validation(model, banks, device)
    print(
        f"[E34 Pretrain step     0/{total_steps}] INIT dv_r2(ch/co/rlb)="
        f"{init_val['per_dataset']['chain']['val_dv_r2']:.4f}/"
        f"{init_val['per_dataset']['combination']['val_dv_r2']:.4f}/"
        f"{init_val['per_dataset']['rlbench']['val_dv_r2']:.4f} | "
        f"pool_aniso={init_val['pooled_aniso_op']:.4f} xds_donor={100*init_val['cross_dataset_donor_frac']:.1f}%",
        flush=True,
    )

    rngs = [np.random.default_rng(args.seed + 3400 + i) for i in range(3)]
    best_dv_mse = float("inf")
    best_step = 0
    history: List[Dict[str, Any]] = [{"step": 0, "train": None, "val": init_val}]
    wt0 = time.monotonic()
    t_train_start = time.monotonic()
    acc = {"lam": 0.0, "vid": 0.0, "reu": 0.0, "mean": 0.0, "tot": 0.0, "aniso": 0.0}
    acc_n = 0

    for step in range(1, total_steps + 1):
        model.train()
        parts = [
            b.sample_paired_batch(bs, r, within_ep_frac=0.5)
            for b, bs, r in zip(banks, batch_splits, rngs)
        ]
        for pt in parts:
            assert pt["actions_10d"] is None, "Action leaked into unlabeled multi-dataset stream!"

        clip_rgb = torch.cat([pt["clip_rgb"] for pt in parts], dim=0)
        clip_pad_mask = torch.cat([pt["clip_pad_mask"] for pt in parts], dim=0)
        clip_motion = torch.cat([pt["clip_motion"] for pt in parts], dim=0)
        ep_ids = torch.cat([pt["ep_ids"] for pt in parts], dim=0)

        warm = (
            step / float(args.rel_warmup_steps)
            if (args.rel_warmup_steps > 0 and step <= args.rel_warmup_steps)
            else 1.0
        )
        cur_lvid = float(args.lambda_vid) * warm
        cur_lreu = float(args.lambda_reuse) * warm
        cur_lmean = float(args.lambda_mean) * warm

        optimizer.zero_grad(set_to_none=True)

        with amp_ctx:
            b_u = model.encode_local_behavior(clip_rgb, clip_pad_mask)

        lam_loss, stats = model.urbe.compute_lam_loss(b_u, clip_rgb, clip_pad_mask, None)

        z_op_u = b_u[:, :, : model.op_dim]
        vid_loss = b_u.new_zeros(())
        if cur_lvid > 0.0:
            with torch.no_grad():
                u_cv, agree = cv_geo_enc.encode_canonical(clip_motion, clip_pad_mask)
                pw = torch.sigmoid((agree - 0.15) / 0.20)
            vid_loss, vs = compute_weighted_displacement_loss(z_op_u, u_cv, pair_weights=pw)
            stats.update({f"geo_{k}": v for k, v in vs.items()})

        do_cyc = step > args.rel_warmup_steps
        do_eq = step > args.rel_warmup_steps
        z_reuse = b_u[:, :, : model.urbe.reuse_dim]
        reu_loss, rs = model.reuse_module.forward_loss(
            z_reuse,
            z_reuse,
            clip_rgb,
            clip_pad_mask,
            ep_ids,
            task_ids=None,
            clip_motion=None,
            encoder_fn=model.encode_local_behavior if do_cyc else None,
            extract_pred_fn=(lambda b: b[:, :, : model.urbe.reuse_dim]),
            use_cycle=do_cyc,
            use_equiv=do_eq,
        )
        stats.update(rs)

        mean_loss, mean_stats = compute_mean_centering_loss(z_op_u)
        stats.update(mean_stats)

        total_loss = (
            lam_loss
            + cur_lvid * vid_loss
            + cur_lreu * reu_loss
            + cur_lmean * mean_loss
        )
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(model.parameters())

        acc["lam"] += float(lam_loss.item())
        acc["vid"] += float(vid_loss.item())
        acc["reu"] += float(reu_loss.item())
        acc["mean"] += float(mean_loss.item())
        acc["tot"] += float(total_loss.item())
        acc["aniso"] += float(mean_stats["geo_reg_batch_aniso"].item())
        acc_n += 1

        need_eval = (step % args.eval_every == 0) or (step == total_steps)
        if need_eval:
            dt = time.monotonic() - wt0
            ema.store(model.parameters())
            ema.copy_to(model.parameters())
            val_m = evaluate_multidata_validation(model, banks, device)
            if val_m["mean_val_dv_mse"] < best_dv_mse or best_step == 0:
                best_dv_mse = val_m["mean_val_dv_mse"]
                best_step = step
                _save_e34_snapshot(model, config, step, val_m, run_dir / "best.pt")
            if step == total_steps:
                _save_e34_snapshot(model, config, step, val_m, run_dir / "last_ema.pt")
            ema.restore(model.parameters())

            rec = {
                "step": step,
                "elapsed_sec": round(time.monotonic() - t_train_start, 1),
                "train": {
                    "lam_loss": round(acc["lam"] / max(acc_n, 1), 6),
                    "vid_loss": round(acc["vid"] / max(acc_n, 1), 6),
                    "reuse_loss": round(acc["reu"] / max(acc_n, 1), 6),
                    "mean_loss": round(acc["mean"] / max(acc_n, 1), 6),
                    "batch_aniso": round(acc["aniso"] / max(acc_n, 1), 5),
                    "total_loss": round(acc["tot"] / max(acc_n, 1), 6),
                    "lr": float(lr_scheduler.get_last_lr()[0]),
                    "steps_per_sec": round(acc_n / max(dt, 1e-6), 2),
                },
                "val": val_m,
            }
            history.append(rec)
            atomic_write_json(
                {
                    "config": config,
                    "best_step": best_step,
                    "best_mean_dv_mse": best_dv_mse,
                    "total_elapsed_sec": round(time.monotonic() - t_train_start, 1),
                    "history": history,
                },
                run_dir / "metrics.json",
            )
            p_ch = val_m["per_dataset"]["chain"]
            p_co = val_m["per_dataset"]["combination"]
            p_rl = val_m["per_dataset"]["rlbench"]
            print(
                f"[E34 Pretrain {step:5d}/{total_steps}] "
                f"lam={rec['train']['lam_loss']:.4f} vid={rec['train']['vid_loss']:.4f} "
                f"reu={rec['train']['reuse_loss']:.4f} mean={rec['train']['mean_loss']:.4f} "
                f"aniso={rec['train']['batch_aniso']:.4f} | "
                f"dv_r2(ch/co/rl)={p_ch['val_dv_r2']:.4f}/{p_co['val_dv_r2']:.4f}/{p_rl['val_dv_r2']:.4f} "
                f"erank_op={val_m['pooled_erank_op']:.1f} xds={100*val_m['cross_dataset_donor_frac']:.1f}% | "
                f"{rec['train']['steps_per_sec']:.2f}it/s",
                flush=True,
            )
            wt0 = time.monotonic()
            for k in acc:
                acc[k] = 0.0
            acc_n = 0

    print(
        f"[E34 Pretrain DONE] -> {run_dir / 'last_ema.pt'} in {time.monotonic()-t_train_start:.1f}s",
        flush=True,
    )
    return run_dir / "last_ema.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--init-ckpt", type=Path, default=e29_breuse_ckpt(42))
    p.add_argument("--cv-geo-ckpt", type=Path, default=CV_GEO_CCA_MULTI_CKPT)
    p.add_argument("--lambda-vid", type=float, default=0.25)
    p.add_argument("--lambda-reuse", type=float, default=0.25)
    p.add_argument("--lambda-mean", type=float, default=0.15)
    p.add_argument("--rel-warmup-steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--total-steps", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--eval-every", type=int, default=4023)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-5)
    p.add_argument("--lr-warmup-proportion", type=float, default=0.05)
    p.add_argument("--clip-grad-norm", type=float, default=0.5)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--gpu-resident-cache", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_e34_multidata_pretraining(parse_args())
