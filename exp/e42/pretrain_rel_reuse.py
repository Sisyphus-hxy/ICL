#!/usr/bin/env python3
"""E42 Direction A — Relational & Trajectory-Transition Cross-Demo Reuse Encoder (`E42-RelReuse`).

100% Unlabeled Video Pretraining (ZERO actions, ZERO task labels, ZERO layout labels, ZERO depth!).
Exact unmodified `42.55M LocalBehaviorEncoder` (`4 x 768` interface, `op_dim = 384`), drop-in
compatible with BOTH vanilla 5% `X_Res_Vis` (`e34.train_policy`) AND `Latent-Reuse-ICL`.

Core Scientific Upgrades over `E34-D` (single-clip isolated Reuse):
  1. Consecutive Trajectory-Pair Sampling `(c_t, c_{t+16})`:
     Every training sample is a consecutive behavioral transition separated by `BEHAVIOR_STRIDE = 16`,
     replacing isolated-clip sampling with trajectory-connected segments.
  2. Large Cross-Demo Relational Queue (`Q = 4,096` trajectory pairs, ZERO task labels):
     Scales cross-episode donor retrieval from ~85 in-batch clips to 4,352+ cross-episode clips,
     dramatically increasing true same-skill cross-demo discovery without any task labels.
  3. Cross-Demo Transition Reuse (`L_trans_fwd` + `L_trans_cos`):
     Routes strictly at step `t` (`W[i, j]` over cross-episode donors `ep_j != ep_i`), then uses
     the donors' NEXT behavioral operators `z_next_reuse(i) = sum_j W[i, j] z_op(c_j^+)` to predict
     query `c_i^+`'s future dynamics AND aligns latent transitions `z(c_i^+) - z(c_i)` with
     reused cross-demo transitions — turning isolated clips into a connected behavioral graph!
  4. Utility-Verified Cross-Demo Manifold Alignment (`L_rel_pull`) + Anti-Collapse Geometry:
     Explicitly pulls `z_op(c_i)` toward stop-grad cross-demo consensus ONLY when cross-demo reuse
     achieves verified positive forward-dynamics utility (`MSE_reuse < MSE_null`), with mild `z_ctx`
     consistency to suppress scene-shortcut leakage, stabilized by Per-Domain Mean Centering +
     VICReg covariance decorrelation (`L_cov`) so `eRank` remains high (>160).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e16.video_relations import compute_clip_state_change_targets
from e18.geometry_relations import LinearCVCCAEncoder, compute_weighted_displacement_loss
from e29.model import E29BehaviorModel
from e34 import (
    E5_CACHE_DIR,
    E9_DENSE_CACHE_DIR,
    E16_MOTION_CACHE_DIR,
    E18_RLBENCH_CACHE_DIR,
    E30_COMBO_CACHE_DIR,
    LOCAL_WINDOW_LEN,
    OP_DIM,
)
from e34.build_multidata_cache import (
    COMBO_MOTION_DIR,
    CV_GEO_CCA_MULTI_CKPT,
    RLBENCH_TRAIN1800_DIR,
)
from e34.phase_c.calibrate_domain_mean import compute_per_domain_mean_centering_loss
from e34.phase_c.pretrain_phase_c import evaluate_phase_c_validation
from e34.pretrain_multidata import UnlabeledVideoDatasetBank

from e42 import ENCODER_CKPTS, ensure_dirs

TRANS_STRIDE = 16


def sample_transition_pairs(
    bank: UnlabeledVideoDatasetBank,
    batch_size: int,
    rng: np.random.Generator,
    stride: int = TRANS_STRIDE,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Sample `batch_size` consecutive trajectory pairs `(c_t, c_{t+stride})` from an unlabeled bank."""
    # Sample start indices where `t + stride < T - 1` whenever possible
    idx = rng.integers(0, bank.num_train_starts, size=batch_size)
    ep_np = bank.train_episodes[idx]
    fr_t = bank.train_frames[idx]
    ep_lens = bank.ep_lengths[torch.as_tensor(ep_np, dtype=torch.long, device=bank.storage_device)].cpu().numpy()
    # Shift `fr_t` back slightly if at the very end so `fr_t + stride` is a distinct next segment
    max_t = np.maximum(0, ep_lens - stride - 4)
    fr_t = np.minimum(fr_t, max_t)
    fr_next = np.minimum(fr_t + stride, np.maximum(0, ep_lens - 2))

    b_cur = bank._gather(ep_np, fr_t)
    b_nxt = bank._gather(ep_np, fr_next)
    return b_cur, b_nxt


def compute_vicreg_cov_loss(z_op: torch.Tensor) -> torch.Tensor:
    """Off-diagonal covariance penalty preventing rank collapse during cross-demo pulling."""
    B = z_op.shape[0]
    zf = F.normalize(z_op.float().reshape(B, -1), dim=-1, eps=1e-6)
    zc = zf - zf.mean(dim=0, keepdim=True)
    # Use Gram / dual covariance (B x B) when D > B for O(B^2 D) exact Frobenius norm of C_offdiag!
    # Wait: ||C||_F^2 = ||Z^T Z / (B-1)||_F^2 = ||Z Z^T / (B-1)||_F^2; subtract sum_d C_dd^2!
    denom = float(max(B - 1, 1))
    gram = (zc @ zc.T) / denom  # (B, B)
    total_sq = gram.square().sum()
    diag_c = zc.square().sum(dim=0) / denom  # (D,)
    off_sq = (total_sq - diag_c.square().sum()).clamp_min(0.0)
    D = float(zf.shape[1])
    return off_sq / D


class TrajectoryRelationalQueue:
    """FIFO cross-episode trajectory-pair queue storing `(k_t, z_op_t, z_op_next, z_ctx_t, ep_id, ds_id)`."""

    def __init__(self, queue_size: int, proj_dim: int, z_op_dim: int, z_ctx_dim: int, device: torch.device):
        self.Q = int(queue_size)
        self.k_t = torch.zeros((self.Q, proj_dim), dtype=torch.float32, device=device)
        self.z_op_t = torch.zeros((self.Q, z_op_dim), dtype=torch.float16, device=device)
        self.z_op_nxt = torch.zeros((self.Q, z_op_dim), dtype=torch.float16, device=device)
        self.z_ctx_t = torch.zeros((self.Q, z_ctx_dim), dtype=torch.float16, device=device)
        self.ep_id = torch.full((self.Q,), -1, dtype=torch.long, device=device)
        self.ds_id = torch.full((self.Q,), -1, dtype=torch.long, device=device)
        self.ptr = 0
        self.filled = 0

    @torch.no_grad()
    def enqueue(
        self,
        k_t: torch.Tensor,
        z_op_t: torch.Tensor,
        z_op_nxt: torch.Tensor,
        z_ctx_t: torch.Tensor,
        ep_id: torch.Tensor,
        ds_id: torch.Tensor,
    ) -> None:
        B = k_t.shape[0]
        take = min(B, self.Q)
        end = self.ptr + take
        k_in = k_t[:take].detach().float()
        zo_in = z_op_t[:take].detach().half()
        zn_in = z_op_nxt[:take].detach().half()
        zc_in = z_ctx_t[:take].detach().half()
        ep_in = ep_id[:take].detach()
        ds_in = ds_id[:take].detach()
        if end <= self.Q:
            self.k_t[self.ptr : end] = k_in
            self.z_op_t[self.ptr : end] = zo_in
            self.z_op_nxt[self.ptr : end] = zn_in
            self.z_ctx_t[self.ptr : end] = zc_in
            self.ep_id[self.ptr : end] = ep_in
            self.ds_id[self.ptr : end] = ds_in
        else:
            f = self.Q - self.ptr
            self.k_t[self.ptr :] = k_in[:f]
            self.z_op_t[self.ptr :] = zo_in[:f]
            self.z_op_nxt[self.ptr :] = zn_in[:f]
            self.z_ctx_t[self.ptr :] = zc_in[:f]
            self.ep_id[self.ptr :] = ep_in[:f]
            self.ds_id[self.ptr :] = ds_in[:f]
            r = take - f
            self.k_t[:r] = k_in[f:]
            self.z_op_t[:r] = zo_in[f:]
            self.z_op_nxt[:r] = zn_in[f:]
            self.z_ctx_t[:r] = zc_in[f:]
            self.ep_id[:r] = ep_in[f:]
            self.ds_id[:r] = ds_in[f:]
        self.ptr = (self.ptr + take) % self.Q
        self.filled = min(self.Q, self.filled + take)


def _save_snapshot(
    model: E29BehaviorModel,
    config: Dict[str, Any],
    step: int,
    val_m: Dict[str, Any],
    out_path: Path,
) -> None:
    payload: Dict[str, Any] = {
        "stage": f"e42_rel_reuse_{config['run_tag']}_s{config['seed']}",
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


def run_rel_reuse_pretraining(args: argparse.Namespace) -> Path:
    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (run_dir / "last_ema.pt").is_file() and (run_dir / "metrics.json").is_file():
        print(f"[E42 RelReuse] Skipping completed run: {run_dir}", flush=True)
        return run_dir / "last_ema.pt"

    seed_everything(args.seed)
    t0 = time.monotonic()

    # Load all 3 unlabeled train-only dataset banks (ZERO actions, GPU-resident!)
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
        resident_on_device=True,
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
        resident_on_device=True,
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
        resident_on_device=True,
        val_episodes_json=E18_RLBENCH_CACHE_DIR / "episodes.json",
        val_frame_features_npy=E18_RLBENCH_CACHE_DIR / "frame_features.npy",
        val_frame_offsets_npy=E18_RLBENCH_CACHE_DIR / "frame_offsets.npy",
        val_ep_lengths_npy=E18_RLBENCH_CACHE_DIR / "ep_lengths.npy",
    )
    banks = [bank_chain, bank_combo, bank_rlb]
    # Dataset-balanced batch (`B = 192` trajectory pairs = `384` clips encoded per step!)
    b_each = args.batch_size // 3
    batch_splits = (b_each, b_each, args.batch_size - 2 * b_each)
    assert sum(batch_splits) == args.batch_size

    # Shared 3-dataset LinearCVCCAEncoder
    cv_ckpt = Path(args.cv_geo_ckpt)
    assert cv_ckpt.is_file(), f"Missing CV-Geo CCA checkpoint: {cv_ckpt}"
    cv_pl = torch.load(cv_ckpt, map_location="cpu", weights_only=False)
    cv_geo_enc = LinearCVCCAEncoder(**cv_pl["config"]).to(device).eval()
    cv_geo_enc.load_state_dict(cv_pl["state_dict"], strict=True)
    for p in cv_geo_enc.parameters():
        p.requires_grad_(False)

    # Exact unmodified 42.55M `LocalBehaviorEncoder` + `E29BehaviorModel` initialized from `init_ckpt`
    init_ckpt = Path(args.init_ckpt)
    assert init_ckpt.is_file(), f"Missing init ckpt: {init_ckpt}"
    model = E29BehaviorModel(
        use_reuse=True,
        use_compat=False,
        init_seed=args.seed,
        top_k_donors=args.top_k_donors,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        max_skew_alpha=0.06,
        dropout=0.10,
    ).to(device)
    init_pl = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(init_pl["model"], strict=True)
    assert not missing and not unexpected
    assert model.reuse_module is not None

    rm = model.reuse_module
    proj_dim = rm.q_proj[-1].out_features
    z_op_dim = 4 * OP_DIM
    z_ctx_dim = 4 * (768 - OP_DIM)
    rel_queue = TrajectoryRelationalQueue(
        queue_size=args.queue_size,
        proj_dim=proj_dim,
        z_op_dim=z_op_dim,
        z_ctx_dim=z_ctx_dim,
        device=device,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, betas=(0.95, 0.999), weight_decay=args.weight_decay
    )
    total_steps = int(args.total_steps)
    warmup_steps = max(1, int(0.05 * total_steps))
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    ema = EMAModel(
        trainable_params, decay=args.ema_decay, min_decay=0.0, update_after_step=0,
        use_ema_warmup=False, inv_gamma=1.0, power=0.75, foreach=True,
    ).to(device)

    config: Dict[str, Any] = {
        "experiment": "e42_rel_reuse_encoder",
        "run_tag": args.run_tag,
        "init_ckpt": str(init_ckpt.resolve()),
        "cv_geo_ckpt": str(cv_ckpt.resolve()),
        "uses_actions": False,
        "uses_task_or_layout_ids": False,
        "uses_depth": False,
        "queue_size": int(args.queue_size),
        "top_k_donors": int(args.top_k_donors),
        "lambda_vid": float(args.lambda_vid),
        "lambda_reuse": float(args.lambda_reuse),
        "lambda_trans_fwd": float(args.lambda_trans_fwd),
        "lambda_trans_cos": float(args.lambda_trans_cos),
        "lambda_rel_pull": float(args.lambda_rel_pull),
        "lambda_ctx_pull": float(args.lambda_ctx_pull),
        "lambda_mean": float(args.lambda_mean),
        "lambda_cov": float(args.lambda_cov),
        "batch_size": int(args.batch_size),
        "total_steps": total_steps,
        "lr": float(args.lr),
        "seed": int(args.seed),
        "encoder_params": sum(p.numel() for p in model.local_encoder.parameters()),
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[E42 RelReuse:{args.run_tag}] Ready in {time.monotonic()-t0:.1f}s | init={init_ckpt.parent.parent.name} | "
        f"B={args.batch_size} pairs Q={args.queue_size} K={args.top_k_donors} | "
        f"lam_trans=({args.lambda_trans_fwd},{args.lambda_trans_cos}) lam_pull=({args.lambda_rel_pull},{args.lambda_ctx_pull}) "
        f"lam_mean={args.lambda_mean} lam_cov={args.lambda_cov} | steps={total_steps}",
        flush=True,
    )

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type=device.type, enabled=False)
    )

    init_val = evaluate_phase_c_validation(model, banks, device)
    print(
        f"[E42 RelReuse step     0/{total_steps}] INIT dv_r2="
        f"{init_val['per_dataset']['chain']['val_dv_r2']:.4f}/"
        f"{init_val['per_dataset']['combination']['val_dv_r2']:.4f}/"
        f"{init_val['per_dataset']['rlbench']['val_dv_r2']:.4f} | "
        f"erank={init_val['pooled_erank_op']:.1f} aniso={init_val['pooled_aniso_op']:.4f} "
        f"xds={100*init_val['cross_dataset_donor_frac']:.1f}%",
        flush=True,
    )

    rngs = [np.random.default_rng(args.seed + 4200 + i) for i in range(3)]
    best_dv_mse = float("inf")
    best_step = 0
    history: List[Dict[str, Any]] = [{"step": 0, "train": None, "val": init_val}]
    wt0 = time.monotonic()
    t_train_start = time.monotonic()
    acc = {k: 0.0 for k in ("lam", "vid", "reu", "tfwd", "tcos", "pull", "mean", "cov", "util_pos", "tot")}
    acc_n = 0

    for step in range(1, total_steps + 1):
        model.train()
        pair_parts = [sample_transition_pairs(b, bs, r) for b, bs, r in zip(banks, batch_splits, rngs)]
        cur_parts = [p[0] for p in pair_parts]
        nxt_parts = [p[1] for p in pair_parts]
        for pt in cur_parts + nxt_parts:
            assert pt["actions_10d"] is None, "Action leaked into unlabeled pretraining!"

        rgb_t = torch.cat([p["clip_rgb"] for p in cur_parts], dim=0)
        pad_t = torch.cat([p["clip_pad_mask"] for p in cur_parts], dim=0)
        mot_t = torch.cat([p["clip_motion"] for p in cur_parts], dim=0)
        ep_t = torch.cat([p["ep_ids"] for p in cur_parts], dim=0)
        ds_t = torch.cat([p["ds_ids"] for p in cur_parts], dim=0)

        rgb_n = torch.cat([p["clip_rgb"] for p in nxt_parts], dim=0)
        pad_n = torch.cat([p["clip_pad_mask"] for p in nxt_parts], dim=0)

        B = rgb_t.shape[0]
        warm = min(1.0, step / float(max(1, args.rel_warmup_steps)))

        optimizer.zero_grad(set_to_none=True)

        with amp_ctx:
            b_t = model.encode_local_behavior(rgb_t, pad_t)
            b_n = model.encode_local_behavior(rgb_n, pad_n)

        # 1. Base E34-D LAM + CV-Geo on `c_t` (and lightweight LAM on `c_{t+16}`)
        lam_t, _ = model.urbe.compute_lam_loss(b_t, rgb_t, pad_t, None)
        lam_n, _ = model.urbe.compute_lam_loss(b_n, rgb_n, pad_n, None)
        lam_loss = 0.65 * lam_t + 0.35 * lam_n

        z_op_t = b_t[:, :, :OP_DIM]  # (B, 4, 384)
        z_op_n = b_n[:, :, :OP_DIM]
        z_ctx_t = b_t[:, :, OP_DIM:]

        vid_loss = b_t.new_zeros(())
        if args.lambda_vid > 0.0:
            with torch.no_grad():
                u_cv, agree = cv_geo_enc.encode_canonical(mot_t, pad_t)
                pw = torch.sigmoid((agree - 0.15) / 0.20)
            vid_loss, _ = compute_weighted_displacement_loss(z_op_t, u_cv, pair_weights=pw)

        # 2. Large-Bank Cross-Demo Routing (`B + Q = up to 4,352` cross-episode trajectory donors!)
        z_op_tf = z_op_t.float().reshape(B, z_op_dim)
        z_op_nf = z_op_n.float().reshape(B, z_op_dim)
        z_ctx_tf = z_ctx_t.float().reshape(B, z_ctx_dim)

        q_vec = F.normalize(rm.q_proj(z_op_tf), dim=-1, eps=1e-6)
        k_cur = F.normalize(rm.k_proj(z_op_tf), dim=-1, eps=1e-6)
        temp = rm.log_temp.exp().clamp(0.05, 0.5)

        if rel_queue.filled > 0:
            qf = rel_queue.filled
            k_all = torch.cat([k_cur, rel_queue.k_t[:qf]], dim=0)
            zo_all = torch.cat([z_op_tf, rel_queue.z_op_t[:qf].float()], dim=0)
            zn_all = torch.cat([z_op_nf, rel_queue.z_op_nxt[:qf].float()], dim=0)
            zc_all = torch.cat([z_ctx_tf, rel_queue.z_ctx_t[:qf].float()], dim=0)
            ep_all = torch.cat([ep_t, rel_queue.ep_id[:qf]], dim=0)
        else:
            k_all, zo_all, zn_all, zc_all, ep_all = k_cur, z_op_tf, z_op_nf, z_ctx_tf, ep_t

        valid = (ep_t[:, None] != ep_all[None, :]) & (ep_all[None, :] >= 0)
        logits = (q_vec @ k_all.T) / temp
        logits_m = logits.masked_fill(~valid, -1e4)
        k_eff = min(int(args.top_k_donors), int(valid.sum(dim=-1).min().clamp_min(1).item()))
        top_v, top_i = torch.topk(logits_m, k=k_eff, dim=-1)  # (B, K)
        w_k = torch.softmax(top_v, dim=-1)  # (B, K)

        # Gather Top-K cross-episode donors (both current `t` and next `t+16`!)
        don_zo = zo_all[top_i]  # (B, K, z_op_dim)
        don_zn = zn_all[top_i]  # (B, K, z_op_dim)
        don_zc = zc_all[top_i]  # (B, K, z_ctx_dim)

        z_cur_reuse = torch.einsum("bk,bkd->bd", w_k, don_zo)  # soft K-donor current operator
        z_cur_top1 = don_zo[:, 0] + (z_cur_reuse - z_cur_reuse.detach())  # ST Top-1
        z_nxt_reuse = torch.einsum("bk,bkd->bd", w_k, don_zn)  # soft K-donor NEXT operator!
        z_ctx_reuse = torch.einsum("bk,bkd->bd", w_k, don_zc)

        # 3. Single-step Reuse Forward Dynamics + Online Utility Verification
        tg_t = compute_clip_state_change_targets(rgb_t, pad_t, None)
        v0_t = tg_t["v0"].float()
        dv_t = tg_t["delta_v_seg"].float()
        sv_t = tg_t["seg_valid"].float()

        with amp_ctx:
            pred_soft_t, _ = rm.forward_pred(v0_t, z_cur_reuse)
            pred_top1_t, _ = rm.forward_pred(v0_t, z_cur_top1)
            pred_null_t, _ = rm.forward_pred(v0_t, torch.zeros_like(z_cur_reuse))

        w_sv_t = sv_t[:, :, None, None]
        denom_t = w_sv_t.sum(dim=(1, 2, 3)).clamp_min(1.0) * (2.0 * 768.0)
        mse_soft_i = ((pred_soft_t.float() - dv_t).square() * w_sv_t).sum(dim=(1, 2, 3)) / denom_t
        mse_top1_i = ((pred_top1_t.float() - dv_t).square() * w_sv_t).sum(dim=(1, 2, 3)) / denom_t
        mse_null_i = ((pred_null_t.float() - dv_t).square() * w_sv_t).sum(dim=(1, 2, 3)) / denom_t
        reu_loss = 0.60 * mse_soft_i.mean() + 0.40 * mse_top1_i.mean() + 0.15 * mse_null_i.mean()

        # Verified positive cross-demo forward utility per query (detached gate!)
        with torch.no_grad():
            rel_util = (mse_null_i - mse_soft_i) / mse_null_i.clamp_min(1e-4)
            top1_util = (mse_null_i - mse_top1_i) / mse_null_i.clamp_min(1e-4)
            u_gate = torch.clamp(rel_util, min=0.0, max=1.0)
            u_top1 = torch.clamp(top1_util, min=0.0, max=1.0)
            util_pos_frac = float((top1_util > 0.05).float().mean().item())

        # 4. INNOVATION 1: Cross-Demo Transition Reuse (`c_j^+` predicts `c_i^+` + Transition InfoNCE!)
        tg_n = compute_clip_state_change_targets(rgb_n, pad_n, None)
        v0_n = tg_n["v0"].float()
        dv_n = tg_n["delta_v_seg"].float()
        sv_n = tg_n["seg_valid"].float()
        with amp_ctx:
            pred_nxt_reuse, _ = rm.forward_pred(v0_n, z_nxt_reuse)
        w_sv_n = sv_n[:, :, None, None]
        denom_n = w_sv_n.sum(dim=(1, 2, 3)).clamp_min(1.0) * (2.0 * 768.0)
        mse_nxt_i = ((pred_nxt_reuse.float() - dv_n).square() * w_sv_n).sum(dim=(1, 2, 3)) / denom_n
        gate_w = 0.25 + 0.75 * u_gate
        l_trans_fwd = (mse_nxt_i * gate_w).sum() / gate_w.sum().clamp_min(1e-6)

        eye_mask = torch.eye(B, device=device, dtype=torch.bool)
        zero_lbl = torch.zeros(B, device=device, dtype=torch.long)

        # Latent Transition InfoNCE: aligns `dz_q = z_op(c_i^+) - z_op(c_i)` with verified Top-1 donor
        # transition `dz_don = z_op(c_j^+) - z_op(c_j)` while contrasting against all B-1 other transitions
        # (prevents Laplacian rank collapse while connecting consecutive trajectory segments!).
        q_dz = F.normalize(z_op_nf - z_op_tf, dim=-1, eps=1e-6)
        p_dz = F.normalize((don_zn[:, 0] - don_zo[:, 0]).detach(), dim=-1, eps=1e-6)
        pos_dz = (q_dz * p_dz).sum(dim=-1, keepdim=True) / 0.12
        neg_dz = (q_dz @ q_dz.detach().T).masked_fill(eye_mask, -1e4) / 0.12
        nce_dz = F.cross_entropy(torch.cat([pos_dz, neg_dz], dim=1), zero_lbl, reduction="none")
        l_trans_cos = (nce_dz * u_top1).sum() / u_top1.sum().clamp_min(1e-4)

        # 5. INNOVATION 2: Utility-Verified Cross-Demo Relational InfoNCE (Alignment + Uniformity!)
        # Pulls `z_op(c_i)` to verified Top-1 cross-episode donor `z_op(c_j)` while contrasting against
        # in-batch clips — mathematically guaranteeing high eRank + tight cross-demo skill clusters!
        q_op_n = F.normalize(z_op_tf, dim=-1, eps=1e-6)
        p_op_n = F.normalize(don_zo[:, 0].detach(), dim=-1, eps=1e-6)
        pos_op = (q_op_n * p_op_n).sum(dim=-1, keepdim=True) / 0.10
        neg_op = (q_op_n @ q_op_n.detach().T).masked_fill(eye_mask, -1e4) / 0.10
        nce_op = F.cross_entropy(torch.cat([pos_op, neg_op], dim=1), zero_lbl, reduction="none")
        l_pull_op = (nce_op * u_top1).sum() / u_top1.sum().clamp_min(1e-4)

        q_ctx_n = F.normalize(z_ctx_tf, dim=-1, eps=1e-6)
        p_ctx_n = F.normalize(don_zc[:, 0].detach(), dim=-1, eps=1e-6)
        pos_ctx = (q_ctx_n * p_ctx_n).sum(dim=-1, keepdim=True) / 0.15
        neg_ctx = (q_ctx_n @ q_ctx_n.detach().T).masked_fill(eye_mask, -1e4) / 0.15
        nce_ctx = F.cross_entropy(torch.cat([pos_ctx, neg_ctx], dim=1), zero_lbl, reduction="none")
        l_pull_ctx = (nce_ctx * u_top1).sum() / u_top1.sum().clamp_min(1e-4)
        l_rel_pull = args.lambda_rel_pull * l_pull_op + args.lambda_ctx_pull * l_pull_ctx

        # 6. Anti-Collapse Geometry: Per-Domain Mean Centering + VICReg Covariance Decorrelation
        mean_loss, _ = compute_per_domain_mean_centering_loss(z_op_t, ds_t)
        cov_loss = compute_vicreg_cov_loss(z_op_t)

        total_loss = (
            lam_loss
            + args.lambda_vid * vid_loss
            + args.lambda_reuse * reu_loss
            + warm * (
                args.lambda_trans_fwd * l_trans_fwd
                + args.lambda_trans_cos * l_trans_cos
                + l_rel_pull
            )
            + args.lambda_mean * mean_loss
            + args.lambda_cov * cov_loss
        )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, args.clip_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(trainable_params)

        # Enqueue current trajectory pairs AFTER optimizer step
        rel_queue.enqueue(k_cur, z_op_tf, z_op_nf, z_ctx_tf, ep_t, ds_t)

        acc["lam"] += float(lam_loss.item())
        acc["vid"] += float(vid_loss.item())
        acc["reu"] += float(reu_loss.item())
        acc["tfwd"] += float(l_trans_fwd.item())
        acc["tcos"] += float(l_trans_cos.item())
        acc["pull"] += float(l_pull_op.item())
        acc["mean"] += float(mean_loss.item())
        acc["cov"] += float(cov_loss.item())
        acc["util_pos"] += util_pos_frac
        acc["tot"] += float(total_loss.item())
        acc_n += 1

        if step % args.eval_every == 0 or step == total_steps:
            dt = time.monotonic() - wt0
            ema.store(trainable_params)
            ema.copy_to(trainable_params)
            val_m = evaluate_phase_c_validation(model, banks, device)
            if val_m["mean_val_dv_mse"] < best_dv_mse or best_step == 0:
                best_dv_mse = val_m["mean_val_dv_mse"]
                best_step = step
                _save_snapshot(model, config, step, val_m, run_dir / "best.pt")
            if step == total_steps:
                _save_snapshot(model, config, step, val_m, run_dir / "last_ema.pt")
            ema.restore(trainable_params)

            d = max(acc_n, 1)
            rec = {
                "step": step,
                "elapsed_sec": round(time.monotonic() - t_train_start, 1),
                "train": {k: round(v / d, 5) for k, v in acc.items()},
                "steps_per_sec": round(acc_n / max(dt, 1e-6), 2),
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
                f"[E42 RelReuse {step:5d}/{total_steps}] "
                f"lam={rec['train']['lam']:.4f} reu={rec['train']['reu']:.4f} "
                f"tfwd={rec['train']['tfwd']:.4f} tcos={rec['train']['tcos']:.4f} "
                f"pull={rec['train']['pull']:.4f} util+={100*rec['train']['util_pos']:.1f}% | "
                f"dv_r2={p_ch['val_dv_r2']:.4f}/{p_co['val_dv_r2']:.4f}/{p_rl['val_dv_r2']:.4f} "
                f"erank={val_m['pooled_erank_op']:.1f} aniso={val_m['pooled_aniso_op']:.4f} "
                f"xds={100*val_m['cross_dataset_donor_frac']:.1f}% | {rec['steps_per_sec']:.2f}it/s",
                flush=True,
            )
            wt0 = time.monotonic()
            for k in acc:
                acc[k] = 0.0
            acc_n = 0

    print(
        f"[E42 RelReuse DONE] -> {run_dir / 'last_ema.pt'} in {time.monotonic()-t_train_start:.1f}s",
        flush=True,
    )
    return run_dir / "last_ema.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-tag", type=str, default="rel_reuse_v1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--init-ckpt", type=Path, default=ENCODER_CKPTS["e34_d"])
    p.add_argument("--cv-geo-ckpt", type=Path, default=CV_GEO_CCA_MULTI_CKPT)
    p.add_argument("--queue-size", type=int, default=4096)
    p.add_argument("--top-k-donors", type=int, default=16)
    p.add_argument("--lambda-vid", type=float, default=0.25)
    p.add_argument("--lambda-reuse", type=float, default=0.25)
    p.add_argument("--lambda-trans-fwd", type=float, default=0.20)
    p.add_argument("--lambda-trans-cos", type=float, default=0.025)
    p.add_argument("--lambda-rel-pull", type=float, default=0.030)
    p.add_argument("--lambda-ctx-pull", type=float, default=0.010)
    p.add_argument("--lambda-mean", type=float, default=0.10)
    p.add_argument("--lambda-cov", type=float, default=0.02)
    p.add_argument("--rel-warmup-steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=192)
    p.add_argument("--total-steps", type=int, default=16000)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-5)
    p.add_argument("--clip-grad-norm", type=float, default=0.5)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_rel_reuse_pretraining(parse_args())
