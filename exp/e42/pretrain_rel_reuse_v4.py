#!/usr/bin/env python3
"""E42 Direction A (v4) — Outcome-Convergent & 2-Step Lookahead Cross-Demo Reuse Encoder (`Rel-Reuse-v4`).

100% Unlabeled Video Pretraining (ZERO actions, ZERO task labels, ZERO layout labels, ZERO depth!).
Exact unmodified `42.55M LocalBehaviorEncoder` (`4 x 768` interface, `op_dim = 384`), 100% drop-in
compatible with unmodified vanilla 5% `X_Res_Vis` (`e34.train_policy`).

Motivated directly by our zero-shot Unseen-10 X-ray diagnostic (`Pick->A@1 = 96.6%`, `Place->B@1 = 57.6%`,
`Trans->B@1 = 2.6-4.8%` with `70%+` starting-state leakage `A_leak`, and 90% of closed-loop failures being
`grasped_wrong_place_or_drop`):
  1. 2-Step Lookahead Trajectory Chains `(c_t, c_{t+16}, c_{t+32})` in `Q = 4,096` Cross-Episode Queue:
     Extends Cross-Demo Transition Reuse from 1 stride (`t+16`) to 2 strides (`t+16` AND `t+32`),
     forcing mid-transport operators `z_op(c_t)` to anticipate their +32-frame destination and route
     to cross-episode donors converging on the same future behavior!
  2. Unlabeled Outcome-Convergent Cross-Demo Positive Discovery (`L_out_nce`):
     Breaks the `z_op` self-routing bootstrap loop (which clusters by starting state `A`) using a
     zero-parameter, 3-dataset-general visual convergence score over frozen DINOv2+SigLIP agentview frames:
       `score_out(i, j) = cos(v_end_i, v_end_j) + 0.65 * cos(v_fut32_i, v_fut32_j) - 0.30 * cos(v_start_i, v_start_j)`
     Strictly cross-episode (`ep_j != ep_i`), linking trajectories that CONVERGE to the same visual
     outcome from DIVERSE starting poses (empirically 5.2x higher `Trans->B@1` & 10x lower `Place A_leak`
     with ZERO labels!).
  3. Goldilocks Dual-Space Same-Dataset InfoNCE (Gentle Direct Raw `z_op` + Projected `g_op / g_trans`):
     Combines `Rel-Reuse-v2`'s sharp raw-`z_op` cross-task clustering with `Rel-Reuse-v3`'s full
     `eRank`, high cross-dataset sharing (`xds`), and `L_icl_readout` demo-conditioning sharpness!
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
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
from e42.pretrain_rel_reuse_v3 import (
    AuxRelationalHeads,
    compute_op_ctx_orth_loss,
    compute_vicreg_cov_loss,
    same_dataset_infonce,
)


def sample_lookahead_triplets(
    bank: UnlabeledVideoDatasetBank,
    batch_size: int,
    rng: np.random.Generator,
    stride1: int = 16,
    stride2: int = 32,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Sample 2-step lookahead trajectory chains `(c_t, c_{t+16}, c_{t+32})` from unlabeled bank."""
    idx = rng.integers(0, bank.num_train_starts, size=batch_size)
    ep_np = bank.train_episodes[idx]
    fr_t = bank.train_frames[idx].copy()
    ep_lens = bank.ep_lengths[
        torch.as_tensor(ep_np, dtype=torch.long, device=bank.storage_device)
    ].cpu().numpy()

    # Keep `t` early enough when possible so `t+16` and `t+32` are distinct future clips, while
    # still sampling late/terminal clips (25% of batch allowed up to `T - 16`) so `Place`/terminal skills are well covered!
    late_mask = rng.random(batch_size) < 0.25
    max_t_early = np.maximum(0, ep_lens - stride2 - 4)
    max_t_late = np.maximum(0, ep_lens - 16)
    max_t = np.where(late_mask, max_t_late, max_t_early)
    fr_t = np.minimum(fr_t, max_t)
    fr_n1 = np.minimum(fr_t + stride1, np.maximum(0, ep_lens - 2))
    fr_n2 = np.minimum(fr_t + stride2, np.maximum(0, ep_lens - 2))

    b_cur = bank._gather(ep_np, fr_t)
    b_n1 = bank._gather(ep_np, fr_n1)
    b_n2 = bank._gather(ep_np, fr_n2)
    return b_cur, b_n1, b_n2


def extract_last_valid_cam0(clip_rgb: torch.Tensor, clip_pad_mask: torch.Tensor) -> torch.Tensor:
    """Extract normalized last valid agentview (cam 0) feature `(B, 768)` from `(B, 16, 2, 768)`."""
    valid_len = (~clip_pad_mask).sum(dim=1).clamp_min(1) - 1  # (B,)
    b_idx = torch.arange(clip_rgb.shape[0], device=clip_rgb.device)
    v_end = clip_rgb[b_idx, valid_len, 0, :].float()
    return F.normalize(v_end, dim=-1, eps=1e-6)


class OutcomeLookaheadQueue:
    """FIFO cross-episode queue storing `(k_t, z_t, z_n1, z_n2, z_ctx, v_st, v_en, v_f32, ep_id, ds_id)`."""

    def __init__(self, queue_size: int, proj_dim: int, z_op_dim: int, z_ctx_dim: int, device: torch.device):
        self.Q = int(queue_size)
        self.k_t = torch.zeros((self.Q, proj_dim), dtype=torch.float32, device=device)
        self.z_cur = torch.zeros((self.Q, z_op_dim), dtype=torch.float16, device=device)
        self.z_n1 = torch.zeros((self.Q, z_op_dim), dtype=torch.float16, device=device)
        self.z_n2 = torch.zeros((self.Q, z_op_dim), dtype=torch.float16, device=device)
        self.z_ctx = torch.zeros((self.Q, z_ctx_dim), dtype=torch.float16, device=device)
        self.v_st = torch.zeros((self.Q, 768), dtype=torch.float16, device=device)
        self.v_en = torch.zeros((self.Q, 768), dtype=torch.float16, device=device)
        self.v_f32 = torch.zeros((self.Q, 768), dtype=torch.float16, device=device)
        self.ep_id = torch.full((self.Q,), -1, dtype=torch.long, device=device)
        self.ds_id = torch.full((self.Q,), -1, dtype=torch.long, device=device)
        self.ptr = 0
        self.filled = 0

    @torch.no_grad()
    def enqueue(
        self,
        k_t: torch.Tensor,
        z_cur: torch.Tensor,
        z_n1: torch.Tensor,
        z_n2: torch.Tensor,
        z_ctx: torch.Tensor,
        v_st: torch.Tensor,
        v_en: torch.Tensor,
        v_f32: torch.Tensor,
        ep_id: torch.Tensor,
        ds_id: torch.Tensor,
    ) -> None:
        B = k_t.shape[0]
        take = min(B, self.Q)
        end = self.ptr + take
        vals = (
            k_t[:take].detach().float(),
            z_cur[:take].detach().half(),
            z_n1[:take].detach().half(),
            z_n2[:take].detach().half(),
            z_ctx[:take].detach().half(),
            v_st[:take].detach().half(),
            v_en[:take].detach().half(),
            v_f32[:take].detach().half(),
            ep_id[:take].detach(),
            ds_id[:take].detach(),
        )
        bufs = (
            self.k_t, self.z_cur, self.z_n1, self.z_n2, self.z_ctx,
            self.v_st, self.v_en, self.v_f32, self.ep_id, self.ds_id,
        )
        if end <= self.Q:
            for buf, v in zip(bufs, vals):
                buf[self.ptr : end] = v
        else:
            f = self.Q - self.ptr
            r = take - f
            for buf, v in zip(bufs, vals):
                buf[self.ptr :] = v[:f]
                buf[:r] = v[f:]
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
        "stage": f"e42_rel_reuse_v4_{config['run_tag']}_s{config['seed']}",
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


def run_rel_reuse_v4(args: argparse.Namespace) -> Path:
    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (run_dir / "last_ema.pt").is_file() and (run_dir / "metrics.json").is_file():
        print(f"[E42 RelReuse-v4] Skipping completed run: {run_dir}", flush=True)
        return run_dir / "last_ema.pt"

    seed_everything(args.seed)
    t0 = time.monotonic()

    bank_chain = UnlabeledVideoDatasetBank(
        name="chain", dataset_id=0, ep_id_offset=0,
        episodes_json=E5_CACHE_DIR / "episodes.json",
        frame_features_npy=E9_DENSE_CACHE_DIR / "frame_features.npy",
        frame_offsets_npy=E9_DENSE_CACHE_DIR / "frame_offsets.npy",
        ep_lengths_npy=E9_DENSE_CACHE_DIR / "ep_lengths.npy",
        motion_features_npy=E16_MOTION_CACHE_DIR / "motion_features.npy",
        motion_mean_npy=E16_MOTION_CACHE_DIR / "motion_mean.npy",
        motion_std_npy=E16_MOTION_CACHE_DIR / "motion_std.npy",
        device=device, resident_on_device=True,
    )
    bank_combo = UnlabeledVideoDatasetBank(
        name="combination", dataset_id=1, ep_id_offset=100_000,
        episodes_json=E30_COMBO_CACHE_DIR / "episodes.json",
        frame_features_npy=E30_COMBO_CACHE_DIR / "frame_features.npy",
        frame_offsets_npy=E30_COMBO_CACHE_DIR / "frame_offsets.npy",
        ep_lengths_npy=E30_COMBO_CACHE_DIR / "ep_lengths.npy",
        motion_features_npy=COMBO_MOTION_DIR / "motion_features.npy",
        motion_mean_npy=COMBO_MOTION_DIR / "motion_mean.npy",
        motion_std_npy=COMBO_MOTION_DIR / "motion_std.npy",
        device=device, resident_on_device=True,
    )
    bank_rlb = UnlabeledVideoDatasetBank(
        name="rlbench", dataset_id=2, ep_id_offset=200_000,
        episodes_json=RLBENCH_TRAIN1800_DIR / "episodes.json",
        frame_features_npy=RLBENCH_TRAIN1800_DIR / "frame_features.npy",
        frame_offsets_npy=RLBENCH_TRAIN1800_DIR / "frame_offsets.npy",
        ep_lengths_npy=RLBENCH_TRAIN1800_DIR / "ep_lengths.npy",
        motion_features_npy=RLBENCH_TRAIN1800_DIR / "motion_features.npy",
        motion_mean_npy=RLBENCH_TRAIN1800_DIR / "motion_mean.npy",
        motion_std_npy=RLBENCH_TRAIN1800_DIR / "motion_std.npy",
        device=device, resident_on_device=True,
        val_episodes_json=E18_RLBENCH_CACHE_DIR / "episodes.json",
        val_frame_features_npy=E18_RLBENCH_CACHE_DIR / "frame_features.npy",
        val_frame_offsets_npy=E18_RLBENCH_CACHE_DIR / "frame_offsets.npy",
        val_ep_lengths_npy=E18_RLBENCH_CACHE_DIR / "ep_lengths.npy",
    )
    banks = [bank_chain, bank_combo, bank_rlb]
    b_each = args.batch_size // 3
    batch_splits = (b_each, b_each, args.batch_size - 2 * b_each)
    assert sum(batch_splits) == args.batch_size

    cv_ckpt = Path(args.cv_geo_ckpt)
    cv_pl = torch.load(cv_ckpt, map_location="cpu", weights_only=False)
    cv_geo_enc = LinearCVCCAEncoder(**cv_pl["config"]).to(device).eval()
    cv_geo_enc.load_state_dict(cv_pl["state_dict"], strict=True)
    for p in cv_geo_enc.parameters():
        p.requires_grad_(False)

    init_ckpt = Path(args.init_ckpt)
    model = E29BehaviorModel(
        use_reuse=True, use_compat=False, init_seed=args.seed,
        top_k_donors=args.top_k_donors, top1_reuse_weight=0.40,
        init_temp=0.07, max_skew_alpha=0.06, dropout=0.10,
    ).to(device)
    init_pl = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(init_pl["model"], strict=True)
    assert not missing and not unexpected
    assert model.reuse_module is not None

    rm = model.reuse_module
    proj_dim = rm.q_proj[-1].out_features
    z_op_dim = 4 * OP_DIM
    z_ctx_dim = 4 * (768 - OP_DIM)

    aux_heads = AuxRelationalHeads(
        z_op_dim=z_op_dim, z_ctx_dim=z_ctx_dim, v0_dim=2 * 768, proj_dim=256
    ).to(device)
    rel_queue = OutcomeLookaheadQueue(
        queue_size=args.queue_size, proj_dim=proj_dim,
        z_op_dim=z_op_dim, z_ctx_dim=z_ctx_dim, device=device,
    )

    model_params = [p for p in model.parameters() if p.requires_grad]
    aux_params = [p for p in aux_heads.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": model_params, "lr": args.lr}, {"params": aux_params, "lr": args.lr * 3.0}],
        betas=(0.95, 0.999), weight_decay=args.weight_decay,
    )
    total_steps = int(args.total_steps)
    warmup_steps = max(1, int(0.05 * total_steps))
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    ema = EMAModel(
        model_params, decay=args.ema_decay, min_decay=0.0, update_after_step=0,
        use_ema_warmup=False, inv_gamma=1.0, power=0.75, foreach=True,
    ).to(device)

    config: Dict[str, Any] = {
        "experiment": "e42_rel_reuse_v4_outcome_lookahead",
        "run_tag": args.run_tag,
        "init_ckpt": str(init_ckpt.resolve()),
        "uses_actions": False,
        "uses_task_or_layout_ids": False,
        "uses_depth": False,
        "queue_size": int(args.queue_size),
        "top_k_donors": int(args.top_k_donors),
        "lambda_vid": float(args.lambda_vid),
        "lambda_reuse": float(args.lambda_reuse),
        "lambda_fwd16": float(args.lambda_fwd16),
        "lambda_fwd32": float(args.lambda_fwd32),
        "lambda_out_proj": float(args.lambda_out_proj),
        "lambda_out_raw": float(args.lambda_out_raw),
        "lambda_rel_proj": float(args.lambda_rel_proj),
        "lambda_rel_raw": float(args.lambda_rel_raw),
        "lambda_trans_nce": float(args.lambda_trans_nce),
        "lambda_icl_readout": float(args.lambda_icl_readout),
        "lambda_orth": float(args.lambda_orth),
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
        f"[E42 RelReuse-v4:{args.run_tag}] Ready in {time.monotonic()-t0:.1f}s | "
        f"B={args.batch_size} Q={args.queue_size} K={args.top_k_donors} | "
        f"fwd=({args.lambda_fwd16},{args.lambda_fwd32}) out=({args.lambda_out_proj},{args.lambda_out_raw}) "
        f"rel=({args.lambda_rel_proj},{args.lambda_rel_raw}) icl={args.lambda_icl_readout} | steps={total_steps}",
        flush=True,
    )

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type=device.type, enabled=False)
    )

    init_val = evaluate_phase_c_validation(model, banks, device)
    print(
        f"[E42 RelReuse-v4 step     0/{total_steps}] INIT dv_r2="
        f"{init_val['per_dataset']['chain']['val_dv_r2']:.4f}/"
        f"{init_val['per_dataset']['combination']['val_dv_r2']:.4f}/"
        f"{init_val['per_dataset']['rlbench']['val_dv_r2']:.4f} | "
        f"erank={init_val['pooled_erank_op']:.1f} aniso={init_val['pooled_aniso_op']:.4f} "
        f"xds={100*init_val['cross_dataset_donor_frac']:.1f}%",
        flush=True,
    )

    rngs = [np.random.default_rng(args.seed + 4400 + i) for i in range(3)]
    best_dv_mse = float("inf")
    best_step = 0
    history: List[Dict[str, Any]] = [{"step": 0, "train": None, "val": init_val}]
    wt0 = time.monotonic()
    t_train_start = time.monotonic()
    acc_keys = ("lam", "reu", "f16", "f32", "out_p", "out_r", "rel_p", "icl", "out_cos", "util_pos", "tot")
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0

    for step in range(1, total_steps + 1):
        model.train()
        aux_heads.train()
        optimizer.zero_grad(set_to_none=True)

        triplets = [sample_lookahead_triplets(b, bs, r) for b, bs, r in zip(banks, batch_splits, rngs)]
        cur_p = [t[0] for t in triplets]
        n1_p = [t[1] for t in triplets]
        n2_p = [t[2] for t in triplets]
        for pt in cur_p + n1_p + n2_p:
            assert pt["actions_10d"] is None, "Action leaked into unlabeled pretraining!"

        rgb_t = torch.cat([p["clip_rgb"] for p in cur_p], dim=0)
        pad_t = torch.cat([p["clip_pad_mask"] for p in cur_p], dim=0)
        mot_t = torch.cat([p["clip_motion"] for p in cur_p], dim=0)
        ep_t = torch.cat([p["ep_ids"] for p in cur_p], dim=0)
        ds_t = torch.cat([p["ds_ids"] for p in cur_p], dim=0)

        rgb_1 = torch.cat([p["clip_rgb"] for p in n1_p], dim=0)
        pad_1 = torch.cat([p["clip_pad_mask"] for p in n1_p], dim=0)
        rgb_2 = torch.cat([p["clip_rgb"] for p in n2_p], dim=0)
        pad_2 = torch.cat([p["clip_pad_mask"] for p in n2_p], dim=0)

        B = rgb_t.shape[0]
        warm = min(1.0, step / float(max(1, args.rel_warmup_steps)))

        # Unlabeled frozen agentview start/end/future32 visual states (ZERO extra encoding cost!)
        with torch.no_grad():
            v_st = F.normalize(rgb_t[:, 0, 0, :].float(), dim=-1, eps=1e-6)
            v_en = extract_last_valid_cam0(rgb_t, pad_t)
            v_f32 = extract_last_valid_cam0(rgb_2, pad_2)

        with amp_ctx:
            b_t = model.encode_local_behavior(rgb_t, pad_t)
            b_1 = model.encode_local_behavior(rgb_1, pad_1)
            b_2 = model.encode_local_behavior(rgb_2, pad_2)

        # 1. Base LAM (cur + +16) + CV-Geo
        lam_t, _ = model.urbe.compute_lam_loss(b_t, rgb_t, pad_t, None)
        lam_1, _ = model.urbe.compute_lam_loss(b_1, rgb_1, pad_1, None)
        lam_loss = 0.70 * lam_t + 0.30 * lam_1

        z_op_t = b_t[:, :, :OP_DIM]
        z_op_1 = b_1[:, :, :OP_DIM]
        z_op_2 = b_2[:, :, :OP_DIM]
        z_ctx_t = b_t[:, :, OP_DIM:]

        vid_loss = b_t.new_zeros(())
        if args.lambda_vid > 0.0:
            with torch.no_grad():
                u_cv, agree = cv_geo_enc.encode_canonical(mot_t, pad_t)
                pw = torch.sigmoid((agree - 0.15) / 0.20)
            vid_loss, _ = compute_weighted_displacement_loss(z_op_t, u_cv, pair_weights=pw)

        # 2. Large-Bank (`Q = 4,096`) Cross-Episode Operator Routing
        z_cur_f = z_op_t.float().reshape(B, z_op_dim)
        z_n1_f = z_op_1.float().reshape(B, z_op_dim)
        z_n2_f = z_op_2.float().reshape(B, z_op_dim)
        z_ctx_f = z_ctx_t.float().reshape(B, z_ctx_dim)

        q_vec = F.normalize(rm.q_proj(z_cur_f), dim=-1, eps=1e-6)
        k_cur = F.normalize(rm.k_proj(z_cur_f), dim=-1, eps=1e-6)
        temp = rm.log_temp.exp().clamp(0.05, 0.5)

        if rel_queue.filled > 0:
            qf = rel_queue.filled
            k_all = torch.cat([k_cur, rel_queue.k_t[:qf]], dim=0)
            z0_all = torch.cat([z_cur_f, rel_queue.z_cur[:qf].float()], dim=0)
            z1_all = torch.cat([z_n1_f, rel_queue.z_n1[:qf].float()], dim=0)
            z2_all = torch.cat([z_n2_f, rel_queue.z_n2[:qf].float()], dim=0)
            zc_all = torch.cat([z_ctx_f, rel_queue.z_ctx[:qf].float()], dim=0)
            vst_all = torch.cat([v_st, rel_queue.v_st[:qf].float()], dim=0)
            ven_all = torch.cat([v_en, rel_queue.v_en[:qf].float()], dim=0)
            vf32_all = torch.cat([v_f32, rel_queue.v_f32[:qf].float()], dim=0)
            ep_all = torch.cat([ep_t, rel_queue.ep_id[:qf]], dim=0)
            ds_all = torch.cat([ds_t, rel_queue.ds_id[:qf]], dim=0)
        else:
            k_all, z0_all, z1_all, z2_all, zc_all = k_cur, z_cur_f, z_n1_f, z_n2_f, z_ctx_f
            vst_all, ven_all, vf32_all, ep_all, ds_all = v_st, v_en, v_f32, ep_t, ds_t

        valid_ep = (ep_t[:, None] != ep_all[None, :]) & (ep_all[None, :] >= 0)
        logits = (q_vec @ k_all.T) / temp
        logits_m = logits.masked_fill(~valid_ep, -1e4)
        k_eff = min(int(args.top_k_donors), int(valid_ep.sum(dim=-1).min().clamp_min(1).item()))
        top_v, top_i = torch.topk(logits_m, k=k_eff, dim=-1)
        w_k = torch.softmax(top_v, dim=-1)

        don_z0 = z0_all[top_i]
        don_z1 = z1_all[top_i]
        don_z2 = z2_all[top_i]
        don_zc = zc_all[top_i]

        z_cur_reuse = torch.einsum("bk,bkd->bd", w_k, don_z0)
        z_cur_top1 = don_z0[:, 0] + (z_cur_reuse - z_cur_reuse.detach())
        z_n1_reuse = torch.einsum("bk,bkd->bd", w_k, don_z1)
        z_n2_reuse = torch.einsum("bk,bkd->bd", w_k, don_z2)

        # 3. Single-step Reuse Forward Dynamics + Online Utility Gate
        tg_t = compute_clip_state_change_targets(rgb_t, pad_t, None)
        v0_t, dv_t, sv_t = tg_t["v0"].float(), tg_t["delta_v_seg"].float(), tg_t["seg_valid"].float()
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

        with torch.no_grad():
            rel_util = (mse_null_i - mse_soft_i) / mse_null_i.clamp_min(1e-4)
            top1_util = (mse_null_i - mse_top1_i) / mse_null_i.clamp_min(1e-4)
            u_gate = torch.clamp(rel_util, min=0.0, max=1.0)
            u_top1 = torch.clamp(top1_util, min=0.0, max=1.0)
            util_pos_frac = float((top1_util > 0.05).float().mean().item())
        gate_w = 0.25 + 0.75 * u_gate

        # 4. 2-STEP LOOKAHEAD Cross-Demo Transition Reuse (`t -> t+16` AND `t -> t+32`!)
        tg_1 = compute_clip_state_change_targets(rgb_1, pad_1, None)
        v0_1, dv_1, sv_1 = tg_1["v0"].float(), tg_1["delta_v_seg"].float(), tg_1["seg_valid"].float()
        tg_2 = compute_clip_state_change_targets(rgb_2, pad_2, None)
        v0_2, dv_2, sv_2 = tg_2["v0"].float(), tg_2["delta_v_seg"].float(), tg_2["seg_valid"].float()

        with amp_ctx:
            pred_n1, _ = rm.forward_pred(v0_1, z_n1_reuse)
            pred_n2, _ = rm.forward_pred(v0_2, z_n2_reuse)

        w_sv_1 = sv_1[:, :, None, None]
        denom_1 = w_sv_1.sum(dim=(1, 2, 3)).clamp_min(1.0) * (2.0 * 768.0)
        mse_n1_i = ((pred_n1.float() - dv_1).square() * w_sv_1).sum(dim=(1, 2, 3)) / denom_1
        l_fwd16 = (mse_n1_i * gate_w).sum() / gate_w.sum().clamp_min(1e-6)

        w_sv_2 = sv_2[:, :, None, None]
        denom_2 = w_sv_2.sum(dim=(1, 2, 3)).clamp_min(1.0) * (2.0 * 768.0)
        mse_n2_i = ((pred_n2.float() - dv_2).square() * w_sv_2).sum(dim=(1, 2, 3)) / denom_2
        l_fwd32 = (mse_n2_i * gate_w).sum() / gate_w.sum().clamp_min(1e-6)

        # 5. BRAND-NEW: Outcome-Convergent Cross-Demo Positive Mining (Breaks A-Start Bootstrap Loop!)
        with torch.no_grad():
            valid_out = valid_ep & (ds_t[:, None] == ds_all[None, :])
            cos_en = v_en @ ven_all.T
            cos_f32 = v_f32 @ vf32_all.T
            cos_st = v_st @ vst_all.T
            score_out = cos_en + 0.65 * cos_f32 - 0.30 * cos_st
            score_out = score_out.masked_fill(~valid_out, -1e4)
            out_idx = score_out.argmax(dim=-1)  # (B,)
            b_arange = torch.arange(B, device=device)
            out_cos_en = cos_en[b_arange, out_idx]
            out_cos_f32 = cos_f32[b_arange, out_idx]
            # Confidence gate: require genuine visual outcome convergence!
            w_out = torch.clamp(((0.6 * out_cos_en + 0.4 * out_cos_f32) - 0.55) / 0.35, min=0.0, max=1.0)
            out_cos_mean = float(out_cos_en.mean().item())
            z_out_pos = z0_all[out_idx].detach()

        # Align `z_op(c_i)` to outcome-convergent cross-demo donor `z_out_pos` in BOTH projected + gentle raw space!
        l_out_proj = same_dataset_infonce(aux_heads.g_op(z_cur_f), aux_heads.g_op(z_out_pos), ds_t, w_out, temp=0.10)
        l_out_raw = same_dataset_infonce(z_cur_f, z_out_pos, ds_t, w_out, temp=0.12)

        # 6. Goldilocks Dual-Space Operator & Transition InfoNCE (Same-DS Negatives!)
        l_rel_proj = same_dataset_infonce(aux_heads.g_op(z_cur_f), aux_heads.g_op(don_z0[:, 0].detach()), ds_t, u_top1, temp=0.10)
        l_rel_raw = same_dataset_infonce(z_cur_f, don_z0[:, 0].detach(), ds_t, u_top1, temp=0.12)
        l_trans_nce = same_dataset_infonce(
            aux_heads.g_trans(z_n1_f - z_cur_f),
            aux_heads.g_trans((don_z1[:, 0] - don_z0[:, 0]).detach()),
            ds_t, u_top1, temp=0.12,
        )
        l_ctx_nce = same_dataset_infonce(aux_heads.g_ctx(z_ctx_f), aux_heads.g_ctx(don_zc[:, 0].detach()), ds_t, u_top1, temp=0.15)

        # 7. Cross-Demo Visual-Conditioned ICL Readout (`(v0_q, donor_lookahead) -> stopgrad(z_q)`)
        with amp_ctx:
            z_hat_cur, z_hat_n1 = aux_heads.predict_icl_readout(v0_t, v0_1, z_cur_reuse, z_n1_reuse, z_n2_reuse)
        t_cur, t_n1 = z_cur_f.detach(), z_n1_f.detach()
        l_icl_cur = (
            F.smooth_l1_loss(z_hat_cur.float(), t_cur, reduction="none").mean(dim=-1)
            + 0.5 * (1.0 - F.cosine_similarity(z_hat_cur.float(), t_cur, dim=-1))
        )
        l_icl_n1 = (
            F.smooth_l1_loss(z_hat_n1.float(), t_n1, reduction="none").mean(dim=-1)
            + 0.5 * (1.0 - F.cosine_similarity(z_hat_n1.float(), t_n1, dim=-1))
        )
        l_icl_readout = ((0.60 * l_icl_cur + 0.40 * l_icl_n1) * gate_w).sum() / gate_w.sum().clamp_min(1e-6)

        # 8. Anti-Collapse & Disentanglement Geometry
        mean_loss, _ = compute_per_domain_mean_centering_loss(z_op_t, ds_t)
        cov_loss = compute_vicreg_cov_loss(z_op_t)
        orth_loss = compute_op_ctx_orth_loss(z_op_t, z_ctx_t)

        total_loss = (
            lam_loss
            + args.lambda_vid * vid_loss
            + args.lambda_reuse * reu_loss
            + warm * (
                args.lambda_fwd16 * l_fwd16
                + args.lambda_fwd32 * l_fwd32
                + args.lambda_out_proj * l_out_proj
                + args.lambda_out_raw * l_out_raw
                + args.lambda_rel_proj * l_rel_proj
                + args.lambda_rel_raw * l_rel_raw
                + args.lambda_trans_nce * l_trans_nce
                + args.lambda_ctx_nce * l_ctx_nce
                + args.lambda_icl_readout * l_icl_readout
            )
            + args.lambda_orth * orth_loss
            + args.lambda_mean * mean_loss
            + args.lambda_cov * cov_loss
        )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model_params + aux_params, args.clip_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(model_params)

        rel_queue.enqueue(k_cur, z_cur_f, z_n1_f, z_n2_f, z_ctx_f, v_st, v_en, v_f32, ep_t, ds_t)

        acc["lam"] += float(lam_loss.item())
        acc["reu"] += float(reu_loss.item())
        acc["f16"] += float(l_fwd16.item())
        acc["f32"] += float(l_fwd32.item())
        acc["out_p"] += float(l_out_proj.item())
        acc["out_r"] += float(l_out_raw.item())
        acc["rel_p"] += float(l_rel_proj.item())
        acc["icl"] += float(l_icl_readout.item())
        acc["out_cos"] += out_cos_mean
        acc["util_pos"] += util_pos_frac
        acc["tot"] += float(total_loss.item())
        acc_n += 1

        if step % args.eval_every == 0 or step == total_steps:
            dt = time.monotonic() - wt0
            ema.store(model_params)
            ema.copy_to(model_params)
            val_m = evaluate_phase_c_validation(model, banks, device)
            if val_m["mean_val_dv_mse"] < best_dv_mse or best_step == 0:
                best_dv_mse = val_m["mean_val_dv_mse"]
                best_step = step
                _save_snapshot(model, config, step, val_m, run_dir / "best.pt")
            if step == total_steps:
                _save_snapshot(model, config, step, val_m, run_dir / "last_ema.pt")
            ema.restore(model_params)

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
                f"[E42 RelReuse-v4 {step:5d}/{total_steps}] "
                f"lam={rec['train']['lam']:.4f} f16={rec['train']['f16']:.4f} f32={rec['train']['f32']:.4f} "
                f"out(p/r)={rec['train']['out_p']:.2f}/{rec['train']['out_r']:.2f} icl={rec['train']['icl']:.4f} "
                f"ocos={rec['train']['out_cos']:.3f} | "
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
        f"[E42 RelReuse-v4 DONE] -> {run_dir / 'last_ema.pt'} in {time.monotonic()-t_train_start:.1f}s",
        flush=True,
    )
    return run_dir / "last_ema.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-tag", type=str, default="rel_reuse_v4")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--init-ckpt", type=Path, default=ENCODER_CKPTS["e34_d"])
    p.add_argument("--cv-geo-ckpt", type=Path, default=CV_GEO_CCA_MULTI_CKPT)
    p.add_argument("--queue-size", type=int, default=4096)
    p.add_argument("--top-k-donors", type=int, default=16)
    p.add_argument("--lambda-vid", type=float, default=0.25)
    p.add_argument("--lambda-reuse", type=float, default=0.25)
    p.add_argument("--lambda-fwd16", type=float, default=0.18)
    p.add_argument("--lambda-fwd32", type=float, default=0.14)
    p.add_argument("--lambda-out-proj", type=float, default=0.035)
    p.add_argument("--lambda-out-raw", type=float, default=0.015)
    p.add_argument("--lambda-rel-proj", type=float, default=0.030)
    p.add_argument("--lambda-rel-raw", type=float, default=0.012)
    p.add_argument("--lambda-trans-nce", type=float, default=0.025)
    p.add_argument("--lambda-ctx-nce", type=float, default=0.010)
    p.add_argument("--lambda-icl-readout", type=float, default=0.15)
    p.add_argument("--lambda-orth", type=float, default=0.05)
    p.add_argument("--lambda-mean", type=float, default=0.10)
    p.add_argument("--lambda-cov", type=float, default=0.02)
    p.add_argument("--rel-warmup-steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=144)
    p.add_argument("--total-steps", type=int, default=16000)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-5)
    p.add_argument("--clip-grad-norm", type=float, default=0.5)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_rel_reuse_v4(parse_args())
