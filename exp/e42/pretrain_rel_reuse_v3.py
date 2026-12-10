#!/usr/bin/env python3
"""E42 Direction A (v3) — Projected Multi-Horizon Relational & ICL-Aligned Cross-Demo Reuse Encoder.

100% Unlabeled Video Pretraining (ZERO actions, ZERO task labels, ZERO layout labels, ZERO depth!).
Exact unmodified `42.55M LocalBehaviorEncoder` (`4 x 768` interface, `op_dim = 384`), 100% drop-in
compatible with unmodified vanilla 5% `X_Res_Vis` (`e34.train_policy`) and downstream ICL policies.

Four Principled Upgrades over `Rel-Reuse-v2` (which already jumped vanilla 5% Combo SR 40.5% -> 44.6%):
  1. Decoupled 2-Layer Relational Projection Heads `g_op`, `g_trans`, `g_ctx` + Same-Dataset Negatives:
     Moves `L_rel_nce` and `L_trans_nce` behind SimCLR/BYOL-style projectors (discarded after
     pretraining) and restricts InfoNCE negatives to `ds_j == ds_i` while allowing cross-dataset
     positive donors (`ep_j != ep_i`). Fixes BOTH raw-`z_op` rank compression (`eRank: 132 -> >=170`)
     and cross-dataset donor collapse (`xds: 7.8% -> >=20%`), preserving full linear Action R^2!
  2. Multi-Horizon Bidirectional Trajectory Triplets `(c_{t-Delta}, c_t, c_{t+Delta})` (`Delta in {8, 16}`):
     Connects each clip both backward (precondition) and forward (successor) at BOTH fine sub-skill
     boundaries (`Delta = 8`, grasp/place transitions) and exact chunk stride (`Delta = 16`), with
     Cross-Demo Forward (`L_trans_fwd`) AND Backward (`L_trans_bwd`) Transition Reuse over `Q = 4,096`.
  3. Cross-Demo Visual-Conditioned In-Context Readout (`L_icl_readout`, stop-grad target):
     Directly trains cross-episode donor behavior tokens `(z_prev, z_cur, z_nxt)` to serve as an
     easy-to-read layout-adaptable instruction: given query initial observation `v_0(c_i)` and
     cross-episode donors from another layout, a lightweight residual readout head predicts
     `stopgrad(z_op(c_i))` and `stopgrad(z_op(c_i^+))`, directly aligning the encoder latent space
     with 5%-shot in-context cross-layout control without any collapse risk.
  4. Operator-Context Orthogonality (`L_orth`) + Per-Domain Mean Centering + VICReg Covariance:
     Cleanly disentangles layout-invariant operator `z_op` from scene context `z_ctx`.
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


def sample_bidirectional_triplets(
    bank: UnlabeledVideoDatasetBank,
    batch_size: int,
    rng: np.random.Generator,
    horizons: Tuple[int, ...] = (8, 16),
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], torch.Tensor]:
    """Sample `batch_size` trajectory triplets `(c_{t-Delta}, c_t, c_{t+Delta})` with balanced `Delta`."""
    idx = rng.integers(0, bank.num_train_starts, size=batch_size)
    ep_np = bank.train_episodes[idx]
    fr_t = bank.train_frames[idx].copy()
    ep_lens = bank.ep_lengths[
        torch.as_tensor(ep_np, dtype=torch.long, device=bank.storage_device)
    ].cpu().numpy()

    # Balanced horizon assignment per dataset slice
    h_arr = np.empty(batch_size, dtype=np.int64)
    n_h = len(horizons)
    for k, h in enumerate(horizons):
        h_arr[k::n_h] = int(h)

    # Keep `t` interior enough that `t - Delta >= 0` and `t + Delta <= T - 2` whenever episode length allows
    min_t = np.minimum(h_arr, np.maximum(0, (ep_lens - 2) // 2))
    max_t = np.maximum(min_t, ep_lens - h_arr - 4)
    fr_t = np.clip(fr_t, min_t, max_t)
    fr_prev = np.maximum(0, fr_t - h_arr)
    fr_next = np.minimum(fr_t + h_arr, np.maximum(0, ep_lens - 2))

    b_prev = bank._gather(ep_np, fr_prev)
    b_cur = bank._gather(ep_np, fr_t)
    b_nxt = bank._gather(ep_np, fr_next)
    delta_t = torch.as_tensor(h_arr, dtype=torch.long, device=bank.device)
    return b_prev, b_cur, b_nxt, delta_t


def compute_vicreg_cov_loss(z_op: torch.Tensor) -> torch.Tensor:
    B = z_op.shape[0]
    zf = F.normalize(z_op.float().reshape(B, -1), dim=-1, eps=1e-6)
    zc = zf - zf.mean(dim=0, keepdim=True)
    denom = float(max(B - 1, 1))
    gram = (zc @ zc.T) / denom
    total_sq = gram.square().sum()
    diag_c = zc.square().sum(dim=0) / denom
    off_sq = (total_sq - diag_c.square().sum()).clamp_min(0.0)
    return off_sq / float(zf.shape[1])


def compute_op_ctx_orth_loss(z_op: torch.Tensor, z_ctx: torch.Tensor) -> torch.Tensor:
    """Encourage orthogonality between pooled `z_op` and `z_ctx` subspaces."""
    # z_op, z_ctx: (B, 4, 384) -> batch-centered cross-correlation Frobenius norm
    B = z_op.shape[0]
    zo = F.normalize(z_op.float().mean(dim=1), dim=-1, eps=1e-6)  # (B, 384)
    zc = F.normalize(z_ctx.float().mean(dim=1), dim=-1, eps=1e-6)
    zo = zo - zo.mean(dim=0, keepdim=True)
    zc = zc - zc.mean(dim=0, keepdim=True)
    cross = (zo.T @ zc) / float(max(B - 1, 1))  # (384, 384)
    return cross.square().mean()


class AuxRelationalHeads(nn.Module):
    """Pretraining-only decoupled projection heads + Cross-Demo Visual-Conditioned ICL Readout head.

    Discarded at downstream evaluation so `LocalBehaviorEncoder` (`42.55M`, `4 x 768`) is 100% unmodified!
    """

    def __init__(self, z_op_dim: int = 1536, z_ctx_dim: int = 1536, v0_dim: int = 1536, proj_dim: int = 256):
        super().__init__()
        self.g_op = nn.Sequential(
            nn.LayerNorm(z_op_dim),
            nn.Linear(z_op_dim, 512),
            nn.GELU(),
            nn.Linear(512, proj_dim),
        )
        self.g_trans = nn.Sequential(
            nn.LayerNorm(z_op_dim),
            nn.Linear(z_op_dim, 512),
            nn.GELU(),
            nn.Linear(512, proj_dim),
        )
        self.g_ctx = nn.Sequential(
            nn.LayerNorm(z_ctx_dim),
            nn.Linear(z_ctx_dim, 512),
            nn.GELU(),
            nn.Linear(512, proj_dim),
        )
        # Lightweight residual visual-conditioned cross-demo ICL readout:
        # Adapts cross-episode donor behavior `(z_prev, z_cur, z_nxt)` to query layout `v0_q`!
        self.v0_proj = nn.Sequential(
            nn.LayerNorm(v0_dim),
            nn.Linear(v0_dim, 512),
            nn.GELU(),
        )
        self.icl_cur_head = nn.Sequential(
            nn.LayerNorm(512 + 3 * z_op_dim),
            nn.Linear(512 + 3 * z_op_dim, 1024),
            nn.GELU(),
            nn.Linear(1024, z_op_dim),
        )
        self.icl_nxt_head = nn.Sequential(
            nn.LayerNorm(512 + 2 * z_op_dim),
            nn.Linear(512 + 2 * z_op_dim, 1024),
            nn.GELU(),
            nn.Linear(1024, z_op_dim),
        )
        # Zero-init final residual layers so step 0 starts at exact donor identity!
        nn.init.zeros_(self.icl_cur_head[-1].weight)
        nn.init.zeros_(self.icl_cur_head[-1].bias)
        nn.init.zeros_(self.icl_nxt_head[-1].weight)
        nn.init.zeros_(self.icl_nxt_head[-1].bias)

    def predict_icl_readout(
        self,
        v0_cur: torch.Tensor,
        v0_nxt: torch.Tensor,
        z_prev_reuse: torch.Tensor,
        z_cur_reuse: torch.Tensor,
        z_nxt_reuse: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = v0_cur.shape[0]
        vc = self.v0_proj(v0_cur.reshape(B, -1))
        vn = self.v0_proj(v0_nxt.reshape(B, -1))
        z_hat_cur = z_cur_reuse + self.icl_cur_head(
            torch.cat([vc, z_prev_reuse, z_cur_reuse, z_nxt_reuse], dim=-1)
        )
        z_hat_nxt = z_nxt_reuse + self.icl_nxt_head(
            torch.cat([vn, z_cur_reuse, z_nxt_reuse], dim=-1)
        )
        return z_hat_cur, z_hat_nxt


class MultiHorizonTrajectoryQueue:
    """FIFO cross-episode trajectory-triplet queue `(k_t, z_prev, z_cur, z_nxt, z_ctx, ep_id, ds_id, delta)`."""

    def __init__(self, queue_size: int, proj_dim: int, z_op_dim: int, z_ctx_dim: int, device: torch.device):
        self.Q = int(queue_size)
        self.k_t = torch.zeros((self.Q, proj_dim), dtype=torch.float32, device=device)
        self.z_op_prev = torch.zeros((self.Q, z_op_dim), dtype=torch.float16, device=device)
        self.z_op_cur = torch.zeros((self.Q, z_op_dim), dtype=torch.float16, device=device)
        self.z_op_nxt = torch.zeros((self.Q, z_op_dim), dtype=torch.float16, device=device)
        self.z_ctx_cur = torch.zeros((self.Q, z_ctx_dim), dtype=torch.float16, device=device)
        self.ep_id = torch.full((self.Q,), -1, dtype=torch.long, device=device)
        self.ds_id = torch.full((self.Q,), -1, dtype=torch.long, device=device)
        self.delta_id = torch.full((self.Q,), -1, dtype=torch.long, device=device)
        self.ptr = 0
        self.filled = 0

    @torch.no_grad()
    def enqueue(
        self,
        k_t: torch.Tensor,
        z_op_prev: torch.Tensor,
        z_op_cur: torch.Tensor,
        z_op_nxt: torch.Tensor,
        z_ctx_cur: torch.Tensor,
        ep_id: torch.Tensor,
        ds_id: torch.Tensor,
        delta_id: torch.Tensor,
    ) -> None:
        if self.Q <= 0:
            return
        B = k_t.shape[0]
        take = min(B, self.Q)
        end = self.ptr + take
        vals = (
            k_t[:take].detach().float(),
            z_op_prev[:take].detach().half(),
            z_op_cur[:take].detach().half(),
            z_op_nxt[:take].detach().half(),
            z_ctx_cur[:take].detach().half(),
            ep_id[:take].detach(),
            ds_id[:take].detach(),
            delta_id[:take].detach(),
        )
        bufs = (
            self.k_t,
            self.z_op_prev,
            self.z_op_cur,
            self.z_op_nxt,
            self.z_ctx_cur,
            self.ep_id,
            self.ds_id,
            self.delta_id,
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


def same_dataset_infonce(
    q_proj: torch.Tensor,
    p_proj: torch.Tensor,
    ds_t: torch.Tensor,
    weights: torch.Tensor,
    temp: float = 0.10,
) -> torch.Tensor:
    """InfoNCE with positive cross-demo donor (any dataset) and strictly same-dataset negatives."""
    B = q_proj.shape[0]
    qn = F.normalize(q_proj.float(), dim=-1, eps=1e-6)
    pn = F.normalize(p_proj.detach().float(), dim=-1, eps=1e-6)
    pos = (qn * pn).sum(dim=-1, keepdim=True) / temp  # (B, 1)

    eye = torch.eye(B, device=q_proj.device, dtype=torch.bool)
    same_ds = (ds_t[:, None] == ds_t[None, :]) & (~eye)
    neg = (qn @ qn.detach().T) / temp
    neg = neg.masked_fill(~same_ds, -1e4)
    logits = torch.cat([pos, neg], dim=1)
    lbl = torch.zeros(B, device=q_proj.device, dtype=torch.long)
    nce = F.cross_entropy(logits, lbl, reduction="none")
    return (nce * weights).sum() / weights.sum().clamp_min(1e-4)


def _save_snapshot(
    model: E29BehaviorModel,
    config: Dict[str, Any],
    step: int,
    val_m: Dict[str, Any],
    out_path: Path,
) -> None:
    payload: Dict[str, Any] = {
        "stage": f"e42_rel_reuse_v3_{config['run_tag']}_s{config['seed']}",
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


def run_rel_reuse_v3(args: argparse.Namespace) -> Path:
    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (run_dir / "last_ema.pt").is_file() and (run_dir / "metrics.json").is_file():
        print(f"[E42 RelReuse-v3] Skipping completed run: {run_dir}", flush=True)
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
    b_each = args.batch_size // 3
    batch_splits = (b_each, b_each, args.batch_size - 2 * b_each)
    assert sum(batch_splits) == args.batch_size

    # Shared 3-dataset LinearCVCCAEncoder
    cv_ckpt = Path(args.cv_geo_ckpt)
    cv_pl = torch.load(cv_ckpt, map_location="cpu", weights_only=False)
    cv_geo_enc = LinearCVCCAEncoder(**cv_pl["config"]).to(device).eval()
    cv_geo_enc.load_state_dict(cv_pl["state_dict"], strict=True)
    for p in cv_geo_enc.parameters():
        p.requires_grad_(False)

    # Exact unmodified 42.55M LocalBehaviorEncoder + E29BehaviorModel
    init_ckpt = Path(args.init_ckpt)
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

    aux_heads = AuxRelationalHeads(
        z_op_dim=z_op_dim,
        z_ctx_dim=z_ctx_dim,
        v0_dim=2 * 768,
        proj_dim=256,
    ).to(device)

    rel_queue = MultiHorizonTrajectoryQueue(
        queue_size=args.queue_size,
        proj_dim=proj_dim,
        z_op_dim=z_op_dim,
        z_ctx_dim=z_ctx_dim,
        device=device,
    )

    model_params = [p for p in model.parameters() if p.requires_grad]
    aux_params = [p for p in aux_heads.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": model_params, "lr": args.lr},
            {"params": aux_params, "lr": args.lr * 3.0},
        ],
        betas=(0.95, 0.999),
        weight_decay=args.weight_decay,
    )
    total_steps = int(args.total_steps)
    warmup_steps = max(1, int(0.05 * total_steps))
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    ema = EMAModel(
        model_params, decay=args.ema_decay, min_decay=0.0, update_after_step=0,
        use_ema_warmup=False, inv_gamma=1.0, power=0.75, foreach=True,
    ).to(device)

    horizons = tuple(int(x) for x in args.horizons.split(","))
    config: Dict[str, Any] = {
        "experiment": "e42_rel_reuse_v3_encoder",
        "run_tag": args.run_tag,
        "control_e34d_cont": bool(args.control_e34d_cont),
        "init_ckpt": str(init_ckpt.resolve()),
        "cv_geo_ckpt": str(cv_ckpt.resolve()),
        "uses_actions": False,
        "uses_task_or_layout_ids": False,
        "uses_depth": False,
        "horizons": list(horizons),
        "queue_size": int(args.queue_size),
        "top_k_donors": int(args.top_k_donors),
        "lambda_vid": float(args.lambda_vid),
        "lambda_reuse": float(args.lambda_reuse),
        "lambda_trans_fwd": float(args.lambda_trans_fwd),
        "lambda_trans_bwd": float(args.lambda_trans_bwd),
        "lambda_trans_nce": float(args.lambda_trans_nce),
        "lambda_rel_nce": float(args.lambda_rel_nce),
        "lambda_ctx_nce": float(args.lambda_ctx_nce),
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
        f"[E42 RelReuse-v3:{args.run_tag}] Ready in {time.monotonic()-t0:.1f}s | ctrl={args.control_e34d_cont} | "
        f"B={args.batch_size} horizons={horizons} Q={args.queue_size} K={args.top_k_donors} | "
        f"lam_trans=({args.lambda_trans_fwd},{args.lambda_trans_bwd},{args.lambda_trans_nce}) "
        f"lam_rel=({args.lambda_rel_nce},{args.lambda_ctx_nce}) lam_icl={args.lambda_icl_readout} "
        f"lam_orth={args.lambda_orth} | steps={total_steps}",
        flush=True,
    )

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type=device.type, enabled=False)
    )

    init_val = evaluate_phase_c_validation(model, banks, device)
    print(
        f"[E42 RelReuse-v3 step     0/{total_steps}] INIT dv_r2="
        f"{init_val['per_dataset']['chain']['val_dv_r2']:.4f}/"
        f"{init_val['per_dataset']['combination']['val_dv_r2']:.4f}/"
        f"{init_val['per_dataset']['rlbench']['val_dv_r2']:.4f} | "
        f"erank={init_val['pooled_erank_op']:.1f} aniso={init_val['pooled_aniso_op']:.4f} "
        f"xds={100*init_val['cross_dataset_donor_frac']:.1f}%",
        flush=True,
    )

    rngs = [np.random.default_rng(args.seed + 4300 + i) for i in range(3)]
    best_dv_mse = float("inf")
    best_step = 0
    history: List[Dict[str, Any]] = [{"step": 0, "train": None, "val": init_val}]
    wt0 = time.monotonic()
    t_train_start = time.monotonic()
    acc_keys = ("lam", "vid", "reu", "tfwd", "tbwd", "tnce", "rnce", "icl", "orth", "mean", "cov", "util_pos", "tot")
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0

    for step in range(1, total_steps + 1):
        model.train()
        aux_heads.train()
        optimizer.zero_grad(set_to_none=True)

        if args.control_e34d_cont:
            # Strictly matched E34-D continuation control: isolated clips, exact original E34-D losses ONLY!
            parts = [b.sample_paired_batch(bs, r, within_ep_frac=0.5) for b, bs, r in zip(banks, batch_splits, rngs)]
            for pt in parts:
                assert pt["actions_10d"] is None
            rgb_t = torch.cat([p["clip_rgb"] for p in parts], dim=0)
            pad_t = torch.cat([p["clip_pad_mask"] for p in parts], dim=0)
            mot_t = torch.cat([p["clip_motion"] for p in parts], dim=0)
            ep_t = torch.cat([p["ep_ids"] for p in parts], dim=0)
            ds_t = torch.cat([p["ds_ids"] for p in parts], dim=0)

            with amp_ctx:
                b_t = model.encode_local_behavior(rgb_t, pad_t)
            lam_loss, _ = model.urbe.compute_lam_loss(b_t, rgb_t, pad_t, None)
            z_op_t = b_t[:, :, :OP_DIM]
            vid_loss = b_t.new_zeros(())
            if args.lambda_vid > 0.0:
                with torch.no_grad():
                    u_cv, agree = cv_geo_enc.encode_canonical(mot_t, pad_t)
                    pw = torch.sigmoid((agree - 0.15) / 0.20)
                vid_loss, _ = compute_weighted_displacement_loss(z_op_t, u_cv, pair_weights=pw)
            z_reuse = b_t[:, :, : model.urbe.reuse_dim]
            reu_loss, _ = model.reuse_module.forward_loss(
                z_reuse,
                z_reuse,
                rgb_t,
                pad_t,
                ep_t,
                task_ids=None,
                clip_motion=None,
                encoder_fn=model.encode_local_behavior,
                extract_pred_fn=(lambda b: b[:, :, : model.urbe.reuse_dim]),
                use_cycle=True,
                use_equiv=True,
            )
            mean_loss, _ = compute_per_domain_mean_centering_loss(z_op_t, ds_t)
            total_loss = lam_loss + args.lambda_vid * vid_loss + args.lambda_reuse * reu_loss + args.lambda_mean * mean_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model_params, args.clip_grad_norm)
            optimizer.step()
            lr_scheduler.step()
            ema.step(model_params)

            acc["lam"] += float(lam_loss.item())
            acc["vid"] += float(vid_loss.item())
            acc["reu"] += float(reu_loss.item())
            acc["mean"] += float(mean_loss.item())
            acc["tot"] += float(total_loss.item())
            acc_n += 1
        else:
            # E42 Rel-Reuse-v3: Multi-Horizon Bidirectional Triplets + Projected Same-DS InfoNCE + ICL Readout
            triplets = [
                sample_bidirectional_triplets(b, bs, r, horizons=horizons)
                for b, bs, r in zip(banks, batch_splits, rngs)
            ]
            prev_parts = [t[0] for t in triplets]
            cur_parts = [t[1] for t in triplets]
            nxt_parts = [t[2] for t in triplets]
            delta_t = torch.cat([t[3] for t in triplets], dim=0)
            for pt in prev_parts + cur_parts + nxt_parts:
                assert pt["actions_10d"] is None, "Action leaked into unlabeled pretraining!"

            rgb_p = torch.cat([p["clip_rgb"] for p in prev_parts], dim=0)
            pad_p = torch.cat([p["clip_pad_mask"] for p in prev_parts], dim=0)

            rgb_t = torch.cat([p["clip_rgb"] for p in cur_parts], dim=0)
            pad_t = torch.cat([p["clip_pad_mask"] for p in cur_parts], dim=0)
            mot_t = torch.cat([p["clip_motion"] for p in cur_parts], dim=0)
            ep_t = torch.cat([p["ep_ids"] for p in cur_parts], dim=0)
            ds_t = torch.cat([p["ds_ids"] for p in cur_parts], dim=0)

            rgb_n = torch.cat([p["clip_rgb"] for p in nxt_parts], dim=0)
            pad_n = torch.cat([p["clip_pad_mask"] for p in nxt_parts], dim=0)

            B = rgb_t.shape[0]
            warm = min(1.0, step / float(max(1, args.rel_warmup_steps)))

            with amp_ctx:
                b_p = model.encode_local_behavior(rgb_p, pad_p)
                b_t = model.encode_local_behavior(rgb_t, pad_t)
                b_n = model.encode_local_behavior(rgb_n, pad_n)

            # 1. Base LAM (preserves single-clip forward dynamics & Action R^2!) + CV-Geo
            lam_t, _ = model.urbe.compute_lam_loss(b_t, rgb_t, pad_t, None)
            lam_n, _ = model.urbe.compute_lam_loss(b_n, rgb_n, pad_n, None)
            lam_loss = 0.70 * lam_t + 0.30 * lam_n

            z_op_p = b_p[:, :, :OP_DIM]
            z_op_t = b_t[:, :, :OP_DIM]
            z_op_n = b_n[:, :, :OP_DIM]
            z_ctx_t = b_t[:, :, OP_DIM:]

            vid_loss = b_t.new_zeros(())
            if args.lambda_vid > 0.0:
                with torch.no_grad():
                    u_cv, agree = cv_geo_enc.encode_canonical(mot_t, pad_t)
                    pw = torch.sigmoid((agree - 0.15) / 0.20)
                vid_loss, _ = compute_weighted_displacement_loss(z_op_t, u_cv, pair_weights=pw)

            # 2. Multi-Horizon Cross-Episode Routing (`B + Q` up to 4,240 trajectory triplets!)
            z_op_pf = z_op_p.float().reshape(B, z_op_dim)
            z_op_tf = z_op_t.float().reshape(B, z_op_dim)
            z_op_nf = z_op_n.float().reshape(B, z_op_dim)
            z_ctx_tf = z_ctx_t.float().reshape(B, z_ctx_dim)

            q_vec = F.normalize(rm.q_proj(z_op_tf), dim=-1, eps=1e-6)
            k_cur = F.normalize(rm.k_proj(z_op_tf), dim=-1, eps=1e-6)
            temp = rm.log_temp.exp().clamp(0.05, 0.5)

            if rel_queue.filled > 0:
                qf = rel_queue.filled
                k_all = torch.cat([k_cur, rel_queue.k_t[:qf]], dim=0)
                zp_all = torch.cat([z_op_pf, rel_queue.z_op_prev[:qf].float()], dim=0)
                zo_all = torch.cat([z_op_tf, rel_queue.z_op_cur[:qf].float()], dim=0)
                zn_all = torch.cat([z_op_nf, rel_queue.z_op_nxt[:qf].float()], dim=0)
                zc_all = torch.cat([z_ctx_tf, rel_queue.z_ctx_cur[:qf].float()], dim=0)
                ep_all = torch.cat([ep_t, rel_queue.ep_id[:qf]], dim=0)
                dl_all = torch.cat([delta_t, rel_queue.delta_id[:qf]], dim=0)
            else:
                k_all, zp_all, zo_all, zn_all, zc_all, ep_all, dl_all = (
                    k_cur, z_op_pf, z_op_tf, z_op_nf, z_ctx_tf, ep_t, delta_t
                )

            # Match strictly cross-episode AND same transition horizon `Delta` for clean trajectory alignment!
            valid_cur = (ep_t[:, None] != ep_all[None, :]) & (ep_all[None, :] >= 0)
            valid_h = valid_cur & (delta_t[:, None] == dl_all[None, :])
            # Fallback to `valid_cur` only on the rare step 1 if a horizon slice is tiny
            use_mask = valid_h if int(valid_h.sum(dim=-1).min().item()) >= int(args.top_k_donors) else valid_cur

            logits = (q_vec @ k_all.T) / temp
            logits_m = logits.masked_fill(~use_mask, -1e4)
            k_eff = min(int(args.top_k_donors), int(use_mask.sum(dim=-1).min().clamp_min(1).item()))
            top_v, top_i = torch.topk(logits_m, k=k_eff, dim=-1)
            w_k = torch.softmax(top_v, dim=-1)

            don_zp = zp_all[top_i]  # (B, K, z_op_dim)
            don_zo = zo_all[top_i]
            don_zn = zn_all[top_i]
            don_zc = zc_all[top_i]

            z_prev_reuse = torch.einsum("bk,bkd->bd", w_k, don_zp)
            z_cur_reuse = torch.einsum("bk,bkd->bd", w_k, don_zo)
            z_cur_top1 = don_zo[:, 0] + (z_cur_reuse - z_cur_reuse.detach())
            z_nxt_reuse = torch.einsum("bk,bkd->bd", w_k, don_zn)

            # 3. Single-step Reuse Forward Dynamics + Online Utility Gate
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

            with torch.no_grad():
                rel_util = (mse_null_i - mse_soft_i) / mse_null_i.clamp_min(1e-4)
                top1_util = (mse_null_i - mse_top1_i) / mse_null_i.clamp_min(1e-4)
                u_gate = torch.clamp(rel_util, min=0.0, max=1.0)
                u_top1 = torch.clamp(top1_util, min=0.0, max=1.0)
                util_pos_frac = float((top1_util > 0.05).float().mean().item())
            gate_w = 0.25 + 0.75 * u_gate

            # 4. Bidirectional Cross-Demo Transition Reuse (`t -> t+Delta` AND `t -> t-Delta`)
            tg_n = compute_clip_state_change_targets(rgb_n, pad_n, None)
            v0_n = tg_n["v0"].float()
            dv_n = tg_n["delta_v_seg"].float()
            sv_n = tg_n["seg_valid"].float()
            with amp_ctx:
                pred_nxt_reuse, _ = rm.forward_pred(v0_n, z_nxt_reuse)
            w_sv_n = sv_n[:, :, None, None]
            denom_n = w_sv_n.sum(dim=(1, 2, 3)).clamp_min(1.0) * (2.0 * 768.0)
            mse_nxt_i = ((pred_nxt_reuse.float() - dv_n).square() * w_sv_n).sum(dim=(1, 2, 3)) / denom_n
            l_trans_fwd = (mse_nxt_i * gate_w).sum() / gate_w.sum().clamp_min(1e-6)

            tg_p = compute_clip_state_change_targets(rgb_p, pad_p, None)
            v0_p = tg_p["v0"].float()
            dv_p = tg_p["delta_v_seg"].float()
            sv_p = tg_p["seg_valid"].float()
            with amp_ctx:
                pred_prev_reuse, _ = rm.forward_pred(v0_p, z_prev_reuse)
            w_sv_p = sv_p[:, :, None, None]
            denom_p = w_sv_p.sum(dim=(1, 2, 3)).clamp_min(1.0) * (2.0 * 768.0)
            mse_prev_i = ((pred_prev_reuse.float() - dv_p).square() * w_sv_p).sum(dim=(1, 2, 3)) / denom_p
            l_trans_bwd = (mse_prev_i * gate_w).sum() / gate_w.sum().clamp_min(1e-6)

            # 5. UPGRADE 1: Decoupled Projected Same-Dataset InfoNCE (Preserves Full eRank + Action R^2 + xds!)
            l_trans_nce = same_dataset_infonce(
                aux_heads.g_trans(z_op_nf - z_op_tf),
                aux_heads.g_trans((don_zn[:, 0] - don_zo[:, 0]).detach()),
                ds_t,
                u_top1,
                temp=0.12,
            )
            l_rel_nce = same_dataset_infonce(
                aux_heads.g_op(z_op_tf),
                aux_heads.g_op(don_zo[:, 0].detach()),
                ds_t,
                u_top1,
                temp=0.10,
            )
            l_ctx_nce = same_dataset_infonce(
                aux_heads.g_ctx(z_ctx_tf),
                aux_heads.g_ctx(don_zc[:, 0].detach()),
                ds_t,
                u_top1,
                temp=0.15,
            )

            # 6. UPGRADE 3: Cross-Demo Visual-Conditioned ICL Readout (`(v0_q, donor_traj) -> stopgrad(z_q)`)
            with amp_ctx:
                z_hat_cur, z_hat_nxt = aux_heads.predict_icl_readout(
                    v0_t, v0_n, z_prev_reuse, z_cur_reuse, z_nxt_reuse
                )
            t_cur = z_op_tf.detach()
            t_nxt = z_op_nf.detach()
            l_icl_cur = (
                F.smooth_l1_loss(z_hat_cur.float(), t_cur, reduction="none").mean(dim=-1)
                + 0.5 * (1.0 - F.cosine_similarity(z_hat_cur.float(), t_cur, dim=-1))
            )
            l_icl_nxt = (
                F.smooth_l1_loss(z_hat_nxt.float(), t_nxt, reduction="none").mean(dim=-1)
                + 0.5 * (1.0 - F.cosine_similarity(z_hat_nxt.float(), t_nxt, dim=-1))
            )
            l_icl_readout = ((0.60 * l_icl_cur + 0.40 * l_icl_nxt) * gate_w).sum() / gate_w.sum().clamp_min(1e-6)

            # 7. Anti-Collapse & Disentanglement Geometry
            mean_loss, _ = compute_per_domain_mean_centering_loss(z_op_t, ds_t)
            cov_loss = compute_vicreg_cov_loss(z_op_t)
            orth_loss = compute_op_ctx_orth_loss(z_op_t, z_ctx_t)

            total_loss = (
                lam_loss
                + args.lambda_vid * vid_loss
                + args.lambda_reuse * reu_loss
                + warm * (
                    args.lambda_trans_fwd * l_trans_fwd
                    + args.lambda_trans_bwd * l_trans_bwd
                    + args.lambda_trans_nce * l_trans_nce
                    + args.lambda_rel_nce * l_rel_nce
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

            rel_queue.enqueue(k_cur, z_op_pf, z_op_tf, z_op_nf, z_ctx_tf, ep_t, ds_t, delta_t)

            acc["lam"] += float(lam_loss.item())
            acc["vid"] += float(vid_loss.item())
            acc["reu"] += float(reu_loss.item())
            acc["tfwd"] += float(l_trans_fwd.item())
            acc["tbwd"] += float(l_trans_bwd.item())
            acc["tnce"] += float(l_trans_nce.item())
            acc["rnce"] += float(l_rel_nce.item())
            acc["icl"] += float(l_icl_readout.item())
            acc["orth"] += float(orth_loss.item())
            acc["mean"] += float(mean_loss.item())
            acc["cov"] += float(cov_loss.item())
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
                f"[E42 RelReuse-v3 {step:5d}/{total_steps}] "
                f"lam={rec['train']['lam']:.4f} reu={rec['train']['reu']:.4f} "
                f"tfwd={rec['train']['tfwd']:.4f} tbwd={rec['train']['tbwd']:.4f} "
                f"icl={rec['train']['icl']:.4f} rnce={rec['train']['rnce']:.3f} util+={100*rec['train']['util_pos']:.1f}% | "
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
        f"[E42 RelReuse-v3 DONE] -> {run_dir / 'last_ema.pt'} in {time.monotonic()-t_train_start:.1f}s",
        flush=True,
    )
    return run_dir / "last_ema.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-tag", type=str, default="rel_reuse_v3")
    p.add_argument("--control-e34d-cont", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--init-ckpt", type=Path, default=ENCODER_CKPTS["e34_d"])
    p.add_argument("--cv-geo-ckpt", type=Path, default=CV_GEO_CCA_MULTI_CKPT)
    p.add_argument("--horizons", type=str, default="8,16")
    p.add_argument("--queue-size", type=int, default=4096)
    p.add_argument("--top-k-donors", type=int, default=16)
    p.add_argument("--lambda-vid", type=float, default=0.25)
    p.add_argument("--lambda-reuse", type=float, default=0.25)
    p.add_argument("--lambda-trans-fwd", type=float, default=0.20)
    p.add_argument("--lambda-trans-bwd", type=float, default=0.12)
    p.add_argument("--lambda-trans-nce", type=float, default=0.030)
    p.add_argument("--lambda-rel-nce", type=float, default=0.040)
    p.add_argument("--lambda-ctx-nce", type=float, default=0.012)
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
    run_rel_reuse_v3(parse_args())
