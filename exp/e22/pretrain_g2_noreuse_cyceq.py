"""E22 2x2 Factorial Pretraining: NoReuse+CycleEquiv (Reuse OFF, Cycle+Equiv ON).

Strict 2x2 factorial counterpart to:
  - G2-NoReuse        (Reuse=OFF, Cycle+Equiv=OFF): `e22/outputs/encoders/g2_no_reuse_s42`
  - G2-Min            (Reuse=ON,  Cycle+Equiv=OFF): `e19/outputs/p2_g2_min_nocycle`
  - G2 Full           (Reuse=ON,  Cycle+Equiv=ON) : `e18/outputs/p2_g2_crossview_geo`
  - NoReuse+CycleEquiv(Reuse=OFF, Cycle+Equiv=ON) : `e22/outputs/encoders/g2_noreuse_cyceq_s42`

Code-Audit Verified Exact Definitions (ZERO new losses, ZERO module modifications):
  - IDENTICAL 42.55M `LocalBehaviorEncoder` architecture & bit-exact `seed=42` initialization.
  - IDENTICAL Compact Manifold `lam_bottleneck`, `lam_predictor(h=1024)`, `lam_dyn_proj`,
    `lam_dyn_pred(h=768)` and `compute_lam_loss` (`1.0*l_dv + 0.65*l_bot + 0.03*l_vic +
    0.015*l_res_reg + 0.003*l_op_l2`) as G2 Full & G2-Min.
  - IDENTICAL frozen `LinearCVCCA` (`e18/outputs/cv_geo_encoder/cv_geo_cca.pt`),
    `lambda_vid=0.25`, `pw = sigmoid((agree - 0.15) / 0.20)`, `compute_weighted_displacement_loss`.
  - IDENTICAL `forward_pred = ConditionalStateChangePredictor(z_dim=1536, scene_dim=1536,
    hidden_dim=1024)` grounded by `0.5 * l_self` + `0.03 * l_vic` (matching `UnifiedReuseModule`).
  - IDENTICAL `l_cycle` (weight `0.15`, active `step > 500`, uniform random cross-episode
    `donor_j` over `ep_ids[:n_cyc, None] != ep_ids[None, :]`, bf16 re-encoding through
    `local_encoder`) and `l_equiv` (weight `0.35`, active `step > 500`, 4 reference scenes
    `torch.linspace(0, B-1, 4)` through `forward_pred` under `no_grad()`, displacement loss
    on `z_op`), weighted by `lambda_rel = 0.25 * warm` (`rel_warmup_steps=500`).
  - SOLE REMOVED MECHANISM relative to G2 Full: B->A Cross-Demo Reuse routing & donor
    substitution (`q_proj`, `k_proj`, `log_temp`, `W`, `l_reuse_soft`, `l_reuse_top1`, `l_bal`
    are completely absent — ZERO cross-demo substitution loss and ZERO routing parameters).
  - IDENTICAL data (`VideoMotionLocalBank`, 13,995 unlabeled LIBERO videos, hard
    `assert batch["actions_10d"] is None`), `RichPairedBatchSampler(within_ep_frac=0.5, seed=42)`,
    32,184 steps, bs=256, AdamW lr=2e-4, betas=(0.95, 0.999), wd=1e-5, warmup=5%,
    grad_clip=0.5, EMA=0.999.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e9 import DEFAULT_DENSE_CACHE_DIR, E5_CACHE_DIR, EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS, NUM_HEADS
from e9.stage1_local_model import LocalBehaviorEncoder
from e16 import MOTION_CACHE_DIR
from e16.video_relations import (
    ConditionalStateChangePredictor,
    RichPairedBatchSampler,
    VideoMotionLocalBank,
    compute_clip_state_change_targets,
    compute_vicreg_loss,
    compute_video_derived_displacement_loss,
)
from e18 import CV_GEO_DIR
from e18.geometry_relations import LinearCVCCAEncoder, compute_weighted_displacement_loss
from e18.models import _off_diag_mask
from e18.pretrain_e18 import _save_snapshot, evaluate_e18_video_validation

from . import E22_ENCODERS_DIR


class CycleEquivNoReuseModule(nn.Module):
    """Exact Cycle + Equiv subset of `UnifiedReuseModule` with ZERO B->A Cross-Demo Reuse.

    Contains ONLY `forward_pred` (grounded by `0.5 * l_self`), `l_cycle` (0.15), `l_equiv` (0.35),
    and `l_vic` (0.03). Strictly omits `q_proj`, `k_proj`, `log_temp`, routing matrix `W`,
    `l_reuse_soft`, `l_reuse_top1`, and `l_bal`.
    """

    def __init__(
        self,
        z_pred_dim: int,
        *,
        hidden_dim: int = 1024,
        vic_std_target: float = 0.50,
        vic_cov_weight: float = 0.005,
    ):
        super().__init__()
        self.z_pred_dim = int(z_pred_dim)
        self.vic_std_target = float(vic_std_target)
        self.vic_cov_weight = float(vic_cov_weight)
        self.forward_pred = ConditionalStateChangePredictor(
            z_dim=self.z_pred_dim,
            scene_dim=2 * EMBED_DIM,
            hidden_dim=hidden_dim,
            predict_motion=False,
        )

    def _masked_pred_loss(
        self,
        pred_dv: torch.Tensor,
        tgt_dv: torch.Tensor,
        seg_valid: torch.Tensor,
    ) -> torch.Tensor:
        w = seg_valid[:, :, None, None]
        denom = w.sum().clamp_min(1.0)
        return ((pred_dv - tgt_dv).square() * w).sum() / (denom * 2.0 * 768.0)

    def forward_loss(
        self,
        z_pred: torch.Tensor,
        clip_rgb: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor],
        ep_ids: torch.Tensor,
        *,
        encoder_fn: Optional[Any] = None,
        extract_pred_fn: Optional[Any] = None,
        use_cycle: bool = True,
        use_equiv: bool = True,
        cycle_weight: float = 0.15,
        equiv_weight: float = 0.35,
        vic_weight: float = 0.03,
        use_bf16_cycle: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B = z_pred.shape[0]
        zp = z_pred.float().reshape(B, -1)

        tgts = compute_clip_state_change_targets(clip_rgb, clip_pad_mask, None)
        v0 = tgts["v0"]
        dv_tgt = tgts["delta_v_seg"]
        seg_valid = tgts["seg_valid"]

        # 1. Self state-change prediction (grounds forward_pred to real visual dynamics; ZERO reuse)
        pred_dv_self, _ = self.forward_pred(v0, zp)
        l_self = self._masked_pred_loss(pred_dv_self, dv_tgt, seg_valid)

        # 2. Counterfactual cross-scene cycle consistency (identical to UnifiedReuseModule lines 355-375)
        l_cycle = zp.new_zeros(())
        if use_cycle and encoder_fn is not None and extract_pred_fn is not None:
            n_cyc = min(B, 64)
            with torch.no_grad():
                v_sub = ep_ids[:n_cyc, None] != ep_ids[None, :]
                empty_c = ~v_sub.any(dim=1)
                if empty_c.any():
                    v_sub = torch.where(empty_c[:, None], _off_diag_mask(B, v0.device)[:n_cyc], v_sub)
                probs = v_sub.float() / v_sub.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
                donor_j = torch.multinomial(probs, num_samples=1).squeeze(-1)
            v0_sub = v0[:n_cyc]
            z_donor = zp[donor_j].detach()
            dv_cf, _ = self.forward_pred(v0_sub, z_donor)
            v_cf = v0_sub[:, None, :, :] + dv_cf.repeat_interleave(4, dim=1)
            if use_bf16_cycle and v0.is_cuda:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    b_cf = encoder_fn(v_cf.to(dtype=clip_rgb.dtype), None)
            else:
                b_cf = encoder_fn(v_cf.to(dtype=clip_rgb.dtype), None)
            z_cf = extract_pred_fn(b_cf).float().reshape(n_cyc, -1)
            l_cycle = (1.0 - F.cosine_similarity(z_cf, z_donor, dim=-1)).mean()

        # 3. Scene-canonicalized displacement equivariance (identical to UnifiedReuseModule lines 378-393)
        l_equiv = zp.new_zeros(())
        if use_equiv and B >= 8:
            with torch.no_grad():
                ref_idx = torch.linspace(0, B - 1, 4, device=zp.device).long()
                v_refs = v0[ref_idx][:, None, :, :].expand(4, B, 2, 768).reshape(4 * B, 2, 768)
                z_rep = zp.detach()[None, :, :].expand(4, B, -1).reshape(4 * B, -1)
                e_dv, _ = self.forward_pred(v_refs, z_rep)
                e_canon = e_dv.reshape(4, B, -1).mean(dim=0)
            l_equiv, _ = compute_video_derived_displacement_loss(z_pred, e_canon, norm_weight=0.25)

        # 4. Anti-collapse variance floor (identical to UnifiedReuseModule lines 396-398)
        l_vic, _, _ = compute_vicreg_loss(
            z_pred, std_target=self.vic_std_target, cov_weight=self.vic_cov_weight
        )

        # EXACT G2 Full L_rel with l_reuse_soft=0, l_reuse_top1=0, l_bal=0!
        total = (
            0.5 * l_self
            + (cycle_weight * l_cycle if use_cycle else 0.0)
            + (equiv_weight * l_equiv if use_equiv else 0.0)
            + vic_weight * l_vic
        )

        return total, {
            "rel_loss": total.detach(),
            "reuse_soft": zp.new_zeros(()),
            "reuse_top1": zp.new_zeros(()),
            "fwd_self": l_self.detach(),
            "cycle_loss": l_cycle.detach(),
            "equiv_loss": l_equiv.detach(),
            "bal_loss": zp.new_zeros(()),
            "rel_vic": l_vic.detach(),
        }


class NoReuseCycleEquivModel(nn.Module):
    """URBEModel with Compact Manifold + CycleEquivNoReuseModule (ZERO B->A Cross-Demo Reuse)."""

    def __init__(self, *, op_dim: int = 384, dropout: float = 0.1):
        super().__init__()
        self.compact_manifold = True
        self.op_dim = int(op_dim)
        self.reuse_dim = self.op_dim
        self.use_reuse = False
        self.predict_motion = False

        # Instantiated FIRST so seed_everything(42) yields bit-identical encoder init as G2 Full/Min/NoReuse!
        self.local_encoder = LocalBehaviorEncoder(
            embed_dim=EMBED_DIM,
            num_layers=6,
            num_heads=NUM_HEADS,
            ffn_dim=4 * EMBED_DIM,
            max_window_len=LOCAL_WINDOW_LEN,
            num_cameras=2,
            num_behavior_tokens=NUM_BEHAVIOR_TOKENS,
            dropout=dropout,
        )

        # Exact same LAM heads & hidden dims as G2 Full and G2-Min
        self.lam_bottleneck = nn.Sequential(
            nn.LayerNorm(NUM_BEHAVIOR_TOKENS * EMBED_DIM),
            nn.Linear(NUM_BEHAVIOR_TOKENS * EMBED_DIM, 256),
            nn.GELU(),
            nn.LayerNorm(256),
        )
        self.lam_predictor = ConditionalStateChangePredictor(
            z_dim=256,
            scene_dim=2 * EMBED_DIM,
            hidden_dim=1024,
            predict_motion=False,
        )
        self.lam_dyn_proj = nn.Sequential(
            nn.LayerNorm(NUM_BEHAVIOR_TOKENS * self.op_dim),
            nn.Linear(NUM_BEHAVIOR_TOKENS * self.op_dim, 256),
        )
        self.lam_dyn_pred = ConditionalStateChangePredictor(
            z_dim=256,
            scene_dim=2 * EMBED_DIM,
            hidden_dim=768,
            predict_motion=False,
        )

        # Explicit None reuse_module to certify zero B->A reuse routing
        self.reuse_module = None
        self.cycle_equiv_module = CycleEquivNoReuseModule(
            z_pred_dim=NUM_BEHAVIOR_TOKENS * self.op_dim,
            hidden_dim=1024,
            vic_std_target=0.50,
            vic_cov_weight=0.005,
        )

    def encode_local_behavior(
        self, clip_rgb: torch.Tensor, clip_pad_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.local_encoder(clip_rgb, clip_pad_mask=clip_pad_mask)

    def predict_state_change_from_b(
        self, v0: torch.Tensor, b_t: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B = b_t.shape[0]
        z_flat = b_t.float().reshape(B, -1)
        z_in = self.lam_bottleneck(z_flat)
        return self.lam_predictor(v0, z_in)

    def compute_lam_loss(
        self,
        b_t: torch.Tensor,
        clip_rgb: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B = b_t.shape[0]
        tgts = compute_clip_state_change_targets(clip_rgb, clip_pad_mask, None)
        v0 = tgts["v0"]
        dv_tgt = tgts["delta_v_seg"]
        seg_valid = tgts["seg_valid"]
        w = seg_valid[:, :, None, None]
        denom = w.sum().clamp_min(1.0)

        pred_dv, _ = self.predict_state_change_from_b(v0, b_t)
        l_dv = ((pred_dv - dv_tgt).square() * w).sum() / (denom * 2.0 * 768.0)

        z_op = b_t[:, :, : self.op_dim].float()
        u_dyn = self.lam_dyn_proj(z_op.reshape(B, -1))
        pred_dv_bot, _ = self.lam_dyn_pred(v0, u_dyn)
        l_bot = ((pred_dv_bot - dv_tgt).square() * w).sum() / (denom * 2.0 * 768.0)
        l_vic, _, _ = compute_vicreg_loss(z_op, std_target=0.50, cov_weight=0.005)
        l_res_reg = 0.015 * b_t[:, :, self.op_dim :].float().square().mean()
        l_op_l2 = 0.003 * z_op.square().mean()
        total = l_dv + 0.65 * l_bot + 0.03 * l_vic + l_res_reg + l_op_l2
        return total, {
            "lam_dv": l_dv.detach(),
            "lam_bot": l_bot.detach(),
            "lam_vic": l_vic.detach(),
            "res_reg": l_res_reg.detach(),
        }


def run_pretrain_g2_noreuse_cyceq(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (run_dir / "last_ema.pt").is_file() and (run_dir / "metrics.json").is_file():
        print(f"[E22 Pretrain] Skipping already completed run: {run_dir}", flush=True)
        return

    seed_everything(args.seed)
    t0 = time.monotonic()
    bank = VideoMotionLocalBank(
        e5_cache_dir=args.e5_cache_dir,
        dense_cache_dir=args.dense_cache_dir,
        motion_cache_dir=args.motion_cache_dir,
        device=device,
        resident_on_device=bool(args.gpu_resident_cache),
        seed=args.seed,
        train_episode_fraction=1.0,
        subset_seed=args.seed,
    )
    print(
        f"[E22 Pretrain:{args.run_name}] ZERO-ACTION bank ready: "
        f"eps={len(bank.kept_train_episode_ids):,}, starts={bank.num_train_samples():,}, "
        f"device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}) "
        f"in {time.monotonic()-t0:.1f}s",
        flush=True,
    )

    cv_ckpt = Path(args.cv_geo_ckpt)
    if not cv_ckpt.is_file():
        raise FileNotFoundError(f"LinearCVCCA checkpoint not found: {cv_ckpt}")
    cv_pl = torch.load(cv_ckpt, map_location="cpu", weights_only=False)
    cv_geo_enc = LinearCVCCAEncoder(**cv_pl["config"]).to(device).eval()
    cv_geo_enc.load_state_dict(cv_pl["state_dict"], strict=True)
    for p in cv_geo_enc.parameters():
        p.requires_grad_(False)

    seed_everything(args.seed)
    model = NoReuseCycleEquivModel(op_dim=384).to(device)
    assert model.reuse_module is None, "NoReuse+CycleEquiv must have ZERO reuse_module!"

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.95, 0.999), weight_decay=args.weight_decay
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

    sampler = RichPairedBatchSampler(bank, within_ep_frac=0.5, seed=args.seed, include_actions=False)

    config: Dict[str, Any] = {
        "regime": "pure_video_only_pretraining_zero_actions_zero_task_meta",
        "uses_task_metadata": False,
        "action_supervision": False,
        "init_mode": "from_scratch_zero_action_init",
        "run_name": args.run_name,
        "variant": "g2_noreuse_cyceq",
        "cv_geo_ckpt": str(cv_ckpt),
        "lambda_vid": float(args.lambda_vid),
        "lambda_rel": float(args.lambda_rel),
        "lambda_reuse": 0.0,
        "use_reuse": False,
        "use_cycle": True,
        "use_equiv": True,
        "cycle_weight": 0.15,
        "equiv_weight": 0.35,
        "self_fdm_weight": 0.50,
        "rel_vic_weight": 0.03,
        "compact_manifold": True,
        "op_dim": 384,
        "num_train_episodes": len(bank.kept_train_episode_ids),
        "num_train_starts": bank.num_train_samples(),
        "batch_size": int(args.batch_size),
        "total_steps": total_steps,
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "rel_warmup_steps": int(args.rel_warmup_steps),
        "clip_grad_norm": float(args.clip_grad_norm),
        "ema_decay": float(args.ema_decay),
        "seed": int(args.seed),
        "encoder_params": sum(p.numel() for p in model.local_encoder.parameters()),
        "total_pretrain_params": sum(p.numel() for p in model.parameters()),
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[E22 Pretrain:{args.run_name}] Params: encoder={config['encoder_params']/1e6:.2f}M, "
        f"total={config['total_pretrain_params']/1e6:.2f}M | lambda_vid={args.lambda_vid}, "
        f"lambda_rel={args.lambda_rel} (self=0.5, cyc=0.15, eq=0.35, vic=0.03; reuse=0.0) | seed={args.seed}",
        flush=True,
    )

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type=device.type, enabled=False)
    )

    def _inf_batches() -> Iterator[Dict[str, Optional[torch.Tensor]]]:
        ep = 1
        while True:
            yield from sampler.iter_batches(ep, args.batch_size)
            ep += 1

    batch_iter = _inf_batches()
    step = 0
    best_dv_mse = float("inf")
    best_step = 0
    history: List[Dict[str, Any]] = []
    wt0 = time.monotonic()
    acc_lam = acc_vid = acc_rel = acc_tot = 0.0
    acc_n = 0

    while step < total_steps:
        model.train()
        batch = next(batch_iter)
        assert batch["actions_10d"] is None, "Action tensor leaked into Pure Video-Only Pretraining!"
        step += 1

        warm = (
            step / float(args.rel_warmup_steps)
            if (args.rel_warmup_steps > 0 and step <= args.rel_warmup_steps)
            else 1.0
        )
        cur_lvid = float(args.lambda_vid) * warm
        cur_lrel = float(args.lambda_rel) * warm

        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            b_t = model.encode_local_behavior(batch["clip_rgb"], batch["clip_pad_mask"])

        lam_loss, rel_stats = model.compute_lam_loss(b_t, batch["clip_rgb"], batch["clip_pad_mask"])

        # Exact same LinearCVCCA cross-view geometric supervision as G2 Full / G2-Min / G2-NoReuse
        vid_loss = b_t.new_zeros(())
        if cur_lvid > 0.0:
            with torch.no_grad():
                u_cv, agree = cv_geo_enc.encode_canonical(batch["clip_motion"], batch["clip_pad_mask"])
                pw = torch.sigmoid((agree - 0.15) / 0.20)
            z_op = b_t[:, :, : model.op_dim]
            vid_loss, vs = compute_weighted_displacement_loss(z_op, u_cv, pair_weights=pw)
            rel_stats.update({f"geo_{k}": v for k, v in vs.items()})

        # Exact Cycle + Equiv (+ self-FDM grounding + VICReg) with ZERO B->A Reuse!
        rel_loss = b_t.new_zeros(())
        if cur_lrel > 0.0:
            do_cyc = step > 500
            do_eq = step > 500
            z_op = b_t[:, :, : model.op_dim]
            rel_loss, rs = model.cycle_equiv_module.forward_loss(
                z_op,
                batch["clip_rgb"],
                batch["clip_pad_mask"],
                batch["ep_ids"],
                encoder_fn=model.encode_local_behavior if do_cyc else None,
                extract_pred_fn=(lambda b: b[:, :, : model.op_dim]),
                use_cycle=do_cyc,
                use_equiv=do_eq,
            )
            rel_stats.update(rs)

        total_loss = lam_loss + cur_lvid * vid_loss + cur_lrel * rel_loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(model.parameters())

        acc_lam += float(lam_loss.item())
        acc_vid += float(vid_loss.item())
        acc_rel += float(rel_loss.item())
        acc_tot += float(total_loss.item())
        acc_n += 1

        if (step % args.eval_every == 0) or (step == total_steps):
            dt = time.monotonic() - wt0
            ema.store(model.parameters())
            ema.copy_to(model.parameters())
            val_m = evaluate_e18_video_validation(model, bank, device)
            if val_m["val_dv_mse"] < best_dv_mse or best_step == 0:
                best_dv_mse = val_m["val_dv_mse"]
                best_step = step
                _save_snapshot(model, config, step, val_m, run_dir / "best.pt")
            if step == total_steps:
                _save_snapshot(model, config, step, val_m, run_dir / "last_ema.pt")
            ema.restore(model.parameters())

            rec = {
                "step": step,
                "train": {
                    "lam_loss": acc_lam / max(acc_n, 1),
                    "vid_loss": acc_vid / max(acc_n, 1),
                    "rel_cyceq_loss": acc_rel / max(acc_n, 1),
                    "reuse_loss": 0.0,
                    "total_loss": acc_tot / max(acc_n, 1),
                    "lr": float(lr_scheduler.get_last_lr()[0]),
                    "steps_per_sec": round(acc_n / max(dt, 1e-6), 2),
                    "rel_stats": {k: float(v.item()) for k, v in rel_stats.items()},
                },
                "val": val_m,
            }
            history.append(rec)
            atomic_write_json(
                {"config": config, "best_step": best_step, "best_dv_mse": best_dv_mse, "history": history},
                run_dir / "metrics.json",
            )
            print(
                f"[E22:{args.run_name} step {step:5d}/{total_steps}] "
                f"lam={rec['train']['lam_loss']:.4f} vid={rec['train']['vid_loss']:.4f} "
                f"cyceq={rec['train']['rel_cyceq_loss']:.4f} "
                f"(self={rec['train']['rel_stats'].get('fwd_self', 0.0):.4f} "
                f"cyc={rec['train']['rel_stats'].get('cycle_loss', 0.0):.4f} "
                f"eq={rec['train']['rel_stats'].get('equiv_loss', 0.0):.4f}) | "
                f"dv_r2={val_m['val_dv_r2']:.4f} erank(f/op/rs)="
                f"{val_m['erank_full']:.1f}/{val_m['erank_op']:.1f}/{val_m['erank_res']:.1f} | "
                f"{rec['train']['steps_per_sec']:.1f}it/s",
                flush=True,
            )
            wt0 = time.monotonic()
            acc_lam = acc_vid = acc_rel = acc_tot = 0.0
            acc_n = 0

    print(f"[E22:{args.run_name}] Done -> {run_dir / 'last_ema.pt'}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name", type=str, default="g2_noreuse_cyceq_s42")
    p.add_argument("--output-dir", type=Path, default=E22_ENCODERS_DIR / "g2_noreuse_cyceq_s42")
    p.add_argument("--lambda-vid", type=float, default=0.25)
    p.add_argument("--lambda-rel", type=float, default=0.25)
    p.add_argument("--rel-warmup-steps", type=int, default=500)
    p.add_argument("--cv-geo-ckpt", type=Path, default=CV_GEO_DIR / "cv_geo_cca.pt")
    p.add_argument("--e5-cache-dir", type=Path, default=E5_CACHE_DIR)
    p.add_argument("--dense-cache-dir", type=Path, default=DEFAULT_DENSE_CACHE_DIR)
    p.add_argument("--motion-cache-dir", type=Path, default=MOTION_CACHE_DIR)
    p.add_argument("--gpu-resident-cache", action="store_true")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--total-steps", type=int, default=32184)
    p.add_argument("--eval-every", type=int, default=4023)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-5)
    p.add_argument("--lr-warmup-proportion", type=float, default=0.05)
    p.add_argument("--clip-grad-norm", type=float, default=0.5)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_pretrain_g2_noreuse_cyceq(parse_args())
