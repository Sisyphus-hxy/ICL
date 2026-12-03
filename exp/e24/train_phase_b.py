"""E24 Phase B Controlled Trainer — Behavior-Level Local 16-Frame Clip Augmentation.

Trains the three Phase B conditions under IDENTICAL S_5% action budget (700 eps, 68,648 starts),
frozen G2 Full (`e19_g2`) encoder, 32,178 optimization steps, and unified E21–E23 validation
(`val_ddim_samples=1024`, `val_seed=12345`, `seed=42`):
  - `B1_local_beh_aug`: Intact S5 Oracle-Task Demo + appended Top-8 (sampled per pass; Top-1 at val/test)
                        cross-layout, cross-task 16-frame local behavior clips from V100.
  - `B2_random_clip_aug`: Intact S5 Oracle-Task Demo + appended Random-8 cross-layout, cross-task
                          16-frame clips from V100 (same +768 params, same 2*M token count).
  - `B3_full_demo_replace_xtask`: Replaces S5 Demo with Top-8 cross-layout, cross-task complete V100 Demos
                                  (standard `X_Res_Vis`, no original Demo retained).
Baseline `B0_no_aug` is Phase A Condition `C_full_s5_k8` (exact same S5 Demo, zero extra clips).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

from e5.diffusion import EMAModel
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e7.train import get_cosine_schedule_with_min_ratio
from e21 import ACTION_DIM_10D, ACTION_HORIZON, ARCH_REGISTRY
from e21.policy import build_e21_policy
from e21.train import evaluate_offline_validation
from e22 import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_BETA1,
    DEFAULT_BETA2,
    DEFAULT_DROPOUT,
    DEFAULT_EMA_DECAY,
    DEFAULT_GRAD_CLIP,
    DEFAULT_LR,
    DEFAULT_MIN_LR,
    DEFAULT_SELF_RATIO,
    DEFAULT_WARMUP_STEPS,
    DEFAULT_WEIGHT_DECAY,
    E22_METHODS,
    FIXED_TOTAL_STEPS,
    VAL_EVERY_STEPS,
)
from e22.encoders import load_e22_frozen_encoder
from e22.train import _save_e22_checkpoint

from . import ACTION_BUDGET_PCT, DEFAULT_SEED, E24_TABLES_DIR
from .data import E24PhaseATransferBank
from .phase_b_policy import E24PhaseBPolicy
from .phase_b_retrieval import (
    E24_PHASE_B_POLICIES_DIR,
    E24_PHASE_B_TABLES_DIR,
    LOCAL_TOP_K,
)

PHASE_B_CONDITIONS: Dict[str, Dict[str, Any]] = {
    "B1_local_beh_aug": {
        "display_name": "B1: S5 Intact Demo + V100 Cross-Task/Layout Local Behavior Clips",
        "aug_mode": "local_beh_aug",
        "uses_aux_clips": True,
        "donor_table": E24_TABLES_DIR / "s5_oracle_task_k8.pt",
        "clip_table": E24_PHASE_B_TABLES_DIR / "b1_local_beh_aug_top8.pt",
    },
    "B2_random_clip_aug": {
        "display_name": "B2: S5 Intact Demo + V100 Random Cross-Task/Layout Clips",
        "aug_mode": "random_clip_aug",
        "uses_aux_clips": True,
        "donor_table": E24_TABLES_DIR / "s5_oracle_task_k8.pt",
        "clip_table": E24_PHASE_B_TABLES_DIR / "b2_random_clip_aug_k8.pt",
    },
    "B3_full_demo_replace_xtask": {
        "display_name": "B3: V100 Cross-Task/Layout Full Demo Replacement (No Intact Demo)",
        "aug_mode": "full_replace",
        "uses_aux_clips": False,
        "donor_table": E24_PHASE_B_TABLES_DIR / "b3_xtask_full_replace_k8.pt",
        "clip_table": None,
    },
}


class E24PhaseBTransferBank(E24PhaseATransferBank):
    """Extends E24PhaseATransferBank to attach auxiliary V100 local clip indices per Demo slot."""

    def __init__(
        self,
        *,
        encoder: torch.nn.Module,
        donor_table_path: Path,
        clip_table_path: Path,
        device: torch.device,
        self_ratio: float = DEFAULT_SELF_RATIO,
        seed: int = DEFAULT_SEED,
        use_bf16: bool = True,
    ):
        super().__init__(
            encoder=encoder,
            method_key="e19_g2",
            donor_table_path=donor_table_path,
            allow_diagnostic_oracle=True,
            device=device,
            self_ratio=self_ratio,
            seed=seed,
            use_bf16=use_bf16,
            cache_train_z_self=True,
        )
        clip_tbl = torch.load(clip_table_path, map_location="cpu", weights_only=False)
        assert clip_tbl["uses_u95_actions"] is False
        assert clip_tbl["uses_query_future_frames"] is False
        assert clip_tbl["strict_cross_task"] is True
        assert clip_tbl["strict_cross_layout"] is True
        self.clip_table_key = str(clip_tbl["table_key"])
        self.local_top_k = int(clip_tbl["local_top_k"])

        # Pack per-segment (N_total_mem_rows, K_loc) lookup table on GPU for O(1) batch gather
        total_mem_rows = int(self.mem_b.shape[0])
        aug_seg_lookup = np.zeros((total_mem_rows, self.local_top_k), dtype=np.int64)
        ep_seg_map: Dict[int, np.ndarray] = clip_tbl["ep_seg_map"]
        for ep, seg_arr in ep_seg_map.items():
            lo = int(self.mem_offsets_np[ep])
            ln = int(self.mem_lengths_np[ep])
            assert seg_arr.shape == (ln, self.local_top_k)
            aug_seg_lookup[lo : lo + ln] = seg_arr.astype(np.int64)
        self.aug_seg_lookup = torch.from_numpy(aug_seg_lookup).to(device)

    def _gather_batch_with_aug(
        self,
        q_eps: np.ndarray,
        q_frames: np.ndarray,
        demo_eps: np.ndarray,
        *,
        include_query_clip: bool,
        k_choice: Optional[np.ndarray] = None,
    ) -> Dict[str, torch.Tensor]:
        batch = self._gather_batch(q_eps, q_frames, demo_eps, include_query_clip=include_query_clip)
        B = len(q_eps)
        dev = self.device
        d_ep_t = torch.from_numpy(demo_eps.astype(np.int64)).to(dev, non_blocking=True)
        d_lens = self.mem_lengths[d_ep_t]
        d_offs = self.mem_offsets[d_ep_t]
        M_max = batch["h_mem"].shape[1]
        pos = torch.arange(M_max, device=dev, dtype=torch.long)[None, :]
        safe_pos = torch.minimum(pos, (d_lens - 1)[:, None])
        mem_idx = d_offs[:, None] + safe_pos  # (B, M_max)

        if k_choice is None:
            # Validation / eval: deterministic Top-1 (slot 0)
            aug_seg_idx = self.aug_seg_lookup[mem_idx, 0]  # (B, M_max)
        else:
            kc = torch.from_numpy(k_choice.astype(np.int64)).to(dev, non_blocking=True)  # (B,)
            aug_seg_idx = self.aug_seg_lookup[mem_idx, kc[:, None]]  # (B, M_max)

        b_aug = self.mem_b[aug_seg_idx].float()  # (B, M_max, 4, 768)
        b_aug = b_aug.masked_fill(batch["mem_pad_mask"][:, :, None, None], 0.0)
        batch["b_aug"] = b_aug
        return batch

    def iter_fixed_step_batches_with_aug(
        self,
        total_steps: int,
        batch_size: int,
        *,
        include_query_clip: bool = True,
    ) -> Iterator[Tuple[int, int, Dict[str, torch.Tensor]]]:
        use_cached_z = include_query_clip and (self.train_z_self is not None)
        step = 0
        pass_idx = 0
        while step < total_steps:
            pass_idx += 1
            order, demos, _ = self.sample_epoch_schedule(pass_idx)
            rng_k = np.random.default_rng([self.seed, pass_idx, 24888])
            n = len(order)
            k_choices = rng_k.integers(0, self.local_top_k, size=n)
            n_batches = n // batch_size
            for b in range(n_batches):
                lo = b * batch_size
                hi = lo + batch_size
                idx = order[lo:hi]
                batch = self._gather_batch_with_aug(
                    self.train_episodes[idx],
                    self.train_frames[idx],
                    demos[lo:hi],
                    include_query_clip=(include_query_clip and not use_cached_z),
                    k_choice=k_choices[lo:hi],
                )
                if use_cached_z:
                    assert self.train_z_self is not None
                    idx_t = torch.from_numpy(idx.astype(np.int64)).to(self.device, non_blocking=True)
                    batch["z_self"] = self.train_z_self[idx_t]
                step += 1
                yield step, pass_idx, batch
                if step >= total_steps:
                    return

    def iter_val_batches_with_aug(
        self,
        mode: str,
        batch_size: int,
        *,
        max_samples: Optional[int] = None,
        include_query_clip: bool = True,
    ) -> Iterator[Dict[str, torch.Tensor]]:
        valid_idx = np.flatnonzero(self.val_valid_cross_mask)
        if max_samples is not None:
            valid_idx = valid_idx[: min(int(max_samples), len(valid_idx))]
        if mode == "cross_a":
            demos = self.val_cross_a[valid_idx]
        elif mode == "self":
            demos = self.val_episodes[valid_idx]
        elif mode == "wrong_demo":
            demos = self.val_wrong_demos[valid_idx]
        else:
            raise ValueError(f"Unknown val mode={mode!r}")
        q_eps = self.val_episodes[valid_idx]
        q_frs = self.val_frames[valid_idx]
        for s in range(0, len(valid_idx), batch_size):
            e = min(s + batch_size, len(valid_idx))
            yield self._gather_batch_with_aug(
                q_eps[s:e], q_frs[s:e], demos[s:e], include_query_clip=include_query_clip, k_choice=None
            )


@torch.inference_mode()
def evaluate_phase_b_validation(
    policy: E24PhaseBPolicy,
    encoder: torch.nn.Module,
    bank: E24PhaseBTransferBank,
    *,
    batch_size: int = 256,
    ddim_max_samples: int = 1024,
    val_seed: int = 12345,
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """Exact mirror of `e21.train.evaluate_offline_validation` with auxiliary local clips + `aug_attn_mass`."""
    policy.eval()
    device = bank.device
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )
    n_val = min(int(ddim_max_samples), bank.num_val_cross_samples())
    gen = torch.Generator(device="cpu").manual_seed(val_seed)
    all_init_noise = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)
    all_diff_noise = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)
    all_diff_pertub = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)
    all_diff_t = torch.randint(0, policy.num_train_timesteps, (n_val,), generator=gen, dtype=torch.long)

    preds: Dict[str, List[np.ndarray]] = {"cross": [], "self": [], "wrong_demo": [], "no_demo": []}
    gts: List[np.ndarray] = []
    aln_cos_sum = 0.0
    aug_mass_sum = 0.0
    count = 0

    it_c = bank.iter_val_batches_with_aug("cross_a", batch_size, max_samples=n_val, include_query_clip=True)
    it_s = bank.iter_val_batches_with_aug("self", batch_size, max_samples=n_val, include_query_clip=False)
    it_w = bank.iter_val_batches_with_aug("wrong_demo", batch_size, max_samples=n_val, include_query_clip=False)

    cur = 0
    for bc, bs, bw in zip(it_c, it_s, it_w):
        B = len(bc["h_q"])
        z0 = all_init_noise[cur : cur + B].to(device, non_blocking=True)
        dn = all_diff_noise[cur : cur + B].to(device, non_blocking=True)
        dp = all_diff_pertub[cur : cur + B].to(device, non_blocking=True)
        dt = all_diff_t[cur : cur + B].to(device, non_blocking=True)
        cur += B

        with amp_ctx:
            z_self = encoder(bc["clip_rgb_q"], clip_pad_mask=bc["clip_pad_mask_q"])
            c_loss = policy.compute_loss_with_aug(
                h_q=bc["h_q"],
                h_mem=bc["h_mem"],
                b_mem=bc["b_mem"],
                mem_pad_mask=bc["mem_pad_mask"],
                actions_10d=bc["actions_10d"],
                b_aug=bc["b_aug"],
                z_self=z_self,
                noise=dn,
                pertub=dp,
                timesteps=dt,
            )
            out_c = policy.predict_action_with_aug(
                bc["h_q"], bc["h_mem"], bc["b_mem"], bc["mem_pad_mask"], bc["b_aug"], init_noise=z0
            )
            out_s = policy.predict_action_with_aug(
                bs["h_q"], bs["h_mem"], bs["b_mem"], bs["mem_pad_mask"], bs["b_aug"], init_noise=z0
            )
            out_w = policy.predict_action_with_aug(
                bw["h_q"], bw["h_mem"], bw["b_mem"], bw["mem_pad_mask"], bw["b_aug"], init_noise=z0
            )
            out_n = policy.predict_action_with_aug(
                bc["h_q"], bc["h_mem"], bc["b_mem"], bc["mem_pad_mask"], bc["b_aug"], init_noise=z0, no_demo=True
            )

        aln_cos_sum += float(c_loss["align_cos_sim"].item()) * B
        aug_mass_sum += float(out_c["aug_attn_mass"].mean().item()) * B
        count += B
        gts.append(bc["actions_10d"].float().cpu().numpy())
        preds["cross"].append(out_c["actions_10d"].float().cpu().numpy())
        preds["self"].append(out_s["actions_10d"].float().cpu().numpy())
        preds["wrong_demo"].append(out_w["actions_10d"].float().cpu().numpy())
        preds["no_demo"].append(out_n["actions_10d"].float().cpu().numpy())

    gt_arr = np.concatenate(gts, axis=0)
    ddim_metrics: Dict[str, Any] = {}
    for mk, plist in preds.items():
        pa = np.concatenate(plist, axis=0)
        mse10 = float(np.mean((pa - gt_arr) ** 2))
        grip_acc = float(np.mean((pa[..., -1] > 0.0) == (gt_arr[..., -1] > 0.0)))
        ddim_metrics[mk] = {"action10_mse": mse10, "grip_sign_acc": grip_acc}

    c_mse = ddim_metrics["cross"]["action10_mse"]
    return {
        "ddim": ddim_metrics,
        "wrong_demo_ratio": float(ddim_metrics["wrong_demo"]["action10_mse"] / max(c_mse, 1e-8)),
        "no_demo_ratio": float(ddim_metrics["no_demo"]["action10_mse"] / max(c_mse, 1e-8)),
        "losses": {
            "align_cos_sim": aln_cos_sum / max(count, 1),
            "aug_attn_mass": aug_mass_sum / max(count, 1),
        },
    }


def _save_phase_b_checkpoint(
    path: Path,
    *,
    policy: E24PhaseBPolicy,
    eval_idx: int,
    global_step: int,
    pass_idx: int,
    config: Dict[str, Any],
    latent_stats: Dict[str, Any],
    val_metrics: Dict[str, Any],
) -> None:
    payload: Dict[str, Any] = {
        "stage": "e24_phase_b_policy",
        "method_key": "e19_g2",
        "arch_key": "X_Res_Vis",
        "model_key": "e19_g2",
        "action_budget_pct": ACTION_BUDGET_PCT,
        "epoch": int(eval_idx),
        "pass_idx": int(pass_idx),
        "global_step": int(global_step),
        "z_mean": policy.z_mean.detach().cpu(),
        "latent_std_s_c": float(policy.latent_std_s_c.item()),
        "action_normalizer": {
            "scale": policy.action_normalizer.scale.detach().cpu(),
            "offset": policy.action_normalizer.offset.detach().cpu(),
        },
        "reader": {k: v.detach().cpu() for k, v in policy.reader.state_dict().items()},
        "spatial_adapter": {k: v.detach().cpu() for k, v in policy.spatial_adapter.state_dict().items()},
        "visual_skip_cond": {k: v.detach().cpu() for k, v in policy.visual_skip_cond.state_dict().items()},
        "action_decoder": {k: v.detach().cpu() for k, v in policy.action_decoder.state_dict().items()},
        "aug_key_emb": policy.aug_key_emb.detach().cpu(),
        "config": config,
        "latent_stats": latent_stats,
        "val_metrics": val_metrics,
    }
    atomic_torch_save(payload, path)


def run_phase_b_training(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cond = PHASE_B_CONDITIONS[args.condition]
    out_dir = E24_PHASE_B_POLICIES_DIR / args.condition / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (out_dir / "best.pt").is_file() and (out_dir / "last_ema.pt").is_file():
        print(f"[E24 PhaseB] Skipping completed run in {out_dir}", flush=True)
        return

    seed_everything(args.seed)
    t_start = time.monotonic()
    encoder = load_e22_frozen_encoder("e19_g2", device=device)
    assert encoder is not None
    assert sum(p.numel() for p in encoder.parameters() if p.requires_grad) == 0

    uses_aux = bool(cond["uses_aux_clips"])
    if uses_aux:
        bank = E24PhaseBTransferBank(
            encoder=encoder,
            donor_table_path=cond["donor_table"],
            clip_table_path=cond["clip_table"],
            device=device,
            self_ratio=DEFAULT_SELF_RATIO,
            seed=args.seed,
            use_bf16=not args.no_bf16,
        )
        seed_everything(args.seed + 100)
        policy: Any = E24PhaseBPolicy(
            z_mean=bank.z_mean,
            latent_std_s_c=bank.latent_std_s_c,
            action_normalizer=bank.action_normalizer,
            lambda_align=0.1,
            dropout=DEFAULT_DROPOUT,
        ).to(device)
    else:
        bank = E24PhaseATransferBank(
            encoder=encoder,
            method_key="e19_g2",
            donor_table_path=cond["donor_table"],
            allow_diagnostic_oracle=True,
            device=device,
            self_ratio=DEFAULT_SELF_RATIO,
            seed=args.seed,
            use_bf16=not args.no_bf16,
            cache_train_z_self=True,
        )
        seed_everything(args.seed + 100)
        policy = build_e21_policy(
            arch_key="X_Res_Vis",
            z_mean=bank.z_mean,
            latent_std_s_c=bank.latent_std_s_c,
            action_normalizer=bank.action_normalizer,
            lambda_align=0.1,
            dropout=DEFAULT_DROPOUT,
        ).to(device)

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(
        f"[E24 PhaseB] cond={args.condition} ({cond['display_name']}) | "
        f"trainable={n_trainable:,} steps={args.total_steps} device={torch.cuda.get_device_name(0)}",
        flush=True,
    )

    total_steps = int(args.total_steps)
    warmup_steps = min(DEFAULT_WARMUP_STEPS, max(1, total_steps // 10))
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=DEFAULT_LR,
        betas=(DEFAULT_BETA1, DEFAULT_BETA2),
        weight_decay=DEFAULT_WEIGHT_DECAY,
    )
    scheduler = get_cosine_schedule_with_min_ratio(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
        min_lr_ratio=DEFAULT_MIN_LR / DEFAULT_LR,
    )
    ema = EMAModel(trainable_params, decay=DEFAULT_EMA_DECAY, min_decay=0.0, update_after_step=0, foreach=True).to(device)

    config = {
        "experiment": "e24_phase_b_local_behavior_augmentation",
        "condition": args.condition,
        "display_name": cond["display_name"],
        "aug_mode": cond["aug_mode"],
        "uses_aux_clips": uses_aux,
        "method_key": "e19_g2",
        "arch_key": "X_Res_Vis",
        "encoder_ckpt": E22_METHODS["e19_g2"].encoder_ckpt,
        "policy_seed": int(args.seed),
        "uses_u95_actions": False,
        "uses_query_future_frames": False,
        "action_budget_pct": ACTION_BUDGET_PCT,
        "total_steps": total_steps,
        "val_every_steps": VAL_EVERY_STEPS,
        "val_ddim_samples": 1024,
        "val_seed": 12345,
        "batch_size": DEFAULT_BATCH_SIZE,
        "lambda_align": 0.1,
        "dropout": DEFAULT_DROPOUT,
        "trainable_params": int(n_trainable),
    }
    atomic_write_json(config, out_dir / "config.json")

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if (not args.no_bf16 and device.type == "cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )

    best_mse = float("inf")
    best_step = 0
    best_eval_idx = 0
    eval_idx = 0
    history: List[Dict[str, Any]] = []
    win_loss = win_act = win_aln = win_cos = win_aug = 0.0
    win_steps = 0
    t_win = time.monotonic()

    policy.train()
    batch_iter = (
        bank.iter_fixed_step_batches_with_aug(total_steps=total_steps, batch_size=DEFAULT_BATCH_SIZE, include_query_clip=True)
        if uses_aux
        else bank.iter_fixed_step_batches(total_steps=total_steps, batch_size=DEFAULT_BATCH_SIZE, include_query_clip=True)
    )
    for global_step, pass_idx, batch in batch_iter:
        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            if uses_aux:
                out = policy.compute_loss_with_aug(
                    h_q=batch["h_q"],
                    h_mem=batch["h_mem"],
                    b_mem=batch["b_mem"],
                    mem_pad_mask=batch["mem_pad_mask"],
                    actions_10d=batch["actions_10d"],
                    b_aug=batch["b_aug"],
                    z_self=batch["z_self"],
                )
            else:
                out = policy.compute_loss(
                    h_q=batch["h_q"],
                    h_mem=batch["h_mem"],
                    b_mem=batch["b_mem"],
                    mem_pad_mask=batch["mem_pad_mask"],
                    actions_10d=batch["actions_10d"],
                    z_self=batch["z_self"],
                )
            loss = out["loss"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, DEFAULT_GRAD_CLIP)
        optimizer.step()
        scheduler.step()
        ema.step(trainable_params)

        win_steps += 1
        win_loss += float(loss.item())
        win_act += float(out["action_loss"].item())
        win_aln += float(out["align_loss"].item())
        win_cos += float(out["align_cos_sim"].item())
        win_aug += float(out["aug_attn_mass"].item()) if "aug_attn_mass" in out else 0.0

        if global_step % args.log_every == 0 or global_step == total_steps:
            print(
                f"[E24B:{args.condition}/s{args.seed} step {global_step}/{total_steps} (pass {pass_idx})] "
                f"loss={win_loss/win_steps:.5f} act={win_act/win_steps:.5f} cos={win_cos/win_steps:.4f} "
                f"aug_w={win_aug/win_steps:.3f} lr={scheduler.get_last_lr()[0]:.2e} ({time.monotonic()-t_win:.1f}s)",
                flush=True,
            )

        need_val = (global_step % VAL_EVERY_STEPS == 0) or (global_step == total_steps)
        if need_val:
            eval_idx += 1
            train_sec = time.monotonic() - t_win
            t_val = time.monotonic()
            backup = [p.detach().clone() for p in trainable_params]
            ema.copy_to(trainable_params)
            if uses_aux:
                val_metrics = evaluate_phase_b_validation(
                    policy, encoder, bank, batch_size=256, ddim_max_samples=1024, val_seed=12345, use_bf16=not args.no_bf16
                )
            else:
                val_metrics = evaluate_offline_validation(
                    policy, encoder, bank, batch_size=256, ddim_max_samples=1024, val_seed=12345, use_bf16=not args.no_bf16
                )
            val_sec = time.monotonic() - t_val
            cross_mse = float(val_metrics["ddim"]["cross"]["action10_mse"])
            is_best = cross_mse < best_mse
            if is_best:
                best_mse = cross_mse
                best_step = global_step
                best_eval_idx = eval_idx
                if uses_aux:
                    _save_phase_b_checkpoint(
                        out_dir / "best.pt",
                        policy=policy,
                        eval_idx=eval_idx,
                        global_step=global_step,
                        pass_idx=pass_idx,
                        config=config,
                        latent_stats=bank.latent_stats,
                        val_metrics=val_metrics,
                    )
                else:
                    _save_e22_checkpoint(
                        out_dir / "best.pt",
                        method_key="e19_g2",
                        arch_key="X_Res_Vis",
                        action_budget_pct=ACTION_BUDGET_PCT,
                        policy=policy,
                        eval_idx=eval_idx,
                        global_step=global_step,
                        pass_idx=pass_idx,
                        config=config,
                        latent_stats=bank.latent_stats,
                        val_metrics=val_metrics,
                    )
            if global_step == total_steps:
                if uses_aux:
                    _save_phase_b_checkpoint(
                        out_dir / "last_ema.pt",
                        policy=policy,
                        eval_idx=eval_idx,
                        global_step=global_step,
                        pass_idx=pass_idx,
                        config=config,
                        latent_stats=bank.latent_stats,
                        val_metrics=val_metrics,
                    )
                else:
                    _save_e22_checkpoint(
                        out_dir / "last_ema.pt",
                        method_key="e19_g2",
                        arch_key="X_Res_Vis",
                        action_budget_pct=ACTION_BUDGET_PCT,
                        policy=policy,
                        eval_idx=eval_idx,
                        global_step=global_step,
                        pass_idx=pass_idx,
                        config=config,
                        latent_stats=bank.latent_stats,
                        val_metrics=val_metrics,
                    )
            for p, b in zip(trainable_params, backup):
                p.data.copy_(b)
            policy.train()

            history.append(
                {
                    "eval_idx": eval_idx,
                    "global_step": global_step,
                    "pass_idx": pass_idx,
                    "train_loss": win_loss / max(win_steps, 1),
                    "train_aug_attn_mass": win_aug / max(win_steps, 1),
                    "train_sec": round(train_sec, 1),
                    "val_sec": round(val_sec, 1),
                    "is_best": bool(is_best),
                    "val": val_metrics,
                }
            )
            atomic_write_json(
                {
                    "condition": args.condition,
                    "aug_mode": cond["aug_mode"],
                    "policy_seed": int(args.seed),
                    "best_eval_idx": best_eval_idx,
                    "best_step": best_step,
                    "best_val_cross_ddim_mse10": best_mse,
                    "total_elapsed_sec": round(time.monotonic() - t_start, 1),
                    "history": history,
                },
                out_dir / "metrics.json",
            )
            val_aug_m = float(val_metrics["losses"].get("aug_attn_mass", 0.0))
            print(
                f"[E24B Val:{args.condition}/s{args.seed} step {global_step}] cross_mse10={cross_mse:.5f} "
                f"(wrong={val_metrics['wrong_demo_ratio']:.2f}x, nodemo={val_metrics['no_demo_ratio']:.2f}x, "
                f"aug_w={val_aug_m:.3f}) {'*BEST*' if is_best else ''} ({train_sec:.0f}s)",
                flush=True,
            )
            win_loss = win_act = win_aln = win_cos = win_aug = 0.0
            win_steps = 0
            t_win = time.monotonic()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--condition", type=str, required=True, choices=list(PHASE_B_CONDITIONS.keys()))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--total-steps", type=int, default=FIXED_TOTAL_STEPS)
    p.add_argument("--log-every", type=int, default=1500)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_phase_b_training(parse_args())
