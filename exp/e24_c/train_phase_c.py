"""E24-C Controlled Trainer — Mechanism Ablations for Behavior-Level Local Clip Augmentation.

Trains the E24-C conditions under IDENTICAL S_5% action budget (700 eps, 68,648 starts),
frozen G2 Full (`e19_g2`) policy backbone, X_Res_Vis + +768-param aug_key_emb,
32,178 optimization steps, and unified E21–E24 validation (`val_ddim_samples=1024`,
`val_seed=12345`, `seed=42`):
  - `B3_noreuse_retrieval`    : Retrieves Top-K local clips using frozen `G2-NoReuse`,
                               while Policy and tokens (`b_mem`, `b_aug`, `z_self`) stay `G2 Full`.
  - `B4_clip_visual_retrieval`: Retrieves Top-K local clips using raw 16-frame mean-pooled CLIP
                               features (`clip_16f_mean`), while Policy stays `G2 Full`.
  - `B5_temporal_shuffle`    : Uses B1's exact retrieved clips, randomly permuting the M valid
                               time slots of `b_aug` per sample (destroying slot alignment).
  - `B1_nometa_retrieval`    : G2 Full retrieval WITHOUT `task_id` or `layout_id` metadata filters
                               (excludes only self-episode `seg_ep != demo_ep`).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np
import torch

from e5.diffusion import EMAModel
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e7.train import get_cosine_schedule_with_min_ratio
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
from e24.phase_b_policy import E24PhaseBPolicy
from e24.phase_b_retrieval import E24_PHASE_B_TABLES_DIR
from e24.train_phase_b import (
    E24PhaseBTransferBank,
    _save_phase_b_checkpoint,
    evaluate_phase_b_validation,
)

from . import (
    ACTION_BUDGET_PCT,
    DEFAULT_SEED,
    E24_C_POLICIES_DIR,
    E24_C_TABLES_DIR,
    E24_TABLES_DIR,
)

PHASE_C_CONDITIONS: Dict[str, Dict[str, Any]] = {
    "B3_noreuse_retrieval": {
        "display_name": "B3 (E24-C): G2-NoReuse Retrieval + G2 Full Policy",
        "aug_mode": "noreuse_retrieval",
        "shuffle_aug_slots": False,
        "require_cross_meta": True,
        "donor_table": E24_TABLES_DIR / "s5_oracle_task_k8.pt",
        "clip_table": E24_C_TABLES_DIR / "b3_noreuse_top8.pt",
    },
    "B4_clip_visual_retrieval": {
        "display_name": "B4 (E24-C): CLIP-16f-Mean Visual Retrieval + G2 Full Policy",
        "aug_mode": "clip_16f_mean",
        "shuffle_aug_slots": False,
        "require_cross_meta": True,
        "donor_table": E24_TABLES_DIR / "s5_oracle_task_k8.pt",
        "clip_table": E24_C_TABLES_DIR / "b4_clip_16f_mean_top8.pt",
    },
    "B5_temporal_shuffle": {
        "display_name": "B5 (E24-C): B1 Local Clips with Randomly Shuffled Time Slots",
        "aug_mode": "temporal_shuffle",
        "shuffle_aug_slots": True,
        "require_cross_meta": True,
        "donor_table": E24_TABLES_DIR / "s5_oracle_task_k8.pt",
        "clip_table": E24_PHASE_B_TABLES_DIR / "b1_local_beh_aug_top8.pt",
    },
    "B1_nometa_retrieval": {
        "display_name": "B1-NoMeta (E24-C): G2 Full Retrieval without Task/Layout Metadata",
        "aug_mode": "local_beh_aug",
        "shuffle_aug_slots": False,
        "require_cross_meta": False,
        "donor_table": E24_TABLES_DIR / "s5_oracle_task_k8.pt",
        "clip_table": E24_C_TABLES_DIR / "b1_nometa_top8.pt",
    },
}


class E24CTransferBank(E24PhaseBTransferBank):
    """Extends E24PhaseBTransferBank to support NoMeta tables and B5 slot temporal shuffling."""

    def __init__(
        self,
        *,
        encoder: torch.nn.Module,
        donor_table_path: Path,
        clip_table_path: Path,
        device: torch.device,
        shuffle_aug_slots: bool = False,
        require_cross_meta: bool = True,
        self_ratio: float = DEFAULT_SELF_RATIO,
        seed: int = DEFAULT_SEED,
        use_bf16: bool = True,
    ):
        # Bypass strict_cross_* assertions in parent when loading NoMeta table
        from e24.data import E24PhaseATransferBank

        E24PhaseATransferBank.__init__(
            self,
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
        if require_cross_meta:
            assert clip_tbl["strict_cross_task"] is True
            assert clip_tbl["strict_cross_layout"] is True
        self.clip_table_key = str(clip_tbl["table_key"])
        self.local_top_k = int(clip_tbl["local_top_k"])
        self.shuffle_aug_slots = bool(shuffle_aug_slots)
        self._shuffle_rng_counter = 0

        total_mem_rows = int(self.mem_b.shape[0])
        aug_seg_lookup = np.zeros((total_mem_rows, self.local_top_k), dtype=np.int64)
        ep_seg_map: Dict[int, np.ndarray] = clip_tbl["ep_seg_map"]
        for ep, seg_arr in ep_seg_map.items():
            lo = int(self.mem_offsets_np[ep])
            ln = int(self.mem_lengths_np[ep])
            assert seg_arr.shape == (ln, self.local_top_k)
            aug_seg_lookup[lo : lo + ln] = seg_arr.astype(np.int64)
        self.aug_seg_lookup = torch.from_numpy(aug_seg_lookup).to(device)

    def _permute_valid_slots(self, b_aug: torch.Tensor, demo_eps: np.ndarray, rng: np.random.Generator) -> torch.Tensor:
        """Randomly permute the valid `0..ml-1` temporal slots of `b_aug` independently per sample."""
        out = b_aug.clone()
        d_lens = self.mem_lengths_np[demo_eps.astype(np.int64)]
        for i, ml_raw in enumerate(d_lens.tolist()):
            ml = int(ml_raw)
            if ml > 1:
                perm = torch.from_numpy(rng.permutation(ml)).to(device=b_aug.device, dtype=torch.long)
                out[i, :ml] = b_aug[i, perm]
        return out

    def _gather_batch_with_aug(
        self,
        q_eps: np.ndarray,
        q_frames: np.ndarray,
        demo_eps: np.ndarray,
        *,
        include_query_clip: bool,
        k_choice: Optional[np.ndarray] = None,
    ) -> Dict[str, torch.Tensor]:
        batch = super()._gather_batch_with_aug(
            q_eps, q_frames, demo_eps, include_query_clip=include_query_clip, k_choice=k_choice
        )
        if self.shuffle_aug_slots:
            self._shuffle_rng_counter += 1
            seed_val = 24555 + self._shuffle_rng_counter if k_choice is None else 2455500 + self._shuffle_rng_counter
            rng = np.random.default_rng([self.seed, seed_val])
            batch["b_aug"] = self._permute_valid_slots(batch["b_aug"], demo_eps, rng)
        return batch


def run_phase_c_training(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cond = PHASE_C_CONDITIONS[args.condition]
    out_dir = E24_C_POLICIES_DIR / args.condition / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (out_dir / "best.pt").is_file() and (out_dir / "last_ema.pt").is_file():
        print(f"[E24-C] Skipping completed run in {out_dir}", flush=True)
        return

    seed_everything(args.seed)
    t_start = time.monotonic()
    encoder = load_e22_frozen_encoder("e19_g2", device=device)
    assert encoder is not None
    assert sum(p.numel() for p in encoder.parameters() if p.requires_grad) == 0

    bank = E24CTransferBank(
        encoder=encoder,
        donor_table_path=cond["donor_table"],
        clip_table_path=cond["clip_table"],
        device=device,
        shuffle_aug_slots=bool(cond["shuffle_aug_slots"]),
        require_cross_meta=bool(cond["require_cross_meta"]),
        self_ratio=DEFAULT_SELF_RATIO,
        seed=args.seed,
        use_bf16=not args.no_bf16,
    )
    seed_everything(args.seed + 100)
    policy = E24PhaseBPolicy(
        z_mean=bank.z_mean,
        latent_std_s_c=bank.latent_std_s_c,
        action_normalizer=bank.action_normalizer,
        lambda_align=0.1,
        dropout=DEFAULT_DROPOUT,
    ).to(device)

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(
        f"[E24-C] cond={args.condition} ({cond['display_name']}) | "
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
        "experiment": "e24_c_mechanism_validation",
        "condition": args.condition,
        "display_name": cond["display_name"],
        "aug_mode": cond["aug_mode"],
        "shuffle_aug_slots": bool(cond["shuffle_aug_slots"]),
        "require_cross_meta": bool(cond["require_cross_meta"]),
        "uses_aux_clips": True,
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
    history = []
    win_loss = win_act = win_aln = win_cos = win_aug = 0.0
    win_steps = 0
    t_win = time.monotonic()

    policy.train()
    for global_step, pass_idx, batch in bank.iter_fixed_step_batches_with_aug(
        total_steps=total_steps, batch_size=DEFAULT_BATCH_SIZE, include_query_clip=True
    ):
        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            out = policy.compute_loss_with_aug(
                h_q=batch["h_q"],
                h_mem=batch["h_mem"],
                b_mem=batch["b_mem"],
                mem_pad_mask=batch["mem_pad_mask"],
                actions_10d=batch["actions_10d"],
                b_aug=batch["b_aug"],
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
        win_aug += float(out["aug_attn_mass"].item())

        if global_step % args.log_every == 0 or global_step == total_steps:
            print(
                f"[E24C:{args.condition}/s{args.seed} step {global_step}/{total_steps} (pass {pass_idx})] "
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
            bank._shuffle_rng_counter = 0
            val_metrics = evaluate_phase_b_validation(
                policy, encoder, bank, batch_size=256, ddim_max_samples=1024, val_seed=12345, use_bf16=not args.no_bf16
            )
            val_sec = time.monotonic() - t_val
            cross_mse = float(val_metrics["ddim"]["cross"]["action10_mse"])
            is_best = cross_mse < best_mse
            if is_best:
                best_mse = cross_mse
                best_step = global_step
                best_eval_idx = eval_idx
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
            if global_step == total_steps:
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
                f"[E24C Val:{args.condition}/s{args.seed} step {global_step}] cross_mse10={cross_mse:.5f} "
                f"(wrong={val_metrics['wrong_demo_ratio']:.2f}x, nodemo={val_metrics['no_demo_ratio']:.2f}x, "
                f"aug_w={val_aug_m:.3f}) {'*BEST*' if is_best else ''} ({train_sec:.0f}s)",
                flush=True,
            )
            win_loss = win_act = win_aln = win_cos = win_aug = 0.0
            win_steps = 0
            t_win = time.monotonic()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--condition", type=str, required=True, choices=list(PHASE_C_CONDITIONS.keys()))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--total-steps", type=int, default=FIXED_TOTAL_STEPS)
    p.add_argument("--log-every", type=int, default=1500)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_phase_c_training(parse_args())
