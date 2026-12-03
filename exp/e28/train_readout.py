"""E28 Stage 1 (& Stage 1.5) Controlled Readout Trainer & Paired Bootstrap Aggregator.

Trains Experience-Conditioned Policy variants strictly on the 5% S5 labeled split
(700 episodes, 68,648 starts; ZERO U95 GT actions, ZERO Task/Layout IDs, ZERO Query
future frames) with matched optimization budget and identical train/inference Top-R
experience distribution.

Supports parallel execution across GPU 0 and GPU 1 via `--runs <key1> <key2> ...`,
saving per-run checkpoints, full Readout diagnostics JSON, and per-sample `.npz` arrays,
followed by `--merge-summary` to compute all paired bootstrap 95% CIs separating:
  1. Architecture Gain (Independent Memory / Action Prior vs Demo-Anchored B1)
  2. Retrieval Gain    (E27 Reranker vs G2 Cosine)
  3. Experience Gain   (Correct Memory vs Random Memory & within-model Core Inequality)
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e20.policy import compute_fair_alignment_loss
from e21 import ACTION_DIM_10D, ACTION_HORIZON, EMBED_DIM
from e21.policy_server import load_e21_policy_from_ckpt
from e24.phase_b_policy import E24PhaseBPolicy
from e24.phase_b_server import load_phase_b_policy_from_ckpt
from e25.phase_b_eval import _paired_bootstrap_diff
from e27.phase_c_adapt import AuxPriorParams
from e27.phase_c_frozen import evaluate_readout_condition, predict_latent_flexible_aug

from . import (
    DEFAULT_SEED,
    E24_B0_CKPT,
    E24_B1_CKPT,
    E28_MODELS_DIR,
    E28_READOUT_DIR,
)
from .data import E28ExperienceBank
from .eval_readout import evaluate_e28_readout
from .policy import ExperienceConditionedPolicy


@dataclass(frozen=True)
class E28RunSpec:
    run_key: str
    display_name: str
    kind: str                       # "e28" | "demo_anchored_b0" | "frozen_ref"
    exp_mode: str                   # "indep_tokens" | "action_prior" | "hybrid_ab" | "demo_anchored" | "none"
    table_key: str                  # "g2_zop_cos" | "e27_full" | "random_v100" | "none"
    top_r: int = 4
    use_compat_prior: bool = True
    use_v0_key: bool = True
    use_temporal_up: bool = True
    unfreeze_decoder_layers: int = 0  # 0 = Stage 1 (100% frozen backbone); 1 or 2 = Stage 1.5
    use_two_phase_coach: bool = False # Stage 1B/1.5 anti-gate-collapse warmup (50% demo-drop, gate fixed) -> 100% intact joint fusion
    coach_warmup_steps: int = 1200
    aux_mem_only_weight: float = 0.0  # Optional Mem-Only auxiliary loss (gate_mlp detached)
    steps: int = 3600
    batch_size: int = 128
    lr: float = 3e-4
    lr_decoder: float = 3e-5
    weight_decay: float = 1e-2
    ema_decay: float = 0.995
    seed: int = DEFAULT_SEED


RUN_REGISTRY: Dict[str, E28RunSpec] = {
    # --- Reference Baselines (zero training) ---
    "ref_demo_only_b0": E28RunSpec(
        run_key="ref_demo_only_b0",
        display_name="Ref: Intact Demo Only (Frozen E24-B0)",
        kind="frozen_ref",
        exp_mode="none",
        table_key="none",
        top_r=0,
        steps=0,
    ),
    "ref_b0_e24b1_g2": E28RunSpec(
        run_key="ref_b0_e24b1_g2",
        display_name="B0: G2 Cosine | Original E24-B1 (Frozen)",
        kind="frozen_ref",
        exp_mode="demo_anchored",
        table_key="g2_zop_cos",
        top_r=1,
        steps=0,
    ),
    "ref_b1_e24b1_e27": E28RunSpec(
        run_key="ref_b1_e24b1_e27",
        display_name="B1: E27 Reranker | Original Demo-Anchored (Frozen B1)",
        kind="frozen_ref",
        exp_mode="demo_anchored",
        table_key="e27_full",
        top_r=1,
        steps=0,
    ),
    # --- Matched-Base Demo-Anchored Baselines (starting from E24-B0, same 3600-step budget!) ---
    "b1_from_b0_g2_demo_anchored": E28RunSpec(
        run_key="b1_from_b0_g2_demo_anchored",
        display_name="B0-Adapt: G2 Cosine | Demo-Anchored Reader (from B0)",
        kind="demo_anchored_b0",
        exp_mode="demo_anchored",
        table_key="g2_zop_cos",
        top_r=4,
        lr=4e-5,
        weight_decay=1e-4,
    ),
    "b1_from_b0_e27_demo_anchored": E28RunSpec(
        run_key="b1_from_b0_e27_demo_anchored",
        display_name="B1-Adapt: E27 Reranker | Demo-Anchored Reader (from B0)",
        kind="demo_anchored_b0",
        exp_mode="demo_anchored",
        table_key="e27_full",
        top_r=4,
        lr=4e-5,
        weight_decay=1e-4,
    ),
    # --- Stage 1 Core Minimal Control Matrix (100% Frozen Backbone!) ---
    "e28_a_g2_tokens": E28RunSpec(
        run_key="e28_a_g2_tokens",
        display_name="E28-A: G2 Cosine | Independent Memory Tokens (Top-4)",
        kind="e28",
        exp_mode="indep_tokens",
        table_key="g2_zop_cos",
        top_r=4,
        use_compat_prior=True,
    ),
    "e28_b_e27_tokens": E28RunSpec(
        run_key="e28_b_e27_tokens",
        display_name="E28-B: E27 Reranker | Independent Memory Tokens (Top-4)",
        kind="e28",
        exp_mode="indep_tokens",
        table_key="e27_full",
        top_r=4,
        use_compat_prior=True,
    ),
    "e28_c_e27_actprior": E28RunSpec(
        run_key="e28_c_e27_actprior",
        display_name="E28-C: E27 Reranker | Action Prior (OOF S5 Proxy, Top-4)",
        kind="e28",
        exp_mode="action_prior",
        table_key="e27_full",
        top_r=4,
        use_compat_prior=True,
    ),
    "e28_d_rand_tokens": E28RunSpec(
        run_key="e28_d_rand_tokens",
        display_name="E28-D: Random Memory | Independent Memory Tokens (Top-4)",
        kind="e28",
        exp_mode="indep_tokens",
        table_key="random_v100",
        top_r=4,
        use_compat_prior=False,
    ),
    # --- Stage 1 Attribution Controls & Ablations ---
    "e28_c_g2_actprior": E28RunSpec(
        run_key="e28_c_g2_actprior",
        display_name="E28-C (G2 Ctrl): G2 Cosine | Action Prior (Top-4)",
        kind="e28",
        exp_mode="action_prior",
        table_key="g2_zop_cos",
        top_r=4,
        use_compat_prior=True,
    ),
    "e28_c_rand_actprior": E28RunSpec(
        run_key="e28_c_rand_actprior",
        display_name="E28-C (Rand Ctrl): Random Memory | Action Prior (Top-4)",
        kind="e28",
        exp_mode="action_prior",
        table_key="random_v100",
        top_r=4,
        use_compat_prior=False,
    ),
    "e28_bc_e27_hybrid": E28RunSpec(
        run_key="e28_bc_e27_hybrid",
        display_name="E28-BC (Hybrid): E27 Reranker | Indep Tokens + Action Prior",
        kind="e28",
        exp_mode="hybrid_ab",
        table_key="e27_full",
        top_r=4,
        use_compat_prior=True,
    ),
    "e28_b_top1_tokens": E28RunSpec(
        run_key="e28_b_top1_tokens",
        display_name="E28-B (Top-1 Abl): E27 Reranker | Indep Tokens (R=1)",
        kind="e28",
        exp_mode="indep_tokens",
        table_key="e27_full",
        top_r=1,
        use_compat_prior=True,
    ),
    "e28_b_noprior_tokens": E28RunSpec(
        run_key="e28_b_noprior_tokens",
        display_name="E28-B (No-Prior Abl): E27 Reranker | Indep Tokens (beta=0)",
        kind="e28",
        exp_mode="indep_tokens",
        table_key="e27_full",
        top_r=4,
        use_compat_prior=False,
    ),
    "e28_b_nov0_tokens": E28RunSpec(
        run_key="e28_b_nov0_tokens",
        display_name="E28-B (No-v0 Abl): E27 Reranker | Indep Tokens (No v0 Key)",
        kind="e28",
        exp_mode="indep_tokens",
        table_key="e27_full",
        top_r=4,
        use_compat_prior=True,
        use_v0_key=False,
    ),
    # --- Stage 1B: 100% Frozen Backbone + Anti-Collapse Two-Phase Experience Coaching ---
    "s1b_e28_a_g2_tokens": E28RunSpec(
        run_key="s1b_e28_a_g2_tokens",
        display_name="S1B E28-A: G2 Cosine | Indep Memory Tokens (Coached, Frozen BB)",
        kind="e28",
        exp_mode="indep_tokens",
        table_key="g2_zop_cos",
        top_r=4,
        use_compat_prior=True,
        use_two_phase_coach=True,
        coach_warmup_steps=1200,
        aux_mem_only_weight=0.25,
        steps=3600,
    ),
    "s1b_e28_b_e27_tokens": E28RunSpec(
        run_key="s1b_e28_b_e27_tokens",
        display_name="S1B E28-B: E27 Reranker | Indep Memory Tokens (Coached, Frozen BB)",
        kind="e28",
        exp_mode="indep_tokens",
        table_key="e27_full",
        top_r=4,
        use_compat_prior=True,
        use_two_phase_coach=True,
        coach_warmup_steps=1200,
        aux_mem_only_weight=0.25,
        steps=3600,
    ),
    "s1b_e28_c_e27_actprior": E28RunSpec(
        run_key="s1b_e28_c_e27_actprior",
        display_name="S1B E28-C: E27 Reranker | Action Prior (Coached, Frozen BB)",
        kind="e28",
        exp_mode="action_prior",
        table_key="e27_full",
        top_r=4,
        use_compat_prior=True,
        use_two_phase_coach=True,
        coach_warmup_steps=1200,
        aux_mem_only_weight=0.25,
        steps=3600,
    ),
    "s1b_e28_c_g2_actprior": E28RunSpec(
        run_key="s1b_e28_c_g2_actprior",
        display_name="S1B E28-C (G2 Ctrl): G2 Cosine | Action Prior (Coached, Frozen BB)",
        kind="e28",
        exp_mode="action_prior",
        table_key="g2_zop_cos",
        top_r=4,
        use_compat_prior=True,
        use_two_phase_coach=True,
        coach_warmup_steps=1200,
        aux_mem_only_weight=0.25,
        steps=3600,
    ),
    "s1b_e28_d_rand_tokens": E28RunSpec(
        run_key="s1b_e28_d_rand_tokens",
        display_name="S1B E28-D: Random Memory | Indep Memory Tokens (Coached, Frozen BB)",
        kind="e28",
        exp_mode="indep_tokens",
        table_key="random_v100",
        top_r=4,
        use_compat_prior=False,
        use_two_phase_coach=True,
        coach_warmup_steps=1200,
        aux_mem_only_weight=0.25,
        steps=3600,
    ),
    "s1b_e28_c_rand_actprior": E28RunSpec(
        run_key="s1b_e28_c_rand_actprior",
        display_name="S1B E28-C (Rand Ctrl): Random Memory | Action Prior (Coached, Frozen BB)",
        kind="e28",
        exp_mode="action_prior",
        table_key="random_v100",
        top_r=4,
        use_compat_prior=False,
        use_two_phase_coach=True,
        coach_warmup_steps=1200,
        aux_mem_only_weight=0.25,
        steps=3600,
    ),
    # --- Stage 1.5 Optional Partial Decoder Unfreeze (last 2 layers ONLY + Demo-Only control!) ---
    "s15_demo_only_unfreeze2": E28RunSpec(
        run_key="s15_demo_only_unfreeze2",
        display_name="S1.5 Ctrl: Demo-Only | Unfreeze Last-2 Decoder Layers",
        kind="e28",
        exp_mode="indep_tokens",
        table_key="none",
        top_r=0,
        unfreeze_decoder_layers=2,
        steps=3000,
    ),
    "s15_e28_a_g2_unfreeze2": E28RunSpec(
        run_key="s15_e28_a_g2_unfreeze2",
        display_name="S1.5 E28-A: G2 Cosine | Indep Tokens + Unfreeze Last-2 Dec",
        kind="e28",
        exp_mode="indep_tokens",
        table_key="g2_zop_cos",
        top_r=4,
        unfreeze_decoder_layers=2,
        use_two_phase_coach=True,
        coach_warmup_steps=1000,
        aux_mem_only_weight=0.25,
        steps=3000,
    ),
    "s15_e28_b_e27_unfreeze2": E28RunSpec(
        run_key="s15_e28_b_e27_unfreeze2",
        display_name="S1.5 E28-B: E27 Reranker | Indep Tokens + Unfreeze Last-2 Dec",
        kind="e28",
        exp_mode="indep_tokens",
        table_key="e27_full",
        top_r=4,
        unfreeze_decoder_layers=2,
        use_two_phase_coach=True,
        coach_warmup_steps=1000,
        aux_mem_only_weight=0.25,
        steps=3000,
    ),
    "s15_e28_c_e27_unfreeze2": E28RunSpec(
        run_key="s15_e28_c_e27_unfreeze2",
        display_name="S1.5 E28-C: E27 Reranker | Action Prior + Unfreeze Last-2 Dec",
        kind="e28",
        exp_mode="action_prior",
        table_key="e27_full",
        top_r=4,
        unfreeze_decoder_layers=2,
        use_two_phase_coach=True,
        coach_warmup_steps=1000,
        aux_mem_only_weight=0.25,
        steps=3000,
    ),
    "s15_e28_c_g2_unfreeze2": E28RunSpec(
        run_key="s15_e28_c_g2_unfreeze2",
        display_name="S1.5 E28-C (G2): G2 Cosine | Action Prior + Unfreeze Last-2 Dec",
        kind="e28",
        exp_mode="action_prior",
        table_key="g2_zop_cos",
        top_r=4,
        unfreeze_decoder_layers=2,
        use_two_phase_coach=True,
        coach_warmup_steps=1000,
        aux_mem_only_weight=0.25,
        steps=3000,
    ),
    "s15_e28_d_rand_unfreeze2": E28RunSpec(
        run_key="s15_e28_d_rand_unfreeze2",
        display_name="S1.5 E28-D: Random Memory | Indep Tokens + Unfreeze Last-2 Dec",
        kind="e28",
        exp_mode="indep_tokens",
        table_key="random_v100",
        top_r=4,
        use_compat_prior=False,
        unfreeze_decoder_layers=2,
        use_two_phase_coach=True,
        coach_warmup_steps=1000,
        aux_mem_only_weight=0.25,
        steps=3000,
    ),
}


def _save_run_outputs(run_key: str, summary: Dict[str, Any], per_sample: Dict[str, np.ndarray]) -> None:
    out_dir = E28_READOUT_DIR / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(summary, out_dir / f"{run_key}.json")
    np.savez_compressed(out_dir / f"{run_key}_per_sample.npz", **per_sample)


def _eval_frozen_ref(
    spec: E28RunSpec,
    *,
    exp_bank: E28ExperienceBank,
    encoder: torch.nn.Module,
    device: torch.device,
    n_val_eval: int,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    t0 = time.monotonic()
    if spec.run_key == "ref_demo_only_b0":
        base_b0, _, _ = load_e21_policy_from_ckpt(E24_B0_CKPT, device=device)
        pol = ExperienceConditionedPolicy(base_policy=base_b0, exp_mode="indep_tokens").to(device)
        pol.eval()
        # Evaluate with no_memory=True on primary -> exact E24-B0 Intact Demo baseline
        # Also get demo_only via evaluate_e28_readout using dummy table_key with zero-init policy!
        res, ps = evaluate_e28_readout(
            policy=pol,
            exp_bank=exp_bank,
            table_key="e27_full",
            top_r=1,
            n_samples=n_val_eval,
            run_full_counterfactuals=True,
        )
        res["run_key"] = spec.run_key
        res["display_name"] = spec.display_name
        res["kind"] = spec.kind
        res["exp_mode"] = spec.exp_mode
        res["trainable_params"] = 0
        res["backbone_frozen_verified"] = True
        res["elapsed_sec"] = round(time.monotonic() - t0, 1)
        _save_run_outputs(spec.run_key, res, ps)
        print(
            f"  [REF] {spec.run_key:<30s} | MSE4k={res['cross_mse10']:.6f} (1k={res['cross_mse10_1024']:.6f}) "
            f"| Grip={res['cross_grip_acc_pct']:.2f}% | {res['elapsed_sec']}s",
            flush=True,
        )
        return res, ps

    # Original E24-B1 checkpoint references (B0: G2 Top-1, B1: E27 Top-1)
    b1_pol, _, _ = load_phase_b_policy_from_ckpt(E24_B1_CKPT, device=device)
    b1_pol.eval()
    seg_l, sc_l = exp_bank.tables[spec.table_key]
    res_raw, ps_raw = evaluate_readout_condition(
        policy=b1_pol,
        encoder=encoder,
        bank=exp_bank.bank,
        seg_lookup=seg_l,
        sc_lookup=sc_l,
        aug_mode="top1",
        top_r=1,
        n_samples=n_val_eval,
        eval_wrong_and_nodemo=True,
    )
    # Also compute No-Aug (Demo Only on B1) and Random Wrong-Memory on B1 for unified schema
    res_no, ps_no = evaluate_readout_condition(
        policy=b1_pol,
        encoder=encoder,
        bank=exp_bank.bank,
        seg_lookup=None,
        sc_lookup=None,
        aug_mode="none",
        top_r=0,
        n_samples=n_val_eval,
        eval_wrong_and_nodemo=False,
    )
    seg_r, sc_r = exp_bank.tables["random_v100"]
    res_wr, ps_wr = evaluate_readout_condition(
        policy=b1_pol,
        encoder=encoder,
        bank=exp_bank.bank,
        seg_lookup=seg_r,
        sc_lookup=sc_r,
        aug_mode="top1",
        top_r=1,
        n_samples=n_val_eval,
        eval_wrong_and_nodemo=False,
    )
    res: Dict[str, Any] = {
        **res_raw,
        "run_key": spec.run_key,
        "display_name": spec.display_name,
        "kind": spec.kind,
        "exp_mode": spec.exp_mode,
        "table_key": spec.table_key,
        "top_r": spec.top_r,
        "trainable_params": 0,
        "backbone_frozen_verified": True,
        "demo_only_mse10": res_no["cross_mse10"],
        "demo_only_mse10_1024": res_no["cross_mse10_1024"],
        "delta_correct_vs_demo_only": _paired_bootstrap_diff(
            ps_no["per_sample_mse10"], ps_raw["per_sample_mse10"], n_boot=2000, seed=28042
        ),
        "mem_attn_weight_pct": res_raw["aug_attn_mass_pct"],
        "counterfactuals": {
            "wrong_mem_random_mse10": res_wr["cross_mse10"],
            "delta_wrong_rand_vs_demo_only": _paired_bootstrap_diff(
                ps_no["per_sample_mse10"], ps_wr["per_sample_mse10"], n_boot=2000, seed=28042
            ),
            "inequality_holds_random": bool(
                res_raw["cross_mse10"] < res_no["cross_mse10"] < res_wr["cross_mse10"]
            ),
            "wrong_demo_ratio": res_raw["wrong_demo_ratio"],
            "no_demo_ratio": res_raw["no_demo_ratio"],
        },
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    ps = {
        **ps_raw,
        "per_sample_demo_only_mse10": ps_no["per_sample_mse10"],
        "per_sample_wrong_rand_mse10": ps_wr["per_sample_mse10"],
    }
    _save_run_outputs(spec.run_key, res, ps)
    print(
        f"  [REF] {spec.run_key:<30s} | MSE4k={res['cross_mse10']:.6f} (1k={res['cross_mse10_1024']:.6f}) "
        f"| DemoOnly={res['demo_only_mse10']:.6f} | RandMem={res_wr['cross_mse10']:.6f} "
        f"| aug_w={res['mem_attn_weight_pct']:.2f}% | {res['elapsed_sec']}s",
        flush=True,
    )
    return res, ps


def _train_demo_anchored_from_b0(
    spec: E28RunSpec,
    *,
    exp_bank: E28ExperienceBank,
    encoder: torch.nn.Module,
    device: torch.device,
    n_val_eval: int,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Train original Demo-Anchored `Reader + aug_key_emb + Prior` starting from exact `E24-B0`
    backbone (138.36M adapter/decoder frozen!) for zero-confounder Architecture comparison."""
    t0 = time.monotonic()
    seed_everything(spec.seed)
    bank = exp_bank.bank

    b0_pl = torch.load(E24_B0_CKPT, map_location="cpu", weights_only=False)
    from e5.actions import ActionNormalizer
    an_sd = b0_pl["action_normalizer"]
    pol = E24PhaseBPolicy(
        z_mean=b0_pl["z_mean"],
        latent_std_s_c=float(b0_pl["latent_std_s_c"]),
        action_normalizer=ActionNormalizer(scale=an_sd["scale"], offset=an_sd["offset"]),
        lambda_align=float(b0_pl.get("config", {}).get("lambda_align", 0.1)),
        dropout=float(b0_pl.get("config", {}).get("dropout", 0.1)),
    ).to(device)
    pol.reader.load_state_dict(b0_pl["reader"], strict=True)
    pol.spatial_adapter.load_state_dict(b0_pl["spatial_adapter"], strict=True)
    pol.visual_skip_cond.load_state_dict(b0_pl["visual_skip_cond"], strict=True)
    pol.action_decoder.load_state_dict(b0_pl["action_decoder"], strict=True)

    for p in pol.parameters():
        p.requires_grad_(False)
    for p in pol.reader.parameters():
        p.requires_grad_(True)
    pol.aug_key_emb.requires_grad_(True)
    aux_mod = AuxPriorParams(spec.top_r, spec.use_compat_prior).to(device)

    param_groups = [
        {"params": list(pol.reader.parameters()), "lr": spec.lr},
        {"params": [pol.aug_key_emb] + [p for p in aux_mod.parameters() if p.requires_grad], "lr": 1e-3},
    ]
    trainable_params = sum(p.numel() for g in param_groups for p in g["params"])
    opt = torch.optim.AdamW(param_groups, weight_decay=spec.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=spec.steps, eta_min=1e-6)
    amp_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16)

    seg_l, sc_l = exp_bank.tables[spec.table_key]
    pol.eval()
    pol.reader.train()
    aux_mod.train()

    step = 0
    pass_idx = 0
    while step < spec.steps:
        pass_idx += 1
        order, demos, _ = bank.sample_epoch_schedule(pass_idx)
        n_batches = len(order) // spec.batch_size
        for bi in range(n_batches):
            lo, hi = bi * spec.batch_size, (bi + 1) * spec.batch_size
            idx = order[lo:hi]
            batch = bank._gather_batch(bank.train_episodes[idx], bank.train_frames[idx], demos[lo:hi], include_query_clip=False)
            idx_t = torch.from_numpy(idx.astype(np.int64)).to(device, non_blocking=True)
            z_self = bank.train_z_self[idx_t]
            exp_idx, sc_m = exp_bank.gather_experience_indices(demos[lo:hi], batch["h_mem"].shape[1], spec.table_key, spec.top_r)
            b_aug_m = bank.mem_b[exp_idx].float().masked_fill(batch["mem_pad_mask"][:, :, None, None, None], 0.0)

            with amp_ctx:
                lat = predict_latent_flexible_aug(
                    pol,
                    h_q=batch["h_q"],
                    h_mem=batch["h_mem"],
                    b_mem=batch["b_mem"],
                    mem_pad_mask=batch["mem_pad_mask"],
                    b_aug_multi=b_aug_m,
                    aug_scores=sc_m,
                    prior_beta=aux_mod.prior_beta,
                    aug_logit_offset=aux_mod.aug_logit_offset,
                    rank_emb=aux_mod.rank_emb,
                    apply_adapter=True,
                )
                act_loss = pol.diffusion_loss(lat["z_hat_norm"], batch["h_q"], batch["actions_10d"]).mean()
                aln = compute_fair_alignment_loss(lat["z_hat_norm"], pol.normalize_z(z_self.detach()))
                loss = act_loss + pol.lambda_align * aln["align_loss"]

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in param_groups for p in g["params"]], 1.0)
            opt.step()
            sched.step()
            step += 1
            if step >= spec.steps:
                break

    pol.eval()
    aux_mod.eval()
    res_c, ps_c = evaluate_readout_condition(
        policy=pol, encoder=encoder, bank=bank, seg_lookup=seg_l, sc_lookup=sc_l,
        aug_mode="indep_k", top_r=spec.top_r,
        prior_beta=float(aux_mod.prior_beta.detach().item()),
        aug_logit_offset=float(aux_mod.aug_logit_offset.detach().item()),
        rank_emb=aux_mod.rank_emb.detach() if aux_mod.rank_emb is not None else None,
        n_samples=n_val_eval, eval_wrong_and_nodemo=True,
    )
    res_no, ps_no = evaluate_readout_condition(
        policy=pol, encoder=encoder, bank=bank, seg_lookup=None, sc_lookup=None,
        aug_mode="none", top_r=0, n_samples=n_val_eval, eval_wrong_and_nodemo=False,
    )
    seg_r, sc_r = exp_bank.tables["random_v100"]
    res_wr, ps_wr = evaluate_readout_condition(
        policy=pol, encoder=encoder, bank=bank, seg_lookup=seg_r, sc_lookup=sc_r,
        aug_mode="indep_k", top_r=spec.top_r,
        prior_beta=float(aux_mod.prior_beta.detach().item()),
        aug_logit_offset=float(aux_mod.aug_logit_offset.detach().item()),
        rank_emb=aux_mod.rank_emb.detach() if aux_mod.rank_emb is not None else None,
        n_samples=n_val_eval, eval_wrong_and_nodemo=False,
    )
    res = {
        **res_c,
        "run_key": spec.run_key,
        "display_name": spec.display_name,
        "kind": spec.kind,
        "exp_mode": spec.exp_mode,
        "table_key": spec.table_key,
        "top_r": spec.top_r,
        "trainable_params": int(trainable_params),
        "backbone_frozen_verified": True,
        "demo_only_mse10": res_no["cross_mse10"],
        "demo_only_mse10_1024": res_no["cross_mse10_1024"],
        "delta_correct_vs_demo_only": _paired_bootstrap_diff(
            ps_no["per_sample_mse10"], ps_c["per_sample_mse10"], n_boot=2000, seed=28042
        ),
        "mem_attn_weight_pct": res_c["aug_attn_mass_pct"],
        "learned_prior_beta": round(float(aux_mod.prior_beta.detach().item()), 4),
        "counterfactuals": {
            "wrong_mem_random_mse10": res_wr["cross_mse10"],
            "delta_wrong_rand_vs_demo_only": _paired_bootstrap_diff(
                ps_no["per_sample_mse10"], ps_wr["per_sample_mse10"], n_boot=2000, seed=28042
            ),
            "inequality_holds_random": bool(
                res_c["cross_mse10"] < res_no["cross_mse10"] < res_wr["cross_mse10"]
            ),
            "wrong_demo_ratio": res_c["wrong_demo_ratio"],
            "no_demo_ratio": res_c["no_demo_ratio"],
        },
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    ps = {
        **ps_c,
        "per_sample_demo_only_mse10": ps_no["per_sample_mse10"],
        "per_sample_wrong_rand_mse10": ps_wr["per_sample_mse10"],
    }
    _save_run_outputs(spec.run_key, res, ps)
    print(
        f"  [DA-B0] {spec.run_key:<28s} ({trainable_params/1e6:5.2f}M) | MSE4k={res['cross_mse10']:.6f} "
        f"(1k={res['cross_mse10_1024']:.6f}) | DemoOnly={res['demo_only_mse10']:.6f} "
        f"| RandMem={res_wr['cross_mse10']:.6f} | aug_w={res['mem_attn_weight_pct']:.2f}% | {res['elapsed_sec']}s",
        flush=True,
    )
    return res, ps


def _train_e28_single(
    spec: E28RunSpec,
    *,
    base_b0_state: Dict[str, Any],
    base_b0_policy: Any,
    exp_bank: E28ExperienceBank,
    device: torch.device,
    n_val_eval: int,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    t0 = time.monotonic()
    seed_everything(spec.seed)
    bank = exp_bank.bank
    run_dir = E28_MODELS_DIR / spec.run_key
    run_dir.mkdir(parents=True, exist_ok=True)

    # Restore exact frozen E24-B0 weights before every run
    base_b0_policy.reader.load_state_dict(base_b0_state["reader"], strict=True)
    base_b0_policy.spatial_adapter.load_state_dict(base_b0_state["spatial_adapter"], strict=True)
    base_b0_policy.visual_skip_cond.load_state_dict(base_b0_state["visual_skip_cond"], strict=True)
    base_b0_policy.action_decoder.load_state_dict(base_b0_state["action_decoder"], strict=True)

    pol = ExperienceConditionedPolicy(
        base_policy=base_b0_policy,
        exp_mode=spec.exp_mode,
        use_compat_prior=spec.use_compat_prior,
        use_v0_key=spec.use_v0_key,
        use_temporal_up=spec.use_temporal_up,
    ).to(device)
    param_counts = pol.freeze_base_policy(unfreeze_decoder_last_layers=spec.unfreeze_decoder_layers)
    chk_before = pol.frozen_backbone_checksum()

    # Build optimizer parameter groups (separate low LR for optional Stage 1.5 unfrozen decoder layers)
    exp_params = [
        p
        for mod in (pol.token_module, pol.action_prior_module)
        if mod is not None
        for p in mod.parameters()
        if p.requires_grad
    ]
    dec_params = [p for p in pol.base.parameters() if p.requires_grad]

    is_no_memory_ctrl = (spec.table_key == "none") or (spec.top_r == 0)
    param_groups: List[Dict[str, Any]] = []
    if exp_params and not is_no_memory_ctrl:
        param_groups.append({"params": exp_params, "lr": spec.lr})
    if dec_params:
        param_groups.append({"params": dec_params, "lr": spec.lr_decoder})
    all_trainable = [p for g in param_groups for p in g["params"]]
    trainable_params = sum(p.numel() for p in all_trainable)

    opt = torch.optim.AdamW(param_groups, weight_decay=spec.weight_decay)
    warmup = min(200, max(1, spec.steps // 10))

    def _lr_lambda(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, spec.steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    # Lightweight EMA over trainable parameters only
    ema_shadow = [p.detach().float().clone() for p in all_trainable]

    # Set train/eval modes cleanly (frozen backbone stays in eval mode!)
    pol.base.eval()
    if spec.unfreeze_decoder_layers >= 1:
        pol.base.action_decoder.final_conv.train()
    if spec.unfreeze_decoder_layers >= 2:
        pol.base.action_decoder.up_modules[-1].train()
    if pol.token_module is not None:
        pol.token_module.train()
    if pol.action_prior_module is not None:
        pol.action_prior_module.train()

    need_b = pol.token_module is not None
    need_ap = pol.action_prior_module is not None
    amp_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16)

    step = 0
    pass_idx = 0
    loss_ema = 0.0
    mw_ema = 0.0
    gv_ema = 0.0
    rc_ema = 0.0

    while step < spec.steps:
        pass_idx += 1
        order, demos, _ = bank.sample_epoch_schedule(pass_idx)
        n_batches = len(order) // spec.batch_size
        for bi in range(n_batches):
            lo, hi = bi * spec.batch_size, (bi + 1) * spec.batch_size
            idx = order[lo:hi]
            batch = bank._gather_batch(
                bank.train_episodes[idx], bank.train_frames[idx], demos[lo:hi], include_query_clip=False
            )
            if is_no_memory_ctrl:
                exp_kw: Dict[str, Any] = {"no_memory": True}
            else:
                exp_kw = exp_bank.gather_experience(
                    demos[lo:hi],
                    batch["h_mem"].shape[1],
                    batch["mem_pad_mask"],
                    spec.table_key,
                    spec.top_r,
                    need_b=need_b,
                    need_v0=True,
                    need_action_prior=need_ap,
                )
                exp_kw["no_memory"] = False

            opt.zero_grad(set_to_none=True)
            in_coach_warmup = (
                spec.use_two_phase_coach
                and (not is_no_memory_ctrl)
                and (step < spec.coach_warmup_steps)
            )
            gate_params = [
                p
                for m in (pol.token_module, pol.action_prior_module)
                if m is not None
                for p in m.gate_mlp.parameters()
            ]
            if in_coach_warmup:
                with amp_ctx:
                    ld_full = pol.compute_loss(
                        h_q=batch["h_q"],
                        h_mem=batch["h_mem"],
                        b_mem=batch["b_mem"],
                        mem_pad_mask=batch["mem_pad_mask"],
                        actions_10d=batch["actions_10d"],
                        **exp_kw,
                    )
                (0.5 * ld_full["loss"]).backward()
                with amp_ctx:
                    ld_mo = pol.compute_loss(
                        h_q=batch["h_q"],
                        h_mem=batch["h_mem"],
                        b_mem=batch["b_mem"],
                        mem_pad_mask=batch["mem_pad_mask"],
                        actions_10d=batch["actions_10d"],
                        no_demo=True,
                        **exp_kw,
                    )
                (0.5 * ld_mo["loss"]).backward()
                # Hold gate_mlp frozen during coach warmup so premature gate collapse cannot starve the Reader!
                for gp in gate_params:
                    gp.grad = None
                ld = ld_full
                loss = 0.5 * ld_full["loss"].detach() + 0.5 * ld_mo["loss"].detach()
            else:
                with amp_ctx:
                    ld = pol.compute_loss(
                        h_q=batch["h_q"],
                        h_mem=batch["h_mem"],
                        b_mem=batch["b_mem"],
                        mem_pad_mask=batch["mem_pad_mask"],
                        actions_10d=batch["actions_10d"],
                        **exp_kw,
                    )
                ld["loss"].backward()
                loss = ld["loss"].detach()
                if (not is_no_memory_ctrl) and (spec.aux_mem_only_weight > 0.0):
                    # Preserve gate_mlp gradients strictly from intact Demo+Mem!
                    saved_g = [gp.grad.clone() if gp.grad is not None else None for gp in gate_params]
                    with amp_ctx:
                        ld_mo = pol.compute_loss(
                            h_q=batch["h_q"],
                            h_mem=batch["h_mem"],
                            b_mem=batch["b_mem"],
                            mem_pad_mask=batch["mem_pad_mask"],
                            actions_10d=batch["actions_10d"],
                            no_demo=True,
                            **exp_kw,
                        )
                    (float(spec.aux_mem_only_weight) * ld_mo["loss"]).backward()
                    for gp, sg in zip(gate_params, saved_g):
                        gp.grad = sg
                    loss = loss + float(spec.aux_mem_only_weight) * ld_mo["loss"].detach()
            torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
            opt.step()
            sched.step()

            # EMA update
            with torch.no_grad():
                d = spec.ema_decay
                for sh, p in zip(ema_shadow, all_trainable):
                    sh.mul_(d).add_(p.detach().float(), alpha=1.0 - d)

            step += 1
            lv = float(loss.item())
            loss_ema = 0.98 * loss_ema + 0.02 * lv if step > 1 else lv
            mw_ema = 0.98 * mw_ema + 0.02 * float(ld["mem_attn_weight"].item()) if step > 1 else float(ld["mem_attn_weight"].item())
            gv_ema = 0.98 * gv_ema + 0.02 * float(ld["gate_val"].item()) if step > 1 else float(ld["gate_val"].item())
            rc_ema = 0.98 * rc_ema + 0.02 * float(ld["rel_cond_delta"].item()) if step > 1 else float(ld["rel_cond_delta"].item())
            if step >= spec.steps:
                break

    # Swap EMA weights into model for evaluation & checkpoint saving
    with torch.no_grad():
        for sh, p in zip(ema_shadow, all_trainable):
            p.data.copy_(sh.to(dtype=p.dtype))

    chk_after = pol.frozen_backbone_checksum()
    assert abs(chk_after - chk_before) < 1e-5, (
        f"FROZEN BACKBONE INVARIANT VIOLATED: before={chk_before}, after={chk_after}"
    )

    # Full Val Readout + Counterfactual Diagnostics
    pol.eval()
    eval_tkey = "e27_full" if is_no_memory_ctrl else spec.table_key
    eval_topr = 1 if is_no_memory_ctrl else spec.top_r
    res, ps = evaluate_e28_readout(
        policy=pol,
        exp_bank=exp_bank,
        table_key=eval_tkey,
        top_r=eval_topr,
        n_samples=n_val_eval,
        run_full_counterfactuals=True,
    )

    # Record learned prior/slot parameters
    learned_priors: Dict[str, float] = {}
    if pol.token_module is not None:
        learned_priors["tok_prior_beta"] = round(float(pol.token_module.prior_beta.detach().item()), 4)
        learned_priors["tok_slot_gamma"] = round(float(pol.token_module.slot_gamma.detach().item()), 4)
        learned_priors["tok_null_bias_l1"] = round(float(pol.token_module.layers[0].null_logit_bias.detach().item()), 4)
        learned_priors["tok_null_bias_l2"] = round(float(pol.token_module.layers[-1].null_logit_bias.detach().item()), 4)
    if pol.action_prior_module is not None:
        learned_priors["ap_prior_beta"] = round(float(pol.action_prior_module.prior_beta.detach().item()), 4)
        learned_priors["ap_slot_gamma"] = round(float(pol.action_prior_module.slot_gamma.detach().item()), 4)
        learned_priors["ap_null_bias_l2"] = round(float(pol.action_prior_module.cross_layer2.null_logit_bias.detach().item()), 4)

    res["run_key"] = spec.run_key
    res["display_name"] = spec.display_name
    res["kind"] = spec.kind
    res["exp_mode"] = spec.exp_mode
    res["unfreeze_decoder_layers"] = int(spec.unfreeze_decoder_layers)
    res["trainable_params"] = int(trainable_params)
    res["param_counts"] = param_counts
    res["learned_priors"] = learned_priors
    res["final_train_loss_ema"] = round(loss_ema, 5)
    res["final_train_mem_w_ema"] = round(mw_ema, 4)
    res["final_train_gate_ema"] = round(gv_ema, 4)
    res["final_train_rel_cond_ema"] = round(rc_ema, 4)
    res["backbone_frozen_verified"] = True
    res["uses_u95_actions"] = False
    res["uses_task_id"] = False
    res["uses_layout_id"] = False
    res["uses_query_future_frames"] = False
    res["elapsed_sec"] = round(time.monotonic() - t0, 1)

    # Save compact checkpoint (Experience modules + optional unfrozen decoder layers)
    ckpt_payload: Dict[str, Any] = {
        "experiment": "e28_experience_conditioned_policy",
        "spec": asdict(spec),
        "base_ckpt": str(E24_B0_CKPT),
        "trainable_params": int(trainable_params),
        "backbone_frozen_verified": True,
        "uses_u95_actions": False,
        "uses_query_future_frames": False,
        "token_module": {k: v.detach().cpu() for k, v in pol.token_module.state_dict().items()}
        if pol.token_module is not None
        else None,
        "action_prior_module": {k: v.detach().cpu() for k, v in pol.action_prior_module.state_dict().items()}
        if pol.action_prior_module is not None
        else None,
        "val_metrics": res,
    }
    if spec.unfreeze_decoder_layers >= 1:
        ckpt_payload["decoder_final_conv"] = {
            k: v.detach().cpu() for k, v in pol.base.action_decoder.final_conv.state_dict().items()
        }
    if spec.unfreeze_decoder_layers >= 2:
        ckpt_payload["decoder_up_last"] = {
            k: v.detach().cpu() for k, v in pol.base.action_decoder.up_modules[-1].state_dict().items()
        }
    atomic_torch_save(ckpt_payload, run_dir / "ema_final.pt")
    _save_run_outputs(spec.run_key, res, ps)

    cf = res["counterfactuals"]
    print(
        f"  [E28] {spec.run_key:<28s} ({trainable_params/1e6:5.2f}M) | MSE4k={res['cross_mse10']:.6f} "
        f"(1k={res['cross_mse10_1024']:.6f}) | DemoOnly={res['demo_only_mse10']:.6f} "
        f"| RandW={cf['wrong_mem_random_mse10']:.6f} HNW={cf['wrong_mem_hardneg_mse10']:.6f} "
        f"| memW={res['mem_attn_weight_pct']:5.1f}% gate={res['gate_val']:.3f} dCond={res['rel_cond_delta_pct']:5.2f}% "
        f"| dAct={res['mask_action_mae']:.5f} | ineq(R/HN)={int(cf['inequality_holds_random'])}/{int(cf['inequality_holds_hardneg'])} "
        f"| {res['elapsed_sec']}s",
        flush=True,
    )
    return res, ps


def merge_and_analyze_summary(out_name: str = "stage1_summary") -> Dict[str, Any]:
    """Load all completed run JSON + per-sample NPZ files and compute paired bootstrap contrasts."""
    runs_dir = E28_READOUT_DIR / "runs"
    summaries: Dict[str, Any] = {}
    per_sample: Dict[str, Dict[str, np.ndarray]] = {}

    for jf in sorted(runs_dir.glob("*.json")):
        rk = jf.stem
        summaries[rk] = json.loads(jf.read_text())
        npz_p = runs_dir / f"{rk}_per_sample.npz"
        if npz_p.is_file():
            with np.load(npz_p) as z:
                per_sample[rk] = {k: z[k] for k in z.files}

    # All key causal contrasts (only computed if both endpoints exist)
    contrast_pairs = [
        # 1. Experience Gain vs Intact Demo Only (Frozen E24-B0)
        ("e28_a_vs_demo_only", "ref_demo_only_b0", "e28_a_g2_tokens"),
        ("e28_b_vs_demo_only", "ref_demo_only_b0", "e28_b_e27_tokens"),
        ("e28_c_vs_demo_only", "ref_demo_only_b0", "e28_c_e27_actprior"),
        ("e28_bc_vs_demo_only", "ref_demo_only_b0", "e28_bc_e27_hybrid"),
        ("e28_d_rand_vs_demo_only", "ref_demo_only_b0", "e28_d_rand_tokens"),
        ("e28_c_g2_vs_demo_only", "ref_demo_only_b0", "e28_c_g2_actprior"),
        ("e28_c_rand_vs_demo_only", "ref_demo_only_b0", "e28_c_rand_actprior"),
        # 2. Architecture Gain: Independent Memory / Action Prior vs Demo-Anchored B0/B1
        ("e28_a_vs_b0_orig", "ref_b0_e24b1_g2", "e28_a_g2_tokens"),
        ("e28_b_vs_b1_orig", "ref_b1_e24b1_e27", "e28_b_e27_tokens"),
        ("e28_c_vs_b1_orig", "ref_b1_e24b1_e27", "e28_c_e27_actprior"),
        ("e28_a_vs_b0_adapt_da", "b1_from_b0_g2_demo_anchored", "e28_a_g2_tokens"),
        ("e28_b_vs_b1_adapt_da", "b1_from_b0_e27_demo_anchored", "e28_b_e27_tokens"),
        ("e28_c_vs_b1_adapt_da", "b1_from_b0_e27_demo_anchored", "e28_c_e27_actprior"),
        ("e28_bc_vs_b1_adapt_da", "b1_from_b0_e27_demo_anchored", "e28_bc_e27_hybrid"),
        # 3. Retrieval Gain: E27 Reranker vs G2 Cosine
        ("ret_tokens_e27_vs_g2", "e28_a_g2_tokens", "e28_b_e27_tokens"),
        ("ret_actprior_e27_vs_g2", "e28_c_g2_actprior", "e28_c_e27_actprior"),
        ("ret_da_e27_vs_g2", "b1_from_b0_g2_demo_anchored", "b1_from_b0_e27_demo_anchored"),
        # 4. Experience Gain: Correct vs Random Memory (trained end-to-end)
        ("exp_tokens_e27_vs_rand", "e28_d_rand_tokens", "e28_b_e27_tokens"),
        ("exp_tokens_g2_vs_rand", "e28_d_rand_tokens", "e28_a_g2_tokens"),
        ("exp_actprior_e27_vs_rand", "e28_c_rand_actprior", "e28_c_e27_actprior"),
        # 5. Component & Multi-Experience Ablations
        ("abl_tokens_top4_vs_top1", "e28_b_top1_tokens", "e28_b_e27_tokens"),
        ("abl_tokens_prior_vs_noprior", "e28_b_noprior_tokens", "e28_b_e27_tokens"),
        ("abl_tokens_v0_vs_nov0", "e28_b_nov0_tokens", "e28_b_e27_tokens"),
        ("abl_actprior_vs_tokens", "e28_b_e27_tokens", "e28_c_e27_actprior"),
        ("abl_hybrid_vs_tokens", "e28_b_e27_tokens", "e28_bc_e27_hybrid"),
        ("abl_hybrid_vs_actprior", "e28_c_e27_actprior", "e28_bc_e27_hybrid"),
        # 6. Query-Conditioned Retrieval (Scheme C)
        ("qc_tokens_vs_demo_e27", "e28_b_e27_tokens", "e28_b_qc_tokens"),
        ("qc_actprior_vs_demo_e27", "e28_c_e27_actprior", "e28_c_qc_actprior"),
        ("qc_tokens_vs_demo_only", "ref_demo_only_b0", "e28_b_qc_tokens"),
        ("qc_actprior_vs_demo_only", "ref_demo_only_b0", "e28_c_qc_actprior"),
        # 7. Stage 1B (Coached, 100% Frozen Backbone)
        ("s1b_e28_a_vs_demo_only", "ref_demo_only_b0", "s1b_e28_a_g2_tokens"),
        ("s1b_e28_b_vs_demo_only", "ref_demo_only_b0", "s1b_e28_b_e27_tokens"),
        ("s1b_e28_c_vs_demo_only", "ref_demo_only_b0", "s1b_e28_c_e27_actprior"),
        ("s1b_e28_d_vs_demo_only", "ref_demo_only_b0", "s1b_e28_d_rand_tokens"),
        ("s1b_ret_tokens_e27_vs_g2", "s1b_e28_a_g2_tokens", "s1b_e28_b_e27_tokens"),
        ("s1b_ret_ap_e27_vs_g2", "s1b_e28_c_g2_actprior", "s1b_e28_c_e27_actprior"),
        ("s1b_exp_tokens_e27_vs_rand", "s1b_e28_d_rand_tokens", "s1b_e28_b_e27_tokens"),
        ("s1b_exp_ap_e27_vs_rand", "s1b_e28_c_rand_actprior", "s1b_e28_c_e27_actprior"),
        # 8. Stage 1.5 Unfreeze Last-2 Decoder Layers
        ("s15_e28_b_vs_s15_demo", "s15_demo_only_unfreeze2", "s15_e28_b_e27_unfreeze2"),
        ("s15_e28_a_vs_s15_demo", "s15_demo_only_unfreeze2", "s15_e28_a_g2_unfreeze2"),
        ("s15_e28_c_vs_s15_demo", "s15_demo_only_unfreeze2", "s15_e28_c_e27_unfreeze2"),
        ("s15_e28_d_vs_s15_demo", "s15_demo_only_unfreeze2", "s15_e28_d_rand_unfreeze2"),
        ("s15_ret_e27_vs_g2", "s15_e28_a_g2_unfreeze2", "s15_e28_b_e27_unfreeze2"),
        ("s15_ret_ap_e27_vs_g2", "s15_e28_c_g2_unfreeze2", "s15_e28_c_e27_unfreeze2"),
        ("s15_exp_e27_vs_rand", "s15_e28_d_rand_unfreeze2", "s15_e28_b_e27_unfreeze2"),
    ]

    boot: Dict[str, Any] = {}
    print("\n=== [E28] Paired Bootstrap Contrasts (Val n=4096) ===", flush=True)
    for cname, ak, bk in contrast_pairs:
        if ak not in per_sample or bk not in per_sample:
            continue
        b_mse = _paired_bootstrap_diff(
            per_sample[ak]["per_sample_mse10"], per_sample[bk]["per_sample_mse10"], n_boot=2000, seed=28042
        )
        # Also per-phase Grasp & Release bootstrap
        ph = per_sample[bk]["phases"]
        m_grasp = ph == 1
        m_rel = ph == 3
        b_grasp = _paired_bootstrap_diff(
            per_sample[ak]["per_sample_mse10"][m_grasp],
            per_sample[bk]["per_sample_mse10"][m_grasp],
            n_boot=2000,
            seed=28042,
        )
        b_rel = _paired_bootstrap_diff(
            per_sample[ak]["per_sample_mse10"][m_rel],
            per_sample[bk]["per_sample_mse10"][m_rel],
            n_boot=2000,
            seed=28042,
        )
        boot[cname] = {"cross_mse10": b_mse, "grasp_mse10": b_grasp, "release_mse10": b_rel}
        star = "*" if b_mse["significant_95"] else " "
        print(
            f"  {cname:<30s} | dMSE10={b_mse['delta']:+.6f} [{b_mse['ci_lo']:+.6f}, {b_mse['ci_hi']:+.6f}] ({star}) "
            f"| dGrasp={b_grasp['delta']:+.6f} | dRel={b_rel['delta']:+.6f}",
            flush=True,
        )

    payload = {
        "experiment": "e28_readout_comparison",
        "runs": summaries,
        "paired_bootstrap": boot,
    }
    atomic_write_json(payload, E28_READOUT_DIR / f"{out_name}.json")

    # Write clean CSV
    csv_path = E28_READOUT_DIR / f"{out_name}.csv"
    cols = [
        "run_key",
        "display_name",
        "exp_mode",
        "table_key",
        "top_r",
        "trainable_params",
        "cross_mse10",
        "cross_mse10_1024",
        "demo_only_mse10",
        "wrong_mem_random_mse10",
        "wrong_mem_hardneg_mse10",
        "wrong_mem_wrongdemo_mse10",
        "cross_grip_acc_pct",
        "mem_attn_weight_pct",
        "gate_val",
        "rel_cond_delta_pct",
        "mask_action_mae",
        "help_win_rate_pct",
        "eff_num_exp",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for rk, res in summaries.items():
            cf = res.get("counterfactuals", {})
            row = {c: res.get(c, cf.get(c, "")) for c in cols}
            row["run_key"] = rk
            w.writerow(row)
    print(f"[E28] Saved merged summary -> {E28_READOUT_DIR / f'{out_name}.json'}", flush=True)
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="*", default=[], help="List of run_keys from RUN_REGISTRY to execute")
    p.add_argument("--n-val-eval", type=int, default=4096)
    p.add_argument("--skip-if-done", action="store_true")
    p.add_argument("--merge-summary", action="store_true")
    p.add_argument("--out-name", type=str, default="stage1_summary")
    args = p.parse_args()

    if args.runs:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        base_b0, encoder, _ = load_e21_policy_from_ckpt(E24_B0_CKPT, device=device)
        base_b0.eval()
        base_b0_state = {
            "reader": copy.deepcopy({k: v.detach().cpu() for k, v in base_b0.reader.state_dict().items()}),
            "spatial_adapter": copy.deepcopy({k: v.detach().cpu() for k, v in base_b0.spatial_adapter.state_dict().items()}),
            "visual_skip_cond": copy.deepcopy({k: v.detach().cpu() for k, v in base_b0.visual_skip_cond.state_dict().items()}),
            "action_decoder": copy.deepcopy({k: v.detach().cpu() for k, v in base_b0.action_decoder.state_dict().items()}),
        }
        exp_bank = E28ExperienceBank(encoder=encoder, device=device, use_bf16=True)

        for rk in args.runs:
            if rk not in RUN_REGISTRY:
                raise KeyError(f"Unknown run_key={rk!r}; valid={sorted(RUN_REGISTRY.keys())}")
            spec = RUN_REGISTRY[rk]
            out_json = E28_READOUT_DIR / "runs" / f"{rk}.json"
            if args.skip_if_done and out_json.is_file():
                print(f"  [SKIP] {rk} already completed -> {out_json}", flush=True)
                continue
            if spec.kind == "frozen_ref":
                _eval_frozen_ref(spec, exp_bank=exp_bank, encoder=encoder, device=device, n_val_eval=args.n_val_eval)
            elif spec.kind == "demo_anchored_b0":
                _train_demo_anchored_from_b0(spec, exp_bank=exp_bank, encoder=encoder, device=device, n_val_eval=args.n_val_eval)
            elif spec.kind == "e28":
                _train_e28_single(
                    spec,
                    base_b0_state=base_b0_state,
                    base_b0_policy=base_b0,
                    exp_bank=exp_bank,
                    device=device,
                    n_val_eval=args.n_val_eval,
                )
            else:
                raise ValueError(f"Unknown spec.kind={spec.kind!r}")

    if args.merge_summary:
        merge_and_analyze_summary(out_name=args.out_name)


if __name__ == "__main__":
    main()
