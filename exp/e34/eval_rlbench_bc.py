"""E34 RLBench-18 Offline BC Evaluator (Val + Test Folds) across All 5% Policies.

Evaluates every RLBench 5% policy checkpoint under bit-identical DDIM evaluation
(`ddim_max_samples=2048`, `val_seed=12345`) on BOTH held-out `val` (270 eps) and
strictly isolated PerAct `test` (270 eps):
  - E30 historical Chain-only `A_base` (s42) & `B_reuse` (s42)
  - E33 Chain-only `B_mean` (s42)
  - E34 Multi-Dataset `E34_multi_B_mean` (s42)
  - Matched 5% `BPP_Scratch` baseline (s42, no frozen behavior encoder)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from e5.train import atomic_write_json
from e21.train import evaluate_offline_validation
from e29.policy_server import load_e29_policy_from_ckpt
from e30.bank import E30TransferBank

from . import E30_OUTPUT_DIR, E34_PHASE_B_POL_DIR, ensure_dirs
from .train_policy import _DummyZeroEncoder


def eval_one_rlbench_policy(
    name: str,
    ckpt_path: Path,
    device: torch.device,
    ddim_samples: int = 2048,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    raw_pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if str(raw_pl.get("arch_key")) == "BPP_Scratch":
        from e5.actions import ActionNormalizer
        from e21.policy import build_e21_policy
        an_sd = raw_pl["action_normalizer"]
        policy = build_e21_policy(
            arch_key="BPP_Scratch",
            z_mean=raw_pl["z_mean"],
            latent_std_s_c=float(raw_pl["latent_std_s_c"]),
            action_normalizer=ActionNormalizer(scale=an_sd["scale"], offset=an_sd["offset"]),
            lambda_align=0.0,
            dropout=float(raw_pl.get("config", {}).get("dropout", 0.1)),
        )
        pos_w = raw_pl["reader"]["reference_reader.prompt_pos_emb"]
        if pos_w.shape[1] != policy.reader.reference_reader.max_prompt_tokens:
            rr = policy.reader.reference_reader
            rr.prompt_pos_emb = torch.nn.Parameter(torch.zeros_like(pos_w))
            rr.max_prompt_tokens = int(pos_w.shape[1])
        policy.reader.load_state_dict(raw_pl["reader"], strict=True)
        if policy.visual_skip_cond is not None and raw_pl.get("visual_skip_cond") is not None:
            policy.visual_skip_cond.load_state_dict(raw_pl["visual_skip_cond"], strict=True)
        policy.action_decoder.load_state_dict(raw_pl["action_decoder"], strict=True)
        policy = policy.to(device).eval()
        encoder, payload = None, raw_pl
    else:
        policy, encoder, payload = load_e29_policy_from_ckpt(ckpt_path, device=device)
    uses_enc = bool(policy.uses_behavior_encoder)
    bank_enc = encoder if uses_enc else _DummyZeroEncoder().to(device).eval()

    results: Dict[str, Any] = {
        "name": name,
        "checkpoint": str(ckpt_path),
        "arch_key": str(payload.get("arch_key")),
        "best_step": int(payload.get("global_step", -1)),
        "uses_behavior_encoder": uses_enc,
        "encoder_ckpt": payload.get("config", {}).get("encoder_ckpt"),
    }
    for fold in ("val", "test"):
        bank = E30TransferBank(
            benchmark="rlbench",
            encoder=bank_enc,
            device=device,
            seed=42,
            use_bf16=(device.type == "cuda"),
            cache_train_z_self=False,
            val_fold=fold,
        )
        m = evaluate_offline_validation(
            policy,
            encoder if uses_enc else None,
            bank,
            batch_size=256,
            ddim_max_samples=ddim_samples,
            val_seed=12345,
            use_bf16=(device.type == "cuda"),
        )
        results[fold] = m
        print(
            f"[E34 RLB-BC] {name:24s} [{fold:4s}] cross_mse10={m['ddim']['cross']['action10_mse']:.5f} "
            f"mae10={m['ddim']['cross'].get('action10_mae', 0.0):.5f} grip={100*m['ddim']['cross']['grip_sign_acc']:.2f}% "
            f"wrong_r={m['wrong_demo_ratio']:.3f}x nodemo_r={m['no_demo_ratio']:.3f}x",
            flush=True,
        )
    results["elapsed_sec"] = round(time.monotonic() - t0, 1)
    return results


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ddim-samples", type=int, default=2048)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    candidates = [
        ("E30_A_base_s42", E30_OUTPUT_DIR / "rlbench" / "policies" / "A_base" / "seed_42" / "best.pt"),
        ("E30_B_reuse_s42", E30_OUTPUT_DIR / "rlbench" / "policies" / "B_reuse" / "seed_42" / "best.pt"),
        ("E33_B_mean_s42", E34_PHASE_B_POL_DIR / "rlbench" / "policies" / "E33_B_mean" / "seed_42" / "best.pt"),
        ("E34_multi_B_mean_s42", E34_PHASE_B_POL_DIR / "rlbench" / "policies" / "E34_multi_B_mean" / "seed_42" / "best.pt"),
        ("RLBench_BPP_Scratch_s42", E34_PHASE_B_POL_DIR / "rlbench" / "policies" / "BPP_Scratch" / "seed_42" / "best.pt"),
    ]
    out: Dict[str, Any] = {}
    for name, ckpt in candidates:
        if ckpt.is_file():
            out[name] = eval_one_rlbench_policy(name, ckpt, device, ddim_samples=args.ddim_samples)
        else:
            print(f"[E34 RLB-BC] Missing {name}: {ckpt}", flush=True)

    out_path = E34_PHASE_B_POL_DIR / "rlbench" / "rlbench_bc_eval_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, out_path)
    print(f"[E34 RLB-BC DONE] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
