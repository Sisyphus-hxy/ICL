"""E34 RLBench-18 Held-Out Task Generalization (12 Train Tasks -> 6 Unseen Tasks, 5% S5 = 60 eps).

Matches E30 `eval_rlbench_heldout_bc.py` bit-for-bit (seed 42, 4,000 steps, best.pt selected on
seen-12 val, evaluated on strictly held-out 6 unseen tasks in `test` fold) for:
  - `E34_multi_B_mean` (X_Res_Vis, frozen 3-dataset encoder)
  - `E33_B_mean` (X_Res_Vis, frozen Chain-only B_mean encoder)
  - `BPP_Scratch` (5% from-scratch policy baseline, no frozen behavior encoder)
Reuses E30 `A_base` & `B_reuse` seed 42 results directly from `exp/e30/outputs/rlbench/heldout_12to6`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from e5.train import atomic_write_json
from e21.train import evaluate_offline_validation
from e29.policy_server import load_e29_policy_from_ckpt
from e30.bank import E30TransferBank
from e30.cache_rlbench import RLBENCH_CACHE_DIR

from . import (
    E30_OUTPUT_DIR,
    E34_PHASE_B_POL_DIR,
    e33_bmean_ckpt,
    e34_multi_encoder_ckpt,
    ensure_dirs,
)
from .eval_rlbench_bc import eval_one_rlbench_policy
from .train_policy import _DummyZeroEncoder, train_e34_policy


def run_one(run_tag: str, arch_key: str, enc_ckpt: Optional[Path], seed: int = 42, steps: int = 4000) -> Dict[str, Any]:
    splits = json.loads((RLBENCH_CACHE_DIR / "heldout_task_splits.json").read_text())
    sp = splits[str(seed)]
    out_dir = E34_PHASE_B_POL_DIR / "rlbench" / "heldout_12to6" / run_tag / f"seed_{seed}"
    res_path = out_dir / "heldout_eval.json"
    if res_path.is_file():
        print(f"[E34 RLB Heldout] Reusing {res_path}", flush=True)
        return json.loads(res_path.read_text())

    tr_args = argparse.Namespace(
        benchmark="rlbench",
        run_tag=f"ho12to6_{run_tag}",
        arch_key=arch_key,
        encoder_ckpt=enc_ckpt,
        encoder_seed=seed,
        policy_seed=seed,
        output_dir=out_dir,
        total_steps=steps,
        val_every_steps=max(500, steps // 4),
        batch_size=256,
        val_batch_size=256,
        val_ddim_samples=1024,
        val_seed=12345,
        val_fold="val",
        train_tasks=sp["train_tasks"],
        val_tasks=sp["train_tasks"],
        lr=1.5e-4,
        min_lr=1e-5,
        warmup_steps=300,
        beta1=0.9,
        beta2=0.95,
        weight_decay=0.01,
        grad_clip=1.0,
        ema_decay=0.999,
        self_ratio=0.025,
        dropout=0.1,
        no_bf16=False,
        skip_if_done=True,
    )
    ckpt = train_e34_policy(tr_args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_pl = torch.load(ckpt, map_location="cpu", weights_only=False)
    if arch_key == "BPP_Scratch":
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
        encoder = None
        bank_enc = _DummyZeroEncoder().to(device).eval()
    else:
        policy, encoder, _ = load_e29_policy_from_ckpt(ckpt, device=device)
        bank_enc = encoder

    ho_bank = E30TransferBank(
        benchmark="rlbench",
        encoder=bank_enc,
        device=device,
        seed=seed,
        use_bf16=(device.type == "cuda"),
        cache_train_z_self=False,
        train_tasks_allowlist=sp["train_tasks"],
        val_tasks_allowlist=sp["heldout_tasks"],
        val_fold="test",
    )
    ho_val = evaluate_offline_validation(
        policy,
        encoder,
        ho_bank,
        batch_size=256,
        ddim_max_samples=1024,
        val_seed=12345,
        use_bf16=(device.type == "cuda"),
    )
    payload = {
        "run_tag": run_tag,
        "arch_key": arch_key,
        "seed": int(seed),
        "train_tasks_12": sp["train_tasks"],
        "heldout_tasks_6": sp["heldout_tasks"],
        "checkpoint": str(ckpt),
        "heldout_test_eval": ho_val,
    }
    atomic_write_json(payload, res_path)
    print(
        f"[E34 RLB Heldout DONE] {run_tag}/s{seed}: "
        f"unseen6_cross_mse10={ho_val['ddim']['cross']['action10_mse']:.5f} "
        f"grip={100*ho_val['ddim']['cross']['grip_sign_acc']:.2f}% "
        f"wrong_r={ho_val['wrong_demo_ratio']:.3f}x nodemo_r={ho_val['no_demo_ratio']:.3f}x",
        flush=True,
    )
    return payload


def main() -> None:
    ensure_dirs()
    out: Dict[str, Any] = {}
    # Reuse E30 historical seed 42 baselines
    for cell in ("A_base", "B_reuse"):
        p = E30_OUTPUT_DIR / "rlbench" / "heldout_12to6" / cell / "seed_42" / "heldout_eval.json"
        if p.is_file():
            out[f"E30_{cell}_s42"] = json.loads(p.read_text())

    out["E34_multi_B_mean_s42"] = run_one("E34_multi_B_mean", "X_Res_Vis", e34_multi_encoder_ckpt(42))
    out["E33_B_mean_s42"] = run_one("E33_B_mean", "X_Res_Vis", e33_bmean_ckpt(42))
    out["RLBench_BPP_Scratch_s42"] = run_one("BPP_Scratch", "BPP_Scratch", None)

    summary_path = E34_PHASE_B_POL_DIR / "rlbench" / "rlbench_heldout_12to6_summary.json"
    atomic_write_json(out, summary_path)
    print(f"[E34 RLB Heldout ALL DONE] Saved -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
