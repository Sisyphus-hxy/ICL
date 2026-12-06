"""E34 Phase C: RLBench-18 Held-Out Task Generalization (12 Train -> 6 Unseen Tasks, 5% S5).

Matches E34 Phase B (`run_rlbench_heldout.py`) bit-for-bit (seed 42, 4,000 steps, best.pt on seen-12 val,
evaluated on strictly held-out 6 unseen tasks in test fold) for Phase C groups A/B/C/D, and merges
with existing Phase B references (`E34_multi_B_mean`, `E33_B_mean`, `E30_A_base`, `E30_B_reuse`, `BPP_Scratch`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import torch

from e5.train import atomic_write_json
from e21.train import evaluate_offline_validation
from e29.policy_server import load_e29_policy_from_ckpt
from e30.bank import E30TransferBank
from e30.cache_rlbench import RLBENCH_CACHE_DIR
from e34 import E34_PHASE_B_POL_DIR
from e34.train_policy import train_e34_policy

from . import (
    PHASE_C_GROUPS,
    PHASE_C_POLICIES_DIR,
    ensure_phase_c_dirs,
    phase_c_encoder_ckpt,
)


def run_one_group(group: str, seed: int = 42, steps: int = 4000) -> Dict[str, Any]:
    splits = json.loads((RLBENCH_CACHE_DIR / "heldout_task_splits.json").read_text())
    sp = splits[str(seed)]
    out_dir = PHASE_C_POLICIES_DIR / "rlbench" / "heldout_12to6" / group / f"seed_{seed}"
    res_path = out_dir / "heldout_eval.json"
    if res_path.is_file():
        print(f"[PhaseC RLB Heldout] Reusing {res_path}", flush=True)
        return json.loads(res_path.read_text())

    enc_ckpt = phase_c_encoder_ckpt(group, seed=seed)
    tr_args = argparse.Namespace(
        benchmark="rlbench",
        run_tag=f"ho12to6_{group}",
        arch_key="X_Res_Vis",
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
    policy, encoder, _ = load_e29_policy_from_ckpt(ckpt, device=device)
    ho_bank = E30TransferBank(
        benchmark="rlbench",
        encoder=encoder,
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
        "run_tag": group,
        "arch_key": "X_Res_Vis",
        "seed": int(seed),
        "train_tasks_12": sp["train_tasks"],
        "heldout_tasks_6": sp["heldout_tasks"],
        "checkpoint": str(ckpt),
        "heldout_test_eval": ho_val,
    }
    atomic_write_json(payload, res_path)
    print(
        f"[PhaseC RLB Heldout DONE] {group}/s{seed}: "
        f"unseen6_cross_mse10={ho_val['ddim']['cross']['action10_mse']:.5f} "
        f"grip={100*ho_val['ddim']['cross']['grip_sign_acc']:.2f}% "
        f"wrong_r={ho_val['wrong_demo_ratio']:.3f}x nodemo_r={ho_val['no_demo_ratio']:.3f}x",
        flush=True,
    )
    return payload


def main() -> None:
    ensure_phase_c_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups", nargs="+", default=list(PHASE_C_GROUPS))
    p.add_argument("--steps", type=int, default=4000)
    args = p.parse_args()

    out: Dict[str, Any] = {}
    pb_sum = E34_PHASE_B_POL_DIR / "rlbench" / "rlbench_heldout_12to6_summary.json"
    if pb_sum.is_file():
        out.update(json.loads(pb_sum.read_text()))

    summary_path = PHASE_C_POLICIES_DIR / "rlbench" / "rlbench_heldout_12to6_summary.json"
    if summary_path.is_file():
        out.update(json.loads(summary_path.read_text()))

    for g in args.groups:
        out[f"{g}_s42"] = run_one_group(g, seed=42, steps=args.steps)
        atomic_write_json(out, summary_path)

    print(f"[PhaseC RLB Heldout ALL DONE] Saved ({len(out)} entries) -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
