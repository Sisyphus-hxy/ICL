"""E36 RLBench-18 Offline BC Evaluator (Val 270 + strictly isolated Test 270)."""

from __future__ import annotations

import argparse
from typing import Any, Dict

import torch

from e5.train import atomic_write_json
from e34.eval_rlbench_bc import eval_one_rlbench_policy

from . import E36_POLICIES_DIR, RUN_NAME, ensure_dirs, policy_dir


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ddim-samples", type=int, default=2048)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = policy_dir("rlbench", args.seed) / "best.pt"
    assert ckpt.is_file(), f"Missing RLBench policy checkpoint: {ckpt}"
    tag = f"{RUN_NAME}_s{args.seed}"
    out: Dict[str, Any] = {
        tag: eval_one_rlbench_policy(tag, ckpt, device, ddim_samples=args.ddim_samples)
    }

    out_path = E36_POLICIES_DIR / "rlbench" / f"rlbench_bc_eval_summary_s{args.seed}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, out_path)
    print(f"[E36 RLB-BC DONE] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
