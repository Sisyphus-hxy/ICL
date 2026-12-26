#!/usr/bin/env python3
"""D13.3 Phase 3 — RoboLab Frozen Encoding, 38.47M Policy Training & Isaac Sim 6.0.1 Server."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import exp_d.d13_2.robolab_encode_and_eval as d13_2_rl
from exp_d.d13_3 import (
    DEFAULT_SEED,
    ROBOLAB_EVAL_PROTOCOLS,
    VARIANT_KEY,
    ensure_dirs,
    resolve_model_artifacts,
    robolab_chunk_cache_path,
    robolab_policy_dir,
    robolab_real_prompts_path,
)


def _patch_d13_2_rl() -> None:
    d13_2_rl.resolve_model_artifacts = resolve_model_artifacts
    d13_2_rl.robolab_chunk_cache_path = robolab_chunk_cache_path
    d13_2_rl.robolab_real_prompts_path = robolab_real_prompts_path
    d13_2_rl.robolab_policy_dir = robolab_policy_dir


def main() -> None:
    ensure_dirs()
    _patch_d13_2_rl()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cmd", type=str, required=True, choices=("encode", "train", "serve"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--droid-cache-dir", type=Path, default=None)
    p.add_argument("--total-steps", type=int, default=20_000)
    p.add_argument("--prompt-mode", type=str, default="default", choices=ROBOLAB_EVAL_PROTOCOLS)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=18620)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.cmd == "encode":
        d13_2_rl.encode_robolab_for_model(
            VARIANT_KEY, seed=args.seed, device=device, droid_cache_dir=args.droid_cache_dir, overwrite=args.overwrite
        )
    elif args.cmd == "train":
        d13_2_rl.train_robolab_policy_for_model(
            VARIANT_KEY, seed=args.seed, total_steps=args.total_steps, overwrite=args.overwrite
        )
    elif args.cmd == "serve":
        d13_2_rl.serve_robolab_ws(
            VARIANT_KEY, args.prompt_mode, seed=args.seed, host=args.host, port=args.port
        )


if __name__ == "__main__":
    main()
