"""E34 Closed-Loop Policy Evaluator for Goal Chain & Spatial Combination.

Reuses bit-identical evaluation harnesses from:
  - Goal Chain: `e29.eval_downstream.run_one_protocol` (`seed_base=1000`, `default` 500,
    `shifted` 500, `counterfactual` 500, `no_demo` 200, optional `oracle_gt` 331)
  - Spatial Combination: `e30.eval_combination_cl.run_combo_protocol` (`seed_base=2000`,
    `default` 500, `shifted` 500, `counterfactual` 200, `no_demo` 200)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from e29.eval_downstream import run_one_protocol as run_chain_protocol
from e30.eval_combination_cl import run_combo_protocol


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=str, required=True, choices=("chain", "combination"))
    p.add_argument("--run-tag", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--eval-root", type=Path, required=True)
    p.add_argument("--egl-id", type=int, required=True)
    p.add_argument("--protocols", nargs="+", default=None)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--shard-size", type=int, default=25)
    p.add_argument("--max-batch", type=int, default=24)
    args = p.parse_args()

    ckpt = Path(args.checkpoint).resolve()
    assert ckpt.is_file(), f"Missing checkpoint: {ckpt}"
    eval_root = Path(args.eval_root).resolve()
    eval_root.mkdir(parents=True, exist_ok=True)

    if args.benchmark == "chain":
        protos = args.protocols or ["default", "shifted", "counterfactual", "no_demo"]
        for proto in protos:
            nq = 20 if proto == "no_demo" else 50
            print(
                f"=== [E34 ChainCL] {args.run_tag}/s{args.seed} -> {proto} (nq={nq}, egl={args.egl_id}) ===",
                flush=True,
            )
            run_chain_protocol(
                checkpoint=ckpt,
                eval_root=eval_root,
                prompt_mode=proto,
                cell_key=args.run_tag,
                seed=args.seed,
                egl_id=args.egl_id,
                n_queries=nq,
                workers=args.workers,
                shard_size=args.shard_size,
                max_batch=args.max_batch,
                seed_base=1000,
            )
    else:
        protos = args.protocols or ["default", "shifted", "counterfactual", "no_demo"]
        for proto in protos:
            nq = 20 if proto in ("counterfactual", "no_demo") else 50
            print(
                f"=== [E34 ComboCL] {args.run_tag}/s{args.seed} -> {proto} (nq={nq}, egl={args.egl_id}) ===",
                flush=True,
            )
            run_combo_protocol(
                checkpoint=ckpt,
                eval_root=eval_root,
                prompt_mode=proto,
                cell=args.run_tag,
                seed=args.seed,
                egl_id=args.egl_id,
                n_queries=nq,
                workers=args.workers,
                shard_size=args.shard_size,
                max_batch=args.max_batch,
                seed_base=2000,
            )


if __name__ == "__main__":
    main()
