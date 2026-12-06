"""E34 Phase C: RLBench-18 5% Offline BC Evaluator (Val 270 + Test 270) across Phase C Groups.

Evaluates `A_multi_reuse`, `B_multi_within`, `C_multi_noreuse`, `D_multi_domainmean`
under bit-identical DDIM evaluation (`ddim_max_samples=2048`, `val_seed=12345`) and merges
with existing E34 Phase B results (`E34_multi_B_mean`, `E33_B_mean`, `E30_A_base`,
`E30_B_reuse`, `RLBench_BPP_Scratch`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import torch

from e5.train import atomic_write_json
from e34 import E34_PHASE_B_POL_DIR
from e34.eval_rlbench_bc import eval_one_rlbench_policy

from . import PHASE_C_GROUPS, PHASE_C_POLICIES_DIR, ensure_phase_c_dirs


def main() -> None:
    ensure_phase_c_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups", nargs="+", default=list(PHASE_C_GROUPS))
    p.add_argument("--ddim-samples", type=int, default=2048)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = PHASE_C_POLICIES_DIR / "rlbench"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "rlbench_bc_eval_summary.json"

    # Seed from existing E34 Phase B summary (never overwrite Phase B)
    out: Dict[str, Any] = {}
    pb_sum = E34_PHASE_B_POL_DIR / "rlbench" / "rlbench_bc_eval_summary.json"
    if pb_sum.is_file():
        out.update(json.loads(pb_sum.read_text()))
    if out_path.is_file() and not args.force:
        out.update(json.loads(out_path.read_text()))

    for g in args.groups:
        key = f"{g}_s42"
        if (not args.force) and key in out:
            print(f"[PhaseC RLB-BC] Reusing cached {key}", flush=True)
            continue
        ckpt = PHASE_C_POLICIES_DIR / "rlbench" / "policies" / g / "seed_42" / "best.pt"
        if not ckpt.is_file():
            print(f"[PhaseC RLB-BC] Missing {ckpt}", flush=True)
            continue
        out[key] = eval_one_rlbench_policy(key, ckpt, device, ddim_samples=args.ddim_samples)
        atomic_write_json(out, out_path)

    atomic_write_json(out, out_path)
    print(f"[PhaseC RLB-BC DONE] Saved ({len(out)} entries) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
