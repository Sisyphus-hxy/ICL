#!/usr/bin/env python3
"""Run exact E34 Phase C 3-dataset + zero-shot libero_unseen representation probes on E42 encoders."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_write_json
from e9 import DEFAULT_DENSE_CACHE_DIR
from e18 import GEN_CACHE_DIR
from e25.phase_a_retrieval import load_action_stats_and_all_actions, load_shared_segment_context
import e34.phase_c.eval_repr_phase_c as e34_repr


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    args = p.parse_args()

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Redirect PHASE_C_REPR_DIR inside module so we NEVER write into exp/e34/!
    e34_repr.PHASE_C_REPR_DIR = args.output_json.parent

    ctx = load_shared_segment_context()
    v100_ff = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    v100_fo = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    v100_kin = torch.load(e34_repr.E32_CACHE_DIR / "val_v100_kinematics.pt", map_location="cpu", weights_only=False)
    v100_pairs = torch.load(e34_repr.E32_PAIRS_DIR / "val_v100_pairs.pt", map_location="cpu", weights_only=False)
    _, all_a10, _, _ = load_action_stats_and_all_actions(ctx)
    v100_a10_s5 = all_a10[ctx["s5_global_seg_idx"]].reshape(len(ctx["s5_global_seg_idx"]), -1).astype(np.float32)

    lu_dir = GEN_CACHE_DIR / "libero_unseen"
    lu_ff = np.load(lu_dir / "frame_features.npy", mmap_mode="r")
    lu_fo = np.load(lu_dir / "frame_offsets.npy", allow_pickle=False)
    lu_el = np.load(lu_dir / "ep_lengths.npy", allow_pickle=False)
    lu_kin = torch.load(e34_repr.E32_CACHE_DIR / "libero_unseen_kinematics.pt", map_location="cpu", weights_only=False)
    lu_pairs = torch.load(e34_repr.E32_PAIRS_DIR / "libero_unseen_pairs.pt", map_location="cpu", weights_only=False)

    combo_kin = e34_repr._extract_combo_test_3d_kinematics()
    rlb_kin = e34_repr._build_rlbench_eval_kinematics()

    res = e34_repr.evaluate_encoder_phase_c(
        args.name,
        args.ckpt.resolve(),
        device,
        ctx=ctx,
        v100_ff=v100_ff,
        v100_fo=v100_fo,
        v100_kin=v100_kin,
        v100_pairs=v100_pairs,
        v100_a10_s5=v100_a10_s5,
        lu_ff=lu_ff,
        lu_fo=lu_fo,
        lu_el=lu_el,
        lu_kin=lu_kin,
        lu_pairs=lu_pairs,
        combo_kin=combo_kin,
        rlb_kin=rlb_kin,
    )
    atomic_write_json(res, args.output_json)
    print(f"[E42 ReprEval DONE] Saved {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
