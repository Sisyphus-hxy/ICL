"""E36 Comprehensive 3-Dataset Representation Evaluation (reuses E35 protocol)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

import e35.eval_repr as e35_repr
from e5.train import atomic_write_json
from e9 import DEFAULT_DENSE_CACHE_DIR
from e18 import GEN_CACHE_DIR
from e25.phase_a_retrieval import load_action_stats_and_all_actions, load_shared_segment_context
from e34 import E32_CACHE_DIR, E32_PAIRS_DIR
from e34.eval_repr_multidata import _build_rlbench_eval_kinematics, _extract_combo_test_3d_kinematics

from . import E36_REPR_DIR, RUN_NAME, encoder_ckpt, encoder_dir, ensure_dirs


def main() -> None:
    ensure_dirs()
    e35_repr.E35_REPR_DIR = E36_REPR_DIR

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--include-stage1", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    targets = []
    if args.ckpt is not None:
        tag = args.tag or f"{RUN_NAME}_s{args.seed}"
        targets.append((tag, args.ckpt))
    else:
        targets.append((f"{RUN_NAME}_s{args.seed}", encoder_ckpt(args.seed)))
        if args.include_stage1:
            s1_ckpt = encoder_dir(args.seed) / "stage1_4000.pt"
            if s1_ckpt.is_file():
                targets.append((f"{RUN_NAME}_stage1_4000_s{args.seed}", s1_ckpt))

    print("[E36 ReprEval] Loading shared offline evaluation caches...", flush=True)
    ctx = load_shared_segment_context()
    v100_ff = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    v100_fo = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    v100_kin = torch.load(E32_CACHE_DIR / "val_v100_kinematics.pt", map_location="cpu", weights_only=False)
    v100_pairs = torch.load(E32_PAIRS_DIR / "val_v100_pairs.pt", map_location="cpu", weights_only=False)
    _, all_a10, _, _ = load_action_stats_and_all_actions(ctx)
    v100_a10_s5 = all_a10[ctx["s5_global_seg_idx"]].reshape(len(ctx["s5_global_seg_idx"]), -1).astype(np.float32)

    lu_dir = GEN_CACHE_DIR / "libero_unseen"
    lu_ff = np.load(lu_dir / "frame_features.npy", mmap_mode="r")
    lu_fo = np.load(lu_dir / "frame_offsets.npy", allow_pickle=False)
    lu_el = np.load(lu_dir / "ep_lengths.npy", allow_pickle=False)
    lu_kin = torch.load(E32_CACHE_DIR / "libero_unseen_kinematics.pt", map_location="cpu", weights_only=False)
    lu_pairs = torch.load(E32_PAIRS_DIR / "libero_unseen_pairs.pt", map_location="cpu", weights_only=False)

    combo_kin = _extract_combo_test_3d_kinematics()
    rlb_kin = _build_rlbench_eval_kinematics()

    summary: Dict[str, Any] = {}
    for tag, ckpt in targets:
        out_p = E36_REPR_DIR / f"repr_{tag}.json"
        if (not args.force) and out_p.is_file():
            print(f"[E36 ReprEval] Reusing cached {out_p}", flush=True)
            summary[tag] = json.loads(out_p.read_text())
            continue
        assert ckpt.is_file(), f"Missing E36 encoder checkpoint: {ckpt}"
        summary[tag] = e35_repr.evaluate_e35_encoder(
            tag,
            ckpt,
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

    atomic_write_json(summary, E36_REPR_DIR / f"repr_eval_summary_s{args.seed}.json")
    print(f"\n[E36 ReprEval ALL DONE] -> {E36_REPR_DIR / f'repr_eval_summary_s{args.seed}.json'}", flush=True)


if __name__ == "__main__":
    main()
