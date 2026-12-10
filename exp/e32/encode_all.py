"""Step 2: Encode All Validation/Unseen Video Clips with Frozen E29 Paired Encoders.

Strict E32 Invariants:
  - Uses E29 paired checkpoints: `A_base` (Reuse OFF) and `B_reuse` (Reuse ON), Seeds 42 / 101 / 202.
  - Encoders are 100% FROZEN (`eval()`, `requires_grad_(False)`).
  - Each 16-frame video clip is encoded INDEPENDENTLY (zero other demo inputs, zero forward predictor,
    zero Q/K or retrieval modules).
  - Saves `(N, 4, 768)` fp16 embeddings (`z_op = b[:, :, :384]`, `z_res = b[:, :, 384:]`, `z_full = b`)
    for:
      1. `val_v100` (23,390 held-out Val segments)
      2. `s5_train` (10,499 S5 train segments — strictly for independent frozen linear probe fitting!)
      3. `libero_unseen` (all stride-16 unseen multi-suite segments across libero_10/object/spatial/goal_chain)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from e5.train import atomic_torch_save, atomic_write_json
from e9 import DEFAULT_DENSE_CACHE_DIR
from e18 import GEN_CACHE_DIR
from e25.phase_a_retrieval import load_shared_segment_context
from e29.eval_representation import encode_all_segments, encode_clips_from_arrays, load_e29_full_model

from . import E32_CACHE_DIR, E32_EMB_DIR, MODELS, SEEDS, e29_ckpt_path, ensure_dirs


def encode_model_seed(
    model_key: str,
    seed: int,
    device: torch.device,
    *,
    ctx: Dict,
    frame_feats_v100: np.ndarray,
    frame_offs_v100: np.ndarray,
    lu_ff: np.ndarray,
    lu_fo: np.ndarray,
    lu_el: np.ndarray,
    lu_seg_ep: np.ndarray,
    lu_seg_fr: np.ndarray,
    force: bool = False,
) -> Dict:
    out_path = E32_EMB_DIR / f"{model_key}_seed_{seed}.pt"
    if (not force) and out_path.is_file():
        print(f"[Encode] Skip existing {out_path.name}", flush=True)
        return {"model": model_key, "seed": seed, "skipped": True}

    t0 = time.monotonic()
    ckpt = e29_ckpt_path(model_key, seed)
    model, pl = load_e29_full_model(ckpt, device)
    cfg = pl["config"]
    enc = model.local_encoder

    # Sanity assertions: strictly frozen & independent LocalBehaviorEncoder only
    assert not any(p.requires_grad for p in enc.parameters()), "Encoder must be frozen!"
    assert bool(cfg["use_reuse"]) == (model_key == "B_reuse")
    assert not bool(cfg["use_compat"]), "E32 compares A_base (Compat OFF) vs B_reuse (Compat OFF)"
    assert not bool(cfg["s5_action_supervision"]), "Both A_base and B_reuse are pure self-supervised"

    b_val = encode_all_segments(
        enc,
        frame_feats_v100,
        frame_offs_v100,
        ctx["ep_lengths"],
        ctx["seg_ep_ids"],
        ctx["anchor_steps"],
        ctx["val_global_seg_idx"],
        device,
        batch_size=2048,
    )  # (23390, 4, 768) fp16

    b_s5 = encode_all_segments(
        enc,
        frame_feats_v100,
        frame_offs_v100,
        ctx["ep_lengths"],
        ctx["seg_ep_ids"],
        ctx["anchor_steps"],
        ctx["s5_global_seg_idx"],
        device,
        batch_size=2048,
    )  # (10499, 4, 768) fp16

    z_lu_f32, _ = encode_clips_from_arrays(
        enc,
        lu_ff,
        lu_fo,
        lu_el,
        lu_seg_ep,
        lu_seg_fr,
        device,
        batch_size=1024,
    )  # (N_lu, 4, 768) fp32
    b_lu = torch.from_numpy(z_lu_f32).half()

    payload = {
        "model": model_key,
        "seed": int(seed),
        "ckpt_path": str(ckpt),
        "config": cfg,
        "val_v100_b_fp16": b_val,
        "s5_train_b_fp16": b_s5,
        "libero_unseen_b_fp16": b_lu,
    }
    atomic_torch_save(payload, out_path)
    dt = time.monotonic() - t0
    print(
        f"[Encode] {model_key} seed={seed} -> val={tuple(b_val.shape)}, s5={tuple(b_s5.shape)}, "
        f"unseen={tuple(b_lu.shape)} in {dt:.1f}s ({device})",
        flush=True,
    )
    return {
        "model": model_key,
        "seed": int(seed),
        "ckpt_path": str(ckpt),
        "val_shape": list(b_val.shape),
        "s5_shape": list(b_s5.shape),
        "unseen_shape": list(b_lu.shape),
        "elapsed_sec": round(dt, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Encode] Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)

    ctx = load_shared_segment_context()
    frame_feats_v100 = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    frame_offs_v100 = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)

    lu_kin = torch.load(E32_CACHE_DIR / "libero_unseen_kinematics.pt", map_location="cpu", weights_only=False)
    lu_dir = GEN_CACHE_DIR / "libero_unseen"
    lu_ff = np.load(lu_dir / "frame_features.npy", mmap_mode="r")
    lu_fo = np.load(lu_dir / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
    lu_el = np.load(lu_dir / "ep_lengths.npy", allow_pickle=False).astype(np.int64)

    results = []
    for m in args.models:
        for s in args.seeds:
            r = encode_model_seed(
                m,
                s,
                device,
                ctx=ctx,
                frame_feats_v100=frame_feats_v100,
                frame_offs_v100=frame_offs_v100,
                lu_ff=lu_ff,
                lu_fo=lu_fo,
                lu_el=lu_el,
                lu_seg_ep=lu_kin["ep_ids"],
                lu_seg_fr=lu_kin["seg_starts"],
                force=args.force,
            )
            results.append(r)

    print(f"[Encode] Completed {len(results)} encoder passes.", flush=True)


if __name__ == "__main__":
    main()
