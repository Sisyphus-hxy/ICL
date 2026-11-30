"""Pre-extract shared frozen dual-camera CLIP features for all 531 LIBERO-Gen Goal Chain eval demos.

Saves fp16 features to `e20/outputs/.tmp/eval_demo_clip_cache.pt` (~300 MB) so every E20 policy
server starts in ~2 seconds instead of ~210 seconds. Strictly zero actions / proprio / future leak.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict

import h5py
import numpy as np
import torch

from e5.policy_server import CHAIN_HDF5_DIR, DEFAULT_PROMPT_SLOTS, get_chain_tasks
from e5.train import atomic_torch_save
from e5.vision import BPPVisualEncoder
from e7.policy_server import ORACLE_GT_EXPERTS_DIR, SHIFT_OFFSET

from . import BPP_CKPT
from .policy_server import EVAL_DEMO_CLIP_CACHE


@torch.inference_mode()
def main() -> None:
    if EVAL_DEMO_CLIP_CACHE.is_file():
        print(f"[EvalClipCache] Already exists: {EVAL_DEMO_CLIP_CACHE}")
        return
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    visual = BPPVisualEncoder(ckpt_path=BPP_CKPT, load_weights=True).to(device).eval()
    tasks = get_chain_tasks()
    cache: Dict[str, torch.Tensor] = {}

    def _enc(d: h5py.Group, conv: str) -> torch.Tensor:
        av = np.ascontiguousarray(d["obs/agentview_rgb"][:])
        eh = np.ascontiguousarray(d["obs/eye_in_hand_rgb"][:])
        feats = visual.encode_dual_camera_uint8(
            av,
            eh,
            convention=conv,
            batch_size=256,
            autocast_dtype=torch.float16 if device.type == "cuda" else None,
        )
        return feats.to(dtype=torch.float16).cpu()

    for task in tasks:
        with h5py.File(CHAIN_HDF5_DIR / f"{task}_demo.hdf5", "r") as f:
            conv = str(f["data"].attrs.get("macros_image_convention", "opengl"))
            for di in range(DEFAULT_PROMPT_SLOTS):
                cache[f"default/{task}/demo_{di}"] = _enc(f[f"data/demo_{di}"], conv)
            for di in range(DEFAULT_PROMPT_SLOTS):
                sdi = SHIFT_OFFSET + di
                cache[f"shifted/{task}/demo_{sdi}"] = _enc(f[f"data/demo_{sdi}"], conv)

    for task in tasks:
        tdir = ORACLE_GT_EXPERTS_DIR / task
        if not tdir.is_dir():
            continue
        for qdir in sorted(tdir.glob("query_*")):
            h5p = qdir / "demo.hdf5"
            if not h5p.is_file():
                continue
            qi = int(qdir.name.split("_")[-1])
            with h5py.File(h5p, "r") as f:
                conv = str(f["data"].attrs.get("macros_image_convention", "opengl"))
                cache[f"oracle_gt/{task}/query_{qi:02d}"] = _enc(f["data/demo_0"], conv)

    EVAL_DEMO_CLIP_CACHE.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(cache, EVAL_DEMO_CLIP_CACHE)
    print(
        f"[EvalClipCache] Saved {len(cache)} demos to {EVAL_DEMO_CLIP_CACHE} in {time.monotonic()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
