#!/usr/bin/env python3
"""Offline DINOv2 4x4 Patch Extraction & 5-Encoder Frozen Chunk Cache Builder for D13-RoboLab.

Runs inside `env/train/e4_chain/bin/python` (PyTorch 2.8.0+cu128, transformers 4.57.1).

Pipeline:
  1. Scans collected HDF5 demonstrations under `outputs/demos/<task>/demo_*.hdf5`.
  2. Builds a strict, leak-free deterministic split manifest (`dataset_manifest.json`):
     - `train`       : `train_per_task` episodes per task (policy training only)
     - `val`         : `val_per_task` episodes per task (offline MSE, Gate 2, best ckpt)
     - `test_prompt` : remaining episodes per task (NEVER seen in training; used as unseen
                       in-context prompt demos during closed-loop RoboLab evaluation!)
  3. Extracts frozen DINOv2 Reg-B/14 `4x4` spatial patches at `stride=3` (`5.0 Hz`, `dt=0.20s`,
     bit-for-bit identical to `dinov2/extract_droid.py`) -> saves `robolab_p4x4_s3_bank.pt`.
  4. Encodes ALL FIVE frozen Behavior Encoders (`raw_125hz`, `lam_base`, `d3_cell_reuse`,
     `d13_lam`, `d13_reuse`) into `outputs/chunk_caches/<model>_s42_chunks_32x768.pt`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_torch_save, atomic_write_json
from exp_d.d0_1.p4x4_policy import OnlineDINOv2P4x4Encoder
from exp_d.d2 import DINO_DIM, NUM_PATCHES_4X4, NUM_SPATIAL_TOKENS
from exp_d.d3.model import load_frozen_d3_encoder
from exp_d.d5_2.dense_5hz_bank import pool_s4_episode_to_1_25hz
from exp_d.d13 import resolve_model_artifacts

from exp_d.d13.robolab import (
    ALL_FIVE_MODELS,
    CANDIDATE_TASKS,
    DEFAULT_SEED,
    ROBOLAB_CACHE_DIR,
    ROBOLAB_DEMO_DIR,
    ROBOLAB_STRIDE_5HZ,
    ensure_robolab_dirs,
    robolab_chunk_cache_path,
)


@torch.inference_mode()
def build_p4x4_bank(
    demo_root: Path,
    *,
    tasks: Optional[List[str]] = None,
    train_per_task: int = 35,
    val_per_task: int = 10,
    min_eps_per_task: int = 20,
    seed: int = DEFAULT_SEED,
    device: torch.device = torch.device("cuda:0"),
    overwrite: bool = False,
) -> Path:
    bank_path = ROBOLAB_CACHE_DIR / "robolab_p4x4_s3_bank.pt"
    manifest_path = ROBOLAB_CACHE_DIR / "dataset_manifest.json"
    if bank_path.is_file() and manifest_path.is_file() and not overwrite:
        print(f"[RoboLabEncode] Reusing existing p4x4 bank: {bank_path}", flush=True)
        return bank_path

    t0 = time.monotonic()
    cand_tasks = list(tasks) if tasks else sorted(
        d.name for d in demo_root.iterdir() if d.is_dir() and d.name in CANDIDATE_TASKS
    )
    valid_tasks: List[Tuple[str, List[Path]]] = []
    for tn in cand_tasks:
        h5s = sorted((demo_root / tn).glob("demo_*.hdf5"))
        if len(h5s) >= min_eps_per_task:
            valid_tasks.append((tn, h5s))
        else:
            print(f"[RoboLabEncode] Skipping {tn}: only {len(h5s)} demos (< {min_eps_per_task})", flush=True)
    assert valid_tasks, f"No tasks with >= {min_eps_per_task} demos under {demo_root}!"

    # Filter out any cf_partner not in valid_tasks
    valid_names = {tn for tn, _ in valid_tasks}

    rng = np.random.default_rng(seed)
    episodes_meta: List[Dict[str, Any]] = []
    ep_id = 0
    for tn, h5s in valid_tasks:
        n_tot = len(h5s)
        # Ensure we always leave at least 5 unseen test_prompt demos
        n_tr = min(train_per_task, max(1, int(round(0.60 * n_tot))))
        n_va = min(val_per_task, max(1, int(round(0.18 * n_tot))))
        if n_tr + n_va > n_tot - 5:
            n_tr = max(1, n_tot - n_va - 5)
        perm = rng.permutation(n_tot)
        split_by_idx = {}
        for rank, idx in enumerate(perm.tolist()):
            if rank < n_tr:
                split_by_idx[idx] = "train"
            elif rank < n_tr + n_va:
                split_by_idx[idx] = "val"
            else:
                split_by_idx[idx] = "test_prompt"

        spec = CANDIDATE_TASKS[tn]
        cfp = spec.get("cf_partner")
        if cfp not in valid_names:
            cfp = None

        for idx, h5p in enumerate(h5s):
            episodes_meta.append(
                {
                    "ep_id": ep_id,
                    "task": tn,
                    "split": split_by_idx[idx],
                    "hdf5_path": str(h5p.resolve()),
                    "scene": spec["scene"],
                    "object": spec["object"],
                    "target": spec["target"],
                    "cf_partner": cfp,
                    "pair_group": spec.get("pair_group", ""),
                }
            )
            ep_id += 1

    print(
        f"[RoboLabEncode] Extracting DINOv2 Reg-B/14 4x4 (stride={ROBOLAB_STRIDE_5HZ}, 5Hz) "
        f"for {len(episodes_meta)} episodes across {len(valid_tasks)} tasks...",
        flush=True,
    )
    visual = OnlineDINOv2P4x4Encoder(device=device)

    all_s3_patches: List[torch.Tensor] = []
    ep_s3_spans: Dict[int, Tuple[int, int]] = {}
    all_states: List[np.ndarray] = []
    all_act_tgt: List[np.ndarray] = []
    all_act_nxt: List[np.ndarray] = []
    ep_raw_spans: Dict[int, Tuple[int, int]] = {}

    s3_off = 0
    raw_off = 0
    for i, rec in enumerate(episodes_meta):
        with h5py.File(rec["hdf5_path"], "r") as f:
            rgb_ext = f["rgb_ext"][:]              # (T, 224, 224, 3) uint8
            rgb_wri = f["rgb_wrist"][:]            # (T, 224, 224, 3) uint8
            st_j = f["state_joint"][:].astype(np.float32)         # (T, 8)
            at_j = f["action_joint_tgt"][:].astype(np.float32)    # (T, 8)
            an_j = f["action_next_joint"][:].astype(np.float32)   # (T, 8)

        T = int(st_j.shape[0])
        s3_idx = np.arange(0, T, ROBOLAB_STRIDE_5HZ, dtype=np.int64)
        ext_s3 = rgb_ext[s3_idx]
        wri_s3 = rgb_wri[s3_idx]
        # Stack cam0=exterior, cam1=wrist -> (T_s3, 2, 16, 768) FP16
        # CRITICAL: convention="opencv" (no vertical flip; exact parity with dinov2/extract_droid.py!)
        ep_p4 = visual.encode_dual_camera_uint8(
            ext_s3,
            wri_s3,
            convention="opencv",
            batch_size=128,
            out_dtype=torch.float16,
        ).cpu()  # (T_s3, 2, 16, 768) fp16

        len_s3 = int(ep_p4.shape[0])
        ep_s3_spans[rec["ep_id"]] = (s3_off, len_s3)
        s3_off += len_s3
        all_s3_patches.append(ep_p4)

        ep_raw_spans[rec["ep_id"]] = (raw_off, T)
        raw_off += T
        all_states.append(st_j)
        all_act_tgt.append(at_j)
        all_act_nxt.append(an_j)

        rec["length"] = T
        rec["len_s3"] = len_s3

        if (i + 1) % 100 == 0 or (i + 1) == len(episodes_meta):
            print(f"  encoded {i+1}/{len(episodes_meta)} eps ({s3_off:,} 5Hz frames, {raw_off:,} 15Hz frames)", flush=True)

    del visual
    if device.type == "cuda":
        torch.cuda.empty_cache()

    patches_cat = torch.cat(all_s3_patches, dim=0).contiguous()
    states_cat = torch.from_numpy(np.concatenate(all_states, axis=0)).contiguous()
    act_tgt_cat = torch.from_numpy(np.concatenate(all_act_tgt, axis=0)).contiguous()
    act_nxt_cat = torch.from_numpy(np.concatenate(all_act_nxt, axis=0)).contiguous()

    split_counts = {
        sp: sum(1 for r in episodes_meta if r["split"] == sp)
        for sp in ("train", "val", "test_prompt")
    }
    task_summary = {
        tn: {
            sp: sum(1 for r in episodes_meta if r["task"] == tn and r["split"] == sp)
            for sp in ("train", "val", "test_prompt")
        }
        for tn, _ in valid_tasks
    }
    manifest = {
        "seed": int(seed),
        "stride_5hz": ROBOLAB_STRIDE_5HZ,
        "tasks": [tn for tn, _ in valid_tasks],
        "num_tasks": len(valid_tasks),
        "num_episodes": len(episodes_meta),
        "split_counts": split_counts,
        "task_summary": task_summary,
        "total_s3_frames": int(s3_off),
        "total_raw_frames": int(raw_off),
        "episodes": episodes_meta,
    }
    atomic_write_json(manifest, manifest_path)
    atomic_torch_save(
        {
            "patches_s3": patches_cat,
            "ep_s3_spans": ep_s3_spans,
            "states_15hz": states_cat,
            "actions_tgt_15hz": act_tgt_cat,
            "actions_next_15hz": act_nxt_cat,
            "ep_raw_spans": ep_raw_spans,
            "manifest": manifest,
        },
        bank_path,
    )
    print(
        f"[RoboLabEncode DONE] Saved {bank_path} ({patches_cat.nbytes / 1e9:.2f} GB patches, "
        f"splits={split_counts}) in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return bank_path


@torch.inference_mode()
def encode_model_chunk_cache(
    model_key: str,
    bank_path: Path,
    *,
    seed: int = DEFAULT_SEED,
    device: torch.device = torch.device("cuda:0"),
    overwrite: bool = False,
) -> Path:
    out_path = robolab_chunk_cache_path(model_key, seed)
    if out_path.is_file() and not overwrite:
        print(f"[RoboLabChunkCache] Skipping existing {model_key}: {out_path}", flush=True)
        return out_path

    t0 = time.monotonic()
    bank = torch.load(bank_path, map_location="cpu", weights_only=False)
    patches_s3: torch.Tensor = bank["patches_s3"]  # (N_s3, 2, 16, 768) fp16
    ep_s3_spans: Dict[int, Tuple[int, int]] = bank["ep_s3_spans"]
    episodes = bank["manifest"]["episodes"]

    art = resolve_model_artifacts(model_key, seed=seed)
    enc = None
    if model_key != "raw_125hz":
        enc_ckpt = Path(art["encoder_ckpt"])
        assert enc_ckpt.is_file(), f"Missing frozen encoder ckpt for {model_key}: {enc_ckpt}"
        enc, _ = load_frozen_d3_encoder(enc_ckpt, device=device)
        enc.eval()

    chunk_list: List[torch.Tensor] = []
    ep_chunk_spans: Dict[int, Tuple[int, int]] = {}
    c_off = 0
    for rec in episodes:
        eid = int(rec["ep_id"])
        off, ln = ep_s3_spans[eid]
        ep_s3 = patches_s3[off : off + ln]
        if model_key == "raw_125hz":
            pm = pool_s4_episode_to_1_25hz(ep_s3).half().cpu()
        else:
            assert enc is not None
            pm = enc.encode_s4_episode_to_chunks(ep_s3, batch_chunks=128, use_bf16=True).half().cpu()
        m = int(pm.shape[0])
        assert pm.shape == (m, NUM_SPATIAL_TOKENS, DINO_DIM), f"Unexpected chunk shape {tuple(pm.shape)}"
        ep_chunk_spans[eid] = (c_off, m)
        c_off += m
        chunk_list.append(pm)

    if enc is not None:
        del enc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    chunk_latents = torch.cat(chunk_list, dim=0).contiguous()
    atomic_torch_save(
        {
            "model_key": model_key,
            "label": art["label"],
            "encoder_ckpt": str(art.get("encoder_ckpt") or ""),
            "chunk_latents": chunk_latents,
            "ep_chunk_spans": ep_chunk_spans,
            "total_chunks": int(c_off),
        },
        out_path,
    )
    print(
        f"[RoboLabChunkCache:{model_key}] Saved {out_path.name} "
        f"({c_off:,} chunks, {chunk_latents.nbytes / 1e6:.1f} MB) in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return out_path


def main() -> None:
    ensure_robolab_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--demo-dir", type=Path, default=ROBOLAB_DEMO_DIR)
    p.add_argument("--tasks", nargs="+", default=None)
    p.add_argument("--models", nargs="+", default=list(ALL_FIVE_MODELS), choices=ALL_FIVE_MODELS)
    p.add_argument("--train-per-task", type=int, default=35)
    p.add_argument("--val-per-task", type=int, default=10)
    p.add_argument("--min-eps-per-task", type=int, default=20)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bank_path = build_p4x4_bank(
        args.demo_dir,
        tasks=args.tasks,
        train_per_task=args.train_per_task,
        val_per_task=args.val_per_task,
        min_eps_per_task=args.min_eps_per_task,
        seed=args.seed,
        device=device,
        overwrite=args.overwrite,
    )
    for mk in args.models:
        encode_model_chunk_cache(mk, bank_path, seed=args.seed, device=device, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
