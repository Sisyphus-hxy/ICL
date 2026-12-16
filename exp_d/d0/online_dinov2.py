#!/usr/bin/env python3
"""Step 0: Online Frozen Dinov2WithRegistersModel Wrapper & Offline-vs-Online Feature Parity Check.

Exact preprocessing contract matching `dinov2/extract_liberogen.py`:
  - OpenGL vertical flip (`torch.flip(x, dims=[1])`) when `convention == "opengl"`, identity for `"opencv"`.
  - uint8 [0, 255] -> float32 [0, 1] NCHW.
  - Bicubic resize directly to (224, 224) with `align_corners=False, antialias=True` (NO center crop),
    clamped to [0.0, 1.0].
  - ImageNet mean/std normalization, cast to `bfloat16`.
  - Frozen `Dinov2WithRegistersModel` (`dinov2-with-registers-base`, `bfloat16`, `eval()`).
  - Slice `out[:, 5:, :]` -> `(N, 256, 768)` spatial patches (excluding CLS + 4 register tokens).

Hard Gate (Step 0):
  - Mean patch-wise cosine similarity > 0.999
  - Max abs diff < 0.02
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_d.d0 import (
    D0_OUTPUT_DIR,
    DINO_DIM,
    DINOV2_CACHE_DIR,
    DINOV2_MODEL_DIR,
    NUM_PATCHES,
    TEMPORAL_STRIDE,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_SIZE = 224
PATCH_SIZE = 14
EXPECTED_NUM_REGISTERS = 4
EXPECTED_PREFIX_TOKENS = 1 + EXPECTED_NUM_REGISTERS  # 5
EXPECTED_SEQ_LEN = EXPECTED_PREFIX_TOKENS + NUM_PATCHES  # 261


class OnlineDINOv2RegEncoder(nn.Module):
    """Frozen `Dinov2WithRegistersModel` (`bfloat16`, `eval()`) for live MuJoCo rollouts."""

    def __init__(
        self,
        model_dir: Path | str = DINOV2_MODEL_DIR,
        device: torch.device | str = "cuda",
    ):
        super().__init__()
        self.model_dir = Path(model_dir)
        assert self.model_dir.is_dir(), f"Missing local DINOv2 model dir: {self.model_dir}"
        dev = torch.device(device)
        model = AutoModel.from_pretrained(str(self.model_dir), local_files_only=True)
        cfg = model.config
        assert cfg.model_type == "dinov2_with_registers", f"Unexpected model_type: {cfg.model_type}"
        assert int(cfg.patch_size) == PATCH_SIZE, f"Unexpected patch_size: {cfg.patch_size}"
        assert int(cfg.hidden_size) == DINO_DIM, f"Unexpected hidden_size: {cfg.hidden_size}"
        assert int(cfg.num_register_tokens) == EXPECTED_NUM_REGISTERS, (
            f"Unexpected num_register_tokens: {cfg.num_register_tokens}"
        )
        for p in model.parameters():
            p.requires_grad_(False)
        self.backbone = model.to(device=dev, dtype=torch.bfloat16).eval()
        self.n_prefix = 1 + int(cfg.num_register_tokens)
        assert self.n_prefix == EXPECTED_PREFIX_TOKENS
        self.register_buffer(
            "mean_t",
            torch.tensor(IMAGENET_MEAN, device=dev, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std_t",
            torch.tensor(IMAGENET_STD, device=dev, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        super().train(False)

    def train(self, mode: bool = True) -> "OnlineDINOv2RegEncoder":
        # Permanently frozen in eval mode even if a parent module calls .train(True).
        super().train(False)
        return self

    @property
    def device(self) -> torch.device:
        return self.mean_t.device

    @torch.inference_mode()
    def preprocess_uint8_nhwc(
        self,
        imgs_nhwc: np.ndarray | torch.Tensor,
        convention: str = "opengl",
    ) -> torch.Tensor:
        if isinstance(imgs_nhwc, np.ndarray):
            x = torch.from_numpy(np.ascontiguousarray(imgs_nhwc)).to(
                device=self.device, non_blocking=True
            )
        else:
            x = imgs_nhwc.to(device=self.device, non_blocking=True)
        if x.ndim != 4 or x.shape[-1] != 3:
            raise ValueError(f"Expected (N, H, W, 3) uint8 images, got {tuple(x.shape)}")
        if convention == "opengl":
            x = torch.flip(x, dims=[1])
        elif convention != "opencv":
            raise ValueError(f"Unknown camera convention: {convention!r}")
        x = x.permute(0, 3, 1, 2).contiguous().to(dtype=torch.float32) / 255.0
        if x.shape[2:] != (INPUT_SIZE, INPUT_SIZE):
            x = F.interpolate(
                x,
                size=(INPUT_SIZE, INPUT_SIZE),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
        x = x.clamp(0.0, 1.0)
        x = (x - self.mean_t) / self.std_t
        return x.to(dtype=torch.bfloat16)

    @torch.inference_mode()
    def encode_single_camera_uint8(
        self,
        imgs_nhwc: np.ndarray | torch.Tensor,
        convention: str = "opengl",
        batch_size: int = 256,
        out_dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        """Encode `(N, H, W, 3)` uint8 frames -> `(N, 256, 768)` spatial patches on `self.device`."""
        n = int(imgs_nhwc.shape[0])
        out_patches = torch.empty((n, NUM_PATCHES, DINO_DIM), device=self.device, dtype=out_dtype)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            x = self.preprocess_uint8_nhwc(imgs_nhwc[start:end], convention=convention)
            hidden = self.backbone(pixel_values=x).last_hidden_state
            assert hidden.shape == (end - start, EXPECTED_SEQ_LEN, DINO_DIM), (
                f"Unexpected DINOv2 output shape {tuple(hidden.shape)}"
            )
            patches = hidden[:, self.n_prefix :, :]
            out_patches[start:end] = patches.to(dtype=out_dtype)
        return out_patches

    @torch.inference_mode()
    def encode_dual_camera_uint8(
        self,
        agentview_nhwc: np.ndarray | torch.Tensor,
        eye_in_hand_nhwc: np.ndarray | torch.Tensor,
        convention: str = "opengl",
        batch_size: int = 256,
        out_dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        """Encode `(N, H, W, 3)` dual-camera uint8 frames -> `(N, 2, 256, 768)` patches on `self.device`."""
        n = int(agentview_nhwc.shape[0])
        assert int(eye_in_hand_nhwc.shape[0]) == n
        # Batch both cameras together when small, or sequentially for large N to stay bit-matched
        # with `extract_liberogen.py` (which encodes agentview then eye_in_hand).
        p_av = self.encode_single_camera_uint8(
            agentview_nhwc, convention=convention, batch_size=batch_size, out_dtype=out_dtype
        )
        p_eh = self.encode_single_camera_uint8(
            eye_in_hand_nhwc, convention=convention, batch_size=batch_size, out_dtype=out_dtype
        )
        return torch.stack([p_av, p_eh], dim=1)


def _load_completed_shard_index(
    cache_dir: Path,
    manifest_episodes: Sequence[Dict[str, Any]],
) -> Dict[int, Dict[str, Any]]:
    """Index all completed shards by unified manifest `ep_id`, matched via `(benchmark, split, task, demo_key)`.

    Note: Chain shards extracted with `--chain-only` store 0-based `ep_id`s; matching by
    canonical `(benchmark, split, task, demo_key)` + asserting `orig_T`/`length` guarantees
    collision-free mapping into the unified `episodes_manifest.json` ID space (`0..23309`).
    """
    man_by_key = {
        (e["benchmark"], e["split"], e["task"], e["demo_key"]): e
        for e in manifest_episodes
    }
    shards_dir = cache_dir / "shards"
    ep_index: Dict[int, Dict[str, Any]] = {}
    if not shards_dir.is_dir():
        return ep_index
    for meta_p in sorted(shards_dir.glob("*_meta.json")):
        sm = json.loads(meta_p.read_text())
        patches_p = cache_dir / sm["patches_file"]
        if not patches_p.is_file():
            continue
        # Verify complete file size (no partial rsync transfer)
        expected_bytes = int(sm["sampled_frames"]) * 2 * NUM_PATCHES * DINO_DIM * 2
        if patches_p.stat().st_size < expected_bytes:
            continue
        for rec in sm["episodes"]:
            key = (rec["benchmark"], rec["split"], rec["task"], rec["demo_key"])
            if key not in man_by_key:
                continue
            me = man_by_key[key]
            assert int(me["orig_T"]) == int(rec["orig_T"]) and int(me["length"]) == int(rec["length"]), (
                f"Metadata mismatch for {key}: manifest=({me['orig_T']},{me['length']}) vs shard=({rec['orig_T']},{rec['length']})"
            )
            unified_eid = int(me["ep_id"])
            rec_norm = dict(rec)
            rec_norm["ep_id"] = unified_eid
            ep_index[unified_eid] = rec_norm
    return ep_index


def run_parity_check(
    cache_dir: Path = DINOV2_CACHE_DIR,
    benchmarks: Sequence[str] = ("combination", "chain"),
    n_per_benchmark: int = 5,
    frame_indices: Sequence[int] = (0, 4, 8, 12),
    min_cos_gate: float = 0.999,
    max_abs_gate: float = 0.02,
    device: str = "cuda",
    output_json: Optional[Path] = None,
    allow_partial: bool = False,
) -> Dict[str, Any]:
    """Compare online Dinov2WithRegistersModel outputs vs offline FP16 cached patches."""
    manifest = json.loads((cache_dir / "episodes_manifest.json").read_text())
    manifest_by_id = {int(e["ep_id"]): e for e in manifest["episodes"]}
    shard_index = _load_completed_shard_index(cache_dir, manifest["episodes"])

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    encoder = OnlineDINOv2RegEncoder(device=dev)

    mm_cache: Dict[str, np.ndarray] = {}
    results_per_bm: Dict[str, Any] = {}
    all_cos: List[float] = []
    all_max_abs: List[float] = []
    t0 = time.monotonic()

    for bm in benchmarks:
        avail = [
            manifest_by_id[eid]
            for eid in sorted(shard_index.keys())
            if manifest_by_id[eid]["benchmark"] == bm
            and int(manifest_by_id[eid]["orig_T"]) > max(frame_indices)
        ]
        if len(avail) < n_per_benchmark:
            msg = (
                f"Benchmark {bm!r} only has {len(avail)} completed shard episodes "
                f"(needed {n_per_benchmark})."
            )
            if allow_partial:
                print(f"[Step0 Parity] SKIP {bm}: {msg}", flush=True)
                results_per_bm[bm] = {"status": "skipped_incomplete_shards", "available": len(avail)}
                continue
            raise RuntimeError(msg)

        # Deterministically spread 5 episodes across available episodes (covering train/val/test if present)
        pick_idx = np.linspace(0, len(avail) - 1, n_per_benchmark, dtype=int)
        picked = [avail[int(i)] for i in pick_idx]

        bm_records: List[Dict[str, Any]] = []
        bm_cos: List[float] = []
        bm_max_abs: List[float] = []

        for e_man in picked:
            eid = int(e_man["ep_id"])
            rec = shard_index[eid]
            sf = rec["shard_file"]
            if sf not in mm_cache:
                mm_cache[sf] = np.load(cache_dir / sf, mmap_mode="r")
            mm = mm_cache[sf]
            off = int(rec["offset"])

            # Load cached FP16 patches for sampled frames corresponding to raw indices [0, 4, 8, 12]
            s_idx = [int(fi) // TEMPORAL_STRIDE for fi in frame_indices]
            for fi, si in zip(frame_indices, s_idx):
                assert int(e_man["sampled_indices"][si]) == int(fi), (
                    f"Sampled index mismatch: {e_man['sampled_indices'][si]} != {fi}"
                )
            cached = np.asarray(mm[off + np.asarray(s_idx)], dtype=np.float32)  # (4, 2, 256, 768)

            # Read raw RGB frames from HDF5 & run online wrapper
            with h5py.File(e_man["h5_path"], "r") as f:
                dg = f["data"]
                conv = str(dg.attrs.get("macros_image_convention", e_man.get("convention", "opengl")))
                grp = dg[e_man["demo_key"]]
                av = np.stack([grp["obs/agentview_rgb"][fi] for fi in frame_indices], axis=0)
                eh = np.stack([grp["obs/eye_in_hand_rgb"][fi] for fi in frame_indices], axis=0)

            online = (
                encoder.encode_dual_camera_uint8(
                    av, eh, convention=conv, batch_size=32, out_dtype=torch.float16
                )
                .float()
                .cpu()
                .numpy()
            )  # (4, 2, 256, 768)

            abs_diff = np.abs(online - cached)
            max_abs = float(abs_diff.max())
            mean_abs = float(abs_diff.mean())
            num = (online * cached).sum(axis=-1)
            den = np.linalg.norm(online, axis=-1) * np.linalg.norm(cached, axis=-1) + 1e-8
            cos_sim = num / den
            mean_cos = float(cos_sim.mean())
            min_cos = float(cos_sim.min())

            bm_cos.append(mean_cos)
            bm_max_abs.append(max_abs)
            all_cos.append(mean_cos)
            all_max_abs.append(max_abs)
            bm_records.append({
                "ep_id": eid,
                "split": e_man["split"],
                "task": e_man["task"],
                "demo_key": e_man["demo_key"],
                "convention": conv,
                "frame_indices": list(frame_indices),
                "mean_patch_cos": round(mean_cos, 7),
                "min_patch_cos": round(min_cos, 7),
                "mean_abs_diff": round(mean_abs, 7),
                "max_abs_diff": round(max_abs, 7),
            })

        bm_mean_cos = float(np.mean(bm_cos))
        bm_worst_abs = float(np.max(bm_max_abs))
        bm_pass = (bm_mean_cos > min_cos_gate) and (bm_worst_abs < max_abs_gate)
        results_per_bm[bm] = {
            "status": "PASS" if bm_pass else "FAIL",
            "episodes_checked": len(bm_records),
            "mean_patch_cos": round(bm_mean_cos, 7),
            "max_abs_diff": round(bm_worst_abs, 7),
            "records": bm_records,
        }
        print(
            f"[Step0 Parity:{bm}] status={'PASS' if bm_pass else 'FAIL'} | "
            f"eps={len(bm_records)} | mean_cos={bm_mean_cos:.7f} (gate>{min_cos_gate}) | "
            f"max_abs={bm_worst_abs:.6f} (gate<{max_abs_gate})",
            flush=True,
        )

    overall_cos = float(np.mean(all_cos)) if all_cos else 0.0
    overall_max_abs = float(np.max(all_max_abs)) if all_max_abs else float("inf")
    checked_bms = [bm for bm, v in results_per_bm.items() if v.get("status") in ("PASS", "FAIL")]
    overall_pass = (
        len(checked_bms) > 0
        and all(results_per_bm[bm]["status"] == "PASS" for bm in checked_bms)
        and (overall_cos > min_cos_gate)
        and (overall_max_abs < max_abs_gate)
    )
    all_bms_checked = len(checked_bms) == len(benchmarks)

    report = {
        "gate_thresholds": {"min_mean_patch_cos": min_cos_gate, "max_abs_diff": max_abs_gate},
        "device": str(dev),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "all_benchmarks_checked": all_bms_checked,
        "overall_status": "PASS" if (overall_pass and all_bms_checked) else ("PARTIAL_PASS" if overall_pass else "FAIL"),
        "overall_mean_patch_cos": round(overall_cos, 7),
        "overall_max_abs_diff": round(overall_max_abs, 7),
        "benchmarks": results_per_bm,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2) + "\n")

    if not overall_pass:
        raise AssertionError(
            f"HARD GATE FAILED: mean_cos={overall_cos:.7f} (need >{min_cos_gate}), "
            f"max_abs={overall_max_abs:.6f} (need <{max_abs_gate})"
        )
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", type=Path, default=DINOV2_CACHE_DIR)
    p.add_argument("--benchmarks", nargs="+", default=["combination", "chain"])
    p.add_argument("--n-per-benchmark", type=int, default=5)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--output-json", type=Path, default=D0_OUTPUT_DIR / "parity_check.json")
    args = p.parse_args()

    run_parity_check(
        cache_dir=args.cache_dir,
        benchmarks=args.benchmarks,
        n_per_benchmark=args.n_per_benchmark,
        device=args.device,
        output_json=args.output_json,
        allow_partial=args.allow_partial,
    )


if __name__ == "__main__":
    main()
