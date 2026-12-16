#!/usr/bin/env python3
"""Online Frozen Dinov2WithRegistersModel CLS Encoder (No Patches) & Parity Gate.

Exact preprocessing contract matching `dinov2/extract_liberogen.py` & `exp_d/d0/online_dinov2.py`:
  - OpenGL vertical flip (`torch.flip(x, dims=[1])`) when `convention == "opengl"`, identity for `"opencv"`.
  - uint8 [0, 255] -> float32 [0, 1] NCHW.
  - Bicubic resize directly to (224, 224) with `align_corners=False, antialias=True` (NO center crop),
    clamped to [0.0, 1.0].
  - ImageNet mean/std normalization, cast to `bfloat16`.
  - Frozen `Dinov2WithRegistersModel` (`dinov2-with-registers-base`, `bfloat16`, `eval()`).
  - Return CLS token `last_hidden_state[:, 0, :]` -> `(N, 768)` (NO spatial patch tokens).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_d.d0_1 import (
    D01_CACHE_DIR,
    DINO_DIM,
    DINOV2_MODEL_DIR,
    DINOV2_S4_CACHE_DIR,
    TEMPORAL_STRIDE_S4,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_SIZE = 224
PATCH_SIZE = 14
EXPECTED_NUM_REGISTERS = 4
EXPECTED_SEQ_LEN = 1 + EXPECTED_NUM_REGISTERS + (INPUT_SIZE // PATCH_SIZE) ** 2  # 261


class OnlineDINOv2CLSEncoder(nn.Module):
    """Frozen `Dinov2WithRegistersModel` (`bfloat16`, `eval()`) returning ONLY CLS `(N, 2, 768)`."""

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

    def train(self, mode: bool = True) -> "OnlineDINOv2CLSEncoder":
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
        batch_size: int = 512,
        out_dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        """Encode `(N, H, W, 3)` uint8 frames -> `(N, 768)` CLS tokens on `self.device`."""
        n = int(imgs_nhwc.shape[0])
        out_cls = torch.empty((n, DINO_DIM), device=self.device, dtype=out_dtype)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            x = self.preprocess_uint8_nhwc(imgs_nhwc[start:end], convention=convention)
            hidden = self.backbone(pixel_values=x).last_hidden_state
            assert hidden.shape == (end - start, EXPECTED_SEQ_LEN, DINO_DIM), (
                f"Unexpected DINOv2 output shape {tuple(hidden.shape)}"
            )
            out_cls[start:end] = hidden[:, 0, :].to(dtype=out_dtype)
        return out_cls

    @torch.inference_mode()
    def encode_dual_camera_uint8(
        self,
        agentview_nhwc: np.ndarray | torch.Tensor,
        eye_in_hand_nhwc: np.ndarray | torch.Tensor,
        convention: str = "opengl",
        batch_size: int = 512,
        out_dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        """Encode `(N, H, W, 3)` dual-camera uint8 frames -> `(N, 2, 768)` CLS tokens on `self.device`."""
        n = int(agentview_nhwc.shape[0])
        assert int(eye_in_hand_nhwc.shape[0]) == n
        c_av = self.encode_single_camera_uint8(
            agentview_nhwc, convention=convention, batch_size=batch_size, out_dtype=out_dtype
        )
        c_eh = self.encode_single_camera_uint8(
            eye_in_hand_nhwc, convention=convention, batch_size=batch_size, out_dtype=out_dtype
        )
        return torch.stack([c_av, c_eh], dim=1)


@torch.inference_mode()
def verify_dense_cls_parity(
    benchmark: str,
    *,
    encoder: Optional[OnlineDINOv2CLSEncoder] = None,
    dense_cache_dir: Path = D01_CACHE_DIR,
    s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
    n_episodes: int = 5,
    check_frames: Sequence[int] = (0, 1, 2, 3, 4, 8, 9),
    min_cos_gate: float = 0.999,
    max_abs_gate: float = 0.08,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Verify dense stride-1 CLS cache vs online DINOv2 encoder AND vs existing stride-4 `_cls.npy`."""
    bm_dir = Path(dense_cache_dir) / benchmark
    meta = json.loads((bm_dir / "cache_meta.json").read_text())
    feats = np.load(bm_dir / "frame_features.npy", mmap_mode="r")
    ep_ids = np.load(bm_dir / "ep_ids.npy", allow_pickle=False)
    ep_offsets = np.load(bm_dir / "ep_offsets.npy", allow_pickle=False)
    ep_lengths = np.load(bm_dir / "ep_lengths.npy", allow_pickle=False)

    manifest = json.loads((Path(s4_cache_dir) / "episodes_manifest.json").read_text())
    man_by_id = {int(e["ep_id"]): e for e in manifest["episodes"]}
    ep_id_base = int(meta["ep_id_base"])

    # Index stride-4 cls shards by canonical key
    s4_lookup: Dict[tuple, Dict[str, Any]] = {}
    for sm_p in sorted((Path(s4_cache_dir) / "shards").glob(f"{benchmark}_*_meta.json")):
        sm = json.loads(sm_p.read_text())
        for rec in sm["episodes"]:
            key = (rec["benchmark"], rec["split"], rec["task"], rec["demo_key"])
            s4_lookup[key] = (sm["cls_file"], rec)

    if encoder is None:
        dev = torch.device(device if torch.cuda.is_available() else "cpu")
        encoder = OnlineDINOv2CLSEncoder(device=dev)

    online_cos_all: List[float] = []
    online_max_abs_all: List[float] = []
    s4_cos_all: List[float] = []
    s4_max_abs_all: List[float] = []
    mm_s4_cache: Dict[str, np.ndarray] = {}

    checked = 0
    for slot_i in range(len(ep_ids)):
        if checked >= n_episodes:
            break
        local_ep = int(ep_ids[slot_i])
        T = int(ep_lengths[slot_i])
        if T <= max(check_frames):
            continue
        off = int(ep_offsets[slot_i])
        me = man_by_id[ep_id_base + local_ep]
        idx_arr = np.asarray(check_frames, dtype=np.int64)

        with h5py.File(me["h5_path"], "r") as f:
            ep_g = f["data"][me["demo_key"]]
            conv = str(f["data"].attrs.get("macros_image_convention", me.get("convention", "opengl")))
            av = np.ascontiguousarray(ep_g["obs/agentview_rgb"][idx_arr])
            eh = np.ascontiguousarray(ep_g["obs/eye_in_hand_rgb"][idx_arr])

        online = encoder.encode_dual_camera_uint8(
            av, eh, convention=conv, batch_size=64, out_dtype=torch.float16
        ).float().cpu().numpy()  # (K, 2, 768)
        cached = np.array(feats[off + idx_arr], dtype=np.float32, copy=True)

        diff = np.abs(online - cached)
        online_max_abs_all.append(float(diff.max()))
        cos = (online * cached).sum(axis=-1) / (
            np.linalg.norm(online, axis=-1) * np.linalg.norm(cached, axis=-1) + 1e-8
        )
        online_cos_all.append(float(cos.mean()))

        # Compare t%4==0 against existing s4 cls shard
        key = (me["benchmark"], me["split"], me["task"], me["demo_key"])
        if key in s4_lookup:
            cls_file, rec = s4_lookup[key]
            if cls_file not in mm_s4_cache:
                mm_s4_cache[cls_file] = np.load(Path(s4_cache_dir) / cls_file, mmap_mode="r")
            s4_frames = [f_i for f_i in check_frames if f_i % TEMPORAL_STRIDE_S4 == 0]
            s4_k = np.asarray([f_i // TEMPORAL_STRIDE_S4 for f_i in s4_frames], dtype=np.int64)
            s4_ref = np.array(mm_s4_cache[cls_file][int(rec["offset"]) + s4_k], dtype=np.float32, copy=True)
            s4_got = np.array(feats[off + np.asarray(s4_frames, dtype=np.int64)], dtype=np.float32, copy=True)
            s4_max_abs_all.append(float(np.abs(s4_ref - s4_got).max()))
            s4_cos = (s4_ref * s4_got).sum(axis=-1) / (
                np.linalg.norm(s4_ref, axis=-1) * np.linalg.norm(s4_got, axis=-1) + 1e-8
            )
            s4_cos_all.append(float(s4_cos.mean()))

        checked += 1

    mean_online_cos = float(np.mean(online_cos_all))
    max_online_abs = float(np.max(online_max_abs_all))
    mean_s4_cos = float(np.mean(s4_cos_all)) if s4_cos_all else float("nan")
    max_s4_abs = float(np.max(s4_max_abs_all)) if s4_max_abs_all else float("nan")
    passed = (
        mean_online_cos >= min_cos_gate
        and max_online_abs <= max_abs_gate
        and (not s4_cos_all or (mean_s4_cos >= min_cos_gate and max_s4_abs <= max_abs_gate))
    )
    report = {
        "benchmark": benchmark,
        "episodes_checked": checked,
        "frames_checked": list(check_frames),
        "online_vs_dense_mean_cos": mean_online_cos,
        "online_vs_dense_max_abs": max_online_abs,
        "s4_shard_vs_dense_mean_cos": mean_s4_cos,
        "s4_shard_vs_dense_max_abs": max_s4_abs,
        "min_cos_gate": min_cos_gate,
        "max_abs_gate": max_abs_gate,
        "passed": bool(passed),
    }
    if not passed:
        raise RuntimeError(f"Parity Gate FAILED for {benchmark}: {json.dumps(report)}")
    return report
