#!/usr/bin/env python3
"""4x4 Spatial-Grid DINOv2 (Stride-4) BPP_Scratch Policy & Online Encoder (`D0_1_p4x4_s4`).

Controlled adaptation of `BPP_Scratch` (`154.34M` -> `152.17M` params) for `4x4` avg-pooled
DINOv2 spatial patches `(2 cams, 16 patches, 768)` at 1/4 frame sampling (`stride=4`):
  - Exact same frozen `Dinov2WithRegistersModel` (`dinov2-with-registers-base`), taking spatial
    patches `hidden[:, 5:, :]`, pooling `(16, 16) -> (4, 4)` in `float32` via
    `F.adaptive_avg_pool2d` (matching `caches/dinov2_reg_b14_s4_p4x4_liberogen` bit-for-bit).
  - Factorized learnable `(frame, camera, 4x4 spatial)` positional embeddings.
  - `AnchorPromptPooler4x4`: `AttentionPoolLatent(latent_len=4)` pooling each 16-frame demo
    chunk (`4` stride-4 frames x `2` cams x `16` patches = `128` tokens) -> `(4, 768)` tokens.
  - Exact 4-layer `ReferenceReader` (`37.85M` params, 4 attention sinks) with `64` query tokens
    (`2` history frames x `2` cams x `16` spatial patches) attending to `(4 * M)` demo tokens.
  - `SpatialVisualSkipConditioner`: position-preserving per-`(frame, cam)` orthogonal projections
    `768 -> 24` on both `z_ref` and `LN(h_q)` -> `(B, 1536 + 1536) = (B, 3072)` conditioning vector.
  - Exact unmodified `107.04M` `ConditionalUnet1D` action diffusion decoder + DDIM-16 scheduler.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers.attention_pool import AttentionPoolLatent
from transformers import AutoModel

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5 import MAX_DEMO_LEN, NUM_ATTENTION_SINKS
from e5.actions import ActionNormalizer
from e5.diffusion import DDIMScheduler
from e5.model import ReferenceReader
from e20.encoders import build_action_decoder

from exp_d.d0_1 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    DINO_DIM,
    DINOV2_MODEL_DIR,
    DINOV2_S4_CACHE_DIR,
    EMBED_DIM,
    NUM_CAMERAS,
    TEMPORAL_STRIDE_S4,
)

DINOV2_P4X4_CACHE_DIR = REPO_ROOT / "caches" / "dinov2_reg_b14_s4_p4x4_liberogen"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_SIZE = 224
PATCH_SIZE = 14
EXPECTED_NUM_REGISTERS = 4
EXPECTED_PREFIX_TOKENS = 1 + EXPECTED_NUM_REGISTERS  # 5
SRC_GRID = 16
TGT_GRID = 4
NUM_PATCHES_4X4 = TGT_GRID * TGT_GRID  # 16
EXPECTED_SEQ_LEN = EXPECTED_PREFIX_TOKENS + SRC_GRID * SRC_GRID  # 261

CHUNK_FRAMES_S4 = 4  # 16 frames @ 20Hz -> 4 frames @ stride-4
DEMO_LATENT_SLOTS = 4  # 4 pooled latent tokens per stride-16 chunk
QUERY_FRAMES = 2  # [prev, cur]
QUERY_VIEWS = QUERY_FRAMES * NUM_CAMERAS  # 4
NUM_QUERY_TOKENS_4X4 = QUERY_VIEWS * NUM_PATCHES_4X4  # 64
NUM_HEADS = 8


class OnlineDINOv2P4x4Encoder(nn.Module):
    """Frozen DINOv2-reg-B/14 online encoder producing `4x4` adaptive-avg-pooled patches `(N, 2, 16, 768)`."""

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
        assert cfg.model_type == "dinov2_with_registers"
        assert int(cfg.patch_size) == PATCH_SIZE
        assert int(cfg.hidden_size) == DINO_DIM
        assert int(cfg.num_register_tokens) == EXPECTED_NUM_REGISTERS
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

    def train(self, mode: bool = True) -> "OnlineDINOv2P4x4Encoder":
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
        """Encode `(N, H, W, 3)` uint8 frames -> `(N, 16, 768)` 4x4 avg-pooled spatial patches."""
        n = int(imgs_nhwc.shape[0])
        out = torch.empty((n, NUM_PATCHES_4X4, DINO_DIM), device=self.device, dtype=out_dtype)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            b = end - start
            x = self.preprocess_uint8_nhwc(imgs_nhwc[start:end], convention=convention)
            hidden = self.backbone(pixel_values=x).last_hidden_state
            assert hidden.shape == (b, EXPECTED_SEQ_LEN, DINO_DIM)
            patches = hidden[:, EXPECTED_PREFIX_TOKENS:, :].float()  # (b, 256, 768) fp32
            grid = patches.view(b, SRC_GRID, SRC_GRID, DINO_DIM).permute(0, 3, 1, 2)  # (b, 768, 16, 16)
            pooled = F.adaptive_avg_pool2d(grid, (TGT_GRID, TGT_GRID))  # (b, 768, 4, 4)
            out[start:end] = pooled.permute(0, 2, 3, 1).reshape(b, NUM_PATCHES_4X4, DINO_DIM).to(dtype=out_dtype)
        return out

    @torch.inference_mode()
    def encode_dual_camera_uint8(
        self,
        agentview_nhwc: np.ndarray | torch.Tensor,
        eye_in_hand_nhwc: np.ndarray | torch.Tensor,
        convention: str = "opengl",
        batch_size: int = 256,
        out_dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        """Encode `(N, H, W, 3)` dual-camera uint8 frames -> `(N, 2, 16, 768)`."""
        c_av = self.encode_single_camera_uint8(
            agentview_nhwc, convention=convention, batch_size=batch_size, out_dtype=out_dtype
        )
        c_eh = self.encode_single_camera_uint8(
            eye_in_hand_nhwc, convention=convention, batch_size=batch_size, out_dtype=out_dtype
        )
        return torch.stack([c_av, c_eh], dim=1)


@torch.inference_mode()
def verify_p4x4_parity(
    benchmark: str = "combination",
    *,
    p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
    s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
    n_episodes: int = 5,
    frame_indices: Sequence[int] = (0, 4, 8, 12),
    min_cos_gate: float = 0.999,
    max_abs_gate: float = 0.08,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Verify `OnlineDINOv2P4x4Encoder` vs `caches/dinov2_reg_b14_s4_p4x4_liberogen` shards."""
    manifest = json.loads((Path(s4_cache_dir) / "episodes_manifest.json").read_text())
    man_by_key = {
        (e["benchmark"], e["split"], e["task"], e["demo_key"]): e
        for e in manifest["episodes"]
        if e["benchmark"] == benchmark
    }
    meta_paths = sorted((Path(p4x4_cache_dir) / "shards").glob(f"{benchmark}_*_meta.json"))
    assert meta_paths, f"No p4x4 shard metas found for {benchmark} in {p4x4_cache_dir}"

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    enc = OnlineDINOv2P4x4Encoder(device=dev)

    cos_list: List[float] = []
    mean_abs_list: List[float] = []
    max_abs_list: List[float] = []
    checked = 0

    for mp in meta_paths:
        if checked >= n_episodes:
            break
        sm = json.loads(mp.read_text())
        mm = np.load(Path(p4x4_cache_dir) / sm["patches_file"], mmap_mode="r")
        for rec in sm["episodes"]:
            if checked >= n_episodes:
                break
            if int(rec["orig_T"]) <= max(frame_indices):
                continue
            key = (rec["benchmark"], rec["split"], rec["task"], rec["demo_key"])
            me = man_by_key[key]
            idx_20 = np.asarray(frame_indices, dtype=np.int64)
            idx_s4 = idx_20 // TEMPORAL_STRIDE_S4
            with h5py.File(me["h5_path"], "r") as f:
                ep_g = f["data"][me["demo_key"]]
                conv = str(f["data"].attrs.get("macros_image_convention", me.get("convention", "opengl")))
                av = np.ascontiguousarray(ep_g["obs/agentview_rgb"][idx_20])
                eh = np.ascontiguousarray(ep_g["obs/eye_in_hand_rgb"][idx_20])
            online = enc.encode_dual_camera_uint8(
                av, eh, convention=conv, batch_size=64, out_dtype=torch.float16
            ).float().cpu().numpy()  # (K, 2, 16, 768)
            cached = np.array(mm[int(rec["offset"]) + idx_s4], dtype=np.float32, copy=True)

            diff = np.abs(online - cached)
            mean_abs_list.append(float(diff.mean()))
            max_abs_list.append(float(diff.max()))
            cos = (online * cached).sum(axis=-1) / (
                np.linalg.norm(online, axis=-1) * np.linalg.norm(cached, axis=-1) + 1e-8
            )
            cos_list.append(float(cos.mean()))
            checked += 1
        del mm

    mean_cos = float(np.mean(cos_list))
    mean_abs = float(np.mean(mean_abs_list))
    max_abs = float(np.max(max_abs_list))
    passed = mean_cos >= min_cos_gate and max_abs <= max_abs_gate
    report = {
        "benchmark": benchmark,
        "episodes_checked": checked,
        "frames_checked": list(frame_indices),
        "mean_patch_cos": round(mean_cos, 6),
        "mean_abs_diff": round(mean_abs, 5),
        "max_abs_diff": round(max_abs, 5),
        "min_cos_gate": min_cos_gate,
        "max_abs_gate": max_abs_gate,
        "passed": bool(passed),
    }
    if not passed:
        raise RuntimeError(f"p4x4 Parity Gate FAILED: {json.dumps(report)}")
    return report


class AnchorPromptPooler4x4(nn.Module):
    """Pools each 16-frame demo chunk `(4 frames x 2 cams x 16 patches, 768)` -> `(K_slot, 768)`."""

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        num_heads: int = NUM_HEADS,
        mlp_ratio: float = 4.0,
        latent_len: int = DEMO_LATENT_SLOTS,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.latent_len = int(latent_len)
        self.prompt_attention_pool = AttentionPoolLatent(
            in_features=self.embed_dim,
            num_heads=int(num_heads),
            mlp_ratio=float(mlp_ratio),
            latent_len=self.latent_len,
            pool_type="",
        )

    def forward(
        self,
        chunk_tokens: torch.Tensor,
        token_pad_mask: Optional[torch.Tensor] = None,
        chunk_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            chunk_tokens: `(B, M, L_tok, D)` where `L_tok = 4 * 2 * 16 = 128`.
            token_pad_mask: optional `(B, M, L_tok)` bool, True = padded frame token.
            chunk_pad_mask: optional `(B, M)` bool, True = padded demo chunk.
        Returns:
            M_d: `(B, M, K_slot, D)`.
        """
        B, M, L_tok, D = chunk_tokens.shape
        x = chunk_tokens.reshape(B * M, L_tok, D)
        attn_mask: Optional[torch.Tensor] = None
        if token_pad_mask is not None:
            # PyTorch SDPA boolean mask: True = attend, False = mask out!
            valid = ~token_pad_mask.reshape(B * M, L_tok)
            # Ensure padded chunks still have at least 1 valid key to prevent NaN in softmax
            all_pad = ~valid.any(dim=-1)
            if all_pad.any():
                valid = valid.clone()
                valid[all_pad, 0] = True
            attn_mask = valid[:, None, None, :]  # (B*M, 1, 1, L_tok) -> broadcasts to (B*M, H, K_slot, L_tok)
        pooled = self.prompt_attention_pool(x, attn_mask=attn_mask)  # (B*M, K_slot, D)
        pooled = pooled.reshape(B, M, self.latent_len, D)
        if chunk_pad_mask is not None:
            pooled = pooled.masked_fill(chunk_pad_mask[:, :, None, None], 0.0)
        return pooled


class SpatialVisualSkipConditioner(nn.Module):
    """Position-preserving dual-stream conditioner mapping `(z_ref, h_q) -> global_cond (B, 3072)`.

    Preserves EVERY `(frame, camera, 4x4 patch)` coordinate explicitly:
      - `z_ref (B, 4, 16, 768)` -> per-`(frame, cam)` orthonormal `Linear(768, 24)` -> `(B, 1536)`
      - `LN(h_q) (B, 4, 16, 768)` -> per-`(frame, cam)` orthonormal `Linear(768, 24)` -> `(B, 1536)`
      - Concat -> `(B, 3072)` matching exact `ConditionalUnet1D(global_cond_dim=3072)`.
    """

    def __init__(
        self,
        num_views: int = QUERY_VIEWS,
        num_patches: int = NUM_PATCHES_4X4,
        embed_dim: int = EMBED_DIM,
        proj_dim: int = 24,
    ):
        super().__init__()
        assert num_views * num_patches * proj_dim == 1536
        self.num_views = int(num_views)
        self.num_patches = int(num_patches)
        self.embed_dim = int(embed_dim)
        self.proj_dim = int(proj_dim)

        self.z_projs = nn.ModuleList(
            [nn.Linear(self.embed_dim, self.proj_dim) for _ in range(self.num_views)]
        )
        self.h_norm = nn.LayerNorm(self.embed_dim)
        self.h_projs = nn.ModuleList(
            [nn.Linear(self.embed_dim, self.proj_dim) for _ in range(self.num_views)]
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in (*self.z_projs, *self.h_projs):
            nn.init.orthogonal_(mod.weight)
            nn.init.zeros_(mod.bias)

    def forward(self, z_ref: torch.Tensor, h_q: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_ref: `(B, 64, 768)`
            h_q  : `(B, 64, 768)`
        Returns:
            global_cond: `(B, 3072)`
        """
        B = z_ref.shape[0]
        z_v = z_ref.view(B, self.num_views, self.num_patches, self.embed_dim)
        h_v = self.h_norm(h_q).view(B, self.num_views, self.num_patches, self.embed_dim)
        z_parts = [proj(z_v[:, k]).reshape(B, -1) for k, proj in enumerate(self.z_projs)]
        h_parts = [proj(h_v[:, k]).reshape(B, -1) for k, proj in enumerate(self.h_projs)]
        return torch.cat([*z_parts, *h_parts], dim=-1)


class SpatialBPPScratchPolicy(nn.Module):
    """4x4 DINOv2 (stride-4) `BPP_Scratch` policy matched to 154.3M CLIP/CLS `BPP_Scratch`."""

    def __init__(
        self,
        *,
        action_normalizer: ActionNormalizer,
        latent_slots: int = DEMO_LATENT_SLOTS,
        num_reader_layers: int = 4,
        dropout: float = 0.1,
        num_train_timesteps: int = 50,
        num_inference_steps: int = 16,
        input_pertub: float = 0.1,
    ):
        super().__init__()
        self.action_normalizer = action_normalizer
        self.latent_slots = int(latent_slots)
        self.num_train_timesteps = int(num_train_timesteps)
        self.num_inference_steps = int(num_inference_steps)
        self.input_pertub = float(input_pertub)

        # Factorized spatial + camera + temporal positional embeddings
        self.spatial_pos_emb = nn.Parameter(torch.empty(1, 1, 1, NUM_PATCHES_4X4, EMBED_DIM))
        self.cam_pos_emb = nn.Parameter(torch.empty(1, 1, NUM_CAMERAS, 1, EMBED_DIM))
        self.demo_frame_pos_emb = nn.Parameter(torch.empty(1, 1, CHUNK_FRAMES_S4, 1, 1, EMBED_DIM))
        self.query_frame_pos_emb = nn.Parameter(torch.empty(1, QUERY_FRAMES, 1, 1, EMBED_DIM))
        self.slot_pos_emb = nn.Parameter(torch.empty(1, 1, self.latent_slots, EMBED_DIM))
        for p in (
            self.spatial_pos_emb,
            self.cam_pos_emb,
            self.demo_frame_pos_emb,
            self.query_frame_pos_emb,
            self.slot_pos_emb,
        ):
            nn.init.normal_(p, mean=0.0, std=0.02)

        self.prompt_pooler = AnchorPromptPooler4x4(
            embed_dim=EMBED_DIM,
            num_heads=NUM_HEADS,
            mlp_ratio=4.0,
            latent_len=self.latent_slots,
        )
        self.reference_reader = ReferenceReader(
            embed_dim=EMBED_DIM,
            num_layers=int(num_reader_layers),
            num_heads=NUM_HEADS,
            max_prompt_tokens=MAX_DEMO_LEN * self.latent_slots,
            num_query_tokens=NUM_QUERY_TOKENS_4X4,
            dropout=float(dropout),
            use_attention_sink=True,
            num_attention_sink_tokens=NUM_ATTENTION_SINKS,
        )
        self.visual_skip_cond = SpatialVisualSkipConditioner(
            num_views=QUERY_VIEWS,
            num_patches=NUM_PATCHES_4X4,
            embed_dim=EMBED_DIM,
            proj_dim=24,
        )
        self.action_decoder = build_action_decoder()

        self.noise_scheduler = DDIMScheduler(
            num_train_timesteps=self.num_train_timesteps,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            set_alpha_to_one=True,
            steps_offset=0,
            prediction_type="epsilon",
        )

    def parameter_summary(self) -> Dict[str, Any]:
        pos_n = sum(
            p.numel()
            for p in (
                self.spatial_pos_emb,
                self.cam_pos_emb,
                self.demo_frame_pos_emb,
                self.query_frame_pos_emb,
                self.slot_pos_emb,
            )
        )
        pool_n = sum(p.numel() for p in self.prompt_pooler.parameters())
        read_n = sum(p.numel() for p in self.reference_reader.parameters())
        cond_n = sum(p.numel() for p in self.visual_skip_cond.parameters())
        unet_n = sum(p.numel() for p in self.action_decoder.parameters())
        tot = pos_n + pool_n + read_n + cond_n + unet_n
        return {
            "pos_embeddings": pos_n,
            "prompt_pooler": pool_n,
            "reference_reader": read_n,
            "visual_skip_cond": cond_n,
            "action_decoder": unet_n,
            "total_trainable": tot,
        }

    def encode_query(self, obs_4x4: torch.Tensor) -> torch.Tensor:
        """Add factorized pos embs to `obs_4x4 (B, 2, 2, 16, 768)` -> `h_q (B, 64, 768)`."""
        B = obs_4x4.shape[0]
        x = (
            obs_4x4
            + self.query_frame_pos_emb
            + self.cam_pos_emb
            + self.spatial_pos_emb
        )
        return x.reshape(B, NUM_QUERY_TOKENS_4X4, EMBED_DIM)

    def encode_demo(
        self,
        demo_chunks: torch.Tensor,
        demo_frame_pad: Optional[torch.Tensor] = None,
        chunk_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode `demo_chunks (B, M, 4, 2, 16, 768)` -> `M_d (B, M, K_slot, 768)`."""
        B, M, Tf, C, P, D = demo_chunks.shape
        x = (
            demo_chunks
            + self.demo_frame_pos_emb[:, :, :Tf]
            + self.cam_pos_emb.unsqueeze(2)
            + self.spatial_pos_emb.unsqueeze(2)
        ).reshape(B, M, Tf * C * P, D)
        tok_pad: Optional[torch.Tensor] = None
        if demo_frame_pad is not None:
            tok_pad = (
                demo_frame_pad[:, :, :, None, None]
                .expand(B, M, Tf, C, P)
                .reshape(B, M, Tf * C * P)
            )
        m_d = self.prompt_pooler(x, token_pad_mask=tok_pad, chunk_pad_mask=chunk_pad_mask)
        return m_d + self.slot_pos_emb

    def read_demo(
        self,
        h_q: torch.Tensor,
        *,
        demo_chunks: Optional[torch.Tensor] = None,
        demo_frame_pad: Optional[torch.Tensor] = None,
        chunk_pad_mask: Optional[torch.Tensor] = None,
        precomputed_demo: Optional[torch.Tensor] = None,
        no_demo: bool = False,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = h_q.shape[0]
        if no_demo:
            M = chunk_pad_mask.shape[1] if chunk_pad_mask is not None else 1
            z_ref = torch.zeros_like(h_q)
            weights = torch.zeros((B, M), device=h_q.device, dtype=torch.float32)
            sink_mass = torch.zeros((B,), device=h_q.device, dtype=torch.float32)
            return z_ref, weights, sink_mass

        if precomputed_demo is not None:
            m_d = precomputed_demo  # (B, M, K_slot, D)
        else:
            assert demo_chunks is not None
            m_d = self.encode_demo(
                demo_chunks, demo_frame_pad=demo_frame_pad, chunk_pad_mask=chunk_pad_mask
            )
        M = m_d.shape[1]
        K = self.latent_slots
        m_flat = m_d.reshape(B, M * K, EMBED_DIM)
        pad_flat = (
            chunk_pad_mask[:, :, None].expand(B, M, K).reshape(B, M * K)
            if chunk_pad_mask is not None
            else None
        )

        # ReferenceReader returns raw cross-attn weights (sinks stripped), so unnormalized sum = 1 - sink_mass
        z_ref, attn = self.reference_reader(
            m_flat,
            h_q,
            demo_pad_mask=pad_flat,
            need_weights=need_weights,
            average_attn_weights=True,
        )
        if attn is not None:
            # attn[-1]: (B, 64, M*K) -> mean over 64 queries -> (B, M, K) -> sum over K slots
            raw_slot = attn[-1].float().mean(dim=1)  # (B, M*K)
            demo_mass = raw_slot.sum(dim=-1)  # (B,)
            sink_mass = (1.0 - demo_mass).clamp(0.0, 1.0)
            chunk_w = raw_slot.reshape(B, M, K).sum(dim=-1)
            weights = chunk_w / chunk_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        else:
            sink_mass = torch.zeros((B,), device=h_q.device, dtype=torch.float32)
            if chunk_pad_mask is not None:
                valid = (~chunk_pad_mask).float()
                weights = valid / valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
            else:
                weights = torch.full((B, M), 1.0 / max(M, 1), device=h_q.device, dtype=torch.float32)
        return z_ref, weights, sink_mass

    def diffusion_loss(
        self,
        z_ref: torch.Tensor,
        h_q: torch.Tensor,
        actions_10d: torch.Tensor,
        *,
        noise: Optional[torch.Tensor] = None,
        pertub: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = actions_10d.shape[0]
        device = actions_10d.device
        a_norm = self.action_normalizer.normalize(actions_10d.float())
        if noise is None:
            noise = torch.randn_like(a_norm)
        if pertub is None:
            pertub = torch.randn_like(a_norm)
        if timesteps is None:
            timesteps = torch.randint(0, self.num_train_timesteps, (B,), device=device, dtype=torch.long)

        noisy = self.noise_scheduler.add_noise(a_norm, noise + self.input_pertub * pertub, timesteps)
        global_cond = self.visual_skip_cond(z_ref.to(dtype=h_q.dtype), h_q).to(dtype=noisy.dtype)
        pred = self.action_decoder(noisy, timesteps, global_cond=global_cond)
        return F.mse_loss(pred.float(), noise.float(), reduction="none").mean(dim=(1, 2))

    def forward(
        self,
        *,
        obs_4x4: torch.Tensor,
        demo_chunks: torch.Tensor,
        demo_frame_pad: Optional[torch.Tensor],
        chunk_pad_mask: Optional[torch.Tensor],
        actions_10d: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        pertub: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> Dict[str, torch.Tensor]:
        return self.compute_loss(
            obs_4x4=obs_4x4,
            demo_chunks=demo_chunks,
            demo_frame_pad=demo_frame_pad,
            chunk_pad_mask=chunk_pad_mask,
            actions_10d=actions_10d,
            noise=noise,
            pertub=pertub,
            timesteps=timesteps,
            need_weights=need_weights,
        )

    def compute_loss(
        self,
        *,
        obs_4x4: torch.Tensor,
        demo_chunks: torch.Tensor,
        demo_frame_pad: Optional[torch.Tensor],
        chunk_pad_mask: Optional[torch.Tensor],
        actions_10d: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        pertub: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> Dict[str, torch.Tensor]:
        h_q = self.encode_query(obs_4x4)
        z_ref, weights, sink_mass = self.read_demo(
            h_q,
            demo_chunks=demo_chunks,
            demo_frame_pad=demo_frame_pad,
            chunk_pad_mask=chunk_pad_mask,
            need_weights=need_weights,
        )
        per_sample = self.diffusion_loss(
            z_ref, h_q, actions_10d, noise=noise, pertub=pertub, timesteps=timesteps
        )
        loss = per_sample.mean()
        return {
            "loss": loss,
            "action_loss": loss,
            "weights": weights,
            "sink_mass": sink_mass,
        }

    @torch.inference_mode()
    def predict_action(
        self,
        obs_4x4: torch.Tensor,
        *,
        demo_chunks: Optional[torch.Tensor] = None,
        demo_frame_pad: Optional[torch.Tensor] = None,
        chunk_pad_mask: Optional[torch.Tensor] = None,
        precomputed_demo: Optional[torch.Tensor] = None,
        init_noise: Optional[torch.Tensor] = None,
        no_demo: bool = False,
        need_weights: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B = obs_4x4.shape[0]
        device = obs_4x4.device
        h_q = self.encode_query(obs_4x4)
        z_ref, weights, sink_mass = self.read_demo(
            h_q,
            demo_chunks=demo_chunks,
            demo_frame_pad=demo_frame_pad,
            chunk_pad_mask=chunk_pad_mask,
            precomputed_demo=precomputed_demo,
            no_demo=no_demo,
            need_weights=need_weights,
        )
        global_cond = self.visual_skip_cond(z_ref.to(dtype=h_q.dtype), h_q)

        traj = (
            init_noise.to(device=device, dtype=torch.float32).clone()
            if init_noise is not None
            else torch.randn((B, ACTION_HORIZON, ACTION_DIM_10D), device=device, dtype=torch.float32)
        )
        self.noise_scheduler.set_timesteps(self.num_inference_steps, device=device)
        for t in self.noise_scheduler.timesteps:
            t_b = t.expand(B) if t.ndim == 0 else t
            eps = self.action_decoder(
                traj.to(dtype=global_cond.dtype), t_b, global_cond=global_cond
            ).float()
            traj = self.noise_scheduler.step(eps, t, traj).prev_sample

        action_10d = self.action_normalizer.unnormalize(traj)
        return {
            "action_10d": action_10d,
            "weights": weights,
            "sink_mass": sink_mass,
        }
