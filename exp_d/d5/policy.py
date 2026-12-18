#!/usr/bin/env python3
"""D5 Asymmetric Resolution Policy (`16x16` Dense Query + `4x4` Frozen Demo) & Online 16x16 DINOv2 Encoder.

Architecture audit & controlled minimal diff over `D2CompactPolicy` (37.54M trainable):
  1. `OnlineDINOv2P16x16Encoder`:
       - Exact same frozen `Dinov2WithRegistersModel` (`dinov2-with-registers-base`, bf16) and
         exact same uint8 preprocessing (`opengl` vertical flip, bicubic antialias resize to 224x224,
         ImageNet mean/std) as `OnlineDINOv2P4x4Encoder`.
       - Returns raw dense `16x16` patch tokens `hidden[:, 5:, :]` -> `(N, 2, 256, 768)` FP16
         WITHOUT average-pooling back to `4x4`.
  2. Query-side 2D Positional Encoding Interpolation (ZERO extra params):
       - `query_spatial_pos_emb` keeps its exact `(1, 1, 1, 16, 768)` (`4x4`) learnable control grid
         and adapts to `16x16` via 2D bicubic interpolation (`F.interpolate(..., size=(16, 16),
         mode='bicubic', align_corners=False)`).
       - `reference_reader.prompt_current_obs_pos_emb` keeps its exact `(1, 4, 4, 4, 384)` (`24,576`
         params) learnable grid and adapts each of the 4 `(frame, cam)` views from `4x4 -> 16x16`
         via 2D bicubic interpolation -> `(1, 1024, 384)`.
  3. Reused Query/Demo Projections & 4-Layer `FactorizedQKNormReferenceReader16x16`:
       - Exact same `query_in_norm`, `query_in_proj (768->384)`, `slot_pos_emb (1, 1, 32, 768)`,
         `demo_in_norm`, `demo_in_proj (768->384)`, learnable `alpha_m (init=0.1)`, 4 attention sinks,
         and 4-layer Pre-LN `QK-RMSNorm` decoder (`d=384, h=8, ffn=1536`).
       - `demo_mode="chunk_32"` (`D5-E38B`, `D5-CellReuse`, `D5-Relation`): ingests frozen `(B, M, 32, 768)`
         Behavior Encoder chunks with `chunk_pos_emb (1, 50, 1, 384)`.
       - `demo_mode="raw_s4"` (`D5-Base`): ingests raw frozen 4x4 DINO stride-4 frames `(B, L_s4, 32, 768)`
         using the exact same `slot_pos_emb`, `demo_in_norm`, `demo_in_proj`, `alpha_m`, and factorized
         temporal pos emb `chunk_pos_emb[t // 4] + subframe_pos_emb[t % 4]` (`+1,536` params only).
       - Forces `SDPBackend.CUDNN_ATTENTION` on masked CUDA bf16 cross-attention (verified `mean_abs=7e-8`,
         2.6x speedup on `sm_120`).
  4. `DenseSpatialVisualSkipConditioner` (NO average-pooling back to 4x4, exact `global_cond=1536`):
       - Replaces each per-view `Linear(C, 12)` in `SlimSpatialVisualSkipConditioner` with a single
         position-preserving sub-patch `Conv2d(C, 12, kernel_size=4, stride=4)` (orthogonal row init).
       - Every sub-patch `(dy, dx) in {0..3}^2` inside each 4x4 macro-cell has its own distinct
         full-rank weight matrix, preserving fine 16x16 (~2 cm) alignment cues while keeping
         `global_cond_dim = 1536` and `ConditionalUnet1D` (`27.34M`) 100% unmodified.
       - Total trainable params: `38,368,491` (`38.37M`, `chunk_32`) / `38,370,027` (`38.37M`, `raw_s4`).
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
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModel

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5 import MAX_DEMO_LEN, NUM_ATTENTION_SINKS
from e5.actions import ActionNormalizer
from e5.bpp_compat import import_bpp_components
from e5.diffusion import DDIMScheduler

from exp_d.d0_1.p4x4_policy import (
    EXPECTED_NUM_REGISTERS,
    EXPECTED_PREFIX_TOKENS,
    EXPECTED_SEQ_LEN,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_SIZE,
    PATCH_SIZE,
    SRC_GRID,
    TGT_GRID,
)
from exp_d.d0_2_fix.policy import QKNormCrossAttention, QKNormTransformerDecoderLayer

from . import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    BASE_GRID_4,
    CHUNK_FRAMES_S4,
    COND_PROJ_DIM,
    DEFAULT_ALPHA_M_INIT,
    DINO_DIM,
    DINOV2_MODEL_DIR,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    GLOBAL_COND_DIM,
    MAX_PARAMS_LIMIT,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_PATCHES_16X16,
    NUM_QUERY_TOKENS_16X16,
    NUM_SPATIAL_TOKENS,
    QUERY_FRAMES,
    QUERY_VIEWS,
    READER_DIM,
    READER_HEADS,
    READER_LAYERS,
    SRC_GRID_16,
    TEMPORAL_STRIDE_S4,
    UNET_DIFFUSION_STEP_DIM,
    UNET_DOWN_DIMS,
    UNET_KERNEL_SIZE,
    UNET_N_GROUPS,
    query_cache_paths,
)

ConditionalUnet1D = import_bpp_components()["ConditionalUnet1D"]


def _interp_2d_pos_grid(pos_4x4: torch.Tensor, target_grid: int = SRC_GRID_16) -> torch.Tensor:
    """2D bicubic interpolation of `(N, 4, 4, D)` -> `(N, target_grid * target_grid, D)`."""
    N, H, W, D = pos_4x4.shape
    assert H == BASE_GRID_4 and W == BASE_GRID_4, f"Expected 4x4 grid, got {(H, W)}"
    x = pos_4x4.permute(0, 3, 1, 2).contiguous()  # (N, D, 4, 4)
    # Run bicubic interpolation in float32 for numerical consistency under bf16 autocast
    out = F.interpolate(
        x.float(),
        size=(target_grid, target_grid),
        mode="bicubic",
        align_corners=False,
    ).to(dtype=pos_4x4.dtype)
    return out.permute(0, 2, 3, 1).reshape(N, target_grid * target_grid, D)


class OnlineDINOv2P16x16Encoder(nn.Module):
    """Frozen DINOv2-reg-B/14 online encoder producing raw `16x16` spatial patches `(N, 2, 256, 768)`."""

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

    def train(self, mode: bool = True) -> "OnlineDINOv2P16x16Encoder":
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
        """Encode `(N, H, W, 3)` uint8 frames -> `(N, 256, 768)` raw 16x16 spatial patches."""
        n = int(imgs_nhwc.shape[0])
        out = torch.empty((n, NUM_PATCHES_16X16, DINO_DIM), device=self.device, dtype=out_dtype)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            b = end - start
            x = self.preprocess_uint8_nhwc(imgs_nhwc[start:end], convention=convention)
            hidden = self.backbone(pixel_values=x).last_hidden_state
            assert hidden.shape == (b, EXPECTED_SEQ_LEN, DINO_DIM)
            patches = hidden[:, EXPECTED_PREFIX_TOKENS:, :]  # (b, 256, 768)
            out[start:end] = patches.to(dtype=out_dtype)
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
        """Encode `(N, H, W, 3)` dual-camera uint8 frames -> `(N, 2, 256, 768)`."""
        c_av = self.encode_single_camera_uint8(
            agentview_nhwc, convention=convention, batch_size=batch_size, out_dtype=out_dtype
        )
        c_eh = self.encode_single_camera_uint8(
            eye_in_hand_nhwc, convention=convention, batch_size=batch_size, out_dtype=out_dtype
        )
        return torch.stack([c_av, c_eh], dim=1)


@torch.inference_mode()
def verify_p16x16_parity(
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
    """Verify:
      (1) Online `OnlineDINOv2P16x16Encoder` vs saved D5 16x16 Query cache, AND
      (2) Avg-pooling D5 16x16 cache `(16,16)->(4,4)` vs existing `p4x4` cache!
    """
    qpaths = query_cache_paths(benchmark)
    assert qpaths["feats"].is_file() and qpaths["meta"].is_file(), (
        f"Missing D5 16x16 cache for {benchmark}: {qpaths}"
    )
    qmeta = json.loads(qpaths["meta"].read_text())
    qmm = np.load(qpaths["feats"], mmap_mode="r")

    manifest = json.loads((Path(s4_cache_dir) / "episodes_manifest.json").read_text())
    man_by_gid = {int(e["ep_id"]): e for e in manifest["episodes"] if e["benchmark"] == benchmark}

    from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex

    p4_idx = P4x4ShardIndex(p4x4_cache_dir=p4x4_cache_dir, benchmark=benchmark)

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    enc = OnlineDINOv2P16x16Encoder(device=dev)

    online_cos, online_max = [], []
    pool4_cos, pool4_max = [], []
    checked = 0

    for ep_rec in qmeta["s5_episodes"]:
        if checked >= n_episodes:
            break
        gid = int(ep_rec["gid"])
        ln = int(ep_rec["length"])
        off_q = int(ep_rec["offset"])
        if ln <= max(frame_indices) // TEMPORAL_STRIDE_S4:
            continue
        me = man_by_gid[gid]
        idx_20 = np.asarray(frame_indices, dtype=np.int64)
        idx_s4 = idx_20 // TEMPORAL_STRIDE_S4

        with h5py.File(me["h5_path"], "r") as f:
            ep_g = f["data"][me["demo_key"]]
            conv = str(f["data"].attrs.get("macros_image_convention", me.get("convention", "opengl")))
            av = np.ascontiguousarray(ep_g["obs/agentview_rgb"][idx_20])
            eh = np.ascontiguousarray(ep_g["obs/eye_in_hand_rgb"][idx_20])

        online_16 = (
            enc.encode_dual_camera_uint8(av, eh, convention=conv, batch_size=64, out_dtype=torch.float16)
            .float()
            .cpu()
            .numpy()
        )
        cached_16 = np.array(qmm[off_q + idx_s4], dtype=np.float32, copy=True)

        diff_on = np.abs(online_16 - cached_16)
        cos_on = (online_16 * cached_16).sum(axis=-1) / (
            np.linalg.norm(online_16, axis=-1) * np.linalg.norm(cached_16, axis=-1) + 1e-8
        )
        online_cos.append(float(cos_on.mean()))
        online_max.append(float(diff_on.max()))

        # Check 16x16 -> 4x4 adaptive_avg_pool2d parity against existing p4x4 cache
        c16_t = torch.from_numpy(cached_16).view(-1, SRC_GRID, SRC_GRID, DINO_DIM).permute(0, 3, 1, 2)
        p4_from_16 = (
            F.adaptive_avg_pool2d(c16_t, (TGT_GRID, TGT_GRID))
            .permute(0, 2, 3, 1)
            .reshape(len(idx_s4), NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM)
            .numpy()
        )
        p4_rec = p4_idx.records_by_gid[gid]
        p4_mm = np.load(Path(p4x4_cache_dir) / p4_rec["patches_file"], mmap_mode="r")
        cached_4 = np.array(p4_mm[int(p4_rec["offset"]) + idx_s4], dtype=np.float32, copy=True)
        del p4_mm

        diff_p4 = np.abs(p4_from_16 - cached_4)
        cos_p4 = (p4_from_16 * cached_4).sum(axis=-1) / (
            np.linalg.norm(p4_from_16, axis=-1) * np.linalg.norm(cached_4, axis=-1) + 1e-8
        )
        pool4_cos.append(float(cos_p4.mean()))
        pool4_max.append(float(diff_p4.max()))
        checked += 1

    del qmm
    report = {
        "benchmark": benchmark,
        "episodes_checked": checked,
        "frames_checked": list(frame_indices),
        "online_vs_cache_16x16_cos": round(float(np.mean(online_cos)), 6),
        "online_vs_cache_16x16_max_abs": round(float(np.max(online_max)), 5),
        "pool4_vs_p4x4_cache_cos": round(float(np.mean(pool4_cos)), 6),
        "pool4_vs_p4x4_cache_max_abs": round(float(np.max(pool4_max)), 5),
        "min_cos_gate": min_cos_gate,
        "max_abs_gate": max_abs_gate,
    }
    passed = (
        report["online_vs_cache_16x16_cos"] >= min_cos_gate
        and report["online_vs_cache_16x16_max_abs"] <= max_abs_gate
        and report["pool4_vs_p4x4_cache_cos"] >= min_cos_gate
        and report["pool4_vs_p4x4_cache_max_abs"] <= max_abs_gate
    )
    report["passed"] = bool(passed)
    if not passed:
        raise RuntimeError(f"D5 p16x16 Parity Gate FAILED: {json.dumps(report)}")
    return report


class FastQKNormCrossAttention(QKNormCrossAttention):
    """Exact QKNormCrossAttention that forces cuDNN SDPA on masked CUDA bf16/fp16 calls (2.6x faster)."""

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        *,
        key_padding_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
        average_attn_weights: bool = True,
        return_diagnostics: bool = False,
        num_sink_tokens: int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Dict[str, float]]]:
        if (
            (not need_weights)
            and (not return_diagnostics)
            and query.is_cuda
            and query.dtype in (torch.bfloat16, torch.float16)
            and key_padding_mask is not None
        ):
            B, L_q, D = query.shape
            L_m = memory.shape[1]
            q = self.q_proj(query).view(B, L_q, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(memory).view(B, L_m, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(memory).view(B, L_m, self.num_heads, self.head_dim).transpose(1, 2)
            q = self.q_norm(q)
            k = self.k_norm(k)
            sdpa_mask = (~key_padding_mask)[:, None, None, :]
            try:
                with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
                    out = F.scaled_dot_product_attention(
                        q,
                        k,
                        v,
                        attn_mask=sdpa_mask,
                        dropout_p=self.attn_dropout if self.training else 0.0,
                    )
            except RuntimeError:
                out = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=sdpa_mask,
                    dropout_p=self.attn_dropout if self.training else 0.0,
                )
            out = out.transpose(1, 2).contiguous().view(B, L_q, D)
            out = self.out_proj(out)
            return out, None, None
        return super().forward(
            query,
            memory,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            average_attn_weights=average_attn_weights,
            return_diagnostics=return_diagnostics,
            num_sink_tokens=num_sink_tokens,
        )


class FastQKNormTransformerDecoderLayer(QKNormTransformerDecoderLayer):
    """Exact QKNormTransformerDecoderLayer using `FastQKNormCrossAttention`."""

    def __init__(
        self,
        d_model: int = READER_DIM,
        nhead: int = READER_HEADS,
        dim_feedforward: int = 4 * READER_DIM,
        dropout: float = 0.1,
        use_qk_rmsnorm: bool = True,
    ):
        super().__init__(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            use_qk_rmsnorm=use_qk_rmsnorm,
        )
        self.cross_attn = FastQKNormCrossAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            use_qk_rmsnorm=use_qk_rmsnorm,
        )


class FactorizedQKNormReferenceReader16x16(nn.Module):
    """4-layer Pre-LN QK-RMSNorm ReferenceReader adapted to 16x16 Query via 2D bicubic pos interpolation.

    Supports both:
      - `demo_mode="chunk_32"`: `(B, M * 32, D)` chunk-compressed demo tokens with `chunk_pos_emb`.
      - `demo_mode="raw_s4"`:   `(B, L_s4 * 32, D)` raw stride-4 demo frames with factorized
        `chunk_pos_emb[t // 4] + subframe_pos_emb[t % 4]` (preserving exact temporal order up to 200 s4 frames).
    """

    def __init__(
        self,
        embed_dim: int = READER_DIM,
        num_layers: int = READER_LAYERS,
        num_heads: int = READER_HEADS,
        max_chunks: int = MAX_DEMO_LEN,
        tokens_per_step: int = NUM_SPATIAL_TOKENS,
        query_views: int = QUERY_VIEWS,
        query_grid: int = SRC_GRID_16,
        demo_mode: str = "chunk_32",
        dropout: float = 0.1,
        use_attention_sink: bool = True,
        num_attention_sink_tokens: int = NUM_ATTENTION_SINKS,
        use_qk_rmsnorm: bool = True,
    ):
        super().__init__()
        assert demo_mode in ("chunk_32", "raw_s4"), f"Unknown demo_mode={demo_mode!r}"
        self.embed_dim = int(embed_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.max_chunks = int(max_chunks)
        self.tokens_per_step = int(tokens_per_step)
        self.query_views = int(query_views)
        self.query_grid = int(query_grid)
        self.num_query_tokens = self.query_views * self.query_grid * self.query_grid
        self.demo_mode = str(demo_mode)
        self.max_demo_steps = (
            self.max_chunks * CHUNK_FRAMES_S4 if self.demo_mode == "raw_s4" else self.max_chunks
        )
        self.use_attention_sink = bool(use_attention_sink)
        self.num_attention_sink_tokens = int(num_attention_sink_tokens) if self.use_attention_sink else 0
        self.use_qk_rmsnorm = bool(use_qk_rmsnorm)

        self.layers = nn.ModuleList(
            [
                FastQKNormTransformerDecoderLayer(
                    d_model=self.embed_dim,
                    nhead=self.num_heads,
                    dim_feedforward=4 * self.embed_dim,
                    dropout=float(dropout),
                    use_qk_rmsnorm=self.use_qk_rmsnorm,
                )
                for _ in range(self.num_layers)
            ]
        )
        # Factorized temporal pos emb (1, MAX_DEMO_LEN=50, 1, D) — identical to D2
        self.chunk_pos_emb = nn.Parameter(torch.empty(1, self.max_chunks, 1, self.embed_dim))
        if self.demo_mode == "raw_s4":
            self.subframe_pos_emb: Optional[nn.Parameter] = nn.Parameter(
                torch.empty(1, CHUNK_FRAMES_S4, 1, self.embed_dim)
            )
        else:
            self.register_parameter("subframe_pos_emb", None)

        # Base 4x4 query pos emb per view (4, 4, 4, D) -> 24,576 params (exact match to D2's (1, 64, 384)),
        # adapted to 16x16 via 2D bicubic interpolation!
        self.prompt_current_obs_pos_emb_4x4 = nn.Parameter(
            torch.empty(self.query_views, BASE_GRID_4, BASE_GRID_4, self.embed_dim)
        )
        if self.use_attention_sink:
            self.attention_sink_tokens = nn.Parameter(
                torch.empty(1, self.num_attention_sink_tokens, self.embed_dim)
            )
        else:
            self.attention_sink_tokens = None

        self.init_weights()

    def init_weights(self) -> None:
        for layer in self.layers:
            layer.init_weights()
        nn.init.normal_(self.chunk_pos_emb, mean=0.0, std=0.02)
        if self.subframe_pos_emb is not None:
            nn.init.normal_(self.subframe_pos_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.prompt_current_obs_pos_emb_4x4, mean=0.0, std=0.02)
        if self.attention_sink_tokens is not None:
            nn.init.normal_(self.attention_sink_tokens, mean=0.0, std=0.02)

    def get_query_pos_emb(self) -> torch.Tensor:
        """Interpolate `(4, 4, 4, D)` -> `(1, 1024, D)` via 2D bicubic interpolation."""
        interp = _interp_2d_pos_grid(self.prompt_current_obs_pos_emb_4x4, target_grid=self.query_grid)
        return interp.reshape(1, self.num_query_tokens, self.embed_dim)

    def get_demo_time_pos_emb(self, T_steps: int) -> torch.Tensor:
        """Return `(1, T_steps, 1, D)` temporal positional embedding."""
        if T_steps > self.max_demo_steps:
            raise ValueError(f"Demo steps {T_steps} exceeds max_demo_steps {self.max_demo_steps}")
        if self.demo_mode == "chunk_32":
            return self.chunk_pos_emb[:, :T_steps, :, :]
        assert self.subframe_pos_emb is not None
        idx = torch.arange(T_steps, device=self.chunk_pos_emb.device, dtype=torch.long)
        c_idx = idx // CHUNK_FRAMES_S4
        f_idx = idx % CHUNK_FRAMES_S4
        return self.chunk_pos_emb[:, c_idx, :, :] + self.subframe_pos_emb[:, f_idx, :, :]

    def forward(
        self,
        M_d: torch.Tensor,
        h_q: torch.Tensor,
        *,
        demo_pad_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
        average_attn_weights: bool = True,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]] | Tuple[torch.Tensor, Optional[torch.Tensor], List[Dict[str, float]]]:
        B, P, D = M_d.shape
        K = self.tokens_per_step
        assert P % K == 0, f"Memory len {P} not divisible by tokens_per_step={K}"
        T_steps = P // K
        if h_q.shape != (B, self.num_query_tokens, D):
            raise ValueError(f"Expected h_q ({B}, {self.num_query_tokens}, {D}), got {tuple(h_q.shape)}")

        t_pos = self.get_demo_time_pos_emb(T_steps).expand(1, T_steps, K, D).reshape(1, P, D)
        memory = M_d + t_pos
        mask = demo_pad_mask
        n_sinks = self.num_attention_sink_tokens
        if self.attention_sink_tokens is not None:
            sink = self.attention_sink_tokens.expand(B, n_sinks, D)
            memory = torch.cat([sink, memory], dim=1)
            if mask is not None:
                sink_mask = torch.zeros((B, n_sinks), device=mask.device, dtype=torch.bool)
                mask = torch.cat([sink_mask, mask], dim=1)

        x = h_q + self.get_query_pos_emb()
        attn_list: List[torch.Tensor] = []
        diag_list: List[Dict[str, float]] = []

        for l_idx, layer in enumerate(self.layers):
            x, ca_w, diag = layer(
                x,
                memory,
                memory_key_padding_mask=mask,
                need_weights=need_weights,
                average_attn_weights=average_attn_weights,
                return_diagnostics=return_diagnostics,
                num_sink_tokens=n_sinks,
            )
            if need_weights and ca_w is not None:
                attn_list.append(ca_w[..., n_sinks:] if n_sinks > 0 else ca_w)
            if return_diagnostics and diag is not None:
                diag["layer"] = l_idx
                diag_list.append(diag)

        attn_out = torch.stack(attn_list, dim=0) if need_weights else None
        if return_diagnostics:
            return x, attn_out, diag_list
        return x, attn_out


class DenseSpatialVisualSkipConditioner(nn.Module):
    """Position-preserving sub-patch conditioner mapping dense `16x16` `(z_ref, h_q_raw) -> global_cond (B, 1536)`.

    Zero average-pooling back to 4x4: each of the 4 `(frame, cam)` views uses a single strided
    `Conv2d(C, proj_dim=12, kernel_size=4, stride=4)` with orthogonal row initialization.
    Every `(dy, dx) in {0..3}^2` sub-patch inside each 4x4 macro-cell has its own distinct full-rank
    linear projection (`384D` for `z_ref`, `768D` for `LN(h_q_raw)`), preserving sub-cell (~2 cm)
    spatial geometry while keeping `global_cond_dim = 1536` so `ConditionalUnet1D` stays 100% unmodified.
    """

    def __init__(
        self,
        num_views: int = QUERY_VIEWS,
        query_grid: int = SRC_GRID_16,
        macro_grid: int = BASE_GRID_4,
        z_dim: int = READER_DIM,
        h_dim: int = DINO_DIM,
        proj_dim: int = COND_PROJ_DIM,
    ):
        super().__init__()
        assert query_grid % macro_grid == 0
        self.num_views = int(num_views)
        self.query_grid = int(query_grid)
        self.macro_grid = int(macro_grid)
        self.sub_k = self.query_grid // self.macro_grid  # 4
        self.num_patches = self.query_grid * self.query_grid  # 256
        self.z_dim = int(z_dim)
        self.h_dim = int(h_dim)
        self.proj_dim = int(proj_dim)
        self.out_dim = 2 * self.num_views * (self.macro_grid * self.macro_grid) * self.proj_dim  # 1536

        self.z_projs = nn.ModuleList(
            [
                nn.Conv2d(self.z_dim, self.proj_dim, kernel_size=self.sub_k, stride=self.sub_k, bias=True)
                for _ in range(self.num_views)
            ]
        )
        self.h_norm = nn.LayerNorm(self.h_dim)
        self.h_projs = nn.ModuleList(
            [
                nn.Conv2d(self.h_dim, self.proj_dim, kernel_size=self.sub_k, stride=self.sub_k, bias=True)
                for _ in range(self.num_views)
            ]
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in (*self.z_projs, *self.h_projs):
            # Orthonormal rows across `(C * sub_k * sub_k)` matching SlimSpatialVisualSkipConditioner scale
            w_flat = mod.weight.view(self.proj_dim, -1)
            nn.init.orthogonal_(w_flat)
            nn.init.zeros_(mod.bias)

    def forward(self, z_ref: torch.Tensor, h_q_raw: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_ref  : `(B, 1024, z_dim=384)`
            h_q_raw: `(B, 1024, h_dim=768)`
        Returns:
            global_cond: `(B, 1536)`
        """
        B = z_ref.shape[0]
        G = self.query_grid
        z_v = z_ref.view(B, self.num_views, G, G, self.z_dim).permute(0, 1, 4, 2, 3).contiguous()
        h_v = (
            self.h_norm(h_q_raw)
            .view(B, self.num_views, G, G, self.h_dim)
            .permute(0, 1, 4, 2, 3)
            .contiguous()
        )
        z_parts = [
            proj(z_v[:, k]).permute(0, 2, 3, 1).reshape(B, -1)
            for k, proj in enumerate(self.z_projs)
        ]
        h_parts = [
            proj(h_v[:, k]).permute(0, 2, 3, 1).reshape(B, -1)
            for k, proj in enumerate(self.h_projs)
        ]
        return torch.cat([*z_parts, *h_parts], dim=-1)


class D5AsymmetricPolicy(nn.Module):
    """D5 Asymmetric Resolution Policy: `16x16` Dense Query (`1,024` tokens) + `4x4` Frozen Demo (`32/step`)."""

    def __init__(
        self,
        *,
        action_normalizer: ActionNormalizer,
        demo_mode: str = "chunk_32",
        latent_slots: int = NUM_SPATIAL_TOKENS,
        reader_dim: int = READER_DIM,
        reader_heads: int = READER_HEADS,
        reader_layers: int = READER_LAYERS,
        cond_proj_dim: int = COND_PROJ_DIM,
        unet_down_dims: Sequence[int] = UNET_DOWN_DIMS,
        diffusion_step_embed_dim: int = UNET_DIFFUSION_STEP_DIM,
        kernel_size: int = UNET_KERNEL_SIZE,
        n_groups: int = UNET_N_GROUPS,
        dropout: float = 0.1,
        num_train_timesteps: int = 50,
        num_inference_steps: int = 16,
        input_pertub: float = 0.1,
        use_query_in_norm: bool = True,
        use_demo_in_norm: bool = True,
        demo_alpha_init: Optional[float] = DEFAULT_ALPHA_M_INIT,
        use_qk_rmsnorm: bool = True,
        max_params_limit: Optional[int] = MAX_PARAMS_LIMIT,
    ):
        super().__init__()
        assert demo_mode in ("chunk_32", "raw_s4"), f"Unknown demo_mode={demo_mode!r}"
        self.action_normalizer = action_normalizer
        self.demo_mode = str(demo_mode)
        self.latent_slots = int(latent_slots)
        self.reader_dim = int(reader_dim)
        self.reader_heads = int(reader_heads)
        self.reader_layers = int(reader_layers)
        self.cond_proj_dim = int(cond_proj_dim)
        self.unet_down_dims = tuple(int(x) for x in unet_down_dims)
        self.num_train_timesteps = int(num_train_timesteps)
        self.num_inference_steps = int(num_inference_steps)
        self.input_pertub = float(input_pertub)
        self.use_query_in_norm = bool(use_query_in_norm)
        self.use_demo_in_norm = bool(use_demo_in_norm)
        self.demo_alpha_init = float(demo_alpha_init) if demo_alpha_init is not None else None
        self.use_qk_rmsnorm = bool(use_qk_rmsnorm)

        # 1a. Unbound query-side factorized pos embs (exact same parameter shapes as D2;
        #     `query_spatial_pos_emb` 4x4 grid is 2D bicubic-interpolated to 16x16 on forward!)
        self.query_frame_pos_emb = nn.Parameter(torch.empty(1, QUERY_FRAMES, 1, 1, DINO_DIM))
        self.query_cam_pos_emb = nn.Parameter(torch.empty(1, 1, NUM_CAMERAS, 1, DINO_DIM))
        self.query_spatial_pos_emb = nn.Parameter(torch.empty(1, 1, 1, NUM_PATCHES_4X4, DINO_DIM))
        for p in (self.query_frame_pos_emb, self.query_cam_pos_emb, self.query_spatial_pos_emb):
            nn.init.normal_(p, mean=0.0, std=0.02)

        # 1b. Shared demo spatial slot pos emb `(1, 1, 32, 768)` encoding `(cam, 4x4 cell)`
        self.slot_pos_emb = nn.Parameter(torch.empty(1, 1, self.latent_slots, DINO_DIM))
        nn.init.normal_(self.slot_pos_emb, mean=0.0, std=0.02)

        # 2. Reused public alignment projections (768 -> 384) + learnable scalar `alpha_m`
        self.query_in_norm: nn.Module = nn.LayerNorm(DINO_DIM) if self.use_query_in_norm else nn.Identity()
        self.demo_in_norm: nn.Module = nn.LayerNorm(DINO_DIM) if self.use_demo_in_norm else nn.Identity()
        self.query_in_proj = nn.Linear(DINO_DIM, self.reader_dim)
        self.demo_in_proj = nn.Linear(DINO_DIM, self.reader_dim)
        for lin in (self.query_in_proj, self.demo_in_proj):
            nn.init.orthogonal_(lin.weight)
            nn.init.zeros_(lin.bias)

        if self.demo_alpha_init is not None:
            self.alpha_m: Optional[nn.Parameter] = nn.Parameter(
                torch.tensor(self.demo_alpha_init, dtype=torch.float32)
            )
        else:
            self.register_parameter("alpha_m", None)

        # 3. 4-layer Factorized QK-RMSNorm ReferenceReader (1,024 query tokens)
        self.reference_reader = FactorizedQKNormReferenceReader16x16(
            embed_dim=self.reader_dim,
            num_layers=self.reader_layers,
            num_heads=self.reader_heads,
            max_chunks=MAX_DEMO_LEN,
            tokens_per_step=self.latent_slots,
            query_views=QUERY_VIEWS,
            query_grid=SRC_GRID_16,
            demo_mode=self.demo_mode,
            dropout=float(dropout),
            use_attention_sink=True,
            num_attention_sink_tokens=NUM_ATTENTION_SINKS,
            use_qk_rmsnorm=self.use_qk_rmsnorm,
        )

        # 4. Dense position-preserving visual skip conditioner -> global_cond_dim = 1536
        self.visual_skip_cond = DenseSpatialVisualSkipConditioner(
            num_views=QUERY_VIEWS,
            query_grid=SRC_GRID_16,
            macro_grid=BASE_GRID_4,
            z_dim=self.reader_dim,
            h_dim=DINO_DIM,
            proj_dim=self.cond_proj_dim,
        )
        self.global_cond_dim = int(self.visual_skip_cond.out_dim)
        if self.cond_proj_dim == COND_PROJ_DIM:
            assert self.global_cond_dim == GLOBAL_COND_DIM

        # 5. Unmodified ConditionalUnet1D ([128, 256, 512], global_cond_dim=1536)
        self.action_decoder = ConditionalUnet1D(
            input_dim=ACTION_DIM_10D,
            local_cond_dim=None,
            global_cond_dim=self.global_cond_dim,
            diffusion_step_embed_dim=int(diffusion_step_embed_dim),
            down_dims=list(self.unet_down_dims),
            kernel_size=int(kernel_size),
            n_groups=int(n_groups),
            cond_predict_scale=True,
        )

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

        if max_params_limit is not None:
            tot = self.parameter_summary()["total_trainable"]
            assert tot <= int(max_params_limit), (
                f"D5AsymmetricPolicy trainable params {tot:,} exceeds limit {int(max_params_limit):,}!"
            )

    def parameter_summary(self) -> Dict[str, Any]:
        q_pos_n = sum(
            p.numel()
            for p in (
                self.query_frame_pos_emb,
                self.query_cam_pos_emb,
                self.query_spatial_pos_emb,
                self.slot_pos_emb,
            )
            if p is not None and p.requires_grad
        )
        proj_n = sum(
            p.numel()
            for m in (self.query_in_norm, self.query_in_proj, self.demo_in_norm, self.demo_in_proj)
            for p in m.parameters()
            if p.requires_grad
        ) + (self.alpha_m.numel() if (self.alpha_m is not None and self.alpha_m.requires_grad) else 0)
        read_n = sum(p.numel() for p in self.reference_reader.parameters() if p.requires_grad)
        cond_n = sum(p.numel() for p in self.visual_skip_cond.parameters() if p.requires_grad)
        unet_n = sum(p.numel() for p in self.action_decoder.parameters() if p.requires_grad)
        tot = q_pos_n + proj_n + read_n + cond_n + unet_n
        actual_tot = sum(p.numel() for p in self.parameters() if p.requires_grad)
        assert tot == actual_tot, f"Param accounting mismatch: {tot} != {actual_tot}"
        return {
            "query_and_slot_pos_emb": q_pos_n,
            "reader_in_proj": proj_n,
            "reference_reader": read_n,
            "visual_skip_cond": cond_n,
            "action_decoder": unet_n,
            "total_trainable": tot,
        }

    def format_parameter_table(self) -> str:
        ps = self.parameter_summary()
        tot = ps["total_trainable"]
        rows = [
            ("query_and_slot_pos_emb (2D-interp 4x4->16x16 + slot32)", ps["query_and_slot_pos_emb"]),
            (
                f"reader_in_proj (qLN={self.use_query_in_norm}, dLN={self.use_demo_in_norm}, alpha_m={self.demo_alpha_init})",
                ps["reader_in_proj"],
            ),
            (
                f"reference_reader ({self.reader_layers}L, d={self.reader_dim}, h={self.reader_heads}, mode={self.demo_mode})",
                ps["reference_reader"],
            ),
            (f"visual_skip_cond (Dense Conv4x4 -> {self.global_cond_dim})", ps["visual_skip_cond"]),
            (
                f"action_decoder (ConditionalUnet1D {list(self.unet_down_dims)}, cond={self.global_cond_dim})",
                ps["action_decoder"],
            ),
        ]
        lines = [f"[D5 Asymmetric Policy Parameter Breakdown | demo_mode={self.demo_mode}]"]
        for label, n in rows:
            lines.append(f"  - {label:64s}: {n:11,d} ({n/1e6:6.3f}M, {100.0*n/max(tot,1):5.1f}%)")
        lines.append(f"  => {'TOTAL TRAINABLE':63s}: {tot:11,d} ({tot/1e6:6.3f}M)")
        return "\n".join(lines)

    def get_query_spatial_pos_16x16(self) -> torch.Tensor:
        """2D bicubic interpolation of `query_spatial_pos_emb (1,1,1,16,768)` -> `(1,1,1,256,768)`."""
        base = self.query_spatial_pos_emb.view(1, BASE_GRID_4, BASE_GRID_4, DINO_DIM)
        interp = _interp_2d_pos_grid(base, target_grid=SRC_GRID_16)  # (1, 256, 768)
        return interp.view(1, 1, 1, NUM_PATCHES_16X16, DINO_DIM)

    def encode_query(self, obs_16x16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode `obs_16x16 (B, 2, 2, 256, 768)` -> `h_q_raw (B, 1024, 768)`, `h_q_reader (B, 1024, 384)`."""
        B = obs_16x16.shape[0]
        assert obs_16x16.shape[1:] == (QUERY_FRAMES, NUM_CAMERAS, NUM_PATCHES_16X16, DINO_DIM), (
            f"Expected (B, 2, 2, 256, 768), got {tuple(obs_16x16.shape)}"
        )
        sp_pos = self.get_query_spatial_pos_16x16()
        h_q_raw = (
            obs_16x16
            + self.query_frame_pos_emb
            + self.query_cam_pos_emb
            + sp_pos
        ).reshape(B, NUM_QUERY_TOKENS_16X16, DINO_DIM)
        h_q_reader = self.query_in_proj(self.query_in_norm(h_q_raw))
        return h_q_raw, h_q_reader

    def project_demo_tokens(
        self,
        m_d_768: torch.Tensor,
        demo_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Project `(B, T_steps, 32, 768)` demo tokens (chunks or raw s4 frames) -> `(B, T_steps, 32, 384)`."""
        m_d_in = m_d_768 + self.slot_pos_emb
        m_d = self.demo_in_proj(self.demo_in_norm(m_d_in))
        if self.alpha_m is not None:
            m_d = m_d * self.alpha_m
        if demo_pad_mask is not None:
            m_d = m_d.masked_fill(demo_pad_mask[:, :, None, None], 0.0)
        return m_d

    def _aggregate_chunk_weights(self, step_weights: torch.Tensor) -> torch.Tensor:
        """Aggregate step weights `(B, T_steps)` into 16-frame chunk weights `(B, M)` for matched comparison."""
        if self.demo_mode == "chunk_32":
            return step_weights
        B, T = step_weights.shape
        rem = T % CHUNK_FRAMES_S4
        if rem != 0:
            pad = CHUNK_FRAMES_S4 - rem
            w = F.pad(step_weights, (0, pad), value=0.0)
        else:
            w = step_weights
        cw = w.view(B, -1, CHUNK_FRAMES_S4).sum(dim=-1)
        return cw / cw.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    def read_demo(
        self,
        h_q_reader: torch.Tensor,
        *,
        demo_pad_mask: Optional[torch.Tensor] = None,
        precomputed_demo_768: Optional[torch.Tensor] = None,
        precomputed_demo: Optional[torch.Tensor] = None,
        no_demo: bool = False,
        need_weights: bool = False,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Dict[str, float]]]:
        B = h_q_reader.shape[0]
        if no_demo:
            T = demo_pad_mask.shape[1] if demo_pad_mask is not None else 1
            z_ref = torch.zeros_like(h_q_reader)
            weights = torch.zeros((B, T), device=h_q_reader.device, dtype=torch.float32)
            sink_mass = torch.zeros((B,), device=h_q_reader.device, dtype=torch.float32)
            if return_diagnostics:
                return z_ref, weights, sink_mass, []
            return z_ref, weights, sink_mass

        if precomputed_demo is not None:
            m_d = precomputed_demo  # already projected (B, T_steps, 32, 384)
        else:
            assert precomputed_demo_768 is not None
            m_d = self.project_demo_tokens(precomputed_demo_768, demo_pad_mask=demo_pad_mask)

        T_steps = m_d.shape[1]
        K = self.latent_slots
        m_flat = m_d.reshape(B, T_steps * K, self.reader_dim)
        pad_flat = (
            demo_pad_mask[:, :, None].expand(B, T_steps, K).reshape(B, T_steps * K)
            if demo_pad_mask is not None
            else None
        )

        rr_out = self.reference_reader(
            m_flat,
            h_q_reader,
            demo_pad_mask=pad_flat,
            need_weights=need_weights,
            average_attn_weights=True,
            return_diagnostics=return_diagnostics,
        )
        if return_diagnostics:
            z_ref, attn, diag_list = rr_out
        else:
            z_ref, attn = rr_out
            diag_list = []

        if attn is not None:
            raw_slot = attn[-1].float().mean(dim=1)  # (B, T_steps*K)
            demo_mass = raw_slot.sum(dim=-1)
            sink_mass = (1.0 - demo_mass).clamp(0.0, 1.0)
            step_w = raw_slot.reshape(B, T_steps, K).sum(dim=-1)
            weights = step_w / step_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        else:
            sink_mass = torch.zeros((B,), device=h_q_reader.device, dtype=torch.float32)
            if demo_pad_mask is not None:
                valid = (~demo_pad_mask).float()
                weights = valid / valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
            else:
                weights = torch.full(
                    (B, T_steps), 1.0 / max(T_steps, 1), device=h_q_reader.device, dtype=torch.float32
                )

        if return_diagnostics:
            return z_ref, weights, sink_mass, diag_list
        return z_ref, weights, sink_mass

    def diffusion_loss(
        self,
        z_ref: torch.Tensor,
        h_q_raw: torch.Tensor,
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
            timesteps = torch.randint(
                0, self.num_train_timesteps, (B,), device=device, dtype=torch.long
            )

        noisy = self.noise_scheduler.add_noise(a_norm, noise + self.input_pertub * pertub, timesteps)
        global_cond = self.visual_skip_cond(z_ref.to(dtype=h_q_raw.dtype), h_q_raw).to(
            dtype=noisy.dtype
        )
        pred = self.action_decoder(noisy, timesteps, global_cond=global_cond)
        return F.mse_loss(pred.float(), noise.float(), reduction="none").mean(dim=(1, 2))

    def compute_loss(
        self,
        *,
        obs_16x16: torch.Tensor,
        actions_10d: torch.Tensor,
        demo_pad_mask: Optional[torch.Tensor] = None,
        precomputed_demo_768: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        pertub: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> Dict[str, torch.Tensor]:
        h_q_raw, h_q_reader = self.encode_query(obs_16x16)
        z_ref, weights, sink_mass = self.read_demo(
            h_q_reader,
            demo_pad_mask=demo_pad_mask,
            precomputed_demo_768=precomputed_demo_768,
            need_weights=need_weights,
        )
        per_sample = self.diffusion_loss(
            z_ref, h_q_raw, actions_10d, noise=noise, pertub=pertub, timesteps=timesteps
        )
        loss = per_sample.mean()
        chunk_weights = self._aggregate_chunk_weights(weights)
        return {
            "loss": loss,
            "action_loss": loss,
            "weights": weights,
            "chunk_weights": chunk_weights,
            "sink_mass": sink_mass,
        }

    def forward(self, **kwargs: Any) -> Dict[str, torch.Tensor]:
        return self.compute_loss(**kwargs)

    def diagnose_reader(
        self,
        *,
        obs_16x16: torch.Tensor,
        actions_10d: torch.Tensor,
        demo_pad_mask: Optional[torch.Tensor] = None,
        precomputed_demo_768: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Compute per-layer Q/K/V norms, attention entropy, sink mass, and sink token gradient."""
        was_training = self.training
        self.eval()
        self.zero_grad(set_to_none=True)
        with torch.enable_grad():
            h_q_raw, h_q_reader = self.encode_query(obs_16x16)
            assert precomputed_demo_768 is not None
            m_d = self.project_demo_tokens(precomputed_demo_768, demo_pad_mask=demo_pad_mask)
            valid_md = (
                m_d[~demo_pad_mask] if demo_pad_mask is not None else m_d.reshape(-1, self.reader_dim)
            )
            md_std = float(valid_md.detach().float().std().item())
            hq_std = float(h_q_reader.detach().float().std().item())

            z_ref, weights, sink_mass, layer_diags = self.read_demo(
                h_q_reader,
                demo_pad_mask=demo_pad_mask,
                precomputed_demo=m_d,
                need_weights=True,
                return_diagnostics=True,
            )
            chunk_weights = self._aggregate_chunk_weights(weights)
            loss = self.diffusion_loss(z_ref, h_q_raw, actions_10d).mean()
            loss.backward()

            sink_grad_norm = 0.0
            sink_param_norm = 0.0
            if self.reference_reader.attention_sink_tokens is not None:
                st = self.reference_reader.attention_sink_tokens
                sink_param_norm = float(st.detach().float().norm().item())
                if st.grad is not None:
                    sink_grad_norm = float(st.grad.detach().float().norm().item())

            alpha_val = float(self.alpha_m.detach().item()) if self.alpha_m is not None else None
            alpha_grad = (
                float(self.alpha_m.grad.detach().item())
                if (self.alpha_m is not None and self.alpha_m.grad is not None)
                else None
            )
        self.zero_grad(set_to_none=True)
        if was_training:
            self.train()
        return {
            "demo_mode": self.demo_mode,
            "num_query_tokens": NUM_QUERY_TOKENS_16X16,
            "sample_demo_steps": int(precomputed_demo_768.shape[1]),
            "sample_demo_tokens": int(precomputed_demo_768.shape[1] * self.latent_slots),
            "hq_reader_std": round(hq_std, 4),
            "md_reader_std": round(md_std, 4),
            "alpha_m": round(alpha_val, 5) if alpha_val is not None else None,
            "alpha_m_grad": round(alpha_grad, 6) if alpha_grad is not None else None,
            "sink_param_norm": round(sink_param_norm, 5),
            "sink_grad_norm": round(sink_grad_norm, 6),
            "last_layer_sink_mass": round(float(sink_mass.mean().item()), 5),
            "last_layer_max_w": round(float(weights.max(dim=-1).values.mean().item()), 5),
            "last_layer_chunk_max_w": round(float(chunk_weights.max(dim=-1).values.mean().item()), 5),
            "layers": layer_diags,
        }

    @torch.inference_mode()
    def predict_action(
        self,
        obs_16x16: torch.Tensor,
        *,
        demo_pad_mask: Optional[torch.Tensor] = None,
        precomputed_demo_768: Optional[torch.Tensor] = None,
        precomputed_demo: Optional[torch.Tensor] = None,
        init_noise: Optional[torch.Tensor] = None,
        no_demo: bool = False,
        need_weights: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B = obs_16x16.shape[0]
        device = obs_16x16.device
        h_q_raw, h_q_reader = self.encode_query(obs_16x16)
        z_ref, weights, sink_mass = self.read_demo(
            h_q_reader,
            demo_pad_mask=demo_pad_mask,
            precomputed_demo_768=precomputed_demo_768,
            precomputed_demo=precomputed_demo,
            no_demo=no_demo,
            need_weights=need_weights,
        )
        chunk_weights = self._aggregate_chunk_weights(weights)
        global_cond = self.visual_skip_cond(z_ref.to(dtype=h_q_raw.dtype), h_q_raw)

        traj = (
            init_noise.to(device=device, dtype=torch.float32).clone()
            if init_noise is not None
            else torch.randn(
                (B, ACTION_HORIZON, ACTION_DIM_10D), device=device, dtype=torch.float32
            )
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
            "chunk_weights": chunk_weights,
            "sink_mass": sink_mass,
        }


def load_d5_policy_from_ckpt(
    ckpt_path: Path | str,
    device: torch.device | str = "cuda",
) -> Tuple[D5AsymmetricPolicy, Dict[str, Any]]:
    pl = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    an = pl["action_normalizer"]
    normalizer = ActionNormalizer(scale=an["scale"], offset=an["offset"])
    policy = D5AsymmetricPolicy(
        action_normalizer=normalizer,
        demo_mode=str(cfg.get("demo_mode", "chunk_32")),
        latent_slots=int(cfg.get("latent_slots", NUM_SPATIAL_TOKENS)),
        reader_dim=int(cfg.get("reader_dim", READER_DIM)),
        reader_heads=int(cfg.get("reader_heads", READER_HEADS)),
        reader_layers=int(cfg.get("reader_layers", READER_LAYERS)),
        cond_proj_dim=int(cfg.get("cond_proj_dim", COND_PROJ_DIM)),
        unet_down_dims=tuple(cfg.get("unet_down_dims", UNET_DOWN_DIMS)),
        dropout=float(cfg.get("dropout", 0.1)),
        use_query_in_norm=bool(cfg.get("use_query_in_norm", True)),
        use_demo_in_norm=bool(cfg.get("use_demo_in_norm", True)),
        demo_alpha_init=cfg.get("demo_alpha_init", DEFAULT_ALPHA_M_INIT),
        use_qk_rmsnorm=bool(cfg.get("use_qk_rmsnorm", True)),
    )
    policy.load_state_dict(pl["policy_state_dict"], strict=True)
    policy.to(torch.device(device)).eval()
    return policy, pl


__all__ = [
    "D5AsymmetricPolicy",
    "DenseSpatialVisualSkipConditioner",
    "FactorizedQKNormReferenceReader16x16",
    "FastQKNormCrossAttention",
    "FastQKNormTransformerDecoderLayer",
    "OnlineDINOv2P16x16Encoder",
    "load_d5_policy_from_ckpt",
    "verify_p16x16_parity",
]
