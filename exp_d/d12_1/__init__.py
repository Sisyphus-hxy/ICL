"""D12.1 — Independent Contribution of Cross-Demo Reuse and Foreground Gating (`exp_d/d12_1/`).

Controlled 2x2 ablation matrix at unified seed=42, zero Encoder retraining, zero downstream
architecture changes, zero hyperparameter tuning, strictly isolated in `exp_d/d12_1/outputs/`:

  | Arm | Key               | Encoder       | Export Gate | Origin      |
  |-----|-------------------|---------------|-------------|-------------|
  | A   | lam_base          | LAM_Base      | Off         | Historical  |
  | B   | arm_b_lam_gated   | LAM_Base      | On (D3 E0)  | New (GPU 2) |
  | C   | arm_c_d3_ungated  | D3-CellReuse  | Off         | New (GPU 6) |
  | D   | d3_cell_reuse     | D3-CellReuse  | On (D3 E0)  | Historical  |
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

from exp_d.d2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    CHUNK_FRAMES_S4,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    CTX_DIM,
    D2_EVAL_DIR,
    D2_POLICY_DIR,
    D2_PRETRAIN_DIR,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    ENC_NUM_HEADS,
    ENC_NUM_ST_LAYERS,
    EXEC_HORIZON,
    EXP_ROOT,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    REPO_ROOT,
    STATIC_ALPHA,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d3 import (
    BG_SALIENCY_FLOOR,
    D3_EVAL_DIR,
    D3_POLICY_DIR,
    D3_PRETRAIN_DIR,
    TOP_K_ACTIVE_CELLS,
)

D12_1_ROOT = Path(__file__).resolve().parent
D12_1_OUTPUT_DIR = D12_1_ROOT / "outputs"
D12_1_PHASE0_DIR = D12_1_OUTPUT_DIR / "phase0"
D12_1_CACHES_DIR = D12_1_OUTPUT_DIR / "caches"
D12_1_POLICIES_DIR = D12_1_OUTPUT_DIR / "policies"
D12_1_EVAL_DIR = D12_1_OUTPUT_DIR / "eval"
D12_1_DIAG_DIR = D12_1_OUTPUT_DIR / "diagnostics"
D12_1_TABLES_DIR = D12_1_OUTPUT_DIR / "tables"
D12_1_LOGS_DIR = D12_1_OUTPUT_DIR / "logs"

PYTHON_BIN = REPO_ROOT / "bpp" / "env" / "bpp-sm120" / "bin" / "python"

# Verified host GPU mapping (user requested physical GPUs 2 and 6)
GPU_MAP: Dict[int, Dict[str, Any]] = {
    2: {"uuid": "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76", "egl": 2, "name": "RTX 6000D"},
    6: {"uuid": "GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff", "egl": 6, "name": "RTX PRO 6000 Blackwell"},
}

SEED = 42
BENCHMARKS: Tuple[str, ...] = ("combination", "chain")
ARMS_ORDER: Tuple[str, ...] = ("lam_base", "arm_b_lam_gated", "arm_c_d3_ungated", "d3_cell_reuse")
NEW_ARMS: Tuple[str, ...] = ("arm_b_lam_gated", "arm_c_d3_ungated")

LAM_ENCODER_CKPT = D2_PRETRAIN_DIR / "dino32_base" / "seed42" / "encoder_ema.pt"
LAM_CHUNK_CACHE = D2_PRETRAIN_DIR / "dino32_base" / "seed42" / "chunk_cache_32x768.pt"
D3_ENCODER_CKPT = D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42" / "encoder_ema.pt"
D3_CHUNK_CACHE = D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42" / "chunk_cache_32x768.pt"

ARM_SPECS: Dict[str, Dict[str, Any]] = {
    "lam_base": {
        "arm": "A",
        "label": "A: LAM_Base (Gate Off)",
        "short": "A: LAM-Off",
        "encoder_name": "LAM_Base",
        "gate_on": False,
        "is_historical": True,
        "encoder_ckpt": LAM_ENCODER_CKPT,
        "anchor_source_ckpt": None,
        "chunk_cache": LAM_CHUNK_CACHE,
        "policy": {
            "combination": D2_POLICY_DIR / "dino32_base" / "combination" / "seed42" / "best.pt",
            "chain": D2_POLICY_DIR / "dino32_base" / "chain" / "seed42" / "best.pt",
        },
        "eval": {
            "combination": D2_EVAL_DIR / "dino32_base" / "combination" / "seed42",
            "chain": D2_EVAL_DIR / "dino32_base" / "chain" / "seed42",
        },
    },
    "arm_b_lam_gated": {
        "arm": "B",
        "label": "B: LAM_Base (D3 E0 Gate On)",
        "short": "B: LAM-On",
        "encoder_name": "LAM_Base",
        "gate_on": True,
        "is_historical": False,
        "encoder_ckpt": LAM_ENCODER_CKPT,
        "anchor_source_ckpt": D3_ENCODER_CKPT,
        "chunk_cache": D12_1_CACHES_DIR / "arm_b_lam_gated" / "chunk_cache_32x768.pt",
        "policy": {
            "combination": D12_1_POLICIES_DIR / "arm_b_lam_gated" / "combination" / "seed42" / "best.pt",
            "chain": D12_1_POLICIES_DIR / "arm_b_lam_gated" / "chain" / "seed42" / "best.pt",
        },
        "eval": {
            "combination": D12_1_EVAL_DIR / "arm_b_lam_gated" / "combination" / "seed42",
            "chain": D12_1_EVAL_DIR / "arm_b_lam_gated" / "chain" / "seed42",
        },
    },
    "arm_c_d3_ungated": {
        "arm": "C",
        "label": "C: D3-CellReuse (Gate Off)",
        "short": "C: D3-Off",
        "encoder_name": "D3-CellReuse",
        "gate_on": False,
        "is_historical": False,
        "encoder_ckpt": D3_ENCODER_CKPT,
        "anchor_source_ckpt": None,
        "chunk_cache": D12_1_CACHES_DIR / "arm_c_d3_ungated" / "chunk_cache_32x768.pt",
        "policy": {
            "combination": D12_1_POLICIES_DIR / "arm_c_d3_ungated" / "combination" / "seed42" / "best.pt",
            "chain": D12_1_POLICIES_DIR / "arm_c_d3_ungated" / "chain" / "seed42" / "best.pt",
        },
        "eval": {
            "combination": D12_1_EVAL_DIR / "arm_c_d3_ungated" / "combination" / "seed42",
            "chain": D12_1_EVAL_DIR / "arm_c_d3_ungated" / "chain" / "seed42",
        },
    },
    "d3_cell_reuse": {
        "arm": "D",
        "label": "D: D3-CellReuse (D3 E0 Gate On)",
        "short": "D: D3-On",
        "encoder_name": "D3-CellReuse",
        "gate_on": True,
        "is_historical": True,
        "encoder_ckpt": D3_ENCODER_CKPT,
        "anchor_source_ckpt": D3_ENCODER_CKPT,
        "chunk_cache": D3_CHUNK_CACHE,
        "policy": {
            "combination": D3_POLICY_DIR / "d3_cell_reuse" / "combination" / "seed42" / "best.pt",
            "chain": D3_POLICY_DIR / "d3_cell_reuse" / "chain" / "seed42" / "best.pt",
        },
        "eval": {
            "combination": D3_EVAL_DIR / "d3_cell_reuse" / "combination" / "seed42",
            "chain": D3_EVAL_DIR / "d3_cell_reuse" / "chain" / "seed42",
        },
    },
}


def ensure_dirs() -> None:
    for d in (
        D12_1_OUTPUT_DIR,
        D12_1_PHASE0_DIR,
        D12_1_CACHES_DIR,
        D12_1_POLICIES_DIR,
        D12_1_EVAL_DIR,
        D12_1_DIAG_DIR,
        D12_1_TABLES_DIR,
        D12_1_LOGS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def load_arm_encoder(arm_key: str, device: str | Any = "cuda"):
    """Load frozen `D3FrozenBehaviorEncoder` configured identically to Arm A/B/C/D."""
    import torch
    from exp_d.d2.model import D2SpatialBehaviorEncoder
    from exp_d.d3.model import D3FrozenBehaviorEncoder

    spec = ARM_SPECS[arm_key]
    dev = torch.device(device)

    pl_enc = torch.load(spec["encoder_ckpt"], map_location="cpu", weights_only=False)
    cfg_enc = pl_enc.get("config", {})
    local_enc = D2SpatialBehaviorEncoder(
        embed_dim=DINO_DIM,
        num_st_layers=int(cfg_enc.get("num_st_layers", ENC_NUM_ST_LAYERS)),
        num_heads=ENC_NUM_HEADS,
        ffn_dim=4 * DINO_DIM,
        max_frames=CHUNK_FRAMES_S4,
        num_cameras=NUM_CAMERAS,
        num_patches=NUM_PATCHES_4X4,
        dropout=0.0,
    )
    local_enc.load_state_dict(pl_enc["encoder_state_dict"], strict=True)

    anchor_enc = None
    target_y_rms = 1.0
    static_alpha = STATIC_ALPHA
    top_k = TOP_K_ACTIVE_CELLS
    bg_floor = BG_SALIENCY_FLOOR

    if spec["gate_on"]:
        pl_d3 = torch.load(spec["anchor_source_ckpt"], map_location="cpu", weights_only=False)
        cfg_d3 = pl_d3.get("config", {})
        anchor_enc = D2SpatialBehaviorEncoder(
            embed_dim=DINO_DIM,
            num_st_layers=int(cfg_d3.get("num_st_layers", ENC_NUM_ST_LAYERS)),
            num_heads=ENC_NUM_HEADS,
            ffn_dim=4 * DINO_DIM,
            max_frames=CHUNK_FRAMES_S4,
            num_cameras=NUM_CAMERAS,
            num_patches=NUM_PATCHES_4X4,
            dropout=0.0,
        )
        anchor_enc.load_state_dict(pl_d3["anchor_encoder_state_dict"], strict=True)
        target_y_rms = float(pl_d3["target_y_rms"])
        static_alpha = float(cfg_d3.get("static_alpha", STATIC_ALPHA))
        top_k = int(cfg_d3.get("top_k_active_cells", TOP_K_ACTIVE_CELLS))

    wrapper = D3FrozenBehaviorEncoder(
        local_encoder=local_enc,
        active_cell_reuse=bool(spec["gate_on"]),
        struct_code=False,
        struct_bottleneck=None,
        anchor_encoder=anchor_enc,
        target_y_rms=target_y_rms,
        static_alpha=static_alpha,
        top_k_active_cells=top_k,
        bg_floor=bg_floor,
    )
    wrapper.to(dev).eval()
    return wrapper, {
        "arm_key": arm_key,
        "gate_on": bool(spec["gate_on"]),
        "target_y_rms": target_y_rms,
        "static_alpha": static_alpha,
        "top_k_active_cells": top_k,
        "bg_floor": bg_floor,
    }
