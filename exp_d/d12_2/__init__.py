"""D12.2 — Minimal NoReuse Ablation (`exp_d/d12_2/`).

Isolates whether D3-CellReuse's gain over LAM_Base comes from the complete cross-demo
Reuse branch (`L_reuse`: soft + top1 + null + bal + Stage-2 self) or from the accompanying
`L_anchor` (exact recorded D3 schedule) + `L_reg` + `w_lam` schedule.

Strictly isolated in `exp_d/d12_2/outputs/`. Historical D2/D3/D12.1 files are read-only.

Core comparison matrix (seed=42, Export Gate ON with identical frozen D3 E0 Top-8 bg_floor=0.05):
  | Key                | Label         | LAM | L_anchor | L_reg | L_reuse | Gate | Origin     |
  |--------------------|---------------|-----|----------|-------|---------|------|------------|
  | lam_gated          | LAM-On        |  v  |    x     |   x   |    x    |  v   | D12.1 B    |
  | noreuse_gated      | NoReuse-On    |  v  |    v     |   v   |    x    |  v   | D12.2 NEW  |
  | d3_gated           | D3-On         |  v  |    v     |   v   |    v    |  v   | D12.1 D/D3 |

Secondary ungated reference arms (representation diagnostics only, no new Policy training):
  - `lam_ungated`      (D12.1 A / D2 LAM_Base)
  - `noreuse_ungated`  (D12.2 new ungated cache)
  - `d3_ungated`       (D12.1 C)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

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
    ENC_DROPOUT,
    ENC_NUM_HEADS,
    ENC_NUM_ST_LAYERS,
    EXEC_HORIZON,
    EXP_ROOT,
    FULL_PRETRAIN_STEPS,
    LAMBDA_ANCHOR_INIT,
    LAMBDA_REG,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    PRETRAIN_BATCH_SIZE,
    PRETRAIN_EMA_DECAY,
    PRETRAIN_GRAD_CLIP,
    PRETRAIN_LR,
    PRETRAIN_WARMUP_PROPORTION,
    PRETRAIN_WEIGHT_DECAY,
    REPO_ROOT,
    STAGE1_END,
    STAGE2_END,
    STATE_DIM,
    STATIC_ALPHA,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d3 import (
    BG_SALIENCY_FLOOR,
    D2_STAGE1_CKPT,
    D3_EVAL_DIR,
    D3_POLICY_DIR,
    D3_PRETRAIN_DIR,
    TOP_K_ACTIVE_CELLS,
)
try:
    from exp_d.d12_1 import D12_1_DIAG_DIR, D12_1_EVAL_DIR, D12_1_CACHES_DIR, D12_1_POLICIES_DIR
except ModuleNotFoundError:
    _D12_1_OUTPUT_DIR = REPO_ROOT / "exp_d" / "d12_1" / "outputs"
    D12_1_DIAG_DIR = _D12_1_OUTPUT_DIR / "diagnostics"
    D12_1_EVAL_DIR = _D12_1_OUTPUT_DIR / "eval"
    D12_1_CACHES_DIR = _D12_1_OUTPUT_DIR / "caches"
    D12_1_POLICIES_DIR = _D12_1_OUTPUT_DIR / "policies"

D12_2_ROOT = Path(__file__).resolve().parent
D12_2_OUTPUT_DIR = D12_2_ROOT / "outputs"
D12_2_PHASE0_DIR = D12_2_OUTPUT_DIR / "phase0"
D12_2_PRETRAIN_DIR = D12_2_OUTPUT_DIR / "pretrain" / "d12_2_noreuse" / "seed42"
D12_2_CACHES_DIR = D12_2_OUTPUT_DIR / "caches" / "d12_2_noreuse"
D12_2_POLICIES_DIR = D12_2_OUTPUT_DIR / "policies" / "d12_2_noreuse"
D12_2_EVAL_DIR = D12_2_OUTPUT_DIR / "eval" / "d12_2_noreuse"
D12_2_DIAG_DIR = D12_2_OUTPUT_DIR / "diagnostics"
D12_2_TABLES_DIR = D12_2_OUTPUT_DIR / "tables"
D12_2_LOGS_DIR = D12_2_OUTPUT_DIR / "logs"

_PY_CANDIDATES = (
    REPO_ROOT / "env" / "train" / "e4_chain" / "bin" / "python",
    REPO_ROOT / "bpp" / "env" / "bpp-sm120" / "bin" / "python",
)
PYTHON_BIN = next((p for p in _PY_CANDIDATES if p.is_file()), _PY_CANDIDATES[0])

# Verified host GPU mapping (user requested physical GPU 6)
GPU6_INDEX = 6
GPU6_UUID = "GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff"
GPU6_EGL_ID = 6

SEED = 42
BENCHMARKS: Tuple[str, ...] = ("combination", "chain")

# Exact D3-CellReuse recorded anchor calibration history (`exp_d/d3/outputs/pretrain/d3_cell_reuse/seed42/metrics.json`)
D3_METRICS_JSON = D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42" / "metrics.json"
D3_CONFIG_JSON = D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42" / "config.json"
LAM_METRICS_JSON = D2_PRETRAIN_DIR / "dino32_base" / "seed42" / "metrics.json"
LAM_CONFIG_JSON = D2_PRETRAIN_DIR / "dino32_base" / "seed42" / "config.json"
D3_RECORDED_ANCHOR_EVENTS: List[Tuple[int, float]] = [
    (4250, 0.05),
    (5000, 0.08844),
    (8500, 0.4517),
]

LAM_ENCODER_CKPT = D2_PRETRAIN_DIR / "dino32_base" / "seed42" / "encoder_ema.pt"
LAM_CHUNK_CACHE_OFF = D2_PRETRAIN_DIR / "dino32_base" / "seed42" / "chunk_cache_32x768.pt"
LAM_CHUNK_CACHE_ON = D12_1_CACHES_DIR / "arm_b_lam_gated" / "chunk_cache_32x768.pt"

D3_ENCODER_CKPT = D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42" / "encoder_ema.pt"
D3_CHUNK_CACHE_OFF = D12_1_CACHES_DIR / "arm_c_d3_ungated" / "chunk_cache_32x768.pt"
D3_CHUNK_CACHE_ON = D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42" / "chunk_cache_32x768.pt"

NOREUSE_ENCODER_CKPT = D12_2_PRETRAIN_DIR / "encoder_ema.pt"
NOREUSE_CHUNK_CACHE_OFF = D12_2_CACHES_DIR / "chunk_cache_ungated_32x768.pt"
NOREUSE_CHUNK_CACHE_ON = D12_2_CACHES_DIR / "chunk_cache_gated_32x768.pt"

# Unified arm specs for diagnostics & attribution
ARM_SPECS: Dict[str, Dict[str, Any]] = {
    "lam_ungated": {
        "short": "LAM-Off",
        "label": "LAM_Base (Gate Off)",
        "encoder_name": "LAM_Base",
        "gate_on": False,
        "is_historical": True,
        "d12_1_key": "lam_base",
        "encoder_ckpt": LAM_ENCODER_CKPT,
        "anchor_source_ckpt": D3_ENCODER_CKPT,
        "chunk_cache": LAM_CHUNK_CACHE_OFF,
        "policy": {
            "combination": D2_POLICY_DIR / "dino32_base" / "combination" / "seed42" / "best.pt",
            "chain": D2_POLICY_DIR / "dino32_base" / "chain" / "seed42" / "best.pt",
        },
        "eval": {
            "combination": D2_EVAL_DIR / "dino32_base" / "combination" / "seed42",
            "chain": D2_EVAL_DIR / "dino32_base" / "chain" / "seed42",
        },
    },
    "lam_gated": {
        "short": "LAM-On",
        "label": "LAM_Base (D3 E0 Gate On)",
        "encoder_name": "LAM_Base",
        "gate_on": True,
        "is_historical": True,
        "d12_1_key": "arm_b_lam_gated",
        "encoder_ckpt": LAM_ENCODER_CKPT,
        "anchor_source_ckpt": D3_ENCODER_CKPT,
        "chunk_cache": LAM_CHUNK_CACHE_ON,
        "policy": {
            "combination": D12_1_POLICIES_DIR / "arm_b_lam_gated" / "combination" / "seed42" / "best.pt",
            "chain": D12_1_POLICIES_DIR / "arm_b_lam_gated" / "chain" / "seed42" / "best.pt",
        },
        "eval": {
            "combination": D12_1_EVAL_DIR / "arm_b_lam_gated" / "combination" / "seed42",
            "chain": D12_1_EVAL_DIR / "arm_b_lam_gated" / "chain" / "seed42",
        },
    },
    "noreuse_ungated": {
        "short": "NoReuse-Off",
        "label": "D12.2-NoReuse (Gate Off)",
        "encoder_name": "D12.2-NoReuse",
        "gate_on": False,
        "is_historical": False,
        "d12_1_key": None,
        "encoder_ckpt": NOREUSE_ENCODER_CKPT,
        "anchor_source_ckpt": D3_ENCODER_CKPT,
        "chunk_cache": NOREUSE_CHUNK_CACHE_OFF,
        "policy": {},
        "eval": {},
    },
    "noreuse_gated": {
        "short": "NoReuse-On",
        "label": "D12.2-NoReuse (D3 E0 Gate On)",
        "encoder_name": "D12.2-NoReuse",
        "gate_on": True,
        "is_historical": False,
        "d12_1_key": None,
        "encoder_ckpt": NOREUSE_ENCODER_CKPT,
        "anchor_source_ckpt": D3_ENCODER_CKPT,
        "chunk_cache": NOREUSE_CHUNK_CACHE_ON,
        "policy": {
            "combination": D12_2_POLICIES_DIR / "combination" / "seed42" / "best.pt",
            "chain": D12_2_POLICIES_DIR / "chain" / "seed42" / "best.pt",
        },
        "eval": {
            "combination": D12_2_EVAL_DIR / "combination" / "seed42",
            "chain": D12_2_EVAL_DIR / "chain" / "seed42",
        },
    },
    "d3_ungated": {
        "short": "D3-Off",
        "label": "D3-CellReuse (Gate Off)",
        "encoder_name": "D3-CellReuse",
        "gate_on": False,
        "is_historical": True,
        "d12_1_key": "arm_c_d3_ungated",
        "encoder_ckpt": D3_ENCODER_CKPT,
        "anchor_source_ckpt": D3_ENCODER_CKPT,
        "chunk_cache": D3_CHUNK_CACHE_OFF,
        "policy": {
            "combination": D12_1_POLICIES_DIR / "arm_c_d3_ungated" / "combination" / "seed42" / "best.pt",
            "chain": D12_1_POLICIES_DIR / "arm_c_d3_ungated" / "chain" / "seed42" / "best.pt",
        },
        "eval": {
            "combination": D12_1_EVAL_DIR / "arm_c_d3_ungated" / "combination" / "seed42",
            "chain": D12_1_EVAL_DIR / "arm_c_d3_ungated" / "chain" / "seed42",
        },
    },
    "d3_gated": {
        "short": "D3-On",
        "label": "D3-CellReuse (D3 E0 Gate On)",
        "encoder_name": "D3-CellReuse",
        "gate_on": True,
        "is_historical": True,
        "d12_1_key": "d3_cell_reuse",
        "encoder_ckpt": D3_ENCODER_CKPT,
        "anchor_source_ckpt": D3_ENCODER_CKPT,
        "chunk_cache": D3_CHUNK_CACHE_ON,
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

PRIMARY_GATED_ARMS: Tuple[str, ...] = ("lam_gated", "noreuse_gated", "d3_gated")
ALL_REPR_ARMS: Tuple[str, ...] = (
    "lam_ungated",
    "lam_gated",
    "noreuse_ungated",
    "noreuse_gated",
    "d3_ungated",
    "d3_gated",
)


def get_recorded_d3_lambda_anchor(
    step: int,
    init_val: float = LAMBDA_ANCHOR_INIT,
    events: List[Tuple[int, float]] | None = None,
) -> float:
    """Return D3-CellReuse's exact recorded `lambda_anchor_calib` at 1-indexed `step`."""
    ev = D3_RECORDED_ANCHOR_EVENTS if events is None else events
    val = float(init_val)
    for c_step, c_val in sorted(ev, key=lambda x: x[0]):
        if step >= c_step:
            val = float(c_val)
    return val


def ensure_dirs() -> None:
    for d in (
        D12_2_OUTPUT_DIR,
        D12_2_PHASE0_DIR,
        D12_2_PRETRAIN_DIR,
        D12_2_CACHES_DIR,
        D12_2_POLICIES_DIR,
        D12_2_EVAL_DIR,
        D12_2_DIAG_DIR,
        D12_2_TABLES_DIR,
        D12_2_LOGS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def load_noreuse_encoder(gate_on: bool = True, device: str | Any = "cuda"):
    """Load frozen D12.2-NoReuse `D3FrozenBehaviorEncoder` with exact D3 E0 gate toggle."""
    import torch
    from exp_d.d2.model import D2SpatialBehaviorEncoder
    from exp_d.d3.model import D3FrozenBehaviorEncoder

    dev = torch.device(device)
    pl_enc = torch.load(NOREUSE_ENCODER_CKPT, map_location="cpu", weights_only=False)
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
    target_y_rms = float(pl_enc.get("target_y_rms", 1.0))
    static_alpha = float(cfg_enc.get("static_alpha", STATIC_ALPHA))
    top_k = int(cfg_enc.get("top_k_active_cells", TOP_K_ACTIVE_CELLS))
    bg_floor = BG_SALIENCY_FLOOR

    if gate_on:
        pl_d3 = torch.load(D3_ENCODER_CKPT, map_location="cpu", weights_only=False)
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
        active_cell_reuse=bool(gate_on),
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
        "gate_on": bool(gate_on),
        "target_y_rms": target_y_rms,
        "static_alpha": static_alpha,
        "top_k_active_cells": top_k,
        "bg_floor": bg_floor,
    }
