"""D13.3 — Unified Encoder with Full In-Domain Reuse Pools (`exp_d/d13_3/`).

Single-variant controlled upgrade over `D13.2-A` (seed=42, zero hyperparameter sweeping):
  - Directly reuses D13.2 shared Stage-1 4K checkpoint (`stage1_4000.pt`), frozen 4K Anchor `E0`
    (`sha256=71c9e561ee9ab9ab`), and per-domain `target_y_rms` (`LIBERO=0.734011`, `DROID=0.788586`).
  - Splits every optimizer step into two independent full-size domain microbatches (effective B=512):
      * Microbatch 1: 256 LIBERO (`176 Chain + 80 Combination`)
      * Microbatch 2: 256 DROID  (256 distinct physical trajectories)
  - Each domain computes ALL losses and batch statistics strictly within-domain:
      * `L_lam` (TCN InfoNCE, End-State InfoNCE, Reversal InfoNCE, Future InfoNCE, VICReg, ds_rms, dz_rms)
      * `L_reg` (VICReg anti-collapse on `z_op` and `z_ctx`)
      * `L_reuse` (per-domain 2D spatial detrending + full 255-candidate same-domain CellReuse, K=16,
                   zero same-trajectory / dual-exterior leakage)
      * `L_anchor` (frozen 4K Anchor `E0`)
  - Combined objective: `L_total = 0.5 * L_LIBERO + 0.5 * L_DROID`, unified gradient clipping,
    `optimizer.step()`, and exposure-matched EMA updates.
  - Stage-2 budget: 14,000 optimizer updates (effective B=512) -> total exposure strictly matches
    D13.2-A: `4K * 256 + 14K * 512 = 8,192,000` clips (`4.096M LIBERO + 4.096M DROID`).
  - Virtual-step exposure schedule mapping: `virtual_step = 4000 + 2 * stage2_step` in `[4000, 32000]`.
  - Everything else strictly unchanged from `D13.2-A`: 42.57M `D2SpatialBehaviorEncoder`, frozen
    DINOv2 Reg-B/14 4x4, 0.8s, W=0, 32x768, E0 Native Top-8 saliency, original Per-Cell Reuse,
    and export foreground soft gating (`bg_floor=0.05`).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from exp_d.d2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    ANCHOR_GRAD_RATIO_TARGET,
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    CHUNK_FRAMES_S4,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    CTX_DIM,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    ENC_DROPOUT,
    ENC_FFN_DIM,
    ENC_NUM_HEADS,
    ENC_NUM_ST_LAYERS,
    EXEC_HORIZON,
    EXP_ROOT,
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
    STATE_DIM,
    STATIC_ALPHA,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d3 import (
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    TOP_K_ACTIVE_CELLS,
)
from exp_d.d13 import (
    D13_AUDIT_DIR,
    DROID_EP_ID_BASE,
    EXPECTED_ENCODER_PARAMS,
    EXPECTED_POLICY_TRAINABLE_PARAMS,
    LIBERO_P4X4_CACHE_DIR,
    LIBERO_S4_CACHE_DIR,
    resolve_droid_cache_dir,
)
from exp_d.d13.robolab import (
    ROBOLAB_ACTION_DIM,
    ROBOLAB_ACTION_HORIZON,
    ROBOLAB_CACHE_DIR as D13_ROBOLAB_CACHE_DIR,
    ROBOLAB_EXEC_HORIZON,
    ROBOLAB_PROPRIO_DIM,
    ROBOLAB_REAL_PROMPT_DIR as D13_ROBOLAB_REAL_PROMPT_DIR,
)
from exp_d.d13_2 import (
    ALL_TEN_MODELS,
    BENCHMARKS,
    D13_2_DIAG_DIR,
    D13_2_OUTPUT_DIR,
    D13_2_ROBOLAB_EVAL_DIR,
    D13_2_VARIANTS,
    DOMAIN_DROID,
    DOMAIN_LIBERO,
    HISTORICAL_FIVE_MODELS,
    LIBERO_EVAL_PROTOCOLS,
    ROBOLAB_EVAL_PROTOCOLS,
    SOURCE_DROID,
    SOURCE_LIBERO_CHAIN,
    SOURCE_LIBERO_COMBO,
    resolve_model_artifacts as resolve_d13_2_model_artifacts,
    robolab_eval_dir as d13_2_robolab_eval_dir,
    robolab_policy_dir as d13_2_robolab_policy_dir,
    stage1_dir as d13_2_stage1_dir,
)

# ---------------------------------------------------------------------------
# Isolated Output Paths under exp_d/d13_3/
# ---------------------------------------------------------------------------
D13_3_ROOT = Path(__file__).resolve().parent
D13_3_OUTPUT_DIR = D13_3_ROOT / "outputs"
D13_3_PHASE0_DIR = D13_3_OUTPUT_DIR / "phase0"
D13_3_PRETRAIN_DIR = D13_3_OUTPUT_DIR / "pretrain"
D13_3_DIAG_DIR = D13_3_OUTPUT_DIR / "diagnostics"
D13_3_POLICY_DIR = D13_3_OUTPUT_DIR / "policies"
D13_3_EVAL_DIR = D13_3_OUTPUT_DIR / "eval"
D13_3_ROBOLAB_DIR = D13_3_OUTPUT_DIR / "robolab"
D13_3_ROBOLAB_CACHE_DIR = D13_3_ROBOLAB_DIR / "chunk_caches"
D13_3_ROBOLAB_REAL_PROMPT_DIR = D13_3_ROBOLAB_DIR / "real_prompts"
D13_3_ROBOLAB_POLICY_DIR = D13_3_ROBOLAB_DIR / "policies"
D13_3_ROBOLAB_EVAL_DIR = D13_3_ROBOLAB_DIR / "eval"
D13_3_TABLES_DIR = D13_3_OUTPUT_DIR / "tables"
D13_3_FIGURES_DIR = D13_3_OUTPUT_DIR / "figures"
D13_3_LOG_DIR = D13_3_OUTPUT_DIR / "logs"

# Shared D13.2 Stage-1 4K Checkpoint & Historical Isaac Sim 6.0.1 RoboLab Evals (read-only reuse)
D13_2_SHARED_STAGE1_CKPT = d13_2_stage1_dir(DEFAULT_SEED) / "stage1_4000.pt"
D13_2_HIST_ROBOLAB_ISAAC6_DIR = D13_2_OUTPUT_DIR / "robolab" / "eval_hist_isaac6"

# Python binaries on server 165
_SM120_PY = REPO_ROOT / "bpp" / "env" / "bpp-sm120" / "bin" / "python"
_E4_PY = REPO_ROOT / "env" / "train" / "e4_chain" / "bin" / "python"
PYTHON_BIN = Path(
    os.environ.get(
        "D13_3_PYTHON_BIN",
        str(_E4_PY if _E4_PY.is_file() else _SM120_PY),
    )
)

# ---------------------------------------------------------------------------
# Phase 1 Locked Split-Domain Full-Batch Protocol Constants
# ---------------------------------------------------------------------------
VARIANT_KEY: str = "d13_3"
VARIANT_LABEL: str = "D13.3 (Split-Domain Full-Pool Reuse, E0 Native)"
VARIANT_SHORT: str = "D13.3"

# Microbatch composition per optimizer update (effective Batch = 512)
LIBERO_CHAIN_PER_STEP: int = 176
LIBERO_COMBO_PER_STEP: int = 80
LIBERO_BATCH_PER_STEP: int = LIBERO_CHAIN_PER_STEP + LIBERO_COMBO_PER_STEP  # 256
DROID_BATCH_PER_STEP: int = 256
EFFECTIVE_BATCH_SIZE: int = LIBERO_BATCH_PER_STEP + DROID_BATCH_PER_STEP    # 512
assert LIBERO_BATCH_PER_STEP == PRETRAIN_BATCH_SIZE == 256
assert DROID_BATCH_PER_STEP == PRETRAIN_BATCH_SIZE == 256
assert EFFECTIVE_BATCH_SIZE == 512

# Exposure-matched virtual step schedule: virtual_step = 4000 + 2 * stage2_step
VIRTUAL_STAGE1_END: int = 4_000
VIRTUAL_STAGE2_END: int = 8_000
VIRTUAL_TOTAL_STEPS: int = 32_000
VIRTUAL_WARMUP_STEPS: int = int(round(PRETRAIN_WARMUP_PROPORTION * VIRTUAL_TOTAL_STEPS))  # 1,600

STAGE2_TOTAL_OPT_STEPS: int = 14_000
assert VIRTUAL_STAGE1_END + 2 * STAGE2_TOTAL_OPT_STEPS == VIRTUAL_TOTAL_STEPS == 32_000
assert (VIRTUAL_STAGE1_END * 256) + (STAGE2_TOTAL_OPT_STEPS * EFFECTIVE_BATCH_SIZE) == 8_192_000

# Mapped Anchor calibration & milestone optimizer steps (exact virtual_step parity with D13.2-A!)
# virtual_steps: {4250, 5000, 8500} -> stage2_steps: {125, 500, 2250}
STAGE2_ANCHOR_CALIB_STEPS: Tuple[int, ...] = (125, 500, 2_250)
# virtual_steps: {8000, 16000, 24000, 32000} -> stage2_steps: {2000, 6000, 10000, 14000}
STAGE2_MILESTONE_STEPS: Tuple[int, ...] = (2_000, 6_000, 10_000, 14_000)

# Exposure-matched EMA timescales (2 virtual 256-clip steps per 512-clip update)
INTERNAL_EMA_DECAY_BASE: float = 0.996
INTERNAL_EMA_DECAY_EFF: float = INTERNAL_EMA_DECAY_BASE ** 2  # 0.992016
MAIN_EMA_DECAY_BASE: float = PRETRAIN_EMA_DECAY               # 0.999

ALL_ELEVEN_MODELS: Tuple[str, ...] = ALL_TEN_MODELS + (VARIANT_KEY,)


def stage2_to_virtual_step(stage2_step: int) -> int:
    return VIRTUAL_STAGE1_END + 2 * int(stage2_step)


def ensure_dirs() -> None:
    for d in (
        D13_3_OUTPUT_DIR,
        D13_3_PHASE0_DIR,
        D13_3_PRETRAIN_DIR,
        D13_3_DIAG_DIR,
        D13_3_POLICY_DIR,
        D13_3_EVAL_DIR,
        D13_3_ROBOLAB_DIR,
        D13_3_ROBOLAB_CACHE_DIR,
        D13_3_ROBOLAB_REAL_PROMPT_DIR,
        D13_3_ROBOLAB_POLICY_DIR,
        D13_3_ROBOLAB_EVAL_DIR,
        D13_3_TABLES_DIR,
        D13_3_FIGURES_DIR,
        D13_3_LOG_DIR,
        D13_3_LOG_DIR / "matplotlib",
    ):
        d.mkdir(parents=True, exist_ok=True)


def d13_3_pretrain_dir(seed: int = DEFAULT_SEED, milestone: Optional[str] = None) -> Path:
    base = D13_3_PRETRAIN_DIR / VARIANT_KEY / f"seed{seed}"
    return (base / "milestones" / milestone) if milestone else base


def d13_3_policy_dir(benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D13_3_POLICY_DIR / VARIANT_KEY / benchmark / f"seed{seed}"


def d13_3_eval_dir(benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D13_3_EVAL_DIR / VARIANT_KEY / benchmark / f"seed{seed}"


def robolab_chunk_cache_path(model_key: str, seed: int = DEFAULT_SEED) -> Path:
    if model_key == VARIANT_KEY:
        return D13_3_ROBOLAB_CACHE_DIR / f"{model_key}_s{seed}_chunks_32x768.pt"
    return Path(resolve_d13_2_model_artifacts(model_key, seed=seed)["robolab_chunk_cache"])


def robolab_real_prompts_path(model_key: str, seed: int = DEFAULT_SEED) -> Path:
    if model_key == VARIANT_KEY:
        return D13_3_ROBOLAB_REAL_PROMPT_DIR / f"{model_key}_s{seed}_real_prompts_32x768.pt"
    return Path(resolve_d13_2_model_artifacts(model_key, seed=seed)["robolab_real_prompts"])


def robolab_policy_dir(model_key: str, seed: int = DEFAULT_SEED) -> Path:
    if model_key == VARIANT_KEY:
        return D13_3_ROBOLAB_POLICY_DIR / model_key / f"seed{seed}"
    return d13_2_robolab_policy_dir(model_key, seed)


def robolab_eval_dir(model_key: str, seed: int = DEFAULT_SEED) -> Path:
    if model_key == VARIANT_KEY:
        return D13_3_ROBOLAB_EVAL_DIR / model_key / f"seed{seed}"
    if model_key in HISTORICAL_FIVE_MODELS:
        return D13_2_HIST_ROBOLAB_ISAAC6_DIR / model_key / f"seed{seed}"
    return d13_2_robolab_eval_dir(model_key, seed)


def resolve_model_artifacts(
    model_key: str,
    seed: int = DEFAULT_SEED,
    milestone: Optional[str] = None,
) -> Dict[str, Any]:
    """Unified artifact resolver covering all 10 D13.2/historical models + D13.3."""
    if model_key == VARIANT_KEY:
        pre_dir = d13_3_pretrain_dir(seed, milestone=milestone)
        label = f"{VARIANT_LABEL} @{milestone}" if milestone else VARIANT_LABEL
        short = f"{VARIANT_SHORT}@{milestone}" if milestone else VARIANT_SHORT
        return {
            "label": label,
            "short": short,
            "data_regime": "libero_plus_droid30k_split_full_pool_14k_b512",
            "routing_scope": "same_domain",
            "saliency_mode": "e0_native",
            "reuse_active": True,
            "encoder_ckpt": pre_dir / "encoder_ema.pt",
            "full_ckpt": pre_dir / "latest_full.pt",
            "chunk_cache": pre_dir / "chunk_cache_32x768.pt",
            "s42_policy": {
                bm: d13_3_policy_dir(bm, seed) / "best.pt"
                for bm in BENCHMARKS
            },
            "s42_eval": {
                bm: d13_3_eval_dir(bm, seed)
                for bm in BENCHMARKS
            },
            "robolab_chunk_cache": robolab_chunk_cache_path(model_key, seed),
            "robolab_real_prompts": robolab_real_prompts_path(model_key, seed),
            "robolab_policy": robolab_policy_dir(model_key, seed) / "best.pt",
            "robolab_eval": robolab_eval_dir(model_key, seed),
        }

    art = dict(resolve_d13_2_model_artifacts(model_key, seed=seed, milestone=milestone))
    # Point historical RoboLab evals directly to Isaac Sim 6.0.1 re-evaluations
    art["robolab_eval"] = robolab_eval_dir(model_key, seed)
    return art
