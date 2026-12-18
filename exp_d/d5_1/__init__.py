"""D5.1 — Dual-Scale Query Conditioning (`exp_d/d5_1/`).

Controlled causal decomposition & dual-scale local detail conditioning built strictly on top of
frozen D3-CellReuse Demo Encoder (`32x768` chunk cache) and D5's shared `16x16` Query DINO cache
(with exact Q4 obtained via original 4x4 adaptive average pooling):

  - `d5_1_arm_a` (`HighRes Reader Only`):
      Reader = D5 `16x16` Query (`1,024` tokens, 2D-bicubic pos emb, `z_projs` Conv4x4 s4);
      Visual Skip = exact D3 `4x4` Query (`64` tokens, `h_projs` Linear(768->12)).
  - `d5_1_arm_b` (`HighRes Skip Only`):
      Reader = exact D3 `4x4` Query (`64` tokens, `z_projs` Linear(384->12));
      Visual Skip = D5 `16x16` Query (`1,024` tokens, `h_projs` Conv4x4 s4).
  - `d5_1_arm_c` (`Demo-Conditioned Local Detail`):
      Full exact D3 `4x4` Reader + `4x4` Visual Skip + original fusion path;
      Adds lightweight shared 64D local Cross-Attention per coarse cell where each cell's
      demo-conditioned `z_ref` queries the 16 high-res sub-patches inside the same frame/cam/cell,
      using zero-mean local high-res detail as Value + 2D sub-cell relative pos emb, normalized
      and injected into `z_ref` via small-init learnable gate (`init=0.05`) before original `z_projs`.
      ZERO independent high-res visual skip to the Action Head.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from exp_d.d2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    CHUNK_FRAMES_S4,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    COND_PROJ_DIM,
    DEFAULT_ALPHA_M_INIT,
    DEFAULT_BATCH_SIZE,
    DEFAULT_BETA1,
    DEFAULT_BETA2,
    DEFAULT_DROPOUT,
    DEFAULT_EMA_DECAY,
    DEFAULT_GRAD_CLIP,
    DEFAULT_LR,
    DEFAULT_MIN_LR,
    DEFAULT_SEED,
    DEFAULT_SELF_RATIO,
    DEFAULT_VAL_DDIM_SAMPLES,
    DEFAULT_VAL_SEED,
    DEFAULT_WARMUP_STEPS,
    DEFAULT_WEIGHT_DECAY,
    DINO_DIM,
    DINOV2_MODEL_DIR,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    EXEC_HORIZON,
    EXP_ROOT,
    GLOBAL_COND_DIM,
    MAX_PARAMS_LIMIT,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_QUERY_TOKENS_4X4,
    NUM_SPATIAL_TOKENS,
    QUERY_FRAMES,
    QUERY_VIEWS,
    READER_DIM,
    READER_HEADS,
    READER_LAYERS,
    REPO_ROOT,
    TEMPORAL_STRIDE_S4,
    UNET_DIFFUSION_STEP_DIM,
    UNET_DOWN_DIMS,
    UNET_KERNEL_SIZE,
    UNET_N_GROUPS,
)
from exp_d.d5 import (
    BASE_GRID_4,
    D5_CACHE_DIR,
    D5_GPU_INFO,
    NUM_PATCHES_16X16,
    NUM_QUERY_TOKENS_16X16,
    SRC_GRID_16,
    query_cache_paths,
)

D51_ROOT = Path(__file__).resolve().parent
D51_OUTPUT_DIR = D51_ROOT / "outputs"
D51_POLICY_DIR = D51_OUTPUT_DIR / "policies"
D51_EVAL_DIR = D51_OUTPUT_DIR / "eval"
D51_DIAG_DIR = D51_OUTPUT_DIR / "diagnostics"
D51_LOG_DIR = D51_OUTPUT_DIR / "logs"

# Fixed frozen D3-CellReuse Demo Encoder & 32x768 cache
D3_CELL_REUSE_ENCODER_CKPT = (
    REPO_ROOT / "exp_d/d3/outputs/pretrain/d3_cell_reuse/seed42/encoder_ema.pt"
)
D3_CELL_REUSE_CHUNK_CACHE = (
    REPO_ROOT / "exp_d/d3/outputs/pretrain/d3_cell_reuse/seed42/chunk_cache_32x768.pt"
)
D3_CELL_REUSE_COMBO_CKPT = (
    REPO_ROOT / "exp_d/d3/outputs/policies/d3_cell_reuse/combination/seed42/best.pt"
)
D5_CELL_REUSE_COMBO_CKPT = (
    REPO_ROOT / "exp_d/d5/outputs/policies/d5_cell_reuse/combination/seed42/best.pt"
)

# Arm C local detail hyper-parameters (single fixed design, no hyperparam search)
LOCAL_DETAIL_DIM = 64
LOCAL_DETAIL_HEADS = 4
LOCAL_DETAIL_GATE_INIT = 0.05

ARM_SPECS: Dict[str, Dict[str, Any]] = {
    "arm_a": {
        "label": "D5.1 Arm A — HighRes Reader Only (Q16 Reader + Q4 Skip)",
        "short_label": "Arm A (HR-Reader)",
        "arch_mode": "arm_a",
        "reader_grid": SRC_GRID_16,
        "skip_grid": BASE_GRID_4,
        "use_local_detail": False,
        "gpu_phys": 3,
    },
    "arm_b": {
        "label": "D5.1 Arm B — HighRes Skip Only (Q4 Reader + Q16 Skip)",
        "short_label": "Arm B (HR-Skip)",
        "arch_mode": "arm_b",
        "reader_grid": BASE_GRID_4,
        "skip_grid": SRC_GRID_16,
        "use_local_detail": False,
        "gpu_phys": 4,
    },
    "arm_c": {
        "label": "D5.1 Arm C — Demo-Conditioned Local Detail (Q4 + Local 64D XAttn)",
        "short_label": "Arm C (LocalDetail)",
        "arch_mode": "arm_c",
        "reader_grid": BASE_GRID_4,
        "skip_grid": BASE_GRID_4,
        "use_local_detail": True,
        "gpu_phys": 6,
    },
}


def ensure_dirs() -> None:
    for d in (D51_OUTPUT_DIR, D51_POLICY_DIR, D51_EVAL_DIR, D51_DIAG_DIR, D51_LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)


def arm_policy_dir(arm: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D51_POLICY_DIR / arm / benchmark / f"seed{seed}"


def arm_eval_dir(arm: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D51_EVAL_DIR / arm / benchmark / f"seed{seed}"
