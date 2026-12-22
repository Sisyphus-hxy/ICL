"""D11 — Context-Conditioned Compositional Reuse (`exp_d/d11/`).

Extends D3's single-chunk, per-cell cross-trajectory reuse to context-conditioned
multi-stage compositional reuse:
  - Fixed frozen DINOv2 Reg-B/14 4x4 patch cache, 16-frame chunk (4 s4 frames), stride=4, W=0.
  - Fixed 42.57M `D2SpatialBehaviorEncoder` and `32x768` exported interface `[z_ctx, z_op]`.
  - Retains D3 LAM self-prediction branch, permanently frozen Stage-1 Anchor E0
    (`sha=7da3f4dfc0de06bb`), future dynamic target `tgt_reuse = (E0(V_{t+16}) - 0.5 E0(S(V_{t+16}))) / y_rms`,
    and Anchor gradient calibration protocol (`{4250, 5000, 8500}`).
  - Replaces D3's Global Router + Per-Cell FiLM with a lightweight single-layer 4-head
    bias-free QKV + QK-RMSNorm conditional cross-attention Reuse Reader (discarded at export).
  - Pure visual self-supervision: ZERO action, task, object, stage, or simulator labels in pretraining.
  - Shared Stage-1 4K bootstrap -> 16K steps, B=256 (64 trajectories x 4 time-dispersed chunks),
    seed=42, unmodified downstream 37.54M `D2CompactPolicy` (5% S5, Q4x4, H=12) and official
    N=1,000 + CF + NoDemo MuJoCo evaluation.

Strict Dual-Arm Controlled Comparison:
  - Arm A (`d11_indep`, D11-A Independent-Pool Reuse):
      Candidate pool = 1 cross-trajectory compatible donor chunk + 3 distribution-matched
      chunks from 3 other trajectories (matching relative time, visual similarity, and motion energy).
  - Arm B (`d11_group`, D11-B Trajectory-Group Reuse, Primary):
      Candidate pool = the EXACT same compatible donor chunk + its 3 cross-stage sibling chunks
      from the SAME donor trajectory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from exp_d.d2 import (
    ANCHOR_GRAD_RATIO_TARGET,
    CHAIN_CLIPS_PER_BATCH,
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    CHUNK_FRAMES_S4,
    COMBO_CLIPS_PER_BATCH,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    CTX_DIM,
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
    QUERY_FRAMES,
    REPO_ROOT,
    STAGE1_END,
    STAGE2_END,
    STATE_DIM,
    STATIC_ALPHA,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d3 import (
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    D2_STAGE1_CKPT,
    D3_EVAL_DIR,
    D3_POLICY_DIR,
    D3_PRETRAIN_DIR,
    TOP_K_ACTIVE_CELLS,
)
from exp_d.d10 import (
    BASELINE_MODELS as D10_BASELINE_MODELS,
    D10_EVAL_DIR,
    D10_POLICY_DIR,
    D10_PRETRAIN_DIR,
    D3_CELL_REUSE_ENCODER_CKPT,
    D3_CELL_REUSE_FULL_CKPT,
    D3_CELL_REUSE_PRETRAIN_DIR,
)

D11_ROOT = Path(__file__).resolve().parent
D11_OUTPUT_DIR = D11_ROOT / "outputs"
D11_PHASE0_DIR = D11_OUTPUT_DIR / "phase0"
D11_SMOKE_DIR = D11_OUTPUT_DIR / "smoke"
D11_PRETRAIN_DIR = D11_OUTPUT_DIR / "pretrain"
D11_POLICY_DIR = D11_OUTPUT_DIR / "policies"
D11_EVAL_DIR = D11_OUTPUT_DIR / "eval"
D11_DIAG_DIR = D11_OUTPUT_DIR / "diagnostics"
D11_FIG_DIR = D11_OUTPUT_DIR / "figures"
D11_LOG_DIR = D11_OUTPUT_DIR / "logs"

# Physical GPU UUID & EGL mapping (verified on host)
GPU_MAP: Dict[int, Dict[str, Any]] = {
    0: {"uuid": "GPU-e0914423-1b44-589b-fdb3-0360e8f79b43", "egl": 0, "name": "RTX A6000"},
    1: {"uuid": "GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272", "egl": 1, "name": "RTX A6000"},
    2: {"uuid": "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76", "egl": 2, "name": "RTX 6000D"},
    3: {"uuid": "GPU-94ebe998-3475-f4c4-c93f-f942851c0230", "egl": 3, "name": "RTX 6000D"},
    4: {"uuid": "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69", "egl": 4, "name": "RTX 6000D"},
    5: {"uuid": "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5", "egl": 5, "name": "RTX 6000D"},
    6: {"uuid": "GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff", "egl": 6, "name": "RTX PRO 6000 Blackwell"},
}
GPU6_UUID = GPU_MAP[6]["uuid"]

# D11 64x4 batch sampling invariants (44 Chain + 20 Combo = 64 eps x 4 chunks = 256)
EPISODES_PER_BATCH = 64
CHUNKS_PER_EPISODE = 4
CHAIN_EPS_PER_BATCH = CHAIN_CLIPS_PER_BATCH // CHUNKS_PER_EPISODE  # 44
COMBO_EPS_PER_BATCH = COMBO_CLIPS_PER_BATCH // CHUNKS_PER_EPISODE  # 20
assert CHAIN_EPS_PER_BATCH * CHUNKS_PER_EPISODE == CHAIN_CLIPS_PER_BATCH
assert COMBO_EPS_PER_BATCH * CHUNKS_PER_EPISODE == COMBO_CLIPS_PER_BATCH
assert (CHAIN_EPS_PER_BATCH + COMBO_EPS_PER_BATCH) * CHUNKS_PER_EPISODE == PRETRAIN_BATCH_SIZE

# D11 Conditional Reuse Reader defaults
D11_READER_DIM = 384
D11_READER_HEADS = 4
D11_POOL_SIZE = CHUNKS_PER_EPISODE  # 4 candidate chunks (4 x 32 = 128 memory tokens)

# Historical baselines including D3, LAM_Base, D10-A, D10-B
BASELINE_MODELS: Dict[str, Dict[str, Any]] = {
    **D10_BASELINE_MODELS,
    "d10_diff": {
        "label": "D10-A (Diff)",
        "encoder_ckpt": D10_PRETRAIN_DIR / "d10_diff" / "seed42" / "encoder_ema.pt",
        "chunk_cache": D10_PRETRAIN_DIR / "d10_diff" / "seed42" / "chunk_cache_32x768.pt",
        "combo_eval_dir": D10_EVAL_DIR / "d10_diff" / "combination" / "seed42",
        "chain_eval_dir": D10_EVAL_DIR / "d10_diff" / "chain" / "seed42",
        "combo_policy_ckpt": D10_POLICY_DIR / "d10_diff" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D10_POLICY_DIR / "d10_diff" / "chain" / "seed42" / "best.pt",
    },
    "d10_relational": {
        "label": "D10-B (Rel)",
        "encoder_ckpt": D10_PRETRAIN_DIR / "d10_relational" / "seed42" / "encoder_ema.pt",
        "chunk_cache": D10_PRETRAIN_DIR / "d10_relational" / "seed42" / "chunk_cache_32x768.pt",
        "combo_eval_dir": D10_EVAL_DIR / "d10_relational" / "combination" / "seed42",
        "chain_eval_dir": D10_EVAL_DIR / "d10_relational" / "chain" / "seed42",
        "combo_policy_ckpt": D10_POLICY_DIR / "d10_relational" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D10_POLICY_DIR / "d10_relational" / "chain" / "seed42" / "best.pt",
    },
}

VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "d11_indep": {
        "label": "D11-A (Independent-Pool)",
        "short": "D11-A",
        "arm": "A",
        "pool_mode": "independent",
        "active_cell_reuse": False,
        "struct_code": False,
        "sampling": "64x4_stratified",
    },
    "d11_group": {
        "label": "D11-B (Trajectory-Group)",
        "short": "D11-B",
        "arm": "B",
        "pool_mode": "trajectory_group",
        "active_cell_reuse": False,
        "struct_code": False,
        "sampling": "64x4_stratified",
    },
}


def ensure_dirs() -> None:
    for d in (
        D11_OUTPUT_DIR,
        D11_PHASE0_DIR,
        D11_SMOKE_DIR,
        D11_PRETRAIN_DIR,
        D11_POLICY_DIR,
        D11_EVAL_DIR,
        D11_DIAG_DIR,
        D11_FIG_DIR,
        D11_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def variant_pretrain_dir(variant: str, seed: int = DEFAULT_SEED) -> Path:
    return D11_PRETRAIN_DIR / variant / f"seed{seed}"


def variant_policy_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D11_POLICY_DIR / variant / benchmark / f"seed{seed}"


def variant_eval_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D11_EVAL_DIR / variant / benchmark / f"seed{seed}"
