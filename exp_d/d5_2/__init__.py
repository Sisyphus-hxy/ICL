"""D5.2 — Execution Horizon & Event-Balanced Policy Learning (`exp_d/d5_2/`).

Controlled study of two orthogonal downstream interventions across frozen Behavior Encoders,
fair same-architecture Q4x4 Base (no Behavior Encoder), LAM_Base, and Dual-Scale D5.1-C:

  - **D5.2-A (Execution Horizon, Zero-Training)**:
      * Reuses existing best checkpoints (plus newly completed Q4x4 Base Uniform checkpoint).
      * Keeps ACTION_HORIZON=16, DDIM-16, obs history=2, max_steps=550, init states,
        demo pairings, and evaluation seeds strictly identical.
      * Sweeps EXEC_HORIZON in {4, 8} against historical EXEC_HORIZON=12.
  - **D5.2-B (Event-Balanced Sampling, Downstream Retrain Only, EXEC_HORIZON=12)**:
      * Freezes all Behavior Encoders & reuses existing demo caches.
      * Keeps 5% S5 splits, architectures, pure Diffusion Loss L_diff, batch size 256,
        steps (Combo 20K / Chain 32,178), optimizer, EMA, and seed=42 identical.
      * Modifies ONLY training action-window sampling to 50% uniform / 25% grasp-near /
        25% release-near via automatic debounced LIBERO gripper transitions (+1 close, -1 open),
        preserving exact episode & task sampling distributions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

from exp_d.d2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHAIN_CLIP_CACHE_DIR,
    CHAIN_SUBSET_MANIFEST,
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    CHUNK_FRAMES_S4,
    COMBO_CLIP_CACHE_DIR,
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
from exp_d.d5_1 import (
    LOCAL_DETAIL_DIM,
    LOCAL_DETAIL_GATE_INIT,
    LOCAL_DETAIL_HEADS,
    NUM_PATCHES_16X16,
)

D52_ROOT = Path(__file__).resolve().parent
D52_OUTPUT_DIR = D52_ROOT / "outputs"
D52_POLICY_DIR = D52_OUTPUT_DIR / "policies"
D52_EVAL_A_DIR = D52_OUTPUT_DIR / "eval_a_horizon"
D52_EVAL_B_DIR = D52_OUTPUT_DIR / "eval_b_event_balanced"
D52_DIAG_DIR = D52_OUTPUT_DIR / "diagnostics"
D52_LOG_DIR = D52_OUTPUT_DIR / "logs"

# Assigned GPUs: physical 0, 1 (RTX A6000) and 3, 4 (RTX 6000D)
D52_GPU_UUIDS: Dict[int, str] = {
    0: "GPU-e0914423-1b44-589b-fdb3-0360e8f79b43",
    1: "GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272",
    3: "GPU-94ebe998-3475-f4c4-c93f-f942851c0230",
    4: "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69",
}
D52_EGL_IDS: Dict[int, int] = {0: 0, 1: 1, 3: 3, 4: 4}

# D5.2-A Execution Horizon grid (ACTION_HORIZON=16 fixed; H=12 is historical baseline)
HORIZON_GRID: Tuple[int, ...] = (12, 8, 4)

# D5.2-B Event-Balanced Sampling parameters (LIBERO gripper: +1 closed, -1 open)
EB_UNIFORM_PROB = 0.50
EB_GRASP_PROB = 0.25
EB_RELEASE_PROB = 0.25
EB_MIN_HOLD_FRAMES = 4      # Debounce: state must persist >= 4 frames (0.2s @ 20Hz)
EB_MIN_EVENT_SEP = 12       # Minimum separation between repeated same-type events (0.6s)
EB_WINDOW_PRE_FRAMES = 16   # Approach/alignment before transition (covers full H=16 window)
EB_WINDOW_POST_FRAMES = 4   # Brief post-transition execution (1 stride-4 step = 0.2s)

MODEL_ORDER: Tuple[str, ...] = (
    "base_q4",
    "lam_base",
    "d2_e38b",
    "d3_cell_reuse",
    "d43_unified",
    "d44_arm_a",
    "d51_c",
)

Q4_GROUP_MODELS: Tuple[str, ...] = (
    "base_q4",
    "lam_base",
    "d2_e38b",
    "d3_cell_reuse",
    "d43_unified",
    "d44_arm_a",
)

DUAL_SCALE_GROUP_MODELS: Tuple[str, ...] = ("d51_c",)

# Complete model registry linking frozen encoders, caches, historical checkpoints, and historical H=12 evals
MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "base_q4": {
        "label": "Base (Q4x4, No Enc)",
        "arch_group": "q4",
        "policy_kind": "q4_raw_s4",
        "demo_mode": "raw_s4",
        "encoder_kind": "none",
        "encoder_ckpt": None,
        "chunk_cache": None,
        "hist_policy_dir": D52_POLICY_DIR / "uniform" / "base_q4",
        "hist_eval_dir": D52_EVAL_A_DIR / "h12" / "base_q4",
        "has_historical_h12": False,
    },
    "lam_base": {
        "label": "LAM_Base (DINO-32 Base)",
        "arch_group": "q4",
        "policy_kind": "d2_q4",
        "demo_mode": "chunk_32",
        "encoder_kind": "d2",
        "encoder_ckpt": REPO_ROOT / "exp_d/d2/outputs/pretrain/dino32_base/seed42/encoder_ema.pt",
        "chunk_cache": REPO_ROOT / "exp_d/d2/outputs/pretrain/dino32_base/seed42/chunk_cache_32x768.pt",
        "hist_policy_dir": REPO_ROOT / "exp_d/d2/outputs/policies/dino32_base",
        "hist_eval_dir": REPO_ROOT / "exp_d/d2/outputs/eval/dino32_base",
        "has_historical_h12": True,
    },
    "d2_e38b": {
        "label": "D2 E38-B",
        "arch_group": "q4",
        "policy_kind": "d2_q4",
        "demo_mode": "chunk_32",
        "encoder_kind": "d2",
        "encoder_ckpt": REPO_ROOT / "exp_d/d2/outputs/pretrain/dino32_e38b/seed42/encoder_ema.pt",
        "chunk_cache": REPO_ROOT / "exp_d/d2/outputs/pretrain/dino32_e38b/seed42/chunk_cache_32x768.pt",
        "hist_policy_dir": REPO_ROOT / "exp_d/d2/outputs/policies/dino32_e38b",
        "hist_eval_dir": REPO_ROOT / "exp_d/d2/outputs/eval/dino32_e38b",
        "has_historical_h12": True,
    },
    "d3_cell_reuse": {
        "label": "D3-CellReuse",
        "arch_group": "q4",
        "policy_kind": "d2_q4",
        "demo_mode": "chunk_32",
        "encoder_kind": "d3",
        "encoder_ckpt": REPO_ROOT / "exp_d/d3/outputs/pretrain/d3_cell_reuse/seed42/encoder_ema.pt",
        "chunk_cache": REPO_ROOT / "exp_d/d3/outputs/pretrain/d3_cell_reuse/seed42/chunk_cache_32x768.pt",
        "hist_policy_dir": REPO_ROOT / "exp_d/d3/outputs/policies/d3_cell_reuse",
        "hist_eval_dir": REPO_ROOT / "exp_d/d3/outputs/eval/d3_cell_reuse",
        "has_historical_h12": True,
    },
    "d43_unified": {
        "label": "D4.3-Unified",
        "arch_group": "q4",
        "policy_kind": "d2_q4",
        "demo_mode": "chunk_32",
        "encoder_kind": "d2",
        "encoder_ckpt": REPO_ROOT / "exp_d/d4_3/outputs/pretrain/d43_unified/seed42/encoder_ema.pt",
        "chunk_cache": REPO_ROOT / "exp_d/d4_3/outputs/pretrain/d43_unified/seed42/chunk_cache_32x768.pt",
        "hist_policy_dir": REPO_ROOT / "exp_d/d4_3/outputs/policies/d43_unified",
        "hist_eval_dir": REPO_ROOT / "exp_d/d4_3/outputs/eval/d43_unified",
        "has_historical_h12": True,
    },
    "d44_arm_a": {
        "label": "D4.4 Arm A",
        "arch_group": "q4",
        "policy_kind": "d2_q4",
        "demo_mode": "chunk_32",
        "encoder_kind": "d2",
        "encoder_ckpt": REPO_ROOT / "exp_d/d4_4/outputs/pretrain/d44_arm_a/seed42/encoder_ema.pt",
        "chunk_cache": REPO_ROOT / "exp_d/d4_4/outputs/pretrain/d44_arm_a/seed42/chunk_cache_32x768.pt",
        "hist_policy_dir": REPO_ROOT / "exp_d/d4_4/outputs/policies/d44_arm_a",
        "hist_eval_dir": REPO_ROOT / "exp_d/d4_4/outputs/eval/d44_arm_a",
        "has_historical_h12": True,
    },
    "d51_c": {
        "label": "D5.1-C (DualScale)",
        "arch_group": "dual_scale",
        "policy_kind": "d51_arm_c",
        "demo_mode": "chunk_32",
        "encoder_kind": "d3",
        "encoder_ckpt": REPO_ROOT / "exp_d/d3/outputs/pretrain/d3_cell_reuse/seed42/encoder_ema.pt",
        "chunk_cache": REPO_ROOT / "exp_d/d3/outputs/pretrain/d3_cell_reuse/seed42/chunk_cache_32x768.pt",
        "hist_policy_dir": REPO_ROOT / "exp_d/d5_1/outputs/policies/arm_c",
        "hist_eval_dir": REPO_ROOT / "exp_d/d5_1/outputs/eval/arm_c",
        "has_historical_h12": True,
    },
}


def policy_dir(model_key: str, benchmark: str, sampling: str = "event_balanced", seed: int = DEFAULT_SEED) -> Path:
    assert model_key in MODEL_SPECS, f"Unknown model_key={model_key!r}"
    assert sampling in ("uniform", "event_balanced"), f"Unknown sampling={sampling!r}"
    if sampling == "uniform":
        return Path(MODEL_SPECS[model_key]["hist_policy_dir"]) / benchmark / f"seed{seed}"
    return D52_POLICY_DIR / "event_balanced" / model_key / benchmark / f"seed{seed}"


def eval_a_dir(model_key: str, benchmark: str, exec_horizon: int, seed: int = DEFAULT_SEED) -> Path:
    assert model_key in MODEL_SPECS, f"Unknown model_key={model_key!r}"
    if int(exec_horizon) == 12 and MODEL_SPECS[model_key]["has_historical_h12"]:
        return Path(MODEL_SPECS[model_key]["hist_eval_dir"]) / benchmark / f"seed{seed}"
    return D52_EVAL_A_DIR / f"h{int(exec_horizon)}" / model_key / benchmark / f"seed{seed}"


def eval_b_dir(model_key: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    assert model_key in MODEL_SPECS, f"Unknown model_key={model_key!r}"
    return D52_EVAL_B_DIR / model_key / benchmark / f"seed{seed}"


def ensure_dirs() -> None:
    for d in (
        D52_OUTPUT_DIR,
        D52_POLICY_DIR,
        D52_EVAL_A_DIR,
        D52_EVAL_B_DIR,
        D52_DIAG_DIR,
        D52_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
