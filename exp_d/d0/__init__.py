"""D0 Baseline: Video-Only DINOv2-Patch Slim BPP on 5% LIBERO-Gen (S5)."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
D0_ROOT = Path(__file__).resolve().parent
D0_OUTPUT_DIR = D0_ROOT / "outputs"

DINOV2_MODEL_DIR = REPO_ROOT / "dinov2" / "model" / "dinov2-with-registers-base"
DINOV2_CACHE_DIR = REPO_ROOT / "caches" / "dinov2_reg_b14_s4_liberogen"

COMBO_CACHE_DIR = EXP_ROOT / "e30" / "outputs" / "cache" / "combination"
CHAIN_CACHE_DIR = EXP_ROOT / "e5" / "outputs" / "cache"
CHAIN_SUBSET_MANIFEST = EXP_ROOT / "e22" / "outputs" / "action_subsets_manifest.json"

# GPU 5 (RTX 6000D, 85.6 GB VRAM, EGL ID 5) per GEMINI.md
DEFAULT_GPU_UUID = "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5"
DEFAULT_EGL_ID = 5

# Strict protocol constants
TEMPORAL_STRIDE = 4
CHUNK_STRIDE_20HZ = 16
CHUNK_FRAMES_S4 = 4  # 16 frames @ 20Hz -> 4 frames @ stride-4
NUM_CAMERAS = 2
NUM_PATCHES = 256
PATCH_GRID = 16
DINO_DIM = 768
MODEL_DIM = 384
NUM_SLOTS = 8
NUM_HEADS = 8
FFN_DIM = 1536
NUM_SINK_TOKENS = 4
COND_DIM = 1536
ACTION_HORIZON = 16
EXEC_HORIZON = 12
ACTION_DIM_10D = 10

# Matched S5 training schedule constants
COMBO_TOTAL_STEPS = 20000
COMBO_VAL_EVERY = 2000
CHAIN_TOTAL_STEPS = 32178
CHAIN_VAL_EVERY = 2681
DEFAULT_BATCH_SIZE = 256
DEFAULT_LR = 1.5e-4
DEFAULT_MIN_LR = 1e-5
DEFAULT_WARMUP_STEPS = 500
DEFAULT_BETA1 = 0.9
DEFAULT_BETA2 = 0.95
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_GRAD_CLIP = 1.0
DEFAULT_EMA_DECAY = 0.999
DEFAULT_DROPOUT = 0.1
DEFAULT_SELF_RATIO = 0.025
DEFAULT_SEED = 42
