"""D0_1: DINOv2-CLS (No-Patch) 1-Shot ICL Policy (`BPP_Scratch`, 154.3M) on 5% LIBERO-Gen (S5).

Controlled feature-swap comparison against existing 5% CLIP `BPP_Scratch` baselines:
  - LIBERO-Gen Spatial Combination (`S5 = 369` eps, `20,000` steps) vs `exp/e31` (`C_e2e_scratch`, s42)
  - LIBERO-Gen Goal Chain (`S5 = 700` eps, `32,178` steps) vs `exp/e22` (`bpp_scratch`, s42)

Everything except visual features (frozen DINOv2-with-registers-base CLS token `768-d`, no patches)
is aligned bit-for-bit with the CLIP `BPP_Scratch` baselines: exact `E21Policy(arch_key="BPP_Scratch")`,
exact S5 splits, cross-demo donor pools, action normalizers, batch RNG schedules, optimizer, EMA,
offline validation, and unmodified MuJoCo closed-loop evaluation harnesses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
D01_ROOT = Path(__file__).resolve().parent
D01_OUTPUT_DIR = D01_ROOT / "outputs"
D01_CACHE_DIR = D01_OUTPUT_DIR / "cache"

DINOV2_MODEL_DIR = REPO_ROOT / "dinov2" / "model" / "dinov2-with-registers-base"
DINOV2_S4_CACHE_DIR = REPO_ROOT / "caches" / "dinov2_reg_b14_s4_liberogen"

COMBO_CLIP_CACHE_DIR = EXP_ROOT / "e30" / "outputs" / "cache" / "combination"
CHAIN_CLIP_CACHE_DIR = EXP_ROOT / "e5" / "outputs" / "cache"
CHAIN_SUBSET_MANIFEST = EXP_ROOT / "e22" / "outputs" / "action_subsets_manifest.json"

# Assigned physical GPUs 0 & 1 (RTX A6000 48 GB) per GEMINI.md & user specification
GPU_UUIDS: Dict[int, str] = {
    0: "GPU-e0914423-1b44-589b-fdb3-0360e8f79b43",  # Physical GPU 0 -> EGL 0 (Combination)
    1: "GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272",  # Physical GPU 1 -> EGL 1 (Chain)
}
GPU_EGL_IDS: Dict[int, int] = {0: 0, 1: 1}
BENCHMARK_GPU: Dict[str, int] = {"combination": 0, "chain": 1}

# Feature & policy constants (exact match to E21/E22/E31 BPP_Scratch)
DINO_DIM = 768
EMBED_DIM = 768
NUM_CAMERAS = 2
NUM_QUERY_TOKENS = 4
NUM_BEHAVIOR_TOKENS = 4
BEHAVIOR_STRIDE = 16
ACTION_HORIZON = 16
EXEC_HORIZON = 12
ACTION_DIM_10D = 10
TEMPORAL_STRIDE_S4 = 4

# Exact matched S5 training schedule constants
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
DEFAULT_VAL_SEED = 12345
DEFAULT_VAL_DDIM_SAMPLES = 1024
