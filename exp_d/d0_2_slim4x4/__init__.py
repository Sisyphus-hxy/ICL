"""D0_2: Slim DINOv2 4x4 Spatial-Grid BPP_Scratch (~45M) Dual-Benchmark Baselines.

Strictly isolated workspace `exp_d/d0_2_slim4x4` preserving D0_1's position-preserving 4x4
spatial conditioning mechanism while slimming channel capacity into 40M-50M:
  - Frontend preserved from `D0_1`: factorized `(frame, cam, 4x4)` positional embeddings,
    `AnchorPromptPooler4x4(embed_dim=768, latent_len=4)`, and position-preserving
    `SlimSpatialVisualSkipConditioner`.
  - Slimmed `ReferenceReader`: 4-layer TransformerDecoder, `d_model=384, nhead=8, ffn=1536` (~9.57M),
    aligned from 768-d query/prompt streams via LayerNorm + orthogonal linear projections.
  - Slimmed `ConditionalUnet1D`: `down_dims=[128, 256, 512]`, `diffusion_step_embed_dim=128`,
    `kernel_size=5`, `n_groups=8`, `global_cond_dim=1536` (~27.34M).
  - Total trainable parameters: ~44.67M (<= 50M asserted prior to launch).

Strict protocol alignment (seed=42, W=0, zero unlabeled pretraining, stride-4 cache):
  - Cache: `caches/dinov2_reg_b14_s4_p4x4_liberogen` (reused without stride-1 extraction).
  - Combination: 5% S5 (369 eps, 20,000 steps, K=8 donor pool, bs=256), `e30.eval_combination_cl` (`seed_base=2000`).
  - Goal Chain : 5% S5 (700 eps, 32,178 steps, K=8 donor pool, bs=256), `e21.eval_closed_loop` (`seed_base=1000`).
  - Full protocols on both benchmarks: `default` (500), `shifted` (500), `counterfactual` (200 Combo / 500 Chain), `no_demo` (200).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
D02_ROOT = Path(__file__).resolve().parent
D02_OUTPUT_DIR = D02_ROOT / "outputs"

DINOV2_MODEL_DIR = REPO_ROOT / "dinov2" / "model" / "dinov2-with-registers-base"
DINOV2_S4_CACHE_DIR = REPO_ROOT / "caches" / "dinov2_reg_b14_s4_liberogen"
DINOV2_P4X4_CACHE_DIR = REPO_ROOT / "caches" / "dinov2_reg_b14_s4_p4x4_liberogen"

COMBO_CLIP_CACHE_DIR = EXP_ROOT / "e30" / "outputs" / "cache" / "combination"
CHAIN_CLIP_CACHE_DIR = EXP_ROOT / "e5" / "outputs" / "cache"
CHAIN_SUBSET_MANIFEST = EXP_ROOT / "e22" / "outputs" / "action_subsets_manifest.json"

# Assigned physical GPUs 0, 1, 2, 3 per GEMINI.md & `python -m e3.egl --list`
GPU_UUIDS: Dict[int, str] = {
    0: "GPU-e0914423-1b44-589b-fdb3-0360e8f79b43",  # Physical GPU 0 (RTX A6000) -> EGL 0
    1: "GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272",  # Physical GPU 1 (RTX A6000) -> EGL 1
    2: "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76",  # Physical GPU 2 (RTX 6000D) -> EGL 2
    3: "GPU-94ebe998-3475-f4c4-c93f-f942851c0230",  # Physical GPU 3 (RTX 6000D) -> EGL 3
}
GPU_EGL_IDS: Dict[int, int] = {0: 0, 1: 1, 2: 2, 3: 3}

# Visual / Action / Architecture constants
DINO_DIM = 768
NUM_CAMERAS = 2
TGT_GRID = 4
NUM_PATCHES_4X4 = TGT_GRID * TGT_GRID  # 16
CHUNK_FRAMES_S4 = 4  # 16 frames @ 20Hz -> 4 frames @ stride-4 (W=0 independent chunks)
DEMO_LATENT_SLOTS = 4  # AnchorPromptPooler4x4(latent_len=4)
QUERY_FRAMES = 2  # [prev, cur]
QUERY_VIEWS = QUERY_FRAMES * NUM_CAMERAS  # 4
NUM_QUERY_TOKENS_4X4 = QUERY_VIEWS * NUM_PATCHES_4X4  # 64

ACTION_HORIZON = 16
EXEC_HORIZON = 12
ACTION_DIM_10D = 10
TEMPORAL_STRIDE_S4 = 4

# D0_2 Slim model dimensions (~44.67M total, <= 50M)
POOLER_DIM = 768
POOLER_HEADS = 8
READER_DIM = 384
READER_HEADS = 8
READER_LAYERS = 4
READER_FFN_DIM = 4 * READER_DIM  # 1536
COND_PROJ_DIM = 12  # 64 tokens x 12 = 768 per stream -> 768 + 768 = 1536
GLOBAL_COND_DIM = 2 * NUM_QUERY_TOKENS_4X4 * COND_PROJ_DIM  # 1536
UNET_DOWN_DIMS: Tuple[int, ...] = (128, 256, 512)
UNET_DIFFUSION_STEP_DIM = 128
UNET_KERNEL_SIZE = 5
UNET_N_GROUPS = 8
MAX_PARAMS_LIMIT = 50_000_000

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

COMBO_GATE_SR_PCT = 44.0
