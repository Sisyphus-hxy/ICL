"""DEX2-1 — Demo-Conditioned Closed-Loop Dexterous In-Context Learning."""

import os
from pathlib import Path

DEX2_ROOT = Path(os.environ.get("DEX2_ROOT", Path(__file__).resolve().parent))
REPO_ROOT = DEX2_ROOT.parents[1]
DEX1_ROOT = Path(os.environ.get("DEX1_ROOT", REPO_ROOT / "dex" / "dex1"))
HANDSON_DATASET_ROOT = Path(
    os.environ.get("HANDSON_DATASET_ROOT", REPO_ROOT / "datasets" / "dexterous" / "handson")
)

DEX1_AUDIT_DIR = Path(os.environ.get("DEX1_AUDIT_DIR", DEX1_ROOT / "audit"))
DEX1_VISUAL_CACHE_DIR = Path(os.environ.get("DEX1_VISUAL_CACHE_DIR", DEX1_ROOT / "cache" / "visual"))
DEX1_EVAL_CACHE_DIR = Path(os.environ.get("DEX1_EVAL_CACHE_DIR", DEX1_ROOT / "cache" / "eval_only"))
DEX1_CKPT_DIR = Path(os.environ.get("DEX1_CKPT_DIR", DEX1_ROOT / "outputs" / "checkpoints"))

CACHE_DIR = Path(os.environ.get("DEX2_CACHE_DIR", DEX2_ROOT / "cache"))
OUTPUT_DIR = Path(os.environ.get("DEX2_OUTPUT_DIR", DEX2_ROOT / "outputs"))

VIEWS = ("front", "wrist_left", "wrist_right")
NUM_VIEWS = 3
DINO_DIM = 768
NUM_SPATIAL_PATCHES = 16
WINDOW_LEN = 16
STRIDE_10HZ = 3

# HandsOn EEF52 control contract @ 30 Hz
CONTROL_HZ = 30
STATE_DIM = 52
ACTION_DIM = 52
CONT_DIM = 58  # per side: xyz(3) + rot6d(6) + hand20(20) = 29; 2 sides = 58
ACTION_HORIZON = 15  # 0.5s chunk @ 30 Hz (matches render_stride=15 cleanly)

# Demo temporal windowing over 10 Hz visual cache
DEMO_WINDOW_STRIDE = 4
DEMO_MAX_WINDOWS = 64

# DEX1 encoder latent geometry
ENC_EMBED_DIM = 512
ENC_OP_DIM = 256
ENC_RES_DIM = 256
NUM_BEHAVIOR_QUERIES = 4

# Physical GPU UUIDs
GPU1_UUID = "GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272"
GPU5_UUID = "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5"
