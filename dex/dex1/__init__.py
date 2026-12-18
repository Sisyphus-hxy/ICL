"""DEX1 — Synchronized Multi-View Dexterous Behavior Representation."""

import os
from pathlib import Path

DEX1_ROOT = Path(os.environ.get("DEX1_ROOT", Path(__file__).resolve().parent))
AUDIT_DIR = Path(os.environ.get("DEX1_AUDIT_DIR", DEX1_ROOT / "audit"))
VISUAL_CACHE_DIR = Path(os.environ.get("DEX1_VISUAL_CACHE_DIR", DEX1_ROOT / "cache" / "visual"))
EVAL_CACHE_DIR = Path(os.environ.get("DEX1_EVAL_CACHE_DIR", DEX1_ROOT / "cache" / "eval_only"))
OUTPUT_DIR = Path(os.environ.get("DEX1_OUTPUT_DIR", DEX1_ROOT / "outputs"))

VIEWS = ("front", "wrist_left", "wrist_right")
NUM_VIEWS = 3
DINO_DIM = 768
NUM_SPATIAL_PATCHES = 16  # 4x4 grid from DINOv3 ViT-B/16
WINDOW_LEN = 16           # 16 frames @ 10 Hz = 1.6 s
STRIDE = 3                # 30 Hz -> 10 Hz

EMBED_DIM = 512
OP_DIM = 256
RES_DIM = 256
NUM_BEHAVIOR_QUERIES = 4
NUM_SPATIAL_QUERIES = 4
NUM_HEADS = 8

# Physical GPU 2 UUID (per user directive: GPU 2 ONLY, do NOT use GPU 3)
GPU2_UUID = "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76"
