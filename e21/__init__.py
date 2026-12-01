"""E21 — Architecture Ablation for Behavior-Conditioned Closed-Loop ICL.

Studies whether residual latent transfer (`z_hat = z_c + G(z_c, h_q)`) is necessary for
closed-loop 1-shot ICL on top of a strictly frozen Behavior Encoder (`E19 G2`), via:
  - Exp 1: 2x2x2 orthogonal architecture ablation (Reader x Adapter x Decoder) with `lambda_align=0.1`
  - Exp 2: Direct Behavior-Conditioned Policies `a_t = D(z_context, h_q)` (Action-only, no Adapter)
  - Exp 3: BPP-style from-scratch baseline matched in params (~152-154M) and training budget
  - Exp 4: Cross-architecture encoder generalization (`E19 G2` vs `Pure LAM`, `CompactLAM`, `E9`)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
E21_ROOT = Path(__file__).resolve().parent
E21_OUTPUT_DIR = E21_ROOT / "outputs"
E21_CACHE_DIR = E21_OUTPUT_DIR / ".cache"

# Strictly assigned physical GPUs 0, 1, 2, 6 selected by UUID per GEMINI.md
GPU_UUIDS: Dict[int, str] = {
    0: "GPU-e0914423-1b44-589b-fdb3-0360e8f79b43",  # NVIDIA RTX A6000 (48 GB), EGL 0
    1: "GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272",  # NVIDIA RTX A6000 (48 GB), EGL 1
    2: "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76",  # NVIDIA RTX 6000D (85 GB), EGL 2
    6: "GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff",  # NVIDIA RTX PRO 6000 Blackwell (98 GB), EGL 6
}
GPU_EGL_IDS: Dict[int, int] = {0: 0, 1: 1, 2: 2, 6: 6}

# Shared architectural constants matching E20 / E19 / E5
EMBED_DIM = 768
NUM_HEADS = 8
LOCAL_WINDOW_LEN = 16
NUM_BEHAVIOR_TOKENS = 4
NUM_QUERY_TOKENS = 4
BEHAVIOR_STRIDE = 16
ACTION_HORIZON = 16
EXEC_HORIZON = 12
ACTION_DIM_10D = 10

SEEDS: Tuple[int, ...] = (42, 123, 777)

# Default E20 training hyperparameters (strictly matched across all E21 runs)
DEFAULT_EPOCHS = 6
DEFAULT_BATCH_SIZE = 256
DEFAULT_LR = 1.5e-4
DEFAULT_MIN_LR = 1e-5
DEFAULT_WARMUP_STEPS = 500
DEFAULT_BETA1 = 0.9
DEFAULT_BETA2 = 0.95
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_GRAD_CLIP = 1.0
DEFAULT_EMA_DECAY = 0.999
DEFAULT_SELF_RATIO = 0.025


@dataclass(frozen=True)
class ArchSpec:
    """Declarative specification of each E21 policy architecture."""

    arch_key: str
    display_name: str
    experiment: str  # "exp1_ortho", "exp1_actonly", "exp2_direct", "exp3_bpp"
    reader_type: str  # "convex", "xattn", "bpp_scratch"
    adapter_type: str  # "residual", "direct", "none"
    decoder_type: str  # "latent_only", "visual_skip"
    default_lambda_align: float
    uses_behavior_encoder: bool = True
    reader_demo_layers: int = 2
    reader_cross_layers: int = 2
    reader_ffn_dim: int = 1024
    bpp_reader_layers: int = 4


ARCH_REGISTRY: Dict[str, ArchSpec] = {
    # --- Experiment 1: 2x2x2 Orthogonal Architecture Ablation (lambda_align=0.1) ---
    "C_Res_Lat": ArchSpec(
        arch_key="C_Res_Lat",
        display_name="Convex + Residual + Latent-only (E20)",
        experiment="exp1_ortho",
        reader_type="convex",
        adapter_type="residual",
        decoder_type="latent_only",
        default_lambda_align=0.1,
    ),
    "C_Res_Vis": ArchSpec(
        arch_key="C_Res_Vis",
        display_name="Convex + Residual + Visual-Skip",
        experiment="exp1_ortho",
        reader_type="convex",
        adapter_type="residual",
        decoder_type="visual_skip",
        default_lambda_align=0.1,
    ),
    "C_Dir_Lat": ArchSpec(
        arch_key="C_Dir_Lat",
        display_name="Convex + Direct + Latent-only",
        experiment="exp1_ortho",
        reader_type="convex",
        adapter_type="direct",
        decoder_type="latent_only",
        default_lambda_align=0.1,
    ),
    "C_Dir_Vis": ArchSpec(
        arch_key="C_Dir_Vis",
        display_name="Convex + Direct + Visual-Skip",
        experiment="exp1_ortho",
        reader_type="convex",
        adapter_type="direct",
        decoder_type="visual_skip",
        default_lambda_align=0.1,
    ),
    "X_Res_Lat": ArchSpec(
        arch_key="X_Res_Lat",
        display_name="CrossAttn + Residual + Latent-only",
        experiment="exp1_ortho",
        reader_type="xattn",
        adapter_type="residual",
        decoder_type="latent_only",
        default_lambda_align=0.1,
        reader_demo_layers=1,
        reader_cross_layers=2,
        reader_ffn_dim=1024,
    ),
    "X_Res_Vis": ArchSpec(
        arch_key="X_Res_Vis",
        display_name="CrossAttn + Residual + Visual-Skip",
        experiment="exp1_ortho",
        reader_type="xattn",
        adapter_type="residual",
        decoder_type="visual_skip",
        default_lambda_align=0.1,
        reader_demo_layers=1,
        reader_cross_layers=2,
        reader_ffn_dim=1024,
    ),
    "X_Dir_Lat": ArchSpec(
        arch_key="X_Dir_Lat",
        display_name="CrossAttn + Direct + Latent-only",
        experiment="exp1_ortho",
        reader_type="xattn",
        adapter_type="direct",
        decoder_type="latent_only",
        default_lambda_align=0.1,
        reader_demo_layers=1,
        reader_cross_layers=2,
        reader_ffn_dim=1024,
    ),
    "X_Dir_Vis": ArchSpec(
        arch_key="X_Dir_Vis",
        display_name="CrossAttn + Direct + Visual-Skip",
        experiment="exp1_ortho",
        reader_type="xattn",
        adapter_type="direct",
        decoder_type="visual_skip",
        default_lambda_align=0.1,
        reader_demo_layers=1,
        reader_cross_layers=2,
        reader_ffn_dim=1024,
    ),
    # --- Action-only baseline of E20 (lambda_align=0.0) ---
    "C_Res_Lat_ActOnly": ArchSpec(
        arch_key="C_Res_Lat_ActOnly",
        display_name="E20 Action-Only (Convex+Res+Lat, lam=0)",
        experiment="exp1_actonly",
        reader_type="convex",
        adapter_type="residual",
        decoder_type="latent_only",
        default_lambda_align=0.0,
    ),
    # --- Experiment 2: Direct Behavior-Conditioned Policy a_t = D(z_context, h_q) ---
    "Direct_Convex": ArchSpec(
        arch_key="Direct_Convex",
        display_name="Direct Policy (Convex Reader, No Adapter)",
        experiment="exp2_direct",
        reader_type="convex",
        adapter_type="none",
        decoder_type="visual_skip",
        default_lambda_align=0.0,
    ),
    "Direct_XAttn": ArchSpec(
        arch_key="Direct_XAttn",
        display_name="Direct Policy (2L CrossAttn Reader, No Adapter)",
        experiment="exp2_direct",
        reader_type="xattn",
        adapter_type="none",
        decoder_type="visual_skip",
        default_lambda_align=0.0,
        reader_demo_layers=1,
        reader_cross_layers=2,
        reader_ffn_dim=1024,
    ),
    "Direct_XAttn_Matched": ArchSpec(
        arch_key="Direct_XAttn_Matched",
        display_name="Direct Policy (4L CrossAttn Matched ~153M)",
        experiment="exp2_direct",
        reader_type="xattn",
        adapter_type="none",
        decoder_type="visual_skip",
        default_lambda_align=0.0,
        reader_demo_layers=2,
        reader_cross_layers=4,
        reader_ffn_dim=2048,
    ),
    # --- Experiment 3: BPP-style from scratch (~154M, no frozen behavior encoder) ---
    "BPP_Scratch": ArchSpec(
        arch_key="BPP_Scratch",
        display_name="BPP-Style From Scratch (4L Reader + Visual-Skip)",
        experiment="exp3_bpp",
        reader_type="bpp_scratch",
        adapter_type="none",
        decoder_type="visual_skip",
        default_lambda_align=0.0,
        uses_behavior_encoder=False,
        bpp_reader_layers=4,
    ),
}

EXP1_ARCH_KEYS: List[str] = [
    "C_Res_Lat",
    "C_Res_Vis",
    "C_Dir_Lat",
    "C_Dir_Vis",
    "X_Res_Lat",
    "X_Res_Vis",
    "X_Dir_Lat",
    "X_Dir_Vis",
]

EXP2_ARCH_KEYS: List[str] = [
    "C_Res_Lat_ActOnly",
    "Direct_Convex",
    "Direct_XAttn",
    "Direct_XAttn_Matched",
]

EXP3_ARCH_KEYS: List[str] = [
    "BPP_Scratch",
]
