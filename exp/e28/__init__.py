"""E28 — Experience-Conditioned Robot Policy.

Directly addresses the Readout bottleneck exposed in E27:
  In E24-B1 and E27, retrieved historical experiences were mixed into the original Demo
  latent inside CrossAttnBehaviorReader and attenuated 0.58x by SpatialAdapter, yielding
  only 1.11% z_hat change (cos=0.99985) and zero net policy readout gain over G2 Cosine.

Core Hypothesis:
  Retrieved Experiences should be INDEPENDENT inputs to the policy, not merely residual
  modifications of the original demonstration.

Architecture & Experimental Suite:
  - Intact Original Demo Pathway: 100% preserved (full temporal ordering, zero b_aug mixing).
  - Scheme A (Independent Memory Tokens): Independent Cross-Attention Experience Reader +
    Zero-Shortcut State-Dependent Gated Memory Adapter injecting directly into Action Decoder,
    with E27 Compatibility Score as Attention Prior and learned Null/Skip token.
  - Scheme B (Action Prior): S5-only 5-fold OOF Action Proxy predictions on retrieved
    experiences injected as independent global + horizon-aligned 16-step conditioning into
    the Diffusion Decoder (never replacing the final action; preserving Demo & visual cond).
  - Scheme C (Query-Conditioned Retrieval, exploratory): Reranks Top-128 behaviorally
    compatible candidates using BOTH E27 behavioral compatibility AND current Query initial
    observation v0_q / spatial executability (strictly ZERO Query future frames).
"""

from __future__ import annotations

from pathlib import Path

from e22 import E22_METHODS, EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS, REPO_ROOT
from e24 import (
    DEFAULT_SEED,
    E24_OUTPUT_DIR,
    E24_PHASE_A_DIR,
    E24_PHASE_B_DIR,
    E24_TABLES_DIR,
    FIXED_DONOR_K,
    GPU_EGL_IDS,
    GPU_UUIDS,
)
from e25 import E25_TABLES_DIR
from e27 import (
    E27_PHASE_A_DIR,
    E27_PHASE_B_DIR,
    E27_PHASE_C_DIR,
    E27_TABLES_DIR,
    G2_FULL_CKPT,
    LOCAL_TOP_K,
    OP_DIM,
)

E28_ROOT = Path(__file__).resolve().parent
E28_OUTPUT_DIR = E28_ROOT / "outputs"
E28_READOUT_DIR = E28_OUTPUT_DIR / "readout"
E28_MODELS_DIR = E28_OUTPUT_DIR / "models"
E28_QC_DIR = E28_OUTPUT_DIR / "query_cond"
E28_CLOSED_LOOP_DIR = E28_OUTPUT_DIR / "closed_loop"
E28_FIGURES_DIR = E28_OUTPUT_DIR / "figures"

# Pure intact-Demo frozen base checkpoint (E24-B0 / C_full_s5_k8) and E24-B1 reference
E24_B0_CKPT = E24_PHASE_A_DIR / "policies" / "C_full_s5_k8" / "seed42" / "best.pt"
E24_B1_CKPT = E24_PHASE_B_DIR / "policies" / "B1_local_beh_aug" / "seed42" / "best.pt"

__all__ = [
    "DEFAULT_SEED",
    "E22_METHODS",
    "E24_B0_CKPT",
    "E24_B1_CKPT",
    "E24_OUTPUT_DIR",
    "E24_PHASE_A_DIR",
    "E24_PHASE_B_DIR",
    "E24_TABLES_DIR",
    "E25_TABLES_DIR",
    "E27_PHASE_A_DIR",
    "E27_PHASE_B_DIR",
    "E27_PHASE_C_DIR",
    "E27_TABLES_DIR",
    "E28_CLOSED_LOOP_DIR",
    "E28_FIGURES_DIR",
    "E28_MODELS_DIR",
    "E28_OUTPUT_DIR",
    "E28_QC_DIR",
    "E28_READOUT_DIR",
    "E28_ROOT",
    "EMBED_DIM",
    "FIXED_DONOR_K",
    "G2_FULL_CKPT",
    "GPU_EGL_IDS",
    "GPU_UUIDS",
    "LOCAL_TOP_K",
    "LOCAL_WINDOW_LEN",
    "NUM_BEHAVIOR_TOKENS",
    "OP_DIM",
    "REPO_ROOT",
]
