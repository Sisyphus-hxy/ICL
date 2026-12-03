"""E27 — Coarse-to-Fine Behavioral Retrieval & Readout.

Investigates the core bottleneck exposed by E26:
  - Global behavioral compatibility ranking improved substantially (+0.128 Spearman,
    +7.5 ~ +16.5 pp Hard-Negative AUROC), yet Top-K fine-grained retrieval and
    Frozen E24-B1 Policy Readout showed no gain over G2 Cosine.
  - Good donors ALREADY exist inside the local Top-64/128 coarse candidate pool,
    but bi-encoder dot products fail to select the best fine-grained donor.

E27 executes a clean, strictly zero-leakage three-phase pipeline:
  - Phase A: Zero-training Coarse Candidate Recall Diagnosis over 210,701 V100 clips
             comparing G2 z_op Cosine, E26 Sym, E26 Dir-Cal, and budget-matched merges.
  - Phase B: Lightweight Cross-Pair Reranker g_phi(z_A, z_B, |z_A-z_B|, z_A*z_B, d_a_hat, d_v_hat)
             with S5-only action/interaction proxy and frozen E19 visual state-change
             consistency (ZERO query future frames, ZERO U95 GT actions, ZERO task/layout IDs).
  - Phase C: Policy Readout Verification on Frozen E24-B1 (No-Aug, G2, E27, Oracle, Hard-Neg)
             followed by controlled Reader-only adaptation (Compatibility Attention Prior +
             independent Top-K tokens, Policy backbone strictly frozen) if warranted.
  - Closed-Loop Gate: Trigger full closed-loop training/eval ONLY when independent Val shows
             both clear fine-grained retrieval gains AND positive Policy Readout evidence.
"""

from __future__ import annotations

from pathlib import Path

from e22 import E22_METHODS, EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS, REPO_ROOT
from e24 import DEFAULT_SEED, E24_PHASE_B_DIR, E24_TABLES_DIR, FIXED_DONOR_K, GPU_EGL_IDS, GPU_UUIDS
from e26 import (
    E26_CACHE_DIR,
    E26_MODELS_DIR,
    G2_FULL_CKPT,
    LOCAL_TOP_K,
    OP_DIM,
    PROJ_DIM,
    Z_OP_DIM,
)

E27_ROOT = Path(__file__).resolve().parent
E27_OUTPUT_DIR = E27_ROOT / "outputs"
E27_PHASE_A_DIR = E27_OUTPUT_DIR / "phase_a"
E27_PHASE_B_DIR = E27_OUTPUT_DIR / "phase_b"
E27_PHASE_C_DIR = E27_OUTPUT_DIR / "phase_c"
E27_TABLES_DIR = E27_OUTPUT_DIR / "tables"
E27_FIGURES_DIR = E27_OUTPUT_DIR / "figures"

__all__ = [
    "DEFAULT_SEED",
    "E22_METHODS",
    "E24_PHASE_B_DIR",
    "E24_TABLES_DIR",
    "E26_CACHE_DIR",
    "E26_MODELS_DIR",
    "E27_FIGURES_DIR",
    "E27_OUTPUT_DIR",
    "E27_PHASE_A_DIR",
    "E27_PHASE_B_DIR",
    "E27_PHASE_C_DIR",
    "E27_ROOT",
    "E27_TABLES_DIR",
    "EMBED_DIM",
    "FIXED_DONOR_K",
    "G2_FULL_CKPT",
    "GPU_EGL_IDS",
    "GPU_UUIDS",
    "LOCAL_TOP_K",
    "LOCAL_WINDOW_LEN",
    "NUM_BEHAVIOR_TOKENS",
    "OP_DIM",
    "PROJ_DIM",
    "REPO_ROOT",
    "Z_OP_DIM",
]
