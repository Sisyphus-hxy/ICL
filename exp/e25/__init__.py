"""E25 — Reuse-Induced Behavioral Retrieval.

Investigates whether Cross-Demo Reuse shapes a latent space better suited for
cross-scene local behavioral retrieval, and whether the learned E19 Reuse Q/K
relation scoring mechanism outperforms standard cosine similarity.

Phases:
  - Phase A: Zero-training offline retrieval over the identical V100 bank
             (210,701 stride-16 train-only segments; zero Task ID, zero Layout ID,
             zero Query future frames; strict self-episode & overlap exclusion).
  - Phase B: Comprehensive offline evaluation:
             Top-1/Top-8 retrieval quality, normalized action MAE & D_act,
             Grasp/Release phase agreement & F1, Frozen E19 Predictor cross-demo
             prediction error, score-vs-transfer-error Spearman correlation,
             Directional Compatibility (A<-B vs B<-A), latent geometry audit,
             and zero-training frozen B1 policy counterfactual Val DDIM check.
  - Phase C: Closed-loop verification in E24-B1 (gated strictly on Phase A/B showing
             a clear empirical advantage).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

from e22 import E22_METHODS, EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS, REPO_ROOT
from e24 import DEFAULT_SEED, E24_PHASE_B_DIR, E24_TABLES_DIR, FIXED_DONOR_K, GPU_EGL_IDS, GPU_UUIDS

E25_ROOT = Path(__file__).resolve().parent
E25_OUTPUT_DIR = E25_ROOT / "outputs"
E25_PHASE_A_DIR = E25_OUTPUT_DIR / "phase_a"
E25_TABLES_DIR = E25_PHASE_A_DIR / "tables"
E25_PHASE_B_DIR = E25_OUTPUT_DIR / "phase_b"
E25_DIAG_DIR = E25_OUTPUT_DIR / "diagnostics"
E25_FIGURES_DIR = E25_OUTPUT_DIR / "figures"
E25_PHASE_C_DIR = E25_OUTPUT_DIR / "phase_c"

OP_DIM = 384
LOCAL_TOP_K = 8

G2_FULL_CKPT = REPO_ROOT / str(E22_METHODS["e19_g2"].encoder_ckpt)
G2_NOREUSE_CKPT = REPO_ROOT / str(E22_METHODS["g2_no_reuse"].encoder_ckpt)

# 6 Core Methods matching E25 Phase A specification 1-to-1
CORE_METHOD_KEYS: Tuple[str, ...] = (
    "g2_full_cos",
    "g2_zop_cos",
    "e19_reuse_qk",
    "noreuse_zop_cos",
    "clip_16f_cos",
    "oracle_action",
)

# Supplementary scientific controls / ablations (same candidate pool & protocol)
DIAGNOSTIC_METHOD_KEYS: Tuple[str, ...] = (
    "noreuse_full_cos",
    "g2_zres_cos",
    "g2_full_cos_raw",
    "g2_zop_cos_raw",
    "e19_reuse_kq_rev",
    "e19_reuse_qk_sym",
    "e19_reuse_qq",
    "e19_reuse_kk",
    "clip_4f_cos",
    "clip_v0_cos",
    "random_v100",
)

ALL_METHOD_KEYS: Tuple[str, ...] = CORE_METHOD_KEYS + DIAGNOSTIC_METHOD_KEYS

METHOD_DISPLAY_NAMES = {
    "g2_full_cos": "G2 Full Cosine (3072D)",
    "g2_zop_cos": "G2 Full z_op Cosine (1536D)",
    "e19_reuse_qk": "E19 Reuse Q/K (A<-B)",
    "noreuse_zop_cos": "G2-NoReuse z_op Cosine (1536D)",
    "clip_16f_cos": "CLIP Cosine (16f Mean)",
    "oracle_action": "Oracle Action Matching (Upper Bound)",
    "noreuse_full_cos": "G2-NoReuse Full Cosine (3072D)",
    "g2_zres_cos": "G2 Full z_res Cosine (1536D)",
    "g2_full_cos_raw": "G2 Full Cosine (Uncentered)",
    "g2_zop_cos_raw": "G2 Full z_op Cosine (Uncentered)",
    "e19_reuse_kq_rev": "E19 Reuse K->Q (B<-A Reversed)",
    "e19_reuse_qk_sym": "E19 Reuse Q/K Symmetric",
    "e19_reuse_qq": "E19 Reuse Q-Q Cosine",
    "e19_reuse_kk": "E19 Reuse K-K Cosine",
    "clip_4f_cos": "CLIP-4f Temporal Cosine",
    "clip_v0_cos": "CLIP-v0 Static Cosine",
    "random_v100": "Random V100 Baseline",
}

__all__ = [
    "ALL_METHOD_KEYS",
    "CORE_METHOD_KEYS",
    "DEFAULT_SEED",
    "DIAGNOSTIC_METHOD_KEYS",
    "E24_PHASE_B_DIR",
    "E24_TABLES_DIR",
    "E25_DIAG_DIR",
    "E25_FIGURES_DIR",
    "E25_OUTPUT_DIR",
    "E25_PHASE_A_DIR",
    "E25_PHASE_B_DIR",
    "E25_PHASE_C_DIR",
    "E25_ROOT",
    "E25_TABLES_DIR",
    "EMBED_DIM",
    "FIXED_DONOR_K",
    "G2_FULL_CKPT",
    "G2_NOREUSE_CKPT",
    "GPU_EGL_IDS",
    "GPU_UUIDS",
    "LOCAL_TOP_K",
    "LOCAL_WINDOW_LEN",
    "METHOD_DISPLAY_NAMES",
    "NUM_BEHAVIOR_TOKENS",
    "OP_DIM",
    "REPO_ROOT",
]
