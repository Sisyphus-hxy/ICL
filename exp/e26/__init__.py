"""E26 — Reuse-Aligned Behavioral Compatibility Learning.

Addresses the core limitation exposed by E25:
  - E19 Reuse Q/K learned cross-demo visual state-change relations (high PredMSE Spearman)
    but suffered 3.6x K-side rank compression (erank=32.4), strong marginal hub bias (67.7%),
    elevated hubness (Gini=0.932), and degraded local action retrieval (+58.7% Top-1 MAE10).
  - Pure Action Matching (Oracle Action) minimizes action error but degrades visual
    state-change transfer (Frozen E19 PredMSE jumps 3.1x in excess error) because it ignores
    interaction geometry and scene-conditioned state-change compatibility.

E26 freezes the existing G2 Full encoder (`z_op`, 1536D) and trains a lightweight directed
projection + compatibility scorer:
    h_A = P_q(z_A),  h_B = P_k(z_B),  s(A <- B) = R_theta(h_A, h_B)
with a joint objective:
    L = L_compat + lambda_reuse * L_reuse + lambda_reg * L_reg
where:
  - L_compat: Multi-factor pairwise ranking loss strictly on the 5% labeled split (S5_cal_train,
    560 episodes), combining normalized motion structure, grasp/contact/release phase,
    interaction geometry, directed state-change transferability, and 3 hard negative classes.
  - L_reuse: Auxiliary unlabeled cross-demo state-change transfer supervision over V100 via
    frozen E19 forward_pred (preventing pure action-matching myopia).
  - L_reg: Anti-rank-collapse (spectral Gram uniformity on BOTH h_A and h_B), zero-mean
    centering, anti-hubness column load balancing, and marginal-bias suppression.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

from e22 import E22_METHODS, EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS, REPO_ROOT
from e24 import DEFAULT_SEED, E24_PHASE_B_DIR, E24_TABLES_DIR, FIXED_DONOR_K, GPU_EGL_IDS, GPU_UUIDS

E26_ROOT = Path(__file__).resolve().parent
E26_OUTPUT_DIR = E26_ROOT / "outputs"
E26_CACHE_DIR = E26_OUTPUT_DIR / "cache"
E26_MODELS_DIR = E26_OUTPUT_DIR / "models"
E26_TABLES_DIR = E26_OUTPUT_DIR / "tables"
E26_EVAL_DIR = E26_OUTPUT_DIR / "eval"
E26_FIGURES_DIR = E26_OUTPUT_DIR / "figures"

OP_DIM = 384
Z_OP_DIM = NUM_BEHAVIOR_TOKENS * OP_DIM  # 1536
PROJ_DIM = 512
SKEW_RANK = 64
LOCAL_TOP_K = 8

G2_FULL_CKPT = REPO_ROOT / str(E22_METHODS["e19_g2"].encoder_ckpt)

# 5 Core Comparison Methods specified by E26 Section 4
CORE_METHOD_KEYS: Tuple[str, ...] = (
    "g2_full_cos",
    "g2_zop_cos",
    "e19_reuse_qk",
    "e26_compat",
    "oracle_action",
)

# Controlled E26 Ablations & Diagnostic Controls
ABLATION_METHOD_KEYS: Tuple[str, ...] = (
    "e26_dir_cal",        # Bounded-asymmetry directed scorer (diagnostic fix for skew over-budget)
    "e26_dir_cal_rev",    # Reversed direction B <- A of e26_dir_cal
    "e26_no_reuse",       # lambda_reuse = 0 (L_compat + L_reg only)
    "e26_action_only",    # Pure Action Distance ranking (no phase/contact/geo/pred factors, no L_reuse)
    "e26_no_reg",         # lambda_reg = 0 (tests rank collapse & hubness without L_reg)
    "e26_sym",            # Symmetric projection (P_q = P_k, no skew directional term)
    "e26_high_reuse",     # High lambda_reuse = 1.0 (tests Reuse dominance trade-off)
    "e26_compat_rev",     # Reversed direction B <- A of e26_compat (directional sanity check)
    "e26_compat_sym",     # Symmetrized 0.5 * (s(A<-B) + s(B<-A)) of e26_compat
)

ALL_METHOD_KEYS: Tuple[str, ...] = CORE_METHOD_KEYS + ABLATION_METHOD_KEYS

METHOD_DISPLAY_NAMES: Dict[str, str] = {
    "g2_full_cos": "G2 Cosine (E25 Baseline)",
    "g2_zop_cos": "G2 z_op Cosine (1536D)",
    "e19_reuse_qk": "E19 Raw Q/K (A<-B)",
    "e26_compat": "E26 Compatibility (Full)",
    "e26_dir_cal": "E26 Directed-Calibrated (Bounded Asym)",
    "e26_dir_cal_rev": "E26 Directed-Calibrated Reversed (B<-A)",
    "oracle_action": "Oracle Action Matching (Upper Bound)",
    "e26_no_reuse": "E26 Ablation: No L_reuse (lam_r=0)",
    "e26_action_only": "E26 Ablation: Action-Only Ranking",
    "e26_no_reg": "E26 Ablation: No L_reg (lam_reg=0)",
    "e26_sym": "E26 Ablation: Symmetric (Pq=Pk)",
    "e26_high_reuse": "E26 Ablation: High Reuse (lam_r=1.0)",
    "e26_compat_rev": "E26 Compatibility Reversed (B<-A)",
    "e26_compat_sym": "E26 Compatibility Symmetrized",
}

__all__ = [
    "ABLATION_METHOD_KEYS",
    "ALL_METHOD_KEYS",
    "CORE_METHOD_KEYS",
    "DEFAULT_SEED",
    "E24_PHASE_B_DIR",
    "E24_TABLES_DIR",
    "E26_CACHE_DIR",
    "E26_EVAL_DIR",
    "E26_FIGURES_DIR",
    "E26_MODELS_DIR",
    "E26_OUTPUT_DIR",
    "E26_ROOT",
    "E26_TABLES_DIR",
    "EMBED_DIM",
    "FIXED_DONOR_K",
    "G2_FULL_CKPT",
    "GPU_EGL_IDS",
    "GPU_UUIDS",
    "LOCAL_TOP_K",
    "LOCAL_WINDOW_LEN",
    "METHOD_DISPLAY_NAMES",
    "NUM_BEHAVIOR_TOKENS",
    "OP_DIM",
    "PROJ_DIM",
    "REPO_ROOT",
    "SKEW_RANK",
    "Z_OP_DIM",
]
