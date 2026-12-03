"""E24 — Can Unlabeled Videos Improve Few-Shot Robot ICL?

Core Research Question:
  With action labels fixed at 5% (700 S_5% episodes), can the extra 95% unlabeled
  videos (13,295 U_95% videos, actions strictly hidden) improve closed-loop 1-shot ICL?
  Does Cross-Demo Reuse (G2 Full vs G2-NoReuse) make the model better at exploiting
  these unlabeled videos?

Phase A — Controlled 2x2 Causal Factorial + Matched-Unique-Donor Controls:
  - Frozen Encoders (reused directly from E22, zero retraining):
      * `g2_no_reuse`: E22 G2-NoCrossDemoReuse (`e22/outputs/encoders/g2_no_reuse_s42/last_ema.pt`)
      * `e19_g2`     : E22 G2 Full (`e18/outputs/p2_g2_crossview_geo/last_ema.pt`)
  - Donor Pools (Oracle-Task diagnostic matching, exact E23 O_task_top8 protocol, fixed K=8 slots):
      * `S5`          : 700 action-labeled videos (u(q) in {1, 2}, mean 1.334, cyclic-padded to K=8)
      * `V100`        : 13,995 training videos (u(q) = 8, ~97.25% U_95% pairs, exact E23 O_task_top8)
      * `V100_MatchedU`: Control restricting V100 to the exact per-query unique donor count u(q) of S5
                         (cyclic-padded to K=8), isolating Pool Quality vs Unique Donor Diversity.
  - Strict Anti-Leakage & Identicality Guarantees:
      * Under the same Pool, G2-NoReuse and G2 Full share BIT-IDENTICAL Donor IDs and RNG draw indices.
      * Policy action supervision is strictly restricted to the 700 S_5% queries (68,648 starts).
      * Zero U_95% action labels are ever read, supervised, filtered, or tuned on.
      * Oracle-Task matching uses training-time `task_id` ONLY as a controlled diagnostic and is
        explicitly gated behind `--allow-diagnostic-oracle`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
E24_ROOT = Path(__file__).resolve().parent
E24_OUTPUT_DIR = E24_ROOT / "outputs"
E24_PHASE_A_DIR = E24_OUTPUT_DIR / "phase_a"
E24_TABLES_DIR = E24_PHASE_A_DIR / "tables"
E24_POLICIES_DIR = E24_PHASE_A_DIR / "policies"
E24_EVAL_DIR = E24_PHASE_A_DIR / "eval"
E24_FIGURES_DIR = E24_OUTPUT_DIR / "figures"
E24_PHASE_B_DIR = E24_OUTPUT_DIR / "phase_b"

# Physical GPU -> UUID & EGL mapping verified per GEMINI.md
GPU_UUIDS: Dict[int, str] = {
    0: "GPU-e0914423-1b44-589b-fdb3-0360e8f79b43",  # NVIDIA RTX A6000 (48 GB), EGL 0
    1: "GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272",  # NVIDIA RTX A6000 (48 GB), EGL 1
    2: "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76",  # NVIDIA RTX 6000D (85 GB), EGL 2
    3: "GPU-94ebe998-3475-f4c4-c93f-f942851c0230",  # NVIDIA RTX 6000D (85 GB), EGL 3
    4: "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69",  # NVIDIA RTX 6000D (85 GB), EGL 4
    5: "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5",  # NVIDIA RTX 6000D (85 GB), EGL 5
    6: "GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff",  # NVIDIA RTX PRO 6000 Blackwell (98 GB), EGL 6
}
GPU_EGL_IDS: Dict[int, int] = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6}

ACTION_BUDGET_PCT = 5
DEFAULT_SEED = 42
FIXED_DONOR_K = 8
ALL_PROTOCOLS: Tuple[str, ...] = ("default", "shifted", "oracle_gt", "counterfactual", "no_demo")


@dataclass(frozen=True)
class E24PhaseACondition:
    """Unified specification of a Phase A condition."""

    key: str
    cell_label: str
    display_name: str
    encoder_key: str        # E22 method_key: "g2_no_reuse" or "e19_g2"
    encoder_label: str      # "G2-NoReuse" or "G2 Full"
    pool_key: str           # "s5_k8", "v100_k8", "v100_matchu_k8"
    pool_label: str         # "S5 (K=8)", "V100 (K=8)", "V100-MatchedU (K=8)"
    table_filename: str
    is_primary_2x2: bool
    uses_task_id: bool = True
    diagnostic_oracle: bool = True


PHASE_A_CONDITIONS: Dict[str, E24PhaseACondition] = {
    "A_noreuse_s5_k8": E24PhaseACondition(
        key="A_noreuse_s5_k8",
        cell_label="A",
        display_name="A: G2-NoReuse × S5 Pool (K=8 padded)",
        encoder_key="g2_no_reuse",
        encoder_label="G2-NoReuse",
        pool_key="s5_k8",
        pool_label="S5 (u=1.33, K=8)",
        table_filename="s5_oracle_task_k8.pt",
        is_primary_2x2=True,
    ),
    "B_noreuse_v100_k8": E24PhaseACondition(
        key="B_noreuse_v100_k8",
        cell_label="B",
        display_name="B: G2-NoReuse × V100 Pool (K=8)",
        encoder_key="g2_no_reuse",
        encoder_label="G2-NoReuse",
        pool_key="v100_k8",
        pool_label="V100 (u=8.00, K=8)",
        table_filename="v100_oracle_task_k8.pt",
        is_primary_2x2=True,
    ),
    "C_full_s5_k8": E24PhaseACondition(
        key="C_full_s5_k8",
        cell_label="C",
        display_name="C: G2 Full × S5 Pool (K=8 padded)",
        encoder_key="e19_g2",
        encoder_label="G2 Full",
        pool_key="s5_k8",
        pool_label="S5 (u=1.33, K=8)",
        table_filename="s5_oracle_task_k8.pt",
        is_primary_2x2=True,
    ),
    "D_full_v100_k8": E24PhaseACondition(
        key="D_full_v100_k8",
        cell_label="D",
        display_name="D: G2 Full × V100 Pool (K=8)",
        encoder_key="e19_g2",
        encoder_label="G2 Full",
        pool_key="v100_k8",
        pool_label="V100 (u=8.00, K=8)",
        table_filename="v100_oracle_task_k8.pt",
        is_primary_2x2=True,
    ),
    "B_ctrl_noreuse_v100_matchu": E24PhaseACondition(
        key="B_ctrl_noreuse_v100_matchu",
        cell_label="B-Ctrl",
        display_name="B-Ctrl: G2-NoReuse × V100-MatchedU (u=1.33, K=8 padded)",
        encoder_key="g2_no_reuse",
        encoder_label="G2-NoReuse",
        pool_key="v100_matchu_k8",
        pool_label="V100-MatchedU (u=1.33, K=8)",
        table_filename="v100_oracle_task_matchu_k8.pt",
        is_primary_2x2=False,
    ),
    "D_ctrl_full_v100_matchu": E24PhaseACondition(
        key="D_ctrl_full_v100_matchu",
        cell_label="D-Ctrl",
        display_name="D-Ctrl: G2 Full × V100-MatchedU (u=1.33, K=8 padded)",
        encoder_key="e19_g2",
        encoder_label="G2 Full",
        pool_key="v100_matchu_k8",
        pool_label="V100-MatchedU (u=1.33, K=8)",
        table_filename="v100_oracle_task_matchu_k8.pt",
        is_primary_2x2=False,
    ),
}

PRIMARY_2X2_KEYS: Tuple[str, ...] = (
    "A_noreuse_s5_k8",
    "B_noreuse_v100_k8",
    "C_full_s5_k8",
    "D_full_v100_k8",
)
CONTROL_MATCHU_KEYS: Tuple[str, ...] = (
    "B_ctrl_noreuse_v100_matchu",
    "D_ctrl_full_v100_matchu",
)


def phase_a_policy_dir(cond_key: str, seed: int = DEFAULT_SEED) -> Path:
    return E24_POLICIES_DIR / cond_key / f"seed{int(seed)}"


def phase_a_eval_dir(cond_key: str, seed: int = DEFAULT_SEED) -> Path:
    return E24_EVAL_DIR / cond_key / f"seed{int(seed)}"
