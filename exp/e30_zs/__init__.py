"""E30-ZS — Strict Zero-Shot Chain-to-Combination Transfer.

Evaluates E29's strictly matched, frozen (Chain Encoder + Chain Policy) systems
(`A_base` vs `B_reuse`, 3 paired seeds `42, 101, 202`) zero-shot on LIBERO-Gen Spatial
Combination's 10 unseen Pick-Place combination tasks (`libero_spatial_selected_combinations_view`)
with ZERO Combination training, ZERO fine-tuning, ZERO adapter/LoRA, and ZERO statistic refitting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
E30_ZS_ROOT = Path(__file__).resolve().parent
E30_ZS_OUTPUT_DIR = E30_ZS_ROOT / "outputs"
E30_ZS_AUDIT_DIR = E30_ZS_OUTPUT_DIR / "audit"
E30_ZS_EVAL_DIR = E30_ZS_OUTPUT_DIR / "eval"
E30_ZS_FIGURES_DIR = E30_ZS_OUTPUT_DIR / "figures"

E29_POLICIES_DIR = REPO_ROOT / "e29" / "outputs" / "downstream" / "policies" / "s5"
E29_ENCODERS_DIR = REPO_ROOT / "e29" / "outputs" / "encoders"
E30_ZS_CHAIN_REF_DIR = REPO_ROOT / "e30" / "outputs" / "combination" / "zero_shot_chain_ref"

CELLS: Tuple[str, ...] = ("A_base", "B_reuse")
SEEDS: Tuple[int, ...] = (42, 101, 202)
PROTOCOLS: Tuple[str, ...] = ("default", "shifted", "counterfactual", "no_demo")

GPU2_UUID = "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76"
GPU3_UUID = "GPU-94ebe998-3475-f4c4-c93f-f942851c0230"
GPU5_UUID = "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5"


def e29_chain_policy_ckpt(cell: str, seed: int) -> Path:
    if cell not in CELLS:
        raise ValueError(f"Unsupported cell={cell!r}; expected {CELLS}")
    p = E29_POLICIES_DIR / cell / f"seed_{int(seed)}" / "best.pt"
    if not p.is_file():
        raise FileNotFoundError(f"Missing E29 Chain policy checkpoint: {p}")
    return p


def zs_eval_dir(cell: str, seed: int) -> Path:
    return E30_ZS_EVAL_DIR / cell / f"seed_{int(seed)}"
