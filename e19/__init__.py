"""E19: Relation Scaling and Reuse Mechanism Validation.

Builds on E18's converged pure-video behavior representation framework (URBE / PureReuse-Min /
CV-Geo URBE) with five rigorous validation pillars:
  1. Core Method Reproducibility (3 independent seeds for A1 PureReuse-Min & G2 CV-Geo URBE,
     strictly controlled parameter/budget/eval protocols, plus LAPA & CycleMimic paper-fidelity audits).
  2. Reuse Mechanism (explaining A1 3.6% vs G2 98.6% counterfactual adoption via donor intervention,
     predictor dependence, matching quality, subspace ablation, frozen-encoder predictor swap,
     and minimal end-to-end fixes).
  3. Relation Scaling & Matchability (independently decoupling pool size M, effective match density,
     relation diversity, and retrieval compute at fixed video data & steps, plus a validated
     quantitative Matchability model).
  4. Large-Scale Relation Learning (diagnosing 1024 FIFO degradation by comparing Real-Time Online
     encoding, Momentum Encoder queues up to M=4096, historical FIFO queues, and match-confidence
     filtering — distinguishing donor retrieval precision from true representation gains).
  5. Generalization & Compactness OOD Deficit (evaluating core methods & relation scaling on
     strictly unseen LIBERO suites and RLBench-18, verifying in-domain RLBench relation scaling,
     and mechanistically explaining & testing the compact-representation OOD trade-off).
"""

from pathlib import Path

from e9 import DEFAULT_DENSE_CACHE_DIR, DEFAULT_STAGE1_LOCAL_CKPT, E5_CACHE_DIR, ROOT
from e16 import MOTION_CACHE_DIR, MOTION_FEAT_DIM, OUTPUT_ROOT as E16_OUTPUT_ROOT
from e17 import OUTPUT_ROOT as E17_OUTPUT_ROOT
from e18 import CV_GEO_DIR, GEN_CACHE_DIR, OUTPUT_ROOT as E18_OUTPUT_ROOT

E19_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = E19_ROOT / "outputs"

# Four idle GPUs explicitly approved for E19 (strictly selected by UUID per AGENTS.md)
GPU0_UUID = "GPU-e0914423-1b44-589b-fdb3-0360e8f79b43"  # RTX A6000 (48 GB)
GPU1_UUID = "GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272"  # RTX A6000 (48 GB)
GPU2_UUID = "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76"  # RTX 6000D (85 GB)
GPU6_UUID = "GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff"  # RTX PRO 6000 Blackwell (97 GB)

SEEDS_DEFAULT = (42, 123, 777)

__all__ = [
    "CV_GEO_DIR",
    "DEFAULT_DENSE_CACHE_DIR",
    "DEFAULT_STAGE1_LOCAL_CKPT",
    "E16_OUTPUT_ROOT",
    "E17_OUTPUT_ROOT",
    "E18_OUTPUT_ROOT",
    "E19_ROOT",
    "E5_CACHE_DIR",
    "GEN_CACHE_DIR",
    "GPU0_UUID",
    "GPU1_UUID",
    "GPU2_UUID",
    "GPU6_UUID",
    "MOTION_CACHE_DIR",
    "MOTION_FEAT_DIM",
    "OUTPUT_ROOT",
    "ROOT",
    "SEEDS_DEFAULT",
]
