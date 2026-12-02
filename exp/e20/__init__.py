"""E20 — Closed-Loop In-Context Imitation Validation on LIBERO-Gen Goal Chain.

Validates whether E16-E19 pure-video behavior representations genuinely improve closed-loop
1-shot ICL success rate on strictly Encoder-Unseen & Policy-Unseen tasks, using a unified
frozen-encoder + jointly-trained (ContextualTemporalReader + SpatialAdapter + ActionDecoder)
policy framework with fair scale/dimension/discrete-invariant alignment supervision.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
E20_ROOT = Path(__file__).resolve().parent
E20_OUTPUT_DIR = E20_ROOT / "outputs"

# Strictly assigned physical GPUs 0, 1, 2, 6 selected by UUID per AGENTS.md
GPU_UUIDS: Dict[int, str] = {
    0: "GPU-e0914423-1b44-589b-fdb3-0360e8f79b43",  # NVIDIA RTX A6000 (48 GB), EGL 0
    1: "GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272",  # NVIDIA RTX A6000 (48 GB), EGL 1
    2: "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76",  # NVIDIA RTX 6000D (85 GB), EGL 2
    6: "GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff",  # NVIDIA RTX PRO 6000 Blackwell (98 GB), EGL 6
}
GPU_EGL_IDS: Dict[int, int] = {0: 0, 1: 1, 2: 2, 6: 6}

# Shared architectural constants matching E5/E9/E16-E19 (strictly NUM_HEADS=8!)
EMBED_DIM = 768
NUM_HEADS = 8
LOCAL_WINDOW_LEN = 16
NUM_BEHAVIOR_TOKENS = 4
NUM_QUERY_TOKENS = 4
BEHAVIOR_STRIDE = 16
ACTION_HORIZON = 16
EXEC_HORIZON = 12
ACTION_DIM_10D = 10

# Shared cache directories
E5_CACHE_DIR = REPO_ROOT / "e5/outputs/cache"
DENSE_CACHE_DIR = REPO_ROOT / "e9/outputs/dense_clip_cache"
STAGE2_MEM_H_DIR = REPO_ROOT / "e9/outputs/stage2_direct/cache"
BPP_CKPT = REPO_ROOT.parent / "bpp/checkpoints/liberogen_goal_chain_behavior_prompting.ckpt"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    group: str  # "baseline", "e16", "e19", "oracle"
    encoder_ckpt: str  # relative to REPO_ROOT
    dec100_ckpt: str  # relative to REPO_ROOT
    is_postvq_lapa: bool = False
    is_action_supervised: bool = False
    seed: int = 42
    # Offline reference metrics from E16/E18/E19 reports (for correlation analysis)
    offline_fid_mse10: Optional[float] = None
    offline_tier2_arr: Optional[float] = None
    offline_op_edit_arr: Optional[float] = None
    offline_r2_a7: Optional[float] = None
    offline_erank: Optional[float] = None
    offline_relp_rbf4k: Optional[float] = None
    offline_unseen_au100: Optional[float] = None
    offline_unseen_zs_reuse: Optional[float] = None
    offline_w1_act_mse: Optional[float] = None
    offline_cf_adopt: Optional[float] = None


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "e16_d1_pure_lam": ModelSpec(
        key="e16_d1_pure_lam",
        display_name="Pure LAM (E16-D1)",
        group="baseline",
        encoder_ckpt="e16/outputs/e16_d1_lam/last_ema.pt",
        dec100_ckpt="e16/outputs/e16_d1_lam_dec100/last_ema.pt",
        offline_fid_mse10=0.00394,
        offline_tier2_arr=0.442,
        offline_op_edit_arr=0.345,
        offline_r2_a7=0.872,
        offline_erank=388.3,
        offline_relp_rbf4k=0.02194,
        offline_unseen_au100=0.648,
        offline_unseen_zs_reuse=0.626,
    ),
    "a0_compact_lam": ModelSpec(
        key="a0_compact_lam",
        display_name="CompactLAM (A0)",
        group="baseline",
        encoder_ckpt="e18/outputs/p1_a0_compact_lam_s42/last_ema.pt",
        dec100_ckpt="e18/outputs/p1_a0_compact_lam_s42_dec100/last_ema.pt",
        offline_fid_mse10=0.00516,
        offline_tier2_arr=0.444,
        offline_op_edit_arr=0.400,
        offline_r2_a7=0.859,
        offline_erank=162.0,
        offline_relp_rbf4k=0.01963,
        offline_unseen_au100=0.608,
        offline_unseen_zs_reuse=0.684,
    ),
    "lapa_nsvq16_postvq": ModelSpec(
        key="lapa_nsvq16_postvq",
        display_name="LAPA-NSVQ K=16 (Post-VQ)",
        group="baseline",
        encoder_ckpt="e19/outputs/p1_ext_lapa_nsvq_k16/last_ema.pt",
        dec100_ckpt="e19/outputs/p1_ext_lapa_nsvq_k16_postvq/postvq_dec_last_ema.pt",
        is_postvq_lapa=True,
        offline_fid_mse10=0.05011,
        offline_tier2_arr=0.146,
        offline_op_edit_arr=0.051,
        offline_r2_a7=0.673,
        offline_erank=14.2,
        offline_relp_rbf4k=0.05081,
    ),
    "lapa_vq256_postvq": ModelSpec(
        key="lapa_vq256_postvq",
        display_name="LAPA-VQ K=256 (Post-VQ)",
        group="baseline",
        encoder_ckpt="e18/outputs/p4_ext_lapa_vq_s42/last_ema.pt",
        dec100_ckpt="e19/outputs/p1_lapa_vq_s42_postvq/postvq_dec_last_ema.pt",
        is_postvq_lapa=True,
        offline_fid_mse10=0.04576,
        offline_tier2_arr=0.463,
        offline_op_edit_arr=0.371,
        offline_r2_a7=0.662,
        offline_erank=12.6,
        offline_relp_rbf4k=0.05533,
    ),
    "cyclemimic_nce": ModelSpec(
        key="cyclemimic_nce",
        display_name="CycleMimic-InfoNCE",
        group="baseline",
        encoder_ckpt="e19/outputs/p1_ext_cyclemimic_nce/last_ema.pt",
        dec100_ckpt="e19/outputs/p1_ext_cyclemimic_nce_dec100/last_ema.pt",
        offline_fid_mse10=0.00452,
        offline_tier2_arr=0.478,
        offline_op_edit_arr=0.445,
        offline_r2_a7=0.872,
        offline_erank=228.0,
        offline_relp_rbf4k=0.01810,
        offline_unseen_au100=0.626,
        offline_unseen_zs_reuse=0.691,
    ),
    "e16_d3_vidrel_op": ModelSpec(
        key="e16_d3_vidrel_op",
        display_name="E16-D3 (VidRel-Op)",
        group="e16",
        encoder_ckpt="e16/outputs/e16_d3_vid_op/last_ema.pt",
        dec100_ckpt="e16/outputs/e16_d3_vidop_dec100/last_ema.pt",
        offline_fid_mse10=0.00221,
        offline_tier2_arr=0.494,
        offline_op_edit_arr=0.310,
        offline_r2_a7=0.909,
        offline_erank=165.4,
        offline_relp_rbf4k=0.01622,
        offline_unseen_au100=0.682,
        offline_unseen_zs_reuse=0.662,
    ),
    "e16_d4_learnreuse_op": ModelSpec(
        key="e16_d4_learnreuse_op",
        display_name="E16-D4 (LearnReuse-Op)",
        group="e16",
        encoder_ckpt="e16/outputs/e16_d4_learn_op/last_ema.pt",
        dec100_ckpt="e16/outputs/e16_d4_learnop_dec100/last_ema.pt",
        offline_fid_mse10=0.00247,
        offline_tier2_arr=0.630,
        offline_op_edit_arr=0.649,
        offline_r2_a7=0.913,
        offline_erank=254.0,
        offline_relp_rbf4k=0.01963,
        offline_unseen_au100=0.685,
        offline_unseen_zs_reuse=0.714,
    ),
    "e19_a1_v0drop": ModelSpec(
        key="e19_a1_v0drop",
        display_name="E19 A1 + v0-Dropout",
        group="e19",
        encoder_ckpt="e19/outputs/p2_a1_v0drop/last_ema.pt",
        dec100_ckpt="e19/outputs/p2_a1_v0drop_dec100/last_ema.pt",
        offline_fid_mse10=0.00355,
        offline_tier2_arr=0.386,
        offline_op_edit_arr=0.416,
        offline_r2_a7=0.888,
        offline_erank=175.3,
        offline_relp_rbf4k=0.01682,
        offline_unseen_au100=0.620,
        offline_unseen_zs_reuse=0.705,
        offline_w1_act_mse=0.0280,
        offline_cf_adopt=0.030,
    ),
    "e19_g2": ModelSpec(
        key="e19_g2",
        display_name="E19 G2 (CV-Geo URBE)",
        group="e19",
        encoder_ckpt="e18/outputs/p2_g2_crossview_geo/last_ema.pt",
        dec100_ckpt="e18/outputs/p2_g2_crossview_geo_dec100/last_ema.pt",
        offline_fid_mse10=0.00346,
        offline_tier2_arr=0.707,
        offline_op_edit_arr=0.654,
        offline_r2_a7=0.904,
        offline_erank=115.6,
        offline_relp_rbf4k=0.01932,
        offline_unseen_au100=0.642,
        offline_unseen_zs_reuse=0.716,
        offline_w1_act_mse=0.0362,
        offline_cf_adopt=0.986,
    ),
    "e19_g2_preserve_res": ModelSpec(
        key="e19_g2_preserve_res",
        display_name="E19 G2 Preserve-Res",
        group="e19",
        encoder_ckpt="e19/outputs/p5_g2_preserve_res/last_ema.pt",
        dec100_ckpt="e19/outputs/p5_g2_preserve_res_dec100/last_ema.pt",
        offline_fid_mse10=0.00334,
        offline_tier2_arr=0.563,
        offline_op_edit_arr=0.564,
        offline_r2_a7=0.879,
        offline_erank=303.8,
        offline_relp_rbf4k=0.01948,
        offline_unseen_au100=0.653,
        offline_unseen_zs_reuse=0.725,
        offline_w1_act_mse=0.0348,
        offline_cf_adopt=0.979,
    ),
    "e9_oracle": ModelSpec(
        key="e9_oracle",
        display_name="E9 (Action-Supervised)",
        group="oracle",
        encoder_ckpt="e9/outputs/stage1_local/best.pt",
        dec100_ckpt="e16/outputs/e16_d_oracle_e9_dec100/last_ema.pt",
        is_action_supervised=True,
        offline_fid_mse10=0.00134,
        offline_tier2_arr=0.891,
        offline_op_edit_arr=0.579,
        offline_r2_a7=0.951,
        offline_erank=34.2,
        offline_relp_rbf4k=0.01252,
        offline_unseen_au100=0.696,
        offline_unseen_zs_reuse=0.719,
    ),
}

CORE_MODEL_KEYS: List[str] = [
    "e16_d1_pure_lam",
    "a0_compact_lam",
    "lapa_nsvq16_postvq",
    "lapa_vq256_postvq",
    "cyclemimic_nce",
    "e16_d3_vidrel_op",
    "e16_d4_learnreuse_op",
    "e19_a1_v0drop",
    "e19_g2",
    "e19_g2_preserve_res",
    "e9_oracle",
]
