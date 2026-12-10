"""Shared Pairwise Feature Matrix Builder for Experiments A, B, and C.

Constructs standardized (1536, 1536) float32 pairwise similarity matrices for the 6 semantic
factor groups (strictly offline physical GT + raw input CLIP + frozen Anchor Δz^0):
  1. F1_cur_motion    : Current window EEF trajectory, direction, speed, vertical dz, rotation.
  2. F2_interaction   : Current window gripper state/phase/delta, object moved, 3D object motion.
  3. F3_phase         : Current manipulation stage (6-class unified) and relative episode progress.
  4. F4_fut_dynamics  : Next non-overlapping window [t+16, t+32) motion, stage, stage-change,
                        future gripper/object motion, and physical motion change Δv = v_fut - v_cur.
  5. F5_anchor_dyn    : Frozen Anchor E0 latent dynamics cos(Δz_i^0, Δz_j^0) and magnitude sim.
  6. F6_visual_domain : Raw CLIP exterior/wrist/both cosine, same dataset, same camera setup,
                        same scene, same task.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from . import AUDIT_BANK_NPZ, DATA_DIR


FACTOR_GROUPS: Dict[str, List[str]] = {
    "F1_cur_motion": [
        "cur_traj_cos",
        "cur_dir_cos",
        "cur_speed_sim",
        "cur_dz_sim",
        "cur_rot_cos",
    ],
    "F2_interaction": [
        "same_grip_bin",
        "same_grip_phase",
        "grip_cont_sim",
        "grip_delta_sim",
        "same_obj_moved",
        "obj_motion_cos",
        "obj_speed_sim",
    ],
    "F3_phase": [
        "same_stage",
        "rel_time_sim",
    ],
    "F4_fut_dynamics": [
        "fut_traj_cos",
        "fut_dir_cos",
        "fut_speed_sim",
        "same_fut_stage",
        "same_stage_changed",
        "fut_grip_cont_sim",
        "same_fut_grip_bin",
        "fut_obj_cos",
        "delta_v_phys_cos",
    ],
    "F5_anchor_dyn": [
        "anchor_dz_cos",
        "anchor_dz_mag_sim",
    ],
    "F6_visual_domain": [
        "vis_ext_cos",
        "vis_wrist_cos",
        "vis_both_cos",
        "same_dataset",
        "same_cam_setup",
        "same_scene",
        "same_task",
    ],
}

FACTOR_ORDER: Tuple[str, ...] = (
    "F1_cur_motion",
    "F2_interaction",
    "F3_phase",
    "F4_fut_dynamics",
    "F5_anchor_dyn",
    "F6_visual_domain",
)

FACTOR_LABELS: Dict[str, str] = {
    "F1_cur_motion": "1. Current Motion",
    "F2_interaction": "2. Interaction",
    "F3_phase": "3. Phase",
    "F4_fut_dynamics": "4. Future Dynamics",
    "F5_anchor_dyn": "5. Anchor Dynamics (Δz⁰)",
    "F6_visual_domain": "6. Visual / Domain",
}

MACRO_GROUPS_PHYS: Dict[str, List[str]] = {
    "Current": (
        FACTOR_GROUPS["F1_cur_motion"]
        + FACTOR_GROUPS["F2_interaction"]
        + FACTOR_GROUPS["F3_phase"]
    ),
    "Future": FACTOR_GROUPS["F4_fut_dynamics"],
    "Visual": FACTOR_GROUPS["F6_visual_domain"],
}

MACRO_GROUPS_WITH_ANCHOR: Dict[str, List[str]] = {
    "Current": (
        FACTOR_GROUPS["F1_cur_motion"]
        + FACTOR_GROUPS["F2_interaction"]
        + FACTOR_GROUPS["F3_phase"]
    ),
    "Future+Anchor": FACTOR_GROUPS["F4_fut_dynamics"] + FACTOR_GROUPS["F5_anchor_dyn"],
    "Visual": FACTOR_GROUPS["F6_visual_domain"],
}


def _safe_cos_mat(x: np.ndarray, min_norm: float = 1e-4) -> np.ndarray:
    """Pairwise cosine matrix (N, N); rows with norm < min_norm yield 0.0 cosine."""
    xf = x.astype(np.float32)
    norms = np.linalg.norm(xf, axis=-1, keepdims=True)
    valid = (norms[:, 0] >= min_norm)
    xu = np.where(norms >= min_norm, xf / np.maximum(norms, min_norm), 0.0).astype(np.float32)
    sim = xu @ xu.T
    if not np.all(valid):
        sim[~valid, :] = 0.0
        sim[:, ~valid] = 0.0
    return np.clip(sim, -1.0, 1.0).astype(np.float32)


def _neg_abs_diff(x: np.ndarray, clip_max: float = 5.0) -> np.ndarray:
    xf = x.astype(np.float32)
    return (-np.minimum(np.abs(xf[:, None] - xf[None, :]), clip_max)).astype(np.float32)


def _eq_mat(x: np.ndarray) -> np.ndarray:
    return (x[:, None] == x[None, :]).astype(np.float32)


def build_pairwise_feature_dict() -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Load audit bank & anchor targets and build all (1536, 1536) float32 pairwise matrices.

    Returns `(feats, composites)`:
      - `feats`: dict mapping every individual feature name -> (N, N) float32
      - `composites`: dict mapping each of the 6 factor names + 3 macro names -> z-scored
        composite (N, N) float32 score (for summary Spearman & intuitive ranking).
    """
    bank = np.load(AUDIT_BANK_NPZ, allow_pickle=False)
    anc = np.load(DATA_DIR / "anchor_dz0_1536.npz", allow_pickle=False)
    N = len(bank["ds_id"])

    feats: Dict[str, np.ndarray] = {}

    # 1. Current Motion
    feats["cur_traj_cos"] = _safe_cos_mat(bank["cur_dpos_seq"].reshape(N, -1), min_norm=1e-3)
    feats["cur_dir_cos"] = _safe_cos_mat(bank["cur_dpos_net"], min_norm=1e-3)
    feats["cur_speed_sim"] = _neg_abs_diff(np.log(bank["cur_speed"] + 0.15), clip_max=4.0)
    feats["cur_dz_sim"] = _neg_abs_diff(bank["cur_dpos_net"][:, 2], clip_max=4.0)
    feats["cur_rot_cos"] = _safe_cos_mat(bank["cur_drot_net"], min_norm=1e-3)

    # 2. Interaction
    feats["same_grip_bin"] = _eq_mat(bank["cur_grip_bin"])
    feats["same_grip_phase"] = _eq_mat(bank["cur_grip_phase"])
    feats["grip_cont_sim"] = _neg_abs_diff(bank["cur_grip_mid"], clip_max=2.0)
    feats["grip_delta_sim"] = _neg_abs_diff(bank["cur_grip_delta"], clip_max=2.0)
    feats["same_obj_moved"] = _eq_mat(bank["cur_obj_moved"])
    feats["obj_motion_cos"] = _safe_cos_mat(bank["cur_obj_motion"], min_norm=0.05)
    feats["obj_speed_sim"] = _neg_abs_diff(np.log(bank["cur_obj_speed"] + 0.10), clip_max=4.0)

    # 3. Phase
    feats["same_stage"] = _eq_mat(bank["cur_stage"])
    feats["rel_time_sim"] = _neg_abs_diff(bank["rel_time"], clip_max=1.0)

    # 4. Future Dynamics (strictly next non-overlapping window [t+16, t+32) + transition)
    feats["fut_traj_cos"] = _safe_cos_mat(bank["fut_dpos_seq"].reshape(N, -1), min_norm=1e-3)
    feats["fut_dir_cos"] = _safe_cos_mat(bank["fut_dpos_net"], min_norm=1e-3)
    feats["fut_speed_sim"] = _neg_abs_diff(np.log(bank["fut_speed"] + 0.15), clip_max=4.0)
    feats["same_fut_stage"] = _eq_mat(bank["fut_stage"])
    stage_changed = (bank["fut_stage"] != bank["cur_stage"]).astype(np.int64)
    feats["same_stage_changed"] = _eq_mat(stage_changed)
    feats["fut_grip_cont_sim"] = _neg_abs_diff(bank["fut_grip_mid"], clip_max=2.0)
    feats["same_fut_grip_bin"] = _eq_mat(bank["fut_grip_bin"])
    feats["fut_obj_cos"] = _safe_cos_mat(bank["fut_obj_motion"], min_norm=0.05)
    feats["delta_v_phys_cos"] = _safe_cos_mat(bank["delta_v_phys"], min_norm=1e-3)

    # 5. Anchor Dynamics
    feats["anchor_dz_cos"] = anc["anchor_dz_cos"].astype(np.float32)
    feats["anchor_dz_mag_sim"] = _neg_abs_diff(np.log(anc["dz0_mag"] + 1e-3), clip_max=4.0)
    # Extra diagnostic (NOT in F5_anchor_dyn): static anchor state similarity
    feats["anchor_z0_cos"] = anc["anchor_z0_cos"].astype(np.float32)

    # 6. Visual / Domain
    feats["vis_ext_cos"] = (bank["v_ext_mean"] @ bank["v_ext_mean"].T).astype(np.float32)
    feats["vis_wrist_cos"] = (bank["v_wrist_mean"] @ bank["v_wrist_mean"].T).astype(np.float32)
    feats["vis_both_cos"] = (bank["v_both_mean"] @ bank["v_both_mean"].T).astype(np.float32)
    feats["same_dataset"] = _eq_mat(bank["ds_id"])
    feats["same_cam_setup"] = _eq_mat(bank["cam_setup_id"])
    feats["same_scene"] = _eq_mat(bank["scene_id"])
    feats["same_task"] = _eq_mat(bank["task_id"])

    # Standardized composite indices per group (equal z-score average across off-diagonal entries)
    off = ~np.eye(N, dtype=bool)
    z_feats: Dict[str, np.ndarray] = {}
    for k, m in feats.items():
        vals = m[off]
        mu = float(vals.mean())
        sd = max(float(vals.std()), 1e-6)
        z_feats[k] = ((m - mu) / sd).astype(np.float32)

    composites: Dict[str, np.ndarray] = {}
    for gname, cols in FACTOR_GROUPS.items():
        composites[gname] = np.mean([z_feats[c] for c in cols], axis=0).astype(np.float32)
    composites["Current_all"] = (
        composites["F1_cur_motion"] + composites["F2_interaction"] + composites["F3_phase"]
    ) / 3.0
    composites["Future_all"] = composites["F4_fut_dynamics"]
    composites["Visual_all"] = composites["F6_visual_domain"]

    return feats, composites
