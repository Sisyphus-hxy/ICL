#!/usr/bin/env python3
"""Programmatic Hardware, Kinematics & Control Interface Audit for LIBERO, RLBench, and DROID.

Explicitly distinguishes:
  - Cross-Dataset (LIBERO Goal Chain <-> LIBERO Spatial Combination: same simulator, same Panda)
  - Cross-Simulator (LIBERO MuJoCo <-> RLBench CoppeliaSim: different physics/render/controller, SAME 7-DoF Franka Panda + Panda gripper)
  - Sim-to-Real & Cross-End-Effector (Simulated Franka Panda+Panda-Hand <-> Real-World DROID Franka Panda/FR3 + Robotiq 2F-85 gripper)
  - True Cross-Arm-Morphology Embodiment (e.g., Panda vs UR5/Sawyer/WidowX/bimanual/dexterous hand) — explicitly checks whether any exists in the 3-dataset pipeline.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import h5py
import numpy as np

REPO_ROOT = Path("/data2/huangxiangyun/project/icl")
OUT_PATH = REPO_ROOT / "exp/e42/followup/cross_embodiment/embodiment_audit.json"


def audit_libero_suite(name: str, h5_dir: Path, cache_eps_json: Path) -> Dict[str, Any]:
    h5_files = sorted(h5_dir.glob("*.hdf5"))
    sample_h5 = h5_files[0] if h5_files else None
    env_args: Dict[str, Any] = {}
    obs_shapes: Dict[str, Any] = {}
    act_shape = None
    if sample_h5 is not None:
        with h5py.File(sample_h5, "r") as f:
            raw_ea = f["data"].attrs.get("env_args", "{}")
            if isinstance(raw_ea, bytes):
                raw_ea = raw_ea.decode("utf-8")
            env_args = json.loads(raw_ea)
            demo0 = f["data"]["demo_0"]
            act_shape = list(demo0["actions"].shape)
            for k in ("joint_states", "gripper_states", "ee_pos", "ee_ori", "agentview_rgb", "eye_in_hand_rgb"):
                if k in demo0["obs"]:
                    obs_shapes[k] = list(demo0["obs"][k].shape)

    eps = json.loads(cache_eps_json.read_text()) if cache_eps_json.is_file() else []
    folds: Dict[str, int] = {}
    for e in eps:
        folds[str(e.get("fold"))] = folds.get(str(e.get("fold")), 0) + 1

    env_kw = env_args.get("env_kwargs", {})
    ctrl = env_kw.get("controller_configs", {})
    return {
        "dataset": name,
        "domain_type": "Simulation (MuJoCo / robosuite)",
        "robot_arm": env_kw.get("robots", ["Panda"]),
        "arm_dof": obs_shapes.get("joint_states", [None, 7])[1],
        "gripper_hardware": "Franka Emika Panda parallel-jaw (2-finger, 8cm stroke)",
        "gripper_state_dim": obs_shapes.get("gripper_states", [None, 2])[1],
        "control_interface": ctrl.get("type", "OSC_POSE"),
        "control_delta": ctrl.get("control_delta", True),
        "control_freq_hz": env_kw.get("control_freq", 20),
        "action_dim": act_shape[1] if act_shape else 7,
        "cameras_used": ["agentview (fixed exterior)", "robot0_eye_in_hand (wrist)"],
        "sample_hdf5": str(sample_h5) if sample_h5 else None,
        "obs_shapes_sample": obs_shapes,
        "cache_total_episodes": len(eps),
        "cache_folds": folds,
    }


def audit_rlbench() -> Dict[str, Any]:
    peract_dir = REPO_ROOT / "datasets/rlbench/peract"
    manifest_p = peract_dir / "manifest.json"
    manifest = json.loads(manifest_p.read_text()) if manifest_p.is_file() else {}
    archives = sorted((peract_dir / "archives").glob("**/*.zip"))
    sample_shapes: Dict[str, Any] = {}
    sample_zip = str(archives[0]) if archives else None
    if archives:
        sys.path.insert(0, str(REPO_ROOT / "datasets/rlbench"))
        from read_episode import read_episode

        ins, var, traj = read_episode(archives[0], 0)
        sample_shapes = {k: list(v.shape) for k, v in traj.items()}

    cache_eps = json.loads((REPO_ROOT / "exp/e34/outputs/cache/rlbench_train1800/episodes.json").read_text())
    tasks = sorted(set(e["task"] for e in cache_eps))
    return {
        "dataset": "RLBench (PerAct 18-task)",
        "domain_type": "Simulation (CoppeliaSim / PyRep)",
        "robot_arm": ["Franka Emika Panda (CoppeliaSim URDF/TT model)"],
        "arm_dof": sample_shapes.get("joint_positions", [None, 7])[1],
        "gripper_hardware": "Franka Emika Panda parallel-jaw (2-finger, identical arm+gripper family to LIBERO)",
        "gripper_state_dim": sample_shapes.get("gripper_joint_positions", [None, 2])[1],
        "control_interface": "Motion-planned 7D EEF pose waypoints (x,y,z,qx,qy,qz,qw) + binary gripper_open / 7D joint positions",
        "control_freq_hz": 20,
        "cameras_used": ["front_rgb (fixed exterior)", "wrist_rgb (wrist)"],
        "sample_archive": sample_zip,
        "trajectory_shapes_sample": sample_shapes,
        "cache_total_episodes": len(cache_eps),
        "num_tasks": len(tasks),
        "tasks": tasks,
        "manifest_keys": list(manifest.keys())[:10] if isinstance(manifest, dict) else [],
    }


def audit_droid() -> Dict[str, Any]:
    droot = REPO_ROOT / "datasets/droid_1.0.1"
    info = json.loads((droot / "meta/info.json").read_text())
    e37_dir = REPO_ROOT / "exp/e37/outputs/cache/droid_50k"
    tr_shape = json.loads((e37_dir / "train_shape.json").read_text())
    va_shape = json.loads((e37_dir / "val_shape.json").read_text())
    tr_lens = np.load(e37_dir / "train_lengths.npy")
    va_lens = np.load(e37_dir / "val_lengths.npy")
    feats = info.get("features", {})
    action_keys = {k: {"shape": v.get("shape"), "names": v.get("names")} for k, v in feats.items() if k.startswith("action")}
    state_keys = {k: {"shape": v.get("shape"), "names": v.get("names")} for k, v in feats.items() if k.startswith("observation.state")}
    return {
        "dataset": "DROID 1.0.1 (LeRobot v3.0 / E37 packed CLIP cache)",
        "domain_type": "Real-World Physical Robot (13 institutions, 564 diverse scenes)",
        "robot_arm": [f"{info.get('robot_type', 'Franka')} (Franka Emika Panda / Franka Research 3, 7-DoF)"],
        "arm_dof": feats.get("observation.state.joint_position", {}).get("shape", [7])[0],
        "gripper_hardware": "Robotiq 2F-85 parallel-jaw gripper (DIFFERENT end-effector hardware/geometry/stroke from Franka Panda hand)",
        "gripper_state_dim": feats.get("observation.state.gripper_position", {}).get("shape", [1])[0],
        "control_interface": "Real Polymetis 15 Hz controller (Cartesian pos/vel, Joint pos/vel, continuous 1D Robotiq gripper)",
        "control_freq_hz": info.get("fps", 15),
        "cameras_available": ["exterior_1_left (ZED 2)", "exterior_2_left (ZED 2)", "wrist_left (ZED Mini)"],
        "action_features": action_keys,
        "state_features": state_keys,
        "full_dataset_episodes": info.get("total_episodes"),
        "e37_packed_train_episodes": int(len(tr_lens)),
        "e37_packed_val_episodes": int(len(va_lens)),
        "e37_packed_train_shape": tr_shape["shape"],
        "e37_packed_val_shape": va_shape["shape"],
        "clip_backbone_matches_libero_rlbench": True,
    }


def audit_other_local_datasets() -> Dict[str, Any]:
    handson_meta = REPO_ROOT / "datasets/dexterous/handson/meta/info.json"
    out: Dict[str, Any] = {"handson_present": handson_meta.is_file()}
    if handson_meta.is_file():
        info = json.loads(handson_meta.read_text())
        out["handson_robot_type"] = info.get("robot_type")
        out["handson_total_episodes"] = info.get("total_episodes")
        out["handson_note"] = "Bimanual ROKAE AR5-5_08 + Wuji Hand 1 (52D dexterous hand); NO E42 2-camera CLIP cache exists and explicitly outside LIBERO/RLBench/DROID parallel-jaw scope."
    return out


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    libero_chain = audit_libero_suite(
        "LIBERO Goal Chain",
        REPO_ROOT / "bpp/datasets/libero/libero_goal_chain_selected_view",
        REPO_ROOT / "exp/e5/outputs/cache/episodes.json",
    )
    libero_combo = audit_libero_suite(
        "LIBERO Spatial Combination",
        REPO_ROOT / "bpp/datasets/libero/libero_spatial_selected_combinations_view",
        REPO_ROOT / "exp/e30/outputs/cache/combination/episodes.json",
    )
    rlbench = audit_rlbench()
    droid = audit_droid()
    others = audit_other_local_datasets()

    taxonomy = {
        "arm_morphology_diversity_in_3_datasets": "NONE — ALL THREE datasets (LIBERO, RLBench, DROID) use a 7-DoF Franka Emika Panda / FR3 arm.",
        "pairwise_classification": {
            "LIBERO_Chain <-> LIBERO_Combination": "Cross-Dataset / Cross-Task-Family (same MuJoCo simulator, same Franka Panda arm + Panda gripper, same OSC_POSE controller)",
            "LIBERO <-> RLBench": "Cross-Simulator / Cross-Controller (MuJoCo OSC_POSE vs CoppeliaSim motion-planned waypoints; SAME 7-DoF Franka Panda arm + SAME Franka Panda gripper — NOT cross-embodiment!)",
            "LIBERO / RLBench <-> DROID": "Sim-to-Real + Cross-End-Effector (Simulated Franka Panda + Panda Hand vs Real-World Franka Panda/FR3 + Robotiq 2F-85 gripper @ 15Hz across 13 labs — partial end-effector embodiment difference, NOT cross-arm-morphology!)",
        },
        "scientific_verdict": (
            "The LIBERO / RLBench / DROID corpus does NOT contain distinct arm morphologies "
            "(e.g., UR5, Sawyer, WidowX, KUKA, bimanual, or multi-finger hands in the shared CLIP pipeline). "
            "Therefore, cross-source donor experiments among LIBERO, RLBench, and DROID strictly measure "
            "Cross-Simulator (MuJoCo <-> CoppeliaSim) and Sim-to-Real + Cross-Gripper (Panda Hand <-> Robotiq 2F-85) transfer, "
            "and MUST NOT be claimed as full Cross-Embodiment (cross-arm-morphology) transfer."
        ),
    }

    report = {
        "datasets": {
            "libero_chain": libero_chain,
            "libero_combination": libero_combo,
            "rlbench": rlbench,
            "droid": droid,
        },
        "other_local_datasets": others,
        "embodiment_taxonomy": taxonomy,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2))
    print(f"Wrote {OUT_PATH}")
    print(json.dumps(taxonomy, indent=2))


if __name__ == "__main__":
    main()
