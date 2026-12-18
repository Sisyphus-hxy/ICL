"""LIBERO-Gen robomimic-HDF5 -> ContextFlow demo-format loader.

Conventions verified against the lerobot `physical-intelligence/libero` dataset:
- images: HDF5 `obs/agentview_rgb` / `obs/eye_in_hand_rgb` stored in OpenGL
  convention; the model's training data used frame[::-1, ::-1] (180 deg rotation).
- state (8d): concat(obs/ee_states(6), obs/gripper_states(2))
            = [ee_pos(3), ee_axisangle(3), gripper_qpos(2)]
- actions (7d): raw `actions` (OSC_POSE deltas + gripper).
- layout: per-episode `seed` attr. Same seed across tasks => near-identical
  static-object poses (cookies/ramekin/plate, <=~0.05 m); manipulated bowl
  poses differ by task definition.

Sampling mirrors `CustomLeRobotDataset._demo_for_episode_id`:
- images: np.linspace(0, T-1, num=sample_frames, dtype=int)
- states/actions: np.linspace(0, T-1, num=min(sample_actions,T), dtype=int),
  tail-padded by repeating the last row when T < sample_actions.
"""

from __future__ import annotations

import dataclasses
import io
import json
import pathlib
import re
import xml.etree.ElementTree as ET

import h5py
import numpy as np
from PIL import Image

ICL_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_FAMILY_DIR = (
    ICL_ROOT / "bpp" / "datasets" / "libero" / "libero_spatial_selected_combinations_view"
)

# Objects that are not task-manipulated in this scene family; their poses define
# the scene layout. Identified via MuJoCo free joints (see layout_signature()).
STATIC_OBJECTS = ("cookies_1", "glazed_rim_porcelain_ramekin_1", "plate_1")

_QPOS_WIDTH = {"free": 7, "ball": 4, "slide": 1, "hinge": 1}


def task_slug(stem: str) -> str:
    return stem[: -len("_demo")] if stem.endswith("_demo") else stem


def list_task_files(family_dir: pathlib.Path) -> list[pathlib.Path]:
    return sorted(pathlib.Path(family_dir).glob("*.hdf5"))


def parse_free_joints(model_xml: str) -> tuple[list[dict], int]:
    """Return (free joints [{name, qpos_addr}], total qpos). No MuJoCo needed."""
    root = ET.fromstring(model_xml)
    free, qpos = [], 0
    for joint in root.iter("joint"):
        typ = joint.attrib.get("type", "hinge")
        name = joint.attrib.get("name", f"joint_{qpos}")
        if typ == "free":
            clean = re.sub(r"_joint\d*$", "", name)
            free.append({"name": clean, "qpos_addr": qpos})
        qpos += _QPOS_WIDTH.get(typ, 1)
    return free, qpos


def _resize_frames(frames: np.ndarray, size: int) -> np.ndarray:
    """(T,H,W,3) uint8 -> (T,size,size,3) uint8 via PIL bilinear."""
    out = np.empty((frames.shape[0], size, size, 3), dtype=np.uint8)
    for i, fr in enumerate(frames):
        out[i] = np.asarray(Image.fromarray(fr).resize((size, size), Image.BILINEAR))
    return out


@dataclasses.dataclass
class Episode:
    task: str
    hdf5: str
    demo_name: str
    seed: int | None
    n_frames: int
    states: np.ndarray  # (T, 8) float32 raw
    actions: np.ndarray  # (T, 7) float32 raw
    layout: np.ndarray  # (K,) static-object xyz positions, float32
    bowl_layout: np.ndarray  # bowl xyz positions, float32
    instruction: str
    agentview: np.ndarray  # (T,128,128,3) uint8, raw OpenGL orientation
    eye_in_hand: np.ndarray  # (T,128,128,3) uint8


def load_episode(h5_path: pathlib.Path, demo_name: str, *, load_images: bool = True) -> Episode:
    with h5py.File(h5_path, "r") as f:
        d = f["data"][demo_name]
        seed = d.attrs.get("seed")
        init_state = np.asarray(d.attrs["init_state"], dtype=np.float64)
        free, qpos_total = parse_free_joints(d.attrs["model_file"])
        qpos = init_state[1 : 1 + qpos_total]
        pos = {o["name"]: qpos[o["qpos_addr"] : o["qpos_addr"] + 3] for o in free}
        layout = np.concatenate([pos[k] for k in STATIC_OBJECTS if k in pos]).astype(np.float32)
        bowl = np.concatenate([pos[k] for k in pos if "bowl" in k]).astype(np.float32)
        instruction = json.loads(f["data"].attrs["problem_info"])["language_instruction"]

        obs = d["obs"]
        states = np.concatenate(
            [np.asarray(obs["ee_states"]), np.asarray(obs["gripper_states"])], axis=-1
        ).astype(np.float32)
        actions = np.asarray(d["actions"]).astype(np.float32)
        n = actions.shape[0]
        if load_images:
            agentview = np.asarray(obs["agentview_rgb"], dtype=np.uint8)
            eye = np.asarray(obs["eye_in_hand_rgb"], dtype=np.uint8)
        else:
            agentview = np.empty((n, 0, 0, 3), dtype=np.uint8)
            eye = np.empty((n, 0, 0, 3), dtype=np.uint8)
    return Episode(
        task=task_slug(h5_path.stem),
        hdf5=h5_path.name,
        demo_name=demo_name,
        seed=None if seed is None else int(seed),
        n_frames=n,
        states=states,
        actions=actions,
        layout=layout,
        bowl_layout=bowl,
        instruction=instruction,
        agentview=agentview,
        eye_in_hand=eye,
    )


def list_demos(h5_path: pathlib.Path) -> list[str]:
    with h5py.File(h5_path, "r") as f:
        return sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))


def sample_demo_arrays(
    ep: Episode,
    *,
    sample_frames: int = 8,
    sample_actions: int = 128,
    image_size: int = 224,
) -> dict:
    """Produce the raw demo dict in model input format (pre-normalization).

    Returns:
        images_base: (F,H,W,3) uint8 in the model's training orientation.
        images_wrist: (F,H,W,3) uint8.
        states: (S,8) float32 raw.
        actions: (S,7) float32 raw.
    """
    T = ep.n_frames
    frame_pos = np.linspace(0, T - 1, num=sample_frames, dtype=int)
    base = _resize_frames(ep.agentview[frame_pos][:, ::-1, ::-1], image_size)
    wrist = _resize_frames(ep.eye_in_hand[frame_pos][:, ::-1, ::-1], image_size)

    k = min(sample_actions, T)
    act_pos = np.linspace(0, T - 1, num=k, dtype=int)
    states = ep.states[act_pos]
    actions = ep.actions[act_pos]
    if k < sample_actions:
        pad = sample_actions - k
        states = np.concatenate([states, np.repeat(states[-1:], pad, axis=0)], axis=0)
        actions = np.concatenate([actions, np.repeat(actions[-1:], pad, axis=0)], axis=0)
    return {
        "images_base": base,
        "images_wrist": wrist,
        "states": states,
        "actions": actions,
    }


def ep_key(ep: Episode) -> str:
    return f"{ep.task}::{ep.demo_name}"


def split_of(seed: int | None, ep_index: int) -> str:
    """Global deterministic split: a seed is test iff seed%10 in {7,8,9}.

    Same seed => same split in EVERY task, so cross-task same-layout pairs never
    straddle the train/test boundary. Unseeded episodes split by episode index.
    """
    key = seed if seed is not None else ep_index
    return "test" if key % 10 in (7, 8, 9) else "train"
