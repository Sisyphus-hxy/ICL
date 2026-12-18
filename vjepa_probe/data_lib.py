"""Dataset enumeration and frame/label loading for the V-JEPA 2.1 probe.

Two data families (see libero_audit/report.md + procedural_demos/README.md):

  libero      : bpp/datasets/libero/<suite>/<task>_demo.hdf5, robomimic schema,
                obs/agentview_rgb stored OpenGL (bottom-left origin) -> flipud.
                Episodes carry ee_pos; LIBERO-Gen files add a per-demo `seed`.
                Initial object poses are recovered from states[0] via the
                model XML free-joint table (same recipe as libero_audit).
  procedural  : bpp/experiments/procedural_demos/outputs/<task>/<layout>[/
                <material>]/<seed>/<procedure>.mp4 at 256x128 20fps with a
                1:1 row<->frame <procedure>_trajectory.csv carrying a semantic
                `phase` label (grasp/transport/place).

Everything is read-only; nothing is decoded until extract_features asks for it.
"""

from __future__ import annotations

import csv
import json
import pathlib
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import cv2
import h5py
import numpy as np
import pandas as pd

ICL_ROOT = pathlib.Path(__file__).resolve().parents[1]
LIBERO_ROOT = ICL_ROOT / "bpp" / "datasets" / "libero"
PROC_ROOT = ICL_ROOT / "bpp" / "experiments" / "procedural_demos" / "outputs"

PHASES = ["grasp", "transport", "place"]
PHASE_TO_ID = {p: i for i, p in enumerate(PHASES)}

# suites used by the probe; each *_demo.hdf5 contributes `episodes_per_task`
LIBERO_SUITES = [
    "libero_spatial",
    "libero_spatial_selected_combinations_view",
]

PROC_TASKS = ["obstacle", "cup", "cross_obstacle", "cross_obstacle_grasped", "cross_cup"]


# ---------------------------------------------------------------- joints ----

_QPOS_WIDTH = {"free": 7, "ball": 4, "slide": 1, "hinge": 1}
_DOF_WIDTH = {"free": 6, "ball": 3, "slide": 1, "hinge": 1}


def parse_free_joints(xml: str) -> tuple[list[dict], int, int]:
    """free-joint name -> qpos/dof address table (audit.py recipe)."""
    free, qpos, dof = [], 0, 0
    try:
        root = ET.fromstring(xml)
    except Exception:
        return free, 0, 0
    for joint in root.iter("joint"):
        typ = joint.attrib.get("type", "hinge")
        name = joint.attrib.get("name", f"joint_{qpos}")
        if typ == "free":
            clean = re.sub(r"_joint\d*$", "", name)
            free.append({"name": clean, "qpos_addr": qpos})
        qpos += _QPOS_WIDTH.get(typ, 1)
        dof += _DOF_WIDTH.get(typ, 1)
    return free, qpos, dof


def init_object_xyz(states0: np.ndarray, free: list[dict], qpos_total: int, dof_total: int) -> dict:
    """Object xyz positions at states[0]; states = time + qpos + qvel."""
    out = {}
    if states0.ndim == 1 and states0.shape[0] == 1 + qpos_total + dof_total:
        for j in free:
            a = 1 + j["qpos_addr"]
            out[j["name"]] = states0[a : a + 3].astype(np.float32)
    return out


# ---------------------------------------------------------------- records ---


@dataclass
class Episode:
    name: str            # unique relative id, e.g. libero_spatial/<task>/demo_03
    group: str           # libero | procedural
    task: str
    source: str          # hdf5/mp4 absolute path
    demo: str = ""       # demo key inside hdf5
    layout: str = ""
    material: str = ""
    seed: str = ""
    procedure: str = ""
    camera: str = "agentview_rgb"
    traj_csv: str = ""   # procedural trajectory csv (phase + eef)
    hdf5_seed: str = ""  # libero-gen per-demo seed attr
    meta: dict = field(default_factory=dict)

    def to_row(self) -> dict:
        return {k: getattr(self, k) for k in
                ("name", "group", "task", "source", "demo", "layout", "material",
                 "seed", "procedure", "camera", "traj_csv", "hdf5_seed")}


def scan_episodes(episodes_per_task: int = 24) -> list[Episode]:
    eps: list[Episode] = []

    for suite in LIBERO_SUITES:
        for h5 in sorted((LIBERO_ROOT / suite).glob("*.hdf5")):
            task = h5.stem.replace("_demo", "")
            with h5py.File(h5, "r") as f:
                demos = sorted([k for k in f["data"] if k.startswith("demo")],
                               key=lambda k: int(k.split("_")[1]))
                seeds = {}
                for d in demos:
                    s = f["data"][d].attrs.get("seed", "")
                    seeds[d] = str(s) if s != "" else ""
            for d in demos[:episodes_per_task]:
                eps.append(Episode(
                    name=f"{suite}/{task}/{d}",
                    group="libero", task=f"{suite}/{task}",
                    source=str(h5), demo=d, hdf5_seed=seeds.get(d, ""),
                ))

    for ptask in PROC_TASKS:
        tdir = PROC_ROOT / ptask
        if not tdir.is_dir():
            continue
        for mp4 in sorted(tdir.rglob("*.mp4")):
            rel = mp4.relative_to(PROC_ROOT).with_suffix("")
            parts = rel.parts            # (task, layout_*, [material,] seed*, proc)
            proc = parts[-1]
            layout = next((p for p in parts if p.startswith("layout_")), "")
            seed = next((p for p in parts if p.startswith("seed")), "")
            material = next((p for p in parts
                             if not p.startswith(("layout_", "seed"))
                             and p not in (ptask, proc)), "")
            traj = mp4.with_name(f"{proc}_trajectory.csv")
            eps.append(Episode(
                name=f"procedural/{rel}",
                group="procedural", task=ptask, source=str(mp4),
                layout=layout, material=material, seed=seed, procedure=proc,
                traj_csv=str(traj) if traj.exists() else "",
            ))
    return eps


# ---------------------------------------------------------------- loaders ---


def _decode_mp4(path: str) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames) if frames else np.zeros((0, 128, 128, 3), np.uint8)


def load_frames(ep: Episode) -> np.ndarray:
    """(T,H,W,3) uint8, upright, square-cropped."""
    if ep.group == "libero":
        with h5py.File(ep.source, "r") as f:
            rgb = f["data"][ep.demo]["obs"][ep.camera][:]
        rgb = rgb[:, ::-1]                      # OpenGL bottom-left -> upright
    else:
        rgb = _decode_mp4(ep.source)
        h, w = rgb.shape[1:3]
        if w != h:                              # 256x128 -> center 128x128
            x0 = (w - h) // 2
            rgb = rgb[:, :, x0 : x0 + h]
    return np.ascontiguousarray(rgb)


def load_eef(ep: Episode) -> np.ndarray | None:
    if ep.group == "libero":
        with h5py.File(ep.source, "r") as f:
            return f["data"][ep.demo]["obs"]["ee_pos"][:].astype(np.float32)
    if ep.traj_csv:
        t = pd.read_csv(ep.traj_csv)
        return t[["eef_x", "eef_y", "eef_z"]].to_numpy(np.float32)
    return None


def load_phases(ep: Episode, n_tub: int) -> np.ndarray | None:
    """Per-tubelet phase id, or None. Frame i == trajectory row i; tubelet j
    covers frames {2j, 2j+1} -> label of frame 2j."""
    if not ep.traj_csv:
        return None
    t = pd.read_csv(ep.traj_csv)
    if "phase" not in t.columns:
        return None
    ids = t["phase"].map(lambda p: PHASE_TO_ID.get(str(p), -1)).to_numpy()
    return ids[::2][:n_tub]


def load_init_objects(ep: Episode) -> dict:
    """{object_name: xyz} at frame 0 for libero episodes."""
    if ep.group != "libero":
        return {}
    with h5py.File(ep.source, "r") as f:
        d = f["data"][ep.demo]
        xml = d.attrs.get("model_file", "")
        if isinstance(xml, bytes):
            xml = xml.decode()
        states = d["states"][0]
    free, qp, dp = parse_free_joints(xml if isinstance(xml, str) else "")
    return init_object_xyz(np.asarray(states, np.float32), free, qp, dp)


def scan_to_csv(episodes: list[Episode], path: pathlib.Path) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [e.to_row() for e in episodes]
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)
    return df
