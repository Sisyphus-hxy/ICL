"""LeRobot `physical-intelligence/libero` -> ContextFlow demo-format loader.

ContextFlow's own demo source: CustomLeRobotDataset reads this dataset and the
eval injects `task_to_episode[task][0]` (the task's first episode) as the
default in-context demonstration. Images are stored as PNG bytes inside
per-episode parquet files and are ALREADY in the model's training orientation
(the LIBERO-Gen HDF5 needed a 180-deg rotation to match this data — here no
rotation is applied). state is 8-dim and actions 7-dim, normalized with the
checkpoint norm_stats exactly as during training.

Splits: no layout seeds exist in this dataset; episodes split by episode_index
(ep_index % 10 in {7,8,9} -> test), same rule as libero_gen.split_of(None, ...).
Different episodes of a task have different init layouts by construction.
"""

from __future__ import annotations

import io
import json
import pathlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

ICL_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_ROOT = pathlib.Path(
    "~/.cache/huggingface/lerobot/physical-intelligence/libero"
).expanduser()

import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import libero_gen  # noqa: E402

# The 8 held-out eval tasks used by the ContextFlow 3-arm ablation
# (mirrors LIBERO_UNSEEN_TASKS in openpi/training/config_libero.py).
UNSEEN_TASKS = [
    "put the white mug on the plate and put the chocolate pudding to the right of the plate",
    "put both the alphabet soup and the tomato sauce in the basket",
    "put the bowl on the plate",
    "put the bowl on the stove",
    "pick up the milk and place it in the basket",
    "pick up the tomato sauce and place it in the basket",
    "pick up the black bowl on the cookie box and place it on the plate",
    "pick up the black bowl next to the plate and place it on the plate",
]


def episode_table(root: pathlib.Path = DEFAULT_ROOT) -> pd.DataFrame:
    """episode_index -> task, task_index, length, parquet path."""
    eps = [json.loads(l) for l in (root / "meta" / "episodes.jsonl").open()]
    task2idx = {
        json.loads(l)["task"]: json.loads(l)["task_index"]
        for l in (root / "meta" / "tasks.jsonl").open()
    }
    rows = []
    for e in sorted(eps, key=lambda x: x["episode_index"]):
        task = e["tasks"][0]
        i = e["episode_index"]
        rows.append(
            {
                "episode_index": i,
                "task": task,
                "task_index": task2idx[task],
                "n_frames": e["length"],
                "parquet": str(root / "data" / f"chunk-{i // 1000:03d}" / f"episode_{i:06d}.parquet"),
            }
        )
    return pd.DataFrame(rows)


def _decode_images(col) -> np.ndarray:
    out = np.empty((len(col), 256, 256, 3), dtype=np.uint8)
    for i, cell in enumerate(col):
        out[i] = np.asarray(Image.open(io.BytesIO(cell["bytes"].as_py())))
    return out


def load_episode(
    parquet_path: str | pathlib.Path,
    *,
    load_images: bool = True,
    sample_frames: int = 8,
    sample_actions: int = 128,
    image_size: int = 224,
) -> dict:
    """Load one episode's parquet and return the raw demo dict in model format.

    Returns images_base/images_wrist (F,224,224,3) uint8 model-oriented,
    states (S,8) float32, actions (S,7) float32, plus metadata.
    """
    t = pq.read_table(pathlib.Path(parquet_path))
    T = t.num_rows
    states = np.stack([np.asarray(v, np.float32) for v in t.column("state").to_pylist()])
    actions = np.stack([np.asarray(v, np.float32) for v in t.column("actions").to_pylist()])
    task_index = int(t.column("task_index")[0].as_py())
    episode_index = int(t.column("episode_index")[0].as_py())

    if load_images:
        pos = np.linspace(0, T - 1, num=sample_frames, dtype=int)
        base = np.stack(
            [
                np.asarray(Image.open(io.BytesIO(t.column("image")[i]["bytes"].as_py())).resize((image_size, image_size), Image.BILINEAR))
                for i in pos
            ]
        )
        wrist = np.stack(
            [
                np.asarray(Image.open(io.BytesIO(t.column("wrist_image")[i]["bytes"].as_py())).resize((image_size, image_size), Image.BILINEAR))
                for i in pos
            ]
        )
    else:
        base = wrist = None

    k = min(sample_actions, T)
    ap = np.linspace(0, T - 1, num=k, dtype=int)
    st_s, ac_s = states[ap], actions[ap]
    if k < sample_actions:
        pad = sample_actions - k
        st_s = np.concatenate([st_s, np.repeat(st_s[-1:], pad, 0)], 0)
        ac_s = np.concatenate([ac_s, np.repeat(ac_s[-1:], pad, 0)], 0)

    return {
        "images_base": base,
        "images_wrist": wrist,
        "states": st_s.astype(np.float32),
        "actions": ac_s.astype(np.float32),
        "states_full": states,
        "actions_full": actions,
        "n_frames": T,
        "task_index": task_index,
        "episode_index": episode_index,
    }


def ep_key(task_index: int, episode_index: int) -> str:
    return f"t{task_index:02d}::ep{episode_index:06d}"
