"""Decode a new query using only a donor and initial oracle object geometry."""

import argparse
from pathlib import Path

import numpy as np
import torch

from e1_common import geom_vector, resample_trajectory, shared_geometry
from model import E1Model
from train import normalized, world_pred


def predict(checkpoint, donor, query, reconstruction=False):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = E1Model(state["method"], state["k_obj"], state["steps"])
    model.load_state_dict(state["model"])
    model.eval()
    shared = state.get("geometry_order") == "body_name"
    if not shared and not np.array_equal(donor["body_names"], query["body_names"]):
        raise ValueError("Donor and query object ordering must match")
    traj, fingers = resample_trajectory(
        donor["eef_poses"], donor["grip_cmd"], donor["gripper"], n=state["steps"]
    )
    features = np.c_[traj[:, :8], fingers, traj[:, 8]][None]
    if not shared:
        geom = np.stack([geom_vector(r["init_obj_poses"]) for r in (donor, query)])
    else:
        geom = np.stack(
            [
                shared_geometry(r["body_names"], r["init_obj_poses"], state["k_obj"])
                for r in (donor, query)
            ]
        )
    x, g = normalized(features, geom, state["stats"])
    with torch.no_grad():
        return world_pred(model(x, g[:1], None if reconstruction else g[1:])[0], state["stats"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("donor", type=Path)
    p.add_argument("query", type=Path, help="NPZ containing body_names and init_obj_poses")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    with np.load(args.donor) as donor, np.load(args.query) as query:
        pred = predict(args.checkpoint, donor, query)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, eef_poses=pred[:, :7], grip_cmd=pred[:, 7])
