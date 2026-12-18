"""Score the frozen BPP benchmark checkpoints on the two external, labeled procedure tasks."""

import hashlib
import json
import os

import numpy as np
import torch

from e1_common import cases, leaf, pose_metrics, resample_trajectory, save_csv
from predict import predict
from shared import BASE, BPP_PY, DEST, HERE, METHODS, evaluate_task, relative_link, test_split
from summarize import summarize


def main():
    torch.set_num_threads(1)
    benchmark = DEST["bpp"] / "official"
    config = json.loads((benchmark / "manifest.json").read_text())
    train_positions, train_hashes = [], set()
    for task in config["tasks"].values():
        for name in task["train"]:
            with np.load(HERE.parents[1] / task["source"] / (name + ".npz")) as r:
                train_hashes.add(hashlib.sha256(r["actions"].astype("<f8").tobytes()).digest())
                train_positions.append(resample_trajectory(r["eef_poses"], r["grip_cmd"])[0][:, :3])
    train_positions = np.stack(train_positions)
    out = benchmark / "procedure_tests"
    env = dict(
        os.environ,
        PYNPUT_BACKEND="dummy",
        MUJOCO_GL="egl",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    summary = []
    for key in ["procedural_constraints/obstacle_clearance", "procedural_demos/obstacle"]:
        source, dest = BASE["bpp"] / key, out / key
        split = test_split(json.loads((source / "splits.json").read_text()))
        dest.mkdir(parents=True, exist_ok=True)
        relative_link(source / "manifest.json", dest / "manifest.json")
        for layout in source.glob("layout_*"):
            relative_link(layout, dest / layout.name)
        (dest / "splits.json").write_text(json.dumps(split, indent=2))
        metrics = []
        for kind, d, q in cases(split):
            path = leaf(dest, kind, d, q)
            path.mkdir(parents=True, exist_ok=True)
            with np.load(source / (d + ".npz")) as dr, np.load(source / (q + ".npz")) as qr:
                for r in [dr, qr]:
                    if (
                        hashlib.sha256(r["actions"].astype("<f8").tobytes()).digest()
                        in train_hashes
                    ):
                        raise ValueError("Procedure episode occurred in training")
                donor = {
                    k: dr[k]
                    for k in ("eef_poses", "grip_cmd", "gripper", "body_names", "init_obj_poses")
                }
                query = {k: qr[k] for k in ("body_names", "init_obj_poses")}
                for rec in (donor, query):
                    rec["body_names"] = list(rec["body_names"]) + ["zz_obstacle_post"]
                target = resample_trajectory(qr["eef_poses"], qr["grip_cmd"])[0]
                nearest = (
                    np.linalg.norm(train_positions - target[:, :3], axis=-1).mean(axis=1).min()
                )
                for m in METHODS:
                    pred = predict(
                        benchmark / "weights" / m / "model.pt", donor, query, reconstruction=d == q
                    )
                    np.savez_compressed(
                        path / (m + ".npz"), eef_poses=pred[:, :7], grip_cmd=pred[:, 7]
                    )
                    metrics.append(
                        dict(
                            kind=kind,
                            donor=d,
                            query=q,
                            method=m,
                            nearest_train_pos_m=float(nearest),
                            **pose_metrics(pred, target),
                        )
                    )
        save_csv(dest / "offline_summary.csv", metrics)
        evaluate_task(dest, source, BPP_PY, env, workers=len(list(cases(split))))
        summary.extend(summarize(dest))
    save_csv(out / "metrics_summary.csv", summary)


if __name__ == "__main__":
    main()
