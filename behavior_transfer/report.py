"""Generate task-level inventories and a layout displacement CDF from the final pair manifest."""

from collections import Counter, defaultdict
import argparse
import csv
from pathlib import Path
import numpy as np
from .build import DEFAULT_OUT, read_json, dump
import xml.etree.ElementTree as ET


def report(out):
    from matplotlib.figure import Figure

    # Source calibration is separate from image resizing for the video encoder.
    sim_install = Path("/data2/huangxiangyun/project/xvla/env/libero/lib")
    configs = sorted(
        sim_install.glob(
            "python*/site-packages/robosuite/controllers/config/osc_pose.json"
        )
    )
    controller = read_json(configs[0]) if configs else None
    xml_files = sorted(
        sim_install.glob(
            "python*/site-packages/robosuite/models/assets/robots/panda/robot.xml"
        )
    )
    wrist = None
    if xml_files:
        model = ET.parse(xml_files[0])
        for body in model.iter("body"):
            camera = body.find("camera[@name='eye_in_hand']")
            if camera is not None:
                wrist = dict(
                    parent_body=body.get("name"),
                    mjcf=camera.attrib,
                    source=str(xml_files[0]),
                )
                break
    dump(
        out / "schema.json",
        dict(
            pose=dict(
                fields=["x", "y", "z", "qx", "qy", "qz", "qw"],
                position_unit="m",
                frame="native simulator world",
            ),
            proprio=[
                "x",
                "y",
                "z",
                "rotvec_x",
                "rotvec_y",
                "rotvec_z",
                "left_finger_qpos",
                "right_finger_qpos",
            ],
            action=dict(
                fields=[
                    "dx",
                    "dy",
                    "dz",
                    "rotvec_dx",
                    "rotvec_dy",
                    "rotvec_dz",
                    "gripper_command",
                ],
                units="source OSC delta controller inputs",
                positive_gripper="close",
                contextflow_default_controller=controller,
                native_config="data.attrs.env_args in each original HDF5",
            ),
            rgb=dict(
                lerobot="as published",
                cf_stock="rotate 180 degrees",
                bpp="vertical flip for opengl",
                contextflow_default_wrist=wrist,
                calibration="agentview in episodes.json or tasks.json; native cameras in raw episode model_file",
            ),
            canonical_clip="rounded endpoint-inclusive linspace of 64 indices",
            timestamps="source seconds at the observation; check episode timestamp_source",
            geometry="initial_poses and object_poses use body_names order; object_pose_valid is indexed at RGB observation time",
        ),
    )
    episodes = read_json(out / "episodes.json")
    tasks = defaultdict(Counter)
    for e in episodes:
        tc = tasks[e["benchmark"], e["split"], e["suite"], e["task"]]
        tc["successes"] += 1
        tc["with_rgb"] += e["rgb"]
        tc["excluded"] += bool(e["veto"])
        tc["procedure_verified_rgb"] += int(
            e["rgb"] and not e["veto"] and bool(e["procedure"])
        )
    distributions = defaultdict(list)
    for r in csv.DictReader((out / "pairs.csv").open()):
        b, suite, task, _ = r["demo"].split("/")
        counts = tasks[b, r["split"], suite, task]
        counts["ordered_candidates"] += 1
        if r["status"] == "positive":
            counts["positive_pairs"] += 1
            if r["split"] == "train":
                distributions[b].append(
                    (
                        float(r["max_translation_m"]) * 1000,
                        np.degrees(float(r["max_rotation_rad"])),
                    )
                )
    fields = [
        "successes",
        "with_rgb",
        "excluded",
        "procedure_verified_rgb",
        "ordered_candidates",
        "positive_pairs",
    ]
    with (out / "task_statistics.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["benchmark", "split", "suite", "task"] + fields)
        for key, c in sorted(tasks.items()):
            w.writerow([*key, *[c[k] for k in fields]])
    fig = Figure(figsize=(9, 3.7), layout="constrained")
    axes = fig.subplots(1, 2)
    for b, family in [("cf", "ContextFlow-LIBERO"), ("bpp", "BPP-LIBERO-Gen")]:
        arr = np.array(distributions[b])
        for i, ax in enumerate(axes):
            x = np.sort(arr[:, i])
            ax.plot(x, (1 + np.arange(len(x))) / len(x), label=family, linewidth=2)
            ax.set_xlabel(
                [
                    "Maximum initial displacement (mm)",
                    "Maximum initial rotation (degrees)",
                ][i]
            )
            ax.grid(alpha=0.2)
    axes[0].set_ylabel("Fraction of ordered training positives")
    axes[1].legend(loc="lower right")
    out.joinpath("checks").mkdir(exist_ok=True)
    fig.savefig(out / "checks/layout_distribution.png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    report(parser.parse_args().out)
