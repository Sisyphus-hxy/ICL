"""Matched rollout plots for the completed, offline-scored E2 experiment."""

import textwrap
from collections import defaultdict

import numpy as np
from matplotlib.figure import Figure
from .common import ROOT, OUT, read, table


def plot_failures(rows):
    root = OUT / "evaluation"
    paired = defaultdict(dict)
    for r in rows:
        paired[(r["group"], r["suite"], r["task"], r["kind"], r["donor"], r["query"])][
            r["method"]
        ] = r
    selected = []
    for group in ("CF", "BPP Spatial", "BPP Chain"):
        cases = [
            key
            for key, methods in sorted(paired.items())
            if key[0] == group
            and methods["e0"]["success"]
            and not methods["rgb_transfer"]["success"]
        ]
        if cases:
            selected.append(paired[cases[0]]["rgb_transfer"])
    if not selected:
        return
    fig = Figure(figsize=(11, 3.5 * len(selected)), layout="constrained")
    axes = fig.subplots(len(selected), 2, squeeze=False)
    records = []
    for (left, right), r in zip(axes, selected):
        task_dir = root / r["benchmark"] / r["suite"] / r["task"]
        job = read(task_dir / "job.json")
        case = next(
            c
            for c in job["cases"]
            if all(c[k] == r[k] for k in ("kind", "donor", "query"))
        )
        with np.load(ROOT / job["source"] / (r["query"] + ".npz")) as f:
            truth = f["eef_poses"]
            true_grip = f["grip_cmd"].reshape(-1)
        with np.load(task_dir / case["leaf"] / "rgb_transfer_rollout.npz") as f:
            sequences = [
                (truth, true_grip, "Query demonstration", "#222222", "-"),
                (f["world"], f["grip"], "Decoded plan", "#0072b2", "--"),
                (f["poses"], f["actions"][:, 6], "Executed", "#d55e00", ":"),
            ]
            for poses, grip, label, color, style in sequences:
                left.plot(
                    poses[:, 0], poses[:, 1], style, color=color, lw=1.5, label=label
                )
                phase = np.linspace(0, 1, len(poses))
                right.plot(phase, poses[:, 2], style, color=color, lw=1.5)
                closes = (
                    np.flatnonzero(np.diff(grip > 0).astype(bool) & (grip[1:] > 0)) + 1
                )
                if len(closes):
                    i = closes[0]
                    left.scatter(
                        poses[i, 0], poses[i, 1], color=color, s=30, marker="o"
                    )
                    right.scatter(phase[i], poses[i, 2], color=color, s=30, marker="o")
        left.set_aspect("equal", adjustable="datalim")
        left.set(
            xlabel="World x (m)",
            ylabel="World y (m)",
            title=textwrap.fill(r["group"] + " · " + r["task"].replace("_", " "), 58),
        )
        right.set(
            xlabel="Fraction of each trajectory's duration",
            ylabel="World z (m)",
            title="Height and first close command",
        )
        records.append(
            {k: r[k] for k in ("group", "suite", "task", "kind", "query", "donor")}
        )
    axes[0, 0].legend(fontsize=8)
    fig.savefig(root / "failure_examples.png", dpi=160)
    table(root / "failure_examples.csv", records)
