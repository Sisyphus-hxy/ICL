"""Held-out same-initial-image normal/gentle pairs for Phase 1 diagnostics."""

import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from behavior_transfer.dataset import resized_rgb, save_feature
from behavior_transfer.sampling import frame_indices
from vjepa_probe.vjepa_common import load_encoder
from .cache import encode
from .common import OUT, ROOT, sha, write


def main():
    torch.set_num_threads(1)
    assert (
        torch.ones(2, 2, device="cuda") @ torch.ones(2, 2, device="cuda")
    ).mean().item() == 2
    enc = load_encoder()
    src = ROOT.parent / "bpp/experiments/procedural_constraints/data/minimal/gentle_transport"
    rows = []
    with torch.inference_mode():
        for layout in sorted(src.glob("layout_*")):
            first = []
            for label in ("normal", "gentle"):
                path = layout / (label + ".hdf5")
                with h5py.File(path) as f:
                    g = f["data/demo_0"]
                    rgb = g["obs/agentview_rgb"]
                    idx = frame_indices(len(rgb))
                    first.append(rgb[0])
                    clip = resized_rgb(np.stack([rgb[int(i)][::-1] for i in idx]), 384)
                    dest = OUT / "sensitivity" / layout.name / label
                    save_feature(dest / "features.npy", encode(enc, clip))
                    pose = np.c_[
                        g["obs/ee_pos"][:],
                        Rotation.from_rotvec(g["obs/ee_ori"][:]).as_quat(),
                    ]
                    np.savez(
                        dest / "labels.npz",
                        pose=pose,
                        action=g["actions"][:],
                        fingers=g["obs/gripper_states"][:],
                    )
                    rows.append(
                        dict(
                            layout=layout.name,
                            label=label,
                            source=str(path),
                            source_sha=sha(path),
                            indices=idx.tolist(),
                        )
                    )
            assert np.array_equal(*first)
    write(OUT / "sensitivity/inventory.json", rows)


if __name__ == "__main__":
    main()
