"""Export fixed plans before simulation. Query files supply initial geometry only."""

import argparse
import csv
import hashlib
import sys
import zipfile
import h5py
import numpy as np
import torch
from .common import ROOT, E1, OFFICIAL, DATA, OUT, read, write, sha
from .data import relative_labels, geometry, difference
from .model import RawTransfer
from .policy import RGBPolicy

sys.path.insert(0, str(E1))
from e1_common import cases


def initial_geometry(source, name):
    with np.load(source / (name + ".npz")) as f:
        names = f["body_names"].tolist()
        poses = f["init_obj_poses"]
    if len(poses) == len(names) + 1:
        names.append("zz_obstacle_post")
    return geometry(names, poses)


def e1_cadence(source, donor):
    """Read the shape of the official control grid without loading trajectory values."""
    with (
        zipfile.ZipFile(source / (donor + ".npz")) as archive,
        archive.open("eef_poses.npy") as f,
    ):
        version = np.lib.format.read_magic(f)
        reader = {
            (1, 0): np.lib.format.read_array_header_1_0,
            (2, 0): np.lib.format.read_array_header_2_0,
        }[version]
        shape, _, _ = reader(f)
    assert len(shape) == 2 and shape[1] == 7
    return shape[0]


def raw_donor(eid, roles, source, name):
    if eid in roles:
        with h5py.File(DATA / roles[eid]["path"]) as f:
            return relative_labels(
                f["eef_pose"][:],
                f["actions"][:],
                f["gripper"][:],
                int(f.attrs["action_offset"]),
            )
    with np.load(source / (name + ".npz")) as f:
        return relative_labels(f["eef_poses"], f["actions"], f["gripper"], 1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-existing",
        action="store_true",
        help="Repeat inference and verify all exported plans and timings bit for bit",
    )
    verify = parser.parse_args().verify_existing
    torch.set_num_threads(2)
    gate = read(OUT / "phase1/acceptance.json")
    assert gate["passed"] and gate["model_sha"] == sha(OUT / "phase1/model.pt")
    policy = RGBPolicy()
    raw = RawTransfer().cuda().eval()
    weights = torch.load(OUT / "phase2/raw.pt", weights_only=True)
    assert weights["ae_sha"] == gate["model_sha"]
    raw.load_state_dict(weights["model"])
    roles = {r["id"]: r for r in read(DATA / "roles/test_donors.json")}
    with (DATA / "roles/test_pairs.csv").open() as f:
        official_pairs = set(map(tuple, csv.reader(f)))
    jobs = read(OUT / "cache/inventory.json")["jobs"]
    native_match = set()
    roots = []
    for b, base in OFFICIAL.items():
        for k, j in read(base / "manifest.json")["tasks"].items():
            if j["role"] == "test":
                roots.append((b, base / "tasks" / k, ROOT / j["source"]))
    for p in sorted((OFFICIAL["bpp"] / "procedure_tests").glob("*/*/splits.json")):
        roots.append(
            ("external", p.parent, (p.parent / "manifest.json").resolve().parent)
        )
    result = []
    model_id = hashlib.sha256(
        "".join(
            sha(p)
            for p in [
                OUT / "phase1/model.pt",
                OUT / "phase2/transfer.pt",
                OUT / "phase2/raw.pt",
            ]
        ).encode()
    ).hexdigest()
    for b, official, source in roots:
        m = read(source / "manifest.json")
        split = read(official / "splits.json")
        suite, task = source.parent.name, source.name
        key = "/".join([b, suite, task])
        dest = OUT / "evaluation" / key
        records = {r["name"]: r["episode"] for r in m["episodes"]}

        def eid(name):
            return key + "/" + (name if b == "external" else str(records[name]))

        z = {}
        cadence = {}
        raw_inputs = {}
        for donor in split["donors"]:
            ident = eid(donor)
            assert jobs[ident]["split"] == ("external" if b == "external" else "test")
            z[donor] = policy.embed(np.load(OUT / "cache" / jobs[ident]["path"]))
            raw_inputs[donor] = (
                torch.tensor(raw_donor(ident, roles, source, donor), device="cuda")[
                    None
                ]
                - policy.mean
            ) / policy.std
            # E1 timing metadata is used only to fix the control step grid and budget.
            cadence[donor] = e1_cadence(source, donor)
        jc = []
        for kind, d, q in cases(split):
            if d == q:
                continue
            if b != "external":
                native_match.add((eid(d), eid(q)))
            (other,) = [n for n in split["donors"] if n != d]
            dg = torch.tensor(
                difference(initial_geometry(source, d), initial_geometry(source, q)),
                device="cuda",
            )[None]
            predictions = {
                "rgb_ae": policy.decode(z[d]),
                "rgb_transfer": policy.decode(z[d], dg),
                "rgb_swap": policy.decode(z[other], dg),
                "shared_raw": (raw(raw_inputs[d], dg) * policy.std + policy.mean)[
                    0, :, :8
                ]
                .cpu()
                .numpy(),
            }
            leaf = "/".join(["runs", kind, q, "from", d])
            path = dest / leaf
            path.mkdir(parents=True, exist_ok=True)
            for name, pred in predictions.items():
                file = path / (name + ".npz")
                if verify:
                    with np.load(file) as old:
                        np.testing.assert_array_equal(old["relative"], pred)
                else:
                    np.savez(file, relative=pred)
            minimum = {
                "libero_10": 520,
                "libero_object": 280,
                "libero_goal": 300,
                "libero_spatial": 220,
            }.get(suite, 300)
            jc.append(
                dict(
                    kind=kind,
                    donor=d,
                    query=q,
                    swapped_donor=other,
                    leaf=leaf,
                    cadence=cadence[d],
                    budget=max(minimum, 3 * cadence[d] + 120),
                )
            )
        job = dict(
            benchmark=b,
            suite=suite,
            task=task,
            task_id=m.get("task_id"),
            stack=m["stack"],
            source=str(source.relative_to(ROOT)),
            baseline=str(official.relative_to(ROOT)),
            cases=jc,
            methods=list(predictions),
            run_id=model_id,
        )
        if verify:
            assert read(dest / "job.json") == job
        else:
            write(dest / "job.json", job)
        result.append([key, len(jc)])
    assert native_match == official_pairs
    manifest = dict(tasks=result, official_pairs=len(native_match), run_id=model_id)
    if verify:
        assert read(OUT / "evaluation/plans.json") == manifest
    else:
        write(OUT / "evaluation/plans.json", manifest)
    print(
        "verified" if verify else "exported",
        sum(v for _, v in result),
        "cases",
        len(roots),
        "tasks",
    )


if __name__ == "__main__":
    main()
