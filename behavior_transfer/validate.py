"""Re-open all episode files, independently check pairs/splits, exercise causal input reads."""

import argparse
import csv
import json
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
from PIL import Image, ImageDraw
import torch
import pyarrow.parquet as pq
from functools import lru_cache

from .build import DEFAULT_OUT, OFFICIAL, ROOT, dump, read_json
from .dataset import (
    BehaviorPairs,
    EpisodeClips,
    dataloader,
    read_rgb,
    save_feature,
    vjepa_input,
)
from .manifest import geom_key, distances, task_aliases, XYZ_TOL, ANGLE_TOL
from .sampling import frame_indices


@lru_cache
def task_indices(raw):
    return {
        json.loads(line)["task_index"]: json.loads(line)["task"]
        for line in (raw / "meta/tasks.jsonl").read_text().splitlines()
    }


def check_episode(args):
    root, r = args
    cf = r.get("lerobot_view", r)
    if str(cf["source"]).endswith(".parquet"):
        path = Path(cf["source"])
        (task_idx,) = set(
            pq.read_table(path, columns=["task_index"])["task_index"].to_pylist()
        )
        assert task_indices(path.parents[2])[task_idx].replace(" ", "_") == r["task"]
    with h5py.File(root / r["path"], "r") as f:
        assert f.attrs["episode_id"] == r["id"]
        n = r["frames"]
        idx = frame_indices(n)
        assert (
            len(idx) == 64
            and idx[0] == 0
            and idx[-1] == n - 1
            and (np.diff(idx) >= 0).all()
        )
        assert n < 64 or len(set(idx)) == 64
        assert np.array_equal(idx, np.rint(np.linspace(0, n - 1, 64)).astype(int))
        assert np.array_equal(idx, f["frame_indices64"][:])
        times = f["timestamps"][:]
        assert (np.diff(times) > 0).all() and np.array_equal(
            times[idx], f["timestamps64"][:]
        )
        assert f["actions"].shape == (n, 7) and f["proprio"].shape == (n, 8)
        assert f["eef_pose"].shape == (n, 7) and f["gripper"].shape == (n, 2)
        if "object_poses" in f:
            assert f["object_poses"].shape == (n, len(r["names"]), 7)
        if r["rgb"]:
            # Verify every fixed sample is decodable. Wrist is an optional view; probe endpoints.
            rgb = read_rgb(f, r, idx, "agentview")
            wrist = read_rgb(f, r, [0, n - 1], "wrist")
            assert rgb.shape[0] == 64 and rgb.shape[-1] == 3 and rgb.dtype == np.uint8
            assert wrist.shape == (2, *rgb.shape[1:])
            assert np.any(rgb[0] != rgb[-1]), r["id"]
    return r["benchmark"], r["rgb"]


def check_held_geometry(rows):
    from .manifest import geom_key

    archives = {
        b: read_json(base / "manifest.json")["tasks"] for b, base in OFFICIAL.items()
    }
    held = defaultdict(list)

    def add(names, poses):
        key, p = geom_key(names, poses)
        held[key].append(p)

    for r in rows:
        if r["split"] != "test":
            continue
        add(r["names"], r["initial"])
        if "stock_view" in r:
            alt = r["stock_view"]
            add(alt["names"], alt["initial"])
        task = archives[r["benchmark"]][r["suite"] + "/" + r["task"]]
        with np.load(ROOT / task["source"] / (r["e1_name"] + ".npz")) as e:
            add(e["body_names"], e["init_obj_poses"])
    held = {k: np.stack(v) for k, v in held.items()}
    checked, unknown = 0, 0
    for r in rows:
        if r["split"] != "train" or r["veto"]:
            continue
        if r["initial"] is None:
            unknown += 1
            continue
        for item in (r, r.get("lerobot_view", {})):
            if item.get("initial") is None:
                continue
            names, pose = geom_key(item["names"], item["initial"])
            if names in held:
                xyz, angle = distances(held[names], pose)
                assert not ((xyz <= XYZ_TOL) & (angle <= ANGLE_TOL)).any(), r["id"]
        checked += 1
    return dict(
        train_episodes_with_geometry=checked, missing_layout_unpaired=unknown, matches=0
    )


def check_alternate_views(root, rows):
    counts = Counter()
    for row in rows:
        for key in ("stock_view", "lerobot_view"):
            if key not in row:
                continue
            alt = row[key]
            with h5py.File(root / alt["path"], "r") as f:
                assert f.attrs["episode_id"] == row["id"]
                idx = frame_indices(alt["frames"])
                assert np.array_equal(idx, f["frame_indices64"][:])
                assert np.array_equal(f["timestamps64"][:], f["timestamps"][:][idx])
                source = dict(
                    benchmark="cf",
                    storage="parquet_rgb" if key == "lerobot_view" else "native_hdf5",
                    rgb_transform="rotate180",
                    image_convention="opengl",
                )
                frame = read_rgb(f, source, [idx[32]], "agentview")
                assert frame.dtype == np.uint8 and frame.shape[-1] == 3
            counts[key] += 1
    return counts


def trace_test(dataset, i, t):
    q = dataset.queries[dataset.pairs[i][1]]
    reads = []
    original = h5py.Dataset.__getitem__

    def traced(ds, selection, *args, **kwargs):
        reads.append((Path(ds.file.filename).resolve(), ds.name, selection))
        return original(ds, selection, *args, **kwargs)

    with patch.object(h5py.Dataset, "__getitem__", traced):
        sample = dataset.at(i, t)
    assert set(sample) == {"inputs"}
    assert set(sample["inputs"]) == {
        "demo_rgb",
        "demo_timestamps",
        "query_rgb",
        "query_proprio",
        "initial_geometry",
    }
    qp = (dataset.clips.root / q["path"]).resolve()
    fields = []
    for file, name, sel in reads:
        if file == qp:
            fields.append(name)
            assert name in (
                "/agentview_edges",
                "/agentview_bytes",
                "/proprio",
                "/initial_poses",
                "/body_names",
            )
            if name == "/proprio":
                assert sel == t
            if name == "/agentview_edges":
                assert sel == slice(t, t + 2)
            if name == "/agentview_bytes":
                with h5py.File(qp, "r") as f:
                    lo, hi = f["agentview_edges"][t : t + 2]
                assert sel == slice(lo, hi)
    assert "/proprio" in fields
    if q["benchmark"] == "bpp":
        with h5py.File(qp, "r") as f:
            source = f.get("raw", getlink=True)
        keys = [
            (name, sel)
            for file, name, sel in reads
            if file == Path(source.filename) and name.startswith(source.path + "/")
        ]
        assert keys == [(source.path + "/obs/agentview_rgb", t)], keys
    return fields


def run(root, workers):
    rows = read_json(root / "episodes.json")
    by = {r["id"]: r for r in rows}
    assert len(by) == len(rows)
    tasks = read_json(root / "tasks.json")
    held = set.union(*(task_aliases(t) for t in tasks if t["split"] == "test"))
    groups = defaultdict(list)
    for r in rows:
        groups[r["benchmark"], r["suite"], r["task"]].append(r)

    def hashes(r):
        return {
            v
            for v in (
                r["action_sha256"],
                r.get("stock_filtered_action_sha256"),
                r.get("stock_view", {}).get("action_sha256"),
                r.get("replay_action_sha256"),
            )
            if v
        }

    train_hashes = {
        v for r in rows if r["split"] == "train" and not r["veto"] for v in hashes(r)
    }
    test_hashes = {v for r in rows if r["split"] == "test" for v in hashes(r)}
    assert not train_hashes & test_hashes
    case_set = set()
    for j in tasks:
        key = j["benchmark"], j["suite"], j["task"]
        e1 = read_json(OFFICIAL[key[0]] / "manifest.json")["tasks"]["/".join(key[1:])]
        assert e1["role"] == j["split"]
        group = groups[key]
        assert all(r["split"] == j["split"] for r in group)
        if e1["role"] == "test":
            lookup = {r["e1_name"]: r["id"] for r in group}
            assert set(lookup) == set(e1["test"])
            official = read_json(
                OFFICIAL[key[0]] / "tasks" / key[1] / key[2] / "splits.json"
            )
            case_set.update((lookup[d], lookup[q]) for d, q in official["test_pairs"])
        else:
            assert {r["e1_name"] for r in group} >= set(e1["train"])
            if task_aliases(j) & held:
                assert all(r["veto"] for r in group)
            assert all(r["veto"] for r in group if r["e1_name"] in e1["excluded"])
    ids = defaultdict(set)
    geometries = {
        r["id"]: geom_key(r["names"], r["initial"])
        for r in rows
        if r["initial"] is not None
    }
    pos, test = set(), set()
    status = Counter()
    for pair in csv.DictReader((root / "pairs.csv").open()):
        d, q = [by[pair[k]] for k in ("demo", "query")]
        assert (
            d["id"] != q["id"]
            and d["rgb"]
            and q["rgb"]
            and not d["veto"]
            and not q["veto"]
        )
        for k in ("benchmark", "suite", "task", "split"):
            assert d[k] == q[k]
        assert d["split"] == pair["split"] and d["benchmark"] == pair["benchmark"]
        key = d["id"], q["id"]
        assert key not in ids[d["split"]]
        ids[d["split"]].add(key)
        status[pair["status"]] += 1
        if pair["status"] == "positive":
            assert (
                d["procedure"]
                and d["procedure"] == q["procedure"]
                and d["action_sha256"] != q["action_sha256"]
            )
            ns, g = geometries[d["id"]]
            n2, h = geometries[q["id"]]
            assert ns == n2
            dx, ang = distances(g, h)
            assert dx > XYZ_TOL or ang > ANGLE_TOL
            assert np.isclose(dx, float(pair["max_translation_m"])) and np.isclose(
                ang, float(pair["max_rotation_rad"])
            )
            if d["split"] == "train":
                pos.add(key)
        if d["split"] == "test":
            test.add(key)
    assert case_set == test
    print("Checking all episode files and RGB samples", len(rows), flush=True)
    with ProcessPoolExecutor(workers) as pool:
        video_counts = Counter(
            pool.map(check_episode, ((root, r) for r in rows), chunksize=4)
        )
    offset_union = {}
    for n in (1, 10, 63, 64, 65, 129, 1000):
        variants = [
            frame_indices(n, ph) for ph in np.linspace(0, 1, 128, endpoint=False)
        ]
        assert all(
            len(idx) == 64
            and idx[0] == 0
            and idx[-1] == n - 1
            and np.all(np.diff(idx) >= 0)
            for idx in variants
        )
        assert len(set(np.concatenate(variants))) == n
        offset_union[n] = n
    tr = BehaviorPairs(root, initial_geometry=True, oracle_supervision=True, size=96)
    te = BehaviorPairs(root, split="test", initial_geometry=True, size=96)
    assert (
        set(tr.pairs) == pos
        and set(te.pairs) == case_set
        and not (set(tr.queries) & set(te.queries))
    )
    assert all(
        set(q)
        <= {"id", "benchmark", "path", "storage", "rgb_transform", "image_convention"}
        for q in te.queries.values()
    )
    first = [
        next(i for i, (d, q) in enumerate(tr.pairs) if d.startswith(b + "/"))
        for b in ("cf", "bpp")
    ]
    batch = next(
        iter(dataloader(torch.utils.data.Subset(tr, first), num_workers=2, timeout=60))
    )
    assert batch["inputs"]["demo_rgb"].shape == (2, 64, 3, 96, 96) and batch["targets"][
        "action"
    ].shape == (2, 7)
    for i in first:
        s = tr.at(i, 7)
        qr = tr.queries[tr.pairs[i][1]]
        with h5py.File(root / qr["path"], "r") as f:
            assert np.array_equal(
                s["targets"]["action"].numpy(),
                f["actions"][7 + qr["action_offset"]].astype(np.float32),
            )
    sample0 = tr[first[0]]
    tr.set_epoch(1)
    assert not torch.equal(
        sample0["inputs"]["demo_timestamps"], tr[first[0]]["inputs"]["demo_timestamps"]
    )
    traces = {}
    for bench in ("cf", "bpp"):
        i = next(i for i, (d, q) in enumerate(te.pairs) if d.startswith(bench + "/"))
        traces[bench] = trace_test(te, i, 7)
    clips = EpisodeClips(root)
    clip = clips.read(tr.pairs[first[0]][0])
    assert vjepa_input(clip["rgb"][None]).shape == (1, 3, 64, 384, 384)
    with tempfile.TemporaryDirectory() as tmp:
        cached = BehaviorPairs(
            root, feature_cache=tmp, encoder_signature="validation_fixture", size=96
        )
        d, _ = cached.pairs[first[0]]
        path = cached.clips.cache_path(
            tmp, d, frame_indices(cached.clips.rows[d]["frames"]), "validation_fixture"
        )
        save_feature(path, np.arange(4, dtype=np.float32))
        assert np.array_equal(
            cached.at(first[0], 7)["inputs"]["demo_features"], np.arange(4)
        )
    for i in first:
        d, q = tr.pairs[i]
        canvas = Image.new("RGB", (1120, 315), "white")
        draw = ImageDraw.Draw(canvas)
        for k, role, eid in [(0, "Demo", d), (1, "Query (offline QC)", q)]:
            frames = (
                tr.clips.read(eid)["rgb"][np.linspace(0, 63, 8).astype(int)]
                .permute(0, 2, 3, 1)
                .numpy()
            )
            draw.text((4, k * 158 + 1), f"{role}   {eid}", fill="black")
            for j, f in enumerate(frames):
                canvas.paste(
                    Image.fromarray(f).resize((140, 140)), (140 * j, k * 158 + 16)
                )
        canvas.save(
            root / "checks" / (by[d]["benchmark"] + "_positive.jpg"), quality=94
        )
    result = dict(
        indexed_episodes=len(rows),
        held_geometry_audit=check_held_geometry(rows),
        alternate_views_checked=check_alternate_views(root, rows),
        train_test_action_hash_overlap=len(train_hashes & test_hashes),
        canonical_clips_checked={str(k): v for k, v in video_counts.items()},
        ordered_rows_checked=sum(status.values()),
        pair_status=status,
        e1_test_pairs=len(test),
        fixed_and_offset_sampling=offset_union,
        query_field_trace=traces,
        mixed_batch_shape=list(batch["inputs"]["demo_rgb"].shape),
        cache_roundtrip=True,
        one_clip_vjepa_shape=[1, 3, 64, 384, 384],
    )
    dump(root / "checks/validation.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    (a.out / "checks").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    run(a.out, a.workers)
