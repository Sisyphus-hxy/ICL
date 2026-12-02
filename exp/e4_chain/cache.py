"""Cache 64-frame Chain videos, reusing matching E2 patch features before encoding RGB."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from functools import partial
import hashlib
import os
from pathlib import Path
import threading
import time

import h5py
import numpy as np
import torch

from behavior_transfer.dataset import resized_rgb, save_feature
from behavior_transfer.sampling import frame_indices
from e2.cache import CACHE as E2_CACHE, SHAPE, encode, valid
from e2.common import DATA, read, sha, write
from vjepa_probe.vjepa_common import CKPT, load_encoder
from .archives import OUT, RAW, TRAIN, CATALOG, DOUBLE

WEIGHTS = "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d"
SIGNATURE = f"{WEIGHTS}/agentview:canonical64:PIL384:imagenet:bf16:E2-THWD:8x8-fp16:v2"
LEGACY_SIGNATURE = f"{WEIGHTS}/agentview:canonical64:PIL384:imagenet:bf16:E2-THWD:2x2-fp16:v1"
SPATIAL_ROOT = OUT / "spatial_8x8"


def bank_file(name, checksum):
    return SPATIAL_ROOT / "features" / checksum / (name + ".npy")


def feature_key(checksum, demo, indices):
    return hashlib.sha256(
        f"{SIGNATURE}/{checksum}/{demo}/{indices.tolist()}".encode()
    ).hexdigest()


def checked(path, key):
    try:
        m = read(path.with_suffix(".json"))
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if (
            a.shape == SHAPE
            and a.dtype == np.float16
            and m["key"] == key
            and sha(path) == m["sha256"]
        ):
            return m["source"]
    except (KeyError, ValueError, OSError, EOFError):
        pass
    return None


def old_inventory():
    path = E2_CACHE / "inventory.json"
    verified_index = E2_CACHE / "verified.json"
    if (
        not path.exists()
        or not verified_index.exists()
        or read(verified_index).get("inventory_sha") != sha(path)
    ):
        return {}, {}
    inventory = read(path)
    expected = dict(
        encoder="official ViT-B/16 V-JEPA 2.1 ema_encoder",
        sha256=WEIGHTS,
        pooling="final 24x24 tokens -> spatial avg 3x3 stride 3; THWD",
        precision="autocast-bf16/output-f16",
        preprocessing="agentview, PIL bilinear 384, ImageNet, canonical 64 frames",
    )
    if inventory["signature"] != expected:
        return {}, {}
    jobs = inventory["jobs"]
    rows = {
        r["id"]: r
        for r in read(DATA / "roles/train_episodes.json")
        if r["id"].startswith("bpp/liberogen_goal_chain_seen/")
    }
    return jobs, rows


def load_input(info, ep, jobs, rows, from_rgb=False):
    demo = ep["demo"]
    idx = frame_indices(ep["frames"])
    path = bank_file(demo, info["sha256"])
    key = feature_key(info["sha256"], demo, idx)
    source = checked(path, key)
    if source and (not from_rgb or source == "JEPA"):
        return path, key, source, None
    raw = RAW / info["view"] / (info["task"] + "_demo.hdf5")
    eid = f"bpp/liberogen_goal_chain_seen/{info['task']}/{demo}"
    if info["view"] == DOUBLE and eid in jobs and eid in rows:
        j, r = jobs[eid], rows[eid]
        with h5py.File(DATA / r["path"]) as f:
            link = f.get("raw", getlink=True)
        st = raw.stat()
        source_id = f"{link.filename}:{link.path}:{st.st_size}:{st.st_mtime_ns}"
        if (
            Path(link.filename).is_file()
            and raw.samefile(link.filename)
            and hashlib.sha256(source_id.encode()).hexdigest() == r["visual_sha256"]
            and link.path == "/data/" + demo
            and idx.tolist() == j["indices"]
            and r["image_convention"] == ep["image_convention"]
            and not r.get("rgb_transform")
            and valid(E2_CACHE / j["path"], j)
        ):
            return path, key, "E2", np.load(E2_CACHE / j["path"], allow_pickle=False)
    # The official RGB arrays are contiguous HDF5 datasets. One sequential
    # read avoids 64 seeks per video on the shared data disk.
    with h5py.File(raw) as f:
        rgb = f[f"data/{demo}/obs/agentview_rgb"][:][idx]
    if ep["image_convention"] == "opengl":
        rgb = rgb[:, ::-1]
    return path, key, "JEPA", resized_rgb(rgb, 384)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--follow", action="store_true")
    p.add_argument("--from-rgb", action="store_true",
                   help="Encode raw RGB with V-JEPA 2.1, resuming only verified local JEPA outputs")
    p.add_argument("--workers-per-gpu", type=int, default=8,
                   help="Concurrent episode workers for the archive owned by each GPU")
    args = p.parse_args()
    if args.workers_per_gpu < 1:
        p.error("--workers-per-gpu must be positive")
    rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    x = torch.ones(8, 8, device="cuda", dtype=torch.bfloat16)
    assert (x @ x).mean().item() == 8 and sha(CKPT) == WEIGHTS
    jobs, rows = ({}, {}) if args.from_rgb else old_inventory()
    enc = None
    enc_lock = threading.Lock()
    worker = threading.local()

    def start_worker():
        torch.cuda.set_device(rank)
        worker.stream = torch.cuda.Stream(device=rank)

    def encoder():
        nonlocal enc
        with enc_lock:
            if enc is None:
                enc = load_encoder(f"cuda:{rank}")
                assert not enc.training and not any(p.requires_grad for p in enc.parameters())
                # The other streams may use the weights once the first upload is complete.
                torch.cuda.current_stream(rank).synchronize()
                print(rank, "frozen JEPA parameters", sum(p.numel() for p in enc.parameters()),
                      "episode workers", args.workers_per_gpu, flush=True)
            return enc

    @torch.inference_mode()
    def cache_episode(info, ep):
        path, key, source, value = load_input(info, ep, jobs, rows, args.from_rgb)
        if value is None:
            return source
        if source == "JEPA":
            with torch.cuda.stream(worker.stream):
                value = encode(encoder(), value)
        if value.shape != SHAPE or value.dtype != np.float16 or not np.isfinite(value).all():
            raise ValueError(path)
        save_feature(path, value)
        write(path.with_suffix(".json"), dict(key=key, source=source, sha256=sha(path)))
        return source

    run_id = os.environ.get("TORCHELASTIC_RUN_ID", str(os.getpid()))
    done = set()
    all_files = sorted(Path(f) for f in CATALOG["files"] if f.split("/")[0] in TRAIN)
    # Rotate the queue so that workers can claim disjoint ready tasks on startup.
    offset = len(all_files) * rank // int(os.environ.get("WORLD_SIZE", 1))
    all_files = all_files[offset:] + all_files[:offset]
    with ThreadPoolExecutor(args.workers_per_gpu, initializer=start_worker) as pool:
        while len(done) < len(all_files):
            available = False
            for rel in all_files:
                if rel in done:
                    continue
                name = rel.name.removesuffix("_demo.hdf5")
                folder = OUT / "tasks" / rel.parent / name
                index = folder / "index.json"
                if not index.is_file():
                    continue
                cache_task = SPATIAL_ROOT / "tasks" / rel.parent / name
                cache_task.mkdir(parents=True, exist_ok=True)
                with (cache_task / "features.lock").open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    info = read(index)
                    marker = cache_task / "features.json"
                    # Verify each artifact once per invocation, also recovering lost/corrupt files.
                    current = read(marker) if marker.is_file() else {}
                    if (
                        current.get("signature") == SIGNATURE
                        and current.get("archive_sha") == info["sha256"]
                        and current.get("run") == run_id
                    ):
                        done.add(rel)
                        continue
                    available = True
                    counts = {"JEPA": 0, "E2": 0}
                    for source in pool.map(partial(cache_episode, info), info["episodes"]):
                        counts[source] += 1
                    write(
                        marker,
                        dict(
                            signature=SIGNATURE,
                            counts=counts,
                            archive_sha=info["sha256"],
                            run=run_id,
                        ),
                    )
                    done.add(rel)
                    print(rank, "cached", name, counts, flush=True)
            if not available and len(done) < len(all_files):
                if not args.follow and any(
                    not (
                        OUT
                        / "tasks"
                        / r.parent
                        / r.name.removesuffix("_demo.hdf5")
                        / "index.json"
                    ).exists()
                    for r in all_files
                ):
                    raise FileNotFoundError("Run prepare before cache or use --follow")
                time.sleep(5)


if __name__ == "__main__":
    main()
