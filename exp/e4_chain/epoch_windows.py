"""Plan distinct query starts for an entire run and read each epoch from sequential shards."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import gzip
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from e2.common import read, sha, write
from .archives import OUT
from .data import EpisodeIndex
from .fixed_windows import CACHE, sampling_recipe
from .live_data import QueryWindows, upright_pair
from .live_model import CHUNK
from .simplified_data import ShuffledStarts, draw_train_keys

CONFIG = Path(__file__).with_name("simplified_chunk16_clip_bpp_unique.json")
SHARDS = 4


def ensure_plan(bank, settings, root=CACHE):
    recipe = dict(
        sampling_recipe(bank, settings),
        draw="unique_query_starts_v1",
        epochs=settings["stage2"]["epochs"],
        shards=SHARDS,
    )
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:16]
    parent = root / f"seed{recipe['seed']}"
    parent.mkdir(parents=True, exist_ok=True)
    folder = parent / digest
    with (parent / (digest + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not folder.exists():
            with TemporaryDirectory(dir=parent) as tmp:
                staging = Path(tmp) / "plan"
                staging.mkdir()
                build_plan(staging, bank, recipe)
                staging.rename(folder)
    manifest = read(folder / "manifest.json")
    if manifest["recipe"] != recipe:
        raise ValueError(f"Sampling recipe mismatch at {folder}")
    return folder, manifest


def build_plan(folder, bank, recipe):
    sizes = np.array([r["frames"] for r in bank.rows])
    starts = ShuffledStarts(sizes, recipe["seed"])
    rng = np.random.default_rng(recipe["seed"])
    folds = np.array([r["fold"] for r in bank.rows])
    ids = bank.ids["train"]
    batch = recipe["global_batch"]
    count = len(ids) + (-len(ids)) % batch
    if recipe["epochs"] * count > sizes[ids].sum():
        raise ValueError("Requested more unique training starts than the split contains")
    splits = {}
    seen = np.zeros(sizes.sum(), dtype=bool)
    offsets = sizes.cumsum() - sizes
    for epoch in range(1, recipe["epochs"] + 1):
        keys = draw_train_keys(bank, starts, batch, rng, unique=True)
        demo, query, frame = keys.T
        addresses = offsets[query] + frame
        if (
            np.any(folds[demo] != "train")
            or np.any(folds[query] != "train")
            or seen[addresses].any()
            or len(np.unique(addresses)) != count
        ):
            raise ValueError(f"Duplicate training start or invalid fold in epoch {epoch}")
        seen[addresses] = True
        name = f"epoch_{epoch:03d}"
        splits[name] = save_keys(folder, name, keys)
        splits[name]["unique_demos"] = len(np.unique(demo))
    pairs = np.load(OUT / "val_pairs.npy", allow_pickle=False)
    if np.any(folds[pairs] != "val"):
        raise ValueError("Invalid validation pair")
    val = np.column_stack(
        (pairs, np.random.default_rng(recipe["validation_seed"]).integers(sizes[pairs[:, 1]]))
    )
    splits["val"] = save_keys(folder, "val", val)
    write(folder / "episodes.json", [r["id"] for r in bank.rows])
    write(
        folder / "manifest.json",
        dict(
            recipe=recipe,
            columns=["demo_index", "query_index", "start_frame"],
            episode_ids="episodes.json",
            episode_ids_sha256=sha(folder / "episodes.json"),
            splits=splits,
            unique_train_starts=int(seen.sum()),
            available_train_starts=int(sizes[ids].sum()),
        ),
    )


def save_keys(folder, name, keys):
    path = folder / (name + ".json")
    with path.open("w") as f:
        json.dump(keys.tolist(), f, separators=(",", ":"))
    return dict(file=path.name, count=len(keys), sha256=sha(path))


def read_keys(folder, info):
    path = folder / info["file"]
    if sha(path) != info["sha256"]:
        raise ValueError(f"Window list changed at {path}")
    keys = np.array(read(path), dtype=np.int32)
    if keys.shape != (info["count"], 3):
        raise ValueError(f"Incomplete window list at {path}")
    return keys


def write_block(stream, rows):
    # Each member is independently compressed. gzip readers concatenate members.
    stream.write(gzip.compress(memoryview(rows).cast("B"), compresslevel=1, mtime=0))


def pack(folder, manifest, bank):
    with (folder / "pack.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        dest = folder / "packed"
        if not dest.exists():
            with TemporaryDirectory(dir=folder) as tmp:
                staging = Path(tmp) / "packed"
                staging.mkdir()
                pack_splits(staging, folder, manifest, bank)
                staging.rename(dest)
        meta = read(dest / "index.json")
        if meta["manifest_sha256"] != sha(folder / "manifest.json"):
            raise ValueError(f"Packed windows belong to a different plan at {dest}")
        return meta


def pack_splits(dest, folder, manifest, bank):
    dataset = QueryWindows(bank.rows, bpp_sampling=True)
    splits = list(manifest["splits"].items())
    # The source scan groups every epoch's requests for the same query episode together.
    requests = []
    for split_id, (_, info) in enumerate(splits):
        _, query, frame = read_keys(folder, info).T
        row = np.arange(len(query), dtype=np.int32)
        requests.append(np.column_stack((query, frame, row, split_id * SHARDS + row % SHARDS)))
    requests = np.concatenate(requests)
    requests = requests[np.lexsort((requests[:, 1], requests[:, 0]))]
    bounds = np.r_[0, np.flatnonzero(np.diff(requests[:, 0])) + 1, len(requests)]
    first_query = requests[0, 0]
    import h5py

    with h5py.File(dataset.paths[first_query], "r") as f:
        image_shape = f[f"data/{dataset.demos[first_query]}/obs/agentview_rgb"].shape[1:]
    dtype = np.dtype(
        [
            ("row", "<i4"),
            ("rgb", "u1", (2, 2, *image_shape)),
            ("proprio", "<f4", (2, 11)),
            ("actions", "<f4", (CHUNK, 7)),
        ]
    )
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=8) as workers:
        streams = []
        for name, info in splits:
            target = dest / name
            target.mkdir()
            for shard in range(SHARDS):
                n = len(range(shard, info["count"], SHARDS))
                f = stack.enter_context((target / f"{shard}.npy.gz").open("wb", buffering=1 << 20))
                header = io.BytesIO()
                np.lib.format.write_array_header_1_0(
                    header, dict(descr=dtype.descr, fortran_order=False, shape=(n,))
                )
                f.write(gzip.compress(header.getvalue(), compresslevel=1, mtime=0))
                streams.append(f)
        source, current = None, None
        try:
            for group in range(0, len(bounds) - 1, 48):
                stop = min(group + 48, len(bounds) - 1)
                start = bounds[group]
                block = np.empty(bounds[stop] - start, dtype=dtype)
                for left, right in zip(bounds[group:stop], bounds[group + 1 : stop + 1]):
                    q = requests[left, 0]
                    frames = requests[left:right, 1]
                    part = block[left - start : right - start]
                    part["row"] = requests[left:right, 2]
                    path = dataset.paths[q]
                    if path != current:
                        if source is not None:
                            source.close()
                        source = h5py.File(path, "r")
                        current = path
                    obs = source[f"data/{dataset.demos[q]}/obs"]
                    history = np.column_stack((np.maximum(frames - 1, 0), frames))
                    for camera, key in enumerate(manifest["recipe"]["cameras"]):
                        images = upright_pair(obs[key][:], bank.rows[q]["convention"])
                        part["rgb"][:, :, camera] = images[history]
                    part["proprio"] = dataset.states[q][history]
                    steps = np.minimum(frames[:, None] + np.arange(CHUNK), dataset.length[q] - 1)
                    part["actions"] = dataset.actions[q][steps]
                # Store the second image as a lossless uint8 difference to reduce I/O.
                block["rgb"][:, 1] -= block["rgb"][:, 0]
                file_ids = requests[start : bounds[stop], 3]
                order = np.argsort(file_ids, kind="stable")
                cuts = np.r_[0, np.flatnonzero(np.diff(file_ids[order])) + 1, len(order)]

                def emit(pair):
                    i, j = pair
                    write_block(streams[file_ids[order[i]]], block[order[i:j]])

                list(workers.map(emit, zip(cuts[:-1], cuts[1:])))
                if group % 960 == 0:
                    print("Packed query episodes", stop, "/", len(bounds) - 1, flush=True)
        finally:
            if source is not None:
                source.close()
    write(
        dest / "index.json",
        dict(
            manifest_sha256=sha(folder / "manifest.json"),
            stats={k: v.tolist() for k, v in dataset.stats.items()},
        ),
    )


class EpochChunkBatches:
    def __init__(self, bank, settings, world, rank, *, batch_size, root=CACHE):
        self.folder, self.plan = ensure_plan(bank, settings, root)
        self.manifest_path = self.folder / "manifest.json"
        packed = pack(self.folder, self.plan, bank)
        self.stats = {k: torch.tensor(v, dtype=torch.float32) for k, v in packed["stats"].items()}
        self.device, self.rank, self.world, self.batch_size = bank.device, rank, world, batch_size
        if world not in (1, 2, 4) or settings["global_batch"] % world:
            raise ValueError("Expected 1, 2 or 4 ranks and full global batches")
        self.train = np.arange(self.plan["splits"]["epoch_001"]["count"])
        self.val = len(self.train) + np.arange(self.plan["splits"]["val"]["count"])
        self.val_buffers = self.load_split("val")
        self.train_buffers = None

    def load_split(self, name):
        keys = read_keys(self.folder, self.plan["splits"][name])
        local = keys[self.rank :: self.world]
        buffers = [torch.as_tensor(local[:, 0].astype(np.int64), device=self.device)]
        for shard in range(self.rank, SHARDS, self.world):
            with gzip.open(self.folder / "packed" / name / f"{shard}.npy.gz", "rb") as f:
                rows = np.load(f, allow_pickle=False)
                if f.read(1):
                    raise ValueError("Unexpected trailing data in window shard")
            order = np.argsort(rows["row"])
            expected = np.arange(shard, len(keys), SHARDS)
            if not np.array_equal(rows["row"][order], expected):
                raise ValueError(f"Incomplete {name} shard {shard}")
            rows["rgb"][:, 1] += rows["rgb"][:, 0]
            for k, field in enumerate(("rgb", "proprio", "actions"), 1):
                arr = rows[field]
                if len(buffers) == k:
                    typ = torch.uint8 if field == "rgb" else torch.float32
                    buffers.append(
                        torch.empty(
                            (len(local), *arr.shape[1:]), dtype=typ, pin_memory=self.device.type == "cuda"
                        )
                    )
                buffers[k].numpy()[rows["row"] // self.world] = arr
        return buffers

    def train_keys(self, epoch):
        self.train_buffers = None
        self.train_buffers = self.load_split(f"epoch_{epoch:03d}")
        return self.train

    def batches(self, keys):
        if not len(keys):
            return
        first = int(keys[0])
        if first % self.world != self.rank or np.any(np.diff(keys) != self.world):
            raise ValueError("Invalid rank-local window order")
        if first >= len(self.train):
            buffers, first = self.val_buffers, first - len(self.train)
        else:
            buffers = self.train_buffers
        start = first // self.world
        end = start + len(keys)
        for i in range(start, end, self.batch_size):
            yield tuple(
                x[i : min(i + self.batch_size, end)].to(self.device, non_blocking=True) for x in buffers
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    bank = EpisodeIndex()
    bank.load_partners(OUT, train_self_pairs=True)
    folder, manifest = ensure_plan(bank, read(args.config))
    print(folder / "manifest.json", manifest["unique_train_starts"], "unique starts", flush=True)
    if not args.plan_only:
        pack(folder, manifest, bank)


if __name__ == "__main__":
    main()
