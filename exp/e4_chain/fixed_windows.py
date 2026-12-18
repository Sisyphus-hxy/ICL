"""Build the BPP query windows once and serve contiguous batches from rank-local RAM."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from e2.common import read, sha, write
from .archives import OUT
from .cache import SPATIAL_ROOT
from .data import EpisodeIndex
from .live_data import QueryWindows
from .live_model import CHUNK, HISTORY
from .simplified_data import ShuffledStarts, draw_train_keys

CACHE = SPATIAL_ROOT / "query_windows/bpp"
CONFIG = Path(__file__).with_name("simplified_chunk16_clip_bpp_fixed.json")
ARRAYS = {"rgb": np.uint8, "proprio": np.float32, "actions": np.float32}


def sampling_recipe(bank, settings):
    return dict(version=1, index_sha256=list(bank.fingerprint), seed=settings["seed"],
                validation_seed=settings["validation_seed"], global_batch=settings["global_batch"],
                train_self_pairs=True, draw="one_query_per_shuffled_donor_pad_last_batch",
                history=HISTORY, cameras=["agentview_rgb", "eye_in_hand_rgb"],
                observation_stride=1, observation_padding="repeat_first", action_horizon=CHUNK,
                action_start="same_archive_index", action_stride=1, action_padding="repeat_last")


def build_cache(folder, bank, recipe):
    dataset = QueryWindows(bank.rows, bpp_sampling=True)
    try:
        seed = recipe["seed"]
        train = draw_train_keys(bank, ShuffledStarts(dataset.start_count, seed), recipe["global_batch"],
                                np.random.default_rng(seed))
        pairs = np.load(OUT / "val_pairs.npy", allow_pickle=False)
        val = dataset.keys(*pairs.T, np.random.default_rng(recipe["validation_seed"]))
        keys = np.concatenate((train, val))
        splits = {}
        for split, records in (("train", train), ("val", val)):
            windows = []
            for donor, query, frame in records:
                demo, episode = bank.rows[donor], bank.rows[query]
                if demo["fold"] != split or episode["fold"] != split:
                    raise ValueError(f"Episode outside the {split} fold")
                windows.append(dict(demo=demo["id"], query=episode["id"], start_frame=int(frame)))
            path = folder / f"{split}.json"
            write(path, windows)
            splits[split] = dict(count=len(records), file=path.name, sha256=sha(path))

        # Visit neighboring frames/episodes together on disk, scatter to the fixed training order in RAM.
        arrays = {}
        for n, pos in enumerate(np.lexsort((keys[:, 2], keys[:, 1]))):
            _, *values = dataset[keys[pos]]
            if n == 0:
                arrays = {name: np.empty((len(keys), *v.shape), dtype=dtype)
                          for (name, dtype), v in zip(ARRAYS.items(), values, strict=True)}
            for array, value in zip(arrays.values(), values, strict=True):
                if value.dtype != array.dtype or value.shape != array.shape[1:]:
                    raise ValueError(f"Inconsistent query data at {keys[pos]}")
                array[pos] = value
            if (n + 1) % 4000 == 0:
                print(f"Packed {n + 1}/{len(keys)} query windows", flush=True)
        for name, array in arrays.items():
            np.save(folder / f"{name}.npy", array, allow_pickle=False)
        # Check memory-mapped files against the original reader, including first/last
        # sampled archive times and both sides of the train/validation boundary.
        frame = keys[:, 2]
        positions = {0, len(train) - 1, len(train), len(keys) - 1, frame.argmin(),
                     (dataset.length[keys[:, 1]] - frame - 1).argmin()}
        for pos in sorted(positions):
            _, *expected = dataset[keys[pos]]
            for name, value in zip(ARRAYS, expected, strict=True):
                stored = np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                np.testing.assert_array_equal(stored[pos], value)
        write(folder / "manifest.json", dict(recipe=recipe, splits=splits, array_order=["train", "val"],
              arrays={name: dict(shape=list(a.shape), dtype=str(a.dtype)) for name, a in arrays.items()},
              stats={name: t.tolist() for name, t in dataset.stats.items()}))
    finally:
        for handle in dataset.files.values():
            handle.close()


def ensure_cache(bank, settings, root=CACHE):
    recipe = sampling_recipe(bank, settings)
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    parent = root / f"seed{recipe['seed']}"
    parent.mkdir(parents=True, exist_ok=True)
    folder = parent / digest[:16]
    with (parent / (folder.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not folder.exists():
            with TemporaryDirectory(dir=parent) as tmp:
                staging = Path(tmp) / "windows"
                staging.mkdir()
                build_cache(staging, bank, recipe)
                staging.rename(folder)
    manifest = read(folder / "manifest.json")
    if manifest["recipe"] != recipe:
        raise ValueError(f"Sampling recipe mismatch at {folder}")
    return folder, manifest


class FixedChunkBatches:
    def __init__(self, bank, settings, world, rank, *, batch_size, root=CACHE):
        folder, manifest = ensure_cache(bank, settings, root)
        self.manifest_path = folder / "manifest.json"
        self.stats = {k: torch.tensor(v, dtype=torch.float32) for k, v in manifest["stats"].items()}
        self.device = bank.device
        self.world, self.rank, self.batch_size = world, rank, batch_size
        by_id = {r["id"]: i for i, r in enumerate(bank.rows)}
        donors = []
        for split in ("train", "val"):
            info = manifest["splits"][split]
            path = folder / info["file"]
            if sha(path) != info["sha256"]:
                raise ValueError(f"Window list checksum mismatch at {path}")
            records = read(path)
            if len(records) != info["count"]:
                raise ValueError(f"Invalid window count at {path}")
            donors.extend(by_id[r["demo"]] for r in records)
        ntrain = manifest["splits"]["train"]["count"]
        if ntrain % settings["global_batch"] or settings["global_batch"] % world:
            raise ValueError("Window list must contain complete global training batches")
        self.train = np.arange(ntrain)
        self.val = np.arange(ntrain, len(donors))
        self.buffers = [torch.tensor(donors[rank::world], dtype=torch.long, device=self.device)]
        for name, dtype in ARRAYS.items():
            data = np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            if (data.dtype != dtype or len(data) != len(donors)
                    or list(data.shape) != manifest["arrays"][name]["shape"]):
                raise ValueError(f"Invalid {name} array at {folder}")
            shard = data[rank::world]
            buffer = torch.empty(shard.shape, dtype=torch.from_numpy(np.empty(0, dtype)).dtype,
                                 pin_memory=self.device.type == "cuda")
            np.copyto(buffer.numpy(), shard)
            self.buffers.append(buffer)

    def train_keys(self, epoch):
        return self.train

    def batches(self, keys):
        if not len(keys):
            return
        if keys[0] % self.world != self.rank or np.any(np.diff(keys) != self.world):
            raise ValueError("Expected a contiguous slice of the rank's fixed window order")
        first = int(keys[0]) // self.world
        end = first + len(keys)
        for i in range(first, end, self.batch_size):
            yield tuple(x[i:min(i + self.batch_size, end)].to(self.device, non_blocking=True)
                        for x in self.buffers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    settings = read(parser.parse_args().config)
    bank = EpisodeIndex()
    bank.load_partners(OUT, train_self_pairs=True)
    folder, manifest = ensure_cache(bank, settings)
    print(folder / "manifest.json", {k: s["count"] for k, s in manifest["splits"].items()}, flush=True)


if __name__ == "__main__":
    main()
