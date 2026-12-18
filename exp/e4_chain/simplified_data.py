"""First query observation aligned with an E4 whole-episode action target."""

from collections import defaultdict

import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.utils.data import DataLoader

from behavior_transfer.dataset import resized_rgb
from e2.common import read, write
from .archives import OUT, RAW
from .audit import verify_chain_data
from .cache import SHAPE, SIGNATURE, SPATIAL_ROOT
from .live_data import QueryWindows, WindowSampler, upright_pair
from .live_model import proprioception
from .simplified_model import BPP_CLIP_EXPERIMENT


class ShuffledStarts:
    """Draw without replacement per query episode across epochs and DDP ranks."""
    def __init__(self, sizes, seed):
        self.sizes = sizes
        self.seed = seed
        self.visits = np.zeros(len(sizes), dtype=np.int64)
        self.permutations = {}

    def take(self, query):
        size = self.sizes[query]
        cycle, pos = divmod(self.visits[query], size)
        cached = self.permutations.get(query)
        if cached is None or cached[0] != cycle:
            rng = np.random.default_rng([self.seed, query, cycle])
            cached = self.permutations[query] = (cycle, rng.permutation(size))
        self.visits[query] += 1
        return cached[1][pos]


def draw_train_keys(bank, starts, global_batch, rng, *, unique=False):
    donors = rng.permutation(bank.ids["train"])
    # Complete the last global batch with donors from this epoch's shuffle.
    donors = np.resize(donors, len(donors) + (-len(donors)) % global_batch)
    queries = bank.sample_queries(donors, "train", rng)
    # Every rank allocates starts on the identical global query list, before sharding.
    offsets, counts, partners = bank.partners["train"]
    frames = np.empty_like(donors)
    for i, (donor, query) in enumerate(zip(donors, queries)):
        if starts.visits[query] >= starts.sizes[query]:
            eligible = partners[offsets[donor]:offsets[donor] + counts[donor]]
            if unique:
                eligible = eligible[starts.visits[eligible] < starts.sizes[eligible]]
                if not len(eligible):
                    # All legal queries of this donor are exhausted. Self-pairs are legal
                    # in this recipe, so a donor with a fresh self start has a valid partner.
                    ids = bank.ids["train"]
                    available = ids[starts.visits[ids] < starts.sizes[ids]]
                    if not len(available):
                        raise ValueError("Requested more unique training starts than the split contains")
                    donor = donors[i] = rng.choice(available)
                    eligible = partners[offsets[donor]:offsets[donor] + counts[donor]]
                    eligible = eligible[starts.visits[eligible] < starts.sizes[eligible]]
            cycles = starts.visits[eligible] // starts.sizes[eligible]
            # Prefer a valid partner with unused starts before repeating a window.
            query = queries[i] = rng.choice(eligible[cycles == cycles.min()])
        frames[i] = starts.take(query)
    return np.column_stack((donors, queries, frames))


class ChunkBatches:
    def __init__(self, bank, settings, world, *, batch_size=None):
        self.bank = bank
        self.seed = settings["seed"]
        self.global_batch = settings["global_batch"]
        if batch_size is None:
            batch_size = self.global_batch // world
        bpp = settings.get('experiment') == BPP_CLIP_EXPERIMENT
        dataset = QueryWindows(bank.rows, current_rgb_osc=not bpp, bpp_sampling=bpp)
        self.starts = ShuffledStarts(dataset.start_count, self.seed)
        self.stats = dataset.stats
        self.sampler = WindowSampler()
        workers = settings["workers_per_rank"]
        self.loader = DataLoader(dataset, batch_size=batch_size, sampler=self.sampler,
                                 num_workers=workers, persistent_workers=workers > 0, pin_memory=True)
        pairs = np.load(OUT / "val_pairs.npy", allow_pickle=False)
        self.val = dataset.keys(*pairs.T, np.random.default_rng(settings["validation_seed"]))

    def train_keys(self, epoch):
        rng = np.random.default_rng([self.seed, epoch])
        return draw_train_keys(self.bank, self.starts, self.global_batch, rng)

    def batches(self, keys):
        self.sampler.keys = keys
        for batch in self.loader:
            yield tuple(x.to(self.bank.device, non_blocking=True) for x in batch)


def verify_bank(bank, run):
    cache = read(SPATIAL_ROOT / "cache_audit.json")
    if (cache["recipe"] != SIGNATURE or tuple(cache["shape"]) != SHAPE
            or cache["rgb_episodes"] != len(bank.rows)):
        raise ValueError("JEPA cache audit does not match the episode bank")
    path = run / "data_audit.json"
    report = read(path) if path.is_file() else {}
    if report.get("index_sha256") != list(bank.fingerprint):
        report = verify_chain_data(verify_files=False)
        report["index_sha256"] = list(bank.fingerprint)
        write(path, report)
    if (report["train_episodes"] != len(bank.ids["train"])
            or report["rgb_episodes"] != len(bank.rows) or report["geometry_slots"] != bank.names):
        raise ValueError("Incomplete Chain training population or incompatible geometry slots")


def reset_observations(bank):
    groups = defaultdict(list)
    for i, row in enumerate(bank.rows):
        groups[row["task"]].append(i)
    rgb = torch.empty((len(bank.rows), 128, 128, 3), dtype=torch.uint8)
    raw_state = np.empty((len(bank.rows), 8), np.float32)
    for task, ids in groups.items():
        with h5py.File(OUT / "tasks" / task / "episodes.h5") as packed, h5py.File(RAW / (task + "_demo.hdf5")) as raw:
            frames = []
            for i in ids:
                row = bank.rows[i]
                demo = row["id"].rsplit("/", 1)[-1]
                image = raw[f"data/{demo}/obs/agentview_rgb"][0]
                frames.append(upright_pair(image, row["convention"]))
                raw_state[i] = packed[f"{demo}/proprio"][0]
            rgb[ids] = resized_rgb(np.stack(frames), 128).permute(0, 2, 3, 1)
    state = proprioception(raw_state[:, :3], Rotation.from_rotvec(raw_state[:, 3:6]), raw_state[:, 6:])
    training = state[bank.ids["train"]]
    mean = torch.tensor(training.mean(0, dtype=np.float64), dtype=torch.float32)
    std = torch.tensor(training.std(0, dtype=np.float64).clip(.01), dtype=torch.float32)
    return rgb.to(bank.device), torch.from_numpy(state).to(bank.device), mean, std
