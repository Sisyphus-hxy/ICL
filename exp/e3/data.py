"""Episode-level E2 features and causal native-policy query chunks."""

import csv
from collections import defaultdict
from functools import lru_cache
import h5py
import numpy as np
from PIL import Image

from behavior_transfer.dataset import read_rgb
from e2.common import DATA, OUT as E2, ROOT, read, sha
from e2.data import geometry, difference

OUT = ROOT / "e3/outputs"
POLICIES = ("spatial", "chain", "cf")


def policy_key(eid):
    if eid.startswith("cf/"):
        return "cf"
    return "chain" if "goal_chain" in eid.split("/")[1] else "spatial"


def resized(frames):
    return np.stack(
        [
            np.asarray(Image.fromarray(x).resize((224, 224), Image.Resampling.BILINEAR))
            for x in frames
        ]
    )


class Episodes:
    def __init__(self):
        split = read(E2 / "split.json")
        roles = DATA / "roles"
        assert split["train_role_sha"] == sha(roles / "train_episodes.json")
        assert split["pair_sha"] == sha(roles / "train_pairs.csv")
        self.rows = {
            r["id"]: r
            for r in read(roles / "train_episodes.json")
            + read(roles / "test_donors.json")
        }
        inventory = E2 / "cache/inventory.json"
        assert sha(inventory) == read(E2 / "cache/verified.json")["inventory_sha"]
        self.jobs = read(inventory)["jobs"]
        self.subsets = {s: set(split[s]) for s in ("train", "val")}
        self.pairs = defaultdict(lambda: defaultdict(list))
        with (roles / "train_pairs.csv").open() as f:
            for d, q in csv.reader(f):
                for s, ids in self.subsets.items():
                    if d in ids and q in ids:
                        self.pairs[s, policy_key(d)][d.rsplit("/", 1)[0]].append((d, q))

    def alignment_ids(self, split, key, per_task, seed):
        groups = defaultdict(list)
        for eid in sorted(self.subsets[split]):
            if policy_key(eid) == key:
                groups[eid.rsplit("/", 1)[0]].append(eid)
        rng = np.random.default_rng(seed)
        return [
            str(i)
            for v in groups.values()
            for i in rng.choice(v, min(per_task, len(v)), replace=False)
        ]

    def feature(self, eid):
        return np.load(E2 / "cache" / self.jobs[eid]["path"])

    @lru_cache(maxsize=4096)
    def geom(self, eid):
        with h5py.File(DATA / self.rows[eid]["path"]) as f:
            return geometry(f["body_names"].asstr()[:].tolist(), f["initial_poses"][:])

    def delta(self, d, q):
        return difference(self.geom(d), self.geom(q))

    def chunk(self, eid, rng, horizon):
        row = self.rows[eid]
        assert eid in self.subsets["train"] or eid in self.subsets["val"]
        with h5py.File(DATA / row["path"]) as f:
            end = min(row["frames"], len(f["actions"]) - row["action_offset"])
            t = int(rng.integers(max(1, end - horizon + 1)))
            start = t + row["action_offset"]
            action = f["actions"][start : start + horizon]
            if len(action) < horizon:
                action = np.concatenate(
                    [action, np.repeat(action[-1:], horizon - len(action), axis=0)]
                )
            if policy_key(eid) == "cf":
                cams = [
                    resized(read_rgb(f, row, [t], c))[0] for c in ("agentview", "wrist")
                ]
                return (*cams, f["proprio"][t], eid.split("/")[2], action)
            indices = [max(0, t - 1), t]
            cams = [
                np.stack([f["raw/obs/" + c][i] for i in indices])
                for c in ("agentview_rgb", "eye_in_hand_rgb")
            ]
            return (*cams, np.stack([f["proprio"][i] for i in indices]), action)

    def teacher_demo(self, eid):
        row = self.rows[eid]
        with h5py.File(DATA / row["path"]) as f:
            if policy_key(eid) != "cf":
                link = f.get("raw", getlink=True)
                return link.filename, int(link.path.split("_")[-1])
            n = row["frames"]
            idx = np.linspace(0, n - 1, 8, dtype=int)
            j = np.linspace(0, n - 1, min(128, n), dtype=int)
            j = np.pad(j, (0, 128 - len(j)), mode="edge")
            return dict(
                images_base=resized(read_rgb(f, row, idx, "agentview")),
                images_wrist=resized(read_rgb(f, row, idx, "wrist")),
                states=f["proprio"][:][j],
                actions=f["actions"][:][j],
            )
