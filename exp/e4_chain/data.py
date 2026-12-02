"""Load the Chain-only training index and sample uniformly among valid partners per donor."""

from collections import defaultdict
import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from e2.common import read, sha
from e2.data import world_pose
from contextflow_probe.e0.ocbt_core import PoseTracker
from .archives import OUT
from .cache import bank_file, SHAPE, SIGNATURE, SPATIAL_ROOT


LEGACY_FRAME = {"kind": "episode_first_eef"}


def pose_reference(frame, live_eef):
    if frame == LEGACY_FRAME:
        return live_eef
    if frame["kind"] != "fixed_train_eef":
        raise ValueError(f"Unknown E4 pose frame {frame}")
    ref = np.asarray(frame["reference_xyzw"], dtype=float)
    if ref.shape != (7,) or not np.isfinite(ref).all() or not np.isclose(np.linalg.norm(ref[3:]), 1):
        raise ValueError("Invalid fixed EEF reference")
    return ref


def rebase_pose(relative, origin, reference):
    """Express sampled EEF waypoints in a shared rigid frame (xyzw)."""
    inverse = Rotation.from_quat(reference[3:]).inv()
    rotation = inverse * Rotation.from_quat(origin[3:])
    xyz = rotation.apply(relative[:, :3]) + inverse.apply(origin[:3] - reference[:3])
    quat = (rotation * Rotation.from_quat(relative[:, 3:7])).as_quat()
    if quat[0, np.argmax(np.abs(quat[0]))] < 0:
        quat *= -1
    return np.c_[xyz, quat]


def scene_geometry(slots, names, poses):
    """Pack named reset poses into the fixed body order stored in a checkpoint."""
    geom = np.zeros((len(slots), 8), dtype=np.float32)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate body in geometry")
    for name, pose in zip(names, poses, strict=True):
        q = np.array(pose[3:], dtype=np.float64)
        if q[np.argmax(np.abs(q))] < 0:
            q *= -1
        geom[slots.index(name)] = [*pose[:3], *q, 1]
    if not np.isfinite(geom).all():
        raise ValueError("Invalid reset geometry")
    return geom


class EpisodeIndex:
    """Chain episode identities, folds and eligible partners without loading model inputs."""
    def __init__(self, index_root=OUT):
        self.rows = read(index_root / "episodes.json")
        self.fingerprint = tuple(
            sha(index_root / f)
            for f in (
                "episodes.json",
                "train_pairs.npy",
                "val_pairs.npy",
                "data_summary.json",
            )
        )
        self.ids = {
            fold: np.array([i for i, r in enumerate(self.rows) if r["fold"] == fold])
            for fold in ("train", "val")
        }
        self.partners = {}

    def load_partners(self, index_root, *, train_self_pairs=True):
        for fold in self.ids:
            pairs = np.load(index_root / f"{fold}_pairs.npy")
            if fold == "train" and train_self_pairs:
                # The stored indices describe cross-layout pairs. Add one vote per donor
                # for its own episode, including donors without a cross-layout partner.
                donors = np.array([i for i, row in enumerate(self.rows) if row["fold"] == "train"],
                                  dtype=pairs.dtype)
                pairs = np.concatenate((pairs[pairs[:, 0] != pairs[:, 1]],
                                        np.column_stack((donors, donors))))
            # Stable sorting preserves the stored query order of each donor.
            pairs = pairs[np.argsort(pairs[:, 0], kind="stable")]
            counts = np.bincount(pairs[:, 0], minlength=len(self.rows))
            self.partners[fold] = (np.cumsum(counts) - counts, counts, pairs[:, 1])
            self.ids[fold] = np.flatnonzero(counts)

    def sample_queries(self, ids, fold, rng):
        starts, counts, queries = self.partners[fold]
        return queries[starts[ids] + rng.integers(counts[ids])]


class Bank(EpisodeIndex):
    def __init__(self, stage, device, index_root=OUT, *, train_self_pairs=True, fixed_pose_frame=False):
        super().__init__(index_root)
        groups = defaultdict(list)
        for i, r in enumerate(self.rows):
            groups[r["task"]].append(i)
        infos = {k: read(OUT / "tasks" / k / "index.json") for k in groups}
        self.names = sorted(
            {
                n
                for info in infos.values()
                for ep in info["episodes"]
                for n in ep["names"]
            }
        )
        geom = np.zeros((len(self.rows), len(self.names), 8), np.float32)
        labels = np.empty((len(self.rows), 192, 16), np.float32)
        origins = np.empty((len(self.rows), 7)) if fixed_pose_frame else None
        self.x = (
            None
            if stage == "A"
            else torch.empty(
                (len(self.rows), *SHAPE), dtype=torch.float16, device=device
            )
        )
        for task, ids in groups.items():
            folder = OUT / "tasks" / task
            info = infos[task]
            if self.x is not None:
                m = read(SPATIAL_ROOT / "tasks" / task / "features.json")
                if m["signature"] != SIGNATURE or m["archive_sha"] != info["sha256"]:
                    raise ValueError(f"Stale cache for {task}")
            with h5py.File(folder / "episodes.h5") as f:
                features = []
                for i, ep in zip(ids, info["episodes"], strict=True):
                    demo = ep["demo"]
                    if self.rows[i]["id"] != task + "/" + demo:
                        raise ValueError(f"Episode index mismatch: {task}/{demo}")
                    if self.rows[i]["archive_sha"] != info["sha256"]:
                        raise ValueError(f"Episode index references a different archive: {task}/{demo}")
                    labels[i] = f[demo + "/target"][:]
                    if fixed_pose_frame:
                        origins[i] = f[demo + "/eef_pose"][0]
                    geom[i] = scene_geometry(self.names, ep["names"], ep["initial"])
                    if self.x is not None:
                        path = bank_file(demo, info["sha256"])
                        feature = np.load(path, allow_pickle=False)
                        if feature.shape != SHAPE or feature.dtype != np.float16:
                            raise ValueError(f"Expected FP16 {SHAPE} in {path}, got {feature.shape} {feature.dtype}")
                        features.append(feature)
                if features:
                    self.x[ids] = torch.from_numpy(np.stack(features)).to(device)
        if stage == "C":
            self.load_partners(index_root, train_self_pairs=train_self_pairs)
        if any(not len(ids) for ids in self.ids.values()):
            raise ValueError("Need eligible donors in both train and val folds")
        self.mean = torch.as_tensor(
            labels[[i for i, r in enumerate(self.rows) if r["fold"] == "train"]].mean(
                (0, 1), dtype=np.float64
            ),
            dtype=torch.float32,
            device=device,
        )
        self.std = torch.as_tensor(
            labels[[i for i, r in enumerate(self.rows) if r["fold"] == "train"]]
            .std((0, 1), dtype=np.float64)
            .clip(min=0.01),
            dtype=torch.float32,
            device=device,
        )
        self.mean[3:8], self.std[3:8] = 0, 1
        # Keep the pretrained decoder's train-fold normalization for all channels.
        self.pose_frame = LEGACY_FRAME
        if fixed_pose_frame:
            anchor = min((i for i, row in enumerate(self.rows) if row["fold"] == "train"),
                         key=lambda i: self.rows[i]["id"])
            ref = origins[anchor]
            self.pose_frame = dict(kind="fixed_train_eef", episode=self.rows[anchor]["id"],
                                   reference_xyzw=ref.tolist())
            pose_reference(self.pose_frame, None)
            for i, origin in enumerate(origins):
                labels[i, :, :7] = rebase_pose(labels[i, :, :7], origin, ref)
        self.y = (torch.from_numpy(labels).to(device) - self.mean) / self.std
        self.geometry = torch.from_numpy(geom).to(device)
        self.device = device

    def joint_batch(self, ids, chosen):
        ix, j = torch.as_tensor(np.stack((ids, chosen)), device=self.device)
        return (self.x[ix], self.geometry[ix], self.geometry[j]), (self.y[ix], self.y[j])

    def batch(self, ids, fold, rng):
        return self.batch_with_pair_mask(ids, fold, rng)[0]

    def batch_with_pair_mask(self, ids, fold, rng):
        if self.partners:
            chosen = self.sample_queries(ids, fold, rng)
            ix, j = torch.as_tensor(np.stack((ids, chosen)), device=self.device)
            return (self.y[j], self.x[ix], self.geometry[ix], self.geometry[j]), ix == j
        ix = torch.as_tensor(ids, device=self.device)
        return (self.y[ix], None if self.x is None else self.x[ix]), None


def tracker(prediction, initial):
    """Build the existing E0 pose tracker from a single denormalized decoder output."""
    plan = np.asarray(prediction)
    quat = plan[:, 3:7]
    norm = np.linalg.norm(quat, axis=1, keepdims=True)
    unit = np.tile([0.0, 0.0, 0.0, 1.0], (len(plan), 1))
    unit = np.divide(quat, norm, out=unit, where=norm > 1e-7)
    poses = world_pose(np.c_[plan[:, :3], unit], initial)
    return PoseTracker(poses, np.where(plan[:, 7] > 0, 1.0, -1.0))
