"""Fixed BPP windows keep identical pairs, pixels and action labels across epochs and ranks."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from e2.common import read, write
from .data import EpisodeIndex
from .fixed_windows import FixedChunkBatches, ensure_cache
from .live_data import QueryWindows


class FixedWindowTest(unittest.TestCase):
    def test_cache_shards_and_reuse(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "tasks/test"
            folder.mkdir(parents=True)
            frames = 5
            write(root / "episodes.json", [
                dict(id=f"test/demo_{i}", task="test", fold="train" if i < 3 else "val",
                     convention="opengl", frames=frames) for i in range(6)])
            write(root / "data_summary.json", dict(tasks=1))
            np.save(root / "train_pairs.npy", [[0, 1], [1, 0]])
            np.save(root / "val_pairs.npy", [[3, 4], [4, 5], [5, 4]])
            bank = EpisodeIndex(root)
            bank.device = torch.device("cpu")
            bank.load_partners(root)
            write(folder / "index.json", dict(episodes=[dict(demo=f"demo_{i}", action_offset=i % 2)
                                                       for i in range(6)]))
            with h5py.File(folder / "episodes.h5", "w") as packed, h5py.File(root / "test_demo.hdf5", "w") as raw:
                for i in range(6):
                    times = np.arange(frames) + i * frames
                    state = np.zeros((frames, 8), np.float32)
                    state[:, 0] = times
                    packed[f"demo_{i}/proprio"] = state
                    packed[f"demo_{i}/actions"] = np.tile(times[:, None], (1, 7))
                    image = np.arange(frames * 2 * 3 * 3, dtype=np.uint8).reshape(frames, 2, 3, 3) + i
                    raw[f"data/demo_{i}/obs/agentview_rgb"] = image
                    raw[f"data/demo_{i}/obs/eye_in_hand_rgb"] = 255 - image

            settings = dict(seed=42, validation_seed=42, global_batch=8)
            cache = root / "cache"
            with patch("e4_chain.fixed_windows.OUT", root), patch("e4_chain.live_data.OUT", root), \
                    patch("e4_chain.live_data.RAW", root):
                out, info = ensure_cache(bank, settings, cache)
                records = [r for split in ("train", "val") for r in read(out / info["splits"][split]["file"])]
                source = QueryWindows(bank.rows, bpp_sampling=True)
                ids = {row["id"]: i for i, row in enumerate(bank.rows)}
                expected = [source[ids[r["demo"]], ids[r["query"]], r["start_frame"]] for r in records]
                for f in source.files.values():
                    f.close()
                self.assertEqual(len(records), 11)
                self.assertEqual({r["demo"] for r in records[:8]}, {r["id"] for r in bank.rows[:3]})
                self.assertEqual(info["stats"]["proprio_mean"], source.stats["proprio_mean"].tolist())
                with patch("e4_chain.fixed_windows.QueryWindows", side_effect=AssertionError("HDF5 reopened")):
                    for world in (1, 2, 4):
                        for rank in range(world):
                            obs = FixedChunkBatches(bank, dict(settings, epochs=80), world, rank,
                                                    batch_size=2, root=cache)
                            self.assertEqual(obs.manifest_path.parent, out)
                            np.testing.assert_array_equal(obs.train_keys(1), obs.train_keys(79))
                            for split in (obs.train_keys(1), obs.val):
                                positions = split[rank::world]
                                samples = [sample for batch in obs.batches(positions) for sample in zip(*batch)]
                                self.assertEqual(len(samples), len(positions))
                                for pos, sample in zip(positions, samples):
                                    for item, value in zip(sample, expected[pos]):
                                        np.testing.assert_array_equal(item.numpy(), value)
                for changed in (dict(settings, seed=17), dict(settings, validation_seed=13)):
                    self.assertNotEqual(ensure_cache(bank, changed, cache)[0], out)
                bank.fingerprint = ("index-v2",)
                self.assertNotEqual(ensure_cache(bank, settings, cache)[0], out)
