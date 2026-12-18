from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from e2.common import read, write
from .data import EpisodeIndex
from .epoch_windows import EpochChunkBatches, ensure_plan, pack
from .live_data import QueryWindows


class EpochWindowTest(unittest.TestCase):
    def test_unique_across_epochs_and_ranks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = root / "tasks/test"
            task.mkdir(parents=True)
            lengths = [1, 21, 25, 20, 15, 4, 11]
            rows = [
                dict(
                    id=f"test/demo_{i}",
                    task="test",
                    fold="train" if i < 5 else "val",
                    frames=n,
                    convention="opengl" if i % 2 else "opencv",
                )
                for i, n in enumerate(lengths)
            ]
            write(root / "episodes.json", rows)
            write(root / "data_summary.json", {})
            write(
                task / "index.json",
                dict(episodes=[dict(demo=f"demo_{i}", action_offset=1) for i in range(7)]),
            )
            np.save(root / "train_pairs.npy", [[1, 2], [2, 1], [3, 4], [4, 3]])
            np.save(root / "val_pairs.npy", [[5, 6], [6, 5], [5, 6]])
            with (
                h5py.File(root / "test_demo.hdf5", "w") as raw,
                h5py.File(task / "episodes.h5", "w") as packed,
            ):
                for i, n in enumerate(lengths):
                    d = f"demo_{i}"
                    image = np.random.default_rng(i).integers(0, 256, (n, 3, 4, 3), dtype=np.uint8)
                    raw[f"data/{d}/obs/agentview_rgb"] = image
                    raw[f"data/{d}/obs/eye_in_hand_rgb"] = 255 - image
                    packed[f"{d}/proprio"] = np.tile((np.arange(n) + i)[:, None], (1, 8)).astype("f")
                    packed[f"{d}/actions"] = np.tile((np.arange(n) - i)[:, None], (1, 7)).astype("f")
            bank = EpisodeIndex(root)
            bank.load_partners(root)
            bank.device = torch.device("cpu")
            settings = dict(seed=42, validation_seed=42, global_batch=8, stage2=dict(epochs=3))
            cache = root / "cache"
            with (
                patch("e4_chain.epoch_windows.OUT", root),
                patch("e4_chain.live_data.OUT", root),
                patch("e4_chain.live_data.RAW", root),
            ):
                folder, manifest = ensure_plan(bank, settings, cache)
                self.assertEqual(manifest["unique_train_starts"], 24)
                train = [r for epoch in range(1, 4) for r in read(folder / f"epoch_{epoch:03d}.json")]
                self.assertEqual(len(set((q, t) for d, q, t in train)), 24)
                self.assertEqual(sum(q == 0 for d, q, t in train), 1)
                self.assertTrue(all(rows[d]["fold"] == rows[q]["fold"] == "train" for d, q, t in train))
                reference = QueryWindows(rows, bpp_sampling=True)
                pack(folder, manifest, bank)
                try:
                    with patch("e4_chain.epoch_windows.QueryWindows", side_effect=AssertionError("repacked")):
                        for world in (1, 2, 4):
                            for rank in range(world):
                                loader = EpochChunkBatches(
                                    bank, settings, world, rank, batch_size=2, root=cache
                                )
                                for epoch in (2, 3, 1):
                                    for name, keys in [
                                        (f"epoch_{epoch:03d}", loader.train_keys(epoch)),
                                        ("val", loader.val),
                                    ]:
                                        records = read(folder / f"{name}.json")[rank::world]
                                        actual = [
                                            list(s)
                                            for batch in loader.batches(keys[rank::world])
                                            for s in zip(*batch)
                                        ]
                                        self.assertEqual(len(actual), len(records))
                                        for record, sample in zip(records, actual):
                                            for a, b in zip(reference[record], sample):
                                                np.testing.assert_array_equal(a, b.numpy())
                finally:
                    for handle in reference.files.values():
                        handle.close()
                with self.assertRaisesRegex(ValueError, "more unique"):
                    ensure_plan(bank, dict(settings, stage2=dict(epochs=100)), cache)
