"""Regression tests for native-time supervision and the joint chunk policy."""

from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from e2.common import read, write
from .live_data import QueryWindows
from .live_model import CHUNK
from .live_rollout import chunk_observations, execute_chunks
from .simplified_data import ShuffledStarts
from .simplified_model import BPP_CLIP_EXPERIMENT, CLIP_EXPERIMENT, ChunkTransfer, RGBAction
from .simplified_train import optimizer_groups


class NativeChunkTest(unittest.TestCase):
    def test_current_observation_and_future_labels(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'tasks/task'
            folder.mkdir(parents=True)
            frames = 25
            image = np.arange(frames * 2 * 3 * 3, dtype=np.uint8).reshape(frames, 2, 3, 3)
            actions = np.arange(frames * 7, dtype=np.float64).reshape(frames, 7)
            state = np.zeros((frames, 8), np.float32)
            state[:, 0] = np.arange(frames)
            rows = [dict(id=f'task/demo_{i}', task='task', fold='train', frames=frames,
                         convention='opengl') for i in range(2)]
            write(folder / 'index.json', dict(episodes=[dict(demo=f'demo_{i}', action_offset=i) for i in range(2)]))
            with h5py.File(folder / 'episodes.h5', 'w') as packed, h5py.File(root / 'task_demo.hdf5', 'w') as raw:
                for i in range(2):
                    packed[f'demo_{i}/proprio'] = state
                    packed[f'demo_{i}/actions'] = actions
                    raw[f'data/demo_{i}/obs/agentview_rgb'] = image
                    raw[f'data/demo_{i}/obs/eye_in_hand_rgb'] = 255 - image
            with patch('e4_chain.live_data.OUT', root), patch('e4_chain.live_data.RAW', root):
                ds = QueryWindows(rows, current_rgb_osc=True)
                for offset in (0, 1):
                    end = frames - CHUNK - offset
                    for t in (0, 3, end):
                        _, rgb, proprio, target = ds[0, offset, t]
                        np.testing.assert_array_equal(rgb, image[t, ::-1])
                        self.assertEqual(proprio[0], t)
                        self.assertEqual(target.dtype, np.float32)
                        np.testing.assert_array_equal(target, actions[t + offset:t + offset + CHUNK])
                    with self.assertRaises(IndexError):
                        ds[0, offset, end + 1]
                for f in ds.files.values():
                    f.close()
                ds = QueryWindows(rows, bpp_sampling=True)
                for episode in (0, 1):
                    self.assertEqual(ds.start_count[episode], frames)
                    for t in range(frames):
                        _, rgb, proprio, target = ds[0, episode, t]
                        times = [max(0, t - 1), t]
                        np.testing.assert_array_equal(rgb[:, 0], image[times, ::-1])
                        np.testing.assert_array_equal(rgb[:, 1], 255 - image[times, ::-1])
                        np.testing.assert_array_equal(proprio[:, 0], times)
                        np.testing.assert_array_equal(target, actions[np.minimum(t + np.arange(CHUNK), frames - 1)])
                        live = [dict(agentview_image=image[i], robot0_eye_in_hand_image=255 - image[i],
                                     robot0_eef_pos=state[i, :3], robot0_eef_quat=[0., 0., 0., 1.],
                                     robot0_gripper_qpos=state[i, 6:]) for i in range(max(0, t - 1), t + 1)]
                        live_rgb, live_state = chunk_observations(live, BPP_CLIP_EXPERIMENT, 'opengl')
                        np.testing.assert_array_equal(live_rgb[0], rgb)
                        np.testing.assert_array_equal(live_state[0], proprio)
                    with self.assertRaises(IndexError):
                        ds[0, episode, frames]
                for f in ds.files.values():
                    f.close()

    def test_shuffled_starts_across_ranks_epochs_and_restart(self):
        sizes = [9, 5]
        starts = ShuffledStarts(sizes, seed=41)
        before = [starts.take(q) for q in [0, 0, 0, 0]]
        self.assertTrue(set(before[::2]).isdisjoint(before[1::2]))
        restored = ShuffledStarts(sizes, seed=41)
        restored.visits[:] = starts.visits
        after = [starts.take(0) for _ in range(5)]
        self.assertEqual(after, [restored.take(0) for _ in range(5)])
        self.assertEqual(sorted(before + after), list(range(9)))
        self.assertEqual(sorted(starts.take(0) for _ in range(9)), list(range(9)))
        self.assertEqual(sorted(starts.take(1) for _ in range(5)), list(range(5)))

    def test_query_only_backward_and_identity(self):
        torch.manual_seed(41)
        parent = RGBAction()
        model = ChunkTransfer(stage1_weights=parent.state_dict())
        for name, weight in parent.state_dict().items():
            self.assertTrue(torch.equal(model.state_dict()[name], weight), name)
        x = torch.randn(1, 32, 8, 8, 768)
        rgb = torch.randint(256, (1, 128, 128, 3), dtype=torch.uint8)
        state = torch.randn(1, 11)
        target = torch.randn(1, 16, 7)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        demo, query, first_z, delta = model(x, rgb, state)
        self.assertTrue(torch.equal(demo, parent(x)))
        self.assertEqual(query.shape, target.shape)
        self.assertFalse(delta.count_nonzero().item())
        self.assertTrue(torch.equal(query, model.decode_query(first_z)))
        F.mse_loss(query, target).backward()
        self.assertGreater(model.behavior_encoder.frames.weight.grad.norm().item(), 0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        query, z, delta = model.predict(x, rgb, state)
        self.assertFalse(torch.equal(z, first_z))
        self.assertTrue(torch.equal(query, model.decode_query(z + delta)))
        F.mse_loss(query, target).backward()
        for module in (model.observation_encoder.vision[0], model.observation_encoder.robot, model.transfer.project,
                       model.behavior_encoder.frames, model.decoder.head[-1]):
            self.assertGreater(module.weight.grad.norm().item(), 0)

    def test_clip_query_only_gradients_and_lr_groups(self):
        torch.manual_seed(41)
        settings = read(Path(__file__).with_name('simplified_chunk16_clip.json'))
        model = ChunkTransfer(experiment=CLIP_EXPERIMENT)
        groups = optimizer_groups(model, settings['stage2']['peak_lrs'])
        assigned = [id(p) for g in groups for p in g['params']]
        self.assertCountEqual(assigned, [id(p) for p in model.parameters()])
        vision = model.observation_encoder.vision
        backbone_group = next(g for g in groups if g['name'] == 'vision_backbone')
        self.assertCountEqual([id(p) for p in backbone_group['params']], [id(p) for p in vision.backbone.parameters()])

        x = torch.randn(1, 32, 8, 8, 768)
        rgb = torch.randint(256, (1, 128, 128, 3), dtype=torch.uint8)
        state, target = torch.randn(1, 11), torch.randn(1, CHUNK, 7)
        with torch.no_grad():
            tokens = model.observation_encoder(rgb[:, None, None], state[:, None])
            self.assertEqual(tokens.shape, (1, 17, 96))
        query, z, delta = model.predict(x, rgb, state)
        self.assertEqual(delta.count_nonzero().item(), 0)
        self.assertTrue(torch.equal(query, model.decode_query(z)))
        F.mse_loss(query, target).backward()
        self.assertGreater(model.behavior_encoder.frames.weight.grad.norm().item(), 0)
        torch.optim.SGD(groups, lr=1e-4).step()
        model.zero_grad(set_to_none=True)
        query, _, _ = model.predict(x, rgb, state)
        F.mse_loss(query, target).backward()
        for module in (vision.backbone.patch_embed.proj, vision.backbone.blocks[-1].attn.qkv,
                       vision.projection, model.observation_encoder.robot, model.transfer.project,
                       model.behavior_encoder.frames, model.decoder.head[-1]):
            self.assertGreater(module.weight.grad.norm().item(), 0)

    def test_bpp_clip_uses_both_frames_and_cameras(self):
        torch.manual_seed(41)
        model = ChunkTransfer(experiment=BPP_CLIP_EXPERIMENT)
        z = torch.randn(1, 24, 32)
        rgb = torch.rand(1, 2, 2, 64, 64, 3, requires_grad=True)
        state = torch.randn(1, 2, 11, requires_grad=True)
        with torch.no_grad():
            self.assertEqual(model.observation_encoder(rgb, state).shape, (1, 66, 96))
        with self.assertRaises(ValueError):
            model.predict_from_latent(z, rgb[:, -1, 0], state[:, -1])
        pred, _, delta = model.predict_from_latent(z, rgb, state)
        self.assertEqual(delta.count_nonzero().item(), 0)
        target = torch.randn_like(pred)
        F.mse_loss(pred, target).backward()
        torch.optim.SGD(model.transfer.delta.parameters(), lr=1e-3).step()
        model.zero_grad(set_to_none=True)
        rgb.grad = state.grad = None
        pred, _, _ = model.predict_from_latent(z, rgb, state)
        self.assertEqual(pred.shape, (1, CHUNK, 7))
        F.mse_loss(pred, target).backward()
        self.assertTrue((rgb.grad.abs().sum(dim=(-1, -2, -3)) > 0).all())
        self.assertTrue((state.grad.abs().sum(dim=-1) > 0).all())

    def test_replan_from_latest_observation(self):
        commands = []
        seen = []

        class Env:
            def check_success(self):
                return False

            def step(self, command):
                commands.append(command[0])
                return len(commands), 0, False, {}

        def plan(history):
            seen.append(tuple(history))
            return np.tile(history[-1] * 100 + np.arange(CHUNK)[:, None], (1, 7))

        result = execute_chunks(Env(), deque([0], maxlen=2), plan, 25)
        self.assertEqual(result['replan_steps'], [0, 12, 24])
        self.assertEqual(seen, [(0,), (11, 12), (23, 24)])
        np.testing.assert_array_equal(commands, np.r_[0:12, 1200:1212, 2400])


if __name__ == '__main__':
    unittest.main()
