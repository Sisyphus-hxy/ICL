"""Native-rate, causal query windows paired with an independent RGB demonstration."""

from collections import OrderedDict
import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset

from e2.common import read
from .archives import OUT, RAW
from .live_model import CHUNK, action10, proprioception


def history_indices(frame):
    return max(0, frame - 1), frame


def upright_pair(images, convention):
    if convention == "opengl":
        return images[..., ::-1, :, :]
    if convention == "opencv":
        return images
    raise ValueError(f"Unknown camera convention {convention}")


class QueryWindows(Dataset):
    """Sampling keys (donor, query, frame) are generated on the training rank."""
    def __init__(self, rows, *, current_rgb_osc=False, bpp_sampling=False):
        if current_rgb_osc and bpp_sampling:
            raise ValueError("Select one query sampling recipe")
        self.rows = rows
        self.current_rgb_osc = current_rgb_osc
        self.bpp_sampling = bpp_sampling
        native_osc = current_rgb_osc or bpp_sampling
        self.files = OrderedDict()
        groups = {}
        for i, row in enumerate(rows):
            groups.setdefault(row['task'], []).append(i)
        self.actions = [None] * len(rows)
        self.states = [None] * len(rows)
        self.paths = [None] * len(rows)
        self.offset = np.empty(len(rows), dtype=np.int64)
        self.demos = [r['id'].rsplit('/', 1)[1] for r in rows]
        for task, indices in groups.items():
            folder = OUT / 'tasks' / task
            meta = read(folder / 'index.json')
            episodes = {ep['demo']: ep for ep in meta['episodes']}
            with h5py.File(folder / 'episodes.h5') as source:
                for i in indices:
                    demo = self.demos[i]
                    item = source[demo]
                    state = item['proprio'][:]
                    self.states[i] = proprioception(state[:, :3], Rotation.from_rotvec(state[:, 3:6]), state[:, 6:])
                    actions = item['actions'][:]
                    self.actions[i] = actions.astype(np.float32, copy=False) if native_osc else action10(actions)
                    self.offset[i] = episodes[demo]['action_offset']
                    self.paths[i] = RAW / (task + '_demo.hdf5')
                    min_frames = 1 if bpp_sampling else CHUNK + self.offset[i]
                    if (self.offset[i] not in (0, 1) or len(state) != len(self.actions[i])
                            or len(state) != rows[i]['frames'] or len(state) < min_frames):
                        raise ValueError(f'Invalid native timing for {task}/{demo}')
        self.length = np.array([len(x) for x in self.actions])
        self.start_count = self.length if bpp_sampling else self.length - self.offset - CHUNK + 1
        training = [i for i, r in enumerate(rows) if r['fold'] == 'train']
        self.stats = {}
        for name, arrays in [('proprio', self.states), ('action', self.actions)]:
            if native_osc and name == 'action':
                continue  # Native OSC uses the Stage 1 checkpoint's normalization.
            values = np.concatenate([arrays[i] for i in training])
            self.stats[name+'_mean'] = torch.from_numpy(values.mean(axis=0, dtype=np.float64).astype('f'))
            self.stats[name+'_std'] = torch.from_numpy(values.std(axis=0, dtype=np.float64).clip(.01).astype('f'))
        if not native_osc:
            self.stats['action_mean'][-1], self.stats['action_std'][-1] = 0, 1

    def keys(self, donors, queries, rng):
        frames = rng.integers(self.start_count[queries])
        return np.column_stack((donors, queries, frames))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        donor, query, frame = map(int, key[:3])
        if not 0 <= frame < self.start_count[query]:
            raise IndexError(f'Incomplete query window at {self.demos[query]} frame {frame}')
        path = self.paths[query]
        if path in self.files:
            self.files.move_to_end(path)
        else:
            if len(self.files) >= 48:
                self.files.popitem(last=False)[1].close()
            self.files[path] = h5py.File(path, "r", rdcc_nbytes=0)
        obs = self.files[path]['data'][self.demos[query]]['obs']
        # BPP indexes actions and observations at the same archive index.
        start = frame if self.bpp_sampling else frame + self.offset[query]
        target = self.actions[query][start:start + CHUNK]
        if self.bpp_sampling and len(target) < CHUNK:
            target = np.concatenate((target, np.repeat(target[-1:], CHUNK - len(target), axis=0)))
        if self.current_rgb_osc:
            rgb = upright_pair(obs['agentview_rgb'][frame], self.rows[query]['convention'])
            return donor, np.ascontiguousarray(rgb), self.states[query][frame], target
        prev, now = history_indices(frame)
        views = np.stack([obs[k][prev:now+1] for k in ('agentview_rgb', 'eye_in_hand_rgb')], axis=1)
        if now == prev:
            views = np.repeat(views, 2, axis=0)
        views = np.ascontiguousarray(upright_pair(views, self.rows[query]['convention']))
        state = self.states[query][[prev, now]]
        if self.bpp_sampling:
            return donor, views, state, target
        batch = (donor, donor == query, views, state, target)
        if len(key) == 4:  # Paired stale-observation control for final validation.
            first = np.stack([obs[k][0] for k in ('agentview_rgb', 'eye_in_hand_rgb')])
            first = upright_pair(first, self.rows[query]['convention'])
            batch += (np.stack([first, first]), self.states[query][[0, 0]])
        return batch


class WindowSampler:
    """The same worker pool serves all epochs, while the main rank owns the index."""
    def __init__(self):
        self.keys = np.empty((0, 3), dtype=np.int64)

    def __iter__(self):
        return iter(self.keys)

    def __len__(self):
        return len(self.keys)
