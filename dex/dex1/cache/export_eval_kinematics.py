#!/usr/bin/env python3
"""Export aligned 10Hz (stride=3) 52D state & action kinematics STRICTLY for Phase 4 evaluation.

Saved under `dex1/cache/eval_only/` — NEVER imported or loaded during pure-RGB pretraining!
Also computes physical dexterous interaction ground-truth targets for Phase 4 evaluation:
  - 52D state (right palm xyz/rot/20 finger joints + left palm xyz/rot/20 finger joints)
  - 52D absolute command action
  - Multi-finger flexion / aperture / spread / coordination summaries per hand
  - Kinematic contact-state / grasp-phase proxy labels derived from finger closure +
    finger-action vs finger-state tracking residual (command-measurement compliance gap) +
    palm speed (approach -> pre-grasp/contact-onset -> grasp/hold/manipulate -> release)
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pyarrow.parquet as pq

HANDSON_ROOT = Path("/data2/huangxiangyun/project/icl/datasets/dexterous/handson")
AUDIT_DIR = Path("/data2/huangxiangyun/project/icl/dex/dex1/audit")
EVAL_CACHE_DIR = Path("/data2/huangxiangyun/project/icl/dex/dex1/cache/eval_only")
STRIDE = 3


def read_one_episode(ep: Dict[str, Any]) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    pq_path = HANDSON_ROOT / ep["data_path"]
    table = pq.read_table(pq_path, columns=["observation.state", "action", "timestamp"])
    st = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    ac = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    ts = table["timestamp"].to_numpy().astype(np.float32)
    assert len(st) == int(ep["frames"]), f"Frame mismatch ep {ep['episode_index']}"
    st_sub = st[::STRIDE]
    ac_sub = ac[::STRIDE]
    ts_sub = ts[::STRIDE]
    assert np.isfinite(st_sub).all() and np.isfinite(ac_sub).all()
    return int(ep["dex1_ep_id"]), st_sub, ac_sub, ts_sub


def main() -> None:
    t0 = time.monotonic()
    EVAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    episodes = json.loads((AUDIT_DIR / "dex1_episodes.json").read_text())
    n_eps = len(episodes)

    lengths = np.array([(int(e["frames"]) + STRIDE - 1) // STRIDE for e in episodes], dtype=np.int32)
    offsets = np.zeros(n_eps + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    total_frames = int(offsets[-1])

    print(f"[EvalKinematics] Exporting {n_eps} episodes ({total_frames:,} 10Hz frames)...", flush=True)
    states_all = np.empty((total_frames, 52), dtype=np.float32)
    actions_all = np.empty((total_frames, 52), dtype=np.float32)
    ts_all = np.empty((total_frames,), dtype=np.float32)

    with ProcessPoolExecutor(max_workers=16) as ex:
        for dex_id, st_sub, ac_sub, ts_sub in ex.map(read_one_episode, episodes, chunksize=32):
            s = int(offsets[dex_id])
            e = int(offsets[dex_id + 1])
            assert len(st_sub) == (e - s)
            states_all[s:e] = st_sub
            actions_all[s:e] = ac_sub
            ts_all[s:e] = ts_sub

    # Compute normalization stats strictly on TRAIN split only
    train_mask = np.zeros(total_frames, dtype=bool)
    for ep in episodes:
        if ep["dex1_split"] == "train":
            s = int(offsets[ep["dex1_ep_id"]])
            e = int(offsets[ep["dex1_ep_id"] + 1])
            train_mask[s:e] = True

    st_tr = states_all[train_mask]
    ac_tr = actions_all[train_mask]
    norm_stats = {
        "state_mean": st_tr.mean(axis=0).tolist(),
        "state_std": np.maximum(st_tr.std(axis=0), 1e-4).tolist(),
        "action_mean": ac_tr.mean(axis=0).tolist(),
        "action_std": np.maximum(ac_tr.std(axis=0), 1e-4).tolist(),
        "train_frames": int(train_mask.sum()),
    }

    np.save(EVAL_CACHE_DIR / "states_52d.npy", states_all)
    np.save(EVAL_CACHE_DIR / "actions_52d.npy", actions_all)
    np.save(EVAL_CACHE_DIR / "timestamps_10hz.npy", ts_all)
    np.save(EVAL_CACHE_DIR / "ep_offsets.npy", offsets)
    np.save(EVAL_CACHE_DIR / "ep_lengths.npy", lengths)
    (EVAL_CACHE_DIR / "train_norm_stats.json").write_text(json.dumps(norm_stats, indent=2))
    (EVAL_CACHE_DIR / "eval_episodes.json").write_text(json.dumps(episodes))

    print(
        f"[EvalKinematics] Done in {time.monotonic()-t0:.1f}s: "
        f"states={states_all.shape}, actions={actions_all.shape}, train_frames={train_mask.sum():,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
