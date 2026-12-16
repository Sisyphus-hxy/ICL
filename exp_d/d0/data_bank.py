#!/usr/bin/env python3
"""DINOv2-Patch Shard Indexer & Strict S5 Policy Data Bank for D0.

Anti-Leakage & Protocol Guarantees:
  1. Exact 5% S5 splits: 369 episodes on LIBERO-Gen Spatial Combination; 700 episodes on
     LIBERO-Gen Goal Chain.
  2. Hard anti-leakage: all non-S5/non-Val actions are immediately replaced with NaN and
     discarded from memory. Both query episodes AND same-task cross-episode demo donors
     during S5 training come strictly from S5 (97.5% cross-episode / 2.5% self).
  3. Stride-4 cached DINOv2 patches `(2, 256, 768)` in FP16, grouped into strictly
     independent 16-frame chunks (`4` stride-4 frames per chunk, `stride=16` at 20Hz).
  4. Sequential shard reading sorted by `(shard_file, offset)` into anonymous RAM or GPU
     VRAM to prevent Linux page-cache thrashing and random HDD seeks.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.actions import ActionNormalizer

from exp_d.d0 import (
    ACTION_HORIZON,
    CHAIN_CACHE_DIR,
    CHAIN_SUBSET_MANIFEST,
    CHUNK_FRAMES_S4,
    COMBO_CACHE_DIR,
    DEFAULT_SELF_RATIO,
    DINO_DIM,
    DINOV2_CACHE_DIR,
    MODEL_DIM,
    NUM_CAMERAS,
    NUM_PATCHES,
    NUM_SLOTS,
    TEMPORAL_STRIDE,
)


class DINOv2ShardIndex:
    """Indexes completed DINOv2 spatial patch shards from `caches/dinov2_reg_b14_s4_liberogen/`."""

    def __init__(self, cache_dir: Path = DINOV2_CACHE_DIR):
        self.cache_dir = Path(cache_dir)
        manifest_path = self.cache_dir / "episodes_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing DINOv2 manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text())
        self.manifest_episodes: List[Dict[str, Any]] = manifest["episodes"]
        self.manifest_by_id: Dict[int, Dict[str, Any]] = {
            int(e["ep_id"]): e for e in self.manifest_episodes
        }
        self.manifest_by_key: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {
            (e["benchmark"], e["split"], e["task"], e["demo_key"]): e
            for e in self.manifest_episodes
        }

        self.shard_records: Dict[int, Dict[str, Any]] = {}
        self.completed_shards: List[Dict[str, Any]] = []
        for sm_p in sorted((self.cache_dir / "shards").glob("*_meta.json")):
            sm = json.loads(sm_p.read_text())
            if not self._shard_complete(sm):
                continue
            norm_eps: List[Dict[str, Any]] = []
            for rec in sm["episodes"]:
                key = (rec["benchmark"], rec["split"], rec["task"], rec["demo_key"])
                me = self.manifest_by_key[key]
                assert int(me["orig_T"]) == int(rec["orig_T"]) and int(me["length"]) == int(rec["length"]), (
                    f"Shard/manifest length mismatch for {key}"
                )
                rec_norm = dict(rec)
                rec_norm["ep_id"] = int(me["ep_id"])
                self.shard_records[int(me["ep_id"])] = rec_norm
                norm_eps.append(rec_norm)
            sm_norm = dict(sm)
            sm_norm["episodes"] = norm_eps
            self.completed_shards.append(sm_norm)

    def _shard_complete(self, sm: Dict[str, Any]) -> bool:
        p = self.cache_dir / sm["patches_file"]
        if not p.is_file():
            return False
        expected_bytes = int(sm["sampled_frames"]) * NUM_CAMERAS * NUM_PATCHES * DINO_DIM * 2
        return p.stat().st_size >= expected_bytes

    def benchmark_ep_ids(self, benchmark: str, splits: Optional[Sequence[str]] = None) -> List[int]:
        sp_set = set(splits) if splits is not None else None
        return [
            int(e["ep_id"])
            for e in self.manifest_episodes
            if e["benchmark"] == benchmark and (sp_set is None or e["split"] in sp_set)
        ]

    def check_benchmark_ready(self, benchmark: str, splits: Optional[Sequence[str]] = None) -> Tuple[int, int]:
        needed = self.benchmark_ep_ids(benchmark, splits=splits)
        present = sum(1 for eid in needed if eid in self.shard_records)
        return present, len(needed)

    def load_episodes_sequentially(
        self,
        ep_ids: Sequence[int],
        *,
        to_device: Optional[torch.device] = None,
        pin_memory: bool = False,
        label: str = "subset",
    ) -> Tuple[torch.Tensor, Dict[int, Tuple[int, int]]]:
        """Read `ep_ids` strictly sorted by `(shard_file, offset)` into a contiguous FP16 tensor.

        Returns:
            buf: `(total_frames, 2, 256, 768)` float16 tensor on `to_device` (or CPU RAM).
            loc_map: `{ep_id: (local_offset, length)}` into `buf`.
        """
        uniq_ids = sorted(set(int(e) for e in ep_ids))
        missing = [eid for eid in uniq_ids if eid not in self.shard_records]
        if missing:
            raise RuntimeError(
                f"Missing {len(missing)} episodes in completed DINOv2 shards "
                f"(first missing ep_id={missing[0]})"
            )

        ordered = sorted(
            uniq_ids,
            key=lambda eid: (self.shard_records[eid]["shard_file"], int(self.shard_records[eid]["offset"])),
        )
        total_frames = sum(int(self.shard_records[eid]["length"]) for eid in ordered)
        total_gb = total_frames * NUM_CAMERAS * NUM_PATCHES * DINO_DIM * 2 / 1e9
        t0 = time.monotonic()

        if to_device is not None and to_device.type == "cuda":
            buf = torch.empty(
                (total_frames, NUM_CAMERAS, NUM_PATCHES, DINO_DIM),
                dtype=torch.bfloat16,
                device=to_device,
            )
            use_gpu_dst = True
        else:
            buf = torch.empty(
                (total_frames, NUM_CAMERAS, NUM_PATCHES, DINO_DIM),
                dtype=torch.float16,
                pin_memory=bool(pin_memory),
            )
            use_gpu_dst = False

        # Group by shard_file and coalesce adjacent episodes where possible for sequential disk reads
        by_shard: Dict[str, List[int]] = defaultdict(list)
        for eid in ordered:
            by_shard[self.shard_records[eid]["shard_file"]].append(eid)

        loc_map: Dict[int, Tuple[int, int]] = {}
        cur = 0
        for sf, s_eids in by_shard.items():
            mm = np.load(self.cache_dir / sf, mmap_mode="r")
            # Merge contiguous runs (or small gaps <= 64 frames) into large sequential reads
            idx = 0
            n_e = len(s_eids)
            while idx < n_e:
                run_start_eid = s_eids[idx]
                run_off = int(self.shard_records[run_start_eid]["offset"])
                run_end = run_off + int(self.shard_records[run_start_eid]["length"])
                run_eids = [run_start_eid]
                idx += 1
                while idx < n_e:
                    nxt_eid = s_eids[idx]
                    nxt_off = int(self.shard_records[nxt_eid]["offset"])
                    nxt_len = int(self.shard_records[nxt_eid]["length"])
                    # Merge if contiguous and total span <= 2048 frames (~1.6 GB)
                    if nxt_off == run_end and (nxt_off + nxt_len - run_off) <= 2048:
                        run_end = nxt_off + nxt_len
                        run_eids.append(nxt_eid)
                        idx += 1
                    else:
                        break
                span = run_end - run_off
                arr = np.array(mm[run_off:run_end], dtype=np.float16, copy=True)
                t_arr = torch.from_numpy(arr)
                if use_gpu_dst:
                    buf[cur : cur + span].copy_(t_arr, non_blocking=False)
                else:
                    buf[cur : cur + span].copy_(t_arr)
                for reid in run_eids:
                    rlen = int(self.shard_records[reid]["length"])
                    loc_map[reid] = (cur, rlen)
                    cur += rlen
            del mm

        assert cur == total_frames
        dt = max(time.monotonic() - t0, 1e-6)
        dst_name = str(to_device) if use_gpu_dst else ("CPU-pinned" if pin_memory else "CPU-RAM")
        print(
            f"[DINOv2Loader:{label}] Loaded {len(ordered)} eps ({total_frames:,} s4-frames, "
            f"{total_gb:.2f} GB) -> {dst_name} in {dt:.1f}s ({total_gb/dt:.2f} GB/s)",
            flush=True,
        )
        return buf, loc_map


def load_benchmark_metadata_and_actions(benchmark: str) -> Dict[str, Any]:
    """Load exact S5 episode list, val episodes, 20Hz actions (S5+Val ONLY, U95 NaN'd), and ActionNormalizer."""
    assert benchmark in ("combination", "chain")
    if benchmark == "combination":
        episodes = json.loads((COMBO_CACHE_DIR / "episodes.json").read_text())
        s5_meta = json.loads((COMBO_CACHE_DIR / "s5_split.json").read_text())
        s5_local_eps = sorted(int(x) for x in s5_meta["s5_episode_ids"])
        act_offsets = np.load(COMBO_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
        ep_lengths = np.load(COMBO_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int32)
        act_disk = np.load(COMBO_CACHE_DIR / "actions_10d.npy", allow_pickle=False).astype(np.float32)

        # Fit ActionNormalizer strictly on S5 training actions (matches `e30/cache_combination.py`)
        s5_acts = np.concatenate(
            [act_disk[int(act_offsets[e]) : int(act_offsets[e]) + int(ep_lengths[e])] for e in s5_local_eps],
            axis=0,
        )
        action_normalizer = ActionNormalizer.fit_from_train_actions_10d(s5_acts)
        combo_meta = json.loads((COMBO_CACHE_DIR / "meta.json").read_text())
        assert np.allclose(
            action_normalizer.scale.numpy(),
            np.asarray(combo_meta["action_normalizer_scale"], dtype=np.float32),
            atol=1e-4,
        ), "Combination ActionNormalizer scale mismatch vs e30 meta.json!"
        ep_id_base = 0
    else:
        episodes = json.loads((CHAIN_CACHE_DIR / "episodes.json").read_text())
        sub_manifest = json.loads(CHAIN_SUBSET_MANIFEST.read_text())
        s5_local_eps = sorted(int(x) for x in sub_manifest["budgets"]["pct005"]["episode_indices"])
        ao_raw = np.load(CHAIN_CACHE_DIR / "action_offsets.npy", allow_pickle=False).astype(np.int64)
        act_offsets = ao_raw[:-1]
        ep_lengths = (ao_raw[1:] - ao_raw[:-1]).astype(np.int32)
        act_disk = np.load(CHAIN_CACHE_DIR / "actions_10d.npy", allow_pickle=False).astype(np.float32)

        chain_meta = json.loads((CHAIN_CACHE_DIR / "cache_meta.json").read_text())
        action_normalizer = ActionNormalizer(
            scale=torch.tensor(chain_meta["action_normalizer_scale"], dtype=torch.float32),
            offset=torch.tensor(chain_meta["action_normalizer_offset"], dtype=torch.float32),
        )
        # In `episodes_manifest.json`, Chain starts immediately after 7,260 Combination episodes
        ep_id_base = 7260

    train_local_eps = [i for i, e in enumerate(episodes) if e["fold"] == "train"]
    val_local_eps = [i for i, e in enumerate(episodes) if e["fold"] == "val"]
    s5_set = set(s5_local_eps)
    u95_local_eps = [i for i in train_local_eps if i not in s5_set]
    assert s5_set.issubset(set(train_local_eps))
    assert not (set(train_local_eps) & set(val_local_eps))

    # HARD ANTI-LEAKAGE: physically discard U95 GT actions (replace with NaN)
    act_strict = np.full_like(act_disk, np.nan, dtype=np.float32)
    for ep in s5_local_eps:
        off, ln = int(act_offsets[ep]), int(ep_lengths[ep])
        act_strict[off : off + ln] = act_disk[off : off + ln]
    for ep in val_local_eps:
        off, ln = int(act_offsets[ep]), int(ep_lengths[ep])
        act_strict[off : off + ln] = act_disk[off : off + ln]
    del act_disk
    for ep in u95_local_eps[:10]:
        off, ln = int(act_offsets[ep]), int(ep_lengths[ep])
        assert np.isnan(act_strict[off : off + ln]).all(), "U95 actions must be NaN!"

    return {
        "benchmark": benchmark,
        "episodes": episodes,
        "ep_id_base": ep_id_base,
        "s5_local_eps": s5_local_eps,
        "train_local_eps": train_local_eps,
        "u95_local_eps": u95_local_eps,
        "val_local_eps": val_local_eps,
        "act_offsets": act_offsets,
        "ep_lengths": ep_lengths,
        "actions_10d_strict": act_strict,
        "action_normalizer": action_normalizer,
    }


class D0S5PolicyBank:
    """Strict 5% S5 Data Bank supporting both Arm 1 (E2E raw patches) and Arm 2 (frozen pre-cached latents)."""

    def __init__(
        self,
        *,
        benchmark: str,
        device: torch.device,
        cache_dir: Path = DINOV2_CACHE_DIR,
        precomputed_latents_path: Optional[Path] = None,
        train_gpu_resident: bool = True,
        val_ram_resident: bool = True,
        val_max_samples: int = 1024,
        self_ratio: float = DEFAULT_SELF_RATIO,
    ):
        self.benchmark = str(benchmark)
        self.device = device
        self.self_ratio = float(self_ratio)
        self.precomputed_latents_path = Path(precomputed_latents_path) if precomputed_latents_path else None
        self.is_frozen_latent_mode = self.precomputed_latents_path is not None

        t0 = time.monotonic()
        self.shard_index = DINOv2ShardIndex(cache_dir=cache_dir)
        meta = load_benchmark_metadata_and_actions(benchmark)
        self.episodes: List[Dict[str, Any]] = meta["episodes"]
        self.ep_id_base: int = int(meta["ep_id_base"])
        self.s5_local_eps: List[int] = meta["s5_local_eps"]
        self.val_local_eps: List[int] = meta["val_local_eps"]
        self.act_offsets_np: np.ndarray = meta["act_offsets"]
        self.ep_lengths_20hz_np: np.ndarray = meta["ep_lengths"]
        self.actions_10d_gpu = torch.from_numpy(meta["actions_10d_strict"]).to(device)
        self.action_normalizer: ActionNormalizer = meta["action_normalizer"]
        self.num_episodes = len(self.episodes)

        # Verify 1-to-1 alignment between benchmark episodes.json and DINOv2 manifest
        for local_i in self.s5_local_eps + self.val_local_eps:
            gid = self.ep_id_base + local_i
            m_rec = self.shard_index.manifest_by_id[gid]
            o_rec = self.episodes[local_i]
            assert m_rec["benchmark"] == benchmark, f"Benchmark mismatch at local={local_i}"
            assert int(m_rec["orig_T"]) == int(o_rec["frames"]), (
                f"Frame count mismatch at local={local_i}: {m_rec['orig_T']} vs {o_rec['frames']}"
            )
            assert m_rec["source_id"] == o_rec["id"], (
                f"Episode ID mismatch at local={local_i}: {m_rec['source_id']} vs {o_rec['id']}"
            )

        # Build same-task S5 cross-episode donor pools strictly inside S5 (zero U95 task leakage!)
        by_task_s5: Dict[str, List[int]] = defaultdict(list)
        for ep in self.s5_local_eps:
            by_task_s5[self.episodes[ep]["task"]].append(ep)
        self.s5_cross_donors: Dict[int, np.ndarray] = {}
        for eps_t in by_task_s5.values():
            arr = np.asarray(eps_t, dtype=np.int32)
            assert len(arr) >= 2, "Every S5 task must have >= 2 episodes for cross-episode pairing!"
            for ep in eps_t:
                self.s5_cross_donors[ep] = arr[arr != ep]

        # Collect valid stride-4 training starts on S5: `k` such that `4*k <= orig_T - 2`
        tr_ep_l, tr_k_l = [], []
        for ep in self.s5_local_eps:
            T20 = int(self.ep_lengths_20hz_np[ep])
            ks = np.arange(0, max(1, (T20 - 1 + TEMPORAL_STRIDE - 1) // TEMPORAL_STRIDE), dtype=np.int32)
            ks = ks[ks * TEMPORAL_STRIDE < max(1, T20 - 1)]
            if len(ks) == 0:
                ks = np.array([0], dtype=np.int32)
            tr_ep_l.append(np.full(len(ks), ep, dtype=np.int32))
            tr_k_l.append(ks)
        self.s5_train_eps = np.concatenate(tr_ep_l)
        self.s5_train_ks = np.concatenate(tr_k_l)

        # Build deterministic validation starts & cross/wrong pairs (strictly inside val fold)
        val_ep_l, val_k_l = [], []
        for ep in self.val_local_eps:
            T20 = int(self.ep_lengths_20hz_np[ep])
            ks = np.arange(0, max(1, (T20 - 1 + TEMPORAL_STRIDE - 1) // TEMPORAL_STRIDE), dtype=np.int32)
            ks = ks[ks * TEMPORAL_STRIDE < max(1, T20 - 1)]
            if len(ks) == 0:
                ks = np.array([0], dtype=np.int32)
            val_ep_l.append(np.full(len(ks), ep, dtype=np.int32))
            val_k_l.append(ks)
        val_eps_all = np.concatenate(val_ep_l)
        val_ks_all = np.concatenate(val_k_l)

        by_task_val: Dict[str, List[int]] = defaultdict(list)
        for ep in self.val_local_eps:
            by_task_val[self.episodes[ep]["task"]].append(ep)
        val_cross_pool: Dict[int, np.ndarray] = {}
        for eps_t in by_task_val.values():
            if len(eps_t) < 2:
                continue
            arr = np.asarray(eps_t, dtype=np.int32)
            for ep in eps_t:
                val_cross_pool[ep] = arr[arr != ep]
        val_tasks = sorted(by_task_val.keys())
        task_next = {t: val_tasks[(i + 1) % len(val_tasks)] for i, t in enumerate(val_tasks)}
        vrng = np.random.default_rng(12345)
        n_v = len(val_eps_all)
        val_cross_all = np.full(n_v, -1, dtype=np.int32)
        val_wrong_all = np.full(n_v, -1, dtype=np.int32)
        for i in range(n_v):
            ep = int(val_eps_all[i])
            pool = val_cross_pool.get(ep)
            if pool is not None and len(pool) > 0:
                val_cross_all[i] = int(pool[vrng.integers(0, len(pool))])
            wpool = by_task_val[task_next[self.episodes[ep]["task"]]]
            val_wrong_all[i] = int(wpool[vrng.integers(0, len(wpool))])

        valid_raw = np.flatnonzero(val_cross_all >= 0)
        perm = valid_raw[np.random.default_rng(202630).permutation(len(valid_raw))]
        sel = perm[: min(int(val_max_samples), len(perm))]
        self.val_q_eps = val_eps_all[sel]
        self.val_q_ks = val_ks_all[sel]
        self.val_cross_demos = val_cross_all[sel]
        self.val_wrong_demos = val_wrong_all[sel]
        self.num_val_samples = len(sel)

        # Load S5 train patches sequentially into GPU VRAM (or CPU RAM)
        s5_gids = [self.ep_id_base + ep for ep in self.s5_local_eps]
        self.s5_patches, s5_loc_gid = self.shard_index.load_episodes_sequentially(
            s5_gids,
            to_device=device if train_gpu_resident else None,
            pin_memory=not train_gpu_resident,
            label=f"{benchmark}_s5_train",
        )
        self.s5_loc: Dict[int, Tuple[int, int]] = {
            ep: s5_loc_gid[self.ep_id_base + ep] for ep in self.s5_local_eps
        }

        # Load pre-cached (8, 384) chunk latents for Arm 2 if provided
        self.chunk_latents_gpu: Optional[torch.Tensor] = None
        self.chunk_ep_offsets: Optional[Dict[int, Tuple[int, int]]] = None
        if self.precomputed_latents_path is not None:
            payload = torch.load(self.precomputed_latents_path, map_location="cpu", weights_only=False)
            lat_all = payload["chunk_latents"]  # (N_chunks_total, 8, 384) fp16
            ep_off_map = payload["ep_chunk_spans"]  # {global_ep_id: (offset, num_chunks)}
            # Extract compact GPU tensor for S5 + Val episodes (or keep full benchmark tensor if small)
            needed_local = sorted(set(self.s5_local_eps) | set(self.val_local_eps))
            spans_out: Dict[int, Tuple[int, int]] = {}
            slices = []
            cur_c = 0
            for ep in needed_local:
                gid = self.ep_id_base + ep
                off_c, n_c = ep_off_map[gid]
                slices.append(lat_all[off_c : off_c + n_c])
                spans_out[ep] = (cur_c, int(n_c))
                cur_c += int(n_c)
            self.chunk_latents_gpu = torch.cat(slices, dim=0).to(device=device, dtype=torch.float16).contiguous()
            self.chunk_ep_offsets = spans_out
            print(
                f"[D0S5PolicyBank:{benchmark}] Loaded frozen chunk latents -> GPU "
                f"{tuple(self.chunk_latents_gpu.shape)} ({self.chunk_latents_gpu.nbytes/1e6:.1f} MB)",
                flush=True,
            )

        # Load validation patches sequentially into CPU RAM (fast & zero VRAM)
        self.val_ram_resident = bool(val_ram_resident)
        self.val_patches: Optional[torch.Tensor] = None
        self.val_loc: Dict[int, Tuple[int, int]] = {}
        self.val_obs_only: Optional[torch.Tensor] = None

        if self.is_frozen_latent_mode:
            # In Arm 2, validation prompts come from GPU chunk_latents_gpu -> only need the 2 query frames per val sample!
            self._load_val_obs_only()
        elif self.val_ram_resident:
            val_needed_local = sorted(
                set(self.val_q_eps.tolist())
                | set(self.val_cross_demos.tolist())
                | set(self.val_wrong_demos.tolist())
            )
            val_gids = [self.ep_id_base + ep for ep in val_needed_local]
            self.val_patches, val_loc_gid = self.shard_index.load_episodes_sequentially(
                val_gids,
                to_device=None,
                pin_memory=False,
                label=f"{benchmark}_val_all",
            )
            self.val_loc = {ep: val_loc_gid[self.ep_id_base + ep] for ep in val_needed_local}
        else:
            self._val_mm_cache: Dict[str, np.ndarray] = {}

        self._act_offs = torch.arange(ACTION_HORIZON, device=device, dtype=torch.long)
        print(
            f"[D0S5PolicyBank:{benchmark}] Ready in {time.monotonic()-t0:.1f}s | "
            f"mode={'ARM2_FROZEN_LATENTS' if self.is_frozen_latent_mode else 'ARM1_E2E_PATCHES'} | "
            f"S5={len(self.s5_local_eps)} eps ({len(self.s5_train_eps):,} s4-starts) | "
            f"Val={self.num_val_samples} samples",
            flush=True,
        )

    def _load_val_obs_only(self) -> None:
        """Load ONLY `[max(0, k-1), k]` query frames for the `num_val_samples` val samples (~1.6 GB)."""
        t0 = time.monotonic()
        n = self.num_val_samples
        obs_buf = torch.empty((n, 2, NUM_CAMERAS, NUM_PATCHES, DINO_DIM), dtype=torch.float16)
        # Group val samples by (shard_file, ep_offset) for strictly sequential reads
        order = sorted(
            range(n),
            key=lambda i: (
                self.shard_index.shard_records[self.ep_id_base + int(self.val_q_eps[i])]["shard_file"],
                int(self.shard_index.shard_records[self.ep_id_base + int(self.val_q_eps[i])]["offset"])
                + int(self.val_q_ks[i]),
            ),
        )
        by_shard: Dict[str, List[int]] = defaultdict(list)
        for i in order:
            sf = self.shard_index.shard_records[self.ep_id_base + int(self.val_q_eps[i])]["shard_file"]
            by_shard[sf].append(i)

        for sf, idxs in by_shard.items():
            mm = np.load(self.shard_index.cache_dir / sf, mmap_mode="r")
            for i in idxs:
                gid = self.ep_id_base + int(self.val_q_eps[i])
                rec = self.shard_index.shard_records[gid]
                off = int(rec["offset"])
                k = int(self.val_q_ks[i])
                kp = max(0, k - 1)
                obs_buf[i, 0].copy_(torch.from_numpy(np.array(mm[off + kp], dtype=np.float16, copy=True)))
                obs_buf[i, 1].copy_(torch.from_numpy(np.array(mm[off + k], dtype=np.float16, copy=True)))
            del mm
        self.val_obs_only = obs_buf
        print(
            f"[D0S5PolicyBank:{self.benchmark}] Loaded val query-only obs {tuple(obs_buf.shape)} "
            f"({obs_buf.nbytes/1e9:.2f} GB) in {time.monotonic()-t0:.1f}s",
            flush=True,
        )

    def _gather_actions(self, q_eps: np.ndarray, q_ks: np.ndarray) -> torch.Tensor:
        q_t = q_ks.astype(np.int64) * TEMPORAL_STRIDE
        ep_offs = self.act_offsets_np[q_eps]
        ep_lens = self.ep_lengths_20hz_np[q_eps].astype(np.int64)
        offs_t = torch.from_numpy(ep_offs).to(self.device)
        lens_t = torch.from_numpy(ep_lens).to(self.device)
        t_t = torch.from_numpy(q_t).to(self.device)
        a_steps = torch.minimum(t_t[:, None] + self._act_offs[None, :], (lens_t - 1)[:, None])
        acts = self.actions_10d_gpu[offs_t[:, None] + a_steps].float()
        assert torch.isfinite(acts).all(), "ANTI-LEAKAGE FAIL: NaN U95 action accessed!"
        return acts

    def _gather_obs_from_store(
        self,
        q_eps: np.ndarray,
        q_ks: np.ndarray,
        buf: torch.Tensor,
        loc_map: Dict[int, Tuple[int, int]],
    ) -> torch.Tensor:
        B = len(q_eps)
        idx = np.empty((B, 2), dtype=np.int64)
        for i in range(B):
            off, ln = loc_map[int(q_eps[i])]
            k = int(q_ks[i])
            kp = max(0, k - 1)
            idx[i, 0] = off + min(kp, ln - 1)
            idx[i, 1] = off + min(k, ln - 1)
        idx_t = torch.from_numpy(idx).to(device=buf.device)
        obs = buf[idx_t]
        if obs.device != self.device:
            obs = obs.to(self.device, non_blocking=True)
        return obs

    def _gather_unique_donor_chunks_from_store(
        self,
        donor_eps: np.ndarray,
        buf: torch.Tensor,
        loc_map: Dict[int, Tuple[int, int]],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pack valid chunks of UNIQUE donor episodes in `donor_eps` (eliminating duplicate & pad compute).

        Returns:
            uniq_chunk_patches: `(U_chunks, 4, 2, 256, 768)` fp16 on GPU
            uniq_frame_pad: `(U_chunks, 4)` bool on GPU
            gather_idx: `(B, M_max)` long on GPU (index into `U_chunks`, 0 for padded slots)
            chunk_pad_mask: `(B, M_max)` bool on GPU (True = padded chunk)
        """
        B = len(donor_eps)
        uniq_eps = sorted(set(int(e) for e in donor_eps.tolist()))
        ep_to_chunk_span: Dict[int, Tuple[int, int]] = {}
        frame_idx_rows: List[np.ndarray] = []
        frame_pad_rows: List[np.ndarray] = []
        cur_c = 0
        for ep in uniq_eps:
            off, ln = loc_map[ep]
            m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
            ep_to_chunk_span[ep] = (cur_c, m)
            cur_c += m
            # Vectorized chunk frame index table for this episode
            base = np.arange(m, dtype=np.int64)[:, None] * CHUNK_FRAMES_S4 + np.arange(
                CHUNK_FRAMES_S4, dtype=np.int64
            )[None, :]
            fpad = base >= ln
            safe = np.minimum(base, ln - 1) + off
            frame_idx_rows.append(safe)
            frame_pad_rows.append(fpad)

        all_fidx = np.concatenate(frame_idx_rows, axis=0)  # (U_chunks, 4)
        all_fpad = np.concatenate(frame_pad_rows, axis=0)  # (U_chunks, 4)

        fidx_t = torch.from_numpy(all_fidx).to(device=buf.device)
        uniq_fpad_t = torch.from_numpy(all_fpad).to(device=self.device, non_blocking=True)

        lens = [ep_to_chunk_span[int(ep)][1] for ep in donor_eps]
        M_max = max(lens)
        gather_idx = np.zeros((B, M_max), dtype=np.int64)
        chunk_pad = np.ones((B, M_max), dtype=bool)
        for i, ep in enumerate(donor_eps):
            c0, m = ep_to_chunk_span[int(ep)]
            gather_idx[i, :m] = np.arange(c0, c0 + m, dtype=np.int64)
            chunk_pad[i, :m] = False

        return (
            fidx_t,
            uniq_fpad_t,
            torch.from_numpy(gather_idx).to(self.device, non_blocking=True),
            torch.from_numpy(chunk_pad).to(self.device, non_blocking=True),
        )

    def _gather_frozen_prompt_latents(
        self, donor_eps: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.chunk_latents_gpu is not None and self.chunk_ep_offsets is not None
        B = len(donor_eps)
        spans = [self.chunk_ep_offsets[int(ep)] for ep in donor_eps]
        M_max = max(s[1] for s in spans)
        idx_mat = np.zeros((B, M_max), dtype=np.int64)
        pad_mat = np.ones((B, M_max), dtype=bool)
        for i, (c0, m) in enumerate(spans):
            idx_mat[i, :m] = np.arange(c0, c0 + m, dtype=np.int64)
            pad_mat[i, :m] = False
        idx_t = torch.from_numpy(idx_mat).to(self.device, non_blocking=True)
        pad_t = torch.from_numpy(pad_mat).to(self.device, non_blocking=True)
        p_mem = self.chunk_latents_gpu[idx_t].masked_fill(pad_t[:, :, None, None], 0.0)
        return p_mem, pad_t

    def sample_s5_batch(self, batch_size: int, rng: np.random.Generator) -> Dict[str, Any]:
        """Sample a strictly S5 training batch (97.5% cross-episode same-task inside S5, 2.5% self)."""
        idx = rng.integers(0, len(self.s5_train_eps), size=batch_size)
        q_eps = self.s5_train_eps[idx]
        q_ks = self.s5_train_ks[idx]

        donor_eps = np.empty(batch_size, dtype=np.int32)
        is_self = rng.random(batch_size) < self.self_ratio
        for i in range(batch_size):
            q = int(q_eps[i])
            if is_self[i]:
                donor_eps[i] = q
            else:
                pool = self.s5_cross_donors[q]
                donor_eps[i] = int(pool[rng.integers(0, len(pool))])

        obs_patches = self._gather_obs_from_store(q_eps, q_ks, self.s5_patches, self.s5_loc)
        actions_10d = self._gather_actions(q_eps, q_ks)

        if self.is_frozen_latent_mode:
            p_mem, chunk_pad_mask = self._gather_frozen_prompt_latents(donor_eps)
            return {
                "obs_patches": obs_patches,
                "p_mem": p_mem,
                "chunk_pad_mask": chunk_pad_mask,
                "actions_10d": actions_10d,
            }

        uniq_fidx, uniq_fpad, gather_idx, chunk_pad_mask = self._gather_unique_donor_chunks_from_store(
            donor_eps, self.s5_patches, self.s5_loc
        )
        return {
            "obs_patches": obs_patches,
            "patch_store": self.s5_patches,
            "uniq_frame_idx": uniq_fidx,
            "uniq_chunk_frame_pad": uniq_fpad,
            "gather_idx": gather_idx,
            "chunk_pad_mask": chunk_pad_mask,
            "actions_10d": actions_10d,
        }

    def _read_episode_mmap(self, local_ep: int) -> np.ndarray:
        gid = self.ep_id_base + int(local_ep)
        rec = self.shard_index.shard_records[gid]
        sf = rec["shard_file"]
        if sf not in self._val_mm_cache:
            self._val_mm_cache[sf] = np.load(self.shard_index.cache_dir / sf, mmap_mode="r")
        off, ln = int(rec["offset"]), int(rec["length"])
        return np.array(self._val_mm_cache[sf][off : off + ln], dtype=np.float16, copy=True)

    def iter_val_batches(
        self,
        mode: str,
        batch_size: int = 64,
    ) -> Iterator[Dict[str, Any]]:
        """Iterate deterministic validation batches for `mode in ('cross', 'self', 'wrong_demo')`."""
        assert mode in ("cross", "self", "wrong_demo")
        n = self.num_val_samples
        if mode == "cross":
            demos_all = self.val_cross_demos
        elif mode == "self":
            demos_all = self.val_q_eps
        else:
            demos_all = self.val_wrong_demos

        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            q_eps = self.val_q_eps[s:e]
            q_ks = self.val_q_ks[s:e]
            d_eps = demos_all[s:e]
            actions_10d = self._gather_actions(q_eps, q_ks)

            if self.is_frozen_latent_mode:
                assert self.val_obs_only is not None
                obs_patches = self.val_obs_only[s:e].to(self.device, non_blocking=True)
                p_mem, chunk_pad_mask = self._gather_frozen_prompt_latents(d_eps)
                yield {
                    "obs_patches": obs_patches,
                    "p_mem": p_mem,
                    "chunk_pad_mask": chunk_pad_mask,
                    "actions_10d": actions_10d,
                }
            elif self.val_ram_resident:
                assert self.val_patches is not None
                obs_patches = self._gather_obs_from_store(q_eps, q_ks, self.val_patches, self.val_loc)
                uniq_fidx, uniq_fpad, gather_idx, chunk_pad_mask = (
                    self._gather_unique_donor_chunks_from_store(d_eps, self.val_patches, self.val_loc)
                )
                yield {
                    "obs_patches": obs_patches,
                    "patch_store": self.val_patches,
                    "uniq_frame_idx": uniq_fidx,
                    "uniq_chunk_frame_pad": uniq_fpad,
                    "gather_idx": gather_idx,
                    "chunk_pad_mask": chunk_pad_mask,
                    "actions_10d": actions_10d,
                }
            else:
                # Fallback on-demand streaming from mmap (0 GB RAM)
                ep_cache: Dict[int, np.ndarray] = {}
                for ep in set(q_eps.tolist()) | set(d_eps.tolist()):
                    ep_cache[ep] = self._read_episode_mmap(ep)
                B = len(q_eps)
                obs_np = np.empty((B, 2, NUM_CAMERAS, NUM_PATCHES, DINO_DIM), dtype=np.float16)
                for i in range(B):
                    arr = ep_cache[int(q_eps[i])]
                    k = min(int(q_ks[i]), len(arr) - 1)
                    kp = max(0, k - 1)
                    obs_np[i, 0] = arr[kp]
                    obs_np[i, 1] = arr[k]
                obs_patches = torch.from_numpy(obs_np).to(self.device, non_blocking=True)

                # Pack unique donors
                uniq_eps = sorted(set(int(ep) for ep in d_eps.tolist()))
                ep_span: Dict[int, Tuple[int, int]] = {}
                c_list, p_list = [], []
                cur_c = 0
                for ep in uniq_eps:
                    arr = ep_cache[ep]
                    ln = len(arr)
                    m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
                    ep_span[ep] = (cur_c, m)
                    cur_c += m
                    base = np.arange(m)[:, None] * CHUNK_FRAMES_S4 + np.arange(CHUNK_FRAMES_S4)[None, :]
                    fpad = base >= ln
                    safe = np.minimum(base, ln - 1)
                    c_list.append(arr[safe])
                    p_list.append(fpad)
                uniq_patches = torch.from_numpy(np.concatenate(c_list, axis=0)).to(self.device, non_blocking=True)
                uniq_fpad = torch.from_numpy(np.concatenate(p_list, axis=0)).to(self.device, non_blocking=True)
                M_max = max(ep_span[int(ep)][1] for ep in d_eps)
                g_idx = np.zeros((B, M_max), dtype=np.int64)
                c_pad = np.ones((B, M_max), dtype=bool)
                for i, ep in enumerate(d_eps):
                    c0, m = ep_span[int(ep)]
                    g_idx[i, :m] = np.arange(c0, c0 + m, dtype=np.int64)
                    c_pad[i, :m] = False
                yield {
                    "obs_patches": obs_patches,
                    "uniq_chunk_patches": uniq_patches,
                    "uniq_chunk_frame_pad": uniq_fpad,
                    "gather_idx": torch.from_numpy(g_idx).to(self.device, non_blocking=True),
                    "chunk_pad_mask": torch.from_numpy(c_pad).to(self.device, non_blocking=True),
                    "actions_10d": actions_10d,
                }
