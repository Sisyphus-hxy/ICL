#!/usr/bin/env python3
"""Build DEX2 30 Hz state/action cache, SO(3)-continuous normalization stats,
and frozen DEX1 encoder Demo sequence caches.

STRICT ZERO-LEAKAGE PROTOCOL:
  - Uses exact episode split from `dex/dex1/audit/dex1_episodes.json`
    (train=2472, val=294, test_id=631, test_unseen=400).
  - Normalization statistics (52D raw + 58D SO(3)-continuous state & delta action)
    are computed STRICTLY on `train` split only.
  - Contact compliance labels (`eval_only`) are NEVER fed into model inputs.
  - Frozen DEX1 encoders are evaluated in `.eval()` mode with NO retraining
    and NO extra pretraining loss.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from dex.dex1.models import DEXPretrainModel
from dex.dex2 import (
    ACTION_HORIZON,
    CACHE_DIR,
    CONT_DIM,
    DEMO_MAX_WINDOWS,
    DEMO_WINDOW_STRIDE,
    DEX1_AUDIT_DIR,
    DEX1_CKPT_DIR,
    DEX1_VISUAL_CACHE_DIR,
    HANDSON_DATASET_ROOT,
    WINDOW_LEN,
)


def rotvec_to_rot6d_np(rotvec: np.ndarray) -> np.ndarray:
    """Convert (..., 3) rotation vector to continuous (..., 6) first-2-cols of R."""
    shape = rotvec.shape[:-1]
    mats = Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix()  # (N, 3, 3)
    r6 = np.concatenate([mats[:, :, 0], mats[:, :, 1]], axis=-1)
    return r6.reshape(shape + (6,)).astype(np.float32)


def rot6d_to_rotmat_np(r6: np.ndarray) -> np.ndarray:
    """Gram-Schmidt orthogonalize (..., 6) -> (..., 3, 3) rotation matrix."""
    shape = r6.shape[:-1]
    x = r6.reshape(-1, 6).astype(np.float64)
    a1 = x[:, :3]
    a2 = x[:, 3:6]
    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-8)
    proj = np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = a2 - proj
    b2 = b2 / np.maximum(np.linalg.norm(b2, axis=-1, keepdims=True), 1e-8)
    b3 = np.cross(b1, b2)
    mats = np.stack([b1, b2, b3], axis=-1)
    return mats.reshape(shape + (3, 3))


def state_52_to_cont58_np(state52: np.ndarray) -> np.ndarray:
    """Convert 52D EEF52 state -> 58D SO(3)-continuous state (xyz(3)+rot6d(6)+hand(20))x2."""
    shape = state52.shape[:-1]
    s = state52.reshape(-1, 2, 26)
    r_xyz = s[:, 0, 0:3]
    r_rot6 = rotvec_to_rot6d_np(s[:, 0, 3:6])
    r_hand = s[:, 0, 6:26]
    l_xyz = s[:, 1, 0:3]
    l_rot6 = rotvec_to_rot6d_np(s[:, 1, 3:6])
    l_hand = s[:, 1, 6:26]
    out = np.concatenate([r_xyz, r_rot6, r_hand, l_xyz, l_rot6, l_hand], axis=-1)
    return out.reshape(shape + (CONT_DIM,)).astype(np.float32)


def encode_delta_action_58_np(state52: np.ndarray, actions52: np.ndarray) -> np.ndarray:
    """Encode target action chunk relative to current state `state52` in SO(3)-continuous 58D.

    `state52`:   (..., 52)
    `actions52`: (..., H, 52) or (..., 52)
    Returns:     (..., H, 58) or (..., 58), where identity/hold action == zeros(58).
    """
    single = actions52.ndim == state52.ndim
    if single:
        actions52 = actions52[..., None, :]
    lead = state52.shape[:-1]
    H = actions52.shape[-2]

    s = state52[..., None, :].reshape(-1, 2, 26)  # (N, 2, 26)
    a = actions52.reshape(-1, H, 2, 26)           # (N, H, 2, 26)

    parts = []
    id6 = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    for side in range(2):
        d_xyz = (a[:, :, side, 0:3] - s[:, None, side, 0:3]).astype(np.float32)
        rs = Rotation.from_rotvec(s[:, side, 3:6]).as_matrix()  # (N, 3, 3)
        ra = Rotation.from_rotvec(a[:, :, side, 3:6].reshape(-1, 3)).as_matrix().reshape(-1, H, 3, 3)
        d_mat = np.einsum("nji,nhjk->nhik", rs, ra)  # R_s^T @ R_a
        d_r6 = np.concatenate([d_mat[:, :, :, 0], d_mat[:, :, :, 1]], axis=-1).astype(np.float32) - id6
        d_hand = (a[:, :, side, 6:26] - s[:, None, side, 6:26]).astype(np.float32)
        parts.extend([d_xyz, d_r6, d_hand])
    out = np.concatenate(parts, axis=-1).reshape(lead + (H, CONT_DIM))
    return out[..., 0, :] if single else out


def decode_delta_action_58_to_52_np(state52: np.ndarray, delta58: np.ndarray) -> np.ndarray:
    """Decode predicted 58D relative action back to exact physical world EEF52 commands."""
    single = delta58.ndim == state52.ndim
    if single:
        delta58 = delta58[..., None, :]
    lead = state52.shape[:-1]
    H = delta58.shape[-2]

    s = state52[..., None, :].reshape(-1, 2, 26)
    d = delta58.reshape(-1, H, 2, 29)
    id6 = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    out_sides = []
    for side in range(2):
        a_xyz = s[:, None, side, 0:3] + d[:, :, side, 0:3]
        rs = Rotation.from_rotvec(s[:, side, 3:6]).as_matrix()  # (N, 3, 3)
        d_mat = rot6d_to_rotmat_np(d[:, :, side, 3:9] + id6)     # (N, H, 3, 3)
        a_mat = np.einsum("nij,nhjk->nhik", rs, d_mat)
        a_rv = Rotation.from_matrix(a_mat.reshape(-1, 3, 3)).as_rotvec().reshape(-1, H, 3)
        a_hand = s[:, None, side, 6:26] + d[:, :, side, 9:29]
        out_sides.append(np.concatenate([a_xyz, a_rv, a_hand], axis=-1).astype(np.float32))
    out = np.concatenate(out_sides, axis=-1).reshape(lead + (H, 52))
    return out[..., 0, :] if single else out


def _read_ep_30hz(ep: Dict[str, Any]) -> Tuple[int, np.ndarray, np.ndarray]:
    pq_path = HANDSON_DATASET_ROOT / ep["data_path"]
    tbl = pq.read_table(pq_path, columns=["observation.state", "action"])
    st = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32)
    ac = np.asarray(tbl["action"].to_pylist(), dtype=np.float32)
    assert len(st) == int(ep["frames"]), f"Frame count mismatch for ep {ep['episode_index']}"
    assert np.isfinite(st).all() and np.isfinite(ac).all()
    return int(ep["dex1_ep_id"]), st, ac


def build_30hz_kinematics_cache(force: bool = False) -> None:
    kdir = CACHE_DIR / "kinematics_30hz"
    kdir.mkdir(parents=True, exist_ok=True)
    if (
        not force
        and (kdir / "states_30hz.npy").is_file()
        and (kdir / "actions_30hz.npy").is_file()
        and (kdir / "train_norm_stats_30hz.json").is_file()
    ):
        print("[DEX2-Cache] 30Hz kinematics cache already exists, skipping.", flush=True)
        return

    t0 = time.monotonic()
    episodes = json.loads((DEX1_AUDIT_DIR / "dex1_episodes.json").read_text())
    n_eps = len(episodes)
    lengths = np.array([int(e["frames"]) for e in episodes], dtype=np.int32)
    offsets = np.zeros(n_eps + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    total_frames = int(offsets[-1])

    print(f"[DEX2-Cache] Exporting 30Hz kinematics for {n_eps} episodes ({total_frames:,} frames)...", flush=True)
    states_all = np.empty((total_frames, 52), dtype=np.float32)
    actions_all = np.empty((total_frames, 52), dtype=np.float32)
    ep_splits = np.array(
        [{"train": 0, "val": 1, "test_id": 2, "test_unseen": 3}[e["dex1_split"]] for e in episodes],
        dtype=np.int8,
    )

    with ProcessPoolExecutor(max_workers=16) as ex:
        for dex_id, st, ac in ex.map(_read_ep_30hz, episodes, chunksize=32):
            s = int(offsets[dex_id])
            e = int(offsets[dex_id + 1])
            states_all[s:e] = st
            actions_all[s:e] = ac

    # Compute normalization stats strictly on TRAIN split only (sampled across all train frames @ stride 3)
    rng = np.random.default_rng(20261203)
    tr_eps = [e["dex1_ep_id"] for e in episodes if e["dex1_split"] == "train"]
    st58_samples = []
    da58_samples = []
    for eid in tr_eps:
        s30 = int(offsets[eid])
        L30 = int(lengths[eid])
        # Sample every 3rd frame (10Hz grid) and random chunk offset h in [0, H)
        starts = np.arange(0, max(1, L30 - 1), 3, dtype=np.int64)
        h_off = rng.integers(0, ACTION_HORIZON, size=len(starts))
        tgt_idx = np.minimum(starts + h_off, L30 - 1)
        st_s = states_all[s30 + starts]
        ac_s = actions_all[s30 + tgt_idx]
        st58_samples.append(state_52_to_cont58_np(st_s))
        da58_samples.append(encode_delta_action_58_np(st_s, ac_s))

    st58_tr = np.concatenate(st58_samples, axis=0)
    da58_tr = np.concatenate(da58_samples, axis=0)

    # Also compute contact-compliance proxy stats strictly on train (eval-only, never policy input)
    r_comp = np.linalg.norm(actions_all[np.concatenate([np.arange(offsets[i], offsets[i + 1], 3) for i in tr_eps])][:, 6:26] -
                            states_all[np.concatenate([np.arange(offsets[i], offsets[i + 1], 3) for i in tr_eps])][:, 6:26], axis=-1)
    l_comp = np.linalg.norm(actions_all[np.concatenate([np.arange(offsets[i], offsets[i + 1], 3) for i in tr_eps])][:, 32:52] -
                            states_all[np.concatenate([np.arange(offsets[i], offsets[i + 1], 3) for i in tr_eps])][:, 32:52], axis=-1)
    comp_max = np.maximum(r_comp, l_comp)

    stats = {
        "state58_mean": st58_tr.mean(axis=0).tolist(),
        "state58_std": np.maximum(st58_tr.std(axis=0), 1e-4).tolist(),
        "delta_action58_mean": da58_tr.mean(axis=0).tolist(),
        "delta_action58_std": np.maximum(da58_tr.std(axis=0), 1e-4).tolist(),
        "action_horizon": ACTION_HORIZON,
        "control_hz": 30,
        "train_samples": int(len(st58_tr)),
        "eval_contact_tau_p50": float(np.percentile(comp_max, 50)),
        "eval_contact_tau_p75": float(np.percentile(comp_max, 75)),
    }

    np.save(kdir / "states_30hz.npy", states_all)
    np.save(kdir / "actions_30hz.npy", actions_all)
    np.save(kdir / "ep_offsets_30hz.npy", offsets)
    np.save(kdir / "ep_lengths_30hz.npy", lengths)
    np.save(kdir / "ep_splits.npy", ep_splits)
    (kdir / "train_norm_stats_30hz.json").write_text(json.dumps(stats, indent=2))
    print(f"[DEX2-Cache] Saved 30Hz kinematics in {time.monotonic()-t0:.1f}s ({total_frames:,} frames).", flush=True)


def compute_demo_window_starts(length_10hz: int) -> np.ndarray:
    """Compute window start indices (at 10 Hz) covering the entire Demo video."""
    max_s = max(1, int(length_10hz) - 4)
    starts = np.arange(0, max_s, DEMO_WINDOW_STRIDE, dtype=np.int32)
    if len(starts) > DEMO_MAX_WINDOWS:
        pick = np.linspace(0, len(starts) - 1, DEMO_MAX_WINDOWS, dtype=np.int32)
        starts = np.unique(starts[pick])
    if len(starts) == 0:
        starts = np.zeros(1, dtype=np.int32)
    return starts


@torch.inference_mode()
def build_all_demo_latent_caches(
    encoder_names: List[str],
    device: torch.device,
    *,
    force: bool = False,
    ep_chunk_size: int = 380,
    batch_size: int = 512,
) -> None:
    """Fast GPU-chunked extraction of full-episode Demo latents `(M, 4, 512)` for all encoders."""
    pending = []
    for enc in encoder_names:
        out_dir = CACHE_DIR / "demo_latents" / enc
        out_dir.mkdir(parents=True, exist_ok=True)
        if not force and (out_dir / "meta.json").is_file() and (out_dir / "demo_latents.npy").is_file():
            print(f"[DEX2-DemoCache] {enc} already cached at {out_dir}.", flush=True)
        else:
            pending.append(enc)
    if not pending:
        return

    t0 = time.monotonic()
    ep_offsets_10 = np.load(DEX1_VISUAL_CACHE_DIR / "ep_offsets.npy")
    ep_lengths_10 = np.load(DEX1_VISUAL_CACHE_DIR / "ep_lengths.npy")
    cls_mm = np.load(DEX1_VISUAL_CACHE_DIR / "cls_feats.npy", mmap_mode="r")
    sp_mm = np.load(DEX1_VISUAL_CACHE_DIR / "spatial_feats.npy", mmap_mode="r")
    n_eps = len(ep_lengths_10)

    win_ep_list, win_fr_list = [], []
    ep_win_counts = np.zeros(n_eps, dtype=np.int32)
    for eid in range(n_eps):
        starts = compute_demo_window_starts(int(ep_lengths_10[eid]))
        ep_win_counts[eid] = len(starts)
        win_ep_list.append(np.full(len(starts), eid, dtype=np.int32))
        win_fr_list.append(starts)

    ep_win_offsets = np.zeros(n_eps + 1, dtype=np.int64)
    ep_win_offsets[1:] = np.cumsum(ep_win_counts)
    all_frs = np.concatenate(win_fr_list)
    total_wins = len(all_frs)

    # Load all pending frozen encoders on GPU (~32M params each, ~64MB)
    models: Dict[str, DEXPretrainModel] = {}
    ckpt_map: Dict[str, str] = {}
    lat_outs: Dict[str, np.ndarray] = {}
    for enc in pending:
        if enc == "random_init":
            torch.manual_seed(999)
            m = DEXPretrainModel(variant="xattn_preserve_res").to(device).eval()
            ckpt_used = "random_init_seed999"
        else:
            ckpt_path = DEX1_CKPT_DIR / enc / "seed42" / "last_ema.pt"
            assert ckpt_path.is_file(), f"Missing DEX1 checkpoint: {ckpt_path}"
            pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            m = DEXPretrainModel(variant=pl["config"]["variant"]).to(device).eval()
            m.load_state_dict(pl["model"], strict=True)
            ckpt_used = str(ckpt_path)
        for p in m.parameters():
            p.requires_grad_(False)
        models[enc] = m
        ckpt_map[enc] = ckpt_used
        lat_outs[enc] = np.empty((total_wins, 4, 512), dtype=np.float16)

    print(
        f"[DEX2-DemoCache] Extracting {pending}: {n_eps} eps -> {total_wins:,} windows in GPU chunks...",
        flush=True,
    )
    win_arr = torch.arange(WINDOW_LEN, device=device, dtype=torch.long)[None, :]

    for e0 in range(0, n_eps, ep_chunk_size):
        e1 = min(e0 + ep_chunk_size, n_eps)
        f0 = int(ep_offsets_10[e0])
        f1 = int(ep_offsets_10[e1])
        # Single contiguous copy of chunk frames to GPU (~3.5 GB fp16 max)
        c_cls_gpu = torch.from_numpy(np.array(cls_mm[f0:f1], dtype=np.float16, copy=True)).to(device)
        c_sp_gpu = torch.from_numpy(np.array(sp_mm[f0:f1], dtype=np.float16, copy=True)).to(device)

        w0 = int(ep_win_offsets[e0])
        w1 = int(ep_win_offsets[e1])
        chunk_eps = np.concatenate(win_ep_list[e0:e1]) - e0
        chunk_frs = all_frs[w0:w1]
        loc_offs = torch.from_numpy((ep_offsets_10[e0:e1] - f0).astype(np.int64)).to(device)
        loc_lens = torch.from_numpy(ep_lengths_10[e0:e1].astype(np.int64)).to(device)
        c_ep_t = torch.from_numpy(chunk_eps.astype(np.int64)).to(device)
        c_fr_t = torch.from_numpy(chunk_frs.astype(np.int64)).to(device)

        nw = w1 - w0
        for s in range(0, nw, batch_size):
            e = min(s + batch_size, nw)
            b_ep = c_ep_t[s:e]
            b_fr = c_fr_t[s:e]
            b_len = loc_lens[b_ep]
            b_off = loc_offs[b_ep]
            raw = b_fr[:, None] + win_arr
            pad = raw >= b_len[:, None]
            clamped = torch.minimum(raw, (b_len - 1).clamp_min(0)[:, None])
            g_idx = b_off[:, None] + clamped

            in_cls = c_cls_gpu[g_idx].float().masked_fill(pad[:, :, None, None], 0.0)
            in_sp = c_sp_gpu[g_idx].float().masked_fill(pad[:, :, None, None, None], 0.0)

            for enc, model in models.items():
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    b_t = model.encode(in_cls, in_sp, pad, return_view_summaries=False)
                lat_outs[enc][w0 + s : w0 + e] = b_t.to(dtype=torch.float16).cpu().numpy()

        del c_cls_gpu, c_sp_gpu
        print(f"  chunk eps [{e0}:{e1}]/{n_eps} done ({time.monotonic()-t0:.1f}s)", flush=True)

    wall = round(time.monotonic() - t0, 2)
    for enc in pending:
        out_dir = CACHE_DIR / "demo_latents" / enc
        np.save(out_dir / "demo_latents.npy", lat_outs[enc])
        np.save(out_dir / "ep_win_offsets.npy", ep_win_offsets)
        np.save(out_dir / "ep_win_counts.npy", ep_win_counts)
        np.save(out_dir / "win_start_frames_10hz.npy", all_frs)
        meta = {
            "encoder_name": enc,
            "checkpoint": ckpt_map[enc],
            "frozen": True,
            "window_len": WINDOW_LEN,
            "window_stride_10hz": DEMO_WINDOW_STRIDE,
            "max_windows_per_ep": DEMO_MAX_WINDOWS,
            "num_episodes": int(n_eps),
            "total_windows": int(total_wins),
            "shape": list(lat_outs[enc].shape),
            "wall_s": wall,
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"[DEX2-DemoCache] Saved {enc}: {lat_outs[enc].shape}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--encoders",
        nargs="+",
        default=["xattn_preserve_res", "xattn_noreuse", "xattn_compact", "random_init"],
    )
    p.add_argument("--force-kin", action="store_true")
    p.add_argument("--force-demo", action="store_true")
    p.add_argument("--skip-demo", action="store_true")
    args = p.parse_args()

    build_30hz_kinematics_cache(force=args.force_kin)
    if not args.skip_demo:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        assert device.type == "cuda", "CUDA required for frozen encoder extraction"
        build_all_demo_latent_caches(args.encoders, device, force=args.force_demo)


if __name__ == "__main__":
    main()
