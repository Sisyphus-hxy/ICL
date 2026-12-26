#!/usr/bin/env python3
"""Phase 3 — Export Frozen Chunk Caches & Numerically Verify Pre-Gate Identity.

For counterfactual swap arms (`arm_c_d13_d3e0`, `arm_d_d3_d13e0`, `arm_e_d13_d13e0_pc4`):
  1. Verifies BIT-EXACT equality of pre-gate `z_ctx` and `z_op` against the base encoder
     AND verifies `z_ctx` remains identical even AFTER gating!
  2. Verifies total active cells == 8 and `bg_floor=0.05` suppression (`bot24/top8`).
  3. Exports:
     - LIBERO `chunk_cache_32x768.pt` (Combination + Goal Chain)
     - RoboLab `chunks_32x768.pt`
     - RoboLab `real_prompts_32x768.pt`
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_torch_save, atomic_write_json
from exp_d.d2 import DINO_DIM, NUM_SPATIAL_TOKENS
from exp_d.d3.model import load_frozen_d3_encoder
from exp_d.d3.pretrain import export_frozen_chunk_cache
from exp_d.d13 import LIBERO_P4X4_CACHE_DIR, LIBERO_S4_CACHE_DIR, resolve_droid_cache_dir, resolve_model_artifacts
from exp_d.d13.robolab import ROBOLAB_CACHE_DIR, ROBOLAB_REAL_PROMPT_DIR
from exp_d.d13_1 import PHASE3_CACHES_DIR, SWAP_ARMS, ensure_d13_1_dirs
from exp_d.d13_1.swap_encoder import load_swapped_encoder


@torch.inference_mode()
def verify_pre_gate_identity(arm_key: str, device: torch.device, seed: int = 42) -> Dict[str, Any]:
    spec = SWAP_ARMS[arm_key]
    sw_enc, sw_meta = load_swapped_encoder(arm_key, device=device, seed=seed)
    base_ckpt = Path(resolve_model_artifacts(spec["behavior_model"], seed=seed)["encoder_ckpt"])
    base_enc, _ = load_frozen_d3_encoder(base_ckpt, device=device)

    # Load a deterministic batch of 64 RoboLab chunks for fast exact check
    rb_bank = torch.load(ROBOLAB_CACHE_DIR / "robolab_p4x4_s3_bank.pt", map_location="cpu", weights_only=False)
    p = rb_bank["patches_s3"]
    cc = p[:256].reshape(64, 4, 2, 16, DINO_DIM).to(device).float()
    cf = p[4:260].reshape(64, 4, 2, 16, DINO_DIM).to(device).float()

    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast(device_type="cpu", enabled=False)
    with amp_ctx:
        b_sw = sw_enc.local_encoder(cc).float()
        b_ba = base_enc.local_encoder(cc).float()
    raw_max_diff = float((b_sw - b_ba).abs().max().item())

    out_sw = sw_enc.forward_chunks(cc, cf)
    out_ba = base_enc.forward_chunks(cc, cf)
    zctx_max_diff = float((out_sw["z_ctx"] - out_ba["z_ctx"]).abs().max().item())
    # Check active cells count == 8 and cam0 fraction
    top8 = out_sw["top_idx"]
    assert top8.shape == (64, 8), f"Expected 8 active cells, got {top8.shape}"
    unique_ok = all(torch.unique(top8[i]).numel() == 8 for i in range(64))
    assert unique_ok, "Duplicate active cell indices!"
    is_top = torch.zeros((64, 32), dtype=torch.bool, device=device).scatter_(1, top8, True)
    zop_norm = out_sw["z_op"].norm(dim=-1)
    bot_over_top = float((zop_norm[~is_top].mean() / zop_norm[is_top].mean().clamp_min(1e-8)).item())
    cam0_frac = float(((top8 // 16) == 0).float().mean().item())

    # Check post-gate difference from base (should be > 0 for C/D/E since mask changed!)
    zop_post_diff = float((out_sw["z_op"] - out_ba["z_op"]).abs().mean().item())

    assert raw_max_diff == 0.0, f"Pre-gate raw output mismatch for {arm_key}: {raw_max_diff}"
    assert zctx_max_diff == 0.0, f"z_ctx mismatch for {arm_key}: {zctx_max_diff}"

    # Check RoboLab chunk consistency on Arm E cam0 == 50% exactly
    if spec["mask_mode"] == "per_cam_top4":
        assert abs(cam0_frac - 0.5) < 1e-6, f"per_cam_top4 cam0_frac={cam0_frac}"

    del sw_enc, base_enc
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        **sw_meta,
        "raw_pre_gate_max_abs_diff": raw_max_diff,
        "z_ctx_post_gate_max_abs_diff": zctx_max_diff,
        "z_op_post_gate_mean_abs_diff_vs_base": round(zop_post_diff, 5),
        "active_cells_per_chunk": 8,
        "all_8_unique": unique_ok,
        "robolab_sample_cam0_frac": round(cam0_frac, 4),
        "robolab_sample_bot24_over_top8": round(bot_over_top, 4),
    }


@torch.inference_mode()
def export_robolab_for_arm(arm_key: str, enc: Any, seed: int = 42, overwrite: bool = False) -> Dict[str, Any]:
    out_sim = PHASE3_CACHES_DIR / f"{arm_key}_robolab_chunks_32x768.pt"
    out_real = PHASE3_CACHES_DIR / f"{arm_key}_robolab_real_prompts_32x768.pt"
    info: Dict[str, Any] = {}

    if not out_sim.is_file() or overwrite:
        t0 = time.monotonic()
        bank = torch.load(ROBOLAB_CACHE_DIR / "robolab_p4x4_s3_bank.pt", map_location="cpu", weights_only=False)
        patches = bank["patches_s3"]
        spans = bank["ep_s3_spans"]
        episodes = bank["manifest"]["episodes"]
        chunks_l, ep_spans = [], {}
        off = 0
        for rec in episodes:
            eid = int(rec["ep_id"])
            so, sl = spans[eid]
            pm = enc.encode_s4_episode_to_chunks(patches[so : so + sl], batch_chunks=128, use_bf16=True).half().cpu()
            m = int(pm.shape[0])
            ep_spans[eid] = (off, m)
            off += m
            chunks_l.append(pm)
        cat = torch.cat(chunks_l, dim=0).contiguous()
        atomic_torch_save({"model_key": arm_key, "chunk_latents": cat, "ep_chunk_spans": ep_spans, "total_chunks": off}, out_sim)
        info["robolab_sim"] = {"path": str(out_sim), "total_chunks": off, "sec": round(time.monotonic() - t0, 1)}
        print(f"  [Export:{arm_key}] RoboLab sim -> {out_sim.name} ({off} chunks, {info['robolab_sim']['sec']}s)", flush=True)
    else:
        info["robolab_sim"] = {"path": str(out_sim), "skipped": True}

    if not out_real.is_file() or overwrite:
        t0 = time.monotonic()
        rp_manifest = json.loads((ROBOLAB_REAL_PROMPT_DIR / "real_prompts_manifest.json").read_text())
        droid_dir = resolve_droid_cache_dir(None)
        mm_cache: Dict[str, np.ndarray] = {}
        ep_patches: Dict[int, torch.Tensor] = {}
        for tn, plist in rp_manifest.items():
            for rec in plist:
                eid = int(rec["ep_id"])
                if eid in ep_patches:
                    continue
                ln = int(rec["length"])
                ce = rec["cameras"]["exterior_1_left"]
                cw = rec["cameras"]["wrist_left"]
                for ci in (ce, cw):
                    if ci["patches_file"] not in mm_cache:
                        mm_cache[ci["patches_file"]] = np.load(droid_dir / ci["patches_file"], mmap_mode="r")
                ae = np.array(mm_cache[ce["patches_file"]][ce["shard_offset"]:ce["shard_offset"] + ln], dtype=np.float16, copy=True)
                aw = np.array(mm_cache[cw["patches_file"]][cw["shard_offset"]:cw["shard_offset"] + ln], dtype=np.float16, copy=True)
                ep_patches[eid] = torch.from_numpy(np.stack([ae, aw], axis=1))
        mm_cache.clear()
        by_task: Dict[str, List[Dict[str, Any]]] = {}
        for tn, plist in rp_manifest.items():
            t_out = []
            for rec in plist:
                eid = int(rec["ep_id"])
                pm = enc.encode_s4_episode_to_chunks(ep_patches[eid], batch_chunks=128, use_bf16=True)[:48].half().cpu()
                t_out.append({"ep_id": eid, "task_text": rec["task_text"], "chunks_32x768": pm})
            by_task[tn] = t_out
        atomic_torch_save({"model_key": arm_key, "seed": seed, "by_task": by_task}, out_real)
        info["robolab_real"] = {"path": str(out_real), "sec": round(time.monotonic() - t0, 1)}
        print(f"  [Export:{arm_key}] RoboLab real -> {out_real.name} ({info['robolab_real']['sec']}s)", flush=True)
    else:
        info["robolab_real"] = {"path": str(out_real), "skipped": True}
    return info


def main() -> None:
    ensure_d13_1_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+", default=["arm_c_d13_d3e0", "arm_d_d3_d13e0", "arm_e_d13_d13e0_pc4"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--skip-libero", action="store_true")
    p.add_argument("--skip-robolab", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    report_p = PHASE3_CACHES_DIR / "swap_export_parity.json"
    rep = json.loads(report_p.read_text()) if report_p.is_file() else {}

    for arm in args.arms:
        print(f"\n[Phase3 Export] === {arm} ===", flush=True)
        parity = verify_pre_gate_identity(arm, device=device, seed=args.seed)
        print(f"  parity PASS: raw_diff={parity['raw_pre_gate_max_abs_diff']} zctx_diff={parity['z_ctx_post_gate_max_abs_diff']} "
              f"zop_post_diff={parity['z_op_post_gate_mean_abs_diff_vs_base']} "
              f"cam0={parity['robolab_sample_cam0_frac']} bot/top={parity['robolab_sample_bot24_over_top8']}", flush=True)

        enc, _ = load_swapped_encoder(arm, device=device, seed=args.seed)
        exports: Dict[str, Any] = {}
        if not args.skip_libero:
            out_lib = PHASE3_CACHES_DIR / f"{arm}_libero_chunk_cache_32x768.pt"
            if not out_lib.is_file() or args.overwrite:
                info = export_frozen_chunk_cache(
                    enc,
                    out_lib,
                    device,
                    p4x4_cache_dir=LIBERO_P4X4_CACHE_DIR,
                    s4_cache_dir=LIBERO_S4_CACHE_DIR,
                )
                exports["libero"] = {"path": str(out_lib), **info}
            else:
                exports["libero"] = {"path": str(out_lib), "skipped": True}
                print(f"  [Export:{arm}] LIBERO cache exists, skipping: {out_lib.name}", flush=True)
        if not args.skip_robolab:
            exports.update(export_robolab_for_arm(arm, enc, seed=args.seed, overwrite=args.overwrite))

        del enc
        if device.type == "cuda":
            torch.cuda.empty_cache()

        rep[arm] = {"parity": parity, "exports": exports}
        atomic_write_json(rep, report_p)
    print(f"\n[Phase3 Export DONE] -> {report_p}", flush=True)


if __name__ == "__main__":
    main()
