#!/usr/bin/env python3
"""D13 Section I: Historical Multi-Source Negative-Transfer Audit & LIBERO/DROID Cache Auditor.

1. Documents concrete root causes of historical multi-source / DROID negative transfer
   across E34–E41 and D2–D12 (budget dilution, 83%/17% sampling imbalance, 15fps vs 20fps
   temporal scale mismatch, LIBERO-only Anchor E0 mismatch, and same-trajectory multi-view
   or cross-domain donor pool crowding).
2. Audits actual LIBERO-Gen & DROID 30K DINOv2 4x4 patch caches once prepared:
   - Effective train trajectories (physical & camera-pair counts),
   - Effective 0.80s (1.25 Hz) chunks,
   - Temporal scale alignment (`dt == 0.20s`, `window == 0.80s`),
   - Camera view definitions & feature shapes/dtypes/finiteness/variance spot-checks,
   - Strict train/val/test isolation assertions,
   - Computes exact scaled training budget (`budget.py`) for balanced & proportional sampling.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex

from exp_d.d13 import (
    CHUNK_FRAMES_S4,
    D13_AUDIT_DIR,
    DINO_DIM,
    LIBERO_P4X4_CACHE_DIR,
    LIBERO_RAW_FPS,
    LIBERO_RAW_STRIDE,
    LIBERO_S4_CACHE_DIR,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    PRETRAIN_BATCH_SIZE,
    TARGET_DT_SEC,
    TARGET_WINDOW_SEC,
    ensure_dirs,
    resolve_droid_cache_dir,
)
from exp_d.d13.budget import compute_scaled_budget
from exp_d.d13.data import DroidP4x4Index, _open_array_memmap


def build_historical_multisource_audit() -> Dict[str, Any]:
    """Structured audit of historical DROID / multi-source scaling experiments in this repo."""
    return {
        "summary_verdict": (
            "Historical LIBERO regression under DROID co-training (E37/E38 23.9% vs E41 3DS 27.9–29.4% "
            "on Combination Unseen-10) was NOT inherent proof that real-world video harms simulation; "
            "it was confounded by five concrete mechanism/protocol defects now fixed in D13."
        ),
        "historical_records": [
            {
                "exp": "E34 / E35 (CLIP, 3DS: Chain+Combo+RLBench, zero DROID)",
                "data_mix": "Chain 13,995 + Combo 6,090 + RLBench 1,800 (21,885 eps); balanced 86/86/84 per B=256",
                "steps": 32184,
                "key_result": (
                    "Zero forgetting on Chain (65.4% Def / 62.4% Shf), massive cross-benchmark jump on "
                    "Combo (28.4% -> 38.8% Def, 45.6% Shf) and RLBench (+7.0 pp vel R2). Proves balanced "
                    "multi-source training with adequate steps yields strong positive transfer."
                ),
            },
            {
                "exp": "E37 / E38-B (CLIP, 60K incl. 50K DROID)",
                "data_mix": "DROID 50,000 (83.3%) + Chain 5,714 (9.5%) + Combo 2,486 (4.1%) + RLB 1,800 (3.0%); B=256 = 212/24/12/8",
                "steps": 24000,
                "key_result": (
                    "Within-E38 Reuse beat LAM (+4.6 pp Combo: 19.3% -> 23.9%), but trailed 3DS zero-DROID "
                    "E41 Global-Router (27.9%) by -4.0 pp and E41 Group-Router (29.4%) by -5.5 pp."
                ),
            },
            {
                "exp": "E41 (CLIP, 3DS zero-DROID control)",
                "data_mix": "Chain 5,714 + Combo 2,486 + RLBench 1,800 (10,000 eps); B=256 = 144/64/48",
                "steps": 24000,
                "key_result": (
                    "LIBERO received 208 * 24,000 = 4.99M exposures (5.8x E38-B's 0.864M LIBERO exposures!) "
                    "and 6x larger in-domain LIBERO donor pool; Combo SR jumped +4.0 to +5.5 pp over E38-B."
                ),
            },
            {
                "exp": "E40 (CLIP, DROID Zero-Wrist CVC + CVR)",
                "data_mix": "DROID 50K dual exterior views + 3DS",
                "steps": 24000,
                "key_result": (
                    "Revealed shared-wrist shortcut in E37/E38 DROID L-R retrieval (100% -> 11.5% without wrist) "
                    "and proved cross-view DROID learning removes layout-shift drop (Def 21.2% -> Shf 21.4%)."
                ),
            },
            {
                "exp": "D2 / D3 / D10 / D11 / D12 (DINOv2 4x4, LIBERO-only)",
                "data_mix": "LIBERO Chain 13,995 + Combo 6,090 (20,085 eps); B=256 = 176/80",
                "steps": 16000,
                "key_result": (
                    "16K LIBERO-only gives 4.096M LIBERO exposures. D3-CellReuse achieves s42 44.6% Combo / 52.7% Chain "
                    "(3-seed D12: 40.90 +/- 5.32% Combo, 51.20 +/- 2.60% Chain vs LAM_Base 37.63% / 44.43%). "
                    "D10/D11 showed auxiliary losses on fixed LIBERO data hit a closed-loop plateau."
                ),
            },
        ],
        "five_root_causes_and_d13_fixes": [
            {
                "factor": "1. Insufficient Training Budget & LIBERO Exposure Dilution",
                "historical_issue": (
                    "E37/E38 scaled data 6x (10K -> 60K) while keeping steps fixed at 24K, starving LIBERO to "
                    "36 clips/batch (0.864M total exposures vs 4.99M in E41 and 4.10M in D3)."
                ),
                "d13_fix": (
                    "Compute exact exposure-matched budget scaling: total_steps = ceil(16000 * max(1/p_libero, "
                    "N_droid/(N_libero*p_droid))), synchronously scaling Stage 1, Stage 2, warmup/decay, "
                    "Anchor calibration, and preserving step 16,000 checkpoint to separate data vs compute."
                ),
            },
            {
                "factor": "2. Severe Sampling Imbalance & Cross-Domain Donor Pool Crowding",
                "historical_issue": (
                    "E37/E38 put 82.8% DROID (212/256) in every batch, shrinking LIBERO's in-domain Reuse "
                    "candidate pool to 35 clips and letting DROID dominate batch-level gradients & Metric loss."
                ),
                "d13_fix": (
                    "Balanced multi-source sampling with domain-alternating full B=256 batches (LIBERO batch = "
                    "exact 176 Chain + 80 Combo; DROID batch = 256 distinct physical trajectories). Full B=256 "
                    "(2,048 active cells) in-domain Reuse candidate pool per domain; zero forced sim<->real routing."
                ),
            },
            {
                "factor": "3. Temporal Scale Mismatch (15 FPS vs 20 FPS)",
                "historical_issue": (
                    "E37/E38/E40 used 16 raw frames identically on 20 FPS LIBERO (0.80s) and 15 FPS DROID "
                    "(1.067s, 33.3% longer horizon), forcing shared Encoder dynamics across mismatched time scales."
                ),
                "d13_fix": (
                    "Enforce strict 0.80s window (4 sampled frames @ 5.0 Hz, dt=0.20s, 1.25 Hz chunks) on BOTH "
                    "domains: LIBERO 20 FPS stride=4, DROID 15 FPS stride=3 (or frame_step=3 if stride=1), "
                    "hard-asserted in DroidP4x4Index."
                ),
            },
            {
                "factor": "4. Anchor E0 Domain Shift & Dynamic Target Scale Mismatch",
                "historical_issue": (
                    "A LIBERO-only Anchor E0 is OOD on real-world DROID pixels; and a single pooled target_y_rms "
                    "can let the higher-variance domain dominate Reuse MSE & Anchor gradients."
                ),
                "d13_fix": (
                    "Train shared multi-source Stage-1 LAM from step 0 mixing LIBERO+DROID, freeze multi-source "
                    "Anchor E0 at stage1_steps, and calibrate target_y_rms per domain (monitoring both raw and "
                    "normalized scales plus per-domain encoder gradient ratios)."
                ),
            },
            {
                "factor": "5. Same-Trajectory Multi-View Leakage in DROID",
                "historical_issue": (
                    "DROID has 2 exterior camera pairs (L,W) & (R,W) per physical trajectory sharing the same "
                    "wrist camera; naive view-level ep IDs allow trivial self-matching shortcuts."
                ),
                "d13_fix": (
                    "Assign canonical ep_id = DROID_EP_ID_BASE + physical_ep_id shared across both camera pairs, "
                    "draw 256 distinct physical trajectories per DROID batch, mask ep_query != ep_donor in Router, "
                    "and explicitly audit zero-shared-wrist (L,0 vs R,0) consistency on held-out DROID."
                ),
            },
        ],
    }


def audit_libero_cache(
    p4x4_cache_dir: Path = LIBERO_P4X4_CACHE_DIR,
    s4_cache_dir: Path = LIBERO_S4_CACHE_DIR,
    spot_check_shards: int = 2,
) -> Dict[str, Any]:
    """Audit LIBERO-Gen DINOv2 4x4 patch cache: splits, chunks, temporal scale, leakage & integrity."""
    t0 = time.monotonic()
    splits_out: Dict[str, Dict[str, Any]] = {}
    all_tr, all_va, all_te = set(), set(), set()

    for bm in ("chain", "combination"):
        idx = P4x4ShardIndex(p4x4_cache_dir=p4x4_cache_dir, s4_cache_dir=s4_cache_dir, benchmark=bm)
        bm_sp: Dict[str, Any] = {}
        for sp in ("train", "val", "test"):
            recs = [r for r in idx.records_by_gid.values() if r["split"] == sp]
            valid = [r for r in recs if int(r["length"]) >= CHUNK_FRAMES_S4 + 1]
            gids = {int(r["ep_id"]) for r in recs}
            if sp == "train":
                all_tr |= gids
            elif sp == "val":
                all_va |= gids
            else:
                all_te |= gids
            frames = sum(int(r["length"]) for r in valid)
            chunks = sum(max(1, int(r["length"]) // CHUNK_FRAMES_S4) for r in valid)
            bm_sp[sp] = {
                "num_episodes": len(recs),
                "num_valid_episodes": len(valid),
                "dropped_short": len(recs) - len(valid),
                "total_s4_frames": int(frames),
                "num_chunks_0p8s": int(chunks),
                "mean_s4_frames_per_ep": round(frames / max(len(valid), 1), 2),
                "mean_sec_per_ep": round((frames / max(len(valid), 1)) * TARGET_DT_SEC, 2),
                "disk_gb_fp16": round(frames * NUM_CAMERAS * NUM_PATCHES_4X4 * DINO_DIM * 2 / 1e9, 3),
            }
        splits_out[bm] = bm_sp

    # Spot-check numeric health on a sample of shards
    shard_files = sorted((p4x4_cache_dir / "shards").glob("*_patches.npy"))[:spot_check_shards]
    numeric_checks: List[Dict[str, Any]] = []
    for sf in shard_files:
        mm = np.load(sf, mmap_mode="r")
        sample = np.array(mm[: min(256, len(mm))], dtype=np.float32)
        numeric_checks.append({
            "file": sf.name,
            "shape": list(mm.shape),
            "dtype": str(mm.dtype),
            "all_finite": bool(np.isfinite(sample).all()),
            "mean_l2_norm": round(float(np.linalg.norm(sample, axis=-1).mean()), 4),
            "std_mean": round(float(sample.std()), 4),
        })
        del mm

    tr_chain_ch = splits_out["chain"]["train"]["num_chunks_0p8s"]
    tr_combo_ch = splits_out["combination"]["train"]["num_chunks_0p8s"]
    return {
        "cache_dir": str(p4x4_cache_dir),
        "fps": LIBERO_RAW_FPS,
        "stride": LIBERO_RAW_STRIDE,
        "frame_step": 1,
        "effective_dt_sec": round(LIBERO_RAW_STRIDE / LIBERO_RAW_FPS, 4),
        "effective_window_sec": round(CHUNK_FRAMES_S4 * LIBERO_RAW_STRIDE / LIBERO_RAW_FPS, 4),
        "cameras": ["agentview_rgb", "eye_in_hand_rgb"],
        "train_val_overlap": len(all_tr & all_va),
        "train_test_overlap": len(all_tr & all_te),
        "val_test_overlap": len(all_va & all_te),
        "isolation_pass": (len(all_tr & all_va) == 0 and len(all_tr & all_te) == 0 and len(all_va & all_te) == 0),
        "train_total_episodes": splits_out["chain"]["train"]["num_valid_episodes"] + splits_out["combination"]["train"]["num_valid_episodes"],
        "train_total_chunks_0p8s": tr_chain_ch + tr_combo_ch,
        "train_chain_chunk_frac": round(tr_chain_ch / max(tr_chain_ch + tr_combo_ch, 1), 4),
        "benchmarks": splits_out,
        "numeric_spot_checks": numeric_checks,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def audit_droid_cache(
    droid_cache_dir: Optional[Path] = None,
    spot_check_files: int = 3,
    max_train_phys_eps: Optional[int] = 30_000,
    save_manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Audit DROID 30K DINOv2 4x4 patch cache: trajectories, chunks, temporal alignment & health."""
    t0 = time.monotonic()
    idx = DroidP4x4Index(droid_cache_dir, max_train_phys_eps=max_train_phys_eps)
    info = idx.summary()
    if save_manifest_path is not None:
        idx.save_split_manifest(save_manifest_path)
        info["split_manifest_path"] = str(save_manifest_path)

    # Numeric spot-check (all 3 cameras for per_camera_shards, or first N shard files for 4D)
    seen_files: List[str] = []
    if idx.is_per_camera_shards and idx.records_by_split["train"]:
        r0 = idx.records_by_split["train"][0]
        if r0.cam_files is not None:
            seen_files = list(r0.cam_files)
    if not seen_files:
        for r in idx.records_by_split["train"]:
            if r.patches_file not in seen_files:
                seen_files.append(r.patches_file)
            if len(seen_files) >= spot_check_files:
                break
    checks: List[Dict[str, Any]] = []
    for pf in seen_files:
        mm = _open_array_memmap(idx.cache_dir / pf)
        sample = np.array(mm[: min(256, len(mm))], dtype=np.float32)
        checks.append({
            "file": pf,
            "shape": list(mm.shape),
            "dtype": str(mm.dtype),
            "all_finite": bool(np.isfinite(sample).all()),
            "mean_l2_norm": round(float(np.linalg.norm(sample, axis=-1).mean()), 4),
            "std_mean": round(float(sample.std()), 4),
        })
        del mm

    tr_p = set(idx.phys_groups_by_split["train"].keys())
    va_p = set(idx.phys_groups_by_split["val"].keys())
    te_p = set(idx.phys_groups_by_split["test"].keys())
    info["isolation_pass"] = (len(tr_p & va_p) == 0 and len(tr_p & te_p) == 0 and len(va_p & te_p) == 0)
    info["numeric_spot_checks"] = checks
    info["elapsed_sec"] = round(time.monotonic() - t0, 2)
    return info


def run_full_audit(
    *,
    libero_p4x4_dir: Path = LIBERO_P4X4_CACHE_DIR,
    libero_s4_dir: Path = LIBERO_S4_CACHE_DIR,
    droid_cache_dir: Optional[Path] = None,
    droid_max_train_eps: Optional[int] = 30_000,
    sampling_mode: str = "balanced",
    p_libero: float = 0.50,
    droid_chunk_count_mode: str = "physical",
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    ensure_dirs()
    out_path = out_path or (D13_AUDIT_DIR / "data_and_budget_audit.json")
    report: Dict[str, Any] = {
        "historical_audit": build_historical_multisource_audit(),
        "libero_audit": None,
        "droid_audit": None,
        "budget_plans": {},
    }

    if libero_p4x4_dir.is_dir():
        report["libero_audit"] = audit_libero_cache(libero_p4x4_dir, libero_s4_dir)
        assert report["libero_audit"]["isolation_pass"], "LIBERO split isolation FAILED!"
    else:
        report["libero_audit"] = {"status": "NOT_FOUND", "path": str(libero_p4x4_dir)}

    resolved_droid = resolve_droid_cache_dir(droid_cache_dir)
    if resolved_droid.is_dir():
        try:
            report["droid_audit"] = audit_droid_cache(
                resolved_droid,
                max_train_phys_eps=droid_max_train_eps,
                save_manifest_path=D13_AUDIT_DIR / "droid30k_split_manifest.json",
            )
            assert report["droid_audit"]["isolation_pass"], "DROID split isolation FAILED!"
        except RuntimeError as e:
            report["droid_audit"] = {"status": "EXTRACTING_OR_INCOMPLETE", "path": str(resolved_droid), "detail": str(e)}
    else:
        report["droid_audit"] = {"status": "NOT_READY", "expected_path": str(resolved_droid)}

    if (
        isinstance(report["libero_audit"], dict)
        and "train_total_chunks_0p8s" in report["libero_audit"]
        and isinstance(report["droid_audit"], dict)
        and "splits" in report["droid_audit"]
    ):
        n_lib = int(report["libero_audit"]["train_total_chunks_0p8s"])
        d_tr = report["droid_audit"]["splits"]["train"]
        n_dro = int(
            d_tr["num_physical_chunks_0p8s"]
            if droid_chunk_count_mode == "physical"
            else d_tr["num_view_chunks_0p8s"]
        )
        plan_selected = compute_scaled_budget(
            n_libero_chunks=n_lib,
            n_droid_chunks=n_dro,
            sampling_mode=sampling_mode,
            p_libero=(p_libero if sampling_mode == "balanced" else None),
            batch_size=PRETRAIN_BATCH_SIZE,
        )
        plan_balanced = compute_scaled_budget(
            n_libero_chunks=n_lib,
            n_droid_chunks=n_dro,
            sampling_mode="balanced",
            p_libero=0.50,
            batch_size=PRETRAIN_BATCH_SIZE,
        )
        plan_prop = compute_scaled_budget(
            n_libero_chunks=n_lib,
            n_droid_chunks=n_dro,
            sampling_mode="proportional",
            batch_size=PRETRAIN_BATCH_SIZE,
        )
        report["budget_plans"] = {
            "droid_chunk_count_mode": droid_chunk_count_mode,
            "selected": plan_selected.to_dict(),
            "balanced_50_50": plan_balanced.to_dict(),
            "proportional": plan_prop.to_dict(),
        }

    atomic_write_json(report, out_path)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--libero-p4x4-dir", type=Path, default=LIBERO_P4X4_CACHE_DIR)
    p.add_argument("--libero-s4-dir", type=Path, default=LIBERO_S4_CACHE_DIR)
    p.add_argument("--droid-cache-dir", type=Path, default=None)
    p.add_argument("--droid-max-train-eps", type=int, default=30_000)
    p.add_argument("--sampling-mode", type=str, default="balanced", choices=("balanced", "proportional"))
    p.add_argument("--p-libero", type=float, default=0.50)
    p.add_argument("--droid-chunk-mode", type=str, default="physical", choices=("physical", "view"))
    p.add_argument("--out", type=Path, default=D13_AUDIT_DIR / "data_and_budget_audit.json")
    args = p.parse_args()

    rep = run_full_audit(
        libero_p4x4_dir=args.libero_p4x4_dir,
        libero_s4_dir=args.libero_s4_dir,
        droid_cache_dir=args.droid_cache_dir,
        droid_max_train_eps=args.droid_max_train_eps,
        sampling_mode=args.sampling_mode,
        p_libero=args.p_libero,
        droid_chunk_count_mode=args.droid_chunk_mode,
        out_path=args.out,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
