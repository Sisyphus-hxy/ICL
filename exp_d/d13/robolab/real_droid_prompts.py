#!/usr/bin/env python3
"""Plan B Real-to-Sim Prompt Builder: Curate & Encode Real DROID 1.0.1 Videos for RoboLab Tasks.

Reads pre-extracted DROID 1.0.1 `4x4` DINOv2 patches directly from
`caches/dinov2_reg_b14_s3_p4x4_droid` (zero video decoding!), preferring held-out
val/test DROID episodes (`droid30k_split_manifest.json`) whose English instruction matches
each RoboLab benchmark task's object + target semantics.

Encodes the curated real-world `(exterior_1_left, wrist_left)` episodes through ALL FIVE
frozen Behavior Encoders (`raw_125hz`, `lam_base`, `d3_cell_reuse`, `d13_lam`, `d13_reuse`)
-> `outputs/real_prompts/<model>_s42_real_prompts_32x768.pt`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_torch_save, atomic_write_json
from exp_d.d2 import DINO_DIM, NUM_SPATIAL_TOKENS
from exp_d.d3.model import load_frozen_d3_encoder
from exp_d.d5_2.dense_5hz_bank import pool_s4_episode_to_1_25hz
from exp_d.d13 import D13_AUDIT_DIR, resolve_droid_cache_dir, resolve_model_artifacts

from exp_d.d13.robolab import (
    ALL_FIVE_MODELS,
    CANDIDATE_TASKS,
    DEFAULT_SEED,
    ROBOLAB_CACHE_DIR,
    ROBOLAB_REAL_PROMPT_DIR,
    ensure_robolab_dirs,
)


def _score_real_episode(task_text: str, keywords: List[str], length: int, is_heldout: bool) -> float:
    txt = task_text.lower().strip()
    if not txt or length < 20 or length > 140:
        return -1.0
    # Penalize reverse actions ("remove X from Y", "take X out of Y")
    if txt.startswith("remove ") or " out of " in txt or " off " in txt:
        return -1.0
    words = set(txt.replace(".", " ").replace(",", " ").split())
    obj_kw = keywords[0].lower()
    tgt_kw = keywords[1].lower() if len(keywords) > 1 else ""
    has_obj = (obj_kw in words) or (obj_kw in txt)
    has_tgt = (tgt_kw in words) or (tgt_kw in txt) if tgt_kw else False

    score = 0.0
    if has_obj:
        score += 5.0
    if has_tgt:
        score += 4.0
    # Strongly reward exact causal order: "<obj> ... in/into/on/onto ... <tgt>"
    if has_obj and has_tgt:
        p_obj = txt.find(obj_kw)
        p_tgt = txt.find(tgt_kw)
        if p_obj < p_tgt:
            score += 5.0
            between = txt[p_obj:p_tgt]
            if any(prep in between for prep in (" in ", " into ", " inside ", " on ", " onto ")):
                score += 3.0
        else:
            score -= 3.0
    for kw in keywords[2:]:
        k = kw.lower()
        if (k in words) or (k in txt):
            score += 1.0
    if score < 5.0:
        return -1.0
    if is_heldout:
        score += 1.5
    if 30 <= length <= 90:
        score += 0.5
    return score


def curate_real_droid_prompts(
    droid_cache_dir: Path,
    tasks: List[str],
    *,
    prompts_per_task: int = 5,
) -> Dict[str, List[Dict[str, Any]]]:
    manifest_p = droid_cache_dir / "episodes_manifest.json"
    assert manifest_p.is_file(), f"Missing DROID manifest: {manifest_p}"
    print(f"[RealPrompts] Scanning {manifest_p}...", flush=True)
    dm = json.loads(manifest_p.read_text())
    episodes = dm["episodes"]

    heldout_ids = set()
    split_p = D13_AUDIT_DIR / "droid30k_split_manifest.json"
    if split_p.is_file():
        sm = json.loads(split_p.read_text())
        heldout_ids = set(sm.get("val_ep_ids", [])) | set(sm.get("test_ep_ids", []))
        train_ids = set(sm.get("train_ep_ids", []))
    else:
        train_ids = set()

    curated: Dict[str, List[Dict[str, Any]]] = {}
    for tn in tasks:
        spec = CANDIDATE_TASKS[tn]
        kws = list(spec.get("real_droid_keywords", ["put", "bin"]))
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for ep in episodes:
            txt = str(ep.get("task", ""))
            if not txt:
                continue
            eid = int(ep["ep_id"])
            ln = int(ep["length"])
            # Prefer episodes NOT in D13's 30K pretraining set
            not_in_train = eid not in train_ids
            sc = _score_real_episode(txt, kws, ln, is_heldout=(eid in heldout_ids or not_in_train))
            if sc > 0:
                scored.append((sc, ep))
        scored.sort(key=lambda x: (-x[0], int(x[1]["ep_id"])))
        # Pick top `prompts_per_task` with diverse instructions/episodes
        picked: List[Dict[str, Any]] = []
        seen_ids = set()
        for sc, ep in scored:
            eid = int(ep["ep_id"])
            if eid in seen_ids:
                continue
            seen_ids.add(eid)
            picked.append(
                {
                    "ep_id": eid,
                    "task_text": str(ep["task"]),
                    "length": int(ep["length"]),
                    "score": round(float(sc), 2),
                    "heldout_from_d13_train": eid not in train_ids,
                    "cameras": ep["cameras"],
                }
            )
            if len(picked) >= prompts_per_task:
                break
        curated[tn] = picked
        ex_txt = picked[0]["task_text"] if picked else "NONE"
        print(f"  [{tn:32s}] curated {len(picked)} real DROID prompts | top='{ex_txt}'", flush=True)
    return curated


@torch.inference_mode()
def main() -> None:
    ensure_robolab_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--droid-cache-dir", type=Path, default=None)
    p.add_argument("--tasks", nargs="+", default=None)
    p.add_argument("--models", nargs="+", default=list(ALL_FIVE_MODELS), choices=ALL_FIVE_MODELS)
    p.add_argument("--prompts-per-task", type=int, default=5)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    droid_dir = resolve_droid_cache_dir(args.droid_cache_dir)
    if args.tasks:
        tasks = list(args.tasks)
    else:
        ds_m = ROBOLAB_CACHE_DIR / "dataset_manifest.json"
        if ds_m.is_file():
            tasks = list(json.loads(ds_m.read_text())["tasks"])
        else:
            tasks = list(CANDIDATE_TASKS.keys())

    curated_path = ROBOLAB_REAL_PROMPT_DIR / "real_prompts_manifest.json"
    if curated_path.is_file() and not args.overwrite:
        curated = json.loads(curated_path.read_text())
    else:
        curated = curate_real_droid_prompts(droid_dir, tasks, prompts_per_task=args.prompts_per_task)
        atomic_write_json(curated, curated_path)

    # Load raw (T_s3, 2, 16, 768) FP16 patches for all curated real DROID episodes once
    mm_cache: Dict[str, np.ndarray] = {}
    ep_patches: Dict[int, torch.Tensor] = {}
    for tn, plist in curated.items():
        for rec in plist:
            eid = int(rec["ep_id"])
            if eid in ep_patches:
                continue
            ln = int(rec["length"])
            c_ext = rec["cameras"]["exterior_1_left"]
            c_wri = rec["cameras"]["wrist_left"]
            for ci in (c_ext, c_wri):
                pf = ci["patches_file"]
                if pf not in mm_cache:
                    mm_cache[pf] = np.load(droid_dir / pf, mmap_mode="r")
            arr_ext = np.array(mm_cache[c_ext["patches_file"]][c_ext["shard_offset"] : c_ext["shard_offset"] + ln], dtype=np.float16, copy=True)
            arr_wri = np.array(mm_cache[c_wri["patches_file"]][c_wri["shard_offset"] : c_wri["shard_offset"] + ln], dtype=np.float16, copy=True)
            ep_patches[eid] = torch.from_numpy(np.stack([arr_ext, arr_wri], axis=1))  # (ln, 2, 16, 768)
    mm_cache.clear()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for mk in args.models:
        out_p = ROBOLAB_REAL_PROMPT_DIR / f"{mk}_s{args.seed}_real_prompts_32x768.pt"
        if out_p.is_file() and not args.overwrite:
            print(f"[RealPrompts] Skipping existing {out_p.name}", flush=True)
            continue
        t0 = time.monotonic()
        art = resolve_model_artifacts(mk, seed=args.seed)
        enc = None
        if mk != "raw_125hz":
            enc, _ = load_frozen_d3_encoder(Path(art["encoder_ckpt"]), device=device)
            enc.eval()

        by_task: Dict[str, List[Dict[str, Any]]] = {}
        for tn, plist in curated.items():
            t_out = []
            for rec in plist:
                eid = int(rec["ep_id"])
                ep_s3 = ep_patches[eid]
                # Cap prompt length at 48 chunks (MAX_DEMO_LEN=50) cleanly
                if mk == "raw_125hz":
                    pm = pool_s4_episode_to_1_25hz(ep_s3)[:48].half().cpu()
                else:
                    assert enc is not None
                    pm = enc.encode_s4_episode_to_chunks(ep_s3, batch_chunks=128, use_bf16=True)[:48].half().cpu()
                assert pm.shape[1:] == (NUM_SPATIAL_TOKENS, DINO_DIM)
                t_out.append({"ep_id": eid, "task_text": rec["task_text"], "chunks_32x768": pm})
            by_task[tn] = t_out

        if enc is not None:
            del enc
            if device.type == "cuda":
                torch.cuda.empty_cache()

        atomic_torch_save({"model_key": mk, "seed": int(args.seed), "by_task": by_task}, out_p)
        print(f"[RealPrompts:{mk}] Saved {out_p.name} in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
