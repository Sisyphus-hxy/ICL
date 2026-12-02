"""E23 Step 0: Formal Audit of E22 task_id Usage & Frozen Encoder Segment-Latent Caching.

1. Audits E22's exact usage of `task_id` (`row["task"]`) across:
   - Upstream video pretraining (E19 G2 Full, E22 G2-NoReuse): ZERO task_id, ZERO actions.
   - Downstream E22 5% baseline (`e22/subsets.py`, `e22/data.py`): USES task_id for
     (a) task-stratified S_5% subset selection and (b) oracle same-task cross-demo pairing
     within S_5% (1-2 same-task donors per query).
   - E23 zero-task-label setting: reuses the exact same 700 S_5% labeled episodes for fair
     action-budget matching, but uses ZERO task_id and ZERO manual pairing in relation
     scorer training, threshold calibration, donor retrieval, and Phase 2 policy training.

2. Precomputes and caches frozen stride-16 behavior latents `mem_b` (234,091 x 4 x 768 fp16)
   and unlabeled-train-only normalization statistics `(z_mean, s_c)` for `e19_g2` and
   `g2_no_reuse`, plus extracts G2 Full's pretrained `UnifiedReuseModule` `(q_proj, k_proj, log_temp)`
   and episode initial-scene visual features `v0` (for cross-scene visual-similarity diagnostics).
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from e5.eval_libero_chain import get_chain_tasks
from e20 import DENSE_CACHE_DIR, E5_CACHE_DIR, STAGE2_MEM_H_DIR
from e20.encoders import compute_mem_b_and_latent_stats
from e22 import E22_METHODS, REPO_ROOT
from e22.encoders import load_e22_frozen_encoder
from e22.subsets import SUBSET_MANIFEST_PATH, load_subset_episode_indices

from . import (
    ACTION_BUDGET_PCT,
    CAL_SPLIT_SEED,
    CAL_VAL_FRAC,
    E23_CACHE_DIR,
    E23_OUTPUT_DIR,
    ENCODER_KEYS,
)

AUDIT_PATH = E23_OUTPUT_DIR / "e23_protocol_and_leakage_audit.json"
CAL_SPLIT_PATH = E23_OUTPUT_DIR / "s5_calibration_split.json"


def build_and_save_audit_and_cal_split() -> Dict[str, Any]:
    """Audit E22 task_id usage + create strictly task-id-free internal S_5% 80/20 split."""
    episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    test_tasks = set(get_chain_tasks())

    train_eps = [i for i, e in enumerate(episodes) if e["fold"] == "train"]
    val_eps = [i for i, e in enumerate(episodes) if e["fold"] == "val"]
    s5_eps = sorted(load_subset_episode_indices(ACTION_BUDGET_PCT, manifest_path=SUBSET_MANIFEST_PATH))
    s5_set = set(s5_eps)
    u95_eps = sorted(i for i in train_eps if i not in s5_set)

    # Hard anti-leakage assertions
    assert len(s5_eps) == 700, f"Expected 700 S_5% episodes, got {len(s5_eps)}"
    assert len(u95_eps) == len(train_eps) - len(s5_eps) == 13295
    assert s5_set.isdisjoint(set(val_eps)), "S_5% overlaps val fold!"
    for i in train_eps + val_eps:
        t_short = str(episodes[i]["task"]).split("/")[-1]
        if t_short in test_tasks:
            raise RuntimeError(f"Unseen test task leaked into train/val: {t_short}")

    # Inspect E22's task_id donor pool inside S_5% vs full V_100% (audit-only!)
    s5_by_task: Dict[str, list[int]] = defaultdict(list)
    v100_by_task: Dict[str, list[int]] = defaultdict(list)
    for ep in train_eps:
        v100_by_task[episodes[ep]["task"]].append(ep)
        if ep in s5_set:
            s5_by_task[episodes[ep]["task"]].append(ep)

    s5_donors_per_ep = [len(s5_by_task[episodes[ep]["task"]]) - 1 for ep in s5_eps]
    v100_donors_per_ep = [len(v100_by_task[episodes[ep]["task"]]) - 1 for ep in s5_eps]

    # Internal 80/20 split of S_5% (STRICTLY random by episode index — ZERO task_id used!)
    rng = np.random.default_rng(CAL_SPLIT_SEED)
    perm = rng.permutation(np.array(s5_eps, dtype=np.int64))
    n_cal_val = int(round(len(s5_eps) * CAL_VAL_FRAC))
    cal_val_eps = sorted(int(x) for x in perm[:n_cal_val])
    cal_train_eps = sorted(int(x) for x in perm[n_cal_val:])
    assert set(cal_train_eps).isdisjoint(set(cal_val_eps))
    assert len(cal_train_eps) + len(cal_val_eps) == len(s5_eps)

    cal_split = {
        "subset_budget_pct": ACTION_BUDGET_PCT,
        "cal_split_seed": CAL_SPLIT_SEED,
        "cal_val_frac": CAL_VAL_FRAC,
        "uses_task_id_in_split": False,
        "num_s5_total": len(s5_eps),
        "num_cal_train": len(cal_train_eps),
        "num_cal_val": len(cal_val_eps),
        "s5_episode_indices": s5_eps,
        "cal_train_episode_indices": cal_train_eps,
        "cal_val_episode_indices": cal_val_eps,
    }
    CAL_SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CAL_SPLIT_PATH.write_text(json.dumps(cal_split, indent=2))

    # Encoder pretraining audit
    enc_audit = {}
    for mk in ENCODER_KEYS:
        spec = E22_METHODS[mk]
        ckpt = REPO_ROOT / str(spec.encoder_ckpt)
        pl = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = pl.get("config", {})
        enc_audit[mk] = {
            "display_name": spec.display_name,
            "ckpt": spec.encoder_ckpt,
            "step": int(pl.get("step", 0)),
            "uses_task_metadata": bool(cfg.get("uses_task_metadata", False)),
            "action_supervision": bool(cfg.get("action_supervision", False)),
            "has_reuse_module": "reuse_module" in pl,
            "lambda_vid": float(cfg.get("lambda_vid", 0.0)),
            "lambda_reuse": float(cfg.get("lambda_reuse", 0.0)),
        }
        assert not enc_audit[mk]["uses_task_metadata"]
        assert not enc_audit[mk]["action_supervision"]

    audit = {
        "status": "PASSED_STRICT_AUDIT",
        "e22_task_id_audit": {
            "upstream_video_pretraining_uses_task_id": False,
            "upstream_video_pretraining_evidence": (
                "e18/outputs/p2_g2_crossview_geo/config.json and e22/pretrain_g2_no_reuse.py "
                "both enforce uses_task_metadata=False, action_supervision=False, "
                "coverage_mode='cross_demo_unmasked', exact_cross_task_frac=None, and "
                "RichPairedBatchSampler(include_actions=False) with hard assert batch['actions_10d'] is None."
            ),
            "downstream_e22_5pct_baseline_uses_task_id": True,
            "downstream_e22_5pct_evidence": [
                "e22/subsets.py: build_nested_task_stratified_subsets() stratifies S_5% by row['task'] "
                "to guarantee 311/311 tasks with 2-3 episodes/task.",
                "e22/data.py: E22TransferBank._build_subset_cross_donors() pairs each query episode "
                "exclusively with another episode sharing the EXACT SAME row['task'] inside S_5% "
                "(97.5% oracle same-task cross-demo / 2.5% self).",
            ],
            "e22_5pct_oracle_donors_per_query": {
                "min": int(min(s5_donors_per_ep)),
                "mean": round(float(np.mean(s5_donors_per_ep)), 3),
                "max": int(max(s5_donors_per_ep)),
                "distribution": dict(sorted(Counter(s5_donors_per_ep).items())),
            },
            "v100_true_same_task_donors_per_query": {
                "min": int(min(v100_donors_per_ep)),
                "mean": round(float(np.mean(v100_donors_per_ep)), 3),
                "max": int(max(v100_donors_per_ep)),
            },
            "protocol_distinction": (
                "Condition A (E22 Original 5% Baseline) is an ORACLE-TASK-ID-PAIRED baseline "
                "restricted to the small S_5% donor pool (1-2 guaranteed same-task donors/query, "
                "0% wrong-task noise). Conditions B, C, D operate in a STRICT ZERO-TASK-ID setting "
                "over the full 13,995-video pool V_100% (up to ~44 true same-task donors available "
                "among 13,994 candidates, i.e. 0.31% base rate, with NO task labels used anywhere)."
            ),
        },
        "data_splits": {
            "total_episodes": len(episodes),
            "train_episodes_v100": len(train_eps),
            "s5_labeled_episodes": len(s5_eps),
            "s5_cal_train_episodes": len(cal_train_eps),
            "s5_cal_val_episodes": len(cal_val_eps),
            "u95_hidden_action_episodes": len(u95_eps),
            "val_episodes": len(val_eps),
            "unseen_test_tasks": len(test_tasks),
            "test_overlap_count": 0,
        },
        "anti_leakage_rules": {
            "u95_actions_in_scorer_training": False,
            "u95_actions_in_threshold_selection": False,
            "u95_actions_in_phase2_policy_training": False,
            "task_id_in_e23_scorer_or_retrieval": False,
            "u95_and_val_actions_read_only_by": "e23/eval_phase1_offline.py",
        },
        "frozen_encoders": enc_audit,
    }
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.write_text(json.dumps(audit, indent=2))
    print(f"[E23 Audit] Saved {AUDIT_PATH}", flush=True)
    print(f"[E23 Split] Saved {CAL_SPLIT_PATH} (cal_train={len(cal_train_eps)}, cal_val={len(cal_val_eps)})", flush=True)
    return audit


@torch.inference_mode()
def cache_frozen_encoder_features(device: torch.device) -> None:
    """Cache frozen `mem_b` (fp16), `(z_mean, s_c)`, G2 reuse_module q/k, and scene `v0`."""
    E23_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    mem_lens = np.load(STAGE2_MEM_H_DIR / "mem_lengths.npy", allow_pickle=False).astype(np.int32)
    mem_offs = np.load(STAGE2_MEM_H_DIR / "mem_offsets.npy", allow_pickle=False).astype(np.int64)
    mem_steps = np.load(STAGE2_MEM_H_DIR / "mem_anchor_steps.npy", allow_pickle=False).astype(np.int32)
    mem_eps = np.repeat(np.arange(len(episodes), dtype=np.int64), mem_lens)
    ep_is_train = np.array([e["fold"] == "train" for e in episodes], dtype=bool)
    train_mem_mask = ep_is_train[mem_eps]

    need_encs = [
        mk for mk in ENCODER_KEYS
        if not (E23_CACHE_DIR / f"{mk}_mem_b_fp16.pt").is_file()
    ]
    need_v0 = not (E23_CACHE_DIR / "segment_v0_fp16.pt").is_file()
    if not need_encs and not need_v0:
        print("[E23 Cache] All frozen encoder caches already exist; skipping.", flush=True)
        return

    t0 = time.monotonic()
    print(f"[E23 Cache] Loading dense CLIP frame_features to {device}...", flush=True)
    frame_feats = torch.from_numpy(
        np.load(DENSE_CACHE_DIR / "frame_features.npy", allow_pickle=False)
    ).to(device)
    frame_offs = torch.from_numpy(
        np.load(DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
    ).to(device)
    ep_lens = torch.from_numpy(
        np.load(DENSE_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int64)
    ).to(device)
    print(f"[E23 Cache] Loaded frame_features {tuple(frame_feats.shape)} in {time.monotonic()-t0:.1f}s", flush=True)

    if need_v0:
        # Initial frame dual-camera CLIP feature v0 for every stride-16 segment (used ONLY for scene diagnostics)
        mem_ep_t = torch.from_numpy(mem_eps).to(device)
        mem_st_t = torch.from_numpy(mem_steps.astype(np.int64)).to(device)
        safe_st = torch.minimum(mem_st_t, (ep_lens[mem_ep_t] - 1).clamp_min(0))
        seg_v0 = frame_feats[frame_offs[mem_ep_t] + safe_st].to(dtype=torch.float16).cpu()  # (234091, 2, 768)
        ep_v0 = frame_feats[frame_offs[: len(episodes)]].to(dtype=torch.float16).cpu()  # (15550, 2, 768)
        tmp = E23_CACHE_DIR / f".segment_v0.{os.getpid()}.tmp.pt"
        torch.save({"seg_v0": seg_v0, "ep_v0": ep_v0}, tmp)
        os.replace(tmp, E23_CACHE_DIR / "segment_v0_fp16.pt")
        print(f"[E23 Cache] Saved segment_v0_fp16.pt {tuple(seg_v0.shape)}", flush=True)

    for mk in need_encs:
        t1 = time.monotonic()
        enc = load_e22_frozen_encoder(mk, device=device)
        assert enc is not None
        mem_b, z_mean, s_c, latent_stats = compute_mem_b_and_latent_stats(
            enc,
            frame_features=frame_feats,
            frame_offsets=frame_offs,
            ep_lengths=ep_lens,
            mem_anchor_eps=mem_eps,
            mem_anchor_steps=mem_steps,
            train_mem_mask=train_mem_mask,
            device=device,
            batch_size=1024,
            use_bf16=True,
        )
        payload: Dict[str, Any] = {
            "method_key": mk,
            "mem_b": mem_b.cpu(),  # (234091, 4, 768) fp16
            "z_mean": z_mean.cpu(),
            "latent_std_s_c": float(s_c),
            "latent_stats": latent_stats,
        }
        # Also extract pretrained G2 reuse_module q_proj/k_proj if present
        ckpt_path = REPO_ROOT / str(E22_METHODS[mk].encoder_ckpt)
        ckpt_pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "reuse_module" in ckpt_pl:
            rm = ckpt_pl["reuse_module"]
            payload["reuse_qk"] = {
                k: v.cpu()
                for k, v in rm.items()
                if k.startswith("q_proj.") or k.startswith("k_proj.") or k == "log_temp"
            }
        out_path = E23_CACHE_DIR / f"{mk}_mem_b_fp16.pt"
        tmp = E23_CACHE_DIR / f".{mk}_mem_b.{os.getpid()}.tmp.pt"
        torch.save(payload, tmp)
        os.replace(tmp, out_path)
        print(
            f"[E23 Cache] Saved {out_path.name} ({tuple(mem_b.shape)}, s_c={s_c:.5f}, "
            f"has_reuse_qk={'reuse_qk' in payload}) in {time.monotonic()-t1:.1f}s",
            flush=True,
        )
        del enc, mem_b
        torch.cuda.empty_cache()


if __name__ == "__main__":
    build_and_save_audit_and_cal_split()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_frozen_encoder_features(dev)
