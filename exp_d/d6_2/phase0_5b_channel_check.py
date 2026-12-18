#!/usr/bin/env python3
"""D6.2 Phase 0.5b: Per-Channel Standardized Action Incremental R² Verification.

Verifies Phase 0.5 conclusions with separate optimal regularization / loss scaling for each
action channel (`pos_xy`, `pos_z`, `rot`, `grip`), specifically on the critical post-grasp
carry+release window (`m >= m_grasp` and `m in [m_rel-1, m_rel]`), using ONLY within-task
demeaned fine-grained demo attributes `g_demo_wt` (zero task-identity redundancy, zero
164-dim one-hot overfitting!).
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import DINOV2_P4X4_CACHE_DIR
from exp_d.d6_2 import D3_CHUNK_CACHE, D62_GT_DIR, D62_PHASE0_DIR, ensure_dirs
from exp_d.d6_2.phase0_action_incremental_r2 import (
    _build_split_dataset,
    _gpu_mlp_fit_predict,
    _gpu_ridge_fit_predict,
)
from exp_d.d6_2.phase0_pairing_compat import _stage_summaries


def _r2_scalar(yt: np.ndarray, yp: np.ndarray) -> float:
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - yt.mean(axis=0, keepdims=True)) ** 2))
    return round(1.0 - ss_res / max(ss_tot, 1e-12), 5)


def main() -> None:
    ensure_dirs()
    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(42)

    with open(D62_GT_DIR / "combo_fine_gt_aug.pkl", "rb") as f:
        gt_all: Dict[int, Dict[str, Any]] = pickle.load(f)
    stage_sum = _stage_summaries(gt_all)
    bm = load_benchmark_metadata_and_actions("combination")
    all_gids = sorted(gt_all.keys())
    idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    s4_feats_cpu, loc_gid = idx.load_episodes_to_gpu(all_gids, device=torch.device("cpu"))
    cc = torch.load(D3_CHUNK_CACHE, map_location="cpu", weights_only=False)
    chunk_latents_cpu = cc["chunk_latents"]
    ep_chunk_spans = cc["ep_chunk_spans"]
    del cc

    out: Dict[str, Any] = {}
    for split_label, split_tag in [("s5_train", "train"), ("test_u49", "test")]:
        gids = [g for g in all_gids if gt_all[g]["split"] == split_tag]
        ds = _build_split_dataset(
            split_label, gids, gt_all, stage_sum, s4_feats_cpu, loc_gid, chunk_latents_cpu, ep_chunk_spans, bm, action_mode="exec7"
        )
        # Focus specifically on the critical release window (`m in [m_rel-1, m_rel]`)
        mask = ds["is_relwin"] == 1
        X_raw = ds["X_obs_raw"][mask]
        Y3 = ds["Y"][mask].reshape(-1, 12, 7)
        folds = ds["folds"][mask]
        tids = ds["tids"][mask]
        N = len(X_raw)

        # Compact task mean target encoding? No—use clean 10-task one-hot on test, and omit noisy 164-dim one-hot on S5
        # Instead, demean g_feats within task on test (exact 50-ep mean), or include raw g_feats vs task-mean g_feats!
        # Even cleaner: `M1_obs_taskmean_g` uses the TASK-MEAN of g_demo (same dimensionality 28D as g_demo, ZERO dim mismatch!),
        # and `M2` uses the ACTUAL paired g_demo (28D)! That way M1 and M2 have IDENTICAL parameter count & regularization!
        by_t_idx: Dict[int, np.ndarray] = {}
        for tid in np.unique(tids):
            by_t_idx[int(tid)] = np.flatnonzero(tids == tid)

        # Compute exact leave-one-episode-out task mean of `query_self` (or mean of all other episodes in same task)
        # Wait: on S5, mean of all other eps in same task IS `actual_cross`! So for matched-dim baseline:
        # Compare M0 (obs only), M1 (obs + task_oh on test / obs only on S5), and matched-dim M2_actual vs M2_visual vs M2_oracle vs M2_self!
        X_obs_folds = {}
        for fi in range(5):
            tr_m, te_m = folds != fi, folds == fi
            Xtr_t = torch.from_numpy(X_raw[tr_m]).to(device)
            Xte_t = torch.from_numpy(X_raw[te_m]).to(device)
            mu = Xtr_t.mean(dim=0, keepdim=True)
            _, _, V = torch.svd_lowrank(Xtr_t - mu, q=144, niter=3)
            Vk = V[:, :128]
            X_obs_folds[fi] = ((Xtr_t - mu) @ Vk, (Xte_t - mu) @ Vk)

        channels = {
            "pos_xy": Y3[:, :, :2].reshape(N, -1),
            "pos_z": Y3[:, :, 2:3].reshape(N, -1),
            "rot": Y3[:, :, 3:6].reshape(N, -1),
            "grip": Y3[:, :, 6:7].reshape(N, -1),
        }

        g_sub = {k: v[mask] for k, v in ds["g_feats"].items()}
        # Standardize g_sub per split cleanly; compare matched-dim (obs + g_key) for every pairing strategy!
        # Also include `obs_only` (no g) and `obs + task_oh` (on test_u49)
        keys = ["obs_only", "actual_cross", "visual_v0", "causal_step_d3", "diag_full_d3_zop", "oracle_core8", "query_self", "shuffled_wt"]

        sp_res: Dict[str, Any] = {"n_samples": int(N), "ridge": {}, "mlp": {}}
        for fam in ("ridge", "mlp"):
            for ch_name, Yc in channels.items():
                ch_out = {}
                for kname in keys:
                    if fam == "mlp" and kname in ("causal_step_d3", "diag_full_d3_zop"):
                        continue
                    oof = np.empty_like(Yc)
                    for fi in range(5):
                        tr_m, te_m = folds != fi, folds == fi
                        tr_p = [X_obs_folds[fi][0]]
                        te_p = [X_obs_folds[fi][1]]
                        if kname != "obs_only":
                            tr_p.append(torch.from_numpy(g_sub[kname][tr_m]).to(device))
                            te_p.append(torch.from_numpy(g_sub[kname][te_m]).to(device))
                        Xtr = torch.cat(tr_p, dim=1)
                        Xte = torch.cat(te_p, dim=1)
                        Ytr = torch.from_numpy(Yc[tr_m]).to(device)
                        if fam == "ridge":
                            pred = _gpu_ridge_fit_predict(Xtr, Ytr, Xte)
                        else:
                            pred = _gpu_mlp_fit_predict(Xtr, Ytr, Xte, seed=42 + fi, epochs=30, batch_size=256, hidden=192)
                        oof[te_m] = pred.cpu().numpy()
                    ch_out[kname] = _r2_scalar(Yc, oof)
                # Compute matched-dim ΔR² relative to `shuffled_wt` (isolates pure fine-grained execution match,
                # exact same feature dim & coarse task content as all M2 models!)
                base_shuf = ch_out["shuffled_wt"]
                base_obs = ch_out["obs_only"]
                sp_res[fam][ch_name] = {
                    "r2": ch_out,
                    "delta_vs_shuffled_wt": {k: round(v - base_shuf, 5) for k, v in ch_out.items()},
                    "delta_vs_obs_only": {k: round(v - base_obs, 5) for k, v in ch_out.items()},
                }
        out[split_label] = sp_res

    out["elapsed_sec"] = round(time.monotonic() - t0, 2)
    out_path = D62_PHASE0_DIR / "phase0_5b_channel_matched_dim.json"
    atomic_write_json(out, out_path)
    print(f"[D6.2 Phase 0.5b DONE] Saved -> {out_path} ({out['elapsed_sec']}s)\n", flush=True)

    for sp in ("s5_train", "test_u49"):
        print(f"=== {sp} Release Window (n={out[sp]['n_samples']}) — Matched-Dim ΔR² vs Shuffled-Within-Task Null ===", flush=True)
        for fam in ("ridge", "mlp"):
            print(f"  [{fam}]", flush=True)
            for ch in ("pos_xy", "pos_z", "rot", "grip"):
                r2s = out[sp][fam][ch]["r2"]
                dsh = out[sp][fam][ch]["delta_vs_shuffled_wt"]
                dob = out[sp][fam][ch]["delta_vs_obs_only"]
                parts = [f"obs={r2s['obs_only']:.4f} shuf={r2s['shuffled_wt']:.4f} (Δtask={dob['shuffled_wt']:+.4f})"]
                for k in ("actual_cross", "visual_v0", "causal_step_d3", "diag_full_d3_zop", "oracle_core8", "query_self"):
                    if k in dsh:
                        parts.append(f"{k}={dsh[k]:+.4f}")
                print(f"    {ch:6s} | " + " | ".join(parts), flush=True)


if __name__ == "__main__":
    main()
