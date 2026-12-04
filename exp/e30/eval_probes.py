"""Step 3: Offline Representation & Transfer Probes for E30 (A_base vs B_reuse, 3 Paired Seeds).

Benchmark A (LIBERO-Gen Spatial Combination):
  - Action Linear Probe R² at 1%, 5% (S5), 100% on seen-task held-out Val (670 eps)
    AND on the 10 Unseen Pick-Place Combination Test Tasks (500 eps) — both full (3072D) & z_op (1536D)
    plus Pos / Rot / Gripper breakdown!
  - Cross-Object / Cross-Layout Transfer:
      * Per-target-object / per-category Action Probe R² across the 10 unseen combinations
        (novel `cookies_1`, novel `ramekin_1`, `bowl_in_bowl` stacking, `top_drawer`, `stove`, `cabinet`, `plate`, `table_center`)
      * Visual ICL Latent R²_z & Action R² (Cross-Layout transfer within unseen combinations)
      * Zero-shot Cross-Task Reuse Error Reduction (%) & Subgoal Boundary Detection AUC

Benchmark B (RLBench-18):
  - Explicitly REUSES E29's verified RLBench-18 Axis 8 Probe (A_base 0.5272 ± 0.0047 vs B_reuse 0.5675 ± 0.0073)
    without repeating that exact 12->6 unscaled 7D probe.
  - Adds E30-specific complementary RLBench-18 offline diagnostics on physical world-frame velocity/delta actions:
      * 5% S5 Action/Velocity Linear Probe R² (train S5 90 eps -> held-out val 270 eps & test 270 eps)
      * Pos-velocity / Rot-velocity / Gripper breakdown R²
      * 12->6 Held-Out Task Linear Probe R² on physical velocity actions (3 splits)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from e5.train import atomic_write_json
from e29.eval_representation import (
    _build_icl_pairs,
    _eval_zero_shot_ct_and_subgoal,
    _ridge_fit_predict,
    build_block_rms_features,
    encode_clips_from_arrays,
    fit_predict_scaled_ridge,
)
from e29.train_downstream import load_frozen_e29_local_encoder

from . import (
    CELLS,
    E29_EVAL_REPR_DIR,
    E30_PROBES_DIR,
    LOCAL_WINDOW_LEN,
    OP_DIM,
    SEEDS,
    e29_encoder_ckpt,
)
from .cache_combination import COMBO_CACHE_DIR
from .cache_rlbench import RLBENCH_CACHE_DIR


def _r2(pred: np.ndarray, gt: np.ndarray) -> float:
    var = float(((gt - gt.mean(0, keepdims=True)) ** 2).mean())
    return float(1.0 - np.mean((pred - gt) ** 2) / max(var, 1e-12))


def _breakdown_r2_7d(pred_flat: np.ndarray, gt_flat: np.ndarray) -> Dict[str, float]:
    N = len(gt_flat)
    p = pred_flat.reshape(N, LOCAL_WINDOW_LEN, 7)
    g = gt_flat.reshape(N, LOCAL_WINDOW_LEN, 7)
    return {
        "all": round(_r2(pred_flat, gt_flat), 4),
        "pos": round(_r2(p[:, :, :3].reshape(N, -1), g[:, :, :3].reshape(N, -1)), 4),
        "rot": round(_r2(p[:, :, 3:6].reshape(N, -1), g[:, :, 3:6].reshape(N, -1)), 4),
        "grip": round(_r2(p[:, :, 6:7].reshape(N, -1), g[:, :, 6:7].reshape(N, -1)), 4),
    }


def _categorize_combo_task(task: str) -> str:
    if "in_the_black_bowl" in task:
        return "bowl_in_bowl_stacking"
    if "top_drawer" in task:
        return "drawer_articulation"
    if "cookie_box" in task and "place_it_on_the_cookie_box" in task:
        return "novel_obj_cookie_box_target"
    if "ramekin" in task:
        return "novel_obj_ramekin"
    if "stove" in task:
        return "rearranged_stove"
    if "wooden_cabinet" in task:
        return "rearranged_cabinet"
    return "table_or_plate"


def eval_combination_probes(
    enc: torch.nn.Module,
    device: torch.device,
    seed: int,
) -> Dict[str, Any]:
    eps = json.loads((COMBO_CACHE_DIR / "episodes.json").read_text())
    s5_info = json.loads((COMBO_CACHE_DIR / "s5_split.json").read_text())
    s5_set = set(int(x) for x in s5_info["s5_episode_ids"])

    ff = np.load(COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    a7 = np.load(COMBO_CACHE_DIR / "actions_7d.npy", mmap_mode="r")
    el = np.load(COMBO_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    fo = np.load(COMBO_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)

    tasks = sorted({e["task"] for e in eps})
    t2i = {t: i for i, t in enumerate(tasks)}
    ep_tids = np.array([t2i[e["task"]] for e in eps], dtype=np.int64)

    # Sample clips every 16 frames on train (to keep ~60k train clips super crisp & fast), every 8 on val/test
    ep_l, fr_l, fold_l, is_s5_l = [], [], [], []
    for ei, row in enumerate(eps):
        T = int(row["frames"])
        stride = 16 if row["fold"] == "train" else 8
        fs = np.arange(0, max(1, T - LOCAL_WINDOW_LEN + 1), stride, dtype=np.int64)
        ep_l.append(np.full(len(fs), ei, dtype=np.int64))
        fr_l.append(fs)
        fold_l.extend([row["fold"]] * len(fs))
        is_s5_l.append(np.full(len(fs), ei in s5_set, dtype=bool))

    ep_arr = np.concatenate(ep_l)
    fr_arr = np.concatenate(fr_l)
    fold_arr = np.array(fold_l, dtype=object)
    is_s5 = np.concatenate(is_s5_l)
    tid_arr = ep_tids[ep_arr]

    Z4, V0 = encode_clips_from_arrays(enc, ff, fo, el, ep_arr, fr_arr, device)
    Zf = Z4.reshape(len(ep_arr), -1)
    Zop = Z4[:, :, :OP_DIM].reshape(len(ep_arr), -1)
    V0f = V0.reshape(len(ep_arr), -1)

    win = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]
    g_idx = fo[ep_arr][:, None] + np.minimum(fr_arr[:, None] + win, (el[ep_arr] - 1)[:, None])
    A7_seq = np.asarray(a7[g_idx], dtype=np.float32)
    A7_f = A7_seq.reshape(len(ep_arr), -1)

    tr_all = np.flatnonzero(fold_arr == "train")
    tr_s5 = np.flatnonzero((fold_arr == "train") & is_s5)
    val_idx = np.flatnonzero(fold_arr == "val")
    test_idx = np.flatnonzero(fold_arr == "test")

    rng = np.random.default_rng(seed + 3010)
    # 1% subset of train clips
    n_01 = max(64, int(round(0.01 * len(tr_all))))
    tr_01 = tr_all[rng.choice(len(tr_all), size=min(n_01, len(tr_all)), replace=False)]

    # Fit probes on seen Combination train -> evaluate on BOTH held-out seen-task Val AND 10 Unseen Combination Test tasks!
    p_01_val, _ = _ridge_fit_predict(Zf[tr_01], A7_f[tr_01], Zf[val_idx], device=device)
    p_01_test, _ = _ridge_fit_predict(Zf[tr_01], A7_f[tr_01], Zf[test_idx], device=device)

    p_s5_val, al_s5 = _ridge_fit_predict(Zf[tr_s5], A7_f[tr_s5], Zf[val_idx], device=device)
    p_s5_test, _ = _ridge_fit_predict(Zf[tr_s5], A7_f[tr_s5], Zf[test_idx], alphas=(al_s5,), device=device)
    pop_s5_test, _ = _ridge_fit_predict(Zop[tr_s5], A7_f[tr_s5], Zop[test_idx], device=device)

    p_100_val, al_100 = _ridge_fit_predict(Zf[tr_all], A7_f[tr_all], Zf[val_idx], device=device)
    p_100_test, _ = _ridge_fit_predict(Zf[tr_all], A7_f[tr_all], Zf[test_idx], alphas=(al_100,), device=device)
    pop_100_test, _ = _ridge_fit_predict(Zop[tr_all], A7_f[tr_all], Zop[test_idx], device=device)

    # Per-task and per-object/category breakdown on 10 unseen combinations (from S5 probe)
    per_task_unseen: Dict[str, Any] = {}
    by_cat: Dict[str, List[int]] = {}
    for ti in np.unique(tid_arr[test_idx]).tolist():
        tname = tasks[ti]
        m = tid_arr[test_idx] == ti
        per_task_unseen[tname] = {
            "category": _categorize_combo_task(tname),
            "s5_probe_r2": _breakdown_r2_7d(p_s5_test[m], A7_f[test_idx][m]),
            "full100_probe_r2": round(_r2(p_100_test[m], A7_f[test_idx][m]), 4),
        }
        by_cat.setdefault(_categorize_combo_task(tname), []).append(ti)

    per_category_unseen: Dict[str, Any] = {}
    for cat, tids in sorted(by_cat.items()):
        m = np.isin(tid_arr[test_idx], tids)
        per_category_unseen[cat] = {
            "num_tasks": len(tids),
            "s5_probe_r2": _breakdown_r2_7d(p_s5_test[m], A7_f[test_idx][m]),
            "full100_probe_r2": round(_r2(p_100_test[m], A7_f[test_idx][m]), 4),
        }

    # Cross-Layout Visual ICL Transfer: fit on train S5 pairs, evaluate on unseen 10 combination test pairs
    tr_q, tr_d = _build_icl_pairs(ep_arr, fr_arr, el, tid_arr, tr_s5, max_pairs=2000, seed=seed)
    te_q, te_d = _build_icl_pairs(ep_arr, fr_arr, el, tid_arr, test_idx, max_pairs=1500, seed=seed + 1)
    X_tr, X_ev = build_block_rms_features(
        [V0f[tr_q] - V0f[tr_d], V0f[tr_q], Zf[tr_d]],
        [[V0f[te_q] - V0f[te_d]], [V0f[te_q]], [Zf[te_d]]],
    )
    z_hat = fit_predict_scaled_ridge(X_tr, Zf[tr_q], X_ev, device)[0][0]
    icl_r2_z = _r2(z_hat, Zf[te_q])
    a_hat, _ = _ridge_fit_predict(Zf[tr_s5], A7_f[tr_s5], z_hat, alphas=(al_s5,), device=device)
    icl_act_r2 = _r2(a_hat, A7_f[te_q])

    # Zero-shot cross-task reuse & subgoal detection on unseen 10 combinations
    zs = _eval_zero_shot_ct_and_subgoal(
        Zop[test_idx], V0f[test_idx], A7_seq[test_idx], ep_arr[test_idx], fr_arr[test_idx], tid_arr[test_idx], device
    )

    return {
        "num_clips": {
            "train_all": int(len(tr_all)),
            "train_s5": int(len(tr_s5)),
            "val": int(len(val_idx)),
            "unseen_test_10": int(len(test_idx)),
        },
        "seen_val": {
            "probe_01_full": _breakdown_r2_7d(p_01_val, A7_f[val_idx]),
            "probe_s5_full": _breakdown_r2_7d(p_s5_val, A7_f[val_idx]),
            "probe_100_full": _breakdown_r2_7d(p_100_val, A7_f[val_idx]),
        },
        "unseen_combo_10": {
            "probe_01_full": _breakdown_r2_7d(p_01_test, A7_f[test_idx]),
            "probe_s5_full": _breakdown_r2_7d(p_s5_test, A7_f[test_idx]),
            "probe_s5_zop": _breakdown_r2_7d(pop_s5_test, A7_f[test_idx]),
            "probe_100_full": _breakdown_r2_7d(p_100_test, A7_f[test_idx]),
            "probe_100_zop": _breakdown_r2_7d(pop_100_test, A7_f[test_idx]),
            "visual_icl_r2_z": round(icl_r2_z, 4),
            "visual_icl_act_r2": round(icl_act_r2, 4),
            **zs,
            "per_category": per_category_unseen,
            "per_task": per_task_unseen,
        },
    }


def eval_rlbench_complementary_probes(
    enc: torch.nn.Module,
    device: torch.device,
    cell: str,
    seed: int,
) -> Dict[str, Any]:
    # 1. Load existing E29 RLBench-18 Probe (reuse directly, no duplication!)
    e29_ps = [
        x
        for x in E29_EVAL_REPR_DIR.rglob("repr_eval.json")
        if cell in str(x) and f"seed_{seed}" in str(x)
    ]
    e29_rlb = json.loads(e29_ps[0].read_text())["axis8_unseen_generalization"]["rlbench_18"] if e29_ps else {}

    # 2. Complementary S5 (5%) & Physical-Velocity Breakdown on E30 RLBench split
    eps = json.loads((RLBENCH_CACHE_DIR / "episodes.json").read_text())
    s5_info = json.loads((RLBENCH_CACHE_DIR / "s5_split.json").read_text())
    s5_set = set(int(x) for x in s5_info["s5_episode_ids"])
    heldout_splits = json.loads((RLBENCH_CACHE_DIR / "heldout_task_splits.json").read_text())

    ff = np.load(RLBENCH_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    a7 = np.load(RLBENCH_CACHE_DIR / "actions_7d.npy", mmap_mode="r")
    el = np.load(RLBENCH_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    fo = np.load(RLBENCH_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)

    tasks = sorted({e["task"] for e in eps})
    t2i = {t: i for i, t in enumerate(tasks)}
    ep_tids = np.array([t2i[e["task"]] for e in eps], dtype=np.int64)

    ep_l, fr_l, fold_l, is_s5_l = [], [], [], []
    for ei, row in enumerate(eps):
        T = int(row["frames"])
        fs = np.arange(0, max(1, T - LOCAL_WINDOW_LEN + 1), 8, dtype=np.int64)
        ep_l.append(np.full(len(fs), ei, dtype=np.int64))
        fr_l.append(fs)
        fold_l.extend([row["fold"]] * len(fs))
        is_s5_l.append(np.full(len(fs), ei in s5_set, dtype=bool))

    ep_arr = np.concatenate(ep_l)
    fr_arr = np.concatenate(fr_l)
    fold_arr = np.array(fold_l, dtype=object)
    is_s5 = np.concatenate(is_s5_l)
    tid_arr = ep_tids[ep_arr]

    Z4, V0 = encode_clips_from_arrays(enc, ff, fo, el, ep_arr, fr_arr, device)
    Zf = Z4.reshape(len(ep_arr), -1)
    Zop = Z4[:, :, :OP_DIM].reshape(len(ep_arr), -1)

    win = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]
    g_idx = fo[ep_arr][:, None] + np.minimum(fr_arr[:, None] + win, (el[ep_arr] - 1)[:, None])
    A7_seq = np.asarray(a7[g_idx], dtype=np.float32)
    # Normalize dpos (x10) and drot (x2) for balanced velocity R² alongside raw per-component R²
    A7_bal = A7_seq.copy()
    A7_bal[:, :, :3] *= 10.0
    A7_bal[:, :, 3:6] *= 2.0
    A7_f = A7_bal.reshape(len(ep_arr), -1)

    tr_s5 = np.flatnonzero((fold_arr == "train") & is_s5)
    tr_all = np.flatnonzero(fold_arr == "train")
    val_idx = np.flatnonzero(fold_arr == "val")
    test_idx = np.flatnonzero(fold_arr == "test")

    p_s5_val, al_s5 = _ridge_fit_predict(Zf[tr_s5], A7_f[tr_s5], Zf[val_idx], device=device)
    p_s5_test, _ = _ridge_fit_predict(Zf[tr_s5], A7_f[tr_s5], Zf[test_idx], alphas=(al_s5,), device=device)
    pop_s5_test, _ = _ridge_fit_predict(Zop[tr_s5], A7_f[tr_s5], Zop[test_idx], device=device)
    p_tr_test, _ = _ridge_fit_predict(Zf[tr_all], A7_f[tr_all], Zf[test_idx], device=device)

    # Held-out task linear probe (12 train tasks -> 6 unseen tasks on physical velocity actions, 3 splits)
    ho_runs = []
    for sp_key, sp in heldout_splits.items():
        tr_t = {t2i[t] for t in sp["train_tasks"]}
        ho_t = {t2i[t] for t in sp["heldout_tasks"]}
        m_tr = np.flatnonzero((fold_arr == "train") & is_s5 & np.isin(tid_arr, list(tr_t)))
        m_ho = np.flatnonzero((fold_arr == "test") & np.isin(tid_arr, list(ho_t)))
        p_ho, _ = _ridge_fit_predict(Zf[m_tr], A7_f[m_tr], Zf[m_ho], device=device)
        ho_runs.append(_breakdown_r2_7d(p_ho, A7_f[m_ho]))

    ho_agg = {k: round(float(np.mean([r[k] for r in ho_runs])), 4) for k in ho_runs[0]}

    return {
        "e29_reused_rlbench18_probe": e29_rlb,
        "s5_val_velocity_probe_full": _breakdown_r2_7d(p_s5_val, A7_f[val_idx]),
        "s5_test_velocity_probe_full": _breakdown_r2_7d(p_s5_test, A7_f[test_idx]),
        "s5_test_velocity_probe_zop": _breakdown_r2_7d(pop_s5_test, A7_f[test_idx]),
        "train15_test_velocity_probe_full": _breakdown_r2_7d(p_tr_test, A7_f[test_idx]),
        "s5_heldout_6tasks_velocity_probe": ho_agg,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cells", nargs="+", default=list(CELLS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--skip-if-done", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    E30_PROBES_DIR.mkdir(parents=True, exist_ok=True)

    for cell in args.cells:
        for seed in args.seeds:
            out_path = E30_PROBES_DIR / f"{cell}_seed_{seed}.json"
            if args.skip_if_done and out_path.is_file():
                print(f"[E30 Probes] Skipping completed {out_path.name}", flush=True)
                continue
            t0 = time.monotonic()
            ckpt = e29_encoder_ckpt(cell, seed)
            enc = load_frozen_e29_local_encoder(ckpt, device=device)
            combo_res = eval_combination_probes(enc, device, seed)
            rlb_res = eval_rlbench_complementary_probes(enc, device, cell, seed)
            payload = {
                "cell": cell,
                "seed": int(seed),
                "encoder_ckpt": str(ckpt),
                "elapsed_sec": round(time.monotonic() - t0, 1),
                "combination": combo_res,
                "rlbench": rlb_res,
            }
            atomic_write_json(payload, out_path)
            c_s5 = combo_res["unseen_combo_10"]["probe_s5_full"]["all"]
            c_100 = combo_res["unseen_combo_10"]["probe_100_full"]["all"]
            r_s5 = rlb_res["s5_test_velocity_probe_full"]["all"]
            r_e29 = rlb_res["e29_reused_rlbench18_probe"].get("probe_r2_100", float("nan"))
            print(
                f"[E30 Probes DONE] {cell}/s{seed} in {payload['elapsed_sec']}s | "
                f"Combo Unseen10 S5-R2={c_s5:.4f} 100%-R2={c_100:.4f} | "
                f"RLB S5-Test-R2={r_s5:.4f} E29-R2={r_e29:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
