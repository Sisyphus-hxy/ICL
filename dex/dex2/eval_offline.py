#!/usr/bin/env python3
"""Comprehensive Offline Evaluation & Demo-Swap Suite for DEX2-1.

Evaluates every trained policy checkpoint across:
  1. `test_id_seen_tbl`:   Seen behaviors (46 tasks), unseen query episodes/initial states, seen tables.
  2. `test_id_unseen_tbl`: Seen behaviors (46 tasks), unseen query episodes/initial states, unseen table `Wood049`.
  3. `test_unseen_same`:   8 completely unseen objects/tasks; Demo = another episode of the same unseen task
                           (different scene/initial state) -> true 1-shot video-conditioned transfer.
  4. `test_unseen_xobj`:   8 completely unseen objects/tasks; Demo = seen `train` episode from same behavior family.
  5. Demo-Swap protocol on fixed Query sets:
       - `correct` vs `wrong` (different task & family) vs `random` (Gaussian matched RMS) vs `none` (masked)
       - Computes Action Prediction Error (52D MSE, Palm Pos mm, Palm Rot deg, Finger MAE rad, Contact Compliance Err),
         Demo Sensitivity, and Wrong-Demo Degradation.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from dex.dex2 import ACTION_HORIZON, OUTPUT_DIR, STRIDE_10HZ
from dex.dex2.data import DEX2DataBank
from dex.dex2.models import DemoConditionedPolicy
from dex.dex2.train import atomic_write_json, compute_eef52_action_metrics


def build_eval_benchmark_pools(
    bank: DEX2DataBank,
    *,
    n_id: int = 800,
    n_unseen: int = 800,
    seed: int = 20261203,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Build deterministic Demo-Swap Query/Demo pools for `test_id` and `test_unseen`."""
    rng = np.random.default_rng(seed)
    train_by_task = bank.split_task_eps["train"]
    train_tasks = sorted(train_by_task.keys())

    # Map behavior_family -> train tasks for cross-object family-matched Demo
    train_by_fam: Dict[str, List[str]] = {}
    for t in train_tasks:
        fam = bank.episodes[train_by_task[t][0]]["behavior_family"]
        train_by_fam.setdefault(fam, []).append(t)

    pools: Dict[str, Dict[str, np.ndarray]] = {}

    # 1. `test_id` (stratified across episodes, tracking unseen_table `Wood049`)
    id_eps = bank.split_ep_ids["test_id"]
    per_ep_id = max(2, math.ceil(n_id / len(id_eps)))
    q_e, q_f, d_cor, d_wrg, is_ut, t_names = [], [], [], [], [], []
    for eid in id_eps:
        ep = bank.episodes[eid]
        task = ep["source_task"]
        fam = ep["behavior_family"]
        L10 = int(bank.vis_lengths_full[eid])
        frs = np.linspace(0, max(1, L10 - 2), min(per_ep_id, max(1, L10 - 1)), dtype=np.int64)
        cor_pool = [d for d in train_by_task[task] if d != eid]
        wrg_tasks = [t for t in train_tasks if t != task and bank.episodes[train_by_task[t][0]]["behavior_family"] != fam]
        for fr in frs:
            q_e.append(eid)
            q_f.append(int(fr))
            d_cor.append(int(cor_pool[int(rng.integers(len(cor_pool)))]))
            wt = wrg_tasks[int(rng.integers(len(wrg_tasks)))]
            wpool = train_by_task[wt]
            d_wrg.append(int(wpool[int(rng.integers(len(wpool)))]))
            is_ut.append(bool(ep["is_unseen_table"]))
            t_names.append(task)

    sel_id = rng.choice(len(q_e), size=min(n_id, len(q_e)), replace=False)
    sel_id.sort()
    pools["test_id"] = {
        "q_eps": np.asarray(q_e, dtype=np.int64)[sel_id],
        "q_frs": np.asarray(q_f, dtype=np.int64)[sel_id],
        "d_cor": np.asarray(d_cor, dtype=np.int64)[sel_id],
        "d_wrg": np.asarray(d_wrg, dtype=np.int64)[sel_id],
        "is_unseen_table": np.asarray(is_ut, dtype=bool)[sel_id],
        "task_names": np.asarray(t_names)[sel_id],
    }

    # 2. `test_unseen` (all 8 unseen tasks, balanced 100 clips per task)
    unseen_by_task = bank.split_task_eps["test_unseen"]
    per_task = max(1, n_unseen // len(unseen_by_task))
    uq_e, uq_f, ud_same, ud_xobj, ud_wrg, u_tnames = [], [], [], [], [], []
    for task, eps in sorted(unseen_by_task.items()):
        fam = bank.episodes[eps[0]]["behavior_family"]
        xobj_tasks = [t for t in train_by_fam.get(fam, [])]
        wrg_tasks = [t for t in train_tasks if bank.episodes[train_by_task[t][0]]["behavior_family"] != fam]
        per_ep_u = max(2, math.ceil(per_task / len(eps)))
        cand_e, cand_f = [], []
        for eid in eps:
            L10 = int(bank.vis_lengths_full[eid])
            frs = np.linspace(0, max(1, L10 - 2), min(per_ep_u, max(1, L10 - 1)), dtype=np.int64)
            for fr in frs:
                cand_e.append(eid)
                cand_f.append(int(fr))
        pick = rng.choice(len(cand_e), size=min(per_task, len(cand_e)), replace=False)
        pick.sort()
        for idx in pick:
            eid = cand_e[idx]
            fr = cand_f[idx]
            # Prefer a different scene/session episode of the same unseen task
            same_pool = [
                d for d in eps
                if d != eid and bank.episodes[d]["scene_id"] != bank.episodes[eid]["scene_id"]
            ] or [d for d in eps if d != eid]
            d_s = int(same_pool[int(rng.integers(len(same_pool)))])
            xt = xobj_tasks[int(rng.integers(len(xobj_tasks)))]
            d_x = int(train_by_task[xt][int(rng.integers(len(train_by_task[xt])))])
            wt = wrg_tasks[int(rng.integers(len(wrg_tasks)))]
            d_w = int(train_by_task[wt][int(rng.integers(len(train_by_task[wt])))])

            uq_e.append(eid)
            uq_f.append(fr)
            ud_same.append(d_s)
            ud_xobj.append(d_x)
            ud_wrg.append(d_w)
            u_tnames.append(task)

    pools["test_unseen"] = {
        "q_eps": np.asarray(uq_e, dtype=np.int64),
        "q_frs": np.asarray(uq_f, dtype=np.int64),
        "d_cor": np.asarray(ud_same, dtype=np.int64),
        "d_xobj": np.asarray(ud_xobj, dtype=np.int64),
        "d_wrg": np.asarray(ud_wrg, dtype=np.int64),
        "task_names": np.asarray(u_tnames),
    }
    return pools


@torch.inference_mode()
def sample_predictions_for_pool(
    policy: DemoConditionedPolicy,
    bank: DEX2DataBank,
    q_eps: np.ndarray,
    q_frs: np.ndarray,
    demo_eps: np.ndarray,
    *,
    demo_mode: str = "real",
    batch_size: int = 64,
    ode_steps: int = 10,
    seed: int = 777,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(preds52, gt52, state52)` for a fixed `(q_eps, q_frs, demo_eps)` pool."""
    N = len(q_eps)
    preds, gts, sts = [], [], []
    rng = np.random.default_rng(seed)
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        b = bank.gather_batch(q_eps[s:e], q_frs[s:e], demo_eps[s:e], demo_mode=demo_mode, rng=rng)
        gen = torch.Generator(device=policy.st_mean.device).manual_seed(seed + s)
        a_hat = policy.sample_actions(
            b["obs_cls"], b["obs_spatial"], b["state52"],
            b["demo_z"], b["demo_pad"],
            num_steps=ode_steps, generator=gen,
        )
        preds.append(a_hat.cpu())
        gts.append(b["actions52"].cpu())
        sts.append(b["state52"].cpu())
    return torch.cat(preds, dim=0), torch.cat(gts, dim=0), torch.cat(sts, dim=0)


def compute_contact_compliance_mae(pred52: torch.Tensor, gt52: torch.Tensor, st52: torch.Tensor) -> float:
    """Measure how accurately predicted finger commands match GT finger compliance gap |a_hand - s_hand|."""
    finger_idx = list(range(6, 26)) + list(range(32, 52))
    s_f = st52[:, None, finger_idx]
    pred_gap = (pred52[:, :, finger_idx] - s_f).abs()
    gt_gap = (gt52[:, :, finger_idx] - s_f).abs()
    return float((pred_gap - gt_gap).abs().mean().item())


def evaluate_checkpoint_offline(
    ckpt_path: Path,
    bank: DEX2DataBank,
    pools: Dict[str, Dict[str, np.ndarray]],
    device: torch.device,
    *,
    ode_steps: int = 10,
) -> Dict[str, Any]:
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = pl["config"]
    policy = DemoConditionedPolicy(
        norm_stats=bank.norm_stats,
        d_model=cfg["d_model"],
        num_heads=cfg["num_heads"],
        action_horizon=cfg["action_horizon"],
        num_read_queries=cfg["num_read_queries"],
        num_decoder_layers=cfg["num_decoder_layers"],
        dropout=0.0,
        use_demo=cfg["use_demo"],
        obs_dropout=0.0,
    ).to(device).eval()
    policy.load_state_dict(pl["policy"], strict=True)

    res: Dict[str, Any] = {
        "encoder": cfg["encoder"],
        "seed": cfg["seed"],
        "checkpoint": str(ckpt_path),
        "policy_params": cfg["policy_params"],
    }

    # --- 1. test_id (seen table vs unseen table + Demo Swap) ---
    pid = pools["test_id"]
    p_cor, gt_id, st_id = sample_predictions_for_pool(
        policy, bank, pid["q_eps"], pid["q_frs"], pid["d_cor"], demo_mode="real", ode_steps=ode_steps
    )
    ut = torch.from_numpy(pid["is_unseen_table"])
    st_m = ~ut

    m_id_all = compute_eef52_action_metrics(p_cor, gt_id)
    m_id_all["contact_comp_mae"] = compute_contact_compliance_mae(p_cor, gt_id, st_id)
    m_id_seen = compute_eef52_action_metrics(p_cor[st_m], gt_id[st_m])
    m_id_utbl = compute_eef52_action_metrics(p_cor[ut], gt_id[ut])
    res["test_id_all"] = m_id_all
    res["test_id_seen_tbl"] = m_id_seen
    res["test_id_unseen_tbl"] = m_id_utbl

    if cfg["use_demo"]:
        p_wrg, _, _ = sample_predictions_for_pool(
            policy, bank, pid["q_eps"], pid["q_frs"], pid["d_wrg"], demo_mode="real", ode_steps=ode_steps
        )
        p_rnd, _, _ = sample_predictions_for_pool(
            policy, bank, pid["q_eps"], pid["q_frs"], pid["d_cor"], demo_mode="random", ode_steps=ode_steps
        )
        p_non, _, _ = sample_predictions_for_pool(
            policy, bank, pid["q_eps"], pid["q_frs"], pid["d_cor"], demo_mode="none", ode_steps=ode_steps
        )
        m_wrg = compute_eef52_action_metrics(p_wrg, gt_id)
        m_rnd = compute_eef52_action_metrics(p_rnd, gt_id)
        m_non = compute_eef52_action_metrics(p_non, gt_id)
        sens_wrg_l2 = float(torch.linalg.norm((p_cor - p_wrg).reshape(-1, 52), dim=-1).mean().item())
        sens_wrg_mm = float(
            torch.linalg.norm((p_cor[..., 0:3] - p_wrg[..., 0:3]).reshape(-1, 3), dim=-1).mean().item() * 1000.0
        )
        res["test_id_demo_swap"] = {
            "wrong_demo": m_wrg,
            "random_demo": m_rnd,
            "none_demo": m_non,
            "demo_sensitivity_l2": sens_wrg_l2,
            "demo_sensitivity_mm": sens_wrg_mm,
            "wrong_degrad_mse": m_wrg["mse_52d"] - m_id_all["mse_52d"],
            "wrong_degrad_mm": m_wrg["pos_l2_mm"] - m_id_all["pos_l2_mm"],
            "wrong_degrad_hand": m_wrg["hand_mae_rad"] - m_id_all["hand_mae_rad"],
            "random_degrad_mse": m_rnd["mse_52d"] - m_id_all["mse_52d"],
            "random_degrad_mm": m_rnd["pos_l2_mm"] - m_id_all["pos_l2_mm"],
            "none_degrad_mse": m_non["mse_52d"] - m_id_all["mse_52d"],
        }

    # --- 2. test_unseen (8 held-out unseen objects/interaction tasks) ---
    pun = pools["test_unseen"]
    pu_same, gt_un, st_un = sample_predictions_for_pool(
        policy, bank, pun["q_eps"], pun["q_frs"], pun["d_cor"], demo_mode="real", ode_steps=ode_steps
    )
    pu_xobj, _, _ = sample_predictions_for_pool(
        policy, bank, pun["q_eps"], pun["q_frs"], pun["d_xobj"], demo_mode="real", ode_steps=ode_steps
    )
    m_un_same = compute_eef52_action_metrics(pu_same, gt_un)
    m_un_same["contact_comp_mae"] = compute_contact_compliance_mae(pu_same, gt_un, st_un)
    m_un_xobj = compute_eef52_action_metrics(pu_xobj, gt_un)
    res["test_unseen_same_demo"] = m_un_same
    res["test_unseen_xobj_demo"] = m_un_xobj

    if cfg["use_demo"]:
        pu_wrg, _, _ = sample_predictions_for_pool(
            policy, bank, pun["q_eps"], pun["q_frs"], pun["d_wrg"], demo_mode="real", ode_steps=ode_steps
        )
        pu_rnd, _, _ = sample_predictions_for_pool(
            policy, bank, pun["q_eps"], pun["q_frs"], pun["d_cor"], demo_mode="random", ode_steps=ode_steps
        )
        m_uwrg = compute_eef52_action_metrics(pu_wrg, gt_un)
        m_urnd = compute_eef52_action_metrics(pu_rnd, gt_un)
        res["test_unseen_demo_swap"] = {
            "wrong_demo": m_uwrg,
            "random_demo": m_urnd,
            "demo_sensitivity_l2": float(torch.linalg.norm((pu_same - pu_wrg).reshape(-1, 52), dim=-1).mean().item()),
            "demo_sensitivity_mm": float(
                torch.linalg.norm((pu_same[..., 0:3] - pu_wrg[..., 0:3]).reshape(-1, 3), dim=-1).mean().item() * 1000.0
            ),
            "wrong_degrad_mse": m_uwrg["mse_52d"] - m_un_same["mse_52d"],
            "wrong_degrad_mm": m_uwrg["pos_l2_mm"] - m_un_same["pos_l2_mm"],
            "wrong_degrad_hand": m_uwrg["hand_mae_rad"] - m_un_same["hand_mae_rad"],
            "random_degrad_mse": m_urnd["mse_52d"] - m_un_same["mse_52d"],
            "random_degrad_mm": m_urnd["pos_l2_mm"] - m_un_same["pos_l2_mm"],
        }

    # Per-task breakdown across all 8 unseen tasks
    per_task = {}
    for t in sorted(set(pun["task_names"].tolist())):
        mask = torch.from_numpy(pun["task_names"] == t)
        per_task[t] = compute_eef52_action_metrics(pu_same[mask], gt_un[mask])
        per_task[t]["n_clips"] = int(mask.sum().item())
        if cfg["use_demo"]:
            per_task[t]["wrong_degrad_mm"] = (
                compute_eef52_action_metrics(pu_wrg[mask], gt_un[mask])["pos_l2_mm"]
                - per_task[t]["pos_l2_mm"]
            )
    res["test_unseen_per_task"] = per_task
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-root", type=str, default=str(OUTPUT_DIR / "checkpoints"))
    p.add_argument("--ckpt-name", type=str, default="last_ema.pt")
    p.add_argument("--out-dir", type=str, default=str(OUTPUT_DIR / "eval_offline"))
    p.add_argument(
        "--encoders",
        nargs="+",
        default=["xattn_preserve_res", "xattn_noreuse", "xattn_compact", "random_init", "no_demo"],
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 777])
    p.add_argument("--ode-steps", type=int, default=10)
    args = p.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load test splits once for shared pool construction
    ref_enc = "xattn_preserve_res" if "xattn_preserve_res" in args.encoders else args.encoders[0]
    ref_bank = DEX2DataBank(
        encoder_name=ref_enc, splits_to_load=("test_id", "test_unseen"), device=device, gpu_resident_visual=False
    )
    pools = build_eval_benchmark_pools(ref_bank, n_id=800, n_unseen=800)

    all_results: List[Dict[str, Any]] = []
    ckpt_root = Path(args.ckpt_root)

    for enc in args.encoders:
        bank = (
            ref_bank
            if enc == ref_enc
            else DEX2DataBank(
                encoder_name=enc, splits_to_load=("test_id", "test_unseen"), device=device, gpu_resident_visual=False
            )
        )
        for seed in args.seeds:
            ckpt = ckpt_root / enc / f"seed{seed}" / args.ckpt_name
            if not ckpt.is_file():
                print(f"[DEX2-EvalOffline] Missing {ckpt}, skipping.", flush=True)
                continue
            print(f"[DEX2-EvalOffline] Evaluating {enc}/seed{seed} ...", flush=True)
            r = evaluate_checkpoint_offline(ckpt, bank, pools, device, ode_steps=args.ode_steps)
            atomic_write_json(r, out_dir / f"{enc}_seed{seed}.json")
            all_results.append(r)

            tid = r["test_id_all"]
            tun = r["test_unseen_same_demo"]
            sw = r.get("test_id_demo_swap", {})
            usw = r.get("test_unseen_demo_swap", {})
            print(
                f"  -> {enc:20s}/s{seed} | ID: pos={tid['pos_l2_mm']:.1f}mm rot={tid['rot_deg']:.2f}deg "
                f"hand={tid['hand_mae_rad']:.4f} (sens={sw.get('demo_sensitivity_mm', 0.0):.1f}mm "
                f"degrad={sw.get('wrong_degrad_mm', 0.0):+.1f}mm) | "
                f"UNSEEN: pos={tun['pos_l2_mm']:.1f}mm rot={tun['rot_deg']:.2f}deg "
                f"(degrad={usw.get('wrong_degrad_mm', 0.0):+.1f}mm)",
                flush=True,
            )

    atomic_write_json({"results": all_results, "wall_s": round(time.monotonic() - t0, 2)}, out_dir / "offline_eval_all.json")
    print(f"[DEX2-EvalOffline] Done in {(time.monotonic()-t0):.1f}s ({len(all_results)} checkpoints).", flush=True)


if __name__ == "__main__":
    main()
