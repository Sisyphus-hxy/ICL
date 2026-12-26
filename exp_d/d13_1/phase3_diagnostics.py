#!/usr/bin/env python3
"""Phase 3 — D6.3, Phase 0E-KV & Phase 0F Diagnostics on Swap Arms (Combination Only)."""

from __future__ import annotations

import argparse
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

from e5.train import atomic_write_json, seed_everything
from exp_d.d0_2_slim4x4.train import _action_metrics
from exp_d.d2 import ACTION_DIM_10D, ACTION_HORIZON, CTX_DIM
from exp_d.d2.downstream_bank import D2FrozenChunkS5Bank
from exp_d.d2.policy import load_d2_policy_from_ckpt
from exp_d.d10_1 import phase0f_cond_addressing as p0f_mod
from exp_d.d10_1.phase0e_policy_interv import forward_policy_kv_split
import exp_d.d13.eval_diagnostics as d13_diag
from exp_d.d13 import resolve_model_artifacts
from exp_d.d13_1 import (
    DEFAULT_SEED,
    PHASE3_CACHES_DIR,
    PHASE3_DIAG_DIR,
    PHASE3_POLICIES_DIR,
    SWAP_ARMS,
    ensure_d13_1_dirs,
)
from exp_d.d13_1.swap_encoder import load_swapped_encoder


def _arm_artifact(arm_key: str, seed: int = 42) -> Dict[str, Any]:
    spec = SWAP_ARMS[arm_key]
    if spec["is_baseline"]:
        return resolve_model_artifacts(spec["behavior_model"], seed=seed)
    return {
        "label": spec["label"],
        "short": spec["arm"],
        "encoder_ckpt": str(PHASE3_CACHES_DIR / f"{arm_key}_placeholder.pt"),
        "chunk_cache": str(PHASE3_CACHES_DIR / f"{arm_key}_libero_chunk_cache_32x768.pt"),
        "s42_policy": {
            "combination": str(PHASE3_POLICIES_DIR / arm_key / "combination" / f"seed{seed}" / "best.pt"),
            "chain": str(PHASE3_POLICIES_DIR / arm_key / "chain" / f"seed{seed}" / "best.pt"),
        },
    }


def _run_phase0e_combo(arms: List[str], seed: int, device: torch.device, n_val: int = 1024) -> Path:
    out_dir = PHASE3_DIAG_DIR / "phase0e_kv"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"d13_1_phase0e_kv_seed{seed}.json"
    t0 = time.monotonic()
    gen = torch.Generator(device="cpu").manual_seed(12345)
    all_noise = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)
    bm_out: Dict[str, Any] = {}

    for ak in arms:
        art = _arm_artifact(ak, seed=seed)
        cc_path = Path(art["chunk_cache"])
        ckpt = Path(art["s42_policy"]["combination"])
        if not cc_path.is_file() or not ckpt.is_file():
            print(f"[Phase0E] Skip {ak}: missing cache/ckpt", flush=True)
            continue
        bank = D2FrozenChunkS5Bank(benchmark="combination", chunk_cache_path=cc_path, device=device, seed=seed)
        policy, _ = load_d2_policy_from_ckpt(ckpt, device=device)
        policy.eval()

        n_use = min(n_val, bank.num_val_cross_samples())
        valid_idx = bank._val_eval_order[:n_use]
        cross_b = bank._gather_batch(bank.val_episodes[valid_idx], bank.val_ks[valid_idx], bank.val_cross_a[valid_idx])
        obs_all = cross_b["obs_4x4"]
        gt_all_np = cross_b["actions_10d"].float().cpu().numpy()
        demo_full = cross_b["precomputed_demo_768"]
        pad_full = cross_b["chunk_pad_mask"]

        z_no_op = demo_full.clone(); z_no_op[..., CTX_DIM:] = 0.0
        z_no_ctx = demo_full.clone(); z_no_ctx[..., :CTX_DIM] = 0.0
        z_no_both = torch.zeros_like(demo_full)
        modes = {
            "E0_orig": (demo_full, demo_full, False),
            "KV_zero_zop": (z_no_op, z_no_op, False),
            "KV_zero_zctx": (z_no_ctx, z_no_ctx, False),
            "KV_zero_both": (z_no_both, z_no_both, False),
            "K_only_zero_zop": (z_no_op, demo_full, False),
            "K_only_zero_zctx": (z_no_ctx, demo_full, False),
            "K_only_zero_both": (z_no_both, demo_full, False),
            "NoDemo": (None, None, True),
        }
        m_res: Dict[str, Any] = {}
        for mname, (dk_all, dv_all, is_nd) in modes.items():
            preds, sinks = [], []
            for s in range(0, n_use, 128):
                e = min(s + 128, n_use)
                res = forward_policy_kv_split(
                    policy,
                    obs_all[s:e],
                    None if is_nd else dk_all[s:e],
                    None if is_nd else dv_all[s:e],
                    None if is_nd else pad_full[s:e],
                    all_noise[s:e].to(device=device, dtype=torch.float32),
                    no_demo=is_nd,
                )
                preds.append(res["action_10d"].float().cpu().numpy())
                sinks.append(res["sink_mass"].float().cpu())
            am = _action_metrics(np.concatenate(preds, axis=0), gt_all_np[:n_use])
            m_res[mname] = {
                "mse10": round(float(am["action10_mse"]), 5),
                "grip_acc_pct": round(float(am["grip_sign_acc"]) * 100.0, 2),
                "sink_mass": round(float(torch.cat(sinks).mean().item()), 5),
            }
        e0 = m_res["E0_orig"]["mse10"]
        for mv in m_res.values():
            mv["delta_mse10_vs_E0"] = round(mv["mse10"] - e0, 5)
        d_op = max(m_res["KV_zero_zop"]["delta_mse10_vs_E0"], 1e-8)
        d_ctx = max(m_res["KV_zero_zctx"]["delta_mse10_vs_E0"], 1e-8)
        d_both = m_res["KV_zero_both"]["delta_mse10_vs_E0"]
        k_op = max(m_res["K_only_zero_zop"]["delta_mse10_vs_E0"], 1e-8)
        k_ctx = max(m_res["K_only_zero_zctx"]["delta_mse10_vs_E0"], 1e-8)
        k_both = m_res["K_only_zero_both"]["delta_mse10_vs_E0"]
        m_res["redundancy_ratio_kv"] = round(d_both / (d_op + d_ctx), 3)
        m_res["redundancy_ratio_k_only"] = round(k_both / (k_op + k_ctx), 3)
        bm_out[ak] = m_res
        print(f"  [0E:{ak:20s}] E0={e0:.5f} zOp={m_res['KV_zero_zop']['delta_mse10_vs_E0']:+.5f} zCtx={m_res['KV_zero_zctx']['delta_mse10_vs_E0']:+.5f} zBoth={d_both:+.5f} redKV={m_res['redundancy_ratio_kv']:.3f}", flush=True)
        del bank, policy, cross_b, obs_all, demo_full, pad_full
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_all = {"strict_val_only": True, "n_val": int(n_val), "combination": bm_out, "elapsed_sec": round(time.monotonic() - t0, 1)}
    atomic_write_json(out_all, out_path)
    return out_path


def _run_phase0f_combo(arms: List[str], seed: int, device: torch.device, n_val: int = 1024) -> Path:
    out_dir = PHASE3_DIAG_DIR / "phase0f"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"d13_1_phase0f_seed{seed}.json"
    t0 = time.monotonic()
    orig_models = dict(p0f_mod.MODELS)
    active: List[str] = []
    for ak in arms:
        art = _arm_artifact(ak, seed=seed)
        cc = Path(art["chunk_cache"])
        cp = Path(art["s42_policy"]["combination"])
        if cc.is_file() and cp.is_file():
            p0f_mod.MODELS[ak] = {
                "label": art["label"],
                "short": art["short"],
                "chunk_cache": cc,
                "combo_policy_ckpt": cp,
                "chain_policy_ckpt": cp,  # unused for combination
            }
            active.append(ak)
    try:
        ref_bank = D2FrozenChunkS5Bank(
            benchmark="combination",
            chunk_cache_path=orig_models["d3_cell_reuse"]["chunk_cache"],
            device=torch.device("cpu"),
            seed=seed,
        )
        ep_gt = p0f_mod._load_stage_and_goal_gt("combination", ref_bank)
        meta = p0f_mod._load_rich_metadata("combination", ref_bank)
        n_use = min(n_val, ref_bank.num_val_cross_samples())
        valid_idx = ref_bank._val_eval_order[:n_use]
        q_eps = ref_bank.val_episodes[valid_idx].astype(np.int64)
        q_ks = ref_bank.val_ks[valid_idx].astype(np.int64)
        d_c1 = ref_bank.val_cross_a[valid_idx].astype(np.int64)
        d_wrong = ref_bank.val_wrong_demos[valid_idx].astype(np.int64)
        cond_idx = p0f_mod._build_condition_episode_indices("combination", ref_bank, ep_gt, meta, q_eps, q_ks, d_c1, d_wrong)

        q_macro_stage = np.zeros(n_use, dtype=np.int64)
        q_fine_stage = np.zeros(n_use, dtype=np.int64)
        q_is_trans = np.zeros(n_use, dtype=bool)
        q_rel_pos = np.zeros(n_use, dtype=np.float64)
        for i in range(n_use):
            qe, qk = int(q_eps[i]), int(q_ks[i])
            cm = qk // 4
            qgt = ep_gt[qe]
            Mq = len(qgt["chunk_stage"])
            q_macro_stage[i] = int(qgt["chunk_stage"][min(cm, Mq - 1)])
            q_fine_stage[i] = int(qgt["chunk_fine_stage"][min(cm, Mq - 1)])
            c_prev = int(qgt["chunk_stage"][max(0, min(cm - 1, Mq - 1))])
            c_next = int(qgt["chunk_stage"][min(cm + 1, Mq - 1)])
            q_is_trans[i] = (c_prev != q_macro_stage[i]) or (c_next != q_macro_stage[i])
            q_rel_pos[i] = float(cm) / max(Mq - 1, 1)

        c1_lens = ref_bank.chunk_lengths[torch.from_numpy(d_c1)].numpy()
        M_c1_max = int(c1_lens.max())
        c2_orig_mask = np.zeros((n_use, M_c1_max), dtype=bool)
        c3_orig_mask = np.zeros((n_use, M_c1_max), dtype=bool)
        rng_ch = np.random.default_rng(10602)
        k2_idx = {k: np.zeros((n_use, 2), dtype=np.int64) for k in ("c2", "c3", "c4", "c5", "c6_far", "c6_near", "c7")}
        for i in range(n_use):
            de1 = int(d_c1[i])
            st1 = ep_gt[de1]["chunk_stage"]
            qs = int(q_macro_stage[i])
            qr = float(q_rel_pos[i])
            pos_pool = np.where(st1 == qs)[0]
            neg_pool = np.where(st1 != qs)[0]
            k_m = max(1, min(len(pos_pool), len(neg_pool), 2))
            p_sel, _ = p0f_mod._pick_chunk_indices_for_query(st1, qs, qr, True, k_m, rng_ch)
            n_sel, _ = p0f_mod._pick_chunk_indices_for_query(st1, qs, qr, False, k_m, rng_ch)
            c2_orig_mask[i, p_sel] = True
            c3_orig_mask[i, n_sel] = True
            k2_idx["c2"][i], _ = p0f_mod._pick_chunk_indices_for_query(st1, qs, qr, True, 2, rng_ch)
            k2_idx["c3"][i], _ = p0f_mod._pick_chunk_indices_for_query(st1, qs, qr, False, 2, rng_ch)
            for ck in ("c4", "c5", "c6_far", "c6_near", "c7"):
                k2_idx[ck][i], _ = p0f_mod._pick_chunk_indices_for_query(
                    ep_gt[int(cond_idx[f"d_{ck}"][i])]["chunk_stage"], qs, qr, True, 2, rng_ch
                )

        a_c4_gt = p0f_mod._gather_counterfactual_gt_actions(ref_bank, ep_gt, cond_idx["d_c4"], q_macro_stage, q_rel_pos)
        gen = torch.Generator(device="cpu").manual_seed(12345)
        all_noise = torch.randn((n_use, 16, 10), generator=gen)
        shared_setup = {
            "q_eps": q_eps, "q_ks": q_ks, "d_c1": d_c1, "d_c4": cond_idx["d_c4"],
            "d_c5": cond_idx["d_c5"], "d_c6_far": cond_idx["d_c6_far"],
            "d_c6_near": cond_idx["d_c6_near"], "d_c7": cond_idx["d_c7"],
            "q_macro_stage": q_macro_stage, "q_fine_stage": q_fine_stage,
            "q_is_trans": q_is_trans, "ep_gt": ep_gt,
            "c2_orig_mask": c2_orig_mask, "c3_orig_mask": c3_orig_mask,
            "k2_idx": k2_idx, "a_c4_gt": a_c4_gt, "all_noise": all_noise,
        }
        del ref_bank
        bm_models = {ak: p0f_mod._eval_model_benchmark(ak, "combination", shared_setup, device) for ak in active}
    finally:
        p0f_mod.MODELS.clear()
        p0f_mod.MODELS.update(orig_models)

    out_all = {"strict_val_only": True, "n_val": n_use, "combination": {"models": bm_models}, "elapsed_sec": round(time.monotonic() - t0, 1)}
    atomic_write_json(out_all, out_path)
    return out_path


def main() -> None:
    ensure_d13_1_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+", default=["arm_a_d3_d3e0", "arm_b_d13_d13e0", "arm_c_d13_d3e0", "arm_d_d3_d13e0"])
    p.add_argument("--stages", nargs="+", default=["d63", "phase0e", "phase0f"])
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if "d63" in args.stages:
        d13_diag.D13_D63_DIR = PHASE3_DIAG_DIR / "d63"
        orig_resolve = d13_diag.resolve_model_artifacts
        orig_loader = d13_diag.load_frozen_d3_encoder
        d13_diag.resolve_model_artifacts = lambda mk, seed=42, milestone=None: _arm_artifact(mk, seed=seed) if mk in SWAP_ARMS else orig_resolve(mk, seed=seed, milestone=milestone)
        d13_diag.load_frozen_d3_encoder = lambda cp, device="cuda": next(
            (load_swapped_encoder(ak, device=device, seed=args.seed) for ak in SWAP_ARMS if f"{ak}_placeholder.pt" in str(cp)),
            None,
        ) or orig_loader(cp, device=device)
        for ak in args.arms:
            if not SWAP_ARMS[ak]["is_baseline"]:
                ph = PHASE3_CACHES_DIR / f"{ak}_placeholder.pt"
                if not ph.exists():
                    ph.write_text("swap_marker")
        print("[Phase3 Diag] Running D6.3 (swap arms C/D + baselines A/B)...", flush=True)
        d13_diag.run_d63_stage(args.arms, args.seed, device)
    if "phase0e" in args.stages:
        print("[Phase3 Diag] Running Phase 0E-KV (Combination)...", flush=True)
        _run_phase0e_combo(args.arms, args.seed, device)
    if "phase0f" in args.stages:
        print("[Phase3 Diag] Running Phase 0F (Combination)...", flush=True)
        _run_phase0f_combo(args.arms, args.seed, device)


if __name__ == "__main__":
    main()
