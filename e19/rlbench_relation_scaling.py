"""E19 Pillar 5: In-Domain RLBench-18 Relation Scaling Validation (Cross-Simulator Transfer of Scaling Law).

Tests whether the Relation Scaling Law (`M_pool in {0, 8, 32, 128, 255}`) holds natively on
a completely different simulator/robot/camera setup (RLBench-18, CoppeliaSim, 810 trajectories),
under BOTH:
  - Pure RGB (no motion loss, `PureReuse-Min` style)
  - 3D Metric RGB-D Scene Flow (`sceneflow_3d` + Sharp Reuse)
Evaluated strictly on held-out unseen RLBench tasks (12 train tasks -> 6 unseen tasks, 3 seeds):
  1%/10%/100% action probing R^2, Tier-2 3D editability ARR, zero-shot cross-task reuse error
  reduction, subgoal boundary AUC, and Zero-Leakage Visual ICL!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_write_json, seed_everything
from e12.action_attributes import pairwise_cosine_sim
from e12.eval_suite import _effective_rank_stats, _ridge_fit_predict
from e14.common import build_block_rms_features, fit_predict_scaled_ridge
from e16.video_relations import compute_clip_state_change_targets, compute_video_derived_displacement_loss
from e18 import GEN_CACHE_DIR
from e18.eval_generalization import _build_icl_pairs_rel_progress
from e18.eval_rlbench_3d_geo import RLBenchClipBank, _build_rlbench_tier2_quadruples, _extract_3d_clip_descriptor

from . import OUTPUT_ROOT, SEEDS_DEFAULT
from .models_e19 import E19URBEModel


def train_and_eval_rlb_scaling_point(
    bank: RLBenchClipBank,
    *,
    regime: str,
    pool_size: int,
    steps: int = 4000,
    batch_size: int = 256,
    seed: int = 42,
) -> Dict[str, Any]:
    seed_everything(seed)
    device = bank.device
    use_reuse = pool_size > 0
    model = E19URBEModel(
        compact_manifold=True,
        op_dim=384,
        use_reuse=use_reuse,
        top_k_donors=min(8, pool_size) if use_reuse else None,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        coverage_mode="cross_demo_unmasked",
        donor_pool_size=pool_size if use_reuse else None,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, betas=(0.95, 0.999), weight_decay=1e-5)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * steps)), steps)
    ema = EMAModel(model.parameters(), decay=0.995, min_decay=0.0, update_after_step=0, foreach=True).to(device)

    tr_ep, tr_fr = bank.split_starts["train"]
    rng = np.random.default_rng(seed + 19501)
    amp_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)

    t0 = time.monotonic()
    for step in range(1, steps + 1):
        model.train()
        idx = rng.integers(0, len(tr_ep), size=batch_size)
        b = bank.gather(tr_ep[idx], tr_fr[idx], include_actions=False)
        assert b["actions_7d"] is None
        warm = min(1.0, step / 250.0)

        opt.zero_grad(set_to_none=True)
        with amp_ctx:
            b_t = model.encode_local_behavior(b["clip_rgb"], b["clip_pad_mask"])
        l_lam, _ = model.compute_lam_loss(b_t, b["clip_rgb"], b["clip_pad_mask"])

        l_vid = b_t.new_zeros(())
        if regime == "sceneflow_3d":
            u3 = _extract_3d_clip_descriptor(b["clip_flow3d"], b["clip_pad_mask"])
            l_vid, _ = compute_video_derived_displacement_loss(b_t[:, :, :384], u3, norm_weight=0.25)

        l_reu = b_t.new_zeros(())
        if use_reuse and model.reuse_module is not None:
            z_op = b_t[:, :, :384]
            l_reu, _ = model.reuse_module.forward_loss(
                z_op, z_op, b["clip_rgb"], b["clip_pad_mask"], b["ep_ids"],
                use_cycle=False, use_equiv=False,
            )

        loss = l_lam + (0.25 * warm) * l_vid + (0.25 * warm) * l_reu
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        sched.step()
        ema.step(model.parameters())

    ema.copy_to(model.parameters())
    model.eval()

    # Evaluate on val+test clips (strictly held-out unseen tasks: 12 train -> 6 unseen tasks, 3 seeds!)
    vep = np.concatenate([bank.split_starts["val"][0], bank.split_starts["test"][0]])
    vfr = np.concatenate([bank.split_starts["val"][1], bank.split_starts["test"][1]])
    z_l, v0_l, a7_l = [], [], []
    with torch.inference_mode():
        for s in range(0, len(vep), 256):
            e = min(s + 256, len(vep))
            b = bank.gather(vep[s:e], vfr[s:e], include_actions=True)
            with amp_ctx:
                bt = model.encode_local_behavior(b["clip_rgb"], b["clip_pad_mask"])
            tg = compute_clip_state_change_targets(b["clip_rgb"], b["clip_pad_mask"])
            z_l.append(bt.float().cpu().numpy())
            v0_l.append(tg["v0"].reshape(e - s, -1).cpu().numpy())
            a7_l.append(b["actions_7d"].cpu().numpy())

    Z4 = np.concatenate(z_l, axis=0)
    Z_full = Z4.reshape(len(Z4), -1)
    Z_op = Z4[:, :, :384].reshape(len(Z4), -1)
    V0 = np.concatenate(v0_l, axis=0)
    A7 = np.concatenate(a7_l, axis=0)
    A7_f = A7.reshape(len(A7), -1)
    t_ids = bank.ep_task_ids[vep]

    # 3-seed strict unseen-task splits (12 -> 6 tasks)
    unique_t = np.unique(t_ids)
    p100_l, p10_l, p01_l, icl_r2_l = [], [], [], []
    for sd in SEEDS_DEFAULT:
        r = np.random.default_rng(sd + 19510)
        perm = r.permutation(unique_t)
        tr_t = set(perm[:12].tolist())
        tri = np.flatnonzero(np.array([int(t) in tr_t for t in t_ids]))
        tei = np.flatnonzero(np.array([int(t) not in tr_t for t in t_ids]))
        va = float(((A7_f[tei] - A7_f[tei].mean(0, keepdims=True)) ** 2).mean())

        pr100, al100 = _ridge_fit_predict(Z_full[tri], A7_f[tri], Z_full[tei], device=device)
        p100_l.append(float(1.0 - np.mean((pr100 - A7_f[tei]) ** 2) / max(va, 1e-12)))

        i10 = tri[r.choice(len(tri), size=max(16, int(0.1 * len(tri))), replace=False)]
        pr10, _ = _ridge_fit_predict(Z_full[i10], A7_f[i10], Z_full[tei], device=device)
        p10_l.append(float(1.0 - np.mean((pr10 - A7_f[tei]) ** 2) / max(va, 1e-12)))

        i01 = tri[r.choice(len(tri), size=max(8, int(0.01 * len(tri))), replace=False)]
        pr01, _ = _ridge_fit_predict(Z_full[i01], A7_f[i01], Z_full[tei], device=device)
        p01_l.append(float(1.0 - np.mean((pr01 - A7_f[tei]) ** 2) / max(va, 1e-12)))

        tr_q, tr_d = _build_icl_pairs_rel_progress(vep, vfr, bank.ep_lengths, t_ids, tri, max_pairs=1500, seed=sd)
        te_q, te_d = _build_icl_pairs_rel_progress(vep, vfr, bank.ep_lengths, t_ids, tei, max_pairs=800, seed=sd + 1)
        X_tr, X_ev = build_block_rms_features(
            [V0[tr_q] - V0[tr_d], V0[tr_q], Z_full[tr_d]],
            [[V0[te_q] - V0[te_d]], [V0[te_q]], [Z_full[te_d]]],
        )
        z_hat = fit_predict_scaled_ridge(X_tr, Z_full[tr_q], X_ev, device)[0][0]
        a_hat, _ = _ridge_fit_predict(Z_full[tri], A7_f[tri], z_hat, alphas=(al100,), device=device)
        vaq = float(((A7_f[te_q] - A7_f[te_q].mean(0, keepdims=True)) ** 2).mean())
        icl_r2_l.append(float(1.0 - np.mean((a_hat - A7_f[te_q]) ** 2) / max(vaq, 1e-12)))

    # Tier-2 3D Editability via Ridge decoder on held-out quadruples
    A1, A2, B1, B2 = _build_rlbench_tier2_quadruples(A7, t_ids, n_quads=160, seed=1831)
    # Fit Ridge decoder on non-B2 clips
    excl = set(B2.tolist())
    dec_tr = np.array([i for i in range(len(Z_full)) if i not in excl], dtype=np.int64)
    z_full_ar = Z_full[B1] + (Z_full[A2] - Z_full[A1])
    z_op_ar4 = Z4[B1].copy()
    z_op_ar4[:, :, :384] = Z4[B1, :, :384] + (Z4[A2, :, :384] - Z4[A1, :, :384])
    z_op_ar = z_op_ar4.reshape(len(B1), -1)

    p_b2, al = _ridge_fit_predict(Z_full[dec_tr], A7_f[dec_tr], Z_full[B2], device=device)
    p_b1, _ = _ridge_fit_predict(Z_full[dec_tr], A7_f[dec_tr], Z_full[B1], alphas=(al,), device=device)
    p_fa, _ = _ridge_fit_predict(Z_full[dec_tr], A7_f[dec_tr], z_full_ar, alphas=(al,), device=device)
    p_oa, _ = _ridge_fit_predict(Z_full[dec_tr], A7_f[dec_tr], z_op_ar, alphas=(al,), device=device)
    m_o = float(np.mean((p_b2 - A7_f[B2]) ** 2))
    m_b = float(np.mean((p_b1 - A7_f[B2]) ** 2))
    tier2_arr = float((m_b - np.mean((p_fa - A7_f[B2]) ** 2)) / max(m_b - m_o, 1e-8))
    op_arr = float((m_b - np.mean((p_oa - A7_f[B2]) ** 2)) / max(m_b - m_o, 1e-8))

    # Zero-shot cross-task reuse error reduction + subgoal boundary AUC
    r2 = np.random.default_rng(19520)
    sub = np.sort(r2.choice(len(Z_op), size=min(1024, len(Z_op)), replace=False))
    ct = t_ids[sub, None] != t_ids[None, sub]
    S_op = pairwise_cosine_sim(torch.from_numpy(Z_op[sub]).to(device)).cpu().numpy()
    j_op = np.argmax(np.where(ct, S_op, -2.0), axis=1)
    j_rn = np.array([r2.choice(np.flatnonzero(ct[i])) for i in range(len(sub))])
    mse_op = float(np.mean((A7[sub] - A7[sub][j_op]) ** 2))
    mse_rn = float(np.mean((A7[sub] - A7[sub][j_rn]) ** 2))
    reuse_red = float(100.0 * (mse_rn - mse_op) / max(mse_rn, 1e-8))

    er_f = float(_effective_rank_stats(Z_full[:2048], device=device)["erank_energy"])
    er_op = float(_effective_rank_stats(Z_op[:2048], device=device)["erank_energy"])

    res = {
        "regime": regime,
        "pool_size": int(pool_size),
        "seed": int(seed),
        "au_probe_100": float(np.mean(p100_l)),
        "au_probe_10": float(np.mean(p10_l)),
        "au_probe_01": float(np.mean(p01_l)),
        "au_icl_act_r2": float(np.mean(icl_r2_l)),
        "tier2_arr": tier2_arr,
        "op_edit_arr": op_arr,
        "ct_reuse_err_red_pct": reuse_red,
        "ct_top1_act7_mse": mse_op,
        "erank_full": er_f,
        "erank_op": er_op,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    print(
        f"[RLB-Scale {regime:12s} M={pool_size:3d} s={seed}] AU100={res['au_probe_100']:.3f} AU10={res['au_probe_10']:.3f} "
        f"Tier2={tier2_arr*100:5.1f}% OpEdit={op_arr*100:5.1f}% Reuse={reuse_red:5.1f}% erank={er_f:.1f}/{er_op:.1f} ({res['elapsed_sec']}s)",
        flush=True,
    )
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=OUTPUT_ROOT / "pillar5_rlbench_scaling")
    p.add_argument("--steps", type=int, default=4000)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bank = RLBenchClipBank(GEN_CACHE_DIR / "rlbench_18", device)

    results: List[Dict[str, Any]] = []
    for regime in ("pure_rgb", "sceneflow_3d"):
        for M in (0, 8, 32, 128, 255):
            r = train_and_eval_rlb_scaling_point(bank, regime=regime, pool_size=M, steps=args.steps, seed=42)
            results.append(r)
            atomic_write_json({"results": results}, args.out_dir / "rlbench_relation_scaling.json")


if __name__ == "__main__":
    main()
