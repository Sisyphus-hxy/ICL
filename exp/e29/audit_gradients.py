"""E29 Step 1 — Loss & Gradient Audit + Weight Selection (Strictly Zero Held-Out Val Leakage).

Performs two essential pre-pilot checks mandated by E29 experimental discipline:
  1. Per-Loss Encoder Gradient Norm & Pairwise Cosine Alignment Audit:
       Computes exact gradients on `LocalBehaviorEncoder` parameters from:
         - L_LAM (unlabeled state-change + compact manifold)
         - L_CVGeo (cross-view canonical motion geometry, weighted by lambda_vid=0.25)
         - L_reuse (cross-demo reuse, weighted by lambda_r=0.25)
         - L_compat (unweighted raw S5 multi-factor directed compatibility ranking)
         - L_reg (unweighted raw unlabeled V100 spectral rank + anti-hubness regularization)
       Evaluates both at step=600 (immediately post-warmup) and step=2000 (mid-training)
       to check gradient magnitudes, ratios, and cosine alignment/conflict.
  2. Controlled Weight Sweep (2,000 steps on S5_cal_train 560 eps, evaluated ONLY on
     S5_cal_val 140 eps + unlabeled video val — ZERO held-out Val action leakage!):
       Sweeps (lambda_c, lambda_reg) on D_joint vs B_reuse (lambda_c=0) to ensure
       Compatibility improves cross-scene behavior alignment & action probe WITHOUT
       damaging CV-Geo geometry, effective rank, or state-change fidelity.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

from e5.train import atomic_write_json, seed_everything
from e16.video_relations import RichPairedBatchSampler, VideoMotionLocalBank
from e18.geometry_relations import LinearCVCCAEncoder, compute_weighted_displacement_loss
from e18.pretrain_e18 import evaluate_e18_video_validation

from . import (
    CV_GEO_CCA_CKPT,
    DEFAULT_DENSE_CACHE_DIR,
    E5_CACHE_DIR,
    E29_AUDIT_DIR,
    MOTION_CACHE_DIR,
    OP_DIM,
)
from .compat_data import S5StructuredCompatSampler, build_or_load_e29_s5_compat_cache
from .model import E29BehaviorModel
from .pretrain import evaluate_s5_cal_val_compat


def _flat_encoder_grad(model: E29BehaviorModel, loss: torch.Tensor) -> torch.Tensor:
    params = [p for p in model.local_encoder.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    parts = [
        (g.detach().float().reshape(-1) if g is not None else torch.zeros(p.numel(), device=p.device))
        for g, p in zip(grads, params)
    ]
    return torch.cat(parts, dim=0)


def measure_gradient_diagnostics(
    model: E29BehaviorModel,
    cv_geo_enc: LinearCVCCAEncoder,
    u_batch: Dict[str, Any],
    s5_batch: Dict[str, Any],
    *,
    lambda_vid: float = 0.25,
    lambda_reuse: float = 0.25,
    use_online_dir: bool = True,
) -> Dict[str, Any]:
    """Compute per-term LocalBehaviorEncoder gradient norms and pairwise cosines."""
    model.train()
    device = next(model.parameters()).device
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type=device.type, enabled=False)
    )

    with amp_ctx:
        b_u = model.encode_local_behavior(u_batch["clip_rgb"], u_batch["clip_pad_mask"])

    lam_loss, _ = model.urbe.compute_lam_loss(b_u, u_batch["clip_rgb"], u_batch["clip_pad_mask"], None)
    with torch.no_grad():
        u_cv, agree = cv_geo_enc.encode_canonical(u_batch["clip_motion"], u_batch["clip_pad_mask"])
        pw = torch.sigmoid((agree - 0.15) / 0.20)
    vid_loss, _ = compute_weighted_displacement_loss(b_u[:, :, :OP_DIM], u_cv, pair_weights=pw)

    reu_loss = b_u.new_zeros(())
    if model.reuse_module is not None:
        z_reuse = b_u[:, :, : model.urbe.reuse_dim]
        reu_loss, _ = model.reuse_module.forward_loss(
            z_reuse,
            z_reuse,
            u_batch["clip_rgb"],
            u_batch["clip_pad_mask"],
            u_batch["ep_ids"],
            task_ids=None,
            clip_motion=None,
            encoder_fn=model.encode_local_behavior,
            extract_pred_fn=(lambda b: b[:, :, : model.urbe.reuse_dim]),
            use_cycle=True,
            use_equiv=True,
        )

    reg_loss, _ = model.compute_unlabeled_compat_reg_loss(b_u, u_batch["ep_ids"])

    g_lam = _flat_encoder_grad(model, lam_loss)
    g_vid = _flat_encoder_grad(model, lambda_vid * vid_loss)
    g_reu = _flat_encoder_grad(model, lambda_reuse * reu_loss) if model.reuse_module is not None else torch.zeros_like(g_lam)
    g_reg_raw = _flat_encoder_grad(model, reg_loss)

    # Separate forward pass on S5 batch for clean gradient isolation
    with amp_ctx:
        b_s5 = model.encode_local_behavior(s5_batch["clip_rgb"], s5_batch["clip_pad_mask"])
    cmp_loss, cmp_stats = model.compute_compat_loss(b_s5, s5_batch, use_online_dir=use_online_dir)
    g_cmp_raw = _flat_encoder_grad(model, cmp_loss)

    vecs = {
        "lam": g_lam,
        "cvgeo_w": g_vid,
        "reuse_w": g_reu,
        "compat_raw": g_cmp_raw,
        "reg_raw": g_reg_raw,
        "base_sum": g_lam + g_vid + g_reu,
    }
    norms = {k: float(v.norm().item()) for k, v in vecs.items()}
    cosines: Dict[str, float] = {}
    keys = ["lam", "cvgeo_w", "reuse_w", "compat_raw", "reg_raw", "base_sum"]
    for i, ki in enumerate(keys):
        for kj in keys[i + 1 :]:
            ni = norms[ki]
            nj = norms[kj]
            c = float(torch.dot(vecs[ki], vecs[kj]).item() / max(ni * nj, 1e-12))
            cosines[f"{ki}__vs__{kj}"] = round(c, 5)

    return {
        "loss_values": {
            "lam": round(float(lam_loss.item()), 5),
            "cvgeo_raw": round(float(vid_loss.item()), 5),
            "reuse_raw": round(float(reu_loss.item()), 5),
            "compat_raw": round(float(cmp_loss.item()), 5),
            "reg_raw": round(float(reg_loss.item()), 5),
        },
        "compat_sublosses": {k: round(float(v.item()), 5) for k, v in cmp_stats.items()},
        "encoder_grad_norms": {k: round(v, 5) for k, v in norms.items()},
        "suggested_lambda_c_for_25pct_of_base": round(0.25 * norms["base_sum"] / max(norms["compat_raw"], 1e-8), 4),
        "suggested_lambda_reg_for_10pct_of_base": round(0.10 * norms["base_sum"] / max(norms["reg_raw"], 1e-8), 4),
        "pairwise_grad_cosines": cosines,
    }


def run_short_sweep_config(
    *,
    tag: str,
    use_reuse: bool,
    use_compat: bool,
    lambda_compat: float,
    lambda_reg: float,
    steps: int,
    bank: VideoMotionLocalBank,
    cv_geo_enc: LinearCVCCAEncoder,
    compat_cache: Dict[str, Any],
    device: torch.device,
    seed: int = 42,
    record_grad_audit: bool = False,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    model = E29BehaviorModel(
        use_reuse=use_reuse,
        use_compat=use_compat,
        init_seed=seed,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-4, betas=(0.95, 0.999), weight_decay=1e-5)
    unlabeled_sampler = RichPairedBatchSampler(bank, within_ep_frac=0.5, seed=seed, include_actions=False)
    s5_sampler = S5StructuredCompatSampler(compat_cache, split="cal_train", device=device, seed=seed) if use_compat else None

    def _inf():
        ep = 1
        while True:
            yield from unlabeled_sampler.iter_batches(ep, 256)
            ep += 1

    it = _inf()
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type=device.type, enabled=False)
    )

    grad_snapshots: Dict[str, Any] = {}
    geo_loss_acc = 0.0
    geo_cnt = 0

    for step in range(1, steps + 1):
        model.train()
        batch = next(it)
        assert batch["actions_10d"] is None
        warm = min(1.0, step / 500.0)
        lr = 2.0e-4 * min(1.0, step / 150.0)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if record_grad_audit and use_compat and step in (600, steps):
            s5_probe = s5_sampler.sample_batch(bank, n_anchors=32)
            grad_snapshots[f"step_{step}"] = measure_gradient_diagnostics(
                model, cv_geo_enc, batch, s5_probe, lambda_vid=0.25, lambda_reuse=0.25, use_online_dir=True
            )

        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            b_u = model.encode_local_behavior(batch["clip_rgb"], batch["clip_pad_mask"])

        lam_loss, _ = model.urbe.compute_lam_loss(b_u, batch["clip_rgb"], batch["clip_pad_mask"], None)
        with torch.no_grad():
            u_cv, agree = cv_geo_enc.encode_canonical(batch["clip_motion"], batch["clip_pad_mask"])
            pw = torch.sigmoid((agree - 0.15) / 0.20)
        vid_loss, _ = compute_weighted_displacement_loss(b_u[:, :, :OP_DIM], u_cv, pair_weights=pw)
        if step > steps - 200:
            geo_loss_acc += float(vid_loss.item())
            geo_cnt += 1

        reu_loss = b_u.new_zeros(())
        if use_reuse and model.reuse_module is not None:
            do_ce = step > 500
            zr = b_u[:, :, : model.urbe.reuse_dim]
            reu_loss, _ = model.reuse_module.forward_loss(
                zr, zr, batch["clip_rgb"], batch["clip_pad_mask"], batch["ep_ids"],
                task_ids=None, clip_motion=None,
                encoder_fn=model.encode_local_behavior if do_ce else None,
                extract_pred_fn=(lambda b: b[:, :, : model.urbe.reuse_dim]),
                use_cycle=do_ce, use_equiv=do_ce,
            )

        cmp_loss = b_u.new_zeros(())
        reg_loss = b_u.new_zeros(())
        if use_compat and model.compat_head is not None:
            assert s5_sampler is not None
            if lambda_reg > 0.0:
                reg_loss, _ = model.compute_unlabeled_compat_reg_loss(b_u, batch["ep_ids"])
            if lambda_compat > 0.0:
                s5_b = s5_sampler.sample_batch(bank, n_anchors=32)
                with amp_ctx:
                    b_s5 = model.encode_local_behavior(s5_b["clip_rgb"], s5_b["clip_pad_mask"])
                cmp_loss, _ = model.compute_compat_loss(b_s5, s5_b, use_online_dir=(step > 500))

        tot = (
            lam_loss
            + (0.25 * warm) * vid_loss
            + (0.25 * warm if use_reuse else 0.0) * reu_loss
            + (lambda_compat * warm) * cmp_loss
            + (lambda_reg * warm) * reg_loss
        )
        tot.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()

    val_vid = evaluate_e18_video_validation(model.urbe, bank, device)
    val_cal = evaluate_s5_cal_val_compat(model, bank, compat_cache, device)
    res = {
        "tag": tag,
        "use_reuse": use_reuse,
        "use_compat": use_compat,
        "lambda_compat": lambda_compat,
        "lambda_reg": lambda_reg,
        "steps": steps,
        "wall_sec": round(time.monotonic() - t0, 1),
        "last200_cvgeo_loss": round(geo_loss_acc / max(geo_cnt, 1), 5),
        "val_video": val_vid,
        "val_s5_cal_val": val_cal,
    }
    if grad_snapshots:
        res["grad_audit"] = grad_snapshots
    print(
        f"[E29 Audit:{tag}] {res['wall_sec']}s | dv_r2={val_vid['val_dv_r2']:.4f} "
        f"erank(f/op)={val_vid['erank_full']:.1f}/{val_vid['erank_op']:.1f} geo={res['last200_cvgeo_loss']:.4f} | "
        f"calval_r2={val_cal['calval_action_r2']:.4f} zop_d1={val_cal['calval_zop_d_act_t1']:.4f} "
        f"head_d1={val_cal.get('calval_head_d_act_t1', -1):.4f} ct1={val_cal.get('calval_head_ct_acc1', val_cal['calval_zop_ct_acc1']):.2f}%",
        flush=True,
    )
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu-resident-cache", action="store_true")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    args = p.parse_args()

    E29_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bank = VideoMotionLocalBank(
        e5_cache_dir=E5_CACHE_DIR,
        dense_cache_dir=DEFAULT_DENSE_CACHE_DIR,
        motion_cache_dir=MOTION_CACHE_DIR,
        device=device,
        resident_on_device=bool(args.gpu_resident_cache),
        seed=args.seed,
        train_episode_fraction=1.0,
        subset_seed=args.seed,
    )
    cv_pl = torch.load(CV_GEO_CCA_CKPT, map_location="cpu", weights_only=False)
    cv_geo_enc = LinearCVCCAEncoder(**cv_pl["config"]).to(device).eval()
    cv_geo_enc.load_state_dict(cv_pl["state_dict"], strict=True)
    for par in cv_geo_enc.parameters():
        par.requires_grad_(False)

    compat_cache = build_or_load_e29_s5_compat_cache(device=device, force=False)

    configs: List[Tuple[str, bool, bool, float, float, bool]] = [
        ("B_ref_lc0.00", True, False, 0.00, 0.00, False),
        ("D_lc0.05_lr0.05", True, True, 0.05, 0.05, False),
        ("D_lc0.15_lr0.05", True, True, 0.15, 0.05, True),
        ("D_lc0.30_lr0.05", True, True, 0.30, 0.05, False),
        ("D_lc0.60_lr0.05", True, True, 0.60, 0.05, False),
        ("D_lc0.15_lr0.00_noreg", True, True, 0.15, 0.00, False),
        ("D_lc0.15_lr0.15_hireg", True, True, 0.15, 0.15, False),
        ("C_lc0.15_lr0.05", False, True, 0.15, 0.05, True),
    ]

    my_configs = [c for i, c in enumerate(configs) if (i % args.num_shards) == args.shard_idx]
    results = []
    for tag, use_r, use_c, lc, lreg, rec_g in my_configs:
        res = run_short_sweep_config(
            tag=tag,
            use_reuse=use_r,
            use_compat=use_c,
            lambda_compat=lc,
            lambda_reg=lreg,
            steps=args.steps,
            bank=bank,
            cv_geo_enc=cv_geo_enc,
            compat_cache=compat_cache,
            device=device,
            seed=args.seed,
            record_grad_audit=rec_g,
        )
        results.append(res)
        atomic_write_json(res, E29_AUDIT_DIR / f"audit_{tag}.json")

    if args.num_shards == 1:
        atomic_write_json({"steps": args.steps, "seed": args.seed, "runs": results}, E29_AUDIT_DIR / "gradient_and_weight_audit.json")


if __name__ == "__main__":
    main()
