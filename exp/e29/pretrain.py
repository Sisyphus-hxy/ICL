"""E29 Unified 2x2 Factorial Pretraining Engine.

Trains any cell of the 2x2 factorial (`A_base`, `B_reuse`, `C_compat`, `D_joint`):
    L = L_LAM + lambda_vid * L_CVGeo + lambda_r * L_reuse + lambda_c * L_compat + lambda_reg * L_reg

Strict Experimental Controls:
  1. Bit-identical `LocalBehaviorEncoder` (42.55M) initialization per seed across A/B/C/D.
  2. Bit-identical unlabeled 13,995-video minibatch stream (`RichPairedBatchSampler`,
     `assert batch["actions_10d"] is None` every single step!).
  3. Action/proprio compatibility supervision STRICTLY confined to S5 (700 eps, or 560
     `cal_train` eps in Pilot/Audit mode; ZERO U95 GT actions, ZERO Task/Layout IDs, ZERO Val/Test!).
  4. Saves snapshots with exact `local_encoder` key (100% drop-in compatible with E20/E21/E22/E24/E28)
     plus `compat_head` and full `model` state dicts.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e16.video_relations import RichPairedBatchSampler, VideoMotionLocalBank
from e18.geometry_relations import LinearCVCCAEncoder, compute_weighted_displacement_loss
from e18.pretrain_e18 import evaluate_e18_video_validation

from . import (
    CELL_SPECS,
    CV_GEO_CCA_CKPT,
    DEFAULT_DENSE_CACHE_DIR,
    E5_CACHE_DIR,
    FULL_PRETRAIN_STEPS,
    MOTION_CACHE_DIR,
    OP_DIM,
    encoder_run_dir,
)
from .compat_data import S5StructuredCompatSampler, build_or_load_e29_s5_compat_cache
from .model import E29BehaviorModel


def _save_e29_snapshot(
    model: E29BehaviorModel,
    config: Dict[str, Any],
    step: int,
    val_m: Dict[str, Any],
    out_path: Path,
) -> None:
    payload: Dict[str, Any] = {
        "stage": f"e29_{config['cell_key']}_s{config['seed']}",
        "step": int(step),
        "local_encoder": {k: v.detach().cpu() for k, v in model.local_encoder.state_dict().items()},
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": config,
        "val_metrics": val_m,
    }
    if model.reuse_module is not None:
        payload["reuse_module"] = {
            k: v.detach().cpu()
            for k, v in model.reuse_module.state_dict().items()
            if not k.startswith("queue_")
        }
    if model.compat_head is not None:
        payload["compat_head"] = {
            k: v.detach().cpu() for k, v in model.compat_head.state_dict().items()
        }
    atomic_torch_save(payload, out_path)


@torch.inference_mode()
def evaluate_s5_cal_val_compat(
    model: E29BehaviorModel,
    bank: VideoMotionLocalBank,
    compat_cache: Dict[str, Any],
    device: torch.device,
) -> Dict[str, float]:
    """Quick, leak-free compatibility & action-probe diagnostic strictly on `S5_cal_val` (140 eps)."""
    model.eval()
    tr = compat_cache["cal_train"]
    va = compat_cache["cal_val"]
    good_d_act = float(compat_cache["action_stats"]["seg_good_d_act"])

    def _encode_pack(pack: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        ep_np = pack["seg_ep_ids"].numpy()
        fr_np = pack["seg_frames"].numpy()
        n = len(ep_np)
        zop_list = []
        q_list = []
        k_list = []
        amp_ctx = (
            torch.autocast(device_type=device.type, dtype=torch.bfloat16)
            if device.type == "cuda"
            else torch.autocast(device_type=device.type, enabled=False)
        )
        for s in range(0, n, 512):
            e = min(s + 512, n)
            rich = bank.gather_rich_batch(ep_np[s:e], fr_np[s:e], include_actions=False)
            with amp_ctx:
                b = model.encode_local_behavior(rich["clip_rgb"], rich["clip_pad_mask"])
            z_op = b[:, :, :OP_DIM].float().reshape(e - s, -1)
            zop_list.append(F.normalize(z_op, dim=-1, eps=1e-6))
            if model.compat_head is not None:
                hq, hk = model.compat_head.project(z_op)
                qr, kr = model.compat_head.pack_retrieval_vectors(hq, hk)
                q_list.append(qr)
                k_list.append(kr)
        zop_all = torch.cat(zop_list, dim=0)
        if q_list:
            return zop_all, torch.cat(q_list, dim=0), torch.cat(k_list, dim=0)
        return zop_all, None, None

    z_tr, _, k_tr = _encode_pack(tr)
    z_va, q_va, _ = _encode_pack(va)

    phi_tr = tr["phi"].to(device=device, dtype=torch.float32)
    phi_va = va["phi"].to(device=device, dtype=torch.float32)
    gp_tr = tr["grip_phase"].to(device=device)
    gp_va = va["grip_phase"].to(device=device)
    ct_tr = tr["contact_state"].to(device=device)
    ct_va = va["contact_state"].to(device=device)

    def _eval_sim(sims: torch.Tensor, prefix: str) -> Dict[str, float]:
        t8 = torch.topk(sims, k=8, dim=1).indices
        t1 = t8[:, 0]
        d1 = torch.linalg.norm(phi_va - phi_tr[t1], dim=-1).mean().item()
        d8 = torch.linalg.norm(phi_va[:, None, :] - phi_tr[t8], dim=-1).mean().item()
        gp1 = (gp_va == gp_tr[t1]).float().mean().item()
        ct1 = (ct_va == ct_tr[t1]).float().mean().item()
        hit1 = ((torch.linalg.norm(phi_va - phi_tr[t1], dim=-1) <= good_d_act) & (gp_va == gp_tr[t1])).float().mean().item()
        return {
            f"{prefix}_d_act_t1": round(float(d1), 5),
            f"{prefix}_d_act_t8": round(float(d8), 5),
            f"{prefix}_gp_acc1": round(100.0 * float(gp1), 2),
            f"{prefix}_ct_acc1": round(100.0 * float(ct1), 2),
            f"{prefix}_compat_hit1": round(100.0 * float(hit1), 2),
        }

    out = _eval_sim(z_va @ z_tr.T, "calval_zop")
    if q_va is not None and k_tr is not None:
        out.update(_eval_sim(q_va @ k_tr.T, "calval_head"))

    # Quick Ridge Action R^2 on S5_cal_train -> S5_cal_val (zero Val leakage!)
    a_tr = tr["a7"].to(device=device, dtype=torch.float32).reshape(len(phi_tr), -1)
    a_va = va["a7"].to(device=device, dtype=torch.float32).reshape(len(phi_va), -1)
    X_tr = z_tr
    X_va = z_va
    mu_x = X_tr.mean(0, keepdim=True)
    mu_a = a_tr.mean(0, keepdim=True)
    Xc = X_tr - mu_x
    Ac = a_tr - mu_a
    gram = Xc.T @ Xc
    rhs = Xc.T @ Ac
    eye = torch.eye(gram.shape[0], device=device, dtype=torch.float32)
    W = torch.linalg.solve(gram + 10.0 * eye, rhs)
    pred = (X_va - mu_x) @ W + mu_a
    var_a = (a_va - a_va.mean(0, keepdim=True)).square().mean().clamp_min(1e-8)
    r2 = 1.0 - (pred - a_va).square().mean() / var_a
    out["calval_action_r2"] = round(float(r2.item()), 5)
    return out


def run_e29_pretraining(args: argparse.Namespace) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cell = CELL_SPECS[args.cell]
    run_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else encoder_run_dir(cell.key, args.seed, pilot=bool(args.pilot))
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (run_dir / "last_ema.pt").is_file() and (run_dir / "metrics.json").is_file():
        print(f"[E29 Pretrain] Skipping completed run: {run_dir}", flush=True)
        return run_dir / "last_ema.pt"

    seed_everything(args.seed)
    t0 = time.monotonic()
    bank = VideoMotionLocalBank(
        e5_cache_dir=args.e5_cache_dir,
        dense_cache_dir=args.dense_cache_dir,
        motion_cache_dir=args.motion_cache_dir,
        device=device,
        resident_on_device=bool(args.gpu_resident_cache),
        seed=args.seed,
        train_episode_fraction=1.0,
        subset_seed=args.seed,
    )
    print(
        f"[E29:{cell.key}/s{args.seed}] V100 bank ready: eps={len(bank.kept_train_episode_ids):,}, "
        f"starts={bank.num_train_samples():,}, dev={torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'} "
        f"in {time.monotonic()-t0:.1f}s",
        flush=True,
    )

    cv_ckpt = Path(args.cv_geo_ckpt)
    if not cv_ckpt.is_file():
        raise FileNotFoundError(f"LinearCVCCA checkpoint not found: {cv_ckpt}")
    cv_pl = torch.load(cv_ckpt, map_location="cpu", weights_only=False)
    cv_geo_enc = LinearCVCCAEncoder(**cv_pl["config"]).to(device).eval()
    cv_geo_enc.load_state_dict(cv_pl["state_dict"], strict=True)
    for p in cv_geo_enc.parameters():
        p.requires_grad_(False)

    compat_cache = build_or_load_e29_s5_compat_cache(device=device, force=False)
    s5_sampler: Optional[S5StructuredCompatSampler] = None
    if cell.use_compat:
        s5_sampler = S5StructuredCompatSampler(
            compat_cache,
            split=args.s5_split,
            device=device,
            seed=args.seed,
        )

    model = E29BehaviorModel(
        use_reuse=cell.use_reuse,
        use_compat=cell.use_compat,
        init_seed=args.seed,
        top_k_donors=16,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        max_skew_alpha=args.max_skew_alpha,
        dropout=0.10,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.95, 0.999),
        weight_decay=args.weight_decay,
    )
    total_steps = int(args.total_steps)
    warmup_steps = max(1, int(args.lr_warmup_proportion * total_steps))
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    ema = EMAModel(
        model.parameters(),
        decay=args.ema_decay,
        min_decay=0.0,
        update_after_step=0,
        use_ema_warmup=False,
        inv_gamma=1.0,
        power=0.75,
        foreach=True,
    ).to(device)

    # Bit-identical unlabeled V100 video stream across ALL 4 cells A, B, C, D!
    unlabeled_sampler = RichPairedBatchSampler(bank, within_ep_frac=0.5, seed=args.seed, include_actions=False)

    lambda_r_eff = float(args.lambda_reuse) if cell.use_reuse else 0.0
    lambda_c_eff = float(args.lambda_compat) if cell.use_compat else 0.0
    lambda_reg_eff = float(args.lambda_reg) if cell.use_compat else 0.0

    config: Dict[str, Any] = {
        "experiment": "e29_transferability_aligned_encoder",
        "cell_key": cell.key,
        "cell_label": cell.short_label,
        "display_name": cell.display_name,
        "pilot": bool(args.pilot),
        "use_reuse": cell.use_reuse,
        "use_compat": cell.use_compat,
        "uses_u95_actions": False,
        "uses_u95_task_or_layout": False,
        "s5_split": args.s5_split if cell.use_compat else "none",
        "s5_action_supervision": bool(cell.use_compat),
        "cv_geo_ckpt": str(cv_ckpt),
        "lambda_vid": float(args.lambda_vid),
        "lambda_reuse": lambda_r_eff,
        "lambda_compat": lambda_c_eff,
        "lambda_reg": lambda_reg_eff,
        "max_skew_alpha": float(args.max_skew_alpha),
        "compat_n_anchors": int(args.compat_n_anchors),
        "compat_every": int(args.compat_every),
        "num_train_episodes": len(bank.kept_train_episode_ids),
        "num_train_starts": bank.num_train_samples(),
        "batch_size": int(args.batch_size),
        "total_steps": total_steps,
        "eval_every": int(args.eval_every),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "rel_warmup_steps": int(args.rel_warmup_steps),
        "clip_grad_norm": float(args.clip_grad_norm),
        "ema_decay": float(args.ema_decay),
        "seed": int(args.seed),
        "encoder_params": sum(p.numel() for p in model.local_encoder.parameters()),
        "compat_head_params": sum(p.numel() for p in model.compat_head.parameters()) if model.compat_head is not None else 0,
        "total_pretrain_params": sum(p.numel() for p in model.parameters()),
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[E29:{cell.key}/s{args.seed}] Params: enc={config['encoder_params']/1e6:.2f}M, "
        f"compat_head={config['compat_head_params']/1e6:.2f}M, total={config['total_pretrain_params']/1e6:.2f}M | "
        f"lam(vid/r/c/reg)=({args.lambda_vid}/{lambda_r_eff}/{lambda_c_eff}/{lambda_reg_eff}) | "
        f"steps={total_steps} s5_split={config['s5_split']}",
        flush=True,
    )

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type=device.type, enabled=False)
    )

    def _inf_batches() -> Iterator[Dict[str, Optional[torch.Tensor]]]:
        ep = 1
        while True:
            yield from unlabeled_sampler.iter_batches(ep, args.batch_size)
            ep += 1

    batch_iter = _inf_batches()
    step = 0
    best_dv_mse = float("inf")
    best_step = 0
    history: List[Dict[str, Any]] = []
    wt0 = time.monotonic()
    acc = {"lam": 0.0, "vid": 0.0, "reu": 0.0, "cmp": 0.0, "reg": 0.0, "tot": 0.0}
    acc_n = 0

    while step < total_steps:
        model.train()
        batch = next(batch_iter)
        # Hard zero-leakage invariant on U95/V100 video stream!
        assert batch["actions_10d"] is None, "Action tensor leaked into unlabeled video stream!"
        step += 1

        warm = (
            step / float(args.rel_warmup_steps)
            if (args.rel_warmup_steps > 0 and step <= args.rel_warmup_steps)
            else 1.0
        )
        cur_lvid = float(args.lambda_vid) * warm
        cur_lreu = lambda_r_eff * warm
        cur_lcmp = lambda_c_eff * warm
        cur_lreg = lambda_reg_eff * warm

        optimizer.zero_grad(set_to_none=True)

        # 1. Unlabeled V100 branch (100% shared across A/B/C/D)
        with amp_ctx:
            b_u = model.encode_local_behavior(batch["clip_rgb"], batch["clip_pad_mask"])

        lam_loss, stats = model.urbe.compute_lam_loss(
            b_u, batch["clip_rgb"], batch["clip_pad_mask"], None
        )

        vid_loss = b_u.new_zeros(())
        if cur_lvid > 0.0:
            with torch.no_grad():
                u_cv, agree = cv_geo_enc.encode_canonical(batch["clip_motion"], batch["clip_pad_mask"])
                pw = torch.sigmoid((agree - 0.15) / 0.20)
            z_op_u = b_u[:, :, : model.op_dim]
            vid_loss, vs = compute_weighted_displacement_loss(z_op_u, u_cv, pair_weights=pw)
            stats.update({f"geo_{k}": v for k, v in vs.items()})

        reu_loss = b_u.new_zeros(())
        if model.reuse_module is not None and cur_lreu > 0.0:
            do_cyc = step > args.rel_warmup_steps
            do_eq = step > args.rel_warmup_steps
            z_reuse = b_u[:, :, : model.urbe.reuse_dim]
            reu_loss, rs = model.reuse_module.forward_loss(
                z_reuse,
                z_reuse,
                batch["clip_rgb"],
                batch["clip_pad_mask"],
                batch["ep_ids"],
                task_ids=None,  # ZERO task metadata!
                clip_motion=None,
                encoder_fn=model.encode_local_behavior if do_cyc else None,
                extract_pred_fn=(lambda b: b[:, :, : model.urbe.reuse_dim]),
                use_cycle=do_cyc,
                use_equiv=do_eq,
            )
            stats.update(rs)

        # 2. Sparse S5 Compatibility + Unlabeled V100 Regularization (C & D only)
        cmp_loss = b_u.new_zeros(())
        reg_loss = b_u.new_zeros(())
        if cell.use_compat and model.compat_head is not None and (step % args.compat_every == 0):
            assert s5_sampler is not None
            if cur_lreg > 0.0:
                reg_loss, reg_s = model.compute_unlabeled_compat_reg_loss(b_u, batch["ep_ids"])
                stats.update(reg_s)
            if cur_lcmp > 0.0:
                s5_b = s5_sampler.sample_batch(bank, n_anchors=args.compat_n_anchors)
                with amp_ctx:
                    b_s5 = model.encode_local_behavior(s5_b["clip_rgb"], s5_b["clip_pad_mask"])
                cmp_loss, cmp_s = model.compute_compat_loss(
                    b_s5,
                    s5_b,
                    use_online_dir=(step > args.rel_warmup_steps),
                )
                stats.update(cmp_s)

        total_loss = (
            lam_loss
            + cur_lvid * vid_loss
            + cur_lreu * reu_loss
            + cur_lcmp * cmp_loss
            + cur_lreg * reg_loss
        )
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(model.parameters())

        acc["lam"] += float(lam_loss.item())
        acc["vid"] += float(vid_loss.item())
        acc["reu"] += float(reu_loss.item())
        acc["cmp"] += float(cmp_loss.item())
        acc["reg"] += float(reg_loss.item())
        acc["tot"] += float(total_loss.item())
        acc_n += 1

        need_eval = (step % args.eval_every == 0) or (step == total_steps)
        if need_eval:
            dt = time.monotonic() - wt0
            ema.store(model.parameters())
            ema.copy_to(model.parameters())
            val_m = evaluate_e18_video_validation(model.urbe, bank, device)
            if args.eval_cal_val:
                val_m.update(evaluate_s5_cal_val_compat(model, bank, compat_cache, device))
            if val_m["val_dv_mse"] < best_dv_mse or best_step == 0:
                best_dv_mse = val_m["val_dv_mse"]
                best_step = step
                _save_e29_snapshot(model, config, step, val_m, run_dir / "best.pt")
            if step == total_steps:
                _save_e29_snapshot(model, config, step, val_m, run_dir / "last_ema.pt")
            ema.restore(model.parameters())

            rec = {
                "step": step,
                "train": {
                    "lam_loss": acc["lam"] / max(acc_n, 1),
                    "vid_loss": acc["vid"] / max(acc_n, 1),
                    "reuse_loss": acc["reu"] / max(acc_n, 1),
                    "compat_loss": acc["cmp"] / max(acc_n, 1),
                    "reg_loss": acc["reg"] / max(acc_n, 1),
                    "total_loss": acc["tot"] / max(acc_n, 1),
                    "lr": float(lr_scheduler.get_last_lr()[0]),
                    "steps_per_sec": round(acc_n / max(dt, 1e-6), 2),
                    "stats": {k: float(v.item()) for k, v in stats.items()},
                },
                "val": val_m,
            }
            history.append(rec)
            atomic_write_json(
                {"config": config, "best_step": best_step, "best_dv_mse": best_dv_mse, "history": history},
                run_dir / "metrics.json",
            )
            cv_str = (
                f" calval_r2={val_m['calval_action_r2']:.4f} zop_d1={val_m['calval_zop_d_act_t1']:.4f}"
                if "calval_action_r2" in val_m
                else ""
            )
            print(
                f"[E29:{cell.key}/s{args.seed} {step:5d}/{total_steps}] "
                f"lam={rec['train']['lam_loss']:.4f} vid={rec['train']['vid_loss']:.4f} "
                f"reu={rec['train']['reuse_loss']:.4f} cmp={rec['train']['compat_loss']:.4f} "
                f"reg={rec['train']['reg_loss']:.4f} | dv_r2={val_m['val_dv_r2']:.4f} "
                f"erank(f/op/rs)={val_m['erank_full']:.1f}/{val_m['erank_op']:.1f}/{val_m['erank_res']:.1f}"
                f"{cv_str} | {rec['train']['steps_per_sec']:.1f}it/s",
                flush=True,
            )
            wt0 = time.monotonic()
            for k in acc:
                acc[k] = 0.0
            acc_n = 0

    print(f"[E29:{cell.key}/s{args.seed}] Done -> {run_dir / 'last_ema.pt'}", flush=True)
    return run_dir / "last_ema.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cell", type=str, required=True, choices=list(CELL_SPECS.keys()))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--s5-split", type=str, default="s5_all", choices=("cal_train", "s5_all"))
    p.add_argument("--lambda-vid", type=float, default=0.25)
    p.add_argument("--lambda-reuse", type=float, default=0.25)
    p.add_argument("--lambda-compat", type=float, default=0.15)
    p.add_argument("--lambda-reg", type=float, default=0.05)
    p.add_argument("--max-skew-alpha", type=float, default=0.10)
    p.add_argument("--compat-n-anchors", type=int, default=32)
    p.add_argument("--compat-every", type=int, default=1)
    p.add_argument("--rel-warmup-steps", type=int, default=500)
    p.add_argument("--cv-geo-ckpt", type=Path, default=CV_GEO_CCA_CKPT)
    p.add_argument("--e5-cache-dir", type=Path, default=E5_CACHE_DIR)
    p.add_argument("--dense-cache-dir", type=Path, default=DEFAULT_DENSE_CACHE_DIR)
    p.add_argument("--motion-cache-dir", type=Path, default=MOTION_CACHE_DIR)
    p.add_argument("--gpu-resident-cache", action="store_true")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--total-steps", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--eval-every", type=int, default=4023)
    p.add_argument("--eval-cal-val", action="store_true")
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-5)
    p.add_argument("--lr-warmup-proportion", type=float, default=0.05)
    p.add_argument("--clip-grad-norm", type=float, default=0.5)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_e29_pretraining(parse_args())
