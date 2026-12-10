#!/usr/bin/env python3
"""E40 Cross-View Behavior Reuse Pretrainer.

Supports all 4 controlled 2x2 ablation variants branching from the exact same E37
Stage-1 4K checkpoint (`stage1_4000.pt`, Anchor E0 `sha=e0f56fbaf623d537`):
  - `e40_base` : CVC=False, CVR=False (Baseline: base LAM + anti-collapse)
  - `e40_a`    : CVC=True,  CVR=False (E40-A: + Cross-View Consistency)
  - `e40_b`    : CVC=True,  CVR=True  (E40-B: + Cross-View Consistency + Cross-View Reuse)
  - `e40_c`    : CVC=False, CVR=True  (E40-C: + Cross-View Reuse)

Old Future Reuse and Metric Loss are strictly OFF. Uses ONLY RGB and synchronized
DROID Left/Right external camera correspondence (strictly ZERO wrist camera in cross-view,
ZERO action/state/task labels, ZERO external teachers).

Supports stopping after short-run diagnostic (`--stop-after-step 8000`, i.e. 4K E40 steps)
with full resumable checkpoint (`step_8000_full.pt`) and seamless continuation to 24K.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e37.data import DATASET_NAMES, DEFAULT_PER_RANK_SPLITS, E37MultiSourceDataBank
from e37.model import module_sha256
from e37.pretrain import (
    _collect_rng_state,
    _compute_geom_torch,
    _restore_rng_state,
)

from e40 import (
    CVR_TAUS,
    DIAG_STOP_STEP,
    E37_STAGE1_CKPT,
    EXPECTED_E0_SHA256,
    FULL_STOP_STEP,
    STAGE1_START,
    VARIANT_SPECS,
    encoder_dir,
    ensure_dirs,
)
from e40.data import DROIDCrossViewSampler
from e40.model import E40CrossViewModel


@torch.inference_mode()
def calibrate_cvr_delta_v_rms(
    raw_model: E40CrossViewModel,
    cv_sampler: DROIDCrossViewSampler,
    seed: int = 40000,
) -> List[float]:
    """Calibrate fixed per-horizon RMS of ΔV(tau) = V(tau) - V(0) for tau in {4, 8, 15}
    on DROID train bank (strictly external Left/Right views only)."""
    rng = np.random.default_rng(seed)
    taus = list(CVR_TAUS)
    sq_sum = np.zeros(len(taus), dtype=np.float64)
    n_el = np.zeros(len(taus), dtype=np.float64)
    for _ in range(16):
        b = cv_sampler.sample_train_cross_view(128, rng, device=torch.device("cpu"))
        for key in ("cv_v_l1", "cv_v_r1", "cv_v_l2", "cv_v_r2"):
            v = b[key].float().numpy()  # (B, 16, 768)
            v0 = v[:, 0, :]
            for k, tau in enumerate(taus):
                dv = v[:, tau, :] - v0
                sq_sum[k] += float(np.sum(dv.astype(np.float64) ** 2))
                n_el[k] += float(dv.size)
    rms = [max(math.sqrt(sq_sum[k] / max(n_el[k], 1.0)), 1e-3) for k in range(len(taus))]
    raw_model.cvr_delta_v_rms.copy_(torch.tensor(rms, dtype=torch.float32, device=raw_model.cvr_delta_v_rms.device))
    return rms


def measure_e40_gradient_audit(
    raw_model: E40CrossViewModel,
    *,
    lam_term: torch.Tensor,
    cvc_term: torch.Tensor,
    cvr_term: torch.Tensor,
    reg_term: torch.Tensor,
) -> Dict[str, Any]:
    """Measure exact encoder gradient norms and pairwise cosines across E40 loss terms."""
    enc_params = [p for p in raw_model.local_encoder.parameters() if p.requires_grad]

    def _flat_grad(loss_t: torch.Tensor) -> Optional[torch.Tensor]:
        if not loss_t.requires_grad:
            return None
        grads = torch.autograd.grad(loss_t, enc_params, retain_graph=True, allow_unused=True)
        parts = [
            (g.detach().float().reshape(-1) if g is not None else torch.zeros_like(p, dtype=torch.float32).reshape(-1))
            for g, p in zip(grads, enc_params)
        ]
        return torch.cat(parts, dim=0)

    g_map = {
        "lam": _flat_grad(lam_term),
        "cvc": _flat_grad(cvc_term),
        "cvr": _flat_grad(cvr_term),
        "reg": _flat_grad(reg_term),
    }
    norms = {k: (round(float(v.norm().item()), 5) if v is not None else 0.0) for k, v in g_map.items()}
    tot_n = sum(norms.values())
    share = {k: round(100.0 * norms[k] / max(tot_n, 1e-12), 2) for k in norms}

    def _cos(a: Optional[torch.Tensor], b: Optional[torch.Tensor]) -> float:
        if a is None or b is None:
            return 0.0
        na = float(a.norm().item())
        nb = float(b.norm().item())
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return round(float(torch.dot(a, b).item() / (na * nb)), 4)

    return {
        "encoder_grad_norms": norms,
        "norm_share_pct": share,
        "pairwise_cosines": {
            "cvc_vs_cvr": _cos(g_map["cvc"], g_map["cvr"]),
            "cvc_vs_lam": _cos(g_map["cvc"], g_map["lam"]),
            "cvr_vs_lam": _cos(g_map["cvr"], g_map["lam"]),
            "cvc_vs_reg": _cos(g_map["cvc"], g_map["reg"]),
            "cvr_vs_reg": _cos(g_map["cvr"], g_map["reg"]),
        },
    }


@torch.inference_mode()
def evaluate_e40_validation(
    raw_model: E40CrossViewModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    val_cv: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, Any]:
    """Held-out validation across:
      1. DROID zero-wrist cross-view retrieval, within-episode time-match, delta alignment,
         and Cross-View Reuse donor ablation (True vs Null vs Random vs Time-Shuffled).
      2. Pooled 4-dataset dual-camera geometry (eRank, Aniso, Uniformity, xDS-kNN@1).
    """
    raw_model.eval()

    # ---- 1. DROID Zero-Wrist Cross-View Validation ----
    v_l1 = val_cv["cv_v_l1"].to(device).float()
    v_r1 = val_cv["cv_v_r1"].to(device).float()
    p1 = val_cv["cv_pad1"].to(device)
    v_l2 = val_cv["cv_v_l2"].to(device).float()
    v_r2 = val_cv["cv_v_r2"].to(device).float()
    p2 = val_cv["cv_pad2"].to(device)
    N_cv = v_l1.shape[0]

    def _enc_sv(v: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        outs = []
        for s in range(0, v.shape[0], 256):
            e = min(s + 256, v.shape[0])
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b = raw_model.encode_single_view(v[s:e], pad_mask=p[s:e])
            outs.append(raw_model.extract_z_op(b).float())
        return torch.cat(outs, dim=0)

    z_l1 = _enc_sv(v_l1, p1)
    z_r1 = _enc_sv(v_r1, p1)
    z_l2 = _enc_sv(v_l2, p2)
    z_r2 = _enc_sv(v_r2, p2)

    u_l1 = F.normalize(z_l1, dim=-1, eps=1e-6)
    u_r1 = F.normalize(z_r1, dim=-1, eps=1e-6)
    u_l2 = F.normalize(z_l2, dim=-1, eps=1e-6)
    u_r2 = F.normalize(z_r2, dim=-1, eps=1e-6)

    # State-level L <-> R retrieval (N_cv episodes)
    sim = u_l1 @ u_r1.T
    diag = torch.diag(sim)
    off = sim[~torch.eye(N_cv, device=device, dtype=torch.bool)]
    ar = torch.arange(N_cv, device=device)
    lr_r1 = float((sim.argmax(dim=1) == ar).float().mean().item()) * 100.0
    lr_r5 = float((torch.topk(sim, 5, dim=1).indices == ar[:, None]).any(dim=1).float().mean().item()) * 100.0
    ranks = (sim > diag[:, None]).sum(dim=1).float() + 1.0
    lr_mrr = float((1.0 / ranks).mean().item())

    # Same-episode time-matched vs time-mismatched (motion vs background!)
    pos1 = (u_l1 * u_r1).sum(dim=-1)
    pos2 = (u_l2 * u_r2).sum(dim=-1)
    neg12 = (u_l1 * u_r2).sum(dim=-1)
    neg21 = (u_l2 * u_r1).sum(dim=-1)
    temp_same = 0.5 * float((pos1.mean() + pos2.mean()).item())
    temp_mism = 0.5 * float((neg12.mean() + neg21.mean()).item())
    temp_2afc = 25.0 * float(
        (pos1 > neg12).float().mean().item()
        + (pos2 > neg21).float().mean().item()
        + (pos1 > neg21).float().mean().item()
        + (pos2 > neg12).float().mean().item()
    )

    # Delta consistency: Δz_L = z_L2 - z_L1 vs Δz_R = z_R2 - z_R1
    dlu = F.normalize(z_l2 - z_l1, dim=-1, eps=1e-6)
    dru = F.normalize(z_r2 - z_r1, dim=-1, eps=1e-6)
    dsim = dlu @ dru.T
    ddiag = torch.diag(dsim)
    delta_cos = float(ddiag.mean().item())
    delta_r1 = float((dsim.argmax(dim=1) == ar).float().mean().item()) * 100.0

    # Cross-View Reuse Donor Ablation (True vs Null vs Random vs Time-Shuffled Same-Ep)
    tau_idx = list(raw_model.cvr_taus)
    rms = raw_model.cvr_delta_v_rms.to(device=device, dtype=torch.float32).clamp_min(1e-3)[None, :, None]
    c_r1 = v_r1[:, 0, :]
    c_l1 = v_l1[:, 0, :]
    tgt_r1 = (v_r1[:, tau_idx, :] - c_r1[:, None, :]) / rms
    tgt_l1 = (v_l1[:, tau_idx, :] - c_l1[:, None, :]) / rms

    perm = torch.roll(ar, shifts=17)

    def _eval_donor_r2(z_don_for_r: torch.Tensor, z_don_for_l: torch.Tensor) -> Tuple[float, float]:
        pr = raw_model.cvr_predictor(c_r1, z_don_for_r)
        pl = raw_model.cvr_predictor(c_l1, z_don_for_l)
        vr = (tgt_r1 - tgt_r1.mean(dim=0, keepdim=True)).square().mean(dim=(0, 2)).clamp_min(1e-8)
        vl = (tgt_l1 - tgt_l1.mean(dim=0, keepdim=True)).square().mean(dim=(0, 2)).clamp_min(1e-8)
        r2_r = float((1.0 - (pr - tgt_r1).square().mean(dim=(0, 2)) / vr).mean().item())
        r2_l = float((1.0 - (pl - tgt_l1).square().mean(dim=(0, 2)) / vl).mean().item())
        cos_r = float(F.cosine_similarity(pr, tgt_r1, dim=-1, eps=1e-6).mean().item())
        cos_l = float(F.cosine_similarity(pl, tgt_l1, dim=-1, eps=1e-6).mean().item())
        return 0.5 * (r2_r + r2_l), 0.5 * (cos_r + cos_l)

    cvr_true_r2, cvr_true_cos = _eval_donor_r2(z_l1, z_r1)
    cvr_null_r2, cvr_null_cos = _eval_donor_r2(torch.zeros_like(z_l1), torch.zeros_like(z_r1))
    cvr_rand_r2, cvr_rand_cos = _eval_donor_r2(z_l1[perm], z_r1[perm])
    cvr_tshuf_r2, cvr_tshuf_cos = _eval_donor_r2(z_l2, z_r2)

    gm_cv = _compute_geom_torch(torch.cat([z_l1, z_r1], dim=0))

    # ---- 2. Multi-Source Dual-Camera Pooled Geometry ----
    per_ds: Dict[str, Any] = {}
    all_z, all_ep, all_ds = [], [], []
    for ds_name in DATASET_NAMES:
        pack = val_packs[ds_name]
        cc = pack["clip_curr"].to(device).float()
        pc = pack["pad_curr"].to(device)
        ep = pack["ep_ids"].to(device)
        ds = pack["ds_ids"].to(device)
        N = cc.shape[0]
        zl = []
        for s in range(0, N, 256):
            e = min(s + 256, N)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b = raw_model.encode_local_behavior(cc[s:e], pc[s:e])
            zl.append(raw_model.extract_z_op(b).float())
        Z_op = torch.cat(zl, dim=0)
        per_ds[ds_name] = _compute_geom_torch(Z_op)
        k_sub = min(256, N)
        all_z.append(Z_op[:k_sub])
        all_ep.append(ep[:k_sub])
        all_ds.append(ds[:k_sub])

    Z_pool = torch.cat(all_z, dim=0)
    ep_pool = torch.cat(all_ep, dim=0)
    ds_pool = torch.cat(all_ds, dim=0)
    pooled = _compute_geom_torch(Z_pool)
    zn = F.normalize(Z_pool, dim=-1, eps=1e-6)
    sim_p = (zn @ zn.T).masked_fill(ep_pool[:, None] == ep_pool[None, :], -1e9)
    xds_knn1 = round(float((ds_pool[sim_p.argmax(dim=-1)] != ds_pool).float().mean().item()) * 100.0, 2)

    return {
        "droid_zero_wrist": {
            "lr_r1_pct": round(lr_r1, 2),
            "lr_r5_pct": round(lr_r5, 2),
            "lr_mrr": round(lr_mrr, 4),
            "lr_same_cos": round(float(diag.mean().item()), 4),
            "lr_diff_cos": round(float(off.mean().item()), 4),
            "lr_margin": round(float(diag.mean().item() - off.mean().item()), 4),
            "temp_same_cos": round(temp_same, 4),
            "temp_mism_cos": round(temp_mism, 4),
            "temp_margin": round(temp_same - temp_mism, 4),
            "temp_2afc_pct": round(temp_2afc, 2),
            "delta_cos": round(delta_cos, 4),
            "delta_r1_pct": round(delta_r1, 2),
            "cv_erank": gm_cv["erank"],
            "cv_aniso": gm_cv["aniso"],
        },
        "cvr_val": {
            "r2_true": round(cvr_true_r2, 4),
            "r2_null": round(cvr_null_r2, 4),
            "r2_rand": round(cvr_rand_r2, 4),
            "r2_timeshuf": round(cvr_tshuf_r2, 4),
            "r2_gain_vs_null": round(cvr_true_r2 - cvr_null_r2, 4),
            "r2_gain_vs_rand": round(cvr_true_r2 - cvr_rand_r2, 4),
            "r2_gain_vs_timeshuf": round(cvr_true_r2 - cvr_tshuf_r2, 4),
            "cos_true": round(cvr_true_cos, 4),
            "cos_null": round(cvr_null_cos, 4),
            "cos_rand": round(cvr_rand_cos, 4),
            "cos_timeshuf": round(cvr_tshuf_cos, 4),
        },
        "per_dataset": per_ds,
        "pooled_erank_raw": pooled["erank"],
        "pooled_aniso_raw": pooled["aniso"],
        "pooled_unif_raw": pooled["unif_raw"],
        "pooled_xds_knn1_pct": xds_knn1,
    }


def _save_ema_snapshot(
    raw_model: E40CrossViewModel,
    config: Dict[str, Any],
    step: int,
    val_m: Dict[str, Any],
    out_path: Path,
) -> None:
    payload: Dict[str, Any] = {
        "stage": f"e40_{config['variant']}_step{step}_s{config['seed']}",
        "step": int(step),
        "local_encoder": {k: v.detach().cpu() for k, v in raw_model.local_encoder.state_dict().items()},
        "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
        "cvr_predictor": {k: v.detach().cpu() for k, v in raw_model.cvr_predictor.state_dict().items()},
        "config": config,
        "val_metrics": val_m,
    }
    atomic_torch_save(payload, out_path)


def _save_full_checkpoint(
    raw_model: E40CrossViewModel,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    data_rngs: List[np.random.Generator],
    config: Dict[str, Any],
    step: int,
    val_m: Dict[str, Any],
    out_path: Path,
) -> None:
    payload: Dict[str, Any] = {
        "stage": f"e40_{config['variant']}_step{step}_s{config['seed']}",
        "step": int(step),
        "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
        "local_encoder": {k: v.detach().cpu() for k, v in raw_model.local_encoder.state_dict().items()},
        "cvr_predictor": {k: v.detach().cpu() for k, v in raw_model.cvr_predictor.state_dict().items()},
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "rng_state": _collect_rng_state(data_rngs),
        "config": config,
        "val_metrics": val_m,
    }
    atomic_torch_save(payload, out_path)


def run_e40_pretraining(args: argparse.Namespace) -> Path:
    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    variant = str(args.variant)
    spec = VARIANT_SPECS[variant]
    run_dir = Path(args.output_dir) if args.output_dir is not None else encoder_dir(variant, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)

    stop_step = int(args.stop_after_step) if args.stop_after_step is not None else int(args.total_steps)
    target_ema = run_dir / ("last_ema.pt" if stop_step == int(args.total_steps) else f"step_{stop_step}_ema.pt")
    if args.skip_if_done and target_ema.is_file() and (run_dir / "metrics.json").is_file():
        print(f"[E40:{variant}] Skipping completed target {target_ema}", flush=True)
        return target_ema

    t0 = time.monotonic()
    bank = E37MultiSourceDataBank(warm_page_cache=bool(args.warm_page_cache))
    cv_sampler = DROIDCrossViewSampler(bank, min_time_sep=24)

    assert args.batch_size == 256, "E40 requires exact E37/E38 global LAM Batch=256!"
    lam_splits = tuple(2 * x for x in DEFAULT_PER_RANK_SPLITS)  # (212, 24, 12, 8)
    n_droid_lam = lam_splits[0]  # 212
    # Identical single-view exposure in base LAM across ALL 4 variants (second half of DROID = 106 clips)
    lam_mask_wrist_cpu = torch.zeros((args.batch_size,), dtype=torch.bool)
    lam_mask_wrist_cpu[n_droid_lam // 2 : n_droid_lam] = True

    val_packs = {
        b.name: b.gather_val_clips(max_clips=args.val_clips_per_ds, seed=37123, device=torch.device("cpu"))
        for b in bank.banks
    }
    val_cv = cv_sampler.gather_val_cross_view(n_eps=args.val_cv_eps, seed=40123, device=torch.device("cpu"))

    raw_model = E40CrossViewModel(
        use_cvc=bool(spec["use_cvc"]),
        use_cvr=bool(spec["use_cvr"]),
        init_seed=args.seed,
        state_dim=256,
        dropout=0.10,
        cvr_hidden_dim=1024,
    ).to(device)

    trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.95, 0.999),
        weight_decay=args.weight_decay,
    )
    e40_total_steps = int(args.total_steps) - int(STAGE1_START)
    assert e40_total_steps > 0
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, int(args.lr_warmup_steps), e40_total_steps)
    ema = EMAModel(
        trainable_params,
        decay=args.ema_decay,
        min_decay=0.0,
        update_after_step=0,
        use_ema_warmup=False,
        inv_gamma=1.0,
        power=0.75,
        foreach=True,
    ).to(device)

    seed_everything(args.seed + 40000)
    # 5 RNGs: 4 for multi-source LAM bank + 1 for DROID Cross-View sampler
    rngs = [np.random.default_rng(args.seed + 40500 + i) for i in range(5)]

    resume_path = Path(args.resume_from) if args.resume_from is not None else E37_STAGE1_CKPT
    assert resume_path.is_file(), f"Missing resume checkpoint: {resume_path}"
    pl = torch.load(resume_path, map_location="cpu", weights_only=False)
    is_e40_resume = "cvr_delta_v_rms" in pl["model"]

    if is_e40_resume:
        raw_model.load_state_dict(pl["model"], strict=True)
        ema.load_state_dict(pl["ema"])
        ema.to(device)
        optimizer.load_state_dict(pl["optimizer"])
        lr_scheduler.load_state_dict(pl["lr_scheduler"])
        if "rng_state" in pl:
            _restore_rng_state(pl["rng_state"], rngs)
        start_step = int(pl["step"])
        rms_list = [round(float(x), 6) for x in raw_model.cvr_delta_v_rms.cpu().tolist()]
    else:
        raw_model.load_e37_stage1_weights(pl["model"])
        # Re-sync EMA shadow parameters cleanly to exact Stage-1 initialized weights!
        ema = EMAModel(
            trainable_params,
            decay=args.ema_decay,
            min_decay=0.0,
            update_after_step=0,
            use_ema_warmup=False,
            inv_gamma=1.0,
            power=0.75,
            foreach=True,
        ).to(device)
        start_step = int(pl["step"])
        assert start_step == STAGE1_START, f"Expected Stage-1 start step {STAGE1_START}, got {start_step}"
        rms_list = [round(x, 6) for x in calibrate_cvr_delta_v_rms(raw_model, cv_sampler, seed=40000)]

    anchor_sha = module_sha256(raw_model.anchor_encoder)
    assert anchor_sha == EXPECTED_E0_SHA256, f"Anchor E0 SHA mismatch: {anchor_sha}"

    history: List[Dict[str, Any]] = []
    grad_history: List[Dict[str, Any]] = []
    if is_e40_resume and (run_dir / "metrics.json").is_file():
        old_m = json.loads((run_dir / "metrics.json").read_text())
        history = [h for h in old_m.get("history", []) if int(h["step"]) <= start_step]
        grad_history = [g for g in old_m.get("grad_audit_history", []) if int(g["step"]) <= start_step]

    config: Dict[str, Any] = {
        "experiment": "e40_cross_view_behavior_reuse",
        "variant": variant,
        "label": str(spec["label"]),
        "use_cvc": bool(spec["use_cvc"]),
        "use_cvr": bool(spec["use_cvr"]),
        "cvr_taus": list(CVR_TAUS),
        "cvr_delta_v_rms": rms_list,
        "seed": int(args.seed),
        "resume_from": str(resume_path),
        "anchor_e0_sha256": anchor_sha,
        "stage1_start": int(STAGE1_START),
        "total_steps": int(args.total_steps),
        "stop_after_step": stop_step,
        "eval_every": int(args.eval_every),
        "batch_size_lam": int(args.batch_size),
        "batch_eps_cv": int(args.cv_batch_eps),
        "lam_splits": {DATASET_NAMES[i]: int(lam_splits[i]) for i in range(4)},
        "lam_droid_masked_wrist_frac": 0.5,
        "old_future_reuse_enabled": False,
        "metric_loss_enabled": False,
        "dual_cam_anchor_enabled": bool(args.w_anchor > 0.0),
        "uses_external_teacher": False,
        "uses_actions_or_labels": False,
        "w_lam": float(args.w_lam),
        "w_cvc": float(args.w_cvc) if spec["use_cvc"] else 0.0,
        "w_cvr": float(args.w_cvr) if spec["use_cvr"] else 0.0,
        "w_reg": float(args.w_reg),
        "w_anchor": float(args.w_anchor),
        "cv_ramp_steps": int(args.cv_ramp_steps),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "clip_grad_norm": float(args.clip_grad_norm),
        "ema_decay": float(args.ema_decay),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[E40:{variant}/s{args.seed}] Ready in {time.monotonic()-t0:.1f}s | {config['device_name']} | "
        f"CVC={config['use_cvc']} CVR={config['use_cvr']} taus={CVR_TAUS} rms={rms_list} | "
        f"steps {start_step}->{stop_step} (sched_end={args.total_steps})",
        flush=True,
    )

    eval_steps = {stop_step, int(args.total_steps)}
    for st in range(start_step + args.eval_every, stop_step + 1, args.eval_every):
        eval_steps.add(st)

    acc_keys = (
        "lam", "cvc", "cvr", "reg", "tot",
        "cvc_same_cos", "cvc_temp_margin", "cvc_temp_acc", "cvc_lr_r1", "cvc_delta_cos",
        "cvr_r2", "cvr_null_r2", "cvr_r2_gain", "cvr_cos",
    )
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0
    wt0 = time.monotonic()
    t_train_start = time.monotonic()
    need_cv_data = bool(spec["use_cvc"] or spec["use_cvr"])

    def _fetch_cpu_batch() -> Tuple[Dict[str, torch.Tensor], Optional[Dict[str, torch.Tensor]]]:
        lam_b = bank.sample_batch(lam_splits, rngs[:4], torch.device("cpu"))
        cv_b = cv_sampler.sample_train_cross_view(args.cv_batch_eps, rngs[4], torch.device("cpu")) if need_cv_data else None
        return lam_b, cv_b

    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    next_batch_fut = prefetch_pool.submit(_fetch_cpu_batch)
    lam_mask_wrist_dev = lam_mask_wrist_cpu.to(device)

    for step in range(start_step + 1, stop_step + 1):
        raw_model.train()
        raw_model.state_encoder_ema.eval()
        raw_model.local_encoder_ema.eval()
        raw_model.anchor_encoder.eval()
        raw_model.reuse_module.eval()

        rel_step = step - STAGE1_START
        ramp = min(1.0, 0.2 + 0.8 * (rel_step / float(max(args.cv_ramp_steps, 1))))
        w_lam = float(args.w_lam)
        w_cvc = float(args.w_cvc) * ramp if spec["use_cvc"] else 0.0
        w_cvr = float(args.w_cvr) * ramp if spec["use_cvr"] else 0.0
        w_reg = float(args.w_reg)
        w_anchor = float(args.w_anchor)

        lam_cpu, cv_cpu = next_batch_fut.result()
        if step < stop_step:
            next_batch_fut = prefetch_pool.submit(_fetch_cpu_batch)
        lam_b = {k: v.to(device, non_blocking=True) for k, v in lam_cpu.items()}
        cv_b = {k: v.to(device, non_blocking=True) for k, v in cv_cpu.items()} if cv_cpu is not None else {}

        optimizer.zero_grad(set_to_none=True)
        out = raw_model(
            clip_curr=lam_b["clip_curr"].float(),
            pad_curr=lam_b["pad_curr"],
            clip_fut=lam_b["clip_fut"].float(),
            pad_fut=lam_b["pad_fut"],
            clip_neg=lam_b["clip_neg"].float(),
            pad_neg=lam_b["pad_neg"],
            lam_mask_wrist=lam_mask_wrist_dev,
            cv_v_l1=cv_b.get("cv_v_l1"),
            cv_v_r1=cv_b.get("cv_v_r1"),
            cv_pad1=cv_b.get("cv_pad1"),
            cv_v_l2=cv_b.get("cv_v_l2"),
            cv_v_r2=cv_b.get("cv_v_r2"),
            cv_pad2=cv_b.get("cv_pad2"),
            w_lam=w_lam,
            w_cvc=w_cvc,
            w_cvr=w_cvr,
            w_reg=w_reg,
            w_anchor=w_anchor,
        )
        total_loss = out["total_loss"]

        if step in eval_steps:
            g_diag = measure_e40_gradient_audit(
                raw_model,
                lam_term=out["weighted_lam"],
                cvc_term=out["weighted_cvc"],
                cvr_term=out["weighted_cvr"],
                reg_term=out["weighted_reg"],
            )
            grad_history.append({
                "step": step,
                "weights": {"w_lam": round(w_lam, 4), "w_cvc": round(w_cvc, 4), "w_cvr": round(w_cvr, 4), "w_reg": round(w_reg, 4)},
                "grad_audit": g_diag,
            })
            sh = g_diag["norm_share_pct"]
            cs = g_diag["pairwise_cosines"]
            print(
                f"  [GradAudit:{variant} step {step:5d}] "
                f"share%(lam/cvc/cvr/reg)={sh['lam']:.1f}/{sh['cvc']:.1f}/{sh['cvr']:.1f}/{sh['reg']:.1f} | "
                f"cos(cvc,cvr)={cs['cvc_vs_cvr']:+.3f} cos(cvc,lam)={cs['cvc_vs_lam']:+.3f} cos(cvr,lam)={cs['cvr_vs_lam']:+.3f}",
                flush=True,
            )
            atomic_write_json({"variant": variant, "audits": grad_history}, run_dir / "grad_audit.json")

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, args.clip_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(trainable_params)
        raw_model.update_internal_ema(decay=0.996)

        acc["lam"] += float(out["raw_lam"].item())
        acc["cvc"] += float(out["raw_cvc"].item())
        acc["cvr"] += float(out["raw_cvr"].item())
        acc["reg"] += float(out["raw_reg"].item())
        acc["tot"] += float(total_loss.item())
        acc["cvc_same_cos"] += float(out["cvc_stats"]["cvc_same_cos"].item())
        acc["cvc_temp_margin"] += float(out["cvc_stats"]["cvc_temp_margin"].item())
        acc["cvc_temp_acc"] += float(out["cvc_stats"]["cvc_temp_acc"].item())
        acc["cvc_lr_r1"] += float(out["cvc_stats"]["cvc_lr_r1"].item())
        acc["cvc_delta_cos"] += float(out["cvc_stats"]["cvc_delta_cos"].item())
        acc["cvr_r2"] += float(out["cvr_stats"]["cvr_r2"].item())
        acc["cvr_null_r2"] += float(out["cvr_stats"]["cvr_null_r2"].item())
        acc["cvr_r2_gain"] += float(out["cvr_stats"]["cvr_r2_gain"].item())
        acc["cvr_cos"] += float(out["cvr_stats"]["cvr_cos"].item())
        acc_n += 1

        if step in eval_steps:
            assert module_sha256(raw_model.anchor_encoder) == EXPECTED_E0_SHA256, "E0 reference mutated!"
            dt = time.monotonic() - wt0
            ema.store(trainable_params)
            ema.copy_to(trainable_params)
            val_m = evaluate_e40_validation(raw_model, val_packs, val_cv, device)

            if step == stop_step and stop_step != int(args.total_steps):
                _save_ema_snapshot(raw_model, config, step, val_m, run_dir / f"step_{step}_ema.pt")
            if step == int(args.total_steps):
                _save_ema_snapshot(raw_model, config, step, val_m, run_dir / "last_ema.pt")
            ema.restore(trainable_params)

            if step == stop_step and stop_step != int(args.total_steps):
                _save_full_checkpoint(
                    raw_model, ema, optimizer, lr_scheduler, rngs, config, step, val_m,
                    run_dir / f"step_{step}_full.pt",
                )
            if step == int(args.total_steps):
                _save_full_checkpoint(
                    raw_model, ema, optimizer, lr_scheduler, rngs, config, step, val_m,
                    run_dir / "last_full.pt",
                )

            rec = {
                "step": step,
                "elapsed_sec": round(time.monotonic() - t_train_start, 1),
                "train": {
                    "lam_loss": round(acc["lam"] / max(acc_n, 1), 5),
                    "cvc_loss": round(acc["cvc"] / max(acc_n, 1), 5),
                    "cvr_loss": round(acc["cvr"] / max(acc_n, 1), 5),
                    "reg_loss": round(acc["reg"] / max(acc_n, 1), 5),
                    "total_loss": round(acc["tot"] / max(acc_n, 1), 5),
                    "cvc_temp_margin": round(acc["cvc_temp_margin"] / max(acc_n, 1), 4),
                    "cvc_delta_cos": round(acc["cvc_delta_cos"] / max(acc_n, 1), 4),
                    "cvr_r2": round(acc["cvr_r2"] / max(acc_n, 1), 4),
                    "cvr_r2_gain": round(acc["cvr_r2_gain"] / max(acc_n, 1), 4),
                    "lr": float(lr_scheduler.get_last_lr()[0]),
                    "steps_per_sec": round(acc_n / max(dt, 1e-6), 2),
                },
                "val": val_m,
            }
            history.append(rec)
            atomic_write_json(
                {
                    "config": config,
                    "anchor_e0_sha256": anchor_sha,
                    "total_elapsed_sec": round(time.monotonic() - t_train_start, 1),
                    "history": history,
                    "grad_audit_history": grad_history,
                },
                run_dir / "metrics.json",
            )
            dzw = val_m["droid_zero_wrist"]
            cvv = val_m["cvr_val"]
            print(
                f"[E40:{variant} {step:5d}/{args.total_steps}] "
                f"lam={rec['train']['lam_loss']:.3f} cvc={rec['train']['cvc_loss']:.3f} cvr={rec['train']['cvr_loss']:.3f} | "
                f"valDR L↔R R@1={dzw['lr_r1_pct']:.1f}% temp2AFC={dzw['temp_2afc_pct']:.1f}%(m={dzw['temp_margin']:+.3f}) "
                f"Δcos={dzw['delta_cos']:+.3f}(R@1={dzw['delta_r1_pct']:.1f}%) | "
                f"CVR R²={cvv['r2_true']:+.3f}(vsNull={cvv['r2_gain_vs_null']:+.3f},vsTSh={cvv['r2_gain_vs_timeshuf']:+.3f}) | "
                f"eRank(pool/cv)={val_m['pooled_erank_raw']:.1f}/{dzw['cv_erank']:.1f} "
                f"aniso={val_m['pooled_aniso_raw']:.3f} | {rec['train']['steps_per_sec']:.2f}it/s",
                flush=True,
            )
            for k in acc:
                acc[k] = 0.0
            acc_n = 0
            wt0 = time.monotonic()

    prefetch_pool.shutdown(wait=False)
    print(f"[E40:{variant}/s{args.seed} DONE] -> {target_ema} in {time.monotonic()-t_train_start:.1f}s", flush=True)
    return target_ema


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", type=str, required=True, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--resume-from", type=Path, default=None)
    p.add_argument("--total-steps", type=int, default=FULL_STOP_STEP)
    p.add_argument("--stop-after-step", type=int, default=DIAG_STOP_STEP)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--val-clips-per-ds", type=int, default=512)
    p.add_argument("--val-cv-eps", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--cv-batch-eps", type=int, default=96)
    p.add_argument("--w-lam", type=float, default=0.50)
    p.add_argument("--w-cvc", type=float, default=0.80)
    p.add_argument("--w-cvr", type=float, default=1.50)
    p.add_argument("--w-reg", type=float, default=0.10)
    p.add_argument("--w-anchor", type=float, default=0.10)
    p.add_argument("--cv-ramp-steps", type=int, default=500)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-5)
    p.add_argument("--lr-warmup-steps", type=int, default=300)
    p.add_argument("--clip-grad-norm", type=float, default=0.5)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--warm-page-cache", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_e40_pretraining(parse_args())
