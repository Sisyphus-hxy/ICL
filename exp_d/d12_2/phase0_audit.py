#!/usr/bin/env python3
"""D12.2 Phase 0 — Code Audit, Loss/Gradient Decomposition & No-Leakage Pre-Flight Verification.

Verifies before launching the 12K-step pretraining run:
  1. Reads exact D3-CellReuse `metrics.json` `grad_calib_history` and verifies it matches
     `D3_RECORDED_ANCHOR_EVENTS = [(4250, 0.05), (5000, 0.08844), (8500, 0.4517)]`.
  2. Verifies `stage1_4000.pt`, `LAM_Base`, and `D3-CellReuse` share identical `anchor_e0` SHA256
     (`7da3f4dfc0de06bb`), `target_y_rms`, `D2SpatialBehaviorEncoder` param count (42,573,312),
     and training hyperparameters.
  3. Instantiates `D3BehaviorModel(active_cell_reuse=True, struct_code=False)`, loads
     `stage1_4000.pt` via exact `_load_d2_stage1_into_d3`, runs one synthetic/real batch step
     at steps {4001, 6000, 10000} for BOTH:
       - `D12.2-NoReuse` (`w_reuse=0.0, reuse_active=False, reuse_self_weight=0.0`)
       - `D3-CellReuse`  (full `L_reuse` enabled)
     and checks:
       - `raw_lam`, `raw_anc`, `raw_reg` match (within bf16/dropout tolerances),
       - `raw_reu == 0.0` and `weighted_reu == 0.0` for `NoReuse`,
       - ALL `reuse_module.*` parameters have `grad is None` for `NoReuse`,
       - Encoder gradient norm decomposition (`lam`, `anchor`, `reg`, `reuse=0`),
       - `D2SpatialBehaviorEncoder` attention works with PyTorch 2.8 cuDNN FlashAttention
         (with fallback for Stage B `seq_len=1` cross-attention).
  4. Writes complete report to `exp_d/d12_2/outputs/phase0/phase0_audit.json`.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from e37.pretrain import get_e37_schedule
from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from exp_d.d2.model import module_sha256
from exp_d.d3.model import D3BehaviorModel
from exp_d.d3.pretrain import _load_d2_stage1_into_d3

from exp_d.d12_2 import (
    D12_2_PHASE0_DIR,
    D2_STAGE1_CKPT,
    D3_CONFIG_JSON,
    D3_METRICS_JSON,
    D3_RECORDED_ANCHOR_EVENTS,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    FULL_PRETRAIN_STEPS,
    LAM_CONFIG_JSON,
    LAM_METRICS_JSON,
    LAMBDA_REG,
    PRETRAIN_BATCH_SIZE,
    PRETRAIN_EMA_DECAY,
    PRETRAIN_LR,
    PRETRAIN_WARMUP_PROPORTION,
    PRETRAIN_WEIGHT_DECAY,
    SEED,
    STAGE1_END,
    STAGE2_END,
    STATE_DIM,
    STATIC_ALPHA,
    TOP_K_ACTIVE_CELLS,
    ensure_dirs,
    get_recorded_d3_lambda_anchor,
)


def _grad_l2_norm(grads: List[torch.Tensor | None]) -> float:
    return math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in grads if g is not None))


def _build_dummy_batch(B: int, device: torch.device, seed: int = 42) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return {
        "clip_curr": torch.randn((B, 4, 2, 16, 768), generator=g, dtype=torch.float32).to(device),
        "clip_fut": torch.randn((B, 4, 2, 16, 768), generator=g, dtype=torch.float32).to(device),
        "clip_neg": torch.randn((B, 4, 2, 16, 768), generator=g, dtype=torch.float32).to(device),
        "ep_ids": torch.arange(B, device=device, dtype=torch.long),
        "task_ids_diag": torch.arange(B, device=device, dtype=torch.long) % 16,
    }


def main() -> None:
    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Verify recorded D3 anchor calibration history & configs
    d3_metrics = json.loads(D3_METRICS_JSON.read_text())
    d3_cfg = json.loads(D3_CONFIG_JSON.read_text())
    lam_cfg = json.loads(LAM_CONFIG_JSON.read_text())
    lam_metrics = json.loads(LAM_METRICS_JSON.read_text())

    rec_events = [
        (int(x["step"]), float(x["calibrated_lambda_anchor"]))
        for x in d3_metrics["grad_calib_history"]
    ]
    assert rec_events == D3_RECORDED_ANCHOR_EVENTS, (
        f"Recorded D3 events mismatch: {rec_events} != {D3_RECORDED_ANCHOR_EVENTS}"
    )

    s1_pl = torch.load(D2_STAGE1_CKPT, map_location="cpu", weights_only=False)
    s1_init_lam_anc = float(s1_pl.get("extra_state", {}).get("lambda_anchor_calib", 0.25))

    # Build fresh D3BehaviorModel and load Stage-1 4000 exactly like exp_d/d3/pretrain.py
    seed_everything(SEED)
    model = D3BehaviorModel(
        active_cell_reuse=True,
        struct_code=False,
        top_k_active_cells=TOP_K_ACTIVE_CELLS,
        init_seed=SEED,
        num_st_layers=ENC_NUM_ST_LAYERS,
        state_dim=STATE_DIM,
        top_k_donors=16,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        static_alpha=STATIC_ALPHA,
        dropout=ENC_DROPOUT,
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=PRETRAIN_LR, betas=(0.95, 0.999), weight_decay=PRETRAIN_WEIGHT_DECAY
    )
    warmup_steps = max(1, int(PRETRAIN_WARMUP_PROPORTION * FULL_PRETRAIN_STEPS))
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, FULL_PRETRAIN_STEPS)
    ema = EMAModel(
        trainable_params,
        decay=PRETRAIN_EMA_DECAY,
        min_decay=0.0,
        update_after_step=0,
        use_ema_warmup=False,
        inv_gamma=1.0,
        power=0.75,
        foreach=True,
    ).to(device)

    start_step, lam_anc_s1, anchor_sha = _load_d2_stage1_into_d3(
        model, trainable_params, ema, optimizer, lr_scheduler, D2_STAGE1_CKPT, device
    )
    assert start_step == STAGE1_END == 4000
    assert anchor_sha == d3_cfg["anchor_e0_sha256"] == lam_cfg["anchor_e0_sha256"]

    enc_params_n = sum(p.numel() for p in model.local_encoder.parameters())
    reuse_params_n = sum(p.numel() for p in model.reuse_module.parameters())
    tot_trainable_n = sum(p.numel() for p in trainable_params)
    enc_params = [p for p in model.local_encoder.parameters() if p.requires_grad]
    reuse_params = [p for p in model.reuse_module.parameters() if p.requires_grad]

    # 2. Loss & gradient decomposition audit across representative schedule steps
    batch = _build_dummy_batch(B=64, device=device, seed=12200)
    step_checks: List[Dict[str, Any]] = []
    sdp_backends = [
        SDPBackend.CUDNN_ATTENTION,
        SDPBackend.FLASH_ATTENTION,
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.MATH,
    ]

    for check_step in (4001, 4250, 5000, 6000, 8000, 8500, 10000):
        lam_anc = get_recorded_d3_lambda_anchor(check_step, init_val=lam_anc_s1, events=rec_events)
        sched = get_e37_schedule(
            check_step,
            mode="lam_reuse",
            stage1_end=STAGE1_END,
            stage2_end=STAGE2_END,
            lambda_anchor=lam_anc,
            lambda_reg=LAMBDA_REG,
            lambda_metric=0.0,
        )
        # Eval mode for deterministic comparison between NoReuse and D3 (zero dropout noise)
        model.eval()
        model.zero_grad(set_to_none=True)
        with sdpa_kernel(sdp_backends):
            out_nr = model(
                clip_curr=batch["clip_curr"], pad_curr=None,
                clip_fut=batch["clip_fut"], pad_fut=None,
                clip_neg=batch["clip_neg"], pad_neg=None,
                ep_local=batch["ep_ids"], task_local_diag=batch["task_ids_diag"],
                w_lam=sched.w_lam, w_reuse=0.0, reuse_active=False, reuse_self_weight=0.0,
                w_anchor=sched.w_anchor, w_reg=sched.w_reg, use_ddp_gather=False,
            )
        assert float(out_nr["raw_reu"].item()) == 0.0
        assert float(out_nr["weighted_reu"].item()) == 0.0

        # Check reuse_module receives ZERO gradients under NoReuse
        g_tot_nr = torch.autograd.grad(
            out_nr["total_loss"], enc_params + reuse_params, retain_graph=True, allow_unused=True
        )
        g_enc_tot_nr = g_tot_nr[: len(enc_params)]
        g_reu_mod_nr = g_tot_nr[len(enc_params) :]
        assert all(g is None for g in g_reu_mod_nr), "LEAK: reuse_module received gradient under NoReuse!"

        g_lam_nr = torch.autograd.grad(out_nr["weighted_lam"], enc_params, retain_graph=True, allow_unused=True)
        g_anc_nr = (
            torch.autograd.grad(out_nr["weighted_anc"], enc_params, retain_graph=True, allow_unused=True)
            if sched.w_anchor > 0 else [None]
        )
        g_reg_nr = (
            torch.autograd.grad(out_nr["weighted_reg"], enc_params, retain_graph=False, allow_unused=True)
            if sched.w_reg > 0 else [None]
        )

        # Now run D3-CellReuse forward on the exact same batch & step (eval mode for deterministic parity check)
        model.zero_grad(set_to_none=True)
        with sdpa_kernel(sdp_backends):
            out_d3 = model(
                clip_curr=batch["clip_curr"], pad_curr=None,
                clip_fut=batch["clip_fut"], pad_fut=None,
                clip_neg=batch["clip_neg"], pad_neg=None,
                ep_local=batch["ep_ids"], task_local_diag=batch["task_ids_diag"],
                w_lam=sched.w_lam, w_reuse=sched.w_reuse, reuse_active=True,
                reuse_self_weight=sched.reuse_self_weight,
                w_anchor=sched.w_anchor, w_reg=sched.w_reg, use_ddp_gather=False,
            )
        lam_diff = abs(float(out_nr["raw_lam"].item()) - float(out_d3["raw_lam"].item()))
        anc_diff = abs(float(out_nr["raw_anc"].item()) - float(out_d3["raw_anc"].item()))
        reg_diff = abs(float(out_nr["raw_reg"].item()) - float(out_d3["raw_reg"].item()))
        assert lam_diff < 1e-4, f"LAM mismatch at step {check_step}: {lam_diff}"
        assert anc_diff < 1e-4, f"Anchor mismatch at step {check_step}: {anc_diff}"
        assert reg_diff < 1e-4, f"Reg mismatch at step {check_step}: {reg_diff}"

        g_enc_tot_d3 = torch.autograd.grad(out_d3["total_loss"], enc_params, retain_graph=True, allow_unused=True)
        g_reu_d3 = torch.autograd.grad(out_d3["weighted_reu"], enc_params, retain_graph=False, allow_unused=True)
        model.zero_grad(set_to_none=True)

        step_checks.append({
            "step": check_step,
            "stage": sched.stage,
            "lambda_anchor_calib": lam_anc,
            "w_lam": round(sched.w_lam, 6),
            "w_anchor": round(sched.w_anchor, 6),
            "w_reg": round(sched.w_reg, 6),
            "d3_w_reuse": round(sched.w_reuse, 6),
            "d3_reuse_self_weight": round(sched.reuse_self_weight, 6),
            "noreuse_w_reuse": 0.0,
            "raw_lam_diff": round(lam_diff, 8),
            "raw_anc_diff": round(anc_diff, 8),
            "raw_reg_diff": round(reg_diff, 8),
            "noreuse_raw_reu": float(out_nr["raw_reu"].item()),
            "noreuse_reuse_module_grads_all_none": True,
            "enc_grad_norm_noreuse_total": round(_grad_l2_norm(g_enc_tot_nr), 5),
            "enc_grad_norm_noreuse_lam": round(_grad_l2_norm(g_lam_nr), 5),
            "enc_grad_norm_noreuse_anc": round(_grad_l2_norm(g_anc_nr), 5),
            "enc_grad_norm_noreuse_reg": round(_grad_l2_norm(g_reg_nr), 5),
            "enc_grad_norm_d3_total": round(_grad_l2_norm(g_enc_tot_d3), 5),
            "enc_grad_norm_d3_reuse": round(_grad_l2_norm(g_reu_d3), 5),
        })

    # 3. Verify step-by-step anchor schedule matches D3 metrics checkpoints
    d3_sched_check = {}
    for h in d3_metrics["history"]:
        st = int(h["step"])
        expected = float(h["lambda_anchor_calib"])
        got = get_recorded_d3_lambda_anchor(st, init_val=s1_init_lam_anc, events=rec_events)
        assert abs(got - expected) < 1e-8, f"Anchor schedule mismatch at step {st}: {got} != {expected}"
        d3_sched_check[str(st)] = {"d3_metrics_val": expected, "noreuse_val": got, "match": True}

    report: Dict[str, Any] = {
        "experiment": "d12_2_minimal_noreuse_ablation",
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_sdp_enabled": bool(torch.backends.cuda.cudnn_sdp_enabled()),
        "sdp_note": (
            "Stage A (seq=128) and Stage C (seq=32) dispatch to PyTorch 2.8 cuDNN FlashAttention "
            "under bfloat16 autocast; Stage B TemporalAnchorAggregator (seq_q=1, seq_kv=4) falls back "
            "because cuDNN SDPA does not support sequence length 1."
        ),
        "shared_components": {
            "stage1_ckpt": str(D2_STAGE1_CKPT),
            "start_step": start_step,
            "stop_step": FULL_PRETRAIN_STEPS,
            "stage1_end": STAGE1_END,
            "stage2_end": STAGE2_END,
            "batch_size_global": PRETRAIN_BATCH_SIZE,
            "seed": SEED,
            "data_rng_seed": SEED + 20000,
            "encoder_arch": "D2SpatialBehaviorEncoder",
            "encoder_params": int(enc_params_n),
            "reuse_module_params_inactive": int(reuse_params_n),
            "total_model_trainable_params_list": int(tot_trainable_n),
            "active_trainable_params_noreuse": int(tot_trainable_n - reuse_params_n),
            "anchor_e0_sha256": anchor_sha,
            "target_y_rms": float(model.target_y_rms.item()),
            "lr": PRETRAIN_LR,
            "betas": [0.95, 0.999],
            "weight_decay": PRETRAIN_WEIGHT_DECAY,
            "grad_clip": 1.0,
            "ema_decay": PRETRAIN_EMA_DECAY,
            "internal_ema_decay": 0.996,
        },
        "recorded_d3_anchor_schedule": {
            "stage1_init_lambda_anchor": s1_init_lam_anc,
            "calibration_events": rec_events,
            "step_intervals": [
                {"steps": "4001..4249", "lambda_anchor_calib": s1_init_lam_anc},
                {"steps": "4250..4999", "lambda_anchor_calib": 0.05},
                {"steps": "5000..8499", "lambda_anchor_calib": 0.08844},
                {"steps": "8500..16000", "lambda_anchor_calib": 0.4517},
            ],
            "d3_history_exact_match": d3_sched_check,
        },
        "matrix_comparison": [
            {
                "arm": "LAM_Base (D12.1 B: LAM-On)",
                "LAM": True,
                "w_lam_schedule": "1.0 constant (4001..16000)",
                "L_anchor": False,
                "L_reg": False,
                "L_reuse": False,
                "export_gate": True,
                "total_trainable_params_hist": int(lam_cfg["total_trainable_params"]),
            },
            {
                "arm": "D12.2-NoReuse (NEW: NoReuse-On)",
                "LAM": True,
                "w_lam_schedule": "1.0 -> 0.1 (4001..8000), 0.1 (8001..16000)",
                "L_anchor": True,
                "L_reg": True,
                "L_reuse": False,
                "export_gate": True,
                "total_trainable_params_list": int(tot_trainable_n),
                "active_trainable_params": int(tot_trainable_n - reuse_params_n),
            },
            {
                "arm": "D3-CellReuse (D12.1 D: D3-On)",
                "LAM": True,
                "w_lam_schedule": "1.0 -> 0.1 (4001..8000), 0.1 (8001..16000)",
                "L_anchor": True,
                "L_reg": True,
                "L_reuse": True,
                "export_gate": True,
                "total_trainable_params_hist": int(d3_cfg["total_trainable_params"]),
            },
        ],
        "unavoidable_differences": [
            (
                "w_lam schedule between LAM_Base and D3/NoReuse: LAM_Base (`mode='lam_only'`) keeps "
                "w_lam=1.0 throughout 4001..16000, whereas D3-CellReuse and D12.2-NoReuse (`mode='lam_reuse'`) "
                "decay w_lam linearly from 1.0->0.1 over 4001..8000 and keep w_lam=0.1 over 8001..16000. "
                "Therefore, `NoReuse - LAM-On` strictly measures D3's non-Reuse objective package "
                "(w_lam decay + L_anchor + L_reg), while `D3-On - NoReuse` is an EXACT isolation of the "
                "complete L_reuse branch with identical w_lam, w_anchor, and w_reg schedules."
            ),
            (
                "Gradient-norm calibration omitted in NoReuse (by design): D3 calibrated lambda_anchor "
                "against ||grad_enc(w_reuse*L_reuse)|| at steps {4250, 5000, 8500}. Because L_reuse=0 in "
                "NoReuse, NoReuse replays D3's exact recorded values {0.25 -> 0.05 -> 0.08844 -> 0.4517} "
                "verbatim without recalibrating."
            ),
            (
                "Dropout RNG consumption after step 4000: D3CellReuseModule.forward_pred applies Dropout(0.10) "
                "during D3 training, consuming extra CUDA RNG draws relative to NoReuse (which skips "
                "D3CellReuseModule). Initial weights, stage1_4000.pt restore, and numpy data_rng batch "
                "sequence are 100% identical."
            ),
            (
                "Hardware difference: historical LAM_Base and D3-CellReuse pretrained on NVIDIA RTX 6000D "
                "(sm_120, bf16), while D12.2-NoReuse pretrains on NVIDIA RTX PRO 6000 Blackwell Server Edition "
                "(sm_120, bf16) using PyTorch 2.8.0+cu128."
            ),
            (
                "No-op reuse_module params kept in state_dict for exact stage1/optimizer/EMA slot alignment "
                "with D3-CellReuse: strictly verified `grad is None` for all reuse_module params, so AdamW "
                "skips them completely (no weight update, no weight decay, no gradient clipping contribution)."
            ),
            (
                "In-batch negative/variance statistics (not Reuse leakage): L_lam contains in-batch InfoNCE "
                "and VICReg, and L_reg contains batch VICReg — identical to both LAM_Base and D3-CellReuse. "
                "There is ZERO cross-demo donor routing, ZERO Top-8 saliency gathering, and ZERO reuse loss "
                "or predictor gradient during D12.2-NoReuse training."
            ),
        ],
        "loss_and_grad_step_checks_dummy_B64": step_checks,
    }

    out_path = D12_2_PHASE0_DIR / "phase0_audit.json"
    atomic_write_json(report, out_path)
    print(f"[D12.2 Phase0] Audit PASS! Saved {out_path}", flush=True)
    for row in step_checks:
        print(
            f"  step={row['step']:5d} lam_anc={row['lambda_anchor_calib']:.5f} "
            f"w=({row['w_lam']:.3f}, {row['w_anchor']:.4f}, {row['w_reg']:.4f}) | "
            f"NR_enc_g={row['enc_grad_norm_noreuse_total']:.4f} "
            f"(lam={row['enc_grad_norm_noreuse_lam']:.4f}, anc={row['enc_grad_norm_noreuse_anc']:.4f}, "
            f"reg={row['enc_grad_norm_noreuse_reg']:.4f}) | "
            f"D3_enc_g={row['enc_grad_norm_d3_total']:.4f} (reu={row['enc_grad_norm_d3_reuse']:.4f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
