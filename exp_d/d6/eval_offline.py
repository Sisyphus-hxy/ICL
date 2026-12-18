#!/usr/bin/env python3
"""D6 Complete Offline Evaluation Suite (`d3_cell_reuse`, `d6_proj`, `d6_norm`).

Computes ALL requested offline metrics under a single identical protocol:
  1. Reuse Gain & Donor Shuffle (`soft_r2`, `self_r2`, `null_r2`, `shuf_r2`, `gain_over_null`, `shuf_drop`)
     on held-out Chain val + Combo val packs (using EMA weights from `latest_full.pt`).
  2. Representation Geometry (`eRank`, `Aniso`), `Act R²`, `Obj R²`, `Stage F1` (both corrected
     LIBERO `closed_sign=+1` and legacy), and Cross-Scene/Cross-Object/Cross-Task retrieval on
     Chain val (`N=6,952`) & Combo Unseen-10 test (`N=5,938`), for both `z_op` and `full=[z_ctx, z_op]`.
  3. Same-BG Stage Margin (both corrected `closed_sign=+1` and legacy) & Cross-Position Retrieval
     (`xPos mAP / R@1`) + Active-Cell Saliency P@8 / Bg:Act norm ratio.
  4. Final-checkpoint Gradient Conflict Distribution (`g_reuse_payload` vs `g_self_pred` and vs `g_lam`,
     sliced by macro stage and Combo BiB vs Non-BiB).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from e34.eval_repr_multidata import _extract_combo_test_3d_kinematics
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    STATE_DIM,
    STATIC_ALPHA,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d2.data import _sample_s4_triplets
from exp_d.d2.eval_repr import extract_chain_val_kinematics
from exp_d.d3 import BG_SALIENCY_FLOOR, CELL_TOP_K_DONORS, TOP_K_ACTIVE_CELLS
from exp_d.d3.eval_repr import encode_d3_clips_for_kinematics, eval_probes_and_retrieval_d2_protocol
from exp_d.d3.model import (
    D3BehaviorModel,
    compute_self_supervised_saliency,
    detrend_2d_spatial_position,
    load_frozen_d3_encoder,
)
from exp_d.d4_4.stage_audit import fix_libero_kinematics
from exp_d.d6 import (
    BASELINE_MODELS,
    D6_REPR_DIR,
    DEFAULT_SEED,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d6.model import D6BehaviorModel
from exp_d.d6.phase0_grad_audit import (
    MACRO_STAGE_NAMES,
    LabeledDiagnosticPool,
    pair_cell_metrics,
    summarize_slice,
)
from exp_d.d6.pretrain import evaluate_d6_validation


def _build_val_packs(val_clips_per_bm: int = 512, val_seed: int = 42123) -> Dict[str, Dict[str, torch.Tensor]]:
    """Build exact D2 held-out val packs without loading the 53.7 GB train pool!"""
    packs: Dict[str, Dict[str, torch.Tensor]] = {}
    vrng = np.random.default_rng(val_seed)
    task_base = {"chain": 0, "combination": 1000}
    step_offs = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)
    for bm in ("chain", "combination"):
        idx = P4x4ShardIndex(
            p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, s4_cache_dir=DINOV2_S4_CACHE_DIR, benchmark=bm
        )
        vrecs = sorted(
            [r for r in idx.records_by_gid.values() if r["split"] == "val" and int(r["length"]) >= CHUNK_FRAMES_S4 + 1],
            key=lambda r: int(r["ep_id"]),
        )
        chosen_idx = vrng.choice(len(vrecs), size=min(val_clips_per_bm, len(vrecs)), replace=False)
        chosen = [vrecs[i] for i in sorted(chosen_idx.tolist())]
        v_task_names = sorted({str(r["task"]) for r in chosen})
        vt2id = {t: task_base[bm] + 5000 + i for i, t in enumerate(v_task_names)}
        N_v = len(chosen)
        cc = torch.empty((N_v, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)
        cf = torch.empty((N_v, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)
        vep = torch.empty((N_v,), dtype=torch.long)
        vtid = torch.empty((N_v,), dtype=torch.long)
        lens_v = np.array([int(r["length"]) for r in chosen], dtype=np.int64)
        kc_v, kf_v, _ = _sample_s4_triplets(lens_v, vrng)
        mm_cache: Dict[str, np.ndarray] = {}
        for i, rec in enumerate(chosen):
            pf = rec["patches_file"]
            if pf not in mm_cache:
                mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
            off, ln = int(rec["offset"]), int(rec["length"])
            cc[i] = torch.from_numpy(np.array(mm_cache[pf][off + np.minimum(kc_v[i] + step_offs, ln - 1)], dtype=np.float16, copy=True))
            cf[i] = torch.from_numpy(np.array(mm_cache[pf][off + np.minimum(kf_v[i] + step_offs, ln - 1)], dtype=np.float16, copy=True))
            vep[i] = int(rec["ep_id"])
            vtid[i] = int(vt2id[str(rec["task"])])
        mm_cache.clear()
        packs[bm] = {"clip_curr": cc, "clip_fut": cf, "ep_ids": vep, "task_ids": vtid}
    return packs


def _load_full_model_ema(full_ckpt: Path, device: torch.device) -> D6BehaviorModel:
    pl = torch.load(full_ckpt, map_location="cpu", weights_only=False)
    m = D6BehaviorModel(
        grad_mode="passthrough",
        top_k_active_cells=TOP_K_ACTIVE_CELLS,
        init_seed=42,
        num_st_layers=ENC_NUM_ST_LAYERS,
        state_dim=STATE_DIM,
        top_k_donors=CELL_TOP_K_DONORS,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        static_alpha=STATIC_ALPHA,
        dropout=ENC_DROPOUT,
    ).to(device)
    m.load_state_dict(pl["model"], strict=True)
    # Apply EMA shadow weights onto trainable params
    trainable = [p for p in m.parameters() if p.requires_grad]
    shadow = pl["ema"]["shadow_params"]
    assert len(trainable) == len(shadow)
    with torch.no_grad():
        for p, s in zip(trainable, shadow):
            p.data.copy_(s.to(device=device, dtype=p.dtype))
    m.eval()
    return m


@torch.inference_mode()
def compute_same_bg_margin_and_xpos(
    Z_op_flat: np.ndarray,
    kin_fixed: Dict[str, np.ndarray],
    top_idx_np: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    N = len(Z_op_flat)
    Z_op = torch.from_numpy(Z_op_flat.reshape(N, 32, OP_DIM)).to(device=device, dtype=torch.float32)
    top_idx = torch.from_numpy(top_idx_np).to(device=device, dtype=torch.long)
    ep_t = torch.from_numpy(kin_fixed["ep_arr"].astype(np.int64)).to(device)
    layout_t = torch.from_numpy(kin_fixed["layout_arr"].astype(np.int64)).to(device)
    act_n = F.normalize(torch.from_numpy(kin_fixed["a7_seq"].reshape(N, -1)).to(device=device, dtype=torch.float32), dim=-1)

    rng = np.random.default_rng(123)
    q_idx = torch.from_numpy(rng.choice(N, size=min(1000, N), replace=False)).to(device)

    out: Dict[str, Any] = {}
    for tag, st_key, gb_key in (
        ("fixed_sign", "manip_stage", "grip_bin"),
        ("legacy_sign", "legacy_manip_stage", "legacy_grip_bin"),
    ):
        stage_t = torch.from_numpy(kin_fixed[st_key].astype(np.int64)).to(device)
        grip_t = torch.from_numpy(kin_fixed[gb_key].astype(np.int64)).to(device)

        # 1. Cross-Position Behavior Retrieval
        c1_idx = top_idx[:, 0]
        z_c1 = Z_op[torch.arange(N, device=device), c1_idx]
        z_c1_det = F.normalize(detrend_2d_spatial_position(z_c1, c1_idx % 16), dim=-1, eps=1e-6)
        cam_c1, sp_c1 = c1_idx // 16, c1_idx % 16
        sim = z_c1_det[q_idx] @ z_c1_det.T
        cand = (
            (ep_t[q_idx, None] != ep_t[None, :])
            & (layout_t[q_idx, None] != layout_t[None, :])
            & (sp_c1[q_idx, None] != sp_c1[None, :])
            & (cam_c1[q_idx, None] == cam_c1[None, :])
        )
        acos = act_n[q_idx] @ act_n.T
        pos = cand & (stage_t[q_idx, None] == stage_t[None, :]) & (grip_t[q_idx, None] == grip_t[None, :]) & (acos > 0.5)
        order = torch.argsort(sim.masked_fill(~cand, -1e9), dim=-1, descending=True)
        ps = torch.gather(pos, 1, order).float()
        ps_v = ps[ps.sum(dim=-1) > 0]
        ranks = torch.arange(1, N + 1, device=device, dtype=torch.float32)[None, :]
        x_map = float(((torch.cumsum(ps_v, dim=-1) / ranks * ps_v).sum(dim=-1) / ps_v.sum(dim=-1)).mean().item())
        x_r1 = float(ps_v[:, 0].mean().item())

        # 2. Same-BG Stage Margin
        z_clip_n = F.normalize(Z_op.reshape(N, -1), dim=-1, eps=1e-6)
        same_ep = ep_t[q_idx, None] == ep_t[None, :]
        same_st = same_ep & (stage_t[q_idx, None] == stage_t[None, :]) & (q_idx[:, None] != torch.arange(N, device=device)[None, :])
        diff_st = same_ep & (stage_t[q_idx, None] != stage_t[None, :])
        sim_full = z_clip_n[q_idx] @ z_clip_n.T
        cos_s = float(sim_full[same_st].mean().item()) if same_st.any() else 0.0
        cos_d = float(sim_full[diff_st].mean().item()) if diff_st.any() else 0.0

        out[tag] = {
            "xPos_mAP_pct": round(100.0 * x_map, 2),
            "xPos_R1_pct": round(100.0 * x_r1, 2),
            "cos_same_stage": round(cos_s, 4),
            "cos_diff_stage": round(cos_d, 4),
            "stage_margin": round(cos_s - cos_d, 4),
        }
    return out


def compute_final_grad_conflict_dist(
    model: D6BehaviorModel,
    pool: LabeledDiagnosticPool,
    *,
    n_batches: int = 12,
    seed: int = 6100,
) -> Dict[str, Any]:
    """Measure final-checkpoint `g_reuse_payload` vs `g_self_pred` (same predictor) and vs `g_lam`."""
    model.eval()
    rng = np.random.default_rng(seed)
    acc_sp, acc_lam = [], []
    meta_stage, meta_bib, meta_bm = [], [], []

    for _ in range(n_batches):
        batch = pool.sample_batch(rng, mode="train_mix", batch_size=256)
        cc, cf, cn, ep = batch["clip_curr"], batch["clip_fut"], batch["clip_neg"], batch["ep_ids"]
        B = cc.shape[0]
        K_act = model.top_k_active_cells
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                b_raw = model.encode_local_behavior(cc, None)
            anc = model.encode_e38b_anchor_signals(cc, None, cf, None)
            ctx_local, tgt_local = anc["ctx_reuse"], anc["tgt_reuse"]
            gate, top_idx, _, _ = compute_self_supervised_saliency(tgt_local, top_k=K_act, bg_floor=BG_SALIENCY_FLOOR)

        idx_exp = top_idx[..., None].expand(B, K_act, OP_DIM)
        z_op = b_raw[:, :, CTX_DIM:].float().detach()
        z_cells_base = (z_op * gate.unsqueeze(-1)).gather(1, idx_exp).reshape(B * K_act, OP_DIM)
        ctx_cells = ctx_local.gather(1, idx_exp).reshape(B * K_act, OP_DIM)
        tgt_cells = tgt_local.gather(1, idx_exp).reshape(B * K_act, OP_DIM)
        cell_local = top_idx.reshape(B * K_act)
        ep_cells = ep[:, None].expand(B, K_act).reshape(B * K_act)

        # g_self_pred
        g_self_pred = model.reuse_module._compute_detached_self_pred_ref_grad(
            z_cells_base, ctx_cells, tgt_cells, cell_local
        )
        # g_reuse_payload (detached router weights W, W_st)
        with torch.no_grad():
            W, W_st, _, _, _ = model.reuse_module.compute_relation_weights(
                z_cells_base, z_cells_base, cell_local, cell_local, ep_cells, ep_cells
            )
        zp = z_cells_base.detach().requires_grad_(True)
        l_pay = (
            0.80 * model.reuse_module.per_cell_pred_loss(
                model.reuse_module.forward_pred(ctx_cells, W @ zp, cell_local, None), tgt_cells
            ).mean()
            + 0.40 * model.reuse_module.per_cell_pred_loss(
                model.reuse_module.forward_pred(ctx_cells, W_st @ zp, cell_local, None), tgt_cells
            ).mean()
        )
        g_pay = torch.autograd.grad(l_pay, zp)[0].detach()

        # g_lam on active cells
        z_op_l = z_op.detach().requires_grad_(True)
        raw_lam, _ = model.compute_lam_loss(
            torch.cat([b_raw[:, :, :CTX_DIM].float().detach(), z_op_l], dim=-1), cc, None, cf, None, cn, None, n_rev=48
        )
        g_lam_cells = torch.autograd.grad(raw_lam, z_op_l)[0].detach().gather(1, idx_exp).reshape(B * K_act, OP_DIM)

        acc_sp.append(pair_cell_metrics(g_pay, g_self_pred, w_a=1.0, w_b=1.0))
        acc_lam.append(pair_cell_metrics(g_pay, g_lam_cells, w_a=1.0, w_b=0.1))
        meta_stage.append(np.repeat(batch["macro_stage"], K_act))
        meta_bib.append(np.repeat(batch["is_bib"], K_act))
        meta_bm.append(np.repeat(batch["bm_id"], K_act))

    def _cat(lst):
        return {k: np.concatenate([d[k] for d in lst], axis=0) for k in lst[0].keys()}

    pm_sp = _cat(acc_sp)
    pm_lam = _cat(acc_lam)
    st = np.concatenate(meta_stage)
    bib = np.concatenate(meta_bib)
    bm = np.concatenate(meta_bm)
    ones = np.ones_like(st, dtype=bool)
    return {
        "payload_vs_self_pred": {
            "all_active": summarize_slice(pm_sp, ones),
            "by_stage": {name: summarize_slice(pm_sp, st == i) for i, name in enumerate(MACRO_STAGE_NAMES[:4])},
            "combo_bib": summarize_slice(pm_sp, (bm == 1) & (bib == 1)),
            "combo_non_bib": summarize_slice(pm_sp, (bm == 1) & (bib == 0)),
        },
        "payload_vs_lam": {
            "all_active": summarize_slice(pm_lam, ones),
            "by_stage": {name: summarize_slice(pm_lam, st == i) for i, name in enumerate(MACRO_STAGE_NAMES[:4])},
            "combo_bib": summarize_slice(pm_lam, (bm == 1) & (bib == 1)),
            "combo_non_bib": summarize_slice(pm_lam, (bm == 1) & (bib == 0)),
        },
    }


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D6 Complete Offline Evaluation")
    p.add_argument("--arms", nargs="+", default=["d3_cell_reuse", "d6_proj", "d6_norm"])
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(42)

    val_packs = _build_val_packs()
    grad_pool = LabeledDiagnosticPool(device=device)
    chain_kin = fix_libero_kinematics(extract_chain_val_kinematics(max_eps=500, seed=42))
    combo_raw = _extract_combo_test_3d_kinematics()
    co_keep = (combo_raw["fr_arr"] % 16) == 0
    combo_kin = fix_libero_kinematics({k: v[co_keep] for k, v in combo_raw.items()})

    out_path = D6_REPR_DIR / f"d6_offline_summary_seed{args.seed}.json"
    all_res: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {}

    for arm in args.arms:
        t0 = time.monotonic()
        if arm == "d3_cell_reuse":
            enc_ckpt = BASELINE_MODELS["d3_cell_reuse"]["encoder_ckpt"]
            full_ckpt = BASELINE_MODELS["d3_cell_reuse"]["full_ckpt"]
            label = BASELINE_MODELS["d3_cell_reuse"]["label"]
        else:
            enc_ckpt = variant_pretrain_dir(arm, args.seed) / "encoder_ema.pt"
            full_ckpt = variant_pretrain_dir(arm, args.seed) / "latest_full.pt"
            label = VARIANT_SPECS[arm]["label"]

        print(f"\n[D6Offline] Evaluating {arm} ({label})...", flush=True)
        full_m = _load_full_model_ema(full_ckpt, device=device)
        val_reuse = evaluate_d6_validation(full_m, val_packs, device=device)
        grad_dist = compute_final_grad_conflict_dist(full_m, grad_pool, n_batches=12, seed=6100)
        del full_m
        torch.cuda.empty_cache()

        enc, _ = load_frozen_d3_encoder(enc_ckpt, device=device)
        bm_res: Dict[str, Any] = {}
        same_bg_diag: Dict[str, Any] = {}

        for bm, kin in (("chain", chain_kin), ("combination", combo_kin)):
            feats = encode_d3_clips_for_kinematics(
                enc, benchmark=bm, ep_arr=kin["ep_arr"], fr_arr=kin["fr_arr"], device=device
            )
            ep_arr = kin["ep_arr"]
            act_flat = kin["a7_seq"].reshape(len(ep_arr), -1).astype(np.float32)
            obj_12d = kin["obj_motion_12d"].astype(np.float32)

            bm_entry: Dict[str, Any] = {"saliency_diag": feats.get("saliency_diag", {})}
            for fkey in ("z_op", "full"):
                bm_entry[fkey] = {
                    "fixed_sign": eval_probes_and_retrieval_d2_protocol(
                        feats[fkey],
                        ep_arr=ep_arr,
                        act_flat=act_flat,
                        obj_12d=obj_12d,
                        stage=kin["manip_stage"].astype(np.int64),
                        grip_bin=kin["grip_bin"].astype(np.int64),
                        benchmark=bm,
                        device=device,
                        layout_arr=kin.get("layout_arr"),
                        obj_cat_arr=kin.get("obj_cat_arr"),
                        tid_arr=kin.get("tid_arr"),
                    ),
                    "legacy_sign": eval_probes_and_retrieval_d2_protocol(
                        feats[fkey],
                        ep_arr=ep_arr,
                        act_flat=act_flat,
                        obj_12d=obj_12d,
                        stage=kin["legacy_manip_stage"].astype(np.int64),
                        grip_bin=kin["legacy_grip_bin"].astype(np.int64),
                        benchmark=bm,
                        device=device,
                        layout_arr=kin.get("layout_arr"),
                        obj_cat_arr=kin.get("obj_cat_arr"),
                        tid_arr=kin.get("tid_arr"),
                    ),
                }
            bm_res[bm] = bm_entry

            if bm == "chain":
                # Also get Top-8 active indices from z_op norm (exact D3 eval_diagnostics convention)
                zop_norm = torch.from_numpy(feats["z_op"].reshape(len(ep_arr), 32, OP_DIM)).norm(dim=-1)
                _, top8 = torch.topk(zop_norm, k=8, dim=-1)
                same_bg_diag = compute_same_bg_margin_and_xpos(feats["z_op"], kin, top8.numpy(), device)

        del enc
        torch.cuda.empty_cache()

        all_res[arm] = {
            "label": label,
            "elapsed_sec": round(time.monotonic() - t0, 1),
            "val_reuse_and_shuffle": val_reuse,
            "benchmarks": bm_res,
            "same_bg_and_xpos": same_bg_diag,
            "grad_conflict_dist": grad_dist,
        }
        atomic_write_json(all_res, out_path)
        print(
            f"[D6Offline:{arm}] Done in {all_res[arm]['elapsed_sec']}s | "
            f"val_r2={val_reuse['mean_reuse_soft_r2']} (gain={val_reuse['mean_reuse_gain_over_null']:+.4f}, "
            f"shufDrop={val_reuse['mean_donor_shuffle_drop_r2']:+.3f}) | "
            f"eRank={val_reuse['pooled_z_op']['erank_tok']} | "
            f"Chain Act/Obj={bm_res['chain']['z_op']['fixed_sign']['act_r2']}/{bm_res['chain']['z_op']['fixed_sign']['obj_r2']} | "
            f"Combo Act/Obj={bm_res['combination']['z_op']['fixed_sign']['act_r2']}/{bm_res['combination']['z_op']['fixed_sign']['obj_r2']} | "
            f"SameBG_Margin={same_bg_diag['fixed_sign']['stage_margin']} (leg={same_bg_diag['legacy_sign']['stage_margin']})",
            flush=True,
        )


if __name__ == "__main__":
    main()
