#!/usr/bin/env python3
"""D13 Section IV — Comprehensive Frozen Representation & Downstream Diagnostics Suite.

Evaluates `D13-LAM`, `D13-Reuse` (plus historical `LAM_Base`, `D3-CellReuse`, and optional
16K milestone checkpoints) strictly on held-out LIBERO & DROID splits (zero leakage):

Stages:
  1. `multi_domain` : Held-out LIBERO (Chain, Combo) + DROID diagnostics:
                      - LAM & Reuse future prediction capability,
                      - Correct (Soft / Top-1), Shuffled, Null, and detached Query-only Ridge controls,
                      - Cross-trajectory donor quality, Router coverage/Gini, zero same-physical-ep match,
                      - DROID cross-view `(L,W) vs (R,W)` AND zero-shared-wrist `(L,0) vs (R,0)` consistency,
                      - `z_ctx` / `z_op` eRank, std, Anisotropy, pooled & cell-level linear CKA,
                        trajectory-disjoint bidirectional Ridge mutual prediction redundancy,
                      - Cross-domain LIBERO vs DROID alignment (centroid cos, linear domain probe AUROC),
                      - Active-Cell Top-8 foreground distribution (cam0 vs cam1, spatial entropy,
                        DINO motion P@8) & exported `bg_floor=0.05` suppression verification on BOTH domains.
  2. `libero_repr`  : LIBERO Chain Val & Combo Unseen-10 kinematics probes (`Act R^2`, `Obj R^2`,
                      `Stage F1`, `xSc/xObj/xTask mAP & R@1`), `SameBG Stage Margin` (`z_op` & `full`),
                      and Cross-Position `xPos mAP / R@1`.
  3. `d61`          : Exact D6.1 fine-grained execution probes (`All-8 R^2`, `BiB descent_vz`,
                      `BiB XY MAE`, `RelMomRes`, `PairDiff`).
  4. `d63`          : Exact D6.3 Parts 1 & 2 (`Bal3 SwitchScore`, `Flip%`, `BiB Exact`).
  5. `phase0e`      : Exact Phase 0E-KV dual-stream branch zeroing (single-branch & joint dual-branch
                      redundancy ratio `Δ_both / (Δ_op + Δ_ctx)` on trained 5% S5 policies).
  6. `phase0f`      : Exact Phase 0F conditional reading (`C1–C8`, `StgLift`, `GoalCellLift`,
                      `B_C23_sym` Top-1, `C4/C1`, `CF follow cos` on trained 5% S5 policies).
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d0_2_slim4x4.train import _action_metrics
from exp_d.d2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DEFAULT_SEED,
    DINO_DIM,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
)
from exp_d.d2.downstream_bank import D2FrozenChunkS5Bank
from exp_d.d2.eval_repr import extract_chain_val_kinematics
from exp_d.d2.model import make_static_twin_p4x4
from exp_d.d2.policy import load_d2_policy_from_ckpt
from exp_d.d2.pretrain import _compute_token_geom
from exp_d.d3 import BG_SALIENCY_FLOOR, TOP_K_ACTIVE_CELLS
from exp_d.d3.eval_repr import eval_probes_and_retrieval_d2_protocol
from exp_d.d3.model import compute_self_supervised_saliency, load_frozen_d3_encoder
from exp_d.d4_4.stage_audit import fix_libero_kinematics
from exp_d.d6.eval_offline import compute_same_bg_margin_and_xpos
from exp_d.d6_1 import D61_DIAG1_DIR, D61_GT_DIR
import exp_d.d6_1.diag1_encoder_probe as d61_p1
import exp_d.d6_3 as d63_pkg
import exp_d.d6_3.part1_cross_task_reuse as d63_p1
import exp_d.d6_3.part2_stage_switching as d63_p2
import exp_d.d6_3.routing_engine as d63_re
from exp_d.d7.eval_d63_diag import _audit_xloc_vs_sameloc_routing
from exp_d.d8_1.eval_diagnostics import encode_fixed16_clips_for_kinematics
from exp_d.d10_1 import phase0f_cond_addressing as p0f_mod
from exp_d.d10_1.phase0e_policy_interv import forward_policy_kv_split
from exp_d.d11.eval_diagnostics import _compute_same_bg_margin_flat
from exp_d.d12.phase0_audit import heldout_ridge_bidirectional, linear_cka

from exp_d.d13 import (
    D13_AUDIT_DIR,
    D13_DIAG_DIR,
    D13_VARIANT_SPECS,
    HISTORICAL_BASELINES,
    LIBERO_P4X4_CACHE_DIR,
    LIBERO_S4_CACHE_DIR,
    ensure_dirs,
    resolve_model_artifacts,
    variant_pretrain_dir,
)
from exp_d.d13.data import (
    DroidP4x4Index,
    LiberoTrainBank,
    build_droid_val_packs,
    _sample_strided_triplets,
)
from exp_d.d13.model import (
    D13MultiSourceModel,
    compute_active_cell_distribution,
    sdpa_cudnn_context,
)
from exp_d.d13.pretrain import evaluate_d13_validation

D13_MULTI_DOMAIN_DIR = D13_DIAG_DIR / "multi_domain"
D13_LIBERO_REPR_DIR = D13_DIAG_DIR / "libero_repr"
D13_D61_DIR = D13_DIAG_DIR / "d61"
D13_D63_DIR = D13_DIAG_DIR / "d63"
D13_P0E_DIR = D13_DIAG_DIR / "phase0e_kv"
D13_P0F_DIR = D13_DIAG_DIR / "phase0f"


def _load_d13_full_model_ema(full_ckpt: Path, device: torch.device) -> D13MultiSourceModel:
    """Load full D13 checkpoint with EMA shadow weights applied into trainable parameters."""
    pl = torch.load(full_ckpt, map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    model = D13MultiSourceModel(
        active_cell_reuse=bool(cfg.get("active_cell_reuse", False)),
        top_k_active_cells=int(cfg.get("top_k_active_cells", TOP_K_ACTIVE_CELLS)),
        top_k_donors=int(cfg.get("top_k_donors", 16)),
        y_rms_mode=str(cfg.get("y_rms_mode", "per_domain")),
    ).to(device)
    model.load_state_dict(pl["model"], strict=True)
    if "ema" in pl:
        tr_params = [p for p in model.parameters() if p.requires_grad]
        for p, sh in zip(tr_params, pl["ema"]["shadow_params"]):
            p.data.copy_(sh.to(device=device, dtype=p.dtype))
    model.eval()
    return model


def _build_lightweight_val_packs(
    *,
    libero_p4x4_dir: Path = LIBERO_P4X4_CACHE_DIR,
    libero_s4_dir: Path = LIBERO_S4_CACHE_DIR,
    droid_cache_dir: Optional[Path] = None,
    val_clips: int = 512,
    seed: int = 42123,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Load ONLY held-out LIBERO & DROID validation packs (zero train pool RAM!)."""
    packs: Dict[str, Dict[str, torch.Tensor]] = {}
    vrng = np.random.default_rng(seed)
    step = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)
    task_base = {"chain": 5000, "combination": 6000}

    for bm in ("chain", "combination"):
        idx = P4x4ShardIndex(p4x4_cache_dir=libero_p4x4_dir, s4_cache_dir=libero_s4_dir, benchmark=bm)
        vrecs = sorted(
            [r for r in idx.records_by_gid.values() if r["split"] == "val" and int(r["length"]) >= CHUNK_FRAMES_S4 + 1],
            key=lambda r: int(r["ep_id"]),
        )
        chosen_idx = vrng.choice(len(vrecs), size=min(int(val_clips), len(vrecs)), replace=False)
        chosen = [vrecs[i] for i in sorted(chosen_idx.tolist())]
        v_tasks = sorted({str(r["task"]) for r in chosen})
        vt2id = {t: task_base[bm] + i for i, t in enumerate(v_tasks)}
        N = len(chosen)
        cc = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, DINO_DIM), dtype=torch.float16)
        cf = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, DINO_DIM), dtype=torch.float16)
        cn = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, DINO_DIM), dtype=torch.float16)
        vep = torch.empty((N,), dtype=torch.long)
        vtid = torch.empty((N,), dtype=torch.long)

        mm_c: Dict[str, np.ndarray] = {}
        lens = np.array([int(r["length"]) for r in chosen], dtype=np.int64)
        kc, kf, kn = _sample_strided_triplets(lens, vrng, frame_step=1)
        for i, rec in enumerate(chosen):
            pf = rec["patches_file"]
            if pf not in mm_c:
                mm_c[pf] = np.load(libero_p4x4_dir / pf, mmap_mode="r")
            off, ln = int(rec["offset"]), int(rec["length"])
            cc[i] = torch.from_numpy(np.array(mm_c[pf][off + np.minimum(kc[i] + step, ln - 1)], dtype=np.float16, copy=True))
            cf[i] = torch.from_numpy(np.array(mm_c[pf][off + np.minimum(kf[i] + step, ln - 1)], dtype=np.float16, copy=True))
            cn[i] = torch.from_numpy(np.array(mm_c[pf][off + np.minimum(kn[i] + step, ln - 1)], dtype=np.float16, copy=True))
            vep[i] = int(rec["ep_id"])
            vtid[i] = int(vt2id[str(rec["task"])])
        mm_c.clear()
        packs[f"libero_{bm}"] = {"clip_curr": cc, "clip_fut": cf, "clip_neg": cn, "ep_ids": vep, "task_ids": vtid}

    prepacked_droid_val = D13_AUDIT_DIR / "droid_val_packs.pt"
    if prepacked_droid_val.is_file() and int(val_clips) == 512:
        saved_dp = torch.load(prepacked_droid_val, map_location="cpu", weights_only=False)
        packs.update(saved_dp)
        print(f"[D13 MultiDomain] Loaded prepacked DROID val packs: {prepacked_droid_val}", flush=True)
    else:
        try:
            d_idx = DroidP4x4Index(droid_cache_dir)
            packs.update(build_droid_val_packs(d_idx, max_clips=val_clips))
        except (FileNotFoundError, RuntimeError):
            if prepacked_droid_val.is_file():
                saved_dp = torch.load(prepacked_droid_val, map_location="cpu", weights_only=False)
                packs.update(saved_dp)
                print(f"[D13 MultiDomain] Fallback prepacked DROID val packs: {prepacked_droid_val}", flush=True)
    return packs


def _eval_query_only_ridge_probe(
    ctx_cells: np.ndarray,
    tgt_cells: np.ndarray,
    ep_ids: np.ndarray,
    seed: int = 42,
) -> Dict[str, float]:
    """Trajectory-disjoint detached Query-only Ridge probe predicting `tgt_reuse` from `ctx_reuse` alone."""
    return heldout_ridge_bidirectional(ctx_cells, tgt_cells, ep_ids, seed=seed)


@torch.inference_mode()
def _eval_droid_cross_view_consistency(
    enc: Any,
    paired_pack: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate DROID Left<->Right retrieval both WITH shared wrist AND strict ZERO-WRIST."""
    cc_l = paired_pack["clip_curr_left"].to(device).float()
    cc_r = paired_pack["clip_curr_right"].to(device).float()
    cf_l = paired_pack["clip_fut_left"].to(device).float()
    cf_r = paired_pack["clip_fut_right"].to(device).float()
    N = int(cc_l.shape[0])

    def _encode_pair(x_l: torch.Tensor, x_r: torch.Tensor, f_l: Optional[torch.Tensor], f_r: Optional[torch.Tensor]) -> Dict[str, float]:
        zl_list, zr_list = [], []
        for s in range(0, N, 128):
            e = min(s + 128, N)
            rl = enc.forward_chunks(x_l[s:e], f_l[s:e] if f_l is not None else None)
            rr = enc.forward_chunks(x_r[s:e], f_r[s:e] if f_r is not None else None)
            zl_list.append(rl["z_op"].float().flatten(1))
            zr_list.append(rr["z_op"].float().flatten(1))
        ZL = F.normalize(torch.cat(zl_list, dim=0), dim=-1, eps=1e-6)
        ZR = F.normalize(torch.cat(zr_list, dim=0), dim=-1, eps=1e-6)
        sim = ZL @ ZR.T
        eye = torch.arange(N, device=device)
        r1 = float((sim.argmax(dim=-1) == eye).float().mean().item())
        top5 = torch.topk(sim, k=min(5, N), dim=-1).indices
        r5 = float((top5 == eye[:, None]).any(dim=-1).float().mean().item())
        pos_cos = float(sim.diagonal().mean().item())
        neg_mask = ~torch.eye(N, device=device, dtype=torch.bool)
        neg_cos = float(sim[neg_mask].mean().item())
        return {
            "r1_pct": round(100.0 * r1, 2),
            "r5_pct": round(100.0 * r5, 2),
            "pos_cos": round(pos_cos, 4),
            "neg_cos": round(neg_cos, 4),
            "cos_margin": round(pos_cos - neg_cos, 4),
        }

    # 1. Standard dual-view (L, W) vs (R, W) — shares wrist camera!
    std_res = _encode_pair(cc_l, cc_r, cf_l, cf_r)
    # 2. Strict ZERO-SHARED-WRIST control: (L, 0) vs (R, 0) (zeroed wrist channel)
    cc_l_zw = cc_l.clone(); cc_l_zw[:, :, 1] = 0.0
    cc_r_zw = cc_r.clone(); cc_r_zw[:, :, 1] = 0.0
    cf_l_zw = cf_l.clone(); cf_l_zw[:, :, 1] = 0.0
    cf_r_zw = cf_r.clone(); cf_r_zw[:, :, 1] = 0.0
    zw_res = _encode_pair(cc_l_zw, cc_r_zw, cf_l_zw, cf_r_zw)
    # 3. Duplicate external camera control: (L, L) vs (R, R)
    cc_l_dup = cc_l.clone(); cc_l_dup[:, :, 1] = cc_l[:, :, 0]
    cc_r_dup = cc_r.clone(); cc_r_dup[:, :, 1] = cc_r[:, :, 0]
    dup_res = _encode_pair(cc_l_dup, cc_r_dup, None, None)
    return {
        "n_paired_episodes": N,
        "shared_wrist_LW_vs_RW": std_res,
        "zero_wrist_L0_vs_R0": zw_res,
        "dup_ext_LL_vs_RR": dup_res,
    }


@torch.inference_mode()
def run_multi_domain_stage(
    models: List[str],
    seed: int,
    device: torch.device,
    *,
    libero_p4x4_dir: Path = LIBERO_P4X4_CACHE_DIR,
    libero_s4_dir: Path = LIBERO_S4_CACHE_DIR,
    droid_cache_dir: Optional[Path] = None,
    milestone: Optional[str] = None,
    val_clips: int = 512,
) -> Path:
    """Stage 1: Full LIBERO + DROID frozen representation, dual-stream redundancy & saliency diagnostics."""
    D13_MULTI_DOMAIN_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    tag = f"seed{seed}" + (f"_{milestone}" if milestone else "")
    out_path = D13_MULTI_DOMAIN_DIR / f"d13_multi_domain_diag_{tag}.json"
    all_res: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {"models": {}}

    val_packs = _build_lightweight_val_packs(
        libero_p4x4_dir=libero_p4x4_dir,
        libero_s4_dir=libero_s4_dir,
        droid_cache_dir=droid_cache_dir,
        val_clips=val_clips,
    )
    eval_splits = [k for k in ("libero_chain", "libero_combination", "droid") if k in val_packs]
    sel_cells = np.array([5, 10, 21, 26], dtype=np.int64)  # 2 cam0 + 2 cam1 center cells (D12 protocol)

    for mk in models:
        art = resolve_model_artifacts(mk, seed=seed, milestone=(milestone if mk in D13_VARIANT_SPECS else None))
        enc_ckpt = art.get("encoder_ckpt")
        if enc_ckpt is None or not Path(enc_ckpt).is_file():
            print(f"[D13 MultiDomain] Skipping {mk}: missing {enc_ckpt}", flush=True)
            continue

        ta = time.monotonic()
        enc, enc_pl = load_frozen_d3_encoder(enc_ckpt, device=device)
        m_out: Dict[str, Any] = {
            "label": art["label"],
            "encoder_ckpt": str(enc_ckpt),
            "active_cell_reuse_export": bool(enc.active_cell_reuse),
            "splits": {},
        }

        # Full model LAM/Reuse val audit when full checkpoint exists (D13-LAM / D13-Reuse)
        full_ckpt = art.get("full_ckpt")
        if full_ckpt is not None and Path(full_ckpt).is_file():
            full_m = _load_d13_full_model_ema(Path(full_ckpt), device=device)
            m_out["full_model_val_reuse_and_lam"] = evaluate_d13_validation(full_m, val_packs, device=device)
            del full_m
            if device.type == "cuda":
                torch.cuda.empty_cache()

        zop_dom_pool: Dict[str, np.ndarray] = {}
        for sk in eval_splits:
            pack = val_packs[sk]
            cc = pack["clip_curr"].to(device).float()
            cf = pack["clip_fut"].to(device).float()
            ep_np = pack["ep_ids"].numpy()
            N = int(cc.shape[0])

            zctx_l, zop_l, zop_ung_l, gate_l, top8_l, motion_l, ctx0_l, tgt_l = [], [], [], [], [], [], [], []
            for s in range(0, N, 128):
                e = min(s + 128, N)
                with sdpa_cudnn_context(device.type == "cuda"):
                    res = enc.forward_chunks(cc[s:e], cf[s:e])
                    amp_ctx = (
                        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
                        if device.type == "cuda"
                        else torch.autocast(device_type="cpu", enabled=False)
                    )
                    with amp_ctx:
                        b_ung = enc.local_encoder(cc[s:e]).float()
                zctx_l.append(res["z_ctx"].cpu())
                zop_l.append(res["z_op"].cpu())
                zop_ung_l.append(b_ung[:, :, CTX_DIM:].cpu())

                # Frozen DINO visual motion energy per cell (for foreground P@8 check)
                dino_mot = (cf[s:e] - cc[s:e]).norm(dim=-1).mean(dim=1).reshape(e - s, NUM_SPATIAL_TOKENS)
                motion_l.append(dino_mot.cpu())

                # Saliency & detached Query-only target (using anchor_encoder if present else local_encoder)
                ref_enc = enc.anchor_encoder if enc.anchor_encoder is not None else enc.local_encoder
                sf = make_static_twin_p4x4(cf[s:e], None)
                with sdpa_cudnn_context(device.type == "cuda"), amp_ctx:
                    c0 = ref_enc(cc[s:e, :1])[:, :, CTX_DIM:].float()
                    zf = ref_enc(cf[s:e])[:, :, CTX_DIM:].float()
                    csf = ref_enc(sf)[:, :, CTX_DIM:].float()
                tgt = zf - enc.static_alpha * csf
                tgt = tgt / tgt.square().mean().sqrt().clamp_min(1e-3)
                g_b, t8_b, _, _ = compute_self_supervised_saliency(tgt, top_k=TOP_K_ACTIVE_CELLS, bg_floor=BG_SALIENCY_FLOOR)
                gate_l.append(g_b.cpu())
                top8_l.append(t8_b.cpu())
                ctx0_l.append(c0.cpu())
                tgt_l.append(tgt.cpu())

            Z_ctx = torch.cat(zctx_l, dim=0)        # (N, 32, 384)
            Z_op = torch.cat(zop_l, dim=0)          # (N, 32, 384) exported (gated for D3/D13-Reuse)
            Z_op_ung = torch.cat(zop_ung_l, dim=0)  # (N, 32, 384) ungated local_encoder output
            TOP8 = torch.cat(top8_l, dim=0)         # (N, 8)
            MOT = torch.cat(motion_l, dim=0)        # (N, 32)
            CTX0 = torch.cat(ctx0_l, dim=0)         # (N, 32, 384)
            TGT = torch.cat(tgt_l, dim=0)           # (N, 32, 384)

            is_top8 = torch.zeros((N, NUM_SPATIAL_TOKENS), dtype=torch.bool).scatter_(1, TOP8, True)
            # P@8 overlap between Active-Cell Top-8 and DINO raw visual motion Top-8
            _, mot_top8 = torch.topk(MOT, k=TOP_K_ACTIVE_CELLS, dim=-1)
            mot_mask = torch.zeros_like(is_top8).scatter_(1, mot_top8, True)
            p_at_8_motion = float((is_top8 & mot_mask).float().sum(dim=-1).mean().item() / float(TOP_K_ACTIVE_CELLS))

            # Background suppression verification (`bot24 / top8` norm ratio)
            n_op_exp = Z_op.norm(dim=-1)
            n_op_ung = Z_op_ung.norm(dim=-1)
            n_ctx = Z_ctx.norm(dim=-1)
            bg_supp = {
                "active_cell_p_at_8_vs_dino_motion": round(p_at_8_motion, 4),
                "exported_z_op_bot24_over_top8": round(
                    float(n_op_exp[~is_top8].mean().item() / max(float(n_op_exp[is_top8].mean().item()), 1e-8)), 4
                ),
                "ungated_z_op_bot24_over_top8": round(
                    float(n_op_ung[~is_top8].mean().item() / max(float(n_op_ung[is_top8].mean().item()), 1e-8)), 4
                ),
                "z_ctx_bot24_over_top8": round(
                    float(n_ctx[~is_top8].mean().item() / max(float(n_ctx[is_top8].mean().item()), 1e-8)), 4
                ),
                "active_cell_dist": compute_active_cell_distribution(TGT, top_k=TOP_K_ACTIVE_CELLS, bg_floor=BG_SALIENCY_FLOOR),
            }

            # Dual-stream redundancy: CKA & trajectory-disjoint held-out Ridge (matching D12 Phase 0!)
            p_ctx = Z_ctx.mean(dim=1).numpy()
            p_op = Z_op.mean(dim=1).numpy()
            c_ctx = Z_ctx[:, sel_cells, :].reshape(-1, CTX_DIM).numpy()
            c_op = Z_op[:, sel_cells, :].reshape(-1, OP_DIM).numpy()
            ep_cell = np.repeat(ep_np, len(sel_cells))
            dual_stream = {
                "pooled_cka_zctx_zop": round(linear_cka(p_ctx, p_op), 4),
                "cell_center4_cka_zctx_zop": round(linear_cka(c_ctx, c_op), 4),
                "pooled_ctx_to_op": heldout_ridge_bidirectional(p_ctx, p_op, ep_np, seed=seed),
                "pooled_op_to_ctx": heldout_ridge_bidirectional(p_op, p_ctx, ep_np, seed=seed),
                "cell_center4_ctx_to_op": heldout_ridge_bidirectional(c_ctx, c_op, ep_cell, seed=seed),
                "cell_center4_op_to_ctx": heldout_ridge_bidirectional(c_op, c_ctx, ep_cell, seed=seed),
            }

            # Detached Query-only linear future prediction baseline (pooled ctx0 -> pooled tgt)
            q_only_probe = _eval_query_only_ridge_probe(
                CTX0.mean(dim=1).numpy(), TGT.mean(dim=1).numpy(), ep_np, seed=seed
            )

            m_out["splits"][sk] = {
                "n_clips": N,
                "z_op_geom": _compute_token_geom(Z_op),
                "z_ctx_geom": _compute_token_geom(Z_ctx),
                "dual_stream_redundancy": dual_stream,
                "foreground_and_bg_suppression": bg_supp,
                "detached_query_only_future_ridge": q_only_probe,
            }
            dom_k = "libero" if sk.startswith("libero") else "droid"
            zop_dom_pool[dom_k] = (
                p_op if dom_k not in zop_dom_pool else np.concatenate([zop_dom_pool[dom_k], p_op], axis=0)
            )

        # Cross-domain alignment (LIBERO vs DROID centroid cosine & MMD^2)
        if "libero" in zop_dom_pool and "droid" in zop_dom_pool:
            zl = zop_dom_pool["libero"].astype(np.float64)
            zd = zop_dom_pool["droid"].astype(np.float64)
            zl_n = zl / np.maximum(np.linalg.norm(zl, axis=-1, keepdims=True), 1e-8)
            zd_n = zd / np.maximum(np.linalg.norm(zd, axis=-1, keepdims=True), 1e-8)
            ml = zl_n.mean(axis=0)
            md = zd_n.mean(axis=0)
            cent_cos = float(np.dot(ml, md) / max(np.linalg.norm(ml) * np.linalg.norm(md), 1e-12))
            mmd2 = float(np.sum((ml - md) ** 2))
            m_out["cross_domain_alignment"] = {
                "libero_droid_centroid_cos": round(cent_cos, 4),
                "libero_droid_linear_mmd2": round(mmd2, 5),
            }

        # DROID paired-view L<->R consistency (shared-wrist vs strict zero-wrist!)
        if "droid_paired_views" in val_packs:
            m_out["droid_cross_view"] = _eval_droid_cross_view_consistency(
                enc, val_packs["droid_paired_views"], device=device
            )

        m_out["elapsed_sec"] = round(time.monotonic() - ta, 1)
        all_res["models"][mk] = m_out
        atomic_write_json(all_res, out_path)
        del enc
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print(f"[D13 MultiDomain] Finished {mk} in {m_out['elapsed_sec']}s", flush=True)

    all_res["total_elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(all_res, out_path)
    print(f"[D13 MultiDomain DONE] Saved -> {out_path}", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Stage 2: LIBERO Kinematics Probes, SameBG Margin & Cross-Position xPos
# ---------------------------------------------------------------------------

def run_libero_repr_stage(
    models: List[str],
    seed: int,
    device: torch.device,
    *,
    milestone: Optional[str] = None,
) -> Path:
    D13_LIBERO_REPR_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    tag = f"seed{seed}" + (f"_{milestone}" if milestone else "")
    out_path = D13_LIBERO_REPR_DIR / f"d13_libero_repr_{tag}.json"
    all_res: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {"models": {}}

    chain_kin = fix_libero_kinematics(extract_chain_val_kinematics(max_eps=500, seed=42))
    combo_raw = _extract_combo_test_3d_kinematics()
    co_keep = (combo_raw["fr_arr"] % 16) == 0
    combo_kin = fix_libero_kinematics({k: v[co_keep] for k, v in combo_raw.items()})

    for mk in models:
        art = resolve_model_artifacts(mk, seed=seed, milestone=(milestone if mk in D13_VARIANT_SPECS else None))
        enc_ckpt = art.get("encoder_ckpt")
        if enc_ckpt is None or not Path(enc_ckpt).is_file():
            continue
        ta = time.monotonic()
        enc, _ = load_frozen_d3_encoder(enc_ckpt, device=device)
        bm_res: Dict[str, Any] = {}
        same_bg_zop: Dict[str, Any] = {}
        same_bg_full: Dict[str, Any] = {}

        for bm, kin in (("chain", chain_kin), ("combination", combo_kin)):
            feats = encode_fixed16_clips_for_kinematics(
                enc, benchmark=bm, ep_arr=kin["ep_arr"], fr_arr=kin["fr_arr"], device=device
            )
            ep_arr = kin["ep_arr"]
            act_flat = kin["a7_seq"].reshape(len(ep_arr), -1).astype(np.float32)
            obj_12d = kin["obj_motion_12d"].astype(np.float32)
            bm_entry: Dict[str, Any] = {"saliency_diag": feats["saliency_diag"]}
            for fkey in ("z_op", "full"):
                bm_entry[fkey] = eval_probes_and_retrieval_d2_protocol(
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
                )
            bm_res[bm] = bm_entry
            if bm == "chain":
                zop_norm = torch.from_numpy(feats["z_op"].reshape(len(ep_arr), 32, OP_DIM)).norm(dim=-1)
                _, top8 = torch.topk(zop_norm, k=8, dim=-1)
                same_bg_zop = compute_same_bg_margin_and_xpos(feats["z_op"], kin, top8.numpy(), device)
                same_bg_full = _compute_same_bg_margin_flat(feats["full"], kin, device)

        del enc
        if device.type == "cuda":
            torch.cuda.empty_cache()
        all_res["models"][mk] = {
            "label": art["label"],
            "elapsed_sec": round(time.monotonic() - ta, 1),
            "benchmarks": bm_res,
            "same_bg_and_xpos_zop": same_bg_zop,
            "same_bg_and_xpos_full": same_bg_full,
        }
        atomic_write_json(all_res, out_path)
        print(
            f"[D13 LiberoRepr:{mk}] SameBG(zop/full)="
            f"{same_bg_zop['fixed_sign']['stage_margin']:.4f}/{same_bg_full['fixed_sign']['stage_margin']:.4f} "
            f"xPos_R1={same_bg_zop['fixed_sign']['xPos_R1_pct']}% ({all_res['models'][mk]['elapsed_sec']}s)",
            flush=True,
        )

    all_res["total_elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(all_res, out_path)
    return out_path


# ---------------------------------------------------------------------------
# Stage 3: Exact D6.1 Fine-Grained Execution Probing
# ---------------------------------------------------------------------------

def run_d61_stage(models: List[str], seed: int, device: torch.device, *, milestone: Optional[str] = None) -> Path:
    D13_D61_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with open(D61_GT_DIR / "combo_fine_gt.pkl", "rb") as f:
        episodes: Dict[int, Dict[str, Any]] = pickle.load(f)

    win_refs, win_Y_list, win_gids, win_tasks, win_splits, win_bib, win_offsets = [], [], [], [], [], [], []
    chunk_target_names = [k for k, _ in d61_p1.CHUNK_TARGETS]
    for gid in sorted(episodes.keys()):
        ep = episodes[gid]
        for ch in ep["chunks"]:
            if -2 <= int(ch["rel_chunk_offset"]) <= 1:
                win_refs.append((gid, int(ch["m"])))
                win_Y_list.append([float(ch[k]) for k in chunk_target_names])
                win_gids.append(gid)
                win_tasks.append(ep["task"])
                win_splits.append(ep["split"])
                win_bib.append(bool(ep["is_bib"]))
                win_offsets.append(int(ch["rel_chunk_offset"]))

    win_splits_np = np.asarray(win_splits)
    is_test_w = win_splits_np == "test"
    test_gids = sorted({g for g, ep in episodes.items() if ep["split"] == "test"})
    gid_to_fold = d61_p1._make_task_stratified_ep_folds(test_gids, episodes, n_folds=5, seed=seed)
    test_folds_w = np.array([gid_to_fold[int(g)] for g in np.asarray(win_gids)[is_test_w]], dtype=np.int64)
    win_meta = {
        "Y": np.asarray(win_Y_list, dtype=np.float32),
        "gids": np.asarray(win_gids, dtype=np.int64),
        "tasks": np.asarray(win_tasks),
        "is_bib": np.asarray(win_bib, dtype=bool),
        "is_trainval": ~is_test_w,
        "is_test": is_test_w,
        "test_folds": test_folds_w,
        "offsets": np.asarray(win_offsets, dtype=np.int64),
        "target_names": chunk_target_names,
    }

    ep_target_names = [k for k, _ in d61_p1.EP_RELEASE_TARGETS]
    rel_refs, rel_Y_list, rel_gids, rel_tasks, rel_bib, rel_folds = [], [], [], [], [], []
    for gid in test_gids:
        ep = episodes[gid]
        rel_refs.append((gid, int(ep["m_release"])))
        rel_Y_list.append([float(ep[k]) for k in ep_target_names])
        rel_gids.append(gid)
        rel_tasks.append(ep["task"])
        rel_bib.append(bool(ep["is_bib"]))
        rel_folds.append(gid_to_fold[gid])
    rel_meta = {
        "Y": np.asarray(rel_Y_list, dtype=np.float32),
        "gids": np.asarray(rel_gids, dtype=np.int64),
        "tasks": np.asarray(rel_tasks),
        "is_bib": np.asarray(rel_bib, dtype=bool),
        "folds": np.asarray(rel_folds, dtype=np.int64),
        "target_names": ep_target_names,
    }

    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=LIBERO_P4X4_CACHE_DIR, benchmark="combination")
    tag = f"seed{seed}" + (f"_{milestone}" if milestone else "")
    out_path = D13_D61_DIR / f"d13_d61_probe_summary_{tag}.json"
    all_res: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {"models": {}}

    # Reuse exact verified historical baselines when present
    hist_d61 = D61_DIAG1_DIR / "encoder_probe_summary.json"
    if hist_d61.is_file():
        hd = json.loads(hist_d61.read_text())
        for bmk in ("lam_base", "d3_cell_reuse"):
            if bmk in hd.get("models", {}):
                all_res["models"][bmk] = hd["models"][bmk]

    for mk in models:
        if mk in all_res["models"] and mk in HISTORICAL_BASELINES:
            continue
        art = resolve_model_artifacts(mk, seed=seed, milestone=(milestone if mk in D13_VARIANT_SPECS else None))
        cc_path = art.get("chunk_cache")
        if cc_path is None or not Path(cc_path).is_file():
            continue
        pl = torch.load(cc_path, map_location="cpu", weights_only=False)
        cc_cache = (pl["chunk_latents"], pl["ep_chunk_spans"])

        all_res["models"][mk] = {"label": art["label"], "slices": {}}
        for sl in ("z_op", "z_ctx", "full"):
            X_win = d61_p1._extract_feature_matrix(mk, sl, win_refs, p4x4_idx=p4x4_idx, s4_raw_cache={}, cc_cache=cc_cache)
            X_rel = d61_p1._extract_feature_matrix(mk, sl, rel_refs, p4x4_idx=p4x4_idx, s4_raw_cache={}, cc_cache=cc_cache)
            r = d61_p1.run_all_regimes_for_view(
                X_win=X_win, win_meta=win_meta, X_rel=X_rel, rel_meta=rel_meta, device=device, seed=seed
            )
            all_res["models"][mk]["slices"][sl] = r
        atomic_write_json(all_res, out_path)
        del pl, cc_cache
        print(f"[D13 D6.1] Completed {mk}", flush=True)

    all_res["total_elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(all_res, out_path)
    return out_path


# ---------------------------------------------------------------------------
# Stage 4: Exact D6.3 Cross-Task & Stage-Switching Audit
# ---------------------------------------------------------------------------

@torch.inference_mode()
def _extract_d13_d63_cache(
    model_key: str,
    label: str,
    enc: Any,
    gt_all: Dict[int, Dict[str, Any]],
    gids: List[int],
    p4x4_idx: P4x4ShardIndex,
    device: torch.device,
) -> Dict[str, Any]:
    cache_path = D13_D63_DIR / f"model_{model_key}.pt"
    s4_feats, loc_gid = p4x4_idx.load_episodes_to_gpu(gids, device=device)
    z_op_chunks, z_ctx_chunks = [], []
    step = torch.arange(CHUNK_FRAMES_S4, dtype=torch.long, device=device)[None, :]
    for gid in gids:
        off, ln = loc_gid[gid]
        ep_s4 = s4_feats[off : off + ln]
        m = len(gt_all[gid]["chunks"])
        base_c = torch.arange(m, dtype=torch.long, device=device)[:, None] * CHUNK_FRAMES_S4 + step
        cc = ep_s4[base_c.clamp_max(ln - 1)].float()
        cf = ep_s4[(base_c + CHUNK_FRAMES_S4).clamp_max(ln - 1)].float()
        res = enc.forward_chunks(cc, cf)
        z_op_chunks.append(res["z_op"].half().cpu())
        z_ctx_chunks.append(res["z_ctx"].half().cpu())
    del s4_feats
    if device.type == "cuda":
        torch.cuda.empty_cache()
    payload = {
        "model_key": model_key,
        "label": label,
        "z_op": torch.cat(z_op_chunks, dim=0),
        "z_ctx": torch.cat(z_ctx_chunks, dim=0),
    }
    torch.save(payload, cache_path)
    return payload


def run_d63_stage(models: List[str], seed: int, device: torch.device, *, milestone: Optional[str] = None) -> Path:
    D13_D63_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    meta = torch.load(d63_pkg.D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    bal_pools = torch.load(d63_pkg.D63_CACHE_DIR / "balanced_pools.pt", map_location="cpu", weights_only=False)
    with open(D61_GT_DIR / "combo_fine_gt.pkl", "rb") as f:
        gt_all = pickle.load(f)

    gids = [int(g) for g in meta["ep"]["gid"].tolist()]
    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=LIBERO_P4X4_CACHE_DIR, benchmark="combination")
    ch = meta["ch"]
    ep = meta["ep"]
    st = ch["macro_stage"]
    sp = ch["split"]
    bib = ch["is_bib"]
    N = len(st)
    E = len(ep["gid"])
    priors = d63_re.compute_exact_priors(meta)
    ch_slices = {
        "all_heldout": np.ones(N, dtype=bool),
        "test_unseen10": sp == 1,
        "val_only": sp == 0,
        "bib_all": bib,
        "non_bib_all": ~bib,
        "bib_test": bib & (sp == 1),
        "non_bib_test": (~bib) & (sp == 1),
    }
    ep_slices = {
        "all_heldout": np.ones(E, dtype=bool),
        "test_unseen10": ep["split"] == 1,
        "val_only": ep["split"] == 0,
        "bib_all": ep["is_bib"],
        "non_bib_all": ~ep["is_bib"],
        "bib_test": ep["is_bib"] & (ep["split"] == 1),
        "non_bib_test": (~ep["is_bib"]) & (ep["split"] == 1),
    }

    tag = f"seed{seed}" + (f"_{milestone}" if milestone else "")
    summary_path = D13_D63_DIR / f"d13_d63_summary_{tag}.json"
    summary: Dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.is_file() else {}

    for mk in models:
        art = resolve_model_artifacts(mk, seed=seed, milestone=(milestone if mk in D13_VARIANT_SPECS else None))
        enc_ckpt = art.get("encoder_ckpt")
        if enc_ckpt is None or not Path(enc_ckpt).is_file():
            continue
        ta = time.monotonic()
        d63_pkg.MODEL_SPECS[mk] = {
            "label": art["label"],
            "kind": "d13",
            "has_encoder": True,
            "has_router": False,
            "has_pz_router": False,
            "encoder_ckpt": Path(enc_ckpt),
        }
        d63_re.MODEL_SPECS[mk] = d63_pkg.MODEL_SPECS[mk]
        enc, _ = load_frozen_d3_encoder(enc_ckpt, device=device)
        mcache = _extract_d13_d63_cache(mk, art["label"], enc, gt_all, gids, p4x4_idx, device)
        del enc
        if device.type == "cuda":
            torch.cuda.empty_cache()

        part1, part2 = {}, {}
        for ch_name in ("z_op_cos", "z_ctx_cos", "full_cos"):
            r = d63_re.run_channel_routing(mk, ch_name, meta, mcache, bal_pools, device=device)
            ch_out: Dict[str, Any] = {}
            for pool_name, pr_key, cpr_key in (("nat_all", "nat_all", "conf_nat_all"), ("nat_same", "nat_same", "conf_nat_same")):
                ch_out[pool_name] = {
                    sl_nm: d63_p1._summarize_natural_pool(r[pool_name], priors[pr_key], priors[cpr_key], st, sl_m)
                    for sl_nm, sl_m in ch_slices.items()
                }
            for pool_name, cats in (("bal3_all", (1, 2, 3)), ("bal3_same", (1, 2, 3)), ("bal4_all", (0, 1, 2, 3)), ("bal4_same", (0, 1, 2, 3))):
                ch_out[pool_name] = {
                    sl_nm: d63_p1._summarize_balanced_pool(r[pool_name], cats, st, sl_m)
                    for sl_nm, sl_m in ch_slices.items()
                }
            ch_out["xloc_vs_sameloc_release"] = _audit_xloc_vs_sameloc_routing(r, meta)
            part1[ch_name] = ch_out

            p2_ch: Dict[str, Any] = {}
            for pool_name in ("nat_all", "nat_same", "bal3_all", "bal3_same"):
                pr_nat = priors["nat_all"] if pool_name == "nat_all" else priors["nat_same"]
                w_ss, w_ds, l_ss, l_ds, v_ch = d63_p2._reconstruct_full_arrays(r[pool_name], pool_name, N, pr_nat)
                ep_res = d63_p2._analyze_episode_switching(w_ss, w_ds, l_ss, l_ds, v_ch, meta)
                p2_ch[pool_name] = {sl_nm: d63_p2._summarize_switching_slice(ep_res, sl_m) for sl_nm, sl_m in ep_slices.items()}
            part2[ch_name] = p2_ch

        summary[mk] = {"label": art["label"], "elapsed_sec": round(time.monotonic() - ta, 1), "part1": part1, "part2": part2}
        atomic_write_json(summary, summary_path)
        del mcache
        print(f"[D13 D6.3] Completed {mk}", flush=True)

    return summary_path


# ---------------------------------------------------------------------------
# Stage 5: Phase 0E-KV Single vs Joint Dual-Branch Zeroing (Redundancy Ratio)
# ---------------------------------------------------------------------------

def run_phase0e_stage(
    models: List[str],
    seed: int,
    device: torch.device,
    *,
    n_val: int = 1024,
    milestone: Optional[str] = None,
) -> Path:
    D13_P0E_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    tag = f"seed{seed}" + (f"_{milestone}" if milestone else "")
    out_path = D13_P0E_DIR / f"d13_phase0e_kv_{tag}.json"
    out_all: Dict[str, Any] = {"strict_val_only": True, "n_val": int(n_val)}

    for bm in ("combination", "chain"):
        bm_out: Dict[str, Any] = {}
        gen = torch.Generator(device="cpu").manual_seed(12345)
        all_noise = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)

        for mk in models:
            art = resolve_model_artifacts(mk, seed=seed, milestone=(milestone if mk in D13_VARIANT_SPECS else None))
            cc_path = art.get("chunk_cache")
            ckpt = art["s42_policy"][bm]
            if cc_path is None or (not Path(cc_path).is_file()) or (not Path(ckpt).is_file()):
                continue

            bank = D2FrozenChunkS5Bank(benchmark=bm, chunk_cache_path=Path(cc_path), device=device, seed=DEFAULT_SEED)
            policy, _ = load_d2_policy_from_ckpt(Path(ckpt), device=device)
            policy.eval()

            n_use = min(n_val, bank.num_val_cross_samples())
            valid_idx = bank._val_eval_order[:n_use]
            q_eps = bank.val_episodes[valid_idx]
            q_ks = bank.val_ks[valid_idx]
            d_c1 = bank.val_cross_a[valid_idx]

            cross_b = bank._gather_batch(q_eps, q_ks, d_c1)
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
            bm_out[mk] = m_res

            del bank, policy, cross_b, obs_all, demo_full, pad_full
            if device.type == "cuda":
                torch.cuda.empty_cache()
        out_all[bm] = bm_out
        atomic_write_json(out_all, out_path)

    out_all["elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(out_all, out_path)
    return out_path


# ---------------------------------------------------------------------------
# Stage 6: Phase 0F Conditional Reading Audit on Trained 5% S5 Policies
# ---------------------------------------------------------------------------

def run_phase0f_stage(
    models: List[str],
    seed: int,
    device: torch.device,
    *,
    n_val: int = 1024,
    milestone: Optional[str] = None,
) -> Path:
    D13_P0F_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    orig_models = dict(p0f_mod.MODELS)
    active_models: List[str] = []
    for mk in models:
        art = resolve_model_artifacts(mk, seed=seed, milestone=(milestone if mk in D13_VARIANT_SPECS else None))
        cc = art.get("chunk_cache")
        cp = art["s42_policy"]["combination"]
        chp = art["s42_policy"]["chain"]
        if cc and Path(cc).is_file() and Path(cp).is_file() and Path(chp).is_file():
            p0f_mod.MODELS[mk] = {
                "label": art["label"],
                "short": art["short"],
                "chunk_cache": Path(cc),
                "combo_policy_ckpt": Path(cp),
                "chain_policy_ckpt": Path(chp),
            }
            active_models.append(mk)

    tag = f"seed{seed}" + (f"_{milestone}" if milestone else "")
    out_path = D13_P0F_DIR / f"d13_phase0f_{tag}.json"
    out_all: Dict[str, Any] = {"strict_val_only": True, "contains_test_episodes": False, "n_val": int(n_val)}

    try:
        for bm in ("combination", "chain"):
            ref_bank = D2FrozenChunkS5Bank(
                benchmark=bm,
                chunk_cache_path=orig_models["d3_cell_reuse"]["chunk_cache"],
                device=torch.device("cpu"),
                seed=DEFAULT_SEED,
            )
            ep_gt = p0f_mod._load_stage_and_goal_gt(bm, ref_bank)
            meta = p0f_mod._load_rich_metadata(bm, ref_bank)

            n_use = min(n_val, ref_bank.num_val_cross_samples())
            valid_idx = ref_bank._val_eval_order[:n_use]
            q_eps = ref_bank.val_episodes[valid_idx].astype(np.int64)
            q_ks = ref_bank.val_ks[valid_idx].astype(np.int64)
            d_c1 = ref_bank.val_cross_a[valid_idx].astype(np.int64)
            d_wrong = ref_bank.val_wrong_demos[valid_idx].astype(np.int64)
            cond_idx = p0f_mod._build_condition_episode_indices(bm, ref_bank, ep_gt, meta, q_eps, q_ks, d_c1, d_wrong)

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

            bm_models = {mk: p0f_mod._eval_model_benchmark(mk, bm, shared_setup, device) for mk in active_models}
            out_all[bm] = {"benchmark": bm, "n_val": n_use, "models": bm_models}
            atomic_write_json(out_all, out_path)
    finally:
        p0f_mod.MODELS.clear()
        p0f_mod.MODELS.update(orig_models)

    out_all["elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(out_all, out_path)
    return out_path


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--models",
        nargs="+",
        default=["lam_base", "d3_cell_reuse", "d13_lam", "d13_reuse"],
        choices=("lam_base", "d3_cell_reuse", "d13_lam", "d13_reuse"),
    )
    p.add_argument(
        "--stages",
        nargs="+",
        default=["multi_domain", "libero_repr", "d61", "d63"],
        choices=("multi_domain", "libero_repr", "d61", "d63", "phase0e", "phase0f"),
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--milestone", type=str, default=None, help="Optional milestone e.g. step_016000")
    p.add_argument("--libero-p4x4-dir", type=Path, default=LIBERO_P4X4_CACHE_DIR)
    p.add_argument("--libero-s4-dir", type=Path, default=LIBERO_S4_CACHE_DIR)
    p.add_argument("--droid-cache-dir", type=Path, default=None)
    p.add_argument("--val-clips", type=int, default=512)
    args = p.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if "multi_domain" in args.stages:
        run_multi_domain_stage(
            args.models, args.seed, device,
            libero_p4x4_dir=args.libero_p4x4_dir,
            libero_s4_dir=args.libero_s4_dir,
            droid_cache_dir=args.droid_cache_dir,
            milestone=args.milestone,
            val_clips=args.val_clips,
        )
    if "libero_repr" in args.stages:
        run_libero_repr_stage(args.models, args.seed, device, milestone=args.milestone)
    if "d61" in args.stages:
        run_d61_stage(args.models, args.seed, device, milestone=args.milestone)
    if "d63" in args.stages:
        run_d63_stage(args.models, args.seed, device, milestone=args.milestone)
    if "phase0e" in args.stages:
        run_phase0e_stage(args.models, args.seed, device, milestone=args.milestone)
    if "phase0f" in args.stages:
        run_phase0f_stage(args.models, args.seed, device, milestone=args.milestone)


if __name__ == "__main__":
    main()
