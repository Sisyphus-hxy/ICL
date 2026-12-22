#!/usr/bin/env python3
"""D9.1 Complete Offline, D6.3, Selective Audit, Container Probe & D6.1 Diagnostics Suite.

Strictly reuses D6.1 / D6.3 read-only caches (zero mutation to D6.1/D6.3) and evaluates
Arm A (`d91_shuffled`) and Arm B (`d91_selective`) across all Phase 2 metrics:
  1. `offline`   : Val Self / Cross_Soft / Cross_Top1 / Null / Shuffle R^2 & Donor Necessity,
                   effective coverage & local weight distributions, eRank / Aniso, pretrain grad
                   calibration history, plus Chain Val & Combo Unseen-10 kinematics probes
                   (Act R^2, Obj R^2, Stage F1, xSc/xObj/xTask mAP, Same-BG Stage Margin, xPos).
  2. `d63`       : Exact D6.3 Parts 1, 2 & 3 on ALL 4 channels (`router`, `z_op_cos`, `z_ctx_cos`,
                   `full_cos`): Grasp SS_DG, Release DS_SG, BiB Exact/SameBiB/OppBiB/OppGL,
                   Bal3 & NatAll SwitchScore / Strict Flip / Robust Flip, Part 3D BiB asymmetry.
  3. `selective` : Deep audit using each arm's trained 16K EMA D3 `forward_pred` & Global Router on
                   held-out Combination (12,943 chunks / 103,544 active cells):
                   - Held-out Self / Cross_Soft / Cross_Top1 / Null / Shuffle R^2 & Donor Necessity
                   - Effective coverage (`eff_cov_soft`, `eff_cov_top1`), `sigma_ema`, Delta/w quantiles
                   - Per-stage (`approach..retreat`) x camera (`cam0/cam1`) selective weights
                   - BiB Release 4-bucket Delta & w_sel (`Exact`, `CLSC`, `SLDC`, `DLDC`).
  4. `container` : Same-Location Different-Container discrimination probe (10 shared locs, AUROC + cos margin).
  5. `d61`       : Exact D6.1 fine-grained execution probes (`All-8 R^2`, `BiB descent_vz`, `BiB XY MAE`,
                   `WithinTask Resid`, `RelMomentResid`, `WithinTask PairDiff`).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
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
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from e34.eval_repr_multidata import _extract_combo_test_3d_kinematics
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINOV2_P4X4_CACHE_DIR,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
)
from exp_d.d2.eval_repr import extract_chain_val_kinematics
from exp_d.d3.eval_repr import eval_probes_and_retrieval_d2_protocol
from exp_d.d3.model import detrend_2d_spatial_position, load_frozen_d3_encoder
from exp_d.d4_4.stage_audit import fix_libero_kinematics
from exp_d.d6.eval_offline import _build_val_packs, compute_same_bg_margin_and_xpos
from exp_d.d6_1 import D61_DIAG1_DIR, D61_GT_DIR
import exp_d.d6_1.diag1_encoder_probe as d61_p1
from exp_d.d6_2 import D62_GT_DIR
import exp_d.d6_3 as d63_pkg
import exp_d.d6_3.model_loader as d63_ml
import exp_d.d6_3.part1_cross_task_reuse as d63_p1
import exp_d.d6_3.part2_stage_switching as d63_p2
import exp_d.d6_3.part3_reuse_effectiveness as d63_p3
import exp_d.d6_3.routing_engine as d63_re
from exp_d.d7.eval_d63_diag import _audit_xloc_vs_sameloc_routing
from exp_d.d7_a.eval_diagnostics import _dual_ridge_binary_cv_scores, _same_loc_cosine_separability
from exp_d.d8_1.eval_diagnostics import encode_fixed16_clips_for_kinematics

from exp_d.d9_1 import (
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    D91_DIAG_DIR,
    DEFAULT_SEED,
    TOP_K_ACTIVE_CELLS,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d9_1.model import D91BehaviorModel
from exp_d.d9_1.phase0_diag import CAM1_CENTER, _weighted_summary, eval_d3_native_pair_losses
from exp_d.d9_1.pretrain import evaluate_d91_validation

D91_OFFLINE_DIR = D91_DIAG_DIR / "offline"
D91_D63_DIR = D91_DIAG_DIR / "d63"
D91_SELECTIVE_DIR = D91_DIAG_DIR / "selective"
D91_CONTAINER_DIR = D91_DIAG_DIR / "container"
D91_D61_DIR = D91_DIAG_DIR / "d61"

STAGE_NAMES = ["approach", "grasp", "carry", "release", "retreat"]


def load_d91_full_model_ema(full_ckpt: Path, device: torch.device) -> D91BehaviorModel:
    """Load D9.1 `latest_full.pt` with EMA shadow weights copied into trainable params."""
    pl = torch.load(full_ckpt, map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    model = D91BehaviorModel(
        weight_mode=str(cfg.get("weight_mode", "selective")),
        shuffle_mode=str(cfg.get("shuffle_mode", "per_rank_cam")),
        reweight_mixture=bool(cfg.get("reweight_mixture", False)),
        cov_floor=float(cfg.get("cov_floor", 0.15)),
        sigma_min=float(cfg.get("sigma_min", 0.02)),
        sigma_ema_decay=float(cfg.get("sigma_ema_decay", 0.98)),
        top_k_active_cells=int(cfg.get("top_k_active_cells", TOP_K_ACTIVE_CELLS)),
        top_k_donors=int(cfg.get("top_k_donors", CELL_TOP_K_DONORS)),
    ).to(device)
    model.load_state_dict(pl["model"], strict=True)
    if "ema" in pl:
        trainable = [p for p in model.parameters() if p.requires_grad]
        for p, sh in zip(trainable, pl["ema"]["shadow_params"]):
            p.data.copy_(sh.to(device=device, dtype=p.dtype))
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Stage 1: Offline Val Reuse + Kinematics + Same-BG Margin + xPos
# ---------------------------------------------------------------------------

def run_offline_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D91_OFFLINE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    out_path = D91_OFFLINE_DIR / f"d91_offline_summary_seed{seed}.json"
    all_res: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {}

    chain_kin = fix_libero_kinematics(extract_chain_val_kinematics(max_eps=500, seed=42))
    combo_raw = _extract_combo_test_3d_kinematics()
    co_keep = (combo_raw["fr_arr"] % 16) == 0
    combo_kin = fix_libero_kinematics({k: v[co_keep] for k, v in combo_raw.items()})
    vp0 = _build_val_packs()

    for arm in arms:
        ta = time.monotonic()
        spec = VARIANT_SPECS[arm]
        pre_dir = variant_pretrain_dir(arm, seed)
        print(f"\n=== [D9.1 Offline] {arm} ({spec['label']}) ===", flush=True)

        full_m = load_d91_full_model_ema(pre_dir / "latest_full.pt", device=device)
        val_m = evaluate_d91_validation(full_m, vp0, device=device)
        del full_m
        torch.cuda.empty_cache()

        enc, _ = load_frozen_d3_encoder(pre_dir / "encoder_ema.pt", device=device)
        bm_res: Dict[str, Any] = {}
        same_bg_diag: Dict[str, Any] = {}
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
                    feats[fkey], ep_arr=ep_arr, act_flat=act_flat, obj_12d=obj_12d,
                    stage=kin["manip_stage"].astype(np.int64),
                    grip_bin=kin["grip_bin"].astype(np.int64),
                    benchmark=bm, device=device,
                    layout_arr=kin.get("layout_arr"),
                    obj_cat_arr=kin.get("obj_cat_arr"),
                    tid_arr=kin.get("tid_arr"),
                )
            bm_res[bm] = bm_entry
            if bm == "chain":
                zop_norm = torch.from_numpy(feats["z_op"].reshape(len(ep_arr), 32, OP_DIM)).norm(dim=-1)
                _, top8 = torch.topk(zop_norm, k=8, dim=-1)
                same_bg_diag = compute_same_bg_margin_and_xpos(feats["z_op"], kin, top8.numpy(), device)
        del enc
        torch.cuda.empty_cache()

        pre_metrics = json.loads((pre_dir / "metrics.json").read_text()) if (pre_dir / "metrics.json").is_file() else {}
        all_res[arm] = {
            "label": spec["label"],
            "elapsed_sec": round(time.monotonic() - ta, 1),
            "val_reuse": val_m,
            "grad_calibration": pre_metrics.get("grad_calibration", []),
            "kinematics": {"benchmarks": bm_res, "same_bg_and_xpos": same_bg_diag},
        }
        atomic_write_json(all_res, out_path)
        print(
            f"[D9.1 Offline:{arm}] Val R2(S/Soft/T1/N/Sh)={val_m['mean_reuse_self_r2']:.3f}/"
            f"{val_m['mean_reuse_soft_r2']:.3f}/{val_m['mean_reuse_top1_r2']:.3f}/"
            f"{val_m['mean_reuse_null_r2']:.3f}/{val_m['mean_reuse_shuf_r2']:.3f} "
            f"cov={val_m['mean_eff_cov_soft']:.3f}/{val_m['mean_eff_cov_top1']:.3f} "
            f"eRank={val_m['pooled_z_op']['erank_tok']} | "
            f"SameBG Margin={same_bg_diag['fixed_sign']['stage_margin']:.4f} "
            f"xPos_R1={same_bg_diag['fixed_sign']['xPos_R1_pct']}% ({all_res[arm]['elapsed_sec']}s)",
            flush=True,
        )

    del vp0
    print(f"[D9.1 Offline DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Stage 2: Full D6.3 Diagnostics (Router + Exported z_op / z_ctx / full)
# ---------------------------------------------------------------------------

def _register_d91_in_d63(model_entries: Dict[str, Dict[str, Any]]) -> None:
    orig_load = d63_ml.load_model_ema
    for mk, entry in model_entries.items():
        d63_pkg.MODEL_SPECS[mk] = entry
        d63_re.MODEL_SPECS[mk] = entry
        d63_ml.MODEL_SPECS[mk] = entry
        d63_p3.MODEL_SPECS[mk] = entry

    def _patched_load(model_key: str, device: torch.device):
        if model_key in model_entries:
            return load_d91_full_model_ema(model_entries[model_key]["full_ckpt"], device=device)
        return orig_load(model_key, device=device)

    d63_ml.load_model_ema = _patched_load
    d63_p3.load_model_ema = _patched_load


@torch.inference_mode()
def _extract_d91_d63_cache(
    arm: str,
    label: str,
    model: D91BehaviorModel,
    gt_all: Dict[int, Dict[str, Any]],
    gids: List[int],
    p4x4_idx: P4x4ShardIndex,
    meta: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    N = int(len(meta["ch"]["task_id"]))
    z_ctx = torch.empty((N, NUM_SPATIAL_TOKENS, CTX_DIM), dtype=torch.float16)
    z_op = torch.empty((N, NUM_SPATIAL_TOKENS, OP_DIM), dtype=torch.float16)

    model.eval()
    mm_cache: Dict[str, np.ndarray] = {}
    step_c = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)[None, :]
    ptr = 0
    for gid in gids:
        ep = gt_all[gid]
        M = int(ep["M"])
        rec = p4x4_idx.records_by_gid[gid]
        pf = rec["patches_file"]
        if pf not in mm_cache:
            mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
        off, ln = int(rec["offset"]), int(rec["length"])
        ep_arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)

        starts = np.arange(M, dtype=np.int64)[:, None] * CHUNK_FRAMES_S4
        safe_c = np.minimum(starts + step_c, ln - 1)
        clip_c = torch.from_numpy(ep_arr[safe_c]).to(device=device, dtype=torch.float32)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            b_t = model.encode_local_behavior(clip_c, None)
        z_ctx[ptr : ptr + M] = b_t[..., :CTX_DIM].to(torch.float16).cpu()
        z_op[ptr : ptr + M] = b_t[..., CTX_DIM:].to(torch.float16).cpu()
        ptr += M
    mm_cache.clear()
    assert ptr == N

    rm = model.reuse_module
    temp = float(rm.log_temp.exp().clamp(0.05, 0.50).item())
    K_act = int(meta["saliency_top_idx"].shape[1])

    z_op_all = z_op.to(device=device, dtype=torch.float32)
    gate_all = meta["saliency_gate"].to(device=device, dtype=torch.float32)
    tidx_all = meta["saliency_top_idx"].to(device=device, dtype=torch.long)
    z_gated = z_op_all * gate_all.unsqueeze(-1)
    b_idx = torch.arange(N, device=device)[:, None].expand(N, K_act)
    z_flat = z_gated[b_idx, tidx_all].reshape(N * K_act, OP_DIM)
    cell_flat = tidx_all.reshape(N * K_act)
    sp_f = cell_flat % NUM_PATCHES_4X4
    cam_f = cell_flat // NUM_PATCHES_4X4
    z_det = detrend_2d_spatial_position(z_flat, sp_f)

    d_rk = int(rm.cam_emb.embedding_dim)
    q_cell = torch.empty((N * K_act, d_rk), dtype=torch.float16)
    k_cell = torch.empty((N * K_act, d_rk), dtype=torch.float16)
    for s in range(0, N * K_act, 4096):
        e = min(s + 4096, N * K_act)
        qc = F.normalize(rm.q_proj(z_det[s:e]) + rm.cam_emb(cam_f[s:e]), dim=-1, eps=1e-6)
        kc = F.normalize(rm.k_proj(z_det[s:e]) + rm.cam_emb(cam_f[s:e]), dim=-1, eps=1e-6)
        q_cell[s:e] = qc.to(torch.float16).cpu()
        k_cell[s:e] = kc.to(torch.float16).cpu()

    out = {
        "model_key": arm,
        "label": label,
        "z_ctx": z_ctx,
        "z_op": z_op,
        "router_kind": "d6_cell",
        "router_temp": temp,
        "top_k_donors": int(rm.top_k_donors),
        "q_cell": q_cell.reshape(N, K_act, d_rk),
        "k_cell": k_cell.reshape(N, K_act, d_rk),
    }
    torch.save(out, D91_D63_DIR / f"model_{arm}.pt")
    del z_op_all, gate_all, tidx_all, z_gated, z_flat, z_det
    torch.cuda.empty_cache()
    return out


def run_d63_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D91_D63_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    entries: Dict[str, Dict[str, Any]] = {}
    for arm in arms:
        spec = VARIANT_SPECS[arm]
        entries[arm] = {
            "label": spec["label"],
            "kind": "d91",
            "has_encoder": True,
            "has_router": True,
            "has_pz_router": False,
            "router_kind": "d6_cell",
            "encoder_ckpt": variant_pretrain_dir(arm, seed) / "encoder_ema.pt",
            "full_ckpt": variant_pretrain_dir(arm, seed) / "latest_full.pt",
        }
    _register_d91_in_d63(entries)

    meta = torch.load(d63_pkg.D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    priors = torch.load(d63_pkg.D63_CACHE_DIR / "exact_priors.pt", map_location="cpu", weights_only=False)
    bal_pools = torch.load(d63_pkg.D63_CACHE_DIR / "balanced_pools.pt", map_location="cpu", weights_only=False)
    pair_sets = torch.load(d63_pkg.D63_CACHE_DIR / "part3_pair_sets.pt", map_location="cpu", weights_only=False)

    with open(D62_GT_DIR / "combo_fine_gt_aug.pkl", "rb") as f:
        gt_all = pickle.load(f)
    gids = meta["ep"]["gid"].tolist()
    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    reg_feats = d63_p3.compute_pair_physical_and_visual_features(
        pair_sets["reg_q"], pair_sets["reg_d"], meta, device=device
    )

    ch = meta["ch"]
    ep = meta["ep"]
    N = len(ch["task_id"])
    E = len(ep["gid"])
    st = ch["macro_stage"]
    sp = ch["split"]
    bib = ch["is_bib"]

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

    summary_path = D91_D63_DIR / f"d91_d63_summary_seed{seed}.json"
    summary: Dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.is_file() else {}

    for arm in arms:
        ta = time.monotonic()
        spec = VARIANT_SPECS[arm]
        print(f"\n=== [D9.1 D6.3] Extracting & routing {arm} ({spec['label']}) ===", flush=True)
        model = load_d91_full_model_ema(variant_pretrain_dir(arm, seed) / "latest_full.pt", device=device)
        mcache = _extract_d91_d63_cache(arm, spec["label"], model, gt_all, gids, p4x4_idx, meta, device)
        del model
        torch.cuda.empty_cache()

        routings: Dict[str, Dict[str, Any]] = {}
        for ch_name in ("router", "z_op_cos", "z_ctx_cos", "full_cos"):
            r_res = d63_re.run_channel_routing(arm, ch_name, meta, mcache, bal_pools, device=device)
            torch.save(r_res, D91_D63_DIR / f"routing_{arm}_{ch_name}.pt")
            routings[ch_name] = r_res

        part1: Dict[str, Any] = {}
        for ch_name, r in routings.items():
            ch_out: Dict[str, Any] = {}
            for pool_name, pr_key, cpr_key in (
                ("nat_all", "nat_all", "conf_nat_all"),
                ("nat_same", "nat_same", "conf_nat_same"),
            ):
                ch_out[pool_name] = {
                    sl_nm: d63_p1._summarize_natural_pool(r[pool_name], priors[pr_key], priors[cpr_key], st, sl_m)
                    for sl_nm, sl_m in ch_slices.items()
                }
            for pool_name, cats in (
                ("bal3_all", (1, 2, 3)),
                ("bal3_same", (1, 2, 3)),
                ("bal4_all", (0, 1, 2, 3)),
                ("bal4_same", (0, 1, 2, 3)),
            ):
                ch_out[pool_name] = {
                    sl_nm: d63_p1._summarize_balanced_pool(r[pool_name], cats, st, sl_m)
                    for sl_nm, sl_m in ch_slices.items()
                }
            ch_out["xloc_vs_sameloc_release"] = _audit_xloc_vs_sameloc_routing(r, meta)
            part1[ch_name] = ch_out

        part2: Dict[str, Any] = {}
        for ch_name, r in routings.items():
            p2_ch: Dict[str, Any] = {}
            for pool_name in ("nat_all", "nat_same", "bal3_all", "bal3_same"):
                pr_nat = priors["nat_all"] if pool_name == "nat_all" else priors["nat_same"]
                w_ss, w_ds, l_ss, l_ds, v_ch = d63_p2._reconstruct_full_arrays(
                    r[pool_name], pool_name, N, pr_nat
                )
                ep_res = d63_p2._analyze_episode_switching(w_ss, w_ds, l_ss, l_ds, v_ch, meta)
                p2_ch[pool_name] = {
                    sl_nm: d63_p2._summarize_switching_slice(ep_res, sl_m)
                    for sl_nm, sl_m in ep_slices.items()
                }
            part2[ch_name] = p2_ch

        orig_cache_dir = d63_p3.D63_CACHE_DIR
        d63_p3.D63_CACHE_DIR = D91_D63_DIR
        try:
            part3 = d63_p3.evaluate_model_part3(arm, meta, pair_sets, reg_feats, device=device)
        finally:
            d63_p3.D63_CACHE_DIR = orig_cache_dir

        summary[arm] = {
            "label": spec["label"],
            "elapsed_sec": round(time.monotonic() - ta, 1),
            "part1": part1,
            "part2": part2,
            "part3": part3,
        }
        atomic_write_json(summary, summary_path)

        r_sw = part2["router"]["bal3_all"]["all_heldout"]["switch_score_w"]
        r_fl = part2["router"]["bal3_all"]["all_heldout"]["flip_strict_pct"]
        z_sw = part2["z_op_cos"]["bal3_all"]["all_heldout"]["switch_score_w"]
        z_fl = part2["z_op_cos"]["bal3_all"]["all_heldout"]["flip_strict_pct"]
        p3d = part3["part3d_bib_precision_asymmetry"]["release_2x2_same_goal_loc"]
        print(
            f"[D9.1 D6.3:{arm:13s}] Router(Sw={r_sw:+.3f}, Flip={r_fl:.1f}%) | "
            f"Export z_op(Sw={z_sw:+.3f}, Flip={z_fl:.1f}%) | "
            f"BiB SameGL Exact={p3d['bib_from_bib_exact_DSSG']:+.4f} vs Opp={p3d['bib_from_nb_sameGL']:+.4f} "
            f"(p={p3d['bib_exact_vs_sameGL_oppBib']['p']}) ({summary[arm]['elapsed_sec']}s)",
            flush=True,
        )
        del routings, mcache
        torch.cuda.empty_cache()

    print(f"[D9.1 D6.3 DONE] Saved -> {summary_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return summary_path


# ---------------------------------------------------------------------------
# Stage 3: D9.1 Selective Weight & Held-Out Donor Necessity Audit
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_selective_audit_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D91_SELECTIVE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    meta = torch.load(d63_pkg.D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    ch = meta["ch"]

    valid_idx = np.where(ch["has_next"])[0]
    N = len(valid_idx)
    st_v = ch["macro_stage"][valid_idx]
    tid_v = ch["task_id"][valid_idx]
    ep_v = ch["gid"][valid_idx]
    src_v = ch["src_loc_id"][valid_idx]
    gloc_v = ch["goal_loc_id"][valid_idx]
    gex_v = ch["goal_exact_id"][valid_idx]
    bib_v = ch["is_bib"][valid_idx]

    gate_all = meta["saliency_gate"][valid_idx].float()
    top_idx_all = meta["saliency_top_idx"][valid_idx].long()
    ctx_all = meta["ctx_reuse"][valid_idx].float()
    tgt_all = meta["tgt_reuse"][valid_idx].float()

    # Build held-out BiB Release forced-pair sets (Exact, SLDC, CLSC, DLDC)
    rng = np.random.default_rng(9501)
    bib_rel_idx = np.where((st_v == 3) & bib_v)[0]
    rel_all_idx = np.where(st_v == 3)[0]
    bib_buckets_idx: Dict[str, Tuple[List[int], List[int]]] = {
        "Exact_DS_SG": ([], []),
        "SameLoc_DiffContainer": ([], []),
        "CrossLoc_SameContainer": ([], []),
        "DiffLoc_DiffContainer": ([], []),
    }
    for qi in bib_rel_idx.tolist():
        cand = rel_all_idx[tid_v[rel_all_idx] != tid_v[qi]]
        masks = {
            "Exact_DS_SG": (src_v[cand] != src_v[qi]) & (gex_v[cand] == gex_v[qi]),
            "SameLoc_DiffContainer": (gloc_v[cand] == gloc_v[qi]) & (~bib_v[cand]),
            "CrossLoc_SameContainer": (gloc_v[cand] != gloc_v[qi]) & (bib_v[cand]),
            "DiffLoc_DiffContainer": (src_v[cand] != src_v[qi]) & (gloc_v[cand] != gloc_v[qi]) & (~bib_v[cand]),
        }
        for bname, bm in masks.items():
            sub = cand[bm]
            if len(sub) == 0:
                continue
            take = sub if len(sub) <= 12 else rng.choice(sub, size=12, replace=False)
            for dj in take.tolist():
                bib_buckets_idx[bname][0].append(qi)
                bib_buckets_idx[bname][1].append(dj)

    out_path = D91_SELECTIVE_DIR / f"d91_selective_audit_seed{seed}.json"
    results: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {}

    for arm in arms:
        ta = time.monotonic()
        spec = VARIANT_SPECS[arm]
        print(f"\n=== [D9.1 Selective Audit] {arm} ({spec['label']}) ===", flush=True)
        model = load_d91_full_model_ema(variant_pretrain_dir(arm, seed) / "latest_full.pt", device=device)
        rm = model.reuse_module
        rm.eval()
        sigma = float(rm.sigma_ema.clamp_min(rm.sigma_min).item())

        # Load extracted z_op from D6.3 cache
        mc = torch.load(D91_D63_DIR / f"model_{arm}.pt", map_location="cpu", weights_only=False)
        z_op_all = mc["z_op"][valid_idx].float()
        z_op_g_all = z_op_all * gate_all.unsqueeze(-1)
        del mc

        # 1. Held-out Active-Cell Routed evaluation across 20 random B=256 batches (5,120 chunks / 40,960 active cells)
        rng_b = np.random.default_rng(9505)
        K_act = TOP_K_ACTIVE_CELLS
        all_w_soft, all_w_t1, all_pos_d, all_st, all_cam = [], [], [], [], []
        sse = {m: 0.0 for m in ("self", "soft", "soft_sel", "t1", "null", "shuf")}
        l_acc = {m: [] for m in ("self", "soft", "t1", "null", "shuf")}
        sum_y = torch.zeros((OP_DIM,), dtype=torch.float64)
        sum_y2 = 0.0
        n_cells_tot = 0

        for _ in range(20):
            b_idx = rng_b.choice(N, size=256, replace=False)
            B = len(b_idx)
            zb = z_op_g_all[b_idx].to(device)
            cb = ctx_all[b_idx].to(device)
            tb = tgt_all[b_idx].to(device)
            ti = top_idx_all[b_idx].to(device)
            ep_b = torch.from_numpy(ep_v[b_idx]).to(device)

            zc = zb.gather(1, ti[..., None].expand(B, K_act, OP_DIM)).reshape(B * K_act, OP_DIM)
            cc = cb.gather(1, ti[..., None].expand(B, K_act, OP_DIM)).reshape(B * K_act, OP_DIM)
            tc = tb.gather(1, ti[..., None].expand(B, K_act, OP_DIM)).reshape(B * K_act, OP_DIM)
            cid = ti.reshape(B * K_act)
            epc = ep_b[:, None].expand(B, K_act).reshape(B * K_act)

            W, _, _, _, top1_idx, topk_idx, p_topk = rm.compute_relation_weights_with_topk(
                zc, zc, cid, cid, epc, epc
            )
            ls_c, lc_qk, delta_qk = rm.compute_substitution_costs(zc, zc, cc, tc, cid, topk_idx)
            pos_d = F.relu(delta_qk)
            w_sel = torch.exp(-pos_d / sigma)
            w_cell_s = (p_topk * w_sel).sum(dim=-1)
            w_cell_t1 = w_sel[:, 0]

            # Predictions: Self, Soft(D3), Soft(Sel), Top1, Null, Shuf
            z_soft = W @ zc
            pw = p_topk * w_sel
            p_sel = pw / pw.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            z_soft_sel = (p_sel.unsqueeze(-1) * zc[topk_idx]).sum(dim=1)
            z_t1 = zc[top1_idx]
            sh_perm = torch.randperm(zc.shape[0], device=device)
            same_m = epc[sh_perm] == epc
            if same_m.any():
                sh_perm[same_m] = (sh_perm[same_m] + K_act) % zc.shape[0]
            z_sh = zc[sh_perm]

            p_self = rm.forward_pred(cc, zc, cid, None)
            p_soft = rm.forward_pred(cc, z_soft, cid, None)
            p_soft_sel = rm.forward_pred(cc, z_soft_sel, cid, None)
            p_t1 = rm.forward_pred(cc, z_t1, cid, None)
            p_null = rm.forward_pred(cc, torch.zeros_like(zc), cid, None)
            p_shuf = rm.forward_pred(cc, z_sh, cid, None)

            for nm, pr in (
                ("self", p_self),
                ("soft", p_soft),
                ("soft_sel", p_soft_sel),
                ("t1", p_t1),
                ("null", p_null),
                ("shuf", p_shuf),
            ):
                sse[nm] += float((pr - tc).double().square().sum().item())
            for nm, pr in (("self", p_self), ("soft", p_soft), ("t1", p_t1), ("null", p_null), ("shuf", p_shuf)):
                l_acc[nm].append(rm.per_cell_pred_loss(pr, tc).cpu().numpy())

            sum_y += tc.double().sum(dim=0).cpu()
            sum_y2 += float(tc.double().square().sum().item())
            n_cells_tot += int(zc.shape[0])

            all_w_soft.append(w_cell_s.cpu().numpy())
            all_w_t1.append(w_cell_t1.cpu().numpy())
            all_pos_d.append(pos_d[:, 0].cpu().numpy())
            all_st.append(np.repeat(st_v[b_idx], K_act))
            all_cam.append((cid // NUM_PATCHES_4X4).cpu().numpy())

        w_soft_np = np.concatenate(all_w_soft)
        w_t1_np = np.concatenate(all_w_t1)
        pos_d_np = np.concatenate(all_pos_d)
        st_np = np.concatenate(all_st)
        cam_np = np.concatenate(all_cam)

        mean_y = sum_y / float(n_cells_tot)
        var_y = (sum_y2 / float(n_cells_tot) - float(mean_y.square().sum().item())) / float(OP_DIM)
        r2_held = {
            nm: round(1.0 - (sse[nm] / float(n_cells_tot * OP_DIM)) / max(var_y, 1e-8), 4)
            for nm in sse
        }
        ls_v = np.concatenate(l_acc["self"])
        lso_v = np.concatenate(l_acc["soft"])
        lt1_v = np.concatenate(l_acc["t1"])
        ln_v = np.concatenate(l_acc["null"])
        lsh_v = np.concatenate(l_acc["shuf"])
        _, p_soft_vs_null = wilcoxon(ln_v - lso_v)
        _, p_soft_vs_shuf = wilcoxon(lsh_v - lso_v)

        # Stage-wise breakdown
        stage_bd: Dict[str, Any] = {}
        for s_code, s_name in enumerate(STAGE_NAMES):
            ms = st_np == s_code
            if not ms.any():
                continue
            mc0 = ms & (cam_np == 0)
            mc1 = ms & (cam_np == 1)
            stage_bd[s_name] = {
                "n_active_cells": int(ms.sum()),
                "w_soft_mean": round(float(w_soft_np[ms].mean()), 4),
                "w_top1_mean": round(float(w_t1_np[ms].mean()), 4),
                "w_cam0_top1": round(float(w_t1_np[mc0].mean()), 4) if mc0.any() else float("nan"),
                "w_cam1_top1": round(float(w_t1_np[mc1].mean()), 4) if mc1.any() else float("nan"),
                "pos_delta_mean": round(float(pos_d_np[ms].mean()), 5),
            }

        # 2. BiB Release 4-bucket forced-pair audit with this arm's trained forward_pred & sigma
        bib_audit: Dict[str, Any] = {}
        for bname, (ql, dl) in bib_buckets_idx.items():
            if not ql:
                continue
            qa = np.array(ql, dtype=np.int64)
            da = np.array(dl, dtype=np.int64)
            rp = eval_d3_native_pair_losses(model, z_op_g_all, ctx_all, tgt_all, qa, da, device)
            summ = _weighted_summary(rp["delta"], rp["gain"], top_idx_all.numpy()[qa], sigma=sigma)
            summ.pop("_arrays")
            bib_audit[bname] = summ

        results[arm] = {
            "label": spec["label"],
            "sigma_ema": round(sigma, 5),
            "n_heldout_active_cells": int(n_cells_tot),
            "heldout_r2": r2_held,
            "donor_necessity": {
                "soft_gain_vs_null": round(float((ln_v - lso_v).mean()), 5),
                "soft_gain_vs_shuf": round(float((lsh_v - lso_v).mean()), 5),
                "top1_gain_vs_null": round(float((ln_v - lt1_v).mean()), 5),
                "top1_gain_vs_shuf": round(float((lsh_v - lt1_v).mean()), 5),
                "wilcoxon_p_soft_vs_null": float(f"{p_soft_vs_null:.2e}"),
                "wilcoxon_p_soft_vs_shuf": float(f"{p_soft_vs_shuf:.2e}"),
            },
            "weight_distribution": {
                "eff_cov_soft": round(float(w_soft_np.mean()), 4),
                "eff_cov_top1": round(float(w_t1_np.mean()), 4),
                "w_cam0_top1": round(float(w_t1_np[cam_np == 0].mean()), 4),
                "w_cam1_top1": round(float(w_t1_np[cam_np == 1].mean()), 4),
                "w_t1_quantiles_p10_25_50_75_90": [
                    round(float(x), 4) for x in np.percentile(w_t1_np, [10, 25, 50, 75, 90])
                ],
                "pos_delta_quantiles_p10_25_50_75_90": [
                    round(float(x), 5) for x in np.percentile(pos_d_np, [10, 25, 50, 75, 90])
                ],
            },
            "stage_breakdown": stage_bd,
            "bib_release_buckets": bib_audit,
            "elapsed_sec": round(time.monotonic() - ta, 1),
        }
        atomic_write_json(results, out_path)
        print(
            f"[D9.1 Selective:{arm}] Heldout R2(S/Soft/T1/N/Sh)={r2_held['self']}/{r2_held['soft']}/"
            f"{r2_held['t1']}/{r2_held['null']}/{r2_held['shuf']} | "
            f"cov={results[arm]['weight_distribution']['eff_cov_soft']:.3f}/"
            f"{results[arm]['weight_distribution']['eff_cov_top1']:.3f} sig={sigma:.4f} | "
            f"BiB w_c1_act: Exact={bib_audit['Exact_DS_SG']['w_cam1_act']:.3f} "
            f"CLSC={bib_audit['CrossLoc_SameContainer']['w_cam1_act']:.3f} "
            f"SLDC={bib_audit['SameLoc_DiffContainer']['w_cam1_act']:.3f} ({results[arm]['elapsed_sec']}s)",
            flush=True,
        )
        del model, z_op_all, z_op_g_all
        torch.cuda.empty_cache()

    print(f"[D9.1 Selective Audit DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Stage 4: Same-Location Different-Container Probe
# ---------------------------------------------------------------------------

def run_container_probe_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D91_CONTAINER_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    meta = torch.load(d63_pkg.D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    ch = meta["ch"]

    rel_mask = ch["macro_stage"] == 3
    gl_all = ch["goal_loc_id"]
    bib_all = ch["is_bib"]
    shared_locs_all = [
        int(l) for l in np.unique(gl_all[rel_mask])
        if (bib_all[rel_mask & (gl_all == l)].sum() >= 5) and ((~bib_all[rel_mask & (gl_all == l)]).sum() >= 5)
    ]
    shared_locs_bal = [
        int(l) for l in shared_locs_all
        if (bib_all[rel_mask & (gl_all == l)].sum() >= 30) and ((~bib_all[rel_mask & (gl_all == l)]).sum() >= 30)
    ]
    subsets = {
        "release_all_10_shared_locs": np.where(rel_mask & np.isin(gl_all, shared_locs_all))[0],
        "release_3_balanced_locs": np.where(rel_mask & np.isin(gl_all, shared_locs_bal))[0],
    }

    model_sources: List[Tuple[str, str, Optional[Path]]] = [
        ("lam_base", "LAM_Base", d63_pkg.D63_CACHE_DIR / "model_lam_base.pt"),
        ("d3_cell_reuse", "D3-CellReuse", d63_pkg.D63_CACHE_DIR / "model_d3_cell_reuse.pt"),
        ("d6_norm", "D6-Norm", d63_pkg.D63_CACHE_DIR / "model_d6_norm.pt"),
    ]
    for arm in arms:
        model_sources.append((arm, VARIANT_SPECS[arm]["label"], D91_D63_DIR / f"model_{arm}.pt"))

    out_path = D91_CONTAINER_DIR / f"same_loc_container_probe_seed{seed}.json"
    results: Dict[str, Any] = {
        "shared_locs_all": [meta["vocab"]["goal_loc_names"][l] for l in shared_locs_all],
        "shared_locs_balanced": [meta["vocab"]["goal_loc_names"][l] for l in shared_locs_bal],
        "models": {},
    }

    gate_all = meta["saliency_gate"].float()
    for mk, label, path in model_sources:
        assert path is not None and path.is_file(), f"Missing model cache {path}"
        mc = torch.load(path, map_location="cpu", weights_only=False)
        z_op = mc["z_op"].float()
        z_ctx = mc["z_ctx"].float()
        z_op_g = z_op * gate_all.unsqueeze(-1)
        views: Dict[str, torch.Tensor] = {
            "z_op_raw": z_op.reshape(len(z_op), -1),
            "z_op_gated": z_op_g.reshape(len(z_op_g), -1),
            "z_ctx": z_ctx.reshape(len(z_ctx), -1),
            "full_gated": torch.cat([z_ctx, z_op_g], dim=-1).reshape(len(z_ctx), -1),
        }
        if "q_cell" in mc:
            views["router_q"] = mc["q_cell"].float().reshape(len(z_op), -1)
        del mc

        m_res: Dict[str, Any] = {"label": label, "subsets": {}}
        for sname, idx_arr in subsets.items():
            y_sub = bib_all[idx_arr].astype(bool)
            gid_sub = ch["gid"][idx_arr]
            loc_sub = gl_all[idx_arr]
            tid_sub = ch["task_id"][idx_arr]
            sub_d: Dict[str, Any] = {}
            for vname, X_all in views.items():
                X_sub = X_all[idx_arr].to(device)
                sub_d[vname] = {
                    "linear_cv": _dual_ridge_binary_cv_scores(X_sub, y_sub, gid_sub, loc_sub, seed=seed),
                    "cos_sep": _same_loc_cosine_separability(X_sub, y_sub, loc_sub, tid_sub),
                }
                del X_sub
            m_res["subsets"][sname] = sub_d
        results["models"][mk] = m_res
        torch.cuda.empty_cache()

        s10 = m_res["subsets"]["release_all_10_shared_locs"]
        rq_s = f"/{s10['router_q']['linear_cv']['auroc_pooled']:.4f}" if "router_q" in s10 else ""
        print(
            f"[D9.1 Container:{mk:14s}] 10-Loc AUROC(z_op_g/full/rq)="
            f"{s10['z_op_gated']['linear_cv']['auroc_pooled']:.4f}/"
            f"{s10['full_gated']['linear_cv']['auroc_pooled']:.4f}{rq_s}",
            flush=True,
        )

    atomic_write_json(results, out_path)
    print(f"[D9.1 Container DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Stage 5: Exact D6.1 Fine-Grained Execution Probing
# ---------------------------------------------------------------------------

def run_d61_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D91_D61_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    gt_path = D61_GT_DIR / "combo_fine_gt.pkl"
    with open(gt_path, "rb") as f:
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
    is_tv_w = ~is_test_w
    test_gids = sorted({g for g, ep in episodes.items() if ep["split"] == "test"})
    gid_to_fold = d61_p1._make_task_stratified_ep_folds(test_gids, episodes, n_folds=5, seed=seed)
    test_folds_w = np.array([gid_to_fold[int(g)] for g in np.asarray(win_gids)[is_test_w]], dtype=np.int64)

    win_meta = {
        "Y": np.asarray(win_Y_list, dtype=np.float32),
        "gids": np.asarray(win_gids, dtype=np.int64),
        "tasks": np.asarray(win_tasks),
        "is_bib": np.asarray(win_bib, dtype=bool),
        "is_trainval": is_tv_w,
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

    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    out_path = D91_D61_DIR / f"d91_d61_probe_summary_seed{seed}.json"
    all_results: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {"models": {}}

    hist_d61 = D61_DIAG1_DIR / "encoder_probe_summary.json"
    if hist_d61.is_file():
        hd = json.loads(hist_d61.read_text())
        for bmk in ("lam_base", "d3_cell_reuse", "d6_norm"):
            if bmk in hd.get("models", {}):
                all_results["models"][bmk] = hd["models"][bmk]

    for arm in arms:
        spec = VARIANT_SPECS[arm]
        pre_dir = variant_pretrain_dir(arm, seed)
        pl = torch.load(pre_dir / "chunk_cache_32x768.pt", map_location="cpu", weights_only=False)
        cc_cache = (pl["chunk_latents"], pl["ep_chunk_spans"])

        t_m = time.monotonic()
        all_results["models"][arm] = {"label": spec["label"], "slices": {}}
        for sl in ("z_op", "z_ctx", "full"):
            X_win = d61_p1._extract_feature_matrix(
                arm, sl, win_refs, p4x4_idx=p4x4_idx, s4_raw_cache={}, cc_cache=cc_cache
            )
            X_rel = d61_p1._extract_feature_matrix(
                arm, sl, rel_refs, p4x4_idx=p4x4_idx, s4_raw_cache={}, cc_cache=cc_cache
            )
            r = d61_p1.run_all_regimes_for_view(
                X_win=X_win, win_meta=win_meta, X_rel=X_rel, rel_meta=rel_meta, device=device, seed=seed
            )
            all_results["models"][arm]["slices"][sl] = r
            ut_r = r["unseen_task"]["ridge"]["all"]["macro_r2"]
            ut_bib = r["unseen_task"]["ridge"]["bib"]["macro_r2"]
            rm_r = r["release_moment_resid"]["ridge"]["all"]["macro_r2"]
            pd_r = r["within_task_pair_diff"]["ridge"]["all"]["macro_r2"]
            xy_mae = r["unseen_task"]["ridge"]["bib"]["per_target"].get("obj_goal_dxy_cm", {}).get("mae", float("nan"))
            vz_r2 = r["unseen_task"]["ridge"]["bib"]["per_target"].get("descent_vz_cms", {}).get("r2", float("nan"))
            print(
                f"  [D6.1 {arm:13s} | {sl:4s}] UnseenTask R2={ut_r:.3f} (BiB {ut_bib:.3f}, "
                f"BiB vz={vz_r2:.3f}, BiB XY MAE={xy_mae:.3f}cm) | RelMomRes={rm_r:.3f} | PairDiff={pd_r:.3f}",
                flush=True,
            )
        print(f"[D9.1 D6.1] Finished {arm} in {time.monotonic()-t_m:.1f}s", flush=True)
        atomic_write_json(all_results, out_path)
        del pl, cc_cache

    print(f"[D9.1 D6.1 DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D9.1 Complete Diagnostics Suite")
    p.add_argument(
        "--arms", nargs="+", default=["d91_shuffled", "d91_selective"], choices=tuple(VARIANT_SPECS.keys())
    )
    p.add_argument(
        "--stages",
        nargs="+",
        default=["offline", "d63", "selective", "container", "d61"],
        choices=("offline", "d63", "selective", "container", "d61"),
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if "offline" in args.stages:
        run_offline_stage(args.arms, args.seed, device)
    if "d63" in args.stages:
        run_d63_stage(args.arms, args.seed, device)
    if "selective" in args.stages:
        run_selective_audit_stage(args.arms, args.seed, device)
    if "container" in args.stages:
        run_container_probe_stage(args.arms, args.seed, device)
    if "d61" in args.stages:
        run_d61_stage(args.arms, args.seed, device)


if __name__ == "__main__":
    main()
