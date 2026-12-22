#!/usr/bin/env python3
"""D8.1 Complete Offline Diagnostics Suite (Offline Kinematics + D6.3 Router vs Exported z_op + Container Probe + D6.1).

Strictly reuses D6.1 / D6.3 read-only caches (zero mutation to D6.1/D6.3) and explicitly
reports BOTH pure-local Router (`router`) AND exported `z_op` (`z_op_cos`, `full_cos`) gains
relative to historical `D3-CellReuse`, `LAM_Base`, and `Raw 1.25Hz`:
  1. `offline`   : Val Pure-Local Reuse R² (Soft/Top1/Self/Null/Shuffle/Gain/eRank) + Chain Val &
                   Combo Unseen-10 kinematics probes (`Act R²`, `Obj R²`, `Stage F1`, `xSc/xObj/xTask mAP`,
                   `Same-BG Stage Margin`, `xPos mAP/R@1`) on exported `z_op` & `full`.
  2. `d63`       : Exact D6.3 Parts 1, 2, 3A-3D separately on `router`, `z_op_cos`, `z_ctx_cos`, `full_cos`
                   across all 14,113 held-out Combination chunks (`val+test`): Grasp `SS_DG`, Release `DS_SG`,
                   BiB `Exact / SameBiB / OppBibSameGL`, Bal3 & NatAll `SwitchScore / Strict Flip / Robust Flip`,
                   and exact EMA `forward_pred` Self/RouterT1/Null/Shuffle & BiB 2x2 Same-GL gain.
  3. `container` : Direct Same-Location Different-Container discrimination probe (`black_bowl` vs other
                   container at identical `goal_loc_id` during release): 5-fold ep-disjoint dual Ridge AUROC
                   + cross-task cosine separability on `z_op_raw`, `z_op_gated`, `z_ctx`, `full_gated`.
  4. `d61`       : Exact D6.1 Part 1 fine-grained execution attribute decodability (`UnseenTask All-8 / BiB`,
                   `WithinTask Resid`, `ReleaseMomentResid`, `WithinTask PairDiff`) on `z_op`, `z_ctx`, `full`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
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
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d2.eval_repr import extract_chain_val_kinematics
from exp_d.d3.eval_repr import eval_probes_and_retrieval_d2_protocol
from exp_d.d3.model import D3FrozenBehaviorEncoder, detrend_2d_spatial_position, load_frozen_d3_encoder
from exp_d.d4_4.stage_audit import fix_libero_kinematics
from exp_d.d6.eval_offline import _build_val_packs, _load_full_model_ema as _load_d3_full_ema, compute_same_bg_margin_and_xpos
from exp_d.d6.pretrain import evaluate_d6_validation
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

from exp_d.d8_1 import (
    BASELINE_MODELS,
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    D81_DIAG_DIR,
    DEFAULT_SEED,
    TOP_K_ACTIVE_CELLS,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d8_1.model import D81BehaviorModel


D81_OFFLINE_DIR = D81_DIAG_DIR / "offline"
D81_D63_DIR = D81_DIAG_DIR / "d63"
D81_D61_DIR = D81_DIAG_DIR / "d61"
D81_CONTAINER_DIR = D81_DIAG_DIR / "container"


def load_d81_full_model_ema(full_ckpt: Path, device: torch.device) -> D81BehaviorModel:
    """Load D8.1 `latest_full.pt` with EMA shadow weights copied into trainable params."""
    pl = torch.load(full_ckpt, map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    model = D81BehaviorModel(
        top_k_active_cells=int(cfg.get("top_k_active_cells", TOP_K_ACTIVE_CELLS)),
        bg_floor=float(cfg.get("bg_floor", BG_SALIENCY_FLOOR)),
        top_k_donors=int(cfg.get("top_k_donors", CELL_TOP_K_DONORS)),
        shortlist_m=int(cfg.get("shortlist_m", 64)),
        rerank_beta=float(cfg.get("rerank_beta", 0.55)),
        soft_beta=float(cfg.get("soft_beta", 0.0)),
    ).to(device)
    model.load_state_dict(pl["model"], strict=True)
    if "ema" in pl:
        trainable = [p for p in model.parameters() if p.requires_grad]
        for p, sh in zip(trainable, pl["ema"]["shadow_params"]):
            p.data.copy_(sh.to(device=device, dtype=p.dtype))
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Stage 1: Offline Pure-Local Val Reuse & Kinematics Probes
# ---------------------------------------------------------------------------

@torch.inference_mode()
def encode_fixed16_clips_for_kinematics(
    encoder: D3FrozenBehaviorEncoder,
    *,
    benchmark: str,
    ep_arr: np.ndarray,
    fr_arr: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> Dict[str, Any]:
    bm_meta = load_benchmark_metadata_and_actions(benchmark)
    ep_base = int(bm_meta["ep_id_base"])
    idx = P4x4ShardIndex(
        p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR,
        s4_cache_dir=DINOV2_S4_CACHE_DIR,
        benchmark=benchmark,
    )
    need_gids = sorted({ep_base + int(e) for e in np.unique(ep_arr).tolist()})
    s4_feats, loc_gid = idx.load_episodes_to_gpu(need_gids, device=device)

    N = len(ep_arr)
    Z_full = np.empty((N, 32 * DINO_DIM), dtype=np.float32)
    Z_op = np.empty((N, 32 * OP_DIM), dtype=np.float32)
    Z_ctx = np.empty((N, 32 * CTX_DIM), dtype=np.float32)

    ep_t = torch.from_numpy(ep_arr.astype(np.int64)).to(device)
    fr_t = torch.from_numpy(fr_arr.astype(np.int64)).to(device)
    offs_map = torch.empty((max(int(ep_arr.max()) + 1, 1),), dtype=torch.long, device=device)
    lens_map = torch.empty_like(offs_map)
    for e in np.unique(ep_arr).tolist():
        o, ln = loc_gid[ep_base + int(e)]
        offs_map[int(e)] = o
        lens_map[int(e)] = ln

    step_c = torch.arange(CHUNK_FRAMES_S4, device=device, dtype=torch.long)[None, :]
    prec_list: List[float] = []
    bg_suppress_ratios: List[float] = []

    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        eb = ep_t[s:e]
        k0 = fr_t[s:e] // TEMPORAL_STRIDE_S4
        ln_b = lens_map[eb]
        off_b = offs_map[eb]

        kc_4 = torch.minimum(k0[:, None] + step_c, (ln_b - 1)[:, None])
        kf_4 = torch.minimum(k0[:, None] + CHUNK_FRAMES_S4 + step_c, (ln_b - 1)[:, None])
        cc_4 = s4_feats[off_b[:, None] + kc_4].float()
        cf_4 = s4_feats[off_b[:, None] + kf_4].float()

        res = encoder.forward_chunks(cc_4, cf_4)
        Z_full[s:e] = res["b_full"].reshape(e - s, -1).cpu().numpy()
        Z_op[s:e] = res["z_op"].reshape(e - s, -1).cpu().numpy()
        Z_ctx[s:e] = res["z_ctx"].reshape(e - s, -1).cpu().numpy()

        if res["top_idx"] is not None:
            top_idx = res["top_idx"]
            raw_motion = (cf_4 - cc_4).norm(dim=-1).mean(dim=1).reshape(e - s, 32)
            _, gt_top8 = torch.topk(raw_motion, k=8, dim=-1)
            for bi in range(e - s):
                inter = len(set(top_idx[bi].tolist()) & set(gt_top8[bi].tolist()))
                prec_list.append(inter / 8.0)
            is_top = torch.zeros((e - s, 32), device=device, dtype=torch.bool).scatter_(1, top_idx, True)
            n_top = res["z_op"].norm(dim=-1)[is_top].mean().item()
            n_bg = res["z_op"].norm(dim=-1)[~is_top].mean().item()
            bg_suppress_ratios.append(n_bg / max(n_top, 1e-6))

    del s4_feats
    torch.cuda.empty_cache()

    return {
        "full": Z_full,
        "z_op": Z_op,
        "z_ctx": Z_ctx,
        "saliency_diag": {
            "active_cell_precision_at_8": round(float(np.mean(prec_list)), 4) if prec_list else 0.0,
            "bg_to_active_zop_norm_ratio": round(float(np.mean(bg_suppress_ratios)), 4) if bg_suppress_ratios else 0.0,
        },
    }


def run_offline_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D81_OFFLINE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    out_path = D81_OFFLINE_DIR / f"d81_offline_summary_seed{seed}.json"
    all_res: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {}

    chain_kin = fix_libero_kinematics(extract_chain_val_kinematics(max_eps=500, seed=42))
    combo_raw = _extract_combo_test_3d_kinematics()
    co_keep = (combo_raw["fr_arr"] % 16) == 0
    combo_kin = fix_libero_kinematics({k: v[co_keep] for k, v in combo_raw.items()})
    vp0 = _build_val_packs()

    if "d3_cell_reuse" not in all_res:
        print("[D8.1 Offline] Evaluating baseline d3_cell_reuse (W=0) on val packs & kinematics...", flush=True)
        m_d3 = _load_d3_full_ema(BASELINE_MODELS["d3_cell_reuse"]["full_ckpt"], device=device)
        val_d3 = evaluate_d6_validation(m_d3, vp0, device=device)
        del m_d3
        enc_d3, _ = load_frozen_d3_encoder(BASELINE_MODELS["d3_cell_reuse"]["encoder_ckpt"], device=device)
        bm_res_d3: Dict[str, Any] = {}
        same_bg_d3: Dict[str, Any] = {}
        for bm, kin in (("chain", chain_kin), ("combination", combo_kin)):
            feats = encode_fixed16_clips_for_kinematics(
                enc_d3, benchmark=bm, ep_arr=kin["ep_arr"], fr_arr=kin["fr_arr"], device=device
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
            bm_res_d3[bm] = bm_entry
            if bm == "chain":
                zop_norm = torch.from_numpy(feats["z_op"].reshape(len(ep_arr), 32, OP_DIM)).norm(dim=-1)
                _, top8 = torch.topk(zop_norm, k=8, dim=-1)
                same_bg_d3 = compute_same_bg_margin_and_xpos(feats["z_op"], kin, top8.numpy(), device)
        del enc_d3
        all_res["d3_cell_reuse"] = {
            "label": BASELINE_MODELS["d3_cell_reuse"]["label"],
            "val_reuse_pure_local": val_d3,
            "kinematics": {"benchmarks": bm_res_d3, "same_bg_and_xpos": same_bg_d3},
        }
        atomic_write_json(all_res, out_path)
        torch.cuda.empty_cache()

    for arm in arms:
        ta = time.monotonic()
        spec = VARIANT_SPECS[arm]
        pre_dir = variant_pretrain_dir(arm, seed)
        print(f"\n=== [D8.1 Offline] {arm} ({spec['label']}) ===", flush=True)

        full_m = load_d81_full_model_ema(pre_dir / "latest_full.pt", device=device)
        # Pure-local validation (`ctx_compat=None`, identical to D3!)
        val_loc = evaluate_d6_validation(full_m, vp0, device=device)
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

        all_res[arm] = {
            "label": spec["label"],
            "elapsed_sec": round(time.monotonic() - ta, 1),
            "val_reuse_pure_local": val_loc,
            "kinematics": {"benchmarks": bm_res, "same_bg_and_xpos": same_bg_diag},
        }
        atomic_write_json(all_res, out_path)
        print(
            f"[D8.1 Offline:{arm}] Pure-Local Val soft={val_loc['mean_reuse_soft_r2']} "
            f"self={val_loc['mean_reuse_self_r2']} gain={val_loc['mean_reuse_gain_over_null']:+.4f} "
            f"shufDrop={val_loc['mean_donor_shuffle_drop_r2']:+.3f} eRank={val_loc['pooled_z_op']['erank_tok']} "
            f"({all_res[arm]['elapsed_sec']}s)",
            flush=True,
        )

    del vp0
    print(f"[D8.1 Offline DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Stage 2: Full D6.3 Diagnostics (Router vs Exported z_op / full separately!)
# ---------------------------------------------------------------------------

def _register_d81_in_d63(model_entries: Dict[str, Dict[str, Any]]) -> None:
    orig_load = d63_ml.load_model_ema
    for mk, entry in model_entries.items():
        d63_pkg.MODEL_SPECS[mk] = entry
        d63_re.MODEL_SPECS[mk] = entry
        d63_ml.MODEL_SPECS[mk] = entry
        d63_p3.MODEL_SPECS[mk] = entry

    def _patched_load(model_key: str, device: torch.device):
        if model_key in model_entries:
            return load_d81_full_model_ema(model_entries[model_key]["full_ckpt"], device=device)
        return orig_load(model_key, device=device)

    d63_ml.load_model_ema = _patched_load
    d63_p3.load_model_ema = _patched_load


@torch.inference_mode()
def _extract_d81_d63_cache(
    arm: str,
    label: str,
    model: D81BehaviorModel,
    gt_all: Dict[int, Dict[str, Any]],
    gids: List[int],
    p4x4_idx: P4x4ShardIndex,
    meta: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    N = int(len(meta["ch"]["task_id"]))
    z_ctx = torch.empty((N, NUM_SPATIAL_TOKENS, CTX_DIM), dtype=torch.float16)
    z_op = torch.empty((N, NUM_SPATIAL_TOKENS, OP_DIM), dtype=torch.float16)

    enc = model.local_encoder
    enc.eval()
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
            b_t = enc(clip_c)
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
    torch.save(out, D81_D63_DIR / f"model_{arm}.pt")
    del z_op_all, gate_all, tidx_all, z_gated, z_flat, z_det
    torch.cuda.empty_cache()
    return out


def run_d63_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D81_D63_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    entries: Dict[str, Dict[str, Any]] = {}
    for arm in arms:
        spec = VARIANT_SPECS[arm]
        entries[arm] = {
            "label": spec["label"],
            "kind": "d81",
            "has_encoder": True,
            "has_router": True,
            "has_pz_router": False,
            "router_kind": "d6_cell",
            "encoder_ckpt": variant_pretrain_dir(arm, seed) / "encoder_ema.pt",
            "full_ckpt": variant_pretrain_dir(arm, seed) / "latest_full.pt",
        }
    _register_d81_in_d63(entries)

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

    summary_path = D81_D63_DIR / f"d81_d63_summary_seed{seed}.json"
    summary: Dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.is_file() else {}

    for arm in arms:
        ta = time.monotonic()
        spec = VARIANT_SPECS[arm]
        print(f"\n=== [D8.1 D6.3] Extracting & routing {arm} ({spec['label']}) ===", flush=True)
        model = load_d81_full_model_ema(variant_pretrain_dir(arm, seed) / "latest_full.pt", device=device)
        mcache = _extract_d81_d63_cache(arm, spec["label"], model, gt_all, gids, p4x4_idx, meta, device)
        del model
        torch.cuda.empty_cache()

        routings: Dict[str, Dict[str, Any]] = {}
        for ch_name in ("router", "z_op_cos", "z_ctx_cos", "full_cos"):
            r_res = d63_re.run_channel_routing(arm, ch_name, meta, mcache, bal_pools, device=device)
            torch.save(r_res, D81_D63_DIR / f"routing_{arm}_{ch_name}.pt")
            routings[ch_name] = r_res

        # Part 1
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

        # Part 2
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

        # Part 3A-3D
        orig_cache_dir = d63_p3.D63_CACHE_DIR
        d63_p3.D63_CACHE_DIR = D81_D63_DIR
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
            f"[D8.1 D6.3:{arm:12s}] Router(Sw={r_sw:+.3f}, Flip={r_fl:.1f}%) | "
            f"Export z_op(Sw={z_sw:+.3f}, Flip={z_fl:.1f}%) | "
            f"BiB SameGL Exact={p3d['bib_from_bib_exact_DSSG']:+.4f} vs Opp={p3d['bib_from_nb_sameGL']:+.4f} "
            f"(p={p3d['bib_exact_vs_sameGL_oppBib']['p']}) ({summary[arm]['elapsed_sec']}s)",
            flush=True,
        )
        del routings, mcache
        torch.cuda.empty_cache()

    print(f"[D8.1 D6.3 DONE] Saved -> {summary_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return summary_path


# ---------------------------------------------------------------------------
# Stage 3: Same-Location Different-Container Probe
# ---------------------------------------------------------------------------

def run_container_probe_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D81_CONTAINER_DIR.mkdir(parents=True, exist_ok=True)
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
        ("raw_125hz", "Raw 1.25Hz", None),
        ("lam_base", "LAM_Base", d63_pkg.D63_CACHE_DIR / "model_lam_base.pt"),
        ("d3_cell_reuse", "D3-CellReuse", d63_pkg.D63_CACHE_DIR / "model_d3_cell_reuse.pt"),
    ]
    for arm in arms:
        model_sources.append((arm, VARIANT_SPECS[arm]["label"], D81_D63_DIR / f"model_{arm}.pt"))

    out_path = D81_CONTAINER_DIR / f"same_loc_container_probe_seed{seed}.json"
    results: Dict[str, Any] = {
        "shared_locs_all": [meta["vocab"]["goal_loc_names"][l] for l in shared_locs_all],
        "shared_locs_balanced": [meta["vocab"]["goal_loc_names"][l] for l in shared_locs_bal],
        "models": {},
    }

    gate_all = meta["saliency_gate"].float()
    for mk, label, path in model_sources:
        if mk == "raw_125hz":
            raw_m = meta["raw_dino_mean"].float()
            views = {"full": raw_m.reshape(len(raw_m), -1)}
        else:
            assert path is not None and path.is_file(), f"Missing model cache {path}"
            mc = torch.load(path, map_location="cpu", weights_only=False)
            z_op = mc["z_op"].float()
            z_ctx = mc["z_ctx"].float()
            z_op_g = z_op * gate_all.unsqueeze(-1)
            views = {
                "z_op_raw": z_op.reshape(len(z_op), -1),
                "z_op_gated": z_op_g.reshape(len(z_op_g), -1),
                "z_ctx": z_ctx.reshape(len(z_ctx), -1),
                "full_gated": torch.cat([z_ctx, z_op_g], dim=-1).reshape(len(z_ctx), -1),
            }
            if "q_cell" in mc and mc["q_cell"] is not None:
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

        v_key = "full" if mk == "raw_125hz" else "z_op_gated"
        v_full = "full" if mk == "raw_125hz" else "full_gated"
        s10 = m_res["subsets"]["release_all_10_shared_locs"]
        rq_s = f" rqAUROC={s10['router_q']['linear_cv']['auroc_pooled']:.4f}" if "router_q" in s10 else ""
        print(
            f"[D8.1 Container:{mk:14s}] 10-Loc ({v_key}/{v_full}) "
            f"AUROC={s10[v_key]['linear_cv']['auroc_pooled']:.4f}/{s10[v_full]['linear_cv']['auroc_pooled']:.4f} "
            f"cosM={s10[v_key]['cos_sep']['cos_margin']:+.4f}{rq_s}",
            flush=True,
        )

    atomic_write_json(results, out_path)
    print(f"[D8.1 Container DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Stage 4: Exact D6.1 Fine-Grained Execution Attribute Decodability
# ---------------------------------------------------------------------------

def run_d61_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D81_D61_DIR.mkdir(parents=True, exist_ok=True)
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
    out_path = D81_D61_DIR / f"d81_d61_probe_summary_seed{seed}.json"
    all_results: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {"models": {}}

    hist_d61 = D61_DIAG1_DIR / "encoder_probe_summary.json"
    if hist_d61.is_file():
        hd = json.loads(hist_d61.read_text())
        for bmk in ("raw_125hz", "raw_5hz", "lam_base", "d3_cell_reuse"):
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
            ut_m = r["unseen_task"]["mlp"]["all"]["macro_r2"]
            wt_r = r["within_task_resid"]["ridge"]["all"]["macro_r2"]
            rm_r = r["release_moment_resid"]["ridge"]["all"]["macro_r2"]
            print(
                f"  [D6.1 {arm:12s} | {sl:4s}] UnseenTask R2(R/M)={ut_r:.3f}/{ut_m:.3f} (BiB {ut_bib:.3f}) | "
                f"WithinTask={wt_r:.3f} | RelMomentResid={rm_r:.3f}",
                flush=True,
            )
        print(f"[D8.1 D6.1] Finished {arm} in {time.monotonic()-t_m:.1f}s", flush=True)
        atomic_write_json(all_results, out_path)
        del pl, cc_cache

    print(f"[D8.1 D6.1 DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D8.1 Complete Diagnostics Suite (Offline + D6.3 + Container + D6.1)")
    p.add_argument("--arms", nargs="+", default=["d81_context", "d81_aligned"], choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument(
        "--stages",
        nargs="+",
        default=["offline", "d63", "container", "d61"],
        choices=("offline", "d63", "container", "d61"),
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if "offline" in args.stages:
        run_offline_stage(args.arms, args.seed, device)
    if "d63" in args.stages:
        run_d63_stage(args.arms, args.seed, device)
    if "container" in args.stages:
        run_container_probe_stage(args.arms, args.seed, device)
    if "d61" in args.stages:
        run_d61_stage(args.arms, args.seed, device)


if __name__ == "__main__":
    main()
