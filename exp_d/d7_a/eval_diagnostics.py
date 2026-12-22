#!/usr/bin/env python3
"""D7.A Comprehensive Diagnostics Suite (Offline + D6.3 + Same-Loc Container Probe + D6.1 + Masked History).

Covers all 5 diagnostic axes strictly reusing D6.1 / D6.3 read-only caches (zero mutation to D6.1/D6.3):
  1. `offline`  : Val Self R², Soft/Top1/Null/Shuffle R², Reuse Gain, Donor Shuffle Drop, eRank,
                  Chain val & Combo Unseen-10 kinematics probes (`Act R²`, `Obj R²`, `Stage F1`,
                  `Same-BG Stage Margin`, `xPos mAP/R@1`) under BOTH real history AND masked history,
                  plus representation shift stratified by available history depth (`k=0`, `1..3`, `4..7`, `>=8`).
  2. `d63`      : Exact D6.3 Parts 1, 2, 3A-3D (`router`, `z_op_cos`, `z_ctx_cos`, `full_cos`) on held-out
                  Combination (`val+test`, N=14,113 chunks) under BOTH real history AND masked history:
                  Grasp→Release local reuse switching, `SwitchScore`, `Strict Flip`, `Robust Flip`,
                  goal-location vs goal-container confusion (`OppBibSameGL`, `xloc_vs_sameloc_release`),
                  exact EMA `forward_pred` Self/Router/Null/Shuffle/DS_SG/BiB 2×2 same-goal-location gain.
  3. `container`: Direct Same-Location Different-Container discrimination probe (`black_bowl` vs other
                  container at identical `goal_loc_id` during release): 5-fold ep-disjoint dual Ridge
                  `AUROC` / `Balanced Acc` / `Macro-F1` + within-location cosine & router separability
                  comparing `Raw 1.25Hz`, `LAM_Base`, `D3-CellReuse (W=0)`, `D7.A-W1 (real & masked)`,
                  and `D7.A-W2 (real & masked)`.
  4. `d61`      : Exact D6.1 Part 1 fine-grained execution attribute decodability (`diag1_encoder_probe.py`,
                  5 strict episode-disjoint regimes, Ridge + MLP on `z_op`, `z_ctx`, `full`) for
                  `D7.A-W1 (real & masked)` and `D7.A-W2 (real & masked)` alongside historical D6.1 baselines.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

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
from exp_d.d3.model import detrend_2d_spatial_position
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

from exp_d.d7_a import (
    BASELINE_MODELS,
    D7A_DIAG_DIR,
    D7A_REPR_DIR,
    DEFAULT_SEED,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d7_a.data import build_val_packs_with_history
from exp_d.d7_a.model import (
    D7ABehaviorModel,
    D7AFrozenBehaviorEncoder,
    apply_masked_history,
    build_history_window_indices_np,
    build_history_window_indices_torch,
    load_d7a_full_model_ema,
    load_frozen_d7a_encoder,
)
from exp_d.d7_a.pretrain import evaluate_d7a_validation


D7A_D63_DIR = D7A_DIAG_DIR / "d63"
D7A_D61_DIR = D7A_DIAG_DIR / "d61"
D7A_CONTAINER_DIR = D7A_DIAG_DIR / "container"


# ---------------------------------------------------------------------------
# Stage 1: Offline Val Reuse + Kinematics Probes + Real-vs-Masked History Shift
# ---------------------------------------------------------------------------

@torch.inference_mode()
def encode_d7a_clips_for_kinematics(
    encoder: D7AFrozenBehaviorEncoder,
    *,
    benchmark: str,
    ep_arr: np.ndarray,
    fr_arr: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
    mask_history: bool = False,
) -> Dict[str, Any]:
    """Encode kinematics clips using exact causal episode-bounded history (or masked history)."""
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

        safe_h, pad_h = build_history_window_indices_torch(k0, ln_b, encoder.history_chunks, CHUNK_FRAMES_S4)
        cc_h = s4_feats[off_b[:, None] + safe_h].float()
        if pad_h.any():
            cc_h = cc_h.masked_fill(pad_h[:, :, None, None, None], 0.0)

        kc_4 = torch.minimum(k0[:, None] + step_c, (ln_b - 1)[:, None])
        kf_4 = torch.minimum(k0[:, None] + CHUNK_FRAMES_S4 + step_c, (ln_b - 1)[:, None])
        cc_4 = s4_feats[off_b[:, None] + kc_4].float()
        cf_4 = s4_feats[off_b[:, None] + kf_4].float()

        res = encoder.forward_chunks(cc_h, pad_h, cf_4, mask_history=mask_history)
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


def _compute_stratified_repr_shift(
    lat_real: Dict[str, Dict[str, torch.Tensor]],
    lat_mask: Dict[str, Dict[str, torch.Tensor]],
    val_packs: Dict[str, Dict[str, torch.Tensor]],
) -> Dict[str, Any]:
    """Measure real-vs-masked representation shift stratified by available history frames `k_curr`."""
    out: Dict[str, Any] = {}
    for bm, pack in val_packs.items():
        kc = pack["k_curr"].numpy()
        strata = {
            "all_with_hist (k>=1)": kc >= 1,
            "k==0 (no_hist_ctrl)": kc == 0,
            "1<=k<4 (partial_w1)": (kc >= 1) & (kc < 4),
            "4<=k<8 (full_w1_partial_w2)": (kc >= 4) & (kc < 8),
            "k>=8 (full_w2)": kc >= 8,
        }
        bm_d: Dict[str, Any] = {}
        for sname, mask in strata.items():
            if not mask.any():
                bm_d[sname] = {"n": 0}
                continue
            rec: Dict[str, Any] = {"n": int(mask.sum())}
            for key in ("z_op", "z_ctx"):
                zr = lat_real[bm][key][mask].float().flatten(1)
                zm = lat_mask[bm][key][mask].float().flatten(1)
                cos = F.cosine_similarity(zr, zm, dim=-1, eps=1e-6).mean().item()
                rel_l2 = ((zr - zm).norm(dim=-1) / zr.norm(dim=-1).clamp_min(1e-6)).mean().item()
                rec[f"{key}_cos"] = round(float(cos), 5)
                rec[f"{key}_rel_l2"] = round(float(rel_l2), 5)
            bm_d[sname] = rec
        out[bm] = bm_d
    return out


def run_offline_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    t0 = time.monotonic()
    out_path = D7A_REPR_DIR / f"d7a_offline_summary_seed{seed}.json"
    all_res: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {}

    chain_kin = fix_libero_kinematics(extract_chain_val_kinematics(max_eps=500, seed=42))
    combo_raw = _extract_combo_test_3d_kinematics()
    co_keep = (combo_raw["fr_arr"] % 16) == 0
    combo_kin = fix_libero_kinematics({k: v[co_keep] for k, v in combo_raw.items()})

    # 1. Include D3-CellReuse (W=0) exact val reuse + shuffle baseline
    if "d3_cell_reuse" not in all_res:
        print("[D7.A Offline] Evaluating baseline d3_cell_reuse (W=0) on val packs...", flush=True)
        vp0 = _build_val_packs()
        m_d3 = _load_d3_full_ema(BASELINE_MODELS["d3_cell_reuse"]["full_ckpt"], device=device)
        all_res["d3_cell_reuse"] = {
            "label": BASELINE_MODELS["d3_cell_reuse"]["label"],
            "history_chunks": 0,
            "val_reuse_real": evaluate_d6_validation(m_d3, vp0, device=device),
        }
        del m_d3, vp0
        torch.cuda.empty_cache()

    # 2. Evaluate each D7.A arm under BOTH real_hist AND masked_hist
    for arm in arms:
        ta = time.monotonic()
        spec = VARIANT_SPECS[arm]
        W = int(spec["history_chunks"])
        pre_dir = variant_pretrain_dir(arm, seed)
        full_ckpt = pre_dir / "latest_full.pt"
        enc_ckpt = pre_dir / "encoder_ema.pt"

        print(f"\n=== [D7.A Offline] {arm} (W={W}, real_hist vs masked_hist) ===", flush=True)
        vp = build_val_packs_with_history(history_chunks=W)
        full_m = load_d7a_full_model_ema(full_ckpt, device=device)
        val_real = evaluate_d7a_validation(full_m, vp, device=device, mask_history=False, return_latents=True)
        val_mask = evaluate_d7a_validation(full_m, vp, device=device, mask_history=True, return_latents=True)
        lat_r = val_real.pop("_latents")
        lat_m = val_mask.pop("_latents")
        shift = _compute_stratified_repr_shift(lat_r, lat_m, vp)
        del full_m, vp, lat_r, lat_m
        torch.cuda.empty_cache()

        enc, _ = load_frozen_d7a_encoder(enc_ckpt, device=device)
        kin_res: Dict[str, Any] = {}
        for mode_name, do_mask in (("real_hist", False), ("masked_hist", True)):
            bm_res: Dict[str, Any] = {}
            same_bg_diag: Dict[str, Any] = {}
            for bm, kin in (("chain", chain_kin), ("combination", combo_kin)):
                feats = encode_d7a_clips_for_kinematics(
                    enc, benchmark=bm, ep_arr=kin["ep_arr"], fr_arr=kin["fr_arr"],
                    device=device, mask_history=do_mask,
                )
                ep_arr = kin["ep_arr"]
                act_flat = kin["a7_seq"].reshape(len(ep_arr), -1).astype(np.float32)
                obj_12d = kin["obj_motion_12d"].astype(np.float32)
                bm_entry: Dict[str, Any] = {"saliency_diag": feats["saliency_diag"]}
                for fkey in ("z_op", "full"):
                    bm_entry[fkey] = {
                        "fixed_sign": eval_probes_and_retrieval_d2_protocol(
                            feats[fkey], ep_arr=ep_arr, act_flat=act_flat, obj_12d=obj_12d,
                            stage=kin["manip_stage"].astype(np.int64),
                            grip_bin=kin["grip_bin"].astype(np.int64),
                            benchmark=bm, device=device,
                            layout_arr=kin.get("layout_arr"),
                            obj_cat_arr=kin.get("obj_cat_arr"),
                            tid_arr=kin.get("tid_arr"),
                        ),
                    }
                bm_res[bm] = bm_entry
                if bm == "chain":
                    zop_norm = torch.from_numpy(feats["z_op"].reshape(len(ep_arr), 32, OP_DIM)).norm(dim=-1)
                    _, top8 = torch.topk(zop_norm, k=8, dim=-1)
                    same_bg_diag = compute_same_bg_margin_and_xpos(feats["z_op"], kin, top8.numpy(), device)
            kin_res[mode_name] = {"benchmarks": bm_res, "same_bg_and_xpos": same_bg_diag}
        del enc
        torch.cuda.empty_cache()

        delta_val = {
            "delta_soft_r2": round(val_real["mean_reuse_soft_r2"] - val_mask["mean_reuse_soft_r2"], 4),
            "delta_top1_r2": round(val_real["mean_reuse_top1_r2"] - val_mask["mean_reuse_top1_r2"], 4),
            "delta_self_r2": round(val_real["mean_reuse_self_r2"] - val_mask["mean_reuse_self_r2"], 4),
            "delta_gain_over_null": round(
                val_real["mean_reuse_gain_over_null"] - val_mask["mean_reuse_gain_over_null"], 5
            ),
            "delta_shuf_drop_r2": round(
                val_real["mean_donor_shuffle_drop_r2"] - val_mask["mean_donor_shuffle_drop_r2"], 4
            ),
            "delta_erank_tok": round(
                val_real["pooled_z_op"]["erank_tok"] - val_mask["pooled_z_op"]["erank_tok"], 2
            ),
        }
        all_res[arm] = {
            "label": spec["label"],
            "history_chunks": W,
            "elapsed_sec": round(time.monotonic() - ta, 1),
            "val_reuse_real": val_real,
            "val_reuse_masked": val_mask,
            "val_real_minus_masked": delta_val,
            "val_repr_shift_by_depth": shift,
            "kinematics": kin_res,
        }
        atomic_write_json(all_res, out_path)
        print(
            f"[D7.A Offline:{arm}] Real(soft={val_real['mean_reuse_soft_r2']}, self={val_real['mean_reuse_self_r2']}, "
            f"gain={val_real['mean_reuse_gain_over_null']:+.4f}, shufDrop={val_real['mean_donor_shuffle_drop_r2']:+.3f}, "
            f"eRank={val_real['pooled_z_op']['erank_tok']}) vs Masked(soft={val_mask['mean_reuse_soft_r2']}, "
            f"self={val_mask['mean_reuse_self_r2']}, gain={val_mask['mean_reuse_gain_over_null']:+.4f}, "
            f"eRank={val_mask['pooled_z_op']['erank_tok']}) | ΔSoft={delta_val['delta_soft_r2']:+.4f}, "
            f"ΔSelf={delta_val['delta_self_r2']:+.4f} ({all_res[arm]['elapsed_sec']}s)",
            flush=True,
        )

    print(f"[D7.A Offline DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Stage 2: Full D6.3 Diagnostics (Parts 1, 2, 3A-3D) — Real vs Masked History
# ---------------------------------------------------------------------------

def _register_d7a_in_d63(model_entries: Dict[str, Dict[str, Any]]) -> None:
    orig_load = d63_ml.load_model_ema

    for mk, entry in model_entries.items():
        d63_pkg.MODEL_SPECS[mk] = entry
        d63_re.MODEL_SPECS[mk] = entry
        d63_ml.MODEL_SPECS[mk] = entry
        d63_p3.MODEL_SPECS[mk] = entry

    def _patched_load(model_key: str, device: torch.device):
        if model_key in model_entries:
            return load_d7a_full_model_ema(model_entries[model_key]["full_ckpt"], device=device)
        return orig_load(model_key, device=device)

    d63_ml.load_model_ema = _patched_load
    d63_p3.load_model_ema = _patched_load


@torch.inference_mode()
def _extract_d7a_d63_caches_streaming(
    arm: str,
    model: D7ABehaviorModel,
    gt_all: Dict[int, Dict[str, Any]],
    gids: List[int],
    p4x4_idx: P4x4ShardIndex,
    meta: Dict[str, Any],
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Stream held-out Combination episodes once to produce BOTH real-history AND masked-history D6.3 model caches."""
    W = int(model.history_chunks)
    N = int(len(meta["ch"]["task_id"]))
    z_ctx_r = torch.empty((N, NUM_SPATIAL_TOKENS, CTX_DIM), dtype=torch.float16)
    z_op_r = torch.empty((N, NUM_SPATIAL_TOKENS, OP_DIM), dtype=torch.float16)
    z_ctx_m = torch.empty((N, NUM_SPATIAL_TOKENS, CTX_DIM), dtype=torch.float16)
    z_op_m = torch.empty((N, NUM_SPATIAL_TOKENS, OP_DIM), dtype=torch.float16)

    enc = model.local_encoder
    enc.eval()
    mm_cache: Dict[str, np.ndarray] = {}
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

        starts = np.arange(M, dtype=np.int64) * CHUNK_FRAMES_S4
        lens = np.full((M,), ln, dtype=np.int64)
        safe_h, pad_h = build_history_window_indices_np(starts, lens, history_chunks=W, chunk_frames=CHUNK_FRAMES_S4)
        clip_h = torch.from_numpy(ep_arr[safe_h]).to(device=device, dtype=torch.float32)
        pad_t = torch.from_numpy(pad_h).to(device=device, dtype=torch.bool)
        if pad_t.any():
            clip_h = clip_h.masked_fill(pad_t[:, :, None, None, None], 0.0)
        clip_hm, pad_tm = apply_masked_history(clip_h, pad_t, history_chunks=W, chunk_frames=CHUNK_FRAMES_S4)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            br = enc(clip_h, clip_pad_mask=pad_t)
            bm = enc(clip_hm, clip_pad_mask=pad_tm)
        z_ctx_r[ptr : ptr + M] = br[..., :CTX_DIM].to(torch.float16).cpu()
        z_op_r[ptr : ptr + M] = br[..., CTX_DIM:].to(torch.float16).cpu()
        z_ctx_m[ptr : ptr + M] = bm[..., :CTX_DIM].to(torch.float16).cpu()
        z_op_m[ptr : ptr + M] = bm[..., CTX_DIM:].to(torch.float16).cpu()
        ptr += M
    mm_cache.clear()
    assert ptr == N

    def _finish_cache(mk: str, label: str, z_ctx: torch.Tensor, z_op: torch.Tensor) -> Dict[str, Any]:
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
            "model_key": mk,
            "label": label,
            "z_ctx": z_ctx,
            "z_op": z_op,
            "router_kind": "d6_cell",
            "router_temp": temp,
            "top_k_donors": int(rm.top_k_donors),
            "q_cell": q_cell.reshape(N, K_act, d_rk),
            "k_cell": k_cell.reshape(N, K_act, d_rk),
        }
        torch.save(out, D7A_D63_DIR / f"model_{mk}.pt")
        del z_op_all, gate_all, tidx_all, z_gated, z_flat, z_det
        torch.cuda.empty_cache()
        return out

    spec = VARIANT_SPECS[arm]
    mc_r = _finish_cache(arm, spec["label"], z_ctx_r, z_op_r)
    mc_m = _finish_cache(f"{arm}_masked", f"{spec['label']} (Masked Hist)", z_ctx_m, z_op_m)
    return mc_r, mc_m


def run_d63_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D7A_D63_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    # Register both real-history and masked-history variants in D6.3 in-memory registries
    entries: Dict[str, Dict[str, Any]] = {}
    for arm in arms:
        spec = VARIANT_SPECS[arm]
        for mk, lbl in ((arm, spec["label"]), (f"{arm}_masked", f"{spec['label']} (Masked Hist)")):
            entries[mk] = {
                "label": lbl,
                "kind": "d7a",
                "history_chunks": int(spec["history_chunks"]),
                "has_encoder": True,
                "has_router": True,
                "has_pz_router": False,
                "router_kind": "d6_cell",
                "encoder_ckpt": variant_pretrain_dir(arm, seed) / "encoder_ema.pt",
                "full_ckpt": variant_pretrain_dir(arm, seed) / "latest_full.pt",
            }
    _register_d7a_in_d63(entries)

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

    summary_path = D7A_D63_DIR / f"d7a_d63_summary_seed{seed}.json"
    summary: Dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.is_file() else {}

    for arm in arms:
        print(f"\n=== [D7.A D6.3] Extracting real & masked caches for {arm} ===", flush=True)
        model = load_d7a_full_model_ema(variant_pretrain_dir(arm, seed) / "latest_full.pt", device=device)
        mc_r, mc_m = _extract_d7a_d63_caches_streaming(arm, model, gt_all, gids, p4x4_idx, meta, device)
        del model
        torch.cuda.empty_cache()

        # Representation shift on held-out Combination chunks by stage & chunk index m
        has_h = ch["m"] >= 1
        m_ge2 = ch["m"] >= 2
        d63_shift: Dict[str, Any] = {}
        for sname, mask in (
            ("all_m>=1", has_h),
            ("m>=2", m_ge2),
            ("grasp_m>=1", (st == 1) & has_h),
            ("release_m>=1", (st == 3) & has_h),
            ("release_bib", (st == 3) & bib & has_h),
        ):
            rec_s: Dict[str, Any] = {"n": int(mask.sum())}
            if mask.any():
                for key in ("z_op", "z_ctx"):
                    zr = mc_r[key][mask].float().flatten(1)
                    zm = mc_m[key][mask].float().flatten(1)
                    rec_s[f"{key}_cos"] = round(float(F.cosine_similarity(zr, zm, dim=-1, eps=1e-6).mean().item()), 4)
                    rec_s[f"{key}_rel_l2"] = round(
                        float(((zr - zm).norm(dim=-1) / zr.norm(dim=-1).clamp_min(1e-6)).mean().item()), 4
                    )
            d63_shift[sname] = rec_s

        for mk, mcache in ((arm, mc_r), (f"{arm}_masked", mc_m)):
            ta = time.monotonic()
            routings: Dict[str, Dict[str, Any]] = {}
            for ch_name in ("router", "z_op_cos", "z_ctx_cos", "full_cos"):
                r_res = d63_re.run_channel_routing(mk, ch_name, meta, mcache, bal_pools, device=device)
                torch.save(r_res, D7A_D63_DIR / f"routing_{mk}_{ch_name}.pt")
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
            d63_p3.D63_CACHE_DIR = D7A_D63_DIR
            try:
                part3 = d63_p3.evaluate_model_part3(mk, meta, pair_sets, reg_feats, device=device)
            finally:
                d63_p3.D63_CACHE_DIR = orig_cache_dir

            entry_res: Dict[str, Any] = {
                "label": entries[mk]["label"],
                "elapsed_sec": round(time.monotonic() - ta, 1),
                "part1": part1,
                "part2": part2,
                "part3": part3,
            }
            if mk == arm:
                entry_res["real_vs_masked_repr_shift"] = d63_shift
            summary[mk] = entry_res
            atomic_write_json(summary, summary_path)

            r_sw = part2["router"]["bal3_all"]["all_heldout"]["switch_score_w"]
            r_fl = part2["router"]["bal3_all"]["all_heldout"]["flip_strict_pct"]
            z_sw = part2["z_op_cos"]["bal3_all"]["all_heldout"]["switch_score_w"]
            z_fl = part2["z_op_cos"]["bal3_all"]["all_heldout"]["flip_strict_pct"]
            p3d = part3["part3d_bib_precision_asymmetry"]["release_2x2_same_goal_loc"]
            print(
                f"[D7.A D6.3:{mk:14s}] Bal3 Switch(r/z)={r_sw:+.3f}/{z_sw:+.3f} Flip(r/z)={r_fl:.1f}%/{z_fl:.1f}% | "
                f"BiB SameGL Exact={p3d['bib_from_bib_exact_DSSG']:+.4f} vs Opp={p3d['bib_from_nb_sameGL']:+.4f} "
                f"(p={p3d['bib_exact_vs_sameGL_oppBib']['p']}) ({entry_res['elapsed_sec']}s)",
                flush=True,
            )
            del routings
        del mc_r, mc_m
        torch.cuda.empty_cache()

    print(f"[D7.A D6.3 DONE] Saved -> {summary_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return summary_path


# ---------------------------------------------------------------------------
# Stage 3: Same-Location Different-Container Discrimination Probe
# ---------------------------------------------------------------------------

def _dual_ridge_binary_cv_scores(
    X: torch.Tensor,
    y: np.ndarray,
    gids: np.ndarray,
    goal_locs: np.ndarray,
    alphas: Sequence[float] = (1e-1, 1.0, 1e1, 1e2, 1e3, 1e4),
    n_folds: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """5-fold episode-disjoint CV predicting `is_bib` strictly within shared `goal_loc`s.

    Subtracts train-fold per-`goal_loc` feature mean (`X - mu_loc`) so location-only cues yield 0.50 AUROC.
    """
    dev = X.device
    N = int(X.shape[0])
    # Episode-disjoint folds stratified by (goal_loc, is_bib)
    by_stratum: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    ep_to_stratum: Dict[int, Tuple[int, int]] = {}
    for g, loc, yb in zip(gids.tolist(), goal_locs.tolist(), y.tolist()):
        ep_to_stratum[int(g)] = (int(loc), int(yb))
    for g, st_k in sorted(ep_to_stratum.items()):
        by_stratum[st_k].append(g)

    rng = np.random.default_rng(seed)
    gid_to_fold: Dict[int, int] = {}
    for st_k in sorted(by_stratum.keys()):
        arr = list(by_stratum[st_k])
        rng.shuffle(arr)
        for i, g in enumerate(arr):
            gid_to_fold[int(g)] = i % n_folds
    folds = np.array([gid_to_fold[int(g)] for g in gids], dtype=np.int64)

    oof_scores = np.zeros(N, dtype=np.float32)
    scale = float(X.shape[1]) ** -0.5

    for f in range(n_folds):
        va = folds == f
        tr = ~va
        X_tr = X[tr].clone()
        X_va = X[va].clone()
        loc_tr = goal_locs[tr]
        loc_va = goal_locs[va]

        # Class-balanced target computed strictly on train fold so threshold 0.0 is unbiased under imbalance
        y_tr_np = y[tr].astype(bool)
        p_pos = max(float(y_tr_np.mean()), 1e-3)
        p_neg = max(1.0 - p_pos, 1e-3)
        y_tr_bal = np.where(y_tr_np, 0.5 / p_pos, -0.5 / p_neg).astype(np.float32)
        Y_tr = torch.from_numpy(y_tr_bal[:, None]).to(dev)

        # Residualize per-goal_loc mean computed STRICTLY on train fold
        global_mu = X_tr.mean(dim=0, keepdim=True)
        loc_mus: Dict[int, torch.Tensor] = {}
        for lid in np.unique(loc_tr).tolist():
            m_l = torch.from_numpy(loc_tr == lid).to(dev)
            loc_mus[int(lid)] = X_tr[m_l].mean(dim=0, keepdim=True)
            X_tr[m_l] = X_tr[m_l] - loc_mus[int(lid)]
        for lid in np.unique(loc_va).tolist():
            m_l = torch.from_numpy(loc_va == lid).to(dev)
            X_va[m_l] = X_va[m_l] - loc_mus.get(int(lid), global_mu)

        sd = X_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
        X_tr = (X_tr / sd) * scale
        X_va = (X_va / sd) * scale

        # Inner 3-fold ep-disjoint alpha selection
        K_full = X_tr @ X_tr.T
        K_va = X_va @ X_tr.T

        ep_tr = gids[tr]
        u_ep = np.unique(ep_tr)
        perm_ep = np.random.default_rng(seed + 100 + f).permutation(u_ep)
        in_map = {int(e): i % 3 for i, e in enumerate(perm_ep)}
        in_f = np.array([in_map[int(e)] for e in ep_tr], dtype=np.int64)
        a_err = {float(a): 0.0 for a in alphas}
        for fi in range(3):
            iv = torch.from_numpy(in_f == fi).to(dev)
            it = ~iv
            evals, evecs = torch.linalg.eigh(K_full[it][:, it])
            evals = evals.clamp_min(0.0)
            UtY = evecs.T @ Y_tr[it]
            KV = K_full[iv][:, it] @ evecs
            for a in alphas:
                pv = KV @ ((1.0 / (evals + float(a)))[:, None] * UtY)
                a_err[float(a)] += float((pv - Y_tr[iv]).square().mean().item())
        best_a = min(a_err.keys(), key=lambda a: a_err[a])

        K_reg = K_full + best_a * torch.eye(K_full.shape[0], device=dev, dtype=K_full.dtype)
        w = torch.linalg.solve(K_reg, Y_tr)
        oof_scores[va] = (K_va @ w).squeeze(-1).cpu().numpy()

    # Compute overall & per-location AUROC + Balanced Acc + Macro-F1 (threshold at 0.0 on class-balanced score)
    auroc_all = float(roc_auc_score(y, oof_scores))
    # Calibrate threshold to match prior quantile or 0.0; report both balanced-prior threshold and AUROC
    thr = float(np.median(oof_scores))
    pred_bin = (oof_scores > 0.0).astype(np.int64)
    bacc = float(balanced_accuracy_score(y, pred_bin))
    mf1 = float(f1_score(y, pred_bin, average="macro"))

    per_loc_auroc = []
    for lid in np.unique(goal_locs).tolist():
        ml = goal_locs == lid
        if len(np.unique(y[ml])) == 2 and int(y[ml].sum()) >= 5 and int((~y[ml]).sum()) >= 5:
            per_loc_auroc.append(float(roc_auc_score(y[ml], oof_scores[ml])))

    return {
        "n": N,
        "n_pos_bib": int(y.sum()),
        "n_neg_non_bib": int((~y).sum()),
        "auroc_pooled": round(auroc_all, 4),
        "auroc_within_loc_mean": round(float(np.mean(per_loc_auroc)), 4) if per_loc_auroc else None,
        "balanced_acc": round(bacc, 4),
        "macro_f1": round(mf1, 4),
    }


@torch.inference_mode()
def _same_loc_cosine_separability(
    X: torch.Tensor,
    y_bib: np.ndarray,
    goal_locs: np.ndarray,
    task_ids: np.ndarray,
) -> Dict[str, Any]:
    """Cross-task pair cosine separability for same-container vs diff-container at IDENTICAL `goal_loc`."""
    Xn = F.normalize(X.float(), dim=-1, eps=1e-6)
    sim = (Xn @ Xn.T).cpu().numpy()
    diff_task = task_ids[:, None] != task_ids[None, :]
    same_loc = goal_locs[:, None] == goal_locs[None, :]
    same_bib = y_bib[:, None] == y_bib[None, :]
    tri = np.triu(np.ones_like(diff_task, dtype=bool), k=1)

    m_same = tri & diff_task & same_loc & same_bib
    m_diff = tri & diff_task & same_loc & (~same_bib)
    s_same = sim[m_same]
    s_diff = sim[m_diff]
    if len(s_same) == 0 or len(s_diff) == 0:
        return {"n_same_pairs": 0, "n_diff_pairs": 0}
    labels = np.concatenate([np.ones(len(s_same), dtype=np.int64), np.zeros(len(s_diff), dtype=np.int64)])
    scores = np.concatenate([s_same, s_diff])
    return {
        "n_same_pairs": int(len(s_same)),
        "n_diff_pairs": int(len(s_diff)),
        "cos_same_container": round(float(s_same.mean()), 4),
        "cos_diff_container": round(float(s_diff.mean()), 4),
        "cos_margin": round(float(s_same.mean() - s_diff.mean()), 4),
        "pair_auroc": round(float(roc_auc_score(labels, scores)), 4),
    }


def run_container_probe_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D7A_CONTAINER_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    meta = torch.load(d63_pkg.D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    ch = meta["ch"]

    # Shared goal locations hosting BOTH BiB and Non-BiB at release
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

    # Model caches to compare (baselines from read-only D6.3 cache + D7.A real & masked)
    model_sources: List[Tuple[str, str, Optional[Path]]] = [
        ("raw_125hz", "Raw 1.25Hz", None),
        ("lam_base", "LAM_Base", d63_pkg.D63_CACHE_DIR / "model_lam_base.pt"),
        ("d3_cell_reuse", "D3-CellReuse (W=0)", d63_pkg.D63_CACHE_DIR / "model_d3_cell_reuse.pt"),
    ]
    for arm in arms:
        spec = VARIANT_SPECS[arm]
        model_sources.append((arm, spec["label"], D7A_D63_DIR / f"model_{arm}.pt"))
        model_sources.append((f"{arm}_masked", f"{spec['label']} (Masked Hist)", D7A_D63_DIR / f"model_{arm}_masked.pt"))

    out_path = D7A_CONTAINER_DIR / f"same_loc_container_probe_seed{seed}.json"
    results: Dict[str, Any] = {
        "shared_locs_all": [meta["vocab"]["goal_loc_names"][l] for l in shared_locs_all],
        "shared_locs_balanced": [meta["vocab"]["goal_loc_names"][l] for l in shared_locs_bal],
        "models": {},
    }

    gate_all = meta["saliency_gate"].float()  # (N, 32)
    for mk, label, path in model_sources:
        if mk == "raw_125hz":
            raw_m = meta["raw_dino_mean"].float()  # (N, 32, 768)
            views = {"full": raw_m.reshape(len(raw_m), -1)}
        else:
            assert path is not None and path.is_file(), f"Missing D6.3 model cache {path}; run --stages d63 first!"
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
        s3 = m_res["subsets"]["release_3_balanced_locs"]
        print(
            f"[D7.A Container:{mk:14s}] 10-Loc ({v_key}/{v_full}) AUROC={s10[v_key]['linear_cv']['auroc_pooled']:.4f}/"
            f"{s10[v_full]['linear_cv']['auroc_pooled']:.4f} cosM={s10[v_key]['cos_sep']['cos_margin']:+.4f} | "
            f"3-BalLoc AUROC={s3[v_key]['linear_cv']['auroc_pooled']:.4f}/{s3[v_full]['linear_cv']['auroc_pooled']:.4f}",
            flush=True,
        )

    atomic_write_json(results, out_path)
    print(f"[D7.A Container DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Stage 4: Full D6.1 Part 1 Fine-Grained Execution Attribute Decodability
# ---------------------------------------------------------------------------

@torch.inference_mode()
def _encode_combo_masked_chunk_cache(
    encoder: D7AFrozenBehaviorEncoder,
    gids: List[int],
    p4x4_idx: P4x4ShardIndex,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[int, Tuple[int, int]]]:
    """Encode Combination episodes with `mask_history=True` into an in-memory `(latents, spans)` tuple."""
    encoder.eval().to(device)
    ordered = sorted(
        gids, key=lambda g: (p4x4_idx.records_by_gid[g]["patches_file"], int(p4x4_idx.records_by_gid[g]["offset"]))
    )
    total_chunks = sum(
        (int(p4x4_idx.records_by_gid[g]["length"]) + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4 for g in ordered
    )
    latents = torch.empty((total_chunks, NUM_SPATIAL_TOKENS, DINO_DIM), dtype=torch.float16)
    spans: Dict[int, Tuple[int, int]] = {}
    by_shard: Dict[str, List[int]] = defaultdict(list)
    for g in ordered:
        by_shard[p4x4_idx.records_by_gid[g]["patches_file"]].append(g)

    cur = 0
    for pf in sorted(by_shard.keys()):
        mm = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
        for gid in by_shard[pf]:
            rec = p4x4_idx.records_by_gid[gid]
            off, ln = int(rec["offset"]), int(rec["length"])
            arr = np.array(mm[off : off + ln], dtype=np.float16, copy=True)
            pm = encoder.encode_s4_episode_to_chunks(
                torch.from_numpy(arr), batch_chunks=128, use_bf16=True, mask_history=True
            )
            m = int(pm.shape[0])
            latents[cur : cur + m] = pm.half().cpu()
            spans[gid] = (cur, m)
            cur += m
        del mm
    assert cur == total_chunks
    return latents, spans


def run_d61_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D7A_D61_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    gt_path = D61_GT_DIR / "combo_fine_gt.pkl"
    assert gt_path.is_file(), f"Missing D6.1 GT: {gt_path}"
    with open(gt_path, "rb") as f:
        episodes: Dict[int, Dict[str, Any]] = pickle.load(f)

    # Exact D6.1 release-window & release-moment split construction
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
    out_path = D7A_D61_DIR / f"d7a_d61_probe_summary_seed{seed}.json"
    all_results: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {"models": {}}

    # Copy read-only baseline models from historical D6.1 summary for direct side-by-side comparison
    hist_d61 = D61_DIAG1_DIR / "encoder_probe_summary.json"
    if hist_d61.is_file():
        hd = json.loads(hist_d61.read_text())
        for bmk in ("raw_125hz", "raw_5hz", "lam_base", "d3_cell_reuse"):
            if bmk in hd.get("models", {}):
                all_results["models"][bmk] = hd["models"][bmk]

    for arm in arms:
        spec = VARIANT_SPECS[arm]
        pre_dir = variant_pretrain_dir(arm, seed)

        # 1. Real history (from exported chunk_cache_32x768.pt)
        pl = torch.load(pre_dir / "chunk_cache_32x768.pt", map_location="cpu", weights_only=False)
        cc_real = (pl["chunk_latents"], pl["ep_chunk_spans"])

        # 2. Masked history (encode the 1,539 Combination episodes on-the-fly with mask_history=True)
        enc, _ = load_frozen_d7a_encoder(pre_dir / "encoder_ema.pt", device=device, mask_history=True)
        cc_mask = _encode_combo_masked_chunk_cache(enc, sorted(episodes.keys()), p4x4_idx, device)
        del enc
        torch.cuda.empty_cache()

        for mk, lbl, cc_cache in (
            (arm, spec["label"], cc_real),
            (f"{arm}_masked", f"{spec['label']} (Masked Hist)", cc_mask),
        ):
            t_m = time.monotonic()
            all_results["models"][mk] = {"label": lbl, "slices": {}}
            for sl in ("z_op", "z_ctx", "full"):
                X_win = d61_p1._extract_feature_matrix(
                    mk, sl, win_refs, p4x4_idx=p4x4_idx, s4_raw_cache={}, cc_cache=cc_cache
                )
                X_rel = d61_p1._extract_feature_matrix(
                    mk, sl, rel_refs, p4x4_idx=p4x4_idx, s4_raw_cache={}, cc_cache=cc_cache
                )
                r = d61_p1.run_all_regimes_for_view(
                    X_win=X_win, win_meta=win_meta, X_rel=X_rel, rel_meta=rel_meta, device=device, seed=seed
                )
                all_results["models"][mk]["slices"][sl] = r
                ut_r = r["unseen_task"]["ridge"]["all"]["macro_r2"]
                ut_bib = r["unseen_task"]["ridge"]["bib"]["macro_r2"]
                ut_m = r["unseen_task"]["mlp"]["all"]["macro_r2"]
                wt_r = r["within_task_resid"]["ridge"]["all"]["macro_r2"]
                rm_r = r["release_moment_resid"]["ridge"]["all"]["macro_r2"]
                print(
                    f"  [D6.1 {mk:14s} | {sl:4s}] UnseenTask R2(R/M)={ut_r:.3f}/{ut_m:.3f} (BiB {ut_bib:.3f}) | "
                    f"WithinTask={wt_r:.3f} | RelMomentResid={rm_r:.3f}",
                    flush=True,
                )
            print(f"[D7.A D6.1] Finished {mk} in {time.monotonic()-t_m:.1f}s", flush=True)
            atomic_write_json(all_results, out_path)
        del pl, cc_real, cc_mask

    print(f"[D7.A D6.1 DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D7.A Complete Diagnostics Suite")
    p.add_argument("--arms", nargs="+", default=["d7a_w1", "d7a_w2"], choices=tuple(VARIANT_SPECS.keys()))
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
