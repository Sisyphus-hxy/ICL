#!/usr/bin/env python3
"""D9 Complete Offline & Representation Diagnostics Suite (Offline + D6.3 + Selective Audit + Container + D6.1).

Strictly reuses D6.1 / D6.3 read-only caches (zero mutation to D6.1/D6.3) and evaluates
BOTH Arm A (`d9_global`) and Arm B (`d9_selective`) across all Phase 3 metrics:
  1. `offline`   : Val Self/Cross/Null/Shuffle R^2 & Donor Necessity + eRank/Aniso +
                   Chain Val & Combo Unseen-10 kinematics probes (Act R^2, Obj R^2, Stage F1,
                   xSc/xObj/xTask mAP, Same-BG Stage Margin, xPos mAP/R@1).
  2. `d63`       : Exact D6.3 Parts 1 & 2 on `z_op_cos`, `z_ctx_cos`, `full_cos`, PLUS D9's
                   native direct foreground-pooled 384D `z_op` cosine channel (`direct_fg_cos`):
                   Grasp SS_DG, Release DS_SG, BiB Exact/SameBiB/SameLocDiffCont confusion rate,
                   CrossLoc_SameCont, Bal3 & NatAll SwitchScore / Strict Flip / Robust Flip.
  3. `selective` : D9-specific deep audit using trained EMA 4-subframe Predictor on held-out
                   Combination (12,943 chunks) & Goal Chain Val (500 eps):
                   - Local substitution cost Delta_ij(t,s) distribution (p10/p25/p50/p75/p90)
                   - Effective Reuse coverage & Null rejection probability
                   - Stage-wise selective weights (approach/grasp/carry/release/retreat x cam0/cam1 x t0..t3)
                   - BiB Release 4-bucket Delta, w_sel, and Gain vs Null (Exact, SLDC, CLSC, DLDC)
                   - Held-out Self / Cross_Soft / Cross_Top1 / Null / Shuffle R^2 & Donor Necessity
                   - Per-loss encoder gradient contributions (from pretrain log + final 16K audit).
  4. `container` : Same-Location Different-Container discrimination probe (10 shared locs, AUROC + cos margin).
  5. `d61`       : Exact D6.1 Part 1 fine-grained execution probes (UnseenTask All-8 / BiB dyn5 /
                   BiB XY MAE, WithinTask Resid, ReleaseMomentResid, WithinTask PairDiff).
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
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
)
from exp_d.d2.eval_repr import extract_chain_val_kinematics
from exp_d.d3.eval_repr import eval_probes_and_retrieval_d2_protocol
from exp_d.d3.model import compute_self_supervised_saliency, load_frozen_d3_encoder
from exp_d.d4_4.stage_audit import fix_libero_kinematics
from exp_d.d6.eval_offline import _build_val_packs, compute_same_bg_margin_and_xpos
from exp_d.d6_1 import D61_DIAG1_DIR, D61_GT_DIR
import exp_d.d6_1.diag1_encoder_probe as d61_p1
from exp_d.d6_2 import D62_GT_DIR
import exp_d.d6_3 as d63_pkg
import exp_d.d6_3.part1_cross_task_reuse as d63_p1
import exp_d.d6_3.part2_stage_switching as d63_p2
import exp_d.d6_3.routing_engine as d63_re
from exp_d.d7.eval_d63_diag import _audit_xloc_vs_sameloc_routing
from exp_d.d7_a.eval_diagnostics import _dual_ridge_binary_cv_scores, _same_loc_cosine_separability
from exp_d.d8_1.eval_diagnostics import encode_fixed16_clips_for_kinematics

from exp_d.d9 import (
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    D9_DIAG_DIR,
    DEFAULT_SEED,
    TOP_K_ACTIVE_CELLS,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d9.model import (
    D9BehaviorModel,
    compute_unified_ts_loss,
    extract_d9_unified_curr4f_target,
)
from exp_d.d9.pretrain import evaluate_d9_validation

D9_OFFLINE_DIR = D9_DIAG_DIR / "offline"
D9_D63_DIR = D9_DIAG_DIR / "d63"
D9_SELECTIVE_DIR = D9_DIAG_DIR / "selective"
D9_CONTAINER_DIR = D9_DIAG_DIR / "container"
D9_D61_DIR = D9_DIAG_DIR / "d61"

STAGE_NAMES = ["approach", "grasp", "carry", "release", "retreat"]


def load_d9_full_model_ema(full_ckpt: Path, device: torch.device) -> D9BehaviorModel:
    """Load D9 `latest_full.pt` with EMA shadow weights copied into trainable params."""
    pl = torch.load(full_ckpt, map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    model = D9BehaviorModel(
        selective=bool(cfg.get("selective", True)),
        top_k_active_cells=int(cfg.get("top_k_active_cells", TOP_K_ACTIVE_CELLS)),
        bg_floor=float(cfg.get("bg_floor", BG_SALIENCY_FLOOR)),
        top_k_donors=int(cfg.get("top_k_donors", CELL_TOP_K_DONORS)),
        w_ssm=float(cfg.get("w_ssm", 0.60)),
        diff_weight=float(cfg.get("diff_weight", 0.50)),
        k_chunk=4,
        use_ckpt=False,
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
    D9_OFFLINE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    out_path = D9_OFFLINE_DIR / f"d9_offline_summary_seed{seed}.json"
    all_res: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {}

    chain_kin = fix_libero_kinematics(extract_chain_val_kinematics(max_eps=500, seed=42))
    combo_raw = _extract_combo_test_3d_kinematics()
    co_keep = (combo_raw["fr_arr"] % 16) == 0
    combo_kin = fix_libero_kinematics({k: v[co_keep] for k, v in combo_raw.items()})
    vp0 = _build_val_packs()

    for arm in arms:
        if arm in summary and (D9_D63_DIR / f"model_{arm}.pt").is_file():
            print(f"[D9 D6.3] Skipping completed {arm}", flush=True)
            continue
        ta = time.monotonic()
        spec = VARIANT_SPECS[arm]
        pre_dir = variant_pretrain_dir(arm, seed)
        print(f"\n=== [D9 Offline] {arm} ({spec['label']}) ===", flush=True)

        full_m = load_d9_full_model_ema(pre_dir / "latest_full.pt", device=device)
        val_m = evaluate_d9_validation(full_m, vp0, device=device)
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

        # Pull pretrain encoder grad calibration history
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
            f"[D9 Offline:{arm}] Val R2(S/T1/N/Sh)={val_m['mean_self_r2']:.3f}/{val_m['mean_top1_r2']:.3f}/"
            f"{val_m['mean_null_r2']:.3f}/{val_m['mean_shuf_r2']:.3f} cov={val_m['mean_eff_coverage']:.3f} "
            f"eRank={val_m['pooled_z_op']['erank_tok']} | "
            f"SameBG StageMargin={same_bg_diag['fixed_sign']['stage_margin']:.4f} "
            f"xPos_R1={same_bg_diag['fixed_sign']['xPos_R1_pct']}% ({all_res[arm]['elapsed_sec']}s)",
            flush=True,
        )

    del vp0
    print(f"[D9 Offline DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Stage 2: Full D6.3 Diagnostics (Direct FG-384D Cos + Exported z_op / full / z_ctx)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def _extract_d9_d63_cache(
    arm: str,
    label: str,
    model: D9BehaviorModel,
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
            b_t = model.encode_local_behavior(clip_c, None)
        z_ctx[ptr : ptr + M] = b_t[..., :CTX_DIM].to(torch.float16).cpu()
        z_op[ptr : ptr + M] = b_t[..., CTX_DIM:].to(torch.float16).cpu()
        ptr += M
    mm_cache.clear()
    assert ptr == N

    # Direct foreground-weighted 384D z_op normalized descriptor (D9's exact native routing channel!)
    rm = model.reuse_module
    temp = float(rm.log_temp.exp().clamp(0.05, 0.50).item())
    gate_all = meta["saliency_gate"].float()
    u_fg, _ = rm.pool_foreground_zop(z_op.float(), gate_all)  # (N, 384) normalized!

    # Compatible with d63_re `router_kind="d2_chunk"` where q_router == k_router == u_fg (direct 384D cos)!
    out = {
        "model_key": arm,
        "label": label,
        "z_ctx": z_ctx,
        "z_op": z_op,
        "router_kind": "d2_chunk",
        "router_temp": temp,
        "top_k_donors": int(rm.top_k_donors),
        "q_router": u_fg.to(torch.float16).cpu(),
        "k_router": u_fg.to(torch.float16).cpu(),
    }
    torch.save(out, D9_D63_DIR / f"model_{arm}.pt")
    return out


def run_d63_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D9_D63_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    meta = torch.load(d63_pkg.D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    priors = torch.load(d63_pkg.D63_CACHE_DIR / "exact_priors.pt", map_location="cpu", weights_only=False)
    bal_pools = torch.load(d63_pkg.D63_CACHE_DIR / "balanced_pools.pt", map_location="cpu", weights_only=False)

    with open(D62_GT_DIR / "combo_fine_gt_aug.pkl", "rb") as f:
        gt_all = pickle.load(f)
    gids = meta["ep"]["gid"].tolist()
    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")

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

    summary_path = D9_D63_DIR / f"d9_d63_summary_seed{seed}.json"
    summary: Dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.is_file() else {}

    for arm in arms:
        if arm in summary and (D9_D63_DIR / f"model_{arm}.pt").is_file():
            print(f"[D9 D6.3] Skipping completed {arm}", flush=True)
            continue
        ta = time.monotonic()
        spec = VARIANT_SPECS[arm]
        d63_pkg.MODEL_SPECS[arm] = {
            "label": spec["label"],
            "kind": "d9",
            "has_encoder": True,
            "has_router": True,
            "has_pz_router": False,
            "router_kind": "d2_chunk",
            "encoder_ckpt": variant_pretrain_dir(arm, seed) / "encoder_ema.pt",
            "full_ckpt": variant_pretrain_dir(arm, seed) / "latest_full.pt",
        }
        d63_re.MODEL_SPECS[arm] = d63_pkg.MODEL_SPECS[arm]

        print(f"\n=== [D9 D6.3] Extracting & routing {arm} ({spec['label']}) ===", flush=True)
        model = load_d9_full_model_ema(variant_pretrain_dir(arm, seed) / "latest_full.pt", device=device)
        mcache = _extract_d9_d63_cache(arm, spec["label"], model, gt_all, gids, p4x4_idx, meta, device)
        del model
        torch.cuda.empty_cache()

        # Note: channel "router" here IS D9's direct fg-weighted 384D z_op cosine routing (ZERO Router MLP!)
        routings: Dict[str, Dict[str, Any]] = {}
        for ch_name in ("router", "z_op_cos", "z_ctx_cos", "full_cos"):
            r_res = d63_re.run_channel_routing(arm, ch_name, meta, mcache, bal_pools, device=device)
            torch.save(r_res, D9_D63_DIR / f"routing_{arm}_{ch_name}.pt")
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

        summary[arm] = {
            "label": spec["label"],
            "elapsed_sec": round(time.monotonic() - ta, 1),
            "part1": part1,
            "part2": part2,
        }
        atomic_write_json(summary, summary_path)

        r_sw = part2["router"]["bal3_all"]["all_heldout"]["switch_score_w"]
        r_fl = part2["router"]["bal3_all"]["all_heldout"]["flip_strict_pct"]
        z_sw = part2["z_op_cos"]["bal3_all"]["all_heldout"]["switch_score_w"]
        z_fl = part2["z_op_cos"]["bal3_all"]["all_heldout"]["flip_strict_pct"]
        print(
            f"[D9 D6.3:{arm:12s}] DirectFG384(Sw={r_sw:+.3f}, Flip={r_fl:.1f}%) | "
            f"Export z_op(Sw={z_sw:+.3f}, Flip={z_fl:.1f}%) ({summary[arm]['elapsed_sec']}s)",
            flush=True,
        )
        del routings, mcache
        torch.cuda.empty_cache()

    print(f"[D9 D6.3 DONE] Saved -> {summary_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return summary_path


# ---------------------------------------------------------------------------
# Stage 3: D9 Selective Reuse Audit (Delta Dist, Coverage, Stage Weights, Donor Necessity)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_selective_audit_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D9_SELECTIVE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    meta = torch.load(d63_pkg.D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    ch = meta["ch"]
    ep = meta["ep"]
    valid_idx = np.where(ch["has_next"])[0]  # all 12,943 held-out Combination chunks with next chunk
    N = len(valid_idx)

    # Load clips for all 12,943 held-out Combination chunks
    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    clip_curr = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)
    clip_fut = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)

    g2l = {int(g): i for i, g in enumerate(valid_idx.tolist())}
    mm_cache: Dict[str, np.ndarray] = {}
    for ei in range(len(ep["gid"])):
        gid = int(ep["gid"][ei])
        rec = p4x4_idx.records_by_gid[gid]
        pf = rec["patches_file"]
        if pf not in mm_cache:
            mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
        off, ln = int(rec["offset"]), int(rec["length"])
        ep_arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
        cs, ce = int(ep["chunk_start"][ei]), int(ep["chunk_end"][ei])
        M = int(ep["M"][ei])
        for g_ch in range(cs, ce):
            if g_ch not in g2l:
                continue
            li = g2l[g_ch]
            m = int(ch["m"][g_ch])
            ic = np.minimum(4 * m + np.arange(CHUNK_FRAMES_S4), ln - 1)
            ifut = np.minimum(4 * min(m + 1, M - 1) + np.arange(CHUNK_FRAMES_S4), ln - 1)
            clip_curr[li] = torch.from_numpy(ep_arr[ic])
            clip_fut[li] = torch.from_numpy(ep_arr[ifut])
    mm_cache.clear()

    # Build held-out BiB Release forced-pair sets (Exact_DS_SG, SameLoc_DiffCont, CrossLoc_SameCont, DiffLoc_DiffCont)
    rng = np.random.default_rng(9501)
    st_v = ch["macro_stage"][valid_idx]
    tid_v = ch["task_id"][valid_idx]
    ep_v = ch["gid"][valid_idx]
    src_v = ch["src_loc_id"][valid_idx]
    gloc_v = ch["goal_loc_id"][valid_idx]
    gex_v = ch["goal_exact_id"][valid_idx]
    bib_v = ch["is_bib"][valid_idx]
    gc_vocab = meta["vocab"]["goal_container_names"]
    ccls_v = np.array([
        "black_bowl" if gc_vocab[int(c)] == "black_bowl" else (
            "table_region" if gc_vocab[int(c)].startswith("main_table_") else gc_vocab[int(c)]
        )
        for c in ch["goal_container_id"][valid_idx]
    ])

    bib_rel_idx = np.where((st_v == 3) & bib_v)[0]
    rel_all_idx = np.where(st_v == 3)[0]
    bib_buckets: Dict[str, Tuple[List[int], List[int]]] = {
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
                bib_buckets[bname][0].append(qi)
                bib_buckets[bname][1].append(dj)

    gate_all = meta["saliency_gate"][valid_idx].float()
    ctx_all = meta["ctx_reuse"][valid_idx].float()

    out_path = D9_SELECTIVE_DIR / f"d9_selective_audit_seed{seed}.json"
    results: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {}

    for arm in arms:
        ta = time.monotonic()
        spec = VARIANT_SPECS[arm]
        print(f"\n=== [D9 Selective Audit] {arm} ({spec['label']}) ===", flush=True)
        model = load_d9_full_model_ema(variant_pretrain_dir(arm, seed) / "latest_full.pt", device=device)
        rm = model.reuse_module
        sigma = float(rm.sigma_ema.clamp_min(rm.sigma_min).item())

        # Encode all 12,943 held-out chunks into Predictor query/donor latent features
        H = rm.predictor.hidden_dim
        HC = torch.empty((N, 32, H), dtype=torch.float16)
        HD = torch.empty((N, 32, H), dtype=torch.float16)
        GM = torch.empty((N, 32, H), dtype=torch.float16)
        BT = torch.empty((N, 32, H), dtype=torch.float16)
        U_FG = torch.empty((N, OP_DIM), dtype=torch.float32)
        A_LOSS = torch.empty((N, 32), dtype=torch.float32)

        for s in range(0, N, 256):
            e = min(s + 256, N)
            cc = clip_curr[s:e].to(device=device, dtype=torch.float32)
            cf = clip_fut[s:e].to(device=device, dtype=torch.float32)
            g_b = gate_all[s:e].to(device)
            c0_b = ctx_all[s:e].to(device)
            f0_b = cc[:, 0].reshape(e - s, 32, DINO_DIM)
            _, _, ec_b = extract_d9_unified_curr4f_target(
                cc, cf, rms_dino=model.target_dino_rms, rms_ssm=model.target_ssm_rms
            )
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                b_t = model.encode_local_behavior(cc, None)
                z_op_b = b_t[:, :, CTX_DIM:].float()
                u_b, afg_b = rm.pool_foreground_zop(z_op_b, g_b)
                z_g = z_op_b * g_b.unsqueeze(-1)
                hc_b = rm.predictor.encode_query_ctx(c0_b, f0_b)
                hd_b, gm_b, bt_b = rm.predictor.encode_behavior(z_g, afg_b)
            HC[s:e] = hc_b.half().cpu()
            HD[s:e] = hd_b.half().cpu()
            GM[s:e] = gm_b.half().cpu()
            BT[s:e] = bt_b.half().cpu()
            U_FG[s:e] = u_b.cpu()
            e_n = ec_b / ec_b.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            A_LOSS[s:e] = (0.5 * afg_b + 0.5 * e_n).cpu()

        # Direct cosine Top-16 cross-task & cross-episode routing over all 12,943 held-out chunks
        U_g = U_FG.to(device)
        tid_g = torch.from_numpy(tid_v).to(device)
        ep_g = torch.from_numpy(ep_v).to(device)
        top16_idx = torch.empty((N, 16), dtype=torch.long)
        top16_cos = torch.empty((N, 16), dtype=torch.float32)
        for s in range(0, N, 512):
            e = min(s + 512, N)
            sim = U_g[s:e] @ U_g.T
            valid = (tid_g[s:e, None] != tid_g[None, :]) & (ep_g[s:e, None] != ep_g[None, :])
            tv, ti = torch.topk(sim.masked_fill(~valid, -1e9), k=16, dim=-1)
            top16_cos[s:e] = tv.cpu()
            top16_idx[s:e] = ti.cpu()
        del U_g

        temp = float(rm.log_temp.exp().clamp(0.05, 0.50).item())
        th_null = float(rm.reject_thresh.clamp(-0.20, 0.95).item())
        logits_all = torch.cat([top16_cos / temp, torch.full((N, 1), th_null / temp)], dim=-1)
        probs_all = torch.softmax(logits_all, dim=-1)
        p_cross_all = probs_all[:, :16]
        p_null_all = probs_all[:, 16]

        # Evaluate Self, Top-1 Cross, Null, Shuffle across all 12,943 held-out chunks
        hd0, gm0, bt0 = rm.predictor.encode_behavior(torch.zeros((1, 32, OP_DIM), device=device), None)
        rng_sh = np.random.default_rng(9502)
        shuf_idx = rng_sh.permutation(N)
        for ii in range(N):
            if ep_v[shuf_idx[ii]] == ep_v[ii]:
                shuf_idx[ii] = (shuf_idx[ii] + 1) % N

        l_self_arr = np.empty((N, 4, 32), dtype=np.float32)
        l_t1_arr = np.empty((N, 4, 32), dtype=np.float32)
        l_null_arr = np.empty((N, 4, 32), dtype=np.float32)
        l_shuf_arr = np.empty((N, 4, 32), dtype=np.float32)
        # Running MSE & target variance accumulators for exact Donor Necessity R^2
        sse = {m: [0.0, 0.0] for m in ("self", "t1", "null", "shuf")}
        sum_y = [torch.zeros((4, 32, DINO_DIM), dtype=torch.float64), torch.zeros((4, 32, 8), dtype=torch.float64)]
        sum_y2 = [0.0, 0.0]

        for s in range(0, N, 256):
            e = min(s + 256, N)
            nb = e - s
            cc = clip_curr[s:e].to(device=device, dtype=torch.float32)
            cf = clip_fut[s:e].to(device=device, dtype=torch.float32)
            yd, ys, _ = extract_d9_unified_curr4f_target(
                cc, cf, rms_dino=model.target_dino_rms, rms_ssm=model.target_ssm_rms
            )
            sum_y[0] += yd.double().sum(dim=0).cpu()
            sum_y[1] += ys.double().sum(dim=0).cpu()
            sum_y2[0] += float(yd.double().square().sum().item())
            sum_y2[1] += float(ys.double().square().sum().item())

            hc = HC[s:e].to(device=device, dtype=torch.float32)
            t1 = top16_idx[s:e, 0]
            sh = torch.from_numpy(shuf_idx[s:e])
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                ps = rm.predictor.decode_from_encoded(hc, HD[s:e].to(device).float(), GM[s:e].to(device).float(), BT[s:e].to(device).float())
                pt = rm.predictor.decode_from_encoded(hc, HD[t1].to(device).float(), GM[t1].to(device).float(), BT[t1].to(device).float())
                pn = rm.predictor.decode_from_encoded(hc, hd0.expand(nb, -1, -1), gm0.expand(nb, -1, -1), bt0.expand(nb, -1, -1))
                psh = rm.predictor.decode_from_encoded(hc, HD[sh].to(device).float(), GM[sh].to(device).float(), BT[sh].to(device).float())

            for m_nm, pr in (("self", ps), ("t1", pt), ("null", pn), ("shuf", psh)):
                sse[m_nm][0] += float((pr[..., :DINO_DIM].float() - yd).square().sum().item())
                sse[m_nm][1] += float((pr[..., DINO_DIM:].float() - ys).square().sum().item())

            l_self_arr[s:e] = compute_unified_ts_loss(ps, yd, ys, w_ssm=rm.w_ssm, diff_weight=rm.diff_weight).cpu().numpy()
            l_t1_arr[s:e] = compute_unified_ts_loss(pt, yd, ys, w_ssm=rm.w_ssm, diff_weight=rm.diff_weight).cpu().numpy()
            l_null_arr[s:e] = compute_unified_ts_loss(pn, yd, ys, w_ssm=rm.w_ssm, diff_weight=rm.diff_weight).cpu().numpy()
            l_shuf_arr[s:e] = compute_unified_ts_loss(psh, yd, ys, w_ssm=rm.w_ssm, diff_weight=rm.diff_weight).cpu().numpy()

        # Compute exact unified R^2 across all 12,943 held-out chunks
        n_el_d = float(N * 4 * 32 * DINO_DIM)
        n_el_s = float(N * 4 * 32 * 8)
        var_d = (sum_y2[0] - float((sum_y[0] ** 2).sum().item()) / N) / n_el_d
        var_s = (sum_y2[1] - float((sum_y[1] ** 2).sum().item()) / N) / n_el_s
        dn_r2 = {}
        for m_nm in ("self", "t1", "null", "shuf"):
            r2d = 1.0 - (sse[m_nm][0] / n_el_d) / max(var_d, 1e-8)
            r2s = 1.0 - (sse[m_nm][1] / n_el_s) / max(var_s, 1e-8)
            dn_r2[m_nm] = {
                "unified_r2": round(float((1.0 - rm.w_ssm) * r2d + rm.w_ssm * r2s), 4),
                "dino_r2": round(float(r2d), 4),
                "ssm_r2": round(float(r2s), 4),
            }

        # Weighted per-chunk losses & Delta/w_sel distributions
        a_np = A_LOSS.numpy()[:, None, :] / 4.0  # (N, 1, 32)
        ls_c = (l_self_arr * a_np).sum(axis=(1, 2))
        lt1_c = (l_t1_arr * a_np).sum(axis=(1, 2))
        ln_c = (l_null_arr * a_np).sum(axis=(1, 2))
        lsh_c = (l_shuf_arr * a_np).sum(axis=(1, 2))

        delta_t1 = l_t1_arr - l_self_arr  # (N, 4, 32)
        pos_delta = np.maximum(delta_t1, 0.0)
        w_sel_t1 = np.exp(-pos_delta / max(sigma, 1e-6))  # (N, 4, 32)
        w_fg_per_chunk = (w_sel_t1 * a_np).sum(axis=(1, 2))  # (N,)
        p_rej_np = p_null_all.numpy()
        eff_cov_per_chunk = (1.0 - p_rej_np) * (w_fg_per_chunk if rm.selective else np.ones(N, dtype=np.float32))

        _, p_t1_vs_null = wilcoxon(ln_c - lt1_c)
        _, p_t1_vs_shuf = wilcoxon(lsh_c - lt1_c)

        # Stage-wise selective weights & Delta distribution across all 5 Combination stages
        per_stage = {}
        for sid, sname in enumerate(STAGE_NAMES):
            m = st_v == sid
            if not m.any():
                continue
            d_sub = pos_delta[m]
            w_sub = w_sel_t1[m]
            per_stage[sname] = {
                "n": int(m.sum()),
                "delta_mean": round(float(delta_t1[m].mean()), 5),
                "delta_fg_mean": round(float((delta_t1[m] * a_np[m]).sum(axis=(1, 2)).mean()), 5),
                "delta_p10_p50_p90": [
                    round(float(np.percentile(d_sub, q)), 5) for q in (10, 50, 90)
                ],
                "w_sel_fg_mean": round(float(w_fg_per_chunk[m].mean()), 4),
                "w_sel_all_mean": round(float(w_sub.mean()), 4),
                "w_sel_cam0": round(float(w_sub[:, :, :16].mean()), 4),
                "w_sel_cam1": round(float(w_sub[:, :, 16:].mean()), 4),
                "w_sel_per_t": [round(float(w_sub[:, t, :].mean()), 4) for t in range(4)],
                "w_sel_within_std": round(float(w_sub.reshape(int(m.sum()), -1).std(axis=1).mean()), 4),
                "eff_coverage": round(float(eff_cov_per_chunk[m].mean()), 4),
                "reject_prob": round(float(p_rej_np[m].mean()), 4),
                "gain_t1_vs_null": round(float((ln_c[m] - lt1_c[m]).mean()), 5),
            }

        # BiB Release forced-pair audit (Exact_DS_SG vs SameLoc_DiffCont vs CrossLoc_SameCont vs DiffLoc_DiffCont)
        bib_audit = {}
        for bname, (ql, dl) in bib_buckets.items():
            if len(ql) == 0:
                continue
            q_np = np.array(ql, dtype=np.int64)
            d_np = np.array(dl, dtype=np.int64)
            P = len(q_np)
            lb_c = np.empty((P, 4, 32), dtype=np.float32)
            for s in range(0, P, 256):
                e = min(s + 256, P)
                qi, di = q_np[s:e], d_np[s:e]
                cc = clip_curr[qi].to(device=device, dtype=torch.float32)
                cf = clip_fut[qi].to(device=device, dtype=torch.float32)
                yd, ys, _ = extract_d9_unified_curr4f_target(
                    cc, cf, rms_dino=model.target_dino_rms, rms_ssm=model.target_ssm_rms
                )
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    pc = rm.predictor.decode_from_encoded(
                        HC[qi].to(device).float(),
                        HD[di].to(device).float(),
                        GM[di].to(device).float(),
                        BT[di].to(device).float(),
                    )
                lb_c[s:e] = compute_unified_ts_loss(pc, yd, ys, w_ssm=rm.w_ssm, diff_weight=rm.diff_weight).cpu().numpy()

            ls_b = l_self_arr[q_np]
            ln_b = l_null_arr[q_np]
            d_b = lb_c - ls_b
            w_b = np.exp(-np.maximum(d_b, 0.0) / max(sigma, 1e-6))
            g_b = ln_b - lb_c
            ab = a_np[q_np]
            bib_audit[bname] = {
                "n_pairs": int(P),
                "gain_fg": round(float((g_b * ab).sum(axis=(1, 2)).mean()), 5),
                "gain_cam0": round(float(g_b[:, :, :16].mean()), 5),
                "gain_cam1": round(float(g_b[:, :, 16:].mean()), 5),
                "delta_fg": round(float((d_b * ab).sum(axis=(1, 2)).mean()), 5),
                "delta_cam0": round(float(d_b[:, :, :16].mean()), 5),
                "delta_cam1": round(float(d_b[:, :, 16:].mean()), 5),
                "delta_p90": round(float(np.percentile(np.maximum(d_b, 0.0).reshape(P, -1), 90, axis=1).mean()), 5),
                "w_sel_fg": round(float((w_b * ab).sum(axis=(1, 2)).mean()), 4),
                "w_sel_cam0": round(float(w_b[:, :, :16].mean()), 4),
                "w_sel_cam1": round(float(w_b[:, :, 16:].mean()), 4),
                "w_sel_per_t": [round(float(w_b[:, t, :].mean()), 4) for t in range(4)],
                "w_sel_cam1_late": round(float(w_b[:, 2:, 16:].mean()), 4),
            }

        results[arm] = {
            "label": spec["label"],
            "selective": bool(rm.selective),
            "sigma_ema": round(sigma, 5),
            "temp": round(temp, 4),
            "reject_thresh": round(th_null, 4),
            "n_heldout_chunks": int(N),
            "donor_necessity_r2": dn_r2,
            "heldout_losses_fg": {
                "self": round(float(ls_c.mean()), 5),
                "top1_cross": round(float(lt1_c.mean()), 5),
                "null": round(float(ln_c.mean()), 5),
                "shuffle": round(float(lsh_c.mean()), 5),
                "gain_t1_vs_null": round(float((ln_c - lt1_c).mean()), 5),
                "gain_t1_vs_shuf": round(float((lsh_c - lt1_c).mean()), 5),
                "p_t1_vs_null": float(f"{p_t1_vs_null:.2e}"),
                "p_t1_vs_shuf": float(f"{p_t1_vs_shuf:.2e}"),
            },
            "delta_distribution_overall": {
                "mean": round(float(delta_t1.mean()), 5),
                "std": round(float(delta_t1.std()), 5),
                "pos_quantiles_10_25_50_75_90": [
                    round(float(np.percentile(pos_delta, q)), 5) for q in (10, 25, 50, 75, 90)
                ],
                "eff_coverage_mean": round(float(eff_cov_per_chunk.mean()), 4),
                "w_sel_fg_mean": round(float(w_fg_per_chunk.mean()), 4),
                "reject_prob_mean": round(float(p_rej_np.mean()), 4),
            },
            "per_stage_selective": per_stage,
            "bib_release_buckets": bib_audit,
            "elapsed_sec": round(time.monotonic() - ta, 1),
        }
        atomic_write_json(results, out_path)
        print(
            f"[D9 Selective:{arm}] Heldout R2(S/T1/N/Sh)={dn_r2['self']['unified_r2']}/{dn_r2['t1']['unified_r2']}/"
            f"{dn_r2['null']['unified_r2']}/{dn_r2['shuf']['unified_r2']} | "
            f"cov={results[arm]['delta_distribution_overall']['eff_coverage_mean']:.3f} "
            f"wsel={results[arm]['delta_distribution_overall']['w_sel_fg_mean']:.3f} "
            f"rej={results[arm]['delta_distribution_overall']['reject_prob_mean']:.3f} | "
            f"BiB w_cam1: Exact={bib_audit['Exact_DS_SG']['w_sel_cam1']:.3f} "
            f"SLDC={bib_audit['SameLoc_DiffContainer']['w_sel_cam1']:.3f} "
            f"CLSC={bib_audit['CrossLoc_SameContainer']['w_sel_cam1']:.3f} ({results[arm]['elapsed_sec']}s)",
            flush=True,
        )
        del model, HC, HD, GM, BT, U_FG, A_LOSS
        torch.cuda.empty_cache()

    print(f"[D9 Selective Audit DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Stage 4: Same-Location Different-Container Probe
# ---------------------------------------------------------------------------

def run_container_probe_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D9_CONTAINER_DIR.mkdir(parents=True, exist_ok=True)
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
        ("d2_e38b", "D2 E38-B", d63_pkg.D63_CACHE_DIR / "model_d2_e38b.pt"),
        ("d3_cell_reuse", "D3-CellReuse", d63_pkg.D63_CACHE_DIR / "model_d3_cell_reuse.pt"),
        ("d6_norm", "D6-Norm", d63_pkg.D63_CACHE_DIR / "model_d6_norm.pt"),
    ]
    for arm in arms:
        model_sources.append((arm, VARIANT_SPECS[arm]["label"], D9_D63_DIR / f"model_{arm}.pt"))

    out_path = D9_CONTAINER_DIR / f"same_loc_container_probe_seed{seed}.json"
    results: Dict[str, Any] = {
        "shared_locs_all": [meta["vocab"]["goal_loc_names"][l] for l in shared_locs_all],
        "shared_locs_balanced": [meta["vocab"]["goal_loc_names"][l] for l in shared_locs_bal],
        "models": {},
    }

    gate_all = meta["saliency_gate"].float()
    a_fg = gate_all / gate_all.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    for mk, label, path in model_sources:
        assert path is not None and path.is_file(), f"Missing model cache {path}"
        mc = torch.load(path, map_location="cpu", weights_only=False)
        z_op = mc["z_op"].float()
        z_ctx = mc["z_ctx"].float()
        z_op_g = z_op * gate_all.unsqueeze(-1)
        z_fg384 = F.normalize((z_op * a_fg.unsqueeze(-1)).sum(dim=1), dim=-1, eps=1e-6)
        views = {
            "z_op_raw": z_op.reshape(len(z_op), -1),
            "z_op_gated": z_op_g.reshape(len(z_op_g), -1),
            "fg_pool_384d": z_fg384,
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

        s10 = m_res["subsets"]["release_all_10_shared_locs"]
        print(
            f"[D9 Container:{mk:14s}] 10-Loc AUROC(z_op_g/fg384/full)="
            f"{s10['z_op_gated']['linear_cv']['auroc_pooled']:.4f}/"
            f"{s10['fg_pool_384d']['linear_cv']['auroc_pooled']:.4f}/"
            f"{s10['full_gated']['linear_cv']['auroc_pooled']:.4f} "
            f"cosM(z_op_g/fg384)={s10['z_op_gated']['cos_sep']['cos_margin']:+.4f}/"
            f"{s10['fg_pool_384d']['cos_sep']['cos_margin']:+.4f}",
            flush=True,
        )

    atomic_write_json(results, out_path)
    print(f"[D9 Container DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Stage 5: Exact D6.1 Fine-Grained Execution Probing (RelMomentResid, PairDiff, BiB XY MAE)
# ---------------------------------------------------------------------------

def run_d61_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D9_D61_DIR.mkdir(parents=True, exist_ok=True)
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
    out_path = D9_D61_DIR / f"d9_d61_probe_summary_seed{seed}.json"
    all_results: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {"models": {}}

    hist_d61 = D61_DIAG1_DIR / "encoder_probe_summary.json"
    if hist_d61.is_file():
        hd = json.loads(hist_d61.read_text())
        for bmk in ("lam_base", "d2_e38b", "d3_cell_reuse", "d6_norm"):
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
            print(
                f"  [D6.1 {arm:12s} | {sl:4s}] UnseenTask R2={ut_r:.3f} (BiB {ut_bib:.3f}, BiB XY MAE={xy_mae:.3f}cm) | "
                f"RelMomRes={rm_r:.3f} | PairDiff={pd_r:.3f}",
                flush=True,
            )
        print(f"[D9 D6.1] Finished {arm} in {time.monotonic()-t_m:.1f}s", flush=True)
        atomic_write_json(all_results, out_path)
        del pl, cc_cache

    print(f"[D9 D6.1 DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D9 Complete Diagnostics Suite")
    p.add_argument("--arms", nargs="+", default=["d9_global", "d9_selective"], choices=tuple(VARIANT_SPECS.keys()))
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
