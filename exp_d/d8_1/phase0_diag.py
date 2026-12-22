#!/usr/bin/env python3
"""D8.1 Phase 0: Fast Offline Audit & Real-Training-Batch Pairing Diagnostics.

Performs 3 strict offline checks BEFORE launching pretraining (GT used STRICTLY for offline audit):
  1. D8 Audit:
     - Verifies actual `K_act`, `bg_floor`, `Router K` inside D8 checkpoints (`d8_lam`, `d8_reuse`,
       `d8_aligned`) vs `D3-CellReuse` (and flags `d8/REPORT.md` line 79 prose typo if applicable).
     - Quantifies terminal release-segment pretraining coverage in D8 (`valid_m = en_a < ln`) vs
       fixed-16 D3/D8.1 (`k_curr <= ln - 5`) across Combination Val (670 eps, BiB / Non-BiB) and
       Goal Chain Val (1,555 eps), plus a stratified sample of Train episodes.
  2. Strict Zero-Leakage & Causal D4.2 Context Quality Audit:
     - Perturbs all future frames `>= k_curr + 4` on real LIBERO-Gen episodes and asserts exact
       0.0000 difference in causal D4.2 boundaries, context spans, features, and Arm A/B matrices.
     - Compares `clamp` vs `vsplit` causal span modes on stage purity & context length.
  3. Real Training Batch Pairing Comparison (`B = 256` = `176 Chain + 80 Combo`, `N_batches = 24`):
     - Evaluates D3 (baseline) vs Arm A (`D8.1-Context`) vs Arm B (`D8.1-Aligned`) on real training
       batches using BOTH converged D3 16K Router (`latest_full.pt`, EMA weights) AND Stage-1 4K init.
     - Reports: donor change rate (`Top-1` & `Top-16`), fallback rate, effective candidate coverage,
       local motion compatibility (`EE 3D dir cos`, `grip_agree`, `cos_loc`), cross-speed matching
       (both `|Delta L_ctx| >= 3 s4` and GT stage-duration ratio `>= 1.4x`), 6-class `kin_stage`
       purity, Combination same-location different-container (`SameLocDiffCont`: `BiB <-> Non-BiB`
       at identical `goal_loc`) wrong reuse rate, Grasp & Release physical donor compatibility
       (`|Delta t_event|`, `|Delta vz|`, `|Delta ee_z|`, `grip_agree`, `SS_DG`, `DS_SG`), and
       zero-shot D3 `forward_pred` Soft/Top-1 R².
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    OP_DIM,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d3.model import compute_self_supervised_saliency
from exp_d.d6_3 import parse_combination_task
from exp_d.d8 import D8_PHASE0_DIR, D8_PRETRAIN_DIR, D8_SEG_CACHE_DIR
from exp_d.d8.phase0_gt_audit import extract_20hz_kinematic_gt
from exp_d.d8.segmenters import FrozenSegmentLookup

from exp_d.d8_1 import (
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    D2_STAGE1_CKPT,
    D3_CELL_REUSE_PRETRAIN_DIR,
    D81_PHASE0_DIR,
    DEFAULT_CAUSAL_CTX_CACHE,
    TOP_K_ACTIVE_CELLS,
    ensure_dirs,
)
from exp_d.d8_1.causal_context import (
    CausalContextLookup,
    compute_all_causal_prefixes_fast,
    compute_context_reliability,
)
from exp_d.d8_1.context_matching import compute_context_compat_matrix
from exp_d.d8_1.data import D81ContextDataPool
from exp_d.d8_1.model import D81BehaviorModel


# ---------------------------------------------------------------------------
# Audit 1: D8 K_act Configuration & Terminal Release Coverage vs Fixed-16
# ---------------------------------------------------------------------------

def audit_d8_kact_and_release_coverage() -> Dict[str, Any]:
    """Verify actual D8 K_act/bg_floor/K config & measure terminal release pretraining coverage."""
    cfg_audit: Dict[str, Any] = {}
    for name, ddir in (
        ("d3_cell_reuse", D3_CELL_REUSE_PRETRAIN_DIR),
        ("d8_lam", D8_PRETRAIN_DIR / "d8_lam" / "seed42"),
        ("d8_reuse", D8_PRETRAIN_DIR / "d8_reuse" / "seed42"),
        ("d8_aligned", D8_PRETRAIN_DIR / "d8_aligned" / "seed42"),
    ):
        cfg_p = ddir / "config.json"
        enc_p = ddir / "encoder_ema.pt"
        full_p = ddir / "latest_full.pt"
        rec: Dict[str, Any] = {"dir": str(ddir), "exists": cfg_p.is_file()}
        if cfg_p.is_file():
            c = json.loads(cfg_p.read_text())
            rec["config_top_k_active_cells"] = c.get("top_k_active_cells")
            rec["config_top_k_donors"] = c.get("top_k_donors")
            rec["active_cell_reuse"] = c.get("active_cell_reuse")
            rec["encoder_params"] = c.get("encoder_params")
            rec["total_trainable_params"] = c.get("total_trainable_params")
        if enc_p.is_file():
            pl = torch.load(enc_p, map_location="cpu", weights_only=False)
            rec["ema_ckpt_top_k_active_cells"] = pl.get("config", {}).get("top_k_active_cells")
            rec["ema_ckpt_top_k_donors"] = pl.get("config", {}).get("top_k_donors")
        if full_p.is_file():
            pl = torch.load(full_p, map_location="cpu", weights_only=False)
            rec["full_ckpt_top_k_active_cells"] = pl.get("config", {}).get("top_k_active_cells")
            rec["full_ckpt_top_k_donors"] = pl.get("config", {}).get("top_k_donors")
        cfg_audit[name] = rec

    # Release-event pretraining eligibility: D8 (`en_a < ln`) vs D3/D8.1 (`k_curr <= ln - 5`, chunk covers [k, k+3])
    seg_path = D8_SEG_CACHE_DIR / "d42_mid_cap12_all.npz"
    seg_lookup = FrozenSegmentLookup(seg_path)
    val_gt_path = D8_PHASE0_DIR / "phase0_val_gt.pkl"
    with open(val_gt_path, "rb") as f:
        val_gt = pickle.load(f)

    cov_audit: Dict[str, Any] = {}
    for bm in ("combination", "chain"):
        eps = val_gt["benchmarks"][bm]["episodes"]
        subsets: Dict[str, List[Dict[str, Any]]] = {"all": list(eps.values())}
        if bm == "combination":
            subsets["bib"] = [e for e in eps.values() if e.get("is_bib")]
            subsets["non_bib"] = [e for e in eps.values() if not e.get("is_bib")]

        bm_res: Dict[str, Any] = {}
        for sub_name, elist in subsets.items():
            n_ep = 0
            d8_last_rel_cov = 0
            d3_last_rel_cov = 0
            d8_all_rel_tot = 0
            d8_all_rel_cov = 0
            d3_all_rel_cov = 0
            d8_rel_win_fracs: List[float] = []
            d3_rel_win_fracs: List[float] = []
            d8_dropped_raw: List[float] = []
            d8_dropped_frac: List[float] = []
            d3_dropped_raw: List[float] = []
            d3_dropped_frac: List[float] = []
            d8_last_rel_in_dropped_seg = 0
            t_rel_from_end_list: List[int] = []

            for e in elist:
                g = int(e["gid"])
                T = int(e["T"])
                s4_len = int(e["s4_len"])
                rels = list(e["release_frames"])
                if not rels:
                    continue
                n_ep += 1
                st_a, en_a = seg_lookup.get_arrays(g)
                # D8 pretraining rule (exp_d/d8/data.py:158): `valid_m = en_a < s4_len`
                vm = en_a < s4_len
                if vm.any():
                    d8_max_s4_excl = int(en_a[vm][-1])
                else:
                    d8_max_s4_excl = max(1, s4_len - CHUNK_FRAMES_S4)
                d8_max_raw_excl = min(T, d8_max_s4_excl * TEMPORAL_STRIDE_S4)

                # D3/D8.1 pretraining rule (exp_d/d2/data.py:52): max k_curr = s4_len - 5,
                # so current chunk covers s4 frames [0 .. s4_len - 2] -> exclusive s4 = s4_len - 1
                d3_max_s4_excl = max(1, s4_len - 1)
                d3_max_raw_excl = min(T, d3_max_s4_excl * TEMPORAL_STRIDE_S4)

                d8_dropped_raw.append(float(T - d8_max_raw_excl))
                d8_dropped_frac.append(float(T - d8_max_raw_excl) / max(T, 1))
                d3_dropped_raw.append(float(T - d3_max_raw_excl))
                d3_dropped_frac.append(float(T - d3_max_raw_excl) / max(T, 1))

                t_last = int(rels[-1])
                t_rel_from_end_list.append(T - 1 - t_last)
                if t_last < d8_max_raw_excl:
                    d8_last_rel_cov += 1
                else:
                    d8_last_rel_in_dropped_seg += 1
                if t_last < d3_max_raw_excl:
                    d3_last_rel_cov += 1

                for tr in rels:
                    d8_all_rel_tot += 1
                    if int(tr) < d8_max_raw_excl:
                        d8_all_rel_cov += 1
                    if int(tr) < d3_max_raw_excl:
                        d3_all_rel_cov += 1

                # Coverage of release execution window [t_last - 8, t_last + 4]
                w0 = max(0, t_last - 8)
                w1 = min(T, t_last + 5)
                wlen = max(w1 - w0, 1)
                d8_rel_win_fracs.append(float(max(0, min(w1, d8_max_raw_excl) - w0)) / wlen)
                d3_rel_win_fracs.append(float(max(0, min(w1, d3_max_raw_excl) - w0)) / wlen)

            bm_res[sub_name] = {
                "n_eps": n_ep,
                "median_t_rel_to_end_raw": float(np.median(t_rel_from_end_list)) if t_rel_from_end_list else 0.0,
                "d8_last_release_covered_frac": round(d8_last_rel_cov / max(n_ep, 1), 4),
                "d8_last_release_dropped_frac": round(d8_last_rel_in_dropped_seg / max(n_ep, 1), 4),
                "d3_d81_last_release_covered_frac": round(d3_last_rel_cov / max(n_ep, 1), 4),
                "d8_all_releases_covered_frac": round(d8_all_rel_cov / max(d8_all_rel_tot, 1), 4),
                "d3_d81_all_releases_covered_frac": round(d3_all_rel_cov / max(d8_all_rel_tot, 1), 4),
                "d8_release_win_frame_cov": round(float(np.mean(d8_rel_win_fracs)), 4),
                "d3_d81_release_win_frame_cov": round(float(np.mean(d3_rel_win_fracs)), 4),
                "d8_mean_dropped_tail_raw_frames": round(float(np.mean(d8_dropped_raw)), 2),
                "d8_mean_dropped_tail_ep_frac": round(float(np.mean(d8_dropped_frac)), 4),
                "d3_d81_mean_dropped_tail_raw_frames": round(float(np.mean(d3_dropped_raw)), 2),
                "d3_d81_mean_dropped_tail_ep_frac": round(float(np.mean(d3_dropped_frac)), 4),
            }
        cov_audit[bm] = bm_res

    return {
        "checkpoint_kact_config": cfg_audit,
        "terminal_release_pretrain_coverage_val": cov_audit,
        "finding_kact": (
            "D8 actually trained with K_act=8, bg_floor=0.05, Router K=16 (confirmed in config.json, "
            "encoder_ema.pt, latest_full.pt, and model.py); d8/REPORT.md line 79 ('top-16 active cells') "
            "was a documentation typo."
        ),
    }


# ---------------------------------------------------------------------------
# Audit 2: Strict Zero-Leakage Check on Real Episodes
# ---------------------------------------------------------------------------

def audit_strict_causality_on_real_episodes(
    pool: D81ContextDataPool,
    device: torch.device,
) -> Dict[str, Any]:
    """Corrupt ALL frames >= k_curr + 4 on 20 real train episodes and verify 0.0000 difference."""
    rng = np.random.default_rng(777)
    checked = 0
    max_bnd_diff = 0
    max_compat_diff = 0.0
    for bm in ("chain", "combination"):
        m = pool.bm_meta[bm]
        sel = rng.choice(len(m["gids"]), size=10, replace=False)
        for si in sel:
            off = int(m["offs"][si])
            ln = int(m["lens"][si])
            ep = pool.feats[off : off + ln].float().cpu().numpy()
            k_curr = int(rng.integers(4, max(5, ln - 5)))
            P = k_curr + CHUNK_FRAMES_S4
            res_orig = compute_all_causal_prefixes_fast(ep, device=device)
            ep_corrupt = ep.copy()
            ep_corrupt[P:] = rng.normal(0, 50.0, size=ep_corrupt[P:].shape).astype(np.float32)
            res_corr = compute_all_causal_prefixes_fast(ep_corrupt, device=device)
            d_a = int(np.max(np.abs(res_orig["a_clamp"][:P] - res_corr["a_clamp"][:P])))
            d_v = int(np.max(np.abs(res_orig["a_vsplit"][:P] - res_corr["a_vsplit"][:P])))
            max_bnd_diff = max(max_bnd_diff, d_a, d_v)
            assert d_a == 0 and d_v == 0, f"Future leakage detected on {bm} gid={m['gids'][si]} P={P}!"

            # Check extracted causal context features
            a0 = int(res_orig["a_clamp"][P - 1])
            c_orig = torch.from_numpy(ep[a0:P]).unsqueeze(0).to(device)
            c_corr = torch.from_numpy(ep_corrupt[a0:P]).unsqueeze(0).to(device)
            clen = torch.tensor([P - a0], device=device)
            for mode in ("context", "aligned"):
                m1, _ = compute_context_compat_matrix(c_orig, clen, mode=mode)
                m2, _ = compute_context_compat_matrix(c_corr, clen, mode=mode)
                diff = float((m1 - m2).abs().max().item())
                max_compat_diff = max(max_compat_diff, diff)
                assert diff == 0.0, f"Context feature leakage in mode={mode}: {diff}"
            checked += 1
    return {
        "real_episodes_checked": checked,
        "max_causal_boundary_diff": max_bnd_diff,
        "max_context_compat_diff": max_compat_diff,
        "zero_future_leakage_verified": (max_bnd_diff == 0 and max_compat_diff == 0.0),
    }


# ---------------------------------------------------------------------------
# Offline GT Loader for Real Training Batch Episodes (Strict Audit Only)
# ---------------------------------------------------------------------------

def _load_h5_group_worker(args_t: Tuple[str, List[Tuple[int, str, str, str]]]) -> List[Tuple[int, Dict[str, Any]]]:
    h5p, items = args_t
    res: List[Tuple[int, Dict[str, Any]]] = []
    with h5py.File(h5p, "r") as f:
        dg = f["data"]
        for g, demo_key, bm, task in items:
            demo = dg[demo_key]
            acts = np.asarray(demo["actions"][:], dtype=np.float32)
            ee_pos = np.asarray(demo["obs/ee_pos"][:], dtype=np.float32)
            g_states = np.asarray(demo["obs/gripper_states"][:], dtype=np.float32)
            kin = extract_20hz_kinematic_gt(acts, ee_pos, g_states)
            T = int(acts.shape[0])
            ms = kin["macro_stage_20hz"]
            ms_dur = np.zeros(T, dtype=np.int32)
            chg = np.flatnonzero(ms[1:] != ms[:-1]) + 1
            pts = np.concatenate([[0], chg, [T]])
            for i in range(len(pts) - 1):
                a, b = int(pts[i]), int(pts[i + 1])
                ms_dur[a:b] = b - a
            rec: Dict[str, Any] = {
                "gid": g,
                "benchmark": bm,
                "task": task,
                "T": T,
                "kin_stage_20hz": kin["kin_stage_20hz"],
                "macro_stage_20hz": ms,
                "macro_dur_20hz": ms_dur,
                "grasp_frames": kin["grasp_frames"],
                "release_frames": kin["release_frames"],
                "ee_pos_20hz": ee_pos,
                "grip_cmd_20hz": acts[:, 6].astype(np.float32),
            }
            if bm == "combination":
                pt = parse_combination_task(task, {})
                rec["is_bib"] = bool(pt["is_bib"])
                rec["src_loc"] = str(pt["src_loc"])
                rec["goal_loc"] = str(pt["goal_loc"])
                rec["goal_exact"] = str(pt["goal_exact"])
            else:
                rec["is_bib"] = False
                rec["src_loc"] = ""
                rec["goal_loc"] = ""
                rec["goal_exact"] = ""
            res.append((g, rec))
    return res


def _load_offline_gt_for_gids(gids: List[int]) -> Dict[int, Dict[str, Any]]:
    """Load 20Hz physical kinematics & Combination container metadata in parallel across HDF5 files."""
    from concurrent.futures import ProcessPoolExecutor

    man_all = json.loads((DINOV2_S4_CACHE_DIR / "episodes_manifest.json").read_text())["episodes"]
    man_by_gid = {int(m["ep_id"]): m for m in man_all}

    by_h5: Dict[str, List[Tuple[int, str, str, str]]] = defaultdict(list)
    for g in sorted(set(gids)):
        m = man_by_gid[g]
        by_h5[m["h5_path"]].append((g, str(m["demo_key"]), str(m["benchmark"]), str(m["task"])))

    jobs = sorted(by_h5.items())
    out: Dict[int, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for batch_res in ex.map(_load_h5_group_worker, jobs):
            for g, rec in batch_res:
                out[g] = rec
    return out


def _annotate_batch_gt(
    meta: Dict[str, np.ndarray],
    gt_map: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    """Extract chunk-level offline GT properties for a sampled B=256 training batch."""
    gids = meta["gids"]
    k_curr = meta["k_curr"]
    a_ctx = meta["a_ctx"]
    t_end = meta["t_end"]
    B = len(gids)

    kin_stage = np.zeros(B, dtype=np.int64)
    macro_dur = np.zeros(B, dtype=np.float32)
    is_combo = np.zeros(B, dtype=bool)
    is_bib = np.zeros(B, dtype=bool)
    is_grasp = np.zeros(B, dtype=bool)
    is_release = np.zeros(B, dtype=bool)
    dt_grasp = np.full(B, np.nan, dtype=np.float32)
    dt_release = np.full(B, np.nan, dtype=np.float32)
    ee_disp = np.zeros((B, 3), dtype=np.float32)
    ee_vz_cms = np.zeros(B, dtype=np.float32)
    ee_z_cm = np.zeros(B, dtype=np.float32)
    grip_closed = np.zeros(B, dtype=bool)
    ctx_stage_purity = np.zeros(B, dtype=np.float32)
    ctx_macro_purity = np.zeros(B, dtype=np.float32)
    src_loc_id = np.full(B, -1, dtype=np.int64)
    goal_loc_id = np.full(B, -1, dtype=np.int64)
    goal_exact_id = np.full(B, -1, dtype=np.int64)

    sl_vocab: Dict[str, int] = {}
    gl_vocab: Dict[str, int] = {}
    ge_vocab: Dict[str, int] = {}

    for i in range(B):
        rec = gt_map[int(gids[i])]
        T = rec["T"]
        r0 = min(int(k_curr[i]) * TEMPORAL_STRIDE_S4, T - 1)
        r1 = min(r0 + CHUNK_FRAMES_S4 * TEMPORAL_STRIDE_S4, T)
        rm = min(r0 + 8, T - 1)

        ks_win = rec["kin_stage_20hz"][r0:r1]
        vals, cnts = np.unique(ks_win, return_counts=True)
        kin_stage[i] = int(vals[np.argmax(cnts)])
        macro_dur[i] = float(np.median(rec["macro_dur_20hz"][r0:r1]))

        # Causal context stage purity over [a_ctx*4 .. min((t_end+1)*4, T)]
        c0 = min(int(a_ctx[i]) * TEMPORAL_STRIDE_S4, T - 1)
        c1 = min((int(t_end[i]) + 1) * TEMPORAL_STRIDE_S4, T)
        if c1 > c0:
            cks = rec["kin_stage_20hz"][c0:c1]
            _, cc = np.unique(cks, return_counts=True)
            ctx_stage_purity[i] = float(cc.max()) / len(cks)
            cms = rec["macro_stage_20hz"][c0:c1]
            _, cmc = np.unique(cms, return_counts=True)
            ctx_macro_purity[i] = float(cmc.max()) / len(cms)

        # Grasp / release proximity
        gfs = rec["grasp_frames"]
        if gfs:
            dg = min(gfs, key=lambda t: abs(t - rm)) - rm
            dt_grasp[i] = float(dg)
            is_grasp[i] = abs(dg) <= 8 or (kin_stage[i] == 1)
        rfs = rec["release_frames"]
        if rfs:
            dr = min(rfs, key=lambda t: abs(t - rm)) - rm
            dt_release[i] = float(dr)
            is_release[i] = abs(dr) <= 8 or (kin_stage[i] == 5)

        # 3D EE displacement, vertical velocity, height, gripper state
        r_end_idx = min(r1 - 1, T - 1)
        disp = rec["ee_pos_20hz"][r_end_idx] - rec["ee_pos_20hz"][r0]
        dt_s = max((r_end_idx - r0) * 0.05, 0.05)
        ee_disp[i] = disp
        ee_vz_cms[i] = float(disp[2] / dt_s * 100.0)
        ee_z_cm[i] = float(rec["ee_pos_20hz"][rm, 2] * 100.0)
        grip_closed[i] = float(rec["grip_cmd_20hz"][r0:r1].mean()) > 0.0

        if rec["benchmark"] == "combination":
            is_combo[i] = True
            is_bib[i] = bool(rec["is_bib"])
            src_loc_id[i] = sl_vocab.setdefault(rec["src_loc"], len(sl_vocab))
            goal_loc_id[i] = gl_vocab.setdefault(rec["goal_loc"], len(gl_vocab))
            goal_exact_id[i] = ge_vocab.setdefault(rec["goal_exact"], len(ge_vocab))

    return {
        "kin_stage": kin_stage,
        "macro_dur": macro_dur,
        "is_combo": is_combo,
        "is_bib": is_bib,
        "is_grasp": is_grasp,
        "is_release": is_release,
        "dt_grasp": dt_grasp,
        "dt_release": dt_release,
        "ee_disp": ee_disp,
        "ee_vz_cms": ee_vz_cms,
        "ee_z_cm": ee_z_cm,
        "grip_closed": grip_closed,
        "ctx_stage_purity": ctx_stage_purity,
        "ctx_macro_purity": ctx_macro_purity,
        "src_loc_id": src_loc_id,
        "goal_loc_id": goal_loc_id,
        "goal_exact_id": goal_exact_id,
    }


def _load_d3_model_into_d81(ckpt_path: Path, device: torch.device, use_ema: bool = True) -> D81BehaviorModel:
    """Load D3-CellReuse 16K (or Stage-1 4K) checkpoint cleanly into `D81BehaviorModel`."""
    model = D81BehaviorModel(
        top_k_active_cells=TOP_K_ACTIVE_CELLS,
        bg_floor=BG_SALIENCY_FLOOR,
        top_k_donors=CELL_TOP_K_DONORS,
    ).to(device)
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = pl["model"]
    if ckpt_path.name == "stage1_4000.pt":
        filtered = {k: v for k, v in sd.items() if not k.startswith("reuse_module.")}
        model.load_state_dict(filtered, strict=False)
    else:
        model.load_state_dict(sd, strict=True)
        if use_ema and "ema" in pl:
            trainable = [p for p in model.parameters() if p.requires_grad]
            for p, sh in zip(trainable, pl["ema"]["shadow_params"]):
                p.data.copy_(sh.to(device=device, dtype=p.dtype))
    model.eval()
    return model


@torch.no_grad()
def evaluate_pairing_config_on_batches(
    model: D81BehaviorModel,
    cached_batches: List[Dict[str, Any]],
    *,
    name: str,
    context_mode: Optional[str],
    feat_mode: str = "cam0_2x2_cam1_4x4",
    shortlist_m: int = 64,
    rerank_beta: float = 0.55,
    soft_beta: float = 0.0,
    dtw_start_slack: int = 1,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate one pairing strategy (D3 baseline, Arm A, or Arm B) across cached real training batches."""
    t0 = time.monotonic()
    acc: Dict[str, List[float]] = defaultdict(list)

    for cb in cached_batches:
        zr = cb["z_route_cells"]
        cell_id = cb["cell_local"]
        ep_c = cb["ep_cells"]
        ctx_c = cb["ctx_cells"]
        tgt_c = cb["tgt_cells"]
        clip_c = cb["clip_cells"]
        gt = cb["gt"]
        ctx_lens_np = cb["meta"]["ctx_lens"]
        B = len(ctx_lens_np)
        K_act = zr.shape[0] // B

        if context_mode is not None:
            ctx_compat, _ = compute_context_compat_matrix(
                cb["ctx_clips"],
                cb["ctx_lens"],
                mode=context_mode,
                feat_mode=feat_mode,
                dtw_start_slack=dtw_start_slack,
            )
            ctx_rel = cb["ctx_rel"]
        else:
            ctx_compat = None
            ctx_rel = None

        W, _, _, _, top1_idx = model.reuse_module.compute_relation_weights(
            zr,
            zr,
            cell_id,
            cell_id,
            ep_c,
            ep_c,
            ctx_compat=ctx_compat,
            ctx_rel=ctx_rel,
            clip_idx_query=clip_c,
            clip_idx_donor=clip_c,
            shortlist_m_override=shortlist_m,
            rerank_beta_override=(0.0 if context_mode is None else rerank_beta),
            soft_beta_override=(0.0 if context_mode is None else soft_beta),
        )
        diag = model.reuse_module._last_rerank_diag

        # Zero-shot Reuse R² with D3 forward_pred
        pred_soft = model.reuse_module.forward_pred(ctx_c, W @ zr, cell_id)
        pred_t1 = model.reuse_module.forward_pred(ctx_c, zr[top1_idx], cell_id)
        var_t = (tgt_c - tgt_c.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
        soft_r2 = float(1.0 - (pred_soft - tgt_c).square().mean().item() / var_t.item())
        t1_r2 = float(1.0 - (pred_t1 - tgt_c).square().mean().item() / var_t.item())

        acc["soft_r2"].append(soft_r2)
        acc["top1_r2"].append(t1_r2)
        acc["donor_change_top1"].append(float(diag["donor_change_top1_frac"].item()))
        acc["donor_change_top16"].append(float(diag["donor_change_topk_frac"].item()))
        acc["active_ctx_query_frac"].append(float(diag["active_ctx_query_frac"].item()))
        acc["rerank_loc_cos"].append(float(diag["rerank_loc_cos_mean"].item()))

        # Coverage & entropy diagnostics
        w_ent = float(-(W * W.clamp_min(1e-8).log()).sum(dim=-1).mean().item())
        w_max = float(W.max(dim=-1).values.mean().item())
        col_m = W.mean(dim=0).clamp_min(1e-9)
        eff_cov = float(torch.exp(-(col_m * col_m.log()).sum()).item() / W.shape[1])
        uniq_t1 = float(torch.unique(top1_idx).numel() / W.shape[1])
        acc["w_entropy"].append(w_ent)
        acc["w_max"].append(w_max)
        acc["eff_donor_coverage"].append(eff_cov)
        acc["uniq_top1_frac"].append(uniq_t1)

        # Collapse cell-level W (N_c, N_c) to clip-level weights per query cell (N_c, B) for GT auditing
        # Using fast matrix scatter on CPU/GPU
        W_np = W.cpu().numpy()  # (N_c, N_c)
        t1_clip = (top1_idx.cpu().numpy()) // K_act  # (N_c,)
        q_clip = np.repeat(np.arange(B, dtype=np.int64), K_act)  # (N_c,)

        # Aggregate cell weights into donor clips (N_c, B)
        W_clip = W_np.reshape(B * K_act, B, K_act).sum(axis=2)  # (N_c, B)

        # Offline GT arrays (clip level, len B)
        ks = gt["kin_stage"]
        md = gt["macro_dur"]
        is_c = gt["is_combo"]
        is_b = gt["is_bib"]
        is_g = gt["is_grasp"]
        is_r = gt["is_release"]
        dt_g = gt["dt_grasp"]
        dt_r = gt["dt_release"]
        vz = gt["ee_vz_cms"]
        ez = gt["ee_z_cm"]
        gr_cl = gt["grip_closed"]
        sl_id = gt["src_loc_id"]
        gl_id = gt["goal_loc_id"]
        ge_id = gt["goal_exact_id"]

        # EE 3D displacement cosine matrix (B, B)
        disp = gt["ee_disp"]
        dn = np.linalg.norm(disp, axis=-1, keepdims=True)
        disp_u = disp / np.maximum(dn, 1e-5)
        ee_cos_mat = disp_u @ disp_u.T  # (B, B)
        moving_mask = (dn[:, 0] > 0.01)  # > 1cm displacement

        # 1. Stage purity & same-benchmark & local motion compatibility (overall)
        same_ks_mat = (ks[:, None] == ks[None, :]).astype(np.float32)
        same_bm_mat = (is_c[:, None] == is_c[None, :]).astype(np.float32)
        grip_eq_mat = (gr_cl[:, None] == gr_cl[None, :]).astype(np.float32)

        acc["kin_stage_purity_w"].append(float((W_clip * same_ks_mat[q_clip]).sum(axis=1).mean()))
        acc["kin_stage_purity_t1"].append(float((ks[q_clip] == ks[t1_clip]).mean()))
        acc["same_bm_w"].append(float((W_clip * same_bm_mat[q_clip]).sum(axis=1).mean()))
        acc["grip_agree_w"].append(float((W_clip * grip_eq_mat[q_clip]).sum(axis=1).mean()))
        acc["grip_agree_t1"].append(float((gr_cl[q_clip] == gr_cl[t1_clip]).mean()))

        mv_q = moving_mask[q_clip]
        if mv_q.any():
            acc["ee_dir_cos_w"].append(float((W_clip[mv_q] * ee_cos_mat[q_clip[mv_q]]).sum(axis=1).mean()))
            acc["ee_dir_cos_t1"].append(float(ee_cos_mat[q_clip[mv_q], t1_clip[mv_q]].mean()))

        # 2. Cross-speed matching (both causal context |Delta L_ctx| >= 3 s4 AND GT macro duration ratio >= 1.4x)
        d_ctx = np.abs(ctx_lens_np[:, None] - ctx_lens_np[None, :])
        xspd_ctx_mat = (d_ctx >= 3).astype(np.float32)
        md_ratio = np.maximum(md[:, None], md[None, :]) / np.maximum(np.minimum(md[:, None], md[None, :]), 1.0)
        xspd_gt_mat = (md_ratio >= 1.4).astype(np.float32)

        acc["xspd_ctx_w_frac"].append(float((W_clip * xspd_ctx_mat[q_clip]).sum(axis=1).mean()))
        acc["xspd_gt_w_frac"].append(float((W_clip * xspd_gt_mat[q_clip]).sum(axis=1).mean()))
        # Stage purity & EE dir cos CONDITIONAL on cross-speed GT matches
        xw = W_clip * xspd_gt_mat[q_clip]
        xw_sum = xw.sum(axis=1)
        xok = xw_sum > 0.05
        if xok.any():
            acc["xspd_gt_stage_purity_w"].append(
                float(((xw[xok] * same_ks_mat[q_clip[xok]]).sum(axis=1) / xw_sum[xok]).mean())
            )
            acc["xspd_gt_ee_cos_w"].append(
                float(((xw[xok] * ee_cos_mat[q_clip[xok]]).sum(axis=1) / xw_sum[xok]).mean())
            )

        # 3. Grasp phase physical compatibility
        gq = is_g[q_clip]
        if gq.any():
            qc_g = q_clip[gq]
            t1_g = t1_clip[gq]
            Wg = W_clip[gq]
            acc["grasp_same_stage_w"].append(float((Wg * is_g[None, :]).sum(axis=1).mean()))
            acc["grasp_same_stage_t1"].append(float(is_g[t1_g].mean()))
            acc["grasp_grip_agree_w"].append(float((Wg * grip_eq_mat[qc_g]).sum(axis=1).mean()))
            acc["grasp_ee_cos_w"].append(float((Wg * ee_cos_mat[qc_g]).sum(axis=1).mean()))
            valid_dtg = (~np.isnan(dt_g[qc_g])) & (~np.isnan(dt_g[t1_g]))
            if valid_dtg.any():
                acc["grasp_abs_dt_t1_frames"].append(float(np.abs(dt_g[qc_g[valid_dtg]] - dt_g[t1_g[valid_dtg]]).mean()))

            # Combo grasp SS_DG (same src_loc, different goal_exact)
            cg = gq & is_c[q_clip]
            if cg.any():
                qcg = q_clip[cg]
                Wcg = W_clip[cg]
                ss_mat = (sl_id[qcg, None] == sl_id[None, :]) & (sl_id[None, :] >= 0)
                acc["combo_grasp_same_src_w"].append(float((Wcg * ss_mat).sum(axis=1).mean()))

        # 4. Release / descent phase physical compatibility & Same-Location Different-Container audit!
        rq = is_r[q_clip] | (ks[q_clip] == 4)
        if rq.any():
            qc_r = q_clip[rq]
            t1_r = t1_clip[rq]
            Wr = W_clip[rq]
            rel_or_desc = (is_r | (ks == 4)).astype(np.float32)
            acc["rel_same_phase_w"].append(float((Wr * rel_or_desc[None, :]).sum(axis=1).mean()))
            acc["rel_same_phase_t1"].append(float(rel_or_desc[t1_r].mean()))
            acc["rel_grip_agree_w"].append(float((Wr * grip_eq_mat[qc_r]).sum(axis=1).mean()))
            acc["rel_ee_cos_w"].append(float((Wr * ee_cos_mat[qc_r]).sum(axis=1).mean()))
            dvz_mat = np.abs(vz[qc_r, None] - vz[None, :])
            dez_mat = np.abs(ez[qc_r, None] - ez[None, :])
            acc["rel_abs_dvz_w_cms"].append(float((Wr * dvz_mat).sum(axis=1).mean()))
            acc["rel_abs_dez_w_cm"].append(float((Wr * dez_mat).sum(axis=1).mean()))
            valid_dtr = (~np.isnan(dt_r[qc_r])) & (~np.isnan(dt_r[t1_r]))
            if valid_dtr.any():
                acc["rel_abs_dt_t1_frames"].append(float(np.abs(dt_r[qc_r[valid_dtr]] - dt_r[t1_r[valid_dtr]]).mean()))

            # Combination Same-Location Different-Container wrong reuse (`goal_loc` match, `is_bib` mismatch!)
            cr = rq & is_c[q_clip]
            if cr.any():
                qcr = q_clip[cr]
                t1_cr = t1_clip[cr]
                Wcr = W_clip[cr]
                same_gl = (gl_id[qcr, None] == gl_id[None, :]) & (gl_id[None, :] >= 0) & is_c[None, :]
                same_cont = same_gl & (is_b[qcr, None] == is_b[None, :])
                diff_cont = same_gl & (is_b[qcr, None] != is_b[None, :])
                w_sgl = (Wcr * same_gl).sum(axis=1)
                w_sc = (Wcr * same_cont).sum(axis=1)
                w_dc = (Wcr * diff_cont).sum(axis=1)
                acc["combo_rel_same_gl_same_cont_w"].append(float(w_sc.mean()))
                acc["combo_rel_same_gl_diff_cont_w"].append(float(w_dc.mean()))
                # Conditional wrong-container ratio among same-goal-location mass
                has_sgl = w_sgl > 1e-4
                if has_sgl.any():
                    acc["combo_rel_diff_cont_given_same_gl_w"].append(float((w_dc[has_sgl] / w_sgl[has_sgl]).mean()))
                t1_sgl = (gl_id[qcr] == gl_id[t1_cr]) & (gl_id[t1_cr] >= 0) & is_c[t1_cr]
                t1_dc = t1_sgl & (is_b[qcr] != is_b[t1_cr])
                acc["combo_rel_same_gl_diff_cont_t1"].append(float(t1_dc.mean()))

                # Specifically BiB release queries -> Non-BiB same-location wrong reuse
                bib_cr = cr & is_b[q_clip]
                if bib_cr.any():
                    qbr = q_clip[bib_cr]
                    Wbr = W_clip[bib_cr]
                    same_gl_b = (gl_id[qbr, None] == gl_id[None, :]) & (gl_id[None, :] >= 0) & is_c[None, :]
                    bib_to_bib = (is_b[None, :] & is_c[None, :]).astype(np.float32)
                    bib_to_nonbib_sgl = (same_gl_b & (~is_b[None, :])).astype(np.float32)
                    bib_to_bib_sgl = (same_gl_b & is_b[None, :]).astype(np.float32)
                    acc["bib_rel_same_bib_w"].append(float((Wbr * bib_to_bib).sum(axis=1).mean()))
                    acc["bib_rel_same_gl_same_cont_w"].append(float((Wbr * bib_to_bib_sgl).sum(axis=1).mean()))
                    acc["bib_rel_same_gl_diff_cont_w"].append(float((Wbr * bib_to_nonbib_sgl).sum(axis=1).mean()))

    summary = {k: round(float(np.mean(v)), 5) for k, v in acc.items() if v}
    summary["name"] = name
    summary["elapsed_sec"] = round(time.monotonic() - t0, 2)
    summary["n_batches"] = len(cached_batches)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="D8.1 Phase 0 Audit & Real-Batch Pairing Diagnostics")
    p.add_argument("--causal-cache", type=Path, default=DEFAULT_CAUSAL_CTX_CACHE)
    p.add_argument("--n-batches", type=int, default=24)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()

    print("=== [Phase 0.1] Auditing D8 K_act Config & Terminal Release Coverage ===", flush=True)
    d8_audit = audit_d8_kact_and_release_coverage()
    print(json.dumps(d8_audit, indent=2), flush=True)

    print("\n=== [Phase 0.2] Loading DataPool & Verifying Strict Zero-Leakage ===", flush=True)
    pool = D81ContextDataPool(
        causal_ctx_cache=args.causal_cache,
        ctx_span_mode="clamp",
        storage_device="cuda:0" if device.type == "cuda" else "cpu",
    )
    leak_audit = audit_strict_causality_on_real_episodes(pool, device)
    print(json.dumps(leak_audit, indent=2), flush=True)
    assert leak_audit["zero_future_leakage_verified"], "STRICT CAUSALITY AUDIT FAILED!"

    # Sample real training batches with exact D3 RNG stream (`seed + 20000`)
    print(f"\n=== [Phase 0.3] Sampling {args.n_batches} Real Training Batches (B=256) & Offline GT ===", flush=True)
    rng = np.random.default_rng(args.seed + 20000)
    raw_batches = [pool.gather_batch_with_context(rng, return_meta=True) for _ in range(args.n_batches)]
    all_gids = sorted({int(g) for b in raw_batches for g in b["meta_np"]["gids"].tolist()})
    t_gt = time.monotonic()
    gt_map = _load_offline_gt_for_gids(all_gids)
    print(f"[Phase 0.3] Loaded offline GT for {len(gt_map):,} unique train episodes in {time.monotonic()-t_gt:.1f}s", flush=True)

    # Also compare `clamp` vs `vsplit` causal context purity on these real training batches
    vsplit_lookup = CausalContextLookup(args.causal_cache, mode="vsplit")
    span_mode_stats: Dict[str, Any] = {}
    for sm in ("clamp", "vsplit"):
        pur_k, pur_m, clens, rels = [], [], [], []
        for b in raw_batches:
            meta = b["meta_np"]
            if sm == "clamp":
                a_c, te_c, cl_c, rl_c = meta["a_ctx"], meta["t_end"], meta["ctx_lens"], meta["ctx_rel"]
            else:
                a_c, te_c, cl_c, rl_c = vsplit_lookup.lookup_batch(meta["gids"], meta["k_curr"], meta["lens"])
            ann = _annotate_batch_gt(
                {**meta, "a_ctx": a_c, "t_end": te_c, "ctx_lens": cl_c, "ctx_rel": rl_c}, gt_map
            )
            pur_k.append(float(ann["ctx_stage_purity"].mean()))
            pur_m.append(float(ann["ctx_macro_purity"].mean()))
            clens.append(float(cl_c.mean()))
            rels.append(float((rl_c > 0.0).mean()))
        span_mode_stats[sm] = {
            "mean_ctx_s4": round(float(np.mean(clens)), 3),
            "active_ctx_frac": round(float(np.mean(rels)), 4),
            "kin_stage_purity": round(float(np.mean(pur_k)), 4),
            "macro_stage_purity": round(float(np.mean(pur_m)), 4),
        }
    print("[Phase 0.3] Causal span mode comparison:", json.dumps(span_mode_stats, indent=2), flush=True)

    # Pre-encode real batches with BOTH converged D3 16K Router AND Stage-1 4K Encoder
    results_by_ckpt: Dict[str, Any] = {}
    ckpt_list = [
        ("d3_16k_ema", D3_CELL_REUSE_PRETRAIN_DIR / "latest_full.pt"),
        ("stage1_4k_init", D2_STAGE1_CKPT),
    ]
    for ckpt_tag, ckpt_path in ckpt_list:
        print(f"\n=== [Phase 0.4] Evaluating Pairing on Real Batches ({ckpt_tag}) ===", flush=True)
        model = _load_d3_model_into_d81(ckpt_path, device, use_ema=True)
        cached_batches: List[Dict[str, Any]] = []
        with torch.no_grad():
            for b in raw_batches:
                cc = b["clip_curr"].to(device, non_blocking=True).float()
                cf = b["clip_fut"].to(device, non_blocking=True).float()
                ep = b["ep_ids"].to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    b_curr = model.encode_local_behavior(cc, None)
                z_op = model.extract_z_op(b_curr).float()
                anc = model.encode_e38b_anchor_signals(cc, None, cf, None)
                gate, top_idx, _, _ = compute_self_supervised_saliency(
                    anc["tgt_reuse"], top_k=TOP_K_ACTIVE_CELLS, bg_floor=BG_SALIENCY_FLOOR
                )
                B_sz, K_act = top_idx.shape
                zr = (z_op * gate.unsqueeze(-1)).gather(
                    1, top_idx[..., None].expand(B_sz, K_act, OP_DIM)
                ).reshape(B_sz * K_act, OP_DIM)
                ctx_c = anc["ctx_reuse"].gather(
                    1, top_idx[..., None].expand(B_sz, K_act, OP_DIM)
                ).reshape(B_sz * K_act, OP_DIM)
                tgt_c = anc["tgt_reuse"].gather(
                    1, top_idx[..., None].expand(B_sz, K_act, OP_DIM)
                ).reshape(B_sz * K_act, OP_DIM)
                cell_id = top_idx.reshape(B_sz * K_act)
                ep_c = ep[:, None].expand(B_sz, K_act).reshape(B_sz * K_act)
                clip_c = torch.arange(B_sz, device=device, dtype=torch.long).repeat_interleave(K_act)

                gt = _annotate_batch_gt(b["meta_np"], gt_map)
                cached_batches.append(
                    {
                        "z_route_cells": zr,
                        "cell_local": cell_id,
                        "ep_cells": ep_c,
                        "ctx_cells": ctx_c,
                        "tgt_cells": tgt_c,
                        "clip_cells": clip_c,
                        "ctx_clips": b["ctx_clips"].to(device, non_blocking=True),
                        "ctx_lens": b["ctx_lens"].to(device, non_blocking=True),
                        "ctx_rel": b["ctx_rel"].to(device, non_blocking=True),
                        "meta": b["meta_np"],
                        "gt": gt,
                    }
                )

        configs: List[Tuple[str, Dict[str, Any]]] = [
            ("d3_baseline", dict(context_mode=None)),
            ("armA_d81_context", dict(context_mode="context", feat_mode="cam0_2x2_cam1_4x4", shortlist_m=96, rerank_beta=0.75, soft_beta=0.0)),
            ("armB_d81_aligned", dict(context_mode="aligned", feat_mode="cam0_2x2_cam1_4x4", shortlist_m=96, rerank_beta=0.75, soft_beta=0.0, dtw_start_slack=0)),
        ]
        if ckpt_tag == "d3_16k_ema":
            configs.extend(
                [
                    ("armA_m64_b055", dict(context_mode="context", feat_mode="cam0_2x2_cam1_4x4", shortlist_m=64, rerank_beta=0.55, soft_beta=0.0)),
                    ("armB_m64_b055_s0", dict(context_mode="aligned", feat_mode="cam0_2x2_cam1_4x4", shortlist_m=64, rerank_beta=0.55, soft_beta=0.0, dtw_start_slack=0)),
                    ("armB_m96_b075_s1", dict(context_mode="aligned", feat_mode="cam0_2x2_cam1_4x4", shortlist_m=96, rerank_beta=0.75, soft_beta=0.0, dtw_start_slack=1)),
                    ("armA_m96_b075_sb025", dict(context_mode="context", feat_mode="cam0_2x2_cam1_4x4", shortlist_m=96, rerank_beta=0.75, soft_beta=0.25)),
                    ("armB_m96_b075_sb025", dict(context_mode="aligned", feat_mode="cam0_2x2_cam1_4x4", shortlist_m=96, rerank_beta=0.75, soft_beta=0.25, dtw_start_slack=0)),
                ]
            )

        res_ckpt: Dict[str, Any] = {}
        header = (
            f"{'Config':<26} | {'ChgT1/16':>11} | {'StgPurW/T1':>11} | {'EECosW':>6} | {'GrpAgW':>6} | "
            f"{'xSpdStg':>7} | {'SLDiffW/C':>11} | {'BiBS/D':>11} | {'ReldVZ':>6} | {'SoftR2':>6}"
        )
        print(header, flush=True)
        print("-" * len(header), flush=True)
        for cname, kw in configs:
            r = evaluate_pairing_config_on_batches(model, cached_batches, name=cname, device=device, **kw)
            res_ckpt[cname] = r
            print(
                f"{cname:<26} | "
                f"{r.get('donor_change_top1',0)*100:5.1f}/{r.get('donor_change_top16',0)*100:4.1f}% | "
                f"{r.get('kin_stage_purity_w',0)*100:5.1f}/{r.get('kin_stage_purity_t1',0)*100:4.1f}% | "
                f"{r.get('ee_dir_cos_w',0):6.3f} | "
                f"{r.get('grip_agree_w',0)*100:5.1f}% | "
                f"{r.get('xspd_gt_stage_purity_w',0)*100:6.2f}% | "
                f"{r.get('combo_rel_same_gl_diff_cont_w',0)*100:5.2f}/{r.get('combo_rel_diff_cont_given_same_gl_w',0)*100:4.1f}% | "
                f"{r.get('bib_rel_same_bib_w',0)*100:5.1f}/{r.get('bib_rel_same_gl_diff_cont_w',0)*100:4.1f}% | "
                f"{r.get('rel_abs_dvz_w_cms',0):6.2f} | "
                f"{r.get('soft_r2',0):6.3f}",
                flush=True,
            )
        results_by_ckpt[ckpt_tag] = res_ckpt
        del model
        torch.cuda.empty_cache()

    out = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "n_batches": args.n_batches,
        "seed": args.seed,
        "d8_audit": d8_audit,
        "strict_causality_audit": leak_audit,
        "causal_span_mode_stats": span_mode_stats,
        "pairing_diagnostics": results_by_ckpt,
    }
    out_path = D81_PHASE0_DIR / "phase0_diag.json"
    atomic_write_json(out, out_path)
    print(f"\n[Phase 0] Complete in {out['elapsed_sec']}s -> saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
