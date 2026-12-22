#!/usr/bin/env python3
"""D7 Phase 0.1: Real Pretraining Batch Candidate Coverage & Frozen D3 Router Audit.

Reproduces the EXACT `D2P4x4DataPool(sampling="random")` training batches
(`Chain 176 + Combo 80 = 256`, `seed=42+20000`) and audits candidate coverage for:
  - SameTask_CrossEp
  - SameSrc (SS) & SS_DG (same source, diff exact goal)
  - SameGoalExact (SG_exact) & DS_SG (diff source, same exact goal)
  - CrossLoc_SameContainer (same container class across different goal locations, e.g. BiB @ loc1 vs loc2)
  - SameLoc_DiffContainer (same spatial goal location, different container, e.g. BiB vs Non-BiB @ same loc!)
  - CrossLoc_SamePrecGroup (same precision group across different locations)
both across ALL stages and restricted to SAME kinematic macro stage (`approach/grasp/carry/release/retreat`),
broken down by All Combo / BiB / Non-BiB and by macro stage.

Also runs frozen `D3-CellReuse` 16K EMA Router on real pretraining batches (`--router-batches 32`)
to audit what donor categories actually receive Top-1 / Top-16 weight during real `B=256` training.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    CHAIN_CLIPS_PER_BATCH,
    CHUNK_FRAMES_S4,
    COMBO_CLIPS_PER_BATCH,
    CTX_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    OP_DIM,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d2.data import _sample_s4_triplets
from exp_d.d3 import BG_SALIENCY_FLOOR, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import compute_self_supervised_saliency
from exp_d.d4_4.stage_audit import classify_kinematic_stage_and_grip
from exp_d.d6.phase0_grad_audit import MACRO_STAGE_NAMES, stage7_to_macro
from exp_d.d6_3 import parse_combination_task
from exp_d.d6_3.model_loader import load_model_ema
from exp_d.d7 import D7_PHASE0_DIR, ensure_dirs


# Exact 1-to-1 mapping verified on all 174 Combination tasks
_GOAL_LOC_CONTAINER_NON_BIB: Dict[str, Tuple[str, str]] = {
    "between_the_plate_and_the_ramekin": ("table_region", "low_precision_table_region"),
    "next_to_the_cookie_box": ("table_region", "low_precision_table_region"),
    "next_to_the_plate": ("table_region", "low_precision_table_region"),
    "next_to_the_ramekin": ("table_region", "low_precision_table_region"),
    "table_center": ("table_region", "low_precision_table_region"),
    "on_the_cookie_box": ("cookies_1", "med_precision_small_obj"),
    "on_the_ramekin": ("glazed_rim_porcelain_ramekin_1", "med_precision_small_obj"),
    "on_the_plate": ("plate_1", "med_precision_fixture"),
    "on_the_stove": ("flat_stove_1_cook_region", "med_precision_fixture"),
    "on_the_wooden_cabinet": ("wooden_cabinet_1_top_side", "med_precision_fixture"),
}


def _parse_combo_train_task(task: str) -> Dict[str, Any]:
    pt = parse_combination_task(task, {})
    if pt["is_bib"]:
        c_class = "black_bowl"
        p_grp = "high_precision_bib"
    else:
        c_class, p_grp = _GOAL_LOC_CONTAINER_NON_BIB[pt["goal_loc"]]
    pt["container_class"] = c_class
    pt["goal_precision_group"] = p_grp
    return pt


def _compute_episode_s4_macro_stages(bm: str, gids: List[int], s4_lens: np.ndarray) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """Compute per-s4-frame macro stage (0..4) for every train episode.

    Uses exact kinematic stage (`actions_10d_strict`, `closed_sign=+1`) for S5 labeled episodes,
    and calibrated normalized-progress phase for unlabeled 95% episodes (whose actions are NaN in
    `actions_10d_strict`). Also validates progress-phase accuracy against S5 kinematic stages.
    """
    bm_meta = load_benchmark_metadata_and_actions(bm)
    ep_base = int(bm_meta["ep_id_base"])
    acts = bm_meta["actions_10d_strict"]
    offs = bm_meta["act_offsets"]
    raw_lens = bm_meta["ep_lengths"]

    # Calibrated from Combination S5+Val GT (`combo_fine_gt_aug.pkl`):
    # approach [0,0.34), grasp [0.34,0.45), carry [0.45,0.82), release [0.82,0.92), retreat [0.92,1.0]
    def _phase_stage(s4_ln: int) -> np.ndarray:
        frac = (np.arange(s4_ln, dtype=np.float64) + 2.0) / max(float(s4_ln), 1.0)
        st = np.zeros(s4_ln, dtype=np.int8)
        st[(frac >= 0.34) & (frac < 0.45)] = 1
        st[(frac >= 0.45) & (frac < 0.82)] = 2
        st[(frac >= 0.82) & (frac < 0.92)] = 3
        st[frac >= 0.92] = 4
        return st

    stages_per_ep: List[np.ndarray] = []
    n_exact, n_phase = 0, 0
    agree_exact, agree_tol1, agree_total = 0, 0, 0
    for gid, s4_ln in zip(gids, s4_lens.tolist()):
        ei = int(gid) - ep_base
        ao, al = int(offs[ei]), int(raw_lens[ei])
        a_ep = acts[ao : ao + al]
        st_ph = _phase_stage(s4_ln)
        if not np.isnan(a_ep).any():
            starts = np.arange(s4_ln, dtype=np.int64) * TEMPORAL_STRIDE_S4
            f_idx = np.minimum(starts[:, None] + np.arange(16, dtype=np.int64)[None, :], al - 1)
            a_win = a_ep[f_idx]
            _, _, _, ms7 = classify_kinematic_stage_and_grip(a_win[:, :, :3], a_win[:, :, 9], closed_sign=+1)
            st_kin = stage7_to_macro(ms7).astype(np.int8)
            stages_per_ep.append(st_kin)
            n_exact += 1
            agree_exact += int((st_kin == st_ph).sum())
            agree_tol1 += int((np.abs(st_kin - st_ph) <= 1).sum())
            agree_total += len(st_kin)
        else:
            stages_per_ep.append(st_ph)
            n_phase += 1
    info = {
        "n_exact_kin_eps": n_exact,
        "n_phase_proxy_eps": n_phase,
        "phase_vs_kin_exact_acc_pct": round(100.0 * agree_exact / max(agree_total, 1), 2),
        "phase_vs_kin_tol1_acc_pct": round(100.0 * agree_tol1 / max(agree_total, 1), 2),
    }
    return stages_per_ep, info


def _summarize_counts(cnts: np.ndarray, denoms: np.ndarray) -> Dict[str, float]:
    if len(cnts) == 0:
        return {"n": 0}
    c = cnts.astype(np.float64)
    d = np.maximum(denoms.astype(np.float64), 1.0)
    return {
        "n_queries": int(len(c)),
        "cov_ge1_pct": round(100.0 * float((c >= 1).mean()), 2),
        "cov_ge2_pct": round(100.0 * float((c >= 2).mean()), 2),
        "mean_cands": round(float(c.mean()), 3),
        "p10": round(float(np.percentile(c, 10)), 1),
        "p50": round(float(np.percentile(c, 50)), 1),
        "p90": round(float(np.percentile(c, 90)), 1),
        "prior_pct": round(100.0 * float((c / d).mean()), 3),
    }


def _audit_real_batches(n_batches: int, seed: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    t0 = time.monotonic()
    bm_data: Dict[str, Dict[str, Any]] = {}
    for bm in ("chain", "combination"):
        idx = P4x4ShardIndex(
            p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR,
            s4_cache_dir=DINOV2_S4_CACHE_DIR,
            benchmark=bm,
        )
        train_recs = {
            gid: rec
            for gid, rec in idx.records_by_gid.items()
            if rec["split"] == "train" and int(rec["length"]) >= CHUNK_FRAMES_S4 + 1
        }
        gids = sorted(train_recs.keys())
        lens = np.array([int(train_recs[g]["length"]) for g in gids], dtype=np.int64)
        tasks = [str(train_recs[g]["task"]) for g in gids]
        uniq_tasks = sorted(set(tasks))
        t2id = {t: i for i, t in enumerate(uniq_tasks)}
        tids = np.array([t2id[t] for t in tasks], dtype=np.int64)
        stages_list, stage_info = _compute_episode_s4_macro_stages(bm, gids, lens)

        meta: Dict[str, Any] = {
            "gids": np.array(gids, dtype=np.int64),
            "lens": lens,
            "tasks": tasks,
            "tids": tids,
            "recs": [train_recs[g] for g in gids],
            "stages": stages_list,
            "stage_info": stage_info,
        }
        if bm == "combination":
            parsed = [_parse_combo_train_task(t) for t in tasks]
            def _encode(key: str) -> Tuple[np.ndarray, List[str]]:
                vals = sorted(set(p[key] for p in parsed))
                v2i = {v: i for i, v in enumerate(vals)}
                return np.array([v2i[p[key]] for p in parsed], dtype=np.int64), vals
            meta["src_id"], meta["src_vocab"] = _encode("src_loc")
            meta["gex_id"], meta["gex_vocab"] = _encode("goal_exact")
            meta["gloc_id"], meta["gloc_vocab"] = _encode("goal_loc")
            meta["ccls_id"], meta["ccls_vocab"] = _encode("container_class")
            meta["pgrp_id"], meta["pgrp_vocab"] = _encode("goal_precision_group")
            meta["is_bib"] = np.array([bool(p["is_bib"]) for p in parsed], dtype=bool)
        else:
            # Parse coarse Chain verb (first word after '/')
            verbs = [t.split("/")[-1].split("_")[0] for t in tasks]
            v_uniq = sorted(set(verbs))
            v2i = {v: i for i, v in enumerate(v_uniq)}
            meta["verb_id"] = np.array([v2i[v] for v in verbs], dtype=np.int64)
        bm_data[bm] = meta

    print(
        f"[Phase0.1] Loaded train metadata & kinematic stages in {time.monotonic()-t0:.1f}s "
        f"(Combo={len(bm_data['combination']['gids'])} eps, BiB={int(bm_data['combination']['is_bib'].sum())}; "
        f"Chain={len(bm_data['chain']['gids'])} eps)",
        flush=True,
    )

    # Exact D2P4x4DataPool random sampling RNG (`seed + 20000`)
    rng = np.random.default_rng(seed + 20000)

    cat_names = (
        "same_task",
        "same_src",
        "ss_dg",
        "same_goal_exact",
        "ds_sg",
        "cross_loc_same_container",
        "same_loc_diff_container",
        "same_goal_loc_any",
        "cross_loc_same_prec",
    )
    # Accumulate per-query counts for Combo queries (80 * n_batches total)
    acc_all_stage = {k: [] for k in cat_names}
    acc_same_stage = {k: [] for k in cat_names}
    acc_denom_all_combo: List[np.ndarray] = []
    acc_denom_same_combo: List[np.ndarray] = []
    acc_q_bib: List[np.ndarray] = []
    acc_q_stage: List[np.ndarray] = []

    # Chain summary
    ch_st_all, ch_st_same, ch_verb_same = [], [], []

    # Save first 32 batches specs for frozen D3 Router audit
    saved_batches: List[Dict[str, Any]] = []

    ch_m = bm_data["chain"]
    co_m = bm_data["combination"]

    for bi in range(n_batches):
        sel_ch = rng.choice(len(ch_m["gids"]), size=CHAIN_CLIPS_PER_BATCH, replace=False)
        sel_co = rng.choice(len(co_m["gids"]), size=COMBO_CLIPS_PER_BATCH, replace=False)

        lens = np.concatenate([ch_m["lens"][sel_ch], co_m["lens"][sel_co]], axis=0)
        gids = np.concatenate([ch_m["gids"][sel_ch], co_m["gids"][sel_co]], axis=0)
        is_co = np.concatenate(
            [np.zeros(CHAIN_CLIPS_PER_BATCH, dtype=bool), np.ones(COMBO_CLIPS_PER_BATCH, dtype=bool)], axis=0
        )
        local_idx = np.concatenate([sel_ch, sel_co], axis=0)

        perm = rng.permutation(len(lens))
        lens = lens[perm]
        gids = gids[perm]
        is_co = is_co[perm]
        local_idx = local_idx[perm]
        kc, kf, kn = _sample_s4_triplets(lens, rng)

        # Lookup macro stage for each sampled clip
        st_b = np.empty(len(lens), dtype=np.int8)
        for i in range(len(lens)):
            src_m = co_m if is_co[i] else ch_m
            st_b[i] = src_m["stages"][int(local_idx[i])][int(kc[i])]

        if bi < 40:
            saved_batches.append(
                {
                    "is_co": is_co.copy(),
                    "local_idx": local_idx.copy(),
                    "gids": gids.copy(),
                    "kc": kc.copy(),
                    "kf": kf.copy(),
                    "stage": st_b.copy(),
                }
            )

        # Audit Combination 80 clips inside the batch (excluding self episode)
        co_pos = np.where(is_co)[0]
        li_co = local_idx[co_pos]
        gid_co = gids[co_pos]
        st_co = st_b[co_pos]
        tid_co = co_m["tids"][li_co]
        src_co = co_m["src_id"][li_co]
        gex_co = co_m["gex_id"][li_co]
        gloc_co = co_m["gloc_id"][li_co]
        ccls_co = co_m["ccls_id"][li_co]
        pgrp_co = co_m["pgrp_id"][li_co]
        bib_co = co_m["is_bib"][li_co]

        valid = gid_co[:, None] != gid_co[None, :]  # (80, 80)
        same_st = valid & (st_co[:, None] == st_co[None, :])

        m_stask = tid_co[:, None] == tid_co[None, :]
        m_ss = src_co[:, None] == src_co[None, :]
        m_gex = gex_co[:, None] == gex_co[None, :]
        m_gloc = gloc_co[:, None] == gloc_co[None, :]
        m_ccls = ccls_co[:, None] == ccls_co[None, :]
        m_pgrp = pgrp_co[:, None] == pgrp_co[None, :]

        mats = {
            "same_task": m_stask,
            "same_src": m_ss,
            "ss_dg": m_ss & (~m_gex),
            "same_goal_exact": m_gex,
            "ds_sg": (~m_ss) & m_gex,
            "cross_loc_same_container": (~m_gloc) & m_ccls,
            "same_loc_diff_container": m_gloc & (~m_ccls),
            "same_goal_loc_any": m_gloc,
            "cross_loc_same_prec": (~m_gloc) & m_pgrp,
        }
        for k, mat in mats.items():
            acc_all_stage[k].append((valid & mat).sum(axis=1))
            acc_same_stage[k].append((same_st & mat).sum(axis=1))
        acc_denom_all_combo.append(valid.sum(axis=1))
        acc_denom_same_combo.append(same_st.sum(axis=1))
        acc_q_bib.append(bib_co)
        acc_q_stage.append(st_co)

        # Chain 176 clips
        ch_pos = np.where(~is_co)[0]
        li_ch = local_idx[ch_pos]
        gid_ch = gids[ch_pos]
        st_ch = st_b[ch_pos]
        tid_ch = ch_m["tids"][li_ch]
        vb_ch = ch_m["verb_id"][li_ch]
        v_ch = gid_ch[:, None] != gid_ch[None, :]
        ss_ch = v_ch & (st_ch[:, None] == st_ch[None, :])
        ch_st_all.append((v_ch & (tid_ch[:, None] == tid_ch[None, :])).sum(axis=1))
        ch_st_same.append((ss_ch & (tid_ch[:, None] == tid_ch[None, :])).sum(axis=1))
        ch_verb_same.append((ss_ch & (vb_ch[:, None] == vb_ch[None, :])).sum(axis=1))

    q_bib = np.concatenate(acc_q_bib)
    q_stage = np.concatenate(acc_q_stage)
    d_all = np.concatenate(acc_denom_all_combo)
    d_same = np.concatenate(acc_denom_same_combo)
    # Note: full batch has 255 cross-episode candidates (176 Chain + 79 Combo); we report Combo-pool prior & full-255 prior
    d_full = np.full_like(d_all, 255)

    slices = {
        "combo_all": np.ones(len(q_bib), dtype=bool),
        "combo_bib": q_bib,
        "combo_non_bib": ~q_bib,
        "combo_grasp": q_stage == 1,
        "combo_carry": q_stage == 2,
        "combo_release": q_stage == 3,
        "combo_bib_release": q_bib & (q_stage == 3),
        "combo_non_bib_release": (~q_bib) & (q_stage == 3),
    }

    report: Dict[str, Any] = {
        "n_batches": int(n_batches),
        "batch_size": 256,
        "chain_per_batch": CHAIN_CLIPS_PER_BATCH,
        "combo_per_batch": COMBO_CLIPS_PER_BATCH,
        "train_pool": {
            "combo_eps": int(len(co_m["gids"])),
            "combo_tasks": int(len(set(co_m["tasks"]))),
            "combo_bib_eps": int(co_m["is_bib"].sum()),
            "combo_bib_frac_pct": round(100.0 * float(co_m["is_bib"].mean()), 2),
            "combo_non_bib_eps": int((~co_m["is_bib"]).sum()),
            "chain_eps": int(len(ch_m["gids"])),
            "chain_tasks": int(len(set(ch_m["tasks"]))),
            "stage_annotation_info": {
                "combination": co_m["stage_info"],
                "chain": ch_m["stage_info"],
            },
        },
        "combo_all_stage_within_batch": {},
        "combo_same_stage_within_batch": {},
        "chain_within_batch": {
            "same_task_all_stage": _summarize_counts(np.concatenate(ch_st_all), np.full(len(q_bib) // 80 * 176, 175)),
            "same_task_same_stage": _summarize_counts(np.concatenate(ch_st_same), np.full(len(q_bib) // 80 * 176, 175)),
            "same_verb_same_stage": _summarize_counts(np.concatenate(ch_verb_same), np.full(len(q_bib) // 80 * 176, 175)),
        },
    }

    for sname, smask in slices.items():
        r_all, r_same = {}, {}
        for k in cat_names:
            c_all = np.concatenate(acc_all_stage[k])[smask]
            c_same = np.concatenate(acc_same_stage[k])[smask]
            r_all[k] = _summarize_counts(c_all, d_all[smask])
            r_all[k]["full255_prior_pct"] = round(100.0 * float((c_all / 255.0).mean()), 3)
            r_same[k] = _summarize_counts(c_same, d_same[smask])
        # Key ratios: SameLoc_DiffContainer vs SameGoalExact and vs CrossLoc_SameContainer
        c_gex_a = np.concatenate(acc_all_stage["same_goal_exact"])[smask].mean()
        c_clsc_a = np.concatenate(acc_all_stage["cross_loc_same_container"])[smask].mean()
        c_sldc_a = np.concatenate(acc_all_stage["same_loc_diff_container"])[smask].mean()
        r_all["ratio_sameLocDiffCont_to_exactGoal"] = round(float(c_sldc_a / max(c_gex_a, 1e-6)), 3)
        r_all["ratio_crossLocSameCont_to_exactGoal"] = round(float(c_clsc_a / max(c_gex_a, 1e-6)), 3)

        c_gex_s = np.concatenate(acc_same_stage["same_goal_exact"])[smask].mean()
        c_clsc_s = np.concatenate(acc_same_stage["cross_loc_same_container"])[smask].mean()
        c_sldc_s = np.concatenate(acc_same_stage["same_loc_diff_container"])[smask].mean()
        r_same["ratio_sameLocDiffCont_to_exactGoal"] = round(float(c_sldc_s / max(c_gex_s, 1e-6)), 3)
        r_same["ratio_crossLocSameCont_to_exactGoal"] = round(float(c_clsc_s / max(c_gex_s, 1e-6)), 3)

        report["combo_all_stage_within_batch"][sname] = r_all
        report["combo_same_stage_within_batch"][sname] = r_same

    return report, {"bm_data": bm_data, "saved_batches": saved_batches}


@torch.inference_mode()
def _audit_frozen_d3_router_on_real_batches(
    ctx: Dict[str, Any],
    n_router_batches: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Run frozen `D3-CellReuse` 16K EMA Router on real `B=256` training batches."""
    t0 = time.monotonic()
    bm_data = ctx["bm_data"]
    batches = ctx["saved_batches"][:n_router_batches]
    co_m = bm_data["combination"]
    ch_m = bm_data["chain"]

    # Load frozen D3-CellReuse EMA model
    model = load_model_ema("d3_cell_reuse", device=device)
    assert model is not None
    model.eval()

    mm_cache: Dict[str, np.ndarray] = {}

    def _get_clip(rec: Dict[str, Any], start_k: int) -> np.ndarray:
        pf = rec["patches_file"]
        if pf not in mm_cache:
            mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
        off, ln = int(rec["offset"]), int(rec["length"])
        idx = np.minimum(start_k + np.arange(CHUNK_FRAMES_S4, dtype=np.int64), ln - 1)
        return np.array(mm_cache[pf][off + idx], dtype=np.float16, copy=True)

    # Accumulate per Combo query clip (80 per batch) routing weights across 256-clip batch
    rows_w: Dict[str, List[np.ndarray]] = defaultdict(list)
    rows_q_bib: List[np.ndarray] = []
    rows_q_stage: List[np.ndarray] = []

    for bi, b in enumerate(batches):
        B = 256
        cc = np.empty((B, CHUNK_FRAMES_S4, 2, 16, 768), dtype=np.float16)
        cf = np.empty((B, CHUNK_FRAMES_S4, 2, 16, 768), dtype=np.float16)
        for i in range(B):
            rec = (co_m if b["is_co"][i] else ch_m)["recs"][int(b["local_idx"][i])]
            cc[i] = _get_clip(rec, int(b["kc"][i]))
            cf[i] = _get_clip(rec, int(b["kf"][i]))

        cc_t = torch.from_numpy(cc).to(device=device, dtype=torch.float32)
        cf_t = torch.from_numpy(cf).to(device=device, dtype=torch.float32)
        ep_t = torch.from_numpy(b["gids"]).to(device=device, dtype=torch.long)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            b_raw = model.encode_local_behavior(cc_t, None)
        anc = model.encode_e38b_anchor_signals(cc_t, None, cf_t, None)
        tgt_local = anc["tgt_reuse"]
        gate, top_idx, _, _ = compute_self_supervised_saliency(
            tgt_local, top_k=TOP_K_ACTIVE_CELLS, bg_floor=BG_SALIENCY_FLOOR
        )
        z_op = b_raw[:, :, CTX_DIM:].float() * gate.unsqueeze(-1)
        K_act = top_idx.shape[1]
        z_cells = z_op.gather(1, top_idx[..., None].expand(B, K_act, OP_DIM)).reshape(B * K_act, OP_DIM)
        cell_id = top_idx.reshape(B * K_act)
        ep_cells = ep_t[:, None].expand(B, K_act).reshape(B * K_act)

        W_cell, _, _, _, top1_cell = model.reuse_module.compute_relation_weights(
            z_cells, z_cells, cell_id, cell_id, ep_cells, ep_cells
        )
        # Aggregate active-cell routing matrix (B*8, B*8) -> clip-level weight matrix W_clip (B, B)
        W_clip = W_cell.reshape(B, K_act, B, K_act).sum(dim=(1, 3)) / float(K_act)  # rows sum to 1
        W_np = W_clip.cpu().numpy()

        is_co = b["is_co"]
        co_pos = np.where(is_co)[0]
        li_all = b["local_idx"]
        st_all = b["stage"]

        # Donor attributes over all 256 clips (-1 for Chain clips)
        d_is_co = is_co
        d_tid = np.full(B, -1, dtype=np.int64)
        d_src = np.full(B, -1, dtype=np.int64)
        d_gex = np.full(B, -1, dtype=np.int64)
        d_gloc = np.full(B, -1, dtype=np.int64)
        d_ccls = np.full(B, -1, dtype=np.int64)
        d_bib = np.zeros(B, dtype=bool)
        d_tid[co_pos] = co_m["tids"][li_all[co_pos]]
        d_src[co_pos] = co_m["src_id"][li_all[co_pos]]
        d_gex[co_pos] = co_m["gex_id"][li_all[co_pos]]
        d_gloc[co_pos] = co_m["gloc_id"][li_all[co_pos]]
        d_ccls[co_pos] = co_m["ccls_id"][li_all[co_pos]]
        d_bib[co_pos] = co_m["is_bib"][li_all[co_pos]]

        W_co = W_np[co_pos]  # (80, 256)
        q_tid = d_tid[co_pos][:, None]
        q_src = d_src[co_pos][:, None]
        q_gex = d_gex[co_pos][:, None]
        q_gloc = d_gloc[co_pos][:, None]
        q_ccls = d_ccls[co_pos][:, None]
        q_st = st_all[co_pos][:, None]

        m_co = d_is_co[None, :]
        rows_w["w_combo_donor"].append((W_co * m_co).sum(axis=1))
        rows_w["w_chain_donor"].append((W_co * (~m_co)).sum(axis=1))
        rows_w["w_same_stage_any"].append((W_co * (q_st == st_all[None, :])).sum(axis=1))
        rows_w["w_same_task"].append((W_co * (m_co & (q_tid == d_tid[None, :]))).sum(axis=1))
        rows_w["w_same_src"].append((W_co * (m_co & (q_src == d_src[None, :]))).sum(axis=1))
        rows_w["w_same_goal_exact"].append((W_co * (m_co & (q_gex == d_gex[None, :]))).sum(axis=1))
        rows_w["w_cross_loc_same_cont"].append(
            (W_co * (m_co & (q_gloc != d_gloc[None, :]) & (q_ccls == d_ccls[None, :]))).sum(axis=1)
        )
        rows_w["w_same_loc_diff_cont"].append(
            (W_co * (m_co & (q_gloc == d_gloc[None, :]) & (q_ccls != d_ccls[None, :]))).sum(axis=1)
        )
        rows_q_bib.append(d_bib[co_pos])
        rows_q_stage.append(st_all[co_pos])

    mm_cache.clear()
    del model
    torch.cuda.empty_cache()

    q_bib = np.concatenate(rows_q_bib)
    q_st = np.concatenate(rows_q_stage)
    slices = {
        "combo_all": np.ones(len(q_bib), dtype=bool),
        "combo_bib": q_bib,
        "combo_non_bib": ~q_bib,
        "combo_grasp": q_st == 1,
        "combo_release": q_st == 3,
        "combo_bib_release": q_bib & (q_st == 3),
        "combo_non_bib_release": (~q_bib) & (q_st == 3),
    }
    out: Dict[str, Any] = {"n_router_batches": int(n_router_batches), "elapsed_sec": round(time.monotonic() - t0, 1)}
    for sname, sm in slices.items():
        if not sm.any():
            continue
        out[sname] = {
            "n_queries": int(sm.sum()),
            **{k: round(100.0 * float(np.concatenate(v)[sm].mean()), 2) for k, v in rows_w.items()},
        }
    return out


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D7 Phase 0.1 Pretraining Batch Coverage Audit")
    p.add_argument("--n-batches", type=int, default=2000)
    p.add_argument("--router-batches", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    report, ctx = _audit_real_batches(args.n_batches, args.seed)
    if args.router_batches > 0:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        report["frozen_d3_router_in_batch"] = _audit_frozen_d3_router_on_real_batches(
            ctx, args.router_batches, device
        )

    out_path = D7_PHASE0_DIR / "phase0_batch_audit.json"
    atomic_write_json(report, out_path)
    print(f"[Phase0.1] Saved -> {out_path}", flush=True)

    # Concise console summary
    print("\n=== Real Pretraining Batch Candidate Coverage (Combo 80 + Chain 176 = 256) ===")
    for regime in ("combo_all_stage_within_batch", "combo_same_stage_within_batch"):
        print(f"\n-- {regime} --")
        for sl in ("combo_all", "combo_bib", "combo_non_bib", "combo_grasp", "combo_release", "combo_bib_release"):
            d = report[regime][sl]
            print(
                f"  {sl:20s}: "
                f"SS={d['same_src']['cov_ge1_pct']:5.1f}%({d['same_src']['mean_cands']:4.2f}) | "
                f"SG_ex={d['same_goal_exact']['cov_ge1_pct']:5.1f}%({d['same_goal_exact']['mean_cands']:4.2f}) | "
                f"xLocSameC={d['cross_loc_same_container']['cov_ge1_pct']:5.1f}%({d['cross_loc_same_container']['mean_cands']:4.2f}) | "
                f"sameLocDiffC={d['same_loc_diff_container']['cov_ge1_pct']:5.1f}%({d['same_loc_diff_container']['mean_cands']:4.2f}) | "
                f"ratio(SLDC/SGex)={d['ratio_sameLocDiffCont_to_exactGoal']:.2f}x"
            )

    if "frozen_d3_router_in_batch" in report:
        print("\n-- Frozen D3-CellReuse Router Actual Weight (%) in Real B=256 Batches --")
        rt = report["frozen_d3_router_in_batch"]
        for sl in ("combo_all", "combo_bib", "combo_non_bib", "combo_grasp", "combo_release", "combo_bib_release"):
            if sl not in rt:
                continue
            r = rt[sl]
            print(
                f"  {sl:20s}: Combo={r['w_combo_donor']:5.1f}% SameSt={r['w_same_stage_any']:5.1f}% "
                f"SS={r['w_same_src']:5.1f}% SG_ex={r['w_same_goal_exact']:5.1f}% "
                f"xLocSameC={r['w_cross_loc_same_cont']:5.1f}% sameLocDiffC={r['w_same_loc_diff_cont']:5.1f}%"
            )


if __name__ == "__main__":
    main()
