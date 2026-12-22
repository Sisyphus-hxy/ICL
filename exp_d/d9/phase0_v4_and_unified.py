#!/usr/bin/env python3
"""D9 Phase 0.2: Exact Goal Chain Same-BG Execution-Stage Verification (V4) & Unified Visual Target Selection (VAL ONLY).

Fixes V4 by using actual kinematic execution stages (`manip_stage` = approach/grasp/carry/release
with `fixed_sign`, from `extract_chain_val_kinematics`, strictly Goal Chain Val 500 eps, ZERO test eps)
for BOTH:
  - `SameEp`: same episode (exact identical background), different chunk, SameStage vs DiffStage
  - `SameLayout`: same layout (shared background, different episode), SameStage vs DiffStage

Compares all candidate unified visual targets (each strictly a SINGLE shared 4-subframe Predictor,
ZERO auxiliary heads, query strictly frame-0 static context):
  1. `tgt_reuse_d3_native`      : Frozen D3 native predictor on post-block `tgt_reuse` (T=1)
  2. `dino_dyn_curr4f`          : Current-block 4f DINO dynamic change (`[curr_1,curr_2,curr_3,fut_0]` - `curr_0` + adj diff)
  3. `dino_dyn_fut4f`           : Post-block 4f DINO dynamic change (`clip_fut` - `curr_0` + adj diff)
  4. `rel3x3_ssm_ref_curr4f`    : Current-block 4f `rel3x3_ssm_ref` (`8D` + adj diff)
  5. `rel3x3_ssm_ref_fut4f`     : Post-block 4f `rel3x3_ssm_ref` (`8D` + adj diff)
  6. `unified_dino_ssm_curr4f`  : Unified single-head current-block 4f target: 0.5 * L_dino_dyn + 0.5 * L_rel3x3_ssm
  7. `unified_curr_plus_fut`    : Unified single-head `[curr_1..curr_3, fut_0]` + post-block `tgt_reuse` check (diagnostic contrast)
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d2.eval_repr import extract_chain_val_kinematics
from exp_d.d3 import BG_SALIENCY_FLOOR, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import compute_self_supervised_saliency
from exp_d.d4_4.stage_audit import fix_libero_kinematics
from exp_d.d6.eval_offline import _load_full_model_ema as load_d3_full_ema

from exp_d.d9 import (
    D3_CELL_REUSE_FULL_CKPT,
    D9_PHASE0_DIR,
    DEFAULT_SEED,
    ensure_dirs,
)
from exp_d.d9.phase0_diag import (
    Phase0Shared4FrameProbe,
    _auc_and_d,
    _compute_fg_pooled_zop,
    _paired_query_contrast,
    analyze_four_verifications,
    build_combo_val_release_pairs,
    eval_native_d3_tgt_reuse,
    extract_dino_dyn_4f,
    extract_rel3x3_ssm_4f,
    load_combo_val_data,
    per_ts_loss,
)


@torch.inference_mode()
def load_chain_val_kin_data(
    d3_model: nn.Module,
    device: torch.device,
    *,
    max_eps: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Load strictly Goal Chain Val (`split == 'val'`, 500 eps) with exact `fixed_sign` `manip_stage`."""
    kin = fix_libero_kinematics(extract_chain_val_kinematics(max_eps=max_eps, seed=seed))
    bm_meta = load_benchmark_metadata_and_actions("chain")
    ep_base = int(bm_meta["ep_id_base"])
    idx = P4x4ShardIndex(
        p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR,
        s4_cache_dir=DINOV2_S4_CACHE_DIR,
        benchmark="chain",
    )

    ep_arr = kin["ep_arr"].astype(np.int64)
    fr_arr = kin["fr_arr"].astype(np.int64)
    layout_arr = kin["layout_arr"].astype(np.int64)
    stage_arr = kin["manip_stage"].astype(np.int64)
    grip_arr = kin["grip_bin"].astype(np.int64)

    # Assert strictly Val episodes (ZERO test overlap)
    uniq_eps = sorted(set(ep_arr.tolist()))
    for le in uniq_eps:
        gid = ep_base + int(le)
        assert idx.records_by_gid[gid]["split"] == "val", f"Non-val ep {gid} in Chain Val!"

    # Keep chunks with real next chunk (k0 + 4 < ln)
    keep = []
    for i in range(len(ep_arr)):
        gid = ep_base + int(ep_arr[i])
        ln = int(idx.records_by_gid[gid]["length"])
        k0 = int(fr_arr[i]) // TEMPORAL_STRIDE_S4
        if k0 + CHUNK_FRAMES_S4 < ln:
            keep.append(i)
    keep_np = np.array(keep, dtype=np.int64)
    ep_arr = ep_arr[keep_np]
    fr_arr = fr_arr[keep_np]
    layout_arr = layout_arr[keep_np]
    stage_arr = stage_arr[keep_np]
    grip_arr = grip_arr[keep_np]
    gid_arr = ep_arr + ep_base

    N = len(ep_arr)
    clip_curr = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)
    clip_fut = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)

    by_gid = defaultdict(list)
    for i, g in enumerate(gid_arr.tolist()):
        by_gid[g].append(i)

    mm_cache: Dict[str, np.ndarray] = {}
    step_c = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)
    for g in sorted(by_gid.keys()):
        rec = idx.records_by_gid[g]
        pf = rec["patches_file"]
        if pf not in mm_cache:
            mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
        off, ln = int(rec["offset"]), int(rec["length"])
        ep_feats = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
        for i in by_gid[g]:
            k0 = int(fr_arr[i]) // TEMPORAL_STRIDE_S4
            ic = np.minimum(k0 + step_c, ln - 1)
            ifut = np.minimum(k0 + CHUNK_FRAMES_S4 + step_c, ln - 1)
            clip_curr[i] = torch.from_numpy(ep_feats[ic])
            clip_fut[i] = torch.from_numpy(ep_feats[ifut])
    mm_cache.clear()

    z_op_raw = torch.empty((N, NUM_SPATIAL_TOKENS, OP_DIM), dtype=torch.float32)
    ctx_reuse = torch.empty((N, NUM_SPATIAL_TOKENS, OP_DIM), dtype=torch.float32)
    tgt_reuse = torch.empty((N, NUM_SPATIAL_TOKENS, OP_DIM), dtype=torch.float32)
    gate = torch.empty((N, NUM_SPATIAL_TOKENS), dtype=torch.float32)
    top_idx = torch.empty((N, TOP_K_ACTIVE_CELLS), dtype=torch.long)

    d3_model.eval()
    for s in range(0, N, 128):
        e = min(s + 128, N)
        cc = clip_curr[s:e].to(device=device, dtype=torch.float32)
        cf = clip_fut[s:e].to(device=device, dtype=torch.float32)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            b_t = d3_model.encode_local_behavior(cc, None)
        anc = d3_model.encode_e38b_anchor_signals(cc, None, cf, None)
        g_b, ti_b, _, _ = compute_self_supervised_saliency(
            anc["tgt_reuse"], top_k=TOP_K_ACTIVE_CELLS, bg_floor=BG_SALIENCY_FLOOR
        )
        z_op_raw[s:e] = b_t[:, :, CTX_DIM:].float().cpu()
        ctx_reuse[s:e] = anc["ctx_reuse"].float().cpu()
        tgt_reuse[s:e] = anc["tgt_reuse"].float().cpu()
        gate[s:e] = g_b.float().cpu()
        top_idx[s:e] = ti_b.cpu()

    return {
        "N": N,
        "n_eps": len(set(gid_arr.tolist())),
        "n_layouts": len(set(layout_arr.tolist())),
        "stage_counts": {int(k): int((stage_arr == k).sum()) for k in np.unique(stage_arr)},
        "clip_curr": clip_curr,
        "clip_fut": clip_fut,
        "z_op_raw": z_op_raw,
        "z_op_gated": z_op_raw * gate.unsqueeze(-1),
        "gate": gate,
        "top_idx": top_idx,
        "ctx_reuse": ctx_reuse,
        "tgt_reuse": tgt_reuse,
        "ep_id": gid_arr,
        "layout_id": layout_arr,
        "stage_id": stage_arr,
        "grip_id": grip_arr,
    }


def build_chain_samebg_kin_pairs(chain: Dict[str, Any], seed: int = 9301, max_q: int = 1200) -> Dict[str, np.ndarray]:
    """Build BOTH SameEp (identical BG, diff chunk) & SameLayout (shared BG, diff ep) SameStage vs DiffStage pairs."""
    rng = np.random.default_rng(seed)
    N = chain["N"]
    lay = chain["layout_id"]
    ep = chain["ep_id"]
    st = chain["stage_id"]

    by_ep = defaultdict(list)
    by_lay = defaultdict(list)
    for i in range(N):
        by_ep[int(ep[i])].append(i)
        by_lay[int(lay[i])].append(i)

    q_pool = rng.choice(N, size=min(max_q, N), replace=False)
    q_l, d_l, same_st_l, same_ep_l = [], [], [], []
    for qi in q_pool.tolist():
        # A. SameEp (exact same background, different chunk in same episode)
        m_ep = np.array([j for j in by_ep[int(ep[qi])] if j != qi], dtype=np.int64)
        ss_ep = m_ep[st[m_ep] == st[qi]]
        ds_ep = m_ep[st[m_ep] != st[qi]]
        if len(ss_ep) > 0 and len(ds_ep) > 0:
            for dj in rng.choice(ss_ep, size=min(4, len(ss_ep)), replace=False).tolist():
                q_l.append(qi); d_l.append(dj); same_st_l.append(1); same_ep_l.append(1)
            for dj in rng.choice(ds_ep, size=min(4, len(ds_ep)), replace=False).tolist():
                q_l.append(qi); d_l.append(dj); same_st_l.append(0); same_ep_l.append(1)

        # B. SameLayout, DiffEp (shared background across different demonstrations)
        m_lay = np.array(by_lay[int(lay[qi])], dtype=np.int64)
        diff_ep = m_lay[ep[m_lay] != ep[qi]]
        ss_lay = diff_ep[st[diff_ep] == st[qi]]
        ds_lay = diff_ep[st[diff_ep] != st[qi]]
        if len(ss_lay) > 0 and len(ds_lay) > 0:
            for dj in rng.choice(ss_lay, size=min(5, len(ss_lay)), replace=False).tolist():
                q_l.append(qi); d_l.append(dj); same_st_l.append(1); same_ep_l.append(0)
            for dj in rng.choice(ds_lay, size=min(5, len(ds_lay)), replace=False).tolist():
                q_l.append(qi); d_l.append(dj); same_st_l.append(0); same_ep_l.append(0)

    return {
        "q": np.array(q_l, dtype=np.int64),
        "d": np.array(d_l, dtype=np.int64),
        "same_stage": np.array(same_st_l, dtype=bool),
        "same_ep": np.array(same_ep_l, dtype=bool),
    }


def eval_unified_dino_ssm_probe(
    *,
    dino_co: torch.Tensor,
    dino_ch: torch.Tensor,
    ssm_co: torch.Tensor,
    ssm_ch: torch.Tensor,
    combo: Dict[str, Any],
    chain: Dict[str, Any],
    combo_pairs: Dict[str, np.ndarray],
    chain_pairs: Dict[str, np.ndarray],
    device: torch.device,
    w_ssm: float = 0.5,
    steps_per_fold: int = 500,
    batch_size: int = 256,
    diff_weight: float = 0.5,
    seed: int = 9400,
) -> Dict[str, Any]:
    """Single shared Predictor outputting `[dino_dyn (768D), rel3x3_ssm (8D)]` = 776D with balanced loss."""
    t0 = time.monotonic()
    N_co, N_ch = combo["N"], chain["N"]
    T, S = 4, NUM_SPATIAL_TOKENS
    D_dino, D_ssm = DINO_DIM, 8

    rms_d = float(math.sqrt(0.5 * (
        float(dino_co.float().square().mean().item()) + float(dino_ch.float().square().mean().item())
    )))
    rms_s = float(math.sqrt(0.5 * (
        float(ssm_co.float().square().mean().item()) + float(ssm_ch.float().square().mean().item())
    )))
    Yd_co = (dino_co.float() / max(rms_d, 1e-4)).to(device=device, dtype=torch.float16)
    Yd_ch = (dino_ch.float() / max(rms_d, 1e-4)).to(device=device, dtype=torch.float16)
    Ys_co = (ssm_co.float() / max(rms_s, 1e-4)).to(device=device, dtype=torch.float16)
    Ys_ch = (ssm_ch.float() / max(rms_s, 1e-4)).to(device=device, dtype=torch.float16)

    F0_co_g = combo["clip_curr"][:, 0].reshape(N_co, S, DINO_DIM).to(device=device, dtype=torch.float16)
    F0_ch_g = chain["clip_curr"][:, 0].reshape(N_ch, S, DINO_DIM).to(device=device, dtype=torch.float16)
    C0_co_g = combo["ctx_reuse"].to(device=device, dtype=torch.float16)
    C0_ch_g = chain["ctx_reuse"].to(device=device, dtype=torch.float16)
    Z_co_g = combo["z_op_gated"].to(device=device, dtype=torch.float16)
    Z_ch_g = chain["z_op_gated"].to(device=device, dtype=torch.float16)
    G_co_g = combo["gate"].to(device=device, dtype=torch.float32)
    G_ch_g = chain["gate"].to(device=device, dtype=torch.float32)
    ZP_co_g = _compute_fg_pooled_zop(combo["z_op_gated"], combo["gate"]).to(device)
    ZP_ch_g = _compute_fg_pooled_zop(chain["z_op_gated"], chain["gate"]).to(device)
    EP_co_g = torch.from_numpy(combo["ep_id"]).to(device)
    EP_ch_g = torch.from_numpy(chain["ep_id"]).to(device)

    rng = np.random.default_rng(seed)
    co_eps = sorted(set(combo["ep_id"].tolist()))
    ch_eps = sorted(set(chain["ep_id"].tolist()))
    co_ep_fold = {e: int(i % 2) for i, e in enumerate(rng.permutation(co_eps).tolist())}
    ch_ep_fold = {e: int(i % 2) for i, e in enumerate(rng.permutation(ch_eps).tolist())}
    co_fold = np.array([co_ep_fold[int(e)] for e in combo["ep_id"]], dtype=np.int64)
    ch_fold = np.array([ch_ep_fold[int(e)] for e in chain["ep_id"]], dtype=np.int64)

    def _unified_loss_ts(pred: torch.Tensor, yd: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
        pd = pred[..., :D_dino]
        ps = pred[..., D_dino:]
        ld = per_ts_loss(pd, yd, diff_weight=diff_weight)
        ls = per_ts_loss(ps, ys, diff_weight=diff_weight)
        return (1.0 - w_ssm) * ld + w_ssm * ls

    P_co, P_ch = len(combo_pairs["q"]), len(chain_pairs["q"])
    co_buf = {k: np.empty((P_co, T, S), dtype=np.float32) for k in ("l_self", "l_cross", "l_null", "l_shuf")}
    ch_buf = {k: np.empty((P_ch, T, S), dtype=np.float32) for k in ("l_self", "l_cross", "l_null", "l_shuf")}
    r2_stats: Dict[str, List[float]] = defaultdict(list)

    for eval_fold in (0, 1):
        tr_fold = 1 - eval_fold
        seed_everything(seed + 100 * eval_fold)
        probe = Phase0Shared4FrameProbe(out_dim=D_dino + D_ssm, num_frames=T).to(device)
        opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)

        tr_co = torch.from_numpy(np.where(co_fold == tr_fold)[0]).to(device)
        tr_ch = torch.from_numpy(np.where(ch_fold == tr_fold)[0]).to(device)
        n_co_b = batch_size // 2
        n_ch_b = batch_size - n_co_b
        probe.train()
        for _ in range(steps_per_fold):
            i_co = tr_co[torch.randint(0, len(tr_co), (n_co_b,), device=device)]
            i_ch = tr_ch[torch.randint(0, len(tr_ch), (n_ch_b,), device=device)]
            c0 = torch.cat([C0_co_g[i_co], C0_ch_g[i_ch]], dim=0).float()
            f0 = torch.cat([F0_co_g[i_co], F0_ch_g[i_ch]], dim=0).float()
            z = torch.cat([Z_co_g[i_co], Z_ch_g[i_ch]], dim=0).float()
            g = torch.cat([G_co_g[i_co], G_ch_g[i_ch]], dim=0)
            zp = torch.cat([ZP_co_g[i_co], ZP_ch_g[i_ch]], dim=0)
            ep = torch.cat([EP_co_g[i_co], EP_ch_g[i_ch]], dim=0)
            yd = torch.cat([Yd_co[i_co], Yd_ch[i_ch]], dim=0).float()
            ys = torch.cat([Ys_co[i_co], Ys_ch[i_ch]], dim=0).float()

            with torch.no_grad():
                sim = (zp @ zp.T).masked_fill(ep[:, None] == ep[None, :], -1e9)
                d1 = sim.argmax(dim=-1)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                p_self = probe(c0, f0, z, g)
                p_cross = probe(c0, f0, z[d1], g[d1])
                p_null = probe(c0, f0, torch.zeros_like(z), None)
            loss = (
                _unified_loss_ts(p_self, yd, ys).mean()
                + 0.5 * _unified_loss_ts(p_cross, yd, ys).mean()
                + 0.25 * _unified_loss_ts(p_null, yd, ys).mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
            opt.step()

        probe.eval()
        with torch.inference_mode():
            rng_sh = np.random.default_rng(seed + 500 + eval_fold)
            for pairs, fold_arr, buf, C0g, F0g, Zg, Gg, Ydg, Ysg in (
                (combo_pairs, co_fold, co_buf, C0_co_g, F0_co_g, Z_co_g, G_co_g, Yd_co, Ys_co),
                (chain_pairs, ch_fold, ch_buf, C0_ch_g, F0_ch_g, Z_ch_g, G_ch_g, Yd_ch, Ys_ch),
            ):
                p_idx = np.where(fold_arr[pairs["q"]] == eval_fold)[0]
                q_s, d_s = pairs["q"][p_idx], pairs["d"][p_idx]
                sh_s = rng_sh.permutation(d_s)
                for s in range(0, len(p_idx), 512):
                    e = min(s + 512, len(p_idx))
                    qi = torch.from_numpy(q_s[s:e]).to(device)
                    di = torch.from_numpy(d_s[s:e]).to(device)
                    si = torch.from_numpy(sh_s[s:e]).to(device)
                    c0, f0 = C0g[qi].float(), F0g[qi].float()
                    yd, ys = Ydg[qi].float(), Ysg[qi].float()
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        ps = probe(c0, f0, Zg[qi].float(), Gg[qi])
                        pc = probe(c0, f0, Zg[di].float(), Gg[di])
                        pn = probe(c0, f0, torch.zeros_like(Zg[qi].float()), None)
                        psh = probe(c0, f0, Zg[si].float(), Gg[si])
                    sl = p_idx[s:e]
                    buf["l_self"][sl] = _unified_loss_ts(ps, yd, ys).cpu().numpy()
                    buf["l_cross"][sl] = _unified_loss_ts(pc, yd, ys).cpu().numpy()
                    buf["l_null"][sl] = _unified_loss_ts(pn, yd, ys).cpu().numpy()
                    buf["l_shuf"][sl] = _unified_loss_ts(psh, yd, ys).cpu().numpy()

            # Out-of-fold Donor Necessity R2
            for bm_tag, fold_arr, C0g, F0g, Zg, Gg, ZPg, EPg, Ydg, Ysg in (
                ("combo", co_fold, C0_co_g, F0_co_g, Z_co_g, G_co_g, ZP_co_g, EP_co_g, Yd_co, Ys_co),
                ("chain", ch_fold, C0_ch_g, F0_ch_g, Z_ch_g, G_ch_g, ZP_ch_g, EP_ch_g, Yd_ch, Ys_ch),
            ):
                ev_i = torch.from_numpy(np.where(fold_arr == eval_fold)[0]).to(device)[:1024]
                zp_e, ep_e = ZPg[ev_i], EPg[ev_i]
                top1 = ev_i[((zp_e @ zp_e.T).masked_fill(ep_e[:, None] == ep_e[None, :], -1e9)).argmax(dim=-1)]
                shuf = ev_i[torch.randperm(len(ev_i), device=device)]
                vd = float((Ydg[ev_i].float() - Ydg[ev_i].float().mean(0, keepdim=True)).square().mean().clamp_min(1e-8).item())
                vs = float((Ysg[ev_i].float() - Ysg[ev_i].float().mean(0, keepdim=True)).square().mean().clamp_min(1e-8).item())
                acc = {f"{m}_{c}": 0.0 for m in ("self", "cross", "null", "shuf") for c in ("d", "s")}
                cnt = 0
                for s in range(0, len(ev_i), 256):
                    e = min(s + 256, len(ev_i))
                    qi, di, si = ev_i[s:e], top1[s:e], shuf[s:e]
                    yd, ys = Ydg[qi].float(), Ysg[qi].float()
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        preds = {
                            "self": probe(C0g[qi].float(), F0g[qi].float(), Zg[qi].float(), Gg[qi]).float(),
                            "cross": probe(C0g[qi].float(), F0g[qi].float(), Zg[di].float(), Gg[di]).float(),
                            "null": probe(C0g[qi].float(), F0g[qi].float(), torch.zeros_like(Zg[qi].float()), None).float(),
                            "shuf": probe(C0g[qi].float(), F0g[qi].float(), Zg[si].float(), Gg[si]).float(),
                        }
                    nb = e - s
                    for m, pr in preds.items():
                        acc[f"{m}_d"] += float((pr[..., :D_dino] - yd).square().mean().item()) * nb
                        acc[f"{m}_s"] += float((pr[..., D_dino:] - ys).square().mean().item()) * nb
                    cnt += nb
                for m in ("self", "cross", "null", "shuf"):
                    r2_d = 1.0 - (acc[f"{m}_d"] / cnt) / vd
                    r2_s = 1.0 - (acc[f"{m}_s"] / cnt) / vs
                    r2_stats[f"{bm_tag}_{m}_r2"].append((1.0 - w_ssm) * r2_d + w_ssm * r2_s)
                    r2_stats[f"{bm_tag}_{m}_dino_r2"].append(r2_d)
                    r2_stats[f"{bm_tag}_{m}_ssm_r2"].append(r2_s)

        del probe, opt
        torch.cuda.empty_cache()

    return {
        "name": f"unified_dino_ssm_curr4f_w{w_ssm:.2f}",
        "rms_dino": round(rms_d, 5),
        "rms_ssm": round(rms_s, 5),
        "probe_sec": round(time.monotonic() - t0, 1),
        "donor_necessity": {k: round(float(np.mean(v)), 4) for k, v in r2_stats.items()},
        "combo": co_buf,
        "chain": ch_buf,
    }


def summarize_v4_split(ch_res: Dict[str, np.ndarray], chain_pairs: Dict[str, np.ndarray]) -> Dict[str, Any]:
    delta = ch_res["l_cross"] - ch_res["l_self"]
    gain = ch_res["l_null"] - ch_res["l_cross"]
    P, T, S = delta.shape
    d_all = delta.mean(axis=(1, 2))
    d_top25 = np.sort(delta.reshape(P, -1), axis=1)[:, -max(1, (T * S) // 4):].mean(axis=1)
    d_cam1 = delta[:, :, 16:].mean(axis=(1, 2))
    g_all = gain.mean(axis=(1, 2))

    out = {}
    for tag, ep_m in (("same_ep", chain_pairs["same_ep"]), ("same_layout_diff_ep", ~chain_pairs["same_ep"])):
        m_ss = ep_m & chain_pairs["same_stage"]
        m_ds = ep_m & (~chain_pairs["same_stage"])
        out[tag] = {
            "n_same": int(m_ss.sum()),
            "n_diff": int(m_ds.sum()),
            "same_gain": round(float(g_all[m_ss].mean()), 5) if m_ss.any() else 0.0,
            "diff_gain": round(float(g_all[m_ds].mean()), 5) if m_ds.any() else 0.0,
            "auc_all": _auc_and_d(d_all[m_ds], d_all[m_ss]),
            "auc_top25": _auc_and_d(d_top25[m_ds], d_top25[m_ss]),
            "auc_cam1": _auc_and_d(d_cam1[m_ds], d_cam1[m_ss]),
            "paired_all": _paired_query_contrast(chain_pairs["q"], d_all, m_ds, m_ss),
        }
    return out


def main() -> None:
    ensure_dirs()
    t_all = time.monotonic()
    seed_everything(DEFAULT_SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    d3_model = load_d3_full_ema(D3_CELL_REUSE_FULL_CKPT, device=device)
    combo = load_combo_val_data(d3_model, device)
    combo_pairs = build_combo_val_release_pairs(combo, seed=9001)
    chain = load_chain_val_kin_data(d3_model, device, max_eps=500, seed=42)
    chain_pairs = build_chain_samebg_kin_pairs(chain, seed=9301, max_q=1200)
    print(
        f"[Phase0.2] Chain Val Kin: {chain['n_eps']} eps ({chain['n_layouts']} layouts), {chain['N']} chunks, "
        f"stages={chain['stage_counts']}, pairs={len(chain_pairs['q'])} "
        f"(same_ep={int(chain_pairs['same_ep'].sum())}, same_lay_diff_ep={int((~chain_pairs['same_ep']).sum())})",
        flush=True,
    )

    out: Dict[str, Any] = {
        "strict_val_only": True,
        "chain_val_kin": {
            "n_eps": chain["n_eps"],
            "n_layouts": chain["n_layouts"],
            "n_chunks": chain["N"],
            "stage_counts": chain["stage_counts"],
            "n_same_ep_pairs": int(chain_pairs["same_ep"].sum()),
            "n_same_layout_diff_ep_pairs": int((~chain_pairs["same_ep"]).sum()),
        },
        "models": {},
    }

    # 1. Native D3 tgt_reuse
    d3_nat = eval_native_d3_tgt_reuse(d3_model, combo, chain, combo_pairs, chain_pairs, device)
    v_d3 = analyze_four_verifications(d3_nat, combo, combo_pairs, chain_pairs)
    v_d3["v4_chain_kin_split"] = summarize_v4_split(d3_nat["chain"], chain_pairs)
    out["models"]["tgt_reuse_d3_native"] = {"verifications": v_d3}
    del d3_model
    torch.cuda.empty_cache()

    # Extract 4f visual targets
    dino_curr_co, _ = extract_dino_dyn_4f(combo["clip_curr"], combo["clip_fut"], horizon="curr", center_view=False)
    dino_curr_ch, _ = extract_dino_dyn_4f(chain["clip_curr"], chain["clip_fut"], horizon="curr", center_view=False)
    ssm_curr_co, _ = extract_rel3x3_ssm_4f(combo["clip_curr"], combo["clip_fut"], horizon="curr")
    ssm_curr_ch, _ = extract_rel3x3_ssm_4f(chain["clip_curr"], chain["clip_fut"], horizon="curr")

    # Test pure DINO (w_ssm=0.0), pure SSM (w_ssm=1.0), and unified DINO+SSM (w_ssm=0.5, w_ssm=0.65)
    for tag, w_ssm in (
        ("dino_dyn_curr4f", 0.0),
        ("rel3x3_ssm_ref_curr4f", 1.0),
        ("unified_dino_ssm_curr4f_w050", 0.50),
        ("unified_dino_ssm_curr4f_w065", 0.65),
    ):
        res = eval_unified_dino_ssm_probe(
            dino_co=dino_curr_co, dino_ch=dino_curr_ch,
            ssm_co=ssm_curr_co, ssm_ch=ssm_curr_ch,
            combo=combo, chain=chain,
            combo_pairs=combo_pairs, chain_pairs=chain_pairs,
            device=device, w_ssm=w_ssm, steps_per_fold=500, seed=9400,
        )
        ver = analyze_four_verifications(res, combo, combo_pairs, chain_pairs)
        ver["v4_chain_kin_split"] = summarize_v4_split(res["chain"], chain_pairs)
        # Also record cam0 vs cam1 Gain separately for V1!
        g_co = res["combo"]["l_null"] - res["combo"]["l_cross"]
        q_bib = combo_pairs["q_is_bib"]
        bt = combo_pairs["bucket"]
        ver["v1_bib_sldc"]["cam_gains"] = {
            bn: {
                "gain_all": round(float(g_co[q_bib & (bt == bc)].mean()), 5),
                "gain_cam0": round(float(g_co[q_bib & (bt == bc), :, :16].mean()), 5),
                "gain_cam1": round(float(g_co[q_bib & (bt == bc), :, 16:].mean()), 5),
                "gain_early": round(float(g_co[q_bib & (bt == bc), :2, :].mean()), 5),
                "gain_late": round(float(g_co[q_bib & (bt == bc), 2:, :].mean()), 5),
            }
            for bc, bn in ((0, "Exact_DS_SG"), (1, "SameLoc_DiffContainer"), (2, "CrossLoc_SameContainer"), (3, "DiffLoc_DiffContainer"))
        }
        out["models"][tag] = {
            "donor_necessity": res["donor_necessity"],
            "rms_dino": res["rms_dino"],
            "rms_ssm": res["rms_ssm"],
            "probe_sec": res["probe_sec"],
            "verifications": ver,
        }

    # Print crystal-clear summary table
    print("\n================ PHASE 0.2 UNIFIED TARGET COMPARISON (VAL ONLY) ================", flush=True)
    hdr = (
        f"{'Target':29s} | {'DN(Co S/C/N/Sh)':19s} | {'V1 c1_AUC':9s} {'V1 p90':6s} | "
        f"{'V2 c1':6s} {'V2 ctr':6s} {'V2 asy':6s} | {'V3 wV/st':9s} | "
        f"{'V4 SameEp':9s} {'V4 SameLay':10s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for k, entry in out["models"].items():
        v = entry["verifications"]
        v1 = v["v1_bib_sldc"]
        v2 = v["v2_clsc_contact"]
        v3 = v["v3_within_pair_hetero"]["all_release_pairs"]
        v4s = v["v4_chain_kin_split"]
        dn = entry.get("donor_necessity", {})
        dn_s = (
            f"{dn['combo_self_r2']:.2f}/{dn['combo_cross_r2']:.2f}/{dn['combo_null_r2']:.2f}/{dn['combo_shuf_r2']:.2f}"
            if dn else "native D3          "
        )
        print(
            f"{k:29s} | {dn_s:19s} | "
            f"{v1['sldc_vs_exact_delta_cam1']['auc']:9.4f} {v1['sldc_vs_exact_delta_p90']['auc']:6.4f} | "
            f"{v2['bib_cam1_sldc_gt_clsc']['auc']:6.4f} {v2['bib_cam1_ctr_sldc_gt_clsc']['auc']:6.4f} {v2['bib_cam_asym_sldc_gt_clsc']['auc']:6.4f} | "
            f"{v3['within_var_frac']:.2f}/{v3['within_st_interact_frac']:.2f} | "
            f"{v4s['same_ep']['auc_all']['auc']:9.4f} {v4s['same_layout_diff_ep']['auc_all']['auc']:10.4f}",
            flush=True,
        )
        if "cam_gains" in v1:
            cg = v1["cam_gains"]
            print(
                f"   BiB Gain (all/c0/c1/early/late): "
                f"Exact={cg['Exact_DS_SG']['gain_all']:+.3f}({cg['Exact_DS_SG']['gain_cam0']:+.3f}/{cg['Exact_DS_SG']['gain_cam1']:+.3f}) | "
                f"SLDC={cg['SameLoc_DiffContainer']['gain_all']:+.3f}({cg['SameLoc_DiffContainer']['gain_cam0']:+.3f}/{cg['SameLoc_DiffContainer']['gain_cam1']:+.3f}) | "
                f"CLSC={cg['CrossLoc_SameContainer']['gain_all']:+.3f}({cg['CrossLoc_SameContainer']['gain_cam0']:+.3f}/{cg['CrossLoc_SameContainer']['gain_cam1']:+.3f}) | "
                f"V4 paired p(SameEp/SameLay)={v4s['same_ep']['paired_all']['p']}/{v4s['same_layout_diff_ep']['paired_all']['p']}",
                flush=True,
            )

    out["elapsed_sec"] = round(time.monotonic() - t_all, 1)
    out_path = D9_PHASE0_DIR / "phase0_unified_target_selection.json"
    atomic_write_json(out, out_path)
    print(f"\n[Phase0.2 DONE] Saved -> {out_path} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
