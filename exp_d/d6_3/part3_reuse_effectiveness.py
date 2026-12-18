#!/usr/bin/env python3
"""D6.3 Part 3: Real Effectiveness of Local Reuse, Controlled Partial Effects, Physical Compatibility & BiB Asymmetry.

Evaluates all 6 Reuse-pretrained models (`d2_e38b`, `d3_cell_reuse`, `d6_proj`, `d6_norm`,
`d41_full`, `d43_unified`) using their exact frozen EMA `forward_pred` (zero retraining):

  3A. Forced 4-Category Donor Replacement (strictly on `m < M - 1`, N = 12,943 chunks):
      - Regime 1 (`rand_same_stage`, R=3 draws): zero pool-size selection bias!
      - Regime 2 (`router_bal_top1`): equal-budget router-selected Top-1 per category!
      - Reference baselines: `Self`, `ST_CrossEp`, `Router_Actual_NatAll`, `Null`, `Donor_Shuffle`.
      - Reports Pred Loss, Pred R^2, Reuse Gain vs Null, Gain vs Donor Shuffle, and paired Wilcoxon tests.

  3B. Controlled Partial-Effect Regression (holding visual similarity, motion direction, speed,
      and layout differences constant + exact within-query fixed effects):
      - Tests whether `same_src` (SS) at grasp and `same_goal` (SG) at release retain independent
        Reuse Gain beyond raw DINO visual similarity, 3D/XY motion alignment, speed/vz/decel,
        and initial/current 3D spatial layout!
      - Includes matched-bin non-parametric verification and cluster-robust SEs by query episode.

  3C. Grasp & Release Physical Compatibility + `forward_pred` Constraint Sensitivity:
      - Compares physical compatibility across the 4 categories + actual Router Top-1 + bare `z_op` Top-1
        for relative trajectories (`traj_approach_ee_src`, `traj_pre_rel`, `traj_pre_rel_shape`),
        release height `|Δep_rel_dz|`, descent speed `|Δvz|`, contact & deceleration (`|Δdecel|`,
        `|Δcontact_before_rel|`, `|Δt_contact|`).
      - Measures Spearman ρ between `Reuse_Gain` and physical incompatibility at grasp & release.

  3D. BiB vs Non-BiB & 4-Level Execution Precision Asymmetry:
      - Exact 2x2 directed `Gain(Q_cls <- D_cls)` at release (overall & same-goal-location!)
      - Exact reversible pair asymmetry `Gain(BiB <- Non-BiB)` vs `Gain(Non-BiB <- BiB)`
      - 4x4 precision-level directed Reuse Gain & Router flow matrices.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr, t as student_t, wilcoxon

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from exp_d.d2 import NUM_PATCHES_4X4, OP_DIM
from exp_d.d6_3 import (
    CAT_NAMES,
    D63_CACHE_DIR,
    D63_PART3_DIR,
    MODEL_SPECS,
    REUSE_MODELS,
    STAGE_NAMES,
    ensure_dirs,
)
from exp_d.d6_3.model_loader import get_ema_reuse_module, load_model_ema


def _paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    ok = np.isfinite(a) & np.isfinite(b)
    da, db = a[ok], b[ok]
    diff = da - db
    n = int(len(diff))
    if n < 5:
        return {"n": n, "diff": None, "p": None}
    if np.allclose(diff, 0.0):
        pv = 1.0
    else:
        try:
            _, pv = wilcoxon(diff)
            pv = float(pv)
        except Exception:
            pv = 1.0
    return {
        "n": n,
        "mean_a": round(float(da.mean()), 5),
        "mean_b": round(float(db.mean()), 5),
        "diff": round(float(diff.mean()), 5),
        "p": float(f"{pv:.3e}") if pv < 1e-3 else round(pv, 6),
    }


def _build_d43_remapped_z(
    q_idx: torch.Tensor,
    d_idx: torch.Tensor,
    z_op_all: torch.Tensor,
    desc_gpu: Dict[str, torch.Tensor],
    cfg: Dict[str, Any],
) -> torch.Tensor:
    """Remap donor `z_op` `(B, 32, 384)` into query spatial frame via D4.3-Unified frozen DINO correspondence."""
    B = int(q_idx.shape[0])
    device = q_idx.device
    tau_c = max(float(cfg["temp"]), 1e-3)
    null_logit_c = float(cfg["null_sim"]) / tau_c
    w_app = float(cfg["w_app"])
    w_delta = float(cfg["w_delta"])
    w_act = float(cfg["w_act_penalty"])
    w_ph = float(cfg["w_temporal_phase"])
    sp_prior = float(cfg["spatial_prior"])
    top_m = int(cfg["top_m"])
    eye_c = torch.eye(16, device=device, dtype=torch.float32).view(1, 1, 16, 16)

    app_q = desc_gpu["app"][q_idx]      # (B, 2, 16, 768) fp16
    app_d = desc_gpu["app"][d_idx]
    sim_app = torch.einsum("bcsd,bctd->bcst", app_q, app_d).float()

    del_q = desc_gpu["delta"][q_idx]
    del_d = desc_gpu["delta"][d_idx]
    sdel = torch.einsum("bcsd,bctd->bcst", del_q, del_d).float()

    act_q = desc_gpu["act"][q_idx][:, :, :, None]   # (B, 2, 16, 1)
    act_d = desc_gpu["act"][d_idx][:, :, None, :]   # (B, 2, 1, 16)
    ja = torch.sqrt((act_q * act_d).clamp_min(0.0))
    adiff = (act_q - act_d).abs()

    sph = torch.einsum("bcsd,bctd->bcst", desc_gpu["phase"][q_idx], desc_gpu["phase"][d_idx]) - 0.5
    sim_c = w_app * sim_app + w_delta * ja * sdel - w_act * adiff + w_ph * ja * sph
    if sp_prior != 0.0:
        sim_c = sim_c + sp_prior * eye_c
    if 0 < top_m < 16:
        mv, mi = torch.topk(sim_c, k=top_m, dim=-1)
        sp_s = torch.full_like(sim_c, -1e9)
        sp_s.scatter_(-1, mi, mv)
        logits_m = sp_s / tau_c
    else:
        logits_m = sim_c / tau_c
    logits_n = torch.full((B, 2, 16, 1), null_logit_c, device=device, dtype=torch.float32)
    A = torch.softmax(torch.cat([logits_m, logits_n], dim=-1), dim=-1)[..., :16]  # (B, 2, 16, 16)

    zd = z_op_all[d_idx].float().reshape(B, 2, 16, OP_DIM)
    z_tilde = torch.einsum("bcst,bctd->bcsd", A, zd).reshape(B, 32, OP_DIM)
    return z_tilde


class PairLossEvaluator:
    """Evaluates exact model-native `forward_pred` loss & MSE for arbitrary `(q_idx, d_idx)` pairs."""

    def __init__(
        self,
        model_key: str,
        meta: Dict[str, Any],
        mcache: Dict[str, Any],
        device: torch.device,
        use_d43_corr: bool = True,
    ):
        self.model_key = model_key
        self.spec = MODEL_SPECS[model_key]
        self.rk = self.spec["router_kind"]
        self.device = device
        self.use_d43_corr = use_d43_corr and (self.rk == "d43_chunk")

        self.model = load_model_ema(model_key, device=device)
        assert self.model is not None
        self.rm = get_ema_reuse_module(model_key, self.model)
        self.rm.eval()

        self.ctx_all = meta["ctx_reuse"].to(device=device, dtype=torch.float16)
        self.tgt_all = meta["tgt_reuse"].to(device=device, dtype=torch.float16)
        self.z_op_all = mcache["z_op"].to(device=device, dtype=torch.float16)

        if self.rk in ("d3_cell", "d6_cell"):
            self.gate_all = meta["saliency_gate"].to(device=device, dtype=torch.float16)
            self.tidx_all = meta["saliency_top_idx"].to(device=device, dtype=torch.long)  # (N, 8)
            self.q_cell = mcache["q_cell"].to(device=device, dtype=torch.float16)        # (N, 8, D)
            self.k_cell = mcache["k_cell"].to(device=device, dtype=torch.float16)        # (N, 8, D)
            self.inv_temp = 1.0 / float(mcache["router_temp"])
            # Pre-extract gated active-cell tensors (N, 8, 384)
            N = self.z_op_all.shape[0]
            b_idx = torch.arange(N, device=device)[:, None].expand(N, 8)
            self.z_act = (self.z_op_all * self.gate_all.unsqueeze(-1))[b_idx, self.tidx_all]  # (N, 8, 384) fp16
            self.ctx_act = self.ctx_all[b_idx, self.tidx_all]                                # (N, 8, 384) fp16
            self.tgt_act = self.tgt_all[b_idx, self.tidx_all]                                # (N, 8, 384) fp16

        self.desc_gpu: Optional[Dict[str, torch.Tensor]] = None
        self.d43_cfg: Optional[Dict[str, Any]] = None
        if self.use_d43_corr:
            d43_d = meta["d43_desc"]
            self.d43_cfg = d43_d["corr_cfg"]
            self.desc_gpu = {
                "app": d43_d["app"].to(device=device, dtype=torch.float16),
                "delta": d43_d["delta"].to(device=device, dtype=torch.float16),
                "act": d43_d["act"].to(device=device, dtype=torch.float32),
                "phase": d43_d["phase"].to(device=device, dtype=torch.float32),
            }

        # Precompute exact per-query Null loss, Self loss, and Target variance for all N chunks
        self.null_loss, self.null_mse, self.tgt_var = self._precompute_null_and_var()
        self.self_loss, self.self_mse = self._precompute_self()

    @torch.inference_mode()
    def _precompute_null_and_var(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        N = self.z_op_all.shape[0]
        loss_out = np.zeros(N, dtype=np.float32)
        mse_out = np.zeros(N, dtype=np.float32)
        var_out = np.zeros(N, dtype=np.float32)
        bs = 512
        for s in range(0, N, bs):
            e = min(s + bs, N)
            if self.rk in ("d3_cell", "d6_cell"):
                c = self.ctx_act[s:e].float().reshape(-1, OP_DIM)
                t = self.tgt_act[s:e].float().reshape(-1, OP_DIM)
                cid = self.tidx_all[s:e].reshape(-1)
                p = self.rm.forward_pred(c, torch.zeros_like(c), cid)
                l = self.rm.per_cell_pred_loss(p, t).reshape(e - s, 8).mean(dim=-1)
                m = (p - t).square().mean(dim=-1).reshape(e - s, 8).mean(dim=-1)
                v = t.reshape(e - s, 8, OP_DIM).square().mean(dim=(-2, -1))
            else:
                c = self.ctx_all[s:e].float()
                t = self.tgt_all[s:e].float()
                p = self.rm.forward_pred(c, torch.zeros_like(c))
                l = self.rm.per_sample_pred_loss(p, t)
                m = (p - t).square().mean(dim=(-2, -1))
                v = t.square().mean(dim=(-2, -1))
            loss_out[s:e] = l.cpu().numpy()
            mse_out[s:e] = m.cpu().numpy()
            var_out[s:e] = v.cpu().numpy()
        return loss_out, mse_out, var_out

    @torch.inference_mode()
    def _precompute_self(self) -> Tuple[np.ndarray, np.ndarray]:
        N = self.z_op_all.shape[0]
        idx = np.arange(N, dtype=np.int64)
        return self.eval_pairs(idx, idx, is_self=True)

    @torch.inference_mode()
    def eval_pairs(
        self,
        q_idx_np: np.ndarray,
        d_idx_np: np.ndarray,
        *,
        is_self: bool = False,
        batch_size: int = 512,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(pred_loss, pred_mse)` arrays of shape `(len(q_idx_np),)`."""
        M = len(q_idx_np)
        loss_out = np.zeros(M, dtype=np.float32)
        mse_out = np.zeros(M, dtype=np.float32)
        q_t = torch.from_numpy(q_idx_np.astype(np.int64)).to(self.device)
        d_t = torch.from_numpy(d_idx_np.astype(np.int64)).to(self.device)

        for s in range(0, M, batch_size):
            e = min(s + batch_size, M)
            qi = q_t[s:e]
            di = d_t[s:e]
            B = e - s
            if self.rk in ("d3_cell", "d6_cell"):
                c = self.ctx_act[qi].float()  # (B, 8, 384)
                t = self.tgt_act[qi].float()
                cid = self.tidx_all[qi]       # (B, 8)
                if is_self:
                    zd = self.z_act[qi].float()
                else:
                    # Route each of query's 8 active cells to donor clip's 8 active cells via D3/D6 router!
                    qc = self.q_cell[qi]      # (B, 8, D)
                    kd = self.k_cell[di]      # (B, 8, D)
                    sc = torch.bmm(qc, kd.transpose(1, 2)).float() * self.inv_temp  # (B, 8, 8)
                    w = torch.softmax(sc, dim=-1)
                    zd = torch.bmm(w, self.z_act[di].float())  # (B, 8, 384)
                p = self.rm.forward_pred(c.reshape(B * 8, OP_DIM), zd.reshape(B * 8, OP_DIM), cid.reshape(B * 8))
                l = self.rm.per_cell_pred_loss(p, t.reshape(B * 8, OP_DIM)).reshape(B, 8).mean(dim=-1)
                m = (p - t.reshape(B * 8, OP_DIM)).square().mean(dim=-1).reshape(B, 8).mean(dim=-1)
            else:
                c = self.ctx_all[qi].float()
                t = self.tgt_all[qi].float()
                if self.use_d43_corr and (not is_self):
                    assert self.desc_gpu is not None and self.d43_cfg is not None
                    zd = _build_d43_remapped_z(qi, di, self.z_op_all, self.desc_gpu, self.d43_cfg)
                else:
                    zd = self.z_op_all[di].float()
                p = self.rm.forward_pred(c, zd)
                l = self.rm.per_sample_pred_loss(p, t)
                m = (p - t).square().mean(dim=(-2, -1))
            loss_out[s:e] = l.cpu().numpy()
            mse_out[s:e] = m.cpu().numpy()
        return loss_out, mse_out

    def close(self) -> None:
        del self.model, self.rm, self.ctx_all, self.tgt_all, self.z_op_all
        if self.desc_gpu is not None:
            del self.desc_gpu
        torch.cuda.empty_cache()


def build_part3_pair_sets(meta: Dict[str, Any], seed: int = 42) -> Dict[str, Any]:
    """Build deterministic shared donor-replacement sets & controlled-regression pairs for all models."""
    cache_p = D63_CACHE_DIR / "part3_pair_sets.pt"
    if cache_p.is_file():
        return torch.load(cache_p, map_location="cpu", weights_only=False)

    rng = np.random.default_rng(seed)
    ch = meta["ch"]
    N = len(ch["task_id"])
    has_next = ch["has_next"]
    t = ch["task_id"]
    ep_i = ch["ep_idx"]
    s = ch["src_loc_id"]
    g = ch["goal_exact_id"]
    gl = ch["goal_loc_id"]
    bib = ch["is_bib"]
    st = ch["macro_stage"]
    prec = ch["prec_group_id"]

    q_valid = np.where(has_next)[0]  # 12,943 chunks with genuine future m+1 < M
    Q = len(q_valid)

    # Pre-index candidate lists by (task_id, stage) for fast lookup
    # Note: donors can be ANY chunk in `val+test` (same stage), excluding same task (or same ep for ST_CrossEp)
    cat_pools: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}
    for st_id in range(5):
        st_m = st == st_id
        for tid in np.unique(t[q_valid]):
            rep_arr = np.where((t == tid) & st_m)[0]
            if len(rep_arr) == 0:
                continue
            rep = int(rep_arr[0])
            ct_m = st_m & (t != tid)
            ss = s == s[rep]
            sg = g == g[rep]
            sgl = gl == gl[rep]
            sbib = bib == bib[rep]
            cat_pools[(int(tid), st_id)] = {
                "SS_SG": np.where(ct_m & ss & sg)[0],
                "SS_DG": np.where(ct_m & ss & (~sg))[0],
                "DS_SG": np.where(ct_m & (~ss) & sg)[0],
                "DS_DG": np.where(ct_m & (~ss) & (~sg))[0],
                "ST_same_stage": np.where(st_m & (t == tid))[0],
                "DS_sameGL_oppBib": np.where(ct_m & (~ss) & sgl & (~sbib))[0],
                "SS_sameGL_oppBib": np.where(ct_m & ss & sgl & (~sbib))[0],
                "DS_diffGL_sameBib": np.where(ct_m & (~ss) & (~sgl) & sbib)[0],
                "DS_diffGL_oppBib": np.where(ct_m & (~ss) & (~sgl) & (~sbib))[0],
            }

    # 1. Forced replacement Regime 1: R=3 random same-stage draws per category for ALL 12,943 valid queries
    R_rand = 3
    cond_names = ["SS_SG", "SS_DG", "DS_SG", "DS_DG", "ST_CrossEp", "DS_sameGL_oppBib", "Donor_Shuffle"]
    forced_rand = {cn: np.full((Q, R_rand), -1, dtype=np.int32) for cn in cond_names}

    # Also build equal-budget candidate sets (M_cat <= 12) for Regime 2 (router-selected Top-1 within each category)
    M_bud = 12
    bal3_cands = {cn: np.full((Q, M_bud), -1, dtype=np.int32) for cn in ("SS_DG", "DS_SG", "DS_DG")}
    bal4_cands = {cn: np.full((Q, 8), -1, dtype=np.int32) for cn in ("SS_SG", "SS_DG", "DS_SG", "DS_DG")}

    for qi, q in enumerate(q_valid):
        tid, st_id, ei = int(t[q]), int(st[q]), int(ep_i[q])
        p_dict = cat_pools[(tid, st_id)]

        for cn in ("SS_SG", "SS_DG", "DS_SG", "DS_DG", "DS_sameGL_oppBib"):
            arr = p_dict[cn]
            if len(arr) > 0:
                forced_rand[cn][qi] = rng.choice(arr, size=R_rand, replace=(len(arr) < R_rand))

        # ST_CrossEp: same task, same stage, strictly different episode
        st_arr = p_dict["ST_same_stage"]
        st_other = st_arr[ep_i[st_arr] != ei]
        if len(st_other) > 0:
            forced_rand["ST_CrossEp"][qi] = rng.choice(st_other, size=R_rand, replace=(len(st_other) < R_rand))

        # Donor_Shuffle: random cross-task chunk from ANY stage
        for r in range(R_rand):
            cand = int(rng.integers(0, N))
            while t[cand] == tid:
                cand = int(rng.integers(0, N))
            forced_rand["Donor_Shuffle"][qi, r] = cand

        # Equal-budget candidate sets for Regime 2 (bal3 & bal4)
        n1, n2, n3 = len(p_dict["SS_DG"]), len(p_dict["DS_SG"]), len(p_dict["DS_DG"])
        mc3 = min(n1, n2, n3, M_bud)
        if mc3 >= 1:
            for cn in ("SS_DG", "DS_SG", "DS_DG"):
                arr = p_dict[cn]
                bal3_cands[cn][qi, :mc3] = rng.choice(arr, size=mc3, replace=False)

        n0 = len(p_dict["SS_SG"])
        mc4 = min(n0, n1, n2, n3, 8)
        if mc4 >= 1:
            for cn in ("SS_SG", "SS_DG", "DS_SG", "DS_DG"):
                arr = p_dict[cn]
                bal4_cands[cn][qi, :mc4] = rng.choice(arr, size=mc4, replace=False)

    # 2. Controlled Partial-Effect Regression Pair Dataset (Part 3B):
    #    For every valid query in grasp (1,170), release (953), plus 1,200 approach & 1,200 carry:
    #    sample 3 SS_DG + 3 DS_SG + 3 DS_DG + up to 2 SS_SG + up to 2 DS_sameGL_oppBib same-stage donors!
    reg_q_list: List[int] = []
    reg_d_list: List[int] = []
    for st_id, max_q in ((0, 1200), (1, 9999), (2, 1200), (3, 9999)):
        st_qs = q_valid[st[q_valid] == st_id]
        if len(st_qs) > max_q:
            st_qs = np.sort(rng.choice(st_qs, size=max_q, replace=False))
        for q in st_qs:
            tid = int(t[q])
            p_dict = cat_pools[(tid, st_id)]
            # Require at least SS_DG, DS_SG, DS_DG present so every query has full within-query role contrast!
            if len(p_dict["SS_DG"]) == 0 or len(p_dict["DS_SG"]) == 0 or len(p_dict["DS_DG"]) == 0:
                continue
            donors_q: List[int] = []
            for cn, k_samp in (("SS_DG", 3), ("DS_SG", 3), ("DS_DG", 3), ("SS_SG", 2), ("DS_sameGL_oppBib", 2)):
                arr = p_dict[cn]
                if len(arr) > 0:
                    k_take = min(k_samp, len(arr))
                    donors_q.extend(rng.choice(arr, size=k_take, replace=False).tolist())
            for d in donors_q:
                reg_q_list.append(int(q))
                reg_d_list.append(int(d))

    reg_q = np.array(reg_q_list, dtype=np.int32)
    reg_d = np.array(reg_d_list, dtype=np.int32)

    # 3. Reversible BiB <-> Non-BiB Same-Goal-Location & Cross-Precision Release Pairs (Part 3D):
    #    All release chunks (m == m_release, has_next) paired with release chunks across precision groups!
    rel_qs = q_valid[st[q_valid] == 3]
    # Build (i, j) pairs where i is BiB release and j is Non-BiB release at the SAME goal_loc (diff task)
    asym_bib_q, asym_nb_d = [], []
    for q in rel_qs:
        if not bib[q]:
            continue
        cands = np.where((st == 3) & has_next & (~bib) & (gl == gl[q]) & (t != t[q]))[0]
        if len(cands) > 0:
            k_take = min(4, len(cands))
            picks = rng.choice(cands, size=k_take, replace=False)
            for d in picks:
                asym_bib_q.append(int(q))
                asym_nb_d.append(int(d))

    # Build 4x4 precision-level directed release pair sets (2,000 pairs per (p_q, p_d) cell, diff task)
    prec_pairs: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    for pq in range(4):
        q_pool = rel_qs[prec[rel_qs] == pq]
        for pd in range(4):
            d_pool = np.where((st == 3) & (prec == pd))[0]
            ql, dl = [], []
            for q in q_pool:
                valid_d = d_pool[t[d_pool] != t[q]]
                if len(valid_d) == 0:
                    continue
                k_take = min(4, len(valid_d))
                picks = rng.choice(valid_d, size=k_take, replace=False)
                for d in picks:
                    ql.append(int(q))
                    dl.append(int(d))
            prec_pairs[(pq, pd)] = (np.array(ql, dtype=np.int32), np.array(dl, dtype=np.int32))

    out = {
        "q_valid": q_valid,
        "forced_rand": forced_rand,
        "bal3_cands": bal3_cands,
        "bal4_cands": bal4_cands,
        "reg_q": reg_q,
        "reg_d": reg_d,
        "asym_bib_q": np.array(asym_bib_q, dtype=np.int32),
        "asym_nb_d": np.array(asym_nb_d, dtype=np.int32),
        "prec_pairs": prec_pairs,
    }
    torch.save(out, cache_p)
    return out


def compute_pair_physical_and_visual_features(
    q_idx: np.ndarray,
    d_idx: np.ndarray,
    meta: Dict[str, Any],
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Compute exact visual, kinematic, layout, and trajectory compatibility features for pairs `(q_idx, d_idx)`."""
    ch = meta["ch"]
    ep = meta["ep"]
    q_ep = ch["ep_idx"][q_idx]
    d_ep = ch["ep_idx"][d_idx]

    # Visual similarity (raw DINO 1.25Hz chunk cosine & initial frame v0 cosine) on GPU
    raw_n = F.normalize(meta["raw_dino_mean"].to(device=device, dtype=torch.float32).flatten(1), dim=-1, eps=1e-6)
    v0_n = F.normalize(meta["raw_dino_v0"].to(device=device, dtype=torch.float32).flatten(1), dim=-1, eps=1e-6)

    M = len(q_idx)
    raw_cos = np.zeros(M, dtype=np.float32)
    v0_cos = np.zeros(M, dtype=np.float32)
    bs = 8192
    for s0 in range(0, M, bs):
        e0 = min(s0 + bs, M)
        qi = torch.from_numpy(q_idx[s0:e0].astype(np.int64)).to(device)
        di = torch.from_numpy(d_idx[s0:e0].astype(np.int64)).to(device)
        raw_cos[s0:e0] = (raw_n[qi] * raw_n[di]).sum(dim=-1).cpu().numpy()
        qei = torch.from_numpy(q_ep[s0:e0].astype(np.int64)).to(device)
        dei = torch.from_numpy(d_ep[s0:e0].astype(np.int64)).to(device)
        v0_cos[s0:e0] = (v0_n[qei] * v0_n[dei]).sum(dim=-1).cpu().numpy()
    del raw_n, v0_n

    # Motion direction
    ee_q, ee_d = ch["ee_disp_cm"][q_idx], ch["ee_disp_cm"][d_idx]
    cos_ee_3d = np.clip(
        (ee_q * ee_d).sum(-1) / np.maximum(np.linalg.norm(ee_q, axis=-1) * np.linalg.norm(ee_d, axis=-1), 1e-6),
        -1.0,
        1.0,
    )
    ang_ee_3d = np.degrees(np.arccos(cos_ee_3d))
    cos_ee_xy = np.clip(
        (ee_q[:, :2] * ee_d[:, :2]).sum(-1)
        / np.maximum(np.linalg.norm(ee_q[:, :2], axis=-1) * np.linalg.norm(ee_d[:, :2], axis=-1), 1e-6),
        -1.0,
        1.0,
    )
    src_q, src_d = ch["src_disp_cm"][q_idx], ch["src_disp_cm"][d_idx]
    cos_src_3d = np.clip(
        (src_q * src_d).sum(-1) / np.maximum(np.linalg.norm(src_q, axis=-1) * np.linalg.norm(src_d, axis=-1), 1e-6),
        -1.0,
        1.0,
    )

    # Speed & dynamics
    vz_q, vz_d = ch["descent_vz_cms"][q_idx], ch["descent_vz_cms"][d_idx]
    abs_d_speed = np.abs(ch["speed_ee_cms"][q_idx] - ch["speed_ee_cms"][d_idx])
    abs_d_vz = np.abs(vz_q - vz_d)
    signed_d_vz = vz_d - vz_q
    vz_conflict = ((vz_q * vz_d) < 0.0).astype(np.float32)
    abs_d_decel = np.abs(ch["pre_contact_decel_cms"][q_idx] - ch["pre_contact_decel_cms"][d_idx])
    abs_d_grip = np.abs(ch["grip_open_rate_mms"][q_idx] - ch["grip_open_rate_mms"][d_idx])

    # Layout & target-relative geometry
    d_p_src_xy = np.linalg.norm(ep["p_src_0_cm"][q_ep, :2] - ep["p_src_0_cm"][d_ep, :2], axis=-1)
    d_p_goal_xy = np.linalg.norm(ep["p_goal_0_cm"][q_ep, :2] - ep["p_goal_0_cm"][d_ep, :2], axis=-1)
    d_init_rel_xy = np.linalg.norm(ep["init_rel_xyz_cm"][q_ep, :2] - ep["init_rel_xyz_cm"][d_ep, :2], axis=-1)
    abs_d_obj_goal_dz = np.abs(ch["obj_goal_dz_cm"][q_idx] - ch["obj_goal_dz_cm"][d_idx])
    abs_d_obj_goal_dxy = np.abs(ch["obj_goal_dxy_cm"][q_idx] - ch["obj_goal_dxy_cm"][d_idx])

    # Episode release/grasp trajectories & contact/deceleration
    abs_d_ep_rel_dz = np.abs(ep["ep_rel_dz_cm"][q_ep] - ep["ep_rel_dz_cm"][d_ep])
    signed_d_ep_rel_dz = ep["ep_rel_dz_cm"][d_ep] - ep["ep_rel_dz_cm"][q_ep]
    abs_d_ep_rel_dxy = np.abs(ep["ep_rel_dxy_cm"][q_ep] - ep["ep_rel_dxy_cm"][d_ep])
    abs_d_ep_pre_vz = np.abs(ep["ep_pre_rel_vz_cms"][q_ep] - ep["ep_pre_rel_vz_cms"][d_ep])
    signed_d_ep_pre_vz = ep["ep_pre_rel_vz_cms"][d_ep] - ep["ep_pre_rel_vz_cms"][q_ep]
    abs_d_ep_decel = np.abs(ep["ep_pre_rel_decel_cms"][q_ep] - ep["ep_pre_rel_decel_cms"][d_ep])
    abs_d_contact_before_rel = np.abs(ep["ep_contact_before_rel_s"][q_ep] - ep["ep_contact_before_rel_s"][d_ep])
    abs_d_t_rel = np.abs(ch["time_to_release_s"][q_idx] - ch["time_to_release_s"][d_idx])
    abs_d_t_contact = np.abs(ch["time_to_contact_s"][q_idx] - ch["time_to_contact_s"][d_idx])

    # Relative trajectory RMSEs (cm and cm/s)
    traj_app_rmse = np.sqrt(
        np.mean((ep["traj_approach_ee_src_cm"][q_ep] - ep["traj_approach_ee_src_cm"][d_ep]) ** 2, axis=(-2, -1))
    )
    traj_prerel_rmse = np.sqrt(
        np.mean((ep["traj_pre_rel_cm"][q_ep] - ep["traj_pre_rel_cm"][d_ep]) ** 2, axis=(-2, -1))
    )
    traj_prerel_shape_rmse = np.sqrt(
        np.mean((ep["traj_pre_rel_shape_cm"][q_ep] - ep["traj_pre_rel_shape_cm"][d_ep]) ** 2, axis=(-2, -1))
    )
    traj_prerel_vz_rmse = np.sqrt(
        np.mean((ep["traj_pre_rel_vz_cms"][q_ep] - ep["traj_pre_rel_vz_cms"][d_ep]) ** 2, axis=-1)
    )

    return {
        "raw_dino_cos": raw_cos,
        "dino_v0_cos": v0_cos,
        "cos_ee_3d": cos_ee_3d.astype(np.float32),
        "ang_ee_3d_deg": ang_ee_3d.astype(np.float32),
        "cos_ee_xy": cos_ee_xy.astype(np.float32),
        "opp_xy_dir": (cos_ee_xy < 0.0).astype(np.float32),
        "cos_src_3d": cos_src_3d.astype(np.float32),
        "abs_d_speed_cms": abs_d_speed.astype(np.float32),
        "abs_d_vz_cms": abs_d_vz.astype(np.float32),
        "signed_d_vz_cms": signed_d_vz.astype(np.float32),
        "vz_sign_conflict": vz_conflict,
        "abs_d_decel_cms": abs_d_decel.astype(np.float32),
        "abs_d_grip_mms": abs_d_grip.astype(np.float32),
        "d_p_src_xy_cm": d_p_src_xy.astype(np.float32),
        "d_p_goal_xy_cm": d_p_goal_xy.astype(np.float32),
        "d_init_rel_xy_cm": d_init_rel_xy.astype(np.float32),
        "abs_d_obj_goal_dz_cm": abs_d_obj_goal_dz.astype(np.float32),
        "abs_d_obj_goal_dxy_cm": abs_d_obj_goal_dxy.astype(np.float32),
        "abs_d_ep_rel_dz_cm": abs_d_ep_rel_dz.astype(np.float32),
        "signed_d_ep_rel_dz_cm": signed_d_ep_rel_dz.astype(np.float32),
        "abs_d_ep_rel_dxy_cm": abs_d_ep_rel_dxy.astype(np.float32),
        "abs_d_ep_pre_vz_cms": abs_d_ep_pre_vz.astype(np.float32),
        "signed_d_ep_pre_vz_cms": signed_d_ep_pre_vz.astype(np.float32),
        "abs_d_ep_decel_cms": abs_d_ep_decel.astype(np.float32),
        "abs_d_contact_before_rel_s": abs_d_contact_before_rel.astype(np.float32),
        "abs_d_t_rel_s": abs_d_t_rel.astype(np.float32),
        "abs_d_t_contact_s": abs_d_t_contact.astype(np.float32),
        "traj_app_ee_src_rmse_cm": traj_app_rmse.astype(np.float32),
        "traj_prerel_rmse_cm": traj_prerel_rmse.astype(np.float32),
        "traj_prerel_shape_rmse_cm": traj_prerel_shape_rmse.astype(np.float32),
        "traj_prerel_vz_rmse_cms": traj_prerel_vz_rmse.astype(np.float32),
    }


def _within_query_ols_cluster_se(
    y: np.ndarray,
    X: np.ndarray,
    q_ids: np.ndarray,
    cluster_ids: np.ndarray,
    col_names: List[str],
) -> Dict[str, Any]:
    """Within-query demeaned OLS with Liang-Zeger cluster-robust standard errors (clustered by query episode)."""
    # Exact within-query demeaning
    uniq_q, inv_q = np.unique(q_ids, return_inverse=True)
    n_q = len(uniq_q)
    cnt = np.bincount(inv_q).astype(np.float64)

    y_sum = np.bincount(inv_q, weights=y)
    y_dm = y - (y_sum / cnt)[inv_q]

    p = X.shape[1]
    X_dm = np.empty_like(X, dtype=np.float64)
    for j in range(p):
        xj_sum = np.bincount(inv_q, weights=X[:, j])
        X_dm[:, j] = X[:, j] - (xj_sum / cnt)[inv_q]

    # Drop any near-constant columns safely via pseudoinverse
    XtX = X_dm.T @ X_dm
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (X_dm.T @ y_dm)
    resid = y_dm - X_dm @ beta

    ss_tot = float(np.sum(y_dm ** 2))
    ss_res = float(np.sum(resid ** 2))
    r2_within = 1.0 - ss_res / max(ss_tot, 1e-12)

    # Cluster-robust sandwich covariance (clustered by query episode!)
    uniq_cl, inv_cl = np.unique(cluster_ids, return_inverse=True)
    G = len(uniq_cl)
    scores = X_dm * resid[:, None]  # (n, p)
    meat = np.zeros((p, p), dtype=np.float64)
    cl_scores = np.zeros((G, p), dtype=np.float64)
    for j in range(p):
        cl_scores[:, j] = np.bincount(inv_cl, weights=scores[:, j], minlength=G)
    meat = cl_scores.T @ cl_scores
    n_obs = len(y_dm)
    dof_scale = (G / max(G - 1, 1)) * ((n_obs - 1) / max(n_obs - n_q - p, 1))
    vcov = dof_scale * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(vcov), 1e-18))
    t_stat = beta / se
    p_val = 2.0 * student_t.sf(np.abs(t_stat), df=max(G - 1, 1))

    coefs = {}
    for j, cn in enumerate(col_names):
        pv = float(p_val[j])
        coefs[cn] = {
            "beta": round(float(beta[j]), 5),
            "se": round(float(se[j]), 5),
            "t": round(float(t_stat[j]), 2),
            "p": float(f"{pv:.3e}") if pv < 1e-3 else round(pv, 6),
        }
    return {
        "n_pairs": int(n_obs),
        "n_queries": int(n_q),
        "n_clusters": int(G),
        "r2_within": round(float(r2_within), 4),
        "coefs": coefs,
    }


@torch.inference_mode()
def _select_router_top1_within_cands(
    model_key: str,
    mcache: Dict[str, Any],
    q_valid: np.ndarray,
    cand_mat: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Given `(Q, M_max)` candidate chunk indices (-1 padded), select Top-1 donor per query via model's Router."""
    rk = mcache["router_kind"]
    Q, M_max = cand_mat.shape
    out = np.full(Q, -1, dtype=np.int32)
    valid_row = cand_mat[:, 0] >= 0
    rows = np.where(valid_row)[0]
    if len(rows) == 0:
        return out

    bs = 512
    if rk in ("d2_chunk", "d41_chunk", "d43_chunk"):
        qn = mcache["q_router"].to(device=device, dtype=torch.float32)
        kn = mcache["k_router"].to(device=device, dtype=torch.float32)
        for s0 in range(0, len(rows), bs):
            r_sub = rows[s0 : s0 + bs]
            qi = torch.from_numpy(q_valid[r_sub].astype(np.int64)).to(device)
            ci = torch.from_numpy(cand_mat[r_sub].astype(np.int64)).to(device)
            v = ci >= 0
            ci_s = ci.clamp_min(0)
            # (B, 1, D) x (B, M, D)
            sc = (qn[qi][:, None, :] * kn[ci_s]).sum(dim=-1).masked_fill(~v, -1e9)
            best = sc.argmax(dim=-1)
            picked = torch.gather(ci_s, dim=-1, index=best[:, None]).squeeze(-1)
            out[r_sub] = picked.cpu().numpy().astype(np.int32)
    else:
        # Active-cell router: aggregate 8 active cells' softmax weight per candidate clip -> argmax clip!
        q_cell = mcache["q_cell"].to(device=device, dtype=torch.float16)  # (N, 8, D)
        k_cell = mcache["k_cell"].to(device=device, dtype=torch.float16)  # (N, 8, D)
        inv_t = 1.0 / float(mcache["router_temp"])
        for s0 in range(0, len(rows), bs):
            r_sub = rows[s0 : s0 + bs]
            B = len(r_sub)
            qi = torch.from_numpy(q_valid[r_sub].astype(np.int64)).to(device)
            ci = torch.from_numpy(cand_mat[r_sub].astype(np.int64)).to(device)
            v = ci >= 0  # (B, M)
            ci_s = ci.clamp_min(0)
            qb = q_cell[qi]                                    # (B, 8, D)
            kb = k_cell[ci_s].reshape(B, M_max * 8, -1)        # (B, M*8, D)
            sc = torch.bmm(qb, kb.transpose(1, 2)).float() * inv_t  # (B, 8, M*8)
            vc = v[:, None, :, None].expand(B, 8, M_max, 8).reshape(B, 8, M_max * 8)
            sc = sc.masked_fill(~vc, -1e9)
            w = torch.softmax(sc, dim=-1).reshape(B, 8, M_max, 8).sum(dim=(1, 3))  # (B, M)
            w = w.masked_fill(~v, -1e9)
            best = w.argmax(dim=-1)
            picked = torch.gather(ci_s, dim=-1, index=best[:, None]).squeeze(-1)
            out[r_sub] = picked.cpu().numpy().astype(np.int32)
    return out


def evaluate_model_part3(
    model_key: str,
    meta: Dict[str, Any],
    pair_sets: Dict[str, Any],
    reg_feats: Dict[str, np.ndarray],
    device: torch.device,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    ch = meta["ch"]
    mcache = torch.load(D63_CACHE_DIR / f"model_{model_key}.pt", map_location="cpu", weights_only=False)
    ev = PairLossEvaluator(model_key, meta, mcache, device=device, use_d43_corr=True)

    q_valid = pair_sets["q_valid"]
    Q = len(q_valid)
    st_q = ch["macro_stage"][q_valid]
    bib_q = ch["is_bib"][q_valid]
    sp_q = ch["split"][q_valid]

    null_l = ev.null_loss[q_valid]
    null_m = ev.null_mse[q_valid]
    self_l = ev.self_loss[q_valid]
    self_m = ev.self_mse[q_valid]
    tgt_v = ev.tgt_var[q_valid]

    # ---------- 3A. Forced 4-Category Donor Replacement ----------
    # Regime 1: Random same-stage donor within each category (R=3 draws)
    forced_rand = pair_sets["forced_rand"]
    rand_loss: Dict[str, np.ndarray] = {}
    rand_mse: Dict[str, np.ndarray] = {}
    for cn, dmat in forced_rand.items():
        R = dmat.shape[1]
        l_acc = np.full((Q, R), np.nan, dtype=np.float32)
        m_acc = np.full((Q, R), np.nan, dtype=np.float32)
        for r in range(R):
            ok = dmat[:, r] >= 0
            if ok.any():
                lv, mv = ev.eval_pairs(q_valid[ok], dmat[ok, r])
                l_acc[ok, r] = lv
                m_acc[ok, r] = mv
        rand_loss[cn] = np.nanmean(l_acc, axis=1)
        rand_mse[cn] = np.nanmean(m_acc, axis=1)

    shuf_l = rand_loss["Donor_Shuffle"]

    # Regime 2: Equal-budget Router-selected Top-1 within each category (bal3 & bal4)
    bal3_top1_loss: Dict[str, np.ndarray] = {}
    bal3_top1_mse: Dict[str, np.ndarray] = {}
    for cn in ("SS_DG", "DS_SG", "DS_DG"):
        d_pick = _select_router_top1_within_cands(model_key, mcache, q_valid, pair_sets["bal3_cands"][cn], device)
        lv = np.full(Q, np.nan, dtype=np.float32)
        mv = np.full(Q, np.nan, dtype=np.float32)
        ok = d_pick >= 0
        if ok.any():
            lv[ok], mv[ok] = ev.eval_pairs(q_valid[ok], d_pick[ok])
        bal3_top1_loss[cn] = lv
        bal3_top1_mse[cn] = mv

    bal4_top1_loss: Dict[str, np.ndarray] = {}
    bal4_top1_mse: Dict[str, np.ndarray] = {}
    for cn in ("SS_SG", "SS_DG", "DS_SG", "DS_DG"):
        d_pick = _select_router_top1_within_cands(model_key, mcache, q_valid, pair_sets["bal4_cands"][cn], device)
        lv = np.full(Q, np.nan, dtype=np.float32)
        mv = np.full(Q, np.nan, dtype=np.float32)
        ok = d_pick >= 0
        if ok.any():
            lv[ok], mv[ok] = ev.eval_pairs(q_valid[ok], d_pick[ok])
        bal4_top1_loss[cn] = lv
        bal4_top1_mse[cn] = mv

    # Also evaluate actual Router Top-1 (`nat_all`) and bare `z_op_cos` Top-1 (`nat_all`)
    r_router = torch.load(D63_CACHE_DIR / f"routing_{model_key}_router.pt", map_location="cpu", weights_only=False)
    r_zop = torch.load(D63_CACHE_DIR / f"routing_{model_key}_z_op_cos.pt", map_location="cpu", weights_only=False)
    d_act_router = r_router["nat_all"]["top1_idx"][q_valid]
    d_act_zop = r_zop["nat_all"]["top1_idx"][q_valid]
    act_router_l, act_router_m = ev.eval_pairs(q_valid, d_act_router)
    act_zop_l, act_zop_m = ev.eval_pairs(q_valid, d_act_zop)

    def _summarize_cond_dict(
        l_map: Dict[str, np.ndarray],
        m_map: Dict[str, np.ndarray],
        mask: np.ndarray,
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        stage_slices = [("overall", np.ones(Q, dtype=bool))] + [(STAGE_NAMES[s], st_q == s) for s in range(5)]
        for sname, smask in stage_slices:
            m_base = mask & smask
            if not m_base.any():
                continue
            srec: Dict[str, Any] = {"n_total": int(m_base.sum()), "conditions": {}}
            for cn in l_map:
                lv = l_map[cn]
                mv = m_map[cn]
                ok = m_base & np.isfinite(lv)
                if not ok.any():
                    continue
                gain_null = null_l[ok] - lv[ok]
                gain_shuf = shuf_l[ok] - lv[ok]
                r2 = 1.0 - float(mv[ok].mean()) / max(float(tgt_v[ok].mean()), 1e-8)
                srec["conditions"][cn] = {
                    "n": int(ok.sum()),
                    "pred_loss": round(float(lv[ok].mean()), 5),
                    "pred_r2": round(float(r2), 4),
                    "gain_vs_null": round(float(gain_null.mean()), 5),
                    "gain_vs_shuf": round(float(gain_shuf.mean()), 5),
                }
            out[sname] = srec
        return out

    all_rand_l = {
        "Self": self_l,
        "ST_CrossEp": rand_loss["ST_CrossEp"],
        "SS_SG": rand_loss["SS_SG"],
        "SS_DG": rand_loss["SS_DG"],
        "DS_SG": rand_loss["DS_SG"],
        "DS_DG": rand_loss["DS_DG"],
        "DS_sameGL_oppBib": rand_loss["DS_sameGL_oppBib"],
        "Router_Actual_T1": act_router_l,
        "ZopCos_Actual_T1": act_zop_l,
        "Null": null_l,
        "Donor_Shuffle": shuf_l,
    }
    all_rand_m = {
        "Self": self_m,
        "ST_CrossEp": rand_mse["ST_CrossEp"],
        "SS_SG": rand_mse["SS_SG"],
        "SS_DG": rand_mse["SS_DG"],
        "DS_SG": rand_mse["DS_SG"],
        "DS_DG": rand_mse["DS_DG"],
        "DS_sameGL_oppBib": rand_mse["DS_sameGL_oppBib"],
        "Router_Actual_T1": act_router_m,
        "ZopCos_Actual_T1": act_zop_m,
        "Null": null_m,
        "Donor_Shuffle": rand_mse["Donor_Shuffle"],
    }

    part3a = {
        "rand_same_stage": {
            "all": _summarize_cond_dict(all_rand_l, all_rand_m, np.ones(Q, dtype=bool)),
            "bib": _summarize_cond_dict(all_rand_l, all_rand_m, bib_q),
            "non_bib": _summarize_cond_dict(all_rand_l, all_rand_m, ~bib_q),
            "ss_sg_covered": _summarize_cond_dict(all_rand_l, all_rand_m, np.isfinite(rand_loss["SS_SG"])),
        },
        "router_bal3_top1": {
            "all": _summarize_cond_dict(bal3_top1_loss, bal3_top1_mse, np.ones(Q, dtype=bool)),
            "bib": _summarize_cond_dict(bal3_top1_loss, bal3_top1_mse, bib_q),
            "non_bib": _summarize_cond_dict(bal3_top1_loss, bal3_top1_mse, ~bib_q),
        },
        "router_bal4_top1": {
            "ss_sg_covered": _summarize_cond_dict(bal4_top1_loss, bal4_top1_mse, np.isfinite(bal4_top1_loss["SS_SG"])),
        },
        "paired_tests": {
            "grasp_rand_SSDG_vs_DSDG": _paired_wilcoxon(
                (null_l - rand_loss["SS_DG"])[st_q == 1], (null_l - rand_loss["DS_DG"])[st_q == 1]
            ),
            "grasp_rand_SSDG_vs_DSSG": _paired_wilcoxon(
                (null_l - rand_loss["SS_DG"])[st_q == 1], (null_l - rand_loss["DS_SG"])[st_q == 1]
            ),
            "release_rand_DSSG_vs_DSDG": _paired_wilcoxon(
                (null_l - rand_loss["DS_SG"])[st_q == 3], (null_l - rand_loss["DS_DG"])[st_q == 3]
            ),
            "release_rand_DSSG_vs_SSDG": _paired_wilcoxon(
                (null_l - rand_loss["DS_SG"])[st_q == 3], (null_l - rand_loss["SS_DG"])[st_q == 3]
            ),
            "release_bal3_DSSG_vs_DSDG": _paired_wilcoxon(
                (null_l - bal3_top1_loss["DS_SG"])[st_q == 3], (null_l - bal3_top1_loss["DS_DG"])[st_q == 3]
            ),
            "grasp_bal3_SSDG_vs_DSDG": _paired_wilcoxon(
                (null_l - bal3_top1_loss["SS_DG"])[st_q == 1], (null_l - bal3_top1_loss["DS_DG"])[st_q == 1]
            ),
            "release_RouterActual_vs_ZopCosActual": _paired_wilcoxon(
                (null_l - act_router_l)[st_q == 3], (null_l - act_zop_l)[st_q == 3]
            ),
            "overall_RouterActual_vs_ZopCosActual": _paired_wilcoxon(
                null_l - act_router_l, null_l - act_zop_l
            ),
        },
    }

    # ---------- 3B. Controlled Partial-Effect Regression ----------
    reg_q = pair_sets["reg_q"]
    reg_d = pair_sets["reg_d"]
    reg_l, _ = ev.eval_pairs(reg_q, reg_d)
    reg_gain = ev.null_loss[reg_q] - reg_l  # Outcome Y: Reuse Gain vs Null

    reg_st = ch["macro_stage"][reg_q]
    reg_q_ep = ch["ep_idx"][reg_q]
    i_ss = (ch["src_loc_id"][reg_q] == ch["src_loc_id"][reg_d]).astype(np.float64)
    i_sg = (ch["goal_exact_id"][reg_q] == ch["goal_exact_id"][reg_d]).astype(np.float64)
    i_sgl = (ch["goal_loc_id"][reg_q] == ch["goal_loc_id"][reg_d]).astype(np.float64)
    i_sbib = (ch["is_bib"][reg_q] == ch["is_bib"][reg_d]).astype(np.float64)

    vis_cols = ["raw_dino_cos", "dino_v0_cos"]
    mot_cols = ["cos_ee_3d", "cos_ee_xy", "cos_src_3d", "abs_d_speed_cms", "abs_d_vz_cms", "abs_d_decel_cms", "abs_d_grip_mms"]
    lay_cols = ["d_p_src_xy_cm", "d_p_goal_xy_cm", "d_init_rel_xy_cm", "abs_d_obj_goal_dz_cm", "abs_d_obj_goal_dxy_cm"]

    def _stack(cols: List[str], mask: np.ndarray) -> np.ndarray:
        return np.column_stack([reg_feats[c][mask].astype(np.float64) for c in cols])

    part3b: Dict[str, Any] = {}
    for st_id, st_name in ((0, "approach"), (1, "grasp"), (2, "carry"), (3, "release")):
        m = reg_st == st_id
        y_m = reg_gain[m].astype(np.float64)
        q_m = reg_q[m]
        cl_m = reg_q_ep[m]
        X_role = np.column_stack([i_ss[m], i_sg[m]])
        X_vis = _stack(vis_cols, m)
        X_mot = _stack(mot_cols, m)
        X_lay = _stack(lay_cols, m)

        m0 = _within_query_ols_cluster_se(y_m, X_role, q_m, cl_m, ["I_SS", "I_SG"])
        m1 = _within_query_ols_cluster_se(y_m, np.hstack([X_role, X_vis]), q_m, cl_m, ["I_SS", "I_SG"] + vis_cols)
        m2 = _within_query_ols_cluster_se(
            y_m, np.hstack([X_role, X_vis, X_mot]), q_m, cl_m, ["I_SS", "I_SG"] + vis_cols + mot_cols
        )
        m3 = _within_query_ols_cluster_se(
            y_m,
            np.hstack([X_role, X_vis, X_mot, X_lay]),
            q_m,
            cl_m,
            ["I_SS", "I_SG"] + vis_cols + mot_cols + lay_cols,
        )
        m3_ctrl_only = _within_query_ols_cluster_se(
            y_m,
            np.hstack([X_vis, X_mot, X_lay]),
            q_m,
            cl_m,
            vis_cols + mot_cols + lay_cols,
        )
        # Also test goal_loc vs goal_exact separation under full controls
        X_role_loc = np.column_stack([i_ss[m], i_sgl[m], i_sg[m], i_sbib[m]])
        m3_loc = _within_query_ols_cluster_se(
            y_m,
            np.hstack([X_role_loc, X_vis, X_mot, X_lay]),
            q_m,
            cl_m,
            ["I_SS", "I_same_goal_loc", "I_same_goal_exact", "I_same_bib"] + vis_cols + mot_cols + lay_cols,
        )

        # Matched-bin non-parametric check: high visual+motion matched pairs (top 33% raw_dino_cos & cos_ee_3d > 0.5)
        rc_m = reg_feats["raw_dino_cos"][m]
        ce_m = reg_feats["cos_ee_3d"][m]
        rc_thr = np.percentile(rc_m, 67)
        matched = (rc_m >= rc_thr) & (ce_m >= 0.5)
        m_ssdg = matched & (i_ss[m] == 1) & (i_sg[m] == 0)
        m_dssg = matched & (i_ss[m] == 0) & (i_sg[m] == 1)
        m_dsdg = matched & (i_ss[m] == 0) & (i_sg[m] == 0)

        part3b[st_name] = {
            "M0_unadjusted": m0,
            "M1_ctrl_visual": m1,
            "M2_ctrl_vis_motion": m2,
            "M3_ctrl_full": m3,
            "M3_ctrl_only_r2": m3_ctrl_only["r2_within"],
            "role_incremental_r2_after_full_ctrl": round(m3["r2_within"] - m3_ctrl_only["r2_within"], 5),
            "M3_goal_loc_vs_exact": {
                "r2_within": m3_loc["r2_within"],
                "coefs": {k: m3_loc["coefs"][k] for k in ("I_SS", "I_same_goal_loc", "I_same_goal_exact", "I_same_bib")},
            },
            "matched_high_vis_mot_means": {
                "n_ssdg": int(m_ssdg.sum()),
                "n_dssg": int(m_dssg.sum()),
                "n_dsdg": int(m_dsdg.sum()),
                "gain_ssdg": round(float(y_m[m_ssdg].mean()), 5) if m_ssdg.any() else None,
                "gain_dssg": round(float(y_m[m_dssg].mean()), 5) if m_dssg.any() else None,
                "gain_dsdg": round(float(y_m[m_dsdg].mean()), 5) if m_dsdg.any() else None,
            },
        }

    # ---------- 3C. Physical Compatibility Sensitivity of `forward_pred` Reuse Gain ----------
    phys_corr_keys = [
        "raw_dino_cos",
        "ang_ee_3d_deg",
        "abs_d_speed_cms",
        "abs_d_vz_cms",
        "abs_d_decel_cms",
        "d_p_src_xy_cm",
        "d_p_goal_xy_cm",
        "traj_app_ee_src_rmse_cm",
        "traj_prerel_rmse_cm",
        "traj_prerel_shape_rmse_cm",
        "traj_prerel_vz_rmse_cms",
        "abs_d_ep_rel_dz_cm",
        "abs_d_ep_rel_dxy_cm",
        "abs_d_ep_pre_vz_cms",
        "abs_d_ep_decel_cms",
        "abs_d_contact_before_rel_s",
        "abs_d_t_rel_s",
        "abs_d_t_contact_s",
    ]

    def _corr_table(mask: np.ndarray) -> Dict[str, Any]:
        out: Dict[str, Any] = {"n": int(mask.sum())}
        if mask.sum() < 20:
            return out
        # Compute within-query demeaned Gain correlation so query difficulty doesn't confound!
        ym = reg_gain[mask]
        qm = reg_q[mask]
        _, inv = np.unique(qm, return_inverse=True)
        cnt = np.bincount(inv).astype(np.float64)
        ym_dm = ym - (np.bincount(inv, weights=ym) / cnt)[inv]
        for k in phys_corr_keys:
            xm = reg_feats[k][mask]
            r_raw, _ = spearmanr(ym, xm)
            r_dm, p_dm = spearmanr(ym_dm, xm)
            out[k] = {
                "rho_raw": round(float(r_raw), 4) if np.isfinite(r_raw) else 0.0,
                "rho_within_q": round(float(r_dm), 4) if np.isfinite(r_dm) else 0.0,
                "p_within_q": float(f"{p_dm:.3e}") if p_dm < 1e-3 else round(float(p_dm), 6),
            }
        return out

    part3c_gain_sens = {
        "grasp_all_pairs": _corr_table(reg_st == 1),
        "release_all_pairs": _corr_table(reg_st == 3),
        "release_within_DSSG": _corr_table((reg_st == 3) & (i_sg == 1) & (i_ss == 0)),
        "release_bib_queries": _corr_table((reg_st == 3) & ch["is_bib"][reg_q]),
    }

    # ---------- 3D. BiB vs Non-BiB & 4-Level Execution Precision Asymmetry ----------
    # Reversible same-goal-loc BiB <-> Non-BiB pairs at release
    ab_q = pair_sets["asym_bib_q"]
    ab_d = pair_sets["asym_nb_d"]
    l_bib_from_nb, _ = ev.eval_pairs(ab_q, ab_d)
    l_nb_from_bib, _ = ev.eval_pairs(ab_d, ab_q)
    g_bib_from_nb = ev.null_loss[ab_q] - l_bib_from_nb
    g_nb_from_bib = ev.null_loss[ab_d] - l_nb_from_bib

    # Also evaluate BiB <- BiB (DS_SG) & Non-BiB <- Non-BiB (DS_SG) on exact release chunks for 2x2 comparison
    rel_bib_m = (st_q == 3) & bib_q
    rel_nb_m = (st_q == 3) & (~bib_q)
    g_bib_from_bib_dssg = (null_l - rand_loss["DS_SG"])[rel_bib_m]
    g_nb_from_nb_dssg = (null_l - rand_loss["DS_SG"])[rel_nb_m]
    g_bib_from_nb_samegl = (null_l - rand_loss["DS_sameGL_oppBib"])[rel_bib_m]
    g_nb_from_bib_samegl = (null_l - rand_loss["DS_sameGL_oppBib"])[rel_nb_m]

    # 4x4 precision-level directed Reuse Gain matrix at release
    prec_names = meta["vocab"]["prec_group_names"]
    prec_gain_mat = {}
    for pq in range(4):
        prec_gain_mat[prec_names[pq]] = {}
        for pd in range(4):
            ql, dl = pair_sets["prec_pairs"][(pq, pd)]
            if len(ql) == 0:
                prec_gain_mat[prec_names[pq]][prec_names[pd]] = None
                continue
            lp, _ = ev.eval_pairs(ql, dl)
            gp = ev.null_loss[ql] - lp
            prec_gain_mat[prec_names[pq]][prec_names[pd]] = {
                "n": int(len(ql)),
                "gain_vs_null": round(float(gp.mean()), 5),
                "pred_loss": round(float(lp.mean()), 5),
            }

    # Router 4x4 precision-level flow matrix at release (`nat_all`)
    rel_all_idx = np.where(ch["macro_stage"] == 3)[0]
    t1_rel = r_router["nat_all"]["top1_idx"][rel_all_idx]
    q_prec_rel = ch["prec_group_id"][rel_all_idx]
    d_prec_rel = ch["prec_group_id"][t1_rel]
    router_prec_flow = {}
    for pq in range(4):
        m_pq = q_prec_rel == pq
        router_prec_flow[prec_names[pq]] = {
            prec_names[pd]: round(100.0 * float((d_prec_rel[m_pq] == pd).mean()), 2) if m_pq.any() else None
            for pd in range(4)
        }

    part3d = {
        "reversible_same_goal_loc_release": {
            "n_pairs": int(len(ab_q)),
            "gain_bib_from_nb": round(float(g_bib_from_nb.mean()), 5),
            "gain_nb_from_bib": round(float(g_nb_from_bib.mean()), 5),
            "paired_diff_bib_minus_nb": _paired_wilcoxon(g_bib_from_nb, g_nb_from_bib),
        },
        "release_2x2_same_goal_loc": {
            "bib_from_bib_exact_DSSG": round(float(np.nanmean(g_bib_from_bib_dssg)), 5),
            "bib_from_nb_sameGL": round(float(np.nanmean(g_bib_from_nb_samegl)), 5),
            "nb_from_nb_exact_DSSG": round(float(np.nanmean(g_nb_from_nb_dssg)), 5),
            "nb_from_bib_sameGL": round(float(np.nanmean(g_nb_from_bib_samegl)), 5),
            "bib_exact_vs_sameGL_oppBib": _paired_wilcoxon(g_bib_from_bib_dssg, g_bib_from_nb_samegl),
            "nb_exact_vs_sameGL_oppBib": _paired_wilcoxon(g_nb_from_nb_dssg, g_nb_from_bib_samegl),
        },
        "precision_4x4_gain_release": prec_gain_mat,
        "precision_4x4_router_top1_flow_pct": router_prec_flow,
    }

    ev.close()
    del mcache
    print(
        f"  [{model_key:13s}] Grasp rand Gain (SS_DG/DS_DG)={part3a['rand_same_stage']['all']['grasp']['conditions']['SS_DG']['gain_vs_null']:+.4f}/{part3a['rand_same_stage']['all']['grasp']['conditions']['DS_DG']['gain_vs_null']:+.4f} "
        f"| Rel rand Gain (DS_SG/DS_DG)={part3a['rand_same_stage']['all']['release']['conditions']['DS_SG']['gain_vs_null']:+.4f}/{part3a['rand_same_stage']['all']['release']['conditions']['DS_DG']['gain_vs_null']:+.4f} "
        f"| FullCtrl β_SS(grasp)={part3b['grasp']['M3_ctrl_full']['coefs']['I_SS']['beta']:+.4f} β_SG(rel)={part3b['release']['M3_ctrl_full']['coefs']['I_SG']['beta']:+.4f} "
        f"| BiB←NB vs NB←BiB={part3d['reversible_same_goal_loc_release']['gain_bib_from_nb']:+.4f}/{part3d['reversible_same_goal_loc_release']['gain_nb_from_bib']:+.4f} ({time.monotonic()-t0:.1f}s)",
        flush=True,
    )
    return {
        "label": MODEL_SPECS[model_key]["label"],
        "part3a_forced_replacement": part3a,
        "part3b_controlled_regression": part3b,
        "part3c_gain_phys_sensitivity": part3c_gain_sens,
        "part3d_bib_precision_asymmetry": part3d,
    }


def compute_shared_physical_compatibility_tables(meta: Dict[str, Any], pair_sets: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Compute physical compatibility tables for Grasp & Release across the 4 donor categories and all models' Top-1."""
    ch = meta["ch"]
    q_valid = pair_sets["q_valid"]
    st_q = ch["macro_stage"][q_valid]
    bib_q = ch["is_bib"][q_valid]

    grasp_keys = [
        "raw_dino_cos",
        "traj_app_ee_src_rmse_cm",
        "ang_ee_3d_deg",
        "opp_xy_dir",
        "abs_d_vz_cms",
        "abs_d_speed_cms",
        "abs_d_decel_cms",
        "d_p_src_xy_cm",
    ]
    rel_keys = [
        "raw_dino_cos",
        "traj_prerel_rmse_cm",
        "traj_prerel_shape_rmse_cm",
        "traj_prerel_vz_rmse_cms",
        "abs_d_ep_rel_dz_cm",
        "signed_d_ep_rel_dz_cm",
        "abs_d_ep_rel_dxy_cm",
        "abs_d_ep_pre_vz_cms",
        "signed_d_ep_pre_vz_cms",
        "vz_sign_conflict",
        "abs_d_ep_decel_cms",
        "abs_d_contact_before_rel_s",
        "abs_d_t_contact_s",
        "abs_d_t_rel_s",
        "ang_ee_3d_deg",
        "d_p_goal_xy_cm",
    ]

    def _summ(q_arr: np.ndarray, d_arr: np.ndarray, keys: List[str]) -> Dict[str, float]:
        if len(q_arr) == 0:
            return {"n": 0}
        pf = compute_pair_physical_and_visual_features(q_arr, d_arr, meta, device=device)
        out = {"n": int(len(q_arr))}
        for k in keys:
            out[k] = round(float(np.nanmean(pf[k])), 4)
        return out

    out: Dict[str, Any] = {"by_category_rand_same_stage": {"grasp": {}, "release": {}, "release_bib": {}, "release_non_bib": {}}, "by_model_top1": {"grasp": {}, "release": {}, "release_bib": {}}}
    forced_rand = pair_sets["forced_rand"]

    for cn in ("ST_CrossEp", "SS_SG", "SS_DG", "DS_SG", "DS_DG", "DS_sameGL_oppBib"):
        d0 = forced_rand[cn][:, 0]
        # Grasp
        mg = (st_q == 1) & (d0 >= 0)
        out["by_category_rand_same_stage"]["grasp"][cn] = _summ(q_valid[mg], d0[mg], grasp_keys)
        # Release all / BiB / Non-BiB
        mr = (st_q == 3) & (d0 >= 0)
        out["by_category_rand_same_stage"]["release"][cn] = _summ(q_valid[mr], d0[mr], rel_keys)
        mr_b = mr & bib_q
        mr_nb = mr & (~bib_q)
        out["by_category_rand_same_stage"]["release_bib"][cn] = _summ(q_valid[mr_b], d0[mr_b], rel_keys)
        out["by_category_rand_same_stage"]["release_non_bib"][cn] = _summ(q_valid[mr_nb], d0[mr_nb], rel_keys)

    # Actual Top-1 physical compatibility for all 8 models (Router & bare z_op_cos / raw_cos)
    all_ch_pairs = [("raw_125hz", "raw_cos"), ("lam_base", "z_op_cos")]
    for mk in REUSE_MODELS:
        all_ch_pairs.append((mk, "router"))
        all_ch_pairs.append((mk, "z_op_cos"))
        if MODEL_SPECS[mk].get("has_pz_router"):
            all_ch_pairs.append((mk, "router_pz"))

    all_grasp = np.where(ch["macro_stage"] == 1)[0]
    all_rel = np.where(ch["macro_stage"] == 3)[0]
    all_rel_bib = all_rel[ch["is_bib"][all_rel]]

    for mk, cn in all_ch_pairs:
        r = torch.load(D63_CACHE_DIR / f"routing_{mk}_{cn}.pt", map_location="cpu", weights_only=False)
        t1 = r["nat_all"]["top1_idx"]
        key = f"{mk}:{cn}"
        out["by_model_top1"]["grasp"][key] = _summ(all_grasp, t1[all_grasp], grasp_keys)
        out["by_model_top1"]["release"][key] = _summ(all_rel, t1[all_rel], rel_keys)
        out["by_model_top1"]["release_bib"][key] = _summ(all_rel_bib, t1[all_rel_bib], rel_keys)

    return out


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D6.3 Part 3: Reuse effectiveness, controlled regression & physical compatibility")
    p.add_argument("--models", nargs="+", default=["all"])
    p.add_argument("--merge", action="store_true", help="Merge per-model JSON shards + shared physical tables into part3_summary.json")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()

    meta = torch.load(D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    pair_sets = build_part3_pair_sets(meta, seed=args.seed)

    if args.merge:
        phys_compat = compute_shared_physical_compatibility_tables(meta, pair_sets, device=device)
        models_out = {}
        for mk in REUSE_MODELS:
            sp = D63_PART3_DIR / f"part3_{mk}.json"
            assert sp.is_file(), f"Missing {sp}"
            import json
            models_out[mk] = json.loads(sp.read_text())
        merged = {
            "meta": {
                "n_valid_chunks": int(len(pair_sets["q_valid"])),
                "n_reg_pairs": int(len(pair_sets["reg_q"])),
                "n_asym_same_gl_pairs": int(len(pair_sets["asym_bib_q"])),
            },
            "physical_compatibility": phys_compat,
            "models": models_out,
        }
        out_p = D63_PART3_DIR / "part3_summary.json"
        atomic_write_json(merged, out_p)
        print(f"[D6.3 Part 3 MERGE DONE] Saved -> {out_p} ({time.monotonic()-t0:.1f}s)", flush=True)
        return

    # Precompute regression pair physical/visual covariates once on GPU
    reg_feats = compute_pair_physical_and_visual_features(pair_sets["reg_q"], pair_sets["reg_d"], meta, device=device)
    target_models = REUSE_MODELS if "all" in args.models else args.models
    for mk in target_models:
        res = evaluate_model_part3(mk, meta, pair_sets, reg_feats, device=device)
        atomic_write_json(res, D63_PART3_DIR / f"part3_{mk}.json")

    print(f"[D6.3 Part 3 worker DONE] {target_models} in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
