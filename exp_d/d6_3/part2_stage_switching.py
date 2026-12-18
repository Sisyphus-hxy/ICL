#!/usr/bin/env python3
"""D6.3 Part 2: Stage-Switching Capability Along Full Trajectories.

Computes for ALL 8 models x ALL channels under BOTH:
  - Natural All-Stage (`nat_all`) and Natural Same-Stage (`nat_same`)
  - Balanced 3-Way All-Stage (`bal3_all`) and Balanced 3-Way Same-Stage (`bal3_same`)

Produces:
  1. Full-trajectory routing weight curves `w_SS_DG(t)` vs `w_DS_SG(t)` (and Lift-adjusted preference):
       - Piecewise event-warped phase axis `u in [0, 3]`:
           [0..1] approach -> u=1 grasp -> [1..2] carry -> u=2 release -> [2..3] retreat
       - Normalized progress axis `tau in [0, 1]` (21 bins)
       - Event-locked offsets `m - m_grasp in [-4..+4]` and `m - m_release in [-4..+4]`
  2. Per-trajectory switching metrics (computed across all 1,145 covered episodes with both SS_DG & DS_SG,
     and sliced by `all_heldout`, `test_unseen10`, `bib_all`, `non_bib_all`, `bib_test`, `non_bib_test`):
       - `SourcePref_early` : mean_{m <= m_grasp}(w_SS_DG - w_DS_SG)  [+ normalized S_norm & grasp-only]
       - `GoalPref_late`    : mean_{m >= m_release}(w_DS_SG - w_SS_DG) [+ normalized & release-only]
       - `SwitchScore`      : SourcePref_early + GoalPref_late (raw Δw, normalized ΔS_norm, lift-adj ΔS_lift, and G->R)
       - Actual Single-Trajectory Switch Rate:
           * `strict_sign_flip`: SourcePref_early > 0 AND GoalPref_late > 0
           * `robust_margin`   : S_norm_early > 0.10 AND (-S_norm_late) > 0.10
           * `grasp_to_release_flip`: w_SS_DG(m_grasp) > w_DS_SG(m_grasp) AND w_DS_SG(m_rel) > w_SS_DG(m_rel)
       - Switch Timing `t_switch` (first zero-crossing of `S(m) = w_SS_DG - w_DS_SG` from + to - after start,
         plus piecewise-constant optimal changepoint) relative to true `t_grasp`, `t_release`, `t_contact`,
         and fraction occurring strictly inside `carry` (`t_grasp <= t_switch <= t_release`).
  3. Paired episode-level statistical tests (Wilcoxon + 95% bootstrap CI) comparing:
       - Natural All-Stage vs Same-Stage (isolating stage recognition vs within-stage matching)
       - Actual Router vs own bare `z_op_cos`
       - Reuse models vs `LAM_Base` and `Raw DINO 1.25Hz`
  4. Representative trajectory case records (successful Non-BiB switch, successful BiB switch,
     BiB failure / cross-container confusion case, and Router-vs-z_op divergence case) saved for visualization.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d6_3 import (
    D63_CACHE_DIR,
    D63_PART2_DIR,
    MODEL_ORDER,
    MODEL_SPECS,
    ensure_dirs,
)
from exp_d.d6_3.run_routing_all import channels_for_model


def _paired_stats(a: np.ndarray, b: np.ndarray, seed: int = 42) -> Dict[str, Any]:
    ok = np.isfinite(a) & np.isfinite(b)
    da, db = a[ok], b[ok]
    diff = da - db
    n = int(len(diff))
    if n < 5:
        return {"n": n, "mean_a": None, "mean_b": None, "diff": None, "ci95": None, "p_wilcoxon": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(2000, n))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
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
        "mean_a": round(float(da.mean()), 4),
        "mean_b": round(float(db.mean()), 4),
        "diff": round(float(diff.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_wilcoxon": float(f"{pv:.3e}") if pv < 1e-3 else round(pv, 6),
    }


def _reconstruct_full_arrays(
    pool_res: Dict[str, np.ndarray],
    pool_name: str,
    N: int,
    priors_nat: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(w_ss, w_ds, l_ss, l_ds, valid_chunk)` of length `N` for either natural or balanced pool."""
    w_ss = np.full(N, np.nan, dtype=np.float64)
    w_ds = np.full(N, np.nan, dtype=np.float64)
    l_ss = np.full(N, np.nan, dtype=np.float64)
    l_ds = np.full(N, np.nan, dtype=np.float64)
    valid = np.zeros(N, dtype=bool)

    if pool_name.startswith("nat_"):
        wc = pool_res["w_cat"]
        p_ss = priors_nat[:, 1]
        p_ds = priors_nat[:, 2]
        ok = (p_ss > 0) & (p_ds > 0)
        w_ss[ok] = wc[ok, 1]
        w_ds[ok] = wc[ok, 2]
        l_ss[ok] = wc[ok, 1] / p_ss[ok]
        l_ds[ok] = wc[ok, 2] / p_ds[ok]
        valid = ok
    else:
        q_idx = pool_res["q_idx"]
        wc = pool_res["w_cat"]
        w_ss[q_idx] = wc[:, 1]
        w_ds[q_idx] = wc[:, 2]
        # In bal3, exact random prior for SS_DG and DS_SG is identical (1/3)
        l_ss[q_idx] = wc[:, 1] * 3.0
        l_ds[q_idx] = wc[:, 2] * 3.0
        valid[q_idx] = True

    return w_ss, w_ds, l_ss, l_ds, valid


def _analyze_episode_switching(
    w_ss: np.ndarray,
    w_ds: np.ndarray,
    l_ss: np.ndarray,
    l_ds: np.ndarray,
    valid_ch: np.ndarray,
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute per-episode switching metrics & aligned trajectory curves across all 1,170 episodes."""
    ep = meta["ep"]
    ch = meta["ch"]
    E = len(ep["gid"])
    dt_chunk = 0.8  # 16 raw frames at 20Hz = 0.8s per chunk

    # Per-episode metrics (NaN if episode not covered by both SS_DG & DS_SG)
    ep_cov = np.zeros(E, dtype=bool)
    src_pref_w = np.full(E, np.nan, dtype=np.float64)
    goal_pref_w = np.full(E, np.nan, dtype=np.float64)
    switch_w = np.full(E, np.nan, dtype=np.float64)

    src_pref_norm = np.full(E, np.nan, dtype=np.float64)
    goal_pref_norm = np.full(E, np.nan, dtype=np.float64)
    switch_norm = np.full(E, np.nan, dtype=np.float64)

    src_pref_lift = np.full(E, np.nan, dtype=np.float64)
    goal_pref_lift = np.full(E, np.nan, dtype=np.float64)
    switch_lift = np.full(E, np.nan, dtype=np.float64)

    switch_gr_w = np.full(E, np.nan, dtype=np.float64)
    switch_gr_norm = np.full(E, np.nan, dtype=np.float64)

    flip_strict = np.full(E, np.nan, dtype=np.float64)
    flip_robust = np.full(E, np.nan, dtype=np.float64)
    flip_lift = np.full(E, np.nan, dtype=np.float64)
    flip_gr = np.full(E, np.nan, dtype=np.float64)

    # Switch timing (for episodes that actually flip!)
    sw_t_minus_grasp_s = np.full(E, np.nan, dtype=np.float64)
    sw_t_minus_rel_s = np.full(E, np.nan, dtype=np.float64)
    sw_t_minus_contact_s = np.full(E, np.nan, dtype=np.float64)
    sw_in_carry = np.full(E, np.nan, dtype=np.float64)
    sw_carry_frac = np.full(E, np.nan, dtype=np.float64)
    sw_m_cross = np.full(E, np.nan, dtype=np.float64)
    sw_m_changepoint = np.full(E, np.nan, dtype=np.float64)

    # Event-warped phase grid: u in [0, 3], 31 points (0..1 approach, 1 grasp, 1..2 carry, 2 release, 2..3 retreat)
    u_grid = np.linspace(0.0, 3.0, 31)
    warped_wss = np.full((E, len(u_grid)), np.nan, dtype=np.float64)
    warped_wds = np.full((E, len(u_grid)), np.nan, dtype=np.float64)
    warped_snorm = np.full((E, len(u_grid)), np.nan, dtype=np.float64)
    warped_slift = np.full((E, len(u_grid)), np.nan, dtype=np.float64)

    # Normalized progress grid tau in [0, 1], 21 points
    tau_grid = np.linspace(0.0, 1.0, 21)
    prog_wss = np.full((E, len(tau_grid)), np.nan, dtype=np.float64)
    prog_wds = np.full((E, len(tau_grid)), np.nan, dtype=np.float64)

    # Event-locked offset curves [-4..+4] around m_grasp and m_release
    offs = np.arange(-4, 5)
    grasp_lock_wss = np.full((E, len(offs)), np.nan, dtype=np.float64)
    grasp_lock_wds = np.full((E, len(offs)), np.nan, dtype=np.float64)
    rel_lock_wss = np.full((E, len(offs)), np.nan, dtype=np.float64)
    rel_lock_wds = np.full((E, len(offs)), np.nan, dtype=np.float64)

    eps = 1e-8
    for ei in range(E):
        s0, e0 = int(ep["chunk_start"][ei]), int(ep["chunk_end"][ei])
        M = e0 - s0
        if M < 3 or not valid_ch[s0:e0].all():
            continue
        ep_cov[ei] = True

        mg = int(ep["m_grasp"][ei])
        mr = int(ep["m_release"][ei])
        ws = w_ss[s0:e0]
        wd = w_ds[s0:e0]
        ls = l_ss[s0:e0]
        ld = l_ds[s0:e0]

        diff_w = ws - wd
        s_norm = (ws - wd) / np.maximum(ws + wd, eps)
        s_lift = (ls - ld) / np.maximum(ls + ld, eps)

        early = slice(0, mg + 1)
        late = slice(mr, M)

        sp_w = float(diff_w[early].mean())
        gp_w = float((-diff_w[late]).mean())
        sp_n = float(s_norm[early].mean())
        gp_n = float((-s_norm[late]).mean())
        sp_l = float(s_lift[early].mean())
        gp_l = float((-s_lift[late]).mean())

        src_pref_w[ei] = sp_w
        goal_pref_w[ei] = gp_w
        switch_w[ei] = sp_w + gp_w

        src_pref_norm[ei] = sp_n
        goal_pref_norm[ei] = gp_n
        switch_norm[ei] = sp_n + gp_n

        src_pref_lift[ei] = sp_l
        goal_pref_lift[ei] = gp_l
        switch_lift[ei] = sp_l + gp_l

        switch_gr_w[ei] = float(diff_w[mg] - diff_w[mr])
        switch_gr_norm[ei] = float(s_norm[mg] - s_norm[mr])

        fl_strict = (sp_w > 0.0) and (gp_w > 0.0)
        fl_robust = (sp_n > 0.10) and (gp_n > 0.10)
        fl_lift = (sp_l > 0.0) and (gp_l > 0.0)
        fl_gr = (diff_w[mg] > 0.0) and (diff_w[mr] < 0.0)

        flip_strict[ei] = float(fl_strict)
        flip_robust[ei] = float(fl_robust)
        flip_lift[ei] = float(fl_lift)
        flip_gr[ei] = float(fl_gr)

        # Piecewise-constant 1-changepoint estimate on s_norm (best split k in [1..M-1] maximizing left_mean - right_mean)
        best_sse = np.inf
        best_k = 1
        for k in range(1, M):
            lv = s_norm[:k]
            rv = s_norm[k:]
            if lv.mean() > rv.mean():
                sse = float(((lv - lv.mean()) ** 2).sum() + ((rv - rv.mean()) ** 2).sum())
                if sse < best_sse:
                    best_sse = sse
                    best_k = k
        sw_m_changepoint[ei] = float(best_k - 0.5)

        # Zero-crossing timing (on diff_w = w_SS_DG - w_DS_SG) for trajectories that flip strictly
        if fl_strict:
            # Find zero-crossing from >0 to <=0 closest to/after grasp, or last crossing from + to - before release
            cross_m = np.nan
            t_mid_s = ch["t_mid"][s0:e0] * 0.05  # seconds (20Hz)
            for k in range(M - 1):
                if diff_w[k] > 0.0 and diff_w[k + 1] <= 0.0:
                    frac = diff_w[k] / max(diff_w[k] - diff_w[k + 1], eps)
                    cross_m = float(k + frac)
                    if k >= max(0, mg - 1):
                        break
            if np.isfinite(cross_m):
                sw_m_cross[ei] = cross_m
                # Interpolate exact physical time in seconds
                k0 = min(M - 2, max(0, int(np.floor(cross_m))))
                f0 = cross_m - k0
                t_sw_s = float((1.0 - f0) * t_mid_s[k0] + f0 * t_mid_s[k0 + 1])
                tg_s = float(ep["t_grasp"][ei] * 0.05)
                tr_s = float(ep["t_release"][ei] * 0.05)
                tc_s = float(ep["t_contact"][ei] * 0.05)
                sw_t_minus_grasp_s[ei] = t_sw_s - tg_s
                sw_t_minus_rel_s[ei] = t_sw_s - tr_s
                sw_t_minus_contact_s[ei] = t_sw_s - tc_s
                sw_in_carry[ei] = float((t_sw_s >= tg_s) and (t_sw_s <= tr_s))
                sw_carry_frac[ei] = (t_sw_s - tg_s) / max(tr_s - tg_s, 0.05)

        # Piecewise event-warped phase coordinates u(m) in [0, 3]
        u_m = np.zeros(M, dtype=np.float64)
        for m in range(M):
            if m <= mg:
                u_m[m] = (m / float(mg)) if mg > 0 else 1.0
            elif m <= mr:
                u_m[m] = 1.0 + (m - mg) / float(max(mr - mg, 1))
            else:
                u_m[m] = 2.0 + (m - mr) / float(max(M - 1 - mr, 1))
        warped_wss[ei] = np.interp(u_grid, u_m, ws)
        warped_wds[ei] = np.interp(u_grid, u_m, wd)
        warped_snorm[ei] = np.interp(u_grid, u_m, s_norm)
        warped_slift[ei] = np.interp(u_grid, u_m, s_lift)

        # Normalized progress tau in [0, 1]
        tau_m = np.linspace(0.0, 1.0, M)
        prog_wss[ei] = np.interp(tau_grid, tau_m, ws)
        prog_wds[ei] = np.interp(tau_grid, tau_m, wd)

        # Event-locked offsets
        for oi, off in enumerate(offs):
            ig = mg + off
            if 0 <= ig < M:
                grasp_lock_wss[ei, oi] = ws[ig]
                grasp_lock_wds[ei, oi] = wd[ig]
            ir = mr + off
            if 0 <= ir < M:
                rel_lock_wss[ei, oi] = ws[ir]
                rel_lock_wds[ei, oi] = wd[ir]

    return {
        "ep_cov": ep_cov,
        "src_pref_w": src_pref_w,
        "goal_pref_w": goal_pref_w,
        "switch_w": switch_w,
        "src_pref_norm": src_pref_norm,
        "goal_pref_norm": goal_pref_norm,
        "switch_norm": switch_norm,
        "src_pref_lift": src_pref_lift,
        "goal_pref_lift": goal_pref_lift,
        "switch_lift": switch_lift,
        "switch_gr_w": switch_gr_w,
        "switch_gr_norm": switch_gr_norm,
        "flip_strict": flip_strict,
        "flip_robust": flip_robust,
        "flip_lift": flip_lift,
        "flip_gr": flip_gr,
        "sw_t_minus_grasp_s": sw_t_minus_grasp_s,
        "sw_t_minus_rel_s": sw_t_minus_rel_s,
        "sw_t_minus_contact_s": sw_t_minus_contact_s,
        "sw_in_carry": sw_in_carry,
        "sw_carry_frac": sw_carry_frac,
        "sw_m_cross": sw_m_cross,
        "sw_m_changepoint": sw_m_changepoint,
        "warped_wss": warped_wss,
        "warped_wds": warped_wds,
        "warped_snorm": warped_snorm,
        "warped_slift": warped_slift,
        "prog_wss": prog_wss,
        "prog_wds": prog_wds,
        "grasp_lock_wss": grasp_lock_wss,
        "grasp_lock_wds": grasp_lock_wds,
        "rel_lock_wss": rel_lock_wss,
        "rel_lock_wds": rel_lock_wds,
    }


def _summarize_switching_slice(ep_res: Dict[str, np.ndarray], mask: np.ndarray) -> Dict[str, Any]:
    m = mask & ep_res["ep_cov"]
    n = int(m.sum())
    if n == 0:
        return {"n_episodes": 0}

    def _m(arr: np.ndarray) -> float | None:
        v = arr[m]
        v = v[np.isfinite(v)]
        return round(float(v.mean()), 4) if len(v) > 0 else None

    def _med(arr: np.ndarray) -> float | None:
        v = arr[m]
        v = v[np.isfinite(v)]
        return round(float(np.median(v)), 4) if len(v) > 0 else None

    def _curve(mat: np.ndarray) -> List[float | None]:
        sub = mat[m]
        out = []
        for col in range(sub.shape[1]):
            v = sub[:, col]
            v = v[np.isfinite(v)]
            out.append(round(float(v.mean()), 4) if len(v) > 0 else None)
        return out

    sw_ok = m & np.isfinite(ep_res["sw_t_minus_grasp_s"])
    return {
        "n_episodes": n,
        "n_switched_with_crossing": int(sw_ok.sum()),
        "src_pref_w": _m(ep_res["src_pref_w"]),
        "goal_pref_w": _m(ep_res["goal_pref_w"]),
        "switch_score_w": _m(ep_res["switch_w"]),
        "src_pref_norm": _m(ep_res["src_pref_norm"]),
        "goal_pref_norm": _m(ep_res["goal_pref_norm"]),
        "switch_score_norm": _m(ep_res["switch_norm"]),
        "src_pref_lift": _m(ep_res["src_pref_lift"]),
        "goal_pref_lift": _m(ep_res["goal_pref_lift"]),
        "switch_score_lift": _m(ep_res["switch_lift"]),
        "switch_gr_w": _m(ep_res["switch_gr_w"]),
        "switch_gr_norm": _m(ep_res["switch_gr_norm"]),
        "flip_strict_pct": round(100.0 * float(np.nanmean(ep_res["flip_strict"][m])), 2),
        "flip_robust_pct": round(100.0 * float(np.nanmean(ep_res["flip_robust"][m])), 2),
        "flip_lift_pct": round(100.0 * float(np.nanmean(ep_res["flip_lift"][m])), 2),
        "flip_gr_pct": round(100.0 * float(np.nanmean(ep_res["flip_gr"][m])), 2),
        "timing": {
            "t_switch_minus_grasp_mean_s": _m(ep_res["sw_t_minus_grasp_s"]),
            "t_switch_minus_grasp_med_s": _med(ep_res["sw_t_minus_grasp_s"]),
            "t_switch_minus_rel_mean_s": _m(ep_res["sw_t_minus_rel_s"]),
            "t_switch_minus_rel_med_s": _med(ep_res["sw_t_minus_rel_s"]),
            "t_switch_minus_contact_med_s": _med(ep_res["sw_t_minus_contact_s"]),
            "in_carry_pct": round(100.0 * float(np.nanmean(ep_res["sw_in_carry"][m])), 2) if sw_ok.any() else None,
            "carry_frac_mean": _m(ep_res["sw_carry_frac"]),
            "carry_frac_med": _med(ep_res["sw_carry_frac"]),
        },
        "curves": {
            "warped_u_wss": _curve(ep_res["warped_wss"]),
            "warped_u_wds": _curve(ep_res["warped_wds"]),
            "warped_u_snorm": _curve(ep_res["warped_snorm"]),
            "warped_u_slift": _curve(ep_res["warped_slift"]),
            "prog_tau_wss": _curve(ep_res["prog_wss"]),
            "prog_tau_wds": _curve(ep_res["prog_wds"]),
            "grasp_lock_wss": _curve(ep_res["grasp_lock_wss"]),
            "grasp_lock_wds": _curve(ep_res["grasp_lock_wds"]),
            "rel_lock_wss": _curve(ep_res["rel_lock_wss"]),
            "rel_lock_wds": _curve(ep_res["rel_lock_wds"]),
        },
    }


def _extract_representative_cases(
    meta: Dict[str, Any],
    case_specs: List[Tuple[str, int]],
    priors: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Extract chunk-by-chunk trajectories for selected representative episodes across key models."""
    ep = meta["ep"]
    ch = meta["ch"]
    vocab = meta["vocab"]
    key_models = [
        ("raw_125hz", "raw_cos"),
        ("lam_base", "z_op_cos"),
        ("d2_e38b", "router"),
        ("d2_e38b", "z_op_cos"),
        ("d3_cell_reuse", "router"),
        ("d3_cell_reuse", "z_op_cos"),
        ("d6_proj", "router"),
        ("d6_norm", "router"),
        ("d41_full", "router"),
        ("d43_unified", "router"),
        ("d43_unified", "z_op_cos"),
    ]
    loaded = {
        (mk, cn): torch.load(D63_CACHE_DIR / f"routing_{mk}_{cn}.pt", map_location="cpu", weights_only=False)
        for mk, cn in key_models
    }

    cases: Dict[str, Any] = {}
    for case_name, ei in case_specs:
        s0, e0 = int(ep["chunk_start"][ei]), int(ep["chunk_end"][ei])
        M = e0 - s0
        tid = int(ep["task_id"][ei])
        rec: Dict[str, Any] = {
            "ep_idx": int(ei),
            "gid": int(ep["gid"][ei]),
            "task": vocab["task_names"][tid],
            "src_loc": vocab["src_loc_names"][int(ep["src_loc_id"][ei])],
            "goal_exact": vocab["goal_exact_names"][int(ep["goal_exact_id"][ei])],
            "is_bib": bool(ep["is_bib"][ei]),
            "M": M,
            "m_grasp": int(ep["m_grasp"][ei]),
            "m_release": int(ep["m_release"][ei]),
            "t_grasp_s": round(float(ep["t_grasp"][ei] * 0.05), 2),
            "t_release_s": round(float(ep["t_release"][ei] * 0.05), 2),
            "t_mid_s": [round(float(x * 0.05), 2) for x in ch["t_mid"][s0:e0]],
            "macro_stage": [int(x) for x in ch["macro_stage"][s0:e0]],
            "obj_goal_dz_cm": [round(float(x), 2) for x in ch["obj_goal_dz_cm"][s0:e0]],
            "models": {},
        }
        for mk, cn in key_models:
            r = loaded[(mk, cn)]
            na = r["nat_all"]
            t1_ids = na["top1_idx"][s0:e0]
            # Also get bal3_all weights for this episode
            q3 = r["bal3_all"]["q_idx"]
            pos_map = {int(q): idx for idx, q in enumerate(q3)}
            b3_wss = [round(float(r["bal3_all"]["w_cat"][pos_map[c], 1]), 4) if c in pos_map else None for c in range(s0, e0)]
            b3_wds = [round(float(r["bal3_all"]["w_cat"][pos_map[c], 2]), 4) if c in pos_map else None for c in range(s0, e0)]
            rec["models"][f"{mk}:{cn}"] = {
                "nat_w_ssdg": [round(float(x), 4) for x in na["w_cat"][s0:e0, 1]],
                "nat_w_dssg": [round(float(x), 4) for x in na["w_cat"][s0:e0, 2]],
                "nat_w_dsdg": [round(float(x), 4) for x in na["w_cat"][s0:e0, 3]],
                "nat_opp_bib_same_gl": [round(float(x), 4) for x in (na["goal_loc_conf"][s0:e0, 0] + na["goal_loc_conf"][s0:e0, 1])],
                "bal3_w_ssdg": b3_wss,
                "bal3_w_dssg": b3_wds,
                "top1_src_loc": [vocab["src_loc_names"][int(ch["src_loc_id"][j])] for j in t1_ids],
                "top1_goal_exact": [vocab["goal_exact_names"][int(ch["goal_exact_id"][j])] for j in t1_ids],
                "top1_cat": [int(x) for x in na["top1_cat"][s0:e0]],
                "top1_stage": [int(ch["macro_stage"][j]) for j in t1_ids],
            }
        cases[case_name] = rec
    return cases


def main() -> None:
    ensure_dirs()
    t0 = time.monotonic()
    meta = torch.load(D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    priors = torch.load(D63_CACHE_DIR / "exact_priors.pt", map_location="cpu", weights_only=False)

    ep = meta["ep"]
    E = len(ep["gid"])
    N = len(meta["ch"]["task_id"])

    ep_slices = {
        "all_heldout": np.ones(E, dtype=bool),
        "test_unseen10": ep["split"] == 1,
        "val_only": ep["split"] == 0,
        "bib_all": ep["is_bib"],
        "non_bib_all": ~ep["is_bib"],
        "bib_test": ep["is_bib"] & (ep["split"] == 1),
        "non_bib_test": (~ep["is_bib"]) & (ep["split"] == 1),
    }

    pools_to_eval = ["nat_all", "nat_same", "bal3_all", "bal3_same"]
    summary: Dict[str, Any] = {
        "meta": {
            "n_episodes": E,
            "u_grid": np.linspace(0.0, 3.0, 31).round(3).tolist(),
            "tau_grid": np.linspace(0.0, 1.0, 21).round(3).tolist(),
            "event_offsets": list(range(-4, 5)),
        },
        "models": {},
        "paired_tests": {},
    }

    # Store per-episode vectors for paired statistical tests
    ep_sw_w: Dict[Tuple[str, str, str], np.ndarray] = {}
    ep_sw_n: Dict[Tuple[str, str, str], np.ndarray] = {}
    ep_flip: Dict[Tuple[str, str, str], np.ndarray] = {}

    for mk in MODEL_ORDER:
        summary["models"][mk] = {"label": MODEL_SPECS[mk]["label"], "channels": {}}
        for ch_name in channels_for_model(mk):
            r = torch.load(D63_CACHE_DIR / f"routing_{mk}_{ch_name}.pt", map_location="cpu", weights_only=False)
            ch_out: Dict[str, Any] = {}
            for pname in pools_to_eval:
                pr = priors["nat_all"] if pname == "nat_all" else priors["nat_same"]
                w_ss, w_ds, l_ss, l_ds, valid = _reconstruct_full_arrays(r[pname], pname, N, pr)
                ep_res = _analyze_episode_switching(w_ss, w_ds, l_ss, l_ds, valid, meta)
                ch_out[pname] = {
                    sl_name: _summarize_switching_slice(ep_res, sl_mask)
                    for sl_name, sl_mask in ep_slices.items()
                }
                ep_sw_w[(mk, ch_name, pname)] = ep_res["switch_w"]
                ep_sw_n[(mk, ch_name, pname)] = ep_res["switch_norm"]
                ep_flip[(mk, ch_name, pname)] = ep_res["flip_strict"]
            summary["models"][mk]["channels"][ch_name] = ch_out

    # Paired tests:
    # 1. All-stage vs Same-stage (distinguishing stage recognition vs within-stage A/B matching)
    pt_all_vs_same: Dict[str, Any] = {}
    pt_router_vs_zop: Dict[str, Any] = {}
    pt_vs_baselines: Dict[str, Any] = {}

    for mk in MODEL_ORDER:
        for ch_name in channels_for_model(mk):
            if ch_name in ("z_ctx_cos", "full_cos"):
                continue
            pt_all_vs_same[f"{mk}:{ch_name}"] = {
                "nat_switch_w": _paired_stats(ep_sw_w[(mk, ch_name, "nat_all")], ep_sw_w[(mk, ch_name, "nat_same")]),
                "bal3_switch_w": _paired_stats(ep_sw_w[(mk, ch_name, "bal3_all")], ep_sw_w[(mk, ch_name, "bal3_same")]),
                "bal3_switch_norm": _paired_stats(ep_sw_n[(mk, ch_name, "bal3_all")], ep_sw_n[(mk, ch_name, "bal3_same")]),
            }
        if MODEL_SPECS[mk]["has_router"]:
            pt_router_vs_zop[mk] = {
                p: {
                    "switch_w": _paired_stats(ep_sw_w[(mk, "router", p)], ep_sw_w[(mk, "z_op_cos", p)]),
                    "switch_norm": _paired_stats(ep_sw_n[(mk, "router", p)], ep_sw_n[(mk, "z_op_cos", p)]),
                    "flip_strict": _paired_stats(ep_flip[(mk, "router", p)], ep_flip[(mk, "z_op_cos", p)]),
                }
                for p in ("nat_all", "bal3_all", "bal3_same")
            }
        if mk not in ("raw_125hz", "lam_base"):
            pt_vs_baselines[f"{mk}_zop_vs_lam"] = {
                p: _paired_stats(ep_sw_w[(mk, "z_op_cos", p)], ep_sw_w[("lam_base", "z_op_cos", p)])
                for p in ("nat_all", "bal3_all", "bal3_same")
            }
            pt_vs_baselines[f"{mk}_router_vs_lam"] = {
                p: _paired_stats(ep_sw_w[(mk, "router", p)], ep_sw_w[("lam_base", "z_op_cos", p)])
                for p in ("nat_all", "bal3_all", "bal3_same")
            }
            pt_vs_baselines[f"{mk}_zop_vs_raw"] = {
                p: _paired_stats(ep_sw_w[(mk, "z_op_cos", p)], ep_sw_w[("raw_125hz", "raw_cos", p)])
                for p in ("nat_all", "bal3_all", "bal3_same")
            }
    pt_vs_baselines["lam_zop_vs_raw"] = {
        p: _paired_stats(ep_sw_w[("lam_base", "z_op_cos", p)], ep_sw_w[("raw_125hz", "raw_cos", p)])
        for p in ("nat_all", "bal3_all", "bal3_same")
    }

    summary["paired_tests"] = {
        "all_stage_vs_same_stage": pt_all_vs_same,
        "router_vs_own_zop": pt_router_vs_zop,
        "vs_lam_and_raw": pt_vs_baselines,
    }

    # Select 4 clean representative Unseen-10 Test trajectories for case visualization:
    #   1. Non-BiB clear stage switch (high D4.3/D3 switch score, typical length M>=10)
    #   2. Non-BiB router-vs-z_op divergence (z_op switches cleanly, D3 router fails/weak)
    #   3. BiB clear switch in balanced pool (shows BiB representation CAN switch when pool is balanced!)
    #   4. BiB natural-pool release collapse (switches to Non-BiB sameGoalLoc instead of exact BiB DS_SG!)
    test_mask = ep["split"] == 1
    nb_test = np.where(test_mask & (~ep["is_bib"]) & (ep["M"] >= 10) & (ep["m_release"] - ep["m_grasp"] >= 3))[0]
    bib_test = np.where(test_mask & ep["is_bib"] & (ep["M"] >= 10) & (ep["m_release"] - ep["m_grasp"] >= 3))[0]

    sw_d43_r = ep_sw_w[("d43_unified", "router", "nat_all")]
    sw_d3_z = ep_sw_w[("d3_cell_reuse", "z_op_cos", "nat_all")]
    sw_d3_r = ep_sw_w[("d3_cell_reuse", "router", "nat_all")]
    sw_d43_z_b3 = ep_sw_w[("d43_unified", "z_op_cos", "bal3_all")]
    sw_d3_r_na = ep_sw_w[("d3_cell_reuse", "router", "nat_all")]

    c1 = int(nb_test[np.nanargmax(sw_d43_r[nb_test])])
    c2 = int(nb_test[np.nanargmax((sw_d3_z - sw_d3_r)[nb_test])])
    c3 = int(bib_test[np.nanargmax(sw_d43_z_b3[bib_test])])
    # BiB case where balanced switches well (>0.5) yet natural pool fails (<0.3)
    c4_score = sw_d43_z_b3[bib_test] - sw_d3_r_na[bib_test]
    c4 = int(bib_test[np.nanargmax(c4_score)])
    if c4 == c3 and len(bib_test) > 1:
        order = np.argsort(-c4_score)
        c4 = int(bib_test[order[1]])

    rep_cases = _extract_representative_cases(
        meta,
        [
            ("non_bib_clean_switch", c1),
            ("non_bib_router_vs_zop_gap", c2),
            ("bib_balanced_switch", c3),
            ("bib_natural_pool_collapse", c4),
        ],
        priors,
    )
    summary["representative_cases"] = rep_cases

    out_json = D63_PART2_DIR / "part2_summary.json"
    atomic_write_json(summary, out_json)

    print("\n=== D6.3 PART 2 STAGE SWITCHING SUMMARY (All Held-out N=1,145 covered eps) ===", flush=True)
    print(f"{'Model':14s} {'Chan':9s} | {'NatAll SwW/Flip%':17s} | {'Bal3All SwW/Flip%':18s} | {'Bal3Same SwW/Flip%':18s} | {'t_sw-t_g / t_sw-t_r / inCarry%':30s}", flush=True)
    for mk in MODEL_ORDER:
        for ch_name in channels_for_model(mk):
            if ch_name in ("z_ctx_cos", "full_cos"):
                continue
            na = summary["models"][mk]["channels"][ch_name]["nat_all"]["all_heldout"]
            b3a = summary["models"][mk]["channels"][ch_name]["bal3_all"]["all_heldout"]
            b3s = summary["models"][mk]["channels"][ch_name]["bal3_same"]["all_heldout"]
            tm = b3a["timing"]
            print(
                f"{mk:14s} {ch_name:9s} | "
                f"{na['switch_score_w']:+.3f} / {na['flip_strict_pct']:5.1f}%  | "
                f"{b3a['switch_score_w']:+.3f} / {b3a['flip_strict_pct']:5.1f}%   | "
                f"{b3s['switch_score_w']:+.3f} / {b3s['flip_strict_pct']:5.1f}%   | "
                f"{tm['t_switch_minus_grasp_med_s']:+.2f}s / {tm['t_switch_minus_rel_med_s']:+.2f}s / {tm['in_carry_pct']:5.1f}%",
                flush=True,
            )
    print(f"\n[D6.3 Part 2 DONE] Saved -> {out_json} ({time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
