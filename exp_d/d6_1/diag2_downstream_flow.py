#!/usr/bin/env python3
"""D6.1 Part 2: Downstream Information Flow & Release-Phase Attention Diagnosis.

Evaluates ALL 7 frozen Combination policies (Q4x4, H=12, Uniform) with ZERO retraining:
  `raw_125hz`, `raw_5hz`, `lam_base`, `d2_e38b`, `d3_cell_reuse`, `d6_proj`, `d6_norm`.

Fixed Query Protocols (using real closed-loop post-grasp RGB history snapshots disjoint from demos):
  1. `task_fixed_q`: 1 canonical closed-loop post-grasp Query `q_T` per task across all 50 Unseen-10
     demos of task `T` (`N=500`, `150 BiB + 350 Non-BiB`). Within each task, `q_T` is 100% identical!
     Includes explicit `query_only (no_demo=True)` and `shuffled_within_task` controls.
  2. `global_fixed_q`: Single shared post-grasp Query across ALL 500 demos (averaged over 2 canonical
     global queries: 1 BiB + 1 Non-BiB), so Query variance across demos is strictly ZERO even on raw targets.

Stages Probed (5-fold task-stratified episode-disjoint Ridge CV, BOTH Raw & Within-Task Residual `y - mu_task`):
  - `S0_enc_rel`   : Encoder / Raw demo tokens over release window `[m_rel-1, m_rel]` (1.6s)
  - `S1_proj_rel`  : Reader input projection `project_demo_tokens(...)` over `[m_rel-1, m_rel]`
  - `S2_reader_L0..L3` : ReferenceReader layer 0, 1, 2, 3 (`z_ref`) outputs `(64, 384)`
  - `S3_cond_z`    : Demo branch of Diffusion conditioning `visual_skip_cond.z_projs(z_ref)` `(768,)`
  - `S3_cond_full` : Full Diffusion conditioning `global_cond` `(1536,)`
  - `S4_pred_act`  : Decoded 16-step DDIM action chunk `(16, 7)` with strictly fixed noise seed

Also audits ReferenceReader cross-attention (`L0..L3`) on release window, exact release chunk,
post-grasp placement segment, goal-container 4x4 cell, joint `(release ∩ goal)`, sink mass, and entropy.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.actions import extract_exec_actions
from e5.train import atomic_write_json, seed_everything
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import CHUNK_FRAMES_S4, DINO_DIM, DINOV2_P4X4_CACHE_DIR, NUM_PATCHES_4X4, NUM_SPATIAL_TOKENS
from exp_d.d2.policy import OnlineDINOv2P4x4Encoder, load_d2_policy_from_ckpt
from exp_d.d4_3_1 import D431_P0_PLACE_DIR
from exp_d.d5_2.dense_5hz_bank import pool_s4_episode_to_1_25hz
from exp_d.d5_2.policy import load_q4_raw_s4_policy_from_ckpt
from exp_d.d6_1 import D61_DIAG2_DIR, D61_GT_DIR, MODEL_ORDER, MODEL_SPECS, ensure_dirs
from exp_d.d6_1.diag1_encoder_probe import (
    EP_RELEASE_TARGETS,
    _dual_ridge_cv_predict,
    _make_task_stratified_ep_folds,
    _metrics_from_preds,
)


def _load_policy(model_key: str, device: torch.device):
    spec = MODEL_SPECS[model_key]
    ckpt = spec["combo_policy_ckpt"]
    if spec["policy_kind"] == "q4_raw_s4":
        pol, pl = load_q4_raw_s4_policy_from_ckpt(ckpt, device=device)
    else:
        pol, pl = load_d2_policy_from_ckpt(ckpt, device=device)
    pol.eval()
    return pol, pl


@torch.inference_mode()
def _forward_all_stages(
    policy: torch.nn.Module,
    obs_4x4: torch.Tensor,
    demo_tokens_768: torch.Tensor,
    *,
    no_demo: bool = False,
    need_weights: bool = True,
    fixed_noise: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Run one `(query, demo)` pair (batch size 1) and capture every intermediate representation.

    Args:
        obs_4x4: `(1, 2, 2, 16, 768)` float32
        demo_tokens_768: `(1, L, 32, 768)` float32 (L=M chunks for 1.25Hz, or L=L_s4 frames for 5Hz)
    """
    device = obs_4x4.device
    h_q_raw, h_q_reader = policy.encode_query(obs_4x4)  # (1, 64, 768), (1, 64, 384)
    rr = policy.reference_reader

    if no_demo:
        z_layers = [torch.zeros_like(h_q_reader) for _ in range(len(rr.layers))]
        z_ref = z_layers[-1]
        m_proj = None
        attn_layers = None
    else:
        L = int(demo_tokens_768.shape[1])
        # Clamp to policy max temporal length
        if hasattr(rr, "max_demo_steps"):
            max_L = int(rr.max_demo_steps)
        else:
            max_L = int(rr.max_chunks)
        if L > max_L:
            demo_tokens_768 = demo_tokens_768[:, :max_L]
            L = max_L

        m_proj = policy.project_demo_tokens(demo_tokens_768, chunk_pad_mask=None)  # (1, L, 32, 384)
        B, _, K, D = m_proj.shape
        P = L * K
        m_flat = m_proj.reshape(B, P, D)

        # Exact temporal pos emb matching each reader class
        if hasattr(rr, "subframe_pos_emb"):
            t_idx = torch.arange(L, device=device, dtype=torch.long)
            c_pos = (
                rr.chunk_pos_emb[:, t_idx // CHUNK_FRAMES_S4, :, :]
                + rr.subframe_pos_emb[:, t_idx % CHUNK_FRAMES_S4, :, :]
            ).expand(1, L, K, D).reshape(1, P, D)
        else:
            c_pos = rr.chunk_pos_emb[:, :L, :, :].expand(1, L, K, D).reshape(1, P, D)

        memory = m_flat + c_pos
        n_sinks = int(rr.num_attention_sink_tokens)
        if rr.attention_sink_tokens is not None:
            sink = rr.attention_sink_tokens.expand(B, n_sinks, D)
            memory = torch.cat([sink, memory], dim=1)

        x = h_q_reader + rr.prompt_current_obs_pos_emb
        z_layers = []
        attn_list = []
        for layer in rr.layers:
            x, ca_w, _ = layer(
                x,
                memory,
                memory_key_padding_mask=None,
                need_weights=need_weights,
                average_attn_weights=True,
                return_diagnostics=False,
                num_sink_tokens=n_sinks,
            )
            z_layers.append(x)
            if need_weights and ca_w is not None:
                # ca_w: (1, 64, n_sinks + L*32)
                attn_list.append(ca_w.squeeze(0).float())  # (64, n_sinks + L*32)
        z_ref = z_layers[-1]
        attn_layers = torch.stack(attn_list, dim=0) if (need_weights and attn_list) else None

    # Diffusion conditioning (`SlimSpatialVisualSkipConditioner`)
    vsc = policy.visual_skip_cond
    z_v = z_ref.view(1, vsc.num_views, vsc.num_patches, vsc.z_dim)
    h_v = vsc.h_norm(h_q_raw).view(1, vsc.num_views, vsc.num_patches, vsc.h_dim)
    z_part = torch.cat([proj(z_v[:, k]).reshape(1, -1) for k, proj in enumerate(vsc.z_projs)], dim=-1)
    h_part = torch.cat([proj(h_v[:, k]).reshape(1, -1) for k, proj in enumerate(vsc.h_projs)], dim=-1)
    global_cond = torch.cat([z_part, h_part], dim=-1)  # (1, 1536)

    # Deterministic DDIM action prediction with FIXED noise
    pred_act_7d = None
    pred_act_10d = None
    if fixed_noise is not None:
        sched = policy.noise_scheduler
        sched.set_timesteps(int(policy.num_inference_steps), device=device)
        sample = fixed_noise.clone().to(device=device, dtype=torch.float32)
        gc = global_cond.float()
        for t in sched.timesteps:
            t_b = torch.full((1,), int(t.item()), device=device, dtype=torch.long)
            eps = policy.action_decoder(sample, t_b, global_cond=gc)
            sample = sched.step(eps, t, sample).prev_sample
        pred_act_10d = policy.action_normalizer.unnormalize(sample).squeeze(0).cpu().numpy()  # (16, 10)
        pred_act_7d = extract_exec_actions(pred_act_10d)  # (16, 7)

    return {
        "m_proj": m_proj.squeeze(0).float().cpu() if m_proj is not None else None,
        "z_layers": [z.squeeze(0).float().cpu().numpy() for z in z_layers],  # list of (64, 384)
        "cond_z": z_part.squeeze(0).float().cpu().numpy(),                    # (768,)
        "cond_h": h_part.squeeze(0).float().cpu().numpy(),                    # (768,)
        "cond_full": global_cond.squeeze(0).float().cpu().numpy(),            # (1536,)
        "pred_act_7d": pred_act_7d,
        "pred_act_10d": pred_act_10d,
        "attn_layers": attn_layers.cpu().numpy() if attn_layers is not None else None,  # (4, 64, n_sinks + L*32)
        "n_sinks": int(rr.num_attention_sink_tokens) if rr.attention_sink_tokens is not None else 0,
    }


def _compute_release_attn_metrics(
    attn_layers: np.ndarray,
    n_sinks: int,
    ep: Dict[str, Any],
    is_5hz: bool,
) -> Dict[str, Dict[str, float]]:
    """Compute per-layer (L0..L3) attention mass, Lift over random, sink mass, and entropy."""
    # attn_layers: (4, 64, n_sinks + L*32)
    L_tot = attn_layers.shape[-1] - n_sinks
    L_steps = L_tot // NUM_SPATIAL_TOKENS
    M = int(ep["M"])
    m_grasp = int(ep["m_grasp"])
    m_rel = int(ep["m_release"])

    # Build step-level masks matching EXACT physical time windows for both 1.25Hz and 5Hz
    rel_win_step = np.zeros((L_steps,), dtype=bool)
    rel_exact_step = np.zeros((L_steps,), dtype=bool)
    pg_step = np.zeros((L_steps,), dtype=bool)
    goal_cell_step = np.zeros((L_steps, NUM_SPATIAL_TOKENS), dtype=bool)
    src_cell_step = np.zeros((L_steps, NUM_SPATIAL_TOKENS), dtype=bool)

    g_mask_chunk = ep["goal_cell_mask"]  # (M, 32)
    s_mask_chunk = ep["src_cell_mask"]   # (M, 32)

    if is_5hz:
        for t in range(L_steps):
            cm = min(t // CHUNK_FRAMES_S4, M - 1)
            if m_rel - 1 <= cm <= m_rel:
                rel_win_step[t] = True
            if cm == m_rel:
                rel_exact_step[t] = True
            if cm >= m_grasp:
                pg_step[t] = True
            goal_cell_step[t] = g_mask_chunk[cm]
            src_cell_step[t] = s_mask_chunk[cm]
    else:
        for cm in range(L_steps):
            c_safe = min(cm, M - 1)
            if m_rel - 1 <= cm <= m_rel:
                rel_win_step[cm] = True
            if cm == m_rel:
                rel_exact_step[cm] = True
            if cm >= m_grasp:
                pg_step[cm] = True
            goal_cell_step[cm] = g_mask_chunk[c_safe]
            src_cell_step[cm] = s_mask_chunk[c_safe]

    rel_win_tok = np.repeat(rel_win_step[:, None], NUM_SPATIAL_TOKENS, axis=1).reshape(-1)
    rel_exact_tok = np.repeat(rel_exact_step[:, None], NUM_SPATIAL_TOKENS, axis=1).reshape(-1)
    pg_tok = np.repeat(pg_step[:, None], NUM_SPATIAL_TOKENS, axis=1).reshape(-1)
    goal_tok = goal_cell_step.reshape(-1)
    src_tok = src_cell_step.reshape(-1)
    rel_goal_tok = rel_win_tok & goal_tok

    rand_rel_win = max(float(rel_win_tok.mean()), 1e-6)
    rand_rel_exact = max(float(rel_exact_tok.mean()), 1e-6)
    rand_pg = max(float(pg_tok.mean()), 1e-6)
    rand_goal = max(float(goal_tok.mean()), 1e-6)
    rand_rel_goal = max(float(rel_goal_tok.mean()), 1e-6)

    out: Dict[str, Dict[str, float]] = {}
    for li in range(attn_layers.shape[0]):
        w = attn_layers[li]  # (64, n_sinks + L_tot)
        sink_m = float(w[:, :n_sinks].sum(axis=-1).mean()) if n_sinks > 0 else 0.0
        demo_w = w[:, n_sinks:]  # (64, L_tot)
        demo_sum = np.maximum(demo_w.sum(axis=-1, keepdims=True), 1e-8)
        demo_norm = demo_w / demo_sum  # conditional distribution over demo tokens
        p_mean = demo_norm.mean(axis=0)  # (L_tot,)

        ent = float(-(demo_norm * np.log(np.maximum(demo_norm, 1e-12))).sum(axis=-1).mean())
        norm_ent = ent / max(math.log(L_tot), 1e-6)

        m_rel_win = float(p_mean[rel_win_tok].sum())
        m_rel_exact = float(p_mean[rel_exact_tok].sum())
        m_pg = float(p_mean[pg_tok].sum())
        m_goal = float(p_mean[goal_tok].sum())
        m_src = float(p_mean[src_tok].sum())
        m_rel_goal = float(p_mean[rel_goal_tok].sum())

        # Raw (unnormalized by 1-sink) demo mass on release window
        raw_rel_win = float(demo_w.mean(axis=0)[rel_win_tok].sum())

        out[f"L{li}"] = {
            "sink_mass": sink_m,
            "demo_mass": 1.0 - sink_m,
            "norm_entropy": norm_ent,
            "rel_win_mass_cond": m_rel_win,
            "rel_win_mass_raw": raw_rel_win,
            "rel_win_lift": m_rel_win / rand_rel_win,
            "rel_exact_mass_cond": m_rel_exact,
            "rel_exact_lift": m_rel_exact / rand_rel_exact,
            "post_grasp_mass_cond": m_pg,
            "post_grasp_lift": m_pg / rand_pg,
            "goal_cell_mass_cond": m_goal,
            "goal_cell_lift": m_goal / rand_goal,
            "src_cell_mass_cond": m_src,
            "rel_goal_joint_mass": m_rel_goal,
            "rel_goal_joint_lift": m_rel_goal / rand_rel_goal,
        }
    return out


def _eval_stage_cv(
    X_np: np.ndarray,
    Y_np: np.ndarray,
    tasks_np: np.ndarray,
    gids_np: np.ndarray,
    bib_np: np.ndarray,
    folds_np: np.ndarray,
    target_names: Sequence[str],
    device: torch.device,
) -> Dict[str, Any]:
    """5-fold task-stratified episode-disjoint Ridge CV for BOTH Raw target & Within-Task Residual."""
    N, K = Y_np.shape
    X_t = torch.from_numpy(X_np.astype(np.float32)).to(device)
    Y_t = torch.from_numpy(Y_np.astype(np.float32)).to(device)

    # Check if X has zero variance (e.g. query_only under global_fixed_q)
    if float(X_t.std().item()) < 1e-7:
        oof_raw = np.zeros((N, K), dtype=np.float32)
        oof_res = np.zeros((N, K), dtype=np.float32)
        Y_res_true = np.zeros((N, K), dtype=np.float32)
        for f in range(5):
            va = folds_np == f
            tr = ~va
            oof_raw[va] = Y_np[tr].mean(axis=0, keepdims=True)
            t_mu = {str(t): Y_np[tr][tasks_np[tr] == t].mean(axis=0) for t in np.unique(tasks_np[tr])}
            Y_res_true[va] = np.stack([Y_np[va][i] - t_mu[str(tasks_np[va][i])] for i in range(va.sum())], axis=0)
            oof_res[va] = 0.0
        return {
            "raw": _metrics_from_preds(Y_np, oof_raw, bib_np, target_names),
            "within_task_resid": _metrics_from_preds(Y_res_true, oof_res, bib_np, target_names),
        }

    oof_raw = np.zeros((N, K), dtype=np.float32)
    oof_res = np.zeros((N, K), dtype=np.float32)
    Y_res_true = np.zeros((N, K), dtype=np.float32)

    for f in range(5):
        va = folds_np == f
        tr = ~va
        pr_raw, _ = _dual_ridge_cv_predict(X_t[tr], Y_t[tr], X_t[va], gids_np[tr])
        oof_raw[va] = pr_raw

        t_mu = {str(t): Y_np[tr][tasks_np[tr] == t].mean(axis=0) for t in np.unique(tasks_np[tr])}
        y_tr_res = np.stack([Y_np[tr][i] - t_mu[str(tasks_np[tr][i])] for i in range(tr.sum())], axis=0)
        y_va_res = np.stack([Y_np[va][i] - t_mu[str(tasks_np[va][i])] for i in range(va.sum())], axis=0)
        Y_res_true[va] = y_va_res
        Y_tr_res_t = torch.from_numpy(y_tr_res.astype(np.float32)).to(device)
        pr_res, _ = _dual_ridge_cv_predict(X_t[tr], Y_tr_res_t, X_t[va], gids_np[tr])
        oof_res[va] = pr_res

    del X_t, Y_t
    return {
        "raw": _metrics_from_preds(Y_np, oof_raw, bib_np, target_names),
        "within_task_resid": _metrics_from_preds(Y_res_true, oof_res, bib_np, target_names),
    }


def _summarize_attn_list(attn_recs: List[Dict[str, Dict[str, float]]], is_bib: np.ndarray) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for sl_name, mask in (("all", np.ones(len(attn_recs), dtype=bool)), ("bib", is_bib), ("non_bib", ~is_bib)):
        sub = [attn_recs[i] for i in range(len(attn_recs)) if mask[i]]
        if not sub:
            continue
        per_l: Dict[str, Dict[str, float]] = {}
        for lkey in ("L0", "L1", "L2", "L3"):
            mkeys = list(sub[0][lkey].keys())
            per_l[lkey] = {mk: round(float(np.mean([r[lkey][mk] for r in sub])), 4) for mk in mkeys}
        out[sl_name] = per_l
    return out


def _compute_action_sensitivity(
    acts_true: np.ndarray,
    acts_nodemo: np.ndarray,
    tasks_np: np.ndarray,
    bib_np: np.ndarray,
) -> Dict[str, Any]:
    """Measure how much DDIM predicted actions (16, 7) actually change with demo choice."""
    # acts_*: (N, 16, 7) -> xyz = [:, :, :3], rot = [:, :, 3:6], grip = [:, :, 6]
    def _pair_stats(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
        d = a - b
        return {
            "xyz_l2": float(np.linalg.norm(d[..., :3], axis=-1).mean()),
            "rot_l2": float(np.linalg.norm(d[..., 3:6], axis=-1).mean()),
            "grip_mae": float(np.abs(d[..., 6]).mean()),
            "full_l2": float(np.linalg.norm(d, axis=-1).mean()),
        }

    out: Dict[str, Any] = {}
    for sl_name, mask in (("all", np.ones(len(acts_true), dtype=bool)), ("bib", bib_np), ("non_bib", ~bib_np)):
        idx = np.where(mask)[0]
        vs_nodemo = _pair_stats(acts_true[idx], acts_nodemo[idx])
        # Within-task pairwise action difference (same fixed query, different demos of SAME task!)
        wt_xyz, wt_rot, wt_grip, wt_full = [], [], [], []
        for t in sorted(set(tasks_np[idx].tolist())):
            ti = idx[tasks_np[idx] == t]
            if len(ti) < 2:
                continue
            # All pairs among first 25 demos of task t (300 pairs/task)
            sub = ti[:25]
            a_sub = acts_true[sub]  # (K, 16, 7)
            diff = a_sub[:, None] - a_sub[None, :]  # (K, K, 16, 7)
            iu = np.triu_indices(len(sub), k=1)
            dp = diff[iu[0], iu[1]]  # (P, 16, 7)
            wt_xyz.append(float(np.linalg.norm(dp[..., :3], axis=-1).mean()))
            wt_rot.append(float(np.linalg.norm(dp[..., 3:6], axis=-1).mean()))
            wt_grip.append(float(np.abs(dp[..., 6]).mean()))
            wt_full.append(float(np.linalg.norm(dp, axis=-1).mean()))
        within_task = {
            "xyz_l2": round(float(np.mean(wt_xyz)), 5) if wt_xyz else 0.0,
            "rot_l2": round(float(np.mean(wt_rot)), 5) if wt_rot else 0.0,
            "grip_mae": round(float(np.mean(wt_grip)), 5) if wt_grip else 0.0,
            "full_l2": round(float(np.mean(wt_full)), 5) if wt_full else 0.0,
        }
        out[sl_name] = {
            "vs_no_demo": {k: round(v, 5) for k, v in vs_nodemo.items()},
            "within_task_demo_pair_diff": within_task,
            "within_to_nodemo_ratio_full": round(
                within_task["full_l2"] / max(vs_nodemo["full_l2"], 1e-8), 4
            ),
            "within_to_nodemo_ratio_xyz": round(
                within_task["xyz_l2"] / max(vs_nodemo["xyz_l2"], 1e-8), 4
            ),
        }
    return out


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D6.1 Part 2: Downstream Information Flow Diagnosis")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()

    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()

    gt_path = D61_GT_DIR / "combo_fine_gt.pkl"
    with open(gt_path, "rb") as f:
        episodes: Dict[int, Dict[str, Any]] = pickle.load(f)

    # 500 Unseen-10 test demos (10 tasks x 50 demos)
    test_gids = sorted(g for g, ep in episodes.items() if ep["split"] == "test")
    N = len(test_gids)
    ep_target_names = [k for k, _ in EP_RELEASE_TARGETS]
    Y_np = np.array([[float(episodes[g][k]) for k in ep_target_names] for g in test_gids], dtype=np.float32)
    tasks_np = np.array([str(episodes[g]["task"]) for g in test_gids])
    gids_np = np.array(test_gids, dtype=np.int64)
    bib_np = np.array([bool(episodes[g]["is_bib"]) for g in test_gids], dtype=bool)
    gid_to_fold = _make_task_stratified_ep_folds(test_gids, episodes, n_folds=5, seed=args.seed)
    folds_np = np.array([gid_to_fold[g] for g in test_gids], dtype=np.int64)

    # 1. Build fixed closed-loop post-grasp Queries (100% disjoint from the 500 test demos!)
    snaps_all: List[Dict[str, Any]] = []
    for proto in ("default", "shifted"):
        sp = D431_P0_PLACE_DIR / "d3_cell_reuse" / f"post_grasp_snaps_{proto}.pkl"
        with open(sp, "rb") as f:
            snaps_all.extend(pickle.load(f))

    snaps_by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in snaps_all:
        snaps_by_task[str(s["task"])].append(s)

    # Encode canonical per-task query RGB histories once with OnlineDINOv2P4x4Encoder
    visual = OnlineDINOv2P4x4Encoder(device=device)
    q_obs_by_task: Dict[str, torch.Tensor] = {}
    q_snap_meta: Dict[str, Dict[str, Any]] = {}
    for task in sorted(set(tasks_np.tolist())):
        cands = sorted(snaps_by_task[task], key=lambda s: (s["prompt_mode"], int(s["layout"])))
        # Prefer a snapshot whose baseline rollout succeeded (cleanest post-grasp state), else first
        chosen = next((c for c in cands if c.get("baseline_success")), cands[0])
        hrgb = chosen["history_rgb"]  # (2, 2, 128, 128, 3) uint8
        av = np.ascontiguousarray(hrgb[:, 0])
        eh = np.ascontiguousarray(hrgb[:, 1])
        obs_flat = visual.encode_dual_camera_uint8(av, eh, convention="opengl", batch_size=4, out_dtype=torch.float32)
        q_obs_by_task[task] = obs_flat.view(1, 2, 2, NUM_PATCHES_4X4, DINO_DIM).to(device)
        q_snap_meta[task] = {
            "prompt_mode": str(chosen["prompt_mode"]),
            "layout": int(chosen["layout"]),
            "steps_at_snap": int(chosen["steps_at_snap"]),
            "baseline_success": bool(chosen.get("baseline_success", False)),
        }
    del visual
    torch.cuda.empty_cache()

    # Global fixed queries: 1 canonical BiB query + 1 canonical Non-BiB query
    bib_tasks = sorted(t for t in q_obs_by_task if "_in_the_black_bowl" in t)
    nbib_tasks = sorted(t for t in q_obs_by_task if "_in_the_black_bowl" not in t)
    global_queries = [
        ("global_bib_q", bib_tasks[0], q_obs_by_task[bib_tasks[0]]),
        ("global_nbib_q", nbib_tasks[0], q_obs_by_task[nbib_tasks[0]]),
    ]
    print(
        f"[D6.1 Part2] Encoded {len(q_obs_by_task)} canonical post-grasp queries (BiB={len(bib_tasks)}, NonBiB={len(nbib_tasks)})",
        flush=True,
    )

    # Preload raw s4 DINO for the 500 test demos (~0.9 GB RAM)
    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    s4_raw_test: Dict[int, torch.Tensor] = {}
    mm_cache: Dict[str, np.ndarray] = {}
    for gid in test_gids:
        rec = p4x4_idx.records_by_gid[gid]
        pf = rec["patches_file"]
        if pf not in mm_cache:
            mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
        off, ln = int(rec["offset"]), int(rec["length"])
        s4_raw_test[gid] = torch.from_numpy(np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True))
    mm_cache.clear()

    # Deterministic within-task demo permutation (strictly derangement: perm[i] != i within same task!)
    rng_shuf = np.random.default_rng(args.seed + 909)
    shuf_wt_idx = np.arange(N, dtype=np.int64)
    for t in sorted(set(tasks_np.tolist())):
        ti = np.where(tasks_np == t)[0]
        shift = int(rng_shuf.integers(1, len(ti)))
        perm = np.roll(ti, shift)
        shuf_wt_idx[ti] = perm
    assert np.all(shuf_wt_idx != np.arange(N)) and np.all(tasks_np[shuf_wt_idx] == tasks_np)

    # Fixed DDIM noise tensor shared across ALL 500 demos and ALL 7 models
    g_noise = torch.Generator(device="cpu").manual_seed(args.seed + 2026)
    fixed_noise = torch.randn((1, 16, 10), generator=g_noise, dtype=torch.float32)

    summary: Dict[str, Any] = {
        "meta": {
            "seed": args.seed,
            "n_test_demos": N,
            "n_bib": int(bib_np.sum()),
            "n_non_bib": int((~bib_np).sum()),
            "targets": EP_RELEASE_TARGETS,
            "canonical_queries": q_snap_meta,
            "global_query_tasks": [t for _, t, _ in global_queries],
        },
        "models": {},
    }

    for mk in MODEL_ORDER:
        t_m = time.monotonic()
        spec = MODEL_SPECS[mk]
        is_5hz = (mk == "raw_5hz")
        policy, pl = _load_policy(mk, device=device)
        alpha_m_val = float(policy.alpha_m.detach().item()) if policy.alpha_m is not None else None

        # Load demo token sequences `(L, 32, 768)` for all 500 test demos
        demo_seqs: List[torch.Tensor] = []
        if mk == "raw_125hz":
            for gid in test_gids:
                demo_seqs.append(pool_s4_episode_to_1_25hz(s4_raw_test[gid]))  # (M, 32, 768)
        elif mk == "raw_5hz":
            for gid in test_gids:
                s4 = s4_raw_test[gid].float()
                demo_seqs.append(s4.reshape(s4.shape[0], NUM_SPATIAL_TOKENS, DINO_DIM))  # (L_s4, 32, 768)
        else:
            cc = torch.load(spec["chunk_cache"], map_location="cpu", weights_only=False)
            latents, spans = cc["chunk_latents"], cc["ep_chunk_spans"]
            for gid in test_gids:
                off, ln = spans[gid]
                demo_seqs.append(latents[off : off + ln].float())
            del cc, latents

        def _extract_rel_window_feat(seq_t: torch.Tensor, ep: Dict[str, Any], is_5hz_flag: bool) -> np.ndarray:
            """Extract EXACT 1.6s release window `[m_rel-1, m_rel]` (2 chunks or 8 s4 frames)."""
            L = int(seq_t.shape[0])
            m_rel = int(ep["m_release"])
            if is_5hz_flag:
                ids = [max(0, min(L - 1, 4 * (m_rel - 1) + k)) for k in range(2 * CHUNK_FRAMES_S4)]
            else:
                ids = [max(0, min(L - 1, m_rel - 1)), max(0, min(L - 1, m_rel))]
            return seq_t[ids].float().numpy().reshape(-1)

        # ---- Protocol 1: `task_fixed_q` (True Demo + Query-Only + Shuffled-Within-Task) ----
        s0_list, s1_list = [], []
        s2_lists = [[] for _ in range(4)]
        s3z_list, s3f_list, s4_list = [], [], []
        attn_recs: List[Dict[str, Dict[str, float]]] = []

        # Also run Query-only (10 unique task queries -> replicate to 500)
        nodemo_by_task: Dict[str, Dict[str, Any]] = {}
        for t_name, q_t in q_obs_by_task.items():
            nodemo_by_task[t_name] = _forward_all_stages(
                policy, q_t, demo_seqs[0].unsqueeze(0).to(device), no_demo=True, need_weights=False, fixed_noise=fixed_noise
            )

        qonly_s3f_list, qonly_s4_list = [], []
        for i, gid in enumerate(test_gids):
            ep = episodes[gid]
            t_name = str(ep["task"])
            q_t = q_obs_by_task[t_name]
            d_t = demo_seqs[i].unsqueeze(0).to(device)

            out = _forward_all_stages(policy, q_t, d_t, no_demo=False, need_weights=True, fixed_noise=fixed_noise)
            s0_list.append(_extract_rel_window_feat(demo_seqs[i], ep, is_5hz))
            s1_list.append(_extract_rel_window_feat(out["m_proj"], ep, is_5hz))
            for li in range(4):
                s2_lists[li].append(out["z_layers"][li].reshape(-1))
            s3z_list.append(out["cond_z"])
            s3f_list.append(out["cond_full"])
            s4_list.append(out["pred_act_7d"])
            attn_recs.append(_compute_release_attn_metrics(out["attn_layers"], out["n_sinks"], ep, is_5hz))

            nd = nodemo_by_task[t_name]
            qonly_s3f_list.append(nd["cond_full"])
            qonly_s4_list.append(nd["pred_act_7d"])

        acts_true = np.stack(s4_list, axis=0)      # (500, 16, 7)
        acts_nodemo = np.stack(qonly_s4_list, axis=0)

        # Stage probing under `task_fixed_q`
        stage_arrays = {
            "S0_enc_rel": np.stack(s0_list, axis=0),
            "S1_proj_rel": np.stack(s1_list, axis=0),
            "S2_reader_L0": np.stack(s2_lists[0], axis=0),
            "S2_reader_L1": np.stack(s2_lists[1], axis=0),
            "S2_reader_L2": np.stack(s2_lists[2], axis=0),
            "S2_reader_L3_zref": np.stack(s2_lists[3], axis=0),
            "S3_cond_z": np.stack(s3z_list, axis=0),
            "S3_cond_full": np.stack(s3f_list, axis=0),
            "S4_pred_act": acts_true.reshape(N, -1),
        }
        tfq_stages: Dict[str, Any] = {}
        for sname, arr in stage_arrays.items():
            tfq_stages[sname] = _eval_stage_cv(arr, Y_np, tasks_np, gids_np, bib_np, folds_np, ep_target_names, device)

        # Explicit controls: `query_only` & `shuffled_within_task` (on z_ref, cond_z, cond_full, pred_act)
        controls: Dict[str, Any] = {
            "query_only_cond_full": _eval_stage_cv(
                np.stack(qonly_s3f_list, axis=0), Y_np, tasks_np, gids_np, bib_np, folds_np, ep_target_names, device
            ),
            "query_only_pred_act": _eval_stage_cv(
                acts_nodemo.reshape(N, -1), Y_np, tasks_np, gids_np, bib_np, folds_np, ep_target_names, device
            ),
            "shuffled_wt_zref": _eval_stage_cv(
                stage_arrays["S2_reader_L3_zref"][shuf_wt_idx], Y_np, tasks_np, gids_np, bib_np, folds_np, ep_target_names, device
            ),
            "shuffled_wt_cond_z": _eval_stage_cv(
                stage_arrays["S3_cond_z"][shuf_wt_idx], Y_np, tasks_np, gids_np, bib_np, folds_np, ep_target_names, device
            ),
            "shuffled_wt_cond_full": _eval_stage_cv(
                stage_arrays["S3_cond_full"][shuf_wt_idx], Y_np, tasks_np, gids_np, bib_np, folds_np, ep_target_names, device
            ),
        }

        # Action sensitivity & z_ref / cond_z variance norms
        z_ref_arr = stage_arrays["S2_reader_L3_zref"]
        cond_z_arr = stage_arrays["S3_cond_z"]
        cond_h_arr = np.stack([nodemo_by_task[str(episodes[g]["task"])]["cond_h"] for g in test_gids], axis=0)
        z_to_h_norm_ratio = float(np.linalg.norm(cond_z_arr, axis=-1).mean() / max(np.linalg.norm(cond_h_arr, axis=-1).mean(), 1e-8))
        act_sens = _compute_action_sensitivity(acts_true, acts_nodemo, tasks_np, bib_np)
        attn_sum = _summarize_attn_list(attn_recs, bib_np)

        # ---- Protocol 2: `global_fixed_q` (Zero Query Variance Across ALL 500 Demos!) ----
        gfq_per_q: Dict[str, Any] = {}
        for gq_name, gq_task, q_g in global_queries:
            gz_list, gcz_list, gcf_list, ga_list = [], [], [], []
            for i in range(N):
                d_t = demo_seqs[i].unsqueeze(0).to(device)
                out_g = _forward_all_stages(policy, q_g, d_t, no_demo=False, need_weights=False, fixed_noise=fixed_noise)
                gz_list.append(out_g["z_layers"][3].reshape(-1))
                gcz_list.append(out_g["cond_z"])
                gcf_list.append(out_g["cond_full"])
                ga_list.append(out_g["pred_act_7d"].reshape(-1))
            gfq_per_q[gq_name] = {
                "query_task": gq_task,
                "S2_reader_L3_zref": _eval_stage_cv(np.stack(gz_list), Y_np, tasks_np, gids_np, bib_np, folds_np, ep_target_names, device),
                "S3_cond_z": _eval_stage_cv(np.stack(gcz_list), Y_np, tasks_np, gids_np, bib_np, folds_np, ep_target_names, device),
                "S3_cond_full": _eval_stage_cv(np.stack(gcf_list), Y_np, tasks_np, gids_np, bib_np, folds_np, ep_target_names, device),
                "S4_pred_act": _eval_stage_cv(np.stack(ga_list), Y_np, tasks_np, gids_np, bib_np, folds_np, ep_target_names, device),
            }

        # Average global_fixed_q macro R2 across the 2 global queries
        gfq_avg: Dict[str, Dict[str, float]] = {}
        for sk in ("S2_reader_L3_zref", "S3_cond_z", "S3_cond_full", "S4_pred_act"):
            gfq_avg[sk] = {}
            for reg in ("raw", "within_task_resid"):
                for sl in ("all", "bib", "non_bib"):
                    vals = [gfq_per_q[gq_name][sk][reg][sl]["macro_r2"] for gq_name, _, _ in global_queries]
                    gfq_avg[sk][f"{reg}_{sl}_macro_r2"] = round(float(np.mean(vals)), 4)

        summary["models"][mk] = {
            "label": spec["label"],
            "alpha_m": round(alpha_m_val, 5) if alpha_m_val is not None else None,
            "cond_z_to_h_norm_ratio": round(z_to_h_norm_ratio, 4),
            "task_fixed_q": {
                "stages": tfq_stages,
                "controls": controls,
                "action_sensitivity": act_sens,
                "attention": attn_sum,
            },
            "global_fixed_q": {
                "avg": gfq_avg,
                "per_query": gfq_per_q,
            },
            "elapsed_sec": round(time.monotonic() - t_m, 2),
        }

        # Concise progress line
        r_s0 = tfq_stages["S0_enc_rel"]["within_task_resid"]["all"]["macro_r2"]
        r_s1 = tfq_stages["S1_proj_rel"]["within_task_resid"]["all"]["macro_r2"]
        r_s2 = tfq_stages["S2_reader_L3_zref"]["within_task_resid"]["all"]["macro_r2"]
        r_s3 = tfq_stages["S3_cond_z"]["within_task_resid"]["all"]["macro_r2"]
        r_s4 = tfq_stages["S4_pred_act"]["within_task_resid"]["all"]["macro_r2"]
        r_shuf = controls["shuffled_wt_zref"]["within_task_resid"]["all"]["macro_r2"]
        g_s2 = gfq_avg["S2_reader_L3_zref"]["raw_all_macro_r2"]
        g_s3 = gfq_avg["S3_cond_z"]["raw_all_macro_r2"]
        g_s4 = gfq_avg["S4_pred_act"]["raw_all_macro_r2"]
        l3_rel_lift = attn_sum["all"]["L3"]["rel_win_lift"]
        l3_sink = attn_sum["all"]["L3"]["sink_mass"]
        print(
            f"[{mk:13s}] WT-Resid R2: S0={r_s0:.3f} -> S1={r_s1:.3f} -> zref={r_s2:.3f} -> condZ={r_s3:.3f} -> act={r_s4:.3f} (shuf={r_shuf:.3f}) | "
            f"GlobalQ Raw: zref={g_s2:.3f} condZ={g_s3:.3f} act={g_s4:.3f} | L3 relLift={l3_rel_lift:.2f}x sink={l3_sink:.2f} | z/h={z_to_h_norm_ratio:.2f}",
            flush=True,
        )

        del policy, demo_seqs
        torch.cuda.empty_cache()

    out_json = D61_DIAG2_DIR / "downstream_flow_summary.json"
    atomic_write_json(summary, out_json)
    print(f"[D6.1 Part2 DONE] Saved -> {out_json} (total {time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
