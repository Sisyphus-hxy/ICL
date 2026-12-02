"""E23 Unified Full-Pool Top-K Donor Retrieval (Clip-Level & Episode-Level, with No-Match).

Supports all Phase 1 matchers with exact GPU retrieval:
  - `random`             : Uniform random cross-episode donor from pool
  - `raw_g2_reuse_qk`    : Original G2 Full `UnifiedReuseModule` (q_proj, k_proj on z_op)
  - `raw_g2_cosine`      : Original G2 Full normalized frozen latent cosine (3072D)
  - `raw_noreuse_cosine` : Original G2-NoReuse normalized frozen latent cosine (3072D)
  - `full_anchor`        : G2 Full + 5% Action-Anchored Ridge Calibrator (cos(z_i, z_j) - beta * ||W z_i - W z_j||)
  - `noreuse_anchor`     : G2-NoReuse + 5% Action-Anchored Ridge Calibrator

All No-Match thresholds are calibrated identically and strictly on internal `S5_cal_val -> S5_cal_train`
(ZERO U_95% actions, ZERO val actions, ZERO task_id).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import (
    DEFAULT_SEED,
    E23_CACHE_DIR,
    E23_RETRIEVAL_DIR,
    E23_SCORERS_DIR,
    EMBED_DIM,
    NUM_BEHAVIOR_TOKENS,
    OP_DIM,
)
from .action_reusability import (
    build_episode_binned_action_phi,
    compute_pairwise_episode_action_dist,
    extract_weighted_action_phi,
    fit_action_reusability_stats,
    load_allowed_segment_actions,
    load_segment_metadata,
)
from .audit_and_cache import CAL_SPLIT_PATH
from .relation_scorer import (
    ActionAnchoredRelationScorer,
    _calibrate_nomatch_threshold_on_cal_val,
    load_trained_scorer,
)


@dataclass
class MatcherBundle:
    matcher_key: str
    display_name: str
    encoder_key: Optional[str]
    symmetric: bool
    z_mean: Optional[torch.Tensor] = None
    s_c: float = 1.0
    scorer: Optional[ActionAnchoredRelationScorer] = None
    reuse_q_proj: Optional[nn.Module] = None
    reuse_k_proj: Optional[nn.Module] = None
    nomatch_clip_tau: float = -1e9
    nomatch_ep_tau: float = -1e9
    nomatch_cal_info: Optional[Dict[str, Any]] = None


def load_encoder_cache(encoder_key: str) -> Dict[str, Any]:
    path = E23_CACHE_DIR / f"{encoder_key}_mem_b_fp16.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen encoder cache {path}; run e23.audit_and_cache first.")
    return torch.load(path, map_location="cpu", weights_only=False)


def build_matcher(
    matcher_key: str,
    *,
    seed: int = DEFAULT_SEED,
    device: torch.device = torch.device("cuda"),
    encoder_caches: Optional[Dict[str, Dict[str, Any]]] = None,
) -> MatcherBundle:
    caches = encoder_caches if encoder_caches is not None else {}

    def _get_cache(ek: str) -> Dict[str, Any]:
        if ek not in caches:
            caches[ek] = load_encoder_cache(ek)
        return caches[ek]

    if matcher_key == "random":
        return MatcherBundle(matcher_key="random", display_name="Random (Full Pool)", encoder_key=None, symmetric=True)

    if matcher_key == "raw_g2_reuse_qk":
        c = _get_cache("e19_g2")
        rm = c["reuse_qk"]
        q_proj = nn.Sequential(nn.LayerNorm(NUM_BEHAVIOR_TOKENS * OP_DIM), nn.Linear(NUM_BEHAVIOR_TOKENS * OP_DIM, 256))
        k_proj = nn.Sequential(nn.LayerNorm(NUM_BEHAVIOR_TOKENS * OP_DIM), nn.Linear(NUM_BEHAVIOR_TOKENS * OP_DIM, 256))
        q_proj.load_state_dict({k.replace("q_proj.", ""): v for k, v in rm.items() if k.startswith("q_proj.")})
        k_proj.load_state_dict({k.replace("k_proj.", ""): v for k, v in rm.items() if k.startswith("k_proj.")})
        q_proj.eval().to(device)
        k_proj.eval().to(device)
        return MatcherBundle(
            matcher_key=matcher_key,
            display_name="Raw G2 (Reuse Q/K)",
            encoder_key="e19_g2",
            symmetric=False,
            z_mean=c["z_mean"].float(),
            s_c=float(c["latent_std_s_c"]),
            reuse_q_proj=q_proj,
            reuse_k_proj=k_proj,
        )

    if matcher_key == "raw_g2_cosine":
        c = _get_cache("e19_g2")
        return MatcherBundle(
            matcher_key=matcher_key,
            display_name="Raw G2 (Latent Cosine)",
            encoder_key="e19_g2",
            symmetric=True,
            z_mean=c["z_mean"].float(),
            s_c=float(c["latent_std_s_c"]),
        )

    if matcher_key == "raw_noreuse_cosine":
        c = _get_cache("g2_no_reuse")
        return MatcherBundle(
            matcher_key=matcher_key,
            display_name="Raw G2-NoReuse (Latent Cosine)",
            encoder_key="g2_no_reuse",
            symmetric=True,
            z_mean=c["z_mean"].float(),
            s_c=float(c["latent_std_s_c"]),
        )

    if matcher_key == "full_anchor":
        c = _get_cache("e19_g2")
        ckpt = E23_SCORERS_DIR / f"e19_g2_anchor_s{seed}" / "best_scorer.pt"
        scorer, pl = load_trained_scorer(ckpt, device=device)
        return MatcherBundle(
            matcher_key=matcher_key,
            display_name="G2 Full + Anchor",
            encoder_key="e19_g2",
            symmetric=True,
            z_mean=c["z_mean"].float(),
            s_c=float(c["latent_std_s_c"]),
            scorer=scorer,
            nomatch_clip_tau=float(pl["nomatch_calibration"]["clip_sim"]["threshold"]),
            nomatch_ep_tau=float(pl["nomatch_calibration"]["ep_sim"]["threshold"]),
            nomatch_cal_info=pl["nomatch_calibration"],
        )

    if matcher_key == "noreuse_anchor":
        c = _get_cache("g2_no_reuse")
        ckpt = E23_SCORERS_DIR / f"g2_no_reuse_anchor_s{seed}" / "best_scorer.pt"
        scorer, pl = load_trained_scorer(ckpt, device=device)
        return MatcherBundle(
            matcher_key=matcher_key,
            display_name="G2-NoReuse + Anchor",
            encoder_key="g2_no_reuse",
            symmetric=True,
            z_mean=c["z_mean"].float(),
            s_c=float(c["latent_std_s_c"]),
            scorer=scorer,
            nomatch_clip_tau=float(pl["nomatch_calibration"]["clip_sim"]["threshold"]),
            nomatch_ep_tau=float(pl["nomatch_calibration"]["ep_sim"]["threshold"]),
            nomatch_cal_info=pl["nomatch_calibration"],
        )

    raise ValueError(f"Unknown matcher_key={matcher_key!r}")


@torch.inference_mode()
def encode_segments_repr(
    bundle: MatcherBundle,
    z_raw: torch.Tensor,
    *,
    batch_size: int = 8192,
    device: torch.device = torch.device("cuda"),
    out_device: torch.device = torch.device("cpu"),
) -> Dict[str, Optional[torch.Tensor]]:
    """Encode raw `(N, 4, 768)` segment latents -> dict with `Q`, `K`, and optional `phi_hat`."""
    N = z_raw.shape[0]
    assert bundle.z_mean is not None
    zm = bundle.z_mean.to(device=device, dtype=torch.float32).reshape(1, NUM_BEHAVIOR_TOKENS, EMBED_DIM)
    q_chunks: List[torch.Tensor] = []
    k_chunks: List[torch.Tensor] = []
    p_chunks: List[torch.Tensor] = []

    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        zr = z_raw[s:e].to(device=device, dtype=torch.float32)
        if bundle.matcher_key == "raw_g2_reuse_qk":
            assert bundle.reuse_q_proj is not None and bundle.reuse_k_proj is not None
            zop = zr[:, :, :OP_DIM].reshape(e - s, -1)
            q = F.normalize(bundle.reuse_q_proj(zop), dim=-1)
            k = F.normalize(bundle.reuse_k_proj(zop), dim=-1)
            q_chunks.append(q.to(device=out_device))
            k_chunks.append(k.to(device=out_device))
        elif bundle.scorer is not None:
            zn = (zr - zm) / float(bundle.s_c)
            zu, ph = bundle.scorer.encode_unit_z_and_phi(zn)
            q_chunks.append(zu.to(device=out_device, dtype=torch.float16))
            p_chunks.append(ph.to(device=out_device, dtype=torch.float32))
        else:
            zn = (zr - zm) / float(bundle.s_c)
            zu = F.normalize(zn.reshape(e - s, -1), dim=-1)
            q_chunks.append(zu.to(device=out_device, dtype=torch.float16))

    Q = torch.cat(q_chunks, dim=0)
    K = torch.cat(k_chunks, dim=0) if k_chunks else Q
    phi_hat = torch.cat(p_chunks, dim=0) if p_chunks else None
    return {"Q": Q, "K": K, "phi_hat": phi_hat}


def _gather_ep_tensor(
    seg_t: torch.Tensor,
    mem_offsets: np.ndarray,
    mem_lengths: np.ndarray,
    episode_ids: np.ndarray,
    ep_bins: int = 16,
) -> torch.Tensor:
    n_eps = len(episode_ids)
    idx = np.empty((n_eps, ep_bins), dtype=np.int64)
    for i, ep in enumerate(episode_ids):
        lo, ml = int(mem_offsets[int(ep)]), int(mem_lengths[int(ep)])
        idx[i] = lo + np.linspace(0, ml - 1, ep_bins).round().astype(np.int64)
    idx_t = torch.from_numpy(idx.reshape(-1)).to(seg_t.device)
    return seg_t[idx_t].reshape(n_eps, ep_bins, seg_t.shape[-1])


def build_episode_repr(
    seg_repr: Dict[str, Optional[torch.Tensor]],
    mem_offsets: np.ndarray,
    mem_lengths: np.ndarray,
    episode_ids: np.ndarray,
    *,
    ep_bins: int = 16,
) -> Dict[str, Optional[torch.Tensor]]:
    Q = seg_repr["Q"]
    K = seg_repr["K"]
    P = seg_repr["phi_hat"]
    assert Q is not None and K is not None
    Q_ep = _gather_ep_tensor(Q, mem_offsets, mem_lengths, episode_ids, ep_bins)
    K_ep = Q_ep if (K is Q) else _gather_ep_tensor(K, mem_offsets, mem_lengths, episode_ids, ep_bins)
    P_ep = None if P is None else _gather_ep_tensor(P, mem_offsets, mem_lengths, episode_ids, ep_bins)
    return {"Q": Q_ep, "K": K_ep, "phi_hat": P_ep}


@torch.inference_mode()
def retrieve_topk_episodes_repr(
    bundle: MatcherBundle,
    q_repr: Dict[str, Optional[torch.Tensor]],
    q_ep_ids: np.ndarray,
    p_repr: Dict[str, Optional[torch.Tensor]],
    pool_ep_ids: np.ndarray,
    *,
    k: int = 16,
    chunk_size: int = 512,
    device: torch.device = torch.device("cuda"),
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact GPU temporally-aligned Top-K episode retrieval (excluding self episode)."""
    Qq, Kq, Pq = q_repr["Q"], q_repr["K"], q_repr["phi_hat"]
    Qp, Kp, Pp = p_repr["Q"], p_repr["K"], p_repr["phi_hat"]
    assert Qq is not None and Kq is not None and Qp is not None and Kp is not None

    Nq, G, D = Qq.shape
    Np = Qp.shape[0]
    use_anchor = (bundle.scorer is not None) and (Pq is not None) and (Pp is not None)
    beta_ep = float(bundle.scorer.beta_ep.item()) if use_anchor else 0.0

    Kp_f = Kp.to(device=device, dtype=torch.float32).reshape(Np, G * D)
    Qp_f = Kp_f if (Qp is Kp) else Qp.to(device=device, dtype=torch.float32).reshape(Np, G * D)
    Pp_f = Pp.to(device=device, dtype=torch.float32).reshape(Np, -1) / float(np.sqrt(G)) if use_anchor else None
    pool_ep_t = torch.from_numpy(pool_ep_ids.astype(np.int64)).to(device)

    out_pos = np.empty((Nq, k), dtype=np.int64)
    out_sc = np.empty((Nq, k), dtype=np.float32)

    for s in range(0, Nq, chunk_size):
        e = min(s + chunk_size, Nq)
        qq = Qq[s:e].to(device=device, dtype=torch.float32).reshape(e - s, G * D)
        sim = (qq @ Kp_f.T) / float(G)
        if bundle.symmetric and (Kq is not Qq):
            kq = Kq[s:e].to(device=device, dtype=torch.float32).reshape(e - s, G * D)
            sim = 0.5 * (sim + (kq @ Qp_f.T) / float(G))
        if use_anchor and beta_ep > 0.0:
            assert Pq is not None and Pp_f is not None
            pq = Pq[s:e].to(device=device, dtype=torch.float32).reshape(e - s, -1) / float(np.sqrt(G))
            dist_p = torch.cdist(pq, Pp_f, p=2)
            sim = sim - beta_ep * dist_p

        q_ep_t = torch.from_numpy(q_ep_ids[s:e].astype(np.int64)).to(device)
        sim = sim.masked_fill(q_ep_t[:, None] == pool_ep_t[None, :], -1e9)
        vals, idx = torch.topk(sim, k=min(k, Np - 1), dim=-1)
        out_pos[s:e] = idx.cpu().numpy()
        out_sc[s:e] = vals.cpu().numpy()

    return out_pos, out_sc


@torch.inference_mode()
def retrieve_topk_clips_repr(
    bundle: MatcherBundle,
    seg_repr: Dict[str, Optional[torch.Tensor]],
    q_seg_idx: np.ndarray,
    q_ep_ids: np.ndarray,
    pool_seg_idx: np.ndarray,
    pool_ep_ids: np.ndarray,
    *,
    k: int = 10,
    chunk_size: int = 256,
    device: torch.device = torch.device("cuda"),
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact GPU Top-K cross-episode clip retrieval over the full video segment pool."""
    Q_all, K_all, P_all = seg_repr["Q"], seg_repr["K"], seg_repr["phi_hat"]
    assert Q_all is not None and K_all is not None
    use_anchor = (bundle.scorer is not None) and (P_all is not None)
    beta_clip = float(bundle.scorer.beta_clip.item()) if use_anchor else 0.0

    p_idx_t = torch.from_numpy(pool_seg_idx)
    Kp = K_all[p_idx_t].to(device=device, dtype=torch.float32)
    Qp = Kp if (Q_all is K_all) else Q_all[p_idx_t].to(device=device, dtype=torch.float32)
    Pp = P_all[p_idx_t].to(device=device, dtype=torch.float32) if use_anchor else None
    pool_ep_t = torch.from_numpy(pool_ep_ids.astype(np.int64)).to(device)

    Nq = len(q_seg_idx)
    Np = len(pool_seg_idx)
    out_pos = np.empty((Nq, k), dtype=np.int64)
    out_sc = np.empty((Nq, k), dtype=np.float32)

    for s in range(0, Nq, chunk_size):
        e = min(s + chunk_size, Nq)
        qi_t = torch.from_numpy(q_seg_idx[s:e])
        qq = Q_all[qi_t].to(device=device, dtype=torch.float32)
        sim = qq @ Kp.T
        if bundle.symmetric and (K_all is not Q_all):
            kq = K_all[qi_t].to(device=device, dtype=torch.float32)
            sim = 0.5 * (sim + (kq @ Qp.T))
        if use_anchor and beta_clip > 0.0:
            assert P_all is not None and Pp is not None
            pq = P_all[qi_t].to(device=device, dtype=torch.float32)
            sim = sim - beta_clip * torch.cdist(pq, Pp, p=2)

        q_ep_t = torch.from_numpy(q_ep_ids[s:e].astype(np.int64)).to(device)
        sim = sim.masked_fill(q_ep_t[:, None] == pool_ep_t[None, :], -1e9)
        vals, idx = torch.topk(sim, k=min(k, Np - 1), dim=-1)
        out_pos[s:e] = idx.cpu().numpy()
        out_sc[s:e] = vals.cpu().numpy()

    return out_pos, out_sc


@torch.inference_mode()
def calibrate_matcher_nomatch_on_s5_cal_val(
    bundle: MatcherBundle,
    seg_repr: Dict[str, Optional[torch.Tensor]],
    *,
    device: torch.device = torch.device("cuda"),
) -> MatcherBundle:
    """Calibrate No-Match thresholds strictly on S5_cal_val -> S5_cal_train (ZERO U95/val/task_id!)."""
    if bundle.matcher_key == "random":
        return bundle

    cal_split = json.loads(CAL_SPLIT_PATH.read_text())
    s5_eps = cal_split["s5_episode_indices"]
    cal_train_eps = cal_split["cal_train_episode_indices"]
    cal_val_eps = cal_split["cal_val_episode_indices"]

    tr_act = load_allowed_segment_actions(cal_train_eps, allowed_episode_ids=s5_eps)
    va_act = load_allowed_segment_actions(cal_val_eps, allowed_episode_ids=s5_eps)
    stats = fit_action_reusability_stats(tr_act)
    meta = load_segment_metadata()

    tr_phi = extract_weighted_action_phi(tr_act["actions_7d"], stats).to(device)
    va_phi = extract_weighted_action_phi(va_act["actions_7d"], stats).to(device)

    # Clip-level cal_val -> cal_train
    top_pos_c, top_sc_c = retrieve_topk_clips_repr(
        bundle,
        seg_repr,
        va_act["seg_global_idx"],
        va_act["seg_ep_ids"],
        tr_act["seg_global_idx"],
        tr_act["seg_ep_ids"],
        k=1,
        device=device,
    )
    clip_d = torch.linalg.norm(va_phi - tr_phi[torch.from_numpy(top_pos_c[:, 0]).to(device)], dim=-1).cpu().numpy()

    # Episode-level cal_val -> cal_train
    tr_ep_repr = build_episode_repr(seg_repr, meta["mem_offsets"], meta["mem_lengths"], tr_act["episode_ids"], ep_bins=stats.ep_bins)
    va_ep_repr = build_episode_repr(seg_repr, meta["mem_offsets"], meta["mem_lengths"], va_act["episode_ids"], ep_bins=stats.ep_bins)
    top_pos_e, top_sc_e = retrieve_topk_episodes_repr(
        bundle, va_ep_repr, va_act["episode_ids"], tr_ep_repr, tr_act["episode_ids"], k=1, device=device
    )

    tr_ep_phi = build_episode_binned_action_phi(tr_phi, tr_act["ep_local_offsets"], ep_bins=stats.ep_bins)
    va_ep_phi = build_episode_binned_action_phi(va_phi, va_act["ep_local_offsets"], ep_bins=stats.ep_bins)
    ep_d_mat = compute_pairwise_episode_action_dist(va_ep_phi, tr_ep_phi)
    ep_d = ep_d_mat[torch.arange(len(va_ep_phi), device=device), torch.from_numpy(top_pos_e[:, 0]).to(device)].cpu().numpy()

    cal_clip = _calibrate_nomatch_threshold_on_cal_val(top_sc_c[:, 0], clip_d, stats.seg_good_d_act)
    cal_ep = _calibrate_nomatch_threshold_on_cal_val(top_sc_e[:, 0], ep_d, stats.ep_good_d_act)
    bundle.nomatch_clip_tau = float(cal_clip["threshold"])
    bundle.nomatch_ep_tau = float(cal_ep["threshold"])
    bundle.nomatch_cal_info = {"clip_sim": cal_clip, "ep_sim": cal_ep}
    return bundle


def export_phase2_donor_table(
    matcher_key: str,
    *,
    top_k: int = 16,
    seed: int = DEFAULT_SEED,
    device: torch.device = torch.device("cuda"),
    encoder_caches: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Path:
    """Export strictly zero-task-id, zero-U95-action donor retrieval table for S_5% -> V_100%."""
    from e20 import E5_CACHE_DIR

    E23_RETRIEVAL_DIR.mkdir(parents=True, exist_ok=True)
    episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    cal_split = json.loads(CAL_SPLIT_PATH.read_text())
    s5_eps = np.array(cal_split["s5_episode_indices"], dtype=np.int64)
    v100_eps = np.array([i for i, e in enumerate(episodes) if e["fold"] == "train"], dtype=np.int64)
    meta = load_segment_metadata()

    caches = encoder_caches if encoder_caches is not None else {}
    bundle = build_matcher(matcher_key, seed=seed, device=device, encoder_caches=caches)
    assert bundle.encoder_key is not None
    mem_b = caches[bundle.encoder_key]["mem_b"]

    seg_repr = encode_segments_repr(bundle, mem_b, device=device, out_device=torch.device("cpu"))
    bundle = calibrate_matcher_nomatch_on_s5_cal_val(bundle, seg_repr, device=device)

    s5_ep_repr = build_episode_repr(seg_repr, meta["mem_offsets"], meta["mem_lengths"], s5_eps, ep_bins=16)
    v100_ep_repr = build_episode_repr(seg_repr, meta["mem_offsets"], meta["mem_lengths"], v100_eps, ep_bins=16)

    top_pos, top_sc = retrieve_topk_episodes_repr(
        bundle, s5_ep_repr, s5_eps, v100_ep_repr, v100_eps, k=top_k, device=device
    )
    top_ep_ids = v100_eps[top_pos]
    is_nomatch = top_sc[:, 0] < bundle.nomatch_ep_tau

    out_path = E23_RETRIEVAL_DIR / f"s5_to_v100_{matcher_key}_s{seed}.pt"
    torch.save(
        {
            "matcher_key": matcher_key,
            "display_name": bundle.display_name,
            "encoder_key": bundle.encoder_key,
            "seed": int(seed),
            "uses_task_id": False,
            "uses_u95_actions": False,
            "query_ep_ids": s5_eps,
            "pool_ep_ids": v100_eps,
            "topk_donor_ep_ids": top_ep_ids,
            "topk_scores": top_sc,
            "nomatch_ep_tau": float(bundle.nomatch_ep_tau),
            "is_nomatch": is_nomatch,
            "nomatch_cal_info": bundle.nomatch_cal_info,
        },
        out_path,
    )
    print(
        f"[E23 Retrieval] Exported {out_path.name} | queries={len(s5_eps)}, pool={len(v100_eps)}, "
        f"top_k={top_k}, nomatch_tau={bundle.nomatch_ep_tau:.4f}, nomatch_rate={100*is_nomatch.mean():.2f}%",
        flush=True,
    )
    return out_path
