#!/usr/bin/env python3
"""Phase 2 — Active-Cell & Anchor E0 Root-Cause Diagnosis.

Deeply analyzes why `D3 -> D13-Reuse` showed:
  - LIBERO cam0/cam1 Top-8 flip: 24.8%/75.2% -> 79.7%/20.3%
  - LIBERO Active P@8 drop: 0.450 -> 0.066
  - DROID Top-8 wrist concentration: 94.2% on cam1 (wrist)

Measures across domains (`libero_chain`, `libero_combination`, `droid`, `robolab_sim`, `robolab_real`),
cameras (`cam0=exterior`, `cam1=wrist`), and episode phases (`early/mid/late`):
  1. Raw dynamic energy `s_raw = ||z0(fut) - alpha*z0(static_twin(fut))||_2` per camera
     and static baseline norm `||z0(static_twin(fut))||_2` per camera!
  2. Active P@8 under MULTIPLE reference ground-truth definitions:
     - `fut_vs_curr` (exact D13 `eval_diagnostics.py` definition: `||cf - cc||`)
     - `within_fut` (`mean ||cf[t+1] - cf[t]||`)
     - `within_curr` (`mean ||cc[t+1] - cc[t]||`)
     - `per_cam_p4_fut_vs_curr` (within-camera Top-4 overlap)
     - `fut_vs_fut0` (`mean ||cf[t] - cf[0]||`, matches `make_static_twin_p4x4(cf)`!)
  3. Cross-anchor Top-8 overlap (IoU and P@8) between `D3-E0`, `D13-E0`, `D13-E0 (per-cam Top-4)`,
     `LAM_Base`, `D13-LAM`, and `DINO motion`.
  4. Exact spatial 4x4 heatmaps per camera for each anchor & domain, saved as JSON + PNG figures.
  5. Representative high-disagreement failure cases (exact episode ID, chunk index, camera energy ratio,
     which cells D3-E0 vs D13-E0 picked, and whether D13-E0 picked static background border cells!).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    CTX_DIM,
    DINO_DIM,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    STATIC_ALPHA,
)
from exp_d.d2.model import make_static_twin_p4x4
from exp_d.d3 import BG_SALIENCY_FLOOR, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import compute_self_supervised_saliency, load_frozen_d3_encoder
from exp_d.d13 import (
    D13_AUDIT_DIR,
    LIBERO_P4X4_CACHE_DIR,
    LIBERO_S4_CACHE_DIR,
    resolve_droid_cache_dir,
    resolve_model_artifacts,
)
from exp_d.d13.data import _sample_strided_triplets
from exp_d.d13.model import sdpa_cudnn_context
from exp_d.d13.robolab import ROBOLAB_CACHE_DIR, ROBOLAB_REAL_PROMPT_DIR
from exp_d.d13_1 import FIGURES_DIR, PHASE2_DIR, ensure_d13_1_dirs


def compute_per_cam_topk_gate(
    s_raw: torch.Tensor,
    *,
    k_per_cam: int = 4,
    bg_floor: float = BG_SALIENCY_FLOOR,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-camera independent Top-k (e.g. Top-4 cam0 + Top-4 cam1 = 8 total).

    Uses per-camera max normalization? Wait: check both raw global s_norm with per-cam mask
    and per-cam max normalization! Here for strict parity with `Arm E` (only mask change),
    we keep `s_norm = s_raw / s_raw.max(dim=-1, keepdim=True)` identical to `compute_self_supervised_saliency`!
    """
    s_norm = s_raw / s_raw.max(dim=-1, keepdim=True).values.clamp_min(1e-6)
    _, idx0 = torch.topk(s_raw[:, :NUM_PATCHES_4X4], k=k_per_cam, dim=-1, sorted=True)
    _, idx1 = torch.topk(s_raw[:, NUM_PATCHES_4X4:], k=k_per_cam, dim=-1, sorted=True)
    top_idx = torch.cat([idx0, idx1 + NUM_PATCHES_4X4], dim=-1)
    is_top = torch.zeros_like(s_raw, dtype=torch.bool).scatter_(1, top_idx, True)
    gate = torch.where(is_top, s_norm, float(bg_floor) * s_norm)
    return gate, top_idx, is_top


def _p_at_k(mask_a: torch.Tensor, mask_b: torch.Tensor, k: int = 8) -> float:
    return float((mask_a & mask_b).float().sum(dim=-1).mean().item() / float(k))


def _iou(mask_a: torch.Tensor, mask_b: torch.Tensor) -> float:
    inter = (mask_a & mask_b).float().sum(dim=-1)
    union = (mask_a | mask_b).float().sum(dim=-1).clamp_min(1.0)
    return float((inter / union).mean().item())


def _mask_from_topidx(top_idx: torch.Tensor) -> torch.Tensor:
    return torch.zeros((top_idx.shape[0], NUM_SPATIAL_TOKENS), dtype=torch.bool, device=top_idx.device).scatter_(1, top_idx, True)


def _load_domain_packs_with_phase(val_clips: int = 512, seed: int = 42123) -> Dict[str, Dict[str, Any]]:
    packs: Dict[str, Dict[str, Any]] = {}
    vrng = np.random.default_rng(seed)
    step = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)

    for bm in ("chain", "combination"):
        idx = P4x4ShardIndex(p4x4_cache_dir=LIBERO_P4X4_CACHE_DIR, s4_cache_dir=LIBERO_S4_CACHE_DIR, benchmark=bm)
        vrecs = sorted(
            [r for r in idx.records_by_gid.values() if r["split"] == "val" and int(r["length"]) >= CHUNK_FRAMES_S4 + 1],
            key=lambda r: int(r["ep_id"]),
        )
        chosen_idx = vrng.choice(len(vrecs), size=min(val_clips, len(vrecs)), replace=False)
        chosen = [vrecs[i] for i in sorted(chosen_idx.tolist())]
        N = len(chosen)
        cc = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, DINO_DIM), dtype=torch.float16)
        cf = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, DINO_DIM), dtype=torch.float16)
        ep_ids, phases, tasks = [], [], []
        lens = np.array([int(r["length"]) for r in chosen], dtype=np.int64)
        kc, kf, _ = _sample_strided_triplets(lens, vrng, frame_step=1)
        mm: Dict[str, np.ndarray] = {}
        for i, rec in enumerate(chosen):
            pf = rec["patches_file"]
            if pf not in mm:
                mm[pf] = np.load(LIBERO_P4X4_CACHE_DIR / pf, mmap_mode="r")
            off, ln = int(rec["offset"]), int(rec["length"])
            cc[i] = torch.from_numpy(np.array(mm[pf][off + np.minimum(kc[i] + step, ln - 1)], dtype=np.float16, copy=True))
            cf[i] = torch.from_numpy(np.array(mm[pf][off + np.minimum(kf[i] + step, ln - 1)], dtype=np.float16, copy=True))
            ep_ids.append(int(rec["ep_id"]))
            phases.append(float(kc[i]) / max(ln - 1, 1))
            tasks.append(str(rec["task"]))
        mm.clear()
        packs[f"libero_{bm}"] = {
            "clip_curr": cc,
            "clip_fut": cf,
            "ep_ids": np.asarray(ep_ids),
            "phases": np.asarray(phases),
            "tasks": tasks,
        }

    # DROID val pack (also try to recover phase if available, else uniform fallback)
    dp = torch.load(D13_AUDIT_DIR / "droid_val_packs.pt", map_location="cpu", weights_only=False)["droid"]
    N_d = int(dp["clip_curr"].shape[0])
    packs["droid"] = {
        "clip_curr": dp["clip_curr"],
        "clip_fut": dp["clip_fut"],
        "ep_ids": dp["ep_ids"].numpy(),
        "phases": np.full((N_d,), -1.0),
        "tasks": ["droid"] * N_d,
    }

    # RoboLab sim
    rb_bank = torch.load(ROBOLAB_CACHE_DIR / "robolab_p4x4_s3_bank.pt", map_location="cpu", weights_only=False)
    rb_p = rb_bank["patches_s3"]
    rb_sp = rb_bank["ep_s3_spans"]
    rb_eps = [r for r in rb_bank["manifest"]["episodes"] if r["split"] in ("val", "test_prompt")]
    rrng = np.random.default_rng(seed + 7)
    refs = []
    for r in rb_eps:
        eid = int(r["ep_id"])
        _, ln = rb_sp[eid]
        m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
        for ci in range(max(1, m - 1)):
            refs.append((eid, ci, ln, r["task"]))
    pick = rrng.choice(len(refs), size=min(val_clips, len(refs)), replace=False)
    N_r = len(pick)
    cc_r = torch.empty((N_r, CHUNK_FRAMES_S4, 2, 16, DINO_DIM), dtype=torch.float16)
    cf_r = torch.empty((N_r, CHUNK_FRAMES_S4, 2, 16, DINO_DIM), dtype=torch.float16)
    ep_r, ph_r, tk_r = [], [], []
    for i, pi in enumerate(sorted(pick.tolist())):
        eid, ci, ln, tk = refs[pi]
        off, _ = rb_sp[eid]
        base = ci * CHUNK_FRAMES_S4 + step
        cc_r[i] = rb_p[off + np.minimum(base, ln - 1)]
        cf_r[i] = rb_p[off + np.minimum(base + CHUNK_FRAMES_S4, ln - 1)]
        ep_r.append(eid)
        ph_r.append(float(ci * CHUNK_FRAMES_S4) / max(ln - 1, 1))
        tk_r.append(tk)
    packs["robolab_sim"] = {
        "clip_curr": cc_r,
        "clip_fut": cf_r,
        "ep_ids": np.asarray(ep_r),
        "phases": np.asarray(ph_r),
        "tasks": tk_r,
    }

    # RoboLab real prompts
    rp_manifest = json.loads((ROBOLAB_REAL_PROMPT_DIR / "real_prompts_manifest.json").read_text())
    droid_dir = resolve_droid_cache_dir(None)
    mm_d: Dict[str, np.ndarray] = {}
    seen = set()
    rcc, rcf, rep, rph, rtk = [], [], [], [], []
    for tn, plist in sorted(rp_manifest.items()):
        for rec in plist:
            eid = int(rec["ep_id"])
            if eid in seen:
                continue
            seen.add(eid)
            ln = int(rec["length"])
            ce = rec["cameras"]["exterior_1_left"]
            cw = rec["cameras"]["wrist_left"]
            for ci in (ce, cw):
                if ci["patches_file"] not in mm_d:
                    mm_d[ci["patches_file"]] = np.load(droid_dir / ci["patches_file"], mmap_mode="r")
            ae = np.array(mm_d[ce["patches_file"]][ce["shard_offset"]:ce["shard_offset"] + ln], dtype=np.float16, copy=True)
            aw = np.array(mm_d[cw["patches_file"]][cw["shard_offset"]:cw["shard_offset"] + ln], dtype=np.float16, copy=True)
            ep_p = torch.from_numpy(np.stack([ae, aw], axis=1))
            m = min((ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4, 48)
            for ci in range(0, m, 2):
                base = ci * CHUNK_FRAMES_S4 + step
                rcc.append(ep_p[np.minimum(base, ln - 1)])
                rcf.append(ep_p[np.minimum(base + CHUNK_FRAMES_S4, ln - 1)])
                rep.append(eid)
                rph.append(float(ci * CHUNK_FRAMES_S4) / max(ln - 1, 1))
                rtk.append(tn)
    mm_d.clear()
    packs["robolab_real"] = {
        "clip_curr": torch.stack(rcc, dim=0),
        "clip_fut": torch.stack(rcf, dim=0),
        "ep_ids": np.asarray(rep),
        "phases": np.asarray(rph),
        "tasks": rtk,
    }
    return packs


@torch.inference_mode()
def _compute_anchor_energies(
    enc: torch.nn.Module,
    cc: torch.Tensor,
    cf: torch.Tensor,
    device: torch.device,
    static_alpha: float = STATIC_ALPHA,
) -> Dict[str, torch.Tensor]:
    N = int(cc.shape[0])
    s_raw_l, s_fut_l, s_st_l = [], [], []
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast(device_type="cpu", enabled=False)
    for s in range(0, N, 128):
        e = min(s + 128, N)
        fb = cf[s:e].to(device).float()
        sf = make_static_twin_p4x4(fb, None)
        with sdpa_cudnn_context(device.type == "cuda"), amp_ctx:
            zf = enc(fb)[:, :, CTX_DIM:].float()
            csf = enc(sf)[:, :, CTX_DIM:].float()
        tgt = zf - static_alpha * csf
        s_raw_l.append(tgt.norm(dim=-1).cpu())
        s_fut_l.append(zf.norm(dim=-1).cpu())
        s_st_l.append(csf.norm(dim=-1).cpu())
    return {
        "s_raw": torch.cat(s_raw_l, dim=0),      # (N, 32)
        "z0_fut_norm": torch.cat(s_fut_l, dim=0),
        "c0_fut_norm": torch.cat(s_st_l, dim=0),
    }


def _summarize_saliency(s_raw: torch.Tensor, mot_masks: Dict[str, torch.Tensor], phases: np.ndarray, *, pc4: bool = False) -> Dict[str, Any]:
    N = int(s_raw.shape[0])
    if pc4:
        gate, top8, is_top = compute_per_cam_topk_gate(s_raw, k_per_cam=4, bg_floor=BG_SALIENCY_FLOOR)
    else:
        gate, top8, is_top, _ = compute_self_supervised_saliency(s_raw[..., None], top_k=TOP_K_ACTIVE_CELLS, bg_floor=BG_SALIENCY_FLOOR)

    c0_raw = s_raw[:, :16]
    c1_raw = s_raw[:, 16:]
    cam0_frac = float(((top8 // 16) == 0).float().mean().item())
    # Fraction of clips where cam0 wins >=6/8 or >=7/8 or ALL 8/8 cells
    n_c0_per_clip = is_top[:, :16].sum(dim=-1).float()
    all_c0 = float((n_c0_per_clip == 8).float().mean().item())
    all_c1 = float((n_c0_per_clip == 0).float().mean().item())

    # Spatial selection probabilities (2, 4, 4)
    counts = torch.bincount(top8.reshape(-1), minlength=32).float()
    probs = (counts / counts.sum().clamp_min(1.0)).numpy()
    energy_mean = s_raw.mean(dim=0).numpy()
    ent = float(-np.sum(np.maximum(probs, 1e-12) * np.log(np.maximum(probs, 1e-12))))

    # Border vs interior cells on 4x4 grid: center = {5,6,9,10}
    center_idx = np.array([5, 6, 9, 10, 21, 22, 25, 26], dtype=np.int64)
    center_share = float(probs[center_idx].sum())
    # Row-wise share on cam0 (top rows 0-1 vs bottom rows 2-3)
    c0_top_rows = float(probs[:8].sum())
    c0_bot_rows = float(probs[8:16].sum())

    # Precision@8 against multiple motion ground truths
    p_at_8 = {k: round(_p_at_k(is_top, mm, k=8), 4) for k, mm in mot_masks.items()}
    # Within-camera energy correlation with DINO motion
    c0_energy_ratio = float(c1_raw.mean() / c0_raw.mean().clamp_min(1e-8))

    # Top-8 energy share and bg_floor ratio
    e_sq = s_raw.square()
    top8_e_share = float((e_sq[is_top].sum() / e_sq.sum().clamp_min(1e-12)).item())
    bot_over_top_gate = float((gate[~is_top].mean() / gate[is_top].mean().clamp_min(1e-8)).item())

    # Phase breakdown (early/mid/late) if phases available
    phase_stats: Dict[str, Any] = {}
    if np.all(phases >= 0):
        for pname, lo, hi in (("early", 0.0, 0.333), ("mid", 0.333, 0.667), ("late", 0.667, 1.01)):
            idx = np.where((phases >= lo) & (phases < hi))[0]
            if len(idx) == 0:
                continue
            it = is_top[idx]
            sr = s_raw[idx]
            phase_stats[pname] = {
                "n": int(len(idx)),
                "cam0_top8_frac": round(float(it[:, :16].float().sum().item() / (len(idx) * 8.0)), 4),
                "c0_energy_mean": round(float(sr[:, :16].mean().item()), 4),
                "c1_energy_mean": round(float(sr[:, 16:].mean().item()), 4),
                "c1_over_c0_energy": round(float(sr[:, 16:].mean().item() / max(sr[:, :16].mean().item(), 1e-8)), 4),
                "p_at_8_fut_vs_curr": round(_p_at_k(it, mot_masks["fut_vs_curr"][idx], k=8), 4),
                "p_at_8_within_fut": round(_p_at_k(it, mot_masks["within_fut"][idx], k=8), 4),
            }

    return {
        "n_clips": N,
        "cam0_top8_frac": round(cam0_frac, 4),
        "cam1_top8_frac": round(1.0 - cam0_frac, 4),
        "mean_c0_cells_per_clip": round(float(n_c0_per_clip.mean().item()), 3),
        "all_8_in_cam0_frac": round(all_c0, 4),
        "all_8_in_cam1_frac": round(all_c1, 4),
        "c0_energy_mean": round(float(c0_raw.mean().item()), 4),
        "c1_energy_mean": round(float(c1_raw.mean().item()), 4),
        "c0_energy_p90": round(float(torch.quantile(c0_raw.reshape(-1), 0.90).item()), 4),
        "c1_energy_p90": round(float(torch.quantile(c1_raw.reshape(-1), 0.90).item()), 4),
        "c1_over_c0_energy_ratio": round(c0_energy_ratio, 4),
        "center8_sel_share": round(center_share, 4),
        "cam0_top_half_sel_share": round(c0_top_rows, 4),
        "cam0_bot_half_sel_share": round(c0_bot_rows, 4),
        "spatial_entropy": round(ent, 4),
        "spatial_eff_cells": round(float(np.exp(ent)), 2),
        "top8_energy_share": round(top8_e_share, 4),
        "bot24_over_top8_gated": round(bot_over_top_gate, 4),
        "p_at_8_vs_dino_motion": p_at_8,
        "cell_selection_probs": [round(float(x), 4) for x in probs.tolist()],
        "cell_energy_mean": [round(float(x), 4) for x in energy_mean.tolist()],
        "phase_breakdown": phase_stats,
    }


def _plot_heatmaps(res: Dict[str, Any]) -> Path:
    domains = ["libero_chain", "libero_combination", "droid", "robolab_sim", "robolab_real"]
    anchors = ["d3_e0", "d13_e0", "dino_fut_vs_curr", "dino_within_fut"]
    fig, axes = plt.subplots(len(domains), len(anchors) * 2, figsize=(16, 2.6 * len(domains)), constrained_layout=True)
    for ri, dom in enumerate(domains):
        dinfo = res["domains"][dom]
        for ci, ak in enumerate(anchors):
            if ak.startswith("dino_"):
                key = ak[len("dino_"):]
                probs = np.asarray(dinfo["motion_gt_heatmaps"][key], dtype=np.float32)
                title_base = f"DINO {key}"
            else:
                probs = np.asarray(dinfo["anchors"][ak]["cell_selection_probs"], dtype=np.float32)
                c0p = dinfo["anchors"][ak]["cam0_top8_frac"] * 100.0
                title_base = f"{ak.upper()} (c0={c0p:.0f}%)"
            for cam in (0, 1):
                ax = axes[ri, ci * 2 + cam]
                mat = probs[cam * 16 : (cam + 1) * 16].reshape(4, 4)
                im = ax.imshow(mat, vmin=0.0, vmax=max(0.15, float(mat.max())), cmap="magma")
                ax.set_xticks([]); ax.set_yticks([])
                if ri == 0:
                    ax.set_title(f"{title_base}\n{'cam0 (ext)' if cam==0 else 'cam1 (wrist)'}", fontsize=8)
                if ci == 0 and cam == 0:
                    ax.set_ylabel(dom, fontsize=9, fontweight="bold")
                for y in range(4):
                    for x in range(4):
                        ax.text(x, y, f"{mat[y,x]*100:.0f}", ha="center", va="center", color="cyan" if mat[y,x] > 0.08 else "white", fontsize=6)
    fig.suptitle("Phase 2 — Active-Cell Top-8 Spatial Selection Heatmaps (% per cell) across Anchors & Domains", fontsize=11, fontweight="bold")
    out_p = FIGURES_DIR / "fig_phase2_e0_cam_heatmaps.png"
    fig.savefig(out_p, dpi=150)
    plt.close(fig)
    return out_p


def _plot_energy_and_overlap(res: Dict[str, Any]) -> Path:
    domains = ["libero_chain", "libero_combination", "droid", "robolab_sim", "robolab_real"]
    x = np.arange(len(domains))
    w = 0.22
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), constrained_layout=True)

    # Panel 1: cam0 Top-8 %
    for i, (ak, lbl, col) in enumerate([
        ("d3_e0", "D3-E0", "#2ca02c"),
        ("d13_e0", "D13-E0", "#d62728"),
        ("lam_base", "LAM_Base", "#1f77b4"),
        ("d13_lam", "D13-LAM", "#ff7f0e"),
    ]):
        vals = [res["domains"][d]["anchors"][ak]["cam0_top8_frac"] * 100.0 for d in domains]
        axes[0].bar(x + (i - 1.5) * w, vals, width=w, label=lbl, color=col)
    axes[0].axhline(50, color="gray", linestyle="--", linewidth=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(domains, rotation=20, ha="right", fontsize=8)
    axes[0].set_ylabel("cam0 (exterior) Top-8 Share (%)")
    axes[0].set_title("Camera Selection Distribution")
    axes[0].legend(fontsize=8)

    # Panel 2: c1 / c0 raw dynamic energy ratio
    for i, (ak, lbl, col) in enumerate([
        ("d3_e0", "D3-E0", "#2ca02c"),
        ("d13_e0", "D13-E0", "#d62728"),
        ("lam_base", "LAM_Base", "#1f77b4"),
        ("d13_lam", "D13-LAM", "#ff7f0e"),
    ]):
        vals = [res["domains"][d]["anchors"][ak]["c1_over_c0_energy_ratio"] for d in domains]
        axes[1].bar(x + (i - 1.5) * w, vals, width=w, label=lbl, color=col)
    axes[1].axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(domains, rotation=20, ha="right", fontsize=8)
    axes[1].set_ylabel("Mean Energy Ratio (cam1 / cam0)")
    axes[1].set_title("Raw Anchor Dynamic Energy Ratio")

    # Panel 3: P@8 vs DINO motion (fut_vs_curr vs within_fut)
    d3_fvc = [res["domains"][d]["anchors"]["d3_e0"]["p_at_8_vs_dino_motion"]["fut_vs_curr"] for d in domains]
    d13_fvc = [res["domains"][d]["anchors"]["d13_e0"]["p_at_8_vs_dino_motion"]["fut_vs_curr"] for d in domains]
    d13_wf = [res["domains"][d]["anchors"]["d13_e0"]["p_at_8_vs_dino_motion"]["within_fut"] for d in domains]
    d3_wf = [res["domains"][d]["anchors"]["d3_e0"]["p_at_8_vs_dino_motion"]["within_fut"] for d in domains]
    w2 = 0.2
    axes[2].bar(x - 1.5 * w2, d3_fvc, width=w2, label="D3-E0 vs fut-curr", color="#2ca02c")
    axes[2].bar(x - 0.5 * w2, d13_fvc, width=w2, label="D13-E0 vs fut-curr", color="#d62728")
    axes[2].bar(x + 0.5 * w2, d3_wf, width=w2, label="D3-E0 vs within-fut", color="#98df8a")
    axes[2].bar(x + 1.5 * w2, d13_wf, width=w2, label="D13-E0 vs within-fut", color="#ff9896")
    axes[2].axhline(0.25, color="gray", linestyle=":", linewidth=0.9, label="random (8/32)")
    axes[2].set_xticks(x); axes[2].set_xticklabels(domains, rotation=20, ha="right", fontsize=8)
    axes[2].set_ylabel("Active P@8")
    axes[2].set_title("Active P@8 Across Motion GT Definitions")
    axes[2].legend(fontsize=7)

    fig.suptitle("Phase 2 — Anchor E0 Camera Shift, Raw Energy Ratio & Motion Alignment", fontsize=11, fontweight="bold")
    out_p = FIGURES_DIR / "fig_phase2_phase_energy_breakdown.png"
    fig.savefig(out_p, dpi=150)
    plt.close(fig)
    return out_p


@torch.inference_mode()
def main() -> None:
    ensure_d13_1_dirs()
    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("[Phase2] Loading multi-domain packs with episode phases...", flush=True)
    packs = _load_domain_packs_with_phase(val_clips=512)

    # Load all anchor / reference encoders one by one to stay low on VRAM
    anchor_specs = [
        ("d3_e0", Path(resolve_model_artifacts("d3_cell_reuse", 42)["encoder_ckpt"]), "anchor"),
        ("d13_e0", Path(resolve_model_artifacts("d13_reuse", 42)["encoder_ckpt"]), "anchor"),
        ("lam_base", Path(resolve_model_artifacts("lam_base", 42)["encoder_ckpt"]), "local"),
        ("d13_lam", Path(resolve_model_artifacts("d13_lam", 42)["encoder_ckpt"]), "local"),
    ]
    energies: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {d: {} for d in packs}
    for ak, ckpt, which in anchor_specs:
        enc_wrap, _ = load_frozen_d3_encoder(ckpt, device=device)
        target_mod = enc_wrap.anchor_encoder if (which == "anchor" and enc_wrap.anchor_encoder is not None) else enc_wrap.local_encoder
        target_mod.eval()
        for dom, pk in packs.items():
            energies[dom][ak] = _compute_anchor_energies(target_mod, pk["clip_curr"], pk["clip_fut"], device)
        del enc_wrap
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  computed dynamic energies for {ak}", flush=True)

    # Summarize per domain
    out: Dict[str, Any] = {"domains": {}, "failure_cases": {}}
    for dom, pk in packs.items():
        cc = pk["clip_curr"].float()
        cf = pk["clip_fut"].float()
        N = int(cc.shape[0])
        # Compute 4 distinct DINO motion GT maps
        mot_fvc = (cf - cc).norm(dim=-1).mean(dim=1).reshape(N, 32)
        mot_wf = (cf[:, 1:] - cf[:, :-1]).norm(dim=-1).mean(dim=1).reshape(N, 32)
        mot_wc = (cc[:, 1:] - cc[:, :-1]).norm(dim=-1).mean(dim=1).reshape(N, 32)
        mot_f0 = (cf - cf[:, :1]).norm(dim=-1).mean(dim=1).reshape(N, 32)

        mot_maps = {"fut_vs_curr": mot_fvc, "within_fut": mot_wf, "within_curr": mot_wc, "fut_vs_fut0": mot_f0}
        mot_masks = {k: _mask_from_topidx(torch.topk(v, k=8, dim=-1).indices) for k, v in mot_maps.items()}
        mot_heatmaps = {
            k: [round(float(x), 4) for x in (torch.bincount(torch.topk(v, k=8, dim=-1).indices.reshape(-1), minlength=32).float() / (N * 8.0)).tolist()]
            for k, v in mot_maps.items()
        }
        mot_cam0 = {
            k: round(float(m[:, :16].float().sum().item() / (N * 8.0)), 4)
            for k, m in mot_masks.items()
        }
        mot_c1_over_c0 = {
            k: round(float(v[:, 16:].mean().item() / max(v[:, :16].mean().item(), 1e-8)), 4)
            for k, v in mot_maps.items()
        }

        anc_out = {}
        masks_by_anc: Dict[str, torch.Tensor] = {}
        for ak, _, _ in anchor_specs:
            sr = energies[dom][ak]["s_raw"]
            anc_out[ak] = _summarize_saliency(sr, mot_masks, pk["phases"], pc4=False)
            # Also record static baseline norm per camera
            c0f = energies[dom][ak]["c0_fut_norm"]
            anc_out[ak]["static_c0_norm_mean"] = round(float(c0f[:, :16].mean().item()), 4)
            anc_out[ak]["static_c1_norm_mean"] = round(float(c0f[:, 16:].mean().item()), 4)
            anc_out[ak]["static_c1_over_c0_ratio"] = round(float(c0f[:, 16:].mean().item() / max(c0f[:, :16].mean().item(), 1e-8)), 4)
            masks_by_anc[ak] = _mask_from_topidx(torch.topk(sr, k=8, dim=-1).indices)

        # Also evaluate Arm E: D13-E0 per-camera Top-4
        sr_d13 = energies[dom]["d13_e0"]["s_raw"]
        anc_out["d13_e0_pc4"] = _summarize_saliency(sr_d13, mot_masks, pk["phases"], pc4=True)
        _, t_pc4, m_pc4 = compute_per_cam_topk_gate(sr_d13, k_per_cam=4, bg_floor=BG_SALIENCY_FLOOR)
        masks_by_anc["d13_e0_pc4"] = m_pc4

        # Cross-anchor overlaps (P@8 and IoU)
        overlaps = {}
        for a, b in [
            ("d3_e0", "d13_e0"),
            ("d3_e0", "d13_e0_pc4"),
            ("d13_e0", "d13_e0_pc4"),
            ("d3_e0", "lam_base"),
            ("d13_e0", "d13_lam"),
        ]:
            overlaps[f"{a}_vs_{b}"] = {
                "p_at_8": round(_p_at_k(masks_by_anc[a], masks_by_anc[b], k=8), 4),
                "iou": round(_iou(masks_by_anc[a], masks_by_anc[b]), 4),
            }

        # Check raw DINO patch norms per camera (verify no camera scaling/swap bug!)
        raw_c0_norm = float(cc[:, :, 0].norm(dim=-1).mean().item())
        raw_c1_norm = float(cc[:, :, 1].norm(dim=-1).mean().item())

        out["domains"][dom] = {
            "n_clips": N,
            "raw_dino_cam0_norm": round(raw_c0_norm, 4),
            "raw_dino_cam1_norm": round(raw_c1_norm, 4),
            "motion_gt_cam0_frac": mot_cam0,
            "motion_gt_c1_over_c0_energy": mot_c1_over_c0,
            "motion_gt_heatmaps": mot_heatmaps,
            "anchors": anc_out,
            "cross_anchor_overlap": overlaps,
        }

        # Collect 5 representative failure/disagreement cases (D3-E0 agrees with motion, D13-E0 disagrees!)
        p_d3 = (masks_by_anc["d3_e0"] & mot_masks["fut_vs_curr"]).float().sum(dim=-1) / 8.0
        p_d13 = (masks_by_anc["d13_e0"] & mot_masks["fut_vs_curr"]).float().sum(dim=-1) / 8.0
        gap = p_d3 - p_d13
        top_fail = torch.argsort(gap, descending=True)[:5].tolist()
        cases = []
        for idx in top_fail:
            d3_cells = torch.where(masks_by_anc["d3_e0"][idx])[0].tolist()
            d13_cells = torch.where(masks_by_anc["d13_e0"][idx])[0].tolist()
            mot_cells = torch.where(mot_masks["fut_vs_curr"][idx])[0].tolist()
            sr_d = energies[dom]["d13_e0"]["s_raw"][idx]
            sr_3 = energies[dom]["d3_e0"]["s_raw"][idx]
            cases.append({
                "sample_idx": int(idx),
                "ep_id": int(pk["ep_ids"][idx]),
                "task": pk["tasks"][idx],
                "phase": round(float(pk["phases"][idx]), 3),
                "p8_d3_e0": round(float(p_d3[idx].item()), 3),
                "p8_d13_e0": round(float(p_d13[idx].item()), 3),
                "d3_e0_top8_cells": d3_cells,
                "d13_e0_top8_cells": d13_cells,
                "dino_motion_top8_cells": mot_cells,
                "d3_c1_over_c0_energy": round(float(sr_3[16:].mean().item() / max(sr_3[:16].mean().item(), 1e-8)), 3),
                "d13_c1_over_c0_energy": round(float(sr_d[16:].mean().item() / max(sr_d[:16].mean().item(), 1e-8)), 3),
            })
        out["failure_cases"][dom] = cases

    fig1 = _plot_heatmaps(out)
    fig2 = _plot_energy_and_overlap(out)
    out["figures"] = [str(fig1), str(fig2)]
    out["elapsed_sec"] = round(time.monotonic() - t0, 1)

    out_p = PHASE2_DIR / "phase2_active_cell_diag.json"
    atomic_write_json(out, out_p)

    print("\n=== PHASE 2 ACTIVE-CELL SUMMARY ===", flush=True)
    for dom in out["domains"]:
        d = out["domains"][dom]
        print(f"\n  [{dom}] (DINO mot cam0: fvc={d['motion_gt_cam0_frac']['fut_vs_curr']:.3f}, wf={d['motion_gt_cam0_frac']['within_fut']:.3f}, f0={d['motion_gt_cam0_frac']['fut_vs_fut0']:.3f})")
        for ak in ("d3_e0", "d13_e0", "d13_e0_pc4", "lam_base", "d13_lam"):
            a = d["anchors"][ak]
            print(
                f"    {ak:11s}: cam0={a['cam0_top8_frac']*100:5.1f}% c1/c0_E={a['c1_over_c0_energy_ratio']:.2f} "
                f"P@8(fvc={a['p_at_8_vs_dino_motion']['fut_vs_curr']:.3f}, wf={a['p_at_8_vs_dino_motion']['within_fut']:.3f}, f0={a['p_at_8_vs_dino_motion']['fut_vs_fut0']:.3f}) "
                f"ctr8={a['center8_sel_share']:.2f} ent={a['spatial_entropy']:.2f}"
            )
    print(f"\n[Phase2 DONE] Saved -> {out_p} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
