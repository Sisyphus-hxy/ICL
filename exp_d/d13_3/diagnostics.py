#!/usr/bin/env python3
"""D13.3 Phase 2 — Frozen Representation & Reuse Diagnostics.

Reuses D13.2's exact diagnostic implementations (strictly writing into `exp_d/d13_3/outputs/diagnostics/`
without touching `exp_d/d13_2/`), and adds:
  1. `samebg_stage_margin`: Chain Same-Background Different-Stage Margin & Cross-Position Retrieval
     across `d3_cell_reuse`, `d13_2_lam`, `d13_2_a`, `d13_2_b`, `d13_2_d`, and `d13_3` (pre & post gate).
  2. `pool_and_reuse`: Pure-LIBERO pool-size sweep M={127, 255, 511} (Combo / Chain S1 / Trans / S2)
     on `d13_3` (comparing directly against Phase 0 `d13_2_a` & `d3_cell_reuse`), plus D13.2 mixed-pool
     reuse diagnostics & dual-domain pre/post-gate representation health on LIBERO + DROID.
  3. `gt_coverage`: Active-cell distribution & independent physical GT coverage (EE/Src/Goal) for `d13_3`.
  4. `repr_and_probes`: Pre/Post-Gate geometry, D6.1 physical generalization, D6.3 SwitchScore,
     and Per-Cell/Top-8/Bot-24/Rand-8 probes for `d13_3` and `d3_cell_reuse` (joining D13.2-LAM/A/B/D).
  5. `robolab_and_cross_domain`: RoboLab static Obj-CF/Tgt-CF, Stage F1, Motion R², Cross-Domain
     Retrieval (LIBERO <-> RoboLab), LIBERO <-> DROID alignment, and DROID Cross-View consistency.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    DEFAULT_SEED,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d2.eval_repr import extract_chain_val_kinematics
from exp_d.d3 import TOP_K_ACTIVE_CELLS
from exp_d.d3.model import detrend_2d_spatial_position
from exp_d.d13.eval_diagnostics import _build_lightweight_val_packs
import exp_d.d13_2.diagnostics as d13_2_diag
from exp_d.d13_2.model import (
    compute_active_cell_stats_from_mask,
    compute_token_geom_full,
    load_d13_2_frozen_encoder,
)

from exp_d.d13_3 import (
    D13_3_DIAG_DIR,
    D13_3_FIGURES_DIR,
    D13_3_PHASE0_DIR,
    VARIANT_KEY,
    VARIANT_LABEL,
    ensure_dirs,
    resolve_model_artifacts,
    robolab_chunk_cache_path,
)
from exp_d.d13_3.phase0_diag import (
    build_libero_stratified_val_bank,
    evaluate_libero_pool_size_sweep,
)


def _patch_d13_2_diag_for_d13_3() -> None:
    """Redirect D13.2 diagnostic helpers to D13.3 output dirs and unified 11-model resolver."""
    d13_2_diag.D13_2_DIAG_DIR = D13_3_DIAG_DIR
    d13_2_diag.D13_2_FIGURES_DIR = D13_3_FIGURES_DIR
    d13_2_diag.resolve_model_artifacts = resolve_model_artifacts
    d13_2_diag.robolab_chunk_cache_path = robolab_chunk_cache_path
    d13_2_diag.D13_2_VARIANT_SPECS[VARIANT_KEY] = {
        "label": VARIANT_LABEL,
        "short": "D13.3",
        "batch_mode": "split_domain_full_pool",
        "reuse_active": True,
        "active_cell_reuse": True,
        "routing_scope": "same_domain",
        "saliency_mode": "e0_native",
    }


@torch.inference_mode()
def run_dual_domain_health_stage(
    models: List[str],
    seed: int,
    device: torch.device,
    *,
    droid_cache_dir: Optional[Path] = None,
) -> Path:
    """Pre-gate vs Post-gate dual-domain (LIBERO Chain, LIBERO Combo, DROID) health & active-cell stats."""
    out_dir = D13_3_DIAG_DIR / "dual_domain_health"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"d13_3_dual_domain_health_s{seed}.json"
    t0 = time.monotonic()

    val_packs = _build_lightweight_val_packs(droid_cache_dir=droid_cache_dir, val_clips=512)
    res: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {"models": {}}

    for mk in models:
        art = resolve_model_artifacts(mk, seed=seed)
        enc_ckpt = art.get("encoder_ckpt")
        if enc_ckpt is None or not Path(enc_ckpt).is_file():
            continue
        enc, _ = load_d13_2_frozen_encoder(enc_ckpt, device=device)
        m_out: Dict[str, Any] = {
            "label": art["label"],
            "saliency_mode": enc.saliency_mode,
            "active_cell_reuse": enc.active_cell_reuse,
            "splits": {},
        }
        zop_pre_dom: Dict[str, List[torch.Tensor]] = {"libero": [], "droid": []}
        zop_post_dom: Dict[str, List[torch.Tensor]] = {"libero": [], "droid": []}
        zctx_dom: Dict[str, List[torch.Tensor]] = {"libero": [], "droid": []}

        for sk in ("libero_chain", "libero_combination", "droid"):
            dom = "libero" if sk.startswith("libero") else "droid"
            pk = val_packs[sk]
            cc_all = pk["clip_curr"]
            cf_all = pk["clip_fut"]
            zc_l, zpre_l, zpost_l = [], [], []
            g_l, top_l, it_l, sn_l = [], [], [], []
            for s in range(0, len(cc_all), 128):
                e = min(s + 128, len(cc_all))
                r = enc.forward_chunks(cc_all[s:e].to(device).float(), cf_all[s:e].to(device).float(), apply_gating=True)
                zc_l.append(r["z_ctx"].cpu())
                zpre_l.append(r["z_op_ungated"].cpu())
                zpost_l.append(r["z_op"].cpu())
                if r["gate"] is not None:
                    g_l.append(r["gate"].cpu()); top_l.append(r["top_idx"].cpu())
                    it_l.append(r["is_top"].cpu()); sn_l.append(r["s_norm"].cpu())
            ZC = torch.cat(zc_l, dim=0)
            ZPRE = torch.cat(zpre_l, dim=0)
            ZPOST = torch.cat(zpost_l, dim=0)
            zctx_dom[dom].append(ZC)
            zop_pre_dom[dom].append(ZPRE)
            zop_post_dom[dom].append(ZPOST)

            sp_info: Dict[str, Any] = {
                "z_ctx": compute_token_geom_full(ZC),
                "z_op_pre_gate": compute_token_geom_full(ZPRE),
                "z_op_post_gate": compute_token_geom_full(ZPOST),
            }
            if g_l:
                G, T, IT, SN = torch.cat(g_l), torch.cat(top_l), torch.cat(it_l), torch.cat(sn_l)
                sp_info["active_cell_dist"] = compute_active_cell_stats_from_mask(G, T, IT, SN)
                ng = ZPOST.norm(dim=-1)
                sp_info["bot24_over_top8_post_norm"] = round(
                    float(ng[~IT].mean().item() / max(float(ng[IT].mean().item()), 1e-8)), 4
                )
            m_out["splits"][sk] = sp_info

        for dom in ("libero", "droid"):
            m_out[f"{dom}_pooled"] = {
                "z_ctx": compute_token_geom_full(torch.cat(zctx_dom[dom], dim=0)),
                "z_op_pre_gate": compute_token_geom_full(torch.cat(zop_pre_dom[dom], dim=0)),
                "z_op_post_gate": compute_token_geom_full(torch.cat(zop_post_dom[dom], dim=0)),
            }
        m_out["all_pooled"] = {
            "z_ctx": compute_token_geom_full(torch.cat(zctx_dom["libero"] + zctx_dom["droid"], dim=0)),
            "z_op_pre_gate": compute_token_geom_full(torch.cat(zop_pre_dom["libero"] + zop_pre_dom["droid"], dim=0)),
            "z_op_post_gate": compute_token_geom_full(torch.cat(zop_post_dom["libero"] + zop_post_dom["droid"], dim=0)),
        }
        res["models"][mk] = m_out
        atomic_write_json(res, out_path)
        lp = m_out["libero_pooled"]["z_op_post_gate"]
        dp = m_out["droid_pooled"]["z_op_post_gate"]
        lpre = m_out["libero_pooled"]["z_op_pre_gate"]
        dpre = m_out["droid_pooled"]["z_op_pre_gate"]
        print(
            f"[Diag:DualHealth:{mk:13s}] LIBERO z_op EV/SV pre={lpre['ev_erank_tok']}/{lpre['sv_erank_tok']} "
            f"post={lp['ev_erank_tok']}/{lp['sv_erank_tok']} aniso={lp['aniso']} | "
            f"DROID z_op EV/SV pre={dpre['ev_erank_tok']}/{dpre['sv_erank_tok']} "
            f"post={dp['ev_erank_tok']}/{dp['sv_erank_tok']} aniso={dp['aniso']}",
            flush=True,
        )
        del enc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    res["elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(res, out_path)
    return out_path


@torch.inference_mode()
def run_chain_samebg_stage_margin_stage(
    models: List[str],
    seed: int,
    device: torch.device,
) -> Path:
    """Exact D3 Chain Same-Background Stage Margin & Cross-Position Retrieval across comparison models."""
    out_dir = D13_3_DIAG_DIR / "samebg_stage_margin"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"d13_3_chain_samebg_s{seed}.json"
    t0 = time.monotonic()

    kin = extract_chain_val_kinematics(max_eps=500, seed=42)
    bm_meta = load_benchmark_metadata_and_actions("chain")
    ep_base = int(bm_meta["ep_id_base"])
    idx = P4x4ShardIndex(
        p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR,
        s4_cache_dir=DINOV2_S4_CACHE_DIR,
        benchmark="chain",
    )
    need_gids = sorted({ep_base + int(e) for e in np.unique(kin["ep_arr"]).tolist()})
    s4_feats, loc_gid = idx.load_episodes_to_gpu(need_gids, device=device)

    N = len(kin["ep_arr"])
    ep_t = torch.from_numpy(kin["ep_arr"].astype(np.int64)).to(device)
    fr_t = torch.from_numpy(kin["fr_arr"].astype(np.int64)).to(device)
    offs_map = torch.empty((max(int(kin["ep_arr"].max()) + 1, 1),), dtype=torch.long, device=device)
    lens_map = torch.empty_like(offs_map)
    for e in np.unique(kin["ep_arr"]).tolist():
        o, ln = loc_gid[ep_base + int(e)]
        offs_map[int(e)] = o
        lens_map[int(e)] = ln

    stage_t = torch.from_numpy(kin["manip_stage"]).to(device)
    grip_t = torch.from_numpy(kin["grip_bin"]).to(device)
    act_n = F.normalize(torch.from_numpy(kin["a7_seq"].reshape(N, -1)).to(device=device, dtype=torch.float32), dim=-1)
    layout_t = torch.from_numpy(kin["layout_arr"]).to(device)

    rng = np.random.default_rng(123)
    q_idx = torch.from_numpy(rng.choice(N, size=min(1000, N), replace=False)).to(device)
    step_c = torch.arange(CHUNK_FRAMES_S4, device=device, dtype=torch.long)[None, :]

    res: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {"models": {}}

    for mk in models:
        art = resolve_model_artifacts(mk, seed=seed)
        enc_ckpt = art.get("encoder_ckpt")
        if enc_ckpt is None or not Path(enc_ckpt).is_file():
            continue
        enc, _ = load_d13_2_frozen_encoder(enc_ckpt, device=device)

        z_pre_l, z_post_l, top_idx_l = [], [], []
        for s in range(0, N, 128):
            e = min(s + 128, N)
            eb = ep_t[s:e]
            k0 = fr_t[s:e] // TEMPORAL_STRIDE_S4
            kc = torch.minimum(k0[:, None] + step_c, (lens_map[eb] - 1)[:, None])
            kf = torch.minimum(k0[:, None] + CHUNK_FRAMES_S4 + step_c, (lens_map[eb] - 1)[:, None])
            cc = s4_feats[offs_map[eb][:, None] + kc].float()
            cf = s4_feats[offs_map[eb][:, None] + kf].float()
            r = enc.forward_chunks(cc, cf, apply_gating=True)
            z_pre_l.append(r["z_op_ungated"].cpu())
            z_post_l.append(r["z_op"].cpu())
            if r["top_idx"] is not None:
                top_idx_l.append(r["top_idx"].cpu())
            else:
                tgt_proxy = (cf - cc).norm(dim=-1).mean(dim=1).reshape(e - s, 32)
                _, ti = torch.topk(tgt_proxy, k=TOP_K_ACTIVE_CELLS, dim=-1)
                top_idx_l.append(ti.cpu())

        top_idx = torch.cat(top_idx_l, dim=0).to(device)

        def _eval_zop(Z_op_cpu: torch.Tensor) -> Dict[str, Any]:
            Z_op = Z_op_cpu.to(device)
            # 1. Cross-Position Behavior Retrieval
            c1_idx = top_idx[:, 0]
            z_c1 = Z_op[torch.arange(N, device=device), c1_idx]
            z_c1_det = F.normalize(detrend_2d_spatial_position(z_c1, c1_idx % 16), dim=-1, eps=1e-6)
            cam_c1 = c1_idx // 16
            sp_c1 = c1_idx % 16

            sim = z_c1_det[q_idx] @ z_c1_det.T
            cand = (
                (ep_t[q_idx, None] != ep_t[None, :])
                & (layout_t[q_idx, None] != layout_t[None, :])
                & (sp_c1[q_idx, None] != sp_c1[None, :])
                & (cam_c1[q_idx, None] == cam_c1[None, :])
            )
            acos = act_n[q_idx] @ act_n.T
            pos = cand & (stage_t[q_idx, None] == stage_t[None, :]) & (grip_t[q_idx, None] == grip_t[None, :]) & (acos > 0.5)
            order = torch.argsort(sim.masked_fill(~cand, -1e9), dim=-1, descending=True)
            ps = torch.gather(pos, 1, order).float()
            valid_q = ps.sum(dim=-1) > 0
            ps_v = ps[valid_q]
            ranks = torch.arange(1, N + 1, device=device, dtype=torch.float32)[None, :]
            x_pos_r1 = float(ps_v[:, 0].mean().item())
            x_pos_r5 = float((ps_v[:, :5].sum(dim=-1) > 0).float().mean().item())
            x_pos_map = float(((torch.cumsum(ps_v, dim=-1) / ranks * ps_v).sum(dim=-1) / ps_v.sum(dim=-1)).mean().item())

            # 2. Same-Background, Different-Stage Discriminability (exact D3 formula!)
            z_clip_n = F.normalize(Z_op.reshape(N, -1), dim=-1, eps=1e-6)
            same_ep = ep_t[q_idx, None] == ep_t[None, :]
            same_st = same_ep & (stage_t[q_idx, None] == stage_t[None, :]) & (q_idx[:, None] != torch.arange(N, device=device)[None, :])
            diff_st = same_ep & (stage_t[q_idx, None] != stage_t[None, :])
            sim_full = z_clip_n[q_idx] @ z_clip_n.T
            cos_same_st = float(sim_full[same_st].mean().item()) if same_st.any() else 0.0
            cos_diff_st = float(sim_full[diff_st].mean().item()) if diff_st.any() else 0.0
            return {
                "cross_position_retrieval": {
                    "xPos_mAP_pct": round(100.0 * x_pos_map, 2),
                    "xPos_R1_pct": round(100.0 * x_pos_r1, 2),
                    "xPos_R5_pct": round(100.0 * x_pos_r5, 2),
                },
                "same_bg_stage_discriminability": {
                    "cos_same_stage": round(cos_same_st, 4),
                    "cos_diff_stage": round(cos_diff_st, 4),
                    "stage_margin": round(cos_same_st - cos_diff_st, 4),
                },
            }

        pre_m = _eval_zop(torch.cat(z_pre_l, dim=0))
        post_m = _eval_zop(torch.cat(z_post_l, dim=0))
        res["models"][mk] = {
            "label": art["label"],
            "saliency_mode": enc.saliency_mode,
            "pre_gate": pre_m,
            "post_gate": post_m,
        }
        atomic_write_json(res, out_path)
        print(
            f"[Diag:SameBG:{mk:13s}] Post StageMargin={post_m['same_bg_stage_discriminability']['stage_margin']:.4f} "
            f"(same={post_m['same_bg_stage_discriminability']['cos_same_stage']:.4f}, diff={post_m['same_bg_stage_discriminability']['cos_diff_stage']:.4f}) | "
            f"Pre StageMargin={pre_m['same_bg_stage_discriminability']['stage_margin']:.4f} | "
            f"xPos mAP={post_m['cross_position_retrieval']['xPos_mAP_pct']:.2f}% R1={post_m['cross_position_retrieval']['xPos_R1_pct']:.2f}%",
            flush=True,
        )
        del enc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    res["elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(res, out_path)
    return out_path


def run_pool_sweep_comparison_stage(
    models: List[str],
    seed: int,
    device: torch.device,
) -> Path:
    """Compare Pure-LIBERO pool sweep M={127, 255, 511} across D3, D13.2-A, and D13.3."""
    out_dir = D13_3_DIAG_DIR / "pool_sweep"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"d13_3_libero_pool_sweep_s{seed}.json"

    res: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {"models": {}}
    # Reuse already-computed Phase 0 sweeps for d13_2_a and d3_cell_reuse if present
    p0_path = D13_3_PHASE0_DIR / f"phase0_diagnostics_s{seed}.json"
    if p0_path.is_file():
        p0 = json.loads(p0_path.read_text()).get("part02_pool_size_sweep", {})
        for mk, val in p0.items():
            if mk not in res["models"]:
                res["models"][mk] = val

    todo = [mk for mk in models if mk not in res["models"]]
    if todo:
        bank = build_libero_stratified_val_bank(seed=13302)
        for mk in todo:
            res["models"][mk] = evaluate_libero_pool_size_sweep(
                mk, bank, device, pool_sizes=(127, 255, 511), n_repeats=8, seed=seed
            )
            atomic_write_json(res, out_path)
    atomic_write_json(res, out_path)
    return out_path


def main() -> None:
    ensure_dirs()
    _patch_d13_2_diag_for_d13_3()

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--stages", nargs="+", default=["all"],
        choices=(
            "all",
            "dual_domain_health",
            "samebg_stage_margin",
            "pool_sweep",
            "cross_domain_reuse",
            "gt_coverage",
            "repr_and_probes",
            "robolab_and_cross_domain",
        ),
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--droid-cache-dir", type=Path, default=None)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    all_stages = [
        "dual_domain_health",
        "samebg_stage_margin",
        "pool_sweep",
        "cross_domain_reuse",
        "gt_coverage",
        "repr_and_probes",
        "robolab_and_cross_domain",
    ]
    stages = all_stages if "all" in args.stages else list(args.stages)

    compare_6 = ["d3_cell_reuse", "d13_2_lam", "d13_2_a", "d13_2_b", "d13_2_d", VARIANT_KEY]

    if "dual_domain_health" in stages:
        run_dual_domain_health_stage(compare_6, args.seed, device, droid_cache_dir=args.droid_cache_dir)

    if "samebg_stage_margin" in stages:
        run_chain_samebg_stage_margin_stage(compare_6, args.seed, device)

    if "pool_sweep" in stages:
        run_pool_sweep_comparison_stage(["d3_cell_reuse", "d13_2_a", VARIANT_KEY], args.seed, device)

    if "cross_domain_reuse" in stages:
        d13_2_diag.run_cross_domain_reuse_stage([VARIANT_KEY], args.seed, device, droid_cache_dir=args.droid_cache_dir)

    if "gt_coverage" in stages:
        d13_2_diag.run_gt_coverage_and_heatmaps_stage([VARIANT_KEY], args.seed, device, droid_cache_dir=args.droid_cache_dir)

    if "repr_and_probes" in stages:
        # Run both d3_cell_reuse and d13_3 (D13.2-LAM/A/B/C/D are already in exp_d/d13_2/outputs/diagnostics/repr_and_probes/)
        d13_2_diag.run_repr_and_probes_stage(["d3_cell_reuse", VARIANT_KEY], args.seed, device)

    if "robolab_and_cross_domain" in stages:
        # Only need d13_3 (all other models are already in exp_d/d13_2/outputs/diagnostics/robolab_and_cross_domain/)
        # Monkeypatch eval_models inside run_robolab_and_cross_domain_stage via targeted call:
        out_dir = D13_3_DIAG_DIR / "robolab_and_cross_domain"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"d13_2_robolab_xdom_s{args.seed}.json"
        # Seed output JSON from D13.2's completed file so we don't recompute historical models!
        d13_2_src = REPO_ROOT / "exp_d" / "d13_2" / "outputs" / "diagnostics" / "robolab_and_cross_domain" / f"d13_2_robolab_xdom_s{args.seed}.json"
        if d13_2_src.is_file() and not out_path.is_file():
            atomic_write_json(json.loads(d13_2_src.read_text()), out_path)
        # Call only for d13_3 without recomputing already-present keys:
        cur_data = json.loads(out_path.read_text()) if out_path.is_file() else {"models": {}}
        if VARIANT_KEY not in cur_data.get("models", {}):
            # Temporarily pass only VARIANT_KEY and avoid recomputing baselines by running a clean single-model pass
            _run_robolab_xdom_single_model(VARIANT_KEY, args.seed, device, out_path, droid_cache_dir=args.droid_cache_dir)


@torch.inference_mode()
def _run_robolab_xdom_single_model(
    mk: str,
    seed: int,
    device: torch.device,
    out_path: Path,
    *,
    droid_cache_dir: Optional[Path] = None,
) -> None:
    """Run exact D13.2 Stage 4 RoboLab + Cross-Domain probe for a single model and merge into `out_path`."""
    import pickle
    from sklearn.linear_model import LogisticRegression, RidgeClassifier
    from sklearn.metrics import f1_score, roc_auc_score
    from sklearn.model_selection import GroupKFold
    from exp_d.d2 import CTX_DIM
    from exp_d.d6_1 import D61_GT_DIR
    from exp_d.d13.eval_diagnostics import _eval_droid_cross_view_consistency
    from exp_d.d13_2 import LIBERO_P4X4_CACHE_DIR

    t0 = time.monotonic()
    rl_gt = d13_2_diag._extract_robolab_chunk_labels()
    is_tr = rl_gt["splits"] == "train"
    is_ev = rl_gt["splits"] != "train"

    with open(D61_GT_DIR / "combo_fine_gt.pkl", "rb") as f:
        lib_gt_all = pickle.load(f)
    lib_test_gids = sorted([g for g, ep in lib_gt_all.items() if ep["split"] == "test"])[:150]
    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=LIBERO_P4X4_CACHE_DIR, benchmark="combination")
    s4_lib_cpu, loc_lib = p4x4_idx.load_episodes_to_gpu(lib_test_gids, device=torch.device("cpu"))
    step_off = torch.arange(CHUNK_FRAMES_S4)[None, :]

    lib_cc_l, lib_cf_l, lib_stg_l, lib_vz_l = [], [], [], []
    for gid in lib_test_gids:
        off, ln = loc_lib[gid]
        ep_s4 = s4_lib_cpu[off : off + ln]
        M = len(lib_gt_all[gid]["chunks"])
        base = torch.arange(M)[:, None] * CHUNK_FRAMES_S4 + step_off
        lib_cc_l.append(ep_s4[base.clamp_max(ln - 1)])
        lib_cf_l.append(ep_s4[(base + CHUNK_FRAMES_S4).clamp_max(ln - 1)])
        for ch in lib_gt_all[gid]["chunks"]:
            lib_stg_l.append(min(int(ch["macro_stage"]), 3))
            lib_vz_l.append(float(ch["descent_vz_cms"]))
    LIB_CC = torch.cat(lib_cc_l, dim=0)
    LIB_CF = torch.cat(lib_cf_l, dim=0)
    LIB_STG = np.array(lib_stg_l, dtype=np.int64)
    LIB_VZ = np.array(lib_vz_l, dtype=np.float32)

    val_packs = _build_lightweight_val_packs(droid_cache_dir=droid_cache_dir, val_clips=512)
    rl_bank = torch.load(d13_2_diag.SHARED_ROBOLAB_BANK, map_location="cpu", weights_only=False)

    art = resolve_model_artifacts(mk, seed=seed)
    enc, _ = load_d13_2_frozen_encoder(art["encoder_ckpt"], device=device)

    rl_cc_path = robolab_chunk_cache_path(mk, seed)
    if rl_cc_path.is_file():
        rl_pl = torch.load(rl_cc_path, map_location="cpu", weights_only=False)
        RL_Z = rl_pl["chunk_latents"].float()
        rl_spans = rl_pl["ep_chunk_spans"]
        RL_Z = torch.cat([RL_Z[rl_spans[int(r["ep_id"])][0] : rl_spans[int(r["ep_id"])][0] + rl_spans[int(r["ep_id"])][1]] for r in rl_gt["episodes"]], dim=0)
    else:
        p_s3 = rl_bank["patches_s3"]
        sp_s3 = rl_bank["ep_s3_spans"]
        rl_z_list = []
        for rec in rl_gt["episodes"]:
            off, ln = sp_s3[int(rec["ep_id"])]
            rl_z_list.append(enc.encode_s4_episode_to_chunks(p_s3[off : off + ln], batch_chunks=128, use_bf16=True).cpu())
        RL_Z = torch.cat(rl_z_list, dim=0).float()

    RL_ctx_pool = RL_Z[:, :, :CTX_DIM].mean(dim=1).numpy()
    RL_op_pool = RL_Z[:, :, CTX_DIM:].mean(dim=1).numpy()
    RL_full_pool = RL_Z.mean(dim=1).numpy()
    rl_geom_op = compute_token_geom_full(RL_Z[is_ev, :, CTX_DIM:])
    rl_geom_ctx = compute_token_geom_full(RL_Z[is_ev, :, :CTX_DIM])

    rl_probes: Dict[str, Any] = {}
    for fnm, X in (("z_ctx", RL_ctx_pool), ("z_op", RL_op_pool), ("full", RL_full_pool)):
        clf_o = RidgeClassifier(alpha=100.0).fit(X[is_tr], rl_gt["obj_id"][is_tr])
        obj_acc = float((clf_o.predict(X[is_ev]) == rl_gt["obj_id"][is_ev]).mean())
        clf_t = RidgeClassifier(alpha=100.0).fit(X[is_tr], rl_gt["tgt_id"][is_tr])
        tgt_acc = float((clf_t.predict(X[is_ev]) == rl_gt["tgt_id"][is_ev]).mean())
        obj_cf_accs, tgt_cf_accs = [], []
        for sc in ("foodpacking_1bin_1box_1can.usda", "butter_raisin_box_grey_bin.usda"):
            m_tr_s = is_tr & (rl_gt["scenes"] == sc); m_ev_s = is_ev & (rl_gt["scenes"] == sc)
            if m_tr_s.sum() > 20 and m_ev_s.sum() > 10:
                c_s = RidgeClassifier(alpha=100.0).fit(X[m_tr_s], rl_gt["obj_id"][m_tr_s])
                obj_cf_accs.append(float((c_s.predict(X[m_ev_s]) == rl_gt["obj_id"][m_ev_s]).mean()))
        for sc in ("two_bin.usda", "fruits_in_basket.usda"):
            m_tr_s = is_tr & (rl_gt["scenes"] == sc); m_ev_s = is_ev & (rl_gt["scenes"] == sc)
            if m_tr_s.sum() > 20 and m_ev_s.sum() > 10:
                c_s = RidgeClassifier(alpha=100.0).fit(X[m_tr_s], rl_gt["tgt_id"][m_tr_s])
                tgt_cf_accs.append(float((c_s.predict(X[m_ev_s]) == rl_gt["tgt_id"][m_ev_s]).mean()))
        clf_st = RidgeClassifier(alpha=100.0).fit(X[is_tr], rl_gt["stage"][is_tr])
        pred_st = clf_st.predict(X[is_ev])
        stg_acc = float((pred_st == rl_gt["stage"][is_ev]).mean())
        stg_f1 = float(f1_score(rl_gt["stage"][is_ev], pred_st, average="macro"))
        mot_ee_r2 = d13_2_diag._fit_ridge_r2(X[is_tr], rl_gt["motion_12d"][is_tr, :4], X[is_ev], rl_gt["motion_12d"][is_ev, :4])
        mot_j7_r2 = d13_2_diag._fit_ridge_r2(X[is_tr], rl_gt["motion_12d"][is_tr, 4:11], X[is_ev], rl_gt["motion_12d"][is_ev, 4:11])
        mot_all12_r2 = d13_2_diag._fit_ridge_r2(X[is_tr], rl_gt["motion_12d"][is_tr], X[is_ev], rl_gt["motion_12d"][is_ev])
        rl_probes[fnm] = {
            "obj_acc_pct": round(100.0 * obj_acc, 2),
            "tgt_acc_pct": round(100.0 * tgt_acc, 2),
            "same_scene_obj_cf_acc_pct": round(100.0 * float(np.mean(obj_cf_accs)), 2) if obj_cf_accs else None,
            "same_scene_tgt_cf_acc_pct": round(100.0 * float(np.mean(tgt_cf_accs)), 2) if tgt_cf_accs else None,
            "stage_acc_pct": round(100.0 * stg_acc, 2),
            "stage_macro_f1": round(stg_f1, 4),
            "motion_ee4_r2": round(mot_ee_r2, 4),
            "motion_j7_r2": round(mot_j7_r2, 4),
            "motion_all12_r2": round(mot_all12_r2, 4),
        }

    lib_zop_l = []
    for s in range(0, len(LIB_CC), 128):
        e = min(s + 128, len(LIB_CC))
        r = enc.forward_chunks(LIB_CC[s:e].to(device).float(), LIB_CF[s:e].to(device).float())
        lib_zop_l.append(r["z_op"].mean(dim=1).cpu())
    LIB_OP = F.normalize(torch.cat(lib_zop_l, dim=0).float(), dim=-1, eps=1e-6)
    RL_EV_OP = F.normalize(torch.from_numpy(RL_op_pool[is_ev]).float(), dim=-1, eps=1e-6)
    RL_EV_STG = rl_gt["stage"][is_ev]
    RL_EV_VZ = rl_gt["motion_12d"][is_ev, 2]

    sim_lr = (LIB_OP @ RL_EV_OP.T).numpy()
    nn_l2r = sim_lr.argmax(axis=1); nn_r2l = sim_lr.argmax(axis=0)
    top5_l2r = np.argpartition(-sim_lr, 5, axis=1)[:, :5]
    top5_r2l = np.argpartition(-sim_lr, 5, axis=0)[:5, :].T
    stg_l2r_t1 = float((LIB_STG == RL_EV_STG[nn_l2r]).mean())
    stg_r2l_t1 = float((RL_EV_STG == LIB_STG[nn_r2l]).mean())
    stg_l2r_t5 = float((RL_EV_STG[top5_l2r] == LIB_STG[:, None]).any(axis=1).mean())
    stg_r2l_t5 = float((LIB_STG[top5_r2l] == RL_EV_STG[:, None]).any(axis=1).mean())
    chance_stg = float(sum((LIB_STG == c).mean() * (RL_EV_STG == c).mean() for c in range(4)))
    vz_corr_l2r = float(np.corrcoef(LIB_VZ, RL_EV_VZ[top5_l2r].mean(axis=1))[0, 1])
    vz_corr_r2l = float(np.corrcoef(RL_EV_VZ, LIB_VZ[top5_r2l].mean(axis=1))[0, 1])

    zop_lib_val, zop_dro_val = [], []
    for sk in ("libero_chain", "libero_combination", "droid"):
        pk = val_packs[sk]
        zl = []
        for s in range(0, len(pk["clip_curr"]), 128):
            e = min(s + 128, len(pk["clip_curr"]))
            r = enc.forward_chunks(pk["clip_curr"][s:e].to(device).float(), pk["clip_fut"][s:e].to(device).float())
            zl.append(r["z_op"].mean(dim=1).cpu().numpy())
        arr_z = np.concatenate(zl, axis=0)
        (zop_lib_val if sk.startswith("libero") else zop_dro_val).append(arr_z)
    ZL_v = np.concatenate(zop_lib_val, axis=0)[:512]
    ZD_v = np.concatenate(zop_dro_val, axis=0)[:512]
    ZL_n = ZL_v / np.maximum(np.linalg.norm(ZL_v, axis=-1, keepdims=True), 1e-8)
    ZD_n = ZD_v / np.maximum(np.linalg.norm(ZD_v, axis=-1, keepdims=True), 1e-8)
    ml, md = ZL_n.mean(axis=0), ZD_n.mean(axis=0)
    cent_cos = float(np.dot(ml, md) / max(np.linalg.norm(ml) * np.linalg.norm(md), 1e-12))
    mmd2 = float(np.sum((ml - md) ** 2))
    X_dom = np.concatenate([ZL_n, ZD_n], axis=0)
    y_dom = np.array([0] * len(ZL_n) + [1] * len(ZD_n))
    dom_aurocs = []
    for tr_i, te_i in GroupKFold(n_splits=5).split(X_dom, y_dom, np.arange(len(y_dom))):
        c_d = LogisticRegression(max_iter=200).fit(X_dom[tr_i], y_dom[tr_i])
        dom_aurocs.append(float(roc_auc_score(y_dom[te_i], c_d.predict_proba(X_dom[te_i])[:, 1])))

    xview = _eval_droid_cross_view_consistency(enc, val_packs["droid_paired_views"], device=device)

    all_res = json.loads(out_path.read_text()) if out_path.is_file() else {"models": {}}
    all_res["models"][mk] = {
        "label": art["label"],
        "saliency_mode": enc.saliency_mode,
        "robolab_geom_z_op": rl_geom_op,
        "robolab_geom_z_ctx": rl_geom_ctx,
        "robolab_probes": rl_probes,
        "cross_domain_behavior_retrieval": {
            "libero_to_robolab_stage_top1_pct": round(100.0 * stg_l2r_t1, 2),
            "robolab_to_libero_stage_top1_pct": round(100.0 * stg_r2l_t1, 2),
            "libero_to_robolab_stage_top5_pct": round(100.0 * stg_l2r_t5, 2),
            "robolab_to_libero_stage_top5_pct": round(100.0 * stg_r2l_t5, 2),
            "stage_chance_top1_pct": round(100.0 * chance_stg, 2),
            "libero_to_robolab_vz_corr": round(vz_corr_l2r, 4),
            "robolab_to_libero_vz_corr": round(vz_corr_r2l, 4),
        },
        "libero_droid_alignment": {
            "centroid_cos": round(cent_cos, 4),
            "linear_mmd2": round(mmd2, 5),
            "domain_linear_auroc": round(float(np.mean(dom_aurocs)), 4),
        },
        "droid_cross_view": xview,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    atomic_write_json(all_res, out_path)
    print(
        f"[Diag:RL+XDom:{mk:13s}] RL z_op EV/SV={rl_geom_op['ev_erank_tok']}/{rl_geom_op['sv_erank_tok']} | "
        f"ObjCF={rl_probes['full']['same_scene_obj_cf_acc_pct']}% TgtCF={rl_probes['full']['same_scene_tgt_cf_acc_pct']}% "
        f"StgF1={rl_probes['z_op']['stage_macro_f1']:.3f} MotR2={rl_probes['z_op']['motion_all12_r2']:.3f} | "
        f"XDomStg(L->R)={100*stg_l2r_t1:.1f}% vzCorr={vz_corr_l2r:+.3f} | "
        f"DROID ZW-R1={xview['zero_wrist_L0_vs_R0']['r1_pct']:.1f}%",
        flush=True,
    )
    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
