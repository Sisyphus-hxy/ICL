#!/usr/bin/env python3
"""D11 Complete Offline & Post-Policy Diagnostics Suite (Section 7).

Evaluates D11-A (`d11_indep`) and D11-B (`d11_group`) across all required offline &
downstream conditional reading probes (strictly read-only on historical caches):
  1. `offline`        : 64x4 Val compositional reuse & anti-shortcut audit (Correct/Shuffled/
                        Null/Query-only, Remove Pos/Siblings, Replace Future, Group vs Indep,
                        per-head entropy, pos bias, FG/BG lift, BG-sim corr), z_ctx/z_op geometry,
                        plus Chain Val & Combo Unseen-10 kinematics (Act R^2, Obj R^2, Stage F1,
                        xSc/xObj/xTask mAP, SameBG Stage Margin, xPos R@1).
  2. `fewshot_reader` : Freeze trained Encoder (`LAM_Base`, `D3-CellReuse`, `D10-A`, `D11-A`,
                        `D11-B`), re-initialize a brand-new `D11CompositionalReuseModule` from
                        scratch (identical seed), and train ONLY the Reader+Predictor on a fixed
                        few-shot 5% trajectory split (600 steps, B=256 64x4), evaluating on the
                        exact same held-out Val 64x4 packs under BOTH `independent` and
                        `trajectory_group` pools! Directly proves whether gains live in the
                        frozen Encoder rather than the discarded pretraining Reader!
  3. `d63`            : Exact D6.3 Parts 1 & 2 on exported channels (`z_op_cos`, `z_ctx_cos`,
                        `full_cos`) -> Bal3 SwitchScore, Flip%, BiB Exact / SameBiB / OppGL.
  4. `container`      : Same-Location Different-Container discrimination probe (10 shared locs).
  5. `d61`            : Exact D6.1 fine-grained execution probes (`All-8 R^2`, `BiB descent_vz`,
                        `BiB XY MAE`, `WithinTask Resid`, `RelMomentResid`, `WithinTask PairDiff`).
  6. `phase0f`        : Exact D10.1 Phase 0F conditional reading audit on trained 5% S5 downstream
                        `D2CompactPolicy` (C1-C8, C1 vs C2, C5 cross-layout reuse incl. Chain &
                        Combo Carry, B_C23_sym per-stage reading & action error, C4 & CF Following),
                        strictly matched to D3 / D10-A / D10-B's 1,024 Val queries & DDIM noise.
"""

from __future__ import annotations

import argparse
import collections
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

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
    DINOV2_S4_CACHE_DIR,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
)
from exp_d.d2.downstream_bank import D2FrozenChunkS5Bank
from exp_d.d2.eval_repr import extract_chain_val_kinematics
from exp_d.d3.eval_repr import eval_probes_and_retrieval_d2_protocol
from exp_d.d3.model import load_frozen_d3_encoder
from exp_d.d4_4.stage_audit import fix_libero_kinematics
from exp_d.d6.eval_offline import compute_same_bg_margin_and_xpos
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

from exp_d.d10_1 import MODELS as D101_MODELS
import exp_d.d10_1.phase0f_cond_addressing as p0f_mod

from exp_d.d11 import (
    BASELINE_MODELS,
    D2_STAGE1_CKPT,
    D11_DIAG_DIR,
    D11_READER_DIM,
    D11_READER_HEADS,
    DEFAULT_SEED,
    TOP_K_ACTIVE_CELLS,
    VARIANT_SPECS,
    ensure_dirs,
    variant_policy_dir,
    variant_pretrain_dir,
)
from exp_d.d11.data import D11DataPool, sample_4_quartile_starts
from exp_d.d11.model import D11BehaviorModel, D11CompositionalReuseModule
from exp_d.d11.pretrain import evaluate_d11_validation, _main_trainable_named_params

D11_OFFLINE_DIR = D11_DIAG_DIR / "offline"
D11_FEWSHOT_DIR = D11_DIAG_DIR / "fewshot_reader"
D11_D63_DIR = D11_DIAG_DIR / "d63"
D11_CONTAINER_DIR = D11_DIAG_DIR / "container"
D11_D61_DIR = D11_DIAG_DIR / "d61"
D11_P0E_DIR = D11_DIAG_DIR / "phase0e_kv"
D11_P0F_DIR = D11_DIAG_DIR / "phase0f"


def load_d11_full_model_ema(full_ckpt: Path, device: torch.device) -> D11BehaviorModel:
    """Load D11 `latest_full.pt` with EMA shadow weights copied into main trainable params."""
    pl = torch.load(full_ckpt, map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    model = D11BehaviorModel(
        pool_mode=str(cfg.get("pool_mode", "trajectory_group")),
        reader_dim=int(cfg.get("reader_dim", D11_READER_DIM)),
        reader_heads=int(cfg.get("reader_heads", D11_READER_HEADS)),
        top_k_active_cells=int(cfg.get("top_k_active_cells", TOP_K_ACTIVE_CELLS)),
        bg_loss_floor=float(cfg.get("bg_loss_floor", 0.10)),
    ).to(device)
    model.load_state_dict(pl["model"], strict=True)
    if "ema" in pl:
        named_tr = _main_trainable_named_params(model)
        tr_params = [p for _, p in named_tr]
        for p, sh in zip(tr_params, pl["ema"]["shadow_params"]):
            p.data.copy_(sh.to(device=device, dtype=p.dtype))
    model.eval()
    return model


def _build_lightweight_val_packs(n_batches_per_bm: int = 8, seed: int = 42111) -> Dict[str, List[Dict[str, torch.Tensor]]]:
    """Build 64x4 Val packs WITHOUT loading the 53.7 GB train pool into RAM!"""
    t0 = time.monotonic()
    rng = np.random.default_rng(seed)
    val_ep_feats: Dict[str, Dict[int, Dict[str, Any]]] = {}
    task_base = {"chain": 5000, "combination": 6000}

    for bm in ("chain", "combination"):
        idx = P4x4ShardIndex(
            p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR,
            s4_cache_dir=DINOV2_S4_CACHE_DIR,
            benchmark=bm,
        )
        vrecs = [
            r for r in idx.records_by_gid.values()
            if r["split"] == "val" and int(r["length"]) >= CHUNK_FRAMES_S4 + 1
        ]
        vrecs.sort(key=lambda r: (r["patches_file"], int(r["offset"])))
        v_tasks = sorted({str(r["task"]) for r in vrecs})
        vt2id = {t: task_base[bm] + i for i, t in enumerate(v_tasks)}
        ep_map: Dict[int, Dict[str, Any]] = {}
        mm_cache: Dict[str, np.ndarray] = {}
        for rec in vrecs:
            pf = rec["patches_file"]
            if pf not in mm_cache:
                mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
            off, ln = int(rec["offset"]), int(rec["length"])
            arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
            gid = int(rec["ep_id"])
            ep_map[gid] = {
                "feats": torch.from_numpy(arr),
                "length": ln,
                "task_id": int(vt2id[str(rec["task"])]),
                "bm_id": 0 if bm == "chain" else 1,
            }
        mm_cache.clear()
        val_ep_feats[bm] = ep_map

    def _make_one_batch(ep_specs: List[Tuple[str, int]]) -> Dict[str, torch.Tensor]:
        E = len(ep_specs)
        lens = np.array([val_ep_feats[bm][g]["length"] for bm, g in ep_specs], dtype=np.int64)
        kc, kf, _, rtime, qid = sample_4_quartile_starts(lens, rng)
        B = E * 4
        cc = torch.empty((B, CHUNK_FRAMES_S4, 2, 16, DINO_DIM), dtype=torch.float16)
        cf = torch.empty((B, CHUNK_FRAMES_S4, 2, 16, DINO_DIM), dtype=torch.float16)
        q2f = torch.empty((B, 2, 2, 16, DINO_DIM), dtype=torch.float16)
        ep_ids = torch.empty((B,), dtype=torch.long)
        tids = torch.empty((B,), dtype=torch.long)
        bm_ids = torch.empty((B,), dtype=torch.long)
        step = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)
        for ei, (bm, g) in enumerate(ep_specs):
            ed = val_ep_feats[bm][g]
            f = ed["feats"]
            ln = ed["length"]
            for ci in range(4):
                bi = ei * 4 + ci
                k0 = int(kc[ei, ci])
                k1 = int(kf[ei, ci])
                cc[bi] = f[np.minimum(k0 + step, ln - 1)]
                cf[bi] = f[np.minimum(k1 + step, ln - 1)]
                q2f[bi, 0] = f[max(k0 - 1, 0)]
                q2f[bi, 1] = f[k0]
                ep_ids[bi] = int(g)
                tids[bi] = int(ed["task_id"])
                bm_ids[bi] = int(ed["bm_id"])
        return {
            "clip_curr": cc,
            "clip_fut": cf,
            "query_2f": q2f,
            "rel_time": torch.from_numpy(rtime.reshape(B)),
            "quartile_id": torch.from_numpy(qid.reshape(B)),
            "ep_ids": ep_ids,
            "task_ids_diag": tids,
            "bm_ids_diag": bm_ids,
        }

    packs: Dict[str, List[Dict[str, torch.Tensor]]] = {"chain": [], "combination": [], "mixed": []}
    ch_gids = sorted(val_ep_feats["chain"].keys())
    co_gids = sorted(val_ep_feats["combination"].keys())
    for _ in range(n_batches_per_bm):
        packs["chain"].append(_make_one_batch([("chain", int(g)) for g in rng.choice(ch_gids, size=64, replace=False)]))
        packs["combination"].append(_make_one_batch([("combination", int(g)) for g in rng.choice(co_gids, size=64, replace=False)]))
        mx_specs = [("chain", int(g)) for g in rng.choice(ch_gids, size=44, replace=False)] + [
            ("combination", int(g)) for g in rng.choice(co_gids, size=20, replace=False)
        ]
        packs["mixed"].append(_make_one_batch(mx_specs))
    print(f"[D11Diag] Built lightweight 64x4 Val packs ({n_batches_per_bm}x3) in {time.monotonic()-t0:.1f}s", flush=True)
    return packs


# ---------------------------------------------------------------------------
# Stage 1: Offline Val Reuse Audit + Kinematics + SameBG Margin + xPos
# ---------------------------------------------------------------------------

@torch.inference_mode()
def _compute_same_bg_margin_flat(
    Z_flat: np.ndarray,
    kin_fixed: Dict[str, np.ndarray],
    device: torch.device,
) -> Dict[str, Any]:
    """Exact Same-BG Stage Margin (`cos_same_stage - cos_diff_stage`) for arbitrary feature dim (384D/768D)."""
    N = len(Z_flat)
    z_n = F.normalize(torch.from_numpy(Z_flat).to(device=device, dtype=torch.float32), dim=-1, eps=1e-6)
    ep_t = torch.from_numpy(kin_fixed["ep_arr"].astype(np.int64)).to(device)
    rng = np.random.default_rng(123)
    q_idx = torch.from_numpy(rng.choice(N, size=min(1000, N), replace=False)).to(device)
    stage_t = torch.from_numpy(kin_fixed["manip_stage"].astype(np.int64)).to(device)
    same_ep = ep_t[q_idx, None] == ep_t[None, :]
    same_st = same_ep & (stage_t[q_idx, None] == stage_t[None, :]) & (q_idx[:, None] != torch.arange(N, device=device)[None, :])
    diff_st = same_ep & (stage_t[q_idx, None] != stage_t[None, :])
    sim = z_n[q_idx] @ z_n.T
    cos_s = float(sim[same_st].mean().item()) if same_st.any() else 0.0
    cos_d = float(sim[diff_st].mean().item()) if diff_st.any() else 0.0
    return {
        "fixed_sign": {
            "cos_same_stage": round(cos_s, 4),
            "cos_diff_stage": round(cos_d, 4),
            "stage_margin": round(cos_s - cos_d, 4),
        }
    }


def run_offline_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D11_OFFLINE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    out_path = D11_OFFLINE_DIR / f"d11_offline_summary_seed{seed}.json"
    all_res: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {}

    chain_kin = fix_libero_kinematics(extract_chain_val_kinematics(max_eps=500, seed=42))
    combo_raw = _extract_combo_test_3d_kinematics()
    co_keep = (combo_raw["fr_arr"] % 16) == 0
    combo_kin = fix_libero_kinematics({k: v[co_keep] for k, v in combo_raw.items()})
    val_packs = _build_lightweight_val_packs(n_batches_per_bm=8, seed=42111)

    for arm in arms:
        ta = time.monotonic()
        spec = VARIANT_SPECS[arm]
        pre_dir = variant_pretrain_dir(arm, seed)
        print(f"\n=== [D11 Offline] {arm} ({spec['label']}) ===", flush=True)

        full_m = load_d11_full_model_ema(pre_dir / "latest_full.pt", device=device)
        val_m = evaluate_d11_validation(full_m, val_packs, device=device)
        del full_m
        torch.cuda.empty_cache()

        enc, _ = load_frozen_d3_encoder(pre_dir / "encoder_ema.pt", device=device)
        bm_res: Dict[str, Any] = {}
        same_bg_diag: Dict[str, Any] = {}
        same_bg_full: Dict[str, Any] = {}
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
                # Also compute SameBG Stage Margin on full 768D `[z_ctx, z_op]` (matching D10.1 0C.2!)
                same_bg_full = _compute_same_bg_margin_flat(feats["full"], kin, device)
        del enc
        torch.cuda.empty_cache()

        pre_metrics = json.loads((pre_dir / "metrics.json").read_text()) if (pre_dir / "metrics.json").is_file() else {}
        all_res[arm] = {
            "label": spec["label"],
            "elapsed_sec": round(time.monotonic() - ta, 1),
            "val_reuse": val_m,
            "grad_calibration": pre_metrics.get("grad_calibration", []),
            "kinematics": {
                "benchmarks": bm_res,
                "same_bg_and_xpos_zop": same_bg_diag,
                "same_bg_and_xpos_full": same_bg_full,
            },
        }
        atomic_write_json(all_res, out_path)
        ma = val_m["per_split"]["mixed"]["audit"]
        print(
            f"[D11 Offline:{arm}] R2_8(C/Sh/N/Q)={ma['r2_correct_top8']:.3f}/{ma['r2_shuffled_top8']:.3f}/"
            f"{ma['r2_null_top8']:.3f}/{ma['r2_qonly_top8']:.3f} | Grp>Ind={ma['group_vs_indep_loss_gain']:+.4f} | "
            f"SameBG(zop/full)={same_bg_diag['fixed_sign']['stage_margin']:.4f}/{same_bg_full['fixed_sign']['stage_margin']:.4f} "
            f"xPos_R1={same_bg_diag['fixed_sign']['xPos_R1_pct']}% ({all_res[arm]['elapsed_sec']}s)",
            flush=True,
        )

    print(f"[D11 Offline DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Stage 2: Frozen-Encoder Re-Initialized Reader Few-Shot Probe (Section 7 #4/#5/#6)
# ---------------------------------------------------------------------------

def run_fewshot_reader_stage(
    arms: List[str],
    seed: int,
    device: torch.device,
    *,
    fewshot_steps: int = 600,
    fewshot_ep_frac: float = 0.05,
) -> Path:
    """Freeze each Encoder, re-init a fresh D11CompositionalReuseModule, train ONLY Reader+Pred!

    Directly tests whether compositional reuse gains are stored inside the frozen `32x768`
    Encoder rather than the discarded pretraining Reader, AND quantifies:
      - Correct Pool vs Query-only & Shuffled Pool independent prediction gain
      - Trajectory-Group (multi-stage) vs Independent-Pool extra prediction gain
    Evaluates: `lam_base`, `d3_cell_reuse`, `d10_diff`, plus D11 arms (`d11_indep`, `d11_group`).
    """
    D11_FEWSHOT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    out_path = D11_FEWSHOT_DIR / f"d11_fewshot_reader_seed{seed}.json"
    results: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {}

    # Load frozen Stage-1 Anchor E0 (shared target & donor matcher across ALL compared encoders!)
    s1_pl = torch.load(D2_STAGE1_CKPT, map_location="cpu", weights_only=False)
    ref_model = D11BehaviorModel(pool_mode="trajectory_group", init_seed=seed).to(device)
    ref_model.load_state_dict({k: v for k, v in s1_pl["model"].items() if not k.startswith("reuse_module.")}, strict=False)
    anchor_e0 = ref_model.anchor_encoder.eval()
    target_y_rms = float(ref_model.target_y_rms.item())
    for p in anchor_e0.parameters():
        p.requires_grad_(False)
    del s1_pl

    # Load a lightweight 5% subset of Train episodes (so RAM stays < 4 GB!) + held-out 64x4 Val packs
    rng_sub = np.random.default_rng(11701)
    tr_eps_by_bm: Dict[str, List[Dict[str, Any]]] = {}
    for bm in ("chain", "combination"):
        idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, s4_cache_dir=DINOV2_S4_CACHE_DIR, benchmark=bm)
        trecs = [r for r in idx.records_by_gid.values() if r["split"] == "train" and int(r["length"]) >= CHUNK_FRAMES_S4 + 1]
        trecs.sort(key=lambda r: int(r["ep_id"]))
        n_pick = max(128, int(round(len(trecs) * fewshot_ep_frac)))
        chosen_i = np.sort(rng_sub.choice(len(trecs), size=min(n_pick, len(trecs)), replace=False))
        chosen = [trecs[i] for i in chosen_i]
        chosen.sort(key=lambda r: (r["patches_file"], int(r["offset"])))
        mm_cache: Dict[str, np.ndarray] = {}
        ep_list = []
        for rec in chosen:
            pf = rec["patches_file"]
            if pf not in mm_cache:
                mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
            off, ln = int(rec["offset"]), int(rec["length"])
            ep_list.append({
                "gid": int(rec["ep_id"]),
                "feats": torch.from_numpy(np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)),
                "length": ln,
            })
        mm_cache.clear()
        tr_eps_by_bm[bm] = ep_list
    print(
        f"[FewShotReader] Loaded 5% train subset: chain={len(tr_eps_by_bm['chain'])} eps, "
        f"combo={len(tr_eps_by_bm['combination'])} eps",
        flush=True,
    )
    val_packs = _build_lightweight_val_packs(n_batches_per_bm=8, seed=42111)

    def _sample_fewshot_batch(rng: np.random.Generator) -> Dict[str, torch.Tensor]:
        sel_ch = rng.choice(len(tr_eps_by_bm["chain"]), size=44, replace=False)
        sel_co = rng.choice(len(tr_eps_by_bm["combination"]), size=20, replace=False)
        eps = [tr_eps_by_bm["chain"][int(i)] for i in sel_ch] + [tr_eps_by_bm["combination"][int(i)] for i in sel_co]
        rng.shuffle(eps)
        lens = np.array([e["length"] for e in eps], dtype=np.int64)
        kc, kf, _, rtime, qid = sample_4_quartile_starts(lens, rng)
        B = 256
        cc = torch.empty((B, CHUNK_FRAMES_S4, 2, 16, DINO_DIM), dtype=torch.float16)
        cf = torch.empty((B, CHUNK_FRAMES_S4, 2, 16, DINO_DIM), dtype=torch.float16)
        q2f = torch.empty((B, 2, 2, 16, DINO_DIM), dtype=torch.float16)
        ep_ids = torch.empty((B,), dtype=torch.long)
        step = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)
        for ei, ed in enumerate(eps):
            f = ed["feats"]
            ln = ed["length"]
            for ci in range(4):
                bi = ei * 4 + ci
                k0, k1 = int(kc[ei, ci]), int(kf[ei, ci])
                cc[bi] = f[np.minimum(k0 + step, ln - 1)]
                cf[bi] = f[np.minimum(k1 + step, ln - 1)]
                q2f[bi, 0] = f[max(k0 - 1, 0)]
                q2f[bi, 1] = f[k0]
                ep_ids[bi] = ed["gid"]
        return {
            "clip_curr": cc,
            "clip_fut": cf,
            "query_2f": q2f,
            "rel_time": torch.from_numpy(rtime.reshape(B)),
            "quartile_id": torch.from_numpy(qid.reshape(B)),
            "ep_ids": ep_ids,
        }

    # Build model list: historical baselines + D11 arms
    models_to_probe: List[Tuple[str, str, Path]] = [
        ("lam_base", "LAM_Base", BASELINE_MODELS["lam_base"]["encoder_ckpt"]),
        ("d3_cell_reuse", "D3-CellReuse", BASELINE_MODELS["d3_cell_reuse"]["encoder_ckpt"]),
        ("d10_diff", "D10-A (Diff)", BASELINE_MODELS["d10_diff"]["encoder_ckpt"]),
    ]
    for arm in arms:
        models_to_probe.append((arm, VARIANT_SPECS[arm]["label"], variant_pretrain_dir(arm, seed) / "encoder_ema.pt"))

    for mk, label, enc_ckpt in models_to_probe:
        enc_wrap, _ = load_frozen_d3_encoder(enc_ckpt, device=device)
        enc_wrap.eval()
        # Evaluate fresh re-initialized Reader trained under BOTH `independent` and `trajectory_group` modes!
        mk_res: Dict[str, Any] = {"label": label, "active_cell_reuse_export": bool(enc_wrap.active_cell_reuse), "modes": {}}

        for train_pool_mode in ("independent", "trajectory_group"):
            tm0 = time.monotonic()
            seed_everything(seed + 7700)
            fresh_mod = D11CompositionalReuseModule(
                pool_mode=train_pool_mode,
                reader_dim=D11_READER_DIM,
                reader_heads=D11_READER_HEADS,
                hidden_dim=512,
                top_k_active_cells=TOP_K_ACTIVE_CELLS,
                bg_loss_floor=0.10,
                dropout=0.05,
            ).to(device)
            rd_params = [
                p for n, p in fresh_mod.named_parameters()
                if p.requires_grad and not n.startswith("q_only_probe.")
            ]
            qo_params = list(fresh_mod.q_only_probe.parameters())
            opt = torch.optim.AdamW(rd_params, lr=5e-4, weight_decay=1e-2)
            qo_opt = torch.optim.AdamW(qo_params, lr=1e-3, weight_decay=1e-4)
            rng_tr = np.random.default_rng(seed + 8800)

            for step in range(1, fewshot_steps + 1):
                b = _sample_fewshot_batch(rng_tr)
                cc = b["clip_curr"].to(device=device, dtype=torch.float32)
                cf = b["clip_fut"].to(device=device, dtype=torch.float32)
                q2f = b["query_2f"].to(device=device, dtype=torch.float32)
                rt = b["rel_time"].to(device=device, dtype=torch.float32)
                qid = b["quartile_id"].to(device=device)
                ep = b["ep_ids"].to(device=device)

                with torch.no_grad():
                    b_curr = enc_wrap.forward_chunks(cc, cf)["b_full"].detach()
                    anc = ref_model.encode_e38b_anchor_signals(cc, None, cf, None)

                fresh_mod.train()
                opt.zero_grad(set_to_none=True)
                qo_opt.zero_grad(set_to_none=True)
                loss, st = fresh_mod.forward_loss(
                    b_curr=b_curr,
                    query_2f=q2f,
                    z0_curr=anc["z0_curr"],
                    clip_curr=cc,
                    ctx_reuse=anc["ctx_reuse"],
                    tgt_reuse=anc["tgt_reuse"],
                    ep_ids=ep,
                    rel_time=rt,
                    quartile_id=qid,
                    perm_seed=seed * 100000 + step,
                    compute_full_audit=False,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(rd_params, 1.0)
                opt.step()
                st["qonly_loss_tensor"].backward()
                qo_opt.step()

            # Evaluate frozen Encoder + freshly trained Reader on held-out 64x4 Val packs!
            fresh_mod.eval()
            split_audits: Dict[str, Any] = {}
            with torch.inference_mode():
                for sname, batches in val_packs.items():
                    auds = []
                    for bi, bcpu in enumerate(batches):
                        cc = bcpu["clip_curr"].to(device=device, dtype=torch.float32)
                        cf = bcpu["clip_fut"].to(device=device, dtype=torch.float32)
                        q2f = bcpu["query_2f"].to(device=device, dtype=torch.float32)
                        rt = bcpu["rel_time"].to(device=device, dtype=torch.float32)
                        qid = bcpu["quartile_id"].to(device=device)
                        ep = bcpu["ep_ids"].to(device=device)
                        b_curr = enc_wrap.forward_chunks(cc, cf)["b_full"]
                        anc = ref_model.encode_e38b_anchor_signals(cc, None, cf, None)
                        _, st = fresh_mod.forward_loss(
                            b_curr=b_curr,
                            query_2f=q2f,
                            z0_curr=anc["z0_curr"],
                            clip_curr=cc,
                            ctx_reuse=anc["ctx_reuse"],
                            tgt_reuse=anc["tgt_reuse"],
                            ep_ids=ep,
                            rel_time=rt,
                            quartile_id=qid,
                            perm_seed=99000 + bi,
                            compute_full_audit=True,
                        )
                        auds.append(st["audit"])
                    from exp_d.d11.pretrain import _avg_nested_audit
                    split_audits[sname] = _avg_nested_audit(auds)

            mx = split_audits["mixed"]
            mk_res["modes"][train_pool_mode] = {
                "elapsed_sec": round(time.monotonic() - tm0, 1),
                "val_splits": split_audits,
            }
            print(
                f"  [FewShotReader:{mk:14s} | {train_pool_mode:16s}] "
                f"R2_8(C/Sh/N/Q)={mx['r2_correct_top8']:.3f}/{mx['r2_shuffled_top8']:.3f}/"
                f"{mx['r2_null_top8']:.3f}/{mx['r2_qonly_top8']:.3f} | "
                f"gShuf={mx['gain_vs_shuffled']:+.4f} gQonly={mx['gain_vs_qonly']:+.4f} "
                f"Grp>Ind={mx['group_vs_indep_loss_gain']:+.4f} posM={mx['attn']['pos_mass']:.3f} "
                f"({mk_res['modes'][train_pool_mode]['elapsed_sec']}s)",
                flush=True,
            )
            del fresh_mod, opt, qo_opt
            torch.cuda.empty_cache()

        results[mk] = mk_res
        atomic_write_json(results, out_path)
        del enc_wrap
        torch.cuda.empty_cache()

    del ref_model
    print(f"[D11 FewShotReader DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Stage 3: Exact D6.3 Parts 1 & 2 on Exported Channels (z_op_cos, z_ctx_cos, full_cos)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def _extract_d11_d63_cache(
    arm: str,
    label: str,
    enc: Any,
    gt_all: Dict[int, Dict[str, Any]],
    gids: List[int],
    p4x4_idx: P4x4ShardIndex,
    device: torch.device,
) -> Dict[str, Any]:
    N = sum(int(gt_all[g]["M"]) for g in gids)
    z_ctx = torch.empty((N, NUM_SPATIAL_TOKENS, CTX_DIM), dtype=torch.float16)
    z_op = torch.empty((N, NUM_SPATIAL_TOKENS, OP_DIM), dtype=torch.float16)
    mm_cache: Dict[str, np.ndarray] = {}
    step_c = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)[None, :]
    ptr = 0
    for gid in gids:
        M = int(gt_all[gid]["M"])
        rec = p4x4_idx.records_by_gid[gid]
        pf = rec["patches_file"]
        if pf not in mm_cache:
            mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
        off, ln = int(rec["offset"]), int(rec["length"])
        ep_arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
        starts = np.arange(M, dtype=np.int64)[:, None] * CHUNK_FRAMES_S4
        safe_c = np.minimum(starts + step_c, ln - 1)
        clip_c = torch.from_numpy(ep_arr[safe_c]).to(device=device, dtype=torch.float32)
        res = enc.forward_chunks(clip_c, None)
        z_ctx[ptr : ptr + M] = res["z_ctx"].to(torch.float16).cpu()
        z_op[ptr : ptr + M] = res["z_op"].to(torch.float16).cpu()
        ptr += M
    mm_cache.clear()
    assert ptr == N

    out = {"model_key": arm, "label": label, "z_ctx": z_ctx, "z_op": z_op}
    torch.save(out, D11_D63_DIR / f"model_{arm}.pt")
    return out


def run_d63_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D11_D63_DIR.mkdir(parents=True, exist_ok=True)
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

    summary_path = D11_D63_DIR / f"d11_d63_summary_seed{seed}.json"
    summary: Dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.is_file() else {}

    for arm in arms:
        ta = time.monotonic()
        spec = VARIANT_SPECS[arm]
        d63_pkg.MODEL_SPECS[arm] = {
            "label": spec["label"],
            "kind": "d11",
            "has_encoder": True,
            "has_router": False,
            "has_pz_router": False,
            "encoder_ckpt": variant_pretrain_dir(arm, seed) / "encoder_ema.pt",
        }
        d63_re.MODEL_SPECS[arm] = d63_pkg.MODEL_SPECS[arm]

        print(f"\n=== [D11 D6.3] Extracting & routing {arm} ({spec['label']}) ===", flush=True)
        enc, _ = load_frozen_d3_encoder(variant_pretrain_dir(arm, seed) / "encoder_ema.pt", device=device)
        mcache = _extract_d11_d63_cache(arm, spec["label"], enc, gt_all, gids, p4x4_idx, device)
        del enc
        torch.cuda.empty_cache()

        routings: Dict[str, Dict[str, Any]] = {}
        for ch_name in ("z_op_cos", "z_ctx_cos", "full_cos"):
            r_res = d63_re.run_channel_routing(arm, ch_name, meta, mcache, bal_pools, device=device)
            torch.save(r_res, D11_D63_DIR / f"routing_{arm}_{ch_name}.pt")
            routings[ch_name] = r_res

        part1: Dict[str, Any] = {}
        part2: Dict[str, Any] = {}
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

        z_sw = part2["z_op_cos"]["bal3_all"]["all_heldout"]["switch_score_w"]
        z_fl = part2["z_op_cos"]["bal3_all"]["all_heldout"]["flip_strict_pct"]
        f_sw = part2["full_cos"]["bal3_all"]["all_heldout"]["switch_score_w"]
        f_fl = part2["full_cos"]["bal3_all"]["all_heldout"]["flip_strict_pct"]
        print(
            f"[D11 D6.3:{arm:12s}] z_op_cos(Sw={z_sw:+.3f}, Flip={z_fl:.1f}%) | "
            f"full_cos(Sw={f_sw:+.3f}, Flip={f_fl:.1f}%) ({summary[arm]['elapsed_sec']}s)",
            flush=True,
        )
        del routings, mcache

    print(f"[D11 D6.3 DONE] Saved -> {summary_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return summary_path


# ---------------------------------------------------------------------------
# Stage 4: Same-Location Different-Container Probe (10 Shared Locations)
# ---------------------------------------------------------------------------

def run_container_probe_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D11_CONTAINER_DIR.mkdir(parents=True, exist_ok=True)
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

    model_sources: List[Tuple[str, str, Path]] = [
        ("lam_base", "LAM_Base", d63_pkg.D63_CACHE_DIR / "model_lam_base.pt"),
        ("d3_cell_reuse", "D3-CellReuse", d63_pkg.D63_CACHE_DIR / "model_d3_cell_reuse.pt"),
    ]
    for arm in arms:
        model_sources.append((arm, VARIANT_SPECS[arm]["label"], D11_D63_DIR / f"model_{arm}.pt"))

    out_path = D11_CONTAINER_DIR / f"same_loc_container_probe_seed{seed}.json"
    existing_c = json.loads(out_path.read_text()) if out_path.is_file() else {}
    results: Dict[str, Any] = {
        "shared_locs_all": [meta["vocab"]["goal_loc_names"][l] for l in shared_locs_all],
        "shared_locs_balanced": [meta["vocab"]["goal_loc_names"][l] for l in shared_locs_bal],
        "models": dict(existing_c.get("models", {})),
    }

    gate_all = meta["saliency_gate"].float()
    for mk, label, path in model_sources:
        assert path.is_file(), f"Missing model cache {path}"
        mc = torch.load(path, map_location="cpu", weights_only=False)
        z_op = mc["z_op"].float()
        z_ctx = mc["z_ctx"].float()
        z_op_g = z_op * gate_all.unsqueeze(-1)
        views: Dict[str, torch.Tensor] = {
            "z_op_raw": z_op.reshape(len(z_op), -1),
            "z_op_gated": z_op_g.reshape(len(z_op_g), -1),
            "z_ctx": z_ctx.reshape(len(z_ctx), -1),
            "full_raw": torch.cat([z_ctx, z_op], dim=-1).reshape(len(z_ctx), -1),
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
            f"[D11 Container:{mk:14s}] 10-Loc AUROC(z_op_raw/z_op_g/full_raw/full_g)="
            f"{s10['z_op_raw']['linear_cv']['auroc_pooled']:.4f}/"
            f"{s10['z_op_gated']['linear_cv']['auroc_pooled']:.4f}/"
            f"{s10['full_raw']['linear_cv']['auroc_pooled']:.4f}/"
            f"{s10['full_gated']['linear_cv']['auroc_pooled']:.4f}",
            flush=True,
        )

    atomic_write_json(results, out_path)
    print(f"[D11 Container DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Stage 5: Exact D6.1 Fine-Grained Execution Probing
# ---------------------------------------------------------------------------

def run_d61_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D11_D61_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with open(D61_GT_DIR / "combo_fine_gt.pkl", "rb") as f:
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
    test_gids = sorted({g for g, ep in episodes.items() if ep["split"] == "test"})
    gid_to_fold = d61_p1._make_task_stratified_ep_folds(test_gids, episodes, n_folds=5, seed=seed)
    test_folds_w = np.array([gid_to_fold[int(g)] for g in np.asarray(win_gids)[is_test_w]], dtype=np.int64)

    win_meta = {
        "Y": np.asarray(win_Y_list, dtype=np.float32),
        "gids": np.asarray(win_gids, dtype=np.int64),
        "tasks": np.asarray(win_tasks),
        "is_bib": np.asarray(win_bib, dtype=bool),
        "is_trainval": ~is_test_w,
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
    out_path = D11_D61_DIR / f"d11_d61_probe_summary_seed{seed}.json"
    all_results: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {"models": {}}

    hist_d61 = D61_DIAG1_DIR / "encoder_probe_summary.json"
    if hist_d61.is_file():
        hd = json.loads(hist_d61.read_text())
        for bmk in ("lam_base", "d3_cell_reuse", "d6_norm"):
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
            vz_r2 = r["unseen_task"]["ridge"]["bib"]["per_target"].get("descent_vz_cms", {}).get("r2", float("nan"))
            print(
                f"  [D6.1 {arm:12s} | {sl:4s}] UnseenTask R2={ut_r:.3f} (BiB {ut_bib:.3f}, "
                f"BiB vz={vz_r2:.3f}, BiB XY MAE={xy_mae:.3f}cm) | RelMomRes={rm_r:.3f} | PairDiff={pd_r:.3f}",
                flush=True,
            )
        print(f"[D11 D6.1] Finished {arm} in {time.monotonic()-t_m:.1f}s", flush=True)
        atomic_write_json(all_results, out_path)
        del pl, cc_cache

    print(f"[D11 D6.1 DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Stage 6: Downstream 5% S5 Policy Phase 0F Conditional Reading Audit
# ---------------------------------------------------------------------------

def run_phase0f_stage(arms: List[str], seed: int, device: torch.device, n_val: int = 1024) -> Path:
    """Run exact D10.1 Phase 0F protocol (identical 1,024 Val queries, C1-C8, K=2 sym, DDIM noise)."""
    D11_P0F_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    # Register D11 arms into p0f_mod.MODELS temporarily (never mutates D10.1 files on disk!)
    orig_models = dict(p0f_mod.MODELS)
    for arm in arms:
        spec = VARIANT_SPECS[arm]
        pre_dir = variant_pretrain_dir(arm, seed)
        p0f_mod.MODELS[arm] = {
            "label": spec["label"],
            "short": spec["short"],
            "chunk_cache": pre_dir / "chunk_cache_32x768.pt",
            "combo_policy_ckpt": variant_policy_dir(arm, "combination", seed) / "best.pt",
            "chain_policy_ckpt": variant_policy_dir(arm, "chain", seed) / "best.pt",
        }

    out_path = D11_P0F_DIR / f"d11_phase0f_seed{seed}.json"
    out_all: Dict[str, Any] = {
        "strict_val_only": True,
        "contains_test_episodes": False,
        "n_val": int(n_val),
    }

    try:
        for bm in ("combination", "chain"):
            print(f"\n=== [D11 Phase 0F] Building exact shared Val setup for {bm} ===", flush=True)
            ref_bank = D2FrozenChunkS5Bank(
                benchmark=bm,
                chunk_cache_path=orig_models["d3_cell_reuse"]["chunk_cache"],
                device=torch.device("cpu"),
                seed=DEFAULT_SEED,
            )
            ep_gt = p0f_mod._load_stage_and_goal_gt(bm, ref_bank)
            meta = p0f_mod._load_rich_metadata(bm, ref_bank)

            n_use = min(n_val, ref_bank.num_val_cross_samples())
            valid_idx = ref_bank._val_eval_order[:n_use]
            q_eps = ref_bank.val_episodes[valid_idx].astype(np.int64)
            q_ks = ref_bank.val_ks[valid_idx].astype(np.int64)
            d_c1 = ref_bank.val_cross_a[valid_idx].astype(np.int64)
            d_wrong = ref_bank.val_wrong_demos[valid_idx].astype(np.int64)

            cond_idx = p0f_mod._build_condition_episode_indices(bm, ref_bank, ep_gt, meta, q_eps, q_ks, d_c1, d_wrong)

            q_macro_stage = np.zeros(n_use, dtype=np.int64)
            q_fine_stage = np.zeros(n_use, dtype=np.int64)
            q_is_trans = np.zeros(n_use, dtype=bool)
            q_rel_pos = np.zeros(n_use, dtype=np.float64)
            for i in range(n_use):
                qe, qk = int(q_eps[i]), int(q_ks[i])
                cm = qk // 4
                qgt = ep_gt[qe]
                Mq = len(qgt["chunk_stage"])
                q_macro_stage[i] = int(qgt["chunk_stage"][min(cm, Mq - 1)])
                q_fine_stage[i] = int(qgt["chunk_fine_stage"][min(cm, Mq - 1)])
                c_prev = int(qgt["chunk_stage"][max(0, min(cm - 1, Mq - 1))])
                c_next = int(qgt["chunk_stage"][min(cm + 1, Mq - 1)])
                q_is_trans[i] = (c_prev != q_macro_stage[i]) or (c_next != q_macro_stage[i])
                q_rel_pos[i] = float(cm) / max(Mq - 1, 1)

            c1_lens = ref_bank.chunk_lengths[torch.from_numpy(d_c1)].numpy()
            M_c1_max = int(c1_lens.max())
            c2_orig_mask = np.zeros((n_use, M_c1_max), dtype=bool)
            c3_orig_mask = np.zeros((n_use, M_c1_max), dtype=bool)

            rng_ch = np.random.default_rng(10602)
            k2_idx = {k: np.zeros((n_use, 2), dtype=np.int64) for k in ("c2", "c3", "c4", "c5", "c6_far", "c6_near", "c7")}
            for i in range(n_use):
                de1 = int(d_c1[i])
                st1 = ep_gt[de1]["chunk_stage"]
                qs = int(q_macro_stage[i])
                qr = float(q_rel_pos[i])
                pos_pool = np.where(st1 == qs)[0]
                neg_pool = np.where(st1 != qs)[0]
                k_m = max(1, min(len(pos_pool), len(neg_pool), 2))
                p_sel, _ = p0f_mod._pick_chunk_indices_for_query(st1, qs, qr, True, k_m, rng_ch)
                n_sel, _ = p0f_mod._pick_chunk_indices_for_query(st1, qs, qr, False, k_m, rng_ch)
                c2_orig_mask[i, p_sel] = True
                c3_orig_mask[i, n_sel] = True
                k2_idx["c2"][i], _ = p0f_mod._pick_chunk_indices_for_query(st1, qs, qr, True, 2, rng_ch)
                k2_idx["c3"][i], _ = p0f_mod._pick_chunk_indices_for_query(st1, qs, qr, False, 2, rng_ch)
                k2_idx["c4"][i], _ = p0f_mod._pick_chunk_indices_for_query(ep_gt[int(cond_idx["d_c4"][i])]["chunk_stage"], qs, qr, True, 2, rng_ch)
                k2_idx["c5"][i], _ = p0f_mod._pick_chunk_indices_for_query(ep_gt[int(cond_idx["d_c5"][i])]["chunk_stage"], qs, qr, True, 2, rng_ch)
                k2_idx["c6_far"][i], _ = p0f_mod._pick_chunk_indices_for_query(ep_gt[int(cond_idx["d_c6_far"][i])]["chunk_stage"], qs, qr, True, 2, rng_ch)
                k2_idx["c6_near"][i], _ = p0f_mod._pick_chunk_indices_for_query(ep_gt[int(cond_idx["d_c6_near"][i])]["chunk_stage"], qs, qr, True, 2, rng_ch)
                k2_idx["c7"][i], _ = p0f_mod._pick_chunk_indices_for_query(ep_gt[int(cond_idx["d_c7"][i])]["chunk_stage"], qs, qr, True, 2, rng_ch)

            a_c4_gt = p0f_mod._gather_counterfactual_gt_actions(ref_bank, ep_gt, cond_idx["d_c4"], q_macro_stage, q_rel_pos)
            gen = torch.Generator(device="cpu").manual_seed(12345)
            all_noise = torch.randn((n_use, 16, 10), generator=gen)

            shared_setup = {
                "q_eps": q_eps,
                "q_ks": q_ks,
                "d_c1": d_c1,
                "d_c4": cond_idx["d_c4"],
                "d_c5": cond_idx["d_c5"],
                "d_c6_far": cond_idx["d_c6_far"],
                "d_c6_near": cond_idx["d_c6_near"],
                "d_c7": cond_idx["d_c7"],
                "q_macro_stage": q_macro_stage,
                "q_fine_stage": q_fine_stage,
                "q_is_trans": q_is_trans,
                "ep_gt": ep_gt,
                "c2_orig_mask": c2_orig_mask,
                "c3_orig_mask": c3_orig_mask,
                "k2_idx": k2_idx,
                "a_c4_gt": a_c4_gt,
                "all_noise": all_noise,
            }
            del ref_bank

            models_out = {}
            for arm in arms:
                models_out[arm] = p0f_mod._eval_model_benchmark(arm, bm, shared_setup, device)
            out_all[bm] = {"benchmark": bm, "n_val": n_use, "models": models_out}
            atomic_write_json(out_all, out_path)
    finally:
        p0f_mod.MODELS.clear()
        p0f_mod.MODELS.update(orig_models)

    out_all["elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(out_all, out_path)
    print(f"[D11 Phase 0F DONE] Saved -> {out_path} ({out_all['elapsed_sec']}s)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Stage 7: Phase 0E Read-Only KV-Split z_ctx / z_op Attribution on Frozen S5 Policies
# ---------------------------------------------------------------------------

def run_phase0e_kv_stage(arms: List[str], seed: int, device: torch.device, n_val: int = 1024) -> Path:
    """Read-only Phase 0E KV-split attribution (`z_op` vs `z_ctx` in Key vs Value streams)."""
    from exp_d.d0_2_slim4x4.train import _action_metrics
    from exp_d.d2.policy import load_d2_policy_from_ckpt
    from exp_d.d10_1.phase0e_policy_interv import forward_policy_kv_split

    D11_P0E_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    model_specs: List[Tuple[str, Path, Path, Path]] = [
        (
            "d3_cell_reuse",
            D101_MODELS["d3_cell_reuse"]["chunk_cache"],
            D101_MODELS["d3_cell_reuse"]["combo_policy_ckpt"],
            D101_MODELS["d3_cell_reuse"]["chain_policy_ckpt"],
        ),
        (
            "d10_diff",
            D101_MODELS["d10_diff"]["chunk_cache"],
            D101_MODELS["d10_diff"]["combo_policy_ckpt"],
            D101_MODELS["d10_diff"]["chain_policy_ckpt"],
        ),
    ]
    for arm in arms:
        pre_dir = variant_pretrain_dir(arm, seed)
        model_specs.append((
            arm,
            pre_dir / "chunk_cache_32x768.pt",
            variant_policy_dir(arm, "combination", seed) / "best.pt",
            variant_policy_dir(arm, "chain", seed) / "best.pt",
        ))

    out_path = D11_P0E_DIR / f"d11_phase0e_kv_seed{seed}.json"
    out_all: Dict[str, Any] = {"strict_val_only": True, "n_val": int(n_val)}

    for bm in ("combination", "chain"):
        bm_out: Dict[str, Any] = {}
        gen = torch.Generator(device="cpu").manual_seed(12345)
        all_noise = torch.randn((n_val, 16, 10), generator=gen)

        for mk, cc_path, combo_ckpt, chain_ckpt in model_specs:
            ckpt = combo_ckpt if bm == "combination" else chain_ckpt
            if not ckpt.is_file():
                continue
            bank = D2FrozenChunkS5Bank(
                benchmark=bm, chunk_cache_path=cc_path, device=device, seed=DEFAULT_SEED
            )
            policy, _ = load_d2_policy_from_ckpt(ckpt, device=device)
            policy.eval()

            n_use = min(n_val, bank.num_val_cross_samples())
            valid_idx = bank._val_eval_order[:n_use]
            q_eps = bank.val_episodes[valid_idx]
            q_ks = bank.val_ks[valid_idx]
            d_c1 = bank.val_cross_a[valid_idx]
            ep_gt = p0f_mod._load_stage_and_goal_gt(bm, bank)

            cross_b = bank._gather_batch(q_eps, q_ks, d_c1)
            obs_all = cross_b["obs_4x4"]
            gt_all_np = cross_b["actions_10d"].float().cpu().numpy()
            demo_full = cross_b["precomputed_demo_768"]
            pad_full = cross_b["chunk_pad_mask"]

            z_no_op = demo_full.clone()
            z_no_op[..., CTX_DIM:] = 0.0
            z_no_ctx = demo_full.clone()
            z_no_ctx[..., :CTX_DIM] = 0.0

            modes = {
                "E0_orig": (demo_full, demo_full, False),
                "KV_zero_zop": (z_no_op, z_no_op, False),
                "K_only_zero_zop": (z_no_op, demo_full, False),
                "V_only_zero_zop": (demo_full, z_no_op, False),
                "KV_zero_zctx": (z_no_ctx, z_no_ctx, False),
                "K_only_zero_zctx": (z_no_ctx, demo_full, False),
                "V_only_zero_zctx": (demo_full, z_no_ctx, False),
                "NoDemo": (None, None, True),
            }

            m_res: Dict[str, Any] = {}
            bs = 128
            for mname, (dk_all, dv_all, is_nd) in modes.items():
                preds = []
                sinks = []
                stg_lifts = []
                for s in range(0, n_use, bs):
                    e = min(s + bs, n_use)
                    dk = None if is_nd else dk_all[s:e]
                    dv = None if is_nd else dv_all[s:e]
                    pm = None if is_nd else pad_full[s:e]
                    ns = all_noise[s:e].to(device=device, dtype=torch.float32)
                    res = forward_policy_kv_split(
                        policy, obs_all[s:e], dk, dv, pm, ns, no_demo=is_nd
                    )
                    preds.append(res["action_10d"].float().cpu().numpy())
                    sinks.append(res["sink_mass"].float().cpu())
                    if not is_nd and res["chunk_w"] is not None:
                        cw = res["chunk_w"].float().cpu().numpy()
                        for bi in range(e - s):
                            gi = s + bi
                            qe, qk, de = int(q_eps[gi]), int(q_ks[gi]), int(d_c1[gi])
                            qst_arr = ep_gt[qe]["chunk_stage"]
                            dst_arr = ep_gt[de]["chunk_stage"]
                            qs = int(qst_arr[min(qk // 4, len(qst_arr) - 1)])
                            Md = len(dst_arr)
                            sm = dst_arr == qs
                            if sm.any():
                                base_p = float(sm.mean())
                                w_eff = cw[bi, :Md]
                                w_sum = float(w_eff.sum())
                                if w_sum > 1e-6:
                                    stg_lifts.append(float(w_eff[sm].sum() / w_sum) - base_p)
                pred_cat = np.concatenate(preds, axis=0)
                am = _action_metrics(pred_cat, gt_all_np[:n_use])
                m_res[mname] = {
                    "mse10": round(float(am["action10_mse"]), 5),
                    "grip_acc_pct": round(float(am["grip_sign_acc"]) * 100.0, 2),
                    "sink_mass": round(float(torch.cat(sinks).mean().item()), 5),
                    "correct_stage_lift": round(float(np.mean(stg_lifts)), 4) if stg_lifts else 0.0,
                }
            e0_m = m_res["E0_orig"]["mse10"]
            for mname, mv in m_res.items():
                mv["delta_mse10_vs_E0"] = round(mv["mse10"] - e0_m, 5)
            bm_out[mk] = m_res
            print(
                f"  [Phase0E-KV {bm:11s} | {mk:14s}] E0={e0_m:.5f} | "
                f"Δzop(KV/K/V)={m_res['KV_zero_zop']['delta_mse10_vs_E0']:+.5f}/"
                f"{m_res['K_only_zero_zop']['delta_mse10_vs_E0']:+.5f}/"
                f"{m_res['V_only_zero_zop']['delta_mse10_vs_E0']:+.5f} | "
                f"Δzctx(KV/K/V)={m_res['KV_zero_zctx']['delta_mse10_vs_E0']:+.5f}/"
                f"{m_res['K_only_zero_zctx']['delta_mse10_vs_E0']:+.5f}/"
                f"{m_res['V_only_zero_zctx']['delta_mse10_vs_E0']:+.5f}",
                flush=True,
            )
            del bank, policy, cross_b, obs_all, gt_all_np, demo_full, pad_full, z_no_op, z_no_ctx
            torch.cuda.empty_cache()

        out_all[bm] = bm_out
        atomic_write_json(out_all, out_path)

    out_all["elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(out_all, out_path)
    print(f"[D11 Phase 0E-KV DONE] Saved -> {out_path} ({out_all['elapsed_sec']}s)", flush=True)
    return out_path


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D11 Offline & Downstream Phase 0E/0F Diagnostics Suite")
    p.add_argument("--arms", nargs="+", default=["d11_indep", "d11_group"], choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument(
        "--stages",
        nargs="+",
        default=["offline", "fewshot_reader", "d63", "container", "d61"],
        choices=("offline", "fewshot_reader", "d63", "container", "d61", "phase0e_kv", "phase0f"),
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--fewshot-steps", type=int, default=600)
    args = p.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if "offline" in args.stages:
        run_offline_stage(args.arms, args.seed, device)
    if "fewshot_reader" in args.stages:
        run_fewshot_reader_stage(args.arms, args.seed, device, fewshot_steps=args.fewshot_steps)
    if "d63" in args.stages:
        run_d63_stage(args.arms, args.seed, device)
    if "container" in args.stages:
        run_container_probe_stage(args.arms, args.seed, device)
    if "d61" in args.stages:
        run_d61_stage(args.arms, args.seed, device)
    if "phase0e_kv" in args.stages:
        run_phase0e_kv_stage(args.arms, args.seed, device)
    if "phase0f" in args.stages:
        run_phase0f_stage(args.arms, args.seed, device)


if __name__ == "__main__":
    main()
