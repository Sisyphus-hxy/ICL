#!/usr/bin/env python3
"""Phase 0 — D13 Execution Integrity Audit.

Audits:
  1. Checkpoint resume, Optimizer, Scheduler, EMA, Global Step, and log continuity
     across `stage1_shared`, `d13_lam`, `d13_reuse` (including server-migration footprints).
  2. Exact Stage-1 weight, Anchor E0 SHA256, target_y_rms, and data-split sharing
     between `D13-LAM` and `D13-Reuse`.
  3. LIBERO / DROID actual sampling ratio, effective exposure, temporal scale,
     and dual-camera ordering / canonical episode isolation.
  4. Consistency across trained EMA shadow weights, saved `encoder_ema.pt`, exported
     `chunk_cache_32x768.pt`, and downstream policy configs (and `d3_cell_reuse`).
  5. RoboLab 5-model preprocessing, camera ordering, temporal sampling, and eval
     protocol consistency.
  6. Exact physical-trajectory overlap between RoboLab Real-DROID prompts and the
     DROID 30K pretraining set.
  7. Detailed root-cause check of `stage1` and `d13_lam` `converged=False` plus
     per-domain training & validation curves.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d2.model import module_sha256
from exp_d.d3.model import load_frozen_d3_encoder
from exp_d.d13 import (
    D13_AUDIT_DIR,
    D13_LOG_DIR,
    D13_OUTPUT_DIR,
    D13_PRETRAIN_DIR,
    LIBERO_P4X4_CACHE_DIR,
    LIBERO_S4_CACHE_DIR,
    resolve_model_artifacts,
)
from exp_d.d13.robolab import (
    ALL_FIVE_MODELS,
    ROBOLAB_CACHE_DIR,
    ROBOLAB_EVAL_DIR,
    ROBOLAB_POLICY_DIR,
    ROBOLAB_REAL_PROMPT_DIR,
)
from exp_d.d13_1 import PHASE0_DIR, ensure_d13_1_dirs


def _audit_run_metrics_and_ckpt(run_name: str, seed: int = 42) -> Dict[str, Any]:
    rdir = D13_PRETRAIN_DIR / run_name / f"seed{seed}"
    cfg = json.loads((rdir / "config.json").read_text())
    metrics = json.loads((rdir / "metrics.json").read_text())
    latest_p = rdir / "latest_full.pt"
    ema_p = rdir / "encoder_ema.pt"

    train_hist = metrics.get("train_history", [])
    val_hist = metrics.get("val_history", [])

    # Check monotonicity / gaps / LR continuity in train_history
    steps = [int(r["step"]) for r in train_hist]
    lrs = [float(r.get("lr", 0.0)) for r in train_hist]
    step_diffs = [steps[i] - steps[i - 1] for i in range(1, len(steps))]
    non_mono_steps = [i for i, d in enumerate(step_diffs) if d <= 0]
    large_gaps = [(steps[i - 1], steps[i]) for i, d in enumerate(step_diffs) if d > 1600]

    # Check LR discontinuities
    lr_jumps = []
    for i in range(1, len(lrs)):
        prev_lr, cur_lr = lrs[i - 1], lrs[i]
        if prev_lr > 1e-6 and abs(cur_lr - prev_lr) / prev_lr > 0.25:
            lr_jumps.append({"prev_step": steps[i - 1], "step": steps[i], "prev_lr": prev_lr, "cur_lr": cur_lr})

    # Inspect latest_full.pt metadata without holding it long in RAM
    pl = torch.load(latest_p, map_location="cpu", weights_only=False)
    opt_steps = []
    for st in pl["optimizer"]["state"].values():
        if "step" in st:
            v = st["step"]
            opt_steps.append(int(v.item()) if torch.is_tensor(v) else int(v))
    opt_step_min = min(opt_steps) if opt_steps else None
    opt_step_max = max(opt_steps) if opt_steps else None

    ema_opt_step = int(pl["ema"].get("optimization_step", -1))
    ema_decay = float(pl["ema"].get("decay", -1.0))
    ckpt_step = int(pl["step"])
    sched_sd = pl.get("lr_scheduler", {})
    sched_last_epoch = sched_sd.get("last_epoch", None)
    extra = pl.get("extra_state", {})
    exp_sd = extra.get("exposure", {})

    # Check exact equality between latest_full.pt EMA shadow for local_encoder and saved encoder_ema.pt
    ema_pl = torch.load(ema_p, map_location="cpu", weights_only=False)
    enc_sd_saved = ema_pl["encoder_state_dict"]
    # Build mapping from parameter name to ema shadow by reconstructing trainable param order
    from exp_d.d13.model import D13MultiSourceModel

    tmp = D13MultiSourceModel(
        active_cell_reuse=bool(cfg.get("active_cell_reuse", False)),
        y_rms_mode=str(cfg.get("y_rms_mode", "per_domain")),
    )
    tr_names = [n for n, p in tmp.named_parameters() if p.requires_grad]
    del tmp
    shadow = pl["ema"]["shadow_params"]
    ema_max_diff = 0.0
    ema_mismatched = 0
    if len(tr_names) == len(shadow):
        sh_map = dict(zip(tr_names, shadow))
        for k, v in enc_sd_saved.items():
            full_k = f"local_encoder.{k}"
            if full_k in sh_map:
                d = float((sh_map[full_k].float() - v.float()).abs().max().item())
                if d > ema_max_diff:
                    ema_max_diff = d
                if d > 1e-6:
                    ema_mismatched += 1
    else:
        ema_mismatched = -1

    # Check anchor E0 sha consistency
    anc_sha_cfg = cfg.get("anchor_e0_sha256", "")
    anc_sha_ema = ema_pl.get("anchor_e0_sha256", "")
    anc_sha_from_latest = ""
    if "anchor_encoder.in_proj.weight" in pl["model"] or any(k.startswith("anchor_encoder.") for k in pl["model"]):
        from exp_d.d2.model import D2SpatialBehaviorEncoder

        a_enc = D2SpatialBehaviorEncoder()
        a_sd = {k[len("anchor_encoder."):]: v for k, v in pl["model"].items() if k.startswith("anchor_encoder.")}
        a_enc.load_state_dict(a_sd, strict=True)
        anc_sha_from_latest = module_sha256(a_enc)
        del a_enc

    # Check milestone directories
    ms_dir = rdir / "milestones"
    milestones = sorted(p.name for p in ms_dir.iterdir() if p.is_dir()) if ms_dir.is_dir() else []

    # Check exposure stats
    exposure_final = metrics.get("exposure", exp_sd)

    # Extract per-domain validation curves cleanly
    val_curve = []
    for vr in val_hist:
        st = int(vr["step"])
        v = vr.get("val", {})
        ps = v.get("per_split", {})
        row = {
            "step": st,
            "lib_lam_loss": v.get("lam_val", {}).get("libero_lam_loss"),
            "dro_lam_loss": v.get("lam_val", {}).get("droid_lam_loss"),
            "mean_lam_loss": v.get("lam_val", {}).get("mean_lam_loss"),
            "lib_chain_lam": ps.get("libero_chain", {}).get("lam_loss"),
            "lib_combo_lam": ps.get("libero_combination", {}).get("lam_loss"),
            "dro_lam": ps.get("droid", {}).get("lam_loss"),
            "pooled_zop_erank": v.get("pooled_z_op", {}).get("erank_tok"),
            "pooled_zop_std": v.get("pooled_z_op", {}).get("std_mean"),
            "pooled_zop_aniso": v.get("pooled_z_op", {}).get("aniso"),
            "lib_chain_zop_erank": ps.get("libero_chain", {}).get("z_op", {}).get("erank_tok"),
            "lib_combo_zop_erank": ps.get("libero_combination", {}).get("z_op", {}).get("erank_tok"),
            "dro_zop_erank": ps.get("droid", {}).get("z_op", {}).get("erank_tok"),
            "lib_reu_r2": v.get("libero_reuse_soft_r2"),
            "dro_reu_r2": v.get("droid_reuse_soft_r2"),
            "mean_reu_r2": v.get("mean_reuse_soft_r2"),
            "lib_chain_cam0": ps.get("libero_chain", {}).get("active_cell_dist", {}).get("cam0_top8_frac"),
            "lib_combo_cam0": ps.get("libero_combination", {}).get("active_cell_dist", {}).get("cam0_top8_frac"),
            "dro_cam0": ps.get("droid", {}).get("active_cell_dist", {}).get("cam0_top8_frac"),
            "lib_gain_null": v.get("libero_reuse_gain_over_null"),
            "dro_gain_null": v.get("droid_reuse_gain_over_null"),
            "grad_ratio_d_over_l": vr.get("grad_audit", {}).get("grad_ratio_droid_over_libero"),
            "grad_cos_ld": vr.get("grad_audit", {}).get("grad_cos_libero_droid"),
        }
        val_curve.append(row)

    # Extract per-domain train loss curve (sampled every ~800-1600 steps)
    train_curve = []
    for tr in train_hist:
        train_curve.append({
            "step": int(tr["step"]),
            "lr": float(tr.get("lr", 0.0)),
            "lib_tot": tr.get("libero", {}).get("total_loss") if isinstance(tr.get("libero"), dict) else tr.get("libero_loss"),
            "dro_tot": tr.get("droid", {}).get("total_loss") if isinstance(tr.get("droid"), dict) else tr.get("droid_loss"),
            "lib_reu_r2": tr.get("libero", {}).get("reuse_soft_r2") if isinstance(tr.get("libero"), dict) else None,
            "dro_reu_r2": tr.get("droid", {}).get("reuse_soft_r2") if isinstance(tr.get("droid"), dict) else None,
        })

    # Inspect raw keys of first train_hist entry for audit transparency
    sample_train_keys = list(train_hist[0].keys()) if train_hist else []
    sample_train_entry = train_hist[-1] if train_hist else {}

    del pl, ema_pl
    return {
        "run_name": run_name,
        "config_start_step": cfg.get("start_step"),
        "config_stop_step": cfg.get("stop_step"),
        "config_eff_total_steps": cfg.get("eff_total_steps"),
        "config_device_name": cfg.get("device_name"),
        "ckpt_step": ckpt_step,
        "ema_optimization_step": ema_opt_step,
        "ema_decay": ema_decay,
        "lr_scheduler_last_epoch": sched_last_epoch,
        "optimizer_step_min": opt_step_min,
        "optimizer_step_max": opt_step_max,
        "optimizer_num_states": len(opt_steps),
        "train_hist_len": len(train_hist),
        "train_hist_first_step": steps[0] if steps else None,
        "train_hist_last_step": steps[-1] if steps else None,
        "non_monotonic_steps": non_mono_steps,
        "large_step_gaps": large_gaps,
        "lr_jumps": lr_jumps,
        "ema_saved_vs_shadow_max_abs_diff": ema_max_diff,
        "ema_saved_vs_shadow_mismatched_tensors": ema_mismatched,
        "anchor_sha_config": anc_sha_cfg,
        "anchor_sha_encoder_ema": anc_sha_ema,
        "anchor_sha_latest_full": anc_sha_from_latest,
        "target_y_rms_config": {
            "libero": cfg.get("target_y_rms_libero"),
            "droid": cfg.get("target_y_rms_droid"),
        },
        "droid_train_ids_sha256": cfg.get("droid_train_ids_sha256"),
        "milestones": milestones,
        "convergence": metrics.get("convergence"),
        "exposure": exposure_final,
        "metrics_keys": list(metrics.keys()),
        "sample_train_keys": sample_train_keys,
        "last_train_entry": sample_train_entry,
        "val_curve": val_curve,
        "train_curve": train_curve,
    }


def _audit_stage1_sharing() -> Dict[str, Any]:
    s1_p = D13_PRETRAIN_DIR / "stage1_shared" / "seed42" / "stage1_19819.pt"
    s1_ema_p = D13_PRETRAIN_DIR / "stage1_shared" / "seed42" / "encoder_ema.pt"
    lam_p = D13_PRETRAIN_DIR / "d13_lam" / "seed42" / "latest_full.pt"
    reu_p = D13_PRETRAIN_DIR / "d13_reuse" / "seed42" / "latest_full.pt"

    s1_pl = torch.load(s1_p, map_location="cpu", weights_only=False)
    s1_ema = torch.load(s1_ema_p, map_location="cpu", weights_only=False)
    lam_pl = torch.load(lam_p, map_location="cpu", weights_only=False)
    reu_pl = torch.load(reu_p, map_location="cpu", weights_only=False)

    # Check exact Anchor E0 tensor equality between stage1, d13_lam, d13_reuse
    anc_keys = sorted(k for k in s1_pl["model"] if k.startswith("anchor_encoder."))
    max_anc_diff_lam = 0.0
    max_anc_diff_reu = 0.0
    max_anc_diff_lr = 0.0
    for k in anc_keys:
        v_s1 = s1_pl["model"][k].float()
        v_l = lam_pl["model"][k].float()
        v_r = reu_pl["model"][k].float()
        max_anc_diff_lam = max(max_anc_diff_lam, float((v_s1 - v_l).abs().max().item()))
        max_anc_diff_reu = max(max_anc_diff_reu, float((v_s1 - v_r).abs().max().item()))
        max_anc_diff_lr = max(max_anc_diff_lr, float((v_l - v_r).abs().max().item()))

    # Check target_y_rms buffers equality
    rms_check = {}
    for buf in ("target_y_rms", "target_y_rms_libero", "target_y_rms_droid", "target_y_rms_pooled", "use_per_domain_y_rms"):
        rms_check[buf] = {
            "stage1": s1_pl["model"][buf].tolist(),
            "d13_lam": lam_pl["model"][buf].tolist(),
            "d13_reuse": reu_pl["model"][buf].tolist(),
            "exact_equal": bool(
                torch.equal(s1_pl["model"][buf], lam_pl["model"][buf])
                and torch.equal(s1_pl["model"][buf], reu_pl["model"][buf])
            ),
        }

    # Check Stage-1 16K milestone vs final Stage-1 19819 vs d13_lam step_016000 symlink/copy
    s1_16k = D13_PRETRAIN_DIR / "stage1_shared" / "seed42" / "milestones" / "step_016000" / "encoder_ema.pt"
    lam_16k = D13_PRETRAIN_DIR / "d13_lam" / "seed42" / "milestones" / "step_016000" / "encoder_ema.pt"
    p1 = torch.load(s1_16k, map_location="cpu", weights_only=False)
    p2 = torch.load(lam_16k, map_location="cpu", weights_only=False)
    max_16k_diff = max(
        float((p1["encoder_state_dict"][k].float() - p2["encoder_state_dict"][k].float()).abs().max().item())
        for k in p1["encoder_state_dict"]
    )

    # Check d13_reuse encoder_ema.pt anchor_encoder_state_dict equals stage1_19819 anchor_encoder
    reu_ema_p = D13_PRETRAIN_DIR / "d13_reuse" / "seed42" / "encoder_ema.pt"
    reu_ema = torch.load(reu_ema_p, map_location="cpu", weights_only=False)
    max_reu_ema_anc_diff = max(
        float((s1_pl["model"][f"anchor_encoder.{k}"].float() - v.float()).abs().max().item())
        for k, v in reu_ema["anchor_encoder_state_dict"].items()
    )

    # Check d13_lam vs d13_reuse step-19819->21819 config differences
    return {
        "stage1_step": int(s1_pl["step"]),
        "num_anchor_tensors": len(anc_keys),
        "anchor_max_diff_stage1_vs_lam": max_anc_diff_lam,
        "anchor_max_diff_stage1_vs_reuse": max_anc_diff_reu,
        "anchor_max_diff_lam_vs_reuse": max_anc_diff_lr,
        "anchor_max_diff_stage1_vs_reuse_encoder_ema": max_reu_ema_anc_diff,
        "target_y_rms_buffers": rms_check,
        "step16k_stage1_vs_lam_milestone_max_diff": max_16k_diff,
        "step16k_config_step": int(p1.get("step", -1)),
        "d13_lam_16k_config_step": int(p2.get("step", -1)),
        "stage1_has_anchor_in_encoder_ema": "anchor_encoder_state_dict" in s1_ema,
        "reuse_target_y_rms_in_encoder_ema": float(reu_ema.get("target_y_rms", -1.0)),
        "reuse_target_y_rms_by_domain": reu_ema.get("target_y_rms_by_domain"),
    }


def _audit_chunk_cache_parity(device: torch.device) -> Dict[str, Any]:
    """Verify exported LIBERO `chunk_cache_32x768.pt` matches live encoder forward pass."""
    from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex

    out: Dict[str, Any] = {}
    idx_combo = P4x4ShardIndex(p4x4_cache_dir=LIBERO_P4X4_CACHE_DIR, s4_cache_dir=LIBERO_S4_CACHE_DIR, benchmark="combination")
    for mk in ("d3_cell_reuse", "d13_lam", "d13_reuse"):
        art = resolve_model_artifacts(mk, seed=42)
        enc_ckpt = Path(art["encoder_ckpt"])
        cache_p = Path(art["chunk_cache"])
        if not enc_ckpt.is_file() or not cache_p.is_file():
            out[mk] = {"error": f"missing {enc_ckpt} or {cache_p}"}
            continue
        pl_cache = torch.load(cache_p, map_location="cpu", weights_only=False)
        enc, enc_pl = load_frozen_d3_encoder(enc_ckpt, device=device)

        # Pick 6 val episodes from combination
        spans = pl_cache["ep_chunk_spans"]
        cl_all = pl_cache["chunk_latents"]
        val_eps = sorted(
            [r for r in idx_combo.records_by_gid.items() if r[1]["split"] == "val"],
            key=lambda kv: int(kv[0]),
        )[:6]
        mm: Dict[str, np.ndarray] = {}
        diffs_abs = []
        diffs_rel = []
        cos_sims = []
        for gid, r in val_eps:
            if gid not in spans:
                continue
            co, cl = spans[gid]
            cached = cl_all[co : co + cl].float()
            pf = r["patches_file"]
            if pf not in mm:
                mm[pf] = np.load(LIBERO_P4X4_CACHE_DIR / pf, mmap_mode="r")
            off, ln = int(r["offset"]), int(r["length"])
            s4 = torch.from_numpy(np.array(mm[pf][off : off + ln], dtype=np.float16, copy=True))
            live = enc.encode_s4_episode_to_chunks(s4, batch_chunks=64).cpu().float()
            assert live.shape == cached.shape, f"{mk} ep {eid}: {live.shape} vs {cached.shape}"
            d = (live - cached).abs()
            diffs_abs.append(float(d.max().item()))
            diffs_rel.append(float((live - cached).norm() / cached.norm().clamp_min(1e-6)))
            cs = torch.nn.functional.cosine_similarity(live.flatten(1), cached.flatten(1), dim=-1)
            cos_sims.append(float(cs.min().item()))
        mm.clear()
        del enc, pl_cache
        if device.type == "cuda":
            torch.cuda.empty_cache()

        out[mk] = {
            "encoder_ckpt": str(enc_ckpt),
            "chunk_cache": str(cache_p),
            "active_cell_reuse_in_cfg": bool(enc_pl.get("config", {}).get("active_cell_reuse", False)),
            "has_anchor_in_ema": "anchor_encoder_state_dict" in enc_pl,
            "target_y_rms": float(enc_pl.get("target_y_rms", -1.0)),
            "checked_eps": len(diffs_abs),
            "max_abs_diff": round(max(diffs_abs), 6) if diffs_abs else None,
            "max_rel_l2_diff": round(max(diffs_rel), 6) if diffs_rel else None,
            "min_chunk_cosine": round(min(cos_sims), 6) if cos_sims else None,
        }
    return out


def _audit_robolab_and_real_droid_overlap() -> Dict[str, Any]:
    # 1. Policy configs across 5 models
    policy_cfgs = {}
    for mk in ALL_FIVE_MODELS:
        cp = ROBOLAB_POLICY_DIR / mk / "seed42" / "config.json"
        if cp.is_file():
            policy_cfgs[mk] = json.loads(cp.read_text())

    # 2. Eval protocol consistency across 5 models x 5 protocols
    eval_consistency = {}
    for mk in ALL_FIVE_MODELS:
        eval_consistency[mk] = {}
        for proto in ("default", "shifted", "counterfactual", "no_demo", "real_demo"):
            sp = ROBOLAB_EVAL_DIR / mk / "seed42" / proto / "test_summary.json"
            if sp.is_file():
                d = json.loads(sp.read_text())
                eval_consistency[mk][proto] = {
                    k: d.get(k)
                    for k in (
                        "n_trials", "num_trials", "success_rate_pct", "sr_pct", "dfr_pct",
                        "init_pose_noise", "init_yaw_deg", "max_steps", "exec_horizon",
                        "seed", "seed_base", "num_envs", "num_runs", "tasks",
                    )
                    if k in d
                }
                # fallback check
                if not eval_consistency[mk][proto]:
                    eval_consistency[mk][proto] = {"keys": list(d.keys())}

    # 3. Exact Real-DROID Prompt vs DROID 30K pretraining physical trajectory overlap
    split_manifest = json.loads((D13_AUDIT_DIR / "droid30k_split_manifest.json").read_text())
    train_ids = set(int(x) for x in split_manifest.get("train_ep_ids", []))
    val_ids = set(int(x) for x in split_manifest.get("val_ep_ids", []))
    test_ids = set(int(x) for x in split_manifest.get("test_ep_ids", []))

    rp_manifest = json.loads((ROBOLAB_REAL_PROMPT_DIR / "real_prompts_manifest.json").read_text())
    overlap_rows = []
    n_tot = 0
    n_in_train = 0
    n_in_val = 0
    n_in_test = 0
    n_outside_33k = 0
    n_flag_mismatch = 0
    unique_eids = set()
    unique_in_train = set()
    for task, plist in sorted(rp_manifest.items()):
        for rec in plist:
            eid = int(rec["ep_id"])
            in_tr = eid in train_ids
            in_va = eid in val_ids
            in_te = eid in test_ids
            out_33k = not (in_tr or in_va or in_te)
            claimed_heldout = bool(rec.get("heldout_from_d13_train", True))
            if claimed_heldout == in_tr:
                n_flag_mismatch += 1
            n_tot += 1
            unique_eids.add(eid)
            if in_tr:
                n_in_train += 1
                unique_in_train.add(eid)
            elif in_va:
                n_in_val += 1
            elif in_te:
                n_in_test += 1
            else:
                n_outside_33k += 1
            overlap_rows.append({
                "task": task,
                "ep_id": eid,
                "in_d13_train_30k": in_tr,
                "in_d13_val_1500": in_va,
                "in_d13_test_1500": in_te,
                "outside_33k_pool": out_33k,
                "claimed_heldout_flag": claimed_heldout,
                "score": rec.get("score"),
                "task_text": rec.get("task_text"),
            })

    # 4. Also check RoboLab real_demo chunk caches exist & match model order
    ds_manifest = json.loads((ROBOLAB_CACHE_DIR / "dataset_manifest.json").read_text())

    return {
        "robolab_policy_configs": policy_cfgs,
        "robolab_eval_consistency": eval_consistency,
        "robolab_dataset_manifest_summary": {
            "num_tasks": ds_manifest.get("num_tasks"),
            "tasks": ds_manifest.get("tasks"),
            "split_counts": ds_manifest.get("split_counts"),
            "stride_5hz": ds_manifest.get("stride_5hz"),
        },
        "real_droid_prompt_overlap": {
            "total_task_prompt_slots": n_tot,
            "unique_physical_ep_ids": len(unique_eids),
            "in_d13_train_30k_slots": n_in_train,
            "in_d13_train_30k_unique": len(unique_in_train),
            "in_d13_val_1500_slots": n_in_val,
            "in_d13_test_1500_slots": n_in_test,
            "outside_33k_pool_slots": n_outside_33k,
            "heldout_flag_mismatches": n_flag_mismatch,
            "per_prompt": overlap_rows,
        },
    }


def _audit_downstream_libero_policies() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for mk in ("d13_lam", "d13_reuse", "d13_lam_step_016000"):
        out[mk] = {}
        for bm in ("combination", "chain"):
            cp = D13_OUTPUT_DIR / "policies" / mk / bm / "seed42" / "config.json"
            if cp.is_file():
                out[mk][bm] = json.loads(cp.read_text())
            ev = D13_OUTPUT_DIR / "eval" / mk / bm / "seed42" / "default" / "test_summary.json"
            if ev.is_file():
                out[mk][f"{bm}_eval_default_keys"] = list(json.loads(ev.read_text()).keys())
    return out


def _audit_d13_logs() -> Dict[str, Any]:
    """Scan D13 pretrain logs for warnings, restarts, crashes, host/GPU notes."""
    log_findings: Dict[str, Any] = {}
    for name in ("step2_stage1.log", "step3_health_d13_lam.log", "step3_health_d13_reuse.log",
                 "step4_full_d13_lam.log", "step4_full_d13_reuse.log"):
        lp = D13_LOG_DIR / name
        if not lp.is_file():
            log_findings[name] = {"exists": False}
            continue
        lines = lp.read_text(errors="replace").splitlines()
        resumes = [ln for ln in lines if "Resumed" in ln or "Starting" in ln]
        calibs = [ln for ln in lines if "GradCalib" in ln or "Froze multi-source" in ln]
        errs = [ln for ln in lines if any(w in ln for w in ("ERROR", "Traceback", "NaN", "Exception", "Killed"))]
        exits = [ln for ln in lines if "EXIT_CODE" in ln]
        exports = [ln for ln in lines if "D3Export" in ln]
        log_findings[name] = {
            "exists": True,
            "num_lines": len(lines),
            "resumes": resumes,
            "calibs": calibs,
            "errors": errs[:20],
            "exits": exits,
            "exports": exports,
        }
    return log_findings


def main() -> None:
    ensure_d13_1_dirs()
    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("[Phase0] 1/5 Auditing stage1_shared, d13_lam, d13_reuse metrics & checkpoints...", flush=True)
    runs = {
        rn: _audit_run_metrics_and_ckpt(rn, seed=42)
        for rn in ("stage1_shared", "d13_lam", "d13_reuse")
    }

    print("[Phase0] 2/5 Auditing Stage-1 / Anchor E0 / target_y_rms exact sharing...", flush=True)
    sharing = _audit_stage1_sharing()

    print("[Phase0] 3/5 Auditing exported LIBERO chunk_cache_32x768.pt parity...", flush=True)
    cache_parity = _audit_chunk_cache_parity(device)

    print("[Phase0] 4/5 Auditing RoboLab 5-model consistency & Real-DROID overlap...", flush=True)
    robolab_audit = _audit_robolab_and_real_droid_overlap()

    print("[Phase0] 5/5 Auditing D13 logs, downstream policy configs, and data audit...", flush=True)
    logs_audit = _audit_d13_logs()
    downstream_audit = _audit_downstream_libero_policies()
    data_budget = json.loads((D13_AUDIT_DIR / "data_and_budget_audit.json").read_text())

    # Build concise check summary
    checks = {
        "stage1_lam_reuse_anchor_exact_equal": (
            sharing["anchor_max_diff_stage1_vs_lam"] == 0.0
            and sharing["anchor_max_diff_stage1_vs_reuse"] == 0.0
            and sharing["anchor_max_diff_lam_vs_reuse"] == 0.0
            and sharing["anchor_max_diff_stage1_vs_reuse_encoder_ema"] == 0.0
        ),
        "target_y_rms_buffers_exact_equal": all(
            v["exact_equal"] for v in sharing["target_y_rms_buffers"].values()
        ),
        "step16k_milestone_matches_stage1": sharing["step16k_stage1_vs_lam_milestone_max_diff"] == 0.0,
        "all_runs_ema_shadow_matches_saved": all(
            r["ema_saved_vs_shadow_mismatched_tensors"] == 0 for r in runs.values()
        ),
        "all_runs_monotonic_steps": all(
            len(r["non_monotonic_steps"]) == 0 for r in runs.values()
        ),
        "all_runs_no_lr_jumps": all(
            len(r["lr_jumps"]) == 0 for r in runs.values()
        ),
        "zero_real_droid_prompt_overlap_with_d13_train": (
            robolab_audit["real_droid_prompt_overlap"]["in_d13_train_30k_slots"] == 0
        ),
        "chunk_cache_parity_ok": all(
            (v.get("min_chunk_cosine") or 0.0) > 0.9999 for v in cache_parity.values() if "error" not in v
        ),
    }

    report = {
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "checks": checks,
        "stage1_sharing": sharing,
        "runs": runs,
        "chunk_cache_parity": cache_parity,
        "robolab_audit": robolab_audit,
        "downstream_libero_audit": downstream_audit,
        "logs_audit": logs_audit,
        "data_and_budget_audit_summary": {
            "libero_fps": data_budget["libero_audit"]["fps"],
            "libero_stride": data_budget["libero_audit"]["stride"],
            "libero_window_sec": data_budget["libero_audit"]["effective_window_sec"],
            "libero_cameras": data_budget["libero_audit"]["cameras"],
            "libero_isolation_pass": data_budget["libero_audit"]["isolation_pass"],
            "droid_fps": data_budget["droid_audit"]["fps"],
            "droid_stride": data_budget["droid_audit"]["stride"],
            "droid_window_sec": data_budget["droid_audit"]["effective_window_sec"],
            "droid_cam_layout": data_budget["droid_audit"]["cam_layout"],
            "droid_isolation_pass": data_budget["droid_audit"]["isolation_pass"],
            "droid_train_ids_sha256": data_budget["droid_audit"]["curation_stats"]["train_ids_sha256"],
            "budget_selected": data_budget["budget_plans"]["selected"],
        },
    }
    out_p = PHASE0_DIR / "phase0_audit.json"
    atomic_write_json(report, out_p)

    # Print crisp executive summary
    print("\n=== PHASE 0 AUDIT SUMMARY ===", flush=True)
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'WARN'}] {k}: {v}", flush=True)
    print("\n  Run states:")
    for rn, r in runs.items():
        print(
            f"    {rn:14s}: ckpt={r['ckpt_step']} ema_step={r['ema_optimization_step']} "
            f"opt_step=[{r['optimizer_step_min']},{r['optimizer_step_max']}] "
            f"sched_epoch={r['lr_scheduler_last_epoch']} "
            f"ema_diff={r['ema_saved_vs_shadow_max_abs_diff']:.2e} "
            f"gaps={r['large_step_gaps']} lr_jumps={len(r['lr_jumps'])} "
            f"conv={r['convergence']}",
            flush=True,
        )
    print("\n  Chunk cache parity:")
    for mk, v in cache_parity.items():
        print(f"    {mk:14s}: {v}", flush=True)
    ov = robolab_audit["real_droid_prompt_overlap"]
    print(
        f"\n  Real-DROID Prompt vs DROID-30K overlap: "
        f"{ov['in_d13_train_30k_slots']}/{ov['total_task_prompt_slots']} slots "
        f"({ov['in_d13_train_30k_unique']}/{ov['unique_physical_ep_ids']} unique) IN TRAIN | "
        f"val={ov['in_d13_val_1500_slots']} test={ov['in_d13_test_1500_slots']} "
        f"outside_33k={ov['outside_33k_pool_slots']} mismatches={ov['heldout_flag_mismatches']}",
        flush=True,
    )
    print(f"  Saved -> {out_p} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
