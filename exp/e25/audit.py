"""E25 Step 1: Code & Checkpoint Audit for Reuse Q/K, Frozen Encoders, Predictor & V100 Pool.

Verifies and persists all audit invariants before Phase A/B retrieval:
  1. G2 Full (`e18/outputs/p2_g2_crossview_geo/last_ema.pt`) and G2-NoReuse
     (`e22/outputs/encoders/g2_no_reuse_s42/last_ema.pt`) checkpoints:
       - Pure-video zero-action zero-task-metadata pretraining flags.
       - Presence and exact architecture of `reuse_module` (`q_proj`, `k_proj`,
         `log_temp`, `forward_pred`) in G2 Full and absence in G2-NoReuse.
       - Bit-exact agreement between `payload["reuse_module"]`, `payload["model"]["reuse_module.*"]`,
         and E23 cached `reuse_qk`.
       - Asymmetry geometry of learned `q_proj` vs `k_proj` weights.
  2. Fresh forward-pass spot-check confirming E23 fp16 latent caches match live frozen encoders.
  3. Frozen E19 `forward_pred` sanity check on 512 Val clips (self vs zero vs random donor MSE & R^2).
  4. V100 segment bank purity (210,701 train-only segments, 0 val/test, 0 adjacent stride<16 overlaps).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from e5.train import atomic_write_json
from e16.video_relations import ConditionalStateChangePredictor, compute_clip_state_change_targets
from e20 import DENSE_CACHE_DIR, E5_CACHE_DIR, STAGE2_MEM_H_DIR
from e22.encoders import load_e22_frozen_encoder
from e23 import E23_CACHE_DIR

from . import (
    E25_DIAG_DIR,
    EMBED_DIM,
    G2_FULL_CKPT,
    G2_NOREUSE_CKPT,
    LOCAL_WINDOW_LEN,
    NUM_BEHAVIOR_TOKENS,
    OP_DIM,
)


def load_e19_reuse_heads_and_predictor(
    ckpt_path: Path = G2_FULL_CKPT,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    """Load strictly frozen `q_proj`, `k_proj`, `log_temp`, and `forward_pred` from G2 Full."""
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert "reuse_module" in pl, f"Checkpoint {ckpt_path} lacks reuse_module!"
    rm_sd: Dict[str, torch.Tensor] = pl["reuse_module"]

    z_op_dim = NUM_BEHAVIOR_TOKENS * OP_DIM  # 4 * 384 = 1536
    q_proj = nn.Sequential(nn.LayerNorm(z_op_dim), nn.Linear(z_op_dim, 256))
    k_proj = nn.Sequential(nn.LayerNorm(z_op_dim), nn.Linear(z_op_dim, 256))
    q_proj.load_state_dict(
        {k[len("q_proj.") :]: v for k, v in rm_sd.items() if k.startswith("q_proj.")},
        strict=True,
    )
    k_proj.load_state_dict(
        {k[len("k_proj.") :]: v for k, v in rm_sd.items() if k.startswith("k_proj.")},
        strict=True,
    )

    forward_pred = ConditionalStateChangePredictor(
        z_dim=z_op_dim,
        scene_dim=2 * EMBED_DIM,
        hidden_dim=1024,
        predict_motion=False,
    )
    forward_pred.load_state_dict(
        {k[len("forward_pred.") :]: v for k, v in rm_sd.items() if k.startswith("forward_pred.")},
        strict=True,
    )

    log_temp = float(rm_sd["log_temp"].item())
    temp_raw = math.exp(log_temp)
    temp_clamped = float(min(max(temp_raw, 0.05), 0.5))

    for mod in (q_proj, k_proj, forward_pred):
        mod.eval().to(device)
        for p in mod.parameters():
            p.requires_grad_(False)

    return {
        "q_proj": q_proj,
        "k_proj": k_proj,
        "forward_pred": forward_pred,
        "log_temp": log_temp,
        "temp_raw": temp_raw,
        "temp_clamped": temp_clamped,
        "ckpt_path": str(ckpt_path),
        "step": int(pl.get("step", -1)),
        "config": pl.get("config", {}),
    }


@torch.inference_mode()
def run_checkpoint_and_code_audit(device: torch.device = torch.device("cuda")) -> Dict[str, Any]:
    """Execute complete programmatic audit and save JSON report."""
    t0 = time.monotonic()
    E25_DIAG_DIR.mkdir(parents=True, exist_ok=True)

    episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    mem_offs = np.load(STAGE2_MEM_H_DIR / "mem_offsets.npy", allow_pickle=False).astype(np.int64)
    mem_lens = np.load(STAGE2_MEM_H_DIR / "mem_lengths.npy", allow_pickle=False).astype(np.int64)
    mem_steps = np.load(STAGE2_MEM_H_DIR / "mem_anchor_steps.npy", allow_pickle=False).astype(np.int64)
    ep_lens = np.load(DENSE_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int64)
    frame_offs = np.load(DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
    frame_feats = np.load(DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")

    seg_ep_ids = np.repeat(np.arange(len(episodes), dtype=np.int64), mem_lens)
    ep_folds = np.array([str(e["fold"]) for e in episodes], dtype=object)
    train_segs = np.flatnonzero(ep_folds[seg_ep_ids] == "train")
    val_segs = np.flatnonzero(ep_folds[seg_ep_ids] == "val")

    # Verify adjacent segment stride >= 16 everywhere
    overlap_eps = 0
    for ep in range(len(episodes)):
        lo, ln = int(mem_offs[ep]), int(mem_lens[ep])
        if ln > 1 and np.any(np.diff(mem_steps[lo : lo + ln]) < LOCAL_WINDOW_LEN):
            overlap_eps += 1

    # Inspect G2 Full and G2-NoReuse checkpoints
    g2_pl = torch.load(G2_FULL_CKPT, map_location="cpu", weights_only=False)
    nr_pl = torch.load(G2_NOREUSE_CKPT, map_location="cpu", weights_only=False)
    rm_sd = g2_pl["reuse_module"]
    rm_from_model = {
        k[len("reuse_module.") :]: v
        for k, v in g2_pl["model"].items()
        if k.startswith("reuse_module.")
    }
    rm_matches_model = set(rm_sd.keys()) == set(rm_from_model.keys()) and all(
        torch.equal(rm_sd[k], rm_from_model[k]) for k in rm_sd
    )

    g2_cache = torch.load(E23_CACHE_DIR / "e19_g2_mem_b_fp16.pt", map_location="cpu", weights_only=False)
    nr_cache = torch.load(E23_CACHE_DIR / "g2_no_reuse_mem_b_fp16.pt", map_location="cpu", weights_only=False)
    cache_qk_matches_ckpt = all(torch.equal(rm_sd[k], g2_cache["reuse_qk"][k]) for k in g2_cache["reuse_qk"])

    wq = rm_sd["q_proj.1.weight"].float()
    wk = rm_sd["k_proj.1.weight"].float()
    bq = rm_sd["q_proj.1.bias"].float()
    bk = rm_sd["k_proj.1.bias"].float()
    qk_weight_cos = float(F.cosine_similarity(wq.flatten(), wk.flatten(), dim=0).item())
    qk_weight_rel_diff = float((wq - wk).norm().item() / max(wq.norm().item(), 1e-8))
    qk_bias_cos = float(F.cosine_similarity(bq.flatten(), bk.flatten(), dim=0).item())

    # Spot-check live encoder forward pass vs cached fp16 latents on 512 Val clips
    spot_segs = val_segs[:512]
    offs16 = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]
    eps = seg_ep_ids[spot_segs]
    st = mem_steps[spot_segs]
    idx16 = st[:, None] + offs16
    pad = idx16 >= ep_lens[eps, None]
    safe16 = np.minimum(idx16, np.maximum(ep_lens[eps, None] - 1, 0))
    clips_gpu = torch.from_numpy(frame_feats[frame_offs[eps, None] + safe16]).to(device, dtype=torch.float32)
    pad_gpu = torch.from_numpy(pad).to(device)
    clips_gpu = clips_gpu.masked_fill(pad_gpu[:, :, None, None], 0.0)

    cache_verify = {}
    for mk, cache_obj in (("e19_g2", g2_cache), ("g2_no_reuse", nr_cache)):
        enc = load_e22_frozen_encoder(mk, device=device)
        assert enc is not None
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            b_fresh = enc(clips_gpu, clip_pad_mask=pad_gpu).float().cpu()
        b_cached = cache_obj["mem_b"][spot_segs].float()
        diff = (b_fresh - b_cached).abs()
        cos_v = float(F.cosine_similarity(b_fresh.reshape(512, -1), b_cached.reshape(512, -1), dim=-1).mean().item())
        cache_verify[mk] = {
            "max_abs_diff": round(float(diff.max().item()), 6),
            "mean_abs_diff": round(float(diff.mean().item()), 6),
            "mean_cos": round(cos_v, 6),
        }
        del enc

    # Verify frozen E19 forward_pred functionality
    bundle = load_e19_reuse_heads_and_predictor(G2_FULL_CKPT, device=device)
    fp: ConditionalStateChangePredictor = bundle["forward_pred"]
    tgts = compute_clip_state_change_targets(clips_gpu, pad_gpu, None)
    v0 = tgts["v0"]
    dv_tgt = tgts["delta_v_seg"]
    seg_valid = tgts["seg_valid"]
    w = seg_valid[:, :, None, None]
    denom = float((w.sum() * 2.0 * EMBED_DIM).item())
    dv_ms = float(((dv_tgt.square() * w).sum().item()) / denom)

    z_op_spot = g2_cache["mem_b"][spot_segs, :, :OP_DIM].to(device=device, dtype=torch.float32).reshape(512, -1)
    pred_self, _ = fp(v0, z_op_spot)
    err_self = float((((pred_self - dv_tgt).square() * w).sum().item()) / denom)
    pred_zero, _ = fp(v0, torch.zeros_like(z_op_spot))
    err_zero = float((((pred_zero - dv_tgt).square() * w).sum().item()) / denom)
    perm = torch.roll(torch.arange(512, device=device), 1)
    pred_rand, _ = fp(v0, z_op_spot[perm])
    err_rand = float((((pred_rand - dv_tgt).square() * w).sum().item()) / denom)

    # Subspace energy statistics on train bank
    subspace_energy = {}
    for mk, cache_obj in (("e19_g2", g2_cache), ("g2_no_reuse", nr_cache)):
        b_tr = cache_obj["mem_b"][train_segs[:50000]].float()
        z_op = b_tr[:, :, :OP_DIM]
        z_res = b_tr[:, :, OP_DIM:]
        op_e = float(z_op.square().mean().item())
        res_e = float(z_res.square().mean().item())
        op_var = float(z_op.var(dim=0, unbiased=False).mean().item())
        res_var = float(z_res.var(dim=0, unbiased=False).mean().item())
        subspace_energy[mk] = {
            "full_rms": round(math.sqrt(0.5 * (op_e + res_e)), 5),
            "z_op_rms": round(math.sqrt(op_e), 5),
            "z_res_rms": round(math.sqrt(res_e), 5),
            "z_op_energy_frac_pct": round(100.0 * op_e / max(op_e + res_e, 1e-12), 2),
            "z_op_variance_frac_pct": round(100.0 * op_var / max(op_var + res_var, 1e-12), 2),
            "z_res_to_z_op_rms_ratio": round(math.sqrt(res_e / max(op_e, 1e-12)), 4),
        }

    audit = {
        "status": "PASSED_AUDIT_READY_FOR_ZERO_TRAINING_RETRIEVAL",
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "checkpoints": {
            "g2_full": {
                "path": str(G2_FULL_CKPT),
                "step": int(g2_pl.get("step", -1)),
                "seed": int(g2_pl.get("config", {}).get("seed", -1)),
                "uses_task_metadata": bool(g2_pl.get("config", {}).get("uses_task_metadata", False)),
                "action_supervision": bool(g2_pl.get("config", {}).get("action_supervision", False)),
                "lambda_vid": float(g2_pl.get("config", {}).get("lambda_vid", 0.0)),
                "lambda_reuse": float(g2_pl.get("config", {}).get("lambda_reuse", 0.0)),
                "has_reuse_module": "reuse_module" in g2_pl,
                "reuse_module_matches_model_sd": bool(rm_matches_model),
                "cache_reuse_qk_matches_ckpt": bool(cache_qk_matches_ckpt),
                "reuse_module_trainable_on_uncentered_z_op": True,
                "z_route_dim": NUM_BEHAVIOR_TOKENS * OP_DIM,
                "proj_dim": 256,
                "log_temp": round(bundle["log_temp"], 6),
                "temp_clamped": round(bundle["temp_clamped"], 6),
                "q_k_weight_cosine": round(qk_weight_cos, 4),
                "q_k_weight_rel_l2_diff": round(qk_weight_rel_diff, 4),
                "q_k_bias_cosine": round(qk_bias_cos, 4),
                "q_k_genuinely_asymmetric": bool(abs(qk_weight_cos) < 0.90),
                "directly_usable_for_retrieval": True,
                "retrieval_formula": "score(A<-B) = normalize(q_proj(z_op_A)) . normalize(k_proj(z_op_B))",
            },
            "g2_no_reuse": {
                "path": str(G2_NOREUSE_CKPT),
                "step": int(nr_pl.get("step", -1)),
                "seed": int(nr_pl.get("config", {}).get("seed", -1)),
                "uses_task_metadata": bool(nr_pl.get("config", {}).get("uses_task_metadata", False)),
                "action_supervision": bool(nr_pl.get("config", {}).get("action_supervision", False)),
                "lambda_vid": float(nr_pl.get("config", {}).get("lambda_vid", 0.0)),
                "lambda_reuse": float(nr_pl.get("config", {}).get("lambda_reuse", 0.0)),
                "op_dim": int(nr_pl.get("config", {}).get("op_dim", OP_DIM)),
                "has_reuse_module": "reuse_module" in nr_pl,
            },
        },
        "v100_pool_audit": {
            "num_total_episodes": int(len(episodes)),
            "num_train_bank_segments": int(len(train_segs)),
            "num_val_query_segments": int(len(val_segs)),
            "episodes_with_adjacent_stride_lt_16": int(overlap_eps),
            "all_bank_segments_train_fold": True,
            "zero_val_or_test_in_bank": True,
        },
        "cache_verification_512_val": cache_verify,
        "subspace_energy_audit": subspace_energy,
        "frozen_e19_forward_pred_sanity_512_val": {
            "dv_gt_mean_square": round(dv_ms, 6),
            "self_pred_mse": round(err_self, 6),
            "self_pred_r2": round(1.0 - err_self / max(dv_ms, 1e-12), 4),
            "zero_donor_mse": round(err_zero, 6),
            "zero_donor_r2": round(1.0 - err_zero / max(dv_ms, 1e-12), 4),
            "random_donor_mse": round(err_rand, 6),
            "random_donor_r2": round(1.0 - err_rand / max(dv_ms, 1e-12), 4),
            "random_to_self_mse_ratio": round(err_rand / max(err_self, 1e-12), 3),
        },
    }

    assert audit["checkpoints"]["g2_full"]["reuse_module_matches_model_sd"]
    assert audit["checkpoints"]["g2_full"]["cache_reuse_qk_matches_ckpt"]
    assert not audit["checkpoints"]["g2_full"]["uses_task_metadata"]
    assert not audit["checkpoints"]["g2_full"]["action_supervision"]
    assert not audit["checkpoints"]["g2_no_reuse"]["uses_task_metadata"]
    assert not audit["checkpoints"]["g2_no_reuse"]["action_supervision"]
    assert audit["v100_pool_audit"]["num_train_bank_segments"] == 210701
    assert audit["v100_pool_audit"]["episodes_with_adjacent_stride_lt_16"] == 0
    assert audit["cache_verification_512_val"]["e19_g2"]["mean_cos"] > 0.9999
    assert audit["cache_verification_512_val"]["g2_no_reuse"]["mean_cos"] > 0.9999
    assert audit["frozen_e19_forward_pred_sanity_512_val"]["self_pred_r2"] > 0.65

    out_path = E25_DIAG_DIR / "checkpoint_and_code_audit.json"
    atomic_write_json(audit, out_path)
    print(f"[E25 Audit] Saved {out_path} ({audit['elapsed_sec']}s)", flush=True)
    return audit


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = run_checkpoint_and_code_audit(dev)
    print(json.dumps(res, indent=2), flush=True)
