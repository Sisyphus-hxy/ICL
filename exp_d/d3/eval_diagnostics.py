#!/usr/bin/env python3
"""D3 Core Mechanism Diagnostics (Section 4):
  1. Cross-Position Behavior Retrieval (different spatial grid positions)
  2. Same-Background, Different-Stage Discriminability
  3. Cross-Scene Discrete Prototype Sharing (`z_proto` FSQ)
  4. Continuous Geometry Residual (`z_geom`) Retention vs `z_proto`
  5. ReferenceReader Attention Mass on Top-8 Active Cells vs 24 Background Cells
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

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
from exp_d.d2 import D2_POLICY_DIR, D2_PRETRAIN_DIR
from exp_d.d2.downstream_bank import D2FrozenChunkS5Bank
from exp_d.d2.eval_cl import load_frozen_d2_encoder
from exp_d.d2.eval_repr import extract_chain_val_kinematics
from exp_d.d2.policy import load_d2_policy_from_ckpt

from exp_d.d3 import (
    BG_SALIENCY_FLOOR,
    CHUNK_FRAMES_S4,
    D2_E38B_PRETRAIN_DIR,
    D3_DIAG_DIR,
    DEFAULT_SEED,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    FSQ_LEVELS,
    TEMPORAL_STRIDE_S4,
    TOP_K_ACTIVE_CELLS,
    VARIANT_SPECS,
    ensure_dirs,
    variant_policy_dir,
    variant_pretrain_dir,
)
from exp_d.d3.model import (
    compute_self_supervised_saliency,
    detrend_2d_spatial_position,
    load_frozen_d3_encoder,
)


@torch.inference_mode()
def run_encoder_mechanism_diagnostics(
    arm: str,
    *,
    seed: int = DEFAULT_SEED,
    device: torch.device,
) -> Dict[str, Any]:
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

    if arm == "d2_e38b":
        enc = load_frozen_d2_encoder(D2_E38B_PRETRAIN_DIR / "encoder_ema.pt", device=device)
        is_d3 = False
        # Also load D2 stage1 anchor for ground-truth saliency comparison
        anchor_enc = load_frozen_d2_encoder(
            D2_E38B_PRETRAIN_DIR.parent.parent / "stage1_shared" / f"seed{seed}" / "encoder_ema.pt",
            device=device,
        )
    else:
        enc, _ = load_frozen_d3_encoder(variant_pretrain_dir(arm, seed) / "encoder_ema.pt", device=device)
        is_d3 = True
        anchor_enc = None

    N = len(kin["ep_arr"])
    ep_t = torch.from_numpy(kin["ep_arr"].astype(np.int64)).to(device)
    fr_t = torch.from_numpy(kin["fr_arr"].astype(np.int64)).to(device)
    offs_map = torch.empty((max(int(kin["ep_arr"].max()) + 1, 1),), dtype=torch.long, device=device)
    lens_map = torch.empty_like(offs_map)
    for e in np.unique(kin["ep_arr"]).tolist():
        o, ln = loc_gid[ep_base + int(e)]
        offs_map[int(e)] = o
        lens_map[int(e)] = ln

    step_c = torch.arange(CHUNK_FRAMES_S4, device=device, dtype=torch.long)[None, :]
    z_op_l, z_proto_l, z_geom_l, top_idx_l, code_l = [], [], [], [], []
    for s in range(0, N, 128):
        e = min(s + 128, N)
        eb = ep_t[s:e]
        k0 = fr_t[s:e] // TEMPORAL_STRIDE_S4
        kc = torch.minimum(k0[:, None] + step_c, (lens_map[eb] - 1)[:, None])
        kf = torch.minimum(k0[:, None] + CHUNK_FRAMES_S4 + step_c, (lens_map[eb] - 1)[:, None])
        cc = s4_feats[offs_map[eb][:, None] + kc].float()
        cf = s4_feats[offs_map[eb][:, None] + kf].float()

        if is_d3:
            res = enc.forward_chunks(cc, cf)
            z_op_l.append(res["z_op"].cpu())
            if res["z_proto"] is not None:
                z_proto_l.append(res["z_proto"].cpu())
            if res["z_geom"] is not None:
                z_geom_l.append(res["z_geom"].cpu())
            if res["code_idx"] is not None:
                code_l.append(res["code_idx"].cpu())
            if res["top_idx"] is not None:
                top_idx_l.append(res["top_idx"].cpu())
            else:
                tgt_proxy = (cf - cc).norm(dim=-1).mean(dim=1).reshape(e - s, 32)
                _, ti = torch.topk(tgt_proxy, k=TOP_K_ACTIVE_CELLS, dim=-1)
                top_idx_l.append(ti.cpu())
        else:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                b = enc(cc).float()
            z_op_l.append(b[:, :, 384:].cpu())
            tgt_proxy = (cf - cc).norm(dim=-1).mean(dim=1).reshape(e - s, 32)
            _, ti = torch.topk(tgt_proxy, k=TOP_K_ACTIVE_CELLS, dim=-1)
            top_idx_l.append(ti.cpu())

    Z_op = torch.cat(z_op_l, dim=0).to(device)  # (N, 32, 384)
    top_idx = torch.cat(top_idx_l, dim=0).to(device)  # (N, 8)
    stage_t = torch.from_numpy(kin["manip_stage"]).to(device)
    grip_t = torch.from_numpy(kin["grip_bin"]).to(device)
    act_n = F.normalize(torch.from_numpy(kin["a7_seq"].reshape(N, -1)).to(device=device, dtype=torch.float32), dim=-1)
    layout_t = torch.from_numpy(kin["layout_arr"]).to(device)

    # 1. Cross-Position Behavior Retrieval (using Top-1 active cell per clip, detrended 2D pos, different cell_id)
    c1_idx = top_idx[:, 0]  # (N,)
    z_c1 = Z_op[torch.arange(N, device=device), c1_idx]
    z_c1_det = F.normalize(detrend_2d_spatial_position(z_c1, c1_idx % 16), dim=-1, eps=1e-6)
    cam_c1 = c1_idx // 16
    sp_c1 = c1_idx % 16

    rng = np.random.default_rng(123)
    q_idx = torch.from_numpy(rng.choice(N, size=min(1000, N), replace=False)).to(device)
    sim = z_c1_det[q_idx] @ z_c1_det.T
    # Strictly different episode, different layout, AND different 2D spatial position!
    cand = (
        (ep_t[q_idx, None] != ep_t[None, :])
        & (layout_t[q_idx, None] != layout_t[None, :])
        & (sp_c1[q_idx, None] != sp_c1[None, :])
        & (cam_c1[q_idx, None] == cam_c1[None, :])
    )
    acos = act_n[q_idx] @ act_n.T
    pos = cand & (stage_t[q_idx, None] == stage_t[None, :]) & (grip_t[q_idx, None] == grip_t[None, :]) & (acos > 0.5)
    sim_m = sim.masked_fill(~cand, -1e9)
    order = torch.argsort(sim_m, dim=-1, descending=True)
    ps = torch.gather(pos, 1, order).float()
    valid_q = ps.sum(dim=-1) > 0
    ps_v = ps[valid_q]
    x_pos_r1 = float(ps_v[:, 0].mean().item())
    x_pos_r5 = float((ps_v[:, :5].sum(dim=-1) > 0).float().mean().item())
    ranks = torch.arange(1, N + 1, device=device, dtype=torch.float32)[None, :]
    x_pos_map = float(((torch.cumsum(ps_v, dim=-1) / ranks * ps_v).sum(dim=-1) / ps_v.sum(dim=-1)).mean().item())

    # 2. Same-Background, Different-Stage Discriminability (within same episode, same vs diff stage cosine)
    z_clip_n = F.normalize(Z_op.reshape(N, -1), dim=-1, eps=1e-6)
    same_ep = ep_t[q_idx, None] == ep_t[None, :]
    same_st = same_ep & (stage_t[q_idx, None] == stage_t[None, :]) & (q_idx[:, None] != torch.arange(N, device=device)[None, :])
    diff_st = same_ep & (stage_t[q_idx, None] != stage_t[None, :])
    sim_full = z_clip_n[q_idx] @ z_clip_n.T
    cos_same_st = float(sim_full[same_st].mean().item()) if same_st.any() else 0.0
    cos_diff_st = float(sim_full[diff_st].mean().item()) if diff_st.any() else 0.0

    out: Dict[str, Any] = {
        "arm": arm,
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

    # 3. Cross-Scene Discrete Prototype Sharing (if struct_code)
    if code_l:
        codes = torch.cat(code_l, dim=0).to(device)  # (N, 32)
        c1_codes = codes[torch.arange(N, device=device), c1_idx]
        # For pairs in different layouts with same stage & high action cosine, how often do top-10 nearest z_proto share exact code?
        Z_proto = torch.cat(z_proto_l, dim=0).to(device)
        zp_c1 = F.normalize(detrend_2d_spatial_position(Z_proto[torch.arange(N, device=device), c1_idx], c1_idx % 16), dim=-1)
        sim_p = (zp_c1[q_idx] @ zp_c1.T).masked_fill(~cand, -1e9)
        top1_p = sim_p.argmax(dim=-1)
        exact_code_match_at_top1 = float((c1_codes[q_idx] == c1_codes[top1_p]).float().mean().item())
        out["cross_scene_proto_sharing"] = {
            "top1_exact_fsq_code_match_rate": round(exact_code_match_at_top1, 4),
        }

    return out


@torch.inference_mode()
def run_reader_attention_diagnostic(
    arm: str,
    benchmark: str = "combination",
    seed: int = DEFAULT_SEED,
    device: torch.device = torch.device("cuda:0"),
) -> Dict[str, Any]:
    """Check ReferenceReader attention mass on Top-8 active cells vs 24 background cells."""
    if arm == "d2_e38b":
        chunk_cache = D2_E38B_PRETRAIN_DIR / "chunk_cache_32x768.pt"
        pol_ckpt = D2_POLICY_DIR / "dino32_e38b" / benchmark / f"seed{seed}" / "best.pt"
    else:
        chunk_cache = variant_pretrain_dir(arm, seed) / "chunk_cache_32x768.pt"
        pol_ckpt = variant_policy_dir(arm, benchmark, seed) / "best.pt"

    policy, _ = load_d2_policy_from_ckpt(pol_ckpt, device=device)
    bank = D2FrozenChunkS5Bank(benchmark=benchmark, chunk_cache_path=chunk_cache, device=device, seed=seed)

    active_attn_list: List[float] = []
    bg_attn_list: List[float] = []
    sink_list: List[float] = []

    for batch in bank.iter_val_batches("cross_a", batch_size=64, max_samples=256):
        obs_4x4 = batch["obs_4x4"]
        demo_768 = batch["precomputed_demo_768"]  # (B, M, 32, 768)
        chunk_pad = batch["chunk_pad_mask"]      # (B, M)
        B, M, S, _ = demo_768.shape

        _, h_q_reader = policy.encode_query(obs_4x4)
        m_d = policy.project_demo_tokens(demo_768, chunk_pad_mask=chunk_pad)  # (B, M, 32, 384)
        demo_tok_pad = chunk_pad[:, :, None].expand(B, M, S).reshape(B, M * S)
        _, attn_all = policy.reference_reader(
            m_d.reshape(B, M * S, -1),
            h_q_reader,
            demo_pad_mask=demo_tok_pad,
            need_weights=True,
            average_attn_weights=True,
        )
        # attn_all: (num_layers, B, num_query_tokens, M*32), excluding sinks
        w_tok = attn_all.mean(dim=(0, 2))  # (B, M*32)
        sink_mass = (1.0 - w_tok.sum(dim=-1)).clamp_min(0.0)
        w_cell = w_tok.reshape(B, M, S)
        valid_c = ~chunk_pad  # (B, M)
        # Identify Top-8 cells per chunk by z_op norm (or active saliency)
        zop_norm = demo_768[:, :, :, 384:].norm(dim=-1)  # (B, M, 32)
        _, top8 = torch.topk(zop_norm, k=8, dim=-1)
        is_top8 = torch.zeros_like(zop_norm, dtype=torch.bool).scatter_(-1, top8, True)

        w_valid = w_cell[valid_c]  # (N_valid_chunks, 32)
        t8_valid = is_top8[valid_c]
        act_mass = w_valid[t8_valid].reshape(-1, 8).sum(dim=-1).mean().item()
        bg_mass = w_valid[~t8_valid].reshape(-1, 24).sum(dim=-1).mean().item()
        active_attn_list.append(act_mass)
        bg_attn_list.append(bg_mass)
        sink_list.append(float(sink_mass.mean().item()))

    act_m = float(np.mean(active_attn_list))
    bg_m = float(np.mean(bg_attn_list))
    return {
        "arm": arm,
        "benchmark": benchmark,
        "active8_attn_per_chunk": round(act_m, 6),
        "bg24_attn_per_chunk": round(bg_m, 6),
        "active_to_bg_per_cell_ratio": round((act_m / 8.0) / max(bg_m / 24.0, 1e-9), 3),
        "sink_mass": round(float(np.mean(sink_list)), 4),
    }


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D3 Core Mechanism Diagnostics")
    p.add_argument("--arms", nargs="+", default=["d2_e38b", *VARIANT_SPECS.keys()])
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--include-reader", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    res: Dict[str, Any] = {"encoder_diagnostics": {}, "reader_diagnostics": {}}
    for arm in args.arms:
        res["encoder_diagnostics"][arm] = run_encoder_mechanism_diagnostics(arm, seed=args.seed, device=device)
        if args.include_reader:
            res["reader_diagnostics"][arm] = run_reader_attention_diagnostic(arm, "combination", args.seed, device)
    atomic_write_json(res, D3_DIAG_DIR / f"diagnostics_seed{args.seed}.json")
    print(json_pretty := __import__("json").dumps(res, indent=2))


if __name__ == "__main__":
    main()
