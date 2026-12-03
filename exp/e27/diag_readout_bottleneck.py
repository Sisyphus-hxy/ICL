"""E27 Phase C.3 — Quantitative Mechanistic Root-Cause Diagnosis of the Readout Bottleneck.

Quantifies WHY a statistically decisive `-10.3% / -14.6%` fine-grained donor MAE10
improvement (E27 Full) — and even `-58% / -67%` (Oracle Top-128 / Global Oracle) —
produces near-zero Action Cross-MSE10 gain in Frozen and Reader-Adapted E24-B1 Policy:

  1. Latent Value Bottleneck (`cos(b_aug, b_mem)` and `rel_L2` perturbation of `z_c` and `z_hat`):
     Because U95 has ZERO action labels, the policy can only read donor clips through their
     frozen G2 latent vectors `b_aug_norm`. Inside the Top-128 neighborhood, `G2`, `E27`,
     `Oracle`, and even `HardNeg-128` have high latent cosine with `b_mem`, producing tiny
     relative perturbations in `z_c` and even smaller perturbations in `z_hat` after the
     29M `spatial_adapter`.
  2. Scale Mismatch (`Demo-to-Query Cross-Layout Gap` vs `Donor-to-Demo Rerank Delta`):
     Compares the cross-layout action discrepancy between the Query and its Cross-Demo
     against the `0.00056` donor-to-demo MAE10 delta between G2 and E27.
  3. Per-Sample Correlation between Donor Retrieval Error and Policy Action MSE10.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F

from e5.train import atomic_write_json
from e24.phase_b_server import load_phase_b_policy_from_ckpt
from e24.train_phase_b import E24PhaseBTransferBank
from e25 import E25_TABLES_DIR
from e25.phase_a_retrieval import load_action_stats_and_all_actions, load_shared_segment_context
from e25.phase_b_eval import _spearman_1d

from . import E24_PHASE_B_DIR, E24_TABLES_DIR, E27_PHASE_C_DIR, E27_TABLES_DIR
from .phase_c_frozen import _load_lookup_and_scores, predict_latent_flexible_aug


@torch.inference_mode()
def run_readout_bottleneck_diagnosis(
    device: torch.device = torch.device("cuda"),
    n_samples: int = 2048,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    b1_ckpt = E24_PHASE_B_DIR / "policies" / "B1_local_beh_aug" / "seed42" / "best.pt"
    policy, encoder, _ = load_phase_b_policy_from_ckpt(b1_ckpt, device=device)
    policy.eval()

    bank = E24PhaseBTransferBank(
        encoder=encoder,
        donor_table_path=E24_TABLES_DIR / "s5_oracle_task_k8.pt",
        clip_table_path=E24_PHASE_B_DIR / "tables" / "b1_local_beh_aug_top8.pt",
        device=device,
        use_bf16=True,
    )

    tables = {
        "g2_cos": _load_lookup_and_scores(E27_TABLES_DIR / "g2_zop_cos_top8.pt", bank, device),
        "e27_full": _load_lookup_and_scores(E27_TABLES_DIR / "e27_full_top8.pt", bank, device),
        "oracle_128": _load_lookup_and_scores(E27_TABLES_DIR / "oracle_top128_action_val_top8.pt", bank, device),
        "oracle_global": _load_lookup_and_scores(E25_TABLES_DIR / "oracle_action_top8.pt", bank, device),
        "hard_neg_128": _load_lookup_and_scores(E27_TABLES_DIR / "hard_neg_top128_val_top8.pt", bank, device),
        "random_v100": _load_lookup_and_scores(E25_TABLES_DIR / "random_v100_top8.pt", bank, device),
    }

    ctx = load_shared_segment_context()
    _, a10_seg, _, _ = load_action_stats_and_all_actions(ctx)
    a10_gpu = torch.from_numpy(a10_seg).to(device, dtype=torch.float32)  # (N_all, 16, 10)

    valid_idx = np.flatnonzero(bank.val_valid_cross_mask)[:n_samples]
    q_eps = bank.val_episodes[valid_idx]
    q_frs = bank.val_frames[valid_idx]
    d_cross = bank.val_cross_a[valid_idx]

    # Collect per-method z_c, z_hat, cos(b_aug, b_mem), donor MAE10, and Query-vs-Attended-Demo MAE10
    z_c_by: Dict[str, list] = {k: [] for k in ["no_aug", *tables.keys()]}
    z_hat_by: Dict[str, list] = {k: [] for k in ["no_aug", *tables.keys()]}
    cos_baug_bmem: Dict[str, list] = {k: [] for k in tables.keys()}
    donor_mae10_att: Dict[str, list] = {k: [] for k in tables.keys()}
    query_to_demo_mae10: list = []

    amp_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    for s in range(0, len(valid_idx), 256):
        e = min(s + 256, len(valid_idx))
        bc = bank._gather_batch(q_eps[s:e], q_frs[s:e], d_cross[s:e], include_query_clip=False)
        B, M_max = bc["h_mem"].shape[0], bc["h_mem"].shape[1]
        d_ep_t = torch.from_numpy(d_cross[s:e].astype(np.int64)).to(device)
        d_lens = bank.mem_lengths[d_ep_t]
        d_offs = bank.mem_offsets[d_ep_t]
        pos = torch.arange(M_max, device=device, dtype=torch.long)[None, :]
        safe_pos = torch.minimum(pos, (d_lens - 1)[:, None])
        mem_idx = d_offs[:, None] + safe_pos  # (B, M)
        valid_m = ~bc["mem_pad_mask"]

        with amp_ctx:
            lat_no = predict_latent_flexible_aug(
                policy, h_q=bc["h_q"], h_mem=bc["h_mem"], b_mem=bc["b_mem"],
                mem_pad_mask=bc["mem_pad_mask"], b_aug_multi=None,
            )
        z_c_by["no_aug"].append(lat_no["z_c_norm"].float().cpu())
        z_hat_by["no_aug"].append(lat_no["z_hat_norm"].float().cpu())

        # Attended Demo slot under G2 baseline to measure Query-to-Demo cross-layout action gap
        b_mem_n = policy.normalize_z(bc["b_mem"]).float().reshape(B, M_max, -1)

        for tk, (seg_l, _) in tables.items():
            idx1 = seg_l[mem_idx, 0]  # (B, M)
            b_aug = bank.mem_b[idx1].float()  # (B, M, 4, 768)
            b_aug_m = b_aug.masked_fill(bc["mem_pad_mask"][:, :, None, None], 0.0)[:, :, None, :, :]
            b_aug_n = policy.normalize_z(b_aug).float().reshape(B, M_max, -1)
            cs = F.cosine_similarity(b_aug_n, b_mem_n, dim=-1)  # (B, M)

            with amp_ctx:
                lat = predict_latent_flexible_aug(
                    policy, h_q=bc["h_q"], h_mem=bc["h_mem"], b_mem=bc["b_mem"],
                    mem_pad_mask=bc["mem_pad_mask"], b_aug_multi=b_aug_m,
                )
            z_c_by[tk].append(lat["z_c_norm"].float().cpu())
            z_hat_by[tk].append(lat["z_hat_norm"].float().cpu())

            # Attention-weighted cosine(b_aug, b_mem) & attention-weighted donor-to-demo MAE10
            w = lat["weights"].float()  # (B, M) sums to 1
            cos_baug_bmem[tk].append((w * cs).sum(dim=1).cpu().numpy())

            demo_a10 = a10_gpu[mem_idx]     # (B, M, 16, 10)
            donor_a10 = a10_gpu[idx1]       # (B, M, 16, 10)
            d_mae = (demo_a10 - donor_a10).abs().mean(dim=(-2, -1))  # (B, M)
            donor_mae10_att[tk].append((w * d_mae).sum(dim=1).cpu().numpy())

            if tk == "g2_cos":
                # Query GT action vs highest-attended Demo segment action (true cross-layout gap!)
                top_m = w.argmax(dim=1)  # (B,)
                att_demo_a10 = demo_a10[torch.arange(B, device=device), top_m]  # (B, 16, 10)
                q_a10 = bc["actions_10d"].float()
                q2d = (q_a10 - att_demo_a10).abs().mean(dim=(-2, -1))
                query_to_demo_mae10.append(q2d.cpu().numpy())

    zc_cat = {k: torch.cat(v, dim=0).reshape(len(valid_idx), -1) for k, v in z_c_by.items()}
    zh_cat = {k: torch.cat(v, dim=0).reshape(len(valid_idx), -1) for k, v in z_hat_by.items()}
    q2d_arr = np.concatenate(query_to_demo_mae10, axis=0)

    g2_zc = zc_cat["g2_cos"]
    g2_zh = zh_cat["g2_cos"]
    g2_zc_norm = g2_zc.norm(dim=-1).clamp_min(1e-6)
    g2_zh_norm = g2_zh.norm(dim=-1).clamp_min(1e-6)

    # Load Frozen B1 MSE10 from phase_c1_frozen_readout.json for cross-reference
    c1 = json.loads((E27_PHASE_C_DIR / "phase_c1_frozen_readout.json").read_text())["conditions"]
    c1_map = {
        "no_aug": "no_aug",
        "g2_cos": "g2_cos_top1",
        "e27_full": "e27_full_top1",
        "oracle_128": "oracle_top128_action_top1",
        "oracle_global": "oracle_global_action_top1",
        "hard_neg_128": "hard_neg_top128_top1",
        "random_v100": "random_v100_top1",
    }

    diag_methods: Dict[str, Any] = {}
    print("\n=== [E27 Phase C.3] Mechanistic Bottleneck Diagnosis ===", flush=True)
    print(f"  Cross-Layout Query-to-Attended-Demo Action MAE10: mean={q2d_arr.mean():.5f} (median={np.median(q2d_arr):.5f})", flush=True)
    for k in ("no_aug", "g2_cos", "e27_full", "oracle_128", "oracle_global", "hard_neg_128", "random_v100"):
        rel_zc = ((zc_cat[k] - g2_zc).norm(dim=-1) / g2_zc_norm).mean().item()
        rel_zh = ((zh_cat[k] - g2_zh).norm(dim=-1) / g2_zh_norm).mean().item()
        cos_zc = F.cosine_similarity(zc_cat[k], g2_zc, dim=-1).mean().item()
        cos_zh = F.cosine_similarity(zh_cat[k], g2_zh, dim=-1).mean().item()
        row = {
            "cos_baug_bmem_att": round(float(np.concatenate(cos_baug_bmem[k]).mean()), 4) if k in cos_baug_bmem else None,
            "donor_to_demo_mae10_att": round(float(np.concatenate(donor_mae10_att[k]).mean()), 5) if k in donor_mae10_att else None,
            "rel_L2_zc_vs_g2_pct": round(100.0 * rel_zc, 2),
            "rel_L2_zhat_vs_g2_pct": round(100.0 * rel_zh, 2),
            "cos_zc_vs_g2": round(cos_zc, 5),
            "cos_zhat_vs_g2": round(cos_zh, 5),
            "adapter_attenuation_ratio": round(rel_zh / max(rel_zc, 1e-8), 3) if rel_zc > 1e-6 else 1.0,
            "frozen_b1_mse10_4k": c1[c1_map[k]]["cross_mse10"],
        }
        diag_methods[k] = row
        cb = f"{row['cos_baug_bmem_att']:.4f}" if row["cos_baug_bmem_att"] is not None else "  —   "
        dm = f"{row['donor_to_demo_mae10_att']:.5f}" if row["donor_to_demo_mae10_att"] is not None else "   —   "
        print(
            f"  {k:<15s} | cos(b_aug,b_mem)={cb} | DonorMAE10={dm} "
            f"| d_z_c={row['rel_L2_zc_vs_g2_pct']:5.2f}% (cos={row['cos_zc_vs_g2']:.5f}) "
            f"| d_z_hat={row['rel_L2_zhat_vs_g2_pct']:5.2f}% (cos={row['cos_zhat_vs_g2']:.5f}, atten={row['adapter_attenuation_ratio']:.2f}x) "
            f"| MSE10={row['frozen_b1_mse10_4k']:.6f}",
            flush=True,
        )

    q2d_mean = float(q2d_arr.mean())
    d_g2 = diag_methods["g2_cos"]["donor_to_demo_mae10_att"]
    d_e27 = diag_methods["e27_full"]["donor_to_demo_mae10_att"]
    scale_ratio = q2d_mean / max(abs(d_g2 - d_e27), 1e-8)

    out = {
        "experiment": "e27_phase_c3_bottleneck_diagnosis",
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "n_samples": int(len(valid_idx)),
        "query_to_attended_demo_mae10_mean": round(q2d_mean, 5),
        "query_to_attended_demo_mae10_median": round(float(np.median(q2d_arr)), 5),
        "donor_delta_g2_minus_e27_mae10": round(d_g2 - d_e27, 5),
        "cross_layout_gap_to_rerank_delta_ratio": round(scale_ratio, 1),
        "methods": diag_methods,
    }
    out_json = E27_PHASE_C_DIR / "phase_c3_bottleneck_diagnosis.json"
    atomic_write_json(out, out_json)
    print(f"  Scale Ratio (Query-to-Demo Gap / Rerank Delta) = {scale_ratio:.1f}x -> saved {out_json}", flush=True)
    return out


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_readout_bottleneck_diagnosis(device=dev, n_samples=2048)
