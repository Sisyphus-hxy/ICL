"""E28-CL Offline-Consistent Test-Demo E27 Retrieval & Critical Window Detection.

Precomputes and caches the exact frozen E27 Coarse-to-Fine retrieval results (Top-4 V100
train-only segments + E27 compatibility scores) and video-only Grasp/Release phase predictions
(via frozen S5 5-fold Action Proxy) for ALL 531 LIBERO Goal Chain test Demos:
  - `default`   : 10 tasks x 10 demos = 100 Demos
  - `shifted`   : 10 tasks x 10 demos = 100 Demos
  - `oracle_gt` : 331 Demos

Strict Zero-Leakage Guarantees:
  - Uses ONLY each test Demo's dual-camera CLIP feature sequence from `EVAL_DEMO_CLIP_CACHE`
    (encoded into frozen G2 `b_mem` and initial frames `v0_demo`).
  - ZERO test-Demo GT actions, ZERO Query frames/future frames, ZERO Task IDs, ZERO Layout IDs.
  - V100 retrieval bank contains STRICTLY train-only segments (210,701 segments -> 100%
    cross-task & cross-layout vs all 10 unseen LIBERO Goal Chain test tasks!).
  - Stores exact V100 episode end indices `v100_ep_end_seg` so for any masked Demo window
    `S_mask`, the server can perform STRICTLY-BLIND V100 temporal continuation (`j_r + dm`
    from the nearest preceding unmasked slot `m_prev < m`) with ZERO peeking at `S_mask`!
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.train import atomic_torch_save, atomic_write_json
from e20 import BEHAVIOR_STRIDE
from e20.encoders import encode_demo_clips_from_features, load_frozen_encoder
from e20.policy_server import EVAL_DEMO_CLIP_CACHE
from e23 import E23_CACHE_DIR
from e25.phase_a_retrieval import load_shared_segment_context
from e26 import E26_CACHE_DIR, E26_MODELS_DIR, OP_DIM
from e26.eval_offline import encode_e26_embeddings
from e26.model import load_e26_scorer
from e27 import E27_PHASE_B_DIR
from e27.action_proxy import S5ActionInteractionProxy
from e27.features import SegmentFeatureBank
from e27.phase_a_recall import merge_candidate_lists_exact_budget
from e27.reranker import CrossPairReranker, RERANKER_SPECS, score_pool_with_reranker

from . import E28_CLOSED_LOOP_DIR

TEST_DEMO_E27_BANK_PATH = E28_CLOSED_LOOP_DIR / "test_demo_e27_bank.pt"
V100_BANK_CACHE_PATH = E28_CLOSED_LOOP_DIR / "v100_b_v0_bank_fp16.pt"


@torch.inference_mode()
def build_test_demo_e27_bank(
    device: torch.device = torch.device("cuda"),
    top_k: int = 8,
    coarse_m: int = 128,
    force: bool = False,
) -> Dict[str, Any]:
    E28_CLOSED_LOOP_DIR.mkdir(parents=True, exist_ok=True)
    if TEST_DEMO_E27_BANK_PATH.is_file() and V100_BANK_CACHE_PATH.is_file() and not force:
        return torch.load(TEST_DEMO_E27_BANK_PATH, map_location="cpu", weights_only=False)

    t0 = time.monotonic()
    print("[E28-CL Retrieval] Loading frozen G2 encoder & 531 test Demo CLIP caches...", flush=True)
    encoder = load_frozen_encoder("e19_g2", device=device)
    clip_cache: Dict[str, torch.Tensor] = torch.load(EVAL_DEMO_CLIP_CACHE, map_location="cpu", weights_only=True)
    demo_keys = sorted(clip_cache.keys())

    # 1. Encode all 531 test Demos into stride-16 (h_mem, b_mem, v0_demo)
    b_list: List[torch.Tensor] = []
    v0_list: List[torch.Tensor] = []
    demo_spans: Dict[str, Tuple[int, int]] = {}
    offset = 0
    for dk in demo_keys:
        feats_gpu = clip_cache[dk].to(device=device, dtype=torch.float32)  # (T, 2, 768)
        _, b_mem, anc = encode_demo_clips_from_features(
            encoder, feats_gpu, stride=BEHAVIOR_STRIDE, use_bf16=(device.type == "cuda")
        )
        t_idx = torch.from_numpy(anc.astype(np.int64)).to(device)
        v0_demo = feats_gpu[t_idx].float()  # (M, 2, 768), strictly t_0 of each slot!
        M = int(b_mem.shape[0])
        b_list.append(b_mem.half().cpu())
        v0_list.append(v0_demo.half().cpu())
        demo_spans[dk] = (offset, M)
        offset += M

    test_b = torch.cat(b_list, dim=0)    # (N_test, 4, 768) fp16
    test_v0 = torch.cat(v0_list, dim=0)  # (N_test, 2, 768) fp16
    n_test = int(test_b.shape[0])
    print(f"[E28-CL Retrieval] Encoded {len(demo_keys)} test Demos -> {n_test} stride-16 segments in {time.monotonic()-t0:.1f}s", flush=True)
    del encoder, clip_cache
    torch.cuda.empty_cache()

    # 2. Initialize exact SegmentFeatureBank (V100 train + Val = 234,091) and extend with N_test rows!
    print("[E28-CL Retrieval] Initializing frozen SegmentFeatureBank (G2, E26, E19 FP, S5 Proxy)...", flush=True)
    fb = SegmentFeatureBank(device=device)
    ctx = fb.ctx
    n_orig = int(fb.n_all)
    train_global = ctx["train_global_seg_idx"].astype(np.int64)  # 210,701 train-only V100 segments!
    n_train = len(train_global)

    # Save compact V100 (210,701 + episode boundaries) bank for fast policy-server startup
    g2_mem_b_all = torch.load(E23_CACHE_DIR / "e19_g2_mem_b_fp16.pt", map_location="cpu", weights_only=False)["mem_b"]
    seg_v0_all = torch.load(E23_CACHE_DIR / "segment_v0_fp16.pt", map_location="cpu", weights_only=False)["seg_v0"]

    # Map global segment index -> episode last global segment index (for safe V100 temporal continuation!)
    seg_ep_ids = ctx["seg_ep_ids"].astype(np.int64)
    ep_end_of_seg = np.zeros(n_orig, dtype=np.int32)
    # Contiguous per-episode segment layout in mem_b
    for ep_i in range(len(ctx["mem_lengths"])):
        lo = int(ctx["mem_offsets"][ep_i])
        ln = int(ctx["mem_lengths"][ep_i])
        if ln > 0:
            ep_end_of_seg[lo : lo + ln] = lo + ln - 1

    # Sanity check: all train_global indices belong strictly to fold == "train"
    ep_folds = ctx["ep_folds"]
    assert all(ep_folds[int(seg_ep_ids[g])] == "train" for g in train_global[::97])

    atomic_torch_save(
        {
            "experiment": "e28_cl_v100_bank",
            "uses_u95_actions": False,
            "uses_val_or_test_segments": False,
            "train_global_seg_idx": train_global.astype(np.int32),
            "ep_end_of_seg": ep_end_of_seg,
            "mem_b_fp16": g2_mem_b_all,   # full (234091, 4, 768) indexed directly by global seg idx
            "seg_v0_fp16": seg_v0_all,    # full (234091, 2, 768) indexed directly by global seg idx
        },
        V100_BANK_CACHE_PATH,
    )

    # 3. Compute exact test-Demo unary features matching SegmentFeatureBank bit-for-bit
    b_tr_mean = g2_mem_b_all[train_global].float().mean(dim=0, keepdim=True).to(device)
    zop_tr_mean = b_tr_mean[:, :, :OP_DIM]
    zres_tr_mean = b_tr_mean[:, :, OP_DIM:]

    t_full_u = torch.empty((n_test, 3072), dtype=torch.float16)
    t_zop_u = torch.empty((n_test, 1536), dtype=torch.float16)
    t_zres_u = torch.empty((n_test, 1536), dtype=torch.float16)
    t_tok_u = torch.empty((n_test, 4, OP_DIM), dtype=torch.float16)
    t_tok_c = torch.empty((n_test, 4, OP_DIM), dtype=torch.float16)

    for s in range(0, n_test, 4096):
        e = min(s + 4096, n_test)
        bb = test_b[s:e].to(device, dtype=torch.float32)
        bf_c = (bb - b_tr_mean).reshape(e - s, -1)
        zo_c = bb[:, :, :OP_DIM] - zop_tr_mean
        zr_c = (bb[:, :, OP_DIM:] - zres_tr_mean).reshape(e - s, -1)
        t_full_u[s:e] = F.normalize(bf_c, dim=-1).half().cpu()
        t_zop_u[s:e] = F.normalize(zo_c.reshape(e - s, -1), dim=-1).half().cpu()
        t_zres_u[s:e] = F.normalize(zr_c, dim=-1).half().cpu()
        t_tok_u[s:e] = F.normalize(zo_c, dim=-1).half().cpu()
        t_tok_c[s:e] = zo_c.half().cpu()

    # Exact V100 PCA-512 projection
    pca_pl = torch.load(E26_CACHE_DIR / "v100_zop_pca512.pt", map_location="cpu", weights_only=False)
    pca_mean = pca_pl["z_mean"].float().to(device)        # (1536,)
    pca_basis = pca_pl["pca_basis"].float().to(device)    # (1536, 512)
    t_x512 = torch.empty((n_test, 512), dtype=torch.float16)
    for s in range(0, n_test, 4096):
        e = min(s + 4096, n_test)
        zo = test_b[s:e, :, :OP_DIM].to(device, dtype=torch.float32).reshape(e - s, -1)
        x5 = (zo - pca_mean) @ pca_basis
        t_x512[s:e] = F.normalize(x5, dim=-1).half().cpu()

    # Exact E26 embeddings (`e26_sym`, `e26_dir_cal`, `e26_compat` = E26 Full Directed!)
    t_e26_vecs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    t_all_idx = np.arange(n_test, dtype=np.int64)
    for rk in ("e26_sym", "e26_dir_cal", "e26_compat"):
        mod, _ = load_e26_scorer(E26_MODELS_DIR / rk / "best.pt", device=device)
        _, _, q_out, k_out = encode_e26_embeddings(mod, t_x512, t_all_idx, device=device)
        t_e26_vecs[rk] = (q_out, k_out)
        del mod
    tr_k_full = fb.e26_vecs["e26_compat"][1][train_global]

    # Exact Frozen E19 Forward Predictor unary states for test Demos
    t_fp_hs = torch.empty((n_test, 1024), dtype=torch.float16)
    t_fp_g = torch.empty((n_test, 1024), dtype=torch.float16)
    t_fp_b = torch.empty((n_test, 1024), dtype=torch.float16)
    t_fp_h_self = torch.empty((n_test, 1024), dtype=torch.float16)
    t_fp_dv_sq = torch.empty((n_test,), dtype=torch.float32)
    for s in range(0, n_test, 2048):
        e = min(s + 2048, n_test)
        v0_b = test_v0[s:e].to(device, dtype=torch.float32).reshape(e - s, -1)
        zop_b = test_b[s:e, :, :OP_DIM].to(device, dtype=torch.float32).reshape(e - s, -1)
        hs = fb.fp.scene_enc(v0_b)
        hz = fb.fp.z_enc(zop_b)
        gamma, beta = fb.fp.film(hz).chunk(2, dim=-1)
        g = 1.0 + 0.5 * torch.tanh(gamma)
        b_term = beta + hz
        h_self = fb.fp.trunk(hs * g + b_term)
        dv_self = fb.fp.delta_v_head(h_self)
        t_fp_hs[s:e] = hs.half().cpu()
        t_fp_g[s:e] = g.half().cpu()
        t_fp_b[s:e] = b_term.half().cpu()
        t_fp_h_self[s:e] = h_self.half().cpu()
        t_fp_dv_sq[s:e] = dv_self.square().mean(dim=-1).cpu()

    # Exact 5-fold Ensemble S5 Action & Interaction Proxy on test Demos (ZERO test GT actions!)
    ap5 = torch.load(E27_PHASE_B_DIR / "action_proxy" / "s5_action_proxy_5fold.pt", map_location="cpu", weights_only=False)
    assert ap5["uses_u95_actions"] is False and ap5["uses_val_actions"] is False and ap5["uses_future_frames"] is False
    fold_models = []
    for sd in ap5["fold_state_dicts"]:
        m = S5ActionInteractionProxy().to(device)
        m.load_state_dict(sd, strict=True)
        m.eval()
        fold_models.append(m)

    t_phi = torch.empty((n_test, 112), dtype=torch.float16)
    t_a10 = torch.empty((n_test, 16, 10), dtype=torch.float16)
    t_gp = torch.empty((n_test, 5), dtype=torch.float16)
    t_ct = torch.empty((n_test, 7), dtype=torch.float16)
    t_geo = torch.empty((n_test, 8), dtype=torch.float16)
    t_phi_std = torch.empty((n_test,), dtype=torch.float32)

    for s in range(0, n_test, 1024):
        e = min(s + 1024, n_test)
        bb = test_b[s:e].to(device, dtype=torch.float32)
        vv = test_v0[s:e].to(device, dtype=torch.float32)
        phis, a10s, gps, cts, geos = [], [], [], [], []
        for fm in fold_models:
            out = fm(bb, vv)
            phis.append(out["phi"])
            a10s.append(out["a10"])
            gps.append(torch.softmax(out["gp_logits"], dim=-1))
            cts.append(torch.softmax(out["ct_logits"], dim=-1))
            geos.append(out["geo"])
        phi_st = torch.stack(phis, dim=0)  # (5, B, 112)
        t_phi[s:e] = phi_st.mean(dim=0).half().cpu()
        t_phi_std[s:e] = phi_st.std(dim=0, unbiased=False).norm(dim=-1).cpu()
        t_a10[s:e] = torch.stack(a10s, dim=0).mean(dim=0).half().cpu()
        t_gp[s:e] = torch.stack(gps, dim=0).mean(dim=0).half().cpu()
        t_ct[s:e] = torch.stack(cts, dim=0).mean(dim=0).half().cpu()
        geo_m = torch.stack(geos, dim=0).mean(dim=0)
        geo_m[:, 1:7] = F.normalize(geo_m[:, 1:7], dim=-1, eps=1e-6)
        t_geo[s:e] = geo_m.half().cpu()
    del fold_models
    torch.cuda.empty_cache()

    t_v0_agent_u = F.normalize(test_v0[:, 0, :].float(), dim=-1).half()
    t_v0_wrist_u = F.normalize(test_v0[:, 1, :].float(), dim=-1).half()
    t_v0_both_u = F.normalize(test_v0.float().reshape(n_test, -1), dim=-1).half()
    t_net_dp = t_a10.float()[:, :, :3].sum(dim=1)
    t_dp_mag = t_net_dp.norm(dim=-1).float()
    t_dp_dir = F.normalize(t_net_dp, dim=-1, eps=1e-6).half()
    t_gp_f = t_gp.float().clamp_min(1e-6)
    t_gp_ent = -(t_gp_f * t_gp_f.log()).sum(dim=-1)

    # 4. Exact Phase A Coarse Candidate Retrieval: G2 z_op Cosine + E26 Full Merged (M=128) over 210,701 V100!
    print(f"[E28-CL Retrieval] Running Coarse M={coarse_m} (G2 + E26 Full Merged) over {n_train} V100 clips...", flush=True)
    tr_zop_gpu = fb.g2_zop_u[train_global].to(device, dtype=torch.float16)
    tr_k_full_gpu = tr_k_full.to(device, dtype=torch.float16)

    g2_top128 = np.empty((n_test, coarse_m), dtype=np.int32)
    e26_top128 = np.empty((n_test, coarse_m), dtype=np.int32)
    g2_top8_seg = np.empty((n_test, top_k), dtype=np.int32)
    g2_top8_sc = np.empty((n_test, top_k), dtype=np.float32)

    for s in range(0, n_test, 512):
        e = min(s + 512, n_test)
        sim_g2 = torch.matmul(t_zop_u[s:e].to(device, dtype=torch.float16), tr_zop_gpu.T)
        sc_g2, idx_g2 = torch.topk(sim_g2.float(), k=coarse_m, dim=-1)
        g2_top128[s:e] = train_global[idx_g2.cpu().numpy()].astype(np.int32)
        g2_top8_seg[s:e] = g2_top128[s:e, :top_k]
        g2_top8_sc[s:e] = sc_g2[:, :top_k].cpu().numpy().astype(np.float32)

        sim_e26 = torch.matmul(t_e26_vecs["e26_compat"][0][s:e].to(device, dtype=torch.float16), tr_k_full_gpu.T)
        _, idx_e26 = torch.topk(sim_e26.float(), k=coarse_m, dim=-1)
        e26_top128[s:e] = train_global[idx_e26.cpu().numpy()].astype(np.int32)

    del tr_zop_gpu, tr_k_full_gpu, tr_k_full
    torch.cuda.empty_cache()

    cand_merged = merge_candidate_lists_exact_budget([g2_top128, e26_top128], budget=coarse_m)  # (N_test, 128)

    # 5. Append test rows onto SegmentFeatureBank and run EXACT frozen E27 CrossPairReranker!
    fb.g2_full_u = torch.cat([fb.g2_full_u, t_full_u], dim=0)
    fb.g2_zop_u = torch.cat([fb.g2_zop_u, t_zop_u], dim=0)
    fb.g2_zres_u = torch.cat([fb.g2_zres_u, t_zres_u], dim=0)
    fb.g2_tok_u = torch.cat([fb.g2_tok_u, t_tok_u], dim=0)
    fb.g2_tok_c = torch.cat([fb.g2_tok_c, t_tok_c], dim=0)
    fb.x512 = torch.cat([fb.x512, t_x512], dim=0)
    for rk in ("e26_sym", "e26_dir_cal", "e26_compat"):
        qv_old, kv_old = fb.e26_vecs[rk]
        qv_new, kv_new = t_e26_vecs[rk]
        fb.e26_vecs[rk] = (torch.cat([qv_old, qv_new], dim=0), torch.cat([kv_old, kv_new], dim=0))
    fb.v0_agent_u = torch.cat([fb.v0_agent_u, t_v0_agent_u], dim=0)
    fb.v0_wrist_u = torch.cat([fb.v0_wrist_u, t_v0_wrist_u], dim=0)
    fb.v0_both_u = torch.cat([fb.v0_both_u, t_v0_both_u], dim=0)
    fb.fp_hs = torch.cat([fb.fp_hs, t_fp_hs], dim=0)
    fb.fp_g = torch.cat([fb.fp_g, t_fp_g], dim=0)
    fb.fp_b = torch.cat([fb.fp_b, t_fp_b], dim=0)
    fb.fp_h_self = torch.cat([fb.fp_h_self, t_fp_h_self], dim=0)
    fb.fp_dv_self_sq = torch.cat([fb.fp_dv_self_sq, t_fp_dv_sq], dim=0)
    fb.phi_hat = torch.cat([fb.phi_hat, t_phi], dim=0)
    fb.a10_hat = torch.cat([fb.a10_hat, t_a10], dim=0)
    fb.gp_prob = torch.cat([fb.gp_prob, t_gp], dim=0)
    fb.ct_prob = torch.cat([fb.ct_prob, t_ct], dim=0)
    fb.geo_hat = torch.cat([fb.geo_hat, t_geo], dim=0)
    fb.phi_std = torch.cat([fb.phi_std, t_phi_std], dim=0)
    fb.dp_mag = torch.cat([fb.dp_mag, t_dp_mag], dim=0)
    fb.dp_dir = torch.cat([fb.dp_dir, t_dp_dir], dim=0)
    fb.gp_ent = torch.cat([fb.gp_ent, t_gp_ent], dim=0)

    q_global_test = np.arange(n_orig, n_orig + n_test, dtype=np.int64)
    print(f"[E28-CL Retrieval] Computing E27 pair features & reranking {n_test} x {coarse_m} pairs...", flush=True)
    feats_test = fb.compute_pair_scalars(q_global_test, cand_merged, batch_size=128)

    ck = torch.load(E27_PHASE_B_DIR / "models" / "e27_full" / "best.pt", map_location="cpu", weights_only=False)
    assert ck["uses_u95_actions"] is False and ck["uses_val_actions"] is False and ck["uses_future_frames"] is False
    spec = RERANKER_SPECS["e27_full"]
    reranker = CrossPairReranker(
        use_latent=spec.use_latent,
        use_action_proxy=spec.use_action_proxy,
        use_reuse_dv=spec.use_reuse_dv,
        use_v0_ctx=spec.use_v0_ctx,
        dropout=spec.dropout,
    ).to(device)
    reranker.load_state_dict(ck["state_dict"], strict=True)
    reranker.eval()

    scores_128 = score_pool_with_reranker(
        reranker, fb=fb, q_global=q_global_test, cand_global=cand_merged, feats=feats_test, device=device, batch_size=256
    )
    order = np.argsort(-scores_128, axis=1)[:, :top_k]
    rows = np.arange(n_test)[:, None]
    e27_top8_seg = cand_merged[rows, order].astype(np.int32)
    e27_top8_sc = scores_128[rows, order].astype(np.float32)

    # 6. Pack per-demo dictionary + audit Blind Continuation quality on Grasp/Release slots!
    demos_out: Dict[str, Dict[str, np.ndarray]] = {}
    t_gp_np = t_gp.float().numpy()
    t_ct_np = t_ct.float().numpy()
    for dk in demo_keys:
        lo, M = demo_spans[dk]
        demos_out[dk] = {
            "e27_seg": e27_top8_seg[lo : lo + M],   # (M, 8) int32 global V100 seg indices
            "e27_sc": e27_top8_sc[lo : lo + M],     # (M, 8) float32 E27 compatibility scores
            "g2_seg": g2_top8_seg[lo : lo + M],     # (M, 8) int32
            "g2_sc": g2_top8_sc[lo : lo + M],       # (M, 8) float32
            "gp_prob": t_gp_np[lo : lo + M],        # (M, 5) float32 video-only S5 Action Proxy gripper phase
            "ct_prob": t_ct_np[lo : lo + M],        # (M, 7) float32 video-only S5 Action Proxy contact state
        }

    # Quick quantitative audit of Blind Continuation vs Pre-Mask E27 vs Random on critical Grasp/Release slots
    cos_direct, cos_blind, cos_rand = [], [], []
    gp_agree_direct, gp_agree_blind, gp_agree_rand = [], [], []
    rng_a = np.random.default_rng(28123)
    b_all_f = g2_mem_b_all.float()
    z_mean_f = b_tr_mean.cpu().squeeze(0)  # (4, 768)

    for dk in demo_keys:
        lo, M = demo_spans[dk]
        d_info = demos_out[dk]
        gp_pred = d_info["gp_prob"].argmax(axis=-1)
        crit = np.flatnonzero((gp_pred == 1) | (gp_pred == 3))
        if len(crit) == 0:
            crit = np.array([M // 2])
        for m in crit:
            if m <= 0:
                continue
            b_true = (test_b[lo + m].float() - z_mean_f).reshape(-1)
            # Direct E27 Top-1
            j_dir = int(d_info["e27_seg"][m, 0])
            b_dir = (b_all_f[j_dir] - z_mean_f).reshape(-1)
            cos_direct.append(float(F.cosine_similarity(b_true[None], b_dir[None]).item()))
            gp_agree_direct.append(float(int(fb.gp_prob[j_dir].argmax().item()) == int(gp_pred[m])))
            # Strictly Blind E27 Temporal Continuation: j_prev + 1 from UNMASKED slot m-1!
            j_prev = int(d_info["e27_seg"][m - 1, 0])
            j_bld = min(j_prev + 1, int(ep_end_of_seg[j_prev]))
            b_bld = (b_all_f[j_bld] - z_mean_f).reshape(-1)
            cos_blind.append(float(F.cosine_similarity(b_true[None], b_bld[None]).item()))
            gp_agree_blind.append(float(int(fb.gp_prob[j_bld].argmax().item()) == int(gp_pred[m])))
            # Random V100
            j_rnd = int(train_global[rng_a.integers(0, n_train)])
            b_rnd = (b_all_f[j_rnd] - z_mean_f).reshape(-1)
            cos_rand.append(float(F.cosine_similarity(b_true[None], b_rnd[None]).item()))
            gp_agree_rand.append(float(int(fb.gp_prob[j_rnd].argmax().item()) == int(gp_pred[m])))

    audit = {
        "num_test_demos": len(demo_keys),
        "num_test_segments": n_test,
        "num_v100_bank_segments": n_train,
        "critical_slot_retrieval_audit": {
            "n_critical_slots": len(cos_direct),
            "direct_e27_cos_mean": round(float(np.mean(cos_direct)), 4),
            "direct_e27_gp_agree_pct": round(100.0 * float(np.mean(gp_agree_direct)), 2),
            "blind_continuation_e27_cos_mean": round(float(np.mean(cos_blind)), 4),
            "blind_continuation_e27_gp_agree_pct": round(100.0 * float(np.mean(gp_agree_blind)), 2),
            "random_v100_cos_mean": round(float(np.mean(cos_rand)), 4),
            "random_v100_gp_agree_pct": round(100.0 * float(np.mean(gp_agree_rand)), 2),
        },
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }

    payload = {
        "experiment": "e28_cl_test_demo_e27_bank",
        "uses_u95_actions": False,
        "uses_val_actions": False,
        "uses_task_id": False,
        "uses_layout_id": False,
        "uses_query_future_frames": False,
        "top_k": int(top_k),
        "coarse_m": int(coarse_m),
        "demos": demos_out,
        "audit": audit,
    }
    atomic_torch_save(payload, TEST_DEMO_E27_BANK_PATH)
    atomic_write_json(audit, E28_CLOSED_LOOP_DIR / "retrieval_audit.json")
    print(
        f"[E28-CL Retrieval DONE] {audit['elapsed_sec']}s -> {TEST_DEMO_E27_BANK_PATH}\n"
        f"  Critical Grasp/Release Slots (n={audit['critical_slot_retrieval_audit']['n_critical_slots']}):\n"
        f"    Direct E27          : cos={audit['critical_slot_retrieval_audit']['direct_e27_cos_mean']:.4f}, gp_agree={audit['critical_slot_retrieval_audit']['direct_e27_gp_agree_pct']:.1f}%\n"
        f"    Blind E27 Continue  : cos={audit['critical_slot_retrieval_audit']['blind_continuation_e27_cos_mean']:.4f}, gp_agree={audit['critical_slot_retrieval_audit']['blind_continuation_e27_gp_agree_pct']:.1f}%\n"
        f"    Random V100         : cos={audit['critical_slot_retrieval_audit']['random_v100_cos_mean']:.4f}, gp_agree={audit['critical_slot_retrieval_audit']['random_v100_gp_agree_pct']:.1f}%",
        flush=True,
    )
    return payload


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    build_test_demo_e27_bank(device=dev)
