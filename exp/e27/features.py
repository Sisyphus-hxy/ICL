"""E27 Phase B — Zero-Future-Frame Cross-Pair Feature Extraction.

Computes exact pair-level features for any query set `q_global (N_q,)` and coarse
candidate pool `cand_global (N_q, M)` with ZERO future frames, ZERO U95 GT actions,
and ZERO Task/Layout IDs:
  1. Latent geometry scalars (`14D`):
       G2 z_op/full/z_res cosines, E26 Sym/Dir-Cal/Compat scores, 4-token z_op cosines & L2s.
  2. S5 Action & Interaction Proxy relative features `delta_a_hat` (`32D` scalars + `112D` diff):
       Predicted D_act (total, pos, rot, grip, 4 temporal quartiles), predicted MAE10
       (total, pos, rot, grip, max-step), net translation direction/magnitude consistency,
       gripper phase agreement/entropy, 7-class physical contact agreement & hold-vs-empty,
       EE height/orientation/width geometry diffs, and 5-fold epistemic uncertainty.
  3. Frozen E19 Forward Predictor visual state-change consistency `delta_v_hat` (`18D`):
       Strictly future-frame-free! Compares `FP(v0_A, z_op_B)` vs `FP(v0_A, z_op_A)`
       (forward A<-B) and `FP(v0_B, z_op_A)` vs `FP(v0_B, z_op_B)` (reversed B<-A),
       plus directional asymmetry. NEVER reads ground-truth future `dv_A` or `dv_B`.
  4. Initial scene similarity context `v0_ctx` (`3D`):
       Agent-view, wrist-view, and dual-view initial frame `v0` cosines (strictly t=0).
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e16.video_relations import ConditionalStateChangePredictor
from e23 import E23_CACHE_DIR
from e25.audit import load_e19_reuse_heads_and_predictor
from e25.phase_a_retrieval import load_shared_segment_context
from e26.eval_offline import encode_e26_embeddings
from e26.model import load_e26_scorer

from . import E26_CACHE_DIR, E26_MODELS_DIR, E27_PHASE_B_DIR, G2_FULL_CKPT, OP_DIM


LATENT_SCALAR_DIM = 14
DELTA_A_SCALAR_DIM = 32
DELTA_V_SCALAR_DIM = 18
V0_CTX_DIM = 3


class SegmentFeatureBank:
    """Holds all frozen per-segment representations (strictly zero future frames, zero GT actions)."""

    def __init__(self, device: torch.device):
        self.device = device
        ctx = load_shared_segment_context()
        self.ctx = ctx
        train_idx = ctx["train_global_seg_idx"]

        g2_mem_b = torch.load(E23_CACHE_DIR / "e19_g2_mem_b_fp16.pt", map_location="cpu", weights_only=False)["mem_b"]
        n_all = int(g2_mem_b.shape[0])
        self.n_all = n_all

        # Centered G2 Full, z_op, z_res unit vectors (mean fit strictly on V100 train)
        b_tr_mean = g2_mem_b[train_idx].float().mean(dim=0, keepdim=True)  # (1, 4, 768)
        zop_tr_mean = b_tr_mean[:, :, :OP_DIM]
        zres_tr_mean = b_tr_mean[:, :, OP_DIM:]

        self.g2_full_u = torch.empty((n_all, 3072), dtype=torch.float16)
        self.g2_zop_u = torch.empty((n_all, 1536), dtype=torch.float16)
        self.g2_zres_u = torch.empty((n_all, 1536), dtype=torch.float16)
        self.g2_tok_u = torch.empty((n_all, 4, OP_DIM), dtype=torch.float16)
        self.g2_tok_c = torch.empty((n_all, 4, OP_DIM), dtype=torch.float16)

        bm_g = b_tr_mean.to(device)
        zom_g = zop_tr_mean.to(device)
        zrm_g = zres_tr_mean.to(device)
        with torch.inference_mode():
            for s in range(0, n_all, 16384):
                e = min(s + 16384, n_all)
                bb = g2_mem_b[s:e].to(device, dtype=torch.float32)
                bf_c = (bb - bm_g).reshape(e - s, -1)
                zo_c = bb[:, :, :OP_DIM] - zom_g
                zr_c = (bb[:, :, OP_DIM:] - zrm_g).reshape(e - s, -1)
                self.g2_full_u[s:e] = F.normalize(bf_c, dim=-1).half().cpu()
                self.g2_zop_u[s:e] = F.normalize(zo_c.reshape(e - s, -1), dim=-1).half().cpu()
                self.g2_zres_u[s:e] = F.normalize(zr_c, dim=-1).half().cpu()
                self.g2_tok_u[s:e] = F.normalize(zo_c, dim=-1).half().cpu()
                self.g2_tok_c[s:e] = zo_c.half().cpu()

        # V100 PCA-512 unit vectors
        pca_cache = torch.load(E26_CACHE_DIR / "v100_zop_pca512.pt", map_location="cpu", weights_only=False)
        self.x512 = pca_cache["x512_all_fp16"]  # (N_all, 512) fp16

        # E26 frozen retrieval vectors for score features
        all_idx = np.arange(n_all, dtype=np.int64)
        self.e26_vecs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for rk in ("e26_sym", "e26_dir_cal", "e26_compat"):
            mod, _ = load_e26_scorer(E26_MODELS_DIR / rk / "best.pt", device=device)
            _, _, qr, kr = encode_e26_embeddings(mod, self.x512, all_idx, device=device)
            self.e26_vecs[rk] = (qr, kr)
            del mod

        # Initial frame v0 (strictly t=0, ZERO future frames)
        seg_v0 = torch.load(E23_CACHE_DIR / "segment_v0_fp16.pt", map_location="cpu", weights_only=False)["seg_v0"]
        self.v0_agent_u = F.normalize(seg_v0[:, 0, :].float(), dim=-1).half()
        self.v0_wrist_u = F.normalize(seg_v0[:, 1, :].float(), dim=-1).half()
        self.v0_both_u = F.normalize(seg_v0.float().reshape(n_all, -1), dim=-1).half()

        # Frozen E19 Forward Predictor precomputed unary states (hs, g, b, h_self, dv_self_norm)
        reuse_b = load_e19_reuse_heads_and_predictor(G2_FULL_CKPT, device=device)
        self.fp: ConditionalStateChangePredictor = reuse_b["forward_pred"].eval()
        for p in self.fp.parameters():
            p.requires_grad_(False)

        self.fp_hs = torch.empty((n_all, 1024), dtype=torch.float16)
        self.fp_g = torch.empty((n_all, 1024), dtype=torch.float16)
        self.fp_b = torch.empty((n_all, 1024), dtype=torch.float16)
        self.fp_h_self = torch.empty((n_all, 1024), dtype=torch.float16)
        self.fp_dv_self_sq = torch.empty((n_all,), dtype=torch.float32)

        with torch.inference_mode():
            for s in range(0, n_all, 8192):
                e = min(s + 8192, n_all)
                v0_b = seg_v0[s:e].to(device, dtype=torch.float32).reshape(e - s, -1)
                zop_b = g2_mem_b[s:e, :, :OP_DIM].to(device, dtype=torch.float32).reshape(e - s, -1)
                hs = self.fp.scene_enc(v0_b)
                hz = self.fp.z_enc(zop_b)
                gamma, beta = self.fp.film(hz).chunk(2, dim=-1)
                g = 1.0 + 0.5 * torch.tanh(gamma)
                b_term = beta + hz
                h_self = self.fp.trunk(hs * g + b_term)
                dv_self = self.fp.delta_v_head(h_self)
                self.fp_hs[s:e] = hs.half().cpu()
                self.fp_g[s:e] = g.half().cpu()
                self.fp_b[s:e] = b_term.half().cpu()
                self.fp_h_self[s:e] = h_self.half().cpu()
                self.fp_dv_self_sq[s:e] = dv_self.square().mean(dim=-1).cpu()

        # S5-only 5-fold OOF/ensemble Action & Interaction Proxy predictions
        ap = torch.load(
            E27_PHASE_B_DIR / "action_proxy" / "s5_action_proxy_preds.pt",
            map_location="cpu",
            weights_only=False,
        )
        assert ap["uses_u95_actions"] is False
        assert ap["uses_val_actions"] is False
        assert ap["uses_future_frames"] is False
        self.phi_hat = ap["phi_hat_fp16"]         # (N_all, 112) fp16
        self.a10_hat = ap["a10_hat_fp16"]         # (N_all, 16, 10) fp16
        self.gp_prob = ap["gp_prob_fp16"]         # (N_all, 5) fp16
        self.ct_prob = ap["ct_prob_fp16"]         # (N_all, 7) fp16
        self.geo_hat = ap["geo_hat_fp16"]         # (N_all, 8) fp16
        self.phi_std = ap["phi_epistemic_std"]    # (N_all,) fp32

        # Precompute predicted net 3D translation direction & magnitude from a10_hat (first 3 dims = delta pos!)
        net_dp = self.a10_hat.float()[:, :, :3].sum(dim=1)  # (N_all, 3)
        self.dp_mag = net_dp.norm(dim=-1).float()           # (N_all,)
        self.dp_dir = F.normalize(net_dp, dim=-1, eps=1e-6).half()  # (N_all, 3)
        # Precompute entropy of gp_prob
        gp_f = self.gp_prob.float().clamp_min(1e-6)
        self.gp_ent = -(gp_f * gp_f.log()).sum(dim=-1)

        # Keep raw z_op only if needed for anything else
        del g2_mem_b, seg_v0
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def compute_pair_scalars(
        self,
        q_global: np.ndarray,
        cand_global: np.ndarray,
        batch_size: int = 128,
    ) -> Dict[str, torch.Tensor]:
        """Compute all 4 zero-future-frame scalar feature blocks for `(q_global, cand_global)`.

        Returns CPU float16 tensors of shape `(N_q, M, D_group)`:
          - `latent_s` : (N_q, M, 14)
          - `delta_a_s`: (N_q, M, 32)
          - `delta_v_s`: (N_q, M, 18)
          - `v0_ctx_s` : (N_q, M, 3)
        """
        n_q, M = cand_global.shape
        dev = self.device

        lat_out = torch.empty((n_q, M, LATENT_SCALAR_DIM), dtype=torch.float16)
        da_out = torch.empty((n_q, M, DELTA_A_SCALAR_DIM), dtype=torch.float16)
        dv_out = torch.empty((n_q, M, DELTA_V_SCALAR_DIM), dtype=torch.float16)
        v0_out = torch.empty((n_q, M, V0_CTX_DIM), dtype=torch.float16)

        # Pre-extract delta_v_head weight & bias on GPU
        w_dv = self.fp.delta_v_head.weight.to(dev, dtype=torch.float16)  # (6144, 1024)
        b_dv = self.fp.delta_v_head.bias.to(dev, dtype=torch.float16)    # (6144,)

        for s in range(0, n_q, batch_size):
            e = min(s + batch_size, n_q)
            B = e - s
            qg_np = q_global[s:e]
            cg_np = cand_global[s:e]  # (B, M)
            # Deduplicate candidate indices in this chunk for minimal CPU->GPU transfer!
            uniq_c, inv_c = np.unique(cg_np.reshape(-1), return_inverse=True)
            inv_t = torch.from_numpy(inv_c.reshape(B, M)).to(dev, dtype=torch.long)

            # --- 1. Latent geometry scalars (14D) ---
            qz = self.g2_zop_u[qg_np].to(dev, dtype=torch.float32)[:, None, :]
            cz = self.g2_zop_u[uniq_c].to(dev, dtype=torch.float32)[inv_t]
            c_zop = (qz * cz).sum(dim=-1)

            qf = self.g2_full_u[qg_np].to(dev, dtype=torch.float32)[:, None, :]
            cf = self.g2_full_u[uniq_c].to(dev, dtype=torch.float32)[inv_t]
            c_full = (qf * cf).sum(dim=-1)

            qr = self.g2_zres_u[qg_np].to(dev, dtype=torch.float32)[:, None, :]
            cr = self.g2_zres_u[uniq_c].to(dev, dtype=torch.float32)[inv_t]
            c_zres = (qr * cr).sum(dim=-1)

            e26_sc = []
            for rk in ("e26_sym", "e26_dir_cal", "e26_compat"):
                qv_all, kv_all = self.e26_vecs[rk]
                qv = qv_all[qg_np].to(dev, dtype=torch.float32)[:, None, :]
                kv = kv_all[uniq_c].to(dev, dtype=torch.float32)[inv_t]
                e26_sc.append((qv * kv).sum(dim=-1))

            qtu = self.g2_tok_u[qg_np].to(dev, dtype=torch.float32)[:, None, :, :]  # (B, 1, 4, 384)
            ctu = self.g2_tok_u[uniq_c].to(dev, dtype=torch.float32)[inv_t]         # (B, M, 4, 384)
            tok_cos = (qtu * ctu).sum(dim=-1)  # (B, M, 4)

            qtc = self.g2_tok_c[qg_np].to(dev, dtype=torch.float32)[:, None, :, :]
            ctc = self.g2_tok_c[uniq_c].to(dev, dtype=torch.float32)[inv_t]
            tok_l2 = (qtc - ctc).square().mean(dim=-1).sqrt()  # (B, M, 4) RMS per token

            lat_f = torch.cat(
                [c_zop[..., None], c_full[..., None], c_zres[..., None],
                 e26_sc[0][..., None], e26_sc[1][..., None], e26_sc[2][..., None],
                 tok_cos, tok_l2],
                dim=-1,
            )  # (B, M, 14)
            lat_out[s:e] = lat_f.half().cpu()

            # --- 2. Action & Interaction Proxy scalars (32D) ---
            qp = self.phi_hat[qg_np].to(dev, dtype=torch.float32)[:, None, :]  # (B, 1, 112)
            cp = self.phi_hat[uniq_c].to(dev, dtype=torch.float32)[inv_t]      # (B, M, 112)
            dp_sq = (qp - cp).square()
            d_phi_tot = dp_sq.sum(dim=-1).sqrt()
            d_phi_pos = dp_sq[..., :48].sum(dim=-1).sqrt()
            d_phi_rot = dp_sq[..., 48:96].sum(dim=-1).sqrt()
            d_phi_grp = dp_sq[..., 96:112].sum(dim=-1).sqrt()

            # 4 temporal quartiles of phi (pos: 16x3, rot: 16x3, grip: 16x1)
            pos_q = dp_sq[..., :48].reshape(B, M, 4, 12).sum(dim=-1)
            rot_q = dp_sq[..., 48:96].reshape(B, M, 4, 12).sum(dim=-1)
            grp_q = dp_sq[..., 96:112].reshape(B, M, 4, 4).sum(dim=-1)
            d_phi_quart = (pos_q + rot_q + grp_q).sqrt()  # (B, M, 4)

            qa = self.a10_hat[qg_np].to(dev, dtype=torch.float32)[:, None, :, :]  # (B, 1, 16, 10)
            ca = self.a10_hat[uniq_c].to(dev, dtype=torch.float32)[inv_t]         # (B, M, 16, 10)
            da_abs = (qa - ca).abs()
            mae_tot = da_abs.mean(dim=(-2, -1))
            mae_pos = da_abs[..., :3].mean(dim=(-2, -1))
            mae_rot = da_abs[..., 3:9].mean(dim=(-2, -1))
            mae_grp = da_abs[..., 9].mean(dim=-1)
            mae_max = da_abs.mean(dim=-1).max(dim=-1).values

            qdir = self.dp_dir[qg_np].to(dev, dtype=torch.float32)[:, None, :]
            cdir = self.dp_dir[uniq_c].to(dev, dtype=torch.float32)[inv_t]
            dir_cos = (qdir * cdir).sum(dim=-1)
            qmag = self.dp_mag[qg_np].to(dev, dtype=torch.float32)[:, None].expand(B, M)
            cmag = self.dp_mag[uniq_c].to(dev, dtype=torch.float32)[inv_t]
            mag_diff = (qmag - cmag).abs()
            net_l2 = (qdir * qmag[..., None] - cdir * cmag[..., None]).norm(dim=-1)

            qgp = self.gp_prob[qg_np].to(dev, dtype=torch.float32)[:, None, :]
            cgp = self.gp_prob[uniq_c].to(dev, dtype=torch.float32)[inv_t]
            gp_dot = (qgp * cgp).sum(dim=-1)
            gp_l1 = (qgp - cgp).abs().sum(dim=-1)
            gp_match = (qgp.argmax(dim=-1) == cgp.argmax(dim=-1)).float()
            qgp_ent = self.gp_ent[qg_np].to(dev, dtype=torch.float32)[:, None].expand(B, M)
            cgp_ent = self.gp_ent[uniq_c].to(dev, dtype=torch.float32)[inv_t]

            qct = self.ct_prob[qg_np].to(dev, dtype=torch.float32)[:, None, :]
            cct = self.ct_prob[uniq_c].to(dev, dtype=torch.float32)[inv_t]
            ct_dot = (qct * cct).sum(dim=-1)
            ct_l1 = (qct - cct).abs().sum(dim=-1)
            ct_match = (qct.argmax(dim=-1) == cct.argmax(dim=-1)).float()
            # Holding (ct in {1,3,5}) vs Empty (ct in {0,2,4,6}) agreement probability
            q_hold = qct[..., 1] + qct[..., 3] + qct[..., 5]
            c_hold = cct[..., 1] + cct[..., 3] + cct[..., 5]
            hold_diff = (q_hold - c_hold).abs()

            qgeo = self.geo_hat[qg_np].to(dev, dtype=torch.float32)[:, None, :]
            cgeo = self.geo_hat[uniq_c].to(dev, dtype=torch.float32)[inv_t]
            dz_hat = (qgeo[..., 0] - cgeo[..., 0]).abs()
            ori_cos_hat = (qgeo[..., 1:7] * cgeo[..., 1:7]).sum(dim=-1)
            dgw_hat = (qgeo[..., 7] - cgeo[..., 7]).abs()

            qs = self.phi_std[qg_np].to(dev, dtype=torch.float32)[:, None].expand(B, M)
            cs = self.phi_std[uniq_c].to(dev, dtype=torch.float32)[inv_t]
            pair_std = (qs.square() + cs.square()).sqrt()

            da_f = torch.cat(
                [
                    d_phi_tot[..., None], d_phi_pos[..., None], d_phi_rot[..., None], d_phi_grp[..., None],
                    d_phi_quart,
                    mae_tot[..., None], mae_pos[..., None], mae_rot[..., None], mae_grp[..., None], mae_max[..., None],
                    dir_cos[..., None], mag_diff[..., None], net_l2[..., None], qmag[..., None],
                    gp_dot[..., None], gp_l1[..., None], gp_match[..., None], qgp_ent[..., None], cgp_ent[..., None],
                    ct_dot[..., None], ct_l1[..., None], ct_match[..., None], hold_diff[..., None],
                    dz_hat[..., None], ori_cos_hat[..., None], dgw_hat[..., None],
                    qs[..., None], cs[..., None], pair_std[..., None],
                ],
                dim=-1,
            )  # (B, M, 32)
            assert da_f.shape[-1] == DELTA_A_SCALAR_DIM
            da_out[s:e] = da_f.half().cpu()

            # --- 3. Frozen E19 Forward Predictor Visual State-Change Consistency (18D, ZERO future frames!) ---
            hs_a = self.fp_hs[qg_np].to(dev, dtype=torch.float32)[:, None, :]       # (B, 1, 1024)
            g_a = self.fp_g[qg_np].to(dev, dtype=torch.float32)[:, None, :]
            b_a = self.fp_b[qg_np].to(dev, dtype=torch.float32)[:, None, :]
            h_aa = self.fp_h_self[qg_np].to(dev, dtype=torch.float32)[:, None, :]  # (B, 1, 1024)
            sq_aa = self.fp_dv_self_sq[qg_np].to(dev, dtype=torch.float32)[:, None]

            hs_b = self.fp_hs[uniq_c].to(dev, dtype=torch.float32)[inv_t]          # (B, M, 1024)
            g_b = self.fp_g[uniq_c].to(dev, dtype=torch.float32)[inv_t]
            b_b = self.fp_b[uniq_c].to(dev, dtype=torch.float32)[inv_t]
            h_bb = self.fp_h_self[uniq_c].to(dev, dtype=torch.float32)[inv_t]
            sq_bb = self.fp_dv_self_sq[uniq_c].to(dev, dtype=torch.float32)[inv_t]

            # Forward A <- B
            h_ab = self.fp.trunk((hs_a * g_b + b_b).reshape(B * M, 1024)).reshape(B, M, 1024)
            trunk_l2_ab = (h_ab - h_aa).square().mean(dim=-1).sqrt()
            trunk_cos_ab = F.cosine_similarity(h_ab, h_aa.expand(B, M, 1024), dim=-1)

            # Project to 6144D delta_v in fp16 for speed & memory
            dv_aa = F.linear(h_aa[:, 0, :].half(), w_dv, b_dv).float()[:, None, :]  # (B, 1, 6144)
            dv_ab = F.linear(h_ab.reshape(B * M, 1024).half(), w_dv, b_dv).reshape(B, M, 6144).float()
            diff_ab = (dv_ab - dv_aa).square().reshape(B, M, 4, 2, 768)
            mse_ab = diff_ab.mean(dim=(-3, -2, -1))
            rel_mse_ab = mse_ab / (sq_aa + 1e-4)
            cos_ab = F.cosine_similarity(dv_ab, dv_aa.expand(B, M, 6144), dim=-1)
            mse_ab_agent = diff_ab[:, :, :, 0, :].mean(dim=(-2, -1))
            mse_ab_wrist = diff_ab[:, :, :, 1, :].mean(dim=(-2, -1))
            mse_ab_4seg = diff_ab.mean(dim=(-2, -1))  # (B, M, 4)
            norm_ratio_ab = (dv_ab.square().mean(dim=-1).sqrt()) / (sq_aa.sqrt() + 1e-4)

            # Reversed B <- A (strictly using donor B's initial frame v0_B, ZERO future frames!)
            h_ba = self.fp.trunk((hs_b * g_a + b_a).reshape(B * M, 1024)).reshape(B, M, 1024)
            trunk_cos_ba = F.cosine_similarity(h_ba, h_bb, dim=-1)
            dv_bb = F.linear(h_bb.reshape(B * M, 1024).half(), w_dv, b_dv).reshape(B, M, 6144).float()
            dv_ba = F.linear(h_ba.reshape(B * M, 1024).half(), w_dv, b_dv).reshape(B, M, 6144).float()
            mse_ba = (dv_ba - dv_bb).square().mean(dim=-1)
            rel_mse_ba = mse_ba / (sq_bb + 1e-4)
            cos_ba = F.cosine_similarity(dv_ba, dv_bb, dim=-1)

            dir_mse_asym = mse_ba - mse_ab
            dir_cos_asym = cos_ab - cos_ba

            dv_f = torch.cat(
                [
                    mse_ab[..., None], rel_mse_ab[..., None], cos_ab[..., None],
                    mse_ab_agent[..., None], mse_ab_wrist[..., None],
                    mse_ab_4seg,
                    trunk_l2_ab[..., None], trunk_cos_ab[..., None], norm_ratio_ab[..., None],
                    mse_ba[..., None], rel_mse_ba[..., None], cos_ba[..., None], trunk_cos_ba[..., None],
                    dir_mse_asym[..., None], dir_cos_asym[..., None],
                ],
                dim=-1,
            )  # (B, M, 18)
            assert dv_f.shape[-1] == DELTA_V_SCALAR_DIM
            dv_out[s:e] = dv_f.half().cpu()

            # --- 4. Initial Scene Similarity Context v0 (3D, strictly frame t=0) ---
            qa_v0 = self.v0_agent_u[qg_np].to(dev, dtype=torch.float32)[:, None, :]
            ca_v0 = self.v0_agent_u[uniq_c].to(dev, dtype=torch.float32)[inv_t]
            qw_v0 = self.v0_wrist_u[qg_np].to(dev, dtype=torch.float32)[:, None, :]
            cw_v0 = self.v0_wrist_u[uniq_c].to(dev, dtype=torch.float32)[inv_t]
            qb_v0 = self.v0_both_u[qg_np].to(dev, dtype=torch.float32)[:, None, :]
            cb_v0 = self.v0_both_u[uniq_c].to(dev, dtype=torch.float32)[inv_t]
            v0_f = torch.stack(
                [
                    (qa_v0 * ca_v0).sum(dim=-1),
                    (qw_v0 * cw_v0).sum(dim=-1),
                    (qb_v0 * cb_v0).sum(dim=-1),
                ],
                dim=-1,
            )  # (B, M, 3)
            v0_out[s:e] = v0_f.half().cpu()

        return {
            "latent_s": lat_out,
            "delta_a_s": da_out,
            "delta_v_s": dv_out,
            "v0_ctx_s": v0_out,
        }
