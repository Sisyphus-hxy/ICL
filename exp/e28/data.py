"""E28 GPU-Resident Experience Memory Data Helper.

Extends `E24PhaseBTransferBank` with O(1) GPU gather for:
  - Frozen G2 behavior tokens `b_exp (B, M, R, 4, 768)`
  - Initial dual-camera frame `v0_exp (B, M, R, 2, 768)` (strictly t=0, ZERO future frames)
  - Retrieval compatibility scores `exp_scores (B, M, R)` (E27 Reranker / G2 Cosine / Random)
  - Strictly S5-only 5-fold OOF Action Proxy predictions:
      * `a10_exp (B, M, R, 16, 10)`
      * `inter_exp (B, M, R, 21)` = [gp_prob(5), ct_prob(7), geo_hat(8), log_phi_std(1)]

Hard Anti-Leakage Assertions:
  - Verifies `uses_u95_actions == False`, `uses_val_actions == False`, `uses_future_frames == False`
    on `s5_action_proxy_preds.pt` and all retrieval tables.
  - Verifies 1-to-1 row count (`234,091`) alignment with `bank.mem_b`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from e23 import E23_CACHE_DIR
from e24.train_phase_b import E24PhaseBTransferBank

from . import E24_PHASE_B_DIR, E24_TABLES_DIR, E25_TABLES_DIR, E27_PHASE_B_DIR, E27_TABLES_DIR


TABLE_PATHS: Dict[str, Path] = {
    "g2_zop_cos": E27_TABLES_DIR / "g2_zop_cos_top8.pt",
    "e27_full": E27_TABLES_DIR / "e27_full_top8.pt",
    "e26_sym": E27_TABLES_DIR / "e26_sym_top8.pt",
    "random_v100": E25_TABLES_DIR / "random_v100_top8.pt",
    "hard_neg_top128": E27_TABLES_DIR / "hard_neg_top128_val_top8.pt",
    "oracle_top128_compat": E27_TABLES_DIR / "oracle_top128_compat_val_top8.pt",
    "oracle_global_action": E25_TABLES_DIR / "oracle_action_top8.pt",
}


class E28ExperienceBank:
    """Wraps `E24PhaseBTransferBank` with GPU-resident `v0`, S5 OOF Action Proxy, and retrieval tables."""

    def __init__(
        self,
        *,
        encoder: torch.nn.Module,
        device: torch.device,
        table_keys: Tuple[str, ...] = (
            "g2_zop_cos",
            "e27_full",
            "random_v100",
            "hard_neg_top128",
            "oracle_top128_compat",
        ),
        use_bf16: bool = True,
    ):
        self.device = device
        self.bank = E24PhaseBTransferBank(
            encoder=encoder,
            donor_table_path=E24_TABLES_DIR / "s5_oracle_task_k8.pt",
            clip_table_path=E24_PHASE_B_DIR / "tables" / "b1_local_beh_aug_top8.pt",
            device=device,
            use_bf16=use_bf16,
        )
        n_total = int(self.bank.mem_b.shape[0])
        self.n_total_segs = n_total

        # 1. Load strictly t=0 dual-camera CLIP frame v0 for every segment (ZERO future frames!)
        v0_pl = torch.load(E23_CACHE_DIR / "segment_v0_fp16.pt", map_location="cpu", weights_only=False)
        seg_v0 = v0_pl["seg_v0"]
        assert seg_v0.shape[0] == n_total, f"seg_v0 rows {seg_v0.shape[0]} != mem_b rows {n_total}"
        self.seg_v0 = seg_v0.to(device=device, dtype=torch.float16)  # (234091, 2, 768) ~680 MB

        # 2. Load strictly S5-only 5-fold OOF Action Proxy predictions (ZERO U95/Val GT actions!)
        ap_pl = torch.load(
            E27_PHASE_B_DIR / "action_proxy" / "s5_action_proxy_preds.pt",
            map_location="cpu",
            weights_only=False,
        )
        assert ap_pl["uses_u95_actions"] is False, "ANTI-LEAKAGE: Action proxy used U95 actions!"
        assert ap_pl["uses_val_actions"] is False, "ANTI-LEAKAGE: Action proxy used Val actions!"
        assert ap_pl["uses_future_frames"] is False, "ANTI-LEAKAGE: Action proxy used future frames!"
        assert ap_pl["a10_hat_fp16"].shape[0] == n_total

        self.ap_a10 = ap_pl["a10_hat_fp16"].to(device=device, dtype=torch.float16)  # (234091, 16, 10)
        gp = ap_pl["gp_prob_fp16"].float()     # (N, 5)
        ct = ap_pl["ct_prob_fp16"].float()     # (N, 7)
        geo = ap_pl["geo_hat_fp16"].float()    # (N, 8)
        log_std = torch.log(ap_pl["phi_epistemic_std"].float().clamp_min(1e-4)).unsqueeze(-1)  # (N, 1)
        self.ap_inter = torch.cat([gp, ct, geo, log_std], dim=-1).to(device=device, dtype=torch.float16)  # (N, 21)

        # 3. Load retrieval tables onto GPU
        self.tables: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for tk in table_keys:
            self.load_table(tk)

    def load_table(self, table_key: str, path: Optional[Path] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if table_key in self.tables:
            return self.tables[table_key]
        tpath = path if path is not None else TABLE_PATHS[table_key]
        tbl = torch.load(tpath, map_location="cpu", weights_only=False)
        # Anti-leakage checks for non-oracle/non-adversarial tables
        if not table_key.startswith(("oracle_", "hard_neg_")):
            assert tbl.get("uses_task_id", False) is False, f"{table_key} leaked task_id"
            assert tbl.get("uses_layout_id", False) is False, f"{table_key} leaked layout_id"
            assert tbl.get("uses_query_future_frames", False) is False, f"{table_key} leaked future frames"
            assert tbl.get("uses_gt_actions_oracle", False) is False, f"{table_key} leaked oracle GT actions"

        K = int(tbl["local_top_k"])
        seg_lookup = np.zeros((self.n_total_segs, K), dtype=np.int64)
        sc_lookup = np.zeros((self.n_total_segs, K), dtype=np.float32)
        for ep, arr in tbl["ep_seg_map"].items():
            lo = int(self.bank.mem_offsets_np[ep])
            ln = int(self.bank.mem_lengths_np[ep])
            seg_lookup[lo : lo + ln] = arr.astype(np.int64)
            if "ep_score_map" in tbl and ep in tbl["ep_score_map"]:
                sc_lookup[lo : lo + ln] = tbl["ep_score_map"][ep].astype(np.float32)

        pair = (torch.from_numpy(seg_lookup).to(self.device), torch.from_numpy(sc_lookup).to(self.device))
        self.tables[table_key] = pair
        return pair

    def gather_experience_indices(
        self,
        demo_eps: np.ndarray,
        M_max: int,
        table_key: str,
        top_r: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gather `(exp_seg_idx (B, M, R), exp_scores (B, M, R))` for a batch of Demo episodes."""
        seg_l, sc_l = self.tables[table_key]
        d_ep_t = torch.from_numpy(demo_eps.astype(np.int64)).to(self.device, non_blocking=True)
        d_lens = self.bank.mem_lengths[d_ep_t]
        d_offs = self.bank.mem_offsets[d_ep_t]
        pos = torch.arange(M_max, device=self.device, dtype=torch.long)[None, :]
        safe_pos = torch.minimum(pos, (d_lens - 1)[:, None])
        mem_idx = d_offs[:, None] + safe_pos  # (B, M)
        idx_r = seg_l[mem_idx, :top_r]        # (B, M, R)
        sc_r = sc_l[mem_idx, :top_r]          # (B, M, R)
        return idx_r, sc_r

    def gather_experience_tensors_from_indices(
        self,
        exp_seg_idx: torch.Tensor,   # (B, M, R)
        exp_scores: torch.Tensor,    # (B, M, R)
        pad_mask: torch.Tensor,      # (B, M) bool
        *,
        need_b: bool = True,
        need_v0: bool = True,
        need_action_prior: bool = False,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Gather experience tensors on GPU from global segment indices `(B, M, R)`."""
        pm = pad_mask.to(device=self.device, dtype=torch.bool)
        b_exp = None
        if need_b:
            b_exp = self.bank.mem_b[exp_seg_idx].float()  # (B, M, R, 4, 768)
            b_exp = b_exp.masked_fill(pm[:, :, None, None, None], 0.0)
        v0_exp = None
        if need_v0:
            v0_exp = self.seg_v0[exp_seg_idx].float()     # (B, M, R, 2, 768)
            v0_exp = v0_exp.masked_fill(pm[:, :, None, None, None], 0.0)
        a10_exp = None
        inter_exp = None
        if need_action_prior:
            a10_exp = self.ap_a10[exp_seg_idx].float()    # (B, M, R, 16, 10)
            a10_exp = a10_exp.masked_fill(pm[:, :, None, None, None], 0.0)
            inter_exp = self.ap_inter[exp_seg_idx].float()  # (B, M, R, 21)
            inter_exp = inter_exp.masked_fill(pm[:, :, None, None], 0.0)
        sc_clean = exp_scores.float().masked_fill(pm[:, :, None], 0.0)
        return {
            "b_exp": b_exp,
            "v0_exp": v0_exp,
            "exp_scores": sc_clean,
            "a10_exp": a10_exp,
            "inter_exp": inter_exp,
        }

    def gather_experience(
        self,
        demo_eps: np.ndarray,
        M_max: int,
        pad_mask: torch.Tensor,
        table_key: str,
        top_r: int,
        *,
        need_b: bool = True,
        need_v0: bool = True,
        need_action_prior: bool = False,
    ) -> Dict[str, Optional[torch.Tensor]]:
        idx_r, sc_r = self.gather_experience_indices(demo_eps, M_max, table_key, top_r)
        return self.gather_experience_tensors_from_indices(
            idx_r,
            sc_r,
            pad_mask,
            need_b=need_b,
            need_v0=need_v0,
            need_action_prior=need_action_prior,
        )
