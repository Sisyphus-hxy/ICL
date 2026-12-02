"""E23 Phase 2 Data Bank: 5% Action-Supervised Queries + Full Video Pool (V_100%) Zero-Task-ID Donors.

Strict Fairness & Anti-Leakage Guarantees:
  1. Action-supervised queries are BIT-IDENTICAL to E22 5% baseline:
       700 S_5% episodes (subset_seed=2201), 68,648 valid query starts.
       ZERO action labels from U_95% (13,295 unlabeled videos) are EVER read or supervised.
  2. Donor pool is the full 13,995 unlabeled training video pool V_100% (excluding self).
  3. Cross-demo donor pairing uses EXCLUSIVELY the precomputed zero-task-id retrieval table
     (`s5_to_v100_<matcher>_s42.pt`), honoring Top-K selection & S5_cal_val No-Match threshold.
  4. Validation fold (1,555 episodes), `action_normalizer`, `(z_mean, s_c)`, `self_ratio=0.025`,
     and fixed 32,178 optimization steps match E22 100%.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from e22.data import E22TransferBank
from e22.subsets import SUBSET_MANIFEST_PATH

from . import ACTION_BUDGET_PCT, DEFAULT_SEED


class E23TransferBank(E22TransferBank):
    """E23 low-label ICL transfer bank with zero-task-id full-video-pool retrieved donors."""

    def __init__(
        self,
        *,
        encoder: nn.Module,
        method_key: str,
        donor_table_path: Path,
        top_k_donors: int = 8,
        use_nomatch_gate: bool = True,
        subset_manifest_path: Path = SUBSET_MANIFEST_PATH,
        device: torch.device = torch.device("cuda"),
        self_ratio: float = 0.025,
        seed: int = DEFAULT_SEED,
        use_bf16: bool = True,
        cache_train_z_self: bool = True,
    ):
        super().__init__(
            encoder=encoder,
            method_key=method_key,
            action_budget_pct=ACTION_BUDGET_PCT,
            subset_manifest_path=subset_manifest_path,
            device=device,
            self_ratio=self_ratio,
            seed=seed,
            use_bf16=use_bf16,
            cache_train_z_self=cache_train_z_self,
        )
        self.donor_table_path = Path(donor_table_path)
        self.top_k_donors = int(top_k_donors)
        self.use_nomatch_gate = bool(use_nomatch_gate)

        # Load strictly zero-task-id, zero-U95-action donor retrieval table
        table = torch.load(self.donor_table_path, map_location="cpu", weights_only=False)
        if table.get("uses_task_id", True):
            raise RuntimeError(f"ANTI-LEAKAGE VIOLATION: donor table {donor_table_path} used task_id!")
        if table.get("uses_u95_actions", True):
            raise RuntimeError(f"ANTI-LEAKAGE VIOLATION: donor table {donor_table_path} used U_95% actions!")

        q_eps = np.asarray(table["query_ep_ids"], dtype=np.int64)
        topk_ids = np.asarray(table["topk_donor_ep_ids"], dtype=np.int64)
        topk_sc = np.asarray(table["topk_scores"], dtype=np.float32)
        tau = float(table["nomatch_ep_tau"])

        kept_set = set(self.kept_train_episode_ids)
        if set(q_eps.tolist()) != kept_set:
            raise RuntimeError("Donor table query episodes do not match S_5% kept episodes!")

        # Build zero-task-id full-video-pool donor map (honoring Top-K and No-Match gate)
        new_donors: Dict[int, np.ndarray] = {}
        n_nomatch = 0
        donor_pool_sizes: List[int] = []
        unique_donors_used: set[int] = set()
        u95_donors_used: set[int] = set()

        k_eff = min(self.top_k_donors, topk_ids.shape[1])
        for i, ep in enumerate(q_eps):
            ep_int = int(ep)
            cands = topk_ids[i, :k_eff]
            scs = topk_sc[i, :k_eff]
            # Guarantee strictly cross-episode
            valid_mask = cands != ep_int
            if self.use_nomatch_gate:
                valid_mask = valid_mask & (scs >= tau)
            passing = cands[valid_mask]
            if len(passing) == 0:
                # Genuine No-Match: omitted from cross_donors -> falls back to self-demo in schedule
                n_nomatch += 1
                donor_pool_sizes.append(0)
            else:
                # Verify every donor belongs strictly to the train fold (ZERO val/test leakage!)
                for d_ep in passing:
                    if self.episodes[int(d_ep)]["fold"] != "train":
                        raise RuntimeError(f"Non-train donor episode {int(d_ep)} leaked into donor table!")
                new_donors[ep_int] = passing.astype(np.int32)
                donor_pool_sizes.append(len(passing))
                for d_ep in passing:
                    d_i = int(d_ep)
                    unique_donors_used.add(d_i)
                    if d_i not in kept_set:
                        u95_donors_used.add(d_i)

        self.train_cross_donors = new_donors
        self.donor_retrieval_stats = {
            "matcher_key": str(table["matcher_key"]),
            "donor_table_path": str(self.donor_table_path),
            "top_k_donors": int(k_eff),
            "use_nomatch_gate": bool(self.use_nomatch_gate),
            "nomatch_ep_tau": round(tau, 5),
            "num_queries": len(q_eps),
            "num_nomatch_queries": int(n_nomatch),
            "nomatch_rate_pct": round(100.0 * n_nomatch / max(len(q_eps), 1), 2),
            "mean_donors_per_query": round(float(np.mean(donor_pool_sizes)), 3),
            "unique_donors_used": len(unique_donors_used),
            "unique_u95_unlabeled_donors_used": len(u95_donors_used),
            "u95_donor_fraction_pct": round(
                100.0 * len(u95_donors_used) / max(len(unique_donors_used), 1), 2
            ),
        }
