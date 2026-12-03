"""E24 Phase A Controlled Transfer Bank (5% Action Supervision + Fixed K=8 Donor Pools).

Strict Causal Isolation & Anti-Leakage Guarantees:
  1. Action supervision is strictly limited to the exact 700 S_5% episodes (68,648 starts,
     subset_seed=2201). ZERO U_95% action labels are ever read or supervised.
  2. Every query episode has a fixed K=8 donor array in `self.train_cross_donors[q]`.
     Because `E20TransferBank.sample_epoch_schedule` draws `rng.integers(0, len(pool))`
     with `len(pool) == 8` identically across all Phase A conditions, the pass ordering,
     self-demo mask (2.5%), and slot index draw sequence `k in {0..7}` are 100% BIT-IDENTICAL
     across conditions A, B, C, D, B-Ctrl, D-Ctrl!
  3. Under the same Donor Pool (`S5`, `V100`, or `V100-MatchedU`), G2-NoReuse and G2 Full
     receive BIT-IDENTICAL Donor IDs at every training step.
  4. Oracle-Task donor tables are explicitly gated behind `allow_diagnostic_oracle=True`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn

from e22 import DEFAULT_SELF_RATIO
from e22.data import E22TransferBank
from e22.subsets import SUBSET_MANIFEST_PATH

from . import ACTION_BUDGET_PCT, DEFAULT_SEED, FIXED_DONOR_K


class E24PhaseATransferBank(E22TransferBank):
    """Unified E24 Phase A GPU-resident transfer bank with fixed-K donor tables."""

    def __init__(
        self,
        *,
        encoder: nn.Module,
        method_key: str,
        donor_table_path: Path,
        allow_diagnostic_oracle: bool = False,
        subset_manifest_path: Path = SUBSET_MANIFEST_PATH,
        device: torch.device = torch.device("cuda"),
        self_ratio: float = DEFAULT_SELF_RATIO,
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
        table = torch.load(self.donor_table_path, map_location="cpu", weights_only=False)

        if table.get("uses_u95_actions", True):
            raise PermissionError(f"ANTI-LEAKAGE VIOLATION: {donor_table_path} used U_95% actions!")

        is_oracle = bool(table.get("uses_task_id", False) or table.get("diagnostic_oracle", False))
        if is_oracle and not allow_diagnostic_oracle:
            raise PermissionError(
                f"Donor table {donor_table_path} uses Oracle-Task diagnostic matching (uses_task_id=True). "
                f"Pass --allow-diagnostic-oracle explicitly."
            )

        q_eps = np.asarray(table["query_ep_ids"], dtype=np.int64)
        kept_set = set(int(x) for x in self.kept_train_episode_ids)
        if set(int(x) for x in q_eps.tolist()) != kept_set:
            raise RuntimeError("Donor table query episodes do not match S_5% kept episodes!")

        # Hard anti-leakage check: verify every training query start belongs strictly to S_5%
        for ep in np.unique(self.train_episodes).tolist():
            if int(ep) not in kept_set:
                raise RuntimeError(f"Non-S5 episode {ep} leaked into action-supervised training queries!")

        raw_donor_map: Dict[int, np.ndarray] = table["donor_map"]
        fixed_k = int(table.get("fixed_slot_k", FIXED_DONOR_K))
        new_donors: Dict[int, np.ndarray] = {}
        for q_raw in q_eps:
            q = int(q_raw)
            donors = np.asarray(raw_donor_map[q], dtype=np.int32)
            if len(donors) != fixed_k:
                raise RuntimeError(
                    f"Fixed-K invariant violated for query {q} in {donor_table_path}: "
                    f"got len={len(donors)}, expected K={fixed_k}"
                )
            if np.any(donors == q):
                raise RuntimeError(f"Self-match detected for query {q} in {donor_table_path}!")
            for d_ep in donors:
                if self.episodes[int(d_ep)]["fold"] != "train":
                    raise RuntimeError(f"Non-train donor episode {int(d_ep)} leaked into {donor_table_path}!")
            new_donors[q] = donors

        self.train_cross_donors = new_donors
        self.fixed_slot_k = fixed_k
        self.uses_task_id = bool(table.get("uses_task_id", True))
        self.diagnostic_oracle = bool(table.get("diagnostic_oracle", True))
        self.table_key = str(table["table_key"])
        self.pool_name = str(table["pool_name"])
        self.donor_audit_stats = {
            "table_key": self.table_key,
            "pool_name": self.pool_name,
            "donor_table_path": str(self.donor_table_path),
            "fixed_slot_k": self.fixed_slot_k,
            "uses_task_id": self.uses_task_id,
            "diagnostic_oracle": self.diagnostic_oracle,
            "uses_u95_actions": False,
            "num_queries": len(q_eps),
            "effective_train_starts": int(len(self.train_episodes)),
            "audit_metrics": dict(table.get("audit_metrics", {})),
            "repetition_stats": dict(table.get("repetition_stats", {})),
        }
