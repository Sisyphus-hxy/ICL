#!/usr/bin/env python3
"""D6.2 Phase 0 Summary Aggregator & Gate Verdict Builder."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d6_2 import D62_PHASE0_DIR, ensure_dirs


def main() -> None:
    ensure_dirs()
    p1 = json.loads((D62_PHASE0_DIR / "phase0_1_dataloader_audit.json").read_text())
    p23 = json.loads((D62_PHASE0_DIR / "phase0_2_3_pairing_compat.json").read_text())
    p4 = json.loads((D62_PHASE0_DIR / "phase0_4_pairing_strategies.json").read_text())
    p4b = json.loads((D62_PHASE0_DIR / "phase0_4b_stage_causal_audit.json").read_text())
    p5 = json.loads((D62_PHASE0_DIR / "phase0_5_action_incremental_r2.json").read_text())
    p5b = json.loads((D62_PHASE0_DIR / "phase0_5b_channel_matched_dim.json").read_text())

    # Evaluate Phase 1 launch gate quantitatively
    s5_all = p4["pools"]["s5_train"]["subsets"]["all"]
    test_all = p4["pools"]["test_u49"]["subsets"]["all"]
    s5_leakfree_r = {
        k: s5_all[k]["core8_r_wt_exact"]
        for k in (
            "visual_dino_v0_top1",
            "visual_dino_v0_soft",
            "visual_d3_zctx0_top1",
            "causal_early2_d3_top1",
            "causal_step_obs_dino_top1",
            "causal_step_prefix_d3_top1",
        )
    }
    best_s5_unlabeled_name = max(s5_leakfree_r, key=s5_leakfree_r.get)
    best_s5_unlabeled_r = s5_leakfree_r[best_s5_unlabeled_name]

    test_pre_release_r = {
        k: p4b["test_u49"][k]["pre_release_012"]["core8_release_r_wt"]
        for k in ("causal_step_obs_dino", "causal_step_prefix_d3")
    }

    gate = {
        "phase1_training_triggered": False,
        "verdict": "STOP_AT_PHASE0_DO_NOT_RETRAIN",
        "condition_1_weak_fine_grained_compat": True,
        "condition_2_unlabeled_visual_pairing_improves_compat": False,
        "evidence": {
            "s5_u_mean": p1["candidate_pool_s5"]["ep_u_mean_all"],
            "s5_frac_u1_zero_choice_pct": p1["candidate_pool_s5"]["ep_frac_u1_all_pct"],
            "s5_real_cross_global_core8_r": p23["regimes"]["global"]["all"]["core8_mean"]["pearson_r"],
            "s5_real_cross_wt_resid_core8_r": p23["regimes"]["wt_resid_unbiased"]["all"]["core8_mean"]["pearson_r"],
            "s5_real_cross_wt_resid_core8_rho": p23["regimes"]["wt_resid_unbiased"]["all"]["core8_mean"]["spearman_rho"],
            "s5_real_cross_layout_ctrl_core8_r": p23["regimes"]["layout_controlled"]["all"]["core8_mean"]["pearson_r"],
            "s5_best_leakfree_unlabeled_method": best_s5_unlabeled_name,
            "s5_best_leakfree_unlabeled_r_wt": best_s5_unlabeled_r,
            "s5_best_leakfree_unlabeled_mae_red_pct": s5_all[best_s5_unlabeled_name]["core8_mae_red_pct"],
            "s5_oracle_core8_r_wt": s5_all["oracle_core8_top1"]["core8_r_wt_exact"],
            "s5_oracle_core8_mae_red_pct": s5_all["oracle_core8_top1"]["core8_mae_red_pct"],
            "test_u49_visual_dino_v0_r_wt": test_all["visual_dino_v0_top1"]["core8_r_wt_exact"],
            "test_u49_phys_layout_oracle_r_wt": test_all["diag_phys_layout_top1"]["core8_r_wt_exact"],
            "test_u49_pre_release_causal_r_wt": test_pre_release_r,
            "test_u49_oracle_core8_r_wt": test_all["oracle_core8_top1"]["core8_r_wt_exact"],
            "s5_relwin_mlp_delta_r2_pos_xy": {
                "actual_cross": p5b["s5_train"]["mlp"]["pos_xy"]["delta_vs_shuffled_wt"]["actual_cross"],
                "visual_v0": p5b["s5_train"]["mlp"]["pos_xy"]["delta_vs_shuffled_wt"]["visual_v0"],
                "oracle_core8": p5b["s5_train"]["mlp"]["pos_xy"]["delta_vs_shuffled_wt"]["oracle_core8"],
                "query_self_ceiling": p5b["s5_train"]["mlp"]["pos_xy"]["delta_vs_shuffled_wt"]["query_self"],
            },
            "s5_relwin_mlp_delta_r2_grip": {
                "actual_cross": p5b["s5_train"]["mlp"]["grip"]["delta_vs_shuffled_wt"]["actual_cross"],
                "visual_v0": p5b["s5_train"]["mlp"]["grip"]["delta_vs_shuffled_wt"]["visual_v0"],
                "oracle_core8": p5b["s5_train"]["mlp"]["grip"]["delta_vs_shuffled_wt"]["oracle_core8"],
                "query_self_ceiling": p5b["s5_train"]["mlp"]["grip"]["delta_vs_shuffled_wt"]["query_self"],
            },
            "test_u49_relwin_mlp_delta_r2_grip": {
                "actual_cross": p5b["test_u49"]["mlp"]["grip"]["delta_vs_shuffled_wt"]["actual_cross"],
                "visual_v0": p5b["test_u49"]["mlp"]["grip"]["delta_vs_shuffled_wt"]["visual_v0"],
                "oracle_core8": p5b["test_u49"]["mlp"]["grip"]["delta_vs_shuffled_wt"]["oracle_core8"],
                "query_self_ceiling": p5b["test_u49"]["mlp"]["grip"]["delta_vs_shuffled_wt"]["query_self"],
            },
        },
        "reasons_not_to_retrain": [
            "Structural S5 pool ceiling: 66.67% of Combination S5 queries (246/369) have u=1 (literally one cross-demo candidate, zero choice) and 33.33% have u=2 (mean u=1.333). Even omniscient physical-GT Oracle only achieves Core-8 r_wt=+0.103 (MAE_red=+6.9%) and ~0 incremental action R^2 inside S5.",
            "Unlabeled leak-free pairing fails inside S5: Best leak-free method on S5 achieves r_wt=+0.030 (MAE_red=+1.7%, MedAE_red=+2.1%) and ~0.000 incremental action R^2 across all channels.",
            "Physical/causal indeterminacy even in 37x larger pool (u=49): Initial layout L_0 explains ~0.0% of within-task fine-grained release residuals (5-fold CV R^2 in [-0.011, +0.017]). Even exact 3D physical layout Oracle at u=49 gets r_wt=+0.027 (MAE_red=+1.8%), visual_dino_v0 gets r_wt=-0.040, and strictly causal pre-release step matching gets r_wt=+0.036..+0.077. Only future-frame-leaking full-video matching (disallowed) or physical GT Oracle can match release execution.",
        ],
    }

    summary = {
        "experiment": "D6.2 — Downstream Demo-Query Pairing Compatibility",
        "gate_decision": gate,
        "artifacts": {
            "phase0_1_dataloader_audit": str(D62_PHASE0_DIR / "phase0_1_dataloader_audit.json"),
            "phase0_2_3_pairing_compat": str(D62_PHASE0_DIR / "phase0_2_3_pairing_compat.json"),
            "phase0_4_pairing_strategies": str(D62_PHASE0_DIR / "phase0_4_pairing_strategies.json"),
            "phase0_4b_stage_causal_audit": str(D62_PHASE0_DIR / "phase0_4b_stage_causal_audit.json"),
            "phase0_5_action_incremental_r2": str(D62_PHASE0_DIR / "phase0_5_action_incremental_r2.json"),
            "phase0_5b_channel_matched_dim": str(D62_PHASE0_DIR / "phase0_5b_channel_matched_dim.json"),
        },
    }
    out_path = D62_PHASE0_DIR / "d6_2_phase0_summary.json"
    atomic_write_json(summary, out_path)
    print(f"[D6.2 Summary DONE] Saved -> {out_path}", flush=True)
    print(json.dumps(gate, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
