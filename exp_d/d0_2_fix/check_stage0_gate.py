#!/usr/bin/env python3
"""Stage 0 Automatic Health Gate & Branching Decision for `d0_2_fix_qknorm`.

Checks:
  1. Interface Health Gate: closed-loop `Sink <= 0.55` AND val `Wrong/Cross >= 1.35x`.
  2. Branching Decision:
       - If `Sink <= 0.55`, `Wrong/Cross >= 1.35x`, and Combination pooled SR >= 34.2% (+3.0 pp vs 31.2%):
         `RUN_CHAIN_SCRATCH` -> update dual-benchmark Scratch anchor, then lock interface for Stage 1.
       - If `Sink <= 0.55`, `Wrong/Cross >= 1.35x`, and Combination pooled SR < 34.2%:
         `SKIP_CHAIN_SCRATCH` -> lock `d0_2_fix_qknorm` interface directly into Stage 1.
       - If `Sink > 0.70`:
         `HARD_FAIL` -> print per-layer ReferenceReader Q/K/V norms, attention entropy, and sink
         gradients and exit with non-zero status.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d0_2_fix import (
    D02_FIX_OUTPUT_DIR,
    D02_ORIG_COMBO_SR_PCT,
    DEFAULT_SEED,
    STAGE0_CHAIN_RERUN_GAIN_PP,
    STAGE0_SINK_HARD_FAIL,
    STAGE0_SINK_HEALTHY_MAX,
    STAGE0_WRONG_CROSS_MIN,
)
from exp_d.d0_2_fix.eval_cl import load_fixed_slim4x4_policy_from_ckpt
from exp_d.d0_2_slim4x4 import D02_OUTPUT_DIR
from exp_d.d0_2_slim4x4.analyze import (
    _load_combo_map,
    _load_pooled,
    paired_mcnemar_and_ci,
    summarize_eval_dir,
    summarize_offline_metrics,
)
from exp_d.d0_2_slim4x4.data_bank import D02P4x4S4Bank


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant-tag", type=str, default="d0_2_fix_qknorm")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    pol_dir = D02_FIX_OUTPUT_DIR / "policies" / args.variant_tag / "combination" / f"seed{args.seed}"
    eval_dir = D02_FIX_OUTPUT_DIR / "eval" / args.variant_tag / "combination" / f"seed{args.seed}"

    offline = summarize_offline_metrics(pol_dir / "metrics.json")
    cl = summarize_eval_dir("combination", eval_dir)

    d02_orig_eval = D02_OUTPUT_DIR / "eval" / "combination" / f"seed{args.seed}"
    fix_pooled = _load_pooled(_load_combo_map, eval_dir, ("default", "shifted"))
    orig_pooled = _load_pooled(_load_combo_map, d02_orig_eval, ("default", "shifted"))
    vs_orig = paired_mcnemar_and_ci(fix_pooled, orig_pooled)

    cl_sink = cl.get("mean_sink_mass")
    val_sink = offline.get("val_sink_mass")
    wrong_r = offline.get("wrong_demo_ratio")
    pooled_sr = cl.get("pooled_def_shf")

    assert cl_sink is not None and wrong_r is not None and pooled_sr is not None, (
        f"Missing required Stage 0 metrics: cl_sink={cl_sink}, wrong_r={wrong_r}, pooled_sr={pooled_sr}"
    )

    gain_pp = round(float(pooled_sr) - D02_ORIG_COMBO_SR_PCT, 2)
    diag_path = pol_dir / "reader_diagnostics.json"
    reader_diag = json.loads(diag_path.read_text()) if diag_path.is_file() else None

    if cl_sink > STAGE0_SINK_HARD_FAIL:
        decision = "HARD_FAIL_SINK_GT_070"
        gate_passed = False
    elif cl_sink <= STAGE0_SINK_HEALTHY_MAX and wrong_r >= STAGE0_WRONG_CROSS_MIN:
        gate_passed = True
        if gain_pp >= STAGE0_CHAIN_RERUN_GAIN_PP:
            decision = "PASS_RUN_CHAIN_SCRATCH"
        else:
            decision = "PASS_SKIP_CHAIN_SCRATCH"
    else:
        decision = "FAIL_HEALTH_GATE"
        gate_passed = False

    if (not gate_passed) and (reader_diag is None) and (pol_dir / "best.pt").is_file():
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        policy, _ = load_fixed_slim4x4_policy_from_ckpt(pol_dir / "best.pt", device=dev)
        bank = D02P4x4S4Bank(benchmark="combination", device=dev)
        bc = next(bank.iter_val_batches("cross_a", 64, max_samples=64))
        reader_diag = policy.diagnose_reader(
            obs_4x4=bc["obs_4x4"],
            demo_chunks=bc["demo_chunks"],
            demo_frame_pad=bc["demo_frame_pad"],
            chunk_pad_mask=bc["chunk_pad_mask"],
            actions_10d=bc["actions_10d"],
        )
        diag_path.write_text(json.dumps(reader_diag, indent=2) + "\n")

    report: Dict[str, Any] = {
        "variant_tag": args.variant_tag,
        "seed": args.seed,
        "offline": offline,
        "closed_loop": cl,
        "vs_d0_2_orig_mcnemar": vs_orig,
        "gain_vs_d0_2_orig_pp": gain_pp,
        "gate_thresholds": {
            "sink_healthy_max": STAGE0_SINK_HEALTHY_MAX,
            "sink_hard_fail": STAGE0_SINK_HARD_FAIL,
            "wrong_cross_min": STAGE0_WRONG_CROSS_MIN,
            "chain_rerun_gain_pp": STAGE0_CHAIN_RERUN_GAIN_PP,
        },
        "gate_passed": gate_passed,
        "decision": decision,
        "reader_diagnostics": reader_diag,
    }
    out_p = D02_FIX_OUTPUT_DIR / f"stage0_gate_{args.variant_tag}.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")

    print("=" * 80)
    print(f"[Stage 0 Gate | {args.variant_tag}] decision = {decision}")
    print(
        f"  Closed-Loop Combo SR: pooled={pooled_sr:.2f}% (default={cl.get('default')}%, "
        f"shifted={cl.get('shifted')}%, CF={cl.get('counterfactual')}%, no_demo={cl.get('no_demo')}%)"
    )
    print(
        f"  vs D0_2 Orig (31.2%): delta={gain_pp:+.2f} pp (McNemar p={vs_orig.get('mcnemar_p'):.4g}, "
        f"n10/n01={vs_orig.get('n10_a_only')}/{vs_orig.get('n01_b_only')})"
    )
    print(
        f"  Interface Health    : CL Sink={cl_sink:.4f} (Val Sink={val_sink:.4f}, gate <= {STAGE0_SINK_HEALTHY_MAX}) | "
        f"Wrong/Cross={wrong_r:.3f}x (gate >= {STAGE0_WRONG_CROSS_MIN}x) | "
        f"Best Val Cross MSE10={offline.get('best_val_cross_mse10')}"
    )
    print(f"  Failure Breakdown   : {cl.get('failure_types_def_shf')}")
    print(f"  Saved gate report   : {out_p}")
    if reader_diag is not None:
        print("  [ReferenceReader Per-Layer Diagnostics]")
        print(
            f"    md_std={reader_diag['md_reader_std']} hq_std={reader_diag['hq_reader_std']} "
            f"alpha_m={reader_diag['alpha_m']} sink_param_norm={reader_diag['sink_param_norm']} "
            f"sink_grad_norm={reader_diag['sink_grad_norm']}"
        )
        for ld in reader_diag["layers"]:
            print(
                f"    Layer {ld['layer']}: Q_pre={ld['q_pre_norm']} K_pre={ld['k_pre_norm']} "
                f"(K_sink={ld['k_sink_pre_norm']} K_demo={ld['k_demo_pre_norm']}) "
                f"Q_post={ld['q_post_norm']} K_post={ld['k_post_norm']} "
                f"V={ld['v_norm']} (V_sink={ld['v_sink_norm']} V_demo={ld['v_demo_norm']}) "
                f"H={ld['attn_entropy']} sink={ld['sink_mass']}"
            )
    print("=" * 80, flush=True)

    if not gate_passed:
        sys.exit(2)


if __name__ == "__main__":
    main()
