#!/usr/bin/env python3
"""Unified Quantitative Report Generator (`D1_REPORT.md` and `outputs/d1_summary.json`).

Aggregates:
  - Stage 0 (`d0_2_fix_qknorm`) Combination (+ optional Goal Chain Scratch anchor if rerun)
  - Stage 1 (`D1`) Arm 1 (`d1_4x4_parity_single`) and Arm 2 (`d1_4x4_parity_cross`)
    offline encoder gates (parity error, eval_std, eRank, zero-shot X-Ray on z_ctx/z_op/q_m,
    Arm 2 u_mean / u>0.05 / DD) and downstream validation gates (Val Sink, Wrong/Cross, Val Cross MSE10)
  - Dual-benchmark `N=1,000` aligned closed-loop SR (`default + shifted`), `CF`, `no_demo`,
    `mean_max_w`, `Sink`, and failure distributions (`wb / wp / ng` on Combination;
    `s1_timeout / s1_reg / wt / grasp_no_sg / ng` on Goal Chain)
  - Paired exact two-sided McNemar p-values + 95% bootstrap CIs:
      * Arm 2 vs Arm 1
      * Arm 1 / Arm 2 vs Stage 0 Scratch anchor
      * Arm 1 / Arm 2 vs D0_2 original
      * Arm 1 / Arm 2 vs CLIP E42 Rel-Reuse-v2 (16f)
      * Stage 0 vs D0_2 original
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d0_2_fix import D02_FIX_OUTPUT_DIR
from exp_d.d0_2_slim4x4 import D02_OUTPUT_DIR
from exp_d.d0_2_slim4x4.analyze import (
    D0_ROOT_OUT,
    D01_ROOT_OUT,
    E22_CLIP_EVAL,
    E22_CLIP_POL,
    E31_CLIP_EVAL,
    E31_CLIP_POL,
    E34_CL,
    E42_CL,
    _fmt_opt,
    _fmt_opt_pct,
    _fmt_p,
    _load_chain_map,
    _load_combo_map,
    _load_json,
    _load_pooled,
    paired_mcnemar_and_ci,
    summarize_eval_dir,
    summarize_offline_metrics,
)
from exp_d.d1_4x4_parity import ARM1_NAME, ARM2_NAME, D1_OUTPUT_DIR, D1_ROOT, DEFAULT_SEED


def _fmt_float(val: Any, nd: int = 4, suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{float(val):.{nd}f}{suffix}"


def _compare_pair(
    loader,
    label_a: str,
    dir_a: Path,
    label_b: str,
    dir_b: Path,
) -> Dict[str, Any]:
    pa = _load_pooled(loader, dir_a, ("default", "shifted"))
    pb = _load_pooled(loader, dir_b, ("default", "shifted"))
    return {
        "comparison": f"{label_a} vs {label_b}",
        "pooled": paired_mcnemar_and_ci(pa, pb),
        "default": paired_mcnemar_and_ci(loader(dir_a, "default"), loader(dir_b, "default")),
        "shifted": paired_mcnemar_and_ci(loader(dir_a, "shifted"), loader(dir_b, "shifted")),
        "counterfactual": paired_mcnemar_and_ci(
            loader(dir_a, "counterfactual"), loader(dir_b, "counterfactual")
        ),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()
    seed = int(args.seed)

    # Paths
    s0_variant = "d0_2_fix_qknorm"
    s0_gate = _load_json(D02_FIX_OUTPUT_DIR / f"stage0_gate_{s0_variant}.json") or {}
    s0_pol = {
        bm: D02_FIX_OUTPUT_DIR / "policies" / s0_variant / bm / f"seed{seed}"
        for bm in ("combination", "chain")
    }
    s0_eval = {
        bm: D02_FIX_OUTPUT_DIR / "eval" / s0_variant / bm / f"seed{seed}"
        for bm in ("combination", "chain")
    }
    has_s0_chain = (s0_eval["chain"] / "default" / "rollout_results.csv").is_file()

    d02_pol = {
        bm: D02_OUTPUT_DIR / "policies" / bm / f"seed{seed}" for bm in ("combination", "chain")
    }
    d02_eval = {
        bm: D02_OUTPUT_DIR / "eval" / bm / f"seed{seed}" for bm in ("combination", "chain")
    }

    d1_pre = {
        ARM1_NAME: D1_OUTPUT_DIR / "pretrain" / ARM1_NAME / f"seed{seed}",
        ARM2_NAME: D1_OUTPUT_DIR / "pretrain" / ARM2_NAME / f"seed{seed}",
    }
    d1_pol = {
        arm: {
            bm: D1_OUTPUT_DIR / "policies" / arm / bm / f"seed{seed}"
            for bm in ("combination", "chain")
        }
        for arm in (ARM1_NAME, ARM2_NAME)
    }
    d1_eval = {
        arm: {
            bm: D1_OUTPUT_DIR / "eval" / arm / bm / f"seed{seed}"
            for bm in ("combination", "chain")
        }
        for arm in (ARM1_NAME, ARM2_NAME)
    }

    # Scratch anchor per benchmark: Stage 0 if run for that benchmark, otherwise D0_2 original
    scratch_anchor_label = {
        "combination": "Stage 0 d0_2_fix_qknorm Scratch (44.7M)",
        "chain": (
            "Stage 0 d0_2_fix_qknorm Scratch (44.7M)"
            if has_s0_chain
            else "D0_2 Slim 4x4 Scratch (44.7M, Chain Anchor)"
        ),
    }
    scratch_anchor_eval = {
        "combination": s0_eval["combination"],
        "chain": s0_eval["chain"] if has_s0_chain else d02_eval["chain"],
    }

    d01_p4x4_eval = D01_ROOT_OUT / "p4x4_s4" / "eval" / "combination" / f"seed{seed}"

    # Pretraining offline gates
    pretrain_gates = {
        arm: {
            "config": _load_json(d1_pre[arm] / "pretrain_config.json"),
            "gate": _load_json(d1_pre[arm] / "offline_gate.json"),
            "export": _load_json(d1_pre[arm] / "export_info.json"),
            "metrics": _load_json(d1_pre[arm] / "pretrain_metrics.json"),
        }
        for arm in (ARM1_NAME, ARM2_NAME)
    }

    # Downstream offline validation summaries
    offline: Dict[str, Dict[str, Any]] = {"combination": {}, "chain": {}}
    for bm in ("combination", "chain"):
        offline[bm]["d1_arm2_cross"] = summarize_offline_metrics(
            d1_pol[ARM2_NAME][bm] / "metrics.json"
        )
        offline[bm]["d1_arm1_single"] = summarize_offline_metrics(
            d1_pol[ARM1_NAME][bm] / "metrics.json"
        )
        if (s0_pol[bm] / "metrics.json").is_file():
            offline[bm]["stage0_qknorm"] = summarize_offline_metrics(s0_pol[bm] / "metrics.json")
        offline[bm]["d0_2_orig"] = summarize_offline_metrics(d02_pol[bm] / "metrics.json")
        if bm == "combination":
            offline[bm]["clip_scratch_e31"] = summarize_offline_metrics(
                E31_CLIP_POL / "metrics.json"
            )
        else:
            offline[bm]["clip_scratch_e22"] = summarize_offline_metrics(
                E22_CLIP_POL / "metrics.json", is_e22=True
            )

    # Closed-loop method registry
    arm1_lbl = f"D1 Arm 1 ({ARM1_NAME}, 44.7M)"
    arm2_lbl = f"D1 Arm 2 ({ARM2_NAME}, 44.7M)"
    s0_lbl = "Stage 0 d0_2_fix_qknorm Scratch (44.7M)"
    d02_lbl = "D0_2 Slim 4x4 Scratch Orig (44.7M)"
    e42_lbl = "CLIP E42 Rel-Reuse-v2 16f (156.1M)"

    methods_by_bm: Dict[str, List[Tuple[str, Path]]] = {
        "combination": [
            (arm2_lbl, d1_eval[ARM2_NAME]["combination"]),
            (arm1_lbl, d1_eval[ARM1_NAME]["combination"]),
            (s0_lbl, s0_eval["combination"]),
            (d02_lbl, d02_eval["combination"]),
            ("D0_1 Full 4x4 Scratch (152.3M)", d01_p4x4_eval),
            ("CLIP BPP_Scratch (E31, 154.3M)", E31_CLIP_EVAL),
            ("E34-D (CLIP Pretrained, 156.1M)", E34_CL / "combination/eval/D_multi_domainmean/seed_42"),
            (e42_lbl, E42_CL / "combination_rel_reuse_v2_vanilla5"),
        ],
        "chain": (
            [
                (arm2_lbl, d1_eval[ARM2_NAME]["chain"]),
                (arm1_lbl, d1_eval[ARM1_NAME]["chain"]),
            ]
            + ([(s0_lbl, s0_eval["chain"])] if has_s0_chain else [])
            + [
                (d02_lbl, d02_eval["chain"]),
                ("CLIP BPP_Scratch (E22, 154.3M)", E22_CLIP_EVAL),
                ("D0 Arm 1 Slim Patch Scratch (49.0M)", D0_ROOT_OUT / "eval/d0_bpp_e2e_s5/chain/seed42"),
                ("E34-D (CLIP Pretrained, 156.1M)", E34_CL / "chain/eval/D_multi_domainmean/seed_42"),
                (e42_lbl, E42_CL / "chain_rel_reuse_v2_vanilla5"),
            ]
        ),
    }

    closed_loop: Dict[str, Dict[str, Any]] = {}
    paired_stats: Dict[str, List[Dict[str, Any]]] = {}

    for bm in ("combination", "chain"):
        loader = _load_combo_map if bm == "combination" else _load_chain_map
        closed_loop[bm] = {
            lbl: summarize_eval_dir(bm, pth) for lbl, pth in methods_by_bm[bm]
        }

        e42_dir = (
            E42_CL / "combination_rel_reuse_v2_vanilla5"
            if bm == "combination"
            else E42_CL / "chain_rel_reuse_v2_vanilla5"
        )
        comps: List[Dict[str, Any]] = [
            _compare_pair(loader, "D1 Arm 2 (cross)", d1_eval[ARM2_NAME][bm], "D1 Arm 1 (single)", d1_eval[ARM1_NAME][bm]),
            _compare_pair(loader, "D1 Arm 2 (cross)", d1_eval[ARM2_NAME][bm], scratch_anchor_label[bm], scratch_anchor_eval[bm]),
            _compare_pair(loader, "D1 Arm 1 (single)", d1_eval[ARM1_NAME][bm], scratch_anchor_label[bm], scratch_anchor_eval[bm]),
        ]
        if scratch_anchor_eval[bm] != d02_eval[bm]:
            comps.append(
                _compare_pair(loader, "D1 Arm 2 (cross)", d1_eval[ARM2_NAME][bm], d02_lbl, d02_eval[bm])
            )
            comps.append(
                _compare_pair(loader, "D1 Arm 1 (single)", d1_eval[ARM1_NAME][bm], d02_lbl, d02_eval[bm])
            )
            comps.append(
                _compare_pair(loader, s0_lbl, s0_eval[bm], d02_lbl, d02_eval[bm])
            )
        comps.append(
            _compare_pair(loader, "D1 Arm 2 (cross)", d1_eval[ARM2_NAME][bm], e42_lbl, e42_dir)
        )
        comps.append(
            _compare_pair(loader, "D1 Arm 1 (single)", d1_eval[ARM1_NAME][bm], e42_lbl, e42_dir)
        )
        paired_stats[bm] = comps

    summary: Dict[str, Any] = {
        "seed": seed,
        "stage0_gate": s0_gate,
        "stage0_chain_rerun": has_s0_chain,
        "pretrain": {
            arm: {
                "config": pretrain_gates[arm]["config"],
                "gate": pretrain_gates[arm]["gate"],
                "export": pretrain_gates[arm]["export"],
                "wall_min": round(
                    float((pretrain_gates[arm]["metrics"] or {}).get("elapsed_sec", 0.0)) / 60.0, 1
                )
                if pretrain_gates[arm]["metrics"]
                else None,
                "peak_vram_gib": (pretrain_gates[arm]["metrics"] or {}).get("peak_vram_gib"),
            }
            for arm in (ARM1_NAME, ARM2_NAME)
        },
        "offline": offline,
        "closed_loop": closed_loop,
        "paired_stats": paired_stats,
    }

    D1_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = D1_OUTPUT_DIR / "d1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    # Build neutral, objective Markdown report
    lines: List[str] = []
    w = lines.append
    w("# D1 Report: Stage 0 Interface Fix (`d0_2_fix_qknorm`) & 44.7M Time-Reversal Parity Pretraining")
    w("")
    w("## 1. Protocol & Architecture Summary")
    w("- **Global Protocol**: Single seed (`seed=42`), strict `W=0` (independent 16-frame chunks at stride-4 from `caches/dinov2_reg_b14_s4_p4x4_liberogen`), 5% `S5` splits (Combination `369` eps / `20K` steps; Goal Chain `700` eps / `32,178` steps), `K=8` same-task donor pool, pure diffusion loss `L_diff` (no `L_align`), and unmodified official MuJoCo evaluation harnesses (`e30.eval_combination_cl` `seed_base=2000`; `e21.eval_closed_loop` `seed_base=1000`, `N=1,000` `default + shifted`, plus `counterfactual` and `no_demo`).")
    w("- **Stage 0 Locked Downstream Interface (`d0_2_fix_qknorm`, `44.68M` E2E / `37.58M` downstream trainable)**: Retains `demo_in_norm (LayerNorm)` with learnable output scale `alpha_m` (init `0.1`), applies per-head `QK-RMSNorm (head_dim=48, weight init 1.0)` in all 4 `ReferenceReader` cross-attention layers, and unbinds query-side `(frame, cam, 4x4)` positional embeddings from `AnchorPromptPooler4x4`.")
    w("- **Stage 1 Unlabeled Pretraining (`exp_d/d1_4x4_parity`)**: `16,000` steps (`B=256` trajectories x adjacent `(m, m+1)` = `N=512` chunks/step, `BF16` forward + `FP32` loss, `dropout=0.0`) on 100% unlabeled LIBERO-Gen train videos (`combination` train `6,090` + `chain` train `13,995` = `20,085` videos, zero actions, zero task labels). Auxiliary heads (`G_psi`, `H_omega`, and Arm 2's disposable `g_phi`) are discarded prior to frozen `(4, 768)` cache export.")
    w("")

    # Stage 0 summary
    w("## 2. Stage 0 Health Gate (`d0_2_fix_qknorm`)")
    if s0_gate:
        s0_cl = s0_gate.get("closed_loop") or {}
        s0_off = s0_gate.get("offline") or {}
        s0_mc = s0_gate.get("vs_d0_2_orig_mcnemar") or {}
        w(
            f"- **Decision**: `{s0_gate.get('decision')}` (`gate_passed={s0_gate.get('gate_passed')}`, "
            f"Goal Chain Scratch rerun: `{has_s0_chain}`)."
        )
        w(
            f"- **Interface Health**: Closed-loop `Sink` dropped from `0.9920` (`D0_2` orig) to "
            f"**`{s0_cl.get('mean_sink_mass')}`** (Val `Sink={s0_off.get('val_sink_mass')}`, gate `<= 0.55`); "
            f"Val `Wrong/Cross = {s0_off.get('wrong_demo_ratio')}x` (gate `>= 1.35x`); "
            f"`Best Val Cross MSE10 = {s0_off.get('best_val_cross_mse10')}`."
        )
        w(
            f"- **Combination Closed-Loop (`N=1,000`)**: Pooled SR = **`{s0_cl.get('pooled_def_shf')}%`** "
            f"(default `{s0_cl.get('default')}%`, shifted `{s0_cl.get('shifted')}%`, CF `{s0_cl.get('counterfactual')}%`, "
            f"no_demo `{s0_cl.get('no_demo')}%`), delta vs `D0_2` orig (`31.2%`) = `{s0_gate.get('gain_vs_d0_2_orig_pp'):+.2f} pp` "
            f"(paired McNemar `p = {_fmt_p(s0_mc.get('mcnemar_p', 1.0))}`)."
        )
    w("")

    # Stage 1 Gate 1: Offline Encoder Gates & Zero-Shot X-Ray
    w("## 3. Stage 1 Offline Encoder Gate (`16K` `.eval()`) & Zero-Shot Combination X-Ray")
    w("| Arm | Parity Err (`<1e-4`) | Static Err | `eval_std(z_ctx)` (`>=0.80`) | `eval_std(z_op)` (`>=0.80`) | `eRank_cov(z_op)` (`>=60`) | `eRank_svd(z_op)` | `eRank_cov(z_ctx)` | Wall Time | Peak VRAM | Gate |")
    w("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for arm, lbl in ((ARM1_NAME, "Arm 1 (`single`)"), (ARM2_NAME, "Arm 2 (`cross`)")):
        g = (pretrain_gates[arm]["gate"] or {})
        m = summary["pretrain"][arm]
        if not g:
            continue
        w(
            f"| {lbl} | `{g['max_parity_err_l2']:.2e}` | `{g['max_static_err_l2']:.2e}` | "
            f"{g['eval_std_ctx_pooled']:.4f} | {g['eval_std_op_pooled']:.4f} | "
            f"{g['erank_op_cov']:.2f} | {g['erank_op_svd']:.2f} | {g['erank_ctx_cov']:.2f} | "
            f"{_fmt_opt(m.get('wall_min'), 'm')} | {_fmt_opt(m.get('peak_vram_gib'), ' GiB')} | "
            f"{'PASS' if g.get('all_gates_passed') else 'FAIL'} |"
        )
    w("")

    w("### Combination Zero-Shot X-Ray (`test -> val` Unseen-10 & `val -> val` LOO)")
    w("| Arm | Feature | Split | `Pick->A @1` ↑ | `Trans->B @1` ↑ | `Trans->B @5` ↑ | `Trans A_leak` ↓ | `Place->B @1` ↑ |")
    w("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for arm, lbl in ((ARM1_NAME, "Arm 1 (`single`)"), (ARM2_NAME, "Arm 2 (`cross`)")):
        g = pretrain_gates[arm]["gate"] or {}
        for split_key, split_lbl in (("xray_combo_test_to_val", "test->val"), ("xray_combo_val_loo", "val LOO")):
            xd = g.get(split_key) or {}
            for rk, xv in xd.items():
                w(
                    f"| {lbl} | `{rk}` | {split_lbl} | {xv['pick_a_at1']:.1f}% | "
                    f"{xv['trans_b_at1']:.1f}% | {xv['trans_b_at5']:.1f}% | "
                    f"{xv['trans_a_leak']:.1f}% | {xv['place_b_at1']:.1f}% |"
                )
    w("")

    arm2_g = (pretrain_gates[ARM2_NAME]["gate"] or {}).get("arm2_reuse_diagnostics")
    if arm2_g:
        tr_tail = arm2_g.get("train_tail_reuse_stats") or {}
        w("### Arm 2 Cross-Demo Reuse Diagnostics (`u_mean`, `u > 0.05`, `DD = mean(err_neg) / mean(err_cross)`)")
        w(
            f"- **Held-out Combination Val (`16K .eval()`)**: `u_mean = {arm2_g['val_u_mean']:.4f}`, "
            f"`u > 0.05 = {100*arm2_g['val_u_gt_005']:.1f}%`, "
            f"`DD = {arm2_g['val_dd']:.4f}` "
            f"(`err_cross = {arm2_g['val_err_cross']:.5f}`, `err_neg = {arm2_g['val_err_neg']:.5f}`, `err_null = {arm2_g['val_err_null']:.5f}`)."
        )
        if tr_tail:
            w(
                f"- **Training Final Window (`steps 15.5K–16K`)**: `u_mean = {tr_tail.get('u_mean')}`, "
                f"`u > 0.05 = {100*float(tr_tail.get('u_gt_005', 0)):.1f}%`, "
                f"`DD = {tr_tail.get('dd_ratio')}` "
                f"(`err_cross = {tr_tail.get('err_cross')}`, `err_neg = {tr_tail.get('err_neg')}`, `neg_valid = {100*float(tr_tail.get('neg_valid_frac', 0)):.1f}%`)."
            )
        w("")

    # Stage 1 Gate 2: Downstream Offline Validation
    w("## 4. Downstream 5% S5 Offline Validation Gate (`Val Sink <= 0.55`, `Wrong/Cross >= 1.25x`)")
    w("| Benchmark | Method | Trainable Params | Best Step | Best Val Cross MSE10 ↓ | Wrong/Cross ↑ | NoDemo/Cross ↑ | Val Grip Acc ↑ | Val `max_w` | Val Sink | Wall Time | Peak VRAM |")
    w("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    off_rows = [
        ("combination", "d1_arm2_cross", "**D1 Arm 2 (`cross`)**", "37.58M (+7.40M frz)"),
        ("combination", "d1_arm1_single", "**D1 Arm 1 (`single`)**", "37.58M (+7.40M frz)"),
        ("combination", "stage0_qknorm", "Stage 0 `d0_2_fix_qknorm`", "44.68M"),
        ("combination", "d0_2_orig", "D0_2 Slim 4x4 Orig", "44.67M"),
        ("combination", "clip_scratch_e31", "CLIP BPP_Scratch (E31)", "154.34M"),
        ("chain", "d1_arm2_cross", "**D1 Arm 2 (`cross`)**", "37.58M (+7.40M frz)"),
        ("chain", "d1_arm1_single", "**D1 Arm 1 (`single`)**", "37.58M (+7.40M frz)"),
        ("chain", "stage0_qknorm", "Stage 0 `d0_2_fix_qknorm`", "44.68M"),
        ("chain", "d0_2_orig", "D0_2 Slim 4x4 Orig", "44.67M"),
        ("chain", "clip_scratch_e22", "CLIP BPP_Scratch (E22)", "154.34M"),
    ]
    for bm, key, lbl, pm in off_rows:
        o = offline[bm].get(key) or {}
        if not o:
            continue
        w(
            f"| {bm} | {lbl} | {pm} | {_fmt_opt(o.get('best_step'))} | "
            f"{_fmt_opt(o.get('best_val_cross_mse10'))} | {_fmt_opt(o.get('wrong_demo_ratio'), 'x')} | "
            f"{_fmt_opt(o.get('no_demo_ratio'), 'x')} | {_fmt_opt_pct(o.get('grip_sign_acc_pct'))} | "
            f"{_fmt_opt(o.get('val_max_w'))} | {_fmt_opt(o.get('val_sink_mass'))} | "
            f"{_fmt_opt(o.get('wall_min'), 'm')} | {_fmt_opt(o.get('peak_vram_gib'), ' GiB')} |"
        )
    w("")

    # Closed-Loop: Combination
    w("## 5. Closed-Loop Results: LIBERO-Gen Spatial Combination Unseen-10 (`seed_base=2000`, `N=1,000`)")
    w("| Method | Default (500) ↑ | Shifted (500) ↑ | **Pooled Mean (N=1,000) ↑** | CF (200) ↓ | No-Demo (200) | `mean_max_w` | Sink | `wb` | `wp` | `ng` |")
    w("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for lbl, _ in methods_by_bm["combination"]:
        r = closed_loop["combination"][lbl]
        if not r.get("pooled_def_shf") and r.get("pooled_def_shf") != 0.0:
            continue
        ft = r.get("failure_types_def_shf") or {}
        bold = "**" if lbl.startswith(("D1 ", "Stage 0")) else ""
        w(
            f"| {bold}{lbl}{bold} | {_fmt_opt_pct(r.get('default'))} | {_fmt_opt_pct(r.get('shifted'))} | "
            f"**{_fmt_opt_pct(r.get('pooled_def_shf'))}** | {_fmt_opt_pct(r.get('counterfactual'))} | "
            f"{_fmt_opt_pct(r.get('no_demo'))} | {_fmt_opt(r.get('mean_max_w'))} | "
            f"{_fmt_opt(r.get('mean_sink_mass'))} | {_fmt_opt(ft.get('wrong_bowl_grasped', 0) if ft else None)} | "
            f"{_fmt_opt(ft.get('grasped_wrong_place_or_drop', 0) if ft else None)} | "
            f"{_fmt_opt(ft.get('never_grasped_approach_fail', 0) if ft else None)} |"
        )
    w("")
    w("### Paired Exact Two-Sided McNemar & 95% Bootstrap CIs (`combination`, `N=1,000` `default + shifted`)")
    w("| Comparison (`A vs B`) | A SR | B SR | Diff (pp) | 95% CI (pp) | `n10 / n01` | McNemar `p` | Default Δ | Shifted Δ |")
    w("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for c in paired_stats["combination"]:
        sp, sd, ss = c["pooled"], c["default"], c["shifted"]
        if sp.get("n", 0) == 0:
            continue
        w(
            f"| {c['comparison']} | {sp['a_sr_pct']:.2f}% | {sp['b_sr_pct']:.2f}% | "
            f"{sp['diff_pp']:+.2f} | [{sp['ci95_lo']:+.2f}, {sp['ci95_hi']:+.2f}] | "
            f"{sp['n10_a_only']} / {sp['n01_b_only']} | {_fmt_p(sp['mcnemar_p'])} | "
            f"{sd.get('diff_pp', 0):+.2f} | {ss.get('diff_pp', 0):+.2f} |"
        )
    w("")

    # Per-task Combination table
    w("### Per-Task Pooled SR (`default + shifted`, 100 trials/task) — `combination`")
    a2_pt = closed_loop["combination"][arm2_lbl].get("per_task_pooled_pct") or {}
    a1_pt = closed_loop["combination"][arm1_lbl].get("per_task_pooled_pct") or {}
    s0_pt = closed_loop["combination"][s0_lbl].get("per_task_pooled_pct") or {}
    d02_pt = closed_loop["combination"][d02_lbl].get("per_task_pooled_pct") or {}
    e42_pt = closed_loop["combination"][e42_lbl].get("per_task_pooled_pct") or {}
    w("| Unseen Test Task | **D1 Arm 2 (`cross`)** | **D1 Arm 1 (`single`)** | Stage 0 Scratch | D0_2 Orig | CLIP E42 (156.1M) |")
    w("| --- | ---: | ---: | ---: | ---: | ---: |")
    for t in sorted(set(a2_pt.keys()) | set(a1_pt.keys()) | set(s0_pt.keys())):
        w(
            f"| `{t}` | **{a2_pt.get(t, 0.0):.1f}%** | **{a1_pt.get(t, 0.0):.1f}%** | "
            f"{s0_pt.get(t, 0.0):.1f}% | {d02_pt.get(t, 0.0):.1f}% | {e42_pt.get(t, 0.0):.1f}% |"
        )
    w("")

    # Closed-Loop: Goal Chain
    w("## 6. Closed-Loop Results: LIBERO-Gen Goal Chain (`seed_base=1000`, `N=1,000`)")
    w("| Method | Default (500) ↑ | Shifted (500) ↑ | **Pooled Mean (N=1,000) ↑** | CF DFR (500) ↑ | CF OrigSR ↓ | No-Demo (200) | `mean_max_w` | Sink | `s1_timeout` | `s1_reg` | `wt` | `grasp_no_sg` | `ng` |")
    w("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for lbl, _ in methods_by_bm["chain"]:
        r = closed_loop["chain"][lbl]
        if not r.get("pooled_def_shf") and r.get("pooled_def_shf") != 0.0:
            continue
        ft = r.get("failure_types_def_shf") or {}
        bold = "**" if lbl.startswith(("D1 ", "Stage 0")) else ""
        w(
            f"| {bold}{lbl}{bold} | {_fmt_opt_pct(r.get('default'))} | {_fmt_opt_pct(r.get('shifted'))} | "
            f"**{_fmt_opt_pct(r.get('pooled_def_shf'))}** | {_fmt_opt_pct(r.get('cf_dfr', r.get('counterfactual')))} | "
            f"{_fmt_opt_pct(r.get('cf_orig_sr'))} | {_fmt_opt_pct(r.get('no_demo'))} | "
            f"{_fmt_opt(r.get('mean_max_w'))} | {_fmt_opt(r.get('mean_sink_mass'))} | "
            f"{_fmt_opt(ft.get('step1_only_timeout', 0) if ft else None)} | "
            f"{_fmt_opt(ft.get('step1_regressed', 0) if ft else None)} | "
            f"{_fmt_opt(ft.get('wrong_task_executed', 0) if ft else None)} | "
            f"{_fmt_opt(ft.get('grasped_no_subgoal', 0) if ft else None)} | "
            f"{_fmt_opt(ft.get('never_grasped_or_approach_fail', 0) if ft else None)} |"
        )
    w("")
    w("### Paired Exact Two-Sided McNemar & 95% Bootstrap CIs (`chain`, `N=1,000` `default + shifted`)")
    w("| Comparison (`A vs B`) | A SR | B SR | Diff (pp) | 95% CI (pp) | `n10 / n01` | McNemar `p` | Default Δ | Shifted Δ | CF DFR Δ |")
    w("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for c in paired_stats["chain"]:
        sp, sd, ss, sc = c["pooled"], c["default"], c["shifted"], c["counterfactual"]
        if sp.get("n", 0) == 0:
            continue
        w(
            f"| {c['comparison']} | {sp['a_sr_pct']:.2f}% | {sp['b_sr_pct']:.2f}% | "
            f"{sp['diff_pp']:+.2f} | [{sp['ci95_lo']:+.2f}, {sp['ci95_hi']:+.2f}] | "
            f"{sp['n10_a_only']} / {sp['n01_b_only']} | {_fmt_p(sp['mcnemar_p'])} | "
            f"{sd.get('diff_pp', 0):+.2f} | {ss.get('diff_pp', 0):+.2f} | {sc.get('diff_pp', 0):+.2f} |"
        )
    w("")

    # Per-task Goal Chain table
    w("### Per-Task Pooled SR (`default + shifted`, 100 trials/task) — `chain`")
    a2_gt = closed_loop["chain"][arm2_lbl].get("per_task_pooled_pct") or {}
    a1_gt = closed_loop["chain"][arm1_lbl].get("per_task_pooled_pct") or {}
    d02_gt = closed_loop["chain"][d02_lbl].get("per_task_pooled_pct") or {}
    e42_gt = closed_loop["chain"][e42_lbl].get("per_task_pooled_pct") or {}
    s0_gt = closed_loop["chain"].get(s0_lbl, {}).get("per_task_pooled_pct") or {}
    if has_s0_chain:
        w("| Unseen Test Task | **D1 Arm 2 (`cross`)** | **D1 Arm 1 (`single`)** | Stage 0 Scratch | D0_2 Orig | CLIP E42 (156.1M) |")
        w("| --- | ---: | ---: | ---: | ---: | ---: |")
        for t in sorted(set(a2_gt.keys()) | set(a1_gt.keys()) | set(d02_gt.keys())):
            w(
                f"| `{t}` | **{a2_gt.get(t, 0.0):.1f}%** | **{a1_gt.get(t, 0.0):.1f}%** | "
                f"{s0_gt.get(t, 0.0):.1f}% | {d02_gt.get(t, 0.0):.1f}% | {e42_gt.get(t, 0.0):.1f}% |"
            )
    else:
        w("| Unseen Test Task | **D1 Arm 2 (`cross`)** | **D1 Arm 1 (`single`)** | D0_2 Orig (Anchor) | CLIP E42 (156.1M) |")
        w("| --- | ---: | ---: | ---: | ---: |")
        for t in sorted(set(a2_gt.keys()) | set(a1_gt.keys()) | set(d02_gt.keys())):
            w(
                f"| `{t}` | **{a2_gt.get(t, 0.0):.1f}%** | **{a1_gt.get(t, 0.0):.1f}%** | "
                f"{d02_gt.get(t, 0.0):.1f}% | {e42_gt.get(t, 0.0):.1f}% |"
            )
    w("")

    # Objective findings summary
    c_a2 = closed_loop["combination"][arm2_lbl]
    c_a1 = closed_loop["combination"][arm1_lbl]
    c_s0 = closed_loop["combination"][s0_lbl]
    g_a2 = closed_loop["chain"][arm2_lbl]
    g_a1 = closed_loop["chain"][arm1_lbl]
    g_anc = closed_loop["chain"][s0_lbl if has_s0_chain else d02_lbl]

    w("## 7. Objective Summary")
    w(
        f"1. **Stage 0 Interface Repair**: Adding `alpha_m` (init `0.1`) + per-head `QK-RMSNorm` + unbound query positional embeddings reduced Combination closed-loop `Sink` from `0.9920` to `{c_s0.get('mean_sink_mass')}` (`Val Sink = {offline['combination'].get('stage0_qknorm', {}).get('val_sink_mass')}`, `Wrong/Cross = {offline['combination'].get('stage0_qknorm', {}).get('wrong_demo_ratio')}x`) with Combination pooled SR `{c_s0.get('pooled_def_shf')}%` vs `D0_2` orig `31.2%`."
    )
    w(
        f"2. **Combination Unseen-10 (`N=1,000`)**: `D1 Arm 1 (single)` achieved `{c_a1.get('pooled_def_shf')}%` (`CF {c_a1.get('counterfactual')}%`, `no_demo {c_a1.get('no_demo')}%`, `Sink {c_a1.get('mean_sink_mass')}`), and `D1 Arm 2 (cross)` achieved `{c_a2.get('pooled_def_shf')}%` (`CF {c_a2.get('counterfactual')}%`, `no_demo {c_a2.get('no_demo')}%`, `Sink {c_a2.get('mean_sink_mass')}`), compared to Stage 0 Scratch `{c_s0.get('pooled_def_shf')}%`, `D0_2` orig `31.2%`, and `156.1M CLIP E42` `44.6%`."
    )
    w(
        f"3. **Goal Chain (`N=1,000`)**: `D1 Arm 1 (single)` achieved `{g_a1.get('pooled_def_shf')}%` (`CF DFR {g_a1.get('cf_dfr')}%`, `no_demo {g_a1.get('no_demo')}%`, `Sink {g_a1.get('mean_sink_mass')}`), and `D1 Arm 2 (cross)` achieved `{g_a2.get('pooled_def_shf')}%` (`CF DFR {g_a2.get('cf_dfr')}%`, `no_demo {g_a2.get('no_demo')}%`, `Sink {g_a2.get('mean_sink_mass')}`), compared to Scratch anchor `{g_anc.get('pooled_def_shf')}%` and `156.1M CLIP E42` `64.6%`."
    )
    w("")

    report_path = D1_ROOT / "D1_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n")
    print(f"[D1 Analyze] Wrote {summary_path} and {report_path}", flush=True)


if __name__ == "__main__":
    main()
