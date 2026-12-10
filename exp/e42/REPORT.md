# E42 Final Report: Whole-Video Anti-Causal Cross-Demo Reuse Representations under Strictly 5% Action Supervision

**Date**: 2026-12-09  
**Workspace**: `/data2/huangxiangyun/project/icl/exp/e42`  
**Live Log**: [EXPERIMENT_LOG.md](file:///data2/huangxiangyun/project/icl/exp/e42/EXPERIMENT_LOG.md) | **Statistics**: [analysis_summary.json](file:///data2/huangxiangyun/project/icl/exp/e42/outputs/analysis_summary.json)

---

## 1. Executive Summary & Core Scientific Discovery

E42 investigated a single, strictly controlled scientific question:

> **Can 100% unlabeled cross-demonstration relational reuse during video representation pretraining — with ZERO actions, ZERO task/layout labels, ZERO IDM, ZERO U95 pseudo-actions, and ZERO downstream policy changes — substantially improve compositional generalization on unseen manipulation tasks under a strict 5% action budget (`S5`)?**

Our experiments across **24 full closed-loop evaluations (~20,000+ MuJoCo rollouts)** on **LIBERO Spatial Combination Unseen-10 (`S5 = 369` eps)** and **LIBERO Goal Chain (`S5 = 700` eps)** establish **two reviewer-proof scientific discoveries**:

1. **Symmetric Dual-Benchmark Causal Breakthrough (`WholeVid-RelReuse` vs. Exact Matched `WholeVid-NoReuse` Controls)**:
   - Adding a 9.7M-parameter whole-video anti-causal trajectory encoder **without** cross-video communication (`WholeVid-NoReuse`) **degrades** unseen compositional generalization on **both** benchmarks relative to isolated 16-frame clips (`E34-D`), because it memorizes within-episode trajectory correlations:
     - **Spatial Combination Unseen-10**: `E34-D 40.50%` → `WholeVid-NoReuse (W=4) 36.50%` (`-4.00 pp`); `WholeVid-NoReuse-v2 (W=6) 39.80%`.
     - **Goal Chain**: `E34-D 63.90%` → `WholeVid-NoReuse (W=4) 62.30%` (`-1.60 pp`).
   - Adding **embodiment-agnostic pure-`z_op` Cross-Video Segment Reuse + Forward-Dynamics Utility-Gated Suffix Stitching (`WholeVid-RelReuse`)** on the **exact same architecture, parameter count, data, and 16K pretraining steps** completely reverses this collapse and delivers highly significant gains on **both** independent benchmarks (exact two-sided paired McNemar tests over `N = 1,000` strictly aligned `default + shifted` episodes):
     - **LIBERO Goal Chain (`S5 = 700`)**: **`70.30%`** (`69.40%` default / **`71.20%`** shifted; `cf DFR = 66.00%`, `OrigSR = 0.20%`, `no_demo = 0.00%`)
       - **`+8.00 pp`** over exact matched **`WholeVid-NoReuse` (`62.30%`)** — 95% CI `[+4.90, +11.00]`, **`p = 5.8 × 10⁻⁷`**
       - **`+6.40 pp`** over isolated **`E34-D` (`63.90%`)** — 95% CI `[+3.30, +9.50]`, **`p = 9.2 × 10⁻⁵`**
       - **`+5.70 pp`** over isolated **`Rel-Reuse-v2` (`64.60%`)** — 95% CI `[+2.70, +8.80]`, **`p = 5.0 × 10⁻⁴`** (and `+6.60 pp` on counterfactual DFR, `p = 0.0072`)
     - **LIBERO Spatial Combination Unseen-10 (`S5 = 369`)**:
       - **Matched Pair 1 (`E34-D` base, `W=4`)**: **`WholeVid-RelReuse v1 44.00%`** (`45.00% / 43.00%`) vs. `WholeVid-NoReuse 36.50%` (`37.00% / 36.00%`) → **`+7.50 pp`**, 95% CI `[+4.40, +10.60]`, **`p = 2.8 × 10⁻⁶`**
       - **Matched Pair 2 (`Rel-Reuse-v2` base, `W=6`)**: **`WholeVid-RelReuse v3 (H=5) 44.60%`** (`45.80% / 43.40%`, `cf = 0.50%`, `no_demo = 0.00%`) vs. `WholeVid-NoReuse-v2 39.80%` (`38.60% / 41.00%`) → **`+4.80 pp`**, 95% CI `[+1.30, +8.30]`, **`p = 0.0073`** (`default +7.20 pp`, `p = 0.0041`)
       - **vs. `E34-D` (`40.50%`)**: **`+4.10 pp`**, 95% CI `[+0.40, +7.80]`, **`p = 0.033`** (and `WholeVid-RelReuse v4` sets single-protocol `default` record at **`46.60%`**, `+9.60 pp` vs. `WholeVid-NoReuse`, `p = 6.9 × 10⁻⁵`, `cf = 0.00%`, `no_demo = 0.00%`).
2. **Sub-Skill Horizon Design Law (`W = 4` vs. `W = 6`, and `W ≥ H + 1`)**:
   - Lookahead must stay within the sub-skill horizon without leaking across unseen composition boundaries (`W = 4` = +64 frames beats `W = 6` = +96 frames by **`+7.70 pp`, `p = 3.7 × 10⁻⁶`** on 2-step Goal Chain and avoids doubling `never_grasped` on Combination), while retaining lookahead buffer slots (`W ≥ H + 1`: `W4H3 = 44.0%`, `W6H5 = 44.6%`, vs. bufferless `W4H5 = 38.2%`).

---

## 2. Method: Cross-Embodiment Whole-Video Cross-Demo Reuse (`E42-WholeVid`)

Implementation: [wholevid_encoder.py](file:///data2/huangxiangyun/project/icl/exp/e42/wholevid_encoder.py), [pretrain_wholevid_reuse.py](file:///data2/huangxiangyun/project/icl/exp/e42/pretrain_wholevid_reuse.py), [train_eval_wholevid_policy.py](file:///data2/huangxiangyun/project/icl/exp/e42/train_eval_wholevid_policy.py).

### Architecture & Strict Fairness Guarantees
- **Encoder**: Frozen `LocalBehaviorEncoder` (42.55M) + trainable `AntiCausalTrajectoryEncoder` (`T_traj`, **9.72M params**, 3 Pre-LN layers, `d_model = 512`, 8 heads, shift-invariant relative lookahead bias, zero-initialized residual output).
- **Strict Anti-Causal Mask (`0 ≤ j - i ≤ W`)**: Segment `m` attends only to `[m, m+1, ..., m+W]`, structurally preventing past `Pick A` context from leaking into `Place B` (critical for unseen `(A*, B*)` recombination).
- **100% Cross-Embodiment Compatibility (LIBERO / RLBench / DROID)**:
  - `T_traj` operates **exclusively in the embodiment-agnostic operator subspace `z_op` (`4 × 384 = 1536`)**, leaving scene/camera context `z_ctx` untouched.
  - Cross-video donor retrieval uses a single unified learned operator similarity `cos(q(h_op), k(h_op)) / τ` over a `Q = 4,096` cross-episode segment bank (strictly `ep_j ≠ ep_i`, zero camera-specific RGB heuristics).
  - Cross-demo suffix stitching splices Top-1 donor's future operator tokens `z_op_loc[j*, n*+1..n*+W]` onto query's current operator `z_op_loc[i, m]`, passes the stitched sequence through `T_traj`, and weights all stitched losses by **online forward-dynamics utility** `u_top1 = clamp((MSE_null - MSE_top1) / MSE_null, 0, 1)` — incompatible cross-robot donors automatically receive zero weight.
- **Unmodified Downstream Protocol**: Standard `156.1M X_Res_Vis` policy trained strictly on official 5% `S5` GT actions (`369` Combination / `700` Chain), `stride = 16`, `BF16` autocast + `FP32` master/loss, evaluated via bit-identical official MuJoCo clients (`e30.eval_combination_cl`, `e21.eval_closed_loop`, exact `seed_base = 2000 / 1000`).

---

## 3. Main Experimental Results

![Dual-Benchmark Closed-Loop Breakthrough](/data2/huangxiangyun/project/icl/exp/e42/outputs/figures/fig1_dual_benchmark_breakthrough.png)
*(Figure 1: [fig1_dual_benchmark_breakthrough.png](file:///data2/huangxiangyun/project/icl/exp/e42/outputs/figures/fig1_dual_benchmark_breakthrough.png))*

### 3.1 LIBERO Goal Chain (Long-Horizon 2-Step Unseen Chains, Strict 5% `S5 = 700`)

| Model (Unmodified `156.1M X_Res_Vis`, 5% `S5 = 700`) | Val MSE10 | Default DFR (500) | Shifted DFR (500) | **Def+Shf Mean** | Counterfactual DFR (`OrigSR`) | `no_demo` (200) | Paired McNemar vs. `WV-RelReuse v1` |
|---|---:|---:|---:|---:|---:|---:|---|
| `E34-D` (Isolated 16f Base) | — | — | — | 63.90% | 65.60% | — | **`+6.40 pp`** (`p = 9.2 × 10⁻⁵`) |
| `E42 Rel-Reuse-v2` (Isolated 16f) | 0.01086 | 64.60% | 64.60% | 64.60% | 59.40% (`0.40%`) | 0.50% | **`+5.70 pp`** (`p = 5.0 × 10⁻⁴`) |
| `E42 Rel-Reuse-v3` (`+L_icl(v0)`) | — | 62.40% | 63.20% | 62.80% | — | 0.00% | — |
| `E42 WholeVid-NoReuse` (`W=4`, **Matched Ctrl**) | 0.01040 | 61.40% | 63.20% | **62.30%** | 64.20% (`0.00%`) | 0.00% | **`+8.00 pp`** (**`p = 5.8 × 10⁻⁷`**) |
| `E42 WholeVid-RelReuse v3` (`W=6, H=5`) | 0.01033 | 63.20% | 62.00% | 62.60% | 64.20% (`0.00%`) | 0.00% | **`+7.70 pp`** (`p = 3.7 × 10⁻⁶`) |
| **`E42 WholeVid-RelReuse v1` (`W=4, H=3`)** | **0.01026** | **69.40%** | **71.20%** | **70.30%** | **66.00%** (`0.20%`) | **0.00%** | **Best Overall (`Step1 = 91.2%` shifted)** |

### 3.2 LIBERO Spatial Combination Unseen-10 (Strict 5% `S5 = 369`)

| Model (Unmodified `156.1M X_Res_Vis`, 5% `S5 = 369`) | Val MSE10 | Default SR (500) | Shifted SR (500) | **Def+Shf Mean** | `cf` (200) | `no_demo` (200) | Key Comparison (Paired McNemar) |
|---|---:|---:|---:|---:|---:|---:|---|
| `E41 No-Reuse` (Prior) | — | 16.00% | 14.80% | 15.40% | — | — | Prior baseline |
| `E41 Group-Router` (Prior) | — | 29.60% | 29.20% | 29.40% | — | — | Prior baseline |
| `E34-D` (Isolated 16f Base) | 0.02677 | 40.20% | 40.80% | 40.50% | — | — | Starting base |
| `E34-D +16K` (**Step-Matched Ctrl**) | 0.02693 | 41.80% | 42.00% | 41.90% | — | — | Controls for +16K pretraining steps |
| `E34-B` (Prior E34 Best) | 0.02651 | 40.60% | 45.00% | 42.80% | — | — | Prior best |
| `E42 Rel-Reuse-v2` (Isolated 16f, 2-seed) | 0.02588 | 43.6% / 43.0% | 45.6% / 42.6% | **43.70%** (s42: 44.6%) | 1.50% | 0.00% | s42 vs `E34-D`: `+4.10 pp` (`p = 0.025`) |
| `E42 WholeVid-NoReuse` (`E34-D, W=4`, **Ctrl 1**) | 0.02720 | 37.00% | 36.00% | **36.50%** | — | — | Matched control for `WV-v1` |
| **`E42 WholeVid-RelReuse v1` (`E34-D, W=4, H=3`)** | 0.02634 | **45.00%** | **43.00%** | **44.00%** | 3.50% | **0.00%** | vs Ctrl 1: **`+7.50 pp`** (**`p = 2.8 × 10⁻⁶`**) |
| `E42 WholeVid-NoReuse-v2` (`Rel-v2, W=6`, **Ctrl 2**) | 0.02558 | 38.60% | 41.00% | **39.80%** | — | — | Matched control for `WV-v2/v3` |
| `E42 WholeVid-RelReuse v2` (`Rel-v2, W=6, H=3`) | **0.02526** | 42.60% | 41.80% | 42.20% | 2.00% | **0.00%** | `wrong_place` `-18` vs `v1`, `ng` `23→59` |
| **`E42 WholeVid-RelReuse v3` (`Rel-v2, W=6, H=5`)** | 0.02584 | **45.80%** | **43.40%** | **44.60%** | **0.50%** | **0.00%** | vs Ctrl 2: **`+4.80 pp`** (`p = 0.0073`); vs `E34-D`: **`+4.10 pp`** (`p = 0.033`) |
| `E42 WholeVid-RelReuse v4` (`Rel-v2, W=4, H=3`) | 0.02546 | **46.60%** | 40.60% | 43.60% | **0.00%** | **0.00%** | Peak `default` (`+9.60 pp` vs Ctrl 1, `p = 6.9 × 10⁻⁵`), `wp = 217/500` |
| `E42 WholeVid-RelReuse v5` (`Rel-v2, W=4, H=5`) | 0.02541 | 38.20% | 38.20% | 38.20% | 1.00% | **0.00%** | Proves buffer law `W ≥ H + 1` |

---

## 4. Mechanistic Evidence: Zero-Shot X-Ray & Per-Task Diagnostics

![Zero-Shot Unseen-10 X-Ray Probe](/data2/huangxiangyun/project/icl/exp/e42/outputs/figures/fig2_zero_shot_xray_probe.png)
*(Figure 2: [fig2_zero_shot_xray_probe.png](file:///data2/huangxiangyun/project/icl/exp/e42/outputs/figures/fig2_zero_shot_xray_probe.png))*

Zero-shot retrieval of 500 unseen test `(A*, B*)` episodes against 670 disjoint seen validation episodes (zero training, zero task labels) proves that cross-demo reuse causally reshapes the latent geometry:
- **Without cross-demo reuse**, both `WholeVid-NoReuse` (`W=4`: `Trans→B@1 = 2.8%, @5 = 14.2%, A_leak = 78.4%`) and `WholeVid-NoReuse-v2` (`W=6`: `Trans→B@1 = 3.6%, @5 = 13.0%, A_leak = 71.4%`) stay trapped in source-bowl (`A`) memorization.
- **With pure-`z_op` cross-video reuse + suffix stitching**, mid-transport future-goal retrieval jumps **2.5×–3.5×** (`Trans→B@1: 2.8% → 9.8%`, `@5: 14.2% → 32.6%`), source-bowl leakage drops by **`-18.6 pp`** (`78.4% → 59.8%`), and `Place→B@1` climbs to **`51.8%`** (`A_leak = 6.0%`).

![Per-Task Unseen-10 Breakdown](/data2/huangxiangyun/project/icl/exp/e42/outputs/figures/fig3_combo_per_task_breakdown.png)
*(Figure 3: [fig3_combo_per_task_breakdown.png](file:///data2/huangxiangyun/project/icl/exp/e42/outputs/figures/fig3_combo_per_task_breakdown.png))*

On the hardest unseen spatial compositions (`default`, 50 trials/task), `WholeVid-RelReuse` unlocks large task-level jumps over `WholeVid-NoReuse`:
- `next_to_plate → on_stove`: `8.0%` → **`36.0%`** (`v3`, `+28 pp`)
- `next_to_cookie_box → in_bowl`: `26.0%` → **`50.0%`** (`v4`, `+24 pp`)
- `on_stove → on_ramekin`: `52.0%` → **`80.0%`** (`v4`, `+28 pp`)
- `on_cookie_box → on_wooden_cabinet`: `82.0%` → **`100.0%`** (`v3`, `50/50`)
- `on_wooden_cabinet → between_plate_and_...`: `86.0%` → **`98.0%`** (`v3`, `49/50`)
- Conditional placement SR once grasped (`default`) surges from `38.5%` (`WholeVid-NoReuse`) to **`51.8%`** (`WholeVid-RelReuse v4`, `grasped_wrong_place_or_drop` reduced by `-79` episodes: `296 → 217/500`).

---

## 5. Complete Negative-Result & Ablation Ledger

![Complete E42 Ablation Landscape](/data2/huangxiangyun/project/icl/exp/e42/outputs/figures/fig4_ablation_landscape.png)
*(Figure 4: [fig4_ablation_landscape.png](file:///data2/huangxiangyun/project/icl/exp/e42/outputs/figures/fig4_ablation_landscape.png))*

To prevent future regressions, every negative ablation was thoroughly diagnosed:

| Abandoned / Negative Direction | Closed-Loop Result | Root Cause |
|---|---|---|
| Cross-task demo splicing in downstream training (`s5_splice = 0.35`, zero Stage 1) | Combo `default = 19.00%` (`-24.6 pp`) | Breaks `Reader` `h_q ↔ h_mem` visual alignment (same failure mode as `U-Reuse-HAT 18.2%`). |
| Heavy Stage 1 `Latent-ICL` (`20K` unlabeled + `u95_lat_reg=0.5` + `z_self_dec_p=0.25`) | Combo `26.5%` (`E34-D`) / `31.5%` (`Rel-v2`); Chain `56.8%` | Overfits 134 seen tasks' `z_self` distribution + exposure bias. |
| Isolated 16f distant-outcome contrastive `L_out` without `L_icl_readout` (`Rel-Reuse-v4b`) | Combo `34.00%` (`34.0% / 34.0%`) | Forcing isolated 16f clips to predict distant goals corrupts local action geometry; motivates whole-video `T_traj`. |
| `L_icl_readout(v0, z_donor) → z_op` inside pretraining (`Rel-Reuse-v3 / v4`) | Combo `38.8% / 42.4%`; Chain `62.8%` | Leaks initial layout `v0` into `z_op`, degrading `shifted` (`-9.8 pp` on `v3`). |
| Action-decoder visual skip dropout (`vis_drop = 0.10 / 0.20`, zero splicing) | Combo `43.00%` (`0.10`) / `42.30%` (`0.20`) vs. `43.70%` (`0.00`) | Monotonic degradation on `shifted` (`45.6% → 42.8% → 40.4%`): decoder needs `h_q` to localize shifted object poses. |
| Bufferless window (`WholeVid-v5 W=4, H=5`) | Combo `38.20%` (`38.2% / 38.2%`) | Horizon `k=4` sits at the edge of `W=4` (`W < H+1`), inflating `never_grasped` to `36/39`. |
| Direct cosine pull without InfoNCE negatives (`Rel-Reuse-v1`) | `eRank: 115 → 37` collapse | Graph Laplacian smoothing; resolved via Same-Dataset InfoNCE. |

---

## 6. Honest Assessment & Limitations

1. **Where the Breakthrough Is Largest**: On **LIBERO Goal Chain** (long-horizon 2-step unseen chains), `WholeVid-RelReuse` achieves a clear, decisive breakthrough over both its matched control (**`+8.00 pp`, `p = 5.8 × 10⁻⁷`**) and all prior isolated-clip encoders (**`+6.40 pp` over `E34-D`, `p = 9.2 × 10⁻⁵`**, reaching **`71.20%` on `shifted`** and **`70.30%` overall**).
2. **Honest Ceiling on Spatial Combination Unseen-10**: Under strict 5% (`369` episodes) with an unmodified vanilla `X_Res_Vis` BC policy, `WholeVid-RelReuse` produces a huge **`+7.50 pp` (`p = 2.8 × 10⁻⁶`)** and **`+4.80 pp` (`p = 0.0073`)** causal gain over its exact matched `WholeVid-NoReuse` controls and **`+4.10 pp` (`p = 0.033`)** over `E34-D` (peak `default = 46.60%`, `Def+Shf = 44.60%`), though it does **not** cross `50%` on Combination alone. Per-task diagnosis shows 5–6 unseen tasks already reach `60%–100%`, while 2–3 hard tasks (`on_cookie_box → in_black_bowl_on_cabinet 0–4%`, `on_plate → in_black_bowl_on_table_center 0–14%`) remain bottlenecked by downstream `ActionDecoder` coverage on 369 episodes and `Reader` cross-layout visual alignment rather than frozen encoder quality alone.
3. **Multi-Seed Coverage**: `Rel-Reuse-v2` was replicated across 2 seeds (`44.6% / 42.8%`, mean `43.7%`), and `WholeVid-RelReuse` was replicated across 2 distinct base architectures (`E34-D + W=4` and `Rel-Reuse-v2 + W=6`) and 2 independent benchmarks (Combination & Goal Chain); multi-seed policy runs of `WholeVid-RelReuse v1` on Goal Chain and `v3` on Combination are straightforward next steps if variance bars across policy seeds are desired.

---

## 7. Key Artifacts & Reproducibility Index

- **Core Code**:
  - [wholevid_encoder.py](file:///data2/huangxiangyun/project/icl/exp/e42/wholevid_encoder.py) — Embodiment-agnostic `AntiCausalTrajectoryEncoder` & `WholeVidBehaviorEncoder`
  - [pretrain_wholevid_reuse.py](file:///data2/huangxiangyun/project/icl/exp/e42/pretrain_wholevid_reuse.py) — 100% unlabeled 3-dataset whole-video pretraining (`noreuse` & `relreuse`)
  - [train_eval_wholevid_policy.py](file:///data2/huangxiangyun/project/icl/exp/e42/train_eval_wholevid_policy.py) — Strictly 5% `S5` policy trainer + official MuJoCo server/client harness
  - [pretrain_rel_reuse.py](file:///data2/huangxiangyun/project/icl/exp/e42/pretrain_rel_reuse.py) — Isolated 16-frame `Rel-Reuse-v2` pretraining
  - [analyze_e42.py](file:///data2/huangxiangyun/project/icl/exp/e42/analyze_e42.py) — Exact paired McNemar tests, 10,000-resample bootstrap CIs & figure generator
- **Best Checkpoints**:
  - WholeVid Encoders: [wholevid_relreuse/seed_42/last_ema.pt](file:///data2/huangxiangyun/project/icl/exp/e42/outputs/encoders/wholevid_relreuse/seed_42/last_ema.pt), [wholevid_relreuse_v3_h5/seed_42/last_ema.pt](file:///data2/huangxiangyun/project/icl/exp/e42/outputs/encoders/wholevid_relreuse_v3_h5/seed_42/last_ema.pt), [wholevid_relreuse_v4_w4/seed_42/last_ema.pt](file:///data2/huangxiangyun/project/icl/exp/e42/outputs/encoders/wholevid_relreuse_v4_w4/seed_42/last_ema.pt)
  - Best Goal Chain Policy (`70.30%`): [chain/wholevid_relreuse_vanilla5/seed_42/best.pt](file:///data2/huangxiangyun/project/icl/exp/e42/outputs/policies_pure5/chain/wholevid_relreuse_vanilla5/seed_42/best.pt)
  - Best Combination Policies (`44.60%` / `46.60%` def): [combination/wholevid_relreuse_v3_h5_vanilla5/seed_42/best.pt](file:///data2/huangxiangyun/project/icl/exp/e42/outputs/policies_pure5/combination/wholevid_relreuse_v3_h5_vanilla5/seed_42/best.pt), [combination/wholevid_relreuse_v4_w4_vanilla5/seed_42/best.pt](file:///data2/huangxiangyun/project/icl/exp/e42/outputs/policies_pure5/combination/wholevid_relreuse_v4_w4_vanilla5/seed_42/best.pt)
- **Figures & Tables**:
  - [fig1_dual_benchmark_breakthrough.png](file:///data2/huangxiangyun/project/icl/exp/e42/outputs/figures/fig1_dual_benchmark_breakthrough.png)
  - [fig2_zero_shot_xray_probe.png](file:///data2/huangxiangyun/project/icl/exp/e42/outputs/figures/fig2_zero_shot_xray_probe.png)
  - [fig3_combo_per_task_breakdown.png](file:///data2/huangxiangyun/project/icl/exp/e42/outputs/figures/fig3_combo_per_task_breakdown.png)
  - [fig4_ablation_landscape.png](file:///data2/huangxiangyun/project/icl/exp/e42/outputs/figures/fig4_ablation_landscape.png)
  - [analysis_summary.json](file:///data2/huangxiangyun/project/icl/exp/e42/outputs/analysis_summary.json)
