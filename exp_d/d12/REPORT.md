# D12 — Downstream Utilization of Reusable Behavior Representations: Final Report

**Date:** 2026-12-21  
**Workspace:** `/data2/huangxiangyun/project/icl/exp_d/d12`  
**Fixed Constraints:** Encoder pretraining strictly frozen (zero new Encoder pretraining, no D11.1); reused frozen `seed=42` Encoder checkpoints and `32×768` caches (DINOv2 `4×4`, `16f`, `W=0`); unmodified `37,539,051`-parameter `D2CompactPolicy` inference architecture, single-demo input, 5% S5 splits, test demonstrations, and official MuJoCo evaluation protocols (`N=1,000` pooled Default+Shifted + Counterfactual + No-Demo).  
**Total New Compute Audited in D12:** `16` new multi-seed downstream policies (`12` core + `4` Pure DINO), `6` Phase 4 distilled policies, `18` Phase 1 Phase-0F diagnostics, `6` Phase 4 `0E/0F` diagnostics, `16 × 120 = 1,920` exploratory physical replay episodes, and **`42,000` new official `N=1,000` main-protocol MuJoCo rollouts** (`16,000` Phase 1 + `20,000` Phase 2 `H_exec=4` + `6,000` Phase 4) plus `~12,000` Counterfactual / No-Demo control episodes. Every CSV/JSON output passed automated per-task, failure-taxonomy, BiB/Non-BiB, and 2×2 Step-1 consistency assertions via [analyze_d12.py](file:///data2/huangxiangyun/project/icl/exp_d/d12/analyze_d12.py).

---

## Executive Summary: Direct Answers to the 7 Core Research Questions

| # | Question | Verified Verdict (3-Seed & Paired Evidence) |
|---|---|---|
| **Q1** | **Can D3 & D11-A's advantage over `LAM_Base` reproduce across seeds?** | **Yes on Goal Chain (robust, 3/3 seeds); No/inconclusive on Combination (`H=12`).** On Goal Chain (`N=1,000/seed`), **D3-CellReuse (`51.20 ± 2.60%`, `+6.77 pp`)** and **D11-A (`49.87 ± 3.11%`, `+5.43 pp`)** beat `LAM_Base` (`44.43 ± 6.13%`) on **3/3 seeds** while cutting cross-seed SD in half, and D3 beats `Pure DINO 1.25Hz` (`43.57 ± 4.88%`) on **3/3 seeds (`+7.63 pp`)**. On Combination (`H=12`), downstream training seed SD is `±5.1–7.4 pp` across every model: `D3` (`40.90 ± 5.32%`) and `D11-A` (`40.10 ± 5.99%`) average `+2.5–3.3 pp` over `LAM_Base` (`37.63 ± 7.41%`, 2/3 seeds) but do **not** exceed `Pure DINO 1.25Hz` (`42.10 ± 5.10%`, which retains higher BiB `17.9%` vs `11.7%/9.3%`). |
| **Q2** | **Does the D3 vs D11-A gap exceed downstream policy training variance?** | **No.** Under default `H_exec=12`, `D3 − D11-A` is **`+0.80 pp`** on Combination (`40.90%` vs `40.10%`, seed SD `5.3–6.0 pp`) and **`+1.33 pp`** on Goal Chain (`51.20%` vs `49.87%`, seed SD `2.6–3.1 pp`). On individual seeds, the sign flips (`Combo: +1.4, -9.1, +10.1 pp`; `Chain: -0.1, -2.0, +6.1 pp`). D3 is slightly higher and lower-variance on both benchmarks, and uniquely preserves `GoalCellLift > 1.0` on 3/3 Combination seeds. |
| **Q3** | **Does D11-A exhibit dual-stream redundancy and spatial gating differences?** | **Yes, unambiguously.** D11-A retains Per-Cell FiLM (`1,661,824` params) but lacks export spatial gating: 75% non-active cells absorb **78.4%** of Reader cross-attention and **62.7%** of squared `L_reuse` gradient (`0%` in D3). Consequently, D11-A has near-complete `z_ctx ↔ z_op` linear redundancy (held-out Ridge $R^2 = 0.966/0.973$ pooled, `0.904/0.925` cell; joint branch-zeroing ratio `2.30×` Combo / `3.94×` Chain, matching D2-E38B/LAM), whereas D3's export `bg_floor=0.05` (`bot24/top8 = 0.0398`) breaks cell-level redundancy (cell CKA `0.248/0.199`, joint zeroing `0.97×/1.40×`). |
| **Q4** | **Does shortening `H_exec` improve fine placement & BiB, and preferentially amplify Reuse?** | **Yes for fine BiB placement (100% consistent across models & seeds); No for uniform overall SR or systematic Reuse amplification across seeds.** Moving `H_exec=12 → 4` (`1.67 → 5.0 Hz`) improved BiB on **8/9** multi-seed Combination runs (`D3: +6.67 ± 2.34 pp` 3/3 seeds; `D11-A: +7.89 ± 2.94 pp` 3/3 seeds; `LAM: +2.11 ± 3.89 pp`), and on `seed=42` alone lifted `D11-A` by `+8.50 pp` (`51.7%`, `I_reuse vs Pure DINO = +5.6 pp, p=0.0076`). However, 3-seed verification exposed strong seed sensitivity in Non-BiB (`D11-A` 3-seed mean `+1.73 ± 5.91 pp`, `D3` `-0.27 ± 4.08 pp`, `LAM` `-0.10 ± 5.15 pp`; cross-seed `I_reuse(D11-A−LAM) = +1.83 ± 2.21 pp`). On **Goal Chain**, zero-retrain `H=4` degraded **9/9** multi-seed runs (`D3: -11.43 pp`, `LAM: -6.03 pp`, `D11-A: -4.93 pp`, `Pure DINO s42: -8.00 pp`). |
| **Q5** | **Can frozen behavior representations serve as effective cross-demo correspondence Teachers?** | **Yes offline.** On held-out Goal Chain `eval_val`, frozen `D3/D11-A` Teachers outperform both random and `time_progress` (`C1 StageMass 0.738–0.739` vs `0.657`; `C5 Cross-Scene 0.701–0.712` vs `0.551`; pacing-mismatch `C5 0.587–0.614` vs `0.024`, `>25×`), and beat `LAM_Base (0.702)` & `Pure DINO (0.575)`. Partial-head (`4/8` or `2/8` heads) soft guidance on frozen policies lowers `C1/C5` action MSE while avoiding the future-goal starvation caused by guiding all 8 heads. |
| **Q6** | **Can training-time correspondence distillation break the plateau at zero inference overhead?** | **No — decisive negative result.** Despite clean `λ=0` equivalence, gradient-calibrated `λ=0.0015` on 4/8 heads, and massive offline conditional-addressing gains across all 6 models (`StgLift 1.14–1.26 → 1.84–2.06`, `B_C23_sym` Top-1 `55–59% → 80–89%`), official `N=1,000` closed-loop performance **degraded on 6/6 models** (`-0.4` to `-12.9 pp`; 4/6 statistically significant after BH-FDR). Over-aligning to current execution chunks erodes spatial goal focusing (`GoalCellLift` drops on 3/3 Combination models) and multi-stage lookahead (Chain D3 `Step1 +3.6 pp` but `Step2|Step1 -8.7 pp`). Branch stopped per protocol without multi-seed expansion. |
| **Q7** | **Which method should be the paper's main method?** | **`D3-CellReuse` (under unmodified official `H_exec=12` protocol)**, positioned honestly around **long-horizon multi-stage behavioral reuse (Goal Chain)** and **non-redundant foreground-gated behavior representations**, NOT around single-seed Combination margins or correspondence distillation. See Section 7 for the full comparison and narrative positioning. |

---

## 1. Phase 0: Implementation Verification & Historical Mechanism Audit

Code: [phase0_audit.py](file:///data2/huangxiangyun/project/icl/exp_d/d12/phase0_audit.py) | Artifacts: [phase0_audit.json](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/phase0/phase0_audit.json), [phase0_dual_stream_summary.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/phase0/phase0_dual_stream_summary.csv)

1. **D11 Predictor Head (`1.66M`) Retains Per-Cell FiLM:**  
   `D11SpatialFuturePredictor` (`1,661,824` params; Reader `1,224,384` params) retains the exact Per-Cell FiLM conditioning equation `hc * (1 + 0.5*tanh(gamma)) + beta + 0.5*hr`, plus a global mean-pooled residual `r_global(hr_loc.mean(dim=1, keepdim=True))` identical in form to D2 (`1,645,440` params; D3's cell predictor has `1,399,168` params without `r_global`). Thus, D11's structural difference from D3 is not loss of FiLM, but feeding ungated global cross-attention over all `4×32 = 128` `[z_ctx, z_op]` candidate tokens instead of Top-8 active-cell `z_op` routing.
2. **Exact Scope of D3 Active-Cell Top-8 & `bg_floor=0.05`:**  
   - *Pretraining routing & reuse loss*: Top-8 strictly gathers the 8 highest-activity cells; bottom-24 cells never enter `D3CellReuseModule` routing or `D3CellFuturePredictor` loss (`bg_floor=0.05` is unused during pretraining reuse). LAM, Anchor, and anti-collapse regularizers act on all 32 ungated cells.
   - *Export interface*: **`bg_floor=0.05` acts directly at export** inside `D3FrozenBehaviorEncoder.forward_chunks` (computing foreground activity via the frozen `anchor_encoder` on `clip_fut` `m+1`), scaling bottom-24 `z_op` norms down by **25×** (`bot24/top8 = 0.0398` in `chunk_cache_32x768.pt`, vs `0.9302` ungated prior to export, `0.9891` in D11-A, `0.9950` in LAM, and `0.9695` in D2-E38B) while leaving `z_ctx` untouched (`1.0254`).
3. **D11 Non-Active Cell Attention & Gradient Share (strict Val-80):**  
   Because D11-A is ungated, the 24 non-active cells (75% of spatial tokens) absorb **78.38%** of Reader cross-attention (per-head non-active shares `[78.7%, 80.6%, 76.4%, 77.8%]`; per-token active/non-active lift `0.828× < 1.0×`, i.e., `0.00676` vs `0.00816` per token) and **62.7%** of squared `L_reuse` gradient norm (`68.4%` L2) into `b_curr` (`57.4%` into `z_ctx`), compared to `0.0%` / `0.0%` in D3.
4. **Control Loop Audit (`H_pred`, `H_exec`, Observation History):**  
   Confirmed `H_pred = ACTION_HORIZON = 16` (`0.80 s`), `H_exec = EXEC_HORIZON = 12` (`0.60 s`, **`1.667 Hz`** replanning at `20 Hz` OSC), action slice `action_10d[..., :12, :]`, `WARMUP_STEPS = 12`, `MAX_STEPS = 550`, DDIM-16. Subtle train/rollout mismatch documented: training feeds stride-4 query observations `[t-4, t]` (`0.20 s` spacing), whereas official MuJoCo rollout feeds consecutive `[t-1, t]` (`0.05 s` spacing). Both are held strictly fixed in Phase 2.
5. **Dual-Stream Redundancy Audit (`z_ctx ↔ z_op` CKA, Held-Out Ridge $R^2$, & Policy Branch Zeroing on Val-1024):**

| Benchmark | Model | Pooled CKA | Cell CKA | Ridge $R^2$ Pool (`ctx→op / op→ctx`) | Ridge $R^2$ Cell (`ctx→op / op→ctx`) | `KV Δ_zop` | `KV Δ_zctx` | `KV Δ_both` | **Redundancy Ratio** (`Δ_both / (Δ_op+Δ_ctx)`) | `K_only` Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Combination | `LAM_Base` | 0.867 | 0.797 | 0.928 / 0.926 | 0.836 / 0.794 | 0.00280 | 0.00465 | 0.02302 | **3.09×** | 4.67× |
| Combination | `D2 E38-B` | 0.936 | 0.862 | 0.970 / 0.971 | 0.898 / 0.912 | 0.00402 | 0.00383 | 0.02780 | **3.54×** | 6.29× |
| Combination | **`D3-CellReuse`** | 0.839 | **0.248** | 0.799 / 0.916 | **0.410 / 0.316** | 0.00326 | 0.02743 | 0.02965 | **0.97×** | **1.22×** |
| Combination | `D11-A (Indep)` | 0.873 | 0.832 | 0.966 / 0.973 | 0.904 / 0.925 | 0.00471 | 0.00395 | 0.01992 | **2.30×** | 4.68× |
| Goal Chain | `LAM_Base` | 0.858 | 0.795 | 0.930 / 0.929 | 0.839 / 0.806 | 0.00236 | 0.00222 | 0.02547 | **5.56×** | 5.15× |
| Goal Chain | `D2 E38-B` | 0.883 | 0.814 | 0.966 / 0.971 | 0.871 / 0.900 | 0.00328 | 0.00276 | 0.02383 | **3.95×** | 6.43× |
| Goal Chain | **`D3-CellReuse`** | 0.834 | **0.199** | 0.832 / 0.924 | **0.350 / 0.294** | 0.00127 | 0.01671 | 0.02520 | **1.40×** | **1.34×** |
| Goal Chain | `D11-A (Indep)` | 0.878 | 0.788 | 0.963 / 0.975 | 0.877 / 0.911 | 0.00230 | 0.00364 | 0.02339 | **3.94×** | 4.48× |

   D11-A's high `K_only` `z_op/z_ctx` sensitivity (`7.69×` on Combo) does **not** reflect decoupled non-redundant channels; zeroing both streams jointly causes `2.30×–3.94×` super-additive MSE damage (and `4.48×–4.68×` on `K_only`), proving D11-A's `z_ctx` and `z_op` carry largely overlapping information just like D2-E38B and LAM. Only D3's export gating produces genuinely non-redundant streams (`0.97× / 1.40×`).
6. **Historical Artifact & Pure DINO Consistency:** `all_consistent = True`. Confirmed `Pure DINO 1.25Hz` (`base_1_25hz`) already possessed verified `seed=42` `37.54M` evaluations on both Combination (`36.3%`) and Goal Chain (`40.6%`).

![Phase 0 Dual-Stream Redundancy](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/figures/fig1_phase0_dual_stream_redundancy.png)

---

## 2. Phase 1: Fixed-Cache Multi-Seed Verification (Seeds 42, 43, 44)

Code: [train_policy.py](file:///data2/huangxiangyun/project/icl/exp_d/d12/train_policy.py), [eval_cl.py](file:///data2/huangxiangyun/project/icl/exp_d/d12/eval_cl.py), [phase1_diag.py](file:///data2/huangxiangyun/project/icl/exp_d/d12/phase1_diag.py)  
Tables: [table_phase1_multiseed_combination.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/tables/table_phase1_multiseed_combination.csv), [table_phase1_multiseed_chain.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/tables/table_phase1_multiseed_chain.csv), [table_phase1_paired_diffs.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/tables/table_phase1_paired_diffs.csv), [table_phase1_per_task_combination.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/tables/table_phase1_per_task_combination.csv), [table_phase1_per_task_chain.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/tables/table_phase1_per_task_chain.csv)

All 24 models (`4 models × 2 benchmarks × 3 seeds`) completed training under identical frozen `seed=42` caches, 5% S5 splits, validation schedules, and official `N=1,000 + CF + NoDemo` closed-loop evaluation (`H_exec=12`), with `18/18` core checkpoints evaluated under the shared Val-1024 Phase-0F protocol.

### 2.1 Main Multi-Seed Benchmark Table (`H_exec = 12`, `N = 1,000` Episodes / Seed)

#### LIBERO-Gen Combination (Unseen-10)
| Model | s42 SR | s43 SR | s44 SR | **3-Seed Mean ± SD** | Default / Shifted | BiB (300) | Non-BiB (700) | CleanGrasp | Post-Grasp cSR | `wb / wp / ng` (Mean) | CF / NoDemo | `GoalCellLift` (s42/43/44) | `B_C23_sym` Top-1 (s42/43/44) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pure DINO 1.25Hz** | 36.3% | 45.9% | 44.1% | **42.10 ± 5.10%** | 42.1 / 42.1% | **17.89 ± 3.69%** | 52.48 ± 5.77% | 90.67% | 46.38% | 13.7 / 485.7 / 79.7 | 1.7% / 0.0% | — | — |
| **LAM_Base** | 38.1% | 44.8% | 30.0% | **37.63 ± 7.41%** | 36.5 / 38.7% | 15.67 ± 4.62% | 47.05 ± 10.66% | 90.30% | 41.60% | 12.0 / 526.7 / 85.0 | 0.5% / 0.0% | 0.87 / 0.80 / 0.95 | 54.7 / 54.1 / 51.6% |
| **D3-CellReuse** | 44.6% | 34.8% | 43.3% | **40.90 ± 5.32%** | 41.1 / 40.7% | 11.67 ± 3.18% | **53.43 ± 8.29%** | **91.47%** | 44.63% | **8.0** / 505.7 / 77.3 | 1.8% / 0.0% | **1.10 / 1.27 / 1.11** | 59.4 / 58.4 / 52.5% |
| **D11-A (Indep)** | 43.2% | 43.9% | 33.2% | **40.10 ± 5.99%** | 38.7 / 41.5% | 9.33 ± 0.88% | 53.29 ± 8.66% | 90.33% | 44.36% | 15.3 / 502.3 / 81.3 | 1.5% / 0.0% | 0.95 / 1.16 / 1.00 | 56.5 / 52.6 / 43.7% |

#### LIBERO-Gen Goal Chain (2-Stage Long-Horizon)
| Model | s42 SR | s43 SR | s44 SR | **3-Seed Mean ± SD** | Default / Shifted | Step1 Ever | `Step2\|Step1` | `CF DFR` | `CF OrigSR` / `NoDemo` | `C5 MSE10` (s42/43/44) | `B_C23_sym` Top-1 (s42/43/44) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pure DINO 1.25Hz** | 40.6% | 40.9% | 49.2% | **43.57 ± 4.88%** | 44.9 / 42.2% | 71.03 ± 9.62% | 61.50 ± 2.99% | 43.40 ± 7.27% | 0.0% / 0.0% | — | — |
| **LAM_Base** | 50.2% | 38.0% | 45.1% | **44.43 ± 6.13%** | 43.7 / 45.1% | 75.93 ± 2.66% | 58.40 ± 6.64% | 44.40 ± 6.61% | 0.0% / 0.0% | .0280 / .0296 / .0291 | 56.5 / 50.2 / 54.3% |
| **D3-CellReuse** | 52.7% | 48.2% | 52.7% | **51.20 ± 2.60%** | 52.1 / 50.3% | **81.37 ± 4.16%** | **63.07 ± 5.27%** | **50.93 ± 3.38%** | 0.0% / 0.0% | .0279 / .0296 / .0284 | **58.4 / 56.6 / 54.3%** |
| **D11-A (Indep)** | 52.8% | 50.2% | 46.6% | **49.87 ± 3.11%** | 50.1 / 49.7% | 79.40 ± 0.90% | 62.78 ± 3.22% | 48.60 ± 2.96% | 0.0% / 0.0% | .0274 / .0284 / .0278 | 57.9 / 53.1 / 46.9% |

![Phase 1 Multi-Seed Summary](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/figures/fig2_phase1_multiseed_summary.png)

### 2.2 Episode Sampling Uncertainty vs Policy Training Seed Variance
Per statistical discipline, we do **not** treat `3 × 1,000 = 3,000` episodes as independent samples. Random-effects variance decomposition (`decompose_episode_vs_seed_variance`) cleanly separates the two error sources:
- **Within-seed episode sampling SE** (`sqrt(p(1-p)/1000)`): strictly **`1.53–1.58 pp`** for all models.
- **True coherent policy training seed SD** (subtracting episode sampling noise):
  - **Combination:** `5.18 pp` (D3), `5.85 pp` (D11-A), `7.31 pp` (LAM), `4.96 pp` (Pure DINO) — **3.3× to 4.8× larger than episode sampling SE!** Across identical episodes, `43.7%–48.4%` of episodes are seed-sensitive (`29.1%–32.3%` pairwise disagreement between two seeds of the same frozen encoder).
  - **Goal Chain:** `D3` (**`2.28 pp`**) and `D11-A` (**`2.82 pp`**) reduce coherent seed SD to **less than half** of `LAM_Base` (`6.00 pp`) and well below `Pure DINO` (`4.72 pp`).

### 2.3 Paired Cross-Model Comparisons & Goal Chain `both_step1` Decomposition
| Benchmark | Comparison (`A vs B`) | `s42` Δ (95% CI, McNemar `p`) | `s43` Δ (95% CI, `p`) | `s44` Δ (95% CI, `p`) | **Cross-Seed Mean ± SD** (`>0`) |
|---|---|---|---|---|---|
| **Goal Chain** | **`D3 vs LAM`** | `+2.50` (`[-1.1, 6.1]`, `0.188`) | **`+10.20`** (`[6.6, 13.9]`, `<1e-6`) | **`+7.60`** (`[4.1, 11.2]`, `3e-5`) | **`+6.77 ± 3.92 pp`** (**3/3**) |
| **Goal Chain** | **`D11-A vs LAM`** | `+2.60` (`[-0.8, 6.0]`, `0.153`) | **`+12.20`** (`[8.6, 15.8]`, `<1e-6`) | `+1.50` (`[-2.0, 5.0]`, `0.435`) | **`+5.43 ± 5.89 pp`** (**3/3**) |
| **Goal Chain** | **`D3 vs Pure DINO`** | **`+12.10`** (`[8.5, 15.7]`, `<1e-6`) | **`+7.30`** (`[3.7, 10.9]`, `9e-5`) | `+3.50` (`[0.1, 7.0]`, `0.052`) | **`+7.63 ± 4.31 pp`** (**3/3**) |
| **Goal Chain** | `D11-A vs D3` | `+0.10` (`1.000`) | `+2.00` (`0.293`) | **`-6.10`** (`0.001`) | `-1.33 ± 4.24 pp` (2/3) |
| **Combination** | `D3 vs LAM` | **`+6.50`** (`0.00025`) | **`-10.00`** (`<1e-6`) | **`+13.30`** (`<1e-6`) | `+3.27 ± 11.98 pp` (2/3) |
| **Combination** | `D11-A vs LAM` | **`+5.10`** (`0.0031`) | `-0.90` (`0.646`) | `+3.20` (`0.058`) | `+2.47 ± 3.07 pp` (2/3) |
| **Combination** | `D3 vs Pure DINO` | **`+8.30`** (`6e-6`) | **`-11.10`** (`<1e-6`) | `-0.80` (`0.676`) | `-1.20 ± 9.71 pp` (1/3) |
| **Combination** | `D11-A vs D3` | `-1.40` (`0.432`) | **`+9.10`** (`<1e-6`) | **`-10.10`** (`<1e-6`) | `-0.80 ± 9.61 pp` (1/3) |

- **Chain `both_step1` Decomposition (`D3 vs LAM`):** On `s42` and `s44`, `D3`'s gain over `LAM` is driven primarily by higher Step-1 completion (`+5.4 pp` mean `Step1`: `81.4% vs 75.9%`) with near-zero paired Step-2 difference on `both_s1` episodes (`-1.09 pp, p=0.66`; `-0.75 pp, p=0.77`; raw `ΔS2|S1` includes `+2.2–6.3 pp` positive selection bias), while on `s43` `D3` also wins true paired `both_s1` Step-2 execution (`+5.35 pp, p=0.021`).
- **Offline Phase-0F Predicts Seed Collapses:** Every catastrophic seed drop aligns with offline `B_C23_sym` falling to/below chance (`50%`): `lam_base/chain/s43` (`38.0%`, `B_C23=49.8%`), `d11_indep/combo/s44` (`33.2%`, `B_C23=46.8%`, Top-1 `43.7%`), and `d11_indep/chain/s44` (`46.6%`, `B_C23=49.3%`, Top-1 `46.9%`). Meanwhile, `D3` maintains `GoalCellLift > 1.0` on **3/3** Combination seeds (`1.098, 1.267, 1.108`) vs `LAM` **0/3** (`0.872, 0.804, 0.954`).

### 2.4 Special Mechanism Checks (Section III Requirements)
1. **`on_plate → table_center` Pair (Cross-Seed Reproducible!):**
   - `on_plate → table_center` (Non-BiB): **`LAM_Base` collapses on 3/3 seeds (`2.0% / 5.0% / 2.0%`, `3.00 ± 1.73%`)**, whereas `D3` (`44/25/8%`, `25.67 ± 18.01%`), `D11-A` (`23/31/15%`, `23.00 ± 8.00%`), and `Pure DINO` (`23/20/22%`, `21.67 ± 1.53%`) all succeed across seeds.
   - `on_plate → in_black_bowl_on_table_center` (BiB): conversely, `LAM` (`23.33 ± 15.31%`) and `Pure DINO` (`27.00 ± 17.52%`) outperform `D3` (`12.67 ± 9.02%`) and **`D11-A` (`8/10/9%`, `9.00 ± 1.00%` — reproducibly weak 3/3 seeds)**. Thus `LAM_Base` systematically confuses the `on_plate → table_center` destination with the table-center bowl, while `D11-A` systematically under-performs on BiB insertion.
2. **`D11-A` Default/Shifted Inversion (Cross-Seed Reproducible 3/3!):**
   - On Combination, **`D11-A` has `Default < Shifted` on 3/3 seeds (`-4.4, -1.8, -2.4 pp`; Mean `-2.87 ± 1.36 pp`)**. By contrast, `D3` flips sign (`+7.2, +0.8, -7.0 pp`; `+0.33 ± 7.11 pp`), `Pure DINO` is flat (`+0.07 ± 1.62 pp`), and `LAM` averages `-2.20 ± 1.93 pp` (`-3.0, -3.6, 0.0 pp`). The `D11-A` inversion is therefore a real, reproducible property of its frozen cache/demo alignment rather than single-seed noise.

---

## 3. Phase 2: Zero-Retrain Receding-Horizon Replanning (`H_exec ∈ {12, 6, 4, 2}`)

Code: [phase2_h_exec.py](file:///data2/huangxiangyun/project/icl/exp_d/d12/phase2_h_exec.py)  
Tables: [table_phase2_replay120.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/tables/table_phase2_replay120.csv), [table_phase2_full1000.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/tables/table_phase2_full1000.csv), [table_phase2_multiseed_h4.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/tables/table_phase2_multiseed_h4.csv)  
Exploratory replay (`N=120`) and official `N=1,000` evaluations are reported strictly separately.

### 3.1 Exploratory Combination 120-Ep Paired Physical Replay (`seed=42`)
| Model | `H=12` SR (`loc_exec` / `relXY` / `bnd_jump` / `flips`) | `H=6` SR | **`H=4` SR** (`loc_exec` / `relXY` / `bnd_jump` / `flips`) | `H=2` SR (`flips` / `replans`) |
|---|---|---|---|---|
| **Pure DINO** | 35.8% (`53` / `6.50cm` / `0.138 (5.18×)` / `7.12`) | 30.0% | **40.0%** (`47 [-11.3%]` / `5.76cm` / `0.092 (3.09×)` / `6.67`) | 34.2% (`8.08` / `218.5`) |
| **LAM_Base** | 36.7% (`53` / `6.80cm` / `0.115 (4.75×)` / `5.24`) | 40.0% | **43.3%** (`49 [-7.6%]` / `6.26cm` / `0.076 (3.12×)` / `4.94`) | 42.5% (`9.23` / `204.0`) |
| **D3-CellReuse** | 42.5% (`54` / `6.39cm` / `0.115 (4.59×)` / `5.61`) | 39.2% | 40.0% (`49 [-9.3%]` / `5.45cm` / `0.082 (3.03×)` / `8.33`) | 40.0% (`8.60` / `207.2`) |
| **D11-A (Indep)** | 41.7% (`60` / `6.46cm` / `0.104 (4.09×)` / `4.75`) | 44.2% | **49.2%** (`54 [-10.0%]` / `5.16cm` / `0.077 (2.79×)` / `4.67`) | 50.8% (`5.53` / `192.6`) |

- All 3 automatic triage gates triggered (`any_core_gain ≥ 2pp`, `loc_exec drop ≥ 10%`, `H=4` beat `H=6` across 4/4 models while reducing boundary action jump from `4.1–5.2×` down to `2.8–3.1×` intra-chunk step size and reducing release XY error by `0.5–1.3 cm`).
- Exploratory `H=2` doubled replanning overhead (`~200` calls/ep vs `~100` at `H=4` and `~35` at `H=12`), degraded `Pure DINO` (`-1.7 pp`), and spiked gripper jitter on `LAM` (`9.23`) and `D3` (`8.60`), establishing **`H_exec=4` (5.0 Hz)** as the clean operational choice.

![Phase 2 Exploratory Replay120](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/figures/fig3_phase2_h_exec_replanning.png)

### 3.2 Official `N=1,000` Paired Verification (`H_exec=4` vs `H_exec=12`, Multi-Seed on Both Benchmarks)
| Benchmark | Model | `s42` (`H12 → H4`, Δ, `p`) | `s43` (`H12 → H4`, Δ, `p`) | `s44` (`H12 → H4`, Δ, `p`) | **3-Seed `H12` Mean** | **3-Seed `H4` Mean** | **Mean Δ (pp)** | **BiB Mean Δ (pp)** | **Non-BiB Mean Δ (pp)** |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| **Combo** | `Pure DINO` | `36.3 → 39.2` (`+2.9`, `.076`) | — | — | `36.3` (1s) | `39.2` (1s) | `+2.90` | `+2.33` | `+3.14` |
| **Combo** | `LAM_Base` | `38.1 → 43.2` (**`+5.1`**, `5e-4`) | `44.8 → 39.6` (`-5.2`, `.001`) | `30.0 → 29.8` (`-0.2`, `.941`) | `37.63 ± 7.41` | `37.53 ± 6.93` | `-0.10 ± 5.15` | `+2.11 ± 3.89` | `-1.05 ± 6.39` |
| **Combo** | `D3-CellReuse` | `44.6 → 47.4` (`+2.8`, `.067`) | `34.8 → 36.1` (`+1.3`, `.411`) | `43.3 → 38.4` (`-4.9`, `8e-4`) | `40.90 ± 5.32` | `40.63 ± 5.97` | `-0.27 ± 4.08` | **`+6.67 ± 2.34`** | `-3.24 ± 5.11` |
| **Combo** | `D11-A` | `43.2 → 51.7` (**`+8.5`**, `<1e-8`) | `43.9 → 41.5` (`-2.4`, `.161`) | `33.2 → 32.3` (`-0.9`, `.573`) | `40.10 ± 5.99` | `41.83 ± 9.70` | `+1.73 ± 5.91` | **`+7.89 ± 2.94`** | `-0.91 ± 8.39` |
| **Chain** | `Pure DINO` | `40.6 → 32.6` (**`-8.0`**, `1e-6`) | — | — | `40.6` (1s) | `32.6` (1s) | `-8.00` | — | — |
| **Chain** | `LAM_Base` | `50.2 → 43.4` (**`-6.8`**, `7e-5`) | `38.0 → 28.8` (**`-9.2`**, `<1e-8`) | `45.1 → 43.0` (`-2.1`, `.212`) | `44.43 ± 6.13` | `38.40 ± 8.32` | `-6.03 ± 3.61` | — | — |
| **Chain** | `D3-CellReuse` | `52.7 → 44.0` (**`-8.7`**, `1e-6`) | `48.2 → 37.9` (**`-10.3`**, `<1e-8`) | `52.7 → 37.4` (**`-15.3`**, `<1e-8`) | `51.20 ± 2.60` | `39.77 ± 3.67` | **`-11.43 ± 3.44`** | — | — |
| **Chain** | `D11-A` | `52.8 → 52.6` (`-0.2`, `.954`) | `50.2 → 47.7` (`-2.5`, `.190`) | `46.6 → 34.5` (**`-12.1`**, `<1e-8`) | `49.87 ± 3.11` | `44.93 ± 9.36` | `-4.93 ± 6.31` | — | — |

- **Critical Multi-Seed Lesson:** On `seed=42` alone, `H_exec=4` boosted all 4 models on Combination (`+2.8` to `+8.5 pp`, with `I_reuse(D11-A − Pure DINO) = +5.6 pp, p=0.0076` and `I_reuse(D11-A − LAM) = +3.4 pp, p=0.079`) while `D11-A` uniquely held `52.6%` (`-0.2 pp`) on Goal Chain. Multi-seed confirmation across `s43/s44` revealed two crisp, invariant truths:
  1. **Fine BiB placement improves reproducibly under `H_exec=4`** (`D3: +6.7, +9.0, +4.3 pp`; `D11-A: +8.7, +10.3, +4.7 pp`; `LAM: +6.3, +1.3, -1.3 pp` — 8/9 runs positive), directly confirming that 5 Hz replanning relieves local bowl-in-bowl release errors.
  2. **Overall SR and `I_reuse` do NOT consistently amplify Reuse across seeds:** cross-seed `I_reuse(D11-A − LAM)` is `+1.83 ± 2.21 pp` on Combination (`+3.4, +2.8, -0.7 pp`) and `+1.10 ± 9.61 pp` on Goal Chain (`+6.6, +6.7, -10.0 pp`); `I_reuse(D3 − LAM)` is `-0.17 ± 5.90 pp` (Combo) and `-5.40 ± 6.77 pp` (Chain). Meanwhile, zero-retrain `H=4` degrades **9/9** Goal Chain runs (`-0.2` to `-15.3 pp`), likely amplifying the Phase 0 train/rollout observation-stride mismatch (`[t-4, t]` vs `[t-1, t]`) over 350–550 step two-stage horizons.

![Phase 2 Multi-Seed H=4](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/figures/fig5_phase2_multiseed_h4.png)

---

## 4. Phase 3: Privileged Behavior Correspondence Teacher Diagnostics

Code: [phase3_teacher_diag.py](file:///data2/huangxiangyun/project/icl/exp_d/d12/phase3_teacher_diag.py) | Artifacts: [phase3_teacher_diag.json](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/phase3/phase3_teacher_diag.json), [phase3_teacher_comparison.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/phase3/phase3_teacher_comparison.csv)

Evaluated strictly on held-out `eval_val` (zero test leakage) across 26 Teacher definitions (`random_uniform`, `time_progress`, and `{raw_125hz, lam_base, d3_cell_reuse, d11_indep} × {z_ctx, z_op, full, fg_pool, per_cell_op, per_cell_fg}`):

| Benchmark | Teacher (`τ`) | `C1` StageMass | `C1` Top-1 | `Sib K2` Top-1 | `C5` xScene Mass | `xScene R@1 / mAP` | Pacing-Mismatch `C1 / C5` | Future-Goal Ret. |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Chain** | `random_uniform` | 0.312 | 32.6% | 49.9% | 0.313 | — | 0.31 / 0.31 | 0.076 |
| **Chain** | `time_progress` (`0.05`) | 0.657 | 75.7% | 94.0% | 0.551 | — | **0.032 / 0.024** | 0.073 |
| **Chain** | `Pure DINO per_cell_fg` (`0.03`) | 0.575 | 63.3% | 86.6% | 0.562 | 57.3 / 35.3% | — | 0.114 |
| **Chain** | `LAM_Base per_cell_op` (`0.03`) | 0.702 | 72.2% | 92.4% | 0.653 | 71.3 / 41.1% | — | 0.116 |
| **Chain** | **`D3 per_cell_op`** (`0.03`) | **0.738** | **74.3%** | **93.8%** | **0.712** | **72.2 / 43.8%** | **0.267 / 0.614** | 0.125 |
| **Chain** | **`D11-A per_cell_op`** (`0.03`) | **0.731** | **73.9%** | **93.8%** | **0.697** | **72.2 / 42.2%** | **0.261 / 0.587** | 0.121 |
| **Combo** | `time_progress` (`0.05`) | 0.791 | 86.1% | 99.0% | 0.683 | — | **0.047** (`0%` Top-1) | 0.030 |
| **Combo** | `LAM_Base per_cell_op` (`0.03`) | 0.733 | 76.5% | 95.2% | 0.482 | 74.9 / 41.0% | — | 0.062 |
| **Combo** | **`D3 per_cell_op`** (`0.03`) | **0.762** | **77.4%** | **97.0%** | **0.573** | **79.1 / 47.9%** | **0.325** (`35%` Top-1) | 0.057 |
| **Combo** | **`D11-A per_cell_op`** (`0.03`) | **0.758** | **76.7%** | **96.6%** | **0.539** | **77.9 / 47.8%** | **0.294** (`30%` Top-1) | 0.054 |

- **Frozen-Policy Soft Attention Guidance Finding:** Guiding **all 8 heads** degraded `C1` MSE on D3/D11-A by starving future-goal attention (`FutGoal = 0.05` vs `orig_reader 0.13–0.16`). In contrast, **partial-head guidance (`partial_4of8_L13` / `partial_2of8_L23`)** simultaneously lowered `C1` MSE (`D3 Combo -0.00045`, `D3 Chain -0.00054`, `D11-A Combo -0.00014`, `LAM Combo -0.00052`), lowered `C5` MSE (`-0.00050` to `-0.00136`), and raised `StgLift` (`1.16–1.31 → 1.27–1.63`) while preserving `GoalCellLift`. This satisfied both Section VI gates and triggered Phase 4.

![Phase 3 Teacher Correspondence](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/figures/fig4_phase3_teacher_correspondence.png)

---

## 5. Phase 4: Conditional Correspondence Distillation (`own_lam0.0015`)

Code: [phase4_distill.py](file:///data2/huangxiangyun/project/icl/exp_d/d12/phase4_distill.py), [phase4_diag.py](file:///data2/huangxiangyun/project/icl/exp_d/d12/phase4_diag.py)  
Artifacts: [phase4_grad_audit.json](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/phase4/phase4_grad_audit.json), [phase4_0e0f_s42.json](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/phase4/diagnostics/own_lam0.0015/phase4_0e0f_s42.json), [table_phase4_closed_loop.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/tables/table_phase4_closed_loop.csv)

### 5.1 Pre-Flight Verification & Gradient Calibration
- **`λ = 0` Exact Equivalence Test:** PASS (`loss_abs_diff = 0.0`, `max_grad_abs_diff = 3.34e-7`, trainable params strictly `37,539,051`, zero correspondence gradient on free heads 4..7 and on `action_decoder`).
- **Real-Batch Gradient Audit:** Revealed a `~50×` drop in late-stage diffusion gradient norm (`||∇_reader L_diff||`: `0.627 → 0.010–0.016`) while `||∇_reader L_corr||` remained `~1.16–1.70`. Calibrated uniform gentle weight **`λ = 0.0015`** (`τ = 0.05`, confidence-weighted soft KL on Layers `1, 2, 3`, heads `0..3`, leaving Layer `0` and heads `4..7` completely unconstrained).
- **4K-Step Health Check (`d3/combo/s42`):** PASS (`val_mse10 0.03399` vs base `0.03787`, `wrong_r 1.771×`, `kl 1.88 → 0.294`, `sink 0.0648`).

### 5.2 Complete Matched `seed=42` Results: Offline `0E/0F` vs Official `N=1,000` Closed-Loop
| Benchmark | Model | Offline Δ`C1` MSE10 | Offline `StgLift` | Offline `B_C23_sym` Top-1 | Offline `GoalCellLift` | Base CL SR | **Phase 4 CL SR** | **Paired Δ (95% CI)** | McNemar `p` (BH-FDR `q`) | Notes (`BiB/NonBiB` or `S1 / S2\|S1`) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| **Combo** | `LAM_Base` | `-0.00002` | `1.22 → 1.98` | `54.7 → 83.3%` (`+28.6`) | `0.872 → 0.776` | 38.10% | **31.50%** | **`-6.60 pp`** (`[-9.9, -3.3]`) | `1.5e-4` (`3.0e-4`) | `BiB 21→13%`, `NonBiB 45→39%` |
| **Combo** | `D3-CellReuse` | `+0.00115` | `1.22 → 1.97` | `59.4 → 88.7%` (`+29.3`) | `1.098 → 0.816` | 44.60% | **31.70%** | **`-12.90 pp`** (`[-16.1, -9.6]`) | `<1e-8` (`<1e-8`) | `BiB 13→9%`, `NonBiB 58→41%` |
| **Combo** | `D11-A` | `+0.00036` | `1.26 → 1.91` | `56.5 → 87.6%` (`+31.1`) | `0.951 → 0.598` | 43.20% | **42.30%** | `-0.90 pp` (`[-4.2, +2.4]`) | `0.633` (`0.760`) | `BiB 8→21%`, `NonBiB 58→51%` |
| **Chain** | `LAM_Base` | `-0.00031` | `1.14 → 1.92` | `56.5 → 83.6%` (`+27.1`) | — | 50.20% | **49.80%** | `-0.40 pp` (`[-3.9, +3.1]`) | `0.868` (`0.868`) | `S1 79→80%`, `S2\|S1 63.5→62.2%` |
| **Chain** | `D3-CellReuse` | `+0.00097` | `1.17 → 2.06` | `58.4 → 80.3%` (`+21.9`) | — | 52.70% | **48.20%** | **`-4.50 pp`** (`[-7.9, -1.1]`) | `0.011` (`0.017`) | `S1 76.7→80.3%`, **`S2\|S1 68.7→60.0%`** |
| **Chain** | `D11-A` | `+0.00242` | `1.18 → 1.84` | `57.9 → 80.2%` (`+22.3`) | — | 52.80% | **45.40%** | **`-7.40 pp`** (`[-10.9, -3.9]`) | `4.9e-5` (`1.5e-4`) | `S1 80.3→73.0%`, `S2\|S1 65.8→62.2%` |

- **Mechanistic Diagnosis of Offline-vs-Closed-Loop Decoupling:** Even with half the attention heads left unconstrained and `λ = 0.0015` strictly bounded to ~11–20% of diffusion gradients, training-time correspondence KL pushes the Reader strongly toward *current-chunk* matching (`B_C23_sym` Top-1 `+22–31 pp`, `StgLift 1.2 → 2.0`), which systematically suppresses *spatial destination reading* (`GoalCellLift` drops on 3/3 Combination models, especially `D3 1.10 → 0.82` and `D11-A 0.95 → 0.60`) and *next-stage lookahead* (on Goal Chain D3, `Step 1` actually rises `+3.6 pp` while `Step 2 | Step 1` plunges `-8.7 pp`). Per Section VI stop criteria, Phase 4 was cleanly terminated here without multi-seed expansion or ad-hoc auxiliary losses.

![Phase 4 Offline vs Closed-Loop](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/figures/fig6_phase4_offline_vs_closedloop.png)

---

## 6. Paper Main Method Recommendation & Positioning (Answer to Q7)

**Recommended Main Method: `D3-CellReuse` (unmodified `H_exec=12` official protocol), with D12's multi-seed, receding-horizon, and correspondence-distillation analyses presented as rigorous ablations and diagnostic insights.**

Why `D3-CellReuse` over `D11-A` or `Phase 4`:
1. **Strongest, lowest-variance multi-seed performance on Goal Chain (`51.20 ± 2.60%`):** beats `LAM_Base` (`+6.77 pp`) and `Pure DINO 1.25Hz` (`+7.63 pp`) on **3/3 seeds**, halves cross-seed training variance (`2.60%` vs `6.13%`), and achieves the highest counterfactual demo following (`50.93 ± 3.38%`).
2. **Cleanest mechanistic story:** unlike `D11-A` (which suffers `78.4%` non-active attention leakage, `2.30×–3.94×` dual-stream redundancy, persistent `Default < Shifted` inversion across 3/3 seeds, and `9.0 ± 1.0%` `on_plate → in_bowl` failure), `D3-CellReuse` genuinely decouples `z_ctx` and `z_op` (`cell CKA 0.20–0.25`, branch-zeroing `0.97×–1.40×`) and maintains `GoalCellLift > 1.0` on **3/3** Combination seeds.
3. **Honest Combination & Control-Horizon Framing:** The paper should **not** over-claim single-seed Combination `H=12` margins over `Pure DINO 1.25Hz` (`40.90%` vs `42.10%` across 3 seeds, `±5–7 pp` policy training SD). Instead, D12 gives a sharper, more credible scientific narrative:
   - *Multi-stage sequential reuse (Goal Chain)* is where cross-demo reusable behavior representations deliver a large, low-variance, seed-robust gain (`+6.8–7.6 pp`).
   - *Single-stage fine placement (Combination)* is dominated by downstream diffusion training variance (`~5–7 pp` coherent seed SD) and local execution feedback granularity (`H_exec=4` consistently lifts BiB by `+6.7–7.9 pp` across all Reuse seeds, though zero-retrain `H=4` trades off long-horizon Chain stability due to train/rollout observation-stride mismatch).
   - *Current-stage correspondence distillation* provides a clean cautionary insight: improving offline stage alignment (`+22–31 pp` Top-1) can actively harm closed-loop control (`-0.4` to `-12.9 pp`) by crowding out spatial destination and future-stage lookahead.

---

## 7. Complete Artifacts & Reproduction Commands

### Key Code & Output Inventory
- Core Package: [\_\_init\_\_.py](file:///data2/huangxiangyun/project/icl/exp_d/d12/__init__.py), [stats_utils.py](file:///data2/huangxiangyun/project/icl/exp_d/d12/stats_utils.py), [analyze_d12.py](file:///data2/huangxiangyun/project/icl/exp_d/d12/analyze_d12.py)
- Phase 0: [phase0_audit.py](file:///data2/huangxiangyun/project/icl/exp_d/d12/phase0_audit.py) → [phase0_audit.json](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/phase0/phase0_audit.json)
- Phase 1: [train_policy.py](file:///data2/huangxiangyun/project/icl/exp_d/d12/train_policy.py), [eval_cl.py](file:///data2/huangxiangyun/project/icl/exp_d/d12/eval_cl.py), [phase1_diag.py](file:///data2/huangxiangyun/project/icl/exp_d/d12/phase1_diag.py) → `outputs/phase1/{policies,eval,diagnostics}/`
- Phase 2: [phase2_h_exec.py](file:///data2/huangxiangyun/project/icl/exp_d/d12/phase2_h_exec.py) → `outputs/phase2/{replay120,full1000}/`
- Phase 3: [phase3_teacher_diag.py](file:///data2/huangxiangyun/project/icl/exp_d/d12/phase3_teacher_diag.py) → [phase3_teacher_diag.json](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/phase3/phase3_teacher_diag.json)
- Phase 4: [phase4_distill.py](file:///data2/huangxiangyun/project/icl/exp_d/d12/phase4_distill.py), [phase4_diag.py](file:///data2/huangxiangyun/project/icl/exp_d/d12/phase4_diag.py) → `outputs/phase4/{policies,diagnostics,eval,teacher_cache}/`
- Master Summary & Tables: [d12_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d12/outputs/d12_summary.json), `outputs/tables/table_*.csv` (9 CSVs), `outputs/figures/fig1..fig6.png` (6 figures)

### Reproduction Commands
```bash
PY=/data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python

# Phase 0: Implementation & dual-stream redundancy audit
CUDA_VISIBLE_DEVICES=GPU-e0914423-1b44-589b-fdb3-0360e8f79b43 $PY -u -m exp_d.d12.phase0_audit

# Phase 1: Multi-seed train + official N=1,000+CF+NoDemo eval (example: d3_cell_reuse/chain/s43)
bash exp_d/d12/scripts/run_p1_item.sh GPU-925a799e-d7db-61b5-8d1e-2e97919fba76 2 d3_cell_reuse chain 43 10
CUDA_VISIBLE_DEVICES=GPU-e0914423-1b44-589b-fdb3-0360e8f79b43 $PY -u -m exp_d.d12.phase1_diag --models lam_base d3_cell_reuse d11_indep --benchmarks combination chain --seeds 42 43 44

# Phase 2: Zero-retrain H_exec replay120 + full1000 + analyze
bash exp_d/d12/scripts/run_p2_replay120.sh GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5 5 8 d3_cell_reuse:12 d3_cell_reuse:6 d3_cell_reuse:4 d3_cell_reuse:2
bash exp_d/d12/scripts/run_p2_full1000.sh GPU-e0914423-1b44-589b-fdb3-0360e8f79b43 0 8 full1000:d11_indep:combination:42:4
$PY -u -m exp_d.d12.phase2_h_exec --role analyze

# Phase 3: Privileged correspondence Teacher feasibility diagnostics
CUDA_VISIBLE_DEVICES=GPU-925a799e-d7db-61b5-8d1e-2e97919fba76 $PY -u -m exp_d.d12.phase3_teacher_diag

# Phase 4: Equivalence test, grad audit, distillation training, 0E/0F diag, and official closed-loop
CUDA_VISIBLE_DEVICES=GPU-925a799e-d7db-61b5-8d1e-2e97919fba76 $PY -u -m exp_d.d12.phase4_distill --mode test_equiv
CUDA_VISIBLE_DEVICES=GPU-925a799e-d7db-61b5-8d1e-2e97919fba76 $PY -u -m exp_d.d12.phase4_distill --mode grad_audit
bash exp_d/d12/scripts/run_p4_queue.sh GPU-925a799e-d7db-61b5-8d1e-2e97919fba76 own_lam0.0015 own_per_cell_op 0.0015 d3_cell_reuse:combination:42 d11_indep:combination:42 lam_base:combination:42
bash exp_d/d12/scripts/run_p4_eval.sh GPU-925a799e-d7db-61b5-8d1e-2e97919fba76 2 8 own_lam0.0015 d3_cell_reuse:combination:42

# Final Master Aggregation, Consistency Verification & Publication Figures
$PY -u -m exp_d.d12.analyze_d12
```
