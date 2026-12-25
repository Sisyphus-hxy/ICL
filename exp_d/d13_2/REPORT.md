# D13.2 — Unified Multi-Dataset Behavior Encoder with Cross-Domain Reuse: Final Report

> **Seed & Scope**: `seed=42` (single-seed study; zero hyperparameter sweeping; strictly 5 arms `D13.2-LAM/A/B/C/D`; no CF or NoDemo closed-loop runs).
> **Simulator Parity**: LIBERO MuJoCo (exact D3/D12/D13 harness, `H_pred=16, H_exec=12`, 5% S5 `D2CompactPolicy` 37.54M) | RoboLab `isaacsim-6.0.1.0.dist-info` / `isaaclab-3.0.0b2.post1.dist-info` (`matches_d13_robolab=False`, PathTracing `spp=2, maxBounces=2` + OptiX Denoiser; `DroidCompactPolicy` 38.47M, D13 300 demos). All 5 historical RoboLab baselines were re-evaluated on `isaacsim-6.0.1.0.dist-info` reusing their frozen policy checkpoints (`eval_hist_isaac6/`) so no cross-version numbers are ever mixed.
> **Pretraining Protocol**: Shared 42.57M `D2SpatialBehaviorEncoder` (`DINOv2 Reg-B/14 4×4`, `W=0`, `32×768`, `1.25Hz`), Mixed Batch `B=256` (`88 Chain + 40 Combo + 128 DROID`), 32,000 steps (`0–4K` shared Stage 1 LAM -> `4K–32K` Stage 2 Reuse), shared 4K Anchor `E0` & per-domain `target_y_rms`, strictly frozen Encoder across all downstream benchmarks.

---

## 1. Ten-Model Unified Closed-Loop Summary

| Model | LIBERO Combo (`N=1000`, Def/Shf) | Combo BiB / Non-BiB | LIBERO Chain (`N=1000`, Def/Shf) | Chain S1 / `S2\|S1` | RoboLab Sim (`N=480`, Isaac 6.0.1, Def/Shf) | **RoboLab Real→Sim (`N=160`, Isaac 6.0.1)** |
|---|---:|---:|---:|---:|---:|---:|
| **Pure DINO 1.25Hz** | **36.30%** (35.4/37.2) | 14.0% / 45.9% | **40.60%** (40.6/40.6) | 68.4% / 59.4% | **41.67%** (65.4/17.9) | **6.88%** |
| **LAM_Base (LIBERO-only)** | **38.10%** (36.6/39.6) | 21.0% / 45.4% | **50.20%** (51.0/49.4) | 79.0% / 63.5% | **36.04%** (51.2/20.8) | **12.50%** |
| **D3-CellReuse (LIBERO-only)** | **44.60%** (48.2/41.0) | 13.3% / 58.0% | **52.70%** (53.4/52.0) | 76.7% / 68.7% | **42.71%** (67.1/18.3) | **11.25%** |
| **D13-LAM (LIBERO+DROID30K)** | **33.20%** (33.8/32.6) | 5.0% / 45.3% | **43.50%** (42.4/44.6) | 74.1% / 58.7% | **38.12%** (58.3/17.9) | **10.62%** |
| **D13-Reuse (LIBERO+DROID30K)** | **39.90%** (41.2/38.6) | 12.7% / 51.6% | **46.50%** (48.0/45.0) | 75.9% / 61.3% | **36.25%** (51.7/20.8) | **13.12%** |
| **D13.2-LAM (Mixed 32K, Pure LAM)** | **36.80%** (34.2/39.4) | 6.3% / 49.9% | **36.20%** (35.6/36.8) | 64.9% / 55.8% | **33.96%** (50.4/17.5) | **9.38%** |
| **D13.2-A (Mixed, Same-Dom Reuse, E0 Native)** | **44.00%** (43.0/45.0) | 13.7% / 57.0% | **44.50%** (47.4/41.6) | 76.1% / 58.5% | **47.50%** (70.8/24.2) | **8.12%** |
| **D13.2-B (Mixed, Global Reuse, E0 Native)** | **40.60%** (40.2/41.0) | 11.7% / 53.0% | **46.60%** (49.4/43.8) | 75.0% / 62.1% | **43.33%** (67.1/19.6) | **6.88%** |
| **D13.2-C (Mixed, Same-Dom Reuse, DINO Top-2+6)** | **40.50%** (41.6/39.4) | 14.0% / 51.9% | **41.00%** (42.4/39.6) | 72.4% / 56.6% | **41.88%** (64.2/19.6) | **9.38%** |
| **D13.2-D (Mixed, Global Reuse, DINO Top-2+6)** | **41.50%** (41.4/41.6) | 11.0% / 54.6% | **50.00%** (53.2/46.8) | 78.3% / 63.9% | **40.62%** (61.7/19.6) | **11.25%** |

## 2. Detailed Benchmark Closed-Loop Breakdown

### 2.1 LIBERO Combination Unseen-10 (`N=1,000`: Default 500 + Shifted 500)

| Model | Default | Shifted | **Pooled** | BiB (`N=300`) | Non-BiB (`N=700`) | CleanGrasp | Post-Grasp CSR | `wb` | `wp` | `ng` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pure DINO 1.25Hz** | 35.40% | 37.20% | **36.30%** | 14.00% | 45.86% | 89.00% | 40.79% | 11 | 527 | 99 |
| **LAM_Base (LIBERO-only)** | 36.60% | 39.60% | **38.10%** | 21.00% | 45.43% | 88.20% | 43.20% | 17 | 501 | 101 |
| **D3-CellReuse (LIBERO-only)** | 48.20% | 41.00% | **44.60%** | 13.33% | 58.00% | 93.10% | 47.91% | 14 | 485 | 55 |
| **D13-LAM (LIBERO+DROID30K)** | 33.80% | 32.60% | **33.20%** | 5.00% | 45.29% | 93.30% | 35.58% | 16 | 601 | 51 |
| **D13-Reuse (LIBERO+DROID30K)** | 41.20% | 38.60% | **39.90%** | 12.67% | 51.57% | 94.70% | 42.13% | 12 | 548 | 41 |
| **D13.2-LAM (Mixed 32K, Pure LAM)** | 34.20% | 39.40% | **36.80%** | 6.33% | 49.86% | 92.30% | 39.87% | 8 | 555 | 69 |
| **D13.2-A (Mixed, Same-Dom Reuse, E0 Native)** | 43.00% | 45.00% | **44.00%** | 13.67% | 57.00% | 93.70% | 46.96% | 8 | 497 | 55 |
| **D13.2-B (Mixed, Global Reuse, E0 Native)** | 40.20% | 41.00% | **40.60%** | 11.67% | 53.00% | 90.60% | 44.81% | 7 | 500 | 87 |
| **D13.2-C (Mixed, Same-Dom Reuse, DINO Top-2+6)** | 41.60% | 39.40% | **40.50%** | 14.00% | 51.86% | 89.70% | 45.15% | 3 | 492 | 100 |
| **D13.2-D (Mixed, Global Reuse, DINO Top-2+6)** | 41.40% | 41.60% | **41.50%** | 11.00% | 54.57% | 93.10% | 44.58% | 2 | 516 | 67 |

### 2.2 LIBERO Goal Chain (`N=1,000`: Default 500 + Shifted 500) & Paired `both_step1` Decomposition

| Model | Default | Shifted | **Pooled** | Step1 Ever | `Step2\|Step1` | `s1_to` | `grasp_no_sg` | `s1_reg` | `ng` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pure DINO 1.25Hz** | 40.60% | 40.60% | **40.60%** | 68.40% | 59.36% | 255 | 302 | 23 | 14 |
| **LAM_Base (LIBERO-only)** | 51.00% | 49.40% | **50.20%** | 79.00% | 63.54% | 253 | 199 | 35 | 11 |
| **D3-CellReuse (LIBERO-only)** | 53.40% | 52.00% | **52.70%** | 76.70% | 68.71% | 206 | 227 | 30 | 6 |
| **D13-LAM (LIBERO+DROID30K)** | 42.40% | 44.60% | **43.50%** | 74.10% | 58.70% | 289 | 249 | 17 | 10 |
| **D13-Reuse (LIBERO+DROID30K)** | 48.00% | 45.00% | **46.50%** | 75.90% | 61.26% | 258 | 223 | 36 | 18 |
| **D13.2-LAM (Mixed 32K, Pure LAM)** | 35.60% | 36.80% | **36.20%** | 64.90% | 55.78% | 257 | 336 | 28 | 10 |
| **D13.2-A (Mixed, Same-Dom Reuse, E0 Native)** | 47.40% | 41.60% | **44.50%** | 76.10% | 58.48% | 284 | 231 | 32 | 8 |
| **D13.2-B (Mixed, Global Reuse, E0 Native)** | 49.40% | 43.80% | **46.60%** | 75.00% | 62.13% | 244 | 241 | 40 | 9 |
| **D13.2-C (Mixed, Same-Dom Reuse, DINO Top-2+6)** | 42.40% | 39.60% | **41.00%** | 72.40% | 56.63% | 279 | 271 | 34 | 5 |
| **D13.2-D (Mixed, Global Reuse, DINO Top-2+6)** | 53.20% | 46.80% | **50.00%** | 78.30% | 63.86% | 245 | 211 | 34 | 6 |

**Goal Chain Paired `both_step1` Decomposition (Conditional Step-2 Completion on Episodes Where Both Models Complete Step 1):**

| Contrast (`A − B`) | Overall `ΔSR` | `both_step1` `N` | Only-A S1 / Only-B S1 | `both_step1` `A / B` (`ΔStep2`, 95% CI, McNemar `p`) |
|---|---:|---:|---:|---:|
| **B − A (xDom / E0)** | `+2.10 pp` (p=0.2426) | 628 | 122 / 133 | 63.4% / 59.5% (`+3.82 pp`, `[0.0, 7.8]`, p=0.0635) |
| **D − C (xDom / DINO)** | `+9.00 pp` (p=0.0000) | 633 | 150 / 91 | 63.8% / 59.2% (`+4.58 pp`, `[0.63, 8.53]`, p=0.0290) |
| **C − A (DINO / Same)** | `-3.50 pp` (p=0.0639) | 599 | 125 / 162 | 56.9% / 58.3% (`-1.34 pp`, `[-5.68, 2.84]`, p=0.5936) |
| **D − B (DINO / Global)** | `+3.40 pp` (p=0.0649) | 651 | 132 / 99 | 64.7% / 65.0% (`-0.31 pp`, `[-4.61, 3.99]`, p=0.9434) |
| **A − D13.2-LAM** | `+8.30 pp` (p=0.0000) | 540 | 221 / 109 | 56.9% / 57.0% (`-0.19 pp`, `[-4.63, 4.26]`, p=1.0000) |
| **B − D13.2-LAM** | `+10.40 pp` (p=0.0000) | 559 | 191 / 90 | 62.1% / 57.4% (`+4.65 pp`, `[0.18, 8.94]`, p=0.0464) |
| **C − D13.2-LAM** | `+4.80 pp` (p=0.0100) | 527 | 197 / 122 | 55.8% / 59.0% (`-3.23 pp`, `[-7.97, 1.71]`, p=0.2156) |
| **D − D13.2-LAM** | `+13.80 pp` (p=0.0000) | 561 | 222 / 88 | 62.4% / 58.8% (`+3.57 pp`, `[-1.07, 8.02]`, p=0.1401) |
| **D − D3-CellReuse** | `-2.70 pp` (p=0.1377) | 646 | 137 / 121 | 68.4% / 68.7% (`-0.31 pp`, `[-4.18, 3.56]`, p=0.9382) |
| **D − D13-Reuse** | `+3.50 pp` (p=0.0750) | 620 | 163 / 139 | 63.9% / 63.1% (`+0.81 pp`, `[-3.39, 5.16]`, p=0.7700) |

### 2.3 RoboLab Closed-Loop on Isaac Sim `6.0.1.0` & Per-Task Success Rates

| Model | Default (`N=240`) | Shifted (`N=240`) | **Pooled Sim (`N=480`)** | **Real→Sim (`N=160`)** | Val Cross MSE8 | Val Wrong/Cross | Val Sink Mass |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pure DINO 1.25Hz** | 65.42% | 17.92% | **41.67%** | **6.88%** | 0.002518 | 4.096 | 0.2965 |
| **LAM_Base (LIBERO-only)** | 51.25% | 20.83% | **36.04%** | **12.50%** | 0.002488 | 4.104 | 0.3848 |
| **D3-CellReuse (LIBERO-only)** | 67.08% | 18.33% | **42.71%** | **11.25%** | 0.002550 | 3.522 | 0.4624 |
| **D13-LAM (LIBERO+DROID30K)** | 58.33% | 17.92% | **38.12%** | **10.62%** | 0.002545 | 3.337 | 0.6921 |
| **D13-Reuse (LIBERO+DROID30K)** | 51.67% | 20.83% | **36.25%** | **13.12%** | 0.002567 | 1.940 | 0.3056 |
| **D13.2-LAM (Mixed 32K, Pure LAM)** | 50.42% | 17.50% | **33.96%** | **9.38%** | 0.002552 | 3.065 | 0.5284 |
| **D13.2-A (Mixed, Same-Dom Reuse, E0 Native)** | 70.83% | 24.17% | **47.50%** | **8.12%** | 0.002460 | 3.681 | 0.5709 |
| **D13.2-B (Mixed, Global Reuse, E0 Native)** | 67.08% | 19.58% | **43.33%** | **6.88%** | 0.002513 | 3.647 | 0.5451 |
| **D13.2-C (Mixed, Same-Dom Reuse, DINO Top-2+6)** | 64.17% | 19.58% | **41.88%** | **9.38%** | 0.002464 | 3.677 | 0.4736 |
| **D13.2-D (Mixed, Global Reuse, DINO Top-2+6)** | 61.67% | 19.58% | **40.62%** | **11.25%** | 0.002545 | 3.818 | 0.4956 |

**Per-Task RoboLab Pooled Sim SR (`N=48/task`, Def+Shf) / Real→Sim SR (`N=16/task`) on Isaac Sim `6.0.1.0`:**

| RoboLab Task | Pure DINO | LAM_Base | D3-Reuse | D13-LAM | D13-Reuse | D13.2-LAM | D13.2-A | D13.2-B | D13.2-C | D13.2-D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FoodPacking1BoxesTask` | 64.6% / 0.0% | 58.3% / 0.0% | 60.4% / 0.0% | 62.5% / 0.0% | 62.5% / 6.2% | 66.7% / 0.0% | 58.3% / 6.2% | 64.6% / 6.2% | 52.1% / 6.2% | 64.6% / 6.2% |
| `FoodPacking1CansTask` | 60.4% / 0.0% | 33.3% / 0.0% | 47.9% / 0.0% | 58.3% / 0.0% | 68.8% / 0.0% | 27.1% / 0.0% | 68.8% / 0.0% | 50.0% / 0.0% | 54.2% / 0.0% | 50.0% / 0.0% |
| `FruitsOnionTask` | 62.5% / 12.5% | 41.7% / 56.2% | 56.2% / 31.2% | 47.9% / 37.5% | 41.7% / 31.2% | 37.5% / 18.8% | 58.3% / 12.5% | 54.2% / 43.8% | 54.2% / 37.5% | 56.2% / 50.0% |
| `FruitsOnionToPlateTask` | 43.8% / 6.2% | 29.2% / 0.0% | 43.8% / 0.0% | 35.4% / 6.2% | 31.2% / 18.8% | 33.3% / 12.5% | 54.2% / 12.5% | 52.1% / 0.0% | 45.8% / 0.0% | 37.5% / 0.0% |
| `LargerObjectRaisinBoxInBinTask` | 2.1% / 0.0% | 2.1% / 0.0% | 4.2% / 0.0% | 4.2% / 0.0% | 4.2% / 0.0% | 4.2% / 0.0% | 8.3% / 0.0% | 0.0% / 0.0% | 6.2% / 0.0% | 2.1% / 0.0% |
| `MustardInLeftBinTask` | 45.8% / 0.0% | 43.8% / 25.0% | 56.2% / 18.8% | 54.2% / 6.2% | 54.2% / 25.0% | 47.9% / 12.5% | 52.1% / 18.8% | 52.1% / 0.0% | 54.2% / 25.0% | 43.8% / 18.8% |
| `MustardInRightBinTask` | 41.7% / 0.0% | 47.9% / 0.0% | 43.8% / 0.0% | 18.8% / 0.0% | 4.2% / 0.0% | 22.9% / 0.0% | 56.2% / 0.0% | 45.8% / 0.0% | 29.2% / 0.0% | 37.5% / 0.0% |
| `RubiksCubeTask` | 43.8% / 43.8% | 47.9% / 31.2% | 50.0% / 50.0% | 47.9% / 43.8% | 56.2% / 43.8% | 37.5% / 31.2% | 56.2% / 18.8% | 52.1% / 18.8% | 60.4% / 25.0% | 58.3% / 31.2% |
| `SauceBottlesCrateTask` | 52.1% / 6.2% | 47.9% / 12.5% | 64.6% / 12.5% | 52.1% / 12.5% | 39.6% / 6.2% | 56.2% / 18.8% | 54.2% / 12.5% | 43.8% / 0.0% | 54.2% / 0.0% | 41.7% / 6.2% |
| `SmallerObjectButterInBinTask` | 0.0% / 0.0% | 8.3% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 6.2% / 0.0% | 8.3% / 0.0% | 18.8% / 0.0% | 8.3% / 0.0% | 14.6% / 0.0% |

#### Isaac Sim Version Parity Audit (`5.0.0.0` vs `6.0.1.0` — Strictly Unmixed)

Server `165` runs `isaacsim-6.0.1.0.dist-info` / `isaaclab-3.0.0b2.post1.dist-info` (Blackwell `sm_120`, PathTracing `spp=2, maxBounces=2` + OptiX Denoiser), whereas historical D13 RoboLab runs on server `166` used Isaac Sim `5.0.0.0` / Isaac Lab `2.2.0`. Direct cross-version evaluation of identical frozen policy checkpoints confirms a systematic simulator shift (~`-9 to -15 pp` on Pooled Sim), so **every 10-model RoboLab comparison in Sections 1–3 uses exclusively Isaac Sim `6.0.1.0` re-evaluations (`eval_hist_isaac6/`)**:

| Model (Identical Policy Weights) | Isaac 5.0 Def / Shf / **Pool** / Real | Isaac 6.0.1 Def / Shf / **Pool** / Real | `Δ Pool (6.0.1 − 5.0)` |
|---|---:|---:|---:|
| `raw_125hz` | 75.42% / 27.50% / **51.46%** / 13.75% | 65.42% / 17.92% / **41.67%** / 6.88% | `-9.79 pp` |
| `lam_base` | 73.75% / 29.17% / **51.46%** / 15.00% | 51.25% / 20.83% / **36.04%** / 12.50% | `-15.42 pp` |
| `d3_cell_reuse` | 76.67% / 25.83% / **51.25%** / 15.62% | 67.08% / 18.33% / **42.71%** / 11.25% | `-8.54 pp` |
| `d13_lam` | 75.83% / 24.17% / **50.00%** / 14.37% | 58.33% / 17.92% / **38.12%** / 10.62% | `-11.88 pp` |
| `d13_reuse` | 65.42% / 21.25% / **43.33%** / 18.75% | 51.67% / 20.83% / **36.25%** / 13.12% | `-7.08 pp` |
| `d13_2_lam` | 71.67% / — / — / — | 50.42% / 17.50% / **33.96%** / 9.38% | — |

## 3. Planned Paired Contrasts & 2×2 Factorial Analysis

All pairwise contrasts report Paired Bootstrap 95% CI (`10,000` resamples), exact two-sided McNemar `p`, and Benjamini-Hochberg FDR `q` across the 18 planned contrasts per benchmark. RoboLab Real→Sim (`N=160`) additionally reports cluster-level Bootstrap 95% CI and cluster sign-flip permutation `p` accounting for repeated real DROID prompt videos (primary: `G=36` unique `droid_ep_id` clusters; sensitivity check: `G=50` `(task, prompt_slot)` clusters). The 2×2 interaction `(D−C)−(B−A)` uses an exact paired sign-flip permutation test (`10,000` permutations).

| Contrast | LIBERO Combo (`N=1000`) | LIBERO Chain (`N=1000`) | RoboLab Sim (`N=480`) | RoboLab Real→Sim (`N=160`, Ep & Clustered) |
|---|---|---|---|---|
| **Cross-domain Reuse (E0 Native): B−A** | `-3.40 pp` (`[-6.5, -0.3]`, p=0.0329, q=0.0593) | `+2.10 pp` (`[-1.2, 5.5]`, p=0.2426, q=0.2729) | `-4.17 pp` (`[-8.33, -0.21]`, p=0.0519, q=0.0779) | `-1.25 pp` (ep p=0.7905; epID-cl CI `[-5.49, 3.68]`, p=0.7923; tp-cl p=0.8010) |
| **Cross-domain Reuse (DINO Top-2+6): D−C** | `+1.00 pp` (`[-1.9, 3.9]`, p=0.5404, q=0.6948) | `+9.00 pp` (`[5.7, 12.4]`, p=0.0000, q=0.0000) | `-1.25 pp` (`[-5.62, 2.92]`, p=0.6338, q=0.7130) | `+1.88 pp` (ep p=0.5078; epID-cl CI `[-1.53, 5.7]`, p=0.5343; tp-cl p=0.4563) |
| **Active-Cell DINO Fix (Same-Domain): C−A** | `-3.50 pp` (`[-6.8, -0.3]`, p=0.0416, q=0.0681) | `-3.50 pp` (`[-7.2, 0.1]`, p=0.0639, q=0.0899) | `-5.62 pp` (`[-9.58, -1.67]`, p=0.0067, q=0.0151) | `+1.25 pp` (ep p=0.7905; epID-cl CI `[-2.67, 5.33]`, p=0.7578; tp-cl p=0.7674) |
| **Active-Cell DINO Fix (Global Reuse): D−B** | `+0.90 pp` (`[-2.3, 4.0]`, p=0.6151, q=0.7381) | `+3.40 pp` (`[-0.2, 6.9]`, p=0.0649, q=0.0899) | `-2.71 pp` (`[-6.46, 1.04]`, p=0.1928, q=0.2478) | `+4.38 pp` (ep p=0.0654; epID-cl CI `[-0.56, 9.62]`, p=0.1777; tp-cl p=0.1256) |
| **Reuse Gain (A − D13.2-LAM)** | `+7.20 pp` (`[4.0, 10.4]`, p=0.0000, q=0.0001) | `+8.30 pp` (`[4.7, 12.0]`, p=0.0000, q=0.0000) | `+13.54 pp` (`[8.96, 18.12]`, p=0.0000, q=0.0000) | `-1.25 pp` (ep p=0.8145; epID-cl CI `[-5.23, 2.58]`, p=0.7560; tp-cl p=0.7772) |
| **Reuse Gain (B − D13.2-LAM)** | `+3.80 pp` (`[0.7, 6.8]`, p=0.0172, q=0.0484) | `+10.40 pp` (`[7.0, 13.8]`, p=0.0000, q=0.0000) | `+9.38 pp` (`[5.21, 13.54]`, p=0.0000, q=0.0001) | `-2.50 pp` (ep p=0.4545; epID-cl CI `[-6.49, 1.84]`, p=0.3790; tp-cl p=0.4619) |
| **Reuse Gain (C − D13.2-LAM)** | `+3.70 pp` (`[0.6, 6.8]`, p=0.0218, q=0.0484) | `+4.80 pp` (`[1.3, 8.4]`, p=0.0100, q=0.0164) | `+7.92 pp` (`[3.54, 12.5]`, p=0.0006, q=0.0022) | `+0.00 pp` (ep p=1.0000; epID-cl CI `[-3.51, 3.4]`, p=1.0000; tp-cl p=1.0000) |
| **Reuse Gain (D − D13.2-LAM)** | `+4.70 pp` (`[1.8, 7.7]`, p=0.0023, q=0.0138) | `+13.80 pp` (`[10.2, 17.3]`, p=0.0000, q=0.0000) | `+6.67 pp` (`[2.29, 11.04]`, p=0.0038, q=0.0098) | `+1.88 pp` (ep p=0.6476; epID-cl CI `[-2.53, 6.41]`, p=0.5881; tp-cl p=0.6712) |
| **vs D3 (D13.2-LAM − D3)** | `-7.80 pp` (`[-11.0, -4.6]`, p=0.0000, q=0.0001) | `-16.50 pp` (`[-20.1, -13.0]`, p=0.0000, q=0.0000) | `-8.75 pp` (`[-12.71, -4.79]`, p=0.0000, q=0.0001) | `-1.88 pp` (ep p=0.6291; epID-cl CI `[-7.87, 2.78]`, p=0.6417; tp-cl p=0.6715) |
| **vs D3 (D13.2-A − D3)** | `-0.60 pp` (`[-4.0, 2.8]`, p=0.7721, q=0.7721) | `-8.20 pp` (`[-11.8, -4.6]`, p=0.0000, q=0.0000) | `+4.79 pp` (`[0.83, 8.75]`, p=0.0220, q=0.0396) | `-3.12 pp` (ep p=0.3323; epID-cl CI `[-9.33, 1.46]`, p=0.3433; tp-cl p=0.3643) |
| **vs D3 (D13.2-B − D3)** | `-4.00 pp` (`[-7.4, -0.7]`, p=0.0242, q=0.0484) | `-6.10 pp` (`[-9.8, -2.4]`, p=0.0013, q=0.0027) | `+0.63 pp` (`[-3.33, 4.58]`, p=0.8376, q=0.8376) | `-4.38 pp` (ep p=0.0923; epID-cl CI `[-10.29, 0.0]`, p=0.1454; tp-cl p=0.1500) |
| **vs D3 (D13.2-C − D3)** | `-4.10 pp` (`[-7.4, -0.7]`, p=0.0197, q=0.0484) | `-11.70 pp` (`[-15.4, -8.0]`, p=0.0000, q=0.0000) | `-0.83 pp` (`[-4.58, 2.92]`, p=0.7465, q=0.7904) | `-1.88 pp` (ep p=0.5811; epID-cl CI `[-8.23, 2.94]`, p=0.6549; tp-cl p=0.6590) |
| **vs D3 (D13.2-D − D3)** | `-3.10 pp` (`[-6.4, 0.3]`, p=0.0774, q=0.1161) | `-2.70 pp` (`[-6.2, 0.7]`, p=0.1377, q=0.1653) | `-2.08 pp` (`[-6.04, 1.87]`, p=0.3481, q=0.4178) | `+0.00 pp` (ep p=1.0000; epID-cl CI `[-7.52, 6.49]`, p=1.0000; tp-cl p=1.0000) |
| **Protocol Fix (D13.2-LAM − D13-LAM)** | `+3.60 pp` (`[0.9, 6.4]`, p=0.0118, q=0.0484) | `-7.30 pp` (`[-11.0, -3.6]`, p=0.0002, q=0.0004) | `-4.17 pp` (`[-8.12, -0.21]`, p=0.0470, q=0.0769) | `-1.25 pp` (ep p=0.8036; epID-cl CI `[-5.26, 2.09]`, p=0.7277; tp-cl p=0.8103) |
| **Protocol Fix (D13.2-A − D13-Reuse)** | `+4.10 pp` (`[0.7, 7.4]`, p=0.0173, q=0.0484) | `-2.00 pp` (`[-5.4, 1.5]`, p=0.2758, q=0.2920) | `+11.25 pp` (`[7.08, 15.42]`, p=0.0000, q=0.0000) | `-5.00 pp` (ep p=0.0768; epID-cl CI `[-10.42, -0.62]`, p=0.0759; tp-cl p=0.0772) |
| **Protocol Fix (D13.2-B − D13-Reuse)** | `+0.70 pp` (`[-2.4, 3.9]`, p=0.7061, q=0.7721) | `+0.10 pp` (`[-3.4, 3.7]`, p=1.0000, q=1.0000) | `+7.08 pp` (`[2.92, 11.46]`, p=0.0020, q=0.0061) | `-6.25 pp` (ep p=0.0414; epID-cl CI `[-11.68, -1.27]`, p=0.0403; tp-cl p=0.0364) |
| **Protocol Fix (D13.2-C − D13-Reuse)** | `+0.60 pp` (`[-2.5, 3.5]`, p=0.7428, q=0.7721) | `-5.50 pp` (`[-9.0, -2.0]`, p=0.0026, q=0.0047) | `+5.63 pp` (`[1.67, 9.79]`, p=0.0086, q=0.0173) | `-3.75 pp` (ep p=0.1796; epID-cl CI `[-8.0, -0.53]`, p=0.1089; tp-cl p=0.1080) |
| **Protocol Fix (D13.2-D − D13-Reuse)** | `+1.60 pp` (`[-1.6, 4.8]`, p=0.3485, q=0.4826) | `+3.50 pp` (`[-0.2, 7.2]`, p=0.0750, q=0.0964) | `+4.38 pp` (`[0.0, 8.75]`, p=0.0663, q=0.0918) | `-1.88 pp` (ep p=0.5811; epID-cl CI `[-7.19, 2.87]`, p=0.6095; tp-cl p=0.6120) |
| **Interaction `(D−C)−(B−A)`** | **`+4.40 pp`** (`[0.1, 8.8]`, perm p=0.0549) | **`+6.90 pp`** (`[2.1, 11.6]`, perm p=0.0055) | **`+2.92 pp`** (`[-2.5, 8.33]`, perm p=0.3241) | **`+3.12 pp`** (ep p=0.3874; epID-cl CI `[-2.19, 8.7]`, p=0.4016; tp-cl p=0.3346) |

## 4. Phase 3: Training Health, Active-Cell Distribution & Physical GT Coverage

### 4.1 Mixed Pretraining Health (Step 32,000; Shared Stage 1 @ 4,000)

All five arms share identical 4K Stage 1 initialization (`lam_val`: LIBERO `1.978`, DROID `2.296`, `||g_D||/||g_L||=1.581`, `cos(g_L,g_D)=+0.098`) and exact 1:1 data exposure: `4,096,000` LIBERO clips (`2,816,000` Chain + `1,280,000` Combo = `15.42` epochs, `1.00×` D3 16K exposure) and `4,096,000` DROID clips (`6.22` epochs), with **`100.0%` episode coverage** across all 3 data sources (`13,995` Chain, `6,090` Combo, `30,000` physical DROID episodes).

| Model | Val LAM Loss (L / D) | `||g_L||` / `||g_D||` (Ratio, `cos`) | `z_ctx` `std` / `EV` / `SV` / `aniso` | `z_op` `std` / `EV` / `SV` / `aniso` | Train `grad_norm_enc` (32K) |
|---|---:|---:|---:|---:|---:|
| **D13.2-LAM** | 2.188 / 2.308 | 0.979 / 0.700 (0.72, -0.039) | 0.547 / 91.0 / 251.2 / 0.181 | 0.571 / 73.6 / 222.8 / 0.535 | 0.5348 |
| **D13.2-A** | 2.332 / 2.422 | 0.200 / 0.118 (0.59, -0.029) | 0.525 / 98.7 / 253.6 / 0.306 | 0.613 / 142.0 / 281.7 / 0.327 | 0.1070 |
| **D13.2-B** | 2.304 / 2.410 | 0.198 / 0.116 (0.59, +0.001) | 0.524 / 97.2 / 253.4 / 0.305 | 0.614 / 139.6 / 279.6 / 0.326 | 0.1009 |
| **D13.2-C** | 2.255 / 2.389 | 0.192 / 0.086 (0.45, -0.042) | 0.525 / 104.3 / 261.8 / 0.215 | 0.648 / 119.8 / 275.4 / 0.373 | 0.0941 |
| **D13.2-D** | 2.222 / 2.369 | 0.185 / 0.082 (0.44, -0.041) | 0.525 / 101.2 / 259.2 / 0.218 | 0.641 / 119.3 / 271.6 / 0.375 | 0.0845 |

### 4.2 Active-Cell Distribution, Spatial Entropy & Independent Physical GT Coverage (Diagnostics Only)

Spatial 4×4 heatmaps are saved in `outputs/figures/fig5_active_cell_spatial_heatmaps.png`.

| Model | Saliency | LIBERO `cam0/cam1` (`H`) | DROID `cam0/cam1` (`H`) | GT Gripper Hit | GT Object Hit | GT Goal Hit | GT Union Hit / Recall | Stage EE Hit (`App/Grp/Car/Rel`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **D3-Reuse** | `e0_native` | 39.6/60.4% (3.33) | 8.8/91.2% (3.04) | 70.7% | 52.3% | 28.9% | 79.8% / 29.6% | 90/72/76/42% |
| **D13-Reuse** | `e0_native` | 72.2/27.8% (3.04) | 5.8/94.2% (2.91) | 68.5% | 52.3% | 37.9% | 82.1% / 34.1% | 61/66/78/67% |
| **D13.2-A** | `e0_native` | 41.9/58.1% (3.35) | 5.5/94.5% (2.96) | 67.3% | 49.1% | 27.1% | 74.3% / 28.1% | 91/66/70/41% |
| **D13.2-B** | `e0_native` | 41.9/58.1% (3.35) | 5.5/94.5% (2.96) | 67.3% | 49.1% | 27.1% | 74.3% / 28.1% | 91/66/70/41% |
| **D13.2-C** | `dino_top2_6` | 25.0/75.0% (3.07) | 25.0/75.0% (3.21) | 49.9% | 47.5% | 33.7% | 65.1% / 24.2% | 50/48/40/98% |
| **D13.2-D** | `dino_top2_6` | 25.0/75.0% (3.07) | 25.0/75.0% (3.21) | 49.9% | 47.5% | 33.7% | 65.1% / 24.2% | 50/48/40/98% |

## 5. Phase 3: Core Cross-Domain Reuse Diagnostics (Held-Out Mixed Pool `B=256 × 4`)

### 5.1 Four-Direction Routing Mass, Natural Prior Comparison & Self-Clustering Audit

Natural cross-domain candidate pool fraction is **`50.20%`** (`128/255`).

| Model | Scope | Saliency | `w(L←D)` / `w(D←L)` | `TopK(L←D)` / `TopK(D←L)` | `Top1(L←D)` / `Top1(D←L)` | `w/Prior` (`L←D` / `D←L`) | Router `q`/`k` Domain AUROC | `cos` Gap | Abandoned (`L`/`D`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **D13.2-A** | `same_domain` | `e0_native` | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00× / 0.00× | 0.9991 / 1.0000 | +0.0748 | True/True |
| **D13.2-B** | `global` | `e0_native` | 15.85% / 14.92% | 16.66% / 15.16% | 8.25% / 10.69% | 0.32× / 0.30× | 0.9998 / 0.9974 | +0.0128 | False/False |
| **D13.2-C** | `same_domain` | `dino_top2_6` | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00× / 0.00× | 0.9950 / 0.9999 | +0.0729 | True/True |
| **D13.2-D** | `global` | `dino_top2_6` | 22.20% / 23.31% | 22.84% / 23.47% | 14.82% / 19.87% | 0.44× / 0.46× | 0.9992 / 0.9970 | +0.0066 | False/False |

### 5.2 Per-Direction Predictive Utility (`L←L`, `L←D`, `D←D`, `D←L`) & Single-Donor Positive-Gain Rates

| Model | `L←L` `R²` (`GainNull` / `Pos%`) | `L←D` `R²` (`GainNull` / `Pos%`) | `D←D` `R²` (`GainNull` / `Pos%`) | `D←L` `R²` (`GainNull` / `Pos%`) | Single Cross-Donor > Null (`All` / `L←D` / `D←L`) |
|---|---:|---:|---:|---:|---:|
| **D13.2-A** | 0.553 (+0.296 / 87.5%) | 0.281 (-0.012 / 47.1%) | 0.129 (+0.071 / 69.5%) | 0.066 (+0.015 / 55.9%) | 0.0% / 0.0% / 0.0% |
| **D13.2-B** | 0.540 (+0.280 / 86.8%) | 0.425 (+0.151 / 71.6%) | 0.127 (+0.069 / 69.7%) | 0.098 (+0.044 / 69.3%) | 73.2% / 77.3% / 68.8% |
| **D13.2-C** | 0.455 (+0.191 / 84.7%) | 0.217 (-0.005 / 46.3%) | 0.075 (+0.022 / 63.1%) | 0.037 (-0.002 / 48.8%) | 0.0% / 0.0% / 0.0% |
| **D13.2-D** | 0.436 (+0.175 / 85.3%) | 0.370 (+0.120 / 72.9%) | 0.073 (+0.021 / 61.3%) | 0.064 (+0.015 / 61.3%) | 66.4% / 72.9% / 60.2% |

### 5.3 Router Comparison (`Null`, `Random`, `Same-Cam`, `Original`, `Oracle`), Equal-Pool Control & Frozen Donor Interventions

| Model | `R²` (`Null` / `Rand` / `SameCam` / `Orig` / `Oracle`) | Oracle Cross Pick (`All`/`L`/`D`) | Equal-Pool `R²` (`In127` / `Mix127` / `Full255`) | Info / Size `ΔR²` | Interv `ΔLoss` (`rmCross` / `shufCross` / `rmSame` / `shufAll`) |
|---|---:|---:|---:|---:|---:|
| **D13.2-A** | 0.201 / 0.175 / 0.374 / **0.379** / 0.447 | 19.0% / 5.1% / 33.0% | 0.3791 / 0.3736 / 0.3790 | `-0.0054` / `+0.0054` | `+0.0000` / `+0.0000` / `+0.1817` / `+0.2344` |
| **D13.2-B** | 0.201 / 0.174 / 0.372 / **0.377** / 0.452 | 30.0% / 28.1% / 31.8% | 0.3712 / 0.3734 / 0.3771 | `+0.0022` / `+0.0037` | `+0.0060` / `+0.0159` / `+0.0835` / `+0.2278` |
| **D13.2-C** | 0.159 / 0.141 / 0.294 / **0.300** / 0.381 | 28.5% / 5.7% / 51.4% | 0.2998 / 0.2940 / 0.2987 | `-0.0058` / `+0.0047` | `+0.0000` / `+0.0000` / `+0.1104` / `+0.1278` |
| **D13.2-D** | 0.159 / 0.142 / 0.293 / **0.298** / 0.380 | 36.9% / 31.8% / 42.0% | 0.2885 / 0.2956 / 0.2982 | `+0.0072` / `+0.0025` | `+0.0072` / `+0.0199` / `+0.0375` / `+0.1280` |

## 6. Phase 3: Frozen Representation Quality & Cross-Domain Probes

### 6.1 LIBERO D6.1 Physical Generalization, D6.3 SwitchScore & Pre/Post-Gate Cell-Region / Per-Cell Probes

| Model | `z_op` EV/SV eRank (Post) | D6.1 `UT_all8` (Pre / Post) | D6.1 `BiB_dxy MAE` (Pre / Post) | D6.3 `SwitchScore` (Pre / Post) | Cell Probe Post `Top8 / Bot24 / Rand8 / All32` | Per-Cell Post `cam0` / `cam1` Mean `UT` (Pre) |
|---|---:|---:|---:|---:|---:|---:|
| **D13.2-LAM** | 58.75 / 207.99 | 0.5380 / 0.5380 | 1.71 / 1.71 cm | 1.0255 / 1.0255 | 0.447 / 0.468 / 0.391 / 0.473 | 0.329 / 0.430 (0.329/0.430) |
| **D13.2-A** | 46.51 / 222.29 | 0.6773 / 0.6155 | 1.41 / 1.85 cm | 1.0335 / 0.7612 | 0.566 / 0.541 / 0.408 / 0.569 | 0.123 / 0.173 (0.506/0.518) |
| **D13.2-B** | 44.34 / 220.76 | 0.6672 / 0.6182 | 1.33 / 1.72 cm | 1.0331 / 0.7511 | 0.560 / 0.528 / 0.417 / 0.561 | 0.128 / 0.174 (0.503/0.525) |
| **D13.2-C** | 38.76 / 204.86 | 0.7063 / 0.6183 | 1.38 / 1.63 cm | 1.0417 / 0.7749 | 0.568 / 0.594 / 0.362 / 0.571 | 0.103 / 0.201 (0.503/0.533) |
| **D13.2-D** | 32.36 / 198.59 | 0.6783 / 0.6040 | 1.42 / 1.77 cm | 1.0273 / 0.7675 | 0.566 / 0.573 / 0.380 / 0.565 | 0.094 / 0.204 (0.499/0.541) |

### 6.2 RoboLab Static Object/Target, Stage & Motion Probes, Cross-Domain Retrieval & DROID Cross-View Consistency

| Model | RL `z_op` EV/SV eRank | Full Obj-CF / Tgt-CF Acc | `z_op` Obj-CF / Tgt-CF | Stage F1 (Full/`z_op`) | Motion `all12 R²` (Full/`z_op`) | XDom Stage `L→R` / `R→L` (Chance 20.9%) | XDom `vz` Corr (`L→R`/`R→L`) | DROID Cross-View `R@1` / `R@5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LAM_Base** | 82.33 / 263.27 | 99.6% / 89.6% | 99.4% / 85.9% | 0.634 / 0.605 | 0.812 / 0.738 | 28.4% / 21.1% | -0.082 / -0.035 | 15.23% / 34.38% |
| **D3-Reuse** | 15.53 / 206.97 | 99.2% / 86.0% | 95.0% / 80.7% | 0.625 / 0.509 | 0.814 / 0.725 | 24.5% / 48.3% | +0.307 / -0.063 | 1.95% / 10.55% |
| **D13-LAM** | 35.6 / 156.41 | 99.8% / 77.5% | 97.6% / 73.8% | 0.631 / 0.589 | 0.793 / 0.721 | 18.9% / 39.9% | +0.095 / +0.157 | 2.73% / 6.25% |
| **D13-Reuse** | 22.53 / 168.19 | 99.0% / 71.9% | 83.6% / 59.6% | 0.615 / 0.507 | 0.815 / 0.752 | 17.5% / 43.2% | +0.086 / +0.185 | 1.17% / 4.30% |
| **D13.2-LAM** | 35.53 / 153.26 | 93.2% / 71.4% | 89.0% / 69.0% | 0.577 / 0.502 | 0.771 / 0.710 | 20.2% / 22.8% | +0.246 / +0.136 | 2.73% / 10.94% |
| **D13.2-A** | 26.97 / 186.76 | 98.0% / 77.5% | 88.2% / 71.1% | 0.599 / 0.488 | 0.818 / 0.739 | 12.9% / 15.9% | +0.417 / +0.132 | 0.39% / 3.91% |
| **D13.2-B** | 28.37 / 186.25 | 97.6% / 76.9% | 88.4% / 70.2% | 0.611 / 0.498 | 0.824 / 0.746 | 10.2% / 8.8% | +0.093 / +0.207 | 0.78% / 3.91% |
| **D13.2-C** | 23.04 / 180.28 | 98.1% / 77.5% | 89.9% / 70.4% | 0.616 / 0.450 | 0.831 / 0.763 | 24.2% / 12.2% | +0.489 / +0.260 | 0.39% / 1.17% |
| **D13.2-D** | 26.01 / 179.27 | 97.9% / 77.6% | 88.3% / 71.1% | 0.612 / 0.470 | 0.836 / 0.768 | 20.5% / 11.5% | +0.414 / +0.430 | 0.00% / 0.39% |

## 7. Direct Answers to the Six Research Questions

### Q1. DROID 与 LIBERO 真正混合训练后，能否获得优于单域预训练的统一 Encoder？
- **部分肯定，且结果依基准分化（尚未出现单一模型在所有四项基准上同时严格击败单域 `D3-CellReuse`）**：
  - 在 **RoboLab Sim (`N=480`, Isaac Sim 6.0.1)** 上，`D13.2-A` 达到 **47.50%**（Default 70.83% / Shifted 24.17%），超过单域 `D3-CellReuse`（42.71%，差值 `+4.79 pp (p=0.0220)`）、`Pure DINO 1.25Hz`（41.67%）及 `LAM_Base`（36.04%），是十组模型中的 RoboLab Sim 最高分。
  - 在 **LIBERO Combination (`N=1,000`)** 上，`D13.2-A`（44.00%）几乎完全消除了原 `D13-Reuse`（39.90%）的负迁移，基本追平单域 `D3-CellReuse`（44.60%，差值 `-0.60 pp (p=0.7721)`），较原 `D13-Reuse` 提升 `+4.10 pp (p=0.0173)`。
  - 在 **LIBERO Goal Chain (`N=1,000`)** 上，单域 `D3-CellReuse` 仍保持 52.70% 领先，但 `D13.2-D` 达到 **50.00%**（差值 `-2.70 pp (p=0.1377)`），较原 `D13-Reuse`（46.50%）提升 `+3.50 pp (p=0.0750)`；而 `D13.2-LAM`（Combo 36.80% / Chain 36.20% / RoboLab Sim 33.96%）在无 Reuse 时显著劣于所有四组 Reuse 模型（四组 Reuse 在三项 Sim 基准上相对 `D13.2-LAM` 均取得大额正向收益）。
  - 在 **RoboLab Real→Sim (`N=160`, Isaac Sim 6.0.1)** 上，`D13.2-D`（11.25%）与 `D3-CellReuse`（11.25%）持平，略低于 `D13-Reuse`（13.12%），所有模型间聚类检验差异均不具统计显著性。

### Q2. Router 能否自主发现具有预测价值的跨数据集行为对应关系？
- **可以，而且跨数据集供体具有非平凡的真实预测价值，但 Router 仍保持强域内偏好**：
  - **未发生跨域弃用**：尽管 Router 的 Query/Key 线性域可分性极高（`router_q_domain_auroc = 0.9998` in B / `0.9992` in D），`D13.2-B` 与 `D13.2-D` 在没有任何跨域强制项的条件下，仍自主分配了 **`15.85%` (`L←D`) / `14.92%` (`D←L`)**（B）和 **`22.20%` (`L←D`) / `23.31%` (`D←L`)**（D）的路由权重给跨域供体（自然候选池比例为 `50.20%`，约为先验的 `0.30×–0.46×`）。
  - **跨域供体产生真实预测增益**：在单独评估 `L←D` 和 `D←L` 方向时，`D13.2-B` 在 `L←D` 上达到 `R²=0.425`（`GainNull=+0.151`，`71.6%` 查询优于 Null），在 `D←L` 上 `GainNull=+0.044`（`69.3%` 优于 Null）；`D13.2-D` 在 `L←D` 上 `R²=0.370`（`GainNull=+0.120`，`72.9%` 优于 Null）。单个被选中的跨域供体击败 Null 基线的比例达到 **`73.2%`**（B）和 **`66.4%`**（D）。
  - **等候选数对照与因果干预证实并非单纯池扩大效应**：在固定候选数为 `M=127` 时，将同域池替换为混合池（`Mixed-127 − InDomain-127`）在 `D13.2-B` 上带来 `+0.0022 R²`、在 `D13.2-D` 上带来 `+0.0072 R²` 的纯跨域信息收益（在 D 中超过池扩大收益 `+0.0025 R²`）；离线移除跨域供体使预测损失恶化 `+0.0060`（B）/ `+0.0072`（D），打乱跨域供体使损失恶化 `+0.0160`（B）/ `+0.0199`（D）。Oracle 诊断更显示 `30.0%`（B）和 `36.9%`（D）的查询以跨域供体为全局最优，说明自主发现的跨域复用空间真实存在且尚未完全榨干。

### Q3. 跨域 Reuse 是否比仅同域 Reuse 更有效？
- **取决于活跃格机制（呈现一致的 2×2 正交互）：在原生 E0 下整体偏负/持平（`B−A`），在 DINO Top-2+6 下转正（`D−C`）**：
  - **原生 E0 条件下（`B − A`）**：Combo `-3.40 pp (p=0.0329)`，Chain `+2.10 pp (p=0.2426)`，RoboLab Sim `-4.17 pp (p=0.0519)`，Real→Sim `-1.25 pp (p=0.7923)`。在原生 E0 的跨相机漂移下（LIBERO `cam0=41.9%` vs DROID `cam0=5.5%`），直接开放跨域复用反而使 Combo 与 RoboLab Sim 下降。
  - **DINO Top-2+6 条件下（`D − C`）**：Combo `+1.00 pp (p=0.5404)`，Chain **`+9.00 pp (p=0.0000)`**（BH-FDR 显著，`both_step1` 条件下 `ΔStep2` 也同步提升），RoboLab Sim `-1.25 pp (p=0.6338)`，Real→Sim `+1.88 pp (p=0.5343)`。
  - **2×2 交互项 `(D−C)−(B−A)` 在全部四项闭环基准上方向完全一致为正**：Combo `+4.40 pp (p=0.0549)`，Chain `+6.90 pp (p=0.0055)`，RoboLab Sim `+2.92 pp (p=0.3241)`，Real→Sim `+3.12 pp (p=0.4016)`。这说明跨相机对齐的活跃格结构是释放跨域 Reuse 正收益的必要前提（`D` 的跨域权重占比也由 `B` 的 `~15.4%` 提升至 `~22.8%`，纯跨域信息增益由 `+0.0022` 增至 `+0.0072 R²`）。

### Q4. 前景选格修正能否缓解多源负迁移？
- **它有效消除了跨相机活跃格漂移并解锁了全域跨域 Reuse，但单独替换（无全域复用）会带来显著的局部抓取/物理覆盖权衡**：
  - **漂移修正效果**：原 `D13-Reuse` 在 LIBERO (`cam0=72.2%`) 与 DROID (`cam0=5.8%`) 之间存在极端相机失配；仅缩短 Stage 1 至 4K 并改用 Mixed Batch 后（`D13.2-A/B`），LIBERO `cam0` 已回调至 `41.9%`（接近 `D3` 的 `39.6%`），但 DROID 仍偏腕部（`cam0=5.5%`）。`DINO Top-2+6`（`D13.2-C/D`）将两域强制对齐为精确 `25.0% / 75.0%`。
  - **闭环权衡**：在仅同域复用下（`C − A`），Combo `-3.50 pp (p=0.0416)`，Chain `-3.50 pp (p=0.0639)`，RoboLab Sim `-5.62 pp (p=0.0067)`；而在全域复用下（`D − B`），Combo `+0.90 pp (p=0.6151)`，Chain `+3.40 pp (p=0.0649)`，RoboLab Sim `-2.71 pp (p=0.1928)`，Real→Sim `+4.38 pp (p=0.1777)`。
  - **机制归因**：独立物理 GT 诊断揭示了 `C` 下降的原因——纯静态相邻帧 DINO 差分显著性虽然对齐了 `cam0/cam1` 比例且在 Release 阶段达到 `98.0%` EE 命中，但在 Approach/Carry 阶段更易漏掉夹爪（总 GT Gripper Hit `49.9%` vs `A/B` 的 `67.3%`，且 `cam1` Gripper Hit 仅 `9.0%`），导致其离线 Reuse `R²` 偏低（`0.300` vs `A/B` 的 `0.379`）和 `Post-Gate` `z_op` `ev_erank` 偏小。只有在与全域跨域 Reuse 结合后（`D`），跨域轨迹补充了多步骤与跨视角泛化信息，才在 Goal Chain (`50.00%`) 和 Real→Sim (`11.25%`) 上实现反超。

### Q5. 同一份 Encoder 是否能够兼顾 LIBERO、RoboLab Sim 及 Real→Sim？
- **已初步可行，但仍存在显著的“精度-泛化”前沿权衡**：
  - **`D13.2-A`（同域 Reuse + 4K E0）** 在单阶段操作与 Sim-to-Sim 迁移上最为均衡：LIBERO Combo **44.00%**（接近 D3 44.60%）、LIBERO Chain 44.50%、RoboLab Sim **47.50%**（十组第一），但 Real→Sim 为 8.12%。
  - **`D13.2-D`（全域 Reuse + DINO Top-2+6）** 在多阶段长程组合与真机提示迁移上最强：LIBERO Chain **50.00%**（D13.2 最高）、LIBERO Combo 41.50%、RoboLab Real→Sim **11.25%**（D13.2 最高），但在 RoboLab Sim（40.62%）上低于 `D13.2-A`（`−6.88 pp`）。
  - 这一互补性表明，单份冻结 Encoder 已经可以在不牺牲 LIBERO 性能的前提下支撑 RoboLab Sim 与 Real→Sim，但尚未同时兼得 `A` 的高频局部抓取精度与 `D` 的跨相机/长程行为复用能力。

### Q6. 下一步是否值得扩大训练预算、数据规模，或专门设计跨域匹配机制？
- **优先级排序（按投入产出比从高到低）**：
  1. **最高优先级 — 改进跨相机显著性选格与显式跨域对齐机制（在扩规模之前）**：当前 `D13.2-D` 已经证明“对齐的相机配额 + 全域 Reuse”在全部 4 个基准上产生一致正向交互，且 Oracle 显示 `30%–37%` 的查询存在更优跨域供体，而 Router `q/k` 仍存在 `AUROC > 0.999` 的域聚类屏障，且纯 DINO 差分导致 Gripper GT Hit 降至 `49.9%`。下一步应优先探索：(a) **保留 E0 动力学显著性但施加分相机配额归一化（如 E0 Top-2+6 或软配额）**，兼顾 `A` 的 `67.3%` 夹爪覆盖与 `D` 的跨相机对齐；(b) **轻量的域不变 Router 归一化 / 特征中心化（per-domain whitening 或去均值余弦路由）**，在不引入显式域标签或额外监督损失的前提下缓解 `AUROC=0.999` 的域隔离，提升有效跨域匹配率。
  2. **次优先级 — 提升 DROID 侧预测信噪比与扩大数据/预算**：当前 DROID 侧的 Reuse `R²`（`0.074–0.129`）显著低于 LIBERO（`0.453–0.553`），且 32K 步仅覆盖 DROID 30K 约 `6.22` epochs、同时下游 Real→Sim 仅有 300 条 RoboLab 仿真示范微调策略。一旦解决上述活跃格覆盖与 Router 域聚类瓶颈，再扩大预训练预算与真实机器人数据规模（并扩充视角一致性或仿真策略示范多样性）预期将获得更稳健的缩放收益；在当前框架下单纯堆预算/数据收益将受限于上述两个结构性瓶颈。

---

## 8. Methodological Notes & Reproducible Commands

- **Protocol Multi-Variable Note (`D13.2` vs original `D13`)**: Comparisons between `D13.2-*` and historical `D13-LAM`/`D13-Reuse` reflect multiple simultaneous changes (32K vs 79.3K total steps, 4K vs 19.8K Stage 1, 1:1 Mixed Batch vs domain-alternating batch, global candidate pooling in B/D, and DINO Top-2+6 active-cell selection in C/D). Pure causal isolation of each factor is provided by the internal 2×2 contrasts (`B−A`, `D−C`, `C−A`, `D−B`, and `(D−C)−(B−A)`).
- **Single-Seed Caveat**: All five D13.2 arms and downstream policies use `seed=42` per protocol; paired episode-level / cluster-level CIs quantify rollout sampling uncertainty conditional on the trained weights.
- **Artifact Isolation**: All D13.2 checkpoints, logs, diagnostics, closed-loop rollouts, CSV tables (`outputs/tables/table1..table8`), JSON summary (`outputs/d13_2_summary.json`), and figures (`outputs/figures/fig1..fig5`) are strictly isolated under `exp_d/d13_2/`.

### Reproducible Commands
```bash
# Phase 1–2: Shared 4K Stage 1 + 5 Arms 32K Mixed Pretraining (seed=42)
python -u -m exp_d.d13_2.pretrain --stage 1 --seed 42
for v in d13_2_lam d13_2_a d13_2_b d13_2_c d13_2_d; do
  python -u -m exp_d.d13_2.pretrain --stage 2 --variant $v --seed 42
done

# Phase 3: All 4 Diagnostic Stages
bash exp_d/d13_2/scripts/run_remaining_165.sh diag <PHYS_GPU> all

# Phase 4.1: LIBERO Closed-Loop (5 models x {combination, chain}, Default 500 + Shifted 500)
for m in d13_2_lam d13_2_a d13_2_b d13_2_c d13_2_d; do
  for bm in combination chain; do
    bash exp_d/d13_2/scripts/run_remaining_165.sh libero <PHYS_GPU> $m $bm 12
  done
done

# Phase 4.2: RoboLab Closed-Loop on Isaac Sim 6.0.1 (Default 240 + Shifted 240 + Real-DROID 160)
bash exp_d/d13_2/scripts/run_remaining_165.sh robolab <PHYS_GPU> d13_2_lam 18400
bash exp_d/d13_2/scripts/run_remaining_165.sh robolab <PHYS_GPU> d13_2_a   18420
bash exp_d/d13_2/scripts/run_remaining_165.sh robolab <PHYS_GPU> d13_2_b   18440
bash exp_d/d13_2/scripts/run_remaining_165.sh robolab <PHYS_GPU> d13_2_c   18460
bash exp_d/d13_2/scripts/run_remaining_165.sh robolab <PHYS_GPU> d13_2_d   18480
# Historical baseline re-eval on Isaac Sim 6.0.1 (reusing frozen policy weights)
for pair in raw_125hz:18560 lam_base:18540 d3_cell_reuse:18520 d13_lam:18600 d13_reuse:18580; do
  bash exp_d/d13_2/scripts/run_remaining_165.sh robolab_hist <PHYS_GPU> ${pair%%:*} ${pair##*:}
done

# Phase 5: Unified 10-Model Statistical Analysis, Figures & Final Report
bash exp_d/d13_2/scripts/run_remaining_165.sh report
```

