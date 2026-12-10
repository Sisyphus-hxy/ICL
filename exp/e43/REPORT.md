# E43 Report — Symmetric Cross-Demo Exchange & Conditional Prefix Erasure

- **Workspace**: `/data2/huangxiangyun/project/icl/exp/e43`
- **Full Report**: [E43_REPORT.md](file:///data2/huangxiangyun/project/icl/exp/e43/E43_REPORT.md)
- **Summary JSON**: [e43_summary.json](file:///data2/huangxiangyun/project/icl/exp/e43/outputs/e43_summary.json)
- **Experiment Log**: [log.md](file:///data2/huangxiangyun/project/icl/exp/e43/log.md)
- **Figures**: [fig1_external_leakage_audit.png](file:///data2/huangxiangyun/project/icl/exp/e43/outputs/figures/fig1_external_leakage_audit.png), [fig2_dual_benchmark_closed_loop.png](file:///data2/huangxiangyun/project/icl/exp/e43/outputs/figures/fig2_dual_benchmark_closed_loop.png), [fig3_failure_modes_and_erank.png](file:///data2/huangxiangyun/project/icl/exp/e43/outputs/figures/fig3_failure_modes_and_erank.png)

---

## 1. Protocol & Experimental Scope

All pretraining runs use unlabeled videos only (no ground-truth actions, no inverse dynamics pseudo-actions, and no task or layout labels). Downstream policy training and evaluation remain bit-identical to E42:
- **Downstream Policy**: Unmodified `156.1M X_Res_Vis`, `stride=16`, `seed=42`.
- **Action Supervision**: Strict 5% `S5` split (`369` episodes on LIBERO Spatial Combination Unseen-10; `700` episodes on LIBERO Goal Chain).
- **Closed-Loop Evaluation**: Official MuJoCo harnesses (`e30.eval_combination_cl`, `seed_base=2000`; `e21.eval_closed_loop`, `seed_base=1000`), evaluating `N=1,000` strictly aligned episodes (`500 default + 500 shifted`) plus `counterfactual` (`200` on Combination / `500` on Goal Chain) and `no_demo` (`200`).
- **Wrap-Up Scope**: Per the Part 0 wrap-up directive, multi-seed replications (`seed=101, 202`) and additional `lambda_prefix` sweeps were canceled; downstream policy training on `E43-SymQ-v3-Asym (lp=0.25)` was skipped after its offline audit measured `Trans->B@1 = 6.2%` (below the `10%` threshold).

---

## 2. Phase 0 & Phase 1: External Leakage Audit & Pretraining Variants

### 2.1 Audit Metrics (Conditioned on Target `B`)
Implemented in [audit_leakage_e43.py](file:///data2/huangxiangyun/project/icl/exp/e43/audit_leakage_e43.py) on cached validation/test features (`N=615` multi-`A` target episodes, `n_perm=500` within-`B` permutations):
1. **X-Ray & Effective Rank (`eRank`)**: Cross-split cosine nearest-neighbor retrieval (`test -> val`) at pick (`0.20`), mid-transport (`0.52`), and place (`0.78`), plus RankMe effective rank on pooled `z_op`.
2. **Conditional $\mathcal{V}$-Information** (`I_V(z_op_t -> A | B)` in bits): Linear ridge probe difference `H_V(A | B) - H_V(A | B, z_op_t)` with within-`B` permutation `p`-values.
3. **CIRCE** (`nHSIC`): Kernel ridge regression residual `r_pick = phi(z_pick) - mu(B)` tested for RBF-HSIC dependence with `z_op_t`.
4. **Cross-Stage Linear CKA Ratio**: `CKA_sameB(z_place[A1->B], z_place[A2->B]) / CKA_within(z_place, z_pick)`.
5. **Counterfactual Prefix-Swap Drift**: Relative L2 drift of `z_op_t` at the grasp boundary (`bnd`) and same-`B` vs diff-`B` mid-transport distance ratio (`realT`) when swapping pre-grasp frames of `(A1 -> B)` with `(A2 -> B)`.

### 2.2 Pretraining Variants (`W=6, H=5`, 16K Steps)
Implemented in [wholevid_encoder.py](file:///data2/huangxiangyun/project/icl/exp/e43/wholevid_encoder.py) and [pretrain_wholevid_reuse.py](file:///data2/huangxiangyun/project/icl/exp/e43/pretrain_wholevid_reuse.py). Verified directly in code that `L_prefix` applies parameter-free identity cosine similarity directly on the full exported `z_op(i, m)` against `z_past(i, m) = stop_grad(mean_{t <= m-2} z_op_loc(i, t))` (no trainable linear projection bypass).
- **`NoReuse-v2 + LEACE` & `RelReuse-v3 + LEACE`**: Closed-form rank-10 stratified oblique LEACE fitted on seen Combination train episodes (stratified by target `B` on `(trans, place)` segments) and applied linearly to frozen `z_op`.
- **`E43-Ctrl-SingleVidCI`**: `WholeVid-NoReuse-v2 (W=6)` + unconditional within-video `L_prefix` (`lp=0.25`, no cross-demo bank).
- **`E43-SymQ (v1)`**: Symmetric exchange weight `w_sym = sqrt(u_{i<-j} * u_{j<-i} + 1e-8)` on stitched dynamics + cross-demo InfoNCE, plus `w_sym`-gated `L_prefix` including the `0.5 * w_sym * ||norm(z_op_stitch(i<-j)) - norm(z_op_stitch(j<-i))||_2^2` bidirectional alignment term, tested with frozen local base (`Frozen`) and rank-16 LoRA on the `z_op` branch (`TopLoRA`).
- **`E43-SymQ-v2`**: Same `w_sym` weighting with pure prefix orthogonality (`L_prefix` without the bidirectional L2 smoothing term) to isolate rank compression.
- **`E43-SymQ-v3-Asym`**: Retains asymmetric one-way `u_{i<-j}` on stitched dynamics/InfoNCE while applying `w_sym`-gated `L_prefix` (`lp=0.25`).

### 2.3 Full Offline Leakage & Effective Rank Table

All `V-Info` and `CIRCE` permutation tests yielded `p = 0.002` (minimum observable value at `n_perm = 500`).

| Model | Pick->A @1 | Trans->B @1 (@5) | Trans `A_leak` | Place->B @1 | `eRank` | `V-Info` T / P (bits) | `CIRCE` T / P (nHSIC) | CKA (within / sameB / ratio) | Drift (bnd / realT) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E34-D` | 96.6% | 2.4% (13.4%) | 79.0% | 43.8% | 100.4 | 2.102 / 1.550 | 0.3605 / 0.2358 | 0.193 / 0.279 / 1.44 | 1.207 / 0.958 |
| `E42 Rel-Reuse-v2 (16f)` | 97.4% | 3.4% (11.4%) | 70.2% | 42.8% | 61.6 | 2.134 / 1.577 | 0.3721 / 0.2132 | 0.172 / 0.338 / 1.97 | 1.105 / 0.946 |
| `E42 WholeVid-NoReuse-v2 (W6)` | 97.0% | 3.6% (12.8%) | 71.4% | 46.0% | 81.8 | 2.144 / 1.632 | 0.3829 / 0.2164 | 0.169 / 0.309 / 1.83 | 1.065 / 0.955 |
| `E42 WholeVid-RelReuse v1 (W4)` | 97.8% | 6.6% (28.0%) | 69.4% | 45.4% | 144.1 | 2.140 / 1.609 | 0.4172 / 0.2521 | 0.212 / 0.299 / 1.41 | 1.105 / 0.954 |
| `E42 WholeVid-RelReuse v3 (W6H5)` | 97.2% | 9.8% (33.0%) | 59.8% | 48.4% | 75.9 | 2.155 / 1.638 | 0.4307 / 0.2228 | 0.187 / 0.380 / 2.03 | 1.001 / 0.918 |
| `E43 NoReuse-v2 + LEACE` | 96.2% | 4.0% (14.6%) | 71.4% | 44.4% | 75.8 | 1.908 / 1.501 | 0.2537 / 0.1964 | 0.148 / 0.358 / 2.41 | 1.097 / 0.946 |
| `E43 RelReuse-v3 + LEACE` | 97.4% | 11.4% (38.2%) | 53.0% | 48.0% | 73.6 | 1.898 / 1.524 | 0.2536 / 0.1762 | 0.148 / 0.434 / 2.92 | 1.050 / 0.904 |
| `E43-Ctrl-SingleVidCI (lp=0.25)` | 95.8% | 5.0% (13.8%) | 67.4% | 46.4% | 97.0 | 2.053 / 1.527 | 0.2699 / 0.1533 | 0.131 / 0.312 / 2.39 | 1.118 / 0.952 |
| `E43-SymQ-Frozen (v1, lp=0.10)` | 97.2% | 8.2% (29.4%) | 59.8% | 51.2% | 70.4 | 2.114 / 1.563 | 0.3980 / 0.1861 | 0.166 / 0.381 / 2.30 | 0.968 / 0.919 |
| `E43-SymQ-Frozen (v1, lp=0.25)` | 96.2% | 8.8% (35.2%) | 55.8% | 51.6% | 63.4 | 2.122 / 1.605 | 0.3828 / 0.1608 | 0.153 / 0.411 / 2.68 | 0.907 / 0.909 |
| `E43-SymQ-TopLoRA (v1, lp=0.10)` | 96.2% | 8.4% (33.2%) | 57.2% | 49.6% | 61.9 | 2.097 / 1.504 | 0.4005 / 0.1858 | 0.158 / 0.375 / 2.38 | 0.867 / 0.914 |
| `E43-SymQ-TopLoRA (v1, lp=0.25)` | 96.4% | 13.0% (39.0%) | 53.2% | 49.6% | 53.8 | 2.080 / 1.554 | 0.3756 / 0.1561 | 0.145 / 0.400 / 2.76 | 0.778 / 0.908 |
| `E43-SymQ-v2-Frozen (lp=0.05)` | 97.6% | 6.8% (25.6%) | 66.0% | 49.6% | 76.5 | 2.164 / 1.670 | 0.4130 / 0.2179 | 0.183 / 0.378 / 2.06 | 1.033 / 0.929 |
| `E43-SymQ-v2-Frozen (lp=0.10)` | 97.2% | 7.8% (27.6%) | 64.4% | 50.0% | 76.5 | 2.143 / 1.639 | 0.4144 / 0.2158 | 0.183 / 0.379 / 2.07 | 1.032 / 0.929 |
| `E43-SymQ-v2-Frozen (lp=1.00)` | 96.8% | 5.4% (19.6%) | 69.2% | 46.2% | 66.7 | 2.153 / 1.584 | 0.3794 / 0.2007 | 0.172 / 0.368 / 2.14 | 1.073 / 0.935 |
| `E43-SymQ-v2-TopLoRA (lp=0.10)` | 97.4% | 8.2% (28.2%) | 63.6% | 50.2% | 75.4 | 2.132 / 1.588 | 0.4200 / 0.2252 | 0.180 / 0.380 / 2.11 | 0.945 / 0.928 |
| `E43-SymQ-v3-Asym (lp=0.25)` | 97.4% | 6.2% (21.6%) | 67.4% | 47.2% | 70.1 | 2.177 / 1.589 | 0.4001 / 0.2115 | 0.172 / 0.371 / 2.16 | 1.057 / 0.928 |

---

## 3. Phase 2: Downstream Closed-Loop `S5` Evaluation (`seed=42`)

### 3.1 LIBERO Spatial Combination Unseen-10 (`5% S5 = 369` eps, `N=1,000` `Def+Shf`)

| Model | Val MSE10 | Default (500) | Shifted (500) | Def+Shf Mean | CF (200) | No-Demo (200) | `wp` / `ng` / `wb` (/1000) | `mean_max_w` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E34-D` (ref) | — | 40.20% | 40.80% | 40.50% | 1.50% | 0.00% | 533 / 57 / 5 | 0.2104 |
| `E42 Rel-Reuse-v2 (16f)` (ref) | 0.02588 | 43.60% | 45.60% | 44.60% | 1.50% | 0.00% | 497 / 56 / 1 | 0.4831 |
| `E42 WholeVid-NoReuse (W4)` (ref) | — | 37.00% | 36.00% | 36.50% | — | — | 599 / 29 / 7 | 0.1758 |
| `E42 WholeVid-NoReuse-v2 (W6)` (ref) | 0.02558 | 38.60% | 41.00% | 39.80% | — | — | 529 / 70 / 3 | 0.4804 |
| `E42 WholeVid-RelReuse v1 (W4H3)` (ref) | — | 45.00% | 43.00% | 44.00% | 3.50% | 0.00% | 532 / 23 / 5 | 0.1738 |
| `E42 WholeVid-RelReuse v3 (W6H5)` (ref) | 0.02584 | 45.80% | 43.40% | 44.60% | 0.50% | 0.00% | 504 / 45 / 5 | 0.4469 |
| `E43 NoReuse-v2 + LEACE` | 0.02508 | 40.80% | 39.20% | 40.00% | 0.50% | 0.00% | 527 / 68 / 5 | 0.4127 |
| `E43 RelReuse-v3 + LEACE` | 0.02604 | 45.60% | 44.40% | 45.00% | 1.00% | 0.00% | 493 / 48 / 9 | 0.3806 |
| `E43-Ctrl-SingleVidCI` | 0.02604 | 51.20% | 49.00% | 50.10% | 0.00% | 0.00% | 430 / 64 / 5 | 0.4184 |
| `E43-SymQ-Frozen (v1, lp=0.10)` | 0.02613 | 41.60% | 38.40% | 40.00% | 0.00% | 0.00% | 538 / 55 / 7 | 0.4024 |
| `E43-SymQ-Frozen (v1, lp=0.25)` | 0.02585 | 37.00% | 35.20% | 36.10% | 0.50% | 0.00% | 597 / 36 / 6 | 0.3729 |
| `E43-SymQ-TopLoRA (v1, lp=0.10)` | 0.02591 | 36.80% | 40.80% | 38.80% | 0.00% | 0.00% | 553 / 54 / 5 | 0.3906 |
| `E43-SymQ-v2-Frozen (lp=0.05)` | 0.02578 | 42.20% | 40.80% | 41.50% | 1.00% | 0.00% | 528 / 48 / 9 | 0.4514 |
| `E43-SymQ-v2-Frozen (lp=0.10)` | 0.02605 | 37.80% | 34.20% | 36.00% | 0.50% | 0.00% | 575 / 58 / 7 | 0.4424 |

*Failure codes*: `wp = grasped_wrong_place_or_drop`, `ng = never_grasped_approach_fail`, `wb = wrong_bowl_grasped`.

### 3.2 LIBERO Goal Chain Long-Horizon (`5% S5 = 700` eps, `N=1,000` `Def+Shf`)

| Model | Val MSE10 | Default (500) | Shifted (500) | Def+Shf Mean | CF DFR (500) | No-Demo (200) | `Step1 Ever` / `Final` | `s1_timeout` / `grasp_no_sg` | `mean_max_w` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E34-D` (ref) | — | 64.60% | 63.20% | 63.90% | 65.60% | 0.00% | 84.1% / 82.0% | 181 / 149 | 0.1683 |
| `E42 Rel-Reuse-v2 (16f)` (ref) | — | 64.60% | 64.60% | 64.60% | 59.40% | 0.50% | 88.4% / 86.4% | 218 / 104 | 0.5401 |
| `E42 WholeVid-NoReuse (W4)` (ref) | 0.01040 | 61.40% | 63.20% | 62.30% | 64.20% | 0.00% | 86.2% / 83.8% | 214 / 132 | 0.1587 |
| `E42 WholeVid-RelReuse v1 (W4H3)` (ref) | 0.01026 | 69.40% | 71.20% | 70.30% | 66.00% | 0.00% | 90.4% / 88.6% | 182 / 89 | 0.1828 |
| `E42 WholeVid-RelReuse v3 (W6H5)` (ref) | 0.01033 | 63.20% | 62.00% | 62.60% | 64.20% | 0.00% | 87.2% / 84.9% | 221 / 122 | 0.3518 |
| `E43 RelReuse-v3 + LEACE` (`W6H5`) | 0.01054 | 67.80% | 66.20% | 67.00% | 64.40% | 0.00% | 89.3% / 86.9% | 198 / 102 | 0.3257 |
| `E43-SymQ-Frozen (v1, lp=0.25)` (`W6H5`) | 0.01007 | 63.40% | 63.60% | 63.50% | 64.80% | 0.50% | 85.5% / 83.2% | 196 / 134 | 0.3397 |

### 3.3 Paired Two-Sided McNemar Tests & 95% Bootstrap CIs (`N=1,000`, 10,000 resamples)

| Benchmark | Comparison | SR A vs B | Diff (pp) | 95% CI (pp) | `n10 / n01` | Exact McNemar `p` |
|---|---|---:|---:|---:|---:|---:|
| Combination | `E43 NoReuse-v2 + LEACE` vs `E42 WholeVid-NoReuse-v2 (W6)` | 40.00% vs 39.80% | +0.20 | [-2.80, +3.30] | 120 / 118 | 0.9483 |
| Combination | `E43 RelReuse-v3 + LEACE` vs `E42 WholeVid-RelReuse v3 (W6H5)` | 45.00% vs 44.60% | +0.40 | [-2.60, +3.40] | 120 / 116 | 0.8452 |
| Combination | `E43 RelReuse-v3 + LEACE` vs `E42 WholeVid-NoReuse-v2 (W6)` | 45.00% vs 39.80% | +5.20 | [+1.80, +8.50] | 173 / 121 | 0.0029 |
| Combination | `E43-Ctrl-SingleVidCI` vs `E42 WholeVid-NoReuse-v2 (W6)` | 50.10% vs 39.80% | +10.30 | [+6.90, +13.70] | 206 / 103 | 4.75e-9 |
| Combination | `E43-Ctrl-SingleVidCI` vs `E42 Rel-Reuse-v2 (16f)` | 50.10% vs 44.60% | +5.50 | [+1.90, +9.00] | 195 / 140 | 0.0031 |
| Combination | `E43-Ctrl-SingleVidCI` vs `E42 WholeVid-RelReuse v1 (W4H3)` | 50.10% vs 44.00% | +6.10 | [+2.90, +9.30] | 167 / 106 | 2.67e-4 |
| Combination | `E43-Ctrl-SingleVidCI` vs `E42 WholeVid-RelReuse v3 (W6H5)` | 50.10% vs 44.60% | +5.50 | [+2.20, +8.70] | 170 / 115 | 0.0013 |
| Combination | `E43-Ctrl-SingleVidCI` vs `E43 RelReuse-v3 + LEACE` | 50.10% vs 45.00% | +5.10 | [+1.80, +8.40] | 171 / 120 | 0.0033 |
| Combination | `E43-SymQ-Frozen (v1, lp=0.10)` vs `E42 WholeVid-RelReuse v3 (W6H5)` | 40.00% vs 44.60% | -4.60 | [-7.60, -1.60] | 95 / 141 | 0.0033 |
| Combination | `E43-SymQ-Frozen (v1, lp=0.25)` vs `E42 WholeVid-RelReuse v3 (W6H5)` | 36.10% vs 44.60% | -8.50 | [-11.60, -5.30] | 94 / 179 | 2.99e-7 |
| Combination | `E43-SymQ-TopLoRA (v1, lp=0.10)` vs `E42 WholeVid-RelReuse v3 (W6H5)` | 38.80% vs 44.60% | -5.80 | [-8.80, -2.70] | 92 / 150 | 2.33e-4 |
| Combination | `E43-SymQ-v2-Frozen (lp=0.05)` vs `E42 WholeVid-RelReuse v3 (W6H5)` | 41.50% vs 44.60% | -3.10 | [-6.10, -0.10] | 104 / 135 | 0.0521 |
| Combination | `E43-SymQ-v2-Frozen (lp=0.10)` vs `E42 WholeVid-RelReuse v3 (W6H5)` | 36.00% vs 44.60% | -8.60 | [-11.50, -5.60] | 74 / 160 | 1.92e-8 |
| Goal Chain | `E43 RelReuse-v3 + LEACE` vs `E42 WholeVid-RelReuse v3 (W6H5)` | 67.00% vs 62.60% | +4.40 | [+1.40, +7.40] | 138 / 94 | 0.0047 |
| Goal Chain | `E43 RelReuse-v3 + LEACE` vs `E42 WholeVid-NoReuse (W4)` | 67.00% vs 62.30% | +4.70 | [+1.50, +7.70] | 150 / 103 | 0.0037 |
| Goal Chain | `E43 RelReuse-v3 + LEACE` vs `E42 Rel-Reuse-v2 (16f)` | 67.00% vs 64.60% | +2.40 | [-0.70, +5.50] | 140 / 116 | 0.1504 |
| Goal Chain | `E43 RelReuse-v3 + LEACE` vs `E42 WholeVid-RelReuse v1 (W4H3)` | 67.00% vs 70.30% | -3.30 | [-6.30, -0.30] | 104 / 137 | 0.0391 |
| Goal Chain | `E43-SymQ-Frozen (v1, lp=0.25)` vs `E42 WholeVid-RelReuse v3 (W6H5)` | 63.50% vs 62.60% | +0.90 | [-2.10, +3.90] | 120 / 111 | 0.5987 |
| Goal Chain | `E43-SymQ-Frozen (v1, lp=0.25)` vs `E43 RelReuse-v3 + LEACE` | 63.50% vs 67.00% | -3.50 | [-6.30, -0.60] | 91 / 126 | 0.0208 |

---

## 4. Analysis of Findings

1. **External Leakage & Post-Hoc LEACE (`Phase 0`)**:
   - All five E42 checkpoints retain `2.10–2.16 bits` of conditional linear `V-Info` (`p=0.002`) during mid-transport; `WholeVid-RelReuse v3` improved cosine retrieval (`Trans->B@1 = 9.8%`, `A_leak = 59.8%`) without reducing linear source-prefix decodability (`2.155 bits`, `CIRCE = 0.4307`).
   - Applying rank-10 stratified oblique LEACE (fitted on seen Combination episodes only) to `E42 WholeVid-RelReuse v3` cut `CIRCE` by `-41%` (`0.4307 -> 0.2536`), increased `CKA ratio` (`2.03 -> 2.92`), preserved Combination SR (`44.60% -> 45.00%`, `p=0.845`), and improved Goal Chain `W=6` SR by **`+4.40 pp`** (`62.60% -> 67.00%`, `p=0.0047`), raising `Step1 Ever` from `87.2%` to `89.3%` and reducing both `step1_only_timeout` (`221 -> 198`) and `grasped_no_subgoal` (`122 -> 102`).
   - Applying LEACE to `WholeVid-NoReuse-v2` had no closed-loop effect on Combination (`39.80% -> 40.00%`, `p=0.948`), indicating that linear erasure alone does not substitute for relational representation structure.
2. **Why `SymQ` Underperformed on Combination (`Phase 1 / 2`)**:
   - Replacing E42's one-way donor utility `u_{i<-j}` with symmetric `w_sym = sqrt(u_{i<-j} * u_{j<-i})` suppressed cross-episode donor borrowing during training (`anc` dropped from `0.0616` to `0.0364` and `Trans->B@1` fell from `9.8%` to `6.8–8.2%` in `v2`).
   - In `SymQ v1`, the bidirectional stitched L2 smoothing term compressed `eRank` from `75.9` to `53.8–70.4` and reduced Combination SR to `36.10%–40.00%` (`wp` increased from `504` to `538–597`). Removing that term in `SymQ v2` restored `eRank` (`75.4–76.5`) and partially recovered Combination SR (`41.50%` at `lp=0.05`, `p=0.052` vs `v3`), but remained below `E42 v3` (`44.60%`) and degraded again at `lp=0.10` (`36.00%`).
   - Even with one-way `u_{i<-j}` restored on dynamics/InfoNCE (`E43-SymQ-v3-Asym`, `lp=0.25`), `w_sym`-gated `L_prefix` reduced `Trans->B@1` to `6.2%` (`A_leak = 67.4%`), indicating that the penalty conflicts with cross-demo retrieval alignment under fixed lookahead `W=6`.
3. **Control Arm Result (`E43-Ctrl-SingleVidCI = 50.10%` on Combination)**:
   - Contrary to the initial negative-control hypothesis, adding unconditional within-video prefix orthogonality (`z_op(i, m) _|_ z_past(i, m)`, `lp=0.25`) on top of `WholeVid-NoReuse-v2 (W=6)` reduced within-episode temporal coupling (`CIRCE = 0.2699 / 0.1533`, `CKA_within = 0.131`) while increasing `eRank` from `81.8` to `97.0` (rather than collapsing it).
   - Downstream, it reached **`50.10%`** (`51.20% default / 49.00% shifted`, `CF = 0.0%`, `No-Demo = 0.0%`), outperforming `E42 WholeVid-NoReuse-v2` by `+10.30 pp` (`p=4.75e-9`) and `E42 WholeVid-RelReuse v3` by `+5.50 pp` (`p=0.0013`), primarily by reducing post-grasp placement/drop errors (`wp: 504 -> 430`).
   - Offline X-Ray cosine retrieval (`Trans->B@1 = 5.0%`) did not predict this gain, whereas lower `CIRCE` (`0.2699 / 0.1533`), lower `CKA_within` (`0.131`), and higher `eRank` (`97.0`) aligned with downstream closed-loop transfer.
4. **Motivation for E44**:
   - E43 showed that `RelReuse-v3 + LEACE` narrowed but did not close the `W=6` vs `W=4` Goal Chain gap (`67.00%` vs `70.30%`, `p=0.039`), and that static `W=6` anti-causal lookahead mixes across skill-switch boundaries on 2-step chains. E44 therefore replaces `w_sym` and `L_prefix` with self-supervised dynamic boundary gating (`Arm A`) and coarse-to-fine ordered operator slots (`Arm B`) directly on E42 `WholeVid-RelReuse v3`.
