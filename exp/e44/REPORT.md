# E44 Report — Dynamic Boundary Gating and Ordered Operator Slots

- **Workspace**: `/data2/huangxiangyun/project/icl/exp/e44`
- **Full Report**: [E44_REPORT.md](file:///data2/huangxiangyun/project/icl/exp/e44/E44_REPORT.md)
- **Summary JSON**: [e44_summary.json](file:///data2/huangxiangyun/project/icl/exp/e44/outputs/e44_summary.json)
- **Experiment Log**: [log.md](file:///data2/huangxiangyun/project/icl/exp/e44/log.md)
- **Figures**: [fig1_e44_boundary_f1.png](file:///data2/huangxiangyun/project/icl/exp/e44/outputs/figures/fig1_e44_boundary_f1.png), [fig2_e44_dual_benchmark_cl.png](file:///data2/huangxiangyun/project/icl/exp/e44/outputs/figures/fig2_e44_dual_benchmark_cl.png)

---

## 1. Method & Experimental Setup

E44 forks from E42 `WholeVid-RelReuse v3` (`Rel-Reuse-v2` frozen local encoder initialization, asymmetric one-way `u_{i<-j}` cross-demo weighting, `W_max=6, H=5`, 16K pretraining steps on unlabeled videos only, `seed=42`, removing E43's `L_prefix` and `w_sym`). Implementation: [wholevid_encoder.py](file:///data2/huangxiangyun/project/icl/exp/e44/wholevid_encoder.py), [pretrain_e44.py](file:///data2/huangxiangyun/project/icl/exp/e44/pretrain_e44.py), [audit_e44.py](file:///data2/huangxiangyun/project/icl/exp/e44/audit_e44.py), [train_eval_e44_policy.py](file:///data2/huangxiangyun/project/icl/exp/e44/train_eval_e44_policy.py).

- **Arm A (`e44_bgate_frozen`, Cross-Demo Divergence Boundary Gate)**:
  - Adds a 2-layer MLP continuation gate `c_t = sigmoid(MLP([h_t, h_{t+1}, h_{t+1} - h_t]))` (init output bias `+2.0`) on mean-pooled local operator tokens `h_t`.
  - Computes FP32 log-cumulative anti-causal attention bias `B_{m,j} = sum_{s=m}^{j-1} log(clamp(c_s, min=1e-4))` via `torch.cumsum` for `0 <= j - m <= W_max` in both clean and donor-stitched `T_traj` passes, and weights `k >= 1` forward dynamics losses by `stop_grad(exp(B_{m, m+k}))`.
  - Supervises `c_t` with `lambda_gate = 0.20 * BCE(c_t, y_t)` where `y_t = stop_grad((1 - JSD_norm(p_t || p_{t+1})) * (u_{t,1} > 0))` using the top-64 softmax distribution `p_t` (`tau_gate = 0.07`) over the `Q=4096` cross-episode `z_op` bank.
- **Arm B (`e44_bgate_ordered`, Boundary Gate + Coarse-to-Fine Operator Slots)**:
  - Builds directly on Arm A while preserving exported `z_op` shape `(4, 384)`.
  - Projects `Slot 0 (z_core)` to 4-D, applies Finite Scalar Quantization (`levels=[8, 5, 5, 5]`, STE), and projects back to 384-D; restricts `Slot 0` with a causal slot mask (verified `grad(slot0 -> slots 1..3) = 0`) and uses `Slot 0` as the cross-episode donor retrieval key/query.
  - Keeps `Slots 1–3 (z_detail)` continuous and applies nested tail dropout (`p_drop = 0.30`, zeroing `Slots {k_keep..3}`) during stitched forward-dynamics prediction for `k >= 2`.
- **Downstream Protocol (`seed=42`, single checkpoint per arm)**:
  - Unmodified `156.1M X_Res_Vis` trained on strict 5% `S5` actions (`369` Combination / `700` Goal Chain), `stride=16`, evaluated via `e30.eval_combination_cl` (`seed_base=2000`) and `e21.eval_closed_loop` (`seed_base=1000`) on `N=1,000` aligned `default + shifted` episodes + `counterfactual` (+ `no_demo`, skipped on Arm B Goal Chain per user instruction).

---

## 2. Offline Representation & Zero-Shot Boundary Diagnostics

### 2.1 Training Gate Checks, X-Ray, Effective Rank, and Slot Breakdown
Both arms passed the 4K-step gate sanity check (`c_mean = 0.240` for Arm A and `0.423` for Arm B, both within `[0.15, 0.95]`, so `tau_gate = 0.07` was kept unchanged through 16K steps). At 16K steps:
- Arm A: `fwd = 0.1857, stf = 0.1535, anc = 0.0164, jsd = 0.688, c_mean = 0.292` (Combo) / `0.210` (Chain).
- Arm B: `fwd = 0.1979, stf = 0.1572, anc = 0.0948, jsd = 0.278, c_mean = 0.432` (Combo) / `0.337` (Chain), FSQ test usage `254 / 1000` codes (`perplexity = 109.3`).

| Model / Subspace | Pick->A @1 | Trans->B @1 (@5) | Trans `A_leak` | Place->B @1 | `eRank` (pooled) | FSQ Unique / PPL |
|---|---:|---:|---:|---:|---:|---:|
| `E42 WholeVid-RelReuse v3 (W6)` (ref) | 97.2% | 9.8% (33.0%) | 59.8% | 48.4% | 75.90 | — |
| `E44 Arm A (bgate_frozen)` full `z_op` | 97.2% | 4.6% (16.2%) | 70.0% | 42.6% | 62.94 | — |
| `E44 Arm B (bgate_ordered)` full `z_op` | 96.8% | 3.8% (11.0%) | 70.6% | 42.8% | 62.11 | 254/1000 (109.3) |
| — `Arm B Slot 0 (z_core, FSQ)` | 26.2% | 2.8% (18.6%) | 20.8% | 11.8% | 2.54 | 254/1000 (109.3) |
| — `Arm B Slots 1–3 (z_detail)` | 96.8% | 3.8% (11.2%) | 70.6% | 43.2% | 62.10 | — |

### 2.2 Zero-Shot Boundary F1 (`±1` Segment Tolerance vs. Evaluation-Only Gripper-Contact Transitions)

| Validation Split (GT boundaries) | Method | `p80` F1 (P / R) | `ep mean+0.5std` F1 | `best` F1 (P / R, pct) | Score Contrast (`at - off`) |
|---|---|---:|---:|---:|---:|
| Combination (`N=670, 1,382`) | Single-video `1 - cos(h_t, h_{t+1})` | 70.02% (78.9 / 63.0) | 77.30% | 77.23% (74.0 / 80.8, p65) | +0.2076 |
| Combination (`N=670, 1,382`) | `Arm A 1 - c_t` | 78.33% (91.7 / 68.4) | 86.09% | 86.92% (84.7 / 89.2, p65) | +0.2725 |
| Combination (`N=670, 1,382`) | `Arm B 1 - c_t` (Slot-0 retrieval) | 47.87% (52.2 / 44.2) | 59.34% | 62.75% (51.3 / 80.7, p50) | +0.0716 |
| Goal Chain All (`N=1,555, 4,269`) | Single-video `1 - cos(h_t, h_{t+1})` | 78.35% (87.5 / 70.9) | 82.30% | 83.16% (81.2 / 85.2, p70) | +0.1978 |
| Goal Chain All (`N=1,555, 4,269`) | `Arm A 1 - c_t` | 80.14% (93.9 / 69.9) | 84.44% | 86.98% (85.1 / 88.9, p65) | +0.2058 |
| Goal Chain All (`N=1,555, 4,269`) | `Arm B 1 - c_t` (Slot-0 retrieval) | 54.99% (60.4 / 50.5) | 66.07% | 66.69% (56.2 / 82.0, p50) | +0.0157 |
| Goal Chain 2-Step (`N=720, 2,630`) | Single-video `1 - cos(h_t, h_{t+1})` | 77.74% (87.4 / 70.0) | 80.54% | 82.19% (80.4 / 84.1, p70) | +0.2013 |
| Goal Chain 2-Step (`N=720, 2,630`) | `Arm A 1 - c_t` | 79.97% (92.9 / 70.2) | 83.37% | 85.56% (84.1 / 87.1, p65) | +0.1955 |
| Goal Chain 2-Step (`N=720, 2,630`) | `Arm B 1 - c_t` (Slot-0 retrieval) | 55.09% (61.9 / 49.6) | 66.19% | 66.76% (56.9 / 80.7, p50) | +0.0281 |

---

## 3. Unified Single-Checkpoint Closed-Loop `S5` Results (`seed=42`)

### 3.1 LIBERO Spatial Combination Unseen-10 (`5% S5 = 369` eps, `N=1,000` `Def+Shf`)

| Model | Val MSE10 (`grip`) | Default (500) | Shifted (500) | Def+Shf Mean | CF (200) | No-Demo (200) | `wp` / `ng` / `wb` (/1000) | `mean_max_w` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E42 Rel-Reuse-v2 (16f)` (ref) | 0.02588 | 43.60% | 45.60% | 44.60% | 1.50% | 0.00% | 497 / 56 / 1 | 0.4831 |
| `E42 WholeVid-NoReuse-v2 (W6)` (ref) | 0.02558 | 38.60% | 41.00% | 39.80% | — | — | 529 / 70 / 3 | 0.4804 |
| `E42 WholeVid-RelReuse v1 (W4H3)` (ref) | — | 45.00% | 43.00% | 44.00% | 3.50% | 0.00% | 532 / 23 / 5 | 0.1738 |
| `E42 WholeVid-RelReuse v3 (W6H5)` (ref) | 0.02584 | 45.80% | 43.40% | 44.60% | 0.50% | 0.00% | 504 / 45 / 5 | 0.4469 |
| `E43 RelReuse-v3 + LEACE` (ref) | 0.02604 | 45.60% | 44.40% | 45.00% | 1.00% | 0.00% | 493 / 48 / 9 | 0.3806 |
| `E43-Ctrl-SingleVidCI` (ref) | 0.02604 | 51.20% | 49.00% | 50.10% | 0.00% | 0.00% | 430 / 64 / 5 | 0.4184 |
| `E44 Arm A (bgate_frozen, W6H5)` | 0.02627 (94.88%) | 43.80% | 40.00% | 41.90% | 0.00% | 0.00% | 529 / 48 / 4 | 0.4441 |
| `E44 Arm B (bgate_ordered, W6H5)` | 0.02605 (94.96%) | 41.20% | 39.00% | 40.10% | 1.50% | 0.00% | 558 / 36 / 5 | 0.4075 |

### 3.2 LIBERO Goal Chain Long-Horizon (`5% S5 = 700` eps, `N=1,000` `Def+Shf`)

| Model | Val MSE10 (`grip`) | Default (500) | Shifted (500) | Def+Shf Mean | CF DFR (500) | No-Demo (200) | `Step1 Ever` / `Final` | `s1_timeout` / `grasp_no_sg` | `mean_max_w` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E42 Rel-Reuse-v2 (16f)` (ref) | — | 64.60% | 64.60% | 64.60% | 59.40% | 0.50% | 88.4% / 86.4% | 218 / 104 | 0.5401 |
| `E42 WholeVid-NoReuse (W4)` (ref) | 0.01040 | 61.40% | 63.20% | 62.30% | 64.20% | 0.00% | 86.2% / 83.8% | 214 / 132 | 0.1587 |
| `E42 WholeVid-RelReuse v1 (W4H3)` (ref) | 0.01026 | 69.40% | 71.20% | 70.30% | 66.00% | 0.00% | 90.4% / 88.6% | 182 / 89 | 0.1828 |
| `E42 WholeVid-RelReuse v3 (W6H5)` (ref) | 0.01033 | 63.20% | 62.00% | 62.60% | 64.20% | 0.00% | 87.2% / 84.9% | 221 / 122 | 0.3518 |
| `E43 RelReuse-v3 + LEACE` (ref) | 0.01054 | 67.80% | 66.20% | 67.00% | 64.40% | 0.00% | 89.3% / 86.9% | 198 / 102 | 0.3257 |
| `E44 Arm A (bgate_frozen, W6H5)` | 0.01049 (98.05%) | 66.00% | 64.20% | 65.10% | 64.00% | 0.00% | 87.2% / 85.6% | 204 / 123 | 0.3651 |
| `E44 Arm B (bgate_ordered, W6H5)` | 0.01081 (97.96%) | 62.40% | 61.40% | 61.90% | 64.00% | —* | 84.8% / 82.3% | 203 / 139 | 0.3786 |

*\*`no_demo` skipped on Arm B Goal Chain per user instruction.*

### 3.3 Paired Two-Sided McNemar Tests & 95% Bootstrap CIs (`N=1,000`, 10,000 resamples)

| Benchmark | Comparison | SR A vs B | Diff (pp) | 95% CI (pp) | `n10 / n01` | Exact McNemar `p` |
|---|---|---:|---:|---:|---:|---:|
| Combination | `E44 Arm A` vs `E42 Rel-Reuse-v2 (16f)` | 41.90% vs 44.60% | -2.70 | [-6.30, +1.00] | 158 / 185 | 0.1603 |
| Combination | `E44 Arm A` vs `E42 WholeVid-RelReuse v3 (W6H5)` | 41.90% vs 44.60% | -2.70 | [-5.80, +0.50] | 116 / 143 | 0.1060 |
| Combination | `E44 Arm A` vs `E42 WholeVid-RelReuse v1 (W4H3)` | 41.90% vs 44.00% | -2.10 | [-5.30, +1.00] | 117 / 138 | 0.2103 |
| Combination | `E44 Arm A` vs `E42 WholeVid-NoReuse-v2 (W6)` | 41.90% vs 39.80% | +2.10 | [-1.00, +5.20] | 140 / 119 | 0.2139 |
| Combination | `E44 Arm B` vs `E42 Rel-Reuse-v2 (16f)` | 40.10% vs 44.60% | -4.50 | [-8.20, -0.80] | 157 / 202 | 0.0201 |
| Combination | `E44 Arm B` vs `E42 WholeVid-RelReuse v3 (W6H5)` | 40.10% vs 44.60% | -4.50 | [-8.30, -0.70] | 166 / 211 | 0.0233 |
| Combination | `E44 Arm B` vs `E42 WholeVid-RelReuse v1 (W4H3)` | 40.10% vs 44.00% | -3.90 | [-7.50, -0.30] | 156 / 195 | 0.0424 |
| Combination | `E44 Arm B` vs `E44 Arm A` | 40.10% vs 41.90% | -1.80 | [-5.50, +1.90] | 168 / 186 | 0.3663 |
| Goal Chain | `E44 Arm A` vs `E42 Rel-Reuse-v2 (16f)` | 65.10% vs 64.60% | +0.50 | [-2.60, +3.60] | 128 / 123 | 0.8007 |
| Goal Chain | `E44 Arm A` vs `E42 WholeVid-RelReuse v3 (W6H5)` | 65.10% vs 62.60% | +2.50 | [-0.60, +5.60] | 137 / 112 | 0.1281 |
| Goal Chain | `E44 Arm A` vs `E42 WholeVid-RelReuse v1 (W4H3)` | 65.10% vs 70.30% | -5.20 | [-8.30, -2.20] | 93 / 145 | 0.00091 |
| Goal Chain | `E44 Arm A` vs `E42 WholeVid-NoReuse (W4)` | 65.10% vs 62.30% | +2.80 | [-0.50, +6.00] | 151 / 123 | 0.1027 |
| Goal Chain | `E44 Arm B` vs `E42 Rel-Reuse-v2 (16f)` | 61.90% vs 64.60% | -2.70 | [-5.90, +0.40] | 115 / 142 | 0.1047 |
| Goal Chain | `E44 Arm B` vs `E42 WholeVid-RelReuse v3 (W6H5)` | 61.90% vs 62.60% | -0.70 | [-4.00, +2.60] | 138 / 145 | 0.7214 |
| Goal Chain | `E44 Arm B` vs `E42 WholeVid-RelReuse v1 (W4H3)` | 61.90% vs 70.30% | -8.40 | [-11.40, -5.40] | 80 / 164 | 8.09e-8 |
| Goal Chain | `E44 Arm B` vs `E44 Arm A` | 61.90% vs 65.10% | -3.20 | [-6.30, -0.10] | 109 / 141 | 0.0497 |

---

## 4. Analysis & Summary

1. **Zero-Shot Boundary Detection (`Arm A`)**:
   - Using cross-demo top-64 retrieval JSD as a self-supervised boundary signal (`Arm A`) outperformed single-video feature cosine distance `1 - cos(h_t, h_{t+1})` across every threshold on both benchmarks (`+8.31` to `+9.69 pp` on Combination; `+2.23` to `+3.37 pp` on 2-step Goal Chain), reaching `86.92%` F1 on Combination and `85.56%` F1 on 2-step Goal Chain without contact labels.
2. **Closed-Loop Trade-Off in `Arm A`**:
   - On Goal Chain (`W_max=6`), `Arm A` reduced `step1_only_timeout` (`221 -> 204`) and `step1_regressed` (`23 -> 16`) relative to E42 `v3 (W=6)`, lifting SR by `+2.50 pp` (`62.60% -> 65.10%`, `p=0.128`) and matching `E42 Rel-Reuse-v2 (16f)` (`64.60%`, `p=0.801`), though remaining below `E42 v1 (W=4)` (`70.30%`, `p=0.00091`).
   - Because `Arm A`'s mean continuation gate settled low (`c_mean = 0.292` on Combination / `0.210` on Chain, reflecting high cross-demo JSD = `0.688`), cumulative log-bias `B_{m,j}` attenuated intra-skill lookahead as well as cross-boundary lookahead. This lowered `Trans->B@1` (`9.8% -> 4.6%`), `eRank` (`75.9 -> 62.9`), and Combination SR (`44.60% -> 41.90%`, `p=0.106`; `wp: 504 -> 529`).
3. **Slot Specialization vs. Gate Coupling in `Arm B`**:
   - FSQ `[8, 5, 5, 5]` with a causal slot mask cleanly separated `Slot 0` (`eRank = 2.54`, `A_leak = 20.8%`, `254/1000` active codes) from continuous `Slots 1–3` (`eRank = 62.10`, `Place->B@1 = 43.2%`).
   - However, routing the gate's retrieval distribution `p_t` exclusively through quantized `Slot 0` reduced segment-to-segment JSD (`0.688 -> 0.278`) and boundary score contrast (`+0.2725 -> +0.0716` Combo; `+0.1955 -> +0.0281` Chain 2-step), degrading Zero-Shot Boundary F1 (`47.9%–66.8%`) and downstream SR on both Combination (`40.10%`, `-4.50 pp` vs `v3`, `p=0.023`) and Goal Chain (`61.90%`, `-3.20 pp` vs `Arm A`, `p=0.0497`).
