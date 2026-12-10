# E46 Report — Guillotine-Projected Cross-Demo Reuse & Full-Space Prefix Orthogonality at Unified Horizon (W=4, H=3)

- **Directory**: `/data4/buaahuangxiangyun/project/icl/exp/e46_guillotine`
- **Summary JSON**: [e46_summary.json](file:///data4/buaahuangxiangyun/project/icl/exp/e46_guillotine/outputs/e46_summary.json)
- **Protocol**: Single seed (`seed=42`), unlabeled 3-dataset video pretraining (21,885 train episodes, zero actions/labels), exported `WholeVidBehaviorEncoder` parameter count and interface identical to E42 (`42,547,200` local + `9,724,536` `T_traj`, `z_op = z_op_loc + T_traj(...)`, `(4, 384)`, zero-init residual, `z_ctx` untouched; throwaway `g_phi` discarded at export), unmodified downstream `156.1M X_Res_Vis` trained on 5% `S5` (`369` Combination / `700` Goal Chain), `stride=16`, evaluated via `e30.eval_combination_cl` (`seed_base=2000`) and `e21.eval_closed_loop` (`seed_base=1000`) over `N=1,000` aligned `default + shifted` episodes + `counterfactual` + `no_demo`.

## 1. Pretraining Summary (`W=4, H=3`, 16K Steps, `seed=42`, BF16 Forward + FP32 Loss)

| Arm | Local Base | `T_traj` Params | Discarded `g_phi` Params | Final `fwd` | Final `st_fwd` | Final `st_nce` / `rel_nce` | Final `pref` | Final `anc` | `u_mean (u>0.05)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `e46_singlevid_relbase_w4` | `rel_reuse_v2` | 9,724,536 | 0 | 0.1781 | 0.0000 | 0.000 / 0.000 | 0.0027 | 0.0292 | 0.000 (0%) |
| `e46_guillotine_relbase_w4` | `rel_reuse_v2` | 9,724,536 | 2,757,376 | 0.1903 | 0.1656 | 0.285 / 0.484 | 0.0024 | 0.0786 | 0.144 (62%) |
| `e46_guillotine_e34d_w4` | `e34_d` | 9,724,536 | 2,757,376 | 0.1848 | 0.1594 | 0.286 / 0.501 | 0.0023 | 0.0883 | 0.136 (59%) |

## 2. Mandatory Offline Space Audit & Updated Hard Compute Gate (`N=615` Multi-`A` Val, `n_perm=500`)

Hard compute gate on exported `1536-D` `z_op`: `eRank (ph) >= 90.0`, `Pick->A@1 >= 95.0%`, AND `CIRCE (Trans) <= 0.32`. (`e46_singlevid_relbase_w4` is always evaluated on both benchmarks as the `W=4` horizon control.)

| Model | Pick->A @1 | Trans->B @1 (@5) | Trans `A_leak` | Place->B @1 | `eRank (ph)` | `V-Info` T / P (bits) | `CIRCE` T / P (nHSIC) | `CKA` (within / sameB / ratio) | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `E34-D` (ref) | 96.60% | 2.40% (13.40%) | 79.00% | 43.80% | 100.43 | 2.102 / 1.550 | 0.3605 / 0.2358 | 0.193 / 0.279 / 1.44 | ref |
| `E42 WholeVid-RelReuse v1 (W=4)` (ref) | 97.80% | 6.60% (28.00%) | 69.40% | 45.40% | 144.09 | 2.140 / 1.609 | 0.4172 / 0.2521 | 0.212 / 0.299 / 1.41 | ref |
| `E43-Ctrl-SingleVidCI (W=6)` (ref) | 95.80% | 5.00% (13.80%) | 67.40% | 46.40% | 96.97 | 2.053 / 1.527 | 0.2699 / 0.1533 | 0.131 / 0.312 / 2.39 | ref |
| `e45_ctrl_e34d_singlevid` (ref) | 96.80% | 4.60% (22.80%) | 72.40% | 45.20% | 163.51 | 1.976 / 1.468 | 0.2681 / 0.1916 | 0.143 / 0.214 / 1.50 | ref |
| `e45_subspace_w4` (ref) | 97.60% | 7.20% (24.20%) | 65.60% | 48.40% | 97.36 | 2.154 / 1.620 | 0.4322 / 0.2455 | 0.189 / 0.338 / 1.79 | ref |
| `e46_singlevid_relbase_w4` | 97.00% | 3.60% (12.80%) | 71.60% | 44.40% | 83.06 | 2.144 / 1.682 | 0.3940 / 0.2322 | 0.186 / 0.296 / 1.59 | CTRL-EVAL (gate fail) |
| `e46_guillotine_relbase_w4` | 97.60% | 6.40% (21.20%) | 69.00% | 48.80% | 105.91 | 2.128 / 1.610 | 0.4107 / 0.2327 | 0.179 / 0.326 / 1.82 | FAIL |
| `e46_guillotine_e34d_w4` | 97.40% | 7.40% (30.00%) | 70.80% | 45.60% | 184.43 | 2.141 / 1.630 | 0.4142 / 0.2536 | 0.196 / 0.267 / 1.36 | FAIL |

### 2.1 Throwaway Projector `p = F.normalize(g_phi(z_op))` Retrieval Verification (Arms 2 & 3)

| Arm | Space | Pick->A @1 | Trans->B @1 (@5) | Trans `A_leak` | Place->B @1 | `eRank (ph)` | `eRank (trans)` |
|---|---|---:|---:|---:|---:|---:|---:|
| `e46_guillotine_relbase_w4` | Exported `z_op` (1536-D) | 97.60% | 6.40% (21.20%) | 69.00% | 48.80% | 105.91 | 69.66 |
| `e46_guillotine_relbase_w4` | Projected `p` (256-D, discarded) | 96.20% | 15.40% (37.80%) | 57.20% | 46.00% | 52.34 | 33.85 |
| `e46_guillotine_e34d_w4` | Exported `z_op` (1536-D) | 97.40% | 7.40% (30.00%) | 70.80% | 45.60% | 184.43 | 136.86 |
| `e46_guillotine_e34d_w4` | Projected `p` (256-D, discarded) | 95.20% | 17.40% (41.40%) | 48.60% | 45.20% | 47.78 | 32.32 |

## 3. Unified Closed-Loop `S5` Evaluation (`156.1M X_Res_Vis`, `seed=42`)

### 3.1 LIBERO Spatial Combination Unseen-10 (`5% S5 = 369` eps, `N=1,000` `Def+Shf`)

| Model | Val MSE10 (`grip`) | Default (500) | Shifted (500) | Def+Shf Mean | CF (200) | No-Demo (200) | `wp / ng / wb` (/1000) | `mean_max_w` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E34-D` | — | 40.20% | 40.80% | 40.50% | 1.50% | 0.00% | 533 / 57 / 5 | 0.2104 |
| `E42 WholeVid-RelReuse v1 (W=4)` | — | 45.00% | 43.00% | 44.00% | 3.50% | 0.00% | 532 / 23 / 5 | 0.1738 |
| `E43-Ctrl-SingleVidCI (W=6)` | — | 51.20% | 49.00% | 50.10% | 0.00% | 0.00% | 430 / 64 / 5 | 0.4184 |
| `e45_ctrl_e34d_singlevid` | 0.02691 (94.64%) | 39.60% | 40.20% | 39.90% | 4.50% | 0.50% | 519 / 72 / 10 | 0.1817 |
| `e45_subspace_w4` | 0.02542 (95.06%) | 50.00% | 42.60% | 46.30% | 0.50% | 0.00% | 467 / 66 / 4 | 0.5207 |
| `e46_singlevid_relbase_w4` | 0.02547 (95.04%) | 44.80% | 41.80% | 43.30% | 0.50% | 0.00% | 511 / 53 / 3 | 0.4876 |

*Failure codes*: `wp = grasped_wrong_place_or_drop`, `ng = never_grasped_approach_fail`, `wb = wrong_bowl_grasped`.

### 3.2 LIBERO Goal Chain Long-Horizon (`5% S5 = 700` eps, `N=1,000` `Def+Shf`)

| Model | Val MSE10 (`grip`) | Default (500) | Shifted (500) | Def+Shf Mean | CF DFR (500) | No-Demo (200) | `Step1 Ever / Final` | `s1_timeout / grasp_no_sg / ng` (/1000) | `mean_max_w` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E34-D` | — | 64.60% | 63.20% | 63.90% | 65.60% | 0.00% | 84.10% / 82.00% | 181 / 149 / 8 | 0.1683 |
| `E42 WholeVid-RelReuse v1 (W=4)` | — | 69.40% | 71.20% | 70.30% | 66.00% | 0.00% | 90.40% / 88.60% | 182 / 89 / 6 | 0.1828 |
| `E43-Ctrl-SingleVidCI (W=6)` | 0.01072 (97.97%) | 67.60% | 65.60% | 66.60% | 67.00% | 0.00% | 88.60% / 86.60% | 200 / 110 / 3 | 0.4408 |
| `e45_ctrl_e34d_singlevid` | 0.01045 (98.05%) | 68.20% | 68.40% | 68.30% | 66.20% | 1.00% | 89.00% / 87.40% | 191 / 104 / 6 | 0.1428 |
| `e45_subspace_w4` | 0.01031 (98.08%) | 66.20% | 65.60% | 65.90% | 64.60% | 0.50% | 87.60% / 85.60% | 197 / 119 / 5 | 0.5562 |
| `e46_singlevid_relbase_w4` | 0.01046 (98.02%) | 64.40% | 59.60% | 62.00% | 64.20% | 0.00% | 86.90% / 85.00% | 229 / 125 / 6 | 0.5309 |

### 3.3 Exact Paired Two-Sided McNemar Tests & 95% Bootstrap CIs (`N=1,000` aligned `Def+Shf`, 10,000 resamples)

| Benchmark | Comparison (A vs B) | SR A vs B | Diff (pp) | 95% CI (pp) | `n10 / n01` | Exact McNemar `p` |
|---|---|---:|---:|---:|---:|---:|
| Combination | `e46_singlevid_relbase_w4 vs E34-D` | 43.30% vs 40.50% | +2.80 | [-1.10, +6.70] | 216 / 188 | 0.1791 |
| Combination | `e46_singlevid_relbase_w4 vs E42 WholeVid-RelReuse v1 (W=4)` | 43.30% vs 44.00% | -0.70 | [-4.10, +2.70] | 151 / 158 | 0.7329 |
| Combination | `e46_singlevid_relbase_w4 vs E43-Ctrl-SingleVidCI (W=6)` | 43.30% vs 50.10% | -6.80 | [-10.30, -3.40] | 121 / 189 | 0.0001 |
| Combination | `e46_singlevid_relbase_w4 vs e45_ctrl_e34d_singlevid` | 43.30% vs 39.90% | +3.40 | [+0.00, +6.70] | 165 / 131 | 0.0549 |
| Combination | `e46_singlevid_relbase_w4 vs e45_subspace_w4` | 43.30% vs 46.30% | -3.00 | [-6.30, +0.30] | 127 / 157 | 0.0851 |
| Goal Chain | `e46_singlevid_relbase_w4 vs E34-D` | 62.00% vs 63.90% | -1.90 | [-5.00, +1.20] | 118 / 137 | 0.2596 |
| Goal Chain | `e46_singlevid_relbase_w4 vs E42 WholeVid-RelReuse v1 (W=4)` | 62.00% vs 70.30% | -8.30 | [-11.30, -5.40] | 77 / 160 | 7.44e-08 |
| Goal Chain | `e46_singlevid_relbase_w4 vs E43-Ctrl-SingleVidCI (W=6)` | 62.00% vs 66.60% | -4.60 | [-7.50, -1.70] | 86 / 132 | 0.0022 |
| Goal Chain | `e46_singlevid_relbase_w4 vs e45_ctrl_e34d_singlevid` | 62.00% vs 68.30% | -6.30 | [-9.30, -3.30] | 88 / 151 | 5.53e-05 |
| Goal Chain | `e46_singlevid_relbase_w4 vs e45_subspace_w4` | 62.00% vs 65.90% | -3.90 | [-6.80, -0.90] | 93 / 132 | 0.0111 |

## 4. Factual Summary of Measurements

All `V-Info` and `CIRCE` within-`B` permutation tests yielded `p = 0.002` (minimum observable value at `n_perm = 500`).

1. **`e46_singlevid_relbase_w4`**: exported `z_op` measured `Pick->A@1 = 97.00%`, `Trans->B@1/@5 = 3.60% / 12.80%` (`A_leak = 71.60%`), `Place->B@1 = 44.40%`, `eRank (ph) = 83.06`, `V-Info = 2.144 / 1.682` bits, `CIRCE = 0.3940 / 0.2322`, `CKA ratio = 1.59`. Gate result: `FAIL` (evaluated unconditionally as `W=4` horizon control). On Combination Unseen-10, SR was `43.30%` (`44.80%` default / `41.80%` shifted, `CF = 0.50%`, `no_demo = 0.00%`, `wp/ng = 511/53`, `mean_max_w = 0.4876`; `+2.80 pp` vs `E34-D` `p = 0.1791`, `-0.70 pp` vs `E42 v1` `p = 0.7329`, `-6.80 pp` vs `E43-Ctrl-SingleVidCI` `p = 0.0001`). On Goal Chain, SR was `62.00%` (`64.40%` default / `59.60%` shifted, `CF DFR = 64.20%`, `no_demo = 0.00%`, `Step1 Ever = 86.90%`, `s1_timeout = 229`, `mean_max_w = 0.5309`; `-8.30 pp` vs `E42 v1` `p = 7.44e-08`, `-4.60 pp` vs `E43-Ctrl-SingleVidCI` `p = 0.0022`, `-6.30 pp` vs `e45_ctrl_e34d_singlevid` `p = 5.53e-05`).
2. **`e46_guillotine_relbase_w4`**: exported `z_op` measured `Pick->A@1 = 97.60%`, `Trans->B@1/@5 = 6.40% / 21.20%` (`A_leak = 69.00%`), `Place->B@1 = 48.80%`, `eRank (ph) = 105.91`, `V-Info = 2.128 / 1.610` bits, `CIRCE = 0.4107 / 0.2327`, `CKA ratio = 1.82` (projected `p`: `Trans->B@1/@5 = 15.40% / 37.80%`, `A_leak = 57.20%`, `Place->B@1 = 46.00%`). Gate result: `FAIL`. Downstream S5 policy training and evaluation were skipped per the hard compute gate.
3. **`e46_guillotine_e34d_w4`**: exported `z_op` measured `Pick->A@1 = 97.40%`, `Trans->B@1/@5 = 7.40% / 30.00%` (`A_leak = 70.80%`), `Place->B@1 = 45.60%`, `eRank (ph) = 184.43`, `V-Info = 2.141 / 1.630` bits, `CIRCE = 0.4142 / 0.2536`, `CKA ratio = 1.36` (projected `p`: `Trans->B@1/@5 = 17.40% / 41.40%`, `A_leak = 48.60%`, `Place->B@1 = 45.20%`). Gate result: `FAIL`. Downstream S5 policy training and evaluation were skipped per the hard compute gate.
4. **Cross-arm diagnostic observation (`CIRCE` retention under parameter-free `L_prefix`)**: Removing direct `InfoNCE` from exported `z_op` via `g_phi` increased exported `eRank (ph)` to `105.91` (`e46_guillotine_relbase_w4`) and `184.43` (`e46_guillotine_e34d_w4`) while projector `p` achieved `Trans->B@1/@5 = 15.40% / 37.80%` and `17.40% / 41.40%`, respectively. However, `CIRCE (Trans)` remained `0.3940–0.4142` across all three arms, including the zero-bank single-video control `e46_singlevid_relbase_w4` (`CIRCE = 0.3940`, `nhsic_lin = 0.3734`, final `pref = 0.0027`, `anc = 0.0292`), which scored `43.30%` on Combination (`-6.80 pp` vs `E43-Ctrl-SingleVidCI`, `p = 0.0001`) and `62.00%` on Goal Chain (`-4.60 pp` vs `E43-Ctrl-SingleVidCI`, `p = 0.0022`). By comparison, both prior models that reduced `CIRCE (Trans)` below `0.32` — `E43-Ctrl-SingleVidCI` (`0.2699`) and `e45_ctrl_e34d_singlevid` (`0.2681`) — trained with `W=6, H=5` and included an online rank-256 linear adversarial prefix probe (`0.5 * cos_dir^2 + 0.5 * cos_adv^2`) in `L_prefix` (`exp/e43/pretrain_wholevid_reuse.py` and `exp/e45_subspace/pretrain_e45.py`), whereas parameter-free identity `cos(z_op, z_past)^2` alone converged near zero (`0.0023–0.0027`) without lowering linear or RBF-HSIC dependence.
