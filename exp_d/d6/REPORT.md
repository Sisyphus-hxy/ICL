# D6 — Selective Behavior Reuse: Final Report

> **Executive Summary (Honest Negative Result on Primary Goal)**
> - **Phase 0 Diagnosis Confirmed the Problem, Redirected the Mechanism**: Post-grasp paired rollouts (`N=108` identical physical states) confirmed that `D2 E38-B` (`8.57%`) and `D3-CellReuse` (`14.29%`) lose bowl-in-bowl (BiB) fine placement fidelity relative to `LAM_Base` (`34.29%`). However, the D3 computation graph audit showed that `g_reuse_payload` and `∇_{z_op} L_LAM` are nearly orthogonal per cell in 384D (`cos_mean=+0.0004`, `proj_retain=0.9991`, `0.09%` norm removed). Per the Phase 0 gate, we replaced `∇_{z_op} L_LAM` with the same-predictor self-prediction gradient `g_self_pred = ∂l_self(j)/∂z_j` (`p10/p90=[-0.478, +0.489]`, `proj_retain=0.9655`, 38× stronger) and ran the two minimal ablations from the shared 4K Bootstrap to 16K: **Arm A (`d6_proj`: Conflict-Projected Reuse)** and **Arm B (`d6_norm`: Norm-Matched Reuse)**.
> - **Offline Target Achieved**: `d6_proj` improved self-prediction `R²` (`0.4390 → 0.4993`, `+0.0603` vs D3, `+0.0346` vs `d6_norm`), validation Reuse `R²` (`0.4900 → 0.4972`), Reuse Gain (`+0.2988 → +0.3099`), Donor Shuffle Drop (`+0.2983 → +0.3164`), and `z_op` anisotropy (`0.2733 → 0.1972`).
> - **Closed-Loop Result (Negative for Conflict Projection)**:
>   - **Combination (`N=1,000 + CF 200 + NoDemo 200`)**: `d6_proj` scored **`43.8%`** (`-0.80 pp` vs `D3-CellReuse` `44.6%`, `p=0.667`; `+5.70 pp` vs `LAM_Base`, `p=0.00095`; `+7.50 pp` vs `Raw 1.25Hz`, `p=3.17e-5`), while `d6_norm` scored **`45.3%`** (`+0.70 pp` vs D3, `p=0.717`; `+1.50 pp` vs `d6_proj`, `p=0.363`). Neither arm rescued BiB placement: both dropped sharply on BiB (`d6_proj 4.67%`, `d6_norm 3.67%` vs `D3 13.33%`, `p≤4.2e-5`) while improving Non-BiB (`d6_proj 60.57%`, `d6_norm 63.14%` vs `D3 58.00%`, `d6_norm p=0.0203`).
>   - **Goal Chain (`N=1,000 + CF 500 + NoDemo 200`)**: `d6_proj` dropped significantly to **`48.3%`** (`-4.40 pp` vs `D3-CellReuse` `52.7%`, `95% CI [-7.8, -1.0]`, `p=0.0117`; `step1_only_timeout` rose `206 → 308`), while `d6_norm` scored **`50.6%`** (`-2.10 pp` vs D3, `p=0.263`).
> - **Mechanistic Conclusion**: Projecting `g_reuse_payload` against `g_self_pred` protects coarse `forward_pred` dynamics (`y_t` prediction) rather than fine execution cues. It compressed token-level `eRank` (`152.37 → 143.34`), worsened Goal Chain BC generalization (`val_cross_mse10 0.01941 → 0.02016`), and offered no closed-loop advantage over norm-matched scaling (`d6_norm > d6_proj` on both Combination and Goal Chain). The real interference identified in Phase 0—early-layer encoder parameter conflict (`in_norm.weight=-0.427`, `temporal_pos_emb=-0.237`, `st_layer_0=-0.119`) and Stage-3 `5.82×` Reuse-over-LAM gradient dominance—remains untouched by donor-payload projection against `g_self_pred`.

---

## 1. Experimental Protocol & Strict Invariants

All D6 runs strictly preserve the locked `D3-CellReuse` pretraining and `Q4×4` downstream protocol (pure video self-supervised pretraining; zero actions, task labels, or Oracle signals):

- **Pretraining**: 4×4 DINOv2 Reg-B/14 stride-4, `W=0`, `1.25Hz`, `32×768` (`z_op 384D + z_ctx 384D`), `D2SpatialBehaviorEncoder` (`42,573,312` params), original Router (`K=16`), CellReuse (`K_act=8`, `bg_floor=0.05`), LAM, Fixed Anchor `E0` (`sha=7da3f4dfc0de06bb`, `target_y_rms=0.725292`). Branched from shared Stage-1 4K Bootstrap ([stage1_4000.pt](file:///data2/huangxiangyun/project/icl/exp_d/d2/outputs/pretrain/stage1_shared/seed42/stage1_4000.pt)) to `16K` steps (`B=256`, `seed=42`, `--gpu-resident`, PyTorch 2.8 cuDNN FlashAttention).
- **Downstream Policy**: Frozen encoder `chunk_cache_32x768.pt`, `Q4×4` `D2CompactPolicy` (`37,539,051` params / `37.54M`), `5% S5`, `H=12`, `Uniform`, `seed=42`.
- **Implementation & Unit Tests**: [model.py](file:///data2/huangxiangyun/project/icl/exp_d/d6/model.py), [pretrain.py](file:///data2/huangxiangyun/project/icl/exp_d/d6/pretrain.py), [test_d6_core.py](file:///data2/huangxiangyun/project/icl/exp_d/d6/tests/test_d6_core.py) (all unit tests passed: exact param count, forward bit-identity, zero gradient leak to `forward_pred`/Router/LAM/Anchor, exact post-projection orthogonality, norm/direction matching, cuDNN FlashAttention smoke).

---

## 2. Phase 0 Diagnosis Summary (Zero Retraining)

Full report: [PHASE0_DIAGNOSIS.md](file:///data2/huangxiangyun/project/icl/exp_d/d6/PHASE0_DIAGNOSIS.md) ([phase0_grad_audit.json](file:///data2/huangxiangyun/project/icl/exp_d/d6/outputs/phase0/phase0_grad_audit.json), [phase0_grad_deepcheck.json](file:///data2/huangxiangyun/project/icl/exp_d/d6/outputs/phase0/phase0_grad_deepcheck.json), [phase0_extra_checks.json](file:///data2/huangxiangyun/project/icl/exp_d/d6/outputs/phase0/phase0_extra_checks.json)).

### 2.1 Computation Graph & Gradient Conflict on `D3-CellReuse` (16K)

- **Exact gradient path additivity**: `g_lam = g_dyn_full + g_dyn_op + g_future + g_vic_l2` (`max_abs_err=1.27e-11`); `g_reuse_total = g_reuse_payload + g_reuse_router_q + g_reuse_router_k` (`max_abs_err=3.64e-11`). All `24/32` background cells receive exact `0.0` Reuse gradient.
- **Active Top-8 cells (`40,960` cells across 20 batches)**:
  - `g_reuse_payload` vs `∇_{z_op} L_LAM`: `cos_mean = +0.0004`, `p10/p90 = [-0.075, +0.075]`, `conflict = 49.95%`, `proj_retain = 0.9991` (removes only `0.09%` of norm), flat across `approach/grasp/carry/release` and `BiB/Non-BiB`. Projecting against `∇_{z_op} L_LAM` would be a numerical no-op.
  - **`g_reuse_payload` vs `g_self_pred` (same `forward_pred`)**: `cos_mean = +0.0084`, `p10/p90 = [-0.478, +0.489]` (~7× wider spread), `conflict = 49.21%`, `proj_retain = 0.9655` (`3.45%` norm removed, 38× stronger).
  - **Encoder early-layer parameter conflict (`∇_θ L_reuse_payload` vs `∇_θ L_LAM`)**: `in_norm.weight = -0.427`, `temporal_pos_emb = -0.237`, `in_norm.bias = -0.180`, `camera_emb = -0.158`, `st_layer_0 = -0.119`, `spatial_pos_emb = -0.097` (deep layers neutral/positive, `out_norm.weight = +0.366`).
  - **Stage-3 magnitude dominance (`w_lam=0.1, w_reuse=1.0`)**: active-cell `||w_reuse·g_reuse_total|| / ||w_lam·g_lam|| = 5.82×` median (`payload = 3.45×`, `router = 3.79×`), vs `0.76×` in `D2 E38-B`.

### 2.2 Paired Post-Grasp Rollout Diagnostics (`N=108` Identical States: `35 BiB + 73 Non-BiB`)

| Model | `orig` All (`N=108`) | `orig` BiB (`N=35`) | `orig` Non-BiB (`N=73`) | `mask_place` All | `swap_place_exec` All (`Δpp`) | `swap_place_exec` BiB (`Δpp`) | BiB `orig` `rel_dxy / rel_dz` | BiB `orig` `knock / col_fail` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `LAM_Base` | **`51.85%`** | **`34.29%`** | `60.27%` | `0.93%` | `40.74%` (`-11.11`) | `22.86%` (`-11.43`) | `6.29 / 4.51 cm` | `14.3% / 34.3%` |
| `D2 E38-B` | `48.15%` | `8.57%` (`p=0.0039` vs LAM) | **`67.12%`** | `0.00%` | `41.67%` (`-6.48`) | `5.71%` (`-2.86`) | `7.09 / 4.61 cm` | `40.0% / 65.7%` |
| `D3-CellReuse` | `48.15%` | `14.29%` (`p=0.0654` vs LAM) | `64.38%` | `0.00%` | `39.81%` (`-8.33`) | `14.29%` (`0.00`) | `6.53 / 5.66 cm` | `31.4% / 51.4%` |

Fine placement execution cues are clearly read (`mask_place → 0%`, `swap_place_exec` drops `LAM_Base` by `-11.43 pp` on BiB with `knock` doubling `14.3% → 28.6%`), while Reuse models lose BiB precision (`D3-CellReuse` is flat `0.00 pp` under `swap_place_exec` on BiB).

### 2.3 Phase 0 Gate Decision

Per the Phase 0 gate, we proceeded with the user-approved minimal ablation targeting the active donor-payload conflict axis:
- **Arm A (`d6_proj`)**: Per-cell projection of `g_reuse_payload` against detached `g_self_pred = ∂l_self(j)/∂z_j` (same `forward_pred` in `eval()` mode, zero parameter grad leak, zero 2nd-order grad).
- **Arm B (`d6_norm`)**: Per-cell norm-matched scaling of `g_reuse_payload` to `||g_reuse'||` while preserving original direction.

---

## 3. Phase 1 Pretraining & Offline Evaluation (16K EMA)

Data: [d6_offline_summary_seed42.json](file:///data2/huangxiangyun/project/icl/exp_d/d6/outputs/repr/d6_offline_summary_seed42.json), [d6_proj metrics](file:///data2/huangxiangyun/project/icl/exp_d/d6/outputs/pretrain/d6_proj/seed42/metrics.json), [d6_norm metrics](file:///data2/huangxiangyun/project/icl/exp_d/d6/outputs/pretrain/d6_norm/seed42/metrics.json).

### 3.1 Pretraining Runtime & In-Training Gradient Telemetry

Both runs completed 4K→16K (`12,000` steps) in ~52 min (`~4.0 it/s`, `60.17 GiB` peak VRAM on RTX 6000D with `--gpu-resident` + cuDNN FlashAttention):
- `d6_proj`: at step `6K → 16K`, `g_cos = +0.0522 → +0.0085`, `g_conf = 44.7% → 49.0%`, `g_ret = 0.9628 → 0.9708` (`g_ret_conf = 0.9179 → 0.9404`).
- `d6_norm`: at step `6K → 16K`, `g_cos = +0.0498 → +0.0074`, `g_conf = 45.0% → 49.4%`, `g_ret = 0.9617 → 0.9665` (`g_ret_conf = 0.9158 → 0.9323`).

### 3.2 Offline Representation, Reuse, and Probe Metrics (16K EMA)

| Metric | `D3-CellReuse` | `d6_proj` (Arm A) | `d6_norm` (Arm B) | `d6_proj - D3` |
|---|---:|---:|---:|---:|
| Reuse Soft `R²` (val mean) | `0.4900` | **`0.4972`** | `0.4918` | `+0.0072` |
| **Reuse Self `R²` (val mean)** | `0.4390` | **`0.4993`** | `0.4647` | **`+0.0603`** |
| Reuse Null `R²` / Shuffle `R²` | `0.2522 / 0.1918` | `0.2506 / 0.1809` | `0.2520 / 0.1910` | `-0.0016 / -0.0109` |
| **Reuse Gain over Null** | `+0.2988` | **`+0.3099`** | `+0.3012` | **`+0.0111`** |
| **Donor Shuffle Drop `R²`** | `+0.2983` | **`+0.3164`** | `+0.3008` | **`+0.0181`** |
| `z_op` Pooled `eRank_tok` / `eRank_clip` | **`152.37`** / `176.58` | `143.34` / `177.21` | `150.90` / `177.80` | **`-9.03`** / `+0.63` |
| `z_op` Pooled Anisotropy (`aniso`) | `0.2733` | **`0.1972`** | `0.2563` | **`-0.0761`** |
| Chain `z_op` `Act R² / Obj R² / Stage F1` | `0.8656 / 0.7009 / 75.42%` | `0.8639 / 0.6957 / 75.61%` | `0.8649 / 0.7004 / 75.61%` | `-0.0017 / -0.0052 / +0.19` |
| Chain `full` `Act R² / Obj R² / Stage F1` | `0.8930 / 0.7857 / 76.68%` | `0.8936 / 0.7867 / 77.14%` | `0.8932 / 0.7856 / 77.03%` | `+0.0006 / +0.0010 / +0.46` |
| Combo `z_op` `Act R² / Obj R² / Stage F1` | `0.9076 / 0.8227 / 81.34%` | `0.9059 / 0.8272 / 80.56%` | `0.9057 / 0.8239 / 80.24%` | `-0.0017 / +0.0045 / -0.78` |
| Combo `full` `Act R² / Obj R² / Stage F1` | `0.9274 / 0.8583 / 82.47%` | `0.9279 / 0.8636 / 82.53%` | `0.9276 / 0.8605 / 83.40%` | `+0.0005 / +0.0053 / +0.06` |
| Same-BG Stage Margin (`fixed` / `legacy`) | `0.0389 / 0.0486` | **`0.0398 / 0.0492`** | `0.0389 / 0.0476` | `+0.0009 / +0.0006` |
| `xPos mAP / R@1` (`fixed`) | `37.36% / 73.9%` | `36.74% / 74.5%` | `37.43% / 73.5%` | `-0.62 / +0.6` |

### 3.3 Post-Training Gradient Conflict Distributions (16K, Active Top-8 Cells)

| Model | Pair | All Active `cos` `[p10, p90]` | `conf%` | `proj_ret` (`rm%`) | Approach / Grasp / Carry / Release `conf%` | BiB / Non-BiB `conf%` | Stage-3 `||a||/||b||` Med |
|---|---|---:|---:|---:|---:|---:|---:|
| `D3-CellReuse` | `payload vs self_pred` | `+0.0063 [-0.509, +0.530]` | `49.76%` | `0.9598 (4.02%)` | `50.5 / 48.3 / 48.8 / 52.5` | `48.5 / 49.2` | — |
| `d6_proj` | `payload vs self_pred` | `+0.0079 [-0.444, +0.464]` | `49.21%` | **`0.9696 (3.04%)`** | `49.0 / 50.2 / 48.8 / 51.4` | `47.6 / 49.0` | — |
| `d6_norm` | `payload vs self_pred` | `+0.0058 [-0.484, +0.504]` | `49.85%` | `0.9637 (3.63%)` | `49.7 / 50.0 / 49.3 / 52.7` | `49.4 / 49.3` | — |
| `D3-CellReuse` | `payload vs LAM` | `+0.0004 [-0.075, +0.075]` | `49.65%` | `0.9991 (0.09%)` | `49.1 / 48.7 / 50.1 / 51.4` | `50.6 / 49.6` | `3.33×` |
| `d6_proj` | `payload vs LAM` | `+0.0017 [-0.079, +0.082]` | `49.18%` | `0.9989 (0.11%)` | `48.5 / 49.9 / 49.6 / 49.6` | `50.5 / 48.9` | `3.08×` |
| `d6_norm` | `payload vs LAM` | `+0.0005 [-0.074, +0.074]` | `49.68%` | `0.9991 (0.09%)` | `48.8 / 48.4 / 50.5 / 51.8` | `50.9 / 50.3` | `3.24×` |

`d6_proj` visibly reduced `payload vs self_pred` angular spread (`p10/p90` narrowed from `[-0.509, +0.530]` to `[-0.444, +0.464]`, removed norm dropped `4.02% → 3.04%`), while `payload vs LAM` remained virtually unchanged (`~3.1–3.3×` Stage-3 dominance, near-orthogonal `cos ≈ 0`).

---

## 4. Downstream 5% S5 Policy Training & Closed-Loop Results

All consolidated metrics: [d6_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d6/outputs/d6_summary.json).

### 4.1 Offline Policy BC Validation (`Q4×4`, `37.54M`, `5% S5`, `H=12`)

| Benchmark | Model | Best Step | `val_cross_mse10` | `Wrong/Cross` | `NoDemo/Cross` | `Grip Acc` | `Sink Mass` |
|---|---|---:|---:|---:|---:|---:|---:|
| Combination | `LAM_Base` | `20,000` | `0.02702` | `1.812×` | `2.860×` | `94.51%` | `0.0021` |
| Combination | `D2 E38-B` | `12,000` | `0.02564` | `1.940×` | `3.959×` | `94.81%` | `0.0018` |
| Combination | `D3-CellReuse` | `16,000` | `0.02577` | `1.878×` | `3.428×` | `94.71%` | `0.0012` |
| Combination | **`d6_proj`** | `16,000` | `0.02570` | `1.890×` | `3.095×` | `94.81%` | `0.0018` |
| Combination | **`d6_norm`** | `16,000` | **`0.02557`** | `1.868×` | `3.217×` | **`94.86%`** | `0.0015` |
| Goal Chain | `LAM_Base` | `26,810` | `0.02058` | `1.403×` | `2.662×` | `96.01%` | `0.0029` |
| Goal Chain | `D2 E38-B` | `26,810` | `0.01978` | `1.508×` | `2.604×` | `96.20%` | `0.0020` |
| Goal Chain | `D3-CellReuse` | `24,129` | `0.01941` | `1.474×` | `3.433×` | `96.28%` | `0.0028` |
| Goal Chain | **`d6_proj`** | `29,491` | `0.02016` | `1.374×` | `2.582×` | `96.08%` | `0.0062` |
| Goal Chain | **`d6_norm`** | `32,172` | **`0.01936`** | `1.427×` | `2.503×` | `96.28%` | `0.0077` |

### 4.2 Combination Closed-Loop (`N=1,000` Pooled = `500 Def + 500 Shf`, `+ CF 200 + NoDemo 200`)

| Model | Pooled SR (`N=1000`) | Default (`500`) | Shifted (`500`) | Post-Grasp cSR | **BiB SR (`N=300`)** | **Non-BiB SR (`N=700`)** | Non-BiB cSR | `wb / wp / ng` | CF (`200`) | NoDemo (`200`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Raw 1.25Hz` | `36.3%` | `35.4%` | `37.2%` | `40.29%` | `14.00%` (42) | `45.86%` (321) | `53.41%` | `11 / 527 / 99` | `0.0%` | `0.0%` |
| `LAM_Base` | `38.1%` | `36.6%` | `39.6%` | `42.38%` | **`21.00%`** (63) | `45.43%` (318) | `52.13%` | `17 / 501 / 101` | `1.5%` | `0.0%` |
| `D2 E38-B` | `43.0%` | `41.6%` | `44.4%` | `45.70%` | `6.67%` (20) | `58.57%` (410) | `63.47%` | `5 / 506 / 59` | `0.0%` | `0.0%` |
| `D3-CellReuse` | `44.6%` | **`48.2%`** | `41.0%` | `47.20%` | `13.33%` (40) | `58.00%` (406) | `62.65%` | `14 / 485 / 55` | `1.0%` | `0.0%` |
| **`d6_proj`** | `43.8%` | `42.6%` | `45.0%` | `45.67%` | `4.67%` (14) | `60.57%` (424) | `64.34%` | `17 / 504 / 41` | `0.0%` | `0.0%` |
| **`d6_norm`** | **`45.3%`** | `43.8%` | **`46.8%`** | **`48.29%`** | `3.67%` (11) | **`63.14%`** (442) | **`69.28%`** | `5 / 480 / 62` | `1.0%` | `0.0%` |

#### Combination Paired Significance (McNemar Exact `p` & 95% Bootstrap CI)

| Comparison | Pooled `Δpp` (`95% CI`) | `n10 / n01`, `p` | Default `Δpp` (`p`) | Shifted `Δpp` (`p`) | **BiB `Δpp` (`p`)** | **Non-BiB `Δpp` (`p`)** |
|---|---:|---:|---:|---:|---:|---:|
| `d6_proj` vs `D3-CellReuse` | `-0.80 [-3.9, +2.4]` | `128 / 136`, `0.667` | `-5.60 (0.0212)` | `+4.00 (0.0901)` | **`-8.67 (4.2e-5)`** | `+2.57 (0.256)` |
| `d6_norm` vs `D3-CellReuse` | `+0.70 [-2.5, +3.9]` | `140 / 133`, `0.717` | `-4.40 (0.0756)` | `+5.80 (0.0149)` | **`-9.67 (1.5e-5)`** | **`+5.14 (0.0203)`** |
| `d6_proj` vs `d6_norm` | `-1.50 [-4.5, +1.5]` | `111 / 126`, `0.363` | `-1.20 (0.643)` | `-1.80 (0.467)` | `+1.00 (0.678)` | `-2.57 (0.245)` |
| `d6_proj` vs `LAM_Base` | **`+5.70 [+2.4, +9.1]`** | `173 / 116`, `0.00095` | `+6.00 (0.0154)` | `+5.40 (0.0305)` | `-16.33 (<1e-6)` | `+15.14 (<1e-6)` |
| `d6_norm` vs `LAM_Base` | **`+7.20 [+3.8, +10.6]`** | `188 / 116`, `4.32e-5` | `+7.20 (0.0052)` | `+7.20 (0.0036)` | `-17.33 (<1e-6)` | `+17.71 (<1e-6)` |
| `d6_proj` vs `D2 E38-B` | `+0.80 [-2.3, +3.9]` | `125 / 117`, `0.653` | `+1.00 (0.716)` | `+0.60 (0.856)` | `-2.00 (0.345)` | `+2.00 (0.374)` |
| `d6_norm` vs `D2 E38-B` | `+2.30 [-0.8, +5.3]` | `129 / 106`, `0.151` | — | — | `-3.00 (0.136)` | `+4.57 (0.0305)` |
| `d6_proj` vs `Raw 1.25Hz` | **`+7.50 [+3.9, +11.0]`** | `197 / 122`, `3.17e-5` | `+7.20 (0.0061)` | `+7.80 (0.0022)` | `-9.33 (6.2e-5)` | `+14.71 (<1e-6)` |
| `d6_norm` vs `Raw 1.25Hz` | **`+9.00 [+5.5, +12.6]`** | `214 / 124`, `1.12e-6` | `+8.40 (0.0010)` | `+9.60 (0.00043)` | `-10.33 (9.0e-6)` | `+17.29 (<1e-6)` |

#### Combination 120-Episode Stratified 6-Way `wp` Physical Breakdown

Sources: [d3_cell_reuse](file:///data2/huangxiangyun/project/icl/exp_d/d4_3_1/outputs/p0_placement/placement_refined_summary.json), [d6_proj](file:///data2/huangxiangyun/project/icl/exp_d/d6/outputs/diagnostics/wp_breakdown/d6_proj/wp_refined_summary.json), [d6_norm](file:///data2/huangxiangyun/project/icl/exp_d/d6/outputs/diagnostics/wp_breakdown/d6_norm/wp_refined_summary.json).

| Model | 120-Ep SR / cSR | `wp` Count | `wrong_tgt` | `drop` | `near_goal_offset` | `release_or_collision` | `timeout` | `undet` | Local Exec Share (`95% CI`) | `min_xy <= 10cm` | Fine Reasons (Top 3) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `D3-CellReuse` | `35.8% / 39.5%` | `66` | `5 (7.6%)` | `0 (0.0%)` | `25 (37.9%)` | `33 (50.0%)` | `1 (1.5%)` | `2 (3.0%)` | `87.9% [77.9, 93.7]` | — | offset `25`, too_high `10`, rim_perch `9` |
| **`d6_proj`** | `40.8% / 43.4%` | `62` | `3 (4.8%)` | `0 (0.0%)` | `18 (29.0%)` | **`39 (62.9%)`** | `1 (1.6%)` | `1 (1.6%)` | `91.9% [82.5, 96.5]` | `90.3%` | offset `18`, knock `14`, rim_tip `8` / high `8` |
| **`d6_norm`** | `42.5% / 46.0%` | `60` | `8 (13.3%)` | `0 (0.0%)` | `13 (21.7%)` | **`36 (60.0%)`** | `3 (5.0%)` | `0 (0.0%)` | `81.7% [70.1, 89.4]` | `81.7%` | offset `13`, knock `13`, high `9` / perch `8` |

Both `d6_proj` (`62.9%`) and `d6_norm` (`60.0%`) shifted `wp` errors further toward `release_or_collision_fail` (especially `knocked_goal_container`: `14` and `13`, vs `7` in `D3-CellReuse`), consistent with their BiB collapse (`0/36` and `1/36` on the 120-ep BiB slice).

### 4.3 Goal Chain Closed-Loop (`N=1,000` Pooled = `500 Def + 500 Shf`, `+ CF 500 + NoDemo 200`)

| Model | Pooled SR (`N=1000`) | Default (`500`) | Shifted (`500`) | Post-Grasp cSR | `CF DFR` (`500`) | `CF OrigSR` | NoDemo (`200`) | `s1_to` | `s1_reg` | `grasp_no_sg` | `ng` | `wrong_task` | `Sink` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `LAM_Base` | `50.2%` | `51.0%` | `49.4%` | `50.76%` | `50.8%` | `0.0%` | `0.0%` | `253` | `35` | `199` | `11` | `0` | `0.0023` |
| `D2 E38-B` | `51.1%` | **`54.0%`** | `48.2%` | `51.67%` | `53.4%` | `0.0%` | `0.0%` | `295` | `23` | `159` | `11` | `1` | `0.0018` |
| `D3-CellReuse` | **`52.7%`** | `53.4%` | **`52.0%`** | **`53.02%`** | **`53.8%`** | `0.0%` | `0.0%` | **`206`** | `30` | `227` | `6` | `4` | `0.0024` |
| **`d6_proj`** | `48.3%` | `48.2%` | `48.4%` | `48.64%` | `50.0%` | `0.0%` | `0.0%` | `308` | `33` | `168` | `7` | `1` | `0.0051` |
| **`d6_norm`** | `50.6%` | `49.2%` | **`52.0%`** | `51.06%` | `52.8%` | `0.0%` | `0.0%` | `299` | `37` | `148` | `9` | `1` | `0.0059` |

#### Goal Chain Paired Significance (McNemar Exact `p` & 95% Bootstrap CI)

| Comparison | Pooled `Δpp` (`95% CI`) | `n10 / n01`, `p` | Default `Δpp` (`p`) | Shifted `Δpp` (`p`) |
|---|---:|---:|---:|---:|
| **`d6_proj` vs `D3-CellReuse`** | **`-4.40 [-7.8, -1.0]`** | `124 / 168`, **`0.0117`** | `-5.20 (0.0409)` | `-3.60 (0.153)` |
| `d6_norm` vs `D3-CellReuse` | `-2.10 [-5.6, +1.4]` | `149 / 170`, `0.263` | `-4.20 (0.110)` | `+0.00 (1.000)` |
| `d6_proj` vs `d6_norm` | `-2.30 [-5.9, +1.4]` | `158 / 181`, `0.232` | `-1.00 (0.764)` | `-3.60 (0.181)` |
| `d6_proj` vs `LAM_Base` | `-1.90 [-5.5, +1.7]` | `157 / 176`, `0.324` | `-2.80 (0.310)` | `-1.00 (0.758)` |
| `d6_norm` vs `LAM_Base` | `+0.40 [-3.2, +3.9]` | `167 / 163`, `0.869` | `-1.80 (0.536)` | `+2.60 (0.347)` |
| `d6_proj` vs `D2 E38-B` | `-2.80 [-6.4, +0.8]` | `154 / 182`, `0.141` | `-5.80 (0.0340)` | `+0.20 (1.000)` |
| `d6_norm` vs `D2 E38-B` | `-0.50 [-4.1, +3.1]` | `170 / 175`, `0.830` | — | — |

---

## 5. Mechanism Analysis & Takeaways

1. **Clear Offline vs. Closed-Loop Divergence**:
   - `d6_proj` behaved exactly as mathematically intended in representation space: `self_r2` jumped `+0.0603` (`0.4390 → 0.4993`), `val_r2`, `Reuse Gain`, and `Donor Shuffle Drop` all rose, and `aniso` fell (`0.2733 → 0.1972`).
   - Yet in MuJoCo closed-loop execution, `d6_proj` underperformed `D3-CellReuse` on Goal Chain (`-4.40 pp, p=0.0117`) and collapsed on Combination BiB (`4.67%` vs `13.33%`, `p=4.2e-5`), while `d6_norm` beat `d6_proj` on both benchmarks (`45.3% vs 43.8%` on Combo; `50.6% vs 48.3%` on Chain). Directional projection against `g_self_pred` therefore provided **no closed-loop benefit** over norm-matched gradient scaling.

2. **Why `g_self_pred` Projection Missed Fine Execution Fidelity**:
   - **Wrong protection target**: `g_self_pred` is computed through `forward_pred` predicting frozen `E0` future dynamics `y_t` on 4×4 coarse patches. Protecting `g_self_pred` aligns `z_op` *more tightly* with `forward_pred`'s coarse transition subspace (`self_r2 ↑`, `soft_r2 ↑`, `eRank_tok` compressed `152.37 → 143.34`), rather than protecting fine geometric/contact cues needed for bowl-in-bowl rim clearance.
   - **Downstream Goal Chain regression signal**: On Goal Chain, `d6_proj`'s representation compression showed up directly in BC validation (`val_cross_mse10 0.01941 → 0.02016`, `Wrong/Cross 1.474× → 1.374×`, `NoDemo/Cross 3.433× → 2.582×`, `sink_mass 0.0028 → 0.0062`), translating into `+102` more `step1_only_timeout` failures (`206 → 308`) and `-4.40 pp` pooled SR (`p=0.0117`).
   - **Both D6 arms sat in the high-Non-BiB / low-BiB basin**: On Combination, `d6_norm` reached `63.14%` on Non-BiB (`+5.14 pp` vs D3, `p=0.0203`; `69.28%` post-grasp cSR), and `d6_proj` reached `60.57%`, while both fell to `3.7%–4.7%` on BiB (close to `D2 E38-B`'s `6.67%`). This matches the Phase 0 finding that Stage-3 `payload vs LAM` gradient dominance (`3.1–3.3×` for payload alone, `5.8×` total) and early-layer parameter opposition (`in_norm.weight=-0.427`, `temporal_pos_emb=-0.237`, `st_layer_0=-0.119`) remain active in both arms.

3. **Implications for Subsequent Work**:
   - Token-level donor-payload projection against `forward_pred` (`g_self_pred`) should be **retired**.
   - If selective behavior reuse is revisited under the same encoder budget, the Phase 0 diagnostics point to two untested levers that directly address the measured bottleneck: (a) mitigating **Stage-3 gradient magnitude imbalance** between Reuse and LAM (`5.82×` active-cell ratio), and/or (b) resolving **early-layer parameter-level opposition** (`in_norm`, `temporal_pos_emb`, `st_layer_0`) where `∇_θ L_reuse_payload` opposes `∇_θ L_LAM` (`cos = -0.12` to `-0.43`).
