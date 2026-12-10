# E44 Experiment Log — Dynamic Boundary Gating and Ordered Operator Slots

- **Start Date**: 2026-12-10
- **Workspace**: `/data2/huangxiangyun/project/icl/exp/e44` (forked from `e42`)
- **Hardware Policy**: GPU 0 (`GPU-e0914423-1b44-589b-fdb3-0360e8f79b43`, RTX A6000 49.1 GB, `--egl-id 0`) + GPU 1 (`GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272`, RTX A6000 49.1 GB, `--egl-id 1`) before 08:00 (+08:00); GPU 0 only at/after 08:00 (+08:00).
- **Protocol**: Unlabeled video pretraining (`Rel-Reuse-v2` init, asymmetric one-way `u_{i<-j}` weighting, `W_max=6, H=5`, 16K steps, `seed=42`, no `L_prefix`, no `w_sym`); downstream unmodified `156.1M X_Res_Vis` trained on 5% `S5` (`369` Combination / `700` Goal Chain), `stride=16`, evaluated via `e30.eval_combination_cl` (`seed_base=2000`) and `e21.eval_closed_loop` (`seed_base=1000`).

---

## 1. Pretraining & Offline Diagnostics (`W_max=6, H=5`, 16K Steps, `seed=42`)

### 1.1 Training Trajectory & Gate Sanity Check
- **Arm A (`e44_bgate_frozen`)**: `10,170,025` traj+gate params, `44m` on GPU 1 (`tau_gate=0.07, lambda_gate=0.20, gate_init_bias=2.0`).
  - Step 4K: `c_mean = 0.240 ± 0.219 [p10=0.00, p90=0.56]` (within `[0.15, 0.95]`, no `tau_gate` adjustment triggered), `jsd=0.772, y=0.180, anc=0.0052`.
  - Step 16K: `fwd=0.1857, stf=0.1535, anc=0.0164, bce=0.407, y=0.283, jsd=0.688, c_mean=0.292 ± 0.235 [p10=0.00, p90=0.62]`.
- **Arm B (`e44_bgate_ordered`)**: `8,827,437` traj+gate+FSQ params, `51m` on GPU 1 (`tau_gate=0.07, lambda_gate=0.20, tail_drop_prob=0.30, FSQ=[8,5,5,5]`).
  - Step 4K: `c_mean = 0.423 ± 0.256 [p10=0.06, p90=0.77]` (within `[0.15, 0.95]`), `jsd=0.164, y=0.386, fsq=236/1000 (ppl=110.4)`.
  - Step 16K: `fwd=0.1979, stf=0.1572, anc=0.0948, bce=0.420, y=0.341, jsd=0.278, c_mean=0.432 ± 0.274 [p10=0.04, p90=0.80], fsq=272/1000 (ppl=112.3)`.

### 1.2 Offline X-Ray, Effective Rank (`eRank`), and Slot Breakdown
(`outputs/audit/e44_bgate_frozen_audit.json`, `outputs/audit/e44_bgate_ordered_audit.json`)

| Arm / Subspace | Pick->A @1 | Trans->B @1 (@5) | Trans A_leak | Place->B @1 | eRank (pooled) | FSQ Unique / PPL |
|---|---:|---:|---:|---:|---:|---:|
| `E42 WholeVid-RelReuse v3` (ref) | 97.2% | 9.8% (33.0%) | 59.8% | 48.4% | 75.90 | — |
| `Arm A (e44_bgate_frozen)` full `z_op` | 97.2% | 4.6% (16.2%) | 70.0% | 42.6% | 62.94 | — |
| `Arm B (e44_bgate_ordered)` full `z_op` | 96.8% | 3.8% (11.0%) | 70.6% | 42.8% | 62.11 | 254/1000 (109.3) |
| — `Arm B Slot 0 (z_core, FSQ)` | 26.2% | 2.8% (18.6%) | 20.8% | 11.8% | 2.54 | 254/1000 (109.3) |
| — `Arm B Slots 1-3 (z_detail)` | 96.8% | 3.8% (11.2%) | 70.6% | 43.2% | 62.10 | — |

### 1.3 Zero-Shot Boundary F1 (`±1` segment tolerance vs. simulator gripper-contact flips)
| Benchmark (`val`, GT boundaries) | Method | `p80` F1 (P / R) | `ep mean+0.5std` F1 | `best` F1 (P / R, pct) | Score Contrast (`at - off`) |
|---|---|---:|---:|---:|---:|
| Combination (`N=670, 1,382`) | Single-video `1 - cos(h_t, h_{t+1})` | 70.02% (78.9 / 63.0) | 77.30% | 77.23% (74.0 / 80.8, p65) | +0.2076 |
| Combination (`N=670, 1,382`) | **Arm A `1 - c_t`** | **78.33%** (91.7 / 68.4) | **86.09%** | **86.92%** (84.7 / 89.2, p65) | **+0.2725** |
| Combination (`N=670, 1,382`) | Arm B `1 - c_t` (Slot-0 retrieval) | 47.87% (52.2 / 44.2) | 59.34% | 62.75% (51.3 / 80.7, p50) | +0.0716 |
| Goal Chain All (`N=1,555, 4,269`) | Single-video `1 - cos(h_t, h_{t+1})` | 78.35% (87.5 / 70.9) | 82.30% | 83.16% (81.2 / 85.2, p70) | +0.1978 |
| Goal Chain All (`N=1,555, 4,269`) | **Arm A `1 - c_t`** | **80.14%** (93.9 / 69.9) | **84.44%** | **86.98%** (85.1 / 88.9, p65) | **+0.2058** |
| Goal Chain All (`N=1,555, 4,269`) | Arm B `1 - c_t` (Slot-0 retrieval) | 54.99% (60.4 / 50.5) | 66.07% | 66.69% (56.2 / 82.0, p50) | +0.0157 |
| Goal Chain 2-Step (`N=720, 2,630`) | Single-video `1 - cos(h_t, h_{t+1})` | 77.74% (87.4 / 70.0) | 80.54% | 82.19% (80.4 / 84.1, p70) | +0.2013 |
| Goal Chain 2-Step (`N=720, 2,630`) | **Arm A `1 - c_t`** | **79.97%** (92.9 / 70.2) | **83.37%** | **85.56%** (84.1 / 87.1, p65) | +0.1955 |
| Goal Chain 2-Step (`N=720, 2,630`) | Arm B `1 - c_t` (Slot-0 retrieval) | 55.09% (61.9 / 49.6) | 66.19% | 66.76% (56.9 / 80.7, p50) | +0.0281 |

**Offline Observations**:
1. In Arm A, cross-demo top-64 retrieval JSD yields higher zero-shot Boundary F1 than single-video cosine distance across every threshold and both benchmarks (`+8.31` to `+9.69 pp` on Combination; `+2.23` to `+3.37 pp` on 2-step Goal Chain).
2. In Arm B, FSQ `[8, 5, 5, 5]` + causal slot mask separates Slot 0 (`eRank=2.54`, `trans_a_leak=20.8%`, `trans_b_at5=18.6%`) from continuous Slots 1–3 (`eRank=62.10`, `Place->B@1=43.2%`), using `254/1000` test codes (`ppl=109.3`). However, routing `p_t` exclusively through quantized Slot 0 lowers inter-segment JSD (`0.688 -> 0.278`) and reduces boundary contrast (`+0.0716 / +0.0281`), resulting in lower Boundary F1 than single-video cosine distance.

---

## 2. Downstream Unified `S5` Policy Training & Closed-Loop Evaluation (`seed=42`)

### 2.1 Downstream Policy Training (`156.1M X_Res_Vis`, 5% `S5`)
- **Arm A (`e44_bgate_frozen`) Combination**: Completed (`20K` steps, `best_val_mse10 = 0.02627 @ 20000`, `grip = 94.88%`).
- **Arm A (`e44_bgate_frozen`) Goal Chain**: Completed (`32,178` steps, `best_val_mse10 = 0.01049 @ 21448`, `grip = 98.05%`).
- **Arm B (`e44_bgate_ordered`) Combination**: Completed (`20K` steps, `best_val_mse10 = 0.02605 @ 20000`, `grip = 94.96%`).
- **Arm B (`e44_bgate_ordered`) Goal Chain**: Completed on GPU 0 (`32,178` steps, `best_val_mse10 = 0.01081 @ 29491`, `grip = 97.96%`).

### 2.2 Closed-Loop Rollouts (Finalized 2026-12-10 08:57; GPU 1 vacated at 07:42)
- **Arm A Combination (`combination_e44_bgate_frozen`)** — COMPLETED:
  - `default = 43.80% (219/500)`, `shifted = 40.00% (200/500)` -> `Def+Shf Mean = 41.90%`, `cf = 0.00%`, `no_demo = 0.00%`, `wp = 529, ng = 48, wb = 4`, `mean_max_w = 0.4441`.
  - Paired McNemar (`N=1,000`): vs E42 `v3 (W6H5)` `-2.70 pp` (`p=0.106`), vs E42 `Rel-Reuse-v2 (16f)` `-2.70 pp` (`p=0.160`), vs E42 `v1 (W4H3)` `-2.10 pp` (`p=0.210`), vs E42 `NoReuse-v2 (W6)` `+2.10 pp` (`p=0.214`).
- **Arm A Goal Chain (`chain_e44_bgate_frozen`)** — COMPLETED (GPU 1 vacated at 07:42, 18 min before 08:00 cutoff):
  - `default = 66.00% (330/500)`, `shifted = 64.20% (321/500)` -> `Def+Shf Mean = 65.10%`, `cf = 64.00%`, `no_demo = 0.00%`, `Step1 Ever = 87.2%`, `s1_timeout = 204`, `mean_max_w = 0.3651`.
  - Paired McNemar (`N=1,000`): vs E42 `v3 (W6H5)` `+2.50 pp` (`p=0.128`), vs E42 `Rel-Reuse-v2 (16f)` `+0.50 pp` (`p=0.801`), vs E42 `v1 (W4H3)` `-5.20 pp` (`p=0.00091`), vs E42 `NoReuse (W4)` `+2.80 pp` (`p=0.103`).
- **Arm B Combination (`combination_e44_bgate_ordered`)** — COMPLETED:
  - `default = 41.20% (206/500)`, `shifted = 39.00% (195/500)` -> `Def+Shf Mean = 40.10%`, `cf = 1.50%`, `no_demo = 0.00%`, `wp = 558, ng = 36, wb = 5`, `mean_max_w = 0.4075`.
  - Paired McNemar (`N=1,000`): vs E42 `v3 (W6H5)` `-4.50 pp` (`p=0.0233`), vs E42 `Rel-Reuse-v2 (16f)` `-4.50 pp` (`p=0.0201`), vs E42 `v1 (W4H3)` `-3.90 pp` (`p=0.0424`), vs E44 Arm A `-1.80 pp` (`p=0.366`).
- **Arm B Goal Chain (`chain_e44_bgate_ordered`)** — COMPLETED on GPU 0 only (`no_demo` skipped per user instruction):
  - `default = 62.40% (312/500)`, `shifted = 61.40% (307/500)` -> `Def+Shf Mean = 61.90%`, `cf = 64.00%`, `Step1 Ever = 84.8%`, `s1_timeout = 203`, `mean_max_w = 0.3786`.
  - Paired McNemar (`N=1,000`): vs E42 `v3 (W6H5)` `-0.70 pp` (`p=0.721`), vs E42 `Rel-Reuse-v2 (16f)` `-2.70 pp` (`p=0.105`), vs E42 `v1 (W4H3)` `-8.40 pp` (`p=8.09e-8`), vs E44 Arm A `-3.20 pp` (`p=0.0497`).

---

## 3. Final Deliverables (Completed 2026-12-10 08:57)
- Summary JSON: `outputs/e44_summary.json`
- Figures: `outputs/figures/fig1_e44_boundary_f1.png`, `outputs/figures/fig2_e44_dual_benchmark_cl.png`
- Reports: `E44_REPORT.md`, `REPORT.md`
