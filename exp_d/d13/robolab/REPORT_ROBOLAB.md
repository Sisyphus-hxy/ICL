# D13-RoboLab — Cross-Embodiment DROID Closed-Loop Simulation Report

> **Seed**: `seed=42` | **Simulator**: NVIDIA RoboLab (Isaac Sim 5.0 / Isaac Lab 2.2.0, Franka + Robotiq 2F-85, 15 Hz jointpos, `WRIST_LEFT`).
> **Protocol**: All 5 Behavior Encoders strictly frozen (zero RoboLab sim data in Encoder pretraining). Identical 38.47M `DroidCompactPolicy` trained on 300 RoboLab scripted multi-layout demos (10 tasks × 30 train / 9 val / 11 unseen `test_prompt`); evaluated across 4,960 total closed-loop Isaac Sim 5.0 trials (992 trials/model) via MsgPack WebSocket Server-Client.

## 1. Five-Model Closed-Loop Comparison

| Model | Default SR (`N=240`) | Shifted SR (`N=240`) | **Pooled Sim SR (`N=480`)** | CF DFR (`N=192`, Orig SR) | NoDemo (`N=160`) | **Real-DROID Prompt (`N=160`)** | Val MSE8 (`W/C`, Sink) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pure DINO 1.25Hz** | 75.42% | 27.50% | **51.46%** | 23.44% (0.52%) | 0.00% | 13.75% | 0.00252 (4.10x, 0.296) |
| **LAM_Base (LIBERO-only)** | 73.75% | **29.17%** | **51.46%** | **26.04%** (0.00%) | 0.00% | 15.00% | 0.00249 (4.10x, 0.385) |
| **D3-CellReuse (LIBERO-only)** | **76.67%** | 25.83% | **51.25%** | 24.48% (0.52%) | 0.00% | 15.62% | 0.00255 (3.52x, 0.462) |
| **D13-LAM (LIBERO+DROID30K)** | 75.83% | 24.17% | **50.00%** | 21.88% (1.04%) | 0.00% | 14.37% | 0.00254 (3.34x, 0.692) |
| **D13-Reuse (LIBERO+DROID30K)** | 65.42% | 21.25% | **43.33%** | 20.31% (4.17%) | 0.00% | **18.75%** | 0.00257 (1.94x, 0.306) |

## 2. Paired Scaling & Interaction (`Scaling_LAM`, `Scaling_Reuse`, `Interaction`)

| Protocol / Regime | `N` | `Scaling_LAM` (`D13-LAM − LAM_Base`) | `Scaling_Reuse` (`D13-Reuse − D3`) | **`Interaction` (`Reuse − LAM`)** |
|---|---:|---|---|---|
| **Sim Prompt Pooled (`Default + Shifted`)** | 480 | `-1.46 pp` (`[-5.00, +1.88]`, p=`0.4828`) | **`-7.92 pp`** (`[-11.46, -4.38]`, p=`3.2e-5`) | **`-6.46 pp`** (`[-11.46, -1.46]`, perm p=`0.0124`) |
| `Default` (Canonical layout) | 240 | `+2.08 pp` (`[-3.33, +7.50]`, p=`0.5601`) | **`-11.25 pp`** (`[-17.08, -5.83]`, p=`0.0002`) | **`-13.33 pp`** (`[-21.67, -5.00]`, perm p=`0.0019`) |
| `Shifted` (`±6cm, ±30°` OOD layout) | 240 | **`-5.00 pp`** (`[-9.17, -0.83]`, p=`0.0290`) | `-4.58 pp` (`[-9.17, 0.00]`, p=`0.0708`) | `+0.42 pp` (`[-5.00, +5.83]`, perm p=`1.0000`) |
| `Counterfactual` (Same-scene DFR) | 192 | `-4.17 pp` (`[-9.37, +0.52]`, p=`0.1516`) | `-4.17 pp` (`[-9.90, +1.56]`, p=`0.2005`) | `+0.00 pp` (`[-7.81, +7.81]`, perm p=`1.0000`) |
| **`Real-DROID Video Prompt` (Real→Sim)** | 160 | `-0.63 pp` (`[-5.00, +3.75]`, p=`1.0000`) | `+3.12 pp` (`[-2.50, +8.75]`, p=`0.3833`) | **`+3.75 pp`** (`[-3.75, +11.88]`, perm p=`0.4330`) |

> Note on `real_demo`: `D13-Reuse` (`18.75%`) ranks #1 across all 5 models (`+5.00 pp` vs `Pure DINO 13.75%`, McNemar p=`0.0963`; `+4.38 pp` vs `D13-LAM 14.37%`, p=`0.1892`; `+3.12 pp` vs `D3-CellReuse 15.62%`, p=`0.3833`), showing a positive directional trend on cross-domain real-to-sim prompting that is **not yet statistically significant at `N=160`**.

## 3. Root-Cause Diagnosis: Why `D3-CellReuse` Ranks #1 on Default While `D13-Reuse` Drops `-7.92 pp` on Sim Prompts

1. **CellReuse itself is NOT weak on RoboLab-DROID**: LIBERO-only **`D3-CellReuse` achieves the highest `Default SR` (`76.67%`)** and matches `LAM_Base` / `Pure DINO` on `Pooled Sim SR` (`51.25%` vs `51.46%`, p=`1.0`) and `CF DFR` (`24.48%` vs `26.04%`).
2. **D13 79K Multi-Source Rank Collapse in `D13-Reuse`**:
   - Frozen chunk geometry on RoboLab shows that 5× longer multi-source Reuse pretraining (79,273 steps vs D3's 16K) compressed `D13-Reuse` dramatically:
     - `D3-CellReuse` (16K): `mean_norm = 17.41`, `step_delta / norm = 0.423`, **`mean_pool eRank = 32.8`**, Val `W/C = 3.52x`.
     - `D13-LAM` (79K): `mean_norm = 20.03`, `step_delta / norm = 0.697`, `mean_pool eRank = 8.2`, Val `W/C = 3.34x`.
     - `D13-Reuse` (79K): **`mean_norm = 12.31`**, **`step_delta / norm = 0.912`**, **`mean_pool eRank = 5.1`** (6.4× lower rank than D3!), Val **`W/C = 1.94x`** (lowest of all 5 models).
   - On `Default`, 76% of `D13-Reuse`'s gap vs `D13-LAM` concentrates on just two fine-grained static-object/container discrimination tasks: `FruitsOnionTask` (`41.67%` vs `95.83%`) and `SmallerObjectButterInBinTask` (`0.00%` vs `25.00%`).
3. **Why `Pure DINO` Ties for #1 on Sim Prompts (`51.46%`) Yet Ranks Last on `real_demo` (`13.75%`)**:
   - Unlike LIBERO Combination (Unseen-10 compositional generalization, where `D3-CellReuse` beats `Pure DINO` by `+8.30 pp`), RoboLab Sim Eval tests the **same 10 seen tasks** on identical Isaac Sim backgrounds, where raw DINOv2 static appearance suffices to identify the task.
   - Once the prompt switches to **real-world DROID 1.0.1 kitchen videos (`real_demo`)** with completely different backgrounds and lighting, `Pure DINO` drops to last place (`13.75%`), while the two foreground-gated Reuse models take **#1 (`D13-Reuse 18.75%`)** and **#2 (`D3-CellReuse 15.62%`)**.

## 4. Joint Verdict Across LIBERO + RoboLab-DROID

- **Sim-Prompt Transfer (Both LIBERO & RoboLab-DROID)**: Directly co-training the fixed 42.57M encoder on LIBERO + DROID 30K for 79K steps causes **statistically significant negative transfer on both domains** — on LIBERO Combination (`LAM -4.90 pp`, `Reuse -4.70 pp`) and on RoboLab-DROID Sim Pooled (`LAM -1.46 pp` n.s., `Reuse -7.92 pp` p=`3.2e-5`; `Shifted`: `LAM -5.00 pp` p=`0.029`, `Reuse -4.58 pp` p=`0.071`; `CF DFR`: both `-4.17 pp`).
- **Real-to-Sim Prompt Transfer (`real_demo`)**: `D13-Reuse` is the **only** encoder showing positive scaling from DROID 30K (`+3.12 pp` over `D3`, `+5.00 pp` over `Pure DINO`, `Interaction = +3.75 pp`), though underpowered at `N=160` (`p=0.096–0.433`).
- **Actionable Next Step Before Further Data Scaling**: Do NOT scale unlabeled video further with the unmodified 42.57M architecture and 5× unregularized Reuse schedule; first resolve the **multi-source effective-rank collapse (`eRank 32.8 → 5.1`)** (e.g., variance/covariance regularization, higher `bg_floor` or capacity scaling, and controlled multi-source exposure schedule).

## 5. Artifacts

- Summary JSON: `exp_d/d13/robolab/outputs/robolab_summary.json`
- Tables: `exp_d/d13/robolab/outputs/tables/table_robolab_{5model_main,paired_scaling_interaction,per_task}.csv`
- Figure: `exp_d/d13/robolab/outputs/figures/fig_robolab_5model_scaling_interaction.png`
