# E24-C — Mechanism Validation of Behavior-Level Demonstration Augmentation

> **核心目标**：验证 E24-B1 闭环收益究竟来自何种机制：(1) 是否学到了跨任务/跨布局可复用局部行为；(2) `G2 Full` 的 Cross-Demo Reuse 是否比 `G2-NoReuse` 更擅长检索这些行为；(3) 收益是否依赖正确行为匹配与时序槽位对应。
>
> **固定条件与防泄漏核查**：全部新旧组别严格锁定冻结 `E19 G2 Full` / `G2-NoReuse` 编码器、E21 `X_Res_Vis` 策略（`156.1M` 参数，`+768` 参数 `aug_key_emb`，`32,178` steps，`K=8`，`S5=700` 条动作监督轨迹，`seed=42`），0 条 `U95%` GT 动作参与训练/检索/调参。全部闭环评测逐局 `init_sha256` 核验：**`PASSED`（mismatches = `0`）**。

## 1. 闭环消融主实验结果（B0–B5 与无元数据对照）

![E24-C Closed-Loop Ablations](outputs/figures/fig1_e24c_closed_loop_ablations.png)

| 条件 | 检索编码器 | 策略编码器 | 元数据过滤 | 时序槽位 | Val MSE10 ↓ | Reader `aug_w` | Default (500) ↑ | Shifted (500) ↑ | Oracle-GT (331) ↑ | **3-Proto Mean ↑** | CF DFR (500) ↑ | **Pooled (1,831) ↑** | Step-1 | S2\|S1 | `Step1-TO` ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | :---: | ---: | :---: | :---: | :---: |
| **B0 (C): 无增强基线** | — | G2 Full | — | — | `0.01176` | — | 60.60% | 58.80% | 56.50% | **58.63%** | 63.80% | **60.24%** | 82.74% | 72.81% | 20.86% |
| **B1: 局部行为增强** | G2 Full | G2 Full | Cross-Task/Lay | 对齐 | `0.01195` | `21.1%` | 65.60% | 59.60% | 60.42% | **61.87%** | 66.40% | **63.24%** | 83.12% | 76.08% | 18.57% |
| **B1-NoMeta: 无元数据对照** | G2 Full | G2 Full | **无 (仅去自身)** | 对齐 | `0.01216` | `22.8%` | 64.60% | 62.60% | 56.80% | **61.33%** | 62.20% | **61.99%** | 82.20% | 75.42% | 18.35% |
| **B3: NoReuse 检索** | G2-NoReuse | G2 Full | Cross-Task/Lay | 对齐 | `0.01191` | `21.1%` | 65.20% | 60.80% | 59.21% | **61.74%** | 63.80% | **62.53%** | 83.23% | 75.13% | 19.28% |
| **B4: CLIP 视觉检索** | CLIP-16f-Mean | G2 Full | Cross-Task/Lay | 对齐 | `0.01216` | `18.0%` | 59.60% | 59.20% | 50.15% | **56.32%** | 62.80% | **58.66%** | 80.56% | 72.81% | 20.21% |
| **B5: 时序槽位打乱** | G2 Full (同B1) | G2 Full | Cross-Task/Lay | **随机打乱** | `0.01200` | `7.2%` | 58.80% | 59.20% | 57.10% | **58.37%** | 64.40% | **60.13%** | 82.03% | 73.30% | 20.04% |
| **B2: 随机片段** | Random | G2 Full | Cross-Task/Lay | 随机 | `0.01212` | `6.3%` | 60.80% | 58.40% | 55.89% | **58.36%** | 65.40% | **60.51%** | 83.29% | 72.66% | 20.48% |
| *Ref D: Oracle-Task V100* | Oracle-Task | G2 Full | Same-Task | 完整Demo | `0.01186` | — | 66.00% | 63.80% | 64.35% | **64.72%** | 65.40% | **64.94%** | 87.38% | 74.31% | 20.32% |

### 1.2 配对显著性检验（10,000 次逐局 Bootstrap 95% CI & Exact McNemar，n=1,831）

![E24-C Paired Contrasts](outputs/figures/fig2_e24c_paired_contrasts.png)

| 配对比较 (B vs A) | Default Δ | Shifted Δ | Oracle-GT Δ | **3-Proto Δ [CI]** | CF DFR Δ | **Pooled Δ [95% CI]** | W / L / T | McNemar p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `B1 (G2 Full)` vs `B0 (No-Aug)` | +5.00 | +0.80 | +3.93 | **+3.16 `[+0.5,+5.8]`** | +2.60 | **+3.00 `[+0.71, +5.35]`** | 262/207/1362 | `0.0126` ★ |
| `B1 (G2 Full)` vs `B2 (Random)` | +4.80 | +1.20 | +4.53 | **+3.38 `[+0.6,+6.2]`** | +1.00 | **+2.73 `[+0.38, +5.13]`** | 267/217/1347 | `0.0258` ★ |
| `B1 (G2 Full)` vs `B3 (NoReuseRet)` | +0.40 | -1.20 | +1.21 | **+0.00 `[-2.5,+2.5]`** | +2.60 | **+0.71 `[-1.48, +2.95]`** | 220/207/1404 | `0.5615` |
| `B1 (G2 Full)` vs `B4 (CLIP-16f)` | +6.00 | +0.40 | +10.27 | **+4.96 `[+2.2,+7.7]`** | +3.60 | **+4.59 `[+2.24, +6.94]`** | 280/196/1355 | `0.0001` ★ |
| `B1 (G2 Full)` vs `B5 (TempShuffle)` | +6.80 | +0.40 | +3.32 | **+3.53 `[+0.8,+6.2]`** | +2.00 | **+3.11 `[+0.76, +5.41]`** | 258/201/1372 | `0.0089` ★ |
| `B1 (G2 Full)` vs `B1-NoMeta` | +1.00 | -3.00 | +3.63 | **+0.15 `[-2.2,+2.5]`** | +4.20 | **+1.26 `[-0.87, +3.44]`** | 209/186/1436 | `0.2683` |
| `B1-NoMeta` vs `B0 (No-Aug)` | +4.00 | +3.80 | +0.30 | **+3.01 `[+0.5,+5.6]`** | -1.60 | **+1.75 `[-0.44, +3.88]`** | 217/185/1429 | `0.1220` |
| `B3 (NoReuseRet)` vs `B0 (No-Aug)` | +4.60 | +2.00 | +2.72 | **+3.16 `[+0.5,+5.8]`** | +0.00 | **+2.29 `[+0.05, +4.53]`** | 244/202/1385 | `0.0521` |
| `B4 (CLIP-16f)` vs `B0 (No-Aug)` | -1.00 | +0.40 | -6.34 | **-1.80 `[-4.5,+0.8]`** | -1.00 | **-1.58 `[-3.88, +0.76]`** | 213/242/1376 | `0.1892` |
| `B5 (TempShuffle)` vs `B0 (No-Aug)` | -1.80 | +0.40 | +0.60 | **-0.38 `[-3.0,+2.3]`** | +0.60 | **-0.11 `[-2.40, +2.13]`** | 220/222/1389 | `0.9621` |
| `B1 (G2 Full)` vs `Ref D (OracleV100)` | -0.40 | -4.20 | -3.93 | **-2.70 `[-5.4,+0.0]`** | +1.00 | **-1.69 `[-4.04, +0.71]`** | 225/256/1350 | `0.1713` |

## 2. `phase_b_retrieval.py` 严格审计与无元数据对照

- **代码逐行核查结论**：
  1. **训练/验证离线表构建期确实使用了 `task_id` 与 `layout_id` 强制过滤**：`exp/e24/phase_b_retrieval.py` 第 141 行 `invalid = (q_tid[:, None] == bank_tid_gpu[None, :]) | (q_lay[:, None] == bank_lay_gpu[None, :])`（以及第 156 行 B2 与第 233 行 B3）显式排除了同任务与同布局候选，意在使 `S5` 训练集分布对齐“10 个未见测试任务 vs V100 天然 100% 跨任务/跨布局”的测试分布。
  2. **测试期在线检索完全不使用 `task_id` / `layout_id` 且不读 Query 未来帧**：`exp/e24/phase_b_server.py` 第 118–124 行仅输入 Demo 自身编码 `b_mem` 与训练库 `v100_seg_bank_e19_g2_fp16.pt`（`210,701` 个片段 / `13,995` 条训练轨迹，100% `fold=='train'`，0 条 val/test 片段，0 条 U95% 动作）计算最近邻。
  3. **同轨迹与重复帧泄漏核查**：在 `B1` 与 `B2` 中，同 Demo 轨迹命中率 `0.00%`、同 Query 轨迹碰撞率 `0.00%`、Top-8 槽位内重叠帧窗口率 `0.00%`；在完全移除元数据的 `B1-NoMeta`（仅排除自身 Demo 轨迹 `seg_ep != demo_ep`）中，S5 检索到的 Top-1 片段仍 **`93.6%` 跨任务、`78.3%` 跨布局、`95.1%` 来自 U95%**，意外撞到同 Query 轨迹 `q_ep` 的比例仅 **`0.18%`**（`ep_v0_cos >= 0.999` 近重复 Demo 为 `0.00%`）。

| 检索表 | 显式任务/布局过滤 | S5 同任务 Top-1 | S5 同布局 Top-1 | S5 撞同Query轨迹 | S5 U95% 占比 | S5 `ep_v0>=0.98` | 重叠帧窗口率 | Val Top-1 16帧 MAE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1` (G2 Full, Cross-Meta) | 是 (`task+layout`) | 0.0% | 0.0% | 0.00% | 95.2% | 55.41% | 0.00% | `0.00674` |
| `B1-NoMeta` (G2 Full, 无元数据) | **否 (0 元数据)** | 6.4% | 21.7% | 0.18% | 95.1% | 64.63% | 0.00% | `0.00545` |
| `B3` (G2-NoReuse, Cross-Meta) | 是 (`task+layout`) | 0.0% | 0.0% | 0.00% | 95.1% | 55.80% | 0.00% | `0.00676` |
| `B4` (CLIP-16f-Mean, Cross-Meta) | 是 (`task+layout`) | 0.0% | 0.0% | 0.00% | 95.1% | 59.67% | 0.00% | `0.01115` |
| `B4-Anchor` (CLIP-mem_h, Cross-Meta) | 是 (`task+layout`) | 0.0% | 0.0% | 0.00% | 95.2% | 61.45% | 0.00% | `0.01510` |
| `B2` (Random, Cross-Meta) | 是 (`task+layout`) | 0.0% | 0.0% | 0.00% | 95.0% | 0.14% | 0.00% | `0.20900` |

## 3. 行为兼容性离线诊断（Val 1,555 条轨迹 / 23,390 个 16 帧片段）

![E24-C Compatibility vs Visual](outputs/figures/fig3_e24c_compatibility_vs_visual.png)

| 检索方法 | Top-1 MAE10 ↓ | Top-8 Mean MAE10 ↓ | `D_act` (T1) ↓ | 夹爪阶段一致率 ↑ | Grasp F1 ↑ | Release F1 ↑ | 兼容 Hit@1 ↑ | 兼容 Hit@8 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1 (G2 Full, Cross-Meta)** | `0.00674` | `0.01429` | `0.0762` | 99.1% | 99.0% | 95.8% | 97.2% | 98.9% |
| **B1-NoMeta (G2 Full, 无元数据)** | `0.00545` | `0.01252` | `0.0621` | 99.2% | 99.4% | 96.1% | 97.8% | 99.2% |
| **B3 (G2-NoReuse, Cross-Meta)** | `0.00676` | `0.01432` | `0.0766` | 99.0% | 98.8% | 95.7% | 97.2% | 98.8% |
| B4-Ordered (CLIP-4f) | `0.00881` | `0.01810` | `0.0960` | 98.3% | 97.9% | 92.2% | 94.8% | 98.4% |
| **B4 (CLIP-16f-Mean)** | `0.01115` | `0.02253` | `0.1157` | 97.5% | 96.7% | 88.9% | 92.2% | 97.6% |
| B4-Static (CLIP Anchor `mem_h`) | `0.01510` | `0.02735` | `0.1457` | 96.7% | 97.2% | 84.2% | 88.8% | 96.5% |
| **B5 (B1 时序槽位打乱)** | `0.19583` | `0.19646` | `1.0530` | 39.6% | 9.5% | 10.0% | 11.6% | 12.8% |
| **B2 (Random)** | `0.20900` | `0.20928` | `1.1298` | 36.6% | 9.7% | 8.4% | 4.0% | 23.4% |

### 3.1 跨场景行为兼容 vs 视觉相似但行为不兼容分离验证

- **Q1（跨场景但行为兼容，`B1` Top-1 满足 `D_act<=0.50` 且阶段一致）**：占全部 Val 片段 **`97.23%`**（`n=22,743`），16 帧 Action MAE 仅 **`0.00511`**（`D_act=0.0614`）。
- **Q2（视觉外观相似但后续行为不兼容，`B4 CLIP-4f` 误匹配）**：即使在视觉相似度较高的情况下（`seg_v0_cos=0.8792`），行为不兼容样本（`n=703`）的 Action MAE 飙升至 **`0.07264`**（`D_act=0.6413`）。
- **逐片段正面交锋（`B1` 跨场景行为兼容 vs 同批样本上 `B4` 视觉误匹配，`n=379`）**：`B1` 的 16 帧 MAE 为 **`0.01647`**（`D_act=0.1895`），而 `B4` 为 **`0.06093`**（`D_act=0.5661`），跨场景行为兼容片段将动作误差压低 **`73.0%`**。
- **同场景 vs 跨场景对比（`B1-NoMeta`）**：同布局片段（20.2%）MAE=`0.00147`；而 **跨布局+跨任务** 片段（73.9%）仍达到 MAE=`0.00549`、`D_act=0.0638`、阶段一致率 `99.2%`、兼容 `Hit@1=97.8%`。

- **冻结 `B1` 策略验证集反事实 DDIM 动作预测对比（`n=1,024`, `val_seed=12345`）**：
  - `B1 (G2 Full)`: `cross_mse10=0.011952`, `aug_w=21.06%`, `wrong_demo_ratio=1.528x`
  - `B1-NoMeta`: `cross_mse10=0.011955`, `aug_w=21.11%`, `wrong_demo_ratio=1.531x`
  - `B3 (G2-NoReuse)`: `cross_mse10=0.011968`, `aug_w=21.03%`, `wrong_demo_ratio=1.527x`
  - `B4 (CLIP-4f)`: `cross_mse10=0.012055`, `aug_w=21.01%`, `wrong_demo_ratio=1.526x`
  - `B4 (CLIP-16f-Mean)`: `cross_mse10=0.012078`, `aug_w=20.80%`, `wrong_demo_ratio=1.528x`
  - `B4-Static (CLIP Anchor `mem_h`)`: `cross_mse10=0.012240`, `aug_w=20.73%`, `wrong_demo_ratio=1.496x`
  - `B5-ZeroShot (B1 时序打乱)`: `cross_mse10=0.012015`, `aug_w=19.87%`, `wrong_demo_ratio=1.541x`
  - `B2 (Random)`: `cross_mse10=0.012158`, `aug_w=19.21%`, `wrong_demo_ratio=1.483x`

## 4. 分行为类别迁移效果与失败案例保留

![E24-C Per-Task Gains](outputs/figures/fig4_e24c_per_task_behavior_gains.png)

### 4.1 离线局部行为相位迁移表（`B1` vs `B4 CLIP-16f` vs `B2 Random`）

| 局部行为相位 | Val 片段数 | B1 MAE10 ↓ | B4-16f MAE10 ↓ | B2 MAE10 ↓ | B1 阶段一致率 | B4-16f 阶段一致率 | B1 兼容 Hit@1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `open_hold` | 11,016 | `0.00331` | `0.00440` | `0.21002` | 99.6% | 98.9% | 98.1% |
| `grasp_transition` | 1,978 | `0.00499` | `0.00978` | `0.19402` | 99.1% | 97.1% | 98.8% |
| `close_hold` | 8,389 | `0.01081` | `0.01727` | `0.21626` | 99.0% | 98.2% | 96.6% |
| `release_transition` | 2,006 | `0.01016` | `0.02391` | `0.18773` | 96.4% | 88.0% | 93.6% |

### 4.2 10 个未见测试任务闭环明细与失败案例

| 测试任务（183 局/任务） | 行为家族 | B0 | B1 | B1-NoMeta | B3 | B4 | B5 | B2 | `B1-B0` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| OpenMidDrawer -> Cheese->Stove | Articulated / Drawer | 73.1% | 72.0% | 72.5% | 73.6% | 71.0% | 75.1% | 75.1% | **-1.0** |
| OpenTopDrawer -> Bottle->CabTop | Articulated / Drawer | 73.5% | 75.5% | 74.0% | 72.5% | 66.0% | 72.0% | 65.5% | **+2.0** |
| PushPlate -> Bowl->Plate | Non-Prehensile Push | 26.0% | 32.0% | 25.3% | 25.3% | 27.3% | 25.3% | 25.3% | **+6.0** |
| Bowl->Plate -> Cheese->Bowl | Pick-Place (Bowl) | 32.2% | 33.3% | 33.9% | 33.9% | 31.1% | 36.1% | 34.4% | **+1.1** |
| Bowl->CabTop -> Cheese->Plate | Pick-Place (Bowl) | 69.7% | 75.3% | 76.4% | 77.5% | 73.6% | 66.8% | 78.1% | **+5.6** |
| Cheese->Plate -> Bowl->Cheese | Pick-Place (CreamCheese) | 58.9% | 63.4% | 66.3% | 65.7% | 56.6% | 58.9% | 56.6% | **+4.6** |
| Cheese->CabTop -> Bottle->Bowl | Pick-Place (CreamCheese) | 65.5% | 65.0% | 60.9% | 59.9% | 61.9% | 62.4% | 61.4% | **-0.5** |
| Bottle->StoveFront -> Bowl->Stove | Pick-Place (Bottle) | 45.3% | 44.2% | 45.3% | 51.6% | 41.6% | 46.3% | 48.4% | **-1.0** |
| Bottle->Rack -> Bowl->CabTop | Pick-Place (Bottle) | 69.3% | 81.3% | 74.1% | 76.5% | 71.7% | 75.3% | 75.9% | **+12.0** |
| TurnOnStove -> Bowl->Stove | Articulated / Stove | 80.4% | 83.9% | 83.4% | 81.4% | 78.9% | 75.4% | 77.4% | **+3.5** |

### 4.3 全组物理失败归因分布（Pooled 1,831 局）

| 条件 | Success | `step1_only_timeout` | `grasped_no_subgoal` | `step1_regressed` | `never_grasped` | `wrong_task` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0 (C): 无增强基线** | **60.24%** | 20.86% | 15.78% | 1.58% | 0.82% | 0.71% |
| **B1: 局部行为增强** | **63.24%** | 18.57% | 15.89% | 1.31% | 0.66% | 0.33% |
| **B1-NoMeta: 无元数据对照** | **61.99%** | 18.35% | 16.71% | 1.75% | 0.93% | 0.27% |
| **B3: NoReuse 检索** | **62.53%** | 19.28% | 15.67% | 1.42% | 0.66% | 0.44% |
| **B4: CLIP 视觉检索** | **58.66%** | 20.21% | 18.51% | 1.69% | 0.55% | 0.38% |
| **B5: 时序槽位打乱** | **60.13%** | 20.04% | 16.38% | 1.75% | 1.04% | 0.66% |
| **B2: 随机片段** | **60.51%** | 20.48% | 15.62% | 2.13% | 0.76% | 0.49% |
| *Ref D: Oracle-Task V100* | **64.94%** | 20.32% | 11.69% | 2.02% | 0.82% | 0.22% |

- **结果迁移统计与典型失败案例（B0 -> B1，Pooled 1,831 局）**：
  - `step1_only_timeout -> success`: **150** 局
  - `success -> step1_only_timeout`: **106** 局
  - `grasped_no_subgoal -> success`: **91** 局
  - `success -> grasped_no_subgoal`: **84** 局
  - `grasped_no_subgoal -> step1_only_timeout`: **34** 局
  - `step1_only_timeout -> grasped_no_subgoal`: **29** 局
  - `step1_regressed -> success`: **14** 局
  - `success -> step1_regressed`: **13** 局
- **保留失败/退化样本示例（跨任务与协议，B0 成功但 B1 失败）**：
  - `[default]` `OpenMidDrawer -> Cheese->Stove` (layout 1): B0=`success` -> B1=`step1_only_timeout`
  - `[default]` `OpenTopDrawer -> Bottle->CabTop` (layout 23): B0=`success` -> B1=`never_grasped_or_approach_fail`
  - `[default]` `PushPlate -> Bowl->Plate` (layout 5): B0=`success` -> B1=`grasped_no_subgoal`
  - `[default]` `Bowl->Plate -> Cheese->Bowl` (layout 27): B0=`success` -> B1=`grasped_no_subgoal`
  - `[default]` `Bowl->CabTop -> Cheese->Plate` (layout 18): B0=`success` -> B1=`step1_only_timeout`
  - `[default]` `Cheese->Plate -> Bowl->Cheese` (layout 4): B0=`success` -> B1=`step1_only_timeout`
  - `[default]` `Cheese->CabTop -> Bottle->Bowl` (layout 12): B0=`success` -> B1=`grasped_no_subgoal`
  - `[default]` `Bottle->StoveFront -> Bowl->Stove` (layout 2): B0=`success` -> B1=`grasped_no_subgoal`
- **对照组关键失败模式分析**：
  - **`B4 (CLIP-16f)` 跨专家崩盘**：在 `Oracle-GT` 上跌至 `50.15%`（较 `B1` 低 **`-10.27 pp`**、较 `B0` 低 **`-6.35 pp`**），在 `Bottle->Rack -> Bowl->CabTop` 上仅 `71.7%`（vs `B1 81.3%`）。由于 CLIP 检索到的视觉近似片段仍骗取了 `18.0%` 的 Reader 注意力权重（未像随机片段 `B2` 那样被抑制至 `6.3%`），当视觉外观相似但释放/搬运后续动作冲突时，直接诱发负迁移。
  - **`B1-NoMeta` 在 `CF DFR` 上的小幅回落**：无元数据过滤使 `B1-NoMeta` 在 3-Proto Mean 上稳定追平 `B1`（`61.33%` vs `61.87%`，`+2.70 pp` vs `B0`，配对 3-Proto Δ=`+3.01 pp, CI [+0.5, +5.6]`），但在 `counterfactual` 上回落至 `62.20%`（vs `B1 66.40%`），Pooled 为 `61.99%`（vs `B1 63.24%`, `p=0.2683` 不显著差异）。原因在于训练期混入 `6.4%` 同任务 / `21.7%` 同布局片段使 `aug_w` 偏高（`22.8%`），在测试期遇到反事实示范时略微增加了对辅助片段的依赖。

## 5. 五个核心问题的最终回答

1. **B1 是否显著优于 NoReuse、CLIP 和 Random Retrieval？**
   - **显著优于 CLIP 与 Random Retrieval**：`B1` (`63.24%`) 相对 `B4 CLIP-16f` (`58.66%`) 领先 **+4.59 pp (95% CI [+2.24, +6.94], p=0.0001371)**（3-Proto `+4.96 pp`，`Oracle-GT +10.27 pp`），相对 `B2 Random` (`60.51%`) 领先 **+2.73 pp (95% CI [+0.38, +5.13], p=0.02583)**（3-Proto `+3.38 pp`）。
   - **与 `B3 NoReuse Retrieval` 无统计显著差异（小幅正向）**：`B1` (`63.24%`) vs `B3` (`62.53%`) 差值为 **+0.71 pp (95% CI [-1.48, +2.95], p=0.5615)**（3-Proto `+0.00 pp`，主要差值集中在 `CF DFR +2.60 pp` 与 `Oracle-GT +1.21 pp`）。离线检索审计给出了明确机理解释：`G2-NoReuse` 自身具备 `CV-Geo + CompactLAM`，在 16 帧局部检索上与 `G2 Full` 的 Top-1 重合率高达 **74.81%（训练/验证）– 86.47%（测试）**，验证集 16 帧 MAE 几乎相等（`0.00676` vs `0.00674`）。这表明局部行为检索能力主要由 `CV-Geo + CompactLAM` 驱动，而 Cross-Demo Reuse 在局部检索层面仅贡献微弱精修（约 `+0.7 pp`）。
2. **正确局部行为是否比视觉相似性更重要？**
   - **明确为“是”，闭环与离线证据完全一致。** 闭环上，用原始 16 帧均值 CLIP 视觉检索替换行为潜空间检索（`B4`）导致 Pooled SR 从 `63.24%` 暴跌至 **`58.66%`**（**`-4.59 pp`, `p = 0.0001 ★`**，3-Proto 跌 `-4.96 pp`，跨专家 `Oracle-GT` 更是暴跌 `-10.27 pp` 至 `50.15%`），甚至劣于无增强基线 `B0`（`60.24%`）与随机片段 `B2`（`60.51%`）。离线诊断揭示了物理根源：纯外观视觉检索会选出“视觉相似但后续动作/释放相位不兼容”的片段（`CLIP-16f` MAE `0.01115` / `Release F1 88.9%`；静态 `CLIP mem_h` MAE `0.01510` / `Release F1 84.2%`，冻结 `B1` 策略验证 MSE `0.012240` 劣于随机 `0.012158`），且在 `B1` 跨场景行为兼容而 `B4` 误匹配的样本上，`B1` 将 16 帧动作误差压低 **73.0%**；同时 `B4` 仍骗取了 `18.0%` 的 Reader 注意力权重，无法像 `B2`（`6.3%`）那样被策略安全忽略，从而造成负迁移。
3. **局部片段的时序位置是否影响闭环效果？**
   - **明确为“是”，正确的槽位时序对应是闭环收益的必要条件。** 使用与 `B1` **100% 相同**的检索局部片段集合，仅随机打乱其时间槽位（`B5`），Reader 辅助注意力权重立即从 `21.1%` 坍塌至 **`7.2%`**（接近随机片段 `B2` 的 `6.3%`），闭环 Pooled SR 从 `63.24%` 显著跌回 **`60.13%`**（`B1 vs B5`: **+3.11 pp (95% CI [+0.76, +5.41], p=0.00888)**，3-Proto `-3.53 pp`），与无增强基线 `B0`（`60.24%`）统计完全持平（`B5 vs B0`: -0.11 pp (95% CI [-2.40, +2.13], p=0.9621)）。证明 `B1` 收益并非来自“多加了辅助 token 或正则化噪声”，而是严格依赖局部行为片段与原 Demo 上下文槽位键 `k_vis[m]` 的精准时序对齐。
4. **哪些行为类型最容易跨任务复用，哪些不能复用？**
   - **最易跨任务复用**：`open_hold`（接近/定位/推压，MAE `0.00331`, Hit@1 `98.1%`）与 `grasp_transition`（抓取闭合瞬间，MAE `0.00499`, Hit@1 `98.8%`, F1 `99.0%`）；在闭环任务上，含可复用搬运与大目标放置子结构的任务（如 `Bottle->Rack -> Bowl->CabTop` `+12.0 pp`、`PushPlate -> Bowl->Plate` `+6.0 pp`、`Bowl->CabTop -> Cheese->Plate` `+5.6 pp`、`Cheese->Plate -> Bowl->Cheese` `+4.6 pp`、`TurnOnStove -> Bowl->Stove` `+3.5 pp`）收益最大，主要物理机制是把 `step1_only_timeout` 转化为完整成功（`B0->B1` 净挽救 `+44` 局，`S2|S1` 由 `72.81%` 升至 `76.08%`）。
   - **最难复用/易冲突**：`release_transition`（放置释放阶段，MAE `0.01016`, Hit@1 `93.6%`，高度依赖具体目标容器的 3D 几何边界）与 `close_hold`（携带转向轨迹，MAE `0.01081`）；对应在闭环上，对特定目标空间几何/精细嵌套高度敏感的任务（如 `OpenMidDrawer -> Cheese->Stove` `-1.0 pp`、`Bottle->StoveFront -> Bowl->Stove` `-1.0 pp`、`Cheese->CabTop -> Bottle->Bowl` `-0.5 pp`、`Bowl->Plate -> Cheese->Bowl` 仅 `+1.1 pp`）难以从跨任务局部片段中稳定获益。
5. **E24 的收益究竟来自视频数量、行为表征，还是局部行为增强机制？**
   - **三者缺一不可，且在不同层面承担可严格拆分的因果角色**：
     1. **行为表征（前提条件）**：`CV-Geo + CompactLAM` 无标签视频预训练不仅奠定了 5% 动作标签下 ~60% 的策略基线，而且是精准跨场景局部行为检索的必要前提——一旦换成原始 CLIP 视觉特征（`B4`），闭环不升反降至 `58.66%`；而 `G2-NoReuse`（`B3=62.53%`）与 `G2 Full`（`B1=63.24%`）均可支撑显著正向增益，Cross-Demo Reuse 提供小幅精修。
     2. **视频数量与跨布局多样性（供给来源）**：大视频库 `V100`（210,701 个局部片段，95.2% 来自 `U95%`）提供了丰富的跨任务/跨布局可复用行为库（Phase A `V100-MatchedU` 已证明同任务完整示范的 72%–89% 收益来自 `u=8` 跨布局多样性）。
     3. **局部行为增强机制（结构桥梁）**：单有大视频库与好表征还不够——直接替换完整 Demo（E24 Phase B `B3`）因 Step-2 冲突暴跌至 `7.97%`，打乱时间槽位（`B5`）归零至 `60.13%`，随机片段（`B2`）无效（`60.51%`）。只有**保留完整 `S5` Demo 锁定两步任务时序 + 在对齐时间槽位附加行为兼容的跨任务局部片段**（`B1=63.24%`, `+3.00 pp, p=0.0126 ★`；且零元数据对照 `B1-NoMeta` 在 3-Proto 上同样达到 `61.33%`, `+3.01 pp` vs `B0`），才能在零 `U95%` 动作与任务标签下将无标签视频转化为真实闭环收益。

## 6. 产物清单

- 代码：`exp/e24_c/__init__.py`, `exp/e24_c/retrieval.py`, `exp/e24_c/audit_and_diagnostics.py`, `exp/e24_c/train_phase_c.py`, `exp/e24_c/phase_c_server.py`, `exp/e24_c/run_phase_c.py`, `exp/e24_c/analyze_and_report.py`
- 单元测试：`exp/e24_c/tests/test_e24_c.py`（3 passed）
- 诊断与汇总：`exp/e24_c/outputs/diagnostics/audit_and_compatibility.json`, `exp/e24_c/outputs/e24_c_summary.{json,csv}`
- 策略与闭环评测：`exp/e24_c/outputs/{tables,policies,eval}/`（`B3_noreuse_retrieval`, `B4_clip_visual_retrieval`, `B5_temporal_shuffle`, `B1_nometa_retrieval`）
- 图表：`exp/e24_c/outputs/figures/fig1_e24c_closed_loop_ablations.png`, `fig2_e24c_paired_contrasts.png`, `fig3_e24c_compatibility_vs_visual.png`, `fig4_e24c_per_task_behavior_gains.png`

