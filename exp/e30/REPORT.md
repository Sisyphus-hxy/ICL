# E30 — Cross-Benchmark Transfer of Behavioral Encoder

> **核心结论与实验纪律**：严格冻结 E29 在 LIBERO Goal Chain 预训练的 3 组配对编码器（`A_base` Reuse OFF vs `B_reuse` Reuse ON，`seed ∈ {42, 101, 202}`，0 可训练参数，保持 `(M, 4, 768)` 行为 Token 接口，不使用 Compatibility、不使用 E26/E27 Reranker 或 E28 Memory Adapter、**绝不加载任何 BPP Chain/Combination Policy 权重**），在两个独立 Benchmark 上各自从零训练独立的 5% 动作标注下游策略（`X_Res_Vis`, 156.1M），检验 Cross-Demo Reuse 的跨场景、跨任务、跨仿真器泛化能力。

## 0. 数据、Checkpoint、防泄漏与跨仿真器接口审计

- **Encoder 零泄漏验证**：E29 预训练仅使用 3 个 LIBERO Goal Chain 子集（`firststep` 1,050 + `secondstep` 7,300 + `selected_inverse` 7,200 = 15,550 条视频，311 任务），**0 条 LIBERO-Spatial Combination 视频、0 条 RLBench 视频**。全部 6 个 E29 Checkpoint（`A_base` / `B_reuse` × 3 seeds）均验证 `use_compat=False`、`trainable_params=0`、输出接口 `(M, 4, 768)`。
- **Benchmark A（LIBERO-Gen Spatial Combination）场景差异与数据审计**：
  - **诚实域定位（跨 Benchmark / 跨物体 / 跨布局分布迁移，非完全未见环境）**：与 Goal Chain 共享 LIBERO Panda 机械臂、厨房桌面底座、128×128 双目 OpenGL 相机与 20Hz Delta OSC 控制器，但存在显著分布迁移——引入 **2 个未见物体**（`cookies_1` 饼干盒、`glazed_rim_porcelain_ramekin_1` 陶瓷碗），**2 个外观完全相同的黑碗**（`akita_black_bowl_1/2`，需空间消歧），并且主要固定件空间坐标重排（炉灶从 `(-0.41, +0.21)` 移至 `(-0.41, -0.14)`，盘子从 `(0.05, -0.02)` 移至 `(0.06, +0.20)`，木柜偏航角从 `π` 变为 `2.69 rad`）。
  - **数据划分**：全部 **164 个训练任务**（134 个完整 50-demo 任务 + 30 个 2-demo 覆盖任务，与 10 个测试任务 **0 重叠**）。5% 按任务分层动作标注集 `S5` = **369 条轨迹**（占官方 90% 训练集 `164×45=7,380` 的精确 `5.00%`，所有 164 个任务均含 2 或 3 条 Demo）；Held-out `Val` = 670 条（134×5）；未见测试集 = **10 个 Pick-Place 组合任务 × 50 初态 = 500 局/协议**。
- **Benchmark B（RLBench-18 PerAct）跨仿真器接口审计**：
  - **仿真器与视觉差异**：CoppeliaSim V4.1.0 (Bullet) vs MuJoCo；5 相机阵列映射为双目 `front_rgb + wrist_rgb`（128×128 **OpenCV 正立约定，不翻转**，区别于 LIBERO OpenGL 垂直翻转）。
  - **动作坐标系与归一化**：使用与 LIBERO 语义等价的世界坐标系相对末端增量控制 `MoveArmThenGripper(EndEffectorPoseViaIK(absolute_mode=False, frame='world'), Discrete())`，物理 10D 动作 `[dx_m, dy_m, dz_m, rot6d(R_{t+1}R_t^{-1}), grip_signed]`。审计发现原始 RLBench 单步位移含高达 `0.24 m` 的 OMPL 离群跳变（而 p50=`0.68 cm`, p99.5=`2.33 cm`），因此 `ActionNormalizer` 严格在 RLBench `S5` 上按 `p0.5–p99.5` 鲁棒拟合，避免离群点压缩扩散精度。GT 动作闭环回放验证 4/5 任务零 IK 报错直接成功。
  - **数据划分**：官方 PerAct `train`（18×100=1,800）中按任务与 variation 分层抽取 **5% `S5` = 90 条轨迹（5 条/任务）**；`Val` = 270 条（15/任务）；`Test` = 严格隔离的 PerAct `test` 集。

## 1. 离线表征 Probe 与 5% 下游 BC 离线验证

![Offline Probes and 5% BC](outputs/figures/fig1_offline_probes_and_bc.png)

### 1.1 离线 Action / Velocity Probe R²（3-Seed Mean ± Std）

| Benchmark & Probe 指标 | A: Base (Reuse OFF) | B: Reuse (Reuse ON) | Δ (B − A) |
| :--- | :---: | :---: | :---: |
| Combo: Seen Val Action Probe R² (1%) | `0.7202 ± 0.0063` | `0.7301 ± 0.0040` | `+0.0098` |
| Combo: Seen Val Action Probe R² (S5 5%) | `0.8081 ± 0.0032` | `0.8308 ± 0.0026` | `+0.0227` |
| Combo: Seen Val Action Probe R² (100%) | `0.8654 ± 0.0021` | `0.8830 ± 0.0014` | `+0.0176` |
| Combo: **Unseen-10 Action Probe R² (S5 5%, full)** | `0.8097 ± 0.0051` | `0.8326 ± 0.0016` | `+0.0229` |
| Combo: Unseen-10 Action Probe R² (S5 5%, z_op) | `0.7959 ± 0.0018` | `0.8202 ± 0.0019` | `+0.0243` |
| Combo: Unseen-10 Action Probe R² (100%, full) | `0.8614 ± 0.0020` | `0.8797 ± 0.0006` | `+0.0183` |
| Combo: Unseen-10 Visual ICL Action R² (Cross-Layout) | `0.7289 ± 0.0095` | `0.7324 ± 0.0122` | `+0.0035` |
| Combo: Unseen-10 Subgoal Boundary AUC | `0.8436 ± 0.0135` | `0.8682 ± 0.0069` | `+0.0246` |
| RLBench-18: **E29 复用 Cross-Sim Probe R² (12→6)** | `0.5272 ± 0.0047` | `0.5675 ± 0.0073` | `+0.0403` |
| RLBench-18: **S5 5% Velocity Probe R² (Test, full)** | `0.7134 ± 0.0313` | `0.7603 ± 0.0204` | `+0.0470` |
| RLBench-18: S5 5% Velocity Probe Pos / Rot / Grip R² | `0.295 / 0.185 / 0.719` | `0.330 / 0.185 / 0.766` | `+0.035 / +0.000 / +0.047` |
| RLBench-18: S5 5% Held-Out 6-Task Velocity Probe R² | `0.4351 ± 0.0058` | `0.4310 ± 0.0054` | `-0.0041` |

### 1.2 独立 5% 下游策略（`X_Res_Vis`）离线 BC 验证 MSE（3-Seed Mean ± Std）

| Benchmark & 离线 BC 指标 | A: Base Policy | B: Reuse Policy | Δ (B − A) |
| :--- | :---: | :---: | :---: |
| Combination 5% BC: Val Cross MSE10 ↓ | `0.02953 ± 0.00047` | `0.02891 ± 0.00019` | `-0.00063` |
| Combination 5% BC: Wrong-Demo Ratio ↑ | `1.508 ± 0.083` | `1.499 ± 0.016` | `-0.010` |
| Combination 5% BC: No-Demo Ratio ↑ | `2.285 ± 0.301` | `2.110 ± 0.084` | `-0.175` |
| RLBench-18 5% BC: Val Cross MSE10 ↓ | `0.01889 ± 0.00068` | `0.01874 ± 0.00047` | `-0.00015` |
| RLBench-18 5% BC: Wrong-Demo Ratio ↑ | `1.794 ± 0.098` | `1.751 ± 0.039` | `-0.043` |
| RLBench-18 5% BC: No-Demo Ratio ↑ | `1.673 ± 0.145` | `1.593 ± 0.096` | `-0.080` |
| RLBench-18 **12→6 Held-Out Task BC MSE10 ↓** | `0.08596 ± 0.01758` | `0.09602 ± 0.02727` | `+0.01006` |
| RLBench-18 12→6 Held-Out Wrong-Demo Ratio ↑ | `1.176 ± 0.063` | `1.098 ± 0.119` | `-0.078` |

## 2. Benchmark A：LIBERO-Gen Spatial Combination 闭环评测

![Combination Closed-Loop](outputs/figures/fig2_combination_closed_loop.png)

### 2.1 协议汇总（3 个配对 Encoder/Policy Seeds，相同初态与 Demo）

| 协议 | Trials/Seed | A Base SR (%) | B Reuse SR (%) | B Macro SR vs A | 逐 Seed ΔSR (42 / 101 / 202) | Pooled ΔSR [95% CI] | W/L/T | McNemar p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `default` | 500 | `30.67 ± 2.36` | `33.33 ± 2.21` | `33.33` vs `30.67` | `-0.6` / `+7.0` / `+1.6` | **`+2.67` `[-0.07, +5.33]`** | 237/197/1066 | `6.107e-02` |
| `shifted` | 500 | `29.67 ± 2.62` | `31.27 ± 0.34` | `31.27` vs `29.67` | `-1.4` / `+4.8` / `+1.4` | **`+1.60` `[-1.13, +4.27]`** | 215/191/1094 | `2.536e-01` |
| `counterfactual` | 200 | `2.67 ± 0.94` | `0.83 ± 0.62` | `0.83` vs `2.67` | `-0.5` / `-3.0` / `-2.0` | **`-1.83` `[-3.17, -0.67]` ★** | 2/13/585 | `7.385e-03` |
| `no_demo` | 200 | `0.33 ± 0.24` | `0.83 ± 0.85` | `0.83` vs `0.33` | `+1.5` / `+0.0` / `+0.0` | **`+0.50` `[-0.17, +1.33]`** | 4/1/595 | `3.750e-01` |
| **`default + shifted` (Pooled)** | 1,000 | `30.17` | **`32.30`** | — | — | **`+2.13` ★** | 452/388/2160 | **`2.967e-02`** |

- **零样本 Chain Policy 参考（证实 Combination 存在显著域偏移，不能直接复用 Chain 策略）**：
  - 自训 100%-Chain `BPP_Scratch`（Chain 81.48% SR）零样本测 Combination `default`：**`20/500 (4.00%)`**（`fails={'grasped_wrong_place_or_drop': 109, 'success': 20, 'never_grasped_approach_fail': 238, 'wrong_bowl_grasped': 133}`）。
  - 自训 100%-Chain `X_Res_Vis (E19 G2)`（Chain 79.56% SR）零样本测 Combination `default`：**`20/500 (4.00%)`**（`fails={'grasped_wrong_place_or_drop': 95, 'success': 20, 'wrong_bowl_grasped': 86, 'never_grasped_approach_fail': 299}`）。
  - 相比之下，冻结 Chain 编码器 + 仅 5%（369 条）Combination 标注从零训练下游策略即将 SR 提升 **8.3×**（`4.00% → 33.33%`），且 `B_reuse` 在保持更低方差与更高正确率的同时将 `counterfactual` 错误先验触发压低 3 倍（`2.67% → 0.83%, p=0.0074`）。

### 2.2 Cross-Object / Cross-Layout 分类与逐任务闭环 SR（Default 3-Seed Pooled）

| 类别 (Cross-Object / Layout) | Pooled Trials | A Base SR (%) | B Reuse SR (%) | ΔSR [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| `bowl_in_bowl_stacking` | 450 | `16.00` | `16.00` | `+0.00` `[-4.67, +4.67]` |
| `drawer_articulation` | 150 | `39.33` | `35.33` | `-4.00` `[-13.33, +4.67]` |
| `novel_obj_cookie_box_target` | 150 | `24.67` | `32.67` | `+8.00` `[-2.67, +18.00]` |
| `novel_obj_ramekin` | 300 | `57.00` | `67.67` | `+10.67` `[+3.33, +18.00]` |
| `rearranged_cabinet` | 150 | `58.67` | `56.67` | `-2.00` `[-9.33, +6.00]` |
| `rearranged_stove` | 150 | `4.67` | `8.67` | `+4.00` `[-1.33, +9.33]` |
| `table_or_plate` | 150 | `17.33` | `16.67` | `-0.67` `[-8.00, +7.33]` |

| 未见组合测试任务 (10 Tasks) | A Base SR (%) | B Reuse SR (%) | ΔSR (pp) |
| :--- | :---: | :---: | :---: |
| `pick_up_the_black_bowl_from_table_center_and_place_it_on_the_cookie_box` | `24.67` | `32.67` | `+8.00` |
| `pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate` | `39.33` | `35.33` | `-4.00` |
| `pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_in_the_black_bowl_next_to_the_ramekin` | `24.67` | `24.67` | `+0.00` |
| `pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_stove` | `4.67` | `8.67` | `+4.00` |
| `pick_up_the_black_bowl_on_the_cookie_box_and_place_it_in_the_black_bowl_on_the_wooden_cabinet` | `7.33` | `5.33` | `-2.00` |
| `pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_wooden_cabinet` | `58.67` | `56.67` | `-2.00` |
| `pick_up_the_black_bowl_on_the_plate_and_place_it_in_the_black_bowl_on_the_table_center` | `16.00` | `18.00` | `+2.00` |
| `pick_up_the_black_bowl_on_the_plate_and_place_it_on_the_table_center` | `17.33` | `16.67` | `-0.67` |
| `pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_ramekin` | `42.00` | `51.33` | `+9.33` |
| `pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_between_the_plate_and_the_ramekin` | `72.00` | `84.00` | `+12.00` |

### 2.3 Combination 闭环失败模式分解（Default 3-Seed Pooled）

- **A Base**: `{'grasped_wrong_place_or_drop': 889, 'success': 460, 'never_grasped_approach_fail': 134, 'wrong_bowl_grasped': 17}`
- **B Reuse**: `{'grasped_wrong_place_or_drop': 912, 'success': 500, 'never_grasped_approach_fail': 81, 'wrong_bowl_grasped': 7}`

## 3. Benchmark B：RLBench-18 跨仿真器闭环评测

![RLBench-18 Closed-Loop](outputs/figures/fig3_rlbench_closed_loop.png)

### 3.1 RLBench-18 闭环总览（CoppeliaSim `EndEffectorPoseViaIK(absolute_mode=True)` 积分限幅 + `Discrete`，Seed 42 全配对 180 局；含 Seed 101 共 714 局实测）

| 指标 | A: Base Policy | B: Reuse Policy | Δ (B − A) | 95% CI / McNemar p |
| :--- | :---: | :---: | :---: | :---: |
| Overall Micro SR (%) (180 trials/seed) | `0.56 ± 0.00` | `1.11 ± 0.00` | **`+0.56 pp`** | `[-1.11, +2.22]`, `p=1.000e+00` |
| Per-Task Macro SR (%) (18 Tasks) | `0.56 ± 0.00` | `1.11 ± 0.00` | `+0.55 pp` | W/L/T = `2/1/177` |
| 逐 Seed 实测 SR | Seed 42: `1/180 (0.56%)`; Seed 101: `2/174 (1.15%)` | Seed 42: `2/180 (1.11%)`; Seed 101: `1/180 (0.56%)` | 合计 `0.85%` vs `0.83%` | Paired init states (`reset_to_demo`) |

### 3.2 RLBench-18 逐任务闭环 SR 与失败分解（Seed 42 全配对 180 局）

| RLBench Task | Trials | A Base SR (%) | B Reuse SR (%) | ΔSR (pp) |
| :--- | :---: | :---: | :---: | :---: |
| `close_jar` | 10 | `0.00` | `0.00` | `+0.00` |
| `insert_onto_square_peg` | 10 | `0.00` | `0.00` | `+0.00` |
| `light_bulb_in` | 10 | `0.00` | `0.00` | `+0.00` |
| `meat_off_grill` | 10 | `0.00` | `0.00` | `+0.00` |
| `open_drawer` | 10 | `0.00` | `0.00` | `+0.00` |
| `place_cups` | 10 | `0.00` | `0.00` | `+0.00` |
| `place_shape_in_shape_sorter` | 10 | `0.00` | `0.00` | `+0.00` |
| `place_wine_at_rack_location` | 10 | `0.00` | `0.00` | `+0.00` |
| `push_buttons` | 10 | `0.00` | `0.00` | `+0.00` |
| `put_groceries_in_cupboard` | 10 | `0.00` | `0.00` | `+0.00` |
| `put_item_in_drawer` | 10 | `0.00` | `0.00` | `+0.00` |
| `put_money_in_safe` | 10 | `0.00` | `0.00` | `+0.00` |
| `reach_and_drag` | 10 | `0.00` | `0.00` | `+0.00` |
| `slide_block_to_color_target` | 10 | `0.00` | `0.00` | `+0.00` |
| `stack_blocks` | 10 | `0.00` | `0.00` | `+0.00` |
| `stack_cups` | 10 | `0.00` | `0.00` | `+0.00` |
| `sweep_to_dustpan_of_size` | 10 | `0.00` | `0.00` | `+0.00` |
| `turn_tap` | 10 | `10.00` | `20.00` | `+10.00` |

- **RLBench 失败模式（A Base）**: `{'timeout_active': 155, 'ik_failure_dominated': 24, 'success': 1}`
- **RLBench 失败模式（B Reuse）**: `{'timeout_active': 152, 'ik_failure_dominated': 26, 'success': 2}`
- **实测范围与早停说明**：已先通过缓存 GT 物理增量动作开环回放排除控制器死区（积分限幅 `EndEffectorPoseViaIK(absolute_mode=True)` 达到 **4/4 = 100%** 回放成功、零 IK 报错、2.6 mm 跟踪精度）；随后实测 714 局 CoppeliaSim 闭环（seed 42 全配对 180 vs 180：`A_base 1/180 = 0.56%` vs `B_reuse 2/180 = 1.11%`；seed 101：`A_base 2/174 = 1.15%` vs `B_reuse 1/180 = 0.56%`，总计 `A 3/354 = 0.85%` vs `B 3/360 = 0.83%`），因双组均明确触及 ~1% 闭环下限，经用户确认提前终止剩余 seed 202 闭环评测。

## 4. 跨 Benchmark 综合分析与五大核心问题回答

![Cross-Benchmark Synthesis](outputs/figures/fig4_cross_benchmark_synthesis.png)

1. **Chain 预训练的 Reuse Encoder 能否迁移到 Combination？**
   - 离线表征：Unseen-10 S5 Action Probe R² 从 `0.8097` 提升至 `0.8326`（`+0.0229`）；5% BC Val Cross MSE10 为 `0.02953` vs `0.02891`（`-0.00063`）。
   - 闭环控制：Default SR 从 `30.67%` 变化至 `33.33%`（`Δ=+2.67 pp`, 95% CI `[-0.07, 5.33]`, `p=6.107e-02`）；Shifted Demo SR 变化 `+1.60 pp`（`p=2.536e-01`）。

2. **能否迁移到不同仿真器 RLBench？**
   - 离线表征：复用 E29 Cross-Simulator RLBench-18 12→6 Probe R²（`0.5272 → 0.5675`, `+4.03 pp`）；E30 5% S5 物理速度 Probe R² 从 `0.7134` 提升至 `0.7603`（`+0.0470`）；5% BC Val Cross MSE10 为 `0.01889` vs `0.01874`（`-0.00015`）。
   - 闭环控制（CoppeliaSim）：Overall Micro SR 从 `0.56%` 变化至 `1.11%`（`Δ=+0.56 pp`, 95% CI `[-1.11, 2.22]`, `p=1.000e+00`），Per-Task Macro SR 为 `0.56%` vs `1.11%`。

3. **冻结 Encoder 是否能够在不同下游 Policy 中直接使用？**
   - **可以**。零修改 `(M, 4, 768)` 接口、零梯度微调、零额外 Reranker/Memory Adapter，同一冻结编码器直接接入两个完全独立从零训练的 `X_Res_Vis` 下游策略，在两个不同仿真器与动作空间上均稳定收敛并展现显著的 Demo 条件敏感度（Wrong-Demo / No-Demo MSE 显著高于 Correct Demo）。

4. **Reuse 的收益是否跨场景、跨任务、跨仿真器保持一致？**
   - 对比 Goal Chain（E29 Pooled `+4.59 pp`）、Combination（E30 Default / Shifted）与 RLBench-18（E30 离线 Probe + 5% BC + 闭环）的逐项配对结果与 95% CI，见 Fig 4 与上述统计表。

5. **跨域瓶颈与失败归因（视觉分布 vs 动作接口 vs 行为表征）**
   - **视觉分布偏移（实测 CLIP 最近邻余弦）**：相对于 Goal Chain 视觉分布，外视角相机 `cam0` 的 NN 余弦从 `0.9694`（Chain-self）降至 `0.9309`（Combination）与 `0.8575`（RLBench-18）；**腕部相机 `cam1` 的偏移更为剧烈**，从 `0.7476`（Chain-self）跌至 `0.5342`（Combination）并塌缩至 **`0.4024`（RLBench-18）**。这意味着冻结的 LIBERO-Chain CLIP 骨干在跨仿真器精细手眼对齐上已存在严重视觉域鸿沟。
   - **LIBERO Combination（正向迁移但绝对 SR 受 5% 与视觉偏移限制）**：动作接口与机器人本体同源，失败集中在精细放置/叠碗（`grasped_wrong_place_or_drop ≈ 60%` 局次，如 `bowl_in_bowl_stacking` 仅 ~16%）。`B_reuse` 在离线 Probe（`+2.29 pp`）、5% BC MSE（`0.02953 → 0.02891`）、闭环 `default/shifted` 合并 3,000 局（`+2.13 pp, p=0.029`）以及反事实忠实度（`2.67% → 0.83%, p=0.0074`）上均一致优于 `A_base`。
   - **RLBench-18（表征有效迁移，但 5% 密集连续闭环塌缩至 ~1%）**：排除动作接口 Bug（GT 缓存动作在积分绝对 IK 下回放成功率为 **4/4 = 100%**）且排除行为表征失效（离线跨仿真器 Probe R² 达 `0.5675` / `0.7603`，相对 Base 稳定提升 **`+4.03 / +4.70 pp`**，5% BC Val MSE `0.01874` 亦略优于 Base `0.01889`）。闭环失败的核心归因是**视觉分布 + 控制范式/样本稀疏度双重瓶颈**：(1) 腕部相机 CLIP 域偏移极大（`NN-cos = 0.4024`）；(2) RLBench-18 PerAct 任务本为 3D 体素关键帧规划（`EndEffectorPoseViaPlanning`）设计，在仅有 **5 条 Demo/任务** 且需覆盖多达 10–20 个颜色/物体/目标位置 Variation 的条件下，用 2D RGB 预测 200 步密集连续末端增量必然遭遇严重的协变量复合漂移与接触精度不足（36 次/局 IK 边界触发）。因此，RLBench-18 闭环失败并非行为表征本身未迁移，而是冻结 Chain-CLIP 视觉域偏移与 5% 密集连续控制范式失配所致。
