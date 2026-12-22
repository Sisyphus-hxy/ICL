# D10.1 Phase 0 — 子空间解耦、组合复用与条件寻址冻结表征诊断报告

**执行范围**：仅执行 Phase 0 冻结表征诊断与既有闭环日志/遥测归因；**未启动任何新一轮 Encoder 预训练或下游策略重训，未修改任何既有 checkpoint、原始缓存或官方评测目录**。所有投影拟合、能量审计、探针与策略干预均严格限定在非测试数据（Val）上；涉及 Unseen-10 的 D6.1 / D6.3 仅作只读口径对齐，不参与任何拟合或投影选择。

**主分析预注册秩**：$r \in \{16, 32\}$；**敏感性分析秩**：$r \in \{8, 64, 128\}$。

---

## 执行摘要与四假设判决总览

| 核心假设 | 检验阶段 | 核心实证结果 | 判定 |
| :--- | :--- | :--- | :--- |
| **H1：局部行为差异具有独立控制价值** | 0C.1, 0E, 0F | 线性探针证实 D10-A 在同任务同阶段内确实新增了真实动态残差（`ST_Resid descent_vz` $0.261 \to 0.398$、`decel_resid` $0.092 \to 0.294$），但释放瞬间个体残差（`D6.1 PairDiff`）主要由 `z_ctx` 承载（`z_ctx=0.249` vs `z_op=0.022`）。在冻结策略控制中，**E4 跨同任务示范交换 $Pz_{\text{op}}$**（`W_joint r=32`：Combo $\Delta=-0.00016$、Chain $+0.00035$）甚至交换全部 `z_op`（Combo $+0.00082$、Chain $+0.00028$）仅引起极微弱变化（仅为 WrongDemo 的 $1/28$）；**0F C6 同任务执行风格最远 vs 最近示范**在 D3/D10-A/D10-B × 双基准全部 6 个单元中 95% CI 均跨零（所有 $q_{\text{FDR}} \ge 0.25$）。 | **部分否定**（信息在线性表征中存在，但在当前下游策略中**尚无独立控制价值**；不能排除重新训练或更高精度任务下产生边际作用，但非当前瓶颈） |
| **H2：局部行为差异具有可分离的低维子空间结构** | 0B, 0C, 0E | **未通过 0C.3 五项双向验证**：(1) `W_fine` 捕获的局部微运动信息低于或等于等秩 20-seed 随机正交投影（`r=32 Micro3` $-0.050$）；`W_joint` 虽高于随机，但低于 `pca_top`（`+0.097` vs `+0.113`）。(2) 移除 $P$ 后局部执行信息几乎不降（`W_joint r=32` `Micro3` 仅降 `-0.009`、`D6.1 All8` `-0.008`；`W_fine` `0.000`），甚至移除有监督 `CCA(r=32)` 后仍保留 `Micro 0.745 / All8 0.734`。(3) D6.3 `Bal3 SwitchScore` 上移除 `W_joint` 的提升（`1.1433 → 1.1819`）被 `pca_top` 超过（`1.1988`），实为各向异性公共分量白化效应；Goal Chain `SameBG Margin` 几乎无恢复（`W_joint` `0.0293 → 0.0299`，距 D3 `0.0389` 差 $10\times$，且 `z_ctx` 自身已从 `0.0785` 降至 `0.0507`）。(4) 0E `Key-only` 抑制 $P$ 既不改善 MSE10 也不提升 `StgLift`。 | **否定**（D10-A 的新增信息与退化弥散在全 384D `z_op` 及共享 `z_ctx` 主干中，不存在独立可切除的低秩残差子空间） |
| **H3：局部行为差异具有跨场景线性可迁移性** | 0D | 全部 4 类四元组 × 6 个差分头均未达到 0.30 参考线：`W_joint (r=32)` 投影余弦仅 `0.060–0.191`，低于 `pca_top`（`0.083–0.301`）且在 3/4 家族上不高于 20-seed 随机正交。精确平方误差分解 $G = 2\langle Px,Py\rangle - \|Py\|^2$ 显示 `M3` 在所有家族均为显著负值（`-25.7` 至 `-39.7`，最优收缩系数 $\alpha^* = 0.07\text{–}0.19$），引入第三样本 $C$ 的模长代价 $\|Py\|^2$ 压倒弱方向对齐；**直接因子替换 `M4`** 在所有家族均为正收益（`+3.8` 至 `+8.9`）并在完整 384D 检索与冻结 `forward_pred` 上普遍优于或持平 `M3`；冻结 `forward_pred` 上 **`M1`（直接供体 D）与 `M4 (pca_top)` 全面击败 `W_joint M3`**。 | **明确否定**（路线 A 全部 5 项准入条件均未满足） |
| **H4：当前瓶颈来自条件复用与同背景示范寻址能力不足** | 0A, 0E, 0F | 三模型（D3、D10-A、D10-B）在双基准上暴露出**共同的结构性寻址缺陷**：(1) **同背景误目标劫持**：在 Goal Chain 上，给一个同布局、不同任务的示范 `C4`，MSE 损伤达 `2.22×–2.49×`（`0.0432–0.0476`），**显著比完全随机跨布局示范 `C7`（`1.50×–1.54×`，`0.0291–0.0295`）破坏严重 48%–61%**，且 `sink_mass` 几乎不拒识（仅增加 `+0.0009` 至 `+0.0026`），动作被拉向错误示范（`CF_follow_cos = +0.285 ~ +0.306`）。(2) **同轨迹兄弟块辨别极弱**：在长度、Token 数、位置编码和 RMS 尺度严格平衡的 `K=2` 对称测试 `B_C23_sym` 中，ReferenceReader 分给正确阶段块的注意力仅 `51.8%–55.2%`（仅高出 50% 随机线 `1.8–5.2 pp`），在 Goal Chain 上导致 60%–81% 的正确阶段收益流失，且在 `grasp / kin_stage_1 / kin_stage_2` 阶段注意力**倒挂低于 50%**（`39%–48%`，Reader 偏爱盯着后期释放/目标块作为全局任务 ID）。(3) **完整示范 `StgLift` 偏低（`1.17×–1.31×`）、Combination `GoalCellLift` 接近均匀（`0.93×–1.10×`）**，且 Goal Chain 跨场景操作复用 `C5` 相对随机的收益 95% CI 跨零（留存率仅 `12%–23%`）。 | **强支持**（信息已存在于 768D 表征中，但预训练未学习“多候选同背景干扰下的上下文条件选择性读取”） |

**研究方向分流结论**：**唯一推荐主线为路线 C（D11：上下文条件下的选择性复用）**。明确否决路线 A（显式向量加减/低秩类比预训练）与路线 B（单靠低秩差分头子空间解耦）；暂不叠加路线 D 的因子解耦机制（缺乏局部差异独立控制与 Key-only 路由收益证据），待路线 C 最小验证后再评估是否需要额外残差通路。

---

## 一、Phase 0A：D10 闭环退化机制重审计

产物：[phase0a_closed_loop_audit.json](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/phase0a/phase0a_closed_loop_audit.json)、[phase0a_chain_telemetry_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/phase0a/phase0a_chain_telemetry_summary.json)、[table_0a_combo_tasks.csv](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/tables/table_0a_combo_tasks.csv)、[table_0a_chain_audit.csv](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/tables/table_0a_chain_audit.csv)。

![Phase 0A Closed-Loop Audit](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/figures/fig1_phase0a_closed_loop_audit.png)

### 0A.1 Combination 配对转移矩阵（N = 1,000）与 120 局物理回放审计

**1. 完整 4×4 配对转移矩阵（行 = D3，列 = D10-A / D10-B）**

| D3 \ D10-A | Success | wrong_bowl | wrong_place | no_grasp | D3 边际 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Success** | 282 | 1 | **157** | 6 | 446 |
| **wrong_bowl** | 3 | 1 | 7 | 3 | 14 |
| **wrong_place** | **90** | 0 | 384 | 11 | 485 |
| **no_grasp** | 23 | 0 | 21 | 11 | 55 |
| **D10-A 边际** | 398 | 2 | 569 | 31 | 1,000 |

- **核心转移特征**：
  - D3 胜 → D10-A 负的 **164 局**中，**157 局（95.7%）转为 `wrong_place`**，仅 1 局 `wrong_bowl`、6 局 `no_grasp`。
  - D10-A 胜 → D3 负的 **116 局**中，90 局来自修复 D3 的 `wrong_place`，23 局来自修复 `no_grasp`（D10-A 抓取失败显著下降：`no_grasp 55 → 31`、`wrong_bowl 14 → 2`）。
  - **严格共同正确抓取子集（n = 913）**：D3 `48.08%` vs D10-A `40.74%`，配对净降 **`-7.34 pp`**（95% CI `[-10.73, -3.94]`, McNemar $p = 2.40 \times 10^{-5}$, BH-FDR $q = 4.0 \times 10^{-5}$；按 10 任务聚类 CI `[-18.65, +2.35]`）。
  - **D3 → D10-B（N = 1,000）**：SR `44.6% → 36.7%`（`-7.90 pp`, $p = 6.17 \times 10^{-6}$），`Success → wp = 161`、`wp → Success = 100`，且抓取反倒恶化（`Success → no_grasp = 28`，`no_grasp` 总数 `55 → 56`）。D10-A → D10-B 在共同抓取子集（n=919）无退化（`+0.65 pp, p=0.726`），D10-B 额外损失集中在 BiB（`-6.33 pp, p=0.011`）和抓取阶段。

**2. 分层统计（BiB / Non-BiB / Default / Shifted）与全 10 任务明细**

| 切片 / 任务 | n | D3 SR | D10-A SR | D10-A−D3 (pp) | McNemar $p$ ($q_{\text{BH}}$) | D10-B SR | D3→D10-A `S→wp / wp→S` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All** | 1000 | 44.6% | 39.8% | **-4.80** | 0.00488 | 36.7% | 157 / 90 |
| BiB | 300 | 13.3% | 12.3% | -1.00 | 0.771 | 6.0% | 25 / 22 |
| **Non-BiB** | 700 | 58.0% | 51.6% | **-6.43** | 0.00385 | 49.9% | 132 / 68 |
| **Default** | 500 | 48.2% | 41.8% | **-6.40** | 0.0106 | 36.4% | 86 / 47 |
| Shifted | 500 | 41.0% | 37.8% | -3.20 | 0.192 | 37.0% | 71 / 43 |
| **`in_top_drawer → on_plate`** (focus) | 100 | 71.0% | 38.0% | **-33.0** | $2.50\times 10^{-7}$ ($1.25\times 10^{-6}$) | 39.0% | **35 / 2** |
| **`on_plate → on_table_center`** (focus) | 100 | 44.0% | 11.0% | **-33.0** | $1.02\times 10^{-8}$ ($1.02\times 10^{-7}$) | 11.0% | **35 / 2** |
| `on_stove → on_ramekin` | 100 | 30.0% | 19.0% | -11.0 | 0.117 (0.195) | 56.0% | 25 / 14 |
| `on_cookie_box → on_wooden_cabinet` | 100 | 90.0% | 84.0% | -6.0 | 0.0703 (0.141) | 92.0% | 7 / 1 |
| `on_cookie_box → BiB:on_wooden_cabinet` | 100 | 17.0% | 12.0% | -5.0 | 0.383 (0.548) | 15.0% | 13 / 8 |
| `next_to_cookie_box → BiB:next_to_ramekin` | 100 | 1.0% | 0.0% | -1.0 | 1.000 (1.000) | 2.0% | 1 / 0 |
| `table_center → on_cookie_box` | 100 | 41.0% | 41.0% | 0.0 | 1.000 (1.000) | 21.0% | 18 / 17 |
| `on_plate → BiB:on_table_center` | 100 | 22.0% | 25.0% | +3.0 | 0.690 (0.863) | 1.0% | 11 / 14 |
| `next_to_plate → on_stove` | 100 | 70.0% | 88.0% | +18.0 | $1.21\times 10^{-4}$ ($4.04\times 10^{-4}$) | 44.0% | 1 / 1 |
| `on_wooden_cabinet → btwn_plate_ramekin` | 100 | 60.0% | 80.0% | **+20.0** | 0.00289 (0.00723) | 86.0% | 11 / 31 |

- **高度任务集中性**：两个各降 33 pp 的 Non-BiB 任务（均同时出现在 D10-A 和 D10-B 上：`38%/39%` 与 `11%/11%`）独自贡献了 **70/157（44.6%）** 的全部 `Success → wp` 翻转与 `-66` 局净损失；**在其余 8 个任务合计上，D10-A 反而净胜 D3 `+18` 局**（其中两项非 BiB 任务显著提升 `+18 pp` 与 `+20 pp`）。

**3. 120 局完全配对物理回放审计（推翻“wrong_target 翻倍即全量寻址退化”的过度归因）**

- D3（`d4_3_1`）与 D10-A/B（`d10`）回放共享**完全一致的 120 局**（与官方 1,000 局子集胜率匹配度 `85.8%–93.3%`）。
- 全量 120 局六类分解（D3 vs D10-A vs D10-B）：
  - `success`: `43 vs 50 vs 35`
  - `near_goal_offset`: `25 vs 20 vs 29`
  - `release_or_collision_fail`: `33 vs 34 vs 38`（含 `knocked_goal_container` `7 → 10`、`bowl_tipped_on_rim` `2 → 4`）
  - `wrong_target_approach`: `5 vs 10 vs 4`（D10-B 另有 `drop_in_transit = 2`）
  - `never_grasped / wrong_bowl`: `11 vs 5 vs 11`
  - `timeout_stall / undetermined`: `3 vs 1 vs 1`
- **关键纠偏**：
  1. D10-A 10 局 `wrong_target_approach` 中，**7 局来自同一项 0–1% 极难 BiB 任务**（`next_to_cookie_box → BiB:next_to_ramekin`，D3 也有 5 局）；其余 3 局来自个别非核心任务。
  2. 在两个 `-33 pp` 焦点任务的 24 局回放中，D10-A 的 **`wrong_target_approach` 为 0/24**（在 `on_plate → on_table_center` 上：D3 为 `7 succ, 4 rel_col, 1 undet`，D10-A 为 `1 succ, 6 rel_col, 5 near_goal_offset`）。
  3. 在 120 局中所有 **14 局配对 `D3=Success → D10-A=wrong_place`** 翻转里：**`wrong_target_approach = 0/14`**，全部分布在 **`near_goal_offset = 8/14`**（空间落点偏移）与 **`release_or_collision_fail = 6/14`**（释放碰撞/高度）。
  - **结论**：D10-A 在 Combination 的主要退化集中在特定 Non-BiB 任务的**落点空间定位与释放控制**（`near_goal_offset` + `release_or_collision`），而非全量目标错选。

### 0A.2 Goal Chain 阶段选择偏差审计（N = 1,000）与 230 局双模型物理遥测

**1. 2×2 Step-1 完成划分与精确代数分解（N = 1,000）**
- `both_step1 = 672`，`d3_only_step1 = 95`，`d10a_only_step1 = 177`，`neither_step1 = 56`。
- 表面条件成功率差 **`60.78% (516/849) − 68.71% (527/767) = −7.93 pp`** 可无误差拆解为：
  - **共同完成 Step 1 子集内的真实配对退化（n = 672）**：D3 `70.24% (472/672)` → D10-A `65.62% (441/672)` = **`−4.61 pp`**（95% CI `[-8.48, -0.89]`, McNemar $p = 0.0200$, BH-FDR $q = 0.0261$, 10 任务聚类 CI `[-10.93, +1.44]`）。
  - **选择偏差项（占比 41.9%）**：**`−3.32 pp`** = 新增进入 Step 2 的 177 局更难样本稀释（`-4.85 pp`，该 177 局转化率仅 `42.37%`，其中 74 局来自两个 0–1% 极难任务且转化率 `0/74`）+ 95 局 `d3_only_step1` 退出效应（`+1.53 pp`，转化率 `57.89%`）。
- 在 `both_step1`（n=672）内，D10-A 的 Step-1 回退率反而**更低**（`2.83% vs 3.87%`, $p=0.360$），共同成功局（n=373）总步数完全一致（`300.7 vs 300.0` 步）。

**2. 230 局配对 Goal Chain MuJoCo 物理遥测（`both_step1` n = 173 + `d10a_only_step1` n = 35）**

| 物理遥测指标（20 Hz 闭环） | `both_step1` D3 (n=173) | `both_step1` D10-A (n=173) | 配对差 D10-A−D3 ($p$) | `d10a_only_step1` D10-A (n=35) |
| :--- | ---: | ---: | ---: | ---: |
| Step-1 完成时间（步 / 秒） | 114.3 / 5.72 s | 116.7 / 5.84 s | +2.39 步 ($p=0.273$) | 124.8 / 6.24 s |
| Step-1 后剩余预算（步 / 秒） | 435.7 / 21.78 s | 433.3 / 21.66 s | -2.39 步 ($p=0.273$) | 425.2 / 21.26 s |
| Step-1 回退率 | 2.31% | 1.16% | -1.16 pp | **5.71%** |
| **第二目标首次正确接近率（全体）** | **63.58%** | **55.49%** | **-8.09 pp ($p=0.054$)** | **42.86%** |
| 第二目标首次正确接近率（有接近） | 73.33% | 67.13% | -6.20 pp | 53.57% |
| 第二目标首次正确交互率（全体） | 94.80% | 91.33% | -3.47 pp | 85.71% |
| 阶段切换延迟：接近（步 / 秒） | 66.4 / 3.32 s | 73.2 / 3.66 s | +6.44 步 ($p=0.358$) | 65.4 / 3.27 s |
| 阶段切换延迟：交互（步 / 秒） | 118.8 / 5.94 s | 119.5 / 5.97 s | +1.09 步 ($p=0.431$) | 109.3 / 5.47 s |

- **实证结论**：(1) 41.9% 的表面条件率下降确系选择偏差（`d10a_only_step1` 样本 Step-1 耗时更长、回退率高 $5\times$、二阶段首次接近率仅 `42.9%`）。(2) 扣除选择偏差后，`both_step1` 内存在温和真实的 `-4.61 pp` 阶段二退化，**与 Step-1 超时、预算耗尽或回退无关**，主要表现为**切换至第二目标时的首次正确接近率边缘下降（`-8.09 pp`, $p=0.054$）**，即阶段切换时的目标读取略有变钝。

---

## 二、Phase 0B：D10-A 子空间几何与能量审计

产物：[phase0b_subspace_diag.json](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/phase0b/phase0b_subspace_diag.json)、[subspaces.pt](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/phase0b/subspaces.pt)、[table_0b_subspace_svd.csv](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/tables/table_0b_subspace_svd.csv)。

![Phase 0B Subspace Geometry](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/figures/fig2_phase0b_subspace_geometry.png)

1. **权重维度与 EMA 核验**：实测 D10-A `latest_full.pt` 中 EMA 覆盖全部 211 个可训练参数；线性差分头精确形状为 `W_coarse (56×384)`、`W_mid (88×384)`、`W_fine (960×384)`（前 `192D` 为 `rel3x3_ssm_ref`，后 `768D` 为 `2.0 × cam1_center` 净视觉变化）。
2. **能量比例漂移（Val-fit）**：D3 `z_op / z_ctx` 范数比为 **`1.105`**（Combo，`16.36 / 14.81`）和 **`1.087`**（Chain）；D10-A 跃升至 **`1.493`**（Combo，`19.51 / 13.07`）和 **`1.481`**（Chain），即 `z_op` 相对能量暴涨 **`+35%–36%`**（对齐系数 `0.740` / `0.734`）。
3. **SVD 有效秩与跨尺度正交性**：
   - `W_coarse` (`erank=19.1`, r=32 累积奇异能量 `98.6%`)、`W_mid` (`erank=33.3`, `91.5%`)、`W_fine_ssm` (`erank=33.8`, `91.6%`) 具较紧致低秩结构；而 `W_fine_vis` (`erank=123.7`, r=32 仅 `52.7%`)、`W_fine` (`erank=142.2`, `46.6%`) 与 `W_joint` (`erank=105.5`, `58.7%`) **本质高秩**。
   - **各尺度近似相互正交**：在 $r=32$（随机期望重叠度 `0.083`）下，`W_coarse` 与 `W_mid` 有中等重叠（`0.289`），但 `W_fine_ssm` vs `W_fine_vis`（`0.04`）、`W_coarse` vs `W_fine_vis`（`0.02`）、`W_mid` vs `W_fine_vis`（`0.02`）几乎正交；`W_joint` 与 `pca_top` 重叠仅 `0.21`，与有监督 `sup_local_cca` / `sup_resid_cca` 重叠仅 `0.10 / 0.08`。
4. **方差扩张定位（Holdout）**：在 $r=32$ 下，`W_joint` 仅占 `z_op` 总方差的 `19.6%`（Combo）/ `16.7%`（Chain），但其内部 D10-A/D3 方差扩张倍数高达 **`3.02×`**，而正交补空间 $I-P$ 仍扩张了 **`1.70×`**（连最小奇异值尾部 `diff_low_sv` 也保留 `28.1%` 方差且扩张 `1.77×`）。这表明差分监督确实重点放大了差分头张成方向，但**梯度并未局限于低维子空间，而是全局性地扩张了整个 384D `z_op` 与压低了 `z_ctx` 范数**。

---

## 三、Phase 0C：局部执行与宏观复用信息的可分离性

产物：[phase0c_separability.json](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/phase0c/phase0c_separability.json)、[table_0c_separability.csv](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/tables/table_0c_separability.csv)。

![Phase 0C Separability](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/figures/fig3_phase0c_separability.png)

### 0C.1 局部执行信息：四机制分解与 `Pz_op` 边际增量

**1. D3 vs D10-A 全机制基线（各视图均为独立拟合的各向同性 Ridge，无零空间噪声放大）**

| 基线视图 | Macro / Mid / Micro (5-t) | 同任务跨轨迹 `disp/vz/decel` | **同任务同阶段残差 `disp/vz/decel`** | 跨位置残差 `vz/decel` | D6.1 Val `All8 / BiB_vz / XY_MAE` | **D6.1 Val `RMR / PairDiff`** | U10 只读 `All8 / RMR / PD` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `d3_z_op` | 0.876 / 0.774 / 0.696 | 0.819 / 0.670 / 0.410 | 0.572 / 0.261 / 0.092 | 0.434 / -0.027 | 0.672 / 0.765 / 1.25 | 0.173 / 0.031 | 0.622 / 0.069 / 0.025 |
| `d3_z_ctx` | 0.872 / 0.763 / 0.695 | 0.808 / 0.654 / 0.433 | 0.572 / 0.243 / 0.121 | 0.447 / -0.058 | 0.722 / 0.818 / 1.20 | 0.186 / **0.207** | 0.655 / 0.340 / **0.362** |
| `d3_full` | 0.890 / 0.805 / 0.721 | 0.847 / 0.676 / 0.441 | 0.620 / 0.292 / 0.114 | 0.491 / -0.142 | 0.734 / 0.822 / 1.12 | 0.193 / 0.188 | 0.686 / 0.285 / 0.237 |
| **`d10a_z_op`** | 0.909 / **0.883 / 0.785** | **0.913 / 0.833 / 0.715** | **0.671 / 0.398 / 0.294** | **0.801 / 0.375** | 0.743 / 0.873 / 1.16 | 0.186 / **0.022** | 0.698 / 0.101 / **0.071** |
| **`d10a_z_ctx`** | 0.888 / 0.843 / 0.775 | 0.873 / 0.788 / 0.649 | 0.632 / 0.370 / 0.254 | 0.677 / 0.290 | **0.776 / 0.921 / 1.08** | **0.206 / 0.249** | **0.725 / 0.356 / 0.387** |
| `d10a_full` | 0.917 / 0.897 / 0.803 | 0.925 / 0.831 / 0.721 | 0.697 / 0.380 / 0.275 | 0.790 / 0.373 | 0.782 / 0.914 / 1.01 | 0.211 / 0.205 | 0.750 / 0.297 / 0.293 |
| `d10a_full_d3scale` | 0.917 / 0.897 / 0.804 | 0.925 / 0.828 / 0.719 | 0.697 / 0.379 / 0.272 | 0.782 / 0.373 | 0.785 / 0.916 / 0.99 | 0.213 / 0.225 | 0.752 / 0.321 / 0.322 |

- **关键发现**：
  1. D10-A 在 `z_op` 与共享主干 `z_ctx` 中**同时新增了跨任务差异和真实的同任务、同阶段动态残差**（`ST_Resid vz`: `0.261 → 0.398`、`decel_resid`: `0.092 → 0.294`；跨位置泛化残差 `decel_resid`: `-0.027 → +0.375`）。
  2. 然而在释放瞬间的个体级差异指标（`D6.1 RelMomRes` 与 `PairDiff`）上，**`z_ctx` 占绝对主导**（Val `PairDiff`: `z_ctx 0.249` vs `z_op 0.022`；Unseen-10 `RMR/PD`: `z_ctx 0.356/0.387` vs `z_op 0.101/0.071`）；拼接 `z_op` 反而在 `PairDiff` 上带来稀释（`0.249 → 0.205`），按 D3 能量比缩放（`0.74×`）才部分缓解（`0.225`）。
  3. **给定 `z_ctx` 与共享补空间 `(I-P)z_op` 后，`Pz_op` 边际增量接近零**：在 `W_joint (r=32)` 下，`d10a_z_ctx` 单独 `All8 = 0.776`，`[z_ctx, (I-P)z_op] = 0.781`，完整 `[z_ctx, z_op] = 0.782`（加入 `Pz_op` 仅增 **`+0.001`**！）。

### 0C.2 宏观行为/寻址信息与 0C.3 双向验证（主分析 r = 32，严格同 3-target 口径对比 20-seed 随机正交）

| 投影候选 (`r=32`) | `Pz` Micro3 (vs Rand) | `(I-P)z` Micro3 (vs Orig `0.719`) | `Pz / (I-P)z` ST_Resid `vz` | D6.3 `Bal3Sw` `(I-P)z` (`[ctx,(I-P)z]` em) | D6.3 `ContAUC` Val `Pz / (I-P)z` | Chain `SameBG` `(I-P)z` (xSc-HO) | Chain `xSc / StgF1` `(I-P)z` | Combo `xTask / StgF1` `(I-P)z` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **D3 `z_op` 基线** | — | 0.629 | 0.261 | **+1.1918** (`+1.1647`) | 0.9980 | **0.0389** (`0.0366`) | 42.3% / 76.8% | 40.1% / 75.2% |
| **D10-A `z_op` 基线** | — | **0.719** | **0.398** | **+1.1433** (`+1.1272`) | 0.9994 | **0.0293** (`0.0278`) | 42.2% / 80.1% | 42.8% / 75.9% |
| `W_coarse` | 0.407 (+0.035) | 0.707 (-0.012) | 0.220 / 0.395 | +1.1780 (`+1.1527`) | 0.9972 / 0.9994 | 0.0297 (`0.0280`) | 42.3% / 80.3% | 42.1% / 76.9% |
| `W_mid` | 0.438 (+0.066) | 0.709 (-0.010) | 0.335 / 0.364 | +1.1654 (`+1.1437`) | 0.9981 / 0.9993 | 0.0289 (`0.0272`) | 42.0% / 79.9% | 41.7% / 76.2% |
| `W_fine_ssm` | 0.339 (-0.033) | 0.722 (+0.003) | 0.262 / 0.384 | +1.1514 (`+1.1338`) | 0.9946 / 0.9995 | 0.0290 (`0.0273`) | 41.8% / 80.0% | 42.6% / 76.3% |
| `W_fine_vis` | 0.341 (-0.032) | 0.718 (-0.001) | 0.213 / 0.394 | +1.1447 (`+1.1293`) | 0.9946 / 0.9993 | 0.0317 (`0.0304`) | 42.2% / 79.8% | 42.8% / 76.5% |
| `W_fine` | 0.322 (-0.050) | 0.720 (+0.001) | 0.222 / 0.393 | +1.1506 (`+1.1338`) | 0.9942 / 0.9994 | 0.0310 (`0.0296`) | 42.1% / 80.1% | 42.8% / 76.8% |
| **`W_joint`** | 0.470 (+0.097) | 0.709 (-0.009) | 0.275 / 0.367 | +1.1819 (`+1.1563`) | 0.9971 / 0.9994 | 0.0299 (`0.0283`) | 42.2% / 80.1% | 41.3% / 76.4% |
| **`pca_top` (对照)** | **0.485 (+0.113)** | **0.680 (-0.039)** | **0.302 / 0.351** | **+1.1988** (`+1.1676`) | 0.9969 / 0.9994 | **0.0252** (`0.0246`) | **40.4%** / 78.8% | 38.6% / 78.5% |
| `pca_eqvar` (对照) | 0.372 (+0.000) | 0.725 (+0.007) | 0.256 / 0.392 | +1.1235 (`+1.1145`) | 0.9968 / 0.9994 | 0.0300 (`0.0284`) | 42.2% / 80.3% | 43.1% / 76.3% |
| `diff_low_sv` (对照) | 0.247 (-0.125) | 0.725 (+0.006) | 0.116 / 0.361 | +1.1392 (`+1.1240`) | 0.9967 / 0.9994 | 0.0268 (`0.0262`) | 41.9% / 80.7% | 42.2% / 76.7% |
| `sup_local_cca` (参考) | 0.693 (+0.321) | 0.665 (-0.054) | 0.381 / 0.369 | +1.1536 (`+1.1341`) | 0.9958 / 0.9991 | 0.0266 (`0.0252`) | 41.1% / 79.8% | — |
| `rand_orth_20` (对照) | 0.372 ± 0.032 | 0.719 ± 0.004 | 0.217 / 0.396 | +1.1429 ± 0.0007 | 0.9959 / 0.9994 | 0.0292 ± 0.0003 | 42.2% / 80.2% | 42.7% / 76.1% |

- **敏感性分析（$r \in \{8, 16, 64, 128\}$）完全一致**：
  - 即使放大到 $r=64$ / $128$，移除 `W_joint` 后 `(I-P)z_op` 仍保留 `Micro3 = 0.700 / 0.679`（vs `pca_top 0.638 / 0.593`），D6.3 `Bal3Sw` 平台在 `1.184 / 1.179`（仍低于 `pca_top(r=8/16/32) = 1.202 / 1.200 / 1.199`），Chain `SameBG` 即使在 $r=128$ 也仅到 `0.0339`（仍低于 D3 `0.0389`），且在完整 768D `[z_ctx, (I-P)z_op]` 中因为 `z_ctx` 自身 `SameBG` 已从 `0.0785` 跌至 `0.0507`，任何针对 `z_op` 的正交投影都无法恢复完整表征的 `SameBG`（`0.041–0.043` vs D3 `0.0698`）。
- **关键几何洞察（信息存在但几何退化）**：在 Goal Chain 上，D10-A 的线性 `Stage F1`（`82.35% vs D3 77.77%`）和跨位置检索 `xPos R@1`（`77.5% vs D3 73.8%`）均**高于** D3，唯独**同背景余弦 `SameBG Margin` 骤降**（`0.0698 → 0.0408`）。说明阶段与操作信息并未丢失，而是差分监督导致同背景不同阶段块的余弦空间各向异性坍缩。
- **0C.3 双向验证判定**：没有任何差分头子空间同时满足全部 5 项条件（`W_joint` 被 `pca_top` 在条件 1、2、3 上全面压制；`W_fine` 甚至低于随机投影）。**H2 否定。**

---

## 四、Phase 0D：低秩类比迁移、直接因子替换与冻结 `forward_pred` 验证

产物：[phase0d_analogy_reuse.json](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/phase0d/phase0d_analogy_reuse.json)、[table_0d_analogy_vs_swap.csv](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/tables/table_0d_analogy_vs_swap.csv)。

![Phase 0D Analogy vs Direct Factor Swap](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/figures/fig4_phase0d_analogy_vs_swap.png)

### 1. 四类四元组核心指标与精确误差分解（主分析 $r = 32$，`W_joint` vs `pca_top` vs `M6_rand_orth_20`）

| 四元组家族 (`fg_pool`) | 投影 / 方法 | $\cos(Px,Py)$ [95% CI] | $2\langle Px,Py\rangle$ | $-\|Py\|^2$ | 净 $G_{M3}$ ($\alpha^*$) | 净 $G_{M4}$ (直接替换) | 384D R@5 `M0 / M1 / M2` | 384D R@5 `M3 / M4 / M5` | 冻结 `fwd_pred` 损失 `M0/M1/M3/M4` |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **`combo_xloc_container`** | `W_joint (32)` | `0.074` [0.05, 0.10] | +5.34 | -31.03 | **-25.69** (0.086) | **+6.77** | 2.15 / 0.70 / 7.70% | 2.85 / **3.95** / 2.95% | 0.5467 / **0.5194** / 0.5436 / 0.5435 |
| (`n=2000`, `cam1_ctr` `cos=0.060`) | `pca_top (32)` | `0.083` [0.05, 0.12] | +8.49 | -62.94 | -54.45 (0.067) | -4.60 | — | 5.15 / **7.45%** / — | 0.5467 / 0.5194 / 0.5530 / **0.5140** |
| | `rand_20 (32)` | `0.071 ± 0.021` | — | — | -10.19 | -0.80 | — | 2.49 / 2.64% / — | — |
| **`combo_xloc_stage`** | `W_joint (32)` | `0.088` [0.06, 0.11] | +8.53 | -48.22 | **-39.69** (0.088) | **+4.04** | 2.45 / 2.10 / 7.80% | 3.75 / **4.15** / 3.90% | 1.0450 / **1.0043** / 1.0314 / 1.0354 |
| (`n=2000`) | `pca_top (32)` | `0.258` [0.22, 0.29] | +49.02 | -106.54 | -57.52 (0.230) | **+35.10** | — | 9.30 / **10.75%** / — | 1.0450 / 1.0043 / 1.0085 / **0.9979** |
| | `rand_20 (32)` | `0.162 ± 0.019` | — | — | -15.32 | +1.71 | — | 3.17 / 3.31% / — | — |
| **`chain_xscene_stage`** | `W_joint (32)` | `0.191` [0.17, 0.21] | +18.23 | -47.40 | **-29.17** (0.192) | **+8.92** | 5.45 / **27.40** / 21.95% | 6.95 / **7.50** / 7.00% | 1.1116 / **1.0404** / 1.0840 / 1.0911 |
| (`n=2000`) | `pca_top (32)` | `0.301` [0.28, 0.32] | +62.55 | -112.48 | -49.93 (0.278) | **+43.92** | — | 16.55 / **23.05%** / — | 1.1116 / 1.0404 / 1.0606 / **1.0313** |
| | `rand_20 (32)` | `0.201 ± 0.015` | — | — | -13.09 | +2.78 | — | 6.14 / 6.18% / — | — |
| **`chain_xobj_xscene_stage`** | `W_joint (32)` | `0.103` [0.08, 0.13] | +9.76 | -47.93 | **-38.17** (0.102) | **+3.82** | 5.45 / **11.15** / 11.70% | 6.70 / **6.90** / 6.75% | 1.1201 / **1.0942** / 1.0962 / 1.0985 |
| (`n=2000`) | `pca_top (32)` | `0.149` [0.12, 0.18] | +28.44 | -106.04 | -77.60 (0.134) | **+15.49** | — | 10.65 / **12.25%** / — | 1.1201 / 1.0942 / 1.0886 / **1.0649** |
| | `rand_20 (32)` | `0.073 ± 0.017` | — | — | -17.34 | -0.25 | — | 5.79 / 5.79% / — | — |

### 2. 机制归因（为什么显式类比 `M3` 系统性失败）
1. **误差分解直接定位死因**：在 $G_{M3} = 2\langle Px, Py\rangle - \|Py\|^2$ 中，方向收益项 $2\langle Px, Py\rangle$ 虽为正（`+5.3` 到 `+18.2`），但模长代价项 $\|Py\|^2 = \|P(z_D-z_C)\|^2$（`31.0` 到 `48.2`）大了 **3–6 倍**，导致净 $G_{M3}$ 全面为负（全部 BH-FDR $q < 10^{-6}$），最优步长 $\alpha^* = \langle Px, Py\rangle / \|Py\|^2$ 仅 `0.07–0.19`（远低于 `0.5`）。
2. **第三样本 $C$ 未提供不可替代的条件信息，反而注入噪声**：直接因子替换 `M4`（$\hat{z}_B = (I-P)z_A + Pz_D$，完全不减 $C$）在所有家族和所有秩 $r \in \{8, 16, 32, 64, 128\}$ 上均获得正的平方误差改善（$G_{M4} > 0$）并超过 `M3` 的 384D R@5；`M5`（训练划分均值偏移）也与 `M3` 持平或反超。
3. **冻结 `forward_pred` 未来动态预测决定性证伪**：在 D10-A 和 D10-B 两套冻结 `forward_pred` 头上，`W_joint M3` 在全部 4 类四元组上均**显著劣于直接零阶供体 `M1_D`**（D10-A 损失差 `-0.002` 至 `-0.044`；其中 3/4 家族 BH-FDR $q \le 0.006$），且 **`pca_top M4` 在全部 4 类四元组和双模型上均同时击败 `M0_A`、`M1_D`、`M2` 和所有 `M3`**（例如 `chain_xobj`: `M4 pca_top(32) = 1.0649` vs `M1_D = 1.0942` vs `W_joint M3 = 1.0962`）。说明跨场景复用所需的主干操作身份由高方差 PCA 方向直接替换即可迁移，引入 $z_D - z_C$ 减法无独立正收益。**H3 与路线 A 彻底否决。**

---

## 五、Phase 0E：冻结下游策略子空间干预与 Key / Value 分路验证

产物：[phase0e_policy_interv.json](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/phase0e/phase0e_policy_interv.json)、[table_0e_policy_interventions.csv](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/tables/table_0e_policy_interventions.csv)。

![Phase 0E KV-Split Interventions](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/figures/fig5_phase0e_kv_interventions.png)

**实现核验**：只读分路 Hook（`forward_policy_kv_split`）在 Combination 和 Goal Chain 上与原生 `D2CompactPolicy.predict_action(..., need_weights=True)` 的最大绝对动作误差均为 **`0.000000e+00`**（逐比特精确一致），全程零参数修改、同 Val 样本（$n=1,024$）、同固定 DDIM 噪声。

### 1. 关键干预结果汇总（主分析 $r = 32$；单位 $\Delta\text{MSE10} \times 10^{-3}$，负值表示改善）

| 干预条件（D10-A 冻结策略） | Combo $\Delta$MSE10 (`KV / K / V`) | Combo `ActΔ L2` (`KV/K/V`) | Combo `StgLift` (`KV/K/V`) | Combo `GoalLift` (`KV/K/V`) | Chain $\Delta$MSE10 (`KV / K / V`) | Chain `StgLift` (`KV/K/V`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **E0 原始**（基线 MSE10） | `24.46` (`W/C 1.92×`, `ND/C 3.14×`) | 0.000 | 1.227 | 1.072 | `19.05` (`W/C 1.49×`, `ND/C 2.66×`) | 1.239 |
| **E1 统一缩放至 D3 能量比** (`0.74×`) | `-0.08 / -0.01 / -0.04` | 0.011 / 0.007 / 0.008 | 1.228 / 1.228 / 1.227 | 1.087 / 1.087 / 1.072 | `+0.26 / +0.06 / +0.13` | 1.239 / 1.238 / 1.241 |
| E2 移除 `W_coarse` (rem 14.6%) | `+0.29 / +0.06 / +0.08` | 0.022 / 0.015 / 0.013 | 1.221 / 1.220 / 1.228 | 1.076 / 1.077 / 1.071 | `+0.24 / +0.08 / +0.25` | 1.237 / 1.238 / 1.239 |
| E2 移除 `W_mid` (rem 14.2%) | `+0.61 / -0.13 / -0.05` | 0.024 / 0.014 / 0.014 | 1.224 / 1.223 / 1.228 | 1.083 / 1.083 / 1.071 | `+0.52 / +0.47 / +0.29` | 1.234 / 1.234 / 1.240 |
| E2 移除 `W_fine` (rem 8.8%) | `-0.03 / +0.12 / +0.13` | 0.015 / 0.012 / 0.009 | 1.221 / 1.221 / 1.227 | 1.081 / 1.081 / 1.072 | `+0.37 / +0.43 / +0.29` | 1.240 / 1.240 / 1.240 |
| **E2 移除 `W_joint`** (rem 17.2%) | `+0.47 / +0.15 / +0.08` | 0.028 / 0.018 / 0.014 | 1.219 / 1.218 / 1.228 | 1.076 / 1.077 / 1.071 | `+0.40 / +0.26 / +0.21` | 1.234 / 1.234 / 1.239 |
| **E6 移除 `pca_top`** (rem 27.8%) | **`+1.28 / +1.28 / +0.42`** | **0.054 / 0.041 / 0.031** | 1.222 / 1.220 / 1.229 | 1.067 / 1.067 / 1.071 | `+0.17 / +0.03 / +0.13` | **1.220 / 1.219** / 1.242 |
| E5 等能量随机正交 5-seed (`r_eq≈65`) | `+0.07 / +0.16 / +0.05` | 0.019 / 0.014 / 0.011 | 1.228 / 1.228 / 1.227 | — | `+0.15 / +0.20 / +0.20` | 1.239 / 1.238 / 1.240 |
| **E4 匹配阶段交换 `W_joint Pz`** | **`-0.16 / +0.05 / -0.04`** | 0.018 / 0.015 / 0.012 | 1.227 | — | **`+0.35 / +0.25 / +0.32`** | 1.239 |
| E4 匹配阶段交换 `W_fine Pz` | `+0.03 / -0.03 / +0.01` | 0.014 / 0.013 / 0.008 | 1.227 | — | `+0.37 / +0.54 / +0.14` | 1.239 |
| E4 匹配阶段交换 `rand_orth_5` | `+0.16 / +0.05 / +0.11` | 0.011 | — | — | `+0.38 / +0.27 / +0.20` | — |
| **E4 匹配阶段交换全部 `z_op`** | **`+0.82 / +1.28 / +0.85`** | 0.044 | — | — | **`+0.28 / +0.87 / +1.39`** | — |

### 2. 四项直接结论（严格区分冻结分布偏移与因果）
1. **幅值比例并非主要冻结瓶颈（E1）**：缩放至 D3 能量比 `0.74×` 仅带来 Combo `-0.08×10⁻³`、Chain `+0.26×10⁻³` 的极小变化（注意 `demo_in_norm` 会对 768D 做联合归一化，因此冻结策略对单一比例缩放在线不敏感，但不能据此排除训练期比例变化对权重分配的长期影响）。
2. **“Key 路径抑制差异子空间 + Value 保留”的假设未获支持**：在 `W_joint` 和 `W_fine`（$r=16, 32$ 及全部 $\alpha \in \{0, 0.25, 0.5, 0.75, 1.0\}$）上，`K_only` 既**没有改善 Cross MSE10**（`+0.15×10⁻³` Combo / `+0.26×10⁻³` Chain），也**没有提升阶段聚焦**（`StgLift` 反降 `1.227 → 1.218` / `1.239 → 1.234`，仅 Combination `GoalLift` 极微弱上升 `+0.005`）。相反，**`pca_top` 在 Key 路径上的破坏比 Value 路径大 3 倍**（Combo `+1.28` vs `+0.42×10⁻³`；Chain `StgLift` 掉至 `1.219`），说明策略实际依赖高方差主成分做 Key 寻址。
3. **E4 交换实验直接否定局部差异子空间的因果控制力**：在同任务、同阶段示范间交换 `W_joint` 或 `W_fine` 的 $Pz_{\text{op}}$，误差变化与 5-seed 等秩随机正交交换无异（Combo `-0.16 / +0.03` vs Rand `+0.16`；Chain `+0.35 / +0.37` vs Rand `+0.38`）。即便把**整条 `z_op`** 换成另一条同任务示范的同阶段 `z_op`，MSE 增幅也仅 `+0.82×10⁻³`（Combo）/ `+0.28×10⁻³`（Chain），远小于换错示范（`+22.61×10⁻³`）或去示范（`+52.32×10⁻³`）。
4. **原始 E0 暴露出 ReferenceReader 极度平坦的注意力**：完整示范下 `norm_entropy ≈ 0.82`、`correct_stage_lift` 仅 `1.23×–1.24×`、`goal_cell_lift` 仅 `1.07×`，提示真正的瓶颈在阅读器条件寻址而非某低秩子空间干扰。

---

## 六、Phase 0F：条件复用与同背景寻址能力诊断（D3 vs D10-A vs D10-B）

产物：[phase0f_cond_addressing.json](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/phase0f/phase0f_cond_addressing.json)、[table_0f_cond_addressing.csv](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/tables/table_0f_cond_addressing.csv)。

![Phase 0F Conditional Reuse & Addressing](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/figures/fig6_phase0f_cond_addressing.png)

所有三模型在完全相同的 1,024 条 Val Query、相同条件示范索引与相同 DDIM 噪声下评测；Protocol B 严格固定 $K=2$ 块（64 Tokens、相同 `chunk_pos_emb[:, :2]`），且经 RMS 尺度归一化对照验证，所有 $K=2$ 条件误差变化 $\le 0.00005$（完全排除输入尺度混杂）。

### 1. 完整 8 条件与核心对比指标（MSE10 $\times 10^{-3}$；括号内为按轨迹聚类的 95% CI）

| 基准 | 模型 | `C1` 正确完整 | `C2m / C3m` 同轨正/错阶段 | `C4` **同背景错目标** | `C5` 同操作异场景 | `C6_far / C6_near` 同目标异执行 | `C7` 随机 | `C8` 无示范 | `B_C23_sym` 正阶段注意力 (Top-1) | `B_C14_sym` 正目标注意力 (Top-1) |
| :--- | :--- | ---: | :---: | ---: | ---: | :---: | ---: | ---: | :---: | :---: |
| **Combo** | **D3** | 25.72 | 39.30 / 51.82 | 54.70 (`2.13×`) | 39.55 (`ret 63.7%`) | 26.27 / 25.82 (`+0.44` NS) | 63.75 (`2.48×`) | 88.35 | **53.5%** (`59.4%`) | **49.9%** (`49.2%`) |
| **Combo** | **D10-A** | 24.46 | 35.82 / 52.78 | 52.29 (`2.14×`) | 40.82 (`ret 60.5%`) | 25.69 / 24.71 (`+0.99` NS) | 65.87 (`2.69×`) | 76.78 | **53.7%** (`57.7%`) | **50.1%** (`50.5%`) |
| **Combo** | **D10-B** | 25.11 | 38.13 / 52.68 | 54.65 (`2.18×`) | 40.84 (`ret 59.7%`) | 24.78 / 25.90 (`-1.11` NS) | 64.18 (`2.56×`) | 84.73 | **51.8%** (`53.8%`) | **49.6%** (`49.6%`) |
| **Chain** | **D3** | 19.42 | 25.70 / 34.76 | **43.16 (`2.22×`)** | 27.90 (`ret 12.5%` NS) | 19.70 / 19.96 (`-0.26` NS) | 29.11 (`1.50×`) | 66.65 | **52.7%** (`58.4%`) | **52.0%** (`55.7%`) |
| **Chain** | **D10-A** | 19.05 | 25.32 / 33.40 | **46.07 (`2.42×`)** | 28.05 (`ret 11.7%` NS) | 19.88 / 19.26 (`+0.62` NS) | 29.25 (`1.54×`) | 50.74 | **54.7%** (`63.1%`) | **54.0%** (`60.3%`) |
| **Chain** | **D10-B** | 19.12 | 25.20 / 33.79 | **47.56 (`2.49×`)** | 27.13 (`ret 22.9%` NS) | 19.82 / 19.57 (`+0.26` NS) | 29.51 (`1.54×`) | 46.83 | **55.2%** (`62.6%`) | **54.0%** (`59.2%`) |

### 2. 四项关键机制诊断（明确区分表征缺失、结构不可读与视觉捷径）
1. **同背景视觉捷径劫持（最具判别力的发现）**：
   - 在 Goal Chain 上，三模型的 **`C4`（同布局不同任务）均比 `C7`（异布局随机任务）恶化 48%–61%**（D3 `43.2 vs 29.1`、D10-A `46.1 vs 29.3`、D10-B `47.6 vs 29.5`），动作偏移余弦稳定指向错误示范自身动作（`CF_follow_cos = +0.285 ~ +0.306`），但 **Attention Sink 几乎没有拒识反应**（`C4_sink - C1_sink` 仅 `+0.0009` 到 `+0.0026`，Sink 总量仍停留在 `0.4%–1.5%`）。
   - 这直接证明：下游策略**能够读取示范，但高度依赖背景视觉相似性捷径**——只要背景匹配，即使目标与操作完全不同，Reader 也照单全收并大幅拉偏输出；而 D10-A / D10-B 相比 D3 在 `C4` 上受损更重（`+27.0 / +28.4` vs D3 `+23.7`），同时在 `C8`（无示范）上 MSE 更低（`50.7 / 46.8` vs D3 `66.7`），说明 D10 下游策略一边更依赖 Query 先验，一边在同背景干扰下更易被劫持。
2. **同轨迹兄弟块辨别极弱，且早期阶段注意力倒挂**：
   - 位置完全对称的 `B_C23_sym`（同轨迹同背景的 1 正确阶段块 vs 1 错误阶段兄弟块）中，正确阶段块仅分得 **`51.8%–55.2%`** 注意力（虽然因大样本统计显著高于 50%，但效应量极小），导致 Goal Chain 上 `B_C23_sym` 的 MSE（`30.2–31.4`）相比单给正确块（`25.1–25.8`）丢掉了 **60%–81%** 的正确阶段增益。
   - **分阶段拆解揭示深层原因**：在 `descent / release / kin_stage_3 / kin_stage_4`，`B_C23_sym` 正确阶段注意力可达 `60%–70%`（Top-1 `75%–94%`）；但**在 `grasp`（D3 `40.7%` / D10-A `39.1%`）、`kin_stage_1`（`44.5% / 43.7%`）和 `kin_stage_2`（`43.9% / 48.2%`），注意力显著倒挂低于 50%！** 说明当前 Reader 并非根据实时 Query 精确定位对应阶段块，而是**习惯性盯着后期高显著性释放/目标块当全局任务标签用**。这也解释了为何仅给正确阶段块 `C2m` 相比完整示范 `C1` 会大幅恶化（Combo `35.8–39.3` vs `24.5–25.7`；Chain `25.2–25.7` vs `19.1–19.4`）。
3. **跨场景操作复用（`C5`）存在明显基准与阶段不对称**：
   - Combination `DS_SG`（换源位置、保目标）在释放阶段几乎完全复用（D3 `C5=63.0 vs C1=62.9`；D10-A `60.9 vs 57.7`），但在 **`carry` 阶段 D10-A 对源场景变化的敏感度是 D3 的 2.2 倍**（D10-A `10.4 → 21.2` vs D3 `11.2 → 16.1`）。
   - Goal Chain `C5`（异布局同原子操作）在三模型上相对随机 `C7` 均无统计显著增益（D3 `+1.21 [-1.84, +4.45]`、D10-A `+1.19 [-2.30, +4.62]`、D10-B `+2.38 [-0.93, +5.96]`，留存率仅 `12%–23%`），暴露出**在多物体、多阶段复杂场景下，跨场景操作复用仍远弱于整条同任务匹配**。
4. **同目标异局部执行（`C6_far` vs `C6_near`）未显示显著策略敏感性**：
   - 在全部 6 个（模型 × 基准）组合中，`C6_far - C6_near` 均在 `±0.001` 以内且 95% CI 全部跨零（所有 BH-FDR $q \ge 0.25$），与 Phase 0E 的 E4 交换结果完全一致。

---

## 七、对七项最终核心决策问题的明确回答

### 问题 1：D10-A 新增的信息究竟是跨任务差异还是同任务执行残差？
**两者皆有，但存在关键层次分化**。
- 在 chunk 级动态运动学上，D10-A 确实在同任务跨轨迹（`descent_vz` `0.670 → 0.833`、`decel_resid` `0.410 → 0.715`）以及**严格同任务、同阶段内部残差**（`descent_vz` `0.261 → 0.398`、`decel_resid` `0.092 → 0.294`；跨位置留出 `decel_resid` `-0.027 → +0.375`）上均产生大幅真实增益。
- 但在精确释放瞬间的个体轨迹差异（`D6.1 RelMomRes` 与 `PairDiff`）上，核心信息早已存在于 **`z_ctx`**（Val `PairDiff`: `z_ctx 0.249` vs `z_op 0.022`；Unseen-10 `0.387` vs `0.071`），D10-A `z_op` 相对 D3 `z_op` 的增量极小（Val `RMR +0.013`、`PD -0.009`）。

### 问题 2：这些信息是否具有独立的策略控制价值？
**在当前 37.54M 冻结策略与评测范式下，证据不支持其具有独立控制价值**。
- 0E 中交换同任务同阶段示范的 `W_joint / W_fine` $Pz_{\text{op}}$ 引起的动作变化与随机正交交换无异（Combo `ΔMSE10 = -0.00016 / +0.00003` vs Rand `+0.00016`）；甚至整条替换 `z_op` 仅变 `+0.00082`（Combo）/ `+0.00028`（Chain）。
- 0F 中对比同任务执行风格最远与最近示范（`C6_far` vs `C6_near`），三模型 × 双基准全部 6 项检验 95% CI 均跨零（$q_{\text{FDR}} \ge 0.25$）。
- **严谨限定**：上述均为冻结策略上的离线干预与条件对比，不能绝对排除在重训或超高精度精细操作（如亚厘米插孔）下产生边际控制价值，但可明确判定它**不是当前 Combination / Goal Chain 闭环平台期的主要限制因素**。

### 问题 3：是否存在能够稳定分离局部执行与宏观复用信息的低维子空间？
**不存在（针对既有 D10-A 冻结表征）**。
- 0B 显示 `W_fine` / `W_joint` 本质高秩（`erank = 142.2 / 105.5`），方差扩张弥散至全 384D `z_op`（$I-P$ 仍扩张 `1.70×`）并波及共享 `z_ctx`。
- 0C.3 五项双向验证全线未通过：移除 `W_joint` / `W_fine` 甚至有监督 `CCA(r=32)` 后，局部执行信息几乎保留原样；D6.3 `Bal3 SwitchScore` 上移除 `W_joint` 的提升被 `pca_top` 超过（各向异性去均值/主成分白化效应）；Goal Chain `SameBG Margin` 几乎无法通过移除 `z_op` 低维子空间恢复。

### 问题 4：低秩一阶类比是否真正优于直接供体和直接因子替换？
**否，且结论具有决定性**。
- 全部 4 类四元组上，投影余弦远低于 0.30（`W_joint r=32`: `0.060–0.191`），全面败给 `pca_top`（`0.083–0.301`）与/或随机投影。
- 精确误差分解证明减去第三样本 $C$ 带来的模长代价 $\|Py\|^2$ 压倒方向项 $2\langle Px,Py\rangle$，导致所有家族 $G_{M3} \ll 0$（`-25.7` 至 `-39.7`）；直接因子替换 `M4` 不减 $C$ 反而全面为正（`+3.8` 至 `+8.9`）并在完整空间检索和冻结 `forward_pred` 上优于或持平 `M3`。
- 冻结 `forward_pred` 上，`M1`（直接供体 D）与 `M4 (pca_top)` 全面超过 `W_joint M3`。不应再投入显式向量加减类比预训练。

### 问题 5：D10-A 的后半程退化在多大程度上与幅值、子空间干扰、目标读取和局部控制有关？
各因素的实证权重清晰可分：
1. **Combination（`-4.80 pp`；共同抓取 `-7.34 pp`）**：**高度集中在两个 Non-BiB 任务的落点空间偏移与释放碰撞控制**（两项各降 `-33 pp`，占全部 `S→wp` 翻转的 44.6%；120 局配对 `S→wp` 翻转中 **`0/14` 为 `wrong_target_approach`**、`8/14` 为 `near_goal_offset`、`6/14` 为 `release_or_collision`；其余 8 任务合计反而 `+18` 局），同时在 `carry` 阶段对源场景变化的离线敏感度较 D3 翻倍（0F `C5`）。
2. **Goal Chain（表面条件率 `-7.93 pp`）**：**41.9%（`-3.32 pp`）是 177 局更难新样本进入 Step 2 的选择偏差**；`both_step1`（n=672）内的真实配对退化为 **`-4.61 pp`**，与 Step-1 耗时/预算/回退无关，伴随阶段二切换时**第二目标首次正确接近率下降 `-8.09 pp`（$p=0.054$）**，并与 0C.2 中 `[z_ctx, z_op]` 全空间 `SameBG Stage Margin` 骤降（`0.0698 → 0.0408`）及 0F 中 `C4` 同背景错目标劫持加剧（`2.22× → 2.42×`）高度一致。
3. **幅值与低秩子空间干扰**：D10-A 的 `z_op/z_ctx` 能量比确有 `+36%` 漂移（`1.10 → 1.49`），但在冻结策略上单纯缩放 `0.74×`（E1）或切除差分头子空间（E2）均仅产生 `≤ 0.5×10⁻³` 级微小离线变动，不是可事后通过线性投影切除的“单一子空间干扰”（它更像是全局梯度重塑 `z_ctx` 与 `z_op` 几何以及下游联合训练期权衡变化的结果）。

### 问题 6：当前系统是否缺乏上下文条件下的选择性复用能力？
**是的，而且这是 D3、D10-A、D10-B 三代模型共有的最显著结构性短板**。
- 实证清单：(1) Goal Chain 同背景错目标示范 `C4` 的破坏力高达随机跨布局示范 `C7` 的 `1.5–1.6×`（`2.22–2.49×` vs `1.50–1.54×`），且 Sink 几乎不拒识；(2) 长度/位置/尺度严格匹配的同轨迹兄弟块测试 `B_C23_sym` 注意力仅 `51.8%–55.2%`，且早期抓取/搬运阶段注意力倒挂（`39%–48%`）；(3) 完整示范下 `StgLift` 仅 `1.17–1.31×`、`GoalCellLift` 仅 `0.93–1.10×`；(4) Goal Chain 跨场景操作复用 `C5` 相对随机收益不显著（留存率 `12–23%`）。
- 与此同时，0C 证明阶段、容器与运动学信息已经高保真存在于完整 768D `[z_ctx, z_op]` 中（`ContAUC 0.999`、`Stage F1 78–82%`、`xPos R@1 74–78%`）。瓶颈在于**预训练范式一直只做单对跨轨迹局部替换（无同背景兄弟块竞争、无实时 Query 条件选择）**，导致表征并未组织成易于被实时观测按“何时、从哪里、复用什么”来选择性寻址的结构。

### 问题 7：下一阶段最值得投入算力的唯一主线是什么？其最小验证实验与可证伪条件是什么？

#### 唯一主线：**路线 C — D11：上下文条件下的选择性复用（Contextual Selective Reuse）**
放弃显式向量加减（路线 A）与单纯给差分头加低秩约束（路线 B），也暂不叠加未经验证的因子解耦（路线 D）。保持冻结 DINOv2 Reg-B/14、4×4 Patch、16-frame Chunk (stride=4, W=0)、`32×768` 导出接口、纯视觉自监督与 37.54M D2CompactPolicy 完全不变。

#### 核心设计要点（严格防捷径）
1. **多轨迹、多阶段混合候选池**：每条训练 Query 配备一个固定预算 $K_{\text{pool}}$ 的候选 Chunk 池（以完整 `32×768` 表征参与读取），同时包含：(a) 跨轨迹兼容正供体（来自不同场景/轨迹的同操作同阶段 Chunk）、(b) 该正供体的**同背景错误阶段兄弟块**、(c) **与 Query 同背景/同布局但不同操作或不同阶段的强干扰块**（直接斩断 `C4` 背景视觉捷径）。
2. **两帧冻结 DINO Query + 轻量化/可弃置预训练条件阅读器**：用两帧冻结 DINOv2 4×4 Patch 作为 Query（与下游策略 Query 严格对齐）从候选池中条件读取，预测 Query 未来动态靶标。
3. **三条硬性反捷径约束**：
   - **防 Query-only 捷径**：按视觉相似但具有**多种合理未来**的 Query 采样/分桶，保证仅靠 Query 无法低损预测未来动态，必须条件依赖候选池中的兼容操作供体（同时显式监控 `L_future(with_pool) - L_future(query_only)` 净增益）。
   - **防静态背景复制捷径**：强制预测**净动态增量未来靶标**，并在候选池中显式混入同背景错阶段/错目标干扰块，且禁止同轨迹当前块进入候选池。
   - **防预训练 Reader 独自承担寻址**：预训练侧条件 Reader 必须**极简且低容量**（例如单层无参数或浅层共享 QK 缩放点积 + 冻结/弱投影，直接暴露 `[z_ctx, z_op]` 的几何内积给路由梯度，并在训练中施加 Reader dropout / 温度退火），迫使寻址可分性真正沉淀进导出表征 `32×768` 而非藏在丢弃的预训练 Reader 权重里。
   - 严格吸取 D9 / D9.1 教训：**严禁使用基于预测误差的局部替换代价重加权**。

#### 最小验证实验（Minimal Validation Experiment）
- **单变量对照（1 个 5% S5 预训练变体 vs D3-CellReuse 基线）**：
  - 仅在 D3-CellReuse 主干上替换/增设“多轨迹多阶段 + 同背景干扰候选池”的极简点积条件复用目标（先不做 D10 多尺度差分头，也不改 D2CompactPolicy，单一变量归因）。
  - 在启动完整闭环前，先跑本轮建立的 **Phase 0C.2 + Phase 0F 离线快检网关**（耗时 < 15 分钟），通过后再做 1 轮 5% S5 双基准（Combination + Goal Chain）官方 1,000 局闭环评测。

#### 可证伪条件（Falsifiable Pass / Fail Criteria）
1. **表征离线网关（启动下游策略前必须满足）**：
   - Goal Chain `SameBG Stage Margin` 相对 D3（`0.0698` full / `0.0389` `z_op`）**不退化且提升 $\ge +0.015$**，同时保持或提升 `xSc / xObj mAP` 与 `Stage F1`。
   - Combination D6.3 `Bal3 SwitchScore` 保持 $\ge 1.19$（不低于 D3）且 `Container AUROC ≥ 0.995`。
   - 预训练侧条件注意力在留出 Val 候选池上对跨轨迹兼容正供体的分配权重显著高于同背景错阶段兄弟块（提升 $\ge +15\text{ pp}$）。
2. **下游冻结策略 Phase 0F 网关（启动闭环前必须满足）**：
   - 严格对称 `B_C23_sym` 正确阶段注意力份额从 D3 的 `52.7%–53.5%` 提升至 **$\ge 62\%$**，且消除 `grasp / kin_stage_1` 低于 50% 的倒挂。
   - Goal Chain 同背景错目标劫持比 `C4 / C7` 从当前的 `1.48×–1.61×` 降至 **$\le 1.20×$**（或 Sink 拒识率显著上升），同时 Goal Chain `C5` 跨场景操作复用相对随机的 95% CI 严格大于零。
3. **闭环最终判定（官方 N = 1,000 配对检验）**：
   - Combination 与 Goal Chain 均无显著退化，且至少一项主指标相对 D3-CellReuse（Combo `44.6%` / Chain `52.7%`）取得**配对 McNemar $p < 0.05$ 且 $\ge +3.0\text{ pp}$ 的稳定净提升**，且 Goal Chain `both_step1` 阶段二转化率显著提升。
   - **明确证伪退出条件**：若最小验证中极简条件读取未能同时改善 `SameBG Margin` 与 `B_C23_sym` / `C4` 抗劫持（例如表征网关通过但下游 D2CompactPolicy 仍把 `C23` 压回 ~53%），则说明瓶颈不在冻结表征而在**下游策略自身训练时的单示范架构（无同背景负例 / 仅单条示范）**，届时应停止继续在 Encoder 预训练侧加复杂度，转而重新审视问题设定或下游条件化协议。

---

## 附录：完整复现代码、数据表与可视化清单

- **可复现代码**：
  - [__init__.py](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/__init__.py)
  - [phase0a_closed_loop_audit.py](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/phase0a_closed_loop_audit.py) & [phase0a_chain_telemetry.py](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/phase0a_chain_telemetry.py)
  - [phase0b_subspace_diag.py](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/phase0b_subspace_diag.py)
  - [phase0c_separability.py](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/phase0c_separability.py)
  - [phase0d_analogy_reuse.py](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/phase0d_analogy_reuse.py)
  - [phase0e_policy_interv.py](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/phase0e_policy_interv.py)
  - [phase0f_cond_addressing.py](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/phase0f_cond_addressing.py)
  - [analyze_and_plot.py](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/analyze_and_plot.py)
- **结构化 JSON 与总汇总**：
  - [d10_1_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/d10_1_summary.json)
  - [phase0a_closed_loop_audit.json](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/phase0a/phase0a_closed_loop_audit.json) / [phase0a_chain_telemetry_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/phase0a/phase0a_chain_telemetry_summary.json)
  - [phase0b_subspace_diag.json](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/phase0b/phase0b_subspace_diag.json)
  - [phase0c_separability.json](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/phase0c/phase0c_separability.json)
  - [phase0d_analogy_reuse.json](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/phase0d/phase0d_analogy_reuse.json)
  - [phase0e_policy_interv.json](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/phase0e/phase0e_policy_interv.json)
  - [phase0f_cond_addressing.json](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/phase0f/phase0f_cond_addressing.json)
- **CSV 表格（8 份）**：
  - [table_0a_combo_tasks.csv](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/tables/table_0a_combo_tasks.csv) / [table_0a_chain_audit.csv](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/tables/table_0a_chain_audit.csv)
  - [table_0b_subspace_svd.csv](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/tables/table_0b_subspace_svd.csv) / [table_0c_separability.csv](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/tables/table_0c_separability.csv)
  - [table_0d_analogy_vs_swap.csv](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/tables/table_0d_analogy_vs_swap.csv) / [table_0e_policy_interventions.csv](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/tables/table_0e_policy_interventions.csv)
  - [table_0f_cond_addressing.csv](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/tables/table_0f_cond_addressing.csv) / [table_multiple_testing_fdr.csv](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/tables/table_multiple_testing_fdr.csv)
- **可视化图表（6 张）**：
  - [fig1_phase0a_closed_loop_audit.png](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/figures/fig1_phase0a_closed_loop_audit.png)
  - [fig2_phase0b_subspace_geometry.png](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/figures/fig2_phase0b_subspace_geometry.png)
  - [fig3_phase0c_separability.png](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/figures/fig3_phase0c_separability.png)
  - [fig4_phase0d_analogy_vs_swap.png](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/figures/fig4_phase0d_analogy_vs_swap.png)
  - [fig5_phase0e_kv_interventions.png](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/figures/fig5_phase0e_kv_interventions.png)
  - [fig6_phase0f_cond_addressing.png](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/figures/fig6_phase0f_cond_addressing.png)
