# D5.1 — Dual-Scale Query Conditioning 实验报告

## 1. 实验摘要与核心结论

在 D5 中，将下游策略的 Query 从 `4×4`（64 tokens）直接提升至 `16×16`（1,024 tokens）并改用 `Conv2d(k=4, s=4)` 视觉直连后，D3-CellReuse 的 Combination N=1,000 成功率从 `44.6%` 降至 `32.8%`（`-11.8 pp`），`wb`（`14 → 61`）与 `ng`（`55 → 204`）大幅增加，`Wrong/Cross`（`1.878x → 1.571x`）与 `NoDemo/Cross`（`3.428x → 2.392x`）同步下滑。

D5.1 在严格固定冻结 **D3-CellReuse Demo Encoder** 与已有 `32×768` 缓存、复用 D5 共享 `16×16` Query 特征（通过原始 `4×4` 自适应平均池化还原 Q4）、保持 `ConditionalUnet1D`（27.34M）、纯扩散损失 `L_diff`、5% S5 数据划分与训练预算不变的前提下，完成了：
1. **代码核查与 Q4 路径等价性验证**（[audit_parity.py](file:///data2/huangxiangyun/project/icl/exp_d/d5_1/audit_parity.py)）；
2. **零训练 `h_part` 幅值缩放归因诊断**（`1.0` vs `0.65`，[diag_h_scale.py](file:///data2/huangxiangyun/project/icl/exp_d/d5_1/diag_h_scale.py)）；
3. **三组受控实验臂**（Arm A HighRes Reader Only、Arm B HighRes Skip Only、Arm C Demo-Conditioned Local Detail），与历史 D3-CellReuse（Q4×4）和 D5-CellReuse（Q16×16）构成完整 `2×2` 因子分解 + 双尺度局部读取对比。

### 对四个核心问题的明确回答

1. **D5 退化主要来自 Reader、Visual Skip，还是两者交互？**
   - **主因是 HighRes Visual Skip（`16×16` `Conv2d(4×4, s=4)`），辅以两者叠加在错抓（`wb`）与示范敏感度上的负向交互；单独升级 Reader 至 `16×16` 不会导致总体 SR 退化。**
   - 在 Combination N=1,000 配对 `2×2` 分解中：引入 16×16 Visual Skip 的主效应在 Q4 Reader 下为 **`-13.9 pp`**（D3 `44.6%` → Arm B `30.7%`，McNemar `p = 6.5e-13`），在 Q16 Reader 下为 **`-12.2 pp`**（Arm A `45.0%` → D5 `32.8%`，`p = 4.3e-11`），均伴随 `h_part/z_part` 标准差比暴涨 2–3 倍（`0.475 → 1.417`、`0.284 → 0.943`）以及 `ng` 激增（`55 → 206`、`121 → 204`）。相对地，单独升级 Reader 至 16×16（Arm A）总体 SR 为 `45.0%`（vs D3 `+0.4 pp`，`p = 0.86`），但引入了更高的 `ng`（`55 → 121`）与注意力熵（`4.028 → 4.400`）。两者叠加（D5）进一步放大错碗抓取（`wb`：D3 `14`、Arm A `8`、Arm B `37` → D5 `61`）并拉低 `Wrong/Cross`（`1.571x`）与 `NoDemo/Cross`（`2.392x`）。

2. **高清视觉是否真正改善了精细放置？**
   - **存在真实局部改善，但高度依赖接入方式与任务几何：**
     - **直接 16×16 空间 skip（Arm B / D5）** 显著改善了最困难的**套碗（Bowl-in-Bowl）条件放置成功率**（D3 `13.47%` → D5 `20.47%` / Arm B `20.69%`，Arm B 套碗总体 SR `18.00%` 居五组最高；120-ep 物理诊断中 `near_goal_offset` 由 `25 → 5/12`、`released_too_high` 由 `10 → 3/2`），但代价是非套碗任务因视觉捷径崩塌 `-21.9 pp`（`58.0% → 36.1%`）。
     - **16×16 Reader（Arm A）** 将总体抓后条件 SR 提升至五组最高（`51.19%`，非套碗条件 SR `70.05%`，`wp` 由 `485 → 421`），120-ep 中 `near_goal_offset` 降至 `11`、抓后平均释放偏移降至 `5.33 cm`（D3 `5.67 cm`），但碰撞推倒目标容器上升（`knock: 7 → 16`）且套碗增益微弱（`13.33% → 14.33%`）。
     - **Arm C（Demo 条件化局部细节）** 显著提升非套碗 SR（`58.00% → 62.71%`，`+4.71 pp`，`p = 0.049`），120-ep 物理诊断中 `near_goal_offset` 减半（`25 → 11`）、过高释放近乎清零（`released_too_high: 10 → 1`）、条件 SR 达 `49.09%`（D3 `38.74%`），但**未能改善套碗放置**（`11.33%` vs D3 `13.33%`，尽管套碗抓取率达 `100%`）。

3. **Demo 条件化高清读取（Arm C）能否同时恢复示范跟随与局部控制？**
   - **在 Combination 单阶段空间组合上成立，但在 Goal Chain 长程两阶段任务上仅部分恢复：**
     - Combination 上，Arm C 将 `h/z` 标准差比稳控在 `0.454`（与 D3 `0.475` 一致），完全恢复并超过 D3 的示范跟随指标（`Wrong/Cross = 1.975x`、`NoDemo/Cross = 3.591x`、`wb = 4/1000` 为全组最低、`ng = 53/1000`），总体 SR 达到 **`47.3%`**（`+2.7 pp` vs D3，`+14.5 pp` vs D5）。关闭高清残差导致 Combination 配对 SR 显著下降 **`-9.6 pp`**（`p = 2.3e-5`）。但机制消融也表明：同视角 16 粗格的局部读取 Query 余弦相似度偏高（`0.6555`），打乱同视角粗格 Query 闭环未掉点（`+1.0 pp`，`p = 0.725`），说明 Arm C 的主要收益来自**幅值受控的零均值高频细节残差**，其空间特异的 Demo 门控寻址作用仍较温和。
     - Goal Chain 上，Arm C 将 `CF_DFR` 从 D5 的 `39.2%` 提升至 **`45.0%`** 且消除原任务泄漏（`OrigSR: 0.4% → 0.0%`），但总体 SR（`44.4%`）仍显著落后于 D3（`52.7%`，`-8.3 pp`，`p = 6.7e-6`），主要表现为 `step1_only_timeout` 增加（`206 → 288`）与 `NoDemo/Cross` 偏低（`2.874x` vs D3 `3.433x`）。

4. **是否值得将双尺度 Query 作为后续统一下游架构？**
   - **当前版本尚不建议直接作为跨任务统一下游架构；统一基线仍应以 D3 Q4 为准，双尺度思路值得在解决两项结构瓶颈后再迭代验证。**
   - 原因：(a) 直接 16×16 Visual Skip（Arm B / D5）已证伪；(b) 直接 16×16 Reader（Arm A）训练慢 4.5 倍、显存近翻倍（47.8 GiB）却仅在 Combination 上与 D3 持平（`+0.4 pp`）；(c) 轻量双尺度 Arm C（仅 `+0.153M` 参数、训练 `8.95 it/s`）在 Combination 上显著优于 D5 并小幅领先 D3（`47.3%` vs `44.6%`），但因 Goal Chain 退化 `-8.3 pp` 且未攻克套碗精细对齐，不满足“统一架构”门槛。后续若继续双尺度，应将局部高频细节与承载长程阶段状态的 `z_ref` 解耦（避免稀释长程阶段转换），并提升亚格几何表达以改善套碗。

---

## 2. 严格控制与实现核查（Parity Audit）

完整核查脚本与结果见 [audit_parity.py](file:///data2/huangxiangyun/project/icl/exp_d/d5_1/audit_parity.py) 与 [audit_parity.json](file:///data2/huangxiangyun/project/icl/exp_d/d5_1/outputs/diagnostics/audit_parity.json)：

| 核查项 | 验证方法与结果 | 结论 |
|---|---|---|
| Token reshape 与粗格分块 | `pool_16x16_to_4x4(obs16)` 与 `split_16x16_to_cells(obs16).mean(dim=2)` 逐元素对比，最大绝对误差 `1.79e-7`；全部 `64 × 16` 亚格坐标 `(frame, cam, Y, X, dy, dx)` 逐一核对完全匹配 | 无对齐 bug |
| 相机/时间顺序 | D3、D5、D5.1 统一为 `dim1 = [t-1, t]`、`dim2 = [agentview, eye_in_hand]`，展平 4 视角顺序一致为 `(t-1,av), (t-1,eh), (t,av), (t,eh)` | 一致 |
| 位置编码与插值 | `_interp_2d_pos_grid(pos_4x4, target_grid=4)` 恒等误差 `0.0`；D5.1 Q4 路径直接跳过插值复用原始 `(4,4,4,384)` | 一致 |
| Conv2d 空间对齐 | 将 D3 `Linear(768, 12)` 权重均分填入 `Conv2d(768, 12, k=4, s=4)` 卷积核（`W/16`），与 `Linear(avg_pool)` 输出最大误差 `1.43e-6`（关闭 TF32） | 空间与通道严格对齐 |
| `h_proj` / `z_proj` 参数量 | D3：`z_projs = 18,480`、`h_projs = 36,912`（合计 `56,928`）；D5：`z_projs = 294,960`、`h_projs = 589,872`（合计 `886,368`，**均扩大 16×**） | `h_projs` 扩张 `+553K` 为捷径隐患 |
| **Q4 路径与原始 D3 一致性** | 将 `d3_cell_reuse/combination/seed42/best.pt` 权重精确加载至 `D51DualScalePolicy(arch_mode="q4_parity")`，同验证批、同扩散噪声与 DDIM 初噪下对比：`h_q_raw / h_q_reader / z_ref / weights / global_cond / diff_loss / action_10d` 在 `fp32` 与 `bf16` 下最大绝对误差均为 **`0.0`** | **逐比特完全一致** |

**基线特征幅值差异（Combination Val-1024，同缓存评估）**：
- **D3-CellReuse**：`z_part std = 2.580`，`h_part std = 1.225`，**`h/z std = 0.475`**（L2 范数比 `0.440`），Reader 4 层平均注意力熵 `4.028`，sink `0.0012`。
- **D5-CellReuse**：`z_part std = 3.880`，`h_part std = 3.658`（扩大 **3.0×**），**`h/z std = 0.943`**（扩大 **2.0×**，L2 范数比 `0.876`），Reader 平均注意力熵 `4.337`，sink `0.0018`。

---

## 3. 零训练 `h_part` 幅值缩放诊断

使用已有 D5-CellReuse Combination checkpoint（[best.pt](file:///data2/huangxiangyun/project/icl/exp_d/d5/outputs/policies/d5_cell_reuse/combination/seed42/best.pt)），仅在 `global_cond = cat([z_part, scale * h_part])` 融合前缩放 `h_part`，在 `N=200` 固定配对场景（10 任务 × 10 布局 × `{default, shifted}`，`seed_base=2000`）进行小规模闭环与 Val-1024 离线诊断（[h_scale_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d5_1/outputs/diagnostics/h_scale_diag/h_scale_summary.json)）：

| `h_part` 缩放 | `h/z` std | Val MSE10 | Wrong/Cross | NoDemo/Cross | N=200 SR (def / shf) | 条件 SR | `wp` | `wb` | `ng` | 套碗 SR (cSR) | 非套碗 SR (cSR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.00`（原 D5） | `0.928` | `0.02581` | `1.571x` | `2.392x` | `32.5%` (`35.0 / 30.0`) | `40.37%` | `82` | `14` | `39` | `20.0%` (`28.57%`) | `37.86%` (`44.54%`) |
| `0.65`（零训练） | `0.603` | `0.03112` | `1.522x` | `2.451x` | `33.0%` (`34.0 / 32.0`) | `36.67%` | `106` | **`8`** | **`20`** | `13.3%` (`14.81%`) | **`41.43%`** (`46.03%`) |

**归因观察**：
- 在不重新训练的情况下，仅将 `h_part` 乘 `0.65`，**`ng` 几乎腰斩（`39 → 20`，`-49%`）、`wb` 下降 `43%`（`14 → 8`），`wb + ng` 合计由 `53 → 28`**；配对转移显示 `17` 条 `ng` 与 `7` 条 `wb` 转为成功抓取进入放置阶段（另有 `6` 条 `ng` 直接转为成功）。
- 同时，零训练分布偏移使 `23` 条成功样本退回 `wp`（主要集中在套碗，套碗条件 SR 从 `28.57% → 14.81%`），而**非套碗 SR 直接回升 `+3.57 pp`**（`37.86% → 41.43%`）。这提前指明：过大的 `h_part` 幅值直接诱发 `wb/ng` 失控，但也承载了套碗的亚格几何信息。

---

## 4. Combination 主实验结果（5% S5，20K steps，官方 N=1,000 配对闭环）

所有结果汇总于 [d5_1_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d5_1/outputs/d5_1_summary.json)。

### 4.1 闭环主表与拆分统计（N=1,000）

| 模型 | Reader / Skip | Default (500) | Shifted (500) | **Pooled SR (1000)** | 抓后条件 SR | `wp` | `wb` | `ng` | 套碗 SR / cSR (300) | 非套碗 SR / cSR (700) | CF (200) | NoDemo (200) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **D3-CellReuse** | Q4 / Q4 Linear | `48.2%` | `41.0%` | **`44.6%`** | `47.20%` | `485` | `14` | `55` | `13.33% / 13.47%` | `58.00% / 62.65%` | `1.0%` | `0.0%` |
| **D5-CellReuse** | Q16 / Q16 Conv | `33.8%` | `31.8%` | **`32.8%`** | `41.21%` | `407` | `61` | `204` | `14.67% / 20.47%` | `40.57% / 48.88%` | `0.5%` | `0.5%` |
| **Arm A (HR-Reader)** | Q16 / Q4 Linear | `45.6%` | `44.4%` | **`45.0%`** | **`51.19%`** | **`421`** | `8` | `121` | `14.33% / 14.43%` | `58.14% / 70.05%` | `0.5%` | `0.0%` |
| **Arm B (HR-Skip)** | Q4 / Q16 Conv | `30.0%` | `31.4%` | **`30.7%`** | `38.66%` | `450` | `37` | `206` | **`18.00% / 20.69%`** | `36.14% / 47.47%` | `2.5%` | `0.0%` |
| **Arm C (LocalDetail)** | Q4+64D / Q4 Linear | **`48.8%`** | **`45.8%`** | **`47.3%`** | `49.95%` | `470` | **`4`** | **`53`** | `11.33% / 11.33%` | **`62.71% / 67.85%`** | `3.0%` | `0.0%` |

### 4.2 关键配对检验（Exact McNemar + 95% Bootstrap CI）

| 对比组 | Pooled Δpp (N=1000) | 95% CI | McNemar `p` | 套碗 Δpp (N=300, `p`) | 非套碗 Δpp (N=700, `p`) |
|---|---:|---|---:|---:|---:|
| **Arm A vs D3** | `+0.4 pp` | `[-3.0, +3.9]` | `0.865` | `+1.00 pp` (`0.795`) | `+0.14 pp` (`1.000`) |
| **Arm A vs D5** | **`+12.2 pp`** | `[+8.7, +15.8]` | `4.3e-11` | `-0.33 pp` (`1.000`) | **`+17.57 pp`** (`3.1e-13`) |
| **Arm B vs D3** | **`-13.9 pp`** | `[-17.6, -10.2]` | `6.5e-13` | `+4.67 pp` (`0.103`) | **`-21.86 pp`** (`1.7e-18`) |
| **Arm B vs D5** | `-2.1 pp` | `[-5.7, +1.4]` | `0.273` | `+3.33 pp` (`0.275`) | `-4.43 pp` (`0.065`) |
| **Arm C vs D3** | `+2.7 pp` | `[-0.7, +6.2]` | `0.140` | `-2.00 pp` (`0.461`) | **`+4.71 pp`** (`0.049`) |
| **Arm C vs D5** | **`+14.5 pp`** | `[+11.1, +17.9]` | `2.8e-16` | `-3.33 pp` (`0.203`) | **`+22.14 pp`** (`5.5e-22`) |
| **Arm C vs Arm A** | `+2.3 pp` | `[-1.1, +5.7]` | `0.196` | `-3.00 pp` (`0.281`) | **`+4.57 pp`** (`0.043`) |
| **Arm C vs Arm B** | **`+16.6 pp`** | `[+12.9, +20.3]` | `9.4e-18` | `-6.67 pp` (`0.021`) | **`+26.57 pp`** (`4.0e-27`) |

*(注：Arm C 相对 D3 在 `shifted` 协议上提升 `+4.8 pp`，95% CI `[0.0, +9.6]`，`p = 0.058`。)*

### 4.3 离线指标与表征诊断（Combination Val-1024）

| 模型 | Best Step | Val Cross MSE10 | Wrong/Cross | NoDemo/Cross | Mean Attn Entropy | Val Sink | `h_part/z_part` std 比 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **D3-CellReuse** | 16,000 | `0.02577` | `1.878x` | `3.428x` | `4.028` | `0.0012` | `0.475` |
| **D5-CellReuse** | 16,000 | `0.02581` | `1.571x` | `2.392x` | `4.337` | `0.0018` | **`0.943`** |
| **Arm A (HR-Reader)** | 20,000 | `0.02490` | `1.833x` | `2.732x` | `4.400` | `0.0078` | `0.284` |
| **Arm B (HR-Skip)** | 14,000 | **`0.02361`** | `1.864x` | **`4.272x`** | `4.117` | `0.0011` | **`1.417`** |
| **Arm C (LocalDetail)** | 16,000 | `0.02477` | **`1.975x`** | `3.591x` | `4.188` | `0.0023` | `0.454` |

**重要诊断启示**：Arm B 拥有全组最低的离线 Val MSE10（`0.02361`）和最高的 `NoDemo/Cross`（`4.272x`），却在闭环上表现最差（`30.7%`）。这是因为 `16×16` `Conv2d` Visual Skip（590K 参数、`h/z = 1.417`）在教师强制的单步离线验证分布上极具拟合力，但在闭环自回归 rollout 中遇到轻微视觉分布漂移时极度脆弱，造成大量接近/抓取失败（`ng = 206`）与错抓（`wb = 37`）。相反，**`h_part/z_part` 标准差比是否暴涨至 `~1.0+` 精准对应闭环崩塌**（D5 `0.943` → `32.8%`，Arm B `1.417` → `30.7%`；而 D3 `0.475`、Arm A `0.284`、Arm C `0.454` 均保持 `44.6%–47.3%`）。

---

## 5. Arm C 局部读取诊断与消融分析

### 5.1 门控幅值与残差贡献
- **Combination（best step 16,000）**：`detail_gate` 从初值 `0.05` 平滑收敛至 **`0.1911`**；门控后高清残差与粗格 `z_ref` 的标准差比为 **`0.218`**（L2 范数比 `0.216`）；局部 16 亚格注意力熵 `2.469`（均匀上限 `ln(16)=2.773`），最大权重均值 `0.1982`（为均匀分布 `0.0625` 的 `3.17×`）。
- **Goal Chain（best step 32,178）**：`detail_gate = 0.2036`，`delta/z std = 0.221`，局部注意力熵 `2.474`，最大权重均值 `0.1948`。

### 5.2 Combination 离线与闭环消融（[arm_c_local_query_mech.json](file:///data2/huangxiangyun/project/icl/exp_d/d5_1/outputs/diagnostics/arm_c_local_query_mech.json)）

| 消融条件 | Val-1024 Cross MSE10 (相对变化) | 闭环配对 SR (N=500, def / shf) | 配对 Δpp (vs 完整 Arm C) | McNemar `p` |
|---|---:|---:|---:|---:|
| **完整 Arm C** | `0.02478` (`0.0%`) | `48.2%` (`49.2 / 47.2`) | — | — |
| **关闭高清残差 (`disable_local_detail`)** | `0.02705` (**`+9.16%`**) | **`38.6%`** (`37.6 / 39.6`) | **`-9.6 pp`** (`[-13.8, -5.2]`) | **`2.3e-5`** |
| **打乱同视角 16 粗格 Query (`shuffle_cell`)** | `0.02587` (`+4.40%`) | `49.2%` (`48.8 / 49.6`) | `+1.0 pp` (`[-3.4, +5.4]`) | `0.725` |
| **视角均值 Query (`view_mean_q`)** | `0.02619` (`+5.70%`) | — | — | — |
| **跨样本打乱 Query (`shuffle_batch`)** | `0.02572` (`+3.80%`) | — | — | — |
| **错误 Demo 局部 Query (`wrong_demo_q`，主 `z_ref` 不变)** | `0.02501` (`+0.95%`) | — | — | — |

**机制解释**：
- 关闭高清残差使 Combination 闭环显著掉点 **`-9.6 pp`**（Goal Chain 配对 N=200 关闭残差同样掉点 **`-10.0 pp`**，`46.5% → 36.5%`，`p = 0.0187`），证明策略确实依赖该轻量高频分支。
- 然而，同视角 16 粗格间 `q_local` 的平均余弦相似度高达 **`0.6555`**（高于 `z_ref` 本身的 `0.5801`），且同粗格在真/错 Demo 下的 `q_local` 相似度达 **`0.9043`**（源于 Pre-LN Decoder 残差流中较强的查询视觉基底）。因此打乱同视角 16 粗格 Query 在闭环中仍保留了大部分共享的高频局部细节提取能力（甚至在套碗子集意外出现轻微波动 `17.3%`）。这说明当前 64D 局部读取器本质上是一个**幅值受控的零均值高频细节提取器 + 轻度 Demo/空间调制**，尚未形成高度空间特异的 Demo 条件化寻址。

---

## 6. 放置物理诊断（复用 D4.3.1 120-ep 分层评测）

复用 `exp_d/d4_3_1` 的 120-episode 物理评测协议（10 任务 × 12 布局：6 `default` + 6 `shifted`）与 6 分类 `refine_wp_subcat` 分类器：

| 模型 | 120-ep SR / cSR | `succ / wp / wb / ng` | `near_goal_offset` | `rel_or_col` | `knock` / `tip` / `bounce` | `released_too_high` | `perch/snag` | 抓后释放偏移 `relXY` (cm) | 释放高度余量 `z_excess` (cm) | 目标位移 `goal_disp` (cm) | 成功 `relXY` (cm) |
|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **D3-CellReuse** | `35.8% / 38.7%` | `43 / 66 / 2 / 9` | `25` | `33` | `7 / 2 / 5` | `10` | `9` | `5.67` | `6.12` | `0.88` | `2.51` |
| **D5-CellReuse** | `32.5% / 41.1%` | `39 / 49 / 7 / 25` | **`5`** | `32` | `12 / 4 / 7` | `3` | `6` | `7.76` | `6.54` | `1.28` | `2.96` |
| **Arm A (HR-Reader)** | `35.8% / 42.2%` | `43 / 57 / 2 / 18` | `11` | `39` | **`16`** / `2 / 9` | `7` | `5` | **`5.33`** | **`5.42`** | `1.59` | `3.19` |
| **Arm B (HR-Skip)** | `30.0% / 37.9%` | `36 / 54 / 5 / 25` | `12` | `31` | `8 / 4 / 13` | `2` | `4` | `6.17` | `5.71` | `0.90` | `3.31` |
| **Arm C (LocalDetail)** | **`45.0% / 49.1%`** | **`54`** `/ 55 / 1 / 10` | `11` | `35` | `11 / 6 / 11` | **`1`** | `6` | `7.12` | `6.22` | `1.02` | **`2.50`** |

**物理诊断要点**：
1. **横向大偏移（`near_goal_offset`）与过高释放（`released_too_high`）普遍被高清信息缓解**：所有引入 16×16 信息的四组模型都将 `near_goal_offset` 从 D3 的 `25` 压降至 `5–12`；Arm B（`2`）、D5（`3`）与 Arm C（`1`）大幅减少了过高释放（D3 为 `10`）。
2. **新瓶颈转向边缘碰撞与弹跳（`knock / tip / bounce`）**：D3 三项合计 `14`，而 D5（`23`）、Arm B（`25`）、Arm A（`27`）、Arm C（`28`）均上升。特别是 Arm C 虽然将成功释放精度保持在 `2.50 cm`、显著减少过高释放（`10 → 1`）并推动整体 120-ep 条件 SR 升至 `49.1%`（`+10.4 pp` vs D3），但在需要极高精度避碰的套碗场景仍容易发生碗沿刮碰/弹跳（`tip=6, bounce=11`）。

---

## 7. Goal Chain 扩展验证（Arm C，32,178 steps，N=1,000 + CF_DFR）

基于 Combination 最优表现（`47.3%`），将 **Arm C** 扩展至 Goal Chain 完整训练与闭环评测：

| 模型 | Best Val MSE10 | Wrong/Cross | NoDemo/Cross | Attn Entropy | Sink | `h/z` std | **Pooled SR (1000)** | Default / Shifted | **CF_DFR (500)** | CF OrigSR | NoDemo | `s1_to / grasp_no_sg / s1_reg / ng` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **D3-CellReuse** | `0.01941` | `1.474x` | `3.433x` | `4.418` | `0.0028` | `0.452` | **`52.7%`** | `53.4 / 52.0` | **`53.8%`** | `0.0%` | `0.0%` | `206 / 227 / 30 / 6` |
| **D5-CellReuse** | `0.01963` | `1.261x` | `1.886x` | `4.698` | `0.0059` | `1.053` | `44.8%` | `44.8 / 44.8` | `39.2%` | `0.4%` | `0.0%` | `312 / 189 / 32 / 15` |
| **Arm C (LocalDetail)** | `0.01947` | `1.447x` | `2.874x` | `4.591` | `0.0037` | `0.504` | `44.4%` | `44.4 / 44.4` | **`45.0%`** | **`0.0%`** | `0.0%` | `288 / 232 / 20 / 15` |

- **配对统计**：Arm C vs D3 为 `-8.3 pp`（95% CI `[-11.9, -4.6]`，`p = 6.7e-6`）；Arm C vs D5 为 `-0.4 pp`（`p = 0.87`），但在反事实示范跟随 `CF_DFR` 上较 D5 恢复 **`+5.8 pp`**（`39.2% → 45.0%`）且 `OrigSR = 0.0%`。
- **消融验证（Goal Chain N=200 配对）**：关闭 Arm C 的局部高清残差使 Goal Chain SR 由 `46.5%` 降至 `36.5%`（`-10.0 pp`，`p = 0.019`），离线 Val MSE10 由 `0.01947` 升至 `0.02260`（`+16.1%`）。
- **退化归因**：尽管 Arm C 避免了 D5 的 `h/z` 失衡（`0.504` vs `1.053`），但将局部查询帧高频细节残差直接注入承载长程示范信息的 `z_ref`（`delta/z = 0.221`），导致模型在多阶段状态切换上较 D3 更易停留在阶段 1 超时（`step1_only_timeout: 206 → 288`，抽屉与柜顶两阶段任务降幅最明显：`open_top_drawer 66% → 51%`、`open_middle_drawer 68% → 56%`、`cream_cheese_cabinet_wine_bowl 60% → 42%`），同时 `NoDemo/Cross` 从 `3.433x` 降至 `2.874x`。

---

## 8. 参数量、显存、训练速度与推理延迟（Combination）

| 模型 | 可训练参数量 | 相对 D3 增量 | 训练峰值显存 | 训练速度 | 20K 耗时 | B=1 DINOv2 (ms) | B=1 Policy (ms) | **B=1 总延迟 (ms)** | 训练 GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **D3-CellReuse** | `37,539,051` (37.54M) | — | `11.51 GiB` *(Q4 缓存)* | `4.62 it/s` | `72.9 m` | `8.06` | `82.42` | **`90.45`** | RTX 6000D *(历史)* |
| **D5-CellReuse** | `38,368,491` (38.37M) | `+0.829M` | `48.38 GiB` | `1.84 it/s` | `183.6 m` | `8.12` | `84.35` | `92.48` | RTX 6000D |
| **Arm A (HR-Reader)** | `37,815,531` (37.82M) | `+0.276M` | `47.76 GiB` | `1.94 it/s` | `173.8 m` | `7.87` | `80.29` | **`88.15`** | RTX 6000D (GPU 3) |
| **Arm B (HR-Skip)** | `38,092,011` (38.09M) | `+0.553M` | `26.33 GiB` | `7.07 it/s` | `48.3 m` | `8.09` | `84.99` | `93.05` | RTX 6000D (GPU 4) |
| **Arm C (LocalDetail)** | `37,691,660` (37.69M) | **`+0.153M`** | `26.48 GiB` | **`8.95 it/s`** | **`38.5 m`** | `8.30` | `87.45` | `95.72` | RTX PRO 6000 (GPU 6) |

*(注：Arm B/C 峰值显存中 `14.90 GiB` 为常驻 GPU 的 `16×16` Query 缓存；B=1 延迟均在 `med_demo_steps=13`（416 demo tokens）匹配口径下实测，DDIM-16 占推理延迟主体 `~80–87 ms`，因此各构型在线控制延迟差距在 8% 以内。)*

---

## 9. 产物索引

- 核心实现：[exp_d/d5_1/policy.py](file:///data2/huangxiangyun/project/icl/exp_d/d5_1/policy.py)、[exp_d/d5_1/train_policy.py](file:///data2/huangxiangyun/project/icl/exp_d/d5_1/train_policy.py)、[exp_d/d5_1/eval_cl.py](file:///data2/huangxiangyun/project/icl/exp_d/d5_1/eval_cl.py)、[exp_d/d5_1/eval_wp_breakdown.py](file:///data2/huangxiangyun/project/icl/exp_d/d5_1/eval_wp_breakdown.py)
- 单元测试：[exp_d/d5_1/tests/test_d51_policy.py](file:///data2/huangxiangyun/project/icl/exp_d/d5_1/tests/test_d51_policy.py)
- 审计与诊断数据：[audit_parity.json](file:///data2/huangxiangyun/project/icl/exp_d/d5_1/outputs/diagnostics/audit_parity.json)、[h_scale_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d5_1/outputs/diagnostics/h_scale_diag/h_scale_summary.json)、[arm_c_local_query_mech.json](file:///data2/huangxiangyun/project/icl/exp_d/d5_1/outputs/diagnostics/arm_c_local_query_mech.json)、[baselines_extra.json](file:///data2/huangxiangyun/project/icl/exp_d/d5_1/outputs/diagnostics/baselines_extra.json)
- 汇总统计：[d5_1_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d5_1/outputs/d5_1_summary.json)
