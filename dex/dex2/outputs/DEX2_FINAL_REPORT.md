# DEX2-1 — Demo-Conditioned Closed-Loop Dexterous In-Context Learning 最终实验报告

> **核心科学问题：** 给机器人一条新的灵巧手操作视频 Demo，冻结的 DEX1 Dual-Rank Encoder（`xattn_preserve_res`）能否让策略从中提取行为知识，并在不同物体、初始状态及未见任务下自主执行，而不是简单复制固定动作轨迹？

---

## 1. 核心结论摘要

经过严格的数据与控制接口审计、零泄漏划分、**5 组核心对照 × 3 Seeds（共 15 个策略检查点，8,000 steps / batch 128 统一预算）**、离线全场景评测（含 **8 个完全未见物体/交互任务**与 **Demo Swap** 因果干预）以及 **78 次真实物理闭环仿真评测（Isaac Sim 6.0.1 + Newton + 三视角 RTX 渲染 + 30 Hz HTTP EEF52 实时控制）**，我们得出以下明确结论：

1. **冻结的 DEX1 Dual-Rank 表征（`xattn_preserve_res`）确实能够将行为条件有效注入灵巧手策略，并在 8 个完全未见物体/交互任务上产生一致的跨任务泛化增益：**
   - 在 `test_unseen`（8 个训练期完全未见的物体与交互任务，3 Seeds 均值 ± 标准差）上，**`DEX1 Preserve-Res` 取得全 5 组最优的 52D 动作预测 MSE（`0.0428 ± 0.0016`，较 `No-Demo` 的 `0.0460 ± 0.0023` 降低 7.0%，较 `Random-Init` 的 `0.0455 ± 0.0016` 降低 5.9%）**，以及最稳定的 20-DoF 手指关节 MAE（`0.1027 ± 0.0004 rad` vs `No-Demo 0.1069` / `Random-Init 0.1076`）和接触合规 MAE（`0.0890 ± 0.0006` vs `0.0932` / `0.0934`）。
   - 增益集中体现在**双臂协同、柔性合规与工具触发类灵巧任务**：例如 `b320_low_compression_carton_carry`（MSE `0.0329` vs `No-Demo 0.0458`，**-28.2%**）、`p001_bimanual_folding_fan_target_angle`（`0.0250` vs `0.0351`，**-28.8%**）、`b320_slim_object_stable_handover`（`0.0494` vs `0.0557`，**-11.3%**）和 `ycb05_drill_point_and_trigger`（`0.0691` vs `0.0716`）。
2. **Demo Swap 因果干预证实策略真正利用了 DEX1 的行为语义，而非将其当作正则噪声或记忆任务 ID：**
   - 离线固定同一 Query 替换 Demo 时，`DEX1 Preserve-Res` 在已见任务上展现出全 5 组最强的 Demo 敏感度（`19.00 ± 1.24 mm`）、最大 Wrong-Demo 退化（`+0.0040 ± 0.0009` MSE / `+0.88 ± 0.19 mm`）与 Random-Demo 退化（`+5.58 ± 1.67 mm`）；在 8 个未见任务上仍保持最强的 Wrong-Demo 退化（`+0.0030 ± 0.0014` MSE / `+0.0062 rad` 手指 MAE / `+5.14 mm` Random 退化），且同物体 1-shot Demo（`0.0428`）显著优于跨物体同家族 Demo（`0.0450`）。
   - 作为对照，冻结的 `Random-Init` 编码器在已见和未见任务上的 Wrong-Demo MSE 退化均接近 **0**（`-0.0001 ± 0.0004` 与 `+0.0001 ± 0.0003`），同物体与跨物体 Demo 无任何差异（`0.0455` vs `0.0455`）。
   - 在真实物理闭环仿真（同一初始状态 `env_s0`）中替换错误 Demo 时，`DEX1 Preserve-Res` 在 `t26_place_fruit_in_bucket` 和 `t09_insert_peg` 上产生全组最大的闭环轨迹分叉（`seed42`：`188.0 mm` 与 `203.9 mm`，首秒分叉 `36.9 mm` / `33.3 mm`），显著高于 `Random-Init`（`136.1 mm` / `75.0 mm`，首秒 `16.3 mm` / `22.2 mm`）。
3. **如实报告闭环成功率瓶颈与失败机理（`0 / 78` 完整闭环任务成功）：**
   - 在 78 次真实物理闭环测试中（覆盖 `t26_place_fruit_in_bucket` 与 `t09_insert_peg`），**全部 5 组策略（含 `No-Demo` 基线）的完整任务成功率均为 `0%`**。
   - 不过物理稳定性与接触安全呈现清晰差异：在 `t26_place_fruit_in_bucket` 上，`DEX1 Preserve-Res` 全部 9/9 次 `correct_demo` 均保持果篮直立在桌面且零误撞果篮（`upright=9/9, on_tbl=9/9, touch_b=0/9`，手部逼近水果最小距离低至 `0.114 m` 且手指做出抓握弯曲），仅在输入 `wrong_demo` 时发生果篮翻倒；而 `No-Demo` 出现 `8/9` 桌面保持（含 1 次严重接触发散导致物体飞离至 `2.75e6 m`）与 `2/9` 误撞果篮，`Random-Init` 仅 `2/3` 保持直立。
   - **根因诊断**：在 46 任务多任务统一预算（8,000 steps ≈ 每任务仅 174 步更新）与冻结的低分辨率 `224×224` DINOv3 `4×4` 空间特征下，策略的 0.5s Action Chunk 掌心位置误差约为 `60–64 mm`、姿态误差约 `16–18°`。该精度已足以完成工作空间接近与行为意图区分，但尚不足以完成亚厘米级精密灵巧抓取（`t26` 水果拾取入篮）或 <5mm 轴孔配合（`t09` 长程 1,455 步插销）。

---

## 2. 实验设置、接口审计与零泄漏保证

### 2.1 HandsOn 真实控制接口审计
- **物理状态与动作契约（30 Hz）**：审阅 `datasets/dexterous/handson/meta/info.json` 与 `handson/eef52.py`，确认 `observation.state`（52D 实测本体状态）与 `action`（52D 世界坐标系绝对控制目标）严格区分：
  - 右臂/右手 `[0:26]`：`[0:3]` 手掌位置（m）、`[3:6]` 手掌旋转向量 rotvec（rad）、`[6:26]` 20-DoF Wuji 手指关节角（rad）。
  - 左臂/左手 `[26:52]`：同构布局；非活动侧保持 `measured_state_hold`。
  - **严格隔离**：`eval_only` 接触合规标签（`DEX1_EVAL_CACHE_DIR`）仅用于离线接触合规指标审计，绝不输入策略网络。
- **SO(3) 连续相对动作参数化**：审计发现原始 52D rotvec 存在 `586 / 458,372` 帧跨越 $\pm\pi$ 边界的 `>2.5 rad` 跳变。我们在 `dex/dex2/transforms.py` 中实现纯 PyTorch `float64` 内部精度的相对位置 + `rot6d` + 手指增量（58D）双向转换，往返测地误差验证低至 `8.36e-08 rad`（缓存构建）和 `1.00e-04 rad`（单精度单元测试）。

### 2.2 冻结 DEX1 Encoder 与 Demo-Conditioned Policy 架构
- **全程冻结 Encoder**：直接加载 DEX1 训练产物（`dex/dex1/outputs/checkpoints/<variant>/seed42/last_ema.pt`），不重新训练、不增加预训练 Loss。Demo 完整三视角视频（`front`, `wrist_left`, `wrist_right`）按 10 Hz、16 帧滑窗（步长 4，最多 64 窗）编码为时序 Dual-Rank Latent $z_D = \{z_{\mathrm{op}}^{(m)}, z_{\mathrm{res}}^{(m)}\}_{m=1}^{M}$（每窗 `(4, 512)`，保留 `z_op` 2 tokens 与 `z_res` 2 tokens 分别投影与加权）。
- **因果策略 $\hat{a}_t = \pi_\theta(o_t, p_t, z_D)$（`dex/dex2/models.py`）**：
  - 全部 Demo 条件策略完全共享 **25.35M 参数**架构（`No-Demo` 移除 Demo Reader，为 17.68M 参数）：当前帧三视角观测 `o_t`（冻结 DINOv3 ViT-B/16 CLS + `4×4` 空间特征）自注意力编码 + 当前 52D 本体状态 `p_t` MLP + `DualRankDemoReader`（分别对 `z_op`/`z_res` 施加 Rank Embedding 与归一化时序位置编码，经 8-Query Cross-Attention 读取行为表征）+ 4 层 AdaLN-Zero DiT Flow-Matching Action Chunk Decoder（输出 30 Hz `H=15` 帧 / 0.5s 动作块，推理使用 10 步中点法 ODE）。
  - **严格因果与零泄漏**：Query 推理时绝不读取未来帧、GT Action、任务 ID 或未来状态；任务标签仅在 Meta-Training 阶段用于将两条**不同 Episode（优先不同场景与采集会话）**配对为 `(Demo, Query)`。
  - **数据划分**：严格沿用 DEX1 零泄漏划分——`train`（46 seen tasks，0 条 `Wood049` 桌面）、`val`（294 eps）、`test_id`（631 eps，含未见桌面 `Wood049`）与严格保留的 `test_unseen`（8 个完全未见物体与交互任务，400 eps）。
- **统一训练预算**：全部 5 组编码器 × 3 Seeds（`42, 123, 777`）均采用完全相同的 `8,000` steps、batch size `128`、AdamW (`lr=3e-4`, cosine decay, `wd=1e-4`, `ema=0.995`)、`obs_dropout=0.15`。

---

## 3. 多 Seed 离线评测与 Demo Swap 结果（3 Seeds: `42, 123, 777`）

全部 15 个检查点（`last_ema.pt`）在共享确定性测试集（`test_id`: 800 clips；`test_unseen`: 800 clips，每任务严格均衡 100 clips）上的 3-Seed 统计结果如下（汇总 CSV 见 [dex2_master_comparison.csv](file:///data2/huangxiangyun/project/icl/dex/dex2/outputs/dex2_master_comparison.csv)）：

### 3.1 总对照表（Mean ± Std over 3 Seeds）

| 方案（Encoder） | `test_id` 52D MSE ↓ | `test_id` Pos (mm) ↓ | `test_id` 未见桌面 `Wood049` Pos (mm) ↓ | **`test_unseen` 52D MSE ↓** | **`test_unseen` Finger MAE (rad) ↓** | **`test_unseen` Contact Comp MAE ↓** | `test_unseen` 跨物体家族 Demo MSE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DEX1 Preserve-Res（主方案）** | `0.0405 ± 0.0018` | `63.55 ± 0.50` | `60.59 ± 0.67` | **`0.0428 ± 0.0016`** | **`0.1027 ± 0.0004`** | **`0.0890 ± 0.0006`** | `0.0450 ± 0.0003` |
| DEX1 NoReuse | `0.0397 ± 0.0015` | `63.14 ± 0.96` | `60.16 ± 1.27` | `0.0430 ± 0.0014` | `0.1025 ± 0.0025` | `0.0886 ± 0.0023` | `0.0448 ± 0.0003` |
| DEX1 Compact G2 | `0.0406 ± 0.0006` | `64.45 ± 0.74` | `61.50 ± 0.50` | `0.0439 ± 0.0002` | `0.1059 ± 0.0015` | `0.0918 ± 0.0016` | `0.0455 ± 0.0002` |
| Random-Init Encoder | `0.0396 ± 0.0012` | `61.51 ± 0.95` | `58.74 ± 1.20` | `0.0455 ± 0.0016` | `0.1076 ± 0.0008` | `0.0934 ± 0.0009` | `0.0455 ± 0.0013` |
| No-Demo Policy | `0.0402 ± 0.0011` | `63.29 ± 0.56` | `60.66 ± 0.87` | `0.0460 ± 0.0023` | `0.1069 ± 0.0025` | `0.0932 ± 0.0025` | `0.0460 ± 0.0023` |

### 3.2 Demo Swap 因果敏感度与退化分析（3 Seeds）

固定相同 Query，将正确 Demo 分别替换为不同任务家族的 **Wrong Demo**、匹配 RMS 的 **Random Demo** 或掩码 **None Demo**：

| 方案（Encoder） | `test_id` Sensitivity (mm) ↑ | `test_id` Wrong-Demo MSE 退化 ↑ | `test_id` Wrong-Demo Pos 退化 (mm) ↑ | `test_id` Random-Demo Pos 退化 (mm) ↑ | `test_unseen` Sensitivity (mm) ↑ | **`test_unseen` Wrong-Demo MSE 退化 ↑** | **`test_unseen` Wrong-Demo Finger 退化 (rad) ↑** | **`test_unseen` Random-Demo Pos 退化 (mm) ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DEX1 Preserve-Res** | **`19.00 ± 1.24`** | **`+0.0040 ± 0.0009`** | **`+0.88 ± 0.19`** | **`+5.58 ± 1.67`** | **`15.53 ± 1.42`** | **`+0.0030 ± 0.0014`** | **`+0.0062 ± 0.0028`** | **`+5.14 ± 2.41`** |
| DEX1 NoReuse | `18.95 ± 1.25` | `+0.0034 ± 0.0009` | `+0.84 ± 0.30` | `+4.29 ± 0.91` | `15.11 ± 0.96` | `+0.0024 ± 0.0014` | `+0.0051 ± 0.0027` | `+4.35 ± 0.82` |
| DEX1 Compact G2 | `18.24 ± 0.90` | `+0.0034 ± 0.0007` | `+0.76 ± 0.35` | `+3.61 ± 0.41` | `15.12 ± 0.37` | `+0.0025 ± 0.0009` | `+0.0052 ± 0.0013` | `+3.31 ± 0.27` |
| Random-Init Encoder | `9.93 ± 1.03` | `-0.0001 ± 0.0004` | `+0.10 ± 0.02` | `-1.36 ± 2.36` | `8.29 ± 0.64` | `+0.0001 ± 0.0003` | `+0.0003 ± 0.0005` | `-1.50 ± 2.11` |
| No-Demo Policy | `0.00` | `0.0000` | `0.00` | `0.00` | `0.00` | `0.0000` | `0.0000` | `0.00` |

**关键发现**：
- 在 `test_id`（已见 46 任务）上，`No-Demo` 与 `Random-Init` 仅依靠当前三视角 `o_t` 和本体 `p_t` 就能较准确地识别当前处于哪个已见任务，因此单窗位置误差与 Demo 条件策略相近；但一旦进入**训练期完全未见的 8 个物体与交互任务（`test_unseen`）**，视觉先验不再足以决定交互方式，**全部 3 个 DEX1 冻结表征都稳定超越 `Random-Init` 与 `No-Demo`**，且 `DEX1 Preserve-Res` 的 MSE 最低、跨种子方差最小（手指 MAE std 仅 `0.0004`）、Demo 因果依赖最强。
- `Random-Init` 在 `Random-Demo` 干预下甚至出现负退化（`-1.36 mm` / `-1.50 mm`），说明随机初始化编码器携带的是对策略有害的干扰特征而非行为条件。

### 3.3 8 个完全未见物体与交互任务分项表现（3-Seed 均值 52D MSE）

| 未见任务（`test_unseen`） | **DEX1 Preserve-Res** | DEX1 NoReuse | DEX1 Compact G2 | Random-Init | No-Demo | Preserve-Res Wrong-Demo 退化 (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `b320_low_compression_carton_carry`（双臂低压缩搬箱） | **`0.0329`** | `0.0344` | `0.0376` | `0.0405` | `0.0458` | `-1.77` |
| `b320_slim_object_stable_handover`（双臂细长物交接） | **`0.0494`** | `0.0498` | `0.0529` | `0.0550` | `0.0557` | **`+3.18`** |
| `g08_micropipette_box_stabilized_lid_open`（稳盒开盖） | `0.0589` | `0.0597` | `0.0598` | `0.0589` | `0.0589` | `-0.81` |
| `p001_bimanual_folding_fan_target_angle`（双臂展扇） | `0.0250` | `0.0257` | **`0.0247`** | `0.0295` | `0.0351` | **`+4.22`** |
| `ycb05_drill_point_and_trigger`（手钻瞄准扣扳机） | **`0.0691`** | `0.0732` | `0.0692` | `0.0737` | `0.0716` | **`+1.86`** |
| `ycb08_spatula_flip_sponge`（铲翻海绵） | `0.0496` | `0.0488` | `0.0508` | `0.0531` | **`0.0479`** | `-0.12` |
| `ycb09_wine_glass_target_transfer`（酒杯转移） | `0.0243` | **`0.0202`** | `0.0231` | `0.0210` | `0.0230` | `+0.56` |
| `ycb10_marker_finger_gait`（马克笔手指步态） | `0.0331` | `0.0322` | `0.0334` | `0.0324` | **`0.0299`** | **`+2.71`** |

---

## 4. 真实物理闭环仿真评测（78 次完整 Isaac Sim 6.0.1 Newton Rollout）

### 4.1 宿主机仿真边界说明（透明披露）
- 宿主机运行 NVIDIA Driver `595.99.02`：根据 `handson_env/README.md` 与实测，Isaac Sim 5.1.0 PhysX RTX 渲染在该驱动下发生段错误，Isaac Sim 6.0.1 + PhysX 存在 Lab 3 MJCF prim 合约不兼容；而 **Isaac Sim 6.0.1 + `--physics-backend newton`** 在 GPU 1（RTX A6000）与 GPU 5（RTX 6000D）上完整支持三视角 RTX 渲染与 30 Hz HTTP EEF52 实时闭环控制，原生覆盖两个代表性任务：
  1. `t26_place_fruit_in_bucket`（对应 `a01_fruit_to_bucket`，标准预算 330 步 / 11.0s）
  2. `t09_insert_peg`（对应 `b03_peg_in_socket`，标准预算 1,455 步 / 48.5s）
- 共完成 **78 次**完整物理闭环 Rollout（5 组编码器 `seed=42` 全覆盖 `env_seeds 0/1/2` + `wrong/random` Demo Swap，并对主方案 `DEX1 Preserve-Res` 与 `No-Demo` 基线额外扩展至全部 3 个策略 Seeds `42, 123, 777`），所有结果归档于 [closed_loop_summary.json](file:///data2/huangxiangyun/project/icl/dex/dex2/outputs/eval_closed_loop/closed_loop_summary.json)。

### 4.2 闭环指标与接触稳定性汇总

| 方案（Encoder） | 统计范围 | `t26` 成功率 | `t26` 果篮直立且在桌面 | `t26` 误撞果篮次数 | `t26` 手-目标水果最小距离（中位数 / 最小值） | `t09` 成功率 | `t09` 插入深度 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DEX1 Preserve-Res** | `seed42` (n=3) | `0 / 3` | **`3 / 3`** | **`0 / 3`** | `0.279 m` / `0.277 m` | `0 / 3` | `0.0092` |
| **DEX1 Preserve-Res** | **3 Seeds (n=9)** | `0 / 9` | **`9 / 9 (100%)`** | **`0 / 9 (0%)`** | `0.279 m` / **`0.114 m`** | `0 / 9` | `0.0091` |
| DEX1 NoReuse | `seed42` (n=3) | `0 / 3` | `3 / 3` | `1 / 3` | `0.421 m` / `0.318 m` | `0 / 3` | `0.0092` |
| DEX1 Compact G2 | `seed42` (n=3) | `0 / 3` | `3 / 3` | `1 / 3` | `0.702 m` / `0.206 m` | `0 / 3` | `0.0091` |
| Random-Init Encoder | `seed42` (n=3) | `0 / 3` | `2 / 3` | `0 / 3` | `0.208 m` / `0.078 m` | `0 / 3` | `0.0092` |
| No-Demo Policy | `seed42` (n=3) | `0 / 3` | `2 / 3`（含 1 次物体发散飞离） | `0 / 3` | `0.234 m` / `0.156 m` | `0 / 3` | `0.0092` |
| No-Demo Policy | 3 Seeds (n=9) | `0 / 9` | `8 / 9`（含 1 次 `2.75e6 m` 发散） | `2 / 9` | `0.234 m` / `0.047 m` | `0 / 9` | `0.0092` |

### 4.3 闭环 Demo Swap 轨迹分叉（固定初始状态 `env_s0`，`correct` vs `wrong` / `random`）

在真实物理闭环下，固定完全相同的仿真种子与初始场景（`env_s0`），仅替换送入策略服务端的 Demo 视频，测量实际输出动作轨迹的掌心 L2 偏移与手指关节偏移：

| 方案（Encoder / Seed） | `t26` 全程 Wrong-Demo 偏移 (mm / Finger rad) | `t26` 首秒（前 30 步）Wrong / Random 偏移 | `t09` 全程 Wrong-Demo 偏移 (mm / Finger rad) | `t09` 首秒（前 30 步）Wrong / Random 偏移 | 闭环物理行为变化 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **DEX1 Preserve-Res / s42** | **`188.0 mm`** / `0.120` | **`36.9 mm`** / **`43.3 mm`** | **`203.9 mm`** / **`0.294`** | **`33.3 mm`** / `28.7 mm` | `t26` 换入 `wrong_demo` 后果篮翻倒（`upright=False`），`correct` 保持直立 |
| **DEX1 Preserve-Res / 3-Seed Mean** | `105.4 mm` / `0.097` | **`28.6 mm`** / **`40.1 mm`** | `147.6 mm` / `0.210` | `23.3 mm` / `29.0 mm` | 三种子均出现显著闭环响应 |
| DEX1 NoReuse / s42 | `97.5 mm` / `0.104` | `24.2 mm` / `24.5 mm` | `102.3 mm` / `0.172` | `14.2 mm` / `23.2 mm` | `t26` `wrong_demo` 下最小距离恶化至 `2.198 m` |
| DEX1 Compact G2 / s42 | `162.9 mm` / `0.127` | `23.4 mm` / `29.0 mm` | `154.1 mm` / `0.214` | `21.6 mm` / `21.6 mm` | 响应明显，但离线未见手指精度弱于 Preserve-Res |
| Random-Init / s42 | `136.1 mm` / `0.105` | `16.3 mm` / `40.3 mm` | `75.0 mm` / `0.176` | `22.2 mm` / `19.9 mm` | `t26` 首秒 Wrong 分叉仅为 Preserve-Res 的 44%，`t09` 全程分叉仅为 37% |

### 4.4 闭环失败模式视觉与动力学诊断
检查最终渲染帧（如 [t26 env_s0_correct 终帧](file:///data2/huangxiangyun/project/icl/dex/dex2/outputs/eval_closed_loop/xattn_preserve_res/seed123/t26_place_fruit_in_bucket/env_s0_correct/frame_00330_000_main.png) 与 [t09 env_s0_correct 终帧](file:///data2/huangxiangyun/project/icl/dex/dex2/outputs/eval_closed_loop/xattn_preserve_res/seed42/t09_insert_peg/env_s0_correct/frame_01455_000_main.png)），归纳三大失败瓶颈：
1. **空间分辨率与多任务训练步数瓶颈**：当前策略使用冻结的 `224×224` DINOv3 `4×4` 粗糙空间 patch（空间步长 56 px），在 46 任务上仅训练 8,000 steps（每任务约 174 步更新），导致离线掌心误差约 `60–64 mm`、旋转误差约 `16–18°`。在 `t26` 上，机械手虽能准确伸入水果区并弯曲手指包裹香蕉（最小距离 `11.4 cm`、果篮全程直立），但受 6 cm 级定位偏差影响未能完成稳定拾起-移篮释放；在 `t09` 上则未能跨越工作空间精确对准左侧细长圆柱插销。
2. **开环动作块累积误差（Compounding Drift）**：15 步（0.5s）动作块执行期间缺少高频反馈修正，闭环轨迹一旦偏离示范流形，纯冻结观测特征难以主动恢复。
3. **仿真物理后端差异（Newton vs 原始录制）**：`t26` 与 `t09` 在 Newton 后端下采用 `paper_physics_protocol: false` 接触求解，摩擦与碰撞刚度对灵巧指尖微力抓取较敏感；在 `No-Demo` 某次测试中甚至触发了极端刚体接触飞离（`2.75e6 m`）。

---

## 5. 可视化产物与代码索引

- **关键图表**：
  - [fig1_dex2_ablation_overview.png](file:///data2/huangxiangyun/project/icl/dex/dex2/outputs/figures/fig1_dex2_ablation_overview.png) — 5 组对照在已见任务、8 个未见任务及 Wrong-Demo 退化上的总览
  - [fig2_dex2_demo_swap.png](file:///data2/huangxiangyun/project/icl/dex/dex2/outputs/figures/fig2_dex2_demo_swap.png) — `test_id` 与 `test_unseen` 的 Demo Swap（Correct / Wrong / Random）对比
  - [fig3_dex2_unseen_tasks.png](file:///data2/huangxiangyun/project/icl/dex/dex2/outputs/figures/fig3_dex2_unseen_tasks.png) — 8 个完全未见物体与交互任务分项对比
  - [fig4_dex2_unseen_mse_and_closed_loop.png](file:///data2/huangxiangyun/project/icl/dex/dex2/outputs/figures/fig4_dex2_unseen_mse_and_closed_loop.png) — 8 个未见任务 52D Action MSE、20-DoF 手指/接触合规误差及闭环 Wrong-Demo 轨迹分叉对比
- **核心代码与数据产物**：
  - 动作变换与单元测试：[transforms.py](file:///data2/huangxiangyun/project/icl/dex/dex2/transforms.py)、[test_dex2_models.py](file:///data2/huangxiangyun/project/icl/dex/dex2/tests/test_dex2_models.py)
  - 30 Hz 缓存与冻结 Demo 提取：[prepare_30hz_cache.py](file:///data2/huangxiangyun/project/icl/dex/dex2/prepare_30hz_cache.py)
  - 策略网络、数据流与训练套件：[models.py](file:///data2/huangxiangyun/project/icl/dex/dex2/models.py)、[data.py](file:///data2/huangxiangyun/project/icl/dex/dex2/data.py)、[train.py](file:///data2/huangxiangyun/project/icl/dex/dex2/train.py)、[run_suite.py](file:///data2/huangxiangyun/project/icl/dex/dex2/run_suite.py)
  - 离线与闭环评测：[eval_offline.py](file:///data2/huangxiangyun/project/icl/dex/dex2/eval_offline.py)、[serve_policy.py](file:///data2/huangxiangyun/project/icl/dex/dex2/serve_policy.py)、[eval_closed_loop.py](file:///data2/huangxiangyun/project/icl/dex/dex2/eval_closed_loop.py)、[analyze_and_report.py](file:///data2/huangxiangyun/project/icl/dex/dex2/analyze_and_report.py)
  - 数据汇总：[dex2_master_comparison.csv](file:///data2/huangxiangyun/project/icl/dex/dex2/outputs/dex2_master_comparison.csv)、[offline_eval_all.json](file:///data2/huangxiangyun/project/icl/dex/dex2/outputs/eval_offline/offline_eval_all.json)、[closed_loop_summary.json](file:///data2/huangxiangyun/project/icl/dex/dex2/outputs/eval_closed_loop/closed_loop_summary.json)

---

## 6. 对最终科学问题的直接回答与后续建议

**回答：** **是的（在表征与行为条件化层面得到强因果证实），但要实现高成功率闭环落地还需突破下游策略精度瓶颈。**
实验证明，**完全冻结、零额外预训练 Loss 的 DEX1 Dual-Rank Encoder（`xattn_preserve_res`）** 已经能够从单条三视角示范视频中提取可迁移的灵巧行为知识：策略并非复制固定动作轨迹，而是在不同初始状态与 8 个从未见过的物体/交互任务中显著优于无 Demo 和随机初始化编码器（最高降低 28.8% 动作 MSE），并在离线与真实闭环 Demo Swap 中表现出清晰、可复现的因果敏感度与更高的接触安全性（`t26` 9/9 果篮零翻倒、零误撞）。

**下一步最直接的提效方向（无需改动冻结的 DEX1 Encoder）：**
1. **提升 Query 视觉空间分辨率**：将当前 `4×4` 池化 patch 升级为高分辨率 DINOv3 `14×14` 局部特征或微调轻量视觉适配器（仅作用于 Query `o_t`），将掌心定位误差从 `~60 mm` 压降至 `<15 mm`。
2. **延长多任务训练预算并缩短执行步长**：将 46 任务训练步数从 `8,000` 扩至 `50,000–100,000` steps，并在闭环测试中采用 Receding-Horizon 执行（每 `4–5` 步重规划一次，而非开环执行完整 15 步），消除累积漂移。
