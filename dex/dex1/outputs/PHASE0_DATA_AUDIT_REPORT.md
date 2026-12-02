# DEX1 Phase 0 — 数据同步与质量审计报告（HandsOn 三视角灵巧手数据集）

> **审计结论：PASS（零丢帧、三视角严格帧级时间同步、100% 文件完整性，已建立无泄漏四分集划分，可直接进入 Phase 1/2 预训练）。**

---

## 1. 数据集目录、格式与规模总览

- **数据集路径**：`/data2/huangxiangyun/project/icl/datasets/dexterous/handson`（LeRobot `v2.1`）
- **机器人构型**：双臂 ROKAE AR5-5_08 + Wuji Hand 1 五指灵巧手（每只手 20 自由度，5 指 × 4 关节）
- **总体规模**：
  - **Episodes**：`18,000` 条（官方划分：`train = 15,178` / `validation = 2,822`）
  - **总帧数与时长**：`6,053,555` 帧 @ `30 Hz`（约 `56.05` 小时）
  - **视频总数**：`54,000` 个 H.264 MP4（每条轨迹 3 路同步 RGB：`front` / `wrist_left` / `wrist_right`）
  - **本地文件完整性核验（全量 18,000 条）**：
    - Parquet：`18,000 / 18,000`（`3.33 GB`，缺失 `0`）
    - MP4 视频：`54,000 / 54,000`（`106.65 GB`，缺失 `0`，字节校验失配 `0`）
- **单条 Episode 长度分布（30 Hz 原始帧数）**：
  - `min = 25`（0.83s），`p5 = 73`（2.43s），`p25 = 155`（5.17s），`median = 262`（8.73s），`mean = 336.31`（11.21s），`p75 = 444`（14.80s），`p95 = 845`（28.17s），`max = 1,952`（65.07s）。
- **单/双手活跃分布**：双臂协同（`right+left`）`12,079` 条（67.1%），单右手（`right`）`5,921` 条（32.9%）。

---

## 2. 三视角时间同步核验（Main / Left Hand / Right Hand）

我们执行了两级独立核验：
1. **全量 18,000 条 `provenance/render_metadata.tar` 质量审计**：
   - 三路视频解码帧数一致且等于 Parquet 行数：失配轨迹 **`0 / 18,000`**。
   - 帧率全部为 `30 Hz`：FPS 失配 **`0 / 18,000`**。
   - 物理状态渲染漂移 `max_render_state_drift = 0.0`，最大状态还原误差 `max_restore_error = 3.58e-7`。
   - **发现的物理遮挡现象（非数据损坏，已记录）**：`346 / 18,000` 条轨迹（`1.92%`）在手腕相机出现局部暗帧（`wrist_left: 192`、`wrist_right: 180`、`main/front: 0`），集中在水槽/箱体/微波炉等近距离遮挡任务（如 `b320_cup_stabilized_faucet_open`、`b320_hs005_sink_bottle_stabilized_scrub`、`bench320_bc012_dual_can_synchronized_bin_load`），当手腕贴近暗表面或进入容器内部时视角被遮挡。这恰恰验证了多视角 Cross-View Attention 的必要性（单腕遮挡时主视角与对侧腕视角仍保持完整观测）。
2. **独立 PyAV + PyArrow 全流解码核验（覆盖全部 54 个任务、全部 18 个 chunk，分层抽样 `538` 条轨迹，累计解码 `596,559` 帧三视角画面）**：

| 核验项 | 实测结果 | 判定 |
| :--- | :---: | :---: |
| 通过轨迹数 | **`538 / 538` (100.0%)** | PASS |
| 累计丢帧数（三视角合计） | **`0`** | PASS |
| `front` vs `wrist_left` 最大 PTS 偏差 | **`0.00e+00 s`** | PASS |
| `front` vs `wrist_right` 最大 PTS 偏差 | **`0.00e+00 s`** | PASS |
| `wrist_left` vs `wrist_right` 最大 PTS 偏差 | **`0.00e+00 s`** | PASS |
| `front` 视频 PTS vs Parquet `timestamp` 最大偏差 | **`1.78e-06 s`**（仅 float32 舍入） | PASS |
| 分辨率与帧率一致性 | `front`: `854×480@30Hz`; `wrist_L/R`: `848×480@30Hz` | PASS |
| 52D 状态/动作有限性（无 NaN/Inf） | **100% 有限**；单手任务非活跃左手 `max|act - state| = 0.0` | PASS |

**时间窗口对齐结论**：三路视频在逐帧级别完全同步（0.0s 偏差、0 丢帧），可直接按 `stride = 3`（统一 `10 Hz`）采样，构造 `L = 16` 帧（覆盖 `1.6 s` 完整接近→预抓→接触→操控周期）的严格同步三视角时间窗口。

---

## 3. 相机标定、视角关系、深度与动作/关节标注审计

| 视角 | 相机角色与硬件 | 分辨率与投影 | 外参性质 | 标定状态 |
| :--- | :--- | :--- | :--- | :--- |
| **`front` (Main View)** | 固定头顶主视角（Orbbec Gemini 336） | `854×480` Pinhole | 固定世界位姿 + 每轨迹随机安装抖动（±2mm, ±0.3°） | 单姿态 RGB-D/CAD 配准，`full_robot_extrinsic_calibration = false` |
| **`wrist_left` (Left Hand)** | **随左手掌运动的腕部相机**（Realtek 0bda:5883） | `848×480` 180°鱼眼已去畸变（114.6° HFOV） | 固定 `camera_to_palm` 外参（**世界外参随手掌逐帧剧烈时变**）+ 抖动 | 人工关键点与标称内参估计（`estimated`） |
| **`wrist_right` (Right Hand)** | **随右手掌运动的腕部相机**（Realtek 0bda:5883） | `848×480` 180°鱼眼已去畸变（115.6° HFOV） | 固定 `camera_to_palm` 外参（**世界外参随手掌逐帧剧烈时变**）+ 抖动 | 人工关键点与标称内参估计（`estimated`） |

- **深度图**：**无深度图**（`video.is_depth_map = false`），仅提供 RGB。
- **几何监督设计决策（严格响应 Phase 2 要求）**：
  - **不直接照搬 LIBERO 的 `LinearCVCCA` 固定几何监督**。原因：(1) HandsOn 的左右腕部相机固连于运动手掌上，其与主视角之间的外参随每帧手掌 6-DoF 位姿实时变化，而纯视频预训练严禁读取手掌状态/动作；(2) 相机标定为单姿态/人工估计且每轨迹带外参随机抖动。
  - 因此，本阶段采用**无需外参标定的同步跨视角一致性约束（Cross-View Synchronization Consistency）+ 跨 Episode 行为复用（Cross-Demo Reuse）+ 保留残差秩（Preserve-Res）**机制。
- **状态与动作标注（仅用于 Phase 4 独立表征评测，严禁泄漏至预训练）**：
  - `observation.state`（52D 当前实测）与 `action`（52D 绝对控制器目标），右臂优先、左臂在后：
    - Right `[0:3]` 手掌位置 `xyz (m)`、`[3:6]` 手掌旋转向量 `rotvec (rad)`、`[6:26]` 右手 5 指 × 4 关节（`finger1..5_joint1..4`）；
    - Left `[26:29]` 手掌位置、`[29:32]` 手掌旋转向量、`[32:52]` 左手 5 指 × 4 关节。
  - 实测运动统计（538 条抽样）：双臂任务右/左手掌均速 `0.116 / 0.080 m/s`、手指关节均速 `1.71 / 1.23 rad/s`；单手任务右手掌均速 `0.179 m/s`、手指 `2.63 rad/s`、非活跃左手静止（`0.0001 m/s`）。

---

## 4. 物体、场景、任务与演示者元数据审计

- **任务与物体**：`54` 个独立 `source_task`（涵盖抓放迁移、铰链/盒盖开合、双臂交接、对称展开/搬运、手指扳机/按键/滑片、抽屉/旋钮/杠杆、工具勺/搅/刷/翻、精细插装与指尖步态 `marker_finger_gait` 等 8 大灵巧操控行为族）。
- **场景外观随机化**：全量 18,000 条均匀覆盖 `4` 种桌面材质（`Wood051`, `Wood095`, `Plastic010`, `Wood049`）× `3` 种房间配色（`blue`, `slate`, `neutral`）× `3` 种背景布局变体（`context_variant 0/1/2`），共 `36` 种独立场景外观组合。
- **采集会话与演示者**：`1,050` 个独立 `collection_session_id`（官方 train `895`、val `155`，会话交集 `0`）；`32` 个原始演示者字符串（含少量大小写/拼写变体，如 `wangyajun`/`waqngyajun`/`WANGYAJUN`、`lxs`/`LXS`）。
- **无标签纪律**：上述任务/物体/动作元数据仅存放在独立评测索引中；预训练数据加载器与训练脚本严格不读取 `source_task`、`prompt`、`observation.state` 或 `action`。

---

## 5. 无泄漏划分方案（DEX1 Working Corpus @ 10 Hz）

为了在同一块 GPU（RTX 6000D）上完成 5 组对照 × 3 独立种子 = 15 次全量预训练并确保严格无泄漏，我们基于全量审计结果构造了覆盖全部 `54` 个任务、`3,797` 条轨迹、`458,372` 同步三视角 10 Hz 帧（`1.375M` 图像）的分层无泄漏基准划分（`dex/dex1/audit/dex1_split_manifest.json`）：

| 划分 | Episodes | 任务数 | 独立采集会话 | 10 Hz 帧数 | 含未见桌面 `Wood049` | 用途 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`train`** | `2,472` | `46`（已见任务） | `561` | `297,855` | **`0`**（严格剔除） | 纯 RGB 自监督预训练（零任务/动作标签） |
| **`val`** | `294` | `36`（已见任务） | `44` | `36,287` | `63` | 预训练监控、早停与超参选择 |
| **`test_id`** | `631` | `46`（已见任务） | `82` | `74,736` | `221` | 域内、跨场景（含未见桌面）与跨物体表征评测 |
| **`test_unseen`** | `400` | **`8`（全新未见物体/交互）** | `65` | `49,494` | `81` | 未见物体/交互零样本泛化与跨物体行为检索 |

**8 个严格留出的未见物体/交互任务（`test_unseen`，0 条进入训练）**：
1. `ycb09_wine_glass_target_transfer`（易碎高脚杯迁移）
2. `g08_micropipette_box_stabilized_lid_open`（移液枪盒双臂稳定开盖）
3. `b320_slim_object_stable_handover`（细笔双臂交接）
4. `p001_bimanual_folding_fan_target_angle`（折扇双臂对称展开）
5. `ycb05_drill_point_and_trigger`（电钻握持与食指扳机触发）
6. `ycb08_spatula_flip_sponge`（双臂稳锅+锅铲翻面）
7. `ycb10_marker_finger_gait`（单手多指掌内步态操作）
8. `b320_low_compression_carton_carry`（双臂低压缩合规搬运纸盒）

**自动化零泄漏硬断言（全部 `PASS`）**：
- `episode_overlap == 0`（任意两划分无重叠轨迹）
- `session_overlap == 0`（任意两划分无重叠采集会话）
- `unseen_task_overlap_with_train == 0`（8 个未见任务零泄漏）
- `unseen_table_in_train == 0`（桌面材质 `Wood049` 在训练集中严格为 0）
