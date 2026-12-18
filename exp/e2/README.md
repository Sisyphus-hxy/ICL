# E2 · Shared RGB Behavior Encoder + Latent Residual Transfer

从仓库根目录运行。CF 和 BPP 使用同一组权重、动作归一化和训练目标。模拟器各自保留原生世界系、动力学和控制频率。实验使用本地示范、官方冻结权重和已有 E1 测试配对。[实测结果](REPORT.md)

```bash
bash e2/run.sh cache
bash e2/run.sh phase1
bash e2/run.sh phase2
bash e2/run.sh evaluation
```

`bash e2/run.sh all` 顺序执行全部阶段。`bash e2/run.sh score` 从已落盘的闭环轨迹重算指标。默认缓存使用本机四张 RTX 6000D，按实时显存占用排序，以 UUID 传给 CUDA。可通过 `E2_GPU_UUIDS="GPU-… GPU-…"` 指定设备，通过 `E2_WORKERS` 指定 CPU 模拟器并行任务数。模型训练单卡运行。本地环境为 `bpp/env/bpp-sm120`，数据划分和汇总使用 `ContextFlow/.venv`，rollout 启动器为两种模拟器分别选择项目已有环境。脚本在阶段失败时退出。

## 数据和验收

- 缓存索引在 [cache/inventory.json](outputs/cache/inventory.json)。按 episode ID 存储，每个 pair 引用同一 donor 特征。固定正向 agentview RGB，经已有数据接口校正方向，首尾保留，均匀取 64 帧，PIL 双线性缩放至 384×384，ImageNet 归一化。本轮使用 canonical sampling；底层数据保留完整示范和其他采样偏移。使用 `vjepa_probe/checkpoints/vjepa2_1_vitb_dist_vitG_384.pt` 的官方 EMA 权重，以 bf16 前向计算。每个 2 帧 tubelet 的 24×24 最后一层 patch 网格做 3×3 平均，缓存 fp16 的 `[32,8,8,768]`。每个 worker 做真 CUDA 运算、重复前向和时间反序检查。文件与索引标记分别原子写入，重启时校验形状、类型、有限值、索引和 SHA-256。
- 官方测试角色直接来自统一数据集与 E1 清单。内部验证只在合格的 RGB 训练任务里取，按 suite 留任务，绑定跨 benchmark 同义任务。训练侧过滤与验证重复的 action 或初始化几何及引用验证来源的任务。实际是 2,725 条拟合、480 条验证、405 条因起始几何重叠隔离。CF 有四个内部验证任务；BPP 六个均为 Spatial，本地合格的 Chain 训练任务只有一个。[内部划分](outputs/split.json)
- 两个 benchmark 在每个 batch 各占一半。benchmark 内先均匀选任务，再均匀选 episode 或已确认的训练正对。Phase 1 可用没有可确认配对的单条示范。Phase 2 仅用双方均在拟合子集的有向正对。使用整条轨迹监督和统一 192 点相位表示，未使用 demo/query 帧对应关系。
- 共享 encoder 接收 JEPA patch features，经空间注意力、分区池化和两层时序 Transformer 输出 16×48 latent。共享 decoder 监督相对首个可见 EEF 坐标系的三维位置（米）、xyzw 四元数、夹爪命令、原生六维 OSC 命令和双指位置；读取器根据 observation/action 的时间约定配对。两套环境使用相同的世界轴定义处理各自的 OSC 命令。位置、OSC、双指的尺度均从拟合 episode 估计。推理时用 query 当前 EEF 将预测位姿转回 query 世界系。
- Phase 1 以任务宏平均验证 loss 选 checkpoint。门槛为两组任务的位置误差均低于训练平均计划、夹爪命令准确率均超过 75%，且五个独立布局中的至少四个具有一致的 normal→gentle latent 方向。这个诊断使用已有 gentle_transport 示范，每对首帧 RGB 完全相同。方向由其余四个布局估计。此数据只用于验收。[验收指标](outputs/phase1/acceptance.json) · [五个布局明细](outputs/phase1/procedure_validation.csv)
- Phase 2 的 2-layer MLP 对每个 donor token 使用相同参数，输入 token 与按物体名字对齐的初态位移和相对旋转。16 个物体槽位以零填充，平移除以 0.03 m，旋转向量除以 0.15 rad。残差由几何输入与全零几何输入的 MLP 输出之差给出。训练监督含 query 的轨迹、动作和 RGB target latent。训练后逐张量检查 encoder、decoder 与验收权重相同，检查零几何变化下的恒等误差。另行拟合一组共享的 Raw+MLP 对照，使用同一批数据、几何和相近的参数量。[训练检查](outputs/phase2/fit.json) · [逐验证任务的迁移对照](outputs/phase2/validation_comparison.csv)

## 推理与闭环评测

`RGBPolicy` 只需两个 checkpoint。以下接口使用一条 donor 的缓存特征、两端的具名初态几何，以及 query 当前 EEF proprio。每个几何元组由一组物体名字和对应的 N×7 世界位姿组成。

```python
from e2.policy import RGBPolicy
policy = RGBPolicy()
world_poses, gripper = policy.plan(features, donor_geometry, query_geometry, current_eef)
```

`predict.py` 在模拟前生成并锁定计划，推理按 donor 缓存索引取 RGB 特征。控制网格长度沿用 E1 计时元数据。RGB AE 将残差置零。Swap 只替换为该测试任务的另一个官方 donor latent，原配对的几何、执行时长、query 初态和评分目标固定。原生任务的另一个 donor 通常仍执行同一任务；两项受控障碍测试在同一 donor layout 上明确切换 narrow/wide。Raw+MLP 单独读取 donor 的真实轨迹，E0 直接复用相同配对和预算的官方 oracle 闭环结果。

`rollout.py` 从 E1 query 记录只读初始化状态和布局，重置原生模拟器后逐物体验证几何。所有 RGB 方法和共享 Raw 使用原版 E0 PoseTracker 的增益、限幅、进度和夹爪空间门控；模型提供夹爪切换时机。E0 自身另有基于 donor 物体运动的分段和在线几何重锚。每步仅用当前 EEF 反馈计算动作。每个 case 保存预测计划、实际轨迹、7D 执行动作、success、控制步索引及障碍净距。

`score.py` 独立在 rollout 之后加载 query GT，按 E1 的指标计算相位归一后的轨迹误差、闭环环境成功与 procedure fidelity。后者同时要求任务成功、transport 区间完成、最小净距为正且最接近目标 procedure 的净距。原生 CF、BPP Spatial、BPP Chain 分别对应 48、60、60 个跨布局测试对，另有 6 个受控障碍测试对。训练或模型选择均不使用这些测试结果。

## 输出

- [Phase 1 checkpoint](outputs/phase1/model.pt) · [Transfer checkpoint](outputs/phase2/transfer.pt) · [Raw 对照 checkpoint](outputs/phase2/raw.pt)
- [Phase 1 loss](outputs/phase1/loss.png) · [Transfer loss](outputs/phase2/transfer_loss.png) · [Raw loss](outputs/phase2/raw_loss.png)；每张图同目录有对应 CSV。
- [逐验证任务重建](outputs/phase1/validation_tasks.csv) · [重建曲线目录](outputs/phase1/reconstruction)
- [逐配对测试](outputs/evaluation/pair_results.csv) · [逐任务测试](outputs/evaluation/task_results.csv) · [分组汇总](outputs/evaluation/group_results.csv) · [受控 procedure 测试](outputs/evaluation/procedure_results.csv) · [配对胜负](outputs/evaluation/paired_changes.csv)
- [CF 原始 RGB 预览](../datasets/behavior_transfer/checks/cf_rgb.mp4) · [BPP 原始 RGB 预览](../datasets/behavior_transfer/checks/bpp_rgb.mp4) · [缺源清单](../datasets/behavior_transfer/missing_rgb.json)
