# E2 实验记录

## 特征与动作重建

本次使用本地全部 3,610 条合格 RGB 训练示范（CF 1,495、BPP 2,115）。覆盖 CF 的 31 个、BPP 的 44 个合格训练任务。E1 将 8 个 CF 和 20 个 BPP 测试任务留出。另为评测提取了 56 条原生 donor 和 4 条已有的障碍测试 donor。四张 RTX 6000D 对每条 64 帧示范提取官方冻结 V-JEPA 2.1 ViT-B/16 特征。每条保留 32×8×8×768 个 fp16 值。四个分片首样本重复提取的最大差为零，时间反序的平均绝对差为 0.158–0.174。重启后 3,670 个缓存文件均通过检查，重写数为零。[缓存校验](outputs/cache/verified.json) · [断点恢复实测](outputs/cache/resume_check.json)

共享 RGB encoder 和 action decoder 共 401,676 个参数，输出 16×48 behavior latent。训练使用 65 个任务的 2,725 条示范，验证使用 10 个任务的 480 条示范，另隔离 405 条与验证初始几何重合的示范。表中数值按验证任务等权，角度为四元数测地角，夹爪事件按开／闭方向在 192 点网格上允许 ±6 点匹配。

| 内部未见任务 | EEF 位置误差¹（训练平均计划） | 旋转误差（训练平均计划） | 夹爪命令准确率 | 开／闭事件 F1 | 六维 OSC 命令 MAE |
|---|---:|---:|---:|---:|---:|
| CF，4 个任务 | 68.0 mm（225.0） | 19.6°（22.2°） | 95.4% | 0.800 | 0.094 |
| BPP Spatial，6 个任务 | 46.7 mm（166.8） | 9.8°（11.8°） | 97.5% | 0.945 | 0.072 |

¹ 每时刻计算预测与 GT 的三维欧氏距离，再对时间和 episode 取平均。按验证 loss 选择的 checkpoint 在第 1,800 步。五个首帧完全相同的 normal/gentle 对在留一布局检验中均得到正确的 latent 变化方向。匹配与互换 procedure 的解码轨迹位置误差平均为 66.1 和 70.7 mm。这里测到的差异来自五个已有受控布局，独立的窄／宽绕障执行结果见下表。[逐任务重建](outputs/phase1/validation_tasks.csv) · [procedure 明细](outputs/phase1/procedure_validation.csv) · [重建示例](outputs/phase1/reconstruction/cf/libero_goal/put_the_wine_bottle_on_top_of_the_cabinet/trajectory.png) · [训练 loss](outputs/phase1/loss.png)

Phase 1 验收后冻结全部 encoder 和 decoder。Phase 2 从 55 个任务的 89,388 个确认正对中，按 benchmark 和任务均衡采样。两层残差 MLP 有 12,400 个参数。对 1,500 个内部验证对进行模型选择；Transfer 在第 1,600 步、共享 Raw+MLP 在第 100 步达到各自最低验证 loss。训练后冻结权重逐张量一致，零几何差的最大 latent 误差为 2.4×10⁻⁷。[Transfer loss](outputs/phase2/transfer_loss.png) · [Raw loss](outputs/phase2/raw_loss.png) · [训练验证](outputs/phase2/fit.json)

在同一批独立验证对上，加入残差后，CF 的跨布局位置误差由 88.4 增至 89.0 mm，BPP Spatial 由 73.8 增至 74.1 mm。预测 latent 对 query target latent 的均方误差也分别从 0.172 增至 0.189、从 0.182 增至 0.205。训练目标下降并未在这两项直接迁移指标上超过零残差。[验证对的 AE、Transfer 和 Raw 分解](outputs/phase2/validation_comparison.csv)

## E1 官方配对的闭环评测

计数单位为 donor→query 配对。原生测试的每个任务有 6 对。E0 来自该配对原有的 oracle rollout；四个学习方法在相同初态和步数预算下重新执行。Raw+MLP 可读取 donor 真实动作和 EEF 轨迹。RGB 方法使用 donor 视频特征、初态几何和当前 query EEF。Swap 固定原配对几何，仅替换 donor latent。E0 还使用 donor 物体运动分段和在线物体位姿；各方法共享 E0 的 PoseTracker 控制律。GT 在动作执行完毕后用于单独评分。[评测协议与复现入口](README.md)

| 方法 | CF 成功 | BPP Spatial 成功 | BPP Chain 成功 | 原生总成功 | 绕障任务成功 | 绕障 procedure fidelity |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 25/48 | 41/60 | 21/60 | 87/168 | 0/6 | 0/6 |
| 共享 Raw+MLP | 18/48 | 19/60 | 15/60 | 52/168 | 0/6 | 0/6 |
| RGB AE，零残差 | 16/48 | 18/60 | 0/60 | 34/168 | 0/6 | 0/6 |
| RGB AE + Transfer | 11/48 | 15/60 | 0/60 | 26/168 | 0/6 | 0/6 |
| RGB AE + Transfer，swap | 12/48 | 13/60 | 0/60 | 25/168 | 0/6 | 0/6 |

共计 696 个学习方法 rollout、174 条已存 E0 对照、870 条逐配对评分。所有控制预算与 E1 一致，所有执行动作有限且在合法范围内。独立 RGB 接口重新生成的计划与送入模拟器的计划逐值一致。[逐任务结果](outputs/evaluation/task_results.csv) · [逐配对结果](outputs/evaluation/pair_results.csv) · [held-out layout/combo 明细](outputs/evaluation/split_results.csv) · [执行校验](outputs/evaluation/verified.json)

## 失败分析

- **残差降低了原生成功数。** 相比零残差，CF 上 1 对从失败变成功、6 对从成功变失败；BPP Spatial 上 4 对改善、7 对退化；BPP Chain 的 60 对全都失败。几何残差确实改变了输出，三组的平均 EEF 计划改变量分别为 13.9、15.4、11.0 mm，相应的计划对 query GT 位置误差从 80.6→82.2、57.5→59.9、96.0→96.7 mm。与 swap 相比，正确 donor 合计多成功 1 对。单次训练、固定官方配对，观察到的差值不足以支持可靠的 procedure 迁移。[逐对胜负](outputs/evaluation/paired_changes.csv) · [分组误差](outputs/evaluation/group_results.csv)
- **Chain 的失败主要体现在计划与任务的偏差。** 60 对全部失败；实际 EEF 到 tracker 当前参考点平均只差 5.6 mm，预测计划与 query 示范平均差 96.7 mm。首次闭爪的预测位置与示范首次闭爪位置平均相差 127.5 mm。仅 4 对耗尽步数预算。共享 Raw 使用真实 donor 轨迹时成功 15/60。合格 RGB 拟合集只有一个 BPP Chain 任务，内部验证没有独立 Chain 任务，因此 Phase 1 的验收没有测到对其他链式任务的泛化。[失败组诊断](outputs/evaluation/failure_diagnostics.csv)
- **抓取位置误差与失败相伴。** CF 的 37 个失败对首次闭爪位置平均误差 79.0 mm，11 个成功对为 42.2 mm；BPP Spatial 对应 60.3 和 40.5 mm。离线 GT 是该 query 的一条成功走法，平均位置误差也会受到合法轨迹差异影响。这些比较能定位计划与执行的差距，无法从中单独判定每次失败的接触原因。[失败轨迹对照](outputs/evaluation/failure_examples.png) · [图中配对](outputs/evaluation/failure_examples.csv)
- **窄／宽绕障没有闭环成功。** 所有方法的任务成功与 procedure fidelity 均为 0/6，包括 E0。正确 donor 的 Transfer 计划平均位置误差 67.8 mm，swap 后为 77.9 mm；这组离线变化没有转化为满足任务目标和净距要求的执行。受控集只有 6 对，与 Phase 1 的 normal/gentle 验收使用不同示范。[procedure 的净距与执行结果](outputs/evaluation/procedure_results.csv)

运行使用现有本地数据，BPP 的 308 个 E1 训练任务中有 44 个能提供合格训练 RGB。缓存固定每条示范一组 64 帧，本次训练未混入其他采样偏移。[缺失发布源](../datasets/behavior_transfer/missing_rgb.json) · [数据覆盖统计](../datasets/behavior_transfer/statistics.json)
