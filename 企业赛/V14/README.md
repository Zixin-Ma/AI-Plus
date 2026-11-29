# 企业赛 V14

V14 从冻结的 V12 独立迭代。优先维持气体与轴承在 V12 的表现，用公开阶段末对照检验发动机能否维持 V5 的平均收益并抬高最低阶段。生产设置以 `selection_decision.json` 和冻结摘要为准。

## 方法与证据

- [气体与轴承](气体与轴承实验.md) 比较稀疏气体和轴承条件校准路线，逐轮核对等价计算，并用外部真实日期窗口与整设备留出测试。
- [发动机训练](发动机实验.md) 在固定 V12 控制器下隔离候选训练变化，以已释放标签判断轨迹成熟度，验证旧工件和外部整机。
- [发动机发布](发动机发布实验.md) 固定原候选，比较尾部救援、分组准入和排序。归档回执上的固定父工件反事实与公开配对数据分别复核。
- [预测混合](混合发布实验.md) 在同一可见验证池附加受限份额，比较固定份额、预测差解析份额和弱组约束。独立检验有收益的条件与代价。
- 唯一合法选择为父工件时仍调用控制模型一次，复核输出上限为 8 Token。记录候选可用性和回复解析状态。普通复核上限为 32，规划为 56。

## 评估协议

主试验从 V5、V12、V14 运行配对流。四套协议使用同样的公开训练、选型、审计 ID 和静态起点。开发划分在 `evaluation_protocol.json` 定义。确认种子 1401 至 1408 在源码、输入、选择与评分冻结后启用。每阶段取最后实际部署工件，历史保持比较同批旧审计样本。C 按完整发动机留出。

额外两套 C 压力对照使用 V12 已公开的动作和学习率强度轨迹以及完整初始公开池，按同一划分剔除审计与反馈样本。该对照和主试验覆盖不同的公开数据可见性。平台私有参照和评估行由赛方保管。

赛方第一项、第二项和资源收益对原始 G 先求平均或取最小值，再按各自规则截断。恢复使用漂移前的实际表现。NASA 分高估与低估单独记录，是额外部署诊断。完整客观分规则见 [客观计分规则](客观计分规则.md)。

## BJTU 复现

以下命令从服务器仓库根目录执行。专项脚本的参数见各自报告。使用公开项目输入与既有 SDK 安装。

```bash
py=/root/miniconda3/envs/ai-plus/bin/python
report_py=/root/miniconda3/envs/M2Gaze/bin/python
src=企业赛/V14
work=企业赛/work/v14
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BASELINE_CPU_THREADS=1
"$py" -B "$src/qualify.py" register
"$py" -B "$src/blend14_study.py"
"$py" -B "$src/qualify.py" dev
"$py" -B "$src/qualify.py" dev --full --tasks C
"$py" -B "$src/qualify.py" freeze
"$py" -B "$src/qualify.py" confirm
"$py" -B "$src/qualify.py" confirm --full --tasks C
"$py" -B "$src/qualify.py" summary
"$py" -B "$src/audit.py"
"$py" -B "$src/objective_rules.py"
"$py" -B "$src/full_trace_audit.py"
"$py" -B -m unittest discover -s "$src" > "$work/tests.log" 2>&1
"$py" -B "$src/build_image.py"
"$py" -B "$src/verify_image.py" > "$work/verify_image.log" 2>&1
"$py" -B "$src/artifact_audit.py"
"$report_py" -B "$src/release.py"
```

运行镜像为 Linux/amd64、CPython 3.12、NumPy 2.2.6、Harness SDK 1.0.4 和单线程 CPU。控制模型配置为 PyTRiO Qwen/Qwen3.8-27B。离线回放用本地宿主模拟决策，镜像以 UID 65534 对三包执行三轮 SDK 协议验证。报告、证据和镜像均在 `work/v14/delivery`。

## 计分输入

带正式阶段数据时，将 JSON 路径交给 `objective_rules.py`。按包提供 `packages` 和每阶段的 `baseline`、`reference`、`actual`，并附 `drift_event_stages`、`historical_batches`、`usage`、`other_best_efficiencies`。公开代理用宏 F1 上界 1 和 RMSE 下界 0。正收益的资源排名依已结算成本和冻结队伍数据复核。
