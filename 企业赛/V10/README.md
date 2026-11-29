# 企业赛 V10

V10 使用企业赛官方阶段口径检查实际部署工件。V5 提供冻结正式回执与公开对照版本，V9 提供上一版公开对照。V10 的工件、候选审核和回放均在 BJTU 生产。模型固定为 Qwen/Qwen3.8-27B，经 PyTRiO 接入，离线宿主只模拟选型。

## 验证范围

验证设计见 [evaluation_protocol.json](evaluation_protocol.json)。官方起点和增量反馈作为主评估，跨工况选型及交替漂移检查敏感性。开发划分为 0、5、13。确认划分为 401 到 408，开跑前固定代码、公用输入、协议与评分程序的摘要。各协议的划分共用公开数据。

每个阶段只计最后实际部署的工件。公开代理用宏 F1 上界 1 和 RMSE 下界 0 归一化。恢复使用同一公开流的前阶段实测值，逐次转换和间隔事件均复算。保持率比较最终与历史工件在同一旧审计样本上的指标。平台正式目标、事件和资源结算以冻结回执为准。

分项实验记录公开样本、补充数据、验证边界与兼容性。

- [A 气体](气体实验.md)
- [B 轴承](轴承实验.md)
- [C 发动机](发动机实验.md)

## 服务器复现

从 BJTU 项目根目录运行。复现需赛方公开起点、数据和 SDK，位置由脚本使用的仓库结构确定。

```bash
py=/root/miniconda3/envs/ai-plus/bin/python
report_py=/root/miniconda3/envs/M2Gaze/bin/python
src=企业赛/V10
work=企业赛/work/v10
"$py" -B "$src/qualify.py" register
"$py" -B "$src/qualify.py" dev
"$py" -B "$src/qualify.py" freeze
"$py" -B "$src/qualify.py" confirm
"$py" -B "$src/qualify.py" summary
"$py" -B "$src/audit.py"
"$py" -B "$src/objective_rules.py"
"$py" -B "$src/controller_study.py"
"$py" -B "$src/controller_study.py" --economy
"$py" -B -m unittest discover -s "$src" > "$work/tests.log" 2>&1
"$py" -B "$src/build_image.py"
"$py" -B "$src/verify_image.py" > "$work/verify_image.log" 2>&1
"$py" -B "$src/artifact_audit.py"
"$report_py" -B "$src/release.py"
```

固定标识的控制器消融只在开发划分运行。镜像验证执行 SDK 本地训练与预测，不连比赛平台。镜像在 `work/v10/delivery/harness.tar`。同目录写入报告 PDF、Markdown、客观计分说明、模型配置、公开实验证据及 SHA-256 清单。证据包保存评估统计和复核说明。权重、逐条样本及模型网关数据保留在原有受控位置。

## 计分输入

完整五项定义与边界见 [客观计分规则](客观计分规则.md)。在有正式输入时，将 JSON 路径作为 `objective_rules.py` 的参数。主字段 `packages` 保存 A、B、C 各阶段按顺序排列的 `stage_id`、`baseline`、`reference`、`actual`。`drift_event_stages` 为每包首次漂移后阶段 ID 列表，`historical_batches` 为每包同一批旧样本的 `then` 和 `final` 指标。`usage` 由 `cpu_core_seconds`、`gpu_seconds`、`settled_tokens`、`released_labels` 组成。`other_best_efficiencies` 使用冻结批次每支其他队伍的一条最高效率。缺少可比队列时，正收益的资源项与总分保持空值。

确认审计的覆盖修正记录在 coverage-amendment.json。旧划分中 C 有一个工况未抽中完整发动机，修正使用固定工况及整机 ID 哈希。更新后对全部确认流重新配对，运行模块及评分公式的冻结哈希逐项保持。
