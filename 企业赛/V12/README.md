# 企业赛 V12

V12 以 V5、V10、V11 的冻结工件和官方静态起点为对照。主实验验证发动机的阶段低谷与 NASA 代价、轴承条件专家的保持情况，以及气体在跨日外推中的稳定性。最终工件在每条公开流的整池留出样本上复测。宿主仍使用 PyTRiO 的 Qwen/Qwen3.8-27B 接口，服务器回放模拟选型和提交回执。

## 生产路线

- [A 气体](气体实验.md) 仅在尾部头的两类传感器证据一致且与主干冲突时，有界削弱主干对数优势。成熟独立头沿用 V11，旧工件兼容。
- [B 轴承](轴承实验.md) 保留 V11 条件专家、工件选择与预测。整设备 jackknife、最坏风险和尾部风险选强度经过对照后未纳入生产。
- [C 发动机](发动机实验.md) 保留 V11 寿命进度监督和 65 循环残差上限。[选择器实验](选择器实验.md) 记录缩步重试、分组下界和尾部保护的独立验证及最终取舍。

## 验证范围

[确认协议](evaluation_protocol.json) 在 601 至 608 组确认划分启用前登记。开发工件选型仅用旧划分和独立公开补充数据。正式冻结包含 V12、V5、V10 和 V11 的运行源码、公共输入、配对协议与计分程序摘要。每个连续阶段计阶段结束时实际部署的工件。恢复按漂移前实测值，历史保持比较同一批旧样本。移植到评分规则的公开代理中，气体参考为宏 F1 上限 1，轴承、发动机为 RMSE 下限 0。官方冻结参照、指定事件和排名可能影响分数。

主协议采用官方起点发布与增量反馈。跨工况选型和交替漂移用于检查跨阶段稳定性。三版分别在相同训练、验证、审计 ID 和相同静态起点运行十轮。C 按整机留出。最终气体宏 F1、准确率，轴承和发动机 RMSE、MAE，以及发动机双向 NASA 代价可独立核对。

## 服务器复现

从 BJTU 项目根目录运行以下命令。需要赛方公开起点和 SDK，位置由仓库结构决定。分项专项复现见上面的实验说明。

```bash
py=/root/miniconda3/envs/ai-plus/bin/python
report_py=/root/miniconda3/envs/M2Gaze/bin/python
src=企业赛/V12
work=企业赛/work/v12
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BASELINE_CPU_THREADS=1
"$py" -B "$src/qualify.py" register
"$py" -B "$src/gas_selection_study.py"
"$py" -B "$src/selection_study.py" --route v11 window paired cautious primary blend weak weaksoft
"$py" -B "$src/selection_study.py" --study selection-carry --route v11 carry retry fullreplay stratified --seeds 5 16 503
"$py" -B "$src/selection_study.py" --study selection-stress --route v11 retry primary combined pairedretry --seeds 501 502 503 504 505 506 507 508
"$py" -B "$src/selection_study.py" --study selection-refined --route retryhalf retryanchor retrystrata --seeds 501 502 503 504 505 506 507 508
"$py" -B "$src/selection_study.py" --study selection-final --route retrymid retrymoderate --seeds 501 502 503 504 505 506 507 508
"$py" -B "$src/qualify.py" dev
"$py" -B "$src/qualify.py" freeze
"$py" -B "$src/qualify.py" confirm
"$py" -B "$src/qualify.py" summary
"$py" -B "$src/audit.py"
"$py" -B "$src/objective_rules.py"
"$py" -B -m unittest discover -s "$src" > "$work/tests.log" 2>&1
"$py" -B "$src/build_image.py"
"$py" -B "$src/verify_image.py" > "$work/verify_image.log" 2>&1
"$py" -B "$src/artifact_audit.py"
"$report_py" -B "$src/release.py"
```

选择器研究固定同一 V11 专家，训练专项固定同一 V11 选择器。各研究只使用旧开发划分和已公开的 501 至 508。镜像为 Linux/amd64、CPython 3.12、NumPy 2.2.6、Harness SDK 1.0.4。验证按 UID 65534 执行三包各三轮训练和逐条预测。镜像、模型配置、报告和核验摘要存于 `work/v12/delivery`。原始补充数据留在 `Supp_Datasets`。

## 五项代理与正式输入

[客观计分规则](客观计分规则.md) 给出阶段增益、首次恢复、历史保持及资源榜单的复算方法。恢复事件与实际结算填入 `objective_rules.py` 的 JSON 参数。主要字段如下。

- `packages` 保存各包阶段顺序和每阶段 `stage_id`、`baseline`、`reference`、`actual`。
- `drift_event_stages` 为各包漂移后首阶段 ID。 `historical_batches` 为旧样本上的 `then` 和 `final` 指标。
- `usage` 使用 CPU 核秒、GPU 秒、已结算 Token 和已释放标签，字段分别为 `cpu_core_seconds`、`gpu_seconds`、`settled_tokens`、`released_labels`。
- `other_best_efficiencies` 使用同批次每支其他队伍最高的一次效率。缺少榜单队列时，正收益下的资源积分与总分为空。

本轮离线回放复核已归档的 V5 正式总分 23.034385/35。冻结后的 V12 真实隐藏指标、资源名次与五项平台分由比赛平台给出。
