# 企业赛 V15

V15 的 A、B 走 V14 的训练、发布与预测。C 走 V5 的完整训练、候选准入、历史工件复测、模型复核和预测。SDK 在训练时读取包名，在流式预测时读取预测上下文；旧上下文可从已校验的检查点识别包名。C 与 A/B 的运行依赖在镜像和候选产物中分别封装。

## C 的计算复用

稳定期的残差头和序数校准共享相同的主干输出、工况归属与批量隐藏激活。单条残差继续使用 V5 的向量运算。校准时两侧的固定 NASA 门限可提前计算，Adam 的偏差修正因子每批只算一次。候选检查发现寿命偏移无入口时，跳过相应的训练探针。所有判断使用 V5 原式及原数值门槛。

## 公共回放和外部检查

以每个连续阶段末的实际已选工件计算阶段均值和最低收益。相对静态 RMSE 的公开回放增益使用零作为参考下界。正式阶段需使用赛方给定的同阶段基线和参考。恢复按漂移前指标，历史保持在同一旧审计批上复算。NASA 分别记录剩余寿命高估和低估代价。研究弱组时将可见验证与整机审计隔开。 [弱组泛化研究](https://arxiv.org/abs/1911.08731) · [NASA PHM 评分和仿真任务](https://ntrs.nasa.gov/api/citations/20090029214/downloads/20090029214.pdf)

公开开发种子为 0、5、13、16。四种主协议为固定公开起点、增量反馈、跨工况留出和交替漂移。另有两种全公开可见 C 场景，分别使用完整起点和反馈。完整场景以 V5 已结算报告中的半强度重拟合动作约束模拟规划器。所有版本按同一阶段划分和同一输入比较。V15 生产选型完成后用独立种子 1501–1508 确认，训练、候选与上线工件均核对检查点摘要。

N-CMAPSS DS01 和 DS02 的已有公共特征缓存各留出两台整机，用两档公开释放比例比较 V5 和 V15 的训练数组、预测、RMSE 及双向 NASA。额外数据和实验参数未进入生产评分流程。

## 冻结结果

四种主协议的 V15 最差阶段公开代理分相对 V5 由 0.311、0.770、0.536、0.277 升到 0.437、0.969、0.707、0.278。对应 V14 为 0.447、0.976、0.725、0.284。C 的 480 个配对确认轮、A/B 的 640 个配对确认轮分别与 V5、V14 预测及选择一致。稳定期 C 序数头批量评分 CPU 中位数由 113.02 毫秒降至 60.76 毫秒。完整的对照与边界写入 `企业赛/work/v15/delivery/V15验证报告.md`。

## 复现

从 BJTU 项目根目录运行，使用现有 ai-plus Python 3.12、公开投影、SDK 1.0.4 和官方构建底座。

```bash
py=/root/miniconda3/envs/ai-plus/bin/python
src=企业赛/V15
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BASELINE_CPU_THREADS=1
"$py" -B "$src/qualify.py" screen --workers 10
"$py" -B "$src/qualify.py" screen-summary
"$py" -B "$src/planner_study.py" transfer 0 stable-continue
"$py" -B "$src/engine_compute_study.py" official
"$py" -B "$src/engine_compute_study.py" external
"$py" -B "$src/qualify.py" freeze
"$py" -B "$src/qualify.py" confirm --workers 10
"$py" -B "$src/qualify.py" report
"$py" -B "$src/build_image.py"
"$py" -B "$src/verify_image.py"
```

版本记录在 `selection_decision.json`。汇总、归档和镜像保存在服务器的 `企业赛/work/v15` 忽略目录。公开回放里的控制模型应答来自固定模拟器。完整镜像保留 PyTRiO Qwen/Qwen3.8-27B 和比赛 SDK 的模型调用接口。
