# 企业赛 V9

V9 使用 Qwen/Qwen3.8-27B 作为 Harness 控制模型。收到赛方发布数据后，更新任务头并对照静态检查点和历史工件。模型从通过数值检查的选项中选择部署工件。选型代码只处理本轮已释放的训练与验证数据。

| 任务 | 生产路线 |
|---|---|
| A 气体 | 恢复 V5 的稳健来源原型，扩大带宽。训练以温和逆频率加权并约束类内漂移，末段复核用带符号的真实宏 F1 和最低组差值。 |
| B 轴承 | 继承 V8 的健康校准，以设备等权估计不同频谱工况的寿命偏差。约束整体一阶校准位移，并在振动幅值超出训练支持时回退。 |
| C 发动机 | 按发布完整度在有界双侧尾部优化与稳定轮父头校准之间选择。部署检查使用对数形式的 NASA 代价，控制 RMSE 和历史回撤。 |

[气体实验](气体实验.md)、[轴承实验](轴承实验.md)、[发动机实验](发动机实验.md) 包含实际对照、失效条件、补充数据与复现入口。主评估登记在 [evaluation_protocol.json](evaluation_protocol.json)。

## 复现全流程

在 BJTU 项目工作区运行。验证环境为 ai-plus（Python 3.12）。将 OPENBLAS_NUM_THREADS、OMP_NUM_THREADS 与 BASELINE_CPU_THREADS 都设为 1。

```bash
python -B qualify.py register
python -B qualify.py freeze
python -B qualify.py dev
python -B qualify.py confirm
python -B qualify.py summary
python -B audit.py
python -B objective_rules.py
python -B controller_study.py
python -B controller_study.py --production-engine
python -B review_audit.py
python -B -m unittest discover > ../work/v9/tests.log 2>&1
python -B build_image.py
python -B verify_image.py > ../work/v9/verify_image.log 2>&1
python -B artifact_audit.py
```

冻结确认有四种十轮协议、八个预留划分和三个参考版本。开发控制器消融只采用预登记的 0、5、13。历史复核读取已有 V8 回执。上述运行都在服务器本地完成，模拟宿主无网络调用。赛场由真实 Qwen 模型复核部署。

在 M2Gaze 环境用 PyMuPDF 运行 `python -B release.py`。镜像与报告及 SHA-256 清单归档在 `企业赛/work/v9/delivery`。模型配置指明入口、用户、版本和镜像摘要。

补充的 [客观计分规则](客观计分规则.md) 使用阶段结束时的实际部署工件。阶段末复算与预登记的逐轮诊断并存。完整的正式等级仅使用赛方同阶段参考、结算与冻结排名。
