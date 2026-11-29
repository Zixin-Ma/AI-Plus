# 企业赛 V13

本版本在 BJTU 服务器开发，延续 V12 的 A 气体、B 条件轴承、C 发动机专家。所有代码、数据处理、实验和镜像构建均在服务器完成；本地入口不保存源码、数据或构建产物。本轮没有发起比赛平台试运行或正式评测。

## 生产与研究的边界

最终采纳以 selection_decision.json、work/v13/freeze.json 和镜像摘要为准。气体跨日正则、弱类恢复、轴承首轮缩步、发动机读出调整以及各类导师风险门控均有独立开发对照；未通过的路线保留研究入口和失败证据，不据局部改善上线。

- A 保留 V12 的 gas/prototype，实现和参数格式兼容。
- B 保留已验证条件专家，采用数学及逐值输出不变的批量计算复用。
- C 保留 V12 的预测与选型，生产采用 ordinal 分支的 backbone 复用，以及候选间 core/anchor 预测的精确复用。已研究的有界导师组合均未达到联合要求，MENTOR_SHARES=()，默认不启用；相关代码与旧实验快照仅供复核和复现。
- 候选预测的精确复用仅限一次 train 调用内，同一模型、同一头数组身份和同一输入集合，不缓存输入输出到未来轮次。

## 本地公开回放

    cd "/opt/data/private/mzx/mzx/AI +"
    /root/miniconda3/envs/ai-plus/bin/python -B 企业赛/V13/qualify.py register
    /root/miniconda3/envs/ai-plus/bin/python -B 企业赛/V13/qualify.py dev --workers 18
    /root/miniconda3/envs/ai-plus/bin/python -B 企业赛/V13/qualify.py freeze
    /root/miniconda3/envs/ai-plus/bin/python -B 企业赛/V13/qualify.py confirm --workers 18
    /root/miniconda3/envs/ai-plus/bin/python -B 企业赛/V13/qualify.py summary
    /root/miniconda3/envs/ai-plus/bin/python -B 企业赛/V13/audit.py
    /root/miniconda3/envs/ai-plus/bin/python -B 企业赛/V13/objective_rules.py

本轮没有可靠提高最低阶段收益的模型方案，因此不能称为五项客观分全面升级。确认种子 701–708 在生产源码、输入和参数冻结后才运行。开发种子 0/5/13/16。确认划分来自相同公开数据源，并非八个独立数据集；不能把重复划分的胜平负解释为独立样本统计显著性。

主协议使用完整首轮训练池，按归档 V11 的逐轮工具/强度和生产偏好模拟决策。公开验证池仍有人为逐步遮蔽，另做完整初始验证池对照；完整未来平台释放不可得。full/half 是强度敏感性，fresh 是稀疏漂移压力。详细口径和修订见 evaluation_protocol.json，历史误配对结果独立归档，不混入主矩阵。

阶段结束时才计算实际部署件的收益。恢复以漂移前实际主指标为参照；历史保持在相同旧行比较。公开参照 A=1、B/C=0 是代理，官方隐藏阶段参考、指定事件及资源排名未知。objective_rules.py 同时提供可输入真实赛方基线、参考、结算与冻结对手效率的独立复算接口。

## 单元、SDK 和镜像

    cd "/opt/data/private/mzx/mzx/AI +/企业赛/V13"
    /root/miniconda3/envs/ai-plus/bin/python -B -m unittest discover -v

构建、SDK 验收及摘要校验均是服务器离线工作，不会访问比赛平台：

    /root/miniconda3/envs/ai-plus/bin/python -B 企业赛/V13/build_image.py
    /root/miniconda3/envs/ai-plus/bin/python -B 企业赛/V13/verify_image.py
    /root/miniconda3/envs/ai-plus/bin/python -B 企业赛/V13/artifact_audit.py

上面三条需从仓库根目录执行。导出的 Linux/amd64 Docker-save 镜像入口为 python3 /app/harness.py，用户 65534:65534；依赖 CPython 3.12、NumPy 2.2.6 和 Harness SDK 1.0.4。控制模型沿用 PyTRiO Qwen/Qwen3.8-27B，预算受 SDK 约束。本轮公共回放的控制回复为明确声明的模拟，不发生 PyTRiO 推理或付费。

## 证据与报告

所有原始回放、补充数据审计、日志及成品存放于已忽略的 企业赛/work/v13。source 目录只放可复用代码、测试和正式说明，均由既有每小时后台任务同步。训练数据、权重、镜像、凭据和日志不进入 GitHub。

专项材料包括 气体实验.md、轴承实验.md、发动机实验.md、固定父专家混合实验.md、导师风险门控实验.md、精确计算优化.md、计算复用实验.md、文献与设计依据.md，以及 context-mentor 的拒绝结论。最终报告脚本 release.py 先验证完整冻结矩阵、源文件、输入摘要、测试、SDK 回执和镜像，再打包公开证据：

    /root/miniconda3/envs/M2Gaze/bin/python -B 企业赛/V13/release.py --check-only
    /root/miniconda3/envs/M2Gaze/bin/python -B 企业赛/V13/release.py

该脚本使用服务器已安装 PyMuPDF 生成并检查 PDF；视觉验收图片仅放服务器 ignored delivery/visual-qa。没有平台运行脚本进入部署层。

实验与部署环境分别记录：本轮 ai-plus 为 CPython 3.12.12 / NumPy 2.5.4；镜像固定 NumPy 2.2.6 / SDK 1.0.4。除本地等价与配对回放，镜像环境另行核对真实 B/C 工件优化前后逐值一致，结果见 deployment-parity.json。不能把跨环境耗时直接作为同一硬件、同一依赖版本的速度比较。
