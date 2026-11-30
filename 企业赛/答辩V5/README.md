# 企业赛 V5 答辩资料

本目录保存两套独立材料的可编辑源文档与生成程序。冻结参赛实现位于同级 V5 目录。正式成绩以 2026-11-27 平台回执为准。

| 答辩包 | 内容 | 服务器成品目录 |
|---|---|---|
| V1 至 V5 演进 | 校赛起点、企业赛各代方法和同条件配对、历代原始证据、演进讲稿 | 企业赛/work/v5/defense/evolution |
| V5 技术详解 | 冻结版方法、正式成绩、扩展验证、技术创新、安全落地、完整源码和复现材料 | 企业赛/work/v5/defense/v5-detail |

在 BJTU 完整仓库根目录运行对应程序。

```bash
/root/miniconda3/envs/M2Gaze/bin/python -B 企业赛/答辩V5/build_evolution.py
/root/miniconda3/envs/M2Gaze/bin/python -B 企业赛/答辩V5/build_defense.py
```

依赖 Python、Matplotlib、python-docx、PyMuPDF、LibreOffice 与 Noto Sans CJK SC。演进包从历代已归档的公开回放复算配对结果，技术详解包核对 V5 正式回执、冻结输入和镜像。生成结果保存在 Git 忽略目录。构建使用既有证据，无需平台额度。

复现实验先阅读企业赛 V5 README 和三项分支文档，再按校赛 README 准备授权 SDK、数据和起点。请保留源码包相对路径。平台回执包含排名资格和材料审核两个独立口径，最终审核以主办方结论为准。
