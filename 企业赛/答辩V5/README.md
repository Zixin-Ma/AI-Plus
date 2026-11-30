# 企业赛 V5 答辩资料

本目录保存答辩报告和讲稿的可编辑源文档，以及可重复生成 PDF、Word、图表、源码和证据归档的程序。冻结参赛实现位于同级 V5 目录。正式成绩以 2026-11-27 平台回执为准。

在 BJTU 仓库根目录运行：

```bash
/root/miniconda3/envs/M2Gaze/bin/python -B 企业赛/答辩V5/build_defense.py
```

依赖 Python、Matplotlib、python-docx、PyMuPDF、LibreOffice 与 Noto Sans CJK SC。程序读取同仓库已保存的 V5 评测和公开证据，并校验冻结输入和镜像。生成结果位于 Git 忽略目录 `企业赛/work/v5/defense`。若已有材料，重新生成时先在同一磁盘完整验证，再替换成品。构建无需请求平台、发布记录或重新训练模型。

复现实验先阅读 `企业赛/V5/README.md` 和三项分支文档，再按 `校赛/README.md` 准备授权 SDK、数据和起点。请保留源码包相对路径。平台回执包含排名资格和材料审核两个独立口径，最终审核以主办方结论为准。
