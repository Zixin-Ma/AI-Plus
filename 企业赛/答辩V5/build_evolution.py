"""Build the V1–V5 evolution report and package its historical evidence."""
import json
from pathlib import Path
from statistics import mean, median
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import build_defense as defense
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
WORK = defense.WORK
OUT = WORK / "defense/evolution"
TITLE = "从V1到V5的工业模型续训演进"
SCRIPT = "V1至V5演进讲稿"
FIGURES = {"history": "图1_历代逐批释放配对", "v3_recovery": "图2_V3轴承静态回退",
           "v4_serving": "图3_V4运行时相同检查点"}
ARCHIVES = {
    "企业V1": WORK.parent / "delivery/公开实验证据.zip",
    **{f"企业V{version}": WORK.parent / f"v{version}/delivery/公开实验证据.zip"
       for version in range(2, 6)},
}
PAIRINGS = (
    ("校赛 V2 → 企业 V1", "企业V1", ("campus", "enterprise"), (1, 2)),
    ("企业 V1 → V2", "企业V2", ("v1", "v2"), (3, 4)),
    ("企业 V2 → V3", "企业V3", ("v2", "v3"), (5, 6, 7)),
    ("企业 V3 → V4", "企业V4", ("v3", "v4"), (8, 9, 10)),
    ("企业 V4 → V5", "企业V5", ("v4", "v5"), (11, 12, 13)),
)
METRICS = ("mean", "worst", "forget", "delay")


def zip_json(archive, path):
    return json.loads(archive.read(path))


def archived_pair(archive, versions, orders):
    rounds = {}
    for version in versions:
        records = [zip_json(archive, f"replay/drift-{version}-{task}-{order}.json")
                   for task in "ABC" for order in orders]
        defense.require(all(len(record["rounds"]) == 10 for record in records),
                        f"Incomplete historical replay: {version}/{orders}")
        rounds[version] = records
    for left, right in zip(*(rounds[v] for v in versions), strict=True):
        for previous, current in zip(left["rounds"], right["rounds"], strict=True):
            for field in ("stage", "train", "selection", "audit", "static"):
                defense.require(previous[field] == current[field],
                                f"Unmatched field {field} in {versions} on orders {orders}")
    return {v: {m: mean(r[m] for r in records) for m in METRICS} for v, records in rounds.items()}


def history_data():
    entries = {}
    for index, (label, name, versions, orders) in enumerate(PAIRINGS):
        with ZipFile(ARCHIVES[name]) as archive:
            paired = archived_pair(archive, versions, orders)
            if index >= 2:
                protocol = zip_json(archive, "protocol.json")
                defense.require(tuple(protocol["confirmation"]) == orders, f"Unexpected orders for {name}")
                saved = zip_json(archive, "paired-summary.json")["confirm/drift"]
                for version in versions:
                    for metric in METRICS:
                        defense.require(abs(saved[version]["all"][metric] - paired[version][metric]) < 1e-10,
                                        f"Recomputed {metric} is inconsistent for {name}/{version}")
            first, upgrade = (paired[v] for v in versions)
            entries[label] = {
                "archive": name, "order_ids": orders, "paired_streams": 3 * len(orders),
                "baseline": first, "upgrade": upgrade,
            }
    with ZipFile(ARCHIVES["企业V3"]) as archive:
        v2, v3 = [zip_json(archive, f"replay/drift-v{v}-B-7.json")["rounds"][9] for v in (2, 3)]
        group = v3["stage"]
        defense.require(v2["stage"] == group and v2["static"] == v3["static"] and v3["audit"] == 105,
                        "Historical bearing case differs from the report")
        stage_example = {"order": 7, "round": 10, "stage": group, "audit_rows": v3["audit"],
                         "rmse_min": {"静态参照": v3["static"][group], "企业 V2": v2["metrics"][group],
                                      "企业 V3": v3["metrics"][group]}}
    with ZipFile(ARCHIVES["企业V4"]) as archive:
        rows = zip_json(archive, "sdk-latency.json")["rows"]
    latency = {}
    for task in "ABC":
        latency[task] = []
        for runtime in ("v3", "v4"):
            runs = [r for r in rows if (r["task"], r["source"], r["runtime"]) == (task, "v3", runtime)]
            defense.require(len(runs) == 5 and all(r["n"] == 600 for r in runs),
                            f"Incomplete serving trial for {task}/{runtime}")
            latency[task].append(median(r["p95_us"] for r in runs))
    return {"相邻版本配对": entries, "V3轴承案例": stage_example, "V4等价推理P95微秒": latency}


def charts(data, dest):
    defense.style_charts()
    dest.mkdir()
    figures = {}
    low = {name: [row["baseline"]["worst"]*100, row["upgrade"]["worst"]*100]
           for name, row in data["相邻版本配对"].items()}
    figures["history"] = defense.paired(low, "各流最低收益均值（%）", height=2.13)
    fig, ax = defense.axes(height=2.05, xlabel="当前阶段 RMSE（分钟）")
    values = data["V3轴承案例"]["rmse_min"]
    bars = ax.barh(list(values), list(values.values()), color=[defense.GRAY, defense.RED, defense.TEAL],
                   height=.5)
    ax.invert_yaxis()
    ax.bar_label(bars, fmt="%.2f", padding=5, fontsize=9)
    ax.set_xlim(0, 515)
    ax.grid(axis="x", color=defense.GRID, lw=.65)
    figures["v3_recovery"] = fig
    fig, ax = defense.axes(height=2.25, xlabel="同一检查点的热 p95（微秒）")
    ticks = np.arange(3)
    data_rows = list(data["V4等价推理P95微秒"].values())
    for index, (label, color) in enumerate((("V3 运行时", defense.GRAY), ("V4 运行时", defense.TEAL))):
        bars = ax.barh(ticks + (-.16 if index == 0 else .16),
                       [row[index] for row in data_rows], label=label, color=color, height=.28)
        ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=8.5)
    ax.set_yticks(ticks, ("A 气体", "B 轴承", "C 发动机"))
    ax.set(xlim=(0, 720), ylim=(2.42, -1))
    ax.legend(loc="upper left", ncol=2, fontsize=8, borderaxespad=.1)
    ax.grid(axis="x", color=defense.GRID, lw=.65)
    figures["v4_serving"] = fig
    for key, fig in figures.items():
        fig.savefig(dest / (FIGURES[key] + ".png"), dpi=270)
        plt.close(fig)


def historical_evidence(archive):
    for name, path in ARCHIVES.items():
        defense.check_archive(path)
        archive.write(path, f"原始记录/{name}/公开实验证据.zip")
        repo_dir = defense.ENTERPRISE / name.removeprefix("企业")
        for source in sorted(repo_dir.glob("*.md")):
            archive.write(source, f"原始记录/{name}/{source.name}")
    campus = defense.ROOT / "校赛"
    for name in ("README.md", "V2/实测结果.md", "V2/平台复盘_2026-11-26.md"):
        archive.write(campus/name, "原始记录/校赛/"+name)
    official = next((WORK/"formal").glob("*.zip"))
    with ZipFile(official) as archive_formal:
        for name in archive_formal.namelist():
            if name.startswith("历史对照/") and "正式" in name:
                archive.writestr("原始记录/平台/"+name, archive_formal.read(name))
    for name, path in {
        "企业V4试运行.json": WORK.parent/"v4/platform/trial-report.json",
        "企业V5试运行.json": WORK/"platform/trial-report.json",
        "企业V5正式/formal-report.json": WORK/"formal/formal-report.json",
        "企业V4与V5/comparison.json": WORK/"platform/comparison.json",
    }.items():
        archive.write(path, f"原始记录/平台/{name}")


def main():
    data = history_data()
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="evolution-build-", dir=WORK) as folder:
        stage = Path(folder)
        figures = stage/"图表"
        charts(data, figures)
        title, notes = stage/(TITLE+".docx"), stage/(SCRIPT+".docx")
        header = "McCarthy  /  V1 至 V5 版本演进"
        defense.write_document(HERE/"演进报告.md", title, figures, FIGURES, header)
        defense.write_document(HERE/"演进讲稿.md", notes, header_text=header)
        subprocess.run(["libreoffice", "-env:UserInstallation="+(stage/"office-profile").as_uri(),
                        "--headless", "--convert-to", "pdf:writer_pdf_Export", "--outdir",
                        str(stage), str(title), str(notes)], check=True, capture_output=True, text=True)
        report_pdf, notes_pdf = (p.with_suffix(".pdf") for p in (title, notes))
        pages = defense.audit_pdf(report_pdf, 9)
        defense.audit_pdf(notes_pdf)
        chart_data = stage/"图表数据.json"
        chart_data.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        instructions = stage/"阅读说明.txt"
        instructions.write_text(
            "先读演进 PDF 或可编辑 Word，再用演进讲稿准备约四分钟介绍。\n"
            "原始记录按版本保存，包含研发分支文档、公开证据和正式平台回执。\n"
            "冻结 V5 的公式、实施、源码与复现见独立的企业赛V5技术详解包。\n", encoding="utf-8")
        outputs = [title, report_pdf, notes_pdf, chart_data, instructions, *sorted(figures.iterdir())]
        package = stage/"V1至V5演进答辩包.zip"
        with ZipFile(package, "w", ZIP_DEFLATED, compresslevel=6) as archive:
            for file in outputs:
                archive.write(file, file.relative_to(stage))
            historical_evidence(archive)
        items = defense.check_archive(package)
        sums = stage/"SHA256SUMS.txt"
        sums.write_text("".join(f"{defense.sha(p)}  {p.relative_to(stage)}\n" for p in [*outputs, package]),
                        encoding="utf-8")
        (OUT/figures.name).mkdir(exist_ok=True)
        for file in [*outputs, package, sums]:
            file.replace(OUT/file.relative_to(stage))
        print(f"Evolution report: {pages} pages, {len(FIGURES)} figures, {items} package entries")


if __name__ == "__main__":
    main()
