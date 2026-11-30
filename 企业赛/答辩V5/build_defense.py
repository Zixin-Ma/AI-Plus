"""Build the V5 defense package from the archived formal and public evidence."""
import hashlib
import json
from pathlib import Path
import re
import shutil
from statistics import mean, median
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import fontManager
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pymupdf
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
ENTERPRISE = HERE.parent
ROOT = ENTERPRISE.parent
V5 = ENTERPRISE / "V5"
WORK = ENTERPRISE / "work/v5"
OUT = WORK / "defense"
REPORT = "企业赛V5答辩报告"
SCRIPT = "企业赛V5讲稿与问答"
IMAGE_HASH = "66cc7901d2f322e2035804f62910cb4e2c05905a45aa421374125883ed72aeb1"
PUBLIC_ARCHIVE = WORK / "delivery/公开实验证据.zip"
HISTORY = ("校赛 V2 → 企业 V1", "企业 V1 → V2", "企业 V2 → V3", "企业 V3 → V4", "企业 V4 → V5")
HISTORY_VALUES = [[-15.566, -6.970], [-7.389, -.879], [-10.893, -2.059], [-2.848, -2.788], [-1.531, -.630]]
GAS = {
    "V4": [32.20, 7.15],
    "概率 PCA": [21.57, 10.58],
    "幅度条件轨迹": [20.95, 11.01],
    "加权早期片段": [26.90, 5.40],
    "双通道扰动": [24.30, 7.40],
    "证据平滑截断": [27.10, 6.40],
    "等权概率混合": [21.90, -2.80],
    "V5 双证据限幅": [11.23, 13.20],
}
CASES = ("逐批释放", "回访换块", "复测裁决", "官方固定池", "平台节奏")
CASE_KEYS = ("drift", "fresh", "fresh-measured", "official", "trace")
BLUE = "#176B8A"
TEAL = "#08786B"
INK = "#163248"
GRAY = "#738492"
GRID = "#D8E2E9"
RED = "#AB493A"
FONT = "Noto Sans CJK SC"

OUTPUT_NAMES = {
    "history": "图1_逐代公开配对",
    "loop": "图2_自主更新与部署",
    "gas": "图3_气体机制筛选",
    "bearing": "图4_FEMTO整机配对",
    "correction": "图5_发动机部署限幅",
    "matrix": "图6_最低收益变化",
    "platform": "图7_C逐轮公开验证",
    "stages": "图8_正式阶段收益",
    "cold": "图9_SDK冷启动",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def workspace_datasets(record):
    return {item["key"]: item for item in record["report"]["workspace_report"]["datasets"]}


def evidence():
    freeze = read(WORK / "freeze.json")
    protocol = read(WORK / "protocol.json")
    public = ROOT / "校赛/work"
    frozen_input_files = {V5 / name: digest for name, digest in freeze["code"].items()}
    frozen_input_files.update({public / name: digest for name, digest in freeze["public_inputs"].items()})
    frozen_input_files.update({ENTERPRISE / "V4" / name: digest for name, digest in protocol["reference"].items()})
    frozen_input_files[WORK / "protocol.json"] = freeze["protocol"]
    frozen_input_files[WORK / "delivery/harness.tar"] = IMAGE_HASH
    for path, digest in frozen_input_files.items():
        require(sha(path) == digest, f"Digest mismatch: {path}")
    receipt = read(WORK / "formal/formal-report.json")
    analysis = read(WORK / "formal/analysis.json")
    result = receipt["objective_result"]
    require(result == analysis["objective"], "Formal report and analysis disagree")
    require(receipt["run"]["status"] == "completed" and receipt["run"]["scoring_state"] == "scored",
            "Missing scored formal run")
    require(abs(sum(result["objective_components"].values()) - result["objective_score"]) < 1e-10,
            "Objective components do not sum to the official score")
    require(abs(result["objective_score"] - 23.034385241808444) < 1e-10,
            "Archived formal result differs from the report")
    v4 = workspace_datasets(read(ENTERPRISE / "work/v4/platform/trial-report.json"))
    v5 = workspace_datasets(read(WORK / "platform/trial-report.json"))
    final = workspace_datasets(receipt)
    trace = {}
    def promotions(rows):
        return [r["round_index"] for r in rows if r["decision"] == "promote"]
    for task in "ABC":
        a, b, f = v4[task], v5[task], final[task]
        require(all(len(x["rounds"]) == 10 and x["record_complete"] for x in (a, b, f)),
                f"Incomplete task records: {task}")
        require(f["metrics"] == b["metrics"] and promotions(f["rounds"]) == promotions(b["rounds"]),
                f"Trial/formal mismatch: {task}")
        for left, right in zip(a["rounds"], b["rounds"], strict=True):
            for field in ("train_rows", "validation_rows"):
                require(left["configuration"][field] == right["configuration"][field],
                        f"Mismatched trial releases: {task}/{field}")
        if task == "C":
            for version, rows in (("V4", a["rounds"]), ("V5", b["rounds"])):
                trace[version] = {"rmse": [r["validation_metrics"]["rmse"] for r in rows],
                                  "promotions": promotions(rows),
                                  "validation_rows": [int(r["configuration"]["validation_rows"]) for r in rows]}
    verified = read(WORK / "verification.json")
    require((verified["status"], verified["pairs"], verified["recorded_rounds"],
             verified["paired_rounds"]["confirm"], verified["bearing_changed_pairs_of_rounds"])
            == ("passed", 192, 3840, 450, 0), "Public evidence counts differ")
    summary = read(WORK / "paired-summary.json")
    matrix = []
    for key in CASE_KEYS:
        s = summary[f"confirm/{key}"]
        for version in ("v4", "v5"):
            runs = {task: [read(WORK / f"replay/{key}-{version}-{task}-{order}.json")
                           for order in protocol["confirmation"]] for task in "ABC"}
            for group in (*"ABC", "all"):
                records = runs[group] if group != "all" else sum(runs.values(), [])
                require(all(len(r["rounds"]) == 10 for r in records), "Missing confirmation rounds")
                for metric in ("mean", "worst", "forget", "delay"):
                    require(abs(s[version][group][metric] - mean(r[metric] for r in records)) < 1e-10,
                            f"Confirmation summary mismatch: {key}/{version}/{group}/{metric}")
        matrix.append([100 * (s["v5"][task]["worst"] - s["v4"][task]["worst"]) for task in "ABC"])
    folds = read(WORK / "bearing/folds.json")["FEMTO"]["folds"]
    cold = read(WORK / "cold-start.json")["runs"]
    cold_medians = {}
    for task in "ABC":
        cold_medians[task] = {}
        for condition in ("plain", "cache"):
            values = [r["cold_process_ms"] for r in cold if r["task"] == task and r["variant"] == condition]
            require(len(values) == 7, f"Missing cold-start repeats: {task}/{condition}")
            cold_medians[task][condition] = median(values)
    return {
        "history": {"comparisons": dict(zip(HISTORY, HISTORY_VALUES)),
                    "source": "历次评测汇总与V5正式评测建议.md；逐批训练配对、各流最低收益均值（%）"},
        "gas": {"points": GAS, "source": "V5/气体实验.md；最大回撤（百分点）、各流最低收益均值（%）"},
        "bearing": {"rmse": {name: [row[k]["rmse"] for k in ("baseline", "endpoints")]
                            for name, row in folds.items()}, "source": "bearing/folds.json"},
        "correction": {"limit_cycles": 65., "extension_fraction": .5, "source": "V5/engine.py"},
        "matrix": {"cases": CASES, "treatments": CASE_KEYS, "tasks": list("ABC"), "worst_delta_pp": matrix,
                   "source": "paired-summary.json、replay/"},
        "platform": {"C": trace, "source": "试运行的 report.workspace_report.datasets.C.rounds"},
        "stages": {"stage_gains": {k: result["datasets"][k]["stage_gains"] for k in "ABC"},
                   "source": "formal-report.json 的 objective_result"},
        "cold": {"median_ms": cold_medians, "source": "cold-start.json"},
    }


def style_charts():
    path = subprocess.check_output(["fc-match", "-f", "%{file}", FONT], text=True).strip()
    require(Path(path).is_file(), "The CJK plotting font is unavailable")
    fontManager.addfont(path)
    plot_font = next(font.name for font in reversed(fontManager.ttflist) if font.fname == path)
    plt.rcParams.update({
        "font.family": plot_font,
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "axes.unicode_minus": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def axes(width=6.85, height=2.35, ylabel=None, xlabel=None):
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.tick_params(length=0)
    return fig, ax


def paired(data, label, show_delta=False, height=2.35):
    fig, ax = axes(height=height, xlabel=label)
    rows = np.array(list(data.values()))
    positions = np.arange(len(rows))
    ax.hlines(positions, rows.min(1), rows.max(1), color="#AEBFC7", lw=2)
    ax.scatter(rows[:, 0], positions, label="起始版本" if not show_delta else "V4",
               marker="o", s=36, facecolor="white", edgecolor=GRAY, lw=1.4, zorder=3)
    ax.scatter(rows[:, 1], positions, label="升级版本" if not show_delta else "V5",
               marker="D", s=30, color=TEAL, zorder=4)
    ax.set_yticks(positions, data)
    ax.set_ylim(len(rows)-.52, -1.05)
    ax.grid(axis="x", color=GRID, lw=.65)
    if show_delta:
        ax.set_xlim(27, 240)
        for y, (v4, v5) in enumerate(rows):
            ax.text(237, y, f"{v5-v4:+.2f}", va="center", ha="right", fontsize=9,
                    color=TEAL if v5 < v4 else RED)
    else:
        ax.set_xlim(-17.5, 2.8)
        ax.axvline(0, color=GRAY, ls=":", lw=1)
    ax.legend(loc="upper left", ncol=2, fontsize=8, borderaxespad=.1, handletextpad=.2)
    return fig


def loop_figure():
    fig, ax = plt.subplots(figsize=(6.85, 2.30))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    boxes = [
        (.026, .60, "载入父产物", "权重、Adam、静态参照"),
        (.350, .60, "诊断与规划", "公开统计、有限动作"),
        (.674, .60, "候选训练与上传", "续训并比较内部候选"),
        (.674, .15, "当轮复测", "主指标、弱组、训练探针"),
        (.350, .15, "有限选择与守门", "候选、父产物或许可历史"),
        (.026, .15, "部署与留痕", "当前产物逐行预测"),
    ]
    for index, (x, y, title, desc) in enumerate(boxes):
        face = "#E2F2F0" if index in (1, 4) else "#EDF3F7"
        ax.add_patch(FancyBboxPatch((x, y), .30, .245, boxstyle="round,pad=0.003,rounding_size=.025",
                                    linewidth=1., edgecolor=GRID, facecolor=face))
        ax.text(x+.15, y+.154, title, ha="center", va="center", fontsize=12, weight="bold")
        ax.text(x+.15, y+.07, desc, ha="center", va="center", fontsize=9, color=GRAY)
    for a, b in zip(boxes, boxes[1:]):
        xa, ya = a[:2]
        xb, yb = b[:2]
        start, stop = ((xa+.15, ya-.005), (xb+.15, yb+.250)) if xa == xb else (
            ((xa+.301, ya+.123), (xb-.001, yb+.123)) if xb > xa
            else ((xa-.001, ya+.123), (xb+.301, yb+.123)))
        ax.annotate("", xy=stop, xytext=start, arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.1,
                                                               shrinkA=0, shrinkB=0, mutation_scale=9))
    ax.text(.5, .025, "下一轮以宿主确认的当前部署产物作为父模型", color=TEAL, ha="center", va="bottom")
    return fig


def charts(data, dest):
    style_charts()
    dest.mkdir()
    figures = {
        "history": paired(data["history"]["comparisons"], "各流最低收益均值（%）", height=2.04),
        "loop": loop_figure(),
        "bearing": paired(data["bearing"]["rmse"], "留出整机 RMSE（分钟）", show_delta=True, height=2.50),
    }
    fig, ax = axes(height=2.56, ylabel="各流最低收益均值（%）", xlabel="历史最大回撤均值（百分点）")
    for name, (x, y) in data["gas"]["points"].items():
        active = name.startswith("V5")
        ax.scatter(x, y, color=TEAL if active else GRAY, s=48 if active else 22)
        offsets = {"概率 PCA": (7, -10), "幅度条件轨迹": (7, 4), "等权概率混合": (7, -2),
                   "V4": (-9, 4), "加权早期片段": (6, -6), "证据平滑截断": (6, 7),
                   "双通道扰动": (-6, -9), "V5 双证据限幅": (6, 2)}
        offset = offsets[name]
        ax.annotate(name, (x,y), xytext=offset, va="center", ha="left" if offset[0] > 0 else "right",
                    textcoords="offset points", fontsize=8.2, color=TEAL if active else INK)
    ax.set(xlim=(8, 36), ylim=(-5, 16))
    ax.grid(color=GRID, lw=.65)
    figures["gas"] = fig
    fig, ax = axes(height=2.18, xlabel="网络输出的原始残差（循环）", ylabel="实际修正（循环）")
    limit = data["correction"]["limit_cycles"]
    extension = data["correction"]["extension_fraction"]
    x = np.array([-110., -limit, 0., limit, 110.])
    y = np.clip(x, -limit, limit) * np.where(x > 0, extension, 1.)
    ax.plot(x, x, "--", color=GRAY, lw=1.15, label="原始残差")
    ax.plot(x, y, color=TEAL, lw=2.1, label="限幅与延寿缩放")
    ax.axhline(0., color=GRID, lw=.75)
    ax.scatter([-limit, limit], [-limit, limit*extension], color=TEAL, s=24)
    ax.annotate("缩短最多 65 循环", (-limit, -limit), xytext=(13, -11),
                textcoords="offset points", fontsize=8)
    ax.annotate("延寿最多 32.5 循环", (limit, limit*extension), xytext=(0, -15),
                textcoords="offset points", ha="center", fontsize=8)
    ax.set(xlim=(-112, 112), ylim=(-112, 112))
    ax.legend(loc="upper left", ncol=2, fontsize=8)
    figures["correction"] = fig
    fig, ax = axes(height=2.00)
    values = np.array(data["matrix"]["worst_delta_pp"])
    cmap = LinearSegmentedColormap.from_list("shift", ("#E9A48D", "#F7FAFB", "#68B8AF"))
    limits = max(3., abs(values).max())
    ax.imshow(values, cmap=cmap, vmin=-limits, vmax=limits, aspect="auto")
    ax.set_xticks(range(3), ("A 气体", "B 轴承", "C 发动机"))
    ax.set_yticks(range(5), data["matrix"]["cases"])
    for (i,j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:+.2f}" if abs(value) >= .005 else "0.00",
                ha="center", va="center", fontsize=10)
    ax.spines["bottom"].set_visible(False)
    figures["matrix"] = fig
    fig, ax = axes(height=2.53, xlabel="训练轮次", ylabel="公开验证 RMSE（循环）")
    rounds = np.arange(1,11)
    for version, color, fmt in (("V4", GRAY, "--"), ("V5", TEAL, "-")):
        record = data["platform"]["C"][version]
        vals, promoted = np.array(record["rmse"]), np.array(record["promotions"])
        ax.plot(rounds, vals, fmt, color=color, label=version, lw=1.7)
        ax.scatter(promoted, vals[promoted-1], color=color, s=24, zorder=4)
    for round_id in (4,7,9):
        ax.axvline(round_id, color=GRID, lw=1)
    ax.grid(axis="y", color=GRID, lw=.65)
    ax.set_xticks(rounds)
    ax.legend(loc="lower left", ncol=2, fontsize=9)
    figures["platform"] = fig
    fig, ax = axes(height=2.40, ylabel="官方阶段收益")
    tick_x, tick_labels = [], []
    x = 0
    for task, vals in data["stages"]["stage_gains"].items():
        pos = np.arange(x,x+len(vals))
        ax.bar(pos, vals, color=[RED if val < 0 else BLUE for val in vals], width=.65)
        for p, val in zip(pos, vals):
            if val < 0:
                ax.text(p, val-.08, f"{val:.3f}", va="top", ha="center", fontsize=8, color=RED)
        tick_x.extend(pos)
        tick_labels.extend(f"{task}{i+1}" for i in range(len(vals)))
        x += len(vals)+1
    ax.axhline(0, color=GRAY, linewidth=.75)
    ax.set_xticks(tick_x, tick_labels, fontsize=8)
    ax.set_ylim(-.72, 2.08)
    ax.grid(axis="y", color=GRID, lw=.65)
    figures["stages"] = fig
    fig, ax = axes(height=2.23, xlabel="首个响应（毫秒）")
    y = np.arange(3)
    for condition, shift, color, label in (("plain", -.16, GRAY, "无字节码"), ("cache", .16, TEAL, "有字节码")):
        vals = [data["cold"]["median_ms"][task][condition] for task in "ABC"]
        ax.barh(y+shift, vals, height=.28, color=color, label=label)
        for val, row in zip(vals, y+shift):
            ax.text(val+12, row, f"{val:.1f}", va="center", fontsize=8.5)
    ax.set_yticks(y, ["A 气体", "B 轴承", "C 发动机"])
    ax.set(xlim=(0,1140), ylim=(2.38,-1.00))
    ax.grid(axis="x", color=GRID, lw=.65)
    ax.legend(loc="upper left", ncol=2, fontsize=8, borderaxespad=.1)
    figures["cold"] = fig
    for key, fig in figures.items():
        fig.savefig(dest / (OUTPUT_NAMES[key] + ".png"), dpi=270)
        plt.close(fig)


def set_font(style, size, color=INK, bold=False):
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.color.rgb = RGBColor.from_string(color[1:])
    style.font.bold = bold
    style.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), FONT)


def link(paragraph, label, href):
    relationship = paragraph.part.relate_to(href, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), relationship)
    run = OxmlElement("w:r")
    prop = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), TEAL[1:])
    prop.append(color)
    run.append(prop)
    node = OxmlElement("w:t")
    node.text = label
    run.append(node)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def rich(paragraph, line, bold=False):
    for part in re.split(r"(\*\*[^*]+\*\*|\[[^\]]+\]\(https?://[^)]+\)|`[^`]+`)", line):
        if part.startswith("**"):
            paragraph.add_run(part[2:-2]).bold = True
        elif part.startswith("[") and "](http" in part:
            label, href = part[1:-1].split("](", 1)
            link(paragraph, label, href)
        elif part:
            paragraph.add_run(part.strip("`")).bold = bold


def doc_table(doc, rows):
    n = len(rows[0])
    fractions = {2: (.33,.67), 3: (.24,.39,.37), 4: (.46,.19,.19,.16),
                 5: (.41,.1475,.1475,.1475,.1475)}[n]
    table = doc.add_table(rows=0, cols=n)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for column, fraction in zip(table.columns, fractions):
        column.width = Cm(17.4*fraction)
    for index, values in enumerate(rows):
        row = table.add_row()
        no_split = OxmlElement("w:cantSplit")
        row._tr.get_or_add_trPr().append(no_split)
        if index == 0:
            row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for cell, fraction, value in zip(row.cells, fractions, values, strict=True):
            cell.width = Cm(17.4*fraction)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            shade = OxmlElement("w:shd")
            shade.set(qn("w:fill"), "DBECEA" if not index else ("F1F6F8" if index % 2 else "FFFFFF"))
            cell._tc.get_or_add_tcPr().append(shade)
            p = cell.paragraphs[0]
            p.style = "Table Text"
            p.paragraph_format.keep_with_next = index == 0
            rich(p, value, bold=not index)
    space = doc.add_paragraph()
    space.paragraph_format.space_after = Pt(0)
    space.paragraph_format.line_spacing = Pt(3)


def write_document(source, target, figures=None):
    from docx.enum.style import WD_STYLE_TYPE
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin, section.bottom_margin = Cm(1.75), Cm(1.55)
    section.left_margin = section.right_margin = Cm(1.8)
    section.header_distance, section.footer_distance = Cm(.70), Cm(.69)
    styles = doc.styles
    set_font(styles["Normal"], 11)
    styles["Normal"].paragraph_format.line_spacing = 1.24
    styles["Normal"].paragraph_format.space_after = Pt(6)
    set_font(styles["Title"], 25, "#111820", True)
    title_para = styles["Title"].element.get_or_add_pPr()
    for border in title_para.findall(qn("w:pBdr")):
        title_para.remove(border)
    styles["Title"].paragraph_format.space_after = Pt(8)
    set_font(styles["Subtitle"], 11, GRAY)
    styles["Subtitle"].paragraph_format.space_after = Pt(13)
    set_font(styles["Heading 1"], 17, TEAL, True)
    styles["Heading 1"].paragraph_format.space_before = Pt(6)
    styles["Heading 1"].paragraph_format.space_after = Pt(9)
    set_font(styles["Caption"], 8.6, GRAY)
    styles["Caption"].paragraph_format.space_before = Pt(3)
    styles["Caption"].paragraph_format.space_after = Pt(7)
    set_font(styles["Quote"], 10.1, TEAL, True)
    styles["Quote"].paragraph_format.space_after = Pt(8)
    table_style = styles.add_style("Table Text", WD_STYLE_TYPE.PARAGRAPH)
    set_font(table_style, 9.4)
    table_style.paragraph_format.space_before = Pt(3)
    table_style.paragraph_format.space_after = Pt(3)
    table_style.paragraph_format.line_spacing = 1.13
    for name in ("Header", "Footer"):
        set_font(styles[name], 8.5, GRAY)
    header = section.header.paragraphs[0]
    header.text = "McCarthy  /  企业赛 V5技术答辩" if figures is not None else "McCarthy  /  企业赛 V5现场答辩"
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("企业赛 V5  /  ")
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    lines = iter(source.read_text(encoding="utf-8").splitlines())
    table_rows = []
    for line in lines:
        if line.startswith("|"):
            row = [cell.strip() for cell in line.strip("|").split("|")]
            if not all(re.fullmatch(r"[-:]+", cell) for cell in row):
                table_rows.append(row)
            continue
        if table_rows:
            doc_table(doc, table_rows)
            table_rows.clear()
        if not line:
            continue
        if line.startswith("# "):
            doc.add_paragraph(line[2:], "Title")
            doc.core_properties.title = line[2:]
        elif line.startswith("## "):
            doc.add_heading(line[3:], 1)
        elif line == "<!-- page -->":
            doc.add_page_break()
        elif line.startswith("[[") and figures:
            key = line[2:-2]
            picture = doc.add_paragraph()
            picture.paragraph_format.keep_with_next = True
            picture.paragraph_format.space_after = Pt(1)
            picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
            picture.add_run().add_picture(str(figures / (OUTPUT_NAMES[key] + ".png")), width=Cm(17.3))
        else:
            style = ("Caption" if re.match(r"图 \d+　",line) else "Quote" if line.startswith("> ")
                     else "Subtitle" if line.startswith("企业赛 V5 技术答辩报告") else "Normal")
            rich(doc.add_paragraph(style=style), line.removeprefix("> "))
    if table_rows:
        doc_table(doc, table_rows)
    doc.core_properties.author = "McCarthy"
    doc.save(target)


def audit_pdf(path, expected=None):
    with pymupdf.open(path) as document:
        if expected is not None:
            require(len(document) == expected, f"{path.name}: expected {expected}, got {len(document)} pages")
        for index, page in enumerate(document, 1):
            plain = page.get_text().replace(" ", "")
            require(len(plain) > 130 and "\ufffd" not in plain, f"Sparse page or corrupt glyph: {path.name} {index}")
            if expected is not None:
                marker = f"\n{index:02d}"
                require(marker in plain, f"Section {index} not on the expected page: {path.name}")
        return len(document)


def source_bundle(path):
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location("v5_release", V5 / "release.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    with TemporaryDirectory(dir=path.parent) as tmp:
        frozen = Path(tmp) / "source.zip"
        module.bundles(frozen, Path(tmp) / "evidence.zip")
        with ZipFile(frozen) as original, ZipFile(path, "w", ZIP_DEFLATED, compresslevel=7) as archive:
            for name in original.namelist():
                archive.writestr(name, original.read(name))
            for name in ("README.md", "答辩报告.md", "讲稿与问答.md", "build_defense.py"):
                archive.write(HERE / name, (HERE / name).relative_to(ROOT))
            archive.writestr("答辩源码与依赖说明.txt", (
                "完整 V5 生产与研究入口位于 企业赛/V5。源码按原相对路径解压。\n"
                "校赛/README.md 说明评测 SDK、公开投影、基础镜像和依赖的授权准备方式。\n"
                "企业赛/答辩V5/README.md 说明答辩材料生成。证据包与冻结镜像属于独立发布件。\n"
                "正式平台回执优先于正式评测前写成的 V5 README 状态。\n"))


def evidence_bundles(dest, figure_data):
    with ZipFile(PUBLIC_ARCHIVE) as original, ZipFile(dest / "V5公开实验证据.zip", "w", ZIP_DEFLATED, compresslevel=7) as archive:
        for name in original.namelist():
            archive.writestr(name, original.read(name))
        archive.writestr("答辩图表数据.json", json.dumps(figure_data, ensure_ascii=False, indent=2))
    with ZipFile(dest / "V5平台评测证据.zip", "w", ZIP_DEFLATED, compresslevel=7) as archive:
        for name in ("formal-report.json", "analysis.json", "trial-consistency.json",
                     "selected-submission.json", "企业赛V5正式评测分析.md"):
            archive.write(WORK / "formal" / name, f"formal/{name}")
        for name in ("trial-report.json", "comparison.json", "企业赛V5与V4试运行对比.md",
                     "历次评测汇总与V5正式评测建议.md"):
            archive.write(WORK / "platform" / name, f"trial/{name}")
        archive.write(ENTERPRISE / "work/v4/platform/trial-report.json", "trial/V4-trial-report.json")
        formal_archives = list((WORK / "formal").glob("*.zip"))
        require(len(formal_archives) == 1, "Missing archived history for the official score")
        with ZipFile(formal_archives[0]) as history:
            for name in history.namelist():
                if name.startswith("历史对照/") and "校赛" in name:
                    archive.writestr(name, history.read(name))


def check_archive(path):
    with ZipFile(path) as archive:
        require(archive.testzip() is None, f"Corrupt ZIP: {path.name}")
        names = archive.namelist()
        require(len(names) == len(set(names)), f"Duplicate archive entries: {path.name}")
        for name in names:
            file = Path(name)
            require(not file.is_absolute() and ".." not in file.parts and
                    file.name not in ("AGENTS.md", "credentials.json") and not file.name.startswith(".env") and
                    file.suffix.lower() not in (".npz", ".h5", ".pem", ".key"),
                    f"Unexpected archive entry: {name}")
        if path.name == "V5完整源码.zip":
            expected = {(V5 / item.name).relative_to(ROOT).as_posix() for item in V5.glob("*.py")}
            require(expected <= set(names), "Missing a V5 Python module")
            for name in names:
                if name.endswith(".py"):
                    compile(archive.read(name), name, "exec")
            for name, digest in read(WORK/"freeze.json")["code"].items():
                frozen = (V5 / name).relative_to(ROOT).as_posix()
                require(hashlib.sha256(archive.read(frozen)).hexdigest() == digest, f"Wrong archived code: {frozen}")
        return len(names)


def main():
    figure_data = evidence()
    OUT.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="defense-build-", dir=WORK) as tmp:
        stage = Path(tmp)
        figures = stage / "图表"
        charts(figure_data, figures)
        docx = stage / (REPORT + ".docx")
        notes = stage / (SCRIPT + ".docx")
        write_document(HERE / "答辩报告.md", docx, figures)
        write_document(HERE / "讲稿与问答.md", notes)
        subprocess.run(["libreoffice", "-env:UserInstallation=" + (stage / "office-profile").as_uri(),
                        "--headless", "--convert-to", "pdf:writer_pdf_Export", "--outdir",
                        str(stage), str(docx), str(notes)], check=True, capture_output=True, text=True)
        report_pdf, script_pdf = stage / (REPORT + ".pdf"), stage / (SCRIPT + ".pdf")
        report_pages, notes_pages = audit_pdf(report_pdf, 15), audit_pdf(script_pdf)
        source_bundle(stage / "V5完整源码.zip")
        evidence_bundles(stage, figure_data)
        for name in ("V5完整源码.zip", "V5公开实验证据.zip", "V5平台评测证据.zip"):
            print(name, check_archive(stage / name), "entries")
        files = [docx, report_pdf, script_pdf, stage/"V5完整源码.zip",
                 stage/"V5公开实验证据.zip", stage/"V5平台评测证据.zip"]
        index = stage / "阅读说明.txt"
        index.write_text(
            "企业赛 V5 答辩材料\n\n"
            "答辩报告提供 PDF 与可编辑 Word。讲稿与问答 PDF 按约八分钟准备。\n"
            "完整源码包括生产 V5、V1–V4 对照及校赛准备依赖。证据 ZIP 分为公开回放与平台回执两个文件。\n"
            "图表为可直接用于答辩展示的 PNG，底层数据位于公开证据的 答辩图表数据.json。\n"
            "冻结镜像位于服务器 企业赛/work/v5/delivery/harness.tar，独立保存。\n"
            f"镜像 SHA-256 {IMAGE_HASH}\n", encoding="utf-8")
        files.append(index)
        checksums = stage / "SHA256SUMS.txt"
        all_files = [*files, *sorted(figures.glob("*.png"))]
        checksums.write_text("".join(f"{sha(p)}  {p.relative_to(stage)}\n" for p in all_files), encoding="utf-8")
        package = stage / "企业赛V5答辩资料.zip"
        with ZipFile(package, "w", ZIP_DEFLATED, compresslevel=7) as archive:
            for path in [*all_files, checksums]:
                archive.write(path, path.relative_to(stage))
        check_archive(package)
        (OUT / figures.name).mkdir(exist_ok=True)
        for path in [*all_files, checksums, package]:
            path.replace(OUT / path.relative_to(stage))
        print(f"Report pages: {report_pages}; notes pages: {notes_pages}; figures: {len(OUTPUT_NAMES)}")
        print(OUT)


if __name__ == "__main__":
    main()
