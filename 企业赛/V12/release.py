"""Assemble the frozen V12 evaluation report and its public evidence on BJTU."""
import hashlib
import html
import json
from pathlib import Path
import re
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

import pymupdf as pdf

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / "work/v12"
DEST = WORK / "delivery"
TITLE = "企业赛V12冻结验证报告"
VERSIONS = ("v5", "v11", "v12")
TASKS = {"A": "气体识别", "B": "轴承寿命", "C": "发动机寿命"}
MODES = {"anchored": "官方起点", "feedback": "增量反馈",
         "transfer": "跨工况选型", "fresh-measured": "交替漂移"}
STUDIES = {"A": "气体实验.md", "B": "轴承实验.md", "C": "发动机实验.md"}
LINK = re.compile(r"\[([^\]]+)\]\((https://[^)]+)\)")


def read(name):
    return json.loads((WORK / name).read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def number(value):
    return f"{value:.3f}"


def whole(value):
    return f"{value:,.0f}"


def precise(value):
    return f"{value:.5f}"


def pct(value):
    return f"{100 * value:.2f}%"


def chain(values, fmt=number):
    return " / ".join(fmt(v) for v in values)


def versions(data, prefix, task=""):
    suffix = f"/{task}" if task else ""
    return [data[f"{prefix}/{v}{suffix}"] for v in VERSIONS]


def triple(rows, key, fmt=number):
    return chain([r[key] for r in rows], fmt)


def difference(value):
    return f"{value:+.3f}"


def floor_pairs(scores, mode, task):
    paired = {}
    for s in scores["streams"]:
        if s["part"] != "confirm" or s["mode"] != mode or s["task"] != task or s["version"] not in VERSIONS:
            continue
        paired.setdefault(s["seed"], {})[s["version"]] = s["metrics"]["stage_floor"]
    assert len(paired) == 8 and all(set(v) == set(VERSIONS) for v in paired.values())
    deltas = [v["v12"] - v["v11"] for v in paired.values()]
    wins = sum(v > 1e-9 for v in deltas)
    losses = sum(v < -1e-9 for v in deltas)
    return f"{wins} / {len(deltas)-wins-losses} / {losses}"


def terminal_nasa_pairs(scores, mode):
    paired = {}
    for stream in scores["streams"]:
        if stream["part"] == "confirm" and stream["mode"] == mode and stream["task"] == "C" and stream["version"] in VERSIONS:
            paired.setdefault(stream["seed"], {})[stream["version"]] = stream["metrics"]["terminal_nasa_per_row"]
    assert len(paired) == 8 and all(set(row) == set(VERSIONS) for row in paired.values())
    changes = []
    for before in ("v5", "v11"):
        delta = [row["v12"]/row[before]-1 for row in paired.values()]
        wins = sum(d < -1e-9 for d in delta)
        losses = sum(d > 1e-9 for d in delta)
        changes.append(f"{100*median(delta):+.1f}%（{wins}/{len(delta)-wins-losses}/{losses}）")
    return " / ".join(changes)



def method_sources():
    lines = []
    for key, title in STUDIES.items():
        body = (HERE / title).read_text(encoding="utf-8")
        cited = list(dict.fromkeys(LINK.findall(body)))
        selected = cited[:3]
        if selected:
            links = " · ".join(f"[{label}]({url})" for label, url in selected)
            lines.append(f"{key} {TASKS[key]}。{links}")
    return lines


def report_sections(scores, proof):
    by_run = scores["aggregate"]
    by_task = scores["tasks"]
    official = scores["v5_official"]
    rows = []
    for mode, label in MODES.items():
        data = versions(by_run, f"confirm/{mode}")
        rows.append([label, *[triple(data, k) for k in
                     ("drift_points", "worst_stage_points", "recovery", "retention", "public_subtotal")]])
    changes = []
    for mode in MODES:
        _, b, v = versions(by_run, f"confirm/{mode}")
        changes.append(f"{MODES[mode]} {difference(v['public_subtotal']-b['public_subtotal'])}")
    yield ("企业赛 V12 冻结验证",
           "四项分使用公开审计阶段和固定参照。每格依次为 V5 / V11 / V12，分数取八个冻结确认划分的算术平均。",
           ("协议", "漂移流 /15", "最低阶段 /5", "恢复 /5", "历史保持 /5", "四项合计 /30"),
           rows,
           ["相对 V11，四项小计变化为 " + "，".join(changes) + " 分。",
            "公开代理采用 A 宏 F1 上界 1、B/C RMSE 下界 0。正式隐藏阶段有独立参考和指定漂移事件，资源排名以实耗和冻结队列为准。",
            "主评估为官方起点及增量反馈。跨工况选型和交替漂移检查发布机制变化对同一组候选的影响。",
            "新确认组的 C 恢复分在四种协议均与 V11 相同，开发组的恢复改善未复现。A 跨工况的恢复提高，另有最终宏 F1 的取舍。",
            "V12 完成服务器离线验证。模型调用由公共回放宿主模拟，未使用比赛平台额度。"])
    for title, modes in (("主评估的阶段末收益", ("anchored", "feedback")),
                         ("跨工况与交替漂移", ("transfer", "fresh-measured"))):
        rows = []
        for mode in modes:
            for task in TASKS:
                data = versions(by_task, f"confirm/{mode}", task)
                rows.append([MODES[mode], task, triple(data, "stage_mean", pct),
                             triple(data, "stage_floor", pct),
                             chain([round(8*d["positive_floor"]) for d in data], lambda n: f"{n}/8"),
                             floor_pairs(scores, mode, task)])
        notes = [
            "每次完整阶段取末轮实际部署工件。A 使用宏 F1，B/C 使用 RMSE。表中收益以该阶段静态指标为分母，正值表示超越静态基线。",
            "各划分共用公开数据。逐案胜平负用于看稳定性，样本重叠需要在解读时考虑。",
        ]
        if modes[0] == "anchored":
            notes.append("增量反馈使用单独预留的公开标签，反馈样本与选型、审计不重合。每个确认划分配对核对训练、选型、审计及静态起点。")
        else:
            notes.append("跨工况选型排除当前工况。交替流将连续出现的一段工况记为一个阶段，同一工况后续返回时计为新的阶段。")
        yield (title, "每格 V5 / V11 / V12。末列为 V12 对 V11 的最低阶段收益胜 / 平 / 负。",
               ("协议", "任务", "阶段末平均收益", "阶段末最低收益", "最低收益为正的划分", "胜 / 平 / 负"), rows, notes)
    terminal_rows = []
    for mode in MODES:
        data = versions(by_task, f"confirm/{mode}", "C")
        terminal_rows.append([MODES[mode], triple(data, "terminal_primary"),
                              triple(data, "terminal_nasa_per_row", whole),
                              triple(data, "terminal_late_nasa_per_row", whole),
                              triple(data, "terminal_early_nasa_per_row", whole)])
    yield ("发动机最终工件与误差方向",
           "每格 V5 / V11 / V12。以每条公开流最后部署的工件预测同一整机留出池，先按行归一化，再对八个划分等权平均。",
           ("公开协议", "RMSE 循环", "NASA / 行", "高估 NASA / 行", "低估 NASA / 行"),
           terminal_rows, [
               "NASA 指数惩罚使少量偏大误差支配总和。高估和低估的指数分母分别为 10 和 13 个循环，两个方向都按全部样本平均，因此可以相加。",
               "阶段 NASA 使用每阶段当时部署的工件。阶段分数使用赛方指定的 RMSE。两类代价保存在公开证据包中。",
               "按划分对比 NASA 比值的中位变化与胜/平/负。前一项相对 V5，后一项相对 V11。"
               + "。".join(f"{label} {terminal_nasa_pairs(scores, mode)}" for mode,label in MODES.items()) + "。",
               "整池在每条配对流中按同一批整机划定。各划分共用公开来源，平台隐藏结果另由正式测评给出。",
           ])
    terminal_rows = []
    for mode in MODES:
        a = versions(by_task, f"confirm/{mode}", "A")
        b = versions(by_task, f"confirm/{mode}", "B")
        terminal_rows.append([MODES[mode], triple(a, "terminal_primary", lambda x: f"{x:.4f}"),
                              triple(a, "terminal_accuracy", lambda x: f"{x:.4f}"),
                              triple(b, "terminal_primary", lambda x: f"{x:.2f}"),
                              triple(b, "terminal_mae", lambda x: f"{x:.2f}")])
    yield ("气体与轴承最终工件",
           "每格 V5 / V11 / V12。最终工件在同一公开审计池测量，各协议取八个确认划分的均值。",
           ("公开协议", "A 宏 F1", "A 准确率", "B RMSE 分钟", "B MAE 分钟"),
           terminal_rows, [
               "气体还在两个补充设备数据集做整段日期、重复编号和浓度留出。与公开阶段末回放方向冲突的模型改动保留在实验记录中。",
               "轴承保持 V11 工况条件专家与发布选择。额外按整个设备分组验证补充数据，检验跨工况校正对长短寿命的影响。",
           ])
    rows = []
    for mode in MODES:
        data = versions(by_run, f"confirm/{mode}")
        rows.append([MODES[mode], triple(data, "recovery"), triple(data, "spaced_recovery"),
                     triple(data, "retention"), triple(data, "cpu_seconds", lambda x: f"{x:.2f}"),
                     triple(data, "prompt_bytes", lambda x: f"{x:,.0f}")])
    feedback = versions(by_run, "confirm/feedback")
    yield ("恢复、抗遗忘和资源",
           "每格 V5 / V11 / V12。CPU 秒与提示字节为每条三包配对流合计，取八个确认划分均值。",
           ("协议", "恢复 /5", "间隔事件恢复 /5", "历史保持 /5", "CPU 秒", "提示字节"),
           rows, [
               "恢复从漂移前一阶段的实测指标出发，在下一次事件前首次过线得 5 除以恢复阶段数。主代理在每次工况转换处设事件，另以隔一个转换设事件复算。",
               "历史保持将最终部署工件和当时工件置于同一批旧审计样本。每批达到 95% 得满分，先按包平均，再按包等权。",
               "C 在确认组每个漂移事件的恢复得分逐一与 V11 相同。官方起点与增量反馈 C 的恢复均为 2.292/5。旧开发的恢复收益需要新的独立流继续验证。",
               "CPU 核秒取模拟训练过程实测，各版本并发时段的系统负载存在差异。单条微基准及其成本见任务报告，正式资源分由平台结算与排名决定。",
               f"增量反馈三包新增标签均值为 {triple(feedback, 'feedback_labels', lambda x: f'{x:,.0f}')}。提示字节属于模拟宿主观测，资源成本公式另含真实 CPU 核秒、GPU 秒、已结算 Token 与已释放标签。",
           ])
    development = read("selection-stress/summary.json")
    refined = {**read("selection-refined/summary.json"), **read("selection-final/summary.json")}
    decision = json.loads((HERE / "selection_decision.json").read_text(encoding="utf-8"))
    chosen = decision["selected"]
    rows = []
    for mode, label in MODES.items():
        key = "fresh" if mode == "fresh-measured" else mode
        before = development[f"{key}/v11"]
        after = development.get(f"{key}/{chosen}",refined.get(f"{key}/{chosen}"))
        data = [before,after]
        rows.append([label, triple(data, "stage_floor", pct), triple(data, "stage_mean", pct),
                     triple(data, "recovery"), triple(data, "nasa_per_row", whole)])
    yield ("发动机恢复选择消融",
           "每格为固定 V11 专家上的原选择器 / 最终选择器，使用已公开开发划分 501 至 508。确认组为 601 至 608。",
           ("开发协议", "最低收益", "平均收益", "恢复 /5", "最终 NASA / 行"),
           rows, [
               *decision["reason"],
               "缩步重试在上轮保留父工件且已有专家时启用，成对分组风险辅助候选排序。候选仍通过原有主指标、保持及 NASA 门槛。",
               "局部分组下界、回归主指标优先级和额外候选的独立对照存于证据包。采纳代码在全新确认划分运行前固定。",
           ])
    history = json.loads((WORK.parent/"v10/platform-trial/trial-analysis.json").read_text(encoding="utf-8"))["runs"]
    rows = []
    for version, label in (("v5","V5 正式"),("v8","V8 试运行"),("v10","V10 试运行")):
        data = history[version]["data"]
        rows.append([label, precise(data["A"]["metrics"]["macro_f1"]),
                     number(data["B"]["metrics"]["mae"]),
                     number(data["B"]["metrics"]["rmse"]), number(data["C"]["metrics"]["rmse"]),
                     f"{data['C']['metrics']['nasa_score']/1e8:.2f} 亿"])
    yield ("历史平台回执",
           "归档隐藏汇总解释 V12 的验证重点。V12 仅在服务器公开数据环境运行。",
           ("工件与评测", "A 宏 F1", "B MAE 分钟", "B RMSE 分钟", "C RMSE 循环", "C NASA 总和"),
           rows, [
               "V10 平台隐藏 B RMSE 相对 V5 降低 41.3%。V10 公开最终轮 A 宏 F1 优于 V5，隐藏整池方向发生反转。",
               "V10 平台隐藏 C 的 MAE 小幅下降，NASA 总和约为 V5 的 2.28 倍。平台隐藏回执只有总 NASA 代价，误差方向由公开整机留出另行复核。",
           ])
    rows = [
        ["漂移流综合", number(official["drift_points"]) + " / 15", "各包平均归一化阶段收益，分别截到 0 至 1 后相加乘 5"],
        ["最低阶段", number(official["worst_stage_points"]) + " / 5", "各包最小的归一化阶段收益，分别截到 0 至 1 后等权乘 5"],
        ["恢复", number(official["recovery"]) + " / 5", "漂移前阶段为基准，A 恢复到 90%，B/C 恢复到原 RMSE 除以 0.90"],
        ["历史保持", number(official["retention"]) + " / 5", "最终与历史旧工件在同一批样本比较，各批保持率除以 0.95 后截到 0 至 1"],
        ["资源效率", number(official["recorded_resource"]) + " / 5", "三包原始平均收益等权为分子，除以已结算成本后在冻结队列排名"],
    ]
    yield ("赛方口径与 V5 正式回执", f"复核冻结 V5 回执，总分 {official['replayed_total']:.6f} / 35。",
           ("分项", "回执复核", "统一计算依据"), rows, [
               f"资源成本 {official['cost']:.6f}，按回执成本复算效率 {official['efficiency']:.6f}，资源积分沿用回执的冻结批次名次换算。",
               "资源成本四项为 CPU 核秒 ÷ 3,600、GPU 秒 ÷ 3,600、已结算 Token ÷ 1,000,000、已释放标签数 ÷ 1,000。",
               "V12 的确认表使用同一套公式和公开数据。本轮公开回放没有真实结算或冻结排名。"])
    rows = []
    for task in TASKS:
        b, v = versions(by_task, "confirm/anchored", task)[1:]
        head = {"A": "尾部头的有界传感器一致性融合",
                "B": "保留已验证条件专家与发布选择",
                "C": "保留寿命专家并验证缩步重试"}[task]
        rows.append([f"{task} {TASKS[task]}", head,
                     f"{pct(b['stage_floor'])} 到 {pct(v['stage_floor'])}"])
    yield ("分项方法与复核证据",
           "生产工件和任务专项均在 BJTU 服务器冻结。分项实验给出实现、旧工件兼容性和补充数据结果。",
           ("任务", "训练与部署", "官方起点最低收益 V11 到 V12"),
           rows, [
               *method_sources(),
               "运行时只加载宿主已声明的工件。对已测不达门槛的模型，保留当前已部署工件或复评过去获准工件。",
               "以低权限用户在导出镜像内完成三包各三轮 SDK 验证。覆盖父工件摘要、候选上传、回执、回退与逐条推理。",
               "冻结清单、配对审计、确认阶段末、离线测试记录与镜像摘要一并归档。",
               f"镜像 SHA-256 {proof['archive_sha256']}。",
           ])


def render(docs):
    stylesheet = """
    *{color:#162e33;font-family:sans-serif}
    h1{font-size:30px;line-height:1.1;margin:0 0 13px;color:#123c39}
    p{font-size:13.5px;line-height:1.42;margin:10px 0}
    a{color:#126158}
    table{border-collapse:collapse;width:100%;margin:14px 0}
    th,td{text-align:left;font-size:12.7px;padding:9px 7px;border-bottom:1px solid #d2e2dc}
    th{background:#deeee8;color:#14544a;font-weight:bold}
    """
    output = pdf.open()
    md = ["# " + TITLE, ""]
    for page_number, (heading, intro, fields, rows, notes) in enumerate(docs, 1):
        def paragraph(line):
            escaped = html.escape(line)
            linked = LINK.sub(r'<a href="\2">\1</a>', escaped)
            return "<p>" + linked + "</p>"

        def row(tag, values):
            return "<tr>" + "".join(f"<{tag}>{html.escape(value)}</{tag}>" for value in values) + "</tr>"

        body = ("<h1>" + html.escape(heading) + "</h1>" + paragraph(intro) + "<table>"
                + row("th", fields) + "".join(row("td", r) for r in rows) + "</table>"
                + "".join(paragraph(note) for note in notes))
        page = output.new_page(width=842, height=595)
        page.draw_rect(pdf.Rect(0, 0, 842, 10), color=None, fill=(.08, .28, .25))
        page.insert_text((38, 40), "BJTU   /   INDUSTRIAL AI     |     ENTERPRISE V12",
                         fontsize=10, color=(.10, .35, .31))
        remaining, scale = page.insert_htmlbox(pdf.Rect(38, 60, 804, 547), body, css=stylesheet)
        if remaining < 0 or scale < .86:
            raise ValueError(f"Report page {page_number} is too dense: {remaining}, {scale}")
        page.draw_line((38, 554), (804, 554), color=(.74, .84, .79))
        page.insert_text((38, 574), "McCarthy    /    PUBLIC VALIDATION", fontsize=8.5)
        page.insert_text((756, 574), f"{page_number} / {len(docs)}", fontsize=8.5)
        md.extend(("## " + heading, "", intro, "", "|" + "|".join(fields) + "|",
                   "|" + "|".join(["---"] * len(fields)) + "|"))
        md.extend("|" + "|".join(r) + "|" for r in rows)
        for note in notes:
            md.extend(("", note))
        md.append("")
    output.set_metadata({"title": TITLE, "author": "McCarthy"})
    output.subset_fonts()
    path = DEST / (TITLE + ".pdf")
    output.save(path, garbage=4, deflate=True)
    output.close()
    with pdf.open(path) as document:
        assert len(document) == len(docs)
        for page, section in zip(document, docs):
            assert section[0] in page.get_text()
            page.get_pixmap(matrix=pdf.Matrix(.7, .7))
    assert path.stat().st_size < 2_000_000
    (DEST / (TITLE + ".md")).write_text("\n".join(md), encoding="utf-8")


def pack(replays):
    output = DEST / "V12公开实验证据.zip"
    required = ("protocol.json", "audit.json", "freeze.json", "paired-summary.json",
                "objective-audit.json", "artifact-audit.json", "tests.log", "verify_image.log", "refinement-amendment.json")
    studies = [path for directory in ("gas","bearing","engine","selection","selection-carry","selection-stress","selection-refined","selection-final","gas-selection")
               for path in sorted((WORK / directory).rglob("*.json"))]
    sources = (HERE / "README.md", HERE / "客观计分规则.md", HERE / "选择器实验.md", HERE / "selection_decision.json",
               *(HERE / name for name in STUDIES.values()))
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for name in required:
            archive.write(WORK / name, name)
        for path in [*studies, *replays]:
            archive.write(path, path.relative_to(WORK))
        for path in sources:
            archive.write(path, "复核说明/" + path.name)
    with ZipFile(output) as archive:
        assert archive.testzip() is None
    assert output.stat().st_size < 12_000_000
    manifest = DEST / "SHA256SUMS.txt"
    files = sorted(path for path in DEST.iterdir() if path.is_file() and path != manifest)
    manifest.write_text("".join(f"{sha(file)}  {file.name}\n" for file in files), encoding="utf-8")


def validate():
    assert (WORK / "tests.log").read_text(encoding="utf-8").strip().endswith("OK")
    logs = (WORK / "verify_image.log").read_text(encoding="utf-8")
    assert all(f"{task} round {i}:" in logs for task in TASKS for i in (1, 2, 3))
    protocol = read("protocol.json")
    assert read("freeze.json")["protocol"] == sha(WORK / "protocol.json")
    expected = (len(protocol["development"]) + len(protocol["confirmation"])) * len(MODES) * len(TASKS) * 4
    audit = read("audit.json")
    scores = read("objective-audit.json")
    assert scores["count"] == expected and len(scores["streams"]) == expected
    assert audit["observations"] == 10 * expected and audit["pairs"] == expected // 4
    image = DEST / "harness.tar"
    proof = read("artifact-audit.json")
    assert proof["archive_bytes"] == image.stat().st_size and proof["archive_sha256"] == sha(image)
    replays = sorted(WORK / "replay" / f"{s['mode']}-{s['version']}-{s['task']}-{s['seed']}.json"
                     for s in scores["streams"])
    assert len(set(replays)) == expected and all(path.is_file() for path in replays)
    return scores, proof, replays


def main():
    scores, proof, replays = validate()
    decision = json.loads((HERE / "selection_decision.json").read_text(encoding="utf-8"))
    config = (
        "企业赛 V12 / McCarthy\n"
        "控制模型 Qwen/Qwen3.8-27B，PyTRiO。temperature=0，规划与复核上限为 56 与 32 Token，服从 SDK 预算。\n"
        "Linux/amd64，CPython 3.12，NumPy 2.2.6，Harness SDK 1.0.4，单线程 CPU。\n"
        "入口 python3 /app/harness.py，支持 describe、train、predict。容器用户 65534:65534。\n"
        "候选来自当前宿主公开数据，比较阶段末表现、静态基线及已记录工件。\n"
        "镜像 bjtu-rsi:enterprise-v12\n"
        f"发动机发布门槛 {decision['selected']}\n"
        f"sha256 {proof['archive_sha256']}\n"
    )
    (DEST / "模型配置.txt").write_text(config, encoding="utf-8")
    (DEST / "企业赛客观计分规则.md").write_bytes((HERE / "客观计分规则.md").read_bytes())
    render(list(report_sections(scores, proof)))
    pack(replays)


if __name__ == "__main__":
    main()
