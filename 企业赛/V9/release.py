"""Assemble the reproducible, offline V9 release from verified server records."""
import hashlib
import html
import json
from pathlib import Path
import re
from statistics import mean
from zipfile import ZipFile, ZIP_DEFLATED

import pymupdf as pdf

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / "work/v9"
DEST = WORK / "delivery"
VERSIONS = ("v5", "v8", "v9")
TASKS = "ABC"
LABELS = {"anchored": "官方起点", "feedback": "增量反馈",
          "transfer": "跨工况选型", "fresh-measured": "交替漂移"}
SOURCES = {
    "A": ("[xRFM 核特征学习对照，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ecbc5963c05a83e07404c028b55b29bc-Abstract-Conference.html)",
          "[E-nose 时间复现项目](https://github.com/SuperAIfuture/E-nose)"),
    "B": ("[物理引导的分阶段轴承迁移，2026 年 10 月](https://doi.org/10.1002/qre.70461)",
          "[rul-adapt](https://github.com/tilman151/rul-adapt)"),
    "C": ("[航空发动机维护代价研究，PHM 2026 年 11 月](https://doi.org/10.36001/ijphm.2026.v17i2.5107)",
          "[SafeBound](https://doi.org/10.1016/j.ress.2026.113547)",
          "[aeromaintain-ai](https://github.com/EfeErim/aeromaintain-ai)"),
}


def read(name):
    return json.loads((WORK / name).read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pct(x):
    return f"{100*x:.2f}%"


def chain(values, fmt=pct):
    return " / ".join(fmt(x) for x in values)


def pair_stack(audit, summary):
    out = {}
    records = [r for r in audit["data"] if r["part"] == "confirm"]
    for mode in LABELS:
        for task in TASKS:
            pairs = [r["stage_means"] for r in records if r["mode"] == mode and r["task"] == task]
            m = summary["confirm/"+mode]
            assert len(pairs) == 8 and all(len(row) == len(VERSIONS) for row in pairs)
            result = {}
            for i, base in enumerate(VERSIONS[:2]):
                checks = [(min(row[-1]) - min(row[i])) for row in pairs]
                result[base] = dict(floor_win=sum(v > 1.e-9 for v in checks),
                                    floor_tie=sum(abs(v) <= 1.e-9 for v in checks),
                                    floor_loss=sum(v < -1.e-9 for v in checks),
                                    mean_delta=m["v9"][task]["stage_mean"] - m[base][task]["stage_mean"],
                                    floor_delta=m["v9"][task]["stage_floor"] - m[base][task]["stage_floor"])
            out[mode + "/" + task] = result
    return out


def sections():
    all_scores = read("paired-summary.json")
    audit = read("audit.json")
    assert audit["pairs"] == 132 and audit["observations"] == 3960
    endpoints = read("objective-audit.json")
    assert endpoints["count_streams"] == 288
    deltas = pair_stack(audit, all_scores)
    (WORK/"paired-decisions.json").write_text(json.dumps(deltas, indent=2))

    def measures(mode, task, name):
        return [all_scores["confirm/"+mode][version][task][name] for version in VERSIONS]

    docs = []
    docs.append(("企业赛 V9 冻结验证", "V9 以 V5 正式结果为目标，以 V8 的失败和成功案例确定对照。部署保留官方 Harness SDK 与 PyTRiO Qwen3.8-27B 接口。以下隐藏结果来自已有报告，V9 完成了公开数据验证。",
                 ["任务","V5 平台隐藏参照","V8 平台实测","V9 生产选择及专项结果"],
                 [["A 气体","准确率 89.071% / 宏 F1 88.641%","88.314% / 87.734%","稳健原型和低频类权重，首轮宏 F1 0.8890 → 0.9084"],
                  ["B 轴承","MAE 259.38 / RMSE 331.53 分钟","251.24 / 324.92 分钟","设备等权、工况校准守恒，V8→V9 公开首轮 RMSE 460.38 → 455.84"],
                  ["C 发动机","MAE 37.455 / RMSE 52.885 / NASA 250.93 亿","37.375 / 53.398 / 425.76 亿","双侧尾部训练及部署门控，106 台公开整机 NASA 比 V5 低 13.3%"]],
                 ["选型优先满足同批验证、静态参照和历史保留检查。在合格项中，Qwen 依据带方向和单位的测量值给出部署决定。训练标签、划分日期和补充数据仅在各自允许的阶段使用。",
                  "公开回放检验五项客观评分对应的现象，正式分及 V9 隐藏收益仍需赛方报告。本轮未启动比赛平台评测。"]))
    for page_title, modes in (("官方起点与增量反馈",("anchored","feedback")),
                              ("跨工况与交替漂移",("transfer","fresh-measured"))):
        rows = []
        for mode in modes:
            for task in TASKS:
                cases = endpoints["summary"][mode+"/"+task]
                floors = [cases[v]["minimum"] for v in VERSIONS]
                averages = [cases[v]["average"] for v in VERSIONS]
                positive = [cases[v]["positive_floor_count"] for v in VERSIONS]
                rows.append([LABELS[mode],task,chain(averages),chain(floors),chain(positive,lambda n:f"{n}/8")])
        notes = ["一个阶段可有多轮。表中只计算阶段结束时实际部署的工件，再按阶段等权平均或取最低值。分类按宏 F1，回归按 RMSE。",
                 "本地分母使用静态指标。平台归一化分母为同阶段目标与基线的差。各划分共用公开数据。"]
        if modes[0] == "anchored":
            notes.append("增量反馈保持官方起点，另划公开标签按节奏分批进入训练，十轮中均从选型和审计排除。")
            case_c = [r["nasa"] for r in audit["data"] if r["part"] == "confirm" and r["mode"] == "anchored" and r["task"] == "C"]
            count = sum(len(r) == 3 and r[2] < r[0] for r in case_c)
            change = 1 - mean(r[2] for r in case_c)/mean(r[0] for r in case_c)
            notes.append(f"逐轮 NASA 诊断中，官方起点 C 有 {count}/{len(case_c)} 个划分的每样本代价下降，按流均值降 {pct(change)}。")
        else:
            notes.append("跨工况选型排除当前工况。交替漂移以连续出现的一段工况为一个代理阶段，同一工况后续再次出现时另计一段。")
        docs.append((page_title, "每格为 V5 / V8 / V9。最低收益为正的划分表示该流每个阶段末均超过静态参照。",
                     ["协议","任务","阶段末平均收益","阶段末最低收益","最低收益为正的划分"],rows,notes))
    recorded = endpoints["v5_official_reproduction"]
    docs.append(("赛方补充计分口径", "先用阶段末实际工件的主指标，与同阶段的静态基线和参照归一化。最终工件的汇总和历史保持另计。",
                 ["分项","正式计算","V5 回执复核"],
                 [["漂移流综合 / 15","包内先平均原始阶段收益，各包均值限制在 0–1 后相加乘 5",f"{recorded['drift_points']:.6f} / 15"],
                  ["最低阶段 / 5","在各包各取最低阶段收益，分别限制在 0–1 后取三包均值乘 5",f"{recorded['worst_stage_points']:.0f} / 5"],
                  ["资源效率 / 5","三包原始均值等权，非正直接 0 分，正收益由综合收益除以成本后排名",f"效率 {recorded['efficiency_at_recorded_cost']:.6f}，回执 5 / 5"]],
                 ["成本等于 CPU 核秒 ÷ 3,600、GPU 秒 ÷ 3,600、已结算 Token ÷ 1,000,000、已释放标签 ÷ 1,000 四项相加。资源收益绝对值不超过 10⁻¹² 时为零。",
                  "资源名次按冻结计分批次比较每个其它队伍最高效率，并列取平均名次。正收益且仅一队得 5 分，多队用 max(1, 5 − floor(5 × (名次 − 1) ÷ (队数 − 1)))。",
                  "本轮加算阶段末口径。逐轮回撤、恢复与原预登记汇总保存在证据包，供定位具体退步。"]))
    rows = []
    for task in TASKS:
        rows.append([task,chain(measures("anchored",task,"forget")),chain(measures("anchored",task,"delay"),lambda x:f"{x:.3f}"),
                     chain([v/8 for v in measures("anchored",task,"cpu")],lambda x:f"{x:.2f}"),
                     chain(measures("anchored",task,"prediction_us"),lambda x:f"{x:.1f}"),
                     chain([v/8 for v in measures("anchored",task,"prompt_bytes")],lambda x:f"{x:,.0f}")])
    study = {}
    for name in ("tail","tail-economy"):
        files = list((WORK/"controller"/name).glob("*.json"))
        assert len(files) == 9
        data = [json.loads(f.read_text()) for f in files]
        study[name] = dict(cpu=sum(r["cpu"] for d in data for r in d["rounds"]),
                           floor=mean(d["stage_floor"] for d in data),
                           count=sum(r["stable_followup"] for d in data for r in d["rounds"]))
    assert study["tail-economy"]["count"] > 0
    saved = pct(1 - study["tail-economy"]["cpu"]/study["tail"]["cpu"])
    docs.append(("稳定、恢复与资源", "官方起点八个划分汇总。每格依次为 V5 / V8 / V9。回撤和恢复轮数越低越好。CPU 和提示字节按每条十轮流报告。",
                 ["任务","历史最大回撤","恢复延迟（轮）","训练 CPU 秒","单条 CPU µs","提示字节"],
                 rows,
                 [f"固定 V8 发动机专家做控制器消融。9 条开发流中，完全相同的训练、验证和父工件触发 {study['tail-economy']['count']} 次轻量继续试验，CPU 节省 {saved}，最低阶段均值 {pct(study['tail']['floor'])} → {pct(study['tail-economy']['floor'])}。",
                  "事件摘要只在候选对比需要时发送。表中提示字节来自同一模拟宿主，正式 Token 和计费时间由实际网关记录。",
                  "恢复定义为阶段切换后首次出现非负静态相对收益的等待轮数。历史回撤按已见阶段的最佳值到当前值计算。"]))
    diagnostic = read("engine-controller-diagnostic.json")
    old, tail = diagnostic["legacy"], diagnostic["tail"]
    docs.append(("实际选型记录中的反例", "把 V8 试运行中的已记录评审输入代入 V9 的门槛和输出格式。此实验核对数值规则及允许动作，不执行模型服务。",
                 ["V8 记录","候选与父工件差异","V9 规则结果"],
                 [["A 第 10 轮","公开宏 F1 +0.174 个百分点 / 最低代理组 −0.32 个百分点","明确两项增减方向，推荐候选供复核"],
                  ["C 第 2 轮","公开 RMSE −0.305% / NASA +21.43%","NASA 增幅超过配给，拦截"],
                  ["C 第 9 轮","公开 RMSE +0.345% / NASA −52.72%","RMSE 代价低于 0.5% 且保留检查通过，可选"]],
                 ["NASA 使用 log(1 + 每条样本的平均代价)，保持同批候选排序。RMSE、分组收益和历史保留共同限制低代价候选的部署范围。",
                  f"固定 V9 发动机头在 8 条开发交替流隔离 NASA 检查，NASA 降 {pct(1-tail['nasa']/old['nasa'])}，平均阶段收益 {pct(old['stage_mean'])} → {pct(tail['stage_mean'])}，最低收益 {pct(old['stage_floor'])} → {pct(tail['stage_floor'])}。",
                  "气体置信度分层和轴承频谱联合分组在开发对照中未改变选择。"]))

    docs.append(("研究与复现", "全部 396 条十轮流完成，开发划分与锁定确认分开。公开资料及逐轮审计均可复算。实际评分与资源上限以平台为准。",
                 ["任务","研究设计与开放实现","补充数据验证粒度"],
                 [["A","时间顺序验证、类内漂移惩罚与低频类权重","一年电子鼻按日期聚类，DS-PS 按独立重复和浓度"],
                  ["B","物理频谱约束与共享寿命先验，设备等权残差校准","XJTU、FEMTO 整机留出，KAIST 检查训练支持范围"],
                  ["C","双侧非对称代价，从公开工况整组留出检查尾部风险","公开 C-MAPSS 按完整发动机划分，外部 N-CMAPSS 按台留出"]],
                 ["A 依据 "+"、".join(SOURCES["A"])+"。",
                  "B 依据 "+"、".join(SOURCES["B"])+"。",
                  "C 依据 "+"、".join(SOURCES["C"])+"。",
                  "冻结清单、镜像审计、逐轮摘要、SDK 运行记录和分项实验见证据包。镜像 SHA-256 "+read("artifact-audit.json")["archive_sha256"]+"。"]))
    return docs


def render(docs):
    title = "企业赛V9冻结验证报告"
    stylesheet = """*{color:#223638;font-family:sans-serif}
        h1{font-size:31px;margin:0 0 12px;color:#123c39}
        p{font-size:14px;line-height:1.46;margin:13px 0}
        a{color:#126158}
        table{border-collapse:collapse;width:100%;margin:16px 0}
        th,td{text-align:left;font-size:13.8px;padding:8px 6px;border-bottom:1px solid #ccdcd6}
        th{background:#deeee8;color:#14544a;font-weight:bold}"""
    output = pdf.open()
    md = ["# "+title, ""]
    for index,(heading, intro, fields, rows, notes) in enumerate(docs,1):
        def paragraph(line):
            clean = html.escape(line)
            clean = re.sub(r"\[([^\]]+)\]\((https://[^)]+)\)", r'<a href="\2">\1</a>',clean)
            return "<p>"+clean+"</p>"

        def row(tag, vals):
            return "<tr>"+"".join(f"<{tag}>{html.escape(str(v))}</{tag}>" for v in vals)+"</tr>"

        pg=output.new_page(width=842,height=595)
        pg.draw_rect(pdf.Rect(0,0,842,11),color=None,fill=(.08,.28,.25))
        pg.insert_text((38,41),"BJTU   /   INDUSTRIAL AI     |     ENTERPRISE V9", fontsize=10,color=(.10,.35,.31))
        body = ("<h1>"+html.escape(heading)+"</h1>"+paragraph(intro)+"<table>"+row("th",fields)
                +"".join(row("td",r) for r in rows)+"</table>"+"".join(paragraph(n) for n in notes))
        remaining, scale=pg.insert_htmlbox(pdf.Rect(38,59,804,545),body,css=stylesheet)
        assert remaining>=0 and scale>=.85,(heading,remaining,scale)
        pg.draw_line((38,554),(804,554),color=(.74,.84,.79))
        pg.insert_text((38,575),"McCarthy    /    PUBLIC VALIDATION",fontsize=8.5)
        pg.insert_text((756,575),f"{index} / {len(docs)}",fontsize=9)
        md.extend(("## "+heading,"",intro,"","|"+"|".join(fields)+"|","|"+"|".join(["---"]*len(fields))+"|"))
        md.extend("|"+"|".join(map(str,r))+"|" for r in rows)
        for n in notes:
            md.extend(("",n))
        md.append("")
    (DEST/(title+".md")).write_text("\n".join(md))
    output.set_metadata({"title": title, "author": "McCarthy"})
    output.subset_fonts()
    path = DEST/(title+".pdf")
    output.save(path, garbage=4, deflate=True)
    output.close()
    with pdf.open(path) as check:
        assert len(check) == len(docs) and all(len(pg.get_text())>130 for pg in check)
        for pg in check:
            pg.get_pixmap(matrix=pdf.Matrix(.7,.7))
    assert path.stat().st_size < 2_000_000


def pack():
    files=["protocol.json","audit.json","freeze.json","paired-summary.json","paired-decisions.json",
           "objective-audit.json","historical-review.json","engine-controller-diagnostic.json","artifact-audit.json","tests.log","verify_image.log","engine/summary.json",
           "engine/bootstrap-official.json","gas/verify-production.json","gas/full-production.json",
           "gas/calendar-production.json","gas/year-production.json","bearing/production_checks.json",
           "bearing/opening-v5-v8-production.json","bearing/folds-v5-v8-production.json"]
    out = DEST/"V9公开实验证据.zip"
    with ZipFile(out, "w", ZIP_DEFLATED) as zip_file:
        for name in files:
            src=WORK/name
            zip_file.write(src,name)
        for folder in ["replay","controller","bearing-controller","opening-history","controller-engine"]:
            for src in sorted((WORK/folder).rglob("*.json")):
                zip_file.write(src,src.relative_to(WORK))
        for src in sorted(HERE.glob("*.md")):
            zip_file.write(src,"分项说明/"+src.name)
    with ZipFile(out) as zip_file:
        assert zip_file.testzip() is None
        assert all(n.endswith((".json",".log",".md")) for n in zip_file.namelist())
    assert out.stat().st_size<12_000_000
    out = DEST/"SHA256SUMS.txt"
    out.write_text("".join(f"{sha(f)}  {f.name}\n" for f in sorted(DEST.iterdir()) if f.is_file() and f != out))


def main():
    assert (WORK/"tests.log").read_text().strip().endswith("OK")
    logs=(WORK/"verify_image.log").read_text()
    assert all(f"{key} round {i}:" in logs for key in TASKS for i in (1,2,3))
    image=DEST/"harness.tar"
    proof=read("artifact-audit.json")
    assert proof["archive_bytes"]==image.stat().st_size and proof["archive_sha256"]==sha(image)
    config=("企业赛 V9 / McCarthy\n"
            "控制模型 Qwen/Qwen3.8-27B，PyTRiO。temperature=0，规划/复核上限 56/32 Token，服从 SDK 预算。\n"
            "平台 Linux/amd64，CPython 3.12，NumPy 2.2.6，Harness SDK 1.0.4，CPU 单线程。\n"
            "入口 python3 /app/harness.py，支持 describe、train、predict，容器用户 65534:65534。\n"
            "A 工况稳健原型，B 设备等权工况校准，C 双侧尾部残差和 NASA 部署门槛。\n"
            "保留原检查点格式及静态回退，使用宿主提供的数据和模型网关。\n"
            "镜像标签 bjtu-rsi:enterprise-v9\nSHA-256 "+proof["archive_sha256"]+"\n")
    (HERE/"模型配置.txt").write_text(config)
    (DEST/"模型配置.txt").write_text(config)
    render(sections())
    (DEST/"企业赛客观计分规则.md").write_bytes((HERE/"客观计分规则.md").read_bytes())
    pack()


if __name__ == "__main__":
    main()
