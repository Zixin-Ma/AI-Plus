"""Build the V13 public-proxy report and server-side evidence bundle after qualification.

This is an offline reporting tool. It contains no competition-platform client.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import re
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

import pymupdf as pdf

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / "work/v13"
DEST = WORK / "delivery"
TITLE = "企业赛V13冻结验证报告"
VERSIONS = ("v5", "v11", "v12", "v13")
TASKS = {"A": "气体识别", "B": "轴承寿命", "C": "发动机寿命"}
MODES = {
    "released-platform": "初始发布·逐轮规划",
    "feedback-platform": "追加反馈·逐轮规划",
    "transfer-platform": "跨工况·逐轮规划",
    "fresh-platform": "交替稀疏压力",
    "released-full": "初始发布·全强度",
    "released-half": "初始发布·半强度",
}
STUDIES = ("气体实验.md", "轴承实验.md", "发动机实验.md",
           "固定父专家混合实验.md", "文献与设计依据.md", "计算复用实验.md",
           "导师风险门控实验.md", "精确计算优化.md")
STANDARD = ("protocol.json", "audit.json", "freeze.json", "paired-summary.json",
            "objective-audit.json", "artifact-audit.json")
LINK = re.compile(r"\[([^\]]+)\]\((https://[^)]+)\)")
FIELDS = ("stage_mean", "stage_floor", "positive_floor", "recovery", "retention",
          "terminal_primary", "cpu_seconds", "prediction_us", "post_initial_updates",
          "last_selected_round", "stuck_at_first")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def number(value):
    if not math.isfinite(float(value)):
        raise ValueError("Report metrics must be finite")
    return f"{value:.3f}"


def compact(value):
    return f"{value:.3g}"


def pct(value):
    return f"{100*value:.2f}%"


def chain(rows, field, fmt=number):
    return " / ".join(fmt(row[field]) for row in rows)


def task_rows(scores, part, mode, task):
    return [scores["tasks"][f"{part}/{mode}/{v}/{task}"] for v in VERSIONS]


def streams(scores, part, mode, task):
    paired = {}
    for item in scores["streams"]:
        if item["part"] == part and item["mode"] == mode and item["task"] == task:
            paired.setdefault(item["seed"], {})[item["version"]] = item["metrics"]
    if not paired or any(set(row) != set(VERSIONS) for row in paired.values()):
        raise ValueError(f"Incomplete version pairing: {part}/{mode}/{task}")
    return paired


def wins(deltas, lower=False):
    sign = -1. if lower else 1.
    w = sum(sign*delta > 1e-9 for delta in deltas)
    l = sum(sign*delta < -1e-9 for delta in deltas)
    return f"{w}/{len(deltas)-w-l}/{l}"


def floor_pairs(scores, part, mode, task):
    paired = streams(scores, part, mode, task)
    return wins([row["v13"]["stage_floor"]-row["v12"]["stage_floor"] for row in paired.values()])


def nasa_pairs(scores, part, mode, before):
    paired = streams(scores, part, mode, "C")
    changes = []
    for row in paired.values():
        base = row[before]["terminal_nasa_per_row"]
        current = row["v13"]["terminal_nasa_per_row"]
        if base <= 0.:
            if current == 0.:
                changes.append(0.)
            else:
                return "参考为零，见逐案记录"
        else:
            changes.append(current/base-1.)
    return f"{median(changes):+.1%} ({wins(changes,lower=True)})"


def historical_metrics(path):
    data = read(path)
    packages = data["report"]["workspace_report"]["datasets"]
    return {row["key"]:row["metrics"] for row in packages}


def sections(scores, proof, part):
    n = len({row["seed"] for row in scores["streams"] if row["part"] == part})
    sample = "冻结确认" if part == "confirm" else "开发"
    order = "每格依次 V5 / V11 / V12 / V13。"
    equality=read(WORK/"equivalence-audit.json")
    yield ("V13 最终生产决策",
           "保留 V12 的预测与发布策略，只采纳逐值等价的计算复用。本轮没有获得足以安全上线的最低阶段收益提升。",
           ("任务","生产改动","未采纳的质量路线"),[
               ["A 气体","gas / prototype 和发布约束保持","跨日条件正则、弱类恢复：留出反例或零部署作用。"],
               ["B 轴承","复用批量阶段证据，保留条件专家","首轮缩步：恢复、历史保持及 FEMTO 对照退步。"],
               ["C 发动机","复用 backbone / core / anchor；导师关闭","读出调整、导师混合、风险收紧和上下文匹配均未联合过关。"],
           ],[
               f"四版本主矩阵共{len(scores['streams'])}条十轮流；V13 与 V12 的{equality['pairs']}组配对在部署选择、阶段指标和终端误差上完全一致。",
               "因此漂移、最低阶段、恢复和保持的本地代理均与 V12 一致。NASA 尾部也保持，没有以更频繁采用候选替代实质收益。",
               "资源优化只按具体分支和受控微基准陈述；正式资源分还取决于结算收益、标签和 Token 成本、冻结队伍排名。本轮未使用任何平台评测额度。",
           ])
    perf=read(WORK/"engine-compute/result.json")["timings"]
    fit=read(WORK/"bearing/fit-timing.json")
    yield ("精确计算复用及作用范围",
           "训练数据、模型参数、候选主指标与门控不变。以下为单线程交替微基准，不能外推为整场或单条 SDK 的相同比例提速。",
           ("分支","旧 CPU","新 CPU","验证范围"),[
               ["B 完整条件头批量每行","5.294 us","3.828 us","20/20配对更快，逐值相同。"],
               ["B 固定7032行拟合",f"{fit['fit_cpu_ms'][0]:.3f} ms",f"{fit['fit_cpu_ms'][1]:.3f} ms","20对中15对更快，配对中位。"],
               ["C 两 anchor family",f"{1000*perf['two_families_combined']['cpu_old_median']:.3f} ms",f"{1000*perf['two_families_combined']['cpu_new_median']:.3f} ms","合法 early-origin 分支结构；非全部C工件。"],
               ["C ordinal exercise",f"{1000*perf['single_family_ordinal_base_reuse']['cpu_old_median']:.3f} ms",f"{1000*perf['single_family_ordinal_base_reuse']['cpu_new_median']:.3f} ms","backbone调用2到1；固定合法分支测试。"],
               ["C 实际无ordinal单family",f"{1000*perf['single_family_base_reuse']['cpu_old_median']:.3f} ms",f"{1000*perf['single_family_base_reuse']['cpu_new_median']:.3f} ms","没有速度收益，不作普遍提速承诺。"],
           ],[
               "C 的28组逐值比较覆盖旧格式、NPZ、风险校准、单条、23049行及极端输入。B 另覆盖旧工件和16个完整设备。单条 serving 原本已有复用，保持原有路径。",
               "本地实验使用 NumPy2.5.4，镜像固定2.2.6；镜像内真实SDK训练B/C工件另外逐值对照旧/新和候选缓存，验证库版本差异下的等价性。",
               "原始逐对时间和数组检验留在证据包。并发矩阵CPU观测存在系统负载与频率差异，不能把全部耗时变化归因于本改动。",
           ])
    yield ("评估范围与协议修正",
           f"本报告汇总 {n} 个{sample}划分的服务器公开回放。公开代理用于配对比较，不推断隐藏成绩。",
           ("协议", "数据和决策机制"), [
               [MODES["released-platform"], "完整初始官方公开训练集；逐轮重放 V11 已记录规划；复核按实测生产偏好。"],
               [MODES["feedback-platform"], "完整初始池；追加独立预留公开标签；同样逐轮规划与实测复核。"],
               [MODES["transfer-platform"], "完整初始池；跨工况选型；同样逐轮规划与实测复核。"],
               [MODES["fresh-platform"], "明确的稀疏漂移压力测试，与真实首轮发布机制分开解释。"],
               [MODES["released-full"], "完整初始池；固定全强度规划敏感性。"],
               [MODES["released-half"], "完整初始池；固定半强度规划敏感性。"],
           ], [
               "关键修正：官方公开初始训练集 A=445、B=7,032、C=113,089 已是首轮可用数据，不能再按平台首末比例二次缩小。早先 growing 与 always-candidate / all-full 回放只保留为敏感性记录。",
               "主协议跟随已归档 V11 每轮工具和强度，evidence reviewer 使用生产测量偏好；不复现未知的未来规划器或隐藏流。完整未来训练释放不可得。",
               "初始 validation 本已完整可用；当前 valid_release 仍按历史初末比例遮蔽这批初始验证样本，属于人工 selection 可见性压力，不能称完整复现。C 另做完整初始 validation 的独立对照，具体记录见发动机实验。",
               "本轮没有调用比赛平台试运行或正式评测。运行时仅包含模型、推理、训练与 SDK 所需模块，不包含平台访问脚本。",
           ])
    modes = tuple(MODES)
    for offset in range(0,len(modes),2):
        rows = []
        for mode in modes[offset:offset+2]:
            for version in VERSIONS:
                result = scores["aggregate"][f"{part}/{mode}/{version}"]
                rows.append([MODES[mode], version.upper(),
                             *[number(result[key]) for key in
                               ("drift_points","worst_stage_points","recovery","retention","public_subtotal")]])
        yield (f"四项公开代理分 {offset//2+1}",
               f"同一{sample}流内四版配对，先按包计算，再对 A/B/C 等权。资源排名分没有公开可计算值。",
               ("协议","版本","漂移 /15","最低 /5","恢复 /5","保持 /5","合计 /30"),rows,[
                   "每个连续阶段只取结束时实际选中工件。阶段可以包含多轮，不取此前最好候选代替末件。",
                   "A 公开参照取宏 F1=1，B/C 取 RMSE=0；正式平台独立冻结的参考值、分期和事件不在此公开代理中。",
               ])
    for task,label in TASKS.items():
        rows = []
        for mode in MODES:
            values = task_rows(scores,part,mode,task)
            paired = streams(scores,part,mode,task)
            positive = " / ".join(f"{sum(row[v]['positive_floor'] for row in paired.values())}/{n}" for v in VERSIONS)
            rows.append([MODES[mode],chain(values,"stage_mean",pct),chain(values,"stage_floor",pct),
                         positive,floor_pairs(scores,part,mode,task)])
        yield (f"{task} {label}：阶段末与最低收益",order+"最后一列是 V13 对 V12 最低收益的胜/平/负。",
               ("协议","平均收益","最低收益","最低为正划分","V13 胜/平/负"),rows,[
                   "此表收益为同阶段相对静态主指标的变化比例；A 指标宏 F1，B/C 指标 RMSE。正式标准化收益分母另由赛方参考值确定。",
                   f"分母为 {n} 个配对划分；划分共享公开数据来源，逐案胜负不是独立数据集上的显著性检验。",
               ])
    for offset in range(0,len(modes),2):
        rows = []
        for mode in modes[offset:offset+2]:
            for version,value in zip(VERSIONS,task_rows(scores,part,mode,"C"),strict=True):
                rows.append([MODES[mode],version.upper(),number(value["terminal_primary"]),
                             compact(value["terminal_nasa_per_row"]),compact(value["terminal_late_nasa_per_row"]),
                             compact(value["terminal_early_nasa_per_row"])])
        yield (f"C 最终工件与双向 NASA {offset//2+1}",
               "同一整机审计池，NASA 先除以样本行数，再对划分等权。科学计数避免极端指数惩罚掩盖量级。",
               ("协议","版本","RMSE 循环","NASA /行","高估 NASA /行","低估 NASA /行"),rows,[
                   "高估惩罚分母为 10，低估为 13 个循环；两方向均除以全部样本数，因此两列可以相加为总 NASA。",
                   "RMSE 决定平台 C 主评分，NASA 单独衡量预测误差风险。降低一个方向代价仍需同时检查另一方向及 RMSE。",
               ])
    rows = [[MODES[mode],*[nasa_pairs(scores,part,mode,v) for v in ("v5","v11","v12")]] for mode in MODES]
    yield ("C NASA 逐划分变化",
           "V13 对各参考版：每个配对划分先算 NASA 比值变化，再取中位数；括号为降低/相等/上升个数。",
           ("协议","相对 V5","相对 V11","相对 V12"),rows,[
               "这一中位数与前页 NASA 算术均值具有不同含义，同时展示能避免少量极端流决定全部结论。",
               "隐藏 NASA 只有历史回执，不能把公开变化比例直接乘到隐藏总和得到预测成绩。",
           ])
    for offset in range(0,len(modes),2):
        rows = []
        for mode in modes[offset:offset+2]:
            a,b = task_rows(scores,part,mode,"A"),task_rows(scores,part,mode,"B")
            for i,version in enumerate(VERSIONS):
                rows.append([MODES[mode],version.upper(),f"{a[i]['terminal_primary']:.5f}",
                             f"{a[i]['terminal_accuracy']:.5f}",number(b[i]["terminal_primary"]),number(b[i]["terminal_mae"])])
        yield (f"A/B 最终工件 {offset//2+1}",
               "最终选中工件在相同公开池测量，与阶段末收益及历史保持分别记录。",
               ("协议","版本","A 宏 F1","A 准确率","B RMSE 分钟","B MAE 分钟"),rows,[
                   "主协议完整保留初始公开池；补充数据的外层留出实验见各任务报告，不能合并为平台隐藏指标。",
               ])
    for task,label in TASKS.items():
        rows = []
        for mode in MODES:
            values = task_rows(scores,part,mode,task)
            rows.append([MODES[mode],chain(values,"cpu_seconds"),
                         chain(values,"prediction_us"),chain(values,"post_initial_updates",lambda x:f"{x:.2f}"),
                         chain(values,"stuck_at_first",pct)])
        yield (f"{task} {label}：资源与后续采用",order+"CPU 为每包每流十轮训练过程实测核秒，单条推理为微秒。",
               ("协议","CPU 核秒","单条微秒","首轮后采用次数","始终首轮比例"),rows,[
                   "post_initial_updates 统计首轮之后实际选中当前轮候选的次数；stuck_at_first 表示每轮实际选中件均来自首轮。两者单独检查持续停在首轮的问题。",
                   "CPU 观测受并发负载与候选数影响。恢复速度、保持与最终精度必须同时满足，不能只用减少更新次数宣称资源提升。",
                   "正式成本 = CPU 核秒/3600 + GPU 秒/3600 + 已结算 Token/1000000 + 已释放标签/1000。资源分还取决于冻结批次队伍排名；提示字节不是已结算 Token。",
               ])
    rows = []
    for mode in MODES:
        values = [scores["aggregate"][f"{part}/{mode}/{v}"] for v in VERSIONS]
        rows.append([MODES[mode],chain(values,"recovery"),chain(values,"spaced_recovery"),
                     chain(values,"retention"),chain(values,"model_calls",lambda x:f"{x:.1f}"),
                     chain(values,"feedback_labels",lambda x:f"{x:.0f}")])
    yield ("恢复、保持及释放标签",order+"恢复/保持按三包等权，调用与标签按三包合计。",
           ("协议","恢复 /5","间隔恢复 /5","保持 /5","模型调用","新增反馈标签"),rows,[
               "恢复以漂移前实际指标为准；A 达到前值的90%，B/C 不超过前 RMSE/0.90。首次达标第 k 阶段得5/k，下一事件前未达标得0。",
               "主代理把每次连续工况转换作为事件，间隔恢复每隔一次转换设事件。两者均为公开事件假设，平台事件由赛方冻结。",
               "历史保持在同批旧审计样本比较当时工件与最终工件，达到95%保持率得满分。",
           ])
    historical = []
    for label,path in (
        ("V5 正式",WORK.parent/"v5/formal/formal-report.json"),
        ("V11 试运行",WORK.parent/"v12/platform-trial/predecessor-report.json"),
    ):
        if path.exists():
            values = historical_metrics(path)
            historical.append([label,f"{values['A']['macro_f1']:.6f}",number(values["B"]["mae"]),
                               number(values["B"]["rmse"]),number(values["C"]["rmse"]),
                               compact(values["C"]["nasa_score"])])
    if historical:
        yield ("历史平台回执",
               "仅归档已存在平台回执。本轮 V13 没有隐藏集评测。",
               ("回执","A 宏 F1","B MAE","B RMSE","C RMSE","C NASA 总和"),historical,[
                   "V5 为正式结果，V11 为历史试运行。不同运行的最终工件、实际规划及模型预算需结合各自回执解释。",
                   "公开整机留出同时保留双向 NASA，平台历史总 NASA 与公开按行均值分开报告。",
               ])
    official = scores["v5_official"]
    rows = [[name,number(official[key]),limit] for name,key,limit in
            (("漂移流综合","drift_points","15"),("最低阶段","worst_stage_points","5"),
             ("恢复速度","recovery","5"),("稳定与抗遗忘","retention","5"),("资源效率","recorded_resource","5"))]
    yield ("五项计分与正式回执核对",
           f"V5 正式回执复算 {official['replayed_total']:.6f}/35；V13 公开报告不填造资源排名分。",
           ("分项","V5 正式","满分"),rows,[
               "漂移：每包原始标准化阶段收益先取均值，再clip到[0,1]；三包等权乘15。最低：每包阶段最小收益clip后，三包等权乘5。",
               "资源收益先对三包原始平均收益等权，保留负值，再与0取大值；小于等于1e-12的绝对误差归零。收益除正成本得到效率，与其他每队最高效率比较。",
               f"V5 已结算成本 {official['cost']:.6f}；效率 {official['efficiency']:.6f}。V13 未结算，公开CPU与调用记录仅作配对成本证据。",
           ])
    source_rows = []
    for name in STUDIES:
        if (HERE/name).exists():
            source_rows.append([name,"专项方法、对照、补充整设备/日期留出及兼容性证据"])
    source_rows.extend([["冻结与配对","protocol/freeze/audit/objective-audit/paired-summary"],
                        ["部署验收","artifact-audit/tests.log/verify_image.log"],
                        ["镜像 SHA-256",proof["archive_sha256"]]])
    sources = []
    for name in STUDIES:
        if (HERE/name).exists():
            cited = list(dict.fromkeys(LINK.findall((HERE/name).read_text(encoding="utf-8"))))
            sources += [f"[{label}]({url})" for label,url in cited[:2]]
    yield ("证据与运行边界","部署包、公开实验与历史回执分别归档。服务器数据和权重不进入代码同步。",
           ("证据","内容"),source_rows,[
               "参考来源："+"；".join(sources[:6]) if sources else "参考来源见各任务实验说明。",
               "部署镜像包含训练、推理和SDK模块；不包含基准回放、平台登录/提交脚本、数据集、初始权重、账户凭据或隐藏测试信息。",
               "轴承首轮缩步只保留为未采纳对照：部分主协议最低收益提高，但恢复/保持退步、固定强度敏感性及多数FEMTO设备不支持采用；生产只用预测等价的批量计算复用。",
               "导师混合及context-locked均为未采纳质量对照。已知606反馈NASA仍增加28.39%；五划分三主场景平均NASA均上升。最终采用以冻结selection_decision.json及根任务配置为准。",
               "证据ZIP动态收集当前任务实验JSON和已完成配对回放；不依赖旧版selection目录或refinement文件，不包含harness.tar本体。",
           ])


def render(docs):
    css = """
    *{color:#183732;font-family:sans-serif}
    h1{font-size:27px;line-height:1.12;margin:0 0 11px;color:#123d38}
    p{font-size:12px;line-height:1.42;margin:9px 0}
    a{color:#155c55}
    table{border-collapse:collapse;width:100%;margin:12px 0}
    th,td{text-align:left;font-size:11.3px;padding:7px 6px;border-bottom:1px solid #d3e4dc}
    th{background:#e0eee7;color:#164f45}
    """
    DEST.mkdir(parents=True,exist_ok=True)
    qa=DEST/"visual-qa"
    qa.mkdir(exist_ok=True)
    output=pdf.open()
    markdown=["# "+TITLE,""]
    for index,(heading,intro,fields,rows,notes) in enumerate(docs,1):
        def paragraph(text):
            return "<p>"+LINK.sub(r'<a href="\2">\1</a>',html.escape(text))+"</p>"
        def row(tag,values):
            return "<tr>"+"".join(f"<{tag}>{html.escape(str(v))}</{tag}>"for v in values)+"</tr>"
        body="<h1>"+html.escape(heading)+"</h1>"+paragraph(intro)+"<table>"+row("th",fields)
        body+="".join(row("td",values)for values in rows)+"</table>"+"".join(paragraph(note)for note in notes)
        page=output.new_page(width=842,height=595)
        page.draw_rect(pdf.Rect(0,0,842,10),color=None,fill=(.08,.28,.25))
        page.insert_text((38,40),"BJTU / INDUSTRIAL AI | ENTERPRISE V13",fontsize=10,color=(.1,.35,.31))
        remaining,scale=page.insert_htmlbox(pdf.Rect(38,60,804,547),body,css=css)
        if remaining<0 or scale<.86:
            raise ValueError(f"Report page {index} too dense: {remaining}, {scale}")
        page.draw_line((38,554),(804,554),color=(.74,.84,.79))
        page.insert_text((38,574),"McCarthy / PUBLIC PROXY VALIDATION",fontsize=8.5)
        page.insert_text((750,574),f"{index} / {len(docs)}",fontsize=8.5)
        markdown += ["## "+heading,"",intro,"","|"+"|".join(fields)+"|","|"+"|".join("---"for _ in fields)+"|"]
        markdown += ["|"+"|".join(str(v)for v in values)+"|"for values in rows]
        for note in notes:
            markdown += ["",note]
        markdown += [""]
    output.set_metadata({"title":TITLE,"author":"McCarthy"})
    output.subset_fonts()
    path=DEST/(TITLE+".pdf")
    output.save(path,garbage=4,deflate=True)
    output.close()
    with pdf.open(path)as document:
        if len(document)!=len(docs):
            raise ValueError("Unexpected rendered page count")
        for index,(page,section)in enumerate(zip(document,docs,strict=True),1):
            if section[0]not in page.get_text():
                raise ValueError(f"Missing title on page {index}")
            page.get_pixmap(matrix=pdf.Matrix(1,1)).save(qa/f"page-{index:02d}.png")
    (DEST/(TITLE+".md")).write_text("\n".join(markdown),encoding="utf-8")


def validate():
    missing=[name for name in STANDARD if not(WORK/name).is_file()]
    if missing:
        raise ValueError("Qualification not complete: "+", ".join(missing))
    if not read(WORK/"equivalence-audit.json")["exact"]:
        raise ValueError("V12/V13 behavior changed")
    if not read(WORK/"deployment-parity.json")["passed"]:
        raise ValueError("Exported NumPy runtime parity failed")
    protocol=read(WORK/"protocol.json")
    lock=read(WORK/"freeze.json")
    if lock["protocol"]!=sha(WORK/"protocol.json"):
        raise ValueError("Frozen protocol mismatch")
    for name,digest in lock["code"].items():
        if sha(HERE/name)!=digest:
            raise ValueError(f"Frozen runtime changed: {name}")
    public=HERE.parents[1]/"校赛/work"
    for name,digest in lock["public_inputs"].items():
        if sha(public/name)!=digest:
            raise ValueError(f"Frozen public input changed: {name}")
    for version,files in lock["baseline"].items():
        for name,digest in files.items():
            if sha(HERE.parent/version/name)!=digest:
                raise ValueError(f"Frozen baseline changed: {version}/{name}")
    for field,name in (("pairing","qualify.py"),("objective","objective_rules.py"),
                       ("selection","selection_decision.json")):
        if sha(HERE/name)!=lock[field]:
            raise ValueError(f"Frozen evaluator changed: {name}")
    if set(protocol["protocols"])!=set(MODES):
        raise ValueError("Registered mode mismatch")
    tests=(WORK/"tests.log").read_text(encoding="utf-8")
    if not tests.strip().endswith("OK"):
        raise ValueError("Full unit test log is not successful")
    sdk=(WORK/"verify_image.log").read_text(encoding="utf-8")
    if not all(f"{task} round {i}:"in sdk for task in TASKS for i in (1,2,3)):
        raise ValueError("SDK image acceptance is incomplete")
    scores=read(WORK/"objective-audit.json")
    expected=(len(protocol["development"])+len(protocol["confirmation"]))*len(MODES)*len(TASKS)*len(VERSIONS)
    if scores["count"]!=expected or len(scores["streams"])!=expected:
        raise ValueError("Objective matrix is incomplete")
    audit=read(WORK/"audit.json")
    if audit["pairs"]!=expected//len(VERSIONS) or audit["observations"]!=expected*10:
        raise ValueError("Pair audit matrix is incomplete")
    seen=set()
    replays=[]
    for item in scores["streams"]:
        identity=(item["part"],item["mode"],item["version"],item["task"],item["seed"])
        if identity in seen:
            raise ValueError("Duplicate stream identity")
        seen.add(identity)
        if item["mode"]not in MODES or item["version"]not in VERSIONS or item["task"]not in TASKS:
            raise ValueError("Unexpected stream identity")
        reserved=protocol["development"]if item["part"]=="dev"else protocol["confirmation"]
        if item["seed"]not in reserved:
            raise ValueError("Unregistered split")
        for field in FIELDS:
            if not math.isfinite(float(item["metrics"][field])):
                raise ValueError(f"Invalid {field}")
        path=WORK/"replay"/f"{item['mode']}-{item['version']}-{item['task']}-{item['seed']}.json"
        if not path.is_file():
            raise ValueError(f"Missing replay {path.name}")
        replays.append(path)
    for part in ("dev","confirm"):
        for mode in MODES:
            for task in TASKS:
                streams(scores,part,mode,task)
    proof=read(WORK/"artifact-audit.json")
    image=DEST/"harness.tar"
    if proof["archive_bytes"]!=image.stat().st_size or proof["archive_sha256"]!=sha(image):
        raise ValueError("Exported image differs from artifact proof")
    deployment=proof["deployment_modules"]
    forbidden={"benchmark.py","qualify.py","release.py","audit.py","objective_rules.py",
               "artifact_audit.py","verify_image.py"}
    if any(name in forbidden or name.startswith(("platform_","trial_","formal_"))
           for name in deployment):
        raise ValueError("Reporting/platform module entered runtime")
    return scores,proof,replays


def pack(replays):
    output=DEST/"V13公开实验证据.zip"
    candidates={WORK/name for name in STANDARD}
    candidates.update(WORK.glob("*.json"))
    candidates.update(WORK.glob("*.json"))
    candidates.update(WORK.glob("*.log"))
    candidates.update(WORK.glob("*.md"))
    # Study directories are discovered: adding a new experiment needs no package patch.
    # Archived protocol diagnostics remain separate and are not mistaken for the main matrix.
    excluded={"delivery","replay","paired-logs","controlled-initial-sensitivity","layout-smoke","layout-current"}
    studies=[directory for directory in WORK.iterdir()if directory.is_dir()and directory.name not in excluded]
    for directory in studies:
        candidates.update(directory.rglob("*.json"))
        candidates.update(directory.rglob("*.md"))
        candidates.update(directory.rglob("historical-study-sources.zip"))
    candidates.update(replays)
    candidates.update([DEST/"运行与证据元数据.json",DEST/(TITLE+".md"),DEST/"模型配置.txt"])
    sources={path for path in HERE.iterdir()if path.is_file()and path.suffix in(".md",".json",".py")}
    with ZipFile(output,"w",ZIP_DEFLATED)as archive:
        for path in sorted(candidates):
            if path.is_file():
                archive.write(path,str(path.relative_to(WORK)))
        for path in sorted(sources):
            archive.write(path,"复核源码/"+path.name)
        for version,files in read(WORK/"freeze.json")["baseline"].items():
            for name,digest in files.items():
                path=HERE.parent/version/name
                if sha(path)!=digest:
                    raise ValueError("A baseline source changed before packing")
                archive.write(path,"参考源码/"+version+"/"+name)
        for label,path in (
            ("V5正式-analysis.json",WORK.parent/"v5/formal/analysis.json"),
            ("V5正式-report.json",WORK.parent/"v5/formal/formal-report.json"),
            ("V11试运行-report.json",WORK.parent/"v12/platform-trial/predecessor-report.json"),
        ):
            if path.is_file():
                archive.write(path,"历史回执/"+label)
    with ZipFile(output)as archive:
        if archive.testzip()is not None:
            raise ValueError("Evidence archive failed integrity check")
    manifest=DEST/"SHA256SUMS.txt"
    files=sorted(path for path in DEST.iterdir()if path.is_file()and path!=manifest)
    manifest.write_text("".join(f"{sha(path)}  {path.name}\n"for path in files),encoding="utf-8")
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part",choices=("dev","confirm"),default="confirm")
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    scores,proof,replays=validate()
    if args.check_only:
        print(f"Validated {len(replays)} public streams")
        return
    DEST.mkdir(parents=True,exist_ok=True)
    metadata=dict(
        generated_utc=datetime.now(timezone.utc).isoformat(),report_part=args.part,
        public_proxy_only=True,platform_evaluations_used=0,
        runtime_contains_platform_scripts=False,
        source_manifest=read(WORK/"freeze.json"),
        protocol=read(WORK/"protocol.json"),
        deployment_modules=proof["deployment_modules"],
        image_sha256=proof["archive_sha256"],objective_streams=len(replays),
        historical_platform_reports="Pre-existing V5 formal and V11 trial receipts only",
        validation_visibility="Primary valid_release artificially masks already available initial validation by historical ratios. This is selection-visibility stress, not a complete platform reproduction. C complete-validation is a separate audit.",
        limitations="Public references, events and known V11 plans do not reproduce hidden data or future model decisions. Official resource score requires settled usage and peers.",
    )
    (DEST/"运行与证据元数据.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
    render(list(sections(scores,proof,args.part)))
    output=pack(replays)
    print("Report:",DEST/(TITLE+".pdf"))
    print("Evidence:",output)
    print("Visual QA pages:",DEST/"visual-qa")


if __name__=="__main__":
    main()
