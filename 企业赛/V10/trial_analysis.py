"""Compare a settled V10 trial with the named official runs and paired public replays."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

import objective_rules as scoring
import qualify

WORK = qualify.OUT
PLATFORM = WORK / "platform-trial"
REFERENCE = WORK.parent
OLDER_REPLAY = PLATFORM / "paired-v8"
VERSIONS = ("v5", "v8", "v10")
MODES = {"anchored":"官方起点","feedback":"增量反馈",
         "transfer":"跨工况选型","fresh-measured":"交替漂移"}
HIDDEN_METRICS = (
    ("A","accuracy","准确率","higher"),
    ("A","macro_f1","宏 F1","higher"),
    ("B","mae","MAE（分钟）","lower"),
    ("B","rmse","RMSE（分钟）","lower"),
    ("C","mae","MAE（周期）","lower"),
    ("C","rmse","RMSE（周期）","lower"),
    ("C","nasa_score","NASA 代价（亿）","lower"),
)


def read(path):
    return json.loads(path.read_text())


def frozen():
    if qualify.manifest() != read(WORK/"freeze.json"):
        raise ValueError("The V10 manifest no longer matches the registered confirmation")
    old = read(REFERENCE/"v8/freeze.json")["code"]
    for name, digest in old.items():
        if name != "benchmark.py" and qualify.sha(qualify.ROOT.parent/"V8"/name) != digest:
            raise ValueError(f"V8 frozen baseline changed at {name}")


def replay_path(case, key, split):
    return OLDER_REPLAY/f"{case}-v8-{key}-{split}.json"


def confirmed_seeds():
    return read(WORK/"protocol.json")["confirmation"]


def offline_case(mode, task, split):
    if mode not in MODES or task not in "ABC" or split not in confirmed_seeds():
        raise ValueError("Use a registered V10 confirmation case")
    import benchmark
    benchmark.OUT = OLDER_REPLAY
    benchmark.run(task, "v8", split, mode.split("-")[0], profile=True,
                  review="measured" if mode.endswith("-measured") else "controlled")


def replay_v8(workers):
    frozen()
    OLDER_REPLAY.mkdir(parents=True,exist_ok=True)
    logs=PLATFORM/"paired-v8-logs"
    logs.mkdir(exist_ok=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",BASELINE_CPU_THREADS="1")
    cases=[(mode,task,split) for mode in MODES for task in "ABC" for split in confirmed_seeds()]
    def run(item):
        mode,task,split=item
        path=replay_path(mode,task,split)
        if path.exists() and len(read(path)["rounds"])==10:
            return
        cmd=[sys.executable,"-B",__file__,"offline-case",mode,task,str(split)]
        with (logs/f"{mode}-{task}-{split}.log").open("w") as output:
            subprocess.run(cmd,stdout=output,stderr=subprocess.STDOUT,env=env,check=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run,cases))


def refresh_references():
    from platform_trial import client, request
    session = client()
    ids={"v5":"80900572e91d7d33d6637088915dc5e6","v8":"c16bfe2464e5cebce793346c021fb58b"}
    for version,run_id in ids.items():
        body=request(session,"GET",f"/runs/{run_id}/report")
        if body["run"]["id"]!=run_id or body["run"]["status"]!="completed":
            raise ValueError("Unexpected comparison run")
        (PLATFORM/f"{version}-reference.json").write_text(json.dumps(body,ensure_ascii=False,indent=2))


def root_reports():
    standard={
        "v5":REFERENCE/"v5/formal/formal-report.json",
        "v8":REFERENCE/"v8/platform-trial/report.json",
    }
    raw={}
    for v,path in standard.items():
        live=PLATFORM/f"{v}-reference.json"
        raw[v]=read(live) if live.exists() else read(path)
    raw["v10"]=read(PLATFORM/"report.json")
    return raw


def hidden_compare():
    reports=root_reports()
    expected_modes={"v5":"formal","v8":"trial","v10":"trial"}
    details={}
    for v,r in reports.items():
        if (r["run"]["status"]!="completed" or r["run"]["mode"]!=expected_modes[v]
                or r["run"]["contest_stage"]!="enterprise"
                or not r["report"]["usage_settled"] or not r["report"]["training_complete"]):
            raise ValueError(f"{v} is not a settled enterprise result")
        datasets={row["key"]:row for row in r["report"]["workspace_report"]["datasets"]}
        if set(datasets)!=set("ABC") or not all(x["record_complete"] and len(x["rounds"])==10 for x in datasets.values()):
            raise ValueError(f"{v} requires complete round records for all tasks")
        rows={}
        for key,task in datasets.items():
            rounds=task["rounds"]
            candidates={c["artifact_id"]:(i+1, c) for i,rnd in enumerate(rounds) for c in rnd["candidates"]}
            mapped=[candidates.get(rnd["selected_artifact_id"],(0,{}))[0] for rnd in rounds]
            last=rounds[-1]
            fit=candidates.get(last["selected_artifact_id"],(0,{}))
            cfg=fit[1].get("configuration") or rounds[fit[0]-1].get("configuration") if fit[0] else {}
            rows[key]=dict(metrics=task["metrics"], prediction_count=task["prediction_count"],
                           cpu_seconds=task["cpu_seconds"], wall_seconds=task["wall_seconds"],
                           final_round=fit[0], final_head=cfg.get("head_family"),
                           selected_rounds=mapped, stage_ids=[rnd["stage_id"] for rnd in rounds],
                           releases=[(rnd["configuration"].get("train_rows"),rnd["configuration"].get("validation_rows"))
                                     for rnd in rounds],
                           opening_visible=rounds[0]["validation_metrics"],
                           final_visible=last["validation_metrics"])
        details[v]=dict(id=r["run"]["id"], mode=r["run"]["mode"], score=r["run"].get("score"),
                        data=rows,cost=r["report"]["costs"])
    checks={}
    for key in "ABC":
        tasks=[details[v]["data"][key]for v in VERSIONS]
        checks[key]=dict(prediction_count=len({x["prediction_count"] for x in tasks})==1,
                         stages=all(x["stage_ids"]==tasks[0]["stage_ids"] for x in tasks),
                         release_counts=all(x["releases"]==tasks[0]["releases"] for x in tasks))
    return details,checks


def paired_local():
    fields=("stage","stage_id","train_ids","selection_ids","audit_ids","train","selection","audit","static")
    modes={}
    for mode in MODES:
        values={}
        for key in "ABC":
            scores={v:[]for v in VERSIONS}
            for split in confirmed_seeds():
                files={v:replay_path(mode,key,split) if v=="v8" else qualify.path_for(mode,v,key,split) for v in VERSIONS}
                runs={v:read(path)["rounds"] for v,path in files.items()}
                for triplet in zip(*(runs[v]for v in VERSIONS),strict=True):
                    for field in fields:
                        if not (triplet[0][field]==triplet[1][field]==triplet[2][field]):
                            raise ValueError(f"Unpaired local {mode}/{key}/{split} at {field}")
                for v,rnds in runs.items():
                    score=scoring.replay_scores(key,rnds)
                    scores[v].append(dict(seed=split, **{f:score[f]for f in (
                        "stage_mean","stage_floor","positive_floor","recovery","retention")},
                        endpoints=score["endpoints"],events=score["events"], cpu=sum(x["cpu"]for x in rnds)))
            summaries={}
            for v,items in scores.items():
                summaries[v]={f:mean(row[f] for row in items) for f in (
                    "stage_mean","stage_floor","recovery","retention","cpu")}
                summaries[v]["positive_floors"]=sum(row["positive_floor"] for row in items)
            values[key]=dict(summaries=summaries, cases=scores)
        modes[mode]=values
    return modes


def change(new,reference):
    return 100*(new/reference-1)


def display(task,name,x):
    if task=="A":
        return f"{100*x:.4f}%"
    if name=="nasa_score":
        return f"{x/1.e8:.4f}"
    return f"{x:.3f}"


def chain(values, formatting):
    return " / ".join(formatting(x) for x in values)


def write_summary(hidden,checks,local):
    before=read(PLATFORM/"quota-before.json")
    after=read(PLATFORM/"quota-after.json")
    output=dict(runs=hidden,comparability=checks,local=local,quota_before=before,quota_after=after)
    (PLATFORM/"trial-analysis.json").write_text(json.dumps(output,ensure_ascii=False,indent=2))
    title="企业赛V10平台试运行分析"
    rows=["# "+title,"",
          f"V10 试运行编号 `{hidden['v10']['id']}`。三项均完成 10 轮，平台已结算。对照 V5 正式评测和 V8 试运行。",
          "", "## 平台最终隐藏结果", "",
          "|任务|指标|V5 正式|V8 试运行|V10 试运行|较 V5|较 V8|", "|---|---|---:|---:|---:|---:|---:|"]
    for key,name,label,direction in HIDDEN_METRICS:
        a,b,c=(hidden[v]["data"][key]["metrics"][name]for v in VERSIONS)
        tag="↑" if direction=="higher" else "↓"
        deltas=(f"{100*(c-x):+.4f} 个百分点" if key=="A" else f"{change(c,x):+.2f}%" for x in (a,b))
        fields=[key,label+" "+tag,*[display(key,name,x) for x in (a,b,c)],*deltas]
        rows.append("|"+"|".join(fields)+"|")
    rows.extend(("", "隐藏样本量与阶段序列检查如下。训练及验证计数为宿主每轮记录，具体的私有样本由赛方保管。", "",
        "|任务|V5 / V8 / V10 隐藏样本|阶段序列完全相同|训练 / 可见验证发布计数一致|最终工件轮次|",
        "|---|---|---|---|---|"))
    for key in "ABC":
        entries=[hidden[v]["data"][key]for v in VERSIONS]
        yes=lambda v:"是" if v else "否"
        rows.append("|"+"|".join([key,chain([row["prediction_count"]for row in entries],lambda x:f"{x:,}"),
                                 yes(checks[key]["stages"]),yes(checks[key]["release_counts"]),
                                 chain([r["final_round"] for r in entries],str)])+"|")
    raw_v10 = root_reports()["v10"]["report"]["workspace_report"]["datasets"]
    c_rounds = next(x["rounds"] for x in raw_v10 if x["key"] == "C")
    c_final = hidden["v10"]["data"]["C"]["final_round"]
    b_final = hidden["v10"]["data"]["B"]["final_round"]
    rows.extend(("", "## 工件选择与 NASA 代价", "",
        f"V10 轴承最终沿用第 {b_final} 轮的条件校正工件。发动机最终沿用第 {c_final} 轮工件。"))
    if c_final:
        chosen = c_rounds[c_final-1]
        scores = chosen["configuration"]["scores"]
        row_count = chosen["configuration"].get("validation_rows")
        if row_count and scores.get("parent",{}).get("tail_log_risk") is not None:
            parent = scores["parent"]
            public_parent = row_count*math.expm1(parent["tail_log_risk"])
            public_candidate = chosen["validation_metrics"]["nasa_score"]
            rmse_parent = parent["primary"]
            rmse_candidate = chosen["validation_metrics"]["rmse"]
            rows.append(f"发动机第 {c_final} 轮在相同可见验证池上，RMSE {rmse_parent:.3f} → {rmse_candidate:.3f}，"
                        f"NASA {public_parent/1.e8:.2f} → {public_candidate/1.e8:.2f} 亿"
                        f"（{change(public_candidate,public_parent):+.2f}%）。")
    rows.append("V5 / V8 / V10 的末轮可见 NASA 代价为 "+
                chain([hidden[v]["data"]["C"]["final_visible"]["nasa_score"]/1.e8 for v in VERSIONS],lambda x:f"{x:.2f}")+
                " 亿。V10 相对自己的父工件通过了尾部检查，末轮可见和最终隐藏 NASA 代价仍高于两版历史结果。")
    rows.extend(("", "## 本地阶段末最低收益与恢复", "",
        "本地 V5 / V8 / V10 均用 V10 的冻结确认划分、相同训练可见性及对应的模拟复核。V8 用其原生产代码补跑 96 条十轮流。"
        "每阶段只评估最后实际部署工件。最低收益以本阶段公开静态指标作分母，恢复以漂移前一阶段实测为基准并在下一模拟事件前截止。",
        "", "|协议|任务|最低收益 V5 / V8 / V10|全部阶段正收益 V5 / V8 / V10|恢复代理 / 5|",
        "|---|---|---|---|---|"))
    for mode in MODES:
        for key in "ABC":
            cells=[local[mode][key]["summaries"][v] for v in VERSIONS]
            rows.append("|"+"|".join([MODES[mode],key,chain([r["stage_floor"] for r in cells],lambda x:f"{x:.2%}"),
                                     chain([r["positive_floors"] for r in cells],lambda x:f"{x}/8"),
                                     chain([r["recovery"] for r in cells],lambda x:f"{x:.3f}")])+"|")
    anchored = local["anchored"]["B"]["cases"]
    old_cases = anchored["v8"]
    new_cases = anchored["v10"]
    wins = sum(y["stage_floor"] > x["stage_floor"] + 1.e-10 for x,y in zip(old_cases,new_cases))
    rows.extend(("",f"轴承官方起点的最低阶段收益提高 {wins}/8。以下同一划分对照用来区分最低收益和恢复评分。"))
    witness = None
    for old_case,new_case in zip(old_cases,new_cases):
        for earlier,later in zip(old_case["events"],new_case["events"]):
            j = later["start"]
            old_actual = old_case["endpoints"][j]["actual"]
            new_actual = new_case["endpoints"][j]["actual"]
            if earlier["points"] > later["points"] and new_actual < old_actual and later["before"] < earlier["before"]:
                witness = (old_case["seed"],earlier["before"],later["before"],old_actual,new_actual,later["target"])
                break
        if witness:
            break
    if witness:
        seed,old_pre,new_pre,old_post,new_post,target=witness
        rows.extend(("",f"划分 {seed} 的漂移前 RMSE 从 {old_pre:.2f} 降至 {new_pre:.2f}，漂移后的 RMSE 从 {old_post:.2f} 降至 {new_post:.2f}。"
                     f"V10 仍高于自己的恢复门槛 {target:.2f} 分钟，因此本次事件未达标。"))
    rows.extend(("", "平台试运行只用于最终隐藏指标对照。正式最低阶段分、恢复分及排名分使用赛方私有阶段和冻结事件。",
                 "", "## 资源与额度",""))
    cpu=[sum(r["cpu_seconds"] for r in hidden[v]["data"].values()) for v in VERSIONS]
    tokens=[hidden[v]["cost"]["total_tokens"] for v in VERSIONS]
    rows.append("V5 / V8 / V10 平台 CPU 核秒为 "+chain(cpu,lambda x:f"{x:,.1f}")+"，已结算 Token 为 "+chain(tokens,lambda x:f"{x:,}")+"。")
    rows.append(f"试运行余量由 {before['trial_usage']['remaining']} 到 {after['trial_usage']['remaining']}，正式余量由 {before['formal_usage']['remaining']} 到 {after['formal_usage']['remaining']}。")
    body="\n".join(rows)+"\n"
    fd=WORK/"delivery"
    dest=fd/(title+".md")
    dest.write_text(body,encoding="utf-8")
    index=fd/"SHA256SUMS.txt"
    other=[line for line in index.read_text().splitlines() if line[66:]!=dest.name]
    index.write_text("\n".join([*other,qualify.sha(dest)+"  "+dest.name])+"\n")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("refresh","replay-v8","offline-case","summary"))
    parser.add_argument("case",nargs="*")
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    if args.action=="refresh":
        refresh_references()
    elif args.action=="replay-v8":
        replay_v8(args.workers)
    elif args.action=="offline-case":
        mode,task,split=args.case
        offline_case(mode,task,int(split))
    else:
        frozen()
        hidden,checks=hidden_compare()
        write_summary(hidden,checks,paired_local())


if __name__=="__main__":
    main()
