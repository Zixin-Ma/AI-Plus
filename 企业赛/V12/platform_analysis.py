"""Compare one settled V12 trial with the archived V5, V10 and predecessor V11 results."""
import argparse
import json
import time
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
WORK=HERE.parent/"work/v12"
PLATFORM=WORK/"platform-trial"
VERSIONS=("v5","v10","v11","v12")
METRICS=(("A","accuracy","气体准确率",1),("A","macro_f1","气体宏 F1",1),
         ("B","mae","轴承 MAE 分钟",-1),("B","rmse","轴承 RMSE 分钟",-1),
         ("C","mae","发动机 MAE 循环",-1),("C","rmse","发动机 RMSE 循环",-1),
         ("C","nasa_score","发动机 NASA 代价",-1))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_reports():
    paths={
        "v5":HERE.parent/"work/v10/platform-trial/v5-reference.json",
        "v10":HERE.parent/"work/v10/platform-trial/report.json",
        "v11":PLATFORM/"predecessor-report.json",
        "v12":PLATFORM/"report.json",
    }
    return {key:read(path)for key,path in paths.items()}


def summarize(payload):
    run=payload["run"]
    report=payload["report"]
    if run["status"]!="completed"or not report["training_complete"]or not report["usage_settled"]:
        raise ValueError("Wait for a completed and settled report before comparison")
    rows={r["key"]:r for r in report["workspace_report"]["datasets"]}
    if set(rows)!=set("ABC"):
        raise ValueError("Expected complete A, B and C")
    datasets={}
    for key,row in rows.items():
        rounds=row["rounds"]
        if not row["record_complete"]or len(rounds)!=10:
            raise ValueError("Each task needs ten complete rounds")
        candidates={c["artifact_id"]:(rnd["round_index"] if "round_index"in rnd else i+1,c)
                    for i,rnd in enumerate(rounds)for c in rnd["candidates"]}
        chosen=[candidates.get(rnd["selected_artifact_id"],(0,{}))[0]for rnd in rounds]
        endpoint=[]
        for i,rnd in enumerate(rounds):
            stage=rnd["stage_id"]
            if i+1<len(rounds)and rounds[i+1]["stage_id"]==stage:
                continue
            cfg=rnd.get("configuration")or{}
            selection=cfg.get("deployed")
            score=(cfg.get("scores")or{}).get(selection,{})
            endpoint.append(dict(stage=stage,round=i+1,selected_round=chosen[i],
                                 public_selected_primary=score.get("primary"),
                                 public_log_nasa=score.get("tail_log_risk")))
        final_round,final=candidates.get(rounds[-1]["selected_artifact_id"],(0,{}))
        datasets[key]=dict(metrics=row["metrics"],prediction_count=row["prediction_count"],
            cpu_seconds=row["cpu_seconds"],wall_seconds=row["wall_seconds"],selected_rounds=chosen,
            final_round=final_round,final_head=(final.get("configuration")or{}).get("head_family"),
            stage_ids=[r["stage_id"]for r in rounds],
            release_counts=[[(r.get("configuration")or{}).get(k)for k in("train_rows","validation_rows")]for r in rounds],
            public_stage_endpoints=endpoint)
    return dict(id=run["id"],mode=run["mode"],created_at=run["created_at"],updated_at=run["updated_at"],
                score=run.get("score"),objective_result=payload.get("objective_result"),
                cost=report["costs"],datasets=datasets)


def wait_for_results(interval):
    from platform_trial import client, request
    while not (PLATFORM/"quota-after.json").exists():
        path=PLATFORM/"run-status.json"
        if path.exists():
            status=read(path).get("status")
            if status in ("failed","quarantined","cancelled","canceled"):
                raise RuntimeError("The trial ended before a settled comparison was available")
        time.sleep(interval)
    preceding=PLATFORM/"predecessor-report.json"
    if not preceding.exists() or not (read(preceding).get("report")or{}).get("usage_settled"):
        session=client()
        run_id=read(PLATFORM/"predecessor-finished.json")["run_id"]
        payload=request(session,"GET","/runs/"+run_id+"/report")
        preceding.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--wait",action="store_true")
    parser.add_argument("--interval",type=int,default=45)
    args=parser.parse_args()
    if args.interval<20:
        parser.error("Use an interval of at least 20 seconds")
    if args.wait:
        wait_for_results(args.interval)
    reports=load_reports()
    summary={v:summarize(reports[v])for v in VERSIONS}
    if any(summary[v]["mode"]!=("formal"if v=="v5"else"trial")for v in VERSIONS):
        raise ValueError("Expected the named formal and trial modes")
    comparisons={}
    for key in "ABC":
        reference=summary["v5"]["datasets"][key]
        tasks=[summary[v]["datasets"][key]for v in VERSIONS]
        comparisons[key]=dict(
            equal_prediction_counts=all(t["prediction_count"]==reference["prediction_count"]for t in tasks),
            equal_stages=all(t["stage_ids"]==reference["stage_ids"]for t in tasks),
            equal_release_counts=all(t["release_counts"]==reference["release_counts"]for t in tasks))
    differences={}
    table=[]
    for task,metric,title,direction in METRICS:
        values=[summary[v]["datasets"][task]["metrics"][metric]for v in VERSIONS]
        if not all(isinstance(v,(int,float))and math.isfinite(v)for v in values):
            raise ValueError("All hidden metrics must be finite")
        current=values[-1]
        differences[task+"/"+metric]={v:dict(delta=current-baseline,
            improvement_percent=100*direction*(current-baseline)/baseline if baseline else None)
            for v,baseline in zip(VERSIONS[:-1],values[:-1])}
        def show(value):
            return f"{value/1e8:.3f} 亿"if metric=="nasa_score"else f"{value:.6f}"
        table.append("|"+"|".join((title,*[show(v)for v in values]))+"|")
    result=dict(runs=summary,comparability=comparisons,differences=differences,
                frozen_image=read(PLATFORM/"prepared-release.json"),
                quotas_before=read(PLATFORM/"quota-before.json"),quotas_after=read(PLATFORM/"quota-after.json"))
    (PLATFORM/"trial-analysis.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    lines=["# 企业赛 V12 平台试运行对比","",
           "比较 V5 正式、V10 试运行、前序 V11 试运行与当前冻结 V12 试运行。所有任务须为十轮完成并结算。","",
           "|隐藏指标|V5 正式|V10 试运行|V11 试运行|V12 试运行|",
           "|---|---:|---:|---:|---:|",*table,"",
           "## 配对范围",""]
    for task,checks in comparisons.items():
        lines.append(f"- {task} 的预测样本数、阶段序列、发布数量一致性依次为 "+"/".join(str(x)for x in checks.values())+"。")
    lines.extend(["","## 运行与成本","",
                  "|版本|最终 A/B/C 所选轮次|CPU 核秒合计|已结算 Token|",
                  "|---|---|---:|---:|"])
    for version,run in summary.items():
        final="/".join(str(run["datasets"][key]["final_round"])for key in"ABC")
        cpu=sum(run["datasets"][key]["cpu_seconds"]for key in"ABC")
        lines.append(f"|{version.upper()}|{final}|{cpu:.3f}|{run['cost'].get('total_tokens',0):,}|")
    lines.extend(["","## 解释范围","",
        "隐藏汇总指标对应最终实际部署工件。公开阶段末指标保存在 JSON 中，用于诊断选型与回退。隐藏阶段基线、参考和指定事件以平台正式回执为准。",
        "本地四项代理分采用固定公开参照。试运行报告若未给出五项客观分，其字段保持空值，资源排名需要已结算成本与冻结队伍效率。",
        "试运行前后额度、冻结镜像摘要、提交源码版本和每包实际选中轮次一并保存。",""])
    (PLATFORM/"V12平台试运行对比.md").write_text("\n".join(lines),encoding="utf-8")
    print("Compared settled V5/V10/V11/V12")
    for row in table:
        print(row)
    print("Quotas",result["quotas_after"])


if __name__=="__main__":
    main()
