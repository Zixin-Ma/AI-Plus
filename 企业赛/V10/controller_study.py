"""Isolate V10 controller policies on fixed V9 training hypotheses."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

import benchmark
from objective_rules import replay_scores

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / "work/v10"
V9 = HERE.parent / "V9"
VARIANTS = {"legacy": (), "recall": ("recall",), "floor": ("floor",), "combined": ("recall","floor")}
SETTINGS = ("anchored", "fresh", "transfer")
DEV = (0,5,13)


def stage_modules():
    for name in ("prototype","gas","bearing","engine"):
        spec = importlib.util.spec_from_file_location(name,V9/(name+".py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)


def cases():
    return [(task,mode,seed,variant) for task in "ABC"
            for mode in SETTINGS for seed in DEV
            for variant in (("legacy","recall") if task=="A" else VARIANTS)]


def run_case(task, mode, seed, variant, current=False, economy=False):
    if not current:
        stage_modules()
    import contest_submission
    contest_submission.RECALL_TASKS = set("ABC")
    if economy:
        contest_submission.CHEAP_PLATEAU_C = variant=="recall"
    folder = "plateau" if economy else ("controller-v10" if current else "controller-v9")
    benchmark.OUT = WORK/folder/variant
    benchmark.run(task,"v10",seed,mode,profile=True,review="measured" if mode=="fresh" else "controlled",
                  ablation=("legacy",) if economy else (VARIANTS[variant] or ("legacy",)))


def reduce(current,economy=False):
    row_root = WORK/("plateau" if economy else ("controller-v10" if current else "controller-v9"))
    book={}
    for task,mode,seed,variant in (economy_cases() if economy else cases()):
        name=mode+("-measured" if mode=="fresh" else "")
        path=row_root/variant/f"{name}-v10-{task}-{seed}.json"
        if not path.is_file():
            continue
        data=json.loads(path.read_text())
        report=replay_scores(task,data["rounds"])
        fields={k:report[k] for k in ("stage_mean","stage_floor","recovery","retention")}
        fields.update(cpu=sum(r["cpu"]for r in data["rounds"]),
                      bytes=sum(r["prompt_bytes"]for r in data["rounds"]),
                      restores=sum(r["historical_probe"] for r in data["rounds"]))
        if task=="C":
            fields["nasa"]=mean(data["rounds"][s["round"]-1]["nasa_mean"] for s in report["endpoints"])
        book.setdefault("/".join((task,mode,variant)),[]).append(fields)
    result={
        k: {name:mean(r[name] for r in records) for name in records[0]}
        for k,records in book.items()
    }
    (row_root/"summary.json").write_text(json.dumps(result,indent=2))


def economy_cases():
    return [("C",mode,seed,option) for mode in ("anchored","feedback") for seed in DEV
            for option in ("legacy","recall")]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--case",nargs=4)
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--production",action="store_true")
    p.add_argument("--summary",action="store_true")
    p.add_argument("--economy",action="store_true")
    args=p.parse_args()
    if args.summary:
        reduce(args.production,args.economy)
        return
    if args.case:
        key,mode,seed,variant=args.case
        spec=key,mode,int(seed),variant
        if spec not in (economy_cases() if args.economy else cases()):
            p.error("Controller ablations use only registered development cases")
        run_case(*spec,current=args.production,economy=args.economy)
        return

    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",BASELINE_CPU_THREADS="1")
    logs=WORK/("plateau-logs" if args.economy else ("controller-v10-logs" if args.production else "controller-v9-logs"))
    logs.mkdir(parents=True,exist_ok=True)
    def run(spec):
        command=[sys.executable,"-B",__file__,"--case",*map(str,spec)]
        if args.production:
            command.append("--production")
        if args.economy:
            command.append("--economy")
        with (logs/("-".join(map(str,spec))+".log")).open("w") as log:
            subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run,economy_cases() if args.economy else cases()))
    reduce(args.production,args.economy)


if __name__=="__main__":
    main()
