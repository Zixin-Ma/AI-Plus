"""Paired chronology-aware gas deployment selection using the fixed V11 experts."""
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
WORK = HERE.parent / "work/v12"
MODES = ("anchored","feedback","transfer","fresh")
SEEDS = (0,5,13,16)
ROUTES = ("v11","temporal","strong","rank","paired")


def run_case(mode,route,seed,production):
    if not production:
        for name in ("gas","prototype"):
            spec=importlib.util.spec_from_file_location(name,HERE.parent/"V11"/(name+".py"))
            module=importlib.util.module_from_spec(spec)
            sys.modules[name]=module
            spec.loader.exec_module(module)
    import contest_submission as harness
    if route in ("temporal","strong","rank"):
        harness.GAS_WINDOW_WEIGHT = .5 if route=="strong" else .2
        harness.GAS_WINDOW_DROP = {"temporal":.01,"strong":.005,"rank":None}[route]
    elif route=="paired":
        harness.PAIRED_RISK={"A":("se",.35)}
    root=WORK/("gas-selection-production" if production else "gas-selection")
    benchmark.OUT=root/route
    benchmark.run("A","v12",seed,mode,profile=True,review="measured" if mode=="fresh" else "controlled")


def path_for(root,mode,route,seed):
    prefix="fresh-measured" if mode=="fresh" else mode
    return root/route/f"{prefix}-v12-A-{seed}.json"


def summary(root,routes):
    result={}
    for mode in MODES:
        for route in routes:
            rows=[]
            for seed in SEEDS:
                record=json.loads(path_for(root,mode,route,seed).read_text())
                scores=replay_scores("A",record["rounds"])
                row={k:scores[k]for k in ("stage_mean","stage_floor","recovery","spaced_recovery","retention")}
                row.update({k:v for k,v in record["terminal"].items() if k not in ("n","audit_ids")})
                row["cpu_seconds"]=sum(r["cpu"]for r in record["rounds"])
                rows.append(row)
            result[f"{mode}/{route}"]={k:mean(r[k]for r in rows)for k in rows[0]}
    (root/"summary.json").write_text(json.dumps(result,indent=2))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--case",nargs=3)
    parser.add_argument("--production",action="store_true")
    parser.add_argument("--route",choices=ROUTES,nargs="+",default=ROUTES)
    parser.add_argument("--workers",type=int,default=7)
    args=parser.parse_args()
    if args.case:
        mode,route,seed=args.case
        if mode not in MODES or route not in ROUTES or int(seed) not in SEEDS:
            parser.error("Only registered development seeds")
        run_case(mode,route,int(seed),args.production)
        return
    root=WORK/("gas-selection-production" if args.production else "gas-selection")
    logs=root/"logs"
    logs.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",BASELINE_CPU_THREADS="1")
    def run(case):
        with (logs/("-".join(map(str,case))+".log")).open("w") as log:
            cmd=[sys.executable,"-B",__file__,"--case",*map(str,case)]
            if args.production:
                cmd.append("--production")
            subprocess.run(cmd,env=env,stdout=log,stderr=log,check=True)
    cases=[(mode,route,seed)for mode in MODES for route in args.route for seed in SEEDS]
    with ThreadPoolExecutor(args.workers)as pool:
        list(pool.map(run,cases))
    summary(root,args.route)


if __name__=="__main__":
    main()
