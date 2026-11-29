"""Isolate candidate NASA selection rules on the same V10 expert and public rows."""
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
WORK = HERE.parent / "work/v11"
BASELINE = HERE.parent / "V10"
POLICIES = ("legacy","tight","strata","anchor","envelope")
MODES = ("anchored","feedback","transfer","fresh")
SEEDS = (0,5,13)


def freeze_expert():
    spec = importlib.util.spec_from_file_location("engine", BASELINE/"engine.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["engine"] = module
    spec.loader.exec_module(module)


def case_path(root, mode, policy, seed):
    prefix = "fresh-measured" if mode=="fresh" else mode
    return root / policy / f"{prefix}-v11-C-{seed}.json"


def run_case(root, mode, policy, seed, production):
    if not production:
        freeze_expert()
    benchmark.OUT = root / policy
    benchmark.run("C","v11",seed,mode,profile=True,
                  review="measured" if mode=="fresh" else "controlled",ablation=(policy,))


def summarize(root, modes, policies, seeds):
    result = {}
    for mode in modes:
        for policy in policies:
            outcomes = []
            for seed in seeds:
                stream=json.loads(case_path(root,mode,policy,seed).read_text())
                metrics=replay_scores("C",stream["rounds"])
                row={k:metrics[k] for k in ("stage_floor","stage_mean","retention","recovery")}
                row.update(stream["terminal"])
                row["cpu_seconds"]=sum(z["cpu"]for z in stream["rounds"])
                outcomes.append(row)
            result[f"{mode}/{policy}"]={name:mean(item[name]for item in outcomes)
                                           for name in outcomes[0] if name not in ("audit_ids","n")}
    (root/"summary.json").write_text(json.dumps(result,indent=2))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--case",nargs=3)
    parser.add_argument("--production",action="store_true")
    parser.add_argument("--workers",type=int,default=14)
    parser.add_argument("--policy",choices=POLICIES,nargs="+",default=POLICIES)
    args=parser.parse_args()
    root=WORK/("controller-new-head" if args.production else "controller")
    if args.case:
        mode,policy,number=args.case
        if mode not in MODES or policy not in POLICIES or int(number) not in SEEDS:
            parser.error("Only development cases are permitted")
        run_case(root,mode,policy,int(number),args.production)
        return
    root.mkdir(exist_ok=True,parents=True)
    logs=root/"logs"
    logs.mkdir(exist_ok=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",BASELINE_CPU_THREADS="1")
    def run(spec):
        with (logs/("-".join(map(str,spec))+".log")).open("w") as log:
            cmd=[sys.executable,"-B",__file__,"--case",*map(str,spec)]
            if args.production:
                cmd.append("--production")
            subprocess.run(cmd,env=env,stdout=log,stderr=log,check=True)
    cases=[(mode,policy,seed) for mode in MODES for policy in args.policy for seed in SEEDS]
    with ThreadPoolExecutor(args.workers) as executor:
        list(executor.map(run,cases))
    summarize(root,MODES,args.policy,SEEDS)


if __name__=="__main__":
    main()
