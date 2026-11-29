"""Paired development ablation of mature-parent release mixtures."""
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
WORK = HERE.parent / "work/v14"
OUT = WORK / "blend"
MODES = ("anchored", "feedback", "transfer", "fresh-measured", "full-anchored", "full-feedback")
SEEDS = (0,5,13,606)
POLICIES = ("off","grid","mean","cells","guarded","entry-grid","entry-guarded","ramp","ramp-entry")


def replay(mode, policy, seed, production):
    if not production:
        spec = importlib.util.spec_from_file_location("engine", HERE.parent/"V12/engine.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["engine"] = module
        spec.loader.exec_module(module)
    import contest_submission
    contest_submission.RELEASE_BLEND = None if policy in ("off","ramp","ramp-entry") else policy
    contest_submission.RELEASE_RAMP = {"ramp":"always","ramp-entry":"entry"}.get(policy)
    benchmark.OUT = (WORK/"blend-production" if production else OUT) / policy
    benchmark.run("C","v14",seed,mode.removeprefix("full-").removesuffix("-measured"),profile=True,
                  review="measured" if mode.endswith("-measured") else "controlled",
                  platform_c=mode.startswith("full-"))


def summarize(root, modes, policies, seeds):
    result = {}
    for mode in modes:
        for policy in policies:
            bucket = []
            for seed in seeds:
                run = json.loads((root/policy/f"{mode}-v14-C-{seed}.json").read_text())
                part = replay_scores("C",run["rounds"])
                row = {k:part[k] for k in ("stage_mean","stage_floor","recovery","retention","positive_floor")}
                row.update({k:v for k,v in run["terminal"].items() if k not in ("audit_ids","n")})
                row.update(cpu=sum(r["cpu"] for r in run["rounds"]),prediction_us=run["prediction_us"])
                bucket.append(row)
            result[f"{mode}/{policy}"] = {field:mean(row[field] for row in bucket) for field in bucket[0]}
    (root/"summary.json").write_text(json.dumps(result,indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case",nargs=3)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    p.add_argument("--policies",nargs="+",choices=POLICIES,default=POLICIES)
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS)
    p.add_argument("--production",action="store_true")
    args = p.parse_args()
    if args.case:
        mode, policy, seed = args.case
        if mode not in MODES or policy not in POLICIES or int(seed) not in SEEDS:
            p.error("Only predefined development cases are allowed")
        replay(mode,policy,int(seed),args.production)
        return
    root = WORK/"blend-production" if args.production else OUT
    logs = root/"logs"
    logs.mkdir(exist_ok=True,parents=True)
    env = dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",BASELINE_CPU_THREADS="1")
    def run(case):
        mode, policy, seed = case
        dest = root/policy/f"{mode}-v14-C-{seed}.json"
        if dest.is_file():
            return
        with (logs/("-".join(case)+".log")).open("w") as log:
            argv = [sys.executable,"-B",__file__,"--case",*case]
            if args.production:
                argv.append("--production")
            subprocess.run(argv,env=env,stdout=log,stderr=log,check=True)
    matrix = [(m,a,str(s)) for m in args.modes for a in args.policies for s in args.seeds]
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run,matrix))
    summarize(root,args.modes,args.policies,args.seeds)


if __name__ == "__main__":
    main()
