"""Full initial-validation sensitivity for the bounded deployed-expert mixture."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import mentor_study as base

OUT=base.OUT/"complete-validation"


def run_case(route,mode,seed,planning="platform",complete_validation=True):
    import benchmark
    original=benchmark.partitions
    touched=[]
    def complete(rows,key,split):
        release,phase,audit=original(rows,key,split)
        if mode!="fresh"and len(rows)==23049:
            release=release.copy()
            release[:]=0.
            touched.append(len(rows))
        return release,phase,audit
    if complete_validation:benchmark.partitions=complete
    before=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    base.OUT=OUT
    base.run_case(route,mode,seed,planning)
    target=OUT/planning/route/f"{mode}-{planning}-v13-C-{seed}.json"
    record=json.loads(target.read_text())
    after=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    record["study"].update(complete_initial_validation=complete_validation,
                           validation_partition_calls=touched,
                           validation_study_sha256=before,
                           validation_study_source_unchanged=before==after)
    target.write_text(json.dumps(record,indent=2))
    if before!=after:raise RuntimeError("Validation wrapper changed during run")
    if complete_validation and mode!="fresh"and not touched:
        raise RuntimeError("Validation-release patch was not reached")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("case","matrix","summary"))
    parser.add_argument("items",nargs="*")
    parser.add_argument("--seeds",nargs="+",type=int,default=(0,503))
    parser.add_argument("--modes",nargs="+",choices=base.MODES,default=("released","feedback","transfer"))
    parser.add_argument("--planning",choices=("platform","full"),default="platform")
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--complete-validation",action="store_true",default=True)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.action=="case":
        route,mode,seed=args.items
        run_case(route,mode,int(seed),args.planning,args.complete_validation)
        return
    routes=args.items or("off","s25","grid")
    if any(route not in base.SHARES for route in routes):parser.error("Unknown route")
    if args.action=="summary":
        base.OUT=OUT
        base.summarize(routes,args.seeds,args.planning,args.modes)
        return
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",BASELINE_CPU_THREADS="1")
    def run(case):
        log=OUT/(args.planning+"-"+"-".join(map(str,case))+".log")
        with log.open("w")as stream:
            subprocess.run([sys.executable,"-B",__file__,"case",*map(str,case),
                            "--planning",args.planning,"--complete-validation"],
                           env=env,stdout=stream,stderr=stream,check=True)
    cases=[(route,mode,seed)for seed in args.seeds for mode in args.modes for route in routes]
    with ThreadPoolExecutor(args.workers)as pool:list(pool.map(run,cases))
    base.OUT=OUT
    base.summarize(routes,args.seeds,args.planning,args.modes)


if __name__=="__main__":
    main()
