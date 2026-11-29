"""Evaluate the already known old606 counterexample after context-mix development."""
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
import context_mentor_study as study


def source_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def case(route,mode):
    before=source_sha()
    study.SEEDS=(*study.SEEDS,606)
    study.run_case(route,mode,606)
    path=study.case_path(route,mode,606)
    record=json.loads(path.read_text())
    after=source_sha()
    record["counterexample_wrapper"]=dict(seed=606,reason="Known high-NASA external-validation counterexample",
        source_before_sha256=before,source_after_sha256=after,source_unchanged=before==after)
    path.write_text(json.dumps(record,indent=2))
    if before!=after:
        raise RuntimeError("Counterexample wrapper changed during evaluation")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("matrix","case"))
    parser.add_argument("items",nargs="*")
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    if args.action=="case":
        route,mode=args.items
        case(route,mode)
        return
    if not 1<=args.workers<=8:
        raise ValueError("At most eight concurrent processes")
    source=study.OUT/"summary.json"
    if not source.exists():
        raise ValueError("Complete the primary52-case study first")
    report=json.loads(source.read_text())
    if any(report[mode+"/"+route]["n"]!=4 for mode in study.MODES for route in study.ROUTES):
        raise ValueError("Primary paired matrix must contain all four original splits")
    (study.OUT/"summary-four-seeds.json").write_bytes(source.read_bytes())
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",BASELINE_CPU_THREADS="1")
    def run(spec):
        route,mode=spec
        with(study.OUT/f"counterexample-{route}-{mode}-606.log").open("w")as log:
            subprocess.run([sys.executable,"-B",__file__,"case",route,mode],
                           stdout=log,stderr=log,env=env,check=True)
    with ThreadPoolExecutor(args.workers)as pool:
        list(pool.map(run,[(route,mode)for mode in study.MODES for route in study.ROUTES]))
    study.SEEDS=(*study.SEEDS,606)
    study.summary()


if __name__=="__main__":
    main()
