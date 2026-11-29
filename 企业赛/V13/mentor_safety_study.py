"""Development-only mentor tail-risk ablations; no production mutation on disk."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE.parent/"work/v13/mentor-safety"
import benchmark
import contest_submission as agent
import objective_rules as rules

SOURCE=("contest_submission.py","engine.py","expert_mix.py","guard.py","policy.py",
        "benchmark.py","industrial.py","baseline_model.py","mentor_safety_study.py")
CHECKS=Counter()


def manifest():
    return {name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()for name in SOURCE}


def install(route):
    agent.MENTOR_SHARES=(.125,.25,.5)
    original=agent.nasa_noninferior
    if route=="envelope-tight":
        agent.NASA_POLICY="envelope"
    def guarded(parent,candidate,rmse_gain):
        CHECKS["all"]+=1
        normal=original(parent,candidate,rmse_gain)
        if not normal:
            CHECKS["original_reject"]+=1
            return False
        if route=="grid":
            return True
        prior,current=parent["tail_log_risk"],candidate["tail_log_risk"]
        limit=.0005 if route=="strict"else.005
        if current>prior+limit:
            CHECKS["additional_current_reject"]+=1
            return False
        if route=="envelope-tight":
            if "fixed_tail_risk"in parent:
                CHECKS["fixed_comparisons"]+=1
                if current>parent["fixed_tail_risk"]+.01:
                    CHECKS["additional_fixed_reject"]+=1
                    return False
            if parent.get("signed_tail")and candidate.get("signed_tail"):
                CHECKS["signed_comparisons"]+=1
                worsen=np.asarray(candidate["signed_tail"])-np.asarray(parent["signed_tail"])
                if np.max(worsen)>.05:
                    CHECKS["additional_signed_reject"]+=1
                    return False
        return True
    agent.nasa_noninferior=guarded


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("route",choices=("grid","strict","envelope-tight"))
    parser.add_argument("seed",type=int)
    parser.add_argument("mode",choices=("released","feedback","transfer","fresh"))
    args=parser.parse_args()
    if args.seed not in (*range(20),*range(501,509),*range(601,609)):
        raise ValueError("Only old development seeds are permitted")
    before=manifest()
    install(args.route)
    benchmark.OUT=OUT/args.route
    benchmark.OUT.mkdir(parents=True,exist_ok=True)
    benchmark.run("C","v13",args.seed,args.mode,profile=True,planning="platform",review="evidence",release_mode="initial")
    after=manifest()
    if before!=after:
        raise RuntimeError("Source changed during case; do not use this result")
    path=benchmark.OUT/f"{args.mode}-platform-v13-C-{args.seed}.json"
    result=json.loads(path.read_text())
    result.update(safety_route=args.route,mentor_shares=list(agent.MENTOR_SHARES),
                  nasa_policy=agent.NASA_POLICY,gate_calls=dict(CHECKS),source_sha256=before,
                  source_sha256_after=after,phase_end=rules.replay_scores("C",result["rounds"]))
    path.write_text(json.dumps(result,indent=2))
    print("COMPLETE",args.route,args.seed,args.mode,
          json.dumps(dict(terminal=result["terminal"],phase_end=result["phase_end"],
                          gate_calls=dict(CHECKS)),separators=(",",":")),flush=True)


if __name__=="__main__":
    main()
