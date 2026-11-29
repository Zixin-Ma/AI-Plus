"""Extra tail constraints after the first adopted expert, with unchanged thresholds."""
import argparse
import json
from pathlib import Path

import numpy as np

import mentor_safety_study as core

HERE=Path(__file__).resolve().parent
core.SOURCE=(*core.SOURCE,"mentor_mature_study.py")


def install():
    agent=core.agent
    agent.MENTOR_SHARES=(.125,.25,.5)
    agent.NASA_POLICY="envelope"
    original=agent.nasa_noninferior
    def guarded(parent,candidate,rmse_gain):
        core.CHECKS["all"]+=1
        if not original(parent,candidate,rmse_gain):
            core.CHECKS["original_reject"]+=1
            return False
        if "fixed_tail_risk"not in parent:
            core.CHECKS["cold_start_original_only"]+=1
            return True
        core.CHECKS["mature_comparisons"]+=1
        prior,current=parent["tail_log_risk"],candidate["tail_log_risk"]
        if current>prior+.005:
            core.CHECKS["additional_current_reject"]+=1
            return False
        if current>parent["fixed_tail_risk"]+.01:
            core.CHECKS["additional_fixed_reject"]+=1
            return False
        if parent.get("signed_tail")and candidate.get("signed_tail"):
            core.CHECKS["signed_comparisons"]+=1
            worsen=np.asarray(candidate["signed_tail"])-np.asarray(parent["signed_tail"])
            if np.max(worsen)>.05:
                core.CHECKS["additional_signed_reject"]+=1
                return False
        return True
    agent.nasa_noninferior=guarded


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("seed",type=int)
    parser.add_argument("mode",choices=("released","feedback","transfer","fresh"))
    args=parser.parse_args()
    if args.seed not in (*range(20),*range(501,509),*range(601,609)):
        raise ValueError("Only old development seeds are permitted")
    before=core.manifest()
    install()
    core.benchmark.OUT=core.OUT/"envelope-mature"
    core.benchmark.OUT.mkdir(parents=True,exist_ok=True)
    core.benchmark.run("C","v13",args.seed,args.mode,profile=True,planning="platform",review="evidence",release_mode="initial")
    after=core.manifest()
    if before!=after:
        raise RuntimeError("Source changed during case")
    path=core.benchmark.OUT/f"{args.mode}-platform-v13-C-{args.seed}.json"
    result=json.loads(path.read_text())
    result.update(safety_route="envelope-mature",mentor_shares=list(core.agent.MENTOR_SHARES),
                  nasa_policy=core.agent.NASA_POLICY,gate_calls=dict(core.CHECKS),source_sha256=before,
                  source_sha256_after=after,phase_end=core.rules.replay_scores("C",result["rounds"]))
    path.write_text(json.dumps(result,indent=2))
    print("COMPLETE",args.seed,args.mode,json.dumps(dict(terminal=result["terminal"],phase_end=result["phase_end"],
          gate_calls=dict(core.CHECKS)),separators=(",",":")),flush=True)


if __name__=="__main__":
    main()
