"""Reproducible V13 bounded mentor-mixture ablations on public development streams."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "work/v13/mentor"
SHARES = {"off": (), "s125": (.125,), "s25": (.25,), "s5": (.5,),
          "grid": (.125,.25,.5)}
MODES = ("released","feedback","transfer","fresh")
SEEDS = (0,503)
DEVELOPMENT = (*range(20), *range(501,509), *range(601,609))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_case(route, mode, seed, planning="platform"):
    if seed not in DEVELOPMENT:
        raise ValueError("Only registered old public development splits are allowed")
    sys.path.insert(0,str(HERE))
    import contest_submission as agent
    import benchmark
    agent.MENTOR_SHARES = SHARES[route]
    benchmark.OUT = OUT / planning / route
    source_names=("expert_mix.py","contest_submission.py","engine.py",
                  "benchmark.py","objective_rules.py","mentor_study.py")
    before={name:digest(HERE/name)for name in source_names}
    benchmark.run("C","v13",seed,mode,profile=True,review="evidence",
                  planning=planning,release_mode="initial")
    path=benchmark.OUT/f"{mode}-{planning}-v13-C-{seed}.json"
    record=json.loads(path.read_text())
    after={name:digest(HERE/name)for name in source_names}
    record["study"]={"route":route,"new_expert_shares":SHARES[route],
                     "source_sha256":before,"source_after_sha256":after,
                     "source_unchanged":before==after}
    path.write_text(json.dumps(record,indent=2))
    if before!=after:raise RuntimeError("Source changed during paired evaluation")


def summarize(routes, seeds=SEEDS, planning="platform", modes=MODES):
    sys.path.insert(0,str(HERE))
    from objective_rules import replay_scores
    result={}
    for mode in modes:
        for route in routes:
            rows=[]
            for seed in seeds:
                path=OUT/planning/route/f"{mode}-{planning}-v13-C-{seed}.json"
                if not path.exists():continue
                record=json.loads(path.read_text())
                if not record.get("study",{}).get("source_unchanged",False):
                    raise RuntimeError("Unverified source provenance: "+str(path))
                q=replay_scores("C",record["rounds"])
                row={key:q[key]for key in("stage_mean","stage_floor","recovery","retention")}
                row.update({key:value for key,value in record["terminal"].items()
                            if key not in("audit_ids","n")})
                chosen=record["rounds"][record["rounds"][-1]["selected_round"]-1]
                row.update(seed=seed,recovery_delays=record["recovery_delays"],
                           terminal_head_family=chosen["head_family"],adoptions=sum(r["deployed"]!="parent"for r in record["rounds"]),
                           mentor_adoptions=sum(r["deployed"]=="candidate"and r.get("mentor_share")is not None
                                                and r["mentor_share"]<1 for r in record["rounds"]),
                           final_selected_round=record["rounds"][-1]["selected_round"],
                           final_mentor_share=chosen.get("mentor_share"),
                           cpu_seconds=sum(r["cpu"]for r in record["rounds"]),
                           prediction_us=record["prediction_us"])
                rows.append(row)
            if rows:
                numeric=[key for key in rows[0] if key!="seed"and
                         all(isinstance(row.get(key),(int,float))for row in rows)]
                result[mode+"/"+route]={"n":len(rows),
                    "means":{key:mean(row[key]for row in rows)for key in numeric},"cases":rows}
    root=OUT/planning
    root.mkdir(parents=True,exist_ok=True)
    (root/"summary.json").write_text(json.dumps(result,indent=2))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("case","matrix","summary"))
    parser.add_argument("items",nargs="*")
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    parser.add_argument("--planning",choices=("platform","full"),default="platform")
    parser.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.action=="case":
        route,mode,seed=args.items
        run_case(route,mode,int(seed),args.planning)
        return
    routes=args.items or list(SHARES)
    if any(route not in SHARES for route in routes):parser.error("Unknown mixture route")
    if args.action=="summary":
        summarize(routes,args.seeds,args.planning,args.modes)
        return
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
             BASELINE_CPU_THREADS="1")
    def run(case):
        route,mode,seed=case
        target=OUT/args.planning/route/f"{mode}-{args.planning}-v13-C-{seed}.json"
        if args.resume and target.exists():
            existing=json.loads(target.read_text()).get("study",{})
            expected={name:digest(HERE/name)for name in
                      ("expert_mix.py","contest_submission.py","engine.py",
                       "benchmark.py","objective_rules.py","mentor_study.py")}
            if existing.get("source_unchanged")and existing.get("source_sha256")==expected:
                return
        log=OUT/(args.planning+"-"+"-".join(map(str,case))+".log")
        with log.open("w")as stream:
            subprocess.run([sys.executable,"-B",__file__,"case",*map(str,case),
                            "--planning",args.planning],env=env,stdout=stream,stderr=stream,check=True)
    cases=[(route,mode,seed)for mode in args.modes for seed in args.seeds for route in routes]
    with ThreadPoolExecutor(args.workers)as pool:list(pool.map(run,cases))
    summarize(routes,args.seeds,args.planning,args.modes)


if __name__=="__main__":
    main()
