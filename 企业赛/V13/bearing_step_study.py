"""Develop B cold-start learning-rate scales without altering production heads or gates."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE.parent/"work/v13/bearing-step"
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(HERE))
import contest_submission as harness
import benchmark
import objective_rules as rules

ROUTES={"baseline":1.,"cold-half":.5,"cold-quarter":.25}
CASES={"released-platform":("released","platform"),"feedback-platform":("feedback","platform"),
       "transfer-platform":("transfer","platform"),"fresh-platform":("fresh","platform"),
       "released-full":("released","full"),"released-half":("released","half")}
SEEDS=(0,5,13,16)


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def case(route,mode,seed):
    if seed not in (*range(20),*range(501,509),*range(601,609)):
        raise ValueError("Unopened confirmation seeds are prohibited")
    original=harness.continue_mlp
    def update(key,index,model,x,y,strength,retry_scale=1.):
        scale=ROUTES[route]if key=="B"and index==1 else 1.
        return original(key,index,model,x,y,strength,retry_scale*scale)
    harness.continue_mlp=update
    root=OUT/"replay"/route
    root.mkdir(parents=True,exist_ok=True)
    benchmark.OUT=root
    setting,planning=CASES[mode]
    benchmark.run("B","v13",seed,setting,profile=True,review="evidence",
                  planning=planning,release_mode="initial")
    path=root/f"{setting}-{planning}-v13-B-{seed}.json"
    data=json.loads(path.read_text())
    data.update(cold_start_scale=ROUTES[route],development_only=True)
    path.write_text(json.dumps(data,indent=2))


def matrix(workers):
    logs=OUT/"logs";logs.mkdir(exist_ok=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",BASELINE_CPU_THREADS="1")
    jobs=[(route,mode,seed)for route in ROUTES for mode in CASES for seed in SEEDS]
    def execute(spec):
        route,mode,seed=spec
        with(logs/f"{mode}-{route}-{seed}.log").open("w")as log:
            subprocess.run([sys.executable,"-B",__file__,"case","--route",route,
                            "--mode",mode,"--seed",str(seed)],env=env,stdout=log,stderr=log,check=True)
    with ThreadPoolExecutor(workers)as pool:
        list(pool.map(execute,jobs))


def summary():
    metrics={}
    for mode,(setting,planning)in CASES.items():
        for route in ROUTES:
            rows=[]
            for seed in SEEDS:
                run=json.loads((OUT/"replay"/route/f"{setting}-{planning}-v13-B-{seed}.json").read_text())
                score=rules.replay_scores("B",run["rounds"])
                score.update(seed=seed,terminal_rmse=run["terminal"]["primary"],
                             terminal_mae=run["terminal"]["mae"],prediction_us=run["prediction_us"],
                             cpu=sum(row["cpu"]for row in run["rounds"]),
                             post_initial_updates=sum(row["round"]>1 and row["selected_round"]==row["round"]
                                                      for row in run["rounds"]),
                             first_selected_head=run["rounds"][0]["head_family"])
                rows.append(score)
            keys=("stage_mean","stage_floor","recovery","spaced_recovery","retention","terminal_rmse",
                  "terminal_mae","prediction_us","cpu","post_initial_updates")
            metrics[mode+"/"+route]=dict(rows=rows,**{key:mean(row[key]for row in rows)for key in keys},
                                         minimum_floor=min(row["stage_floor"]for row in rows))
    for mode in CASES:
        base=metrics[mode+"/baseline"]["rows"]
        for route in ROUTES:
            values=metrics[mode+"/"+route]
            for field in ("stage_floor","stage_mean","terminal_rmse"):
                deltas=[a[field]-b[field]for a,b in zip(values["rows"],base,strict=True)]
                sign=-1. if field=="terminal_rmse"else 1.
                w=sum(sign*d>1e-9 for d in deltas);l=sum(sign*d< -1e-9 for d in deltas)
                values[field+"_win_tie_loss"]=[w,len(deltas)-w-l,l]
    (OUT/"summary.json").write_text(json.dumps(metrics,indent=2))
    print(json.dumps({key:{k:v for k,v in val.items()if k!="rows"}for key,val in metrics.items()},indent=2))


def external():
    fixtures=load("step_v11_source",HERE.parent/"V11/bearing_study.py")
    source=fixtures.load("step_v3_source",HERE.parent/"V3/bearing_v3_study.py")
    source.OUT=OUT
    supplementary=fixtures.load("step_v4_source",HERE.parent/"V4/bearing_v4_study.py")
    supplementary.OUT=OUT
    bearing=load("step_production",HERE/"bearing.py")
    template=harness.Model.load(source.loader.DATA/"checkpoint.npz")
    datasets=(("XJTU",source.loader.load("train",template)),("FEMTO",source.external(template)))
    result={}
    def compare(name,anchor,x,y,z,target):
        scores={}
        for route,scale in ROUTES.items():
            model=copy.deepcopy(anchor)
            harness.continue_mlp("B",1,model,x,y,"full",scale)
            heads=bearing.fit_candidates(model,x,y,1)
            scores[route]={family:dict(rmse=float(np.sqrt(np.mean((target-bearing.predict(model,head,z))**2))),
                                       mae=float(np.mean(abs(target-bearing.predict(model,head,z)))))
                           for family,head in heads.items()}
        result[name]=scores
    for name,(x,y,units)in datasets:
        for held in np.unique(units):
            keep=units!=held
            anchor=harness.Model("regression",template.meta["paths"],[],x[keep],y[keep],hidden=24)
            anchor.fit(x[keep],y[keep],15)
            compare(f"{name}/{held}",anchor,x[keep],y[keep],x[~keep],y[~keep])
    source_train=datasets[0][1]
    kaist=supplementary.kaist_samples(template,source)
    compare("KAIST/1",template,source_train[0],source_train[1],*kaist)
    (OUT/"device-holdouts.json").write_text(json.dumps(result,indent=2))
    aggregate={}
    for dataset in ("XJTU","FEMTO","KAIST"):
        rows=[value for name,value in result.items()if name.startswith(dataset+"/")]
        for route in ROUTES:
            # Prefer the conditional expert where its training support permits fitting.
            selected=[row[route].get("conditional",row[route]["bearing"])for row in rows]
            baseline=[row["baseline"].get("conditional",row["baseline"]["bearing"])for row in rows]
            deltas=[a["rmse"]-b["rmse"]for a,b in zip(selected,baseline,strict=True)]
            aggregate[dataset+"/"+route]=dict(devices=len(rows),rmse=mean(x["rmse"]for x in selected),
                                              mae=mean(x["mae"]for x in selected),
                                              rmse_win_tie_loss=[sum(x< -1e-9 for x in deltas),
                                                                 sum(abs(x)<=1e-9 for x in deltas),
                                                                 sum(x>1e-9 for x in deltas)])
    (OUT/"device-summary.json").write_text(json.dumps(aggregate,indent=2))
    print(json.dumps(aggregate,indent=2))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("matrix","case","summary","external"))
    parser.add_argument("--route",choices=ROUTES,default="baseline")
    parser.add_argument("--mode",choices=CASES,default="released-platform")
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    if args.action=="case":case(args.route,args.mode,args.seed)
    elif args.action=="summary":summary()
    elif args.action=="external":external()
    else:matrix(args.workers)


if __name__=="__main__":
    main()
