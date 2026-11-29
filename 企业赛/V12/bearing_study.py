"""Bearing V12 source-device uncertainty and compatibility experiments."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"V11"
OUT = HERE.parent/"work/v12/bearing"
OUT.mkdir(exist_ok=True, parents=True)
sys.path.insert(0,str(BASE))
import bearing
import benchmark
import contest_submission as harness
import objective_rules as rules

MODES = ("v11","jackknife","minimax","cvar","half","production")
SEEDS = (0,2,5,8,11,13,16,19)
PROTOCOLS = ("anchored","feedback","transfer","fresh")


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_cv(model,x,y,original,index):
    runs=bearing._ordered_runs(y)
    if len(runs)<5:
        return None
    if len(runs)>14:
        runs=[runs[i] for i in np.linspace(0,len(runs)-1,14,dtype=int)]
    changes=[]
    jack=[]
    for run in runs:
        keep=np.ones(len(y),dtype=bool)
        keep[run]=False
        heads=original(model,x[keep],y[keep],index)
        if "conditional" not in heads:
            continue
        base=bearing.predict(model,heads["bearing"],x[run])
        adapted=bearing.predict(model,heads["conditional"],x[run])
        old=base-y[run]
        delta=adapted-base
        denom=max(1.,np.mean(old**2))
        changes.append((2.*np.mean(old*delta)/denom,np.mean(delta**2)/denom))
        jack.append(heads["conditional"]["cohort_calibration"])
    if len(changes)<4:
        return None
    return np.asarray(changes),np.asarray(jack)


def uncertainty_candidates(model,x,y,index,mode,original):
    heads=original(model,x,y,index)
    if mode=="v11" or "conditional" not in heads:
        return heads
    current=heads["conditional"]
    alternative=dict(current)
    params=current["cohort_calibration"].copy()
    if mode=="half":
        params[3]*=.5
    else:
        fitting=source_cv(model,x,y,original,index)
        if fitting is None:
            return heads
        coefficients,jack=fitting
        if mode=="jackknife":
            middle=np.median(jack,axis=0)
            displacement=np.median(abs(jack-middle),axis=0)
            scale=max(1.,float(params[2]))
            reliability=1./(1.+np.mean(displacement[:3])/scale)
            params[:3]=middle[:3]
            params[3]=min(params[3],middle[3])*reliability
        else:
            grid=np.array([0.,.25,.5,.75,1.])
            loss=coefficients[:,0,None]*grid+coefficients[:,1,None]*grid**2
            if mode=="minimax":
                risk=loss.max(axis=0)
            else:
                count=max(1,(len(loss)+3)//4)
                risk=np.sort(loss,axis=0)[-count:].mean(axis=0)
            fraction=grid[np.argmin(risk)]
            if fraction<=0:
                return heads
            params[3]*=fraction
    if np.allclose(params,current["cohort_calibration"],rtol=0.,atol=1.e-12):
        return heads
    alternative["cohort_calibration"]=params
    heads["uncertainty"]=alternative
    return heads


def run(mode,protocol,seed):
    if seed not in range(20) and seed not in range(501,509):
        raise ValueError("Source study permits only already-open development splits")
    benchmark.OUT=OUT/mode
    runtime=load("bearing_v12_study_runtime",HERE/"bearing.py")
    old_fit=bearing.fit_candidates
    if mode!="production":
        runtime.fit_candidates=lambda model,x,y,index:uncertainty_candidates(model,x,y,index,mode,old_fit)
    sys.modules["bearing"]=runtime
    benchmark.run("B","v11",seed,protocol,profile=True,review="measured" if protocol=="fresh" else "controlled")


def summarize():
    summary={}
    production={}
    for protocol in PROTOCOLS:
        prefix="fresh-measured" if protocol=="fresh" else protocol
        for mode in MODES:
            files=sorted((OUT/mode).glob(f"{prefix}-v11-B-*.json"))
            records=[]
            counts={}
            for file in files:
                base=OUT/"v11"/file.name
                if not base.exists():
                    continue
                a,b=(json.loads(q.read_text()) for q in (base,file))
                paired=[]
                for stream in (a,b):
                    metrics=rules.replay_scores("B",stream["rounds"])
                    metrics["cpu"]=sum(row["cpu"]for row in stream["rounds"])
                    metrics["terminal_rmse"]=stream["terminal"]["primary"]
                    metrics["terminal_mae"]=stream["terminal"]["mae"]
                    metrics["floor_points"]=5.*max(0.,min(1.,metrics["stage_floor"]))
                    paired.append(metrics)
                records.append((int(file.stem.rsplit("-",1)[-1]),paired))
                if mode == "production":
                    fields = ("stage", "stage_id", "metrics", "gains", "stage_gain", "deployed",
                              "head_family", "expert_weight", "static", "train_ids", "selection_ids", "audit_ids")
                    assert a["terminal"] == b["terminal"]
                    assert all(all(left[key] == right[key] for key in fields)
                               for left,right in zip(a["rounds"],b["rounds"],strict=True))
                    assert rules.replay_scores("B",a["rounds"]) == rules.replay_scores("B",b["rounds"])
                    production[f"{protocol}/{records[-1][0]}"] = {
                        "terminal_rmse":a["terminal"]["primary"],"max_metric_difference":0.,"rounds":10}
                for row in b["rounds"]:
                    if row["deployed"]=="candidate" and row["head_family"]=="uncertainty":
                        counts[row["round"]]=counts.get(row["round"],0)+1
            if not records:
                continue
            keys=("stage_mean","stage_floor","recovery","spaced_recovery","retention","terminal_rmse","terminal_mae","floor_points","cpu")
            metrics={k:[statistics.mean(pair[i][k]for _,pair in records)for i in (0,1)]for k in keys}
            per_seed=[dict(seed=s,**{k:pair[1][k]-pair[0][k]for k in keys})for s,pair in records]
            summary[f"{protocol}/{mode}"]=dict(n=len(records),metrics=metrics,changes=per_seed,adoptions=counts)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2))
    if production:
        from hashlib import sha256
        record = dict(production_sha256=sha256((HERE/"bearing.py").read_bytes()).hexdigest(),
                      baseline_sha256=sha256((BASE/"bearing.py").read_bytes()).hexdigest(),
                      streams=production, cases=len(production),
                      comparison="Same V11 host controller, public IDs and frozen model")
        (OUT/"production-checks.json").write_text(json.dumps(record,indent=2))
    print(json.dumps({k:v["metrics"]for k,v in summary.items()},indent=2))


def folds():
    previous=load("bearing_v11_study_inputs",BASE/"bearing_study.py")
    fixtures=previous.load("bearing_source_inputs",HERE.parent/"V3/bearing_v3_study.py")
    fixtures.OUT=OUT
    external=previous.load("bearing_external_inputs",HERE.parent/"V4/bearing_v4_study.py")
    external.OUT=OUT
    template=harness.Model.load(fixtures.loader.DATA/"checkpoint.npz")
    source=fixtures.loader.load("train",template)
    femto=fixtures.external(template)
    kaist=external.kaist_samples(template,fixtures)
    result={}
    def score(y,pred):
        return dict(rmse=float(np.sqrt(np.mean((y-pred)**2))),mae=float(np.mean(abs(y-pred))))
    def compare(name,anchor,x,y,test_x,test_y):
        model=copy.deepcopy(anchor)
        harness.continue_mlp("B",1,model,x,y,"half")
        incumbent=bearing.fit_candidates(model,x,y,1)
        current=incumbent.get("conditional",incumbent["bearing"])
        report=dict(v11=score(test_y,bearing.predict(model,current,test_x)))
        for mode in ("jackknife","minimax","cvar","half"):
            heads=uncertainty_candidates(model,x,y,1,mode,bearing.fit_candidates)
            state=heads.get("uncertainty",current)
            report[mode]=dict(**score(test_y,bearing.predict(model,state,test_x)),offered="uncertainty" in heads)
        result[name]=report
    for name,(x,y,unit) in (("XJTU",source),("FEMTO",femto)):
        for test in np.unique(unit):
            keep=unit!=test
            anchor=harness.Model("regression",template.meta["paths"],[],x[keep],y[keep],hidden=24)
            anchor.fit(x[keep],y[keep],15)
            compare(f"{name}/{test}",anchor,x[keep],y[keep],x[~keep],y[~keep])
    compare("KAIST/1",template,source[0],source[1],*kaist)
    (OUT/"device-holdouts.json").write_text(json.dumps(result,indent=2))


def verify():
    previous=load("bearing_v11_parity",BASE/"bearing_study.py")
    previous.HERE=HERE
    previous.OUT=OUT
    previous.verify()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("run","case","summary","folds","verify"))
    parser.add_argument("--mode",choices=MODES,nargs="+",default=list(MODES[:-1]))
    parser.add_argument("--protocol",choices=PROTOCOLS,nargs="+",default=list(PROTOCOLS))
    parser.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    parser.add_argument("--workers",type=int,default=10)
    args=parser.parse_args()
    if args.action=="summary":
        summarize()
    elif args.action=="folds":
        folds()
    elif args.action=="verify":
        verify()
    elif args.action=="case":
        assert len(args.mode)==len(args.protocol)==len(args.seeds)==1
        run(args.mode[0],args.protocol[0],args.seeds[0])
    else:
        jobs=[(mode,protocol,seed)for mode in args.mode for protocol in args.protocol for seed in args.seeds]
        logs=OUT/"logs"
        logs.mkdir(exist_ok=True)
        env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",BASELINE_CPU_THREADS="1")
        def execute(job):
            mode,protocol,seed=job
            with (logs/f"{mode}-{protocol}-{seed}.log").open("w")as log:
                subprocess.run([sys.executable,"-B",__file__,"case","--mode",mode,"--protocol",protocol,"--seeds",str(seed)],env=env,stdout=log,stderr=log,check=True)
        with ThreadPoolExecutor(args.workers)as pool:
            list(pool.map(execute,jobs))


if __name__=="__main__":
    main()
