"""Bearing V13 exact physical-evidence reuse and planning-path checks."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"V12"
OUT=HERE.parent/"work/v13/bearing"
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(BASE))
import contest_submission as harness
import bearing as reference
import benchmark
import objective_rules as rules

SEEDS=(0,5,13,503)
PROTOCOLS=("anchored","feedback","transfer","fresh")
ROUTES=("v12","production")


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def arrays():
    model=harness.Model.load(benchmark.WORK/"B/checkpoint.npz")
    with (benchmark.WORK/"B/public/train.jsonl").open()as stream:
        x,y,_=harness.projection((json.loads(line)for line in stream),model,"B")
    with (benchmark.WORK/"B/public/validation.jsonl").open()as stream:
        valid,_,_=harness.projection((json.loads(line)for line in stream),model,"B")
    return model,x,y,valid


def verify():
    runtime=load("bearing_v13_verify",HERE/"bearing.py")
    model,x,y,valid=arrays()
    harness.continue_mlp("B",1,model,x,y,"full")
    prior_affinity=os.sched_getaffinity(0)
    os.sched_setaffinity(0,{min(prior_affinity)})
    results={}
    try:
        for name,rows,target in (("complete",x,y),("censored",x,y+.05),
                                 ("unordered",x[::-1],y[::-1])):
            before=reference.fit_candidates(model,rows,target,1)
            after=runtime.fit_candidates(model,rows,target,1)
            assert before.keys()==after.keys()
            for family,head in before.items():
                assert head.keys()==after[family].keys()
                for field in head:
                    np.testing.assert_array_equal(head[field],after[family][field])
                samples=valid[np.linspace(0,len(valid)-1,512,dtype=int)]
                if "energy_columns"in head:
                    columns=head["energy_columns"]
                    boundary=samples.copy()
                    boundary[::2,columns[0]]=head["energy_bounds"][0,0]
                    boundary[::2,columns[1]]=head["energy_bounds"][1,1]
                    boundary[1::2,columns[:2]]*=1.e9
                    samples=np.vstack((samples,boundary))
                a=reference.predict(model,head,samples)
                b=runtime.predict(model,head,samples)
                assert np.isfinite(a).all()and np.isfinite(b).all()
                np.testing.assert_array_equal(a,b)
                old_single=reference.prepare_inference(model,head)
                new_single=runtime.prepare_inference(model,head)
                left=np.asarray([old_single(row)for row in samples])
                right=np.asarray([new_single(row)for row in samples])
                np.testing.assert_array_equal(left,right)
                np.testing.assert_allclose(a,right,atol=2.e-10,rtol=1.e-12)
                scalar=[[],[]];batch=[[],[]]
                for repeat in range(20):
                    for k in ((0,1)if repeat%2==0 else(1,0)):
                        module=(reference,runtime)[k]
                        predictor=(old_single,new_single)[k]
                        tick=time.process_time_ns()
                        for row in samples:predictor(row)
                        scalar[k].append((time.process_time_ns()-tick)/len(samples)/1000)
                        tick=time.process_time_ns()
                        for _ in range(16):module.predict(model,head,samples)
                        batch[k].append((time.process_time_ns()-tick)/len(samples)/16/1000)
                results[name+"/"+family]=dict(samples=len(samples),max_batch_difference=float(np.max(abs(a-b))),
                    max_scalar_difference=float(np.max(abs(left-right))),
                    scalar_us=[median(v)for v in scalar],batch_us_per_row=[median(v)for v in batch],
                    batch_paired_wins=sum(b<a for a,b in zip(*batch)))
        for version in ("V5","V8","V9","V10","V12"):
            old=load("bearing_legacy_"+version,HERE.parent/version/"bearing.py")
            states=old.fit_candidates(model,x,y,1)if hasattr(old,"fit_candidates")else{"legacy":old.fit(model,x,y,1)}
            for family,head in states.items():
                a=reference.predict(model,head,valid)
                b=runtime.predict(model,head,valid)
                np.testing.assert_array_equal(a,b)
                old_single=reference.prepare_inference(model,head)
                new_single=runtime.prepare_inference(model,head)
                np.testing.assert_array_equal([old_single(row)for row in valid],[new_single(row)for row in valid])
                results["legacy/"+version+"/"+family]=dict(samples=len(valid),max_batch_difference=0.,max_scalar_difference=0.)
    finally:
        os.sched_setaffinity(0,prior_affinity)
    results["production_sha256"]=hashlib.sha256((HERE/"bearing.py").read_bytes()).hexdigest()
    results["reference_sha256"]=hashlib.sha256((BASE/"bearing.py").read_bytes()).hexdigest()
    (OUT/"runtime-parity.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))


def replay(mode,protocol,seed,strength):
    if seed not in(*range(20),*range(501,509),*range(601,609)):
        raise ValueError("Only already-open development splits")
    module=reference if mode=="v12"else load("bearing_v13_replay",HERE/"bearing.py")
    sys.modules["bearing"]=module
    original=benchmark.PublicRound.model
    def choose(self,messages,**options):
        review="Choose one of"in messages[0]["content"]
        if not review and strength=="full":
            self.plan=self.plan.replace("|half|","|full|")
        return original(self,messages,**options)
    benchmark.PublicRound.model=choose
    benchmark.OUT=OUT/strength/mode
    benchmark.run("B","v12",seed,protocol,profile=True,
                  review="measured"if protocol=="fresh"else"controlled")


def summary():
    result={}
    for strength in ("half","full"):
        for protocol in PROTOCOLS:
            prefix="fresh-measured"if protocol=="fresh"else protocol
            pairs=[]
            for path in (OUT/strength/"production").glob(prefix+"-v12-B-*.json"):
                before=OUT/strength/"v12"/path.name
                if not before.exists():continue
                a,b=[json.loads(f.read_text())for f in(before,path)]
                assert a["terminal"]==b["terminal"]
                fields=("stage","stage_id","static","metrics","gains","stage_gain","deployed","head_family",
                        "expert_weight","train_ids","selection_ids","audit_ids")
                assert all(all(left[field]==right[field]for field in fields)
                           for left,right in zip(a["rounds"],b["rounds"],strict=True))
                left,right=[rules.replay_scores("B",s["rounds"])for s in(a,b)]
                assert left==right
                left.update(terminal_rmse=a["terminal"]["primary"],terminal_mae=a["terminal"]["mae"])
                pairs.append(left)
            if pairs:
                keys=("stage_mean","stage_floor","recovery","spaced_recovery","retention","terminal_rmse","terminal_mae")
                result[strength+"/"+protocol]=dict(pairs=len(pairs),max_metric_difference=0.,
                    **{key:mean(row[key]for row in pairs)for key in keys})
    (OUT/"production-checks.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


def external():
    previous=load("bearing_v12_external",BASE/"bearing_study.py")
    fixtures=previous.load("bearing_v11_source_inputs",HERE.parent/"V11/bearing_study.py")
    source=fixtures.load("bearing_v3_source",HERE.parent/"V3/bearing_v3_study.py")
    source.OUT=OUT
    supplementary=fixtures.load("bearing_v4_source",HERE.parent/"V4/bearing_v4_study.py")
    supplementary.OUT=OUT
    template=harness.Model.load(source.loader.DATA/"checkpoint.npz")
    datasets=(("XJTU",source.loader.load("train",template)),("FEMTO",source.external(template)))
    runtime=load("bearing_v13_external",HERE/"bearing.py")
    answer={}
    def compare(name,anchor,x,y,z,target):
        model=copy.deepcopy(anchor)
        harness.continue_mlp("B",1,model,x,y,"full")
        heads=reference.fit_candidates(model,x,y,1)
        scores={}
        for family,head in heads.items():
            before=reference.predict(model,head,z)
            after=runtime.predict(model,head,z)
            np.testing.assert_array_equal(before,after)
            scores[family]=dict(rmse=float(np.sqrt(np.mean((target-before)**2))),
                               mae=float(np.mean(abs(target-before))),max_prediction_difference=0.)
        answer[name]=scores
    source_train=datasets[0][1]
    for name,(x,y,units)in datasets:
        for held in np.unique(units):
            keep=units!=held
            anchor=harness.Model("regression",template.meta["paths"],[],x[keep],y[keep],hidden=24)
            anchor.fit(x[keep],y[keep],15)
            compare(f"{name}/{held}",anchor,x[keep],y[keep],x[~keep],y[~keep])
    kaist=supplementary.kaist_samples(template,source)
    compare("KAIST/1",template,source_train[0],source_train[1],*kaist)
    (OUT/"device-holdouts.json").write_text(json.dumps(answer,indent=2))



def real_replays(args):
    """Exercise normal V13 benchmark entry points with isolated version imports."""
    if any(seed not in (*range(20),*range(501,509),*range(601,609)) for seed in args.seeds):
        raise ValueError("Confirmation seeds are reserved for the root qualification")
    root=OUT/("real-host"if args.release_mode=="initial"else"sparse-host")
    logs=root/"logs"
    logs.mkdir(parents=True,exist_ok=True)
    jobs=[(version,protocol,seed,strength)for strength in args.strength
          for protocol in args.protocol for seed in args.seeds for version in("v12","v13")]
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",BASELINE_CPU_THREADS="1")
    def execute(spec):
        version,protocol,seed,strength=spec
        with (logs/f"{protocol}-{strength}-{version}-{seed}.log").open("w")as log:
            subprocess.run([sys.executable,"-B",str(HERE/"benchmark.py"),"B",version,str(seed),
                            "--setting",protocol,"--planning",strength,"--release-mode",args.release_mode,
                            "--review","measured"if protocol=="fresh"else"controlled",
                            "--output",str(root),"--profile"],
                           stdout=log,stderr=log,env=env,check=True)
    with ThreadPoolExecutor(args.workers)as pool:
        list(pool.map(execute,jobs))


def real_summary(args):
    root=OUT/("real-host"if args.release_mode=="initial"else"sparse-host")
    result={}
    for protocol in ("released","feedback","transfer","fresh"):
        for strength in ("half","full"):
            rows=[]
            for before in sorted(root.glob(f"{protocol}-{strength}-v12-B-*.json")):
                after=before.with_name(before.name.replace("-v12-","-v13-"))
                if not after.exists():
                    continue
                a,b=[json.loads(path.read_text())for path in(before,after)]
                assert a["terminal"]==b["terminal"]
                fields=("stage","stage_id","static","metrics","gains","stage_gain","deployed","head_family",
                        "expert_weight","train_ids","selection_ids","audit_ids","selected_round","plan_strength")
                assert all(all(left[field]==right[field]for field in fields)
                           for left,right in zip(a["rounds"],b["rounds"],strict=True))
                metrics=[rules.replay_scores("B",stream["rounds"])for stream in(a,b)]
                assert metrics[0]==metrics[1]
                item=metrics[0]
                item.update(terminal_rmse=a["terminal"]["primary"],terminal_mae=a["terminal"]["mae"])
                rows.append(item)
            if rows:
                fields=("stage_mean","stage_floor","recovery","spaced_recovery","retention","terminal_rmse","terminal_mae")
                result[protocol+"/"+strength]=dict(pairs=len(rows),rounds=20*len(rows),
                    max_metric_difference=0.,**{field:mean(row[field]for row in rows)for field in fields})
    (OUT/("real-host-checks.json"if args.release_mode=="initial"else"growing-checks.json")).write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


def fit_timing():
    runtime=load("bearing_v13_fit_timing",HERE/"bearing.py")
    model,x,y,_=arrays()
    harness.continue_mlp("B",1,model,x,y,"full")
    old_affinity=os.sched_getaffinity(0)
    os.sched_setaffinity(0,{min(old_affinity)})
    values=[[],[]]
    try:
        for module in(reference,runtime):
            module.fit_candidates(model,x,y,1)
        for repeat in range(20):
            for index in ((0,1)if repeat%2==0 else(1,0)):
                tick=time.process_time_ns()
                (reference,runtime)[index].fit_candidates(model,x,y,1)
                values[index].append((time.process_time_ns()-tick)/1.e6)
    finally:
        os.sched_setaffinity(0,old_affinity)
    report=dict(repetitions=20,training_rows=len(y),strength="full",
        fit_cpu_ms=[median(v)for v in values],paired_wins=sum(b<a for a,b in zip(*values)),
        observations_ms=values,comparison="Fixed parent model, same training rows, interleaved on one logical CPU")
    (OUT/"fit-timing.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("verify","run","case","summary","external","real","real-summary","fit-timing"))
    parser.add_argument("--mode",choices=ROUTES,nargs="+",default=ROUTES)
    parser.add_argument("--protocol",choices=(*PROTOCOLS,"released"),nargs="+",default=PROTOCOLS)
    parser.add_argument("--strength",choices=("half","full"),nargs="+",default=("half","full"))
    parser.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--release-mode",choices=("initial","growing"),default="initial")
    args=parser.parse_args()
    if args.action=="verify":verify()
    elif args.action=="external":external()
    elif args.action=="fit-timing":fit_timing()
    elif args.action=="summary":summary()
    elif args.action=="real-summary":real_summary(args)
    elif args.action=="real":real_replays(args)
    elif args.action=="case":
        assert all(len(v)==1 for v in(args.mode,args.protocol,args.strength,args.seeds))
        replay(args.mode[0],args.protocol[0],args.seeds[0],args.strength[0])
    else:
        jobs=[(mode,protocol,seed,strength)for strength in args.strength for protocol in args.protocol
              for seed in args.seeds for mode in args.mode]
        logs=OUT/"logs";logs.mkdir(exist_ok=True)
        env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",BASELINE_CPU_THREADS="1")
        def run(job):
            mode,protocol,seed,strength=job
            path=logs/f"{strength}-{mode}-{protocol}-{seed}.log"
            with path.open("w")as log:
                subprocess.run([sys.executable,"-B",__file__,"case","--mode",mode,"--protocol",protocol,
                                "--seeds",str(seed),"--strength",strength],env=env,stdout=log,stderr=log,check=True)
        with ThreadPoolExecutor(args.workers)as pool:list(pool.map(run,jobs))


if __name__=="__main__":
    main()
