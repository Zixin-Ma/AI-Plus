"""Paired development replays of the V14 gas and bearing proposals and exact paths."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import process_time_ns

import numpy as np

HERE = Path(__file__).resolve().parent
V12 = HERE.parent / "V12"
OUT = HERE.parent / "work" / "v14" / "ab"
sys.path.insert(0, str(V12))
import bearing
import benchmark
import contest_submission as harness
import gas
import objective_rules as scoring

MODES = ("anchored", "feedback", "transfer", "fresh")
DEVELOPMENT = set(range(20)) | set(range(501, 509)) | set(range(601, 609))
A_ROUTES = ("base", "production", "view-margin", "distance-support", "sparse-curvature")
B_ROUTES = ("base", "production", "boundary", "inside-boundary")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def current_modules():
    a = load_module("gas14_runtime", HERE / "gas.py")
    a.prototype = load_module("prototype14_runtime", HERE / "prototype.py")
    b = load_module("bearing14_runtime", HERE / "bearing.py")
    return a, b


def released(key, kind, model):
    with (benchmark.WORK / key / "public" / (kind+".jsonl")).open() as fp:
        return harness.projection((json.loads(row) for row in fp), model, key)[:2]


def times(a, b, loops=8, repeats=17):
    samples = [[], []]
    fns = a, b
    for _ in range(2):
        for fn in fns:
            fn()
    for repeat in range(repeats):
        for j in (repeat % 2, (repeat + 1) % 2):
            start = process_time_ns()
            for _ in range(loops):
                fns[j]()
            samples[j].append((process_time_ns()-start)/loops/1000)
    return dict(us=[median(values) for values in samples],
                win=sum(y<x for x,y in zip(*samples)),
                pairs=len(samples[0]))


def arrays_equal(a, b):
    assert a.keys() == b.keys()
    for key, old in a.items():
        np.testing.assert_array_equal(old, b[key], err_msg=key)


def verify():
    result = {}
    candidates = current_modules()
    for key, (before, after) in zip("AB", ((gas,candidates[0]),(bearing,candidates[1]))):
        model = harness.Model.load(benchmark.WORK / key / "checkpoint.npz")
        x, y = released(key, "train", model)
        z, _ = released(key, "validation", model)
        harness.continue_mlp(key, 1, model, x, y, "half")
        if key == "A":
            groups = [(f"sparse-{n}", np.concatenate([np.flatnonzero(y==c)[:n]
                                for c in range(len(model.meta["classes"]))]), 0.)
                      for n in (2,5,12,24,48)]
            groups += [("complete", np.arange(len(y)), 0.)]
        else:
            groups = [("complete",np.arange(len(y)),0.),("censored",np.arange(len(y)),.05),
                      ("unordered",np.arange(len(y))[::-1],0.)]
        for name, ids, shift in groups:
            train, labels = x[ids], y[ids]
            if shift:
                labels=labels+shift
            one = before.fit_candidates(model, train, labels, 1)
            two = after.fit_candidates(model, train, labels, 1)
            assert one.keys() == two.keys()
            for family, head in one.items():
                arrays_equal(head,two[family])
                stress = z[:64].copy()
                if key == "A":
                    stress[::2] *= 1e-8
                    stress[1::2] *= -1e4
                elif "energy_columns" in head:
                    cols = head["energy_columns"]
                    stress[::2,cols[0]] = head["energy_bounds"][0,0]
                    stress[::2,cols[1]] = head["energy_bounds"][1,1]
                    stress[1::2,cols[:2]] *= 1e9
                test = np.vstack((z,stress))
                old = before.predict(model,head,test)
                new = after.predict(model,two[family],test)
                np.testing.assert_array_equal(old,new,err_msg=f"{key}/{name}/{family}")
                for sample in (test[:1],test[-1:],test[:9],test[-8:]):
                    np.testing.assert_array_equal(before.predict(model,head,sample),
                                                  after.predict(model,two[family],sample))
                old_scalar = before.prepare_inference(model,head)
                new_scalar = after.prepare_inference(model,two[family])
                if old_scalar is not None:
                    np.testing.assert_array_equal([old_scalar(row)for row in test],
                                                  [new_scalar(row)for row in test])
                result[f"{key}/{name}/{family}"] = {"rows":len(test),"absolute_difference":0.}
                if name == "complete":
                    def old_batch():
                        return before.predict(model,head,z)
                    def new_batch():
                        return after.predict(model,two[family],z)
                    result[f"{key}/{name}/{family}"]["batch"]=times(old_batch,new_batch)
            if name=="complete":
                result[f"{key}/{name}/fit"] = times(
                    lambda:before.fit_candidates(model,train,labels,1),
                    lambda:after.fit_candidates(model,train,labels,1),loops=1,repeats=15)
        if key == "A":
            legacy = before.fit_legacy(model,x,y,1)
            tail = before.fit_candidates(model,x,y,1)["tail"]
            del tail["consensus_shrink"]
            for name, state in (("legacy",legacy),("legacy-tail",tail),("mlp-only",{"mlp_only":np.asarray(1)})):
                np.testing.assert_array_equal(before.predict(model,state,z),after.predict(model,state,z))
                result[f"A/{name}"]={"rows":len(z),"absolute_difference":0.}
            lab = np.concatenate([np.flatnonzero(y==c)[:12] for c in range(len(model.meta["classes"]))])
            tail=before.fit_candidates(model,x[lab],y[lab],1)["tail"]
            result["A/sparse-tail-batch-time"]=times(
                lambda:before.predict(model,tail,z),lambda:after.predict(model,tail,z))
        else:
            for version in ("V5","V8","V9"):
                path=HERE.parent/version/"bearing.py"
                archive=load_module("bearing_legacy_"+version,path).fit(model,x,y,1)
                np.testing.assert_array_equal(before.predict(model,archive,z),after.predict(model,archive,z))
                old_scalar=before.prepare_inference(model,archive)
                new_scalar=after.prepare_inference(model,archive)
                if old_scalar is not None:
                    np.testing.assert_array_equal([old_scalar(row)for row in z],[new_scalar(row)for row in z])
                result[f"B/legacy/{version}"]={"rows":len(z),"absolute_difference":0.}
    result["sha256"]={file:sha256((HERE/file).read_bytes()).hexdigest()
                      for file in ("gas.py","prototype.py","bearing.py")}
    write("parity.json",result)


def write(name, value):
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT/name).write_text(json.dumps(value,indent=2),encoding="utf-8")


def run_case(task, route, mode, seed):
    if seed not in DEVELOPMENT:
        raise ValueError("This study only accepts already released development splits.")
    a,b=current_modules()
    if task=="A" and route=="production":
        sys.modules["gas"]=a
        sys.modules["prototype"]=a.prototype
    if task=="B" and route=="production":
        sys.modules["bearing"]=b
    if task=="A" and route not in ("base","production"):
        install_gas(a,route)
        sys.modules["gas"]=a
        sys.modules["prototype"]=a.prototype
    if task=="B" and route not in ("base","production"):
        install_bearing(b,route)
        sys.modules["bearing"]=b
    benchmark.OUT=OUT/"streams"/task/route
    benchmark.run(task,"v12",seed,mode,review="measured" if mode=="fresh" else "controlled")


def jobs_for(task, routes, modes, seeds, workers):
    logs=OUT/"logs"
    logs.mkdir(parents=True,exist_ok=True)
    if not set(seeds)<=DEVELOPMENT:
        raise ValueError("This study only accepts already released development splits.")
    jobs=[(route,mode,seed) for route in routes for mode in modes for seed in seeds]
    def one(job):
        route,mode,seed=job
        with (logs/f"{task}-{route}-{mode}-{seed}.log").open("w")as fp:
            subprocess.run([sys.executable,"-B",__file__,"case","--task",task,"--routes",route,
                            "--modes",mode,"--seeds",str(seed)],stdout=fp,stderr=fp,check=True,
                           env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
                                    MKL_NUM_THREADS="1",BASELINE_CPU_THREADS="1"))
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one,jobs))


def tail_calibration(geom, head, features, raw, amplitude, y, route):
    if route == "distance-support":
        curve = geom.curve_distance(features, amplitude, head, extrapolate=True)
        raw_dist = geom.raw_distance(raw,head["log_center"],head["log_scale"],head["log_means"],head["log_axes"])
        labels = np.arange(len(np.asarray(head["curve_coeff"])))
        head["curve_support"] = np.asarray([np.quantile(curve[y==c,c],.9) for c in labels])
        head["raw_support"] = np.asarray([np.quantile(raw_dist[y==c,c],.9) for c in labels])
    if route == "sparse-curvature":
        q=np.clip((amplitude-head["amp_center"])/head["amp_scale"],-3.,3.)
        coeff=head["curve_coeff"].copy()
        for c in range(len(coeff)):
            group=q[y==c]
            if len(group)>=48:
                continue
            spread=np.ptp(np.quantile(group,[.1,.9]))
            reliability=min(1.,len(group)/35.)*min(1.,spread/.85)
            shift=(1.-reliability)*coeff[c,2]
            coeff[c,0]+=np.mean(group**2)*shift
            coeff[c,2]-=shift
        head["curve_coeff"]=coeff
    return head


def tail_prediction(geom, head, base, features, raw, amplitude, route):
    raw_dist=geom.raw_distance(raw,head["log_center"],head["log_scale"],head["log_means"],head["log_axes"])
    shrink=float(head.get("backbone_shrink",0.))
    centered=base-base.mean(1,keepdims=True)
    result=base-shrink*centered+geom.robust_score(features,raw,amplitude,head,raw_d=raw_dist)
    if route not in ("view-margin","distance-support"):
        return result+gas.consensus_correction(base,result-base,-raw_dist,float(head.get("consensus_shrink",.4)))
    sensor=result-base
    winner=sensor.argmax(1)
    agreed=(winner==raw_dist.argmin(1)) & (winner!=base.argmax(1))
    order=np.partition(sensor,-2,axis=1)
    influence=np.clip((order[:,-1]-order[:,-2])/3.,0.,1.) * agreed
    if route=="view-margin":
        raw_log=-3.*np.log1p(raw_dist)
        top=np.partition(raw_log,-2,axis=1)
        influence*=np.sqrt(np.clip((top[:,-1]-top[:,-2])/.36,0.,1.))
    else:
        rows=np.arange(len(winner))
        curve=geom.curve_distance(features,amplitude,head,extrapolate=True)[rows,winner]
        raw=raw_dist[rows,winner]
        excess=np.maximum(curve/np.maximum(head["curve_support"][winner],1e-8),
                          raw/np.maximum(head["raw_support"][winner],1e-8))
        influence*=np.minimum(1.,1.5/np.maximum(excess,1e-8))
    return result-float(head.get("consensus_shrink",.4))*influence[:,None]*centered


def install_gas(module, route):
    original_fit=module.fit_candidates
    original_predict=module.predict
    def fit(model,x,y,index):
        heads=original_fit(model,x,y,index)
        tail=heads.get("tail")
        if tail is not None:
            features,raw,amplitude=module.curve_inputs(x)
            tail_calibration(module.prototype,tail,features,raw,amplitude,y,route)
        return heads
    def predict(model,head,x):
        if "amplitude_bounds" not in head:
            return original_predict(model,head,x)
        features,raw,amplitude=module.curve_inputs(x)
        base=np.log(np.maximum(model.predict(x),1e-12))
        return tail_prediction(module.prototype,head,base,features,raw,amplitude,route)
    module.fit_candidates=fit
    module.predict=predict


def support_blend(module, predict, model, state, x, route):
    low,high=np.log(np.maximum(state["energy_bounds"],1e-12))
    measured=np.log(np.maximum(x[:,state["energy_columns"]],1e-12))
    scaled=np.abs((measured-(low+high)*.5)/np.maximum((high-low)*.5,.1))
    # The second most extreme channel controls the original switch at two channel violations.
    score=np.partition(scaled,-2,axis=1)[:,-2]
    lower,upper=(.94,1.06) if route=="boundary" else (.85,1.)
    amount=1.-np.clip((score-lower)/(upper-lower),0.,1.)
    body={k:v for k,v in state.items() if k not in ("energy_columns","energy_bounds","support_blend")}
    fallback={k:v for k,v in module._source_parameters(body).items()
              if k not in ("cohort_calibration","cohort_complete")}
    tail=predict(model,fallback,x)
    useful=amount>0.
    if useful.any():
        expert=predict(model,body,x[useful])
        proportion=amount[useful]
        tail[useful]=proportion*expert+(1.-proportion)*tail[useful]
    return tail


def install_bearing(module, route):
    original_fit=module.fit_candidates
    original_predict=module.predict
    def fit(model,x,y,index):
        heads=original_fit(model,x,y,index)
        expert=heads.get("conditional")
        if expert is not None and "energy_columns" in expert:
            heads["boundary"]={**expert,"support_blend":np.asarray(1 if route=="boundary" else 2)}
        return heads
    def predict(model,head,x,**kwargs):
        if "support_blend" not in head:
            return original_predict(model,head,x,**kwargs)
        return support_blend(module,original_predict,model,head,x,route)
    module.fit_candidates=fit
    module.predict=predict


def gas_supplement(routes):
    a,_=current_modules()
    geom=a.prototype
    source=load_module("dates14",HERE.parent/"V4"/"gas_v4_study.py")
    x,f,rel,raw,q,shape,classes,y,days=source.instrument()
    tests={f"date-{day}":((x,f,raw,q,classes,y),days<day,(days>=day)&(days<day+3))
           for day in range(9,34,3)}
    for day in range(9,34,3):
        picked=np.zeros(len(y),dtype=bool)
        for c in range(len(classes)):
            ids=np.flatnonzero((days<day)&(y==c))
            if len(ids):
                picked[ids[np.linspace(0,len(ids)-1,min(16,len(ids)),dtype=int)]]=True
        tests[f"sparse-date-{day}"]=((x,f,raw,q,classes,y),picked,(days>=day)&(days<day+3))
    with np.load(HERE.parent/"work/v9/gas/dsps-features.npz",allow_pickle=False) as cache:
        sx,sf,sr,sq,sc,sy=(cache[k] for k in ("x","f","raw","q","classes","y"))
    index=np.arange(len(sy))
    rep,ppm=index//6%10,20*(index%6+1)
    tests["dsps-new-repetition"]=((sx,sf,sr,sq,sc,sy),rep<6,rep>=6)
    tests["dsps-high-concentration"]=((sx,sf,sr,sq,sc,sy),(ppm<=80)&(rep<8),ppm>=100)
    results={}
    for name,((features,kinetics,raw,amp,classes,y),train,test) in tests.items():
        model=harness.Model("classification",list(map(str,range(features.shape[1]))),
                            list(classes),features[train],y[train])
        model.fit(features[train],y[train],20)
        model.meta["learning_rate"]=.001
        model.fit(features[train],y[train],1)
        state=geom.fit_curve(kinetics[train],raw[train],amp[train],y[train],len(classes))
        q=np.clip((amp[train]-state["amp_center"])/state["amp_scale"],-3.,3.)
        state["amplitude_bounds"]=np.stack([np.quantile(q[y[train]==c],[.05,.95])
                                           for c in range(len(classes))])
        state.update(agreement_fraction=np.asarray(.3),consensus_shrink=np.asarray(.4),
                     backbone_shrink=np.asarray(.5*np.clip(4./np.sqrt(np.bincount(y[train]).min())-1.,0.,1.)))
        m=np.log(np.maximum(model.predict(features[test]),1e-12))
        results[name]={}
        for route in routes:
            head=tail_calibration(geom,state.copy(),kinetics[train],raw[train],amp[train],y[train],route)
            out=tail_prediction(geom,head,m,kinetics[test],raw[test],amp[test],route)
            results[name][route]=dict(macro_f1=float(harness.metric("A",y[test],out)),
                                      n_train=int(train.sum()),n_audit=int(test.sum()))
    write("A-supplement.json",results)


def bearing_supplement(routes):
    import copy
    _,b=current_modules()
    fixtures=load_module("bearing14_source",HERE.parent/"V3"/"bearing_v3_study.py")
    fixtures.OUT=OUT
    external=load_module("bearing14_external",HERE.parent/"V4"/"bearing_v4_study.py")
    external.OUT=OUT
    template=harness.Model.load(fixtures.loader.DATA/"checkpoint.npz")
    source=fixtures.loader.load("train",template)
    femto=fixtures.external(template)
    kaist=external.kaist_samples(template,fixtures)
    result={}
    def one(name, anchor, x,y, tx,ty):
        model=copy.deepcopy(anchor)
        harness.continue_mlp("B",1,model,x,y,"half")
        base=b.fit_candidates(model,x,y,1)
        incumbent=base.get("conditional",base["bearing"])
        baseline=b.predict(model,incumbent,tx)
        result[name]={}
        for route in routes:
            available=route in ("boundary","inside-boundary") and "conditional" in base and "energy_columns" in incumbent
            pred=support_blend(b,b.predict,model,incumbent,tx,route) if available else baseline
            error=pred-ty
            result[name][route]=dict(rmse=float(np.sqrt(np.mean(error**2))),mae=float(np.mean(abs(error))),
                                     segment_min=-max(float(np.sqrt(np.mean(z*z))) for z in np.array_split(error,4) if len(z)),
                                     offered=available,n=len(ty))
    for name,(x,y,unit) in (("XJTU",source),("FEMTO",femto)):
        for keep_out in np.unique(unit):
            train=unit!=keep_out
            anchor=harness.Model("regression",template.meta["paths"],[],x[train],y[train],hidden=24)
            anchor.fit(x[train],y[train],15)
            one(f"{name}/{keep_out}",anchor,x[train],y[train],x[~train],y[~train])
    one("KAIST/1",template,source[0],source[1],*kaist)
    write("B-supplement.json",result)


def summarize(task,routes,modes,seeds):
    output={}
    for mode in modes:
        cases={}
        for route in routes:
            stream=[]
            for seed in seeds:
                prefix="fresh-measured" if mode=="fresh" else mode
                data=json.loads((OUT/"streams"/task/route/f"{prefix}-v12-{task}-{seed}.json").read_text())
                s=scoring.replay_scores(task,data["rounds"])
                s["terminal"]=data["terminal"]["primary"]
                s["cpu"]=sum(z["cpu"] for z in data["rounds"])
                stream.append((s,data))
            cases[route]=stream
        if "base" in cases:
            for variant in cases:
                for (a,va),(b,vb) in zip(cases["base"],cases[variant],strict=True):
                    for r1,r2 in zip(va["rounds"],vb["rounds"],strict=True):
                        for key in ("train_ids","selection_ids","audit_ids","stage_id"):
                            assert r1[key]==r2[key],(task,mode,variant,key)
                    assert va["terminal"]["audit_ids"]==vb["terminal"]["audit_ids"]
                    if variant=="production":
                        assert a["endpoints"]==b["endpoints"] and va["terminal"]==vb["terminal"]
                        assert all(r1["deployed"]==r2["deployed"] and r1["head_family"]==r2["head_family"]
                                   for r1,r2 in zip(va["rounds"],vb["rounds"],strict=True))
        def summary(case):
            return {k:float(np.mean([z[k]for z,_ in case]))
                    for k in ("stage_mean","stage_floor","recovery","retention","terminal","cpu")}
        output[mode]={route:summary(case)for route,case in cases.items()}
    name = "-expanded-parity.json" if len(seeds) > 4 else "-stream-summary.json"
    write(task+name,output)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("parity","case","run","summary","external"))
    parser.add_argument("--task",choices=("A","B"),default="A")
    parser.add_argument("--routes",nargs="+")
    parser.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    parser.add_argument("--seeds",nargs="+",type=int,default=[0,5,13,16])
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    routes=args.routes or (A_ROUTES if args.task=="A" else B_ROUTES)
    if not set(routes)<=set(A_ROUTES if args.task=="A" else B_ROUTES):
        parser.error("Wrong route for the selected task.")
    if args.action=="parity":
        verify()
    elif args.action=="case":
        assert len(routes)==len(args.modes)==len(args.seeds)==1
        run_case(args.task,routes[0],args.modes[0],args.seeds[0])
    elif args.action=="run":
        jobs_for(args.task,routes,args.modes,args.seeds,args.workers)
    elif args.action=="summary":
        summarize(args.task,routes,args.modes,args.seeds)
    else:
        (gas_supplement if args.task=="A" else bearing_supplement)(routes)


if __name__=="__main__":
    main()
