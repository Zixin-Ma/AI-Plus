"""A-task ablations on released public rows, public dates and public replay seeds."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "work/v13/gas"
sys.path.insert(0, str(HERE.parent/"V12"))
import contest_submission as harness
import gas as reference
import prototype as geometry
import benchmark as replay


def load_module(filename, name):
    spec = importlib.util.spec_from_file_location(name, filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


common = load_module(HERE.parent/"V9/gas_study.py", "public_gas_windows")
rules = load_module(HERE/"objective_rules.py", "gas_stage_rules")
original_fit = reference.fit_candidates
original_predict = reference.predict
original_geometry = geometry.fit
original_scores = geometry.scores


def kernel_values(x,centers,norm,mixture=None):
    if mixture is None:
        return geometry._kernel(x,centers,norm)
    squared=np.maximum(0.,np.mean(x*x,axis=1)[:,None]+norm-(2./x.shape[1])*(x@centers.T))
    return np.mean([np.exp(-.65*float(factor)*squared)for factor in mixture],axis=0)


def radial_scores(features, raw, head):
    result,subspace=original_scores(features,raw,head)
    if "kernel_mixture" in head:
        x=geometry._normalize(features,head["kernel_center"],head["kernel_scale"])
        value=kernel_values(x,head["kernel_landmarks"],head["kernel_norm"],head["kernel_mixture"])
        return 20*value@head["kernel_coef"],subspace
    if "kernel_radius" not in head:
        return result,subspace
    x=geometry._normalize(features,head["kernel_center"],head["kernel_scale"])
    fraction=float(head["kernel_radius"])
    x=x/((1-fraction)+fraction*np.maximum(.1,np.sqrt(np.mean(x*x,axis=1,keepdims=True))))
    return 20*geometry._kernel(x,head["kernel_landmarks"],head["kernel_norm"])@head["kernel_coef"],subspace


geometry.scores = radial_scores
ROUTES = ('conditional-light', 'conditional', 'conditional-strong', 'conditional-only', 'huber-light', 'huber', 'ridge-double', 'ridge-half', 'matched-mix', 'conditional-20', 'conditional-30', 'conditional-50', 'conditional-60', 'multi-mild', 'multi', 'multi-wide', 'conditional-adaptive', 'conditional-adaptive-light', 'physical-light', 'physical', 'physical-strong')
SPARSE = ("trim-support", "expand-support", "light-shrink", "view-agreement", "steady-support")


def sparse_tail(head, y, route):
    smallest = np.bincount(y).min()
    if smallest >= 24:
        return
    bounds = head["amplitude_bounds"]
    factor = {"trim-support": .75, "expand-support": 1.25}.get(route, 1.)
    if factor != 1.:
        center = bounds.mean(1,keepdims=True)
        head["amplitude_bounds"] = np.clip(center+factor*(bounds-center),-3.,3.)
    if route == "light-shrink" and "backbone_shrink" in head:
        head["backbone_shrink"] *= .65
    if route in {"view-agreement", "steady-support"}:
        head["agreement_fraction"] = np.asarray(.50 if route == "view-agreement" else .12,dtype=np.float32)


def recalibrate_kernel(features, amplitude, y, head, route):
    """Keep the deployed kernel fixed while testing class-conditional temporal robustness."""
    if route.startswith("physical"):
        return
    count=head["kernel_coef"].shape[1]
    centers=head["kernel_landmarks"].astype(np.float64)
    normalized=geometry._normalize(features,head["kernel_center"],head["kernel_scale"])
    mixture={"multi-mild":(.75,1.25),"multi":(.5,1.5),"multi-wide":(.25,1.75)}.get(route)
    if mixture is not None:
        head["kernel_mixture"]=np.asarray(mixture,dtype=np.float32)
    kernel=kernel_values(normalized,centers,head["kernel_norm"],mixture)
    target=np.eye(count)[y]
    mass=(1./np.maximum(1.,np.bincount(y,minlength=count)[y]/40.))**.35
    ridge={"ridge-double":2.,"ridge-half":.5}.get(route,1.)
    regularizer=.001*ridge*len(y)*kernel_values(centers,centers,head["kernel_norm"],mixture)
    regularizer+=.0001*np.eye(len(centers))
    for cls in range(count):
        ids=np.flatnonzero(y==cls)
        center=kernel[ids].mean(0)
        if route!="conditional-only":
            for block in np.array_split(ids,min(6,max(1,len(ids)//4))):
                delta=kernel[block].mean(0)-center
                regularizer+=.25*len(block)*mass[block[0]]*np.outer(delta,delta)
        if route.startswith("conditional") and len(ids)>=16:
            temporal=np.arange(len(ids))/len(ids)
            cuts=np.unique(np.quantile(amplitude[ids],[.25,.5,.75]))
            bins=np.searchsorted(cuts,amplitude[ids])
            strength={"conditional-light":.10,"conditional":.40,
                      "conditional-20":.20,"conditional-30":.30,"conditional-50":.50,"conditional-60":.60,
                      "conditional-strong":.80,"conditional-only":.40,"conditional-adaptive":.80,"conditional-adaptive-light":.40}[route]
            for cell in np.unique(bins):
                left=ids[(bins==cell)&(temporal<.5)]
                right=ids[(bins==cell)&(temporal>=.5)]
                if min(len(left),len(right))<3:
                    continue
                delta=kernel[left].mean(0)-kernel[right].mean(0)
                support=2.*len(left)*len(right)/(len(left)+len(right))
                reliability=1.
                if "adaptive" in route:
                    noise=(kernel[left].var(0)/len(left)+kernel[right].var(0)/len(right)).sum()
                    reliability=max(0.,1.-noise/max(float(delta@delta),1.e-12))
                regularizer+=strength*reliability*support*mass[ids[0]]*np.outer(delta,delta)
    gram=(kernel.T*mass)@kernel
    rhs=(kernel.T*mass)@target
    if route=="matched-mix":
        for cls in range(count):
            ids=np.flatnonzero(y==cls)
            if len(ids)<12:
                continue
            left,right=np.array_split(ids,2)
            nearest=np.argmin(abs(amplitude[left,None]-amplitude[right]),axis=1)
            paired=right[nearest]
            mid=.5*(normalized[left]+normalized[paired])
            design=geometry._kernel(mid,centers,head["kernel_norm"])
            weight=.20*mass[left]
            gram+=(design.T*weight)@design
            rhs+=(design.T*weight)@target[left]
    coefficient=np.linalg.solve(gram+regularizer,rhs)
    if route.startswith("huber"):
        strength=.35 if route=="huber-light"else.70
        for _ in range(3):
            error=np.mean((kernel@coefficient-target)**2,axis=1)
            weight=np.ones(len(y))
            for cls in range(count):
                ids=np.flatnonzero(y==cls)
                scale=max(float(np.median(error[ids])),.01)
                local=np.clip(1./np.sqrt(np.maximum(1.,error[ids]/scale)),.25,1.)
                local=(1-strength)+strength*local
                weight[ids]=local/local.mean()
            transpose=kernel.T*(mass*weight)
            coefficient=np.linalg.solve(transpose@kernel+regularizer,transpose@target)
    head["kernel_coef"]=coefficient.astype(np.float32)

def physical_correction(route,kernel,raw,physical):
    fraction={"physical-light":.25,"physical":.50,"physical-strong":.80}[route]
    a=kernel.argmax(1)
    agree=(a==raw.argmax(1))&(a!=physical.argmax(1))
    kernel_gap=np.partition(kernel,-2,axis=1)[:,-1]-np.partition(kernel,-2,axis=1)[:,-2]
    raw_gap=np.partition(raw,-2,axis=1)[:,-1]-np.partition(raw,-2,axis=1)[:,-2]
    confidence=np.minimum(np.clip(kernel_gap/2.,0.,1.),np.clip(raw_gap,0.,1.))
    return -fraction*(agree*confidence)[:,None]*physical


def damped_views(curve, raw, power=.5):
    """Discount the correction if the two sensor summaries disagree on their leading gas."""
    a = curve - curve.max(axis=1, keepdims=True)
    b = raw - raw.max(axis=1, keepdims=True)
    # Scale by lower probability margin of the two sensors, with bounded conflict.
    a_gap = -np.partition(a, -2, axis=1)[:, -2]
    b_gap = -np.partition(b, -2, axis=1)[:, -2]
    disagree = a.argmax(axis=1) != b.argmax(axis=1)
    confidence = np.minimum(a_gap, 3.*b_gap)
    return np.where(disagree, 1. - power/(1. + confidence), 1.)[:, None]


def adjust_backbone(route, base, sensor, raw):
    amount={"support-tail":.4,"support-sparse":.4,"support-mild":.20,"support":.40,"support-strong":.65}[route]
    lead=sensor.argmax(1)
    agreement=(lead==raw.argmax(1)) & (lead!=base.argmax(1))
    centered=sensor-sensor.max(1,keepdims=True)
    margin=-np.partition(centered,-2,axis=1)[:,-2]
    fraction=amount*agreement*np.clip(margin/3.,0.,1.)
    return -fraction[:,None]*(base-base.mean(1,keepdims=True))


def adjustment(route, head, absolute, raw, amplitude, baseline):
    if route not in {"damped", "damp-strong", "dose+damped"} or "sensor_evidence_cap" not in head:
        return baseline
    if "experimental_dampen" not in head:
        return baseline
    _, subspace = geometry.scores(absolute, raw, head)
    curve = geometry.curve_log_score(geometry.curve_distance(absolute, amplitude, head))
    sensory = curve + .5*subspace
    correction = np.clip(sensory-sensory.max(1,keepdims=True),-float(head["sensor_evidence_cap"]),0.)
    return baseline + correction*(damped_views(curve,.5*subspace,.8 if route=="damp-strong" else .45)-1.)


def install(route):
    if route == "v5":
        return common.v5
    if route == "v10":
        return SimpleNamespace(fit_candidates=original_fit, predict=original_predict,
                               prepare_inference=reference.prepare_inference)
    def fit(model, x, y, index):
        heads = original_fit(model,x,y,index)
        if "tail" in heads and route in SPARSE:
            sparse_tail(heads["tail"],y,route)
        if "independent" not in heads:
            return heads
        head = heads["independent"]
        if route.startswith("support"):
            selected=heads.values()
            if route=="support-tail":
                selected=(heads["tail"],)
            elif route=="support-sparse" and np.bincount(y).min()>=24:
                selected=()
            for state in selected:
                state["support_temper"]=np.asarray({"support-tail":.4,"support-sparse":.4,"support-mild":.20,"support":.40,"support-strong":.65}[route])
        if route in ROUTES:
            recalibrate_kernel(reference.signatures(x)[0],reference._response_amplitude(x),y,head,route)
        if route.startswith("physical"):
            head["physical_temper"]=np.asarray(1)
        if route in {"damped", "damp-strong", "dose+damped"}:
            head["experimental_dampen"] = np.asarray(1)
        return heads

    def predict(model, head, x):
        baseline = original_predict(model,head,x)
        if "physical_temper" in head:
            f=reference.signatures(x)[0]
            raw=np.log(np.maximum(abs(x),.02))
            kernel,subspace=geometry.scores(f,raw,head)
            physical=geometry.physical_score(x,head)
            return baseline+physical_correction(route,kernel,subspace,physical)
        if "experimental_dampen" in head:
            return adjustment(route,head,*reference.curve_inputs(x),baseline)
        if "support_temper" in head:
            b=np.log(np.maximum(model.predict(x),1e-12))
            f,raw,q=reference.curve_inputs(x)
            pre="log_"if "amplitude_bounds"in head else "sub_"
            raw_d=geometry.raw_distance(raw,head[pre+"center"],head[pre+"scale"],head[pre+"means"],head[pre+"axes"])
            return baseline+adjust_backbone(route,b,baseline-b,-raw_d)
        return baseline

    return SimpleNamespace(fit_candidates=fit,predict=predict,prepare_inference=lambda model,head:None)


def audit_external(route, scenario):
    # Map to each device's native physically meaningful feature representation.
    cmp = load_module(HERE.parent/"V5/gas_v5_study.py","cross_device_windows")
    if route == "v5":
        native = load_module(HERE.parent/"V10/gas_study.py","gas_calibration_native")
        geom = common.v5.prototype if route=="v5" else geometry
        return native.external(route,SimpleNamespace(prototype=geom),scenario)

    def predict(args, train, test, unused):
        x, f, relative, raw, q, shape, classes, y, dates = args
        n = len(classes)
        if scenario.startswith("limited"):
            cap = int(scenario[len("limited"):])
            kept = np.zeros(len(y),dtype=bool)
            for c in range(n):
                ids = np.flatnonzero(train & (y==c))
                ids = ids[np.argsort(dates[ids],kind="stable")]
                kept[ids[np.linspace(0,len(ids)-1,min(cap,len(ids)),dtype=int)]] = True
            train = kept
        m = harness.Model("classification",list(map(str,range(x.shape[1]))),list(classes),x[train],y[train])
        m.fit(x[train],y[train],20)
        m.meta["learning_rate"] = .001
        m.fit(x[train],y[train],1)
        state = original_geometry(f[train],raw[train],y[train],n)
        for prefix, matrix, rank, blend in [("absolute_",f,48,0.),("relative_",relative,24,.8)]:
            state.update({prefix+k:v for k,v in reference._discriminant(matrix[train],y[train],n,rank,blend,.005).items()})
        b,a,r = reference.components(m,state,x[test],(f[test],relative[test]))
        curve = geometry.fit_curve(f[train],raw[train],q[train],y[train],n,state)
        phys = geometry.fit_physical(shape[train],y[train],n)
        measured = geometry.invariant_features(shape[test],phys["phys_loc"],phys["phys_scale"])
        scaled = geometry._normalize(measured,phys["phys_mid"],phys["phys_std"])
        distances = (scaled*scaled).mean(1)[:,None]+phys["phys_norm"]-2*(scaled@phys["phys_nodes"].T)/scaled.shape[1]
        physical_vote = geometry.physical_vote(np.exp(-.85*np.maximum(0.,distances)/phys["phys_width"])@phys["phys_coef"])
        k,s = geometry.scores(f[test],raw[test],state)
        state.update(curve)
        state["sensor_evidence_cap"] = np.asarray(4.)
        base = b + .4*(a+r) + .5*(k+s) + physical_vote
        curve_score = geometry.curve_log_score(geometry.curve_distance(f[test],q[test],state))
        extra = curve_score + .5*s
        independent = base + np.clip(extra-extra.max(1,keepdims=True),-4.,0.)
        amount = np.clip((q[train]-curve["amp_center"])/curve["amp_scale"],-3,3)
        curve["amplitude_bounds"] = np.stack([np.quantile(amount[y[train]==c],[.05,.95]) for c in range(n)])
        curve["agreement_fraction"] = np.asarray(.3)
        smallest = np.bincount(y[train],minlength=n).min()
        shrink = .5*np.clip(4./np.sqrt(smallest)-1.,0.,1.)
        tail = b - shrink*(b-b.mean(1,keepdims=True)) + geometry.robust_score(f[test],raw[test],q[test],curve)
        raw_distance=geometry.raw_distance(raw[test],curve["log_center"],curve["log_scale"],
                                           curve["log_means"],curve["log_axes"])
        tail=tail+reference.consensus_correction(b,tail-b,-raw_distance,.4)
        new_tail = tail
        if route in SPARSE:
            if shrink > 0.:
                curve["backbone_shrink"] = np.asarray(shrink)
            sparse_tail(curve,y[train],route)
            s = float(curve.get("backbone_shrink",0.))
            new_tail = b - s*(b-b.mean(1,keepdims=True)) + geometry.robust_score(f[test],raw[test],q[test],curve)
        candidate = independent
        if route.startswith("physical"):
            candidate+=physical_correction(route,k,s,physical_vote)
        if route.startswith("support"):
            if route!="support-tail" and (route!="support-sparse" or np.bincount(y[train]).min()<24):
                candidate=independent+adjust_backbone(route,b,independent-b,.5*s)
            if route!="support-sparse" or np.bincount(y[train]).min()<24:
                new_tail=tail+adjust_backbone(route,b,tail-b,.5*s)
        # External devices have different sample cadence and gas counts. Test the
        # mechanism at available native scale and retain the same class-holdout split.
        if route in ROUTES:
            recalibrate_kernel(f[train],q[train],y[train],state,route)
            new,_ = geometry.scores(f[test],raw[test],state)
            candidate = candidate+.5*(new-k)
        if route in {"damped", "damp-strong", "dose+damped"}:
            state["experimental_dampen"] = np.asarray(1)
            candidate = adjustment(route,state,f[test],raw[test],q[test],candidate)
        return {"v4_tail":tail,"v4_independent":independent,"v5_tail":new_tail,"v5_independent":candidate}

    cmp.native = predict
    if scenario == "year":
        return cmp.forward(route)
    if scenario in {"calendar","limited16"}:
        reader = load_module(HERE.parent/"V4/gas_v4_study.py","gas_real_dates")
        args = reader.instrument()
        days = args[-1]
        return {str(c):cmp.compare(args,days<c-3,(days>=c-3)&(days<c),days<c,
                                   (days>=c)&(days<c+3),True,route) for c in range(9,34,3)}
    if scenario == "dsps":
        with np.load(HERE.parent/"work/v9/gas/dsps-features.npz",allow_pickle=False) as data:
            x,f,r,v,q,classes,y = [data[k] for k in ("x","f","relative","raw","q","classes","y")]
        index = np.arange(len(y))
        rep, ppm = index//6%10, 20*(index%6+1)
        pair = x.reshape(len(y),2,-1)
        shape = np.stack((pair[:,1],pair[:,0]/np.maximum(abs(pair[:,1]),1e-6)),axis=2)
        args = x,f,r,v,q,shape,classes,y,rep
        return {"repetitions":cmp.compare(args,rep<4,(rep>=4)&(rep<6),rep<6,rep>=6,False,route),
                "concentration":cmp.compare(args,(ppm<=80)&(rep<6),(ppm<=80)&(rep>=6)&(rep<8),
                                            (ppm<=80)&(rep<8),(ppm>=100)&(rep>=8),False,route)}
    raise ValueError(scenario)


def load_production():
    prior = sys.modules["prototype"]
    try:
        sys.modules["prototype"] = load_module(HERE/"prototype.py","gas_v11_geometry")
        return load_module(HERE/"gas.py","gas_v11_production")
    finally:
        sys.modules["prototype"] = prior


def check_hot(head):
    from hashlib import sha256
    from time import process_time_ns
    root = replay.WORK/"A"
    model = harness.Model.load(root/"checkpoint.npz")
    def data(name):
        with (root/"public"/f"{name}.jsonl").open() as stream:
            rows = [json.loads(line) for line in stream]
        return harness.projection(rows,model,"A")[:2]
    x,y = data("train")
    validation,_ = data("validation")
    check = np.vstack((validation,np.zeros(128),validation[:4]*120.,validation[4:8]*.001,-validation[8:12]))
    cpus = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{cpus[-2] if len(cpus)>1 else cpus[0]})
    results = {}
    for count in (2,5,6,15,23,24,None):
        ids = np.arange(len(y)) if count is None else np.concatenate([
            np.flatnonzero(y==c)[:count] for c in range(len(model.meta["classes"]))])
        for old,old_fit in ((reference,original_fit),(common.v5,common.v5.fit_candidates)):
            legacy = old_fit(model,x[ids],y[ids],1)
            current = head.fit_candidates(model,x[ids],y[ids],1)
            for family,state in legacy.items():
                if old is reference:
                    assert state.keys() <= current[family].keys()
                    for k in state:
                        np.testing.assert_array_equal(state[k],current[family][k])
                s1 = old.prepare_inference(model,state)
                s2 = head.prepare_inference(model,state)
                if s1 is None:
                    assert s2 is None
                    continue
                expected = old.predict(model,state,check)
                one = np.stack([s2(row) for row in check])
                previous = np.stack([s1(row) for row in check])
                np.testing.assert_allclose(one,expected,atol=1e-9,rtol=1e-9)
                np.testing.assert_array_equal(one.argmax(1),previous.argmax(1))
                current_hot = head.prepare_inference(model,current[family])
                current_batch = head.predict(model,current[family],check)
                current_one = np.stack([current_hot(row) for row in check])
                np.testing.assert_allclose(current_one,current_batch,atol=1e-8,rtol=1e-9)
                np.testing.assert_array_equal(current_one.argmax(1),current_batch.argmax(1))
                info = {"check_rows":len(check),"max_abs_delta":float(np.max(abs(one-previous))),
                        "new_batch_scalar_delta":float(np.max(abs(current_one-current_batch)))}
                if count is None and old is reference:
                    s2 = current_hot
                if count is None and old is reference:
                    times = [[],[]]
                    for repeat in range(20):
                        for j in ((repeat%2),((repeat+1)%2)):
                            fn = (s1,s2)[j]
                            start = process_time_ns()
                            for row in validation[:200]:
                                fn(row)
                            times[j].append((process_time_ns()-start)/200_000.)
                    info.update(cpu_us=[float(np.median(t)) for t in times],
                                paired_cpu_us_delta=float(np.median(np.subtract(times[1],times[0]))),
                                paired_win_count=int(np.count_nonzero(np.less(times[1],times[0]))))
                results[f"{'v10' if old is reference else 'v5'}-{count}-{family}"] = info
    return {"checks":results,"sha256":{f:sha256((HERE/f).read_bytes()).hexdigest() for f in ("gas.py","prototype.py")}}


def summary():
    """Summarize all native windows and stage-end replay pairs without opening new seeds."""
    from statistics import mean
    from hashlib import sha256
    results={"native_windows":{},"initial_streams":{},"manifest":{}}
    for route in ("v10",*ROUTES):
        row={}
        for scenario in ("dense","domains","calendar","dsps"):
            path=OUT/f"{scenario}-{route}.json"
            if not path.exists():
                continue
            data=json.loads(path.read_text())
            if scenario=="domains":
                for direction in ("forward","reverse"):
                    values=[d["future"]["f1"]for d in data if d["direction"]==direction]
                    row[scenario+"-"+direction]={"count":len(values),"mean_f1":mean(values),"minimum_f1":min(values)}
            else:
                values=[d["f1"]for d in data]if scenario=="dense"else[d["families"]["v5"]["f1"]for d in data.values()]
                row[scenario]={"count":len(values),"mean_f1":mean(values),"minimum_f1":min(values)}
        if row:
            results["native_windows"][route]=row
    for planning in ("full","half"):
        for route in ROUTES:
            for mode in ("released","feedback","transfer","fresh"):
                pairs=[]
                for seed in (0,5,13,16):
                    baseline=OUT/f"initial-{planning}/v10/{mode}-{planning}-v12-A-{seed}.json"
                    candidate=OUT/f"initial-{planning}/{route}/{mode}-{planning}-v13-A-{seed}.json"
                    if baseline.exists()and candidate.exists():
                        a,b=[json.loads(path.read_text())for path in (baseline,candidate)]
                        pairs.append((a,b,rules.replay_scores("A",a["rounds"]),rules.replay_scores("A",b["rounds"])))
                if not pairs:
                    continue
                row={"count":len(pairs)}
                fields=("stage_mean","stage_floor","recovery","spaced_recovery","retention")
                for field in fields:
                    before=[a[field]for _,_,a,b in pairs];after=[b[field]for _,_,a,b in pairs]
                    delta=np.subtract(after,before)
                    row[field]={"baseline":mean(before),"candidate":mean(after),
                                "mean_delta":float(delta.mean()),"minimum_delta":float(delta.min()),
                                "wins":int(sum(delta>1.e-9)),"ties":int(sum(abs(delta)<=1.e-9)),
                                "losses":int(sum(delta< -1.e-9))}
                before=[a["terminal"]["primary"]for a,b,_,_ in pairs]
                after=[b["terminal"]["primary"]for a,b,_,_ in pairs]
                delta=np.subtract(after,before)
                row["terminal_f1"]={"baseline":mean(before),"candidate":mean(after),
                                    "minimum_delta":float(delta.min()),"wins":int(sum(delta>1.e-9)),
                                    "ties":int(sum(abs(delta)<=1.e-9)),"losses":int(sum(delta< -1.e-9))}
                row["cpu_seconds"]=[mean(sum(r["cpu"]for r in pair[j]["rounds"])for pair in pairs)for j in (0,1)]
                results["initial_streams"][f"{route}/{planning}/{mode}"]=row
    for filename in ("gas.py","prototype.py","gas_study.py"):
        results["manifest"][filename]=sha256((HERE/filename).read_bytes()).hexdigest()
    (OUT/"summary.json").write_text(json.dumps(results,indent=2))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("route", choices=("v5","v10","dose","dose-light","dose-strong","insensitive",
                                         "damped","damp-strong","dose+damped","production",*SPARSE,*ROUTES))
    parser.add_argument("scenario", choices=("dense","domains","opening","stream","calendar",
                                             "limited16","dsps","year","hot","summary","official-stream"))
    parser.add_argument("--full-plan",action="store_true")
    parser.add_argument("--planning",choices=("full","half"),default="full")
    parser.add_argument("seeds",nargs="?")
    parser.add_argument("cases",nargs="*")
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.scenario == "summary":
        summary()
        return
    head = load_production() if args.route == "production" else install(args.route)
    job = args.scenario
    if job == "official-stream":
        seeds=list(map(int,args.seeds.split(",")))
        if any(seed not in (*range(20),*range(501,509),*range(601,609))for seed in seeds):
            raise ValueError("Only prior development seeds are permitted")
        if not args.cases or any(mode not in {"released","feedback","transfer","fresh"}for mode in args.cases):
            raise ValueError("Choose a growing-release public protocol")
        reference.fit_candidates,reference.predict,reference.prepare_inference=head.fit_candidates,head.predict,head.prepare_inference
        current=load_module(HERE/"benchmark.py","v13_gas_public_protocol")
        current.OUT=OUT/("initial-"+args.planning)/args.route
        for seed in seeds:
            for mode in args.cases:
                current.run("A","v12" if args.route=="v10" else "v13",seed,mode,profile=True,planning=args.planning,release_mode="initial",
                            review="measured"if mode=="fresh"else"controlled")
        return
    if job == "stream":
        seeds = list(map(int,args.seeds.split(",")))
        if any(s < 0 or s >= 20 for s in seeds):
            raise ValueError("Development seeds are restricted to 0–19")
        if not args.cases or any(c not in {"transfer","schedule","anchored","feedback"} for c in args.cases):
            raise ValueError("Choose a released-data replay protocol")
        reference.fit_candidates,reference.predict,reference.prepare_inference = head.fit_candidates,head.predict,head.prepare_inference
        replay.OUT = OUT/("streams-full" if args.full_plan else "streams")/args.route
        if args.full_plan:
            old_model=replay.PublicRound.model
            def model(self,messages,**options):
                if "Choose one of" not in messages[0]["content"]:
                    strength="half"if self.round_index==9 else"full"
                    self.plan=f"refit|{strength}|public full-strength sensitivity"
                return old_model(self,messages,**options)
            replay.PublicRound.model=model
        for seed in seeds:
            for case in args.cases:
                replay.run("A","v10",seed,case)
                path = replay.OUT/f"{case}-v10-A-{seed}.json"
                result=json.loads(path.read_text())
                result["phase_end"]=rules.replay_scores("A",result["rounds"])
                path.write_text(json.dumps(result,indent=2))
        return
    if job == "hot":
        if args.route != "production":
            raise ValueError("Verify the production head")
        result = check_hot(head)
    elif job == "dense":
        result=common.releases(head)
    elif job == "domains":
        result=common.domains(head)
    elif job == "opening":
        reference.fit_candidates,reference.predict,reference.prepare_inference = head.fit_candidates,head.predict,head.prepare_inference
        full=load_module(HERE.parent/"V4/gas_v4_study.py","gas_public_opening")
        full.OUT=OUT
        full.full_round(args.route)
        return
    else:
        result=audit_external(args.route,job)
    (OUT/f"{job}-{args.route}.json").write_text(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
