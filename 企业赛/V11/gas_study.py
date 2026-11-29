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
OUT = HERE.parent / "work/v11/gas"
sys.path.insert(0, str(HERE.parent/"V10"))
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
    centers = head["kernel_landmarks"].astype(np.float64)
    x = geometry._normalize(features, head["kernel_center"], head["kernel_scale"])
    k = geometry._kernel(x, centers, head["kernel_norm"])
    counts = np.bincount(y)
    weights = (1 / np.maximum(1., counts[y]/40))**.35
    reg = .001*len(y)*geometry._kernel(centers, centers, head["kernel_norm"])
    reg += .0001*np.eye(len(centers))
    for c in range(len(counts)):
        ids = np.flatnonzero(y == c)
        z = k[ids] - k[ids].mean(0)
        t = amplitude[ids]
        t = np.clip((t - t.mean())/max(t.std(), .15), -3., 3.)
        basis = np.column_stack((t, t*t - np.mean(t*t)))
        if route in {"dose", "dose-light", "dose-strong", "dose+damped"}:
            slope = np.linalg.solve(basis.T@basis + np.diag([2., 4.]), basis.T@z)
            residual = z - basis@slope
            z = .2*z + .8*residual
        blocks = np.array_split(z, min(6, max(1, len(ids)//4)))
        amount = {"dose-light":.125, "dose-strong":.75, "insensitive":.75}.get(route,.25)
        for block in blocks:
            shift = block.mean(0)
            reg += amount*len(block)*weights[ids[0]]*np.outer(shift,shift)
    kt = k.T*weights
    head["kernel_coef"] = np.linalg.solve(kt@k + reg, kt@np.eye(len(counts))[y]).astype(np.float32)


def damped_views(curve, raw, power=.5):
    """Discount the correction if the two sensor summaries disagree on their leading gas."""
    a = curve - curve.max(axis=1, keepdims=True)
    b = raw - raw.max(axis=1, keepdims=True)
    # Scale by lower probability margin of the two sensors, with bounded conflict.
    a_gap = -np.partition(a, -2, axis=1)[:, -2:]
    b_gap = -np.partition(b, -2, axis=1)[:, -2:]
    agreement = (a.argmax(axis=1) != b.argmax(axis=1))
    confidence = np.minimum(a_gap.min(axis=1), 3. * b_gap.min(axis=1))
    return np.where(agreement, 1. - power/(1. + confidence), 1.)[:, None]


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
        if "independent" not in heads or len(y) < 600:
            return heads
        head = heads["independent"]
        if route.startswith("dose") or route == "insensitive":
            recalibrate_kernel(reference.signatures(x)[0],reference._response_amplitude(x),y,head,route)
        if route in {"damped", "damp-strong", "dose+damped"}:
            head["experimental_dampen"] = np.asarray(1)
        return heads

    def predict(model, head, x):
        baseline = original_predict(model,head,x)
        if "experimental_dampen" in head:
            return adjustment(route,head,*reference.curve_inputs(x),baseline)
        return baseline

    return SimpleNamespace(fit_candidates=fit,predict=predict,prepare_inference=lambda model,head:None)


def audit_external(route, scenario):
    # Map to each device's native physically meaningful feature representation.
    cmp = load_module(HERE.parent/"V5/gas_v5_study.py","cross_device_windows")
    if route in {"v10","v5","production"}:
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
        new_tail = tail
        if route in SPARSE:
            if shrink > 0.:
                curve["backbone_shrink"] = np.asarray(shrink)
            sparse_tail(curve,y[train],route)
            s = float(curve.get("backbone_shrink",0.))
            new_tail = b - s*(b-b.mean(1,keepdims=True)) + geometry.robust_score(f[test],raw[test],q[test],curve)
        candidate = independent
        # External devices have different sample cadence and gas counts. Test the
        # mechanism at available native scale and retain the same class-holdout split.
        if route.startswith("dose") or route=="insensitive":
            recalibrate_kernel(f[train],q[train],y[train],state,route)
            new,_ = geometry.scores(f[test],raw[test],state)
            candidate = independent+.5*(new-k)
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
                    assert state.keys() == current[family].keys()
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
                info = {"check_rows":len(check),"max_abs_delta":float(np.max(abs(one-previous)))}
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("route", choices=("v5","v10","dose","dose-light","dose-strong","insensitive",
                                         "damped","damp-strong","dose+damped","production",*SPARSE))
    parser.add_argument("scenario", choices=("dense","domains","opening","stream","calendar",
                                             "limited16","dsps","year","hot"))
    parser.add_argument("seeds",nargs="?")
    parser.add_argument("cases",nargs="*")
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    head = load_production() if args.route == "production" else install(args.route)
    job = args.scenario
    if job == "stream":
        seeds = list(map(int,args.seeds.split(",")))
        if any(s < 0 or s >= 20 for s in seeds):
            raise ValueError("Development seeds are restricted to 0–19")
        if not args.cases or any(c not in {"transfer","schedule","anchored","feedback"} for c in args.cases):
            raise ValueError("Choose a released-data replay protocol")
        reference.fit_candidates,reference.predict,reference.prepare_inference = head.fit_candidates,head.predict,head.prepare_inference
        replay.OUT = OUT/"streams"/args.route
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
