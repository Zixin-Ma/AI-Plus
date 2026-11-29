"""Development-only interventions on the V12 engine with the frozen V12 controller."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
V12 = HERE.parent / "V12"
OUT = HERE.parent / "work/v14/engine"
BASELINE = HERE.parent / "work/v12/replay"
ROUTES = ("v12", "cohort-ridge", "signed-ridge", "warm-ridge", "late-tail-light", "late-tail-strong",
          "served-projection", "legacy-mature", "legacy-censored", "complete-nominate", "unblended-censored", "capped-censored", "tagged-censored")
MODES = ("anchored", "feedback", "transfer", "fresh")
DEVELOPMENT = {0, 5, 13, 16, *range(501, 509), *range(601, 609)}
DEFAULT_SEEDS = (601, 603, 606, 608)
ORIGINAL_KEYS = ("objective_rules", "benchmark", "contest_submission", "industrial", "engine")
CALIBRATION = ("calib_knots", "calib_pooled", "calib_condition")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def baseline_imports():
    sys.path.insert(0, str(V12))
    for name in ORIGINAL_KEYS:
        __import__(name)
    __import__("benchmark").OUT = OUT
    return sys.modules["engine"]


def signed_cost(error):
    return np.array([np.expm1(np.clip(error * (sign / scale), 0., 60.)).mean()
                     for sign, scale in ((1., 10.), (-1., 13.))])


def curve_design(prediction, group, knots, groups):
    pooled = np.column_stack([np.interp(prediction, knots, row)
                              for row in np.eye(len(knots))])
    local = ((group[:, None] == np.arange(groups))[:, :, None] * pooled[:, None, :])
    return np.column_stack((pooled, local.reshape(len(group), -1)))


def fold_data(engine, y):
    tail = engine._trajectory_tail(y)
    if tail is None or tail >= .12 or len(y) < 55000:
        return None
    units = np.r_[0, np.cumsum(~np.isclose(np.diff(y), -1., atol=1e-6))]
    free = np.ones(len(y), dtype=bool)
    free[np.random.default_rng(145).choice(len(y), 24576, replace=False)] = False
    free[engine._reserve_rows(len(y))] = False
    free[engine._reserve_rows(len(y), separate_ordinal=True)] = False
    free[engine.calibration_rows(y)] = False
    if free.sum() < 5000:
        return None
    ids = np.flatnonzero(free)
    rng = np.random.default_rng(1461)
    ids = rng.choice(ids, min(len(ids), 16384), replace=False)
    group = units[ids]
    valid = np.bincount(units)[group] >= 16
    ids, group = ids[valid], group[valid]
    folds = np.random.default_rng(1489).integers(0, 5, units.max() + 1)[group]
    if min((folds < 2).sum(), (folds >= 2).sum()) < 1200:
        return None
    return ids, group, folds


def bounded_readout(engine, base_predict, model, head, x, y, route):
    if "anchor_mix" in head:
        return head
    data = fold_data(engine, y)
    if data is None:
        return head
    ids, units, folds = data
    current = base_predict(model, head, x[ids])
    error = current-y[ids]
    train = folds >= 2
    sample = x[ids]
    operating = engine._regimes(sample, head["centers"])
    group_count = len(head["centers"])
    knots = np.unique(np.quantile(current[train], [.07, .25, .50, .75, .93]))
    if len(knots) < 4:
        return head
    full = curve_design(current, operating, knots, group_count)
    features, residual = full[train], error[train]
    cohorts = np.bincount(units[train])[units[train]].astype(float)
    weights = np.sqrt(np.median(cohorts)/cohorts)
    weights = np.clip(weights, .45, 1.8)
    weights /= weights.mean()
    size = features.shape[1]
    ridge = np.full(size, .09)
    ridge[:len(knots)] = .038
    gram = features.T @ (features*weights[:, None])/len(features) + np.diag(ridge)
    loss = features.T @ (weights*residual)/len(features)
    normals = [features.T @ residual/len(features)]
    direction = loss.copy()
    if route == "signed-ridge":
        for sign, scale in ((1.,10.),(-1.,13.)):
            exponent = sign*residual/scale
            temperature = np.minimum(exponent, np.quantile(exponent,.998))
            signed = np.exp(temperature)*sign*(exponent > 0.)
            tail = signed @ features/max(1e-10, np.abs(signed).sum())
            normals.append(tail)
            # Use exponential gradients at headroom on each sign rather than
            # globally stretching every long-life prediction.
            direction += 9. * tail
    step = -np.linalg.solve(gram, direction)
    dual = np.linalg.solve(gram, np.asarray(normals).T).T
    for _ in range(9):
        for normal, preconditioned in zip(normals, dual):
            step -= max(0., normal@step)*preconditioned/max(1e-10, normal@preconditioned)
    pooled = step[:len(knots)].copy()
    cells = step[len(knots):].reshape(group_count, len(knots)).copy()
    peak = np.max(np.abs(pooled+cells))
    moved = full @ step / max(1., peak/3.5)
    pooled /= max(1., peak/3.5)
    cells /= max(1., peak/3.5)
    chosen = {}
    for alpha in (1., .5, .25):
        trial = np.maximum(0., current + alpha*moved)-y[ids]
        accepted = True
        for fold in (0, 1):
            test = folds == fold
            before = error[test]
            after = trial[test]
            if np.mean(after**2) > 1.0005*np.mean(before**2) or np.mean(abs(after)) > 1.0015*np.mean(abs(before)):
                accepted = False
                break
            prior_cost, trial_cost = signed_cost(before), signed_cost(after)
            if np.any(trial_cost > 1.0125*prior_cost):
                accepted = False
                break
            if route == "signed-ridge" and trial_cost.sum() >= prior_cost.sum():
                accepted = False
                break
        if not accepted:
            continue
        old = error[~train]
        new = trial[~train]
        if np.mean(new**2) >= np.mean(old**2):
            continue
        chosen = dict(calib_knots=knots, calib_pooled=alpha*pooled,
                      calib_condition=alpha*cells)
        break
    return dict(head, **chosen) if chosen else head


def score_patch(engine, head, x, original_prediction):
    if "calib_knots" not in head:
        return original_prediction
    group = engine._regimes(x, head["centers"])
    correction = np.interp(original_prediction, head["calib_knots"], head["calib_pooled"])
    for index in np.unique(group):
        mask = group == index
        correction[mask] += np.interp(original_prediction[mask], head["calib_knots"],
                                      head["calib_condition"][index])
    return np.maximum(0., original_prediction+correction)


def repair_output(engine, base_predict, model, parent, x, y, count):
    # The appended cohort is verified by its released prefix in fit_candidates.
    rng = np.random.default_rng(1481)
    older = np.sort(rng.choice(count, min(count, 5000), replace=False))
    recent = np.arange(count,len(y))
    if len(recent) > 5000:
        recent = np.sort(rng.choice(recent,5000,replace=False))
    ids = np.r_[older,recent]
    units = np.r_[0,np.cumsum(~np.isclose(np.diff(y),-1.,atol=1e-6))][ids]
    fold = np.random.default_rng(1483).integers(0, 3, int(units.max())+1)[units]
    recent = ids >= count
    fit = fold!=0
    if min(np.sum(fit & recent), np.sum(~fit & recent)) < 160:
        return None
    row = x[ids]
    target = y[ids]
    before = base_predict(model, parent, row)-target
    _, hidden = engine._ordinal_hidden(model,parent,row)
    base = model.predict(row).reshape(-1)
    raw = hidden @ parent["output"] + parent["intercept"][0]
    slope = (abs(raw) < 65.) & (base+raw>0.)
    weight = np.where(raw > 0., float(parent.get("extension_fraction",1.)), 1.)
    jacobian = np.column_stack((hidden,np.ones(len(hidden))))*(slope*weight)[:, None]
    j, e = jacobian[fit], before[fit]
    emphasis = np.where(recent[fit], .55/max(1,(fit&recent).sum()), .45/max(1,(fit&~recent).sum()))
    gram = j.T @ (j * emphasis[:,None]) + np.eye(j.shape[1])*.22
    g = j.T @ (emphasis*e)
    direction = -np.linalg.solve(gram,g)
    # Protect prior cohorts in both risk directions without discarding the
    # information in a genuinely new released cohort.
    for sign, scale in ((1.,10.),(-1.,13.)):
        z = j[~recent[fit]]
        e_archive = e[~recent[fit]]
        if not len(z):
            return None
        exponent = sign*e_archive/scale
        risk = np.exp(np.minimum(exponent,np.quantile(exponent,.995)))*sign*(exponent>0.)
        normal = risk @ z/max(1e-10,np.abs(risk).sum())
        dual = np.linalg.solve(gram,normal)
        direction -= max(0.,normal@direction)*dual/max(1e-10,normal@dual)
    direction /= max(1.,np.sqrt(np.mean((jacobian@direction)**2))/2.8)
    for shrink in (1.,.5,.25):
        candidate = dict(parent, output=parent["output"]+shrink*direction[:-1],
                         intercept=parent["intercept"]+shrink*direction[-1:])
        error = base_predict(model,candidate,row)-target
        new, archive = (~fit & recent), (~fit & ~recent)
        if np.mean(error[new]**2) >= .9975*np.mean(before[new]**2):
            continue
        if np.mean(error[archive]**2) > 1.001*np.mean(before[archive]**2):
            continue
        if np.any(signed_cost(error[archive]) > 1.01*signed_cost(before[archive])):
            continue
        if signed_cost(error[new]).sum() > 1.01*signed_cost(before[new]).sum():
            continue
        return candidate
    return None


def configure(route):
    engine = baseline_imports()
    if route == "v12":
        return engine
    original_candidates, original_predict = engine.fit_candidates, engine.predict
    original_prepare = engine.prepare_inference
    original_fit = engine.fit_neural

    if route.startswith("late-tail-"):
        strength = .25 if route.endswith("light") else .50

        def fit_tail(*args, **kwargs):
            if kwargs.get("progress") is not None and not kwargs.get("stable", False):
                kwargs["risk_strength"] = strength
                kwargs["median_weight"] = .20
            return original_fit(*args, **kwargs)

        engine.fit_neural = fit_tail
        return engine

    if route == "complete-nominate":
        def stronger(*args, **kwargs):
            if kwargs.get("progress") is not None:
                kwargs["risk_strength"] = .50
                kwargs["median_weight"] = .20
            return original_fit(*args,**kwargs)

        def offer_complete(model, x, y, index, previous=None, stable_release=False, anchor=None, training=None):
            result = original_candidates(model,x,y,index,previous,stable_release,anchor,training)
            if not previous or stable_release or not engine.complete_trajectories(y):
                return result
            if "engine" not in result or "early_origin" in previous:
                return result
            engine.fit_neural=stronger
            try:
                alternate = original_candidates(model,x,y,index,previous,stable_release,anchor,training)
            finally:
                engine.fit_neural=original_fit
            if alternate["engine"].keys() != result["engine"].keys() or any(
                    not np.array_equal(value,result["engine"][key]) for key,value in alternate["engine"].items()):
                result["risk"] = alternate["engine"]
            return result

        engine.fit_candidates=offer_complete
        return engine

    if route == "served-projection":
        original_gradient = engine._training_residual

        def matched_gradient(raw, target, aligned=True):
            if not aligned:
                return original_gradient(raw,target,aligned)
            limit = 65./55.
            clipped = np.clip(raw, -limit, limit)
            scale = np.where(raw>0., .50, 1.)
            direct = clipped*scale - target
            slope = scale*np.where(abs(raw)<limit,1.,.08)
            # Match the deployed residual more closely without losing a
            # gradient outside its clipping range.
            residual = .18*(raw-target) + .82*direct*slope
            tail = np.exp(np.clip(np.where(residual>0.,residual/.85,-residual/1.11),0.,3.2))
            for mask in (residual>0.,residual<=0.):
                if np.any(mask):
                    tail[mask] /= tail[mask].mean()
            return residual*(1.+.15*(tail-1.))

        def fit_projected(*args, **kwargs):
            if kwargs.get("progress") is None or kwargs.get("stable",False):
                return original_fit(*args,**kwargs)
            engine._training_residual = matched_gradient
            try:
                return original_fit(*args,**kwargs)
            finally:
                engine._training_residual = original_gradient

        engine.fit_neural = fit_projected
        return engine

    if route in ("unblended-censored","capped-censored","tagged-censored"):
        def offer_direct(model, x, y, index, previous=None, stable_release=False, anchor=None, training=None):
            result = original_candidates(model,x,y,index,previous,stable_release,anchor,training)
            if "engine_0" not in result or stable_release:
                return result
            tail = engine._trajectory_tail(y)
            if tail >= .12:
                early = result["engine_0"]
                if route in ("capped-censored","tagged-censored") and tail>.38:
                    result["engine_censored"] = dict(early,anchor_mix=np.asarray(.85))
                else:
                    result["engine_direct"] = {field:value for field,value in early.items()
                                               if not field.startswith("anchor_") and (route=="tagged-censored" or field!="early_origin")}
            return result

        engine.fit_candidates=offer_direct
        return engine

    if route.startswith("legacy-"):
        prior_shape = load("engine14_v5_shape", HERE.parent/"V5/engine.py")

        def offer_legacy(model, x, y, index, previous=None, stable_release=False, anchor=None, training=None):
            result = original_candidates(model,x,y,index,previous,stable_release,anchor,training)
            tail = engine._trajectory_tail(y)
            if tail is None or stable_release:
                return result
            mature = tail < .12
            if (mature and previous and route=="legacy-mature") or (not mature and route=="legacy-censored"):
                result["legacy"] = prior_shape.fit(model,x,y,index,previous,False)
            return result

        engine.fit_candidates=offer_legacy
        return engine

    def fit_candidates(model, x, y, index, previous=None, stable_release=False, anchor=None, training=None):
        copy = {k:v for k,v in previous.items() if k not in CALIBRATION} if previous else previous
        result = original_candidates(model,x,y,index,copy,stable_release,anchor,training)
        if route in ("cohort-ridge","signed-ridge") and not stable_release:
            return {name:bounded_readout(engine,original_predict,model,head,x,y,route)
                    for name,head in result.items()}
        if route=="warm-ridge" and copy and "w_sensor" in copy and "anchor_mix" not in copy:
            count = int(copy.get("initial_count",0))
            if 2048<count<len(y)<=1.12*count and "initial_key" in copy and np.array_equal(
                    copy["initial_key"],engine._release_key(x,y,count)):
                alternate = repair_output(engine,original_predict,model,copy,x,y,count)
                if alternate is not None:
                    result["warm"] = alternate
        return result

    engine.fit_candidates = fit_candidates
    if route in ("cohort-ridge","signed-ridge"):
        engine.predict = lambda model,head,x: score_patch(engine,head,x,original_predict(model,head,x))

        def prepare_inference(model, head):
            predict = original_prepare(model,head)
            if "calib_knots" not in head:
                return predict
            knots = head["calib_knots"]
            condition = head["calib_pooled"] + head["calib_condition"]

            def one(row):
                value = predict(row)
                key = engine._regimes(np.asarray(row)[None],head["centers"])[0]
                return max(0.,value+float(np.interp(value,knots,condition[key])))

            return one

        engine.prepare_inference = prepare_inference
    return engine


def replay_file(route, mode, seed, full=False):
    scheme = "fresh-measured" if mode == "fresh" else mode
    name = f"{scheme}-v12-C-{seed}.json"
    if full:
        return OUT/"initial-full"/route/name
    return (BASELINE if route == "v12" else OUT/route)/name


def one_case(route, mode, seed, full=False):
    if seed not in DEVELOPMENT or mode not in MODES:
        raise ValueError("Use only known development folds")
    if route == "v12" and not full:
        if not replay_file(route,mode,seed).exists():
            raise ValueError("Missing matched V12 baseline replay")
        return
    configure(route)
    benchmark = sys.modules["benchmark"]
    benchmark.OUT = replay_file(route,mode,seed,full).parent
    if full:
        original = benchmark.PublicRound.model

        def full_opening(self, messages, **opts):
            if self.round_index==1:
                self.plan = self.plan.replace("|half|","|full|",1)
            return original(self,messages,**opts)

        benchmark.PublicRound.model = full_opening
    benchmark.run("C","v12",seed,mode,profile=True,review="measured" if mode=="fresh" else "controlled")


def independent(route, data):
    caches = {"DS01": HERE.parent/"work/v9/engine/DS01-sample.npz",
              "DS02": HERE.parent/"work/engine/external.npz"}
    if data in caches and not caches[data].is_file():
        raise FileNotFoundError(f"Experiment requires the existing public cache: {caches[data]}")
    engine = configure(route)
    lab = load("engine_public_data",HERE.parent/"V9/engine_study.py")
    x,y,audit,age,units,_,anchor = lab.evaluation_data(data)
    results = {}
    for cutoff in ((.96,1.) if data=="official" else (.7,1.)):
        chosen = ~audit & (age <= cutoff)
        heads = engine.fit_candidates(anchor,x[chosen],y[chosen],1,anchor=anchor)
        metrics = {}
        for name,head in heads.items():
            prediction = engine.predict(anchor,head,x[audit])
            error = prediction-y[audit]
            cost = signed_cost(error)
            selected = np.linspace(0,len(error)-1,min(len(error),256),dtype=int)
            serve = engine.prepare_inference(anchor,head)
            scalar = np.asarray([serve(row) for row in x[audit][selected]])
            np.testing.assert_allclose(prediction[selected],scalar,atol=1e-8,rtol=1e-10)
            metrics[name] = dict(rmse=float(np.sqrt((error**2).mean())),mae=float(abs(error).mean()),
                                 nasa_over=float(cost[0]),nasa_under=float(cost[1]),nasa=float(cost.sum()),
                                 offset_support=int("calib_knots"in head),
                                 parity_max=float(np.max(abs(prediction[selected]-scalar))))
        results[str(cutoff)] = dict(train=int(chosen.sum()), held=int(audit.sum()),
                                    units=int(np.unique(units[audit]).size),heads=metrics)
    (OUT/f"hold-{route}-{data}.json").write_text(json.dumps(results,indent=2),encoding="utf-8")


def truncated_parity():
    engine = configure("unblended-censored")
    prior = load("engine14_v5_shape",HERE.parent/"V5/engine.py")
    lab = load("engine_public_data",HERE.parent/"V9/engine_study.py")
    x,y,audit,age,units,_,anchor = lab.evaluation_data("official")
    ids = np.flatnonzero(audit)
    tests = x[ids[np.linspace(0,len(ids)-1,512,dtype=int)]]
    stress = tests[:64].copy()
    stress[:,[-3,-1]] = np.rint(stress[:,[-3,-1]])+.5
    stress[:,:6] *= 8.
    tests = np.concatenate((tests,stress))
    report = {}
    for cutoff in (.55,.70,.85,.96):
        chosen = ~audit & (age <= cutoff)
        xx, yy = x[chosen], y[chosen]
        tail = engine._trajectory_tail(yy)
        fitted = engine.fit_candidates(anchor,xx,yy,1,anchor=anchor)
        direct = fitted.get("engine_direct")
        assert (direct is not None) == (tail is not None and tail>=.12)
        if direct is None:
            report[str(cutoff)] = dict(unobserved_tail=tail, active=False)
            continue
        legacy = prior.fit(anchor,xx,yy,1,stable_release=False)
        assert direct.keys()==legacy.keys()
        for name in direct:
            np.testing.assert_array_equal(direct[name],legacy[name])
        new = engine.predict(anchor,direct,tests)
        old = prior.predict(anchor,legacy,tests)
        np.testing.assert_array_equal(new,old)
        infer = engine.prepare_inference(anchor,direct)
        single = np.asarray([infer(row)for row in tests])
        np.testing.assert_allclose(new,single,atol=1e-8,rtol=1e-10)
        metrics = {}
        for k,h in fitted.items():
            err = engine.predict(anchor,h,x[audit])-y[audit]
            metrics[k] = [float(np.sqrt((err**2).mean())),float(signed_cost(err).sum())]
        report[str(cutoff)] = dict(unobserved_tail=tail, active=True, matched=len(tests),
                                   held=int(audit.sum()), units=int(np.unique(units[audit]).size),
                                   batch_match=True, scalar_max_error=float(np.max(abs(new-single))),
                                   rmse_nasa=metrics)
    (OUT/"truncation-parity.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


def summarize(routes,seeds,modes,full=False):
    rules = load("engine14_rules", V12/"objective_rules.py")
    summary = {}
    for route in routes:
        for mode in modes:
            outcomes = []
            for seed in seeds:
                f = replay_file(route,mode,seed,full)
                if not f.exists():
                    continue
                data = json.loads(f.read_text())
                origin = json.loads(replay_file("v12",mode,seed,full).read_text())
                for old,new in zip(origin["rounds"],data["rounds"],strict=True):
                    for field in ("stage","stage_id","train_ids","selection_ids","audit_ids","static"):
                        assert old[field]==new[field]
                assert data["terminal"]["audit_ids"]==origin["terminal"]["audit_ids"]
                score = rules.replay_scores("C",data["rounds"])
                measures = {k:score[k]for k in ("stage_mean","stage_floor","recovery","retention")}
                measures.update({k:v for k,v in data["terminal"].items() if k not in ("n","audit_ids")})
                measures["cpu"] = sum(r["cpu"]for r in data["rounds"])
                outcomes.append(dict(seed=seed,**measures))
            if outcomes:
                averages = {k:mean(s[k]for s in outcomes)for k in outcomes[0]if k!="seed"}
                summary[mode+"/"+route] = dict(average=averages,cases=outcomes)
    control_checksum = hashlib.sha256((V12/"contest_submission.py").read_bytes()).hexdigest()
    stamp = ("initial-full-" if full else "")+"-".join(map(str,seeds))+"-"+"-".join(modes)
    (OUT/f"summary-{stamp}.json").write_text(json.dumps(dict(controller=control_checksum,results=summary),indent=2),encoding="utf-8")


def replay_all(routes,seeds,modes,workers,full=False):
    jobs = [(route,mode,seed)for route in routes if full or route!="v12"for mode in modes for seed in seeds]
    def work(item):
        route,mode,seed=item
        if replay_file(route,mode,seed,full).exists():
            return
        log = OUT/f"{'initial-full-' if full else ''}{route}-{mode}-{seed}.log"
        with log.open("w")as stream:
            command = [sys.executable,"-B",__file__,"case",route,mode,str(seed)]
            if full:
                command.append("--initial-full")
            subprocess.run(command, check=True,stdout=stream,stderr=subprocess.STDOUT,
                           env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"))
    with ThreadPoolExecutor(max_workers=workers)as executor:
        list(executor.map(work,jobs))
    summarize(routes,seeds,modes,full)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("case","matrix","independent","summary","truncation-parity"))
    parser.add_argument("items",nargs="*")
    parser.add_argument("--routes",nargs="+",choices=ROUTES,default=ROUTES)
    parser.add_argument("--modes",nargs="+",choices=MODES,default=("anchored","feedback"))
    parser.add_argument("--seeds",type=int,nargs="+",default=DEFAULT_SEEDS)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--initial-full",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if not set(args.seeds)<=DEVELOPMENT:
        parser.error("Confirmation seeds are prohibited")
    if args.action=="truncation-parity":
        truncated_parity()
    elif args.action=="case":
        route,mode,seed=args.items
        if route not in ROUTES:
            parser.error("Unknown route")
        one_case(route,mode,int(seed),args.initial_full)
    elif args.action=="independent":
        route,data=args.items
        if route not in ROUTES or data not in ("official","DS01","DS02"):
            parser.error("Unknown route or public data")
        independent(route,data)
    elif args.action=="summary":
        summarize(args.routes,args.seeds,args.modes,args.initial_full)
    else:
        replay_all(args.routes,args.seeds,args.modes,args.workers,args.initial_full)


if __name__=="__main__":
    main()
