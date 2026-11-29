"""C-task training interventions with a fixed frozen V11 controller."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from types import ModuleType

import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "V11"
OUT = HERE.parent / "work/v12/engine"
ROUTES = ("v11", "progress-project", "aux-project", "progress-cap", "progress-half", "group-regret", "group-regret-light", "engine-equal", "stable-project", "median-strata", "median-tail", "upper72", "upper85", "upper-signed", "upper-lifetime")
MODES = ("anchored", "feedback", "transfer", "fresh")
SEEDS = (0, 5, 13, 16)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def training_source(route):
    source = (PREVIOUS / "engine.py").read_text()
    if route == "v11":
        return source
    if route in ("upper72", "upper85", "upper-signed", "upper-lifetime"):
        source = source.replace("correction = min(correction_limit, max(-correction_limit, correction))",
                                "correction = min(float(head.get('positive_limit',correction_limit)), max(-correction_limit, correction))")
        source = source.replace("correction = np.clip(correction, -correction_limit, correction_limit)",
                                "correction = np.clip(correction, -correction_limit, float(head.get('positive_limit',correction_limit)))")
        source = source.replace("value=max(0.,base+min(65.,max(-65.,residual)))",
                                "value=max(0.,base+min(float(head.get('positive_limit',65.)),max(-65.,residual)))")
        if route == "upper-lifetime":
            source = source.replace("float(head.get('positive_limit',correction_limit))", "float(head.get('positive_limit',correction_limit)) if 'positive_gate' not in head else 65. + 20.*np.clip((base[0]-head['positive_gate'][0])/max(1.,head['positive_gate'][1]-head['positive_gate'][0]),0.,1.)", 1)
            source = source.replace("np.clip(correction, -correction_limit, float(head.get('positive_limit',correction_limit)))", "np.clip(correction, -correction_limit, 65. + 20.*np.clip((base-head['positive_gate'][0])/max(1.,head['positive_gate'][1]-head['positive_gate'][0]),0.,1.)) if 'positive_gate' in head else np.clip(correction,-correction_limit,float(head.get('positive_limit',correction_limit)))")
            source = source.replace("float(head.get('positive_limit',65.))", "(65. + 20.*np.clip((base-head['positive_gate'][0])/max(1.,head['positive_gate'][1]-head['positive_gate'][0]),0.,1.) if 'positive_gate' in head else float(head.get('positive_limit',65.)))")
        source += "UPPER_ROUTE = " + repr(route) + "\n" + UPPER_CALIBRATION
        return source

    if route == "stable-project":
        return training_source("progress-project").replace("and not stable_release:", ":")
    if route in ("median-strata", "median-tail"):
        if route == "median-tail":
            return source.replace("if a<=b*1.025:", "if a<=b:")
        original = "        if a<=b*1.025:\n            return dict(h,risk_knots=knots,risk_offsets=delta*alpha)"
        replacement = """        if a<=b*1.025:
            operating = _regimes(x[ids[~tr]], h["centers"])
            baseline = m.predict(x[ids[~tr]]).reshape(-1)
            life = np.searchsorted(np.unique(np.quantile(baseline,[.33,.67])),baseline)
            cells = operating * 3 + life
            counts = np.bincount(cells)
            old_loss = np.bincount(cells,weights=old**2)
            trial_loss = np.bincount(cells,weights=err2**2)
            support = np.bincount(cells,weights=(baseline-labels[~tr])**2)
            active = counts >= 40
            if np.any((trial_loss[active]-old_loss[active]) > .002*(support[active]+counts[active]*25.)):
                continue
            return dict(h,risk_knots=knots,risk_offsets=delta*alpha)"""
        assert original in source
        return source.replace(original,replacement)
    if route == "progress-half":
        return source.replace("delta[:, 4] = (wear - progress[idx]) * (.40 / len(idx))",
                              "delta[:, 4] = (wear - progress[idx]) * (.20 / len(idx))")
    if route.startswith("group-regret"):
        source = source.replace("    step = 0\n", """    cuts = np.unique(np.quantile(y, [.25, .50, .75]))
    cells = 4 * groups + np.searchsorted(cuts, y)
    cell_count = np.bincount(cells)
    initial = np.bincount(cells, weights=target**2) / np.maximum(1, cell_count)
    moving = initial.copy()
    step = 0
""")
        strength = ".20" if route == "group-regret-light" else ".45"
        original = "            delta[:, 0] = gradient(delta[:, 0], target[idx], not stable) * (2 / len(idx))"
        replacement = """            residual = delta[:, 0] - target[idx]
            delta[:, 0] = gradient(delta[:, 0], target[idx], not stable) * (2 / len(idx))
            if progress is not None:
                seen = np.bincount(cells[idx], minlength=len(cell_count))
                loss = np.bincount(cells[idx], weights=residual**2, minlength=len(cell_count))
                take = seen >= 4
                moving[take] = .95*moving[take] + .05*loss[take]/seen[take]
                regret = moving / np.maximum(.10, initial)
                weight = np.clip(1. + STRENGTH * (regret[cells[idx]]-regret[cell_count>=16].mean()), .80, 1.25)
                delta[:, 0] *= weight
"""
        return source.replace(original, replacement.replace("STRENGTH", strength))
    if route == "engine-equal":
        source = source.replace("progress=None, balance=False):", "progress=None, balance=False, trajectory_weight=None):")
        source = source.replace("            progress = progress[ids]", "            progress = progress[ids]\n        if trajectory_weight is not None:\n            trajectory_weight = trajectory_weight[ids]")
        source = source.replace("    return dict(progress=progress)", """    weights = np.repeat(1. / np.sqrt(np.maximum(16, lengths)), lengths)
    weights /= weights.mean()
    return dict(progress=progress, trajectory_weight=np.clip(weights, .70, 1.40))""")
        source = source.replace("            if balance:\n                delta[:, 0] *= importance[idx]", "            if balance:\n                delta[:, 0] *= importance[idx]\n            if trajectory_weight is not None:\n                delta[:, 0] *= trajectory_weight[idx]")
        return source
    original = """            back = (delta @ output.T) * (1 - hidden*hidden)
            gradients = (batch.T @ back, back.sum(0), hidden.T @ delta, delta.sum(0))"""
    if route == "aux-project":
        first, last = 1, "5"
    else:
        first, last = 4, "5"
    alternate = f"""            back = (delta @ output.T) * (1 - hidden*hidden)
            gradient_w, gradient_b = batch.T @ back, back.sum(0)
            if progress is not None:
                primary_back = (delta[:, :{first}] @ output[:, :{first}].T) * (1 - hidden*hidden)
                extra_back = (delta[:, {first}:{last}] @ output[:, {first}:{last}].T) * (1 - hidden*hidden)
                primary_w = batch.T @ primary_back
                primary_b = primary_back.sum(0)
                extra_w = batch.T @ extra_back
                extra_b = extra_back.sum(0)
                norm = np.sum(primary_w*primary_w) + np.sum(primary_b*primary_b)
                conflict = np.sum(primary_w*extra_w) + np.sum(primary_b*extra_b)
                projection = min(0., float(conflict)) / max(1.e-20, float(norm))
                extra_w -= projection*primary_w
                extra_b -= projection*primary_b
                gradient_w, gradient_b = primary_w + extra_w, primary_b + extra_b
            gradients = (gradient_w, gradient_b, hidden.T @ delta, delta.sum(0))"""
    if route == "progress-cap":
        alternate = alternate.replace(
            "                gradient_w, gradient_b = primary_w + extra_w, primary_b + extra_b",
            """                extra_norm = np.sum(extra_w*extra_w) + np.sum(extra_b*extra_b)
                fraction = min(1., .20 * float(np.sqrt(norm/max(1.e-20, extra_norm))))
                gradient_w = primary_w + fraction*extra_w
                gradient_b = primary_b + fraction*extra_b""")
    assert original in source
    return source.replace(original, alternate)


UPPER_CALIBRATION = """
original_candidates = fit_candidates


def choose_upper_limit(model, head, x, y):
    occupied = np.ones(len(y),dtype=bool)
    if len(y)>24576:
        occupied[np.random.default_rng(145).choice(len(y),24576,replace=False)] = False
    occupied[_reserve_rows(len(y))] = False
    occupied[_reserve_rows(len(y),separate_ordinal=True)] = False
    occupied[calibration_rows(y)] = False
    pool = np.flatnonzero(occupied)
    if len(pool)<1024:
        return head
    ids = np.sort(np.random.default_rng(1205).choice(pool,min(12288,len(pool)),replace=False))
    units = np.r_[0,np.cumsum(~np.isclose(np.diff(y),-1.))][ids]
    folds = units % 3
    before = predict(model,head,x[ids])-y[ids]
    prior_loss = before**2
    prior_cost = np.expm1(np.maximum(before/10.,-before/13.))
    late = y[ids]<=30.
    best = head
    for bound in (72.,85.):
        alternate = dict(head,positive_limit=np.asarray(bound))
        after = predict(model,alternate,x[ids])-y[ids]
        cost = np.expm1(np.maximum(after/10.,-after/13.))
        if cost.sum() >= .995*prior_cost.sum() or (after**2).mean()>prior_loss.mean():
            continue
        if late.any() and np.expm1(np.maximum(after[late]/10.,0.)).sum()>1.01*np.expm1(np.maximum(before[late]/10.,0.)).sum():
            continue
        for fold in range(3):
            mask=folds==fold
            if mask.sum()<128 or (after[mask]**2).mean()>1.003*prior_loss[mask].mean() or cost[mask].sum()>1.02*prior_cost[mask].sum():
                break
        else:
            best=alternate
    return best


def fit_candidates(model,x,y,index,previous=None,stable_release=False,anchor=None,training=None):
    choices=original_candidates(model,x,y,index,previous,stable_release,anchor,training)
    if _trajectory_tail(y) is None or _trajectory_tail(y)>=.12 or (previous and 'early_origin' in previous):
        return choices
    for name,head in choices.items():
        if UPPER_ROUTE == 'upper-lifetime':
            sample=x[np.linspace(0,len(x)-1,min(2048,len(x)),dtype=int)]
            choices[name]=dict(head,positive_gate=np.quantile(model.predict(sample),[.55,.80]))
        elif UPPER_ROUTE == 'upper-signed':
            choices[name]=choose_upper_limit(model,head,x,y)
        else:
            choices[name]=dict(head,positive_limit=np.asarray(72. if UPPER_ROUTE=='upper72' else 85.))
    return choices
"""

def module(route):
    result = ModuleType("engine_" + route.replace("-", "_"))
    result.__file__ = str(HERE / "engine.py")
    exec(compile(training_source(route), result.__file__, "exec"), result.__dict__)
    return result


def run_replay(route, mode, seed):
    if seed not in range(20) and seed not in range(501, 509):
        raise ValueError("Only already opened development splits may be used")
    sys.path.insert(0, str(PREVIOUS))
    import benchmark
    import engine as entry
    selected = module(route)
    entry.fit_candidates = selected.fit_candidates
    entry.predict = selected.predict
    entry.prepare_inference = selected.prepare_inference
    benchmark.OUT = OUT / route
    benchmark.run("C", "v11", seed, mode,
                  review="measured" if mode == "fresh" else "controlled")


def error_metrics(error):
    return dict(rmse=float(np.sqrt(np.mean(error**2))), mae=float(np.mean(abs(error))),
                nasa_over=float(np.expm1(np.maximum(error/10.,0.)).sum()),
                nasa_under=float(np.expm1(np.maximum(-error/13.,0.)).sum()))


def independent(routes, data_names=("official",)):
    sys.path.insert(0, str(PREVIOUS))
    lab = load("engine_public_data", HERE.parent/"V9/engine_study.py")
    results = {}
    for data in data_names:
        x, y, audit, age, units, _, anchor = lab.evaluation_data(data)
        for cutoff in ((.96, 1.) if data == "official" else (1.,)):
            eligible = ~audit & (age <= cutoff)
            row = dict(train=int(eligible.sum()), test=int(audit.sum()), units=int(len(np.unique(units[audit]))), models={})
            baseline_prediction = None
            for route in routes:
                selected = module(route)
                fitted = selected.fit_candidates(anchor,x[eligible],y[eligible],1,anchor=anchor)
                name = "engine" if "engine" in fitted else "engine_1"
                head = fitted[name]
                prediction = selected.predict(anchor,head,x[audit])
                error = prediction-y[audit]
                if route == "v11":
                    baseline_prediction = prediction
                maximum_difference = (float(np.max(abs(prediction-baseline_prediction)))
                                      if baseline_prediction is not None else None)
                grouped = selected._regimes(x[audit],head["centers"])
                group_scores = {str(group):error_metrics(error[grouped == group]) for group in np.unique(grouped)}
                row["models"][route] = dict(**error_metrics(error), groups=group_scores, max_difference=maximum_difference)
            results[f"{data}/{cutoff}"] = row
    target = OUT / ("independent-" + "-".join(routes) + ".json")
    target.write_text(json.dumps(results,indent=2))
    current = OUT/"independent.json"
    merged = json.loads(current.read_text()) if current.exists() else {}
    for case,row in results.items():
        if case in merged:
            merged[case]["models"].update(row["models"])
        else:
            merged[case] = row
    current.write_text(json.dumps(merged,indent=2))


def parity():
    sys.path.insert(0,str(PREVIOUS))
    lab=load("engine_parity_data",HERE.parent/"V9/engine_study.py")
    x,y,audit,age,units,_,anchor=lab.evaluation_data("official")
    training=~audit
    test=x[audit]
    selected=np.linspace(0,len(test)-1,600,dtype=int)
    sample=test[selected]
    boundary=sample[:24].copy()
    boundary[:,[-3,-1]]=np.rint(boundary[:,[-3,-1]])+.5
    checks=np.concatenate((sample,boundary))
    result={}
    for route in ("v11","upper72","upper85","upper-signed","upper-lifetime"):
        entry=module(route)
        head=entry.fit_candidates(anchor,x[training],y[training],1,anchor=anchor)["engine"]
        fast=entry.prepare_inference(anchor,head)
        batched=entry.predict(anchor,head,checks)
        scalar=np.asarray([fast(row)for row in checks])
        np.testing.assert_allclose(batched,scalar,atol=1e-8,rtol=1e-10)
        result[route]=dict(max_difference=float(np.max(abs(batched-scalar))),sample_count=len(checks),
                           positive_limit=float(head.get("positive_limit",65.)),
                           lifetime_gate=head.get("positive_gate",np.asarray([])).tolist())
    (OUT/"upper-parity.json").write_text(json.dumps(result,indent=2))


def summarize(routes, seeds=SEEDS, modes=MODES):
    rules = load("engine_rules", PREVIOUS/"objective_rules.py")
    output = {}
    for route in routes:
        for mode in modes:
            rows = []
            for seed in seeds:
                prefix = "fresh-measured" if mode == "fresh" else mode
                path = OUT/route/f"{prefix}-v11-C-{seed}.json"
                if not path.exists():
                    continue
                data = json.loads(path.read_text())
                control = OUT/"v11"/path.name
                if control.is_file():
                    paired = json.loads(control.read_text())
                    for left,right in zip(data["rounds"],paired["rounds"],strict=True):
                        for field in ("stage","stage_id","train_ids","selection_ids","audit_ids","static"):
                            assert left[field] == right[field]
                    assert data["terminal"]["audit_ids"] == paired["terminal"]["audit_ids"]
                    assert data["terminal"]["n"] == paired["terminal"]["n"]
                assert len(data["rounds"]) == 10
                r = rules.replay_scores("C",data["rounds"])
                r = {key:r[key] for key in ("stage_mean","stage_floor","recovery","retention")}
                r.update({key:value for key,value in data["terminal"].items() if key not in ("audit_ids","n")})
                r.update(seed=seed)
                rows.append(r)
            if rows:
                output[f"{mode}/{route}"] = dict(n=len(rows), averages={key:mean(row[key] for row in rows) for key in rows[0] if key != "seed"}, cases=rows)
    (OUT/"summary.json").write_text(json.dumps(output,indent=2))


def matrix(routes,workers):
    def one(spec):
        route,mode,seed=spec
        with (OUT/f"{route}-{mode}-{seed}.log").open("w") as log:
            subprocess.run([sys.executable,"-B",__file__,"case",route,mode,str(seed)],check=True,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"))
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one,[(r,m,s) for r in routes for m in MODES for s in SEEDS]))
    summarize(routes)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("case","independent","matrix","summary","parity"))
    parser.add_argument("items",nargs="*")
    parser.add_argument("--workers",type=int,default=16)
    parser.add_argument("--external",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    provenance = {
        "controller": hashlib.sha256((PREVIOUS/"contest_submission.py").read_bytes()).hexdigest(),
        "benchmark": hashlib.sha256((PREVIOUS/"benchmark.py").read_bytes()).hexdigest(),
        "scoring": hashlib.sha256((PREVIOUS/"objective_rules.py").read_bytes()).hexdigest(),
        "training_sources": {route: hashlib.sha256(training_source(route).encode()).hexdigest() for route in ROUTES},
        "development": list(SEEDS), "forbidden": list(range(601,609)),
        "policy": "Fixed V11 selection. No platform API or hidden examples. Public engine-disjoint audit.",
    }
    (OUT/"study-manifest.json").write_text(json.dumps(provenance,indent=2))
    if args.action=="parity":
        parity()
        return
    if args.action=="case":
        route,mode,seed=args.items
        if route not in ROUTES or mode not in MODES:
            parser.error("Unknown research route or mode")
        run_replay(route,mode,int(seed))
    else:
        routes=args.items or ROUTES
        if any(r not in ROUTES for r in routes):
            parser.error("Unknown route")
        if args.action=="matrix":
            matrix(routes,args.workers)
        elif args.action=="summary":
            summarize(routes)
        else:
            independent(routes,("official","DS01","DS02") if args.external else ("official",))


if __name__=="__main__":
    main()
