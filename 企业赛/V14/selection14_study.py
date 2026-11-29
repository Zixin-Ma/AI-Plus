"""Compare C release rules with the exact V12 learner on old public splits.

Usage is restricted to public development cases already examined before V14.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / "work" / "v14" / "controller"
REFERENCE = HERE.parent / "V12"
DEVELOPMENT = (*range(20), *range(501, 509), *range(601, 609))
MODES = ("anchored", "feedback", "transfer", "fresh")
ROUTES = ("base", "fixed-tail", "stage-tail", "stage-floor", "ranked")
METRICS = ("stage_mean", "stage_floor", "recovery", "spaced_recovery", "retention",
           "terminal_rmse", "terminal_nasa", "late_nasa", "early_nasa", "cpu_seconds")
MATCHED = ("stage", "audit_ids", "selection_ids", "train_ids", "static")


def previous_stage_tail(history, parent_id, stage_id):
    """Last recorded risk of this same deployed artifact on an earlier stage."""
    if not stage_id:
        return None
    for record in reversed(history):
        if record.get("selected_artifact_id") != parent_id:
            continue
        config = record.get("configuration") or {}
        prior_stage = record.get("stage_id") or config.get("stage_id")
        if not prior_stage or prior_stage == stage_id:
            continue
        selected = config.get("deployed")
        score = config.get("scores", {}).get(selected, {})
        value = score.get("tail_log_risk")
        if value is not None and math.isfinite(value):
            return float(value)
    return None


def extension(route, parent, candidate, earlier_tail):
    """A bounded alternative for candidates that fail the original release rule."""
    fields = {"primary", "floor", "worst", "tail_log_risk"}
    if not fields <= parent.keys() or not fields <= candidate.keys():
        return False
    difference = (parent["primary"] - candidate["primary"]) / max(1., parent["primary"])
    floor = candidate["floor"] - parent["floor"]
    tail = parent["tail_log_risk"] - candidate["tail_log_risk"]
    if candidate.get("memory_loss", 1.) > .02 or candidate.get("release_movement", 1.) > .15:
        return False
    if route == "fixed-tail":
        # An unconditional threshold ablation with the V12 RMSE and floor allowance.
        return tail >= .08 and difference >= -.005 and floor >= -.025
    downside = candidate.get("paired_tail", -1.)
    worst = (parent["worst"] - candidate["worst"]) / max(1., parent["worst"])
    if route == "stage-tail":
        return (earlier_tail is not None and parent["tail_log_risk"]-earlier_tail >= .20
                and tail >= .075 and difference >= -.0015 and floor >= -.004
                and worst >= -.004 and downside >= -.012)
    if route == "stage-floor":
        return (floor >= .0045 and difference >= -.00125 and tail >= 0.
                and worst >= -.003 and downside >= -.01)
    return False


class OperatingRisk:
    """Support-weighted lower quartile of paired gains within regime-by-life strata."""

    def __init__(self, key, train, x, y, parent, mode):
        if key != "C":
            raise ValueError("The operating panel is defined only for C.")
        settings = np.rint(x[:, [-3,-1]])
        unique_settings, group = np.unique(settings, return_inverse=True, axis=0)
        borders = np.unique(np.quantile(parent[:, 0], [.25, .50, .75]))
        life = np.searchsorted(borders, parent[:, 0])
        cells = group * (len(borders) + 1) + life
        count = np.bincount(cells, minlength=len(unique_settings) * (len(borders) + 1))
        self.active = count >= 32
        self.cells = cells
        self.y = y
        base_squared = (parent[:, 0] - y) ** 2
        self.base = np.bincount(cells, weights=base_squared, minlength=len(count))
        self.prior = 24. * max(1., base_squared.mean())

    def score(self, prediction):
        if not self.active.any():
            return 0.
        squared = (prediction[:, 0] - self.y) ** 2
        current = np.bincount(self.cells, weights=squared, minlength=len(self.base))
        gain = 1. - np.sqrt((current[self.active] + self.prior) /
                            (self.base[self.active] + self.prior))
        weakest = (len(gain) + 3) // 4
        return float(np.partition(gain, weakest-1)[:weakest].mean())


def case_path(root, mode, route, seed):
    prefix = "fresh-measured" if mode == "fresh" else mode
    return root / route / f"{prefix}-v12-C-{seed}.json"


def run_case(root, mode, route, seed):
    # Prepending V12 binds its frozen engine, guard, controller and benchmark
    # even while other V14 production files are being edited.
    sys.path.insert(0, str(REFERENCE))
    import benchmark
    import contest_submission as harness

    previous_train = harness.train
    previous_eligible = harness.eligible
    previous_finish = benchmark.PublicRound.finish
    states = []
    previous = None

    def train(round_request):
        nonlocal previous
        previous = previous_stage_tail(round_request.history(), round_request.parent.artifact_id,
                                      getattr(round_request, "stage_id", ""))
        return previous_train(round_request)

    def eligible(key, parent, candidate):
        return (previous_eligible(key, parent, candidate)
                or (key == "C" and extension(route, parent, candidate, previous)))

    def finish(round_request, **record):
        cfg = record["configuration"]
        scores = cfg.get("scores", {})
        parent, candidate = scores.get("parent", {}), scores.get("candidate", {})
        base_additional = bool(parent and candidate and not previous_eligible("C", parent, candidate)
                               and extension(route, parent, candidate, previous))
        states.append({"prior_risk":previous, "base_allowed":previous_eligible("C",parent,candidate),
                       "additional":base_additional, "selected":cfg.get("deployed"),
                       "paired_tail":candidate.get("paired_tail")})
        return previous_finish(round_request, **record)

    if route == "ranked":
        harness.guard.PairedRisk = OperatingRisk
    elif route != "base":
        harness.train, harness.eligible = train, eligible
    benchmark.PublicRound.finish = finish
    benchmark.OUT = root / route
    benchmark.run("C", "v12", seed, mode, profile=True,
                  review="measured" if mode == "fresh" else "controlled")
    path = case_path(root, mode, route, seed)
    result = json.loads(path.read_text(encoding="utf-8"))
    result["stage_policy"] = states
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")


def summarize(root, modes, routes, seeds):
    sys.path.insert(0, str(REFERENCE))
    from objective_rules import replay_scores

    def load(path):
        return json.loads(path.read_text(encoding="utf-8"))

    def scores(data):
        quality = replay_scores("C", data["rounds"])
        end = data["terminal"]
        return {k:quality[k] for k in METRICS[:5]} | dict(
            terminal_rmse=end["primary"], terminal_nasa=end["nasa_per_row"],
            late_nasa=end["late_nasa_per_row"], early_nasa=end["early_nasa_per_row"],
            cpu_seconds=sum(r["cpu"] for r in data["rounds"]))

    source = ROOT_V12 / "replay"
    summary = {}
    for mode in modes:
        for route in routes:
            rows, baseline, events = [], [], []
            for seed in seeds:
                case = load(case_path(root, mode, route, seed))
                reference_path = case_path(root, mode, "base", seed)
                if not reference_path.is_file():
                    reference_path = source / case_path(root, mode, "base", seed).name
                ref = load(reference_path)
                assert len(case["rounds"]) == len(ref["rounds"]) == 10
                for observed, previous in zip(case["rounds"], ref["rounds"], strict=True):
                    assert all(observed[k] == previous[k] for k in MATCHED), (mode,route,seed)
                assert (case["terminal"]["n"], case["terminal"]["audit_ids"]) == (
                    ref["terminal"]["n"], ref["terminal"]["audit_ids"])
                rows.append(scores(case))
                baseline.append(scores(ref))
                events.append([i for i,row in enumerate(case["stage_policy"],1) if row["additional"]])
            rng = np.random.default_rng(39001)
            draws = rng.integers(0,len(seeds),(2000,len(seeds)))
            delta = {k:np.asarray([r[k]-b[k] for r,b in zip(rows,baseline,strict=True)]) for k in METRICS}
            summary[mode+"/"+route] = dict(
                base={k:mean(r[k]for r in baseline)for k in METRICS},
                candidate={k:mean(r[k]for r in rows)for k in METRICS},
                delta={k:float(d.mean())for k,d in delta.items()},
                paired_resampling={k:np.quantile(d[draws].mean(axis=1), [.025,.975]).tolist() for k,d in delta.items()},
                per_seed=[dict(seed=i, added_admissions=e, delta={k:float(delta[k][j])for k in METRICS})
                          for j,(i,e) in enumerate(zip(seeds,events,strict=True))])
    (root/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return summary


ROOT_V12 = HERE.parent / "work" / "v12"


def external():
    """Native N-CMAPSS release diagnostics with whole-engine outer and validation units."""
    sys.path.insert(0, str(REFERENCE))
    import contest_submission as harness
    import engine
    import guard
    from objective_rules import replay_scores

    cached = {
        "DS01": HERE.parent / "work/v9/engine/DS01-sample.npz",
        "DS02": HERE.parent / "work/engine/external.npz",
    }
    results = {}
    cuts = (.55, .70, .85, 1.)
    for name, file in cached.items():
        with np.load(file, allow_pickle=False) as source:
            sensors, settings, y = source["sensors"], source["settings"], source["y"].ravel()
            unit, cycle = (source["identity"][:, :2].T if name == "DS01"
                           else (source["unit"], source["cycle"]))
        units = np.unique(unit)
        age = np.zeros(len(y))
        for u in units:
            ix = unit == u
            steps = cycle[ix]
            age[ix] = (steps - steps.min() + .5) / (np.ptp(steps) + 1.)
        for split in range(3):
            # Two untouched engines and one separate validation engine per fold.
            test_ids = units[2*split:2*split+2]
            validation_id = units[(2*split+3) % len(units)]
            test, valid = np.isin(unit, test_ids), unit == validation_id
            train = ~(test | valid)
            first = train & (age <= cuts[0])
            altitude = np.searchsorted(np.quantile(settings[first,0], [.25,.50,.75]), settings[:,0])
            mach = settings[:,1] > np.median(settings[first,1])
            x = np.column_stack((sensors, settings, altitude, settings[:,1], mach))
            model = harness.Model("regression", [str(i) for i in range(x.shape[1])], [],
                                  x[first], y[first], hidden=32, seed=42, batch_size=256)
            model.fit(x[first], y[first], 15)
            audited = x[test]
            target = y[test]
            slabs = np.searchsorted(cuts, age[test])
            static = model.predict(audited).reshape(-1)
            static_phases = [float(np.sqrt(np.mean((static[slabs==i]-target[slabs==i])**2)))
                             for i in range(len(cuts))]
            states = {"initial": (None,1.)}
            proposals = {}
            cohort = {}

            def predictions(state, xx, bare=None):
                head, weight = states[state]
                base = model.predict(xx).reshape(-1) if bare is None else bare
                if head is None:
                    return base[:, None]
                return (weight * engine.predict(model, head, xx) + (1.-weight) * base)[:, None]

            for route in ROUTES:
                state = "initial"
                prior_tail = None
                rounds = []
                additional = 0
                for i, cutoff in enumerate(cuts):
                    xx = x[train & (age <= cutoff)]
                    yy = y[train & (age <= cutoff)]
                    released = valid & (age <= cutoff)
                    xv, yv = x[released], y[released]
                    zs = model.predict(xv).reshape(-1, 1)
                    settings_id = [str(tuple(v)) for v in np.rint(xv[:, [-3,-1]])]
                    panel = guard.Panel("C", yv, settings_id)
                    baseline = panel.score(zs)
                    incumbent = predictions(state,xv,zs[:,0])
                    risk_panel = (OperatingRisk if route == "ranked" else guard.PairedRisk)(
                        "C", xx, xv, yv, incumbent, "relative")
                    probe = np.linspace(0,len(yy)-1,min(768,len(yy)),dtype=int)
                    probe_label = yy[probe]
                    bins = np.searchsorted(np.unique(np.quantile(probe_label,[.25,.50,.75])),probe_label)

                    def group_probe(pred):
                        error = (pred[:,0]-probe_label)**2
                        return np.array([np.sqrt(error[bins==g].mean()) for g in np.unique(bins)])

                    px = xx[probe]
                    old_error = group_probe(predictions(state,px))

                    def measures(pred, memory_loss=0.):
                        groups = panel.score(pred)
                        return dict(primary=float(np.sqrt(np.mean((pred[:,0]-yv)**2))),
                                    worst=max(v[0] for v in groups.values()),
                                    floor=guard.relative_floor("C", groups, baseline),
                                    tail_log_risk=guard.log_nasa_cost(yv,pred),
                                    memory_loss=memory_loss, release_movement=0.,
                                    paired_tail=risk_panel.score(pred))

                    before = measures(incumbent)
                    key = (i,state)
                    if key not in proposals:
                        new = engine.fit_candidates(model, xx, yy, i+1,
                                     previous=states[state][0], stable_release=False, anchor=model)
                        ids = []
                        for head_name, head in new.items():
                            for weight in (1.,.85):
                                tag = f"{i}/{state}/{head_name}/{weight}"
                                states[tag] = head, weight
                                ids.append(tag)
                        proposals[key] = ids
                    ranked = []
                    for claim in proposals[key]:
                        measure = measures(predictions(claim, xv, zs[:,0]),
                            float(np.max(group_probe(predictions(claim,px))-old_error) /
                                  max(1.,model.meta["target_scale"])))
                        base_ok = harness.eligible("C", before, measure)
                        new_ok = not base_ok and extension(route,before,measure,prior_tail)
                        if base_ok or new_ok:
                            overall = (before["primary"] - measure["primary"]) / max(1., before["primary"])
                            tail = float(np.clip(before["tail_log_risk"]-measure["tail_log_risk"],-2.,2.))
                            utility = overall + .025 * tail + .35 * measure["paired_tail"]
                            ranked.append((utility, claim, measure, new_ok))
                    if ranked:
                        _, state, after, new_ok = max(ranked,key=lambda v:v[0])
                        additional += new_ok
                    else:
                        after = before
                    prior_tail = after["tail_log_risk"]
                    err = predictions(state,audited)[:,0] - target
                    actual = [float(np.sqrt(np.mean(err[slabs==j]**2))) for j in range(len(cuts))]
                    gain = [1.-b/a for a,b in zip(static_phases,actual,strict=True)]
                    rounds.append(dict(round=i+1,stage=i,static=static_phases,metrics=actual,
                                       stage_gain=gain[i],gains=gain))
                quality = replay_scores("C",rounds)
                cohort[route] = {k:quality[k] for k in METRICS[:5]} | dict(
                   admitted=additional, terminal_rmse=float(np.sqrt(np.mean(err**2))),
                   terminal_nasa=float(np.mean(np.expm1(np.maximum(err/10.,-err/13.)))),
                   late_nasa=float(np.mean(np.expm1(np.maximum(0.,err/10.)))),
                   early_nasa=float(np.mean(np.expm1(np.maximum(0.,-err/13.)))))
            results[f"{name}/{split}"] = dict(test_units=test_ids.tolist(), validation_unit=float(validation_id),
                                             rows_by_stage=np.bincount(slabs).tolist(), measures=cohort)
    (WORK/"native_external.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    for split,row in results.items():
        print(split,{key:round(x["stage_floor"],5) for key,x in row["measures"].items()},flush=True)


def receipt():
    """Fixed-parent counterfactual on the archived V12 trial's visible metrics."""
    sys.path.insert(0, str(REFERENCE))
    from contest_submission import eligible

    source = ROOT_V12 / "platform-trial" / "report.json"
    archive = json.loads(source.read_text(encoding="utf-8"))
    engine = next(d for d in archive["report"]["workspace_report"]["datasets"] if d["key"] == "C")
    history = []
    rows = []
    for row in engine["rounds"]:
        config = row["configuration"]
        scores = config["scores"]
        parent, candidate = scores["parent"], scores["candidate"]
        risk = previous_stage_tail(history, row["parent_artifact_id"], row["stage_id"])
        base = eligible("C",parent,candidate)
        assert base == candidate["allowed"]
        nasa_parent = math.expm1(parent["tail_log_risk"])
        nasa_candidate = math.expm1(candidate["tail_log_risk"])
        rows.append(dict(round=row["round_index"], stage=row["stage_id"], base=base,
            additional={route:bool(not base and extension(route,parent,candidate,risk))
                         for route in ROUTES[1:] if route != "ranked"},
            incumbent_rmse=parent["primary"], candidate_rmse=candidate["primary"],
            incumbent_nasa_per_row=nasa_parent, candidate_nasa_per_row=nasa_candidate,
            incumbent_log_growth=(parent["tail_log_risk"]-risk) if risk is not None else None))
        history.append(row)
    (WORK/"archived_receipt.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    for row in rows:
        print(row["round"],row["base"],row["additional"],flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case",nargs=3)
    parser.add_argument("--external",action="store_true")
    parser.add_argument("--receipt",action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", choices=DEVELOPMENT, default=(601,603,605,607))
    parser.add_argument("--mode", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--route", nargs="+", choices=ROUTES, default=ROUTES)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--study",default="pilot", choices=("pilot","extension","split-check","ranking"))
    args = parser.parse_args()
    if args.external:
        external()
        return
    if args.receipt:
        receipt()
        return
    root = WORK / args.study
    if args.case:
        mode,route,raw_seed = args.case
        seed = int(raw_seed)
        if mode not in MODES or route not in ROUTES or seed not in DEVELOPMENT:
            parser.error("Only registered older public development cases are available.")
        run_case(root, mode, route, seed)
        return
    logs = root/"logs"
    logs.mkdir(exist_ok=True,parents=True)
    env = dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",BASELINE_CPU_THREADS="1")
    def launch(case):
        target = case_path(root,*case)
        if target.is_file():
            trial = json.loads(target.read_text(encoding="utf-8"))
            if len(trial.get("stage_policy",[])) == 10:
                return
        with (logs/("-".join(map(str,case))+".log")).open("w") as log:
            cmd = [sys.executable,"-B",__file__,"--case",*map(str,case),"--study",args.study]
            subprocess.run(cmd,env=env,stdout=log,stderr=log,check=True)
    cases=[(mode,route,seed) for mode in args.mode for seed in args.seeds for route in args.route]
    with ThreadPoolExecutor(args.workers) as executor:
        list(executor.map(launch,cases))
    summary=summarize(root,args.mode,args.route,args.seeds)
    for name,item in summary.items():
        print(name, {key:round(item["delta"][key],6) for key in METRICS}, flush=True)


if __name__=="__main__":
    main()
