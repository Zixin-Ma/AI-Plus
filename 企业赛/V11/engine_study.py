"""Paired engine calibration and public stage-end replay with a fixed V10 controller."""
import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
from statistics import mean, median
import sys
from time import process_time

import numpy as np


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "V10"
OUT = HERE.parent / "work/v11/engine"
OBJECTIVES = ("balanced", "risk", "squared", "entropic")
TRAINING = ("wear", "environment", "wear_mature", "plain_mature")
ROUTES = ("v10", *OBJECTIVES, *TRAINING, "v11")
GROUPS = {
    "fresh-priority": ("fresh", (0, 2, 7, 11, 17, 19)),
    "fresh-additional": ("fresh", (1, 4, 5, 8, 13, 15, 16, 18)),
    "feedback": ("feedback", (0, 5, 13, 16)),
}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prior = load("engine_v10", PREVIOUS / "engine.py")
live = load("engine_v11", HERE / "engine.py")


def _group_calibration(model, head, x, y, objective="balanced"):
    """Fit a bounded regime-specific tail correction and check it on other engines."""
    if len(y) < 24576 + 512 or live._trajectory_tail(y) is None or "group_knots" in head:
        return None
    indices = live.calibration_rows(y)[:12288]
    if len(indices) < 2048:
        return None

    devices = np.r_[0, np.cumsum(~np.isclose(np.diff(y), -1.))][indices]
    partition = (devices * 2654435761) % 5
    train = partition < 3
    if min(train.sum(), (~train).sum()) < 768:
        return None

    raw = x[indices]
    regime = live._regimes(raw, head["centers"])
    prediction = live.predict(model, head, raw)
    error = prediction-y[indices]
    knots = np.unique(np.quantile(prediction[train], (.08, .28, .50, .72, .92)))
    if len(knots) != 5:
        return None
    interpolation = np.column_stack([np.interp(prediction, knots, row) for row in np.eye(len(knots))])
    regimes = len(head["centers"])
    indicators = np.eye(regimes)[regime]
    interactions = (indicators[:, :, None] * interpolation[:, None, :]).reshape(len(indices), -1)
    basis = np.column_stack((interpolation, interactions))

    group_count = np.bincount(devices[train], minlength=devices.max()+1)
    weights = 1. / np.sqrt(group_count[devices[train]])
    selected = error[train]
    if objective == "risk":
        # Temper the exact exponent to keep one mis-specified trajectory from setting the offsets.
        severity = np.exp(np.clip(np.maximum(selected/10., -selected/13.)/2.5, 0., 4.))
        for side in (selected > 0., selected <= 0.):
            if side.any():
                severity[side] /= np.average(severity[side], weights=weights[side])
        weights *= .35 + .65 * severity
    elif objective == "balanced":
        severity = np.exp(np.clip(np.maximum(selected/10., -selected/13.)/3.5, 0., 3.))
        for side in (selected > 0., selected <= 0.):
            if side.any():
                severity[side] /= np.average(severity[side], weights=weights[side])
        weights *= .68 + .32 * severity
    weights /= weights.sum()
    design = basis[train]
    penalty = np.r_[np.full(len(knots), .018), np.full(regimes * len(knots), .030)]
    gram = design.T @ (design*weights[:, None]) + np.diag(penalty)
    ordinary = (weights*selected) @ design
    if objective == "entropic":
        side = np.where(selected >= 0., 1., -1.)
        divisor = np.where(selected >= 0., 10., 13.)
        scaled = np.maximum(selected/10., -selected/13.)/1.8
        tail_weight = np.exp(np.minimum(scaled, np.quantile(scaled, .998))) * weights
        total = (tail_weight*side/divisor) @ design / (tail_weight/divisor).sum()
        direction = np.linalg.solve(gram, -(.35*ordinary+11.*total))
        # Keep ordinary error and early maintenance risk as first-order controls.
        critical = y[indices[train]] <= 30.
        late = critical & (selected > 0.)
        cautious = (tail_weight*late) @ design / max(1.e-12, (tail_weight*late).sum())
        normals = [ordinary, cautious]
    elif objective == "balanced":
        direction = np.linalg.solve(gram, -ordinary)
        # Decrease both cost tails and the ordinary error in a common trust region.
        normals = [ordinary]
        for sign, divisor in ((1., 10.), (-1., 13.)):
            extent = sign*selected/divisor
            magnitudes = np.where(extent > 0., np.exp(np.minimum(extent, np.quantile(extent, .996))), 0.)
            stressed = (sign*magnitudes*weights) @ design / max(1., (magnitudes*weights).sum())
            normals.append(stressed)
    else:
        direction = np.linalg.solve(gram, -ordinary)
        normals = []
    if normals:
        duals = np.linalg.solve(gram, np.asarray(normals).T).T
        for _ in range(12):
            for normal, dual in zip(normals, duals):
                direction -= max(0., normal @ direction)*dual/max(1.e-12, normal @ dual)

    already = direction[:len(knots)]
    offsets = already + direction[len(knots):].reshape(regimes, len(knots))
    offsets /= max(1., np.max(abs(offsets))/6.)
    impact = np.einsum("ij,ij->i", interpolation, offsets[regime])
    check = ~train
    old = error[check]
    validation_domains = regime[check]
    counts = np.bincount(validation_domains, minlength=regimes)
    variance = np.bincount(validation_domains, weights=old**2, minlength=regimes)
    severity = np.expm1(np.maximum(np.c_[old/10., -old/13.], 0.))
    max_tail = severity.sum(axis=0)
    target = y[indices[check]]
    critical = target <= 30.
    direction_limit = 1.10 if objective == "entropic" else 1.02
    for fraction in (1., .5, .25):
        updated = np.maximum(0., prediction[check]+fraction*impact[check])-target
        new_loss = (updated**2).mean()
        if new_loss > 1.001 * (old**2).mean():
            continue
        by_domain = np.bincount(validation_domains, weights=updated**2, minlength=regimes)
        if np.any((counts > 80) & (by_domain > 1.015 * variance)):
            continue
        tail = np.expm1(np.maximum(np.c_[updated/10., -updated/13.], 0.))
        if np.any(tail.sum(axis=0) > direction_limit*max_tail) or tail.sum() >= .98*max_tail.sum():
            continue
        if objective == "entropic" and tail[critical,0].sum() > 1.003*severity[critical,0].sum():
            continue
        # Both held-out engine sets must retain their ordinary error and total tail cost.
        for split in (partition[check] == 3, partition[check] == 4):
            if (split.sum() < 256 or (updated[split]**2).sum() > 1.004*(old[split]**2).sum()
                    or tail[split].sum() > 1.03*severity[split].sum()):
                break
        else:
            return dict(head, group_knots=knots, group_offsets=offsets*fraction)
    return None



def study_predict(model, head, rows):
    prediction = live.predict(model, head, rows)
    if "group_knots" in head:
        groups = live._regimes(rows, head["centers"])
        for group in np.unique(groups):
            take = groups == group
            prediction[take] = np.maximum(0., prediction[take] + np.interp(
                prediction[take], head["group_knots"], head["group_offsets"][group]))
    return prediction


def study_inference(model, head):
    predictor = live.prepare_inference(model, head)
    if "group_knots" not in head:
        return predictor

    def one(row):
        prediction = predictor(row)
        group = live._regimes(row[np.newaxis], head["centers"])[0]
        return max(0., prediction + float(np.interp(
            prediction, head["group_knots"], head["group_offsets"][group])))

    return one


def choices(route, model, x, y, index, previous=None, stable_release=False, anchor=None):
    if route == "v11":
        return live.fit_candidates(model, x, y, index, previous, stable_release, anchor)
    if route in ("wear", "environment"):
        return live.fit_candidates(model, x, y, index, previous, stable_release, anchor, training=route)
    if route in ("wear_mature", "plain_mature"):
        take = (
            (remaining := live._trajectory_tail(y)) is not None
            and remaining < .12
            and not (previous and "early_origin" in previous)
            and not stable_release
        )
        if take and route == "wear_mature":
            return live.fit_candidates(model, x, y, index, previous, stable_release, anchor, training="wear")
        if take and route == "plain_mature":
            return {"engine": live._fit_plain(model,x,y,False)}
        return prior.fit_candidates(model, x, y, index, previous, stable_release, anchor)
    options = prior.fit_candidates(model, x, y, index, previous, stable_release, anchor)
    if route == "v10":
        return options
    # Preserve the original menu in research runs. Compare the actual calibrated
    # prediction after its anchor blend, plus the original readout as a control.
    key = "engine" if "engine" in options else "engine_1"
    extra = _group_calibration(model, options[key], x, y, route)
    if extra is not None:
        options["engine_group"] = extra
    return options


def replay(route, mode, seed):
    if seed not in range(20):
        raise ValueError("Only development streams may enter the calibration study")
    sys.path.insert(0, str(PREVIOUS))
    import benchmark
    import engine as entry

    entry.fit_candidates = lambda *args, **kwargs: choices(route, *args, **kwargs)
    entry.predict = study_predict
    entry.prepare_inference = study_inference
    benchmark.OUT = OUT / route
    benchmark.run("C", "v10", seed, mode, review="measured" if mode == "fresh" else "controlled")


def metrics(error):
    return dict(
        rmse=float(np.sqrt(np.mean(error**2))),
        mae=float(np.mean(abs(error))),
        nasa_over=float(np.expm1(np.maximum(error/10., 0.)).sum()),
        nasa_under=float(np.expm1(np.maximum(-error/13., 0.)).sum()),
    )


def independent():
    sys.path.insert(0, str(PREVIOUS))
    laboratory = load("engine_public_data", HERE.parent / "V9/engine_study.py")
    results = {}
    for data, cutoff, stable in (
        ("official", .55, False), ("official", .55, True), ("official", .80, False),
        ("official", .96, False), ("official", 1., False), ("official", 1., True),
        ("DS01", 1., False), ("DS02", 1., False),
    ):
        x, y, audit, age, _, _, anchor = laboratory.evaluation_data(data)
        eligible = ~audit & (age <= cutoff)
        release_x, release_y = x[eligible], y[eligible]
        test_x, test_y = x[audit], y[audit]
        sample = test_x[np.linspace(0, len(test_x)-1, 600, dtype=int)]
        boundary = sample[:24].copy()
        boundary[:, [-3, -1]] = np.rint(boundary[:, [-3, -1]]) + .5
        checks = np.concatenate((sample, boundary))
        parent = None
        if stable:
            earlier = prior.fit_candidates(anchor, release_x, release_y, 1, anchor=anchor)
            parent = list(earlier.values())[-1]
        index = 2 if stable else 1
        begin = process_time()
        baseline = prior.fit_candidates(anchor, release_x, release_y, index, parent, stable, anchor)
        selection = "engine" if "engine" in baseline else "engine_1"
        candidates = dict(baseline)
        fit_time = {"v10": process_time()-begin}
        for objective in OBJECTIVES:
            begin = process_time()
            updated = _group_calibration(anchor, baseline[selection], release_x, release_y, objective)
            fit_time[objective] = process_time()-begin
            if updated is not None:
                candidates[objective] = updated
        for route in (*TRAINING, "v11"):
            begin = process_time()
            alternate = choices(route, anchor, release_x, release_y, index, parent, stable, anchor)
            fit_time[route] = process_time()-begin
            candidates[f"{route}-{selection}"] = alternate[selection]
            if selection != "engine":
                candidates[f"{route}-engine_0"] = alternate["engine_0"]

        reference = choices("wear_mature", anchor, release_x, release_y, index, parent, stable, anchor)
        production = {name: candidates[f"v11-{name}"] for name in baseline}
        for name in production:
            np.testing.assert_array_equal(live.predict(anchor, production[name], checks),
                                          live.predict(anchor, reference[name], checks))
            if stable or data != "official" or cutoff <= .80:
                np.testing.assert_array_equal(live.predict(anchor, production[name], checks),
                                              prior.predict(anchor, baseline[name], checks))

        def evaluate(head):
            fast = study_inference(anchor, head)
            np.testing.assert_allclose(study_predict(anchor, head, checks),
                                       [fast(row) for row in checks], atol=1e-8, rtol=1e-10)
            elapsed = []
            for _ in range(5):
                start = process_time()
                for row in sample:
                    fast(row)
                elapsed.append(1.e6*(process_time()-start)/len(sample))
            error = study_predict(anchor, head, test_x)-test_y
            return dict(**metrics(error), scalar_us=median(elapsed),
                        bytes=sum(np.asarray(value).nbytes for value in head.values()))

        results[f"{data}/{cutoff}/{stable}"] = {
            "train": len(release_y), "test": len(test_y), "selected_head": selection,
            "cpu_seconds": fit_time, "heads": {name: evaluate(head) for name, head in candidates.items()},
        }
    (OUT / "independent.json").write_text(json.dumps(results, indent=2))



def paired_uncertainty():
    """Measure paired uncertainty by resampling whole engines, not individual cycles."""
    sys.path.insert(0, str(PREVIOUS))
    laboratory = load("engine_public_data", HERE.parent / "V9/engine_study.py")
    x, y, audit, age, units, _, anchor = laboratory.evaluation_data("official")
    unit_key = units[audit]
    _, engines = np.unique(unit_key, return_inverse=True)
    groups = int(engines.max())+1
    draws = np.random.default_rng(2711).integers(groups, size=(2000, groups))
    sizes = np.bincount(engines)
    volume = sizes[draws].sum(1)
    report = {}
    for cutoff in (.96, 1.):
        use = ~audit & (age <= cutoff)
        errors = {}
        for name, module in (("v10", prior), ("v11", live)):
            head = module.fit_candidates(anchor, x[use], y[use], 1, anchor=anchor)["engine"]
            errors[name] = module.predict(anchor, head, x[audit])-y[audit]
        original, updated = errors["v10"], errors["v11"]
        aggregates = lambda series: np.bincount(engines, weights=series)[draws].sum(1)
        squared = np.sqrt(aggregates(updated**2)/volume)-np.sqrt(aggregates(original**2)/volume)
        old_nasa = np.expm1(np.maximum(original/10.,-original/13.))
        new_nasa = np.expm1(np.maximum(updated/10.,-updated/13.))
        tail = aggregates(new_nasa)/aggregates(old_nasa)-1.
        phase_mask = y[audit] <= 30.
        report[str(cutoff)] = dict(
            devices=groups, rmse_delta_ci=np.quantile(squared,(.025,.975)).tolist(),
            nasa_ratio_ci=np.quantile(tail,(.025,.975)).tolist(), metric={k:metrics(e) for k,e in errors.items()},
            true_30_cycles={k:metrics(e[phase_mask]) for k,e in errors.items()},
        )
    (OUT / "paired-uncertainty.json").write_text(json.dumps(report, indent=2))


def stage_summary(routes):
    rules = load("engine_score_rules", PREVIOUS / "objective_rules.py")
    report = {}
    for cohort, (mode, seeds) in GROUPS.items():
        fingerprints = {}
        statistics = defaultdict(list)
        for seed in seeds:
            for route in routes:
                if mode == "fresh":
                    name = f"fresh-measured-v10-C-{seed}.json"
                else:
                    name = f"feedback-v10-C-{seed}.json"
                path = OUT / route / name
                if not path.is_file():
                    continue
                run = json.loads(path.read_text())
                rounds = run["rounds"]
                score = rules.replay_scores("C", rounds)
                stage_rows = [rounds[r["round"]-1] for r in score["endpoints"]]
                fingerprint = [(r["stage"], r["train_ids"], r["selection_ids"], r["audit_ids"], r["static"])
                               for r in rounds]
                if fingerprints.setdefault(seed, fingerprint) != fingerprint:
                    raise ValueError(f"Public splits changed for {mode}/{seed}")
                statistics[route].append(dict(
                    seed=seed, floor=score["stage_floor"], average=score["stage_mean"],
                    positive=int(score["positive_floor"]), recovery=score["recovery"],
                    retention=score["retention"], nasa=mean(r["nasa_mean"] for r in stage_rows),
                    cpu=sum(r["cpu"] for r in rounds),
                    picked=sum(r["head_family"] == "engine_group" and r["deployed"] == "candidate"
                               for r in rounds),
                ))
        paired = set.intersection(*(set(row["seed"] for row in statistics[r]) for r in routes))
        report[cohort] = {}
        for route in routes:
            values = [r for r in statistics[route] if r["seed"] in paired]
            if values:
                summary = {field: mean(r[field] for r in values) for field in values[0] if field != "seed"}
                report[cohort][route] = dict(**summary, seeds=sorted(paired), streams=values)
    (OUT / ("stages-" + "-".join(routes) + ".json")).write_text(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("stages")
    report.add_argument("routes", choices=ROUTES, nargs="+")
    run = commands.add_parser("replay")
    run.add_argument("route", choices=ROUTES)
    run.add_argument("mode", choices=("fresh", "feedback"))
    run.add_argument("seed", type=int)
    commands.add_parser("independent")
    commands.add_parser("paired")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command == "replay":
        replay(args.route, args.mode, args.seed)
    elif args.command == "stages":
        stage_summary(args.routes)
    elif args.command == "independent":
        independent()
    else:
        paired_uncertainty()


if __name__ == "__main__":
    main()
