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
OBJECTIVES = ("balanced", "risk", "squared")
TRAINING = ("wear", "environment")
ROUTES = ("v10", *OBJECTIVES, *TRAINING, "v11")
GROUPS = {
    "fresh": (0, 2, 7, 11, 17, 19, 1, 4, 5, 8, 13, 15, 16, 18),
    "feedback": (0, 5, 13, 16),
}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prior = load("engine_v10", PREVIOUS / "engine.py")
live = load("engine_v11", HERE / "engine.py")


def choices(route, model, x, y, index, previous=None, stable_release=False, anchor=None):
    if route == "v11":
        return live.fit_candidates(model, x, y, index, previous, stable_release, anchor)
    if route in TRAINING:
        return live.fit_candidates(model, x, y, index, previous, stable_release, anchor, training=route)
    options = prior.fit_candidates(model, x, y, index, previous, stable_release, anchor)
    if route == "v10":
        return options
    # Preserve the original menu in research runs. Compare the actual calibrated
    # prediction after its anchor blend, plus the original readout as a control.
    key = "engine" if "engine" in options else "engine_1"
    extra = live._group_calibration(model, options[key], x, y, route)
    if extra is not None:
        options["engine_group"] = extra
    return options


def replay(route, mode, seed):
    import sys
    if seed not in range(20):
        raise ValueError("Only development streams may enter the calibration study")
    sys.path.insert(0, str(PREVIOUS))
    import benchmark
    import engine as entry

    entry.fit_candidates = lambda *args, **kwargs: choices(route, *args, **kwargs)
    entry.predict = live.predict
    entry.prepare_inference = live.prepare_inference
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
        earlier = prior.fit_candidates(anchor, release_x, release_y, 1, anchor=anchor)
        parent = list(earlier.values())[-1] if stable else None
        index = 2 if stable else 1
        begin = process_time()
        baseline = prior.fit_candidates(anchor, release_x, release_y, index, parent, stable, anchor)
        selection = "engine" if "engine" in baseline else "engine_1"
        candidates = dict(baseline)
        fit_time = {"v10": process_time()-begin}
        for objective in OBJECTIVES:
            begin = process_time()
            updated = live._group_calibration(anchor, baseline[selection], release_x, release_y, objective)
            fit_time[objective] = process_time()-begin
            if updated is not None:
                candidates[objective] = updated
        for route in TRAINING:
            begin = process_time()
            alternate = choices(route, anchor, release_x, release_y, index, parent, stable, anchor)
            fit_time[route] = process_time()-begin
            candidates[f"{route}-{selection}"] = alternate[selection]
            if selection != "engine":
                candidates[f"{route}-engine_0"] = alternate["engine_0"]

        def evaluate(head):
            fast = live.prepare_inference(anchor, head)
            np.testing.assert_allclose(live.predict(anchor, head, checks),
                                       [fast(row) for row in checks], atol=1e-8, rtol=1e-10)
            elapsed = []
            for _ in range(5):
                start = process_time()
                for row in sample:
                    fast(row)
                elapsed.append(1.e6*(process_time()-start)/len(sample))
            error = live.predict(anchor, head, test_x)-test_y
            return dict(**metrics(error), scalar_us=median(elapsed),
                        bytes=sum(np.asarray(value).nbytes for value in head.values()))

        results[f"{data}/{cutoff}/{stable}"] = {
            "train": len(release_y), "test": len(test_y), "selected_head": selection,
            "cpu_seconds": fit_time, "heads": {name: evaluate(head) for name, head in candidates.items()},
        }
    (OUT / "independent.json").write_text(json.dumps(results, indent=2))


def stage_summary(routes):
    rules = load("engine_score_rules", PREVIOUS / "objective_rules.py")
    report = {}
    for mode, seeds in GROUPS.items():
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
        report[mode] = {}
        for route in routes:
            values = [r for r in statistics[route] if r["seed"] in paired]
            if values:
                summary = {field: mean(r[field] for r in values) for field in values[0] if field != "seed"}
                report[mode][route] = dict(**summary, seeds=sorted(paired), streams=values)
    (OUT / "stages.json").write_text(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("stages")
    report.add_argument("routes", choices=ROUTES, nargs="+")
    run = commands.add_parser("replay")
    run.add_argument("route", choices=ROUTES)
    run.add_argument("mode", choices=GROUPS)
    run.add_argument("seed", type=int)
    commands.add_parser("independent")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command == "replay":
        replay(args.route, args.mode, args.seed)
    elif args.command == "stages":
        stage_summary(args.routes)
    else:
        independent()


if __name__ == "__main__":
    main()
