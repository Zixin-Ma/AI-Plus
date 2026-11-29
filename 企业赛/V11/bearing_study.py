"""Paired public development replay for bearing calibration and device holdouts."""

import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
VERSIONS = HERE.parent
BASE = VERSIONS / "V10"
OUT = VERSIONS / "work/v11/bearing"
OUT.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(BASE))

import bearing
import benchmark
import contest_submission
import objective_rules


MODES = ("v10", "local", "robust", "anchor", "clamp", "hybrid", "brake", "gap", "target", "opening-brake", "opening-gapped", "opening-target")
DEVELOPMENT_SEEDS = tuple(range(20))
PANELS = ("floor-panel", "physical-panel", "paired-panel", "paired-window")


def load(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def geometry(head, x):
    order = bearing.order_evidence(x, head["order_cols"])
    votes = np.exp(7. * (order - order.max(axis=1, keepdims=True)))
    weights = votes / votes.sum(axis=1, keepdims=True)
    high_energy = np.log(np.maximum(x[:, head["curve_bands"][2:]], 1e-12)).mean(1)
    low, high = head["curve_impact"]
    energy = np.clip((high_energy - low) / max(high - low, 1e-9), 0., 1.)
    return np.column_stack((weights * (1. - energy[:, None]), weights * energy[:, None]))


def anchor_prediction(model, state, x):
    normalized = np.clip((x - model.mean) / model.scale, -10., 10.)
    activation = np.tanh(normalized @ state["first_w1"] + state["first_b1"])
    logits = (activation @ state["first_w2"] + state["first_b2"])[:, 0]
    return np.maximum(0., logits * model.meta["target_scale"] + model.meta["target_mean"])


def directional(mode, model, anchor, head, x, y, runs):
    """Probe directional anchor agreement after estimating the short-life source scale."""
    index = np.unique(np.linspace(0, len(y)-1, min(1500, len(y)), dtype=int))
    difference = anchor.predict(x[index]) - bearing.predict(model, head, x[index])
    limit = float(np.quantile(abs(difference), .65))
    lengths = np.array([y[slice_].max() for slice_ in runs])
    short = [slice_ for slice_, length in zip(runs, lengths) if length < np.median(lengths)]
    if not short or limit <= 0.:
        return None
    target = float(np.median([np.quantile(y[slice_], .7) for slice_ in short]))
    result = dict(head, b11_mode=np.asarray(mode), b11_bound=np.asarray(limit), b11_target=np.asarray(target))
    result.update({"first_" + key: value for key, value in anchor.params.items()})
    return result


def brake(state, x, reference, estimate):
    weights = geometry(state, x)
    short = weights[:, (0, 1, 3, 4)].sum(1)
    impact = weights[:, 3:].sum(1)
    gap = np.minimum(0., reference - estimate)
    limit = float(state["b11_bound"])
    mode = str(state["b11_mode"])
    if mode == "brake":
        strength = .65 * short**2 * (.35 + .65*impact)
    elif mode == "gap":
        strength = .55 * short**2 * np.clip(-gap / limit, 0., 1.)
    else:
        target = float(state["b11_target"])
        strength = .80 * short**2 * np.clip((target - reference) / max(target, 1.), 0., 1.)
    return np.maximum(0., estimate + strength * np.maximum(gap, -2.*limit))


def proposal(mode, model, anchor, head, x, y):
    if "curve_bands" not in head:
        return None
    runs = bearing._ordered_runs(y)
    if len(runs) < 4:
        return None
    if mode in ("brake", "gap", "target"):
        return directional(mode, model, anchor, head, x, y, runs)
    ids = [np.linspace(run.start, run.stop - 1, min(192, run.stop - run.start), dtype=int)
           for run in runs]
    weights = np.concatenate([np.full(len(index), 1 / len(index)) for index in ids])
    owners = np.repeat(np.arange(len(runs)), list(map(len, ids)))
    index = np.concatenate(ids)
    x, y = x[index], y[index]
    old = bearing.predict(model, head, x)
    reference = anchor.predict(x)
    residual = y - old
    basis = geometry(head, x)
    limit = max(1., np.median(abs(residual)))
    gap = np.clip(reference - old, -2.*limit, 2.*limit)
    if mode in ("anchor", "clamp"):
        features = basis * gap[:, None]
    elif mode == "hybrid":
        features = np.column_stack((basis * limit, basis * gap[:, None]))
    else:
        features = basis * limit

    systems, targets = [], []
    for unit in range(len(runs)):
        chosen = owners == unit
        wx = features[chosen] * weights[chosen, None]
        systems.append(features[chosen].T @ wx)
        targets.append(wx.T @ residual[chosen])
    matrix, target = np.sum(systems, axis=0), np.sum(targets, axis=0)
    penalty = (.14 if mode in ("robust", "clamp") else .07) * len(runs) * limit**2
    matrix.flat[::len(matrix) + 1] += penalty
    coefficients = np.linalg.solve(matrix, target)
    if mode in ("anchor", "clamp"):
        coefficients = np.clip(coefficients, 0., 1.)
    else:
        coefficients = np.clip(coefficients, -1., 1.)

    if mode in ("robust", "clamp", "hybrid"):
        held = []
        for system, response in zip(systems, targets):
            slope = np.linalg.solve(matrix - system, target - response)
            if mode == "clamp":
                slope = np.clip(slope, 0., 1.)
            else:
                slope = np.clip(slope, -1., 1.)
            held.append(2.*response @ slope - slope @ system @ slope)
        if np.quantile(held, .25) <= 0.:
            return None

    result = dict(head, b11_mode=np.asarray(mode), b11_bound=np.asarray(limit), b11_coeff=coefficients)
    if mode in ("anchor", "clamp", "hybrid"):
        result.update({"first_" + key: value for key, value in anchor.params.items()})
    return result


def prediction(model, state, x):
    estimate = bearing.predict(model, state, x)
    if "b11_mode" not in state:
        return estimate
    if str(state["b11_mode"]) in ("brake", "gap", "target"):
        return brake(state, x, anchor_prediction(model, state, x), estimate)
    mode, limit = str(state["b11_mode"]), float(state["b11_bound"])
    basis = geometry(state, x)
    if mode in ("anchor", "clamp", "hybrid"):
        delta = np.clip(anchor_prediction(model, state, x) - estimate, -2.*limit, 2.*limit)
        if mode == "hybrid":
            basis = np.column_stack((basis * limit, basis * delta[:, None]))
        else:
            basis *= delta[:, None]
    else:
        basis *= limit
    step = np.clip(basis @ state["b11_coeff"], -limit, limit)
    return np.maximum(0., estimate + step)


def experts(model, anchor, x, y, index, mode):
    heads = bearing.fit_candidates(model, x, y, index)
    if mode.startswith("opening-"):
        if index != 1:
            return heads
        mode = mode.split("-")[1].replace("gapped", "gap")
    source = heads["bearing"] if mode in ("anchor", "clamp") else heads.get("conditional", heads["bearing"])
    fitted = proposal(mode, model, anchor, source, x, y)
    if fitted is not None:
        heads["local"] = fitted
    return heads


def replay(job):
    mode, schedule, seed = job
    if seed not in DEVELOPMENT_SEEDS:
        raise ValueError("Only development cases 0–19 can be replayed")
    benchmark.OUT = OUT / mode
    benchmark.OUT.mkdir(exist_ok=True)
    original = contest_submission.train
    runtime = load("bearing_v11_probe", (HERE if mode == "production" else BASE) / "bearing.py")
    experimental = mode not in ("v10", "production", *PANELS)
    if experimental:
        runtime.predict = prediction

    def train(round_data):
        model = contest_submission.Model.load(round_data.parent.path("checkpoint.npz"))
        if "reference.npz" in round_data.parent.declared_paths():
            with np.load(round_data.parent.path("reference.npz"), allow_pickle=False) as reference:
                model.params = {key: reference[key] for key in model.params}
        runtime.fit_candidates = lambda base, x, y, i: experts(base, model, x, y, i, mode)
        return original(round_data)

    settings = (contest_submission.PHYSICAL_BEARING, contest_submission.STAGE_FLOOR_TASKS,
                contest_submission.PAIRED_RISK)
    contest_submission.PHYSICAL_BEARING = mode == "physical-panel"
    contest_submission.STAGE_FLOOR_TASKS = {"B"} if mode in ("floor-panel", "paired-window") else set()
    contest_submission.PAIRED_RISK = {"B": ("relative", .25)} if mode in ("paired-panel", "paired-window") else {}
    sys.modules["bearing"] = runtime
    if experimental:
        contest_submission.train = train
    try:
        benchmark.run("B", "v10", seed, schedule, profile=mode in ("v10", "production"))
    finally:
        contest_submission.train = original
        (contest_submission.PHYSICAL_BEARING, contest_submission.STAGE_FLOOR_TASKS,
         contest_submission.PAIRED_RISK) = settings
        sys.modules["bearing"] = bearing


def scores(y, prediction):
    error = np.asarray(prediction) - y
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(abs(error))),
        "segments": [float(np.sqrt(np.mean(part**2))) for part in np.array_split(error, 4) if len(part)],
    }


def folds():
    fixtures = load("bearing_release_fixtures", VERSIONS / "V3/bearing_v3_study.py")
    fixtures.OUT = OUT
    sys.path.insert(0, str(BASE))
    template = contest_submission.Model.load(fixtures.loader.DATA / "checkpoint.npz")
    source = fixtures.loader.load("train", template)
    target = fixtures.loader.load("validation", template)
    femto = fixtures.external(template)
    external = load("bearing_kaist_fixtures", VERSIONS / "V4/bearing_v4_study.py")
    external.OUT = OUT
    sys.path.insert(0, str(BASE))
    kaist_x, kaist_y = external.kaist_samples(template, fixtures)
    results = {}

    def compare(name, anchor, x, y, test_x, test_y):
        model = copy.deepcopy(anchor)
        contest_submission.continue_mlp("B", 1, model, x, y, "half")
        incumbent = bearing.fit_candidates(model, x, y, 1)
        scores_by_route = {
            "static": scores(test_y, anchor.predict(test_x)),
            "ordinary": scores(test_y, bearing.predict(model, incumbent["bearing"], test_x)),
            "conditional": scores(test_y, bearing.predict(model, incumbent.get("conditional", incumbent["bearing"]), test_x)),
        }
        for mode in (route for route in MODES[1:] if not route.startswith("opening-")):
            source = incumbent["bearing"] if mode in ("anchor", "clamp") else incumbent.get("conditional", incumbent["bearing"])
            head = proposal(mode, model, anchor, source, x, y)
            scores_by_route[mode] = scores(test_y, prediction(model, source if head is None else head, test_x))
            scores_by_route[mode]["certified"] = head is not None
        results[name] = scores_by_route

    for dataset_name, (x, y, units) in (("XJTU", source), ("FEMTO", femto)):
        for unit in np.unique(units):
            keep = units != unit
            anchor = contest_submission.Model("regression", template.meta["paths"], [], x[keep], y[keep], hidden=24)
            anchor.fit(x[keep], y[keep], 15)
            compare(f"{dataset_name}/{unit}", anchor, x[keep], y[keep], x[~keep], y[~keep])
    compare("KAIST/1", template, source[0], source[1], kaist_x, kaist_y)
    for unit in np.unique(target[2]):
        subset = target[2] == unit
        compare(f"public/{unit}", template, source[0], source[1], target[0][subset], target[1][subset])
    (OUT/"device-holdouts.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


def paired_summary():
    modes = (*MODES, *PANELS, "production")
    summary = {}
    for protocol in ("anchored", "schedule", "transfer", "feedback", "fresh"):
        baseline = {}
        for path in (OUT/"v10").glob(f"{protocol}-v10-B-*.json"):
            seed = int(path.stem.split("-")[-1])
            data = json.loads(path.read_text())
            baseline[seed] = data
        for mode in modes:
            paired = {}
            for path in (OUT/mode).glob(f"{protocol}-v10-B-*.json"):
                seed = int(path.stem.split("-")[-1])
                if seed in baseline:
                    paired[seed] = baseline[seed], json.loads(path.read_text())
            if not paired:
                continue
            compared = []
            counts = {}
            for left, right in paired.values():
                scores = []
                for run in (left, right):
                    audit = objective_rules.replay_scores("B", run["rounds"])
                    audit.update(final_rmse=float(np.mean(run["rounds"][-1]["metrics"])),
                                 cpu=sum(row["cpu"] for row in run["rounds"]),
                                 floor_points=5.*objective_rules.clipped(audit["stage_floor"]))
                    scores.append(audit)
                compared.append(scores)
                for row in right["rounds"]:
                    if row["deployed"] == "candidate" and row["head_family"] == "local":
                        counts[row["round"]] = counts.get(row["round"], 0)+1
            metrics = {name: [float(np.mean([pair[i][name] for pair in compared])) for i in range(2)]
                       for name in ("stage_mean", "stage_floor", "positive_floor", "floor_points", "recovery",
                                    "spaced_recovery", "retention", "final_rmse", "cpu")}
            summary[f"{protocol}/{mode}"] = dict(n=len(paired), seeds=sorted(paired), metrics=metrics, deployed=counts)
            print(protocol, mode, len(paired), {k: [round(x, 4) for x in v] for k, v in metrics.items()}, counts)
    (OUT/"paired-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def verify():
    import time
    runtime = load("bearing_runtime_v11", HERE/"bearing.py")
    model = contest_submission.Model.load(benchmark.WORK/"B/checkpoint.npz")
    with (benchmark.WORK/"B/public/train.jsonl").open() as f:
        x, y, _ = contest_submission.projection((json.loads(line) for line in f), model, "B")
    with (benchmark.WORK/"B/public/validation.jsonl").open() as f:
        z, _, _ = contest_submission.projection((json.loads(line) for line in f), model, "B")
    contest_submission.continue_mlp("B", 1, model, x, y, "half")
    result = {}
    for name, training, labels in (
        ("complete", x, y),
        ("censored", x, y + .05),
        ("unordered", x[::-1], y[::-1]),
    ):
        old = bearing.fit_candidates(model, training, labels, 1)
        new = runtime.fit_candidates(model, training, labels, 1)
        assert old.keys() == new.keys()
        for family, state in old.items():
            assert state.keys() == new[family].keys()
            for field in state:
                np.testing.assert_array_equal(state[field], new[family][field])
            test = z[np.linspace(0, len(z)-1, 512, dtype=int)]
            if "energy_columns" in state:
                columns = state["energy_columns"]
                boundary = test.copy()
                boundary[::2, columns[0]] = state["energy_bounds"][0, 0]
                boundary[::2, columns[1]] = state["energy_bounds"][1, 1]
                boundary[1::2, columns[:2]] *= 1e9
                test = np.vstack((test, boundary))
            reference = bearing.predict(model, state, test)
            reproduced = runtime.predict(model, state, test)
            old_scalar, new_scalar = [m.prepare_inference(model, state) for m in (bearing, runtime)]
            np.testing.assert_array_equal(reproduced, reference)
            np.testing.assert_array_equal([new_scalar(row) for row in test], [old_scalar(row) for row in test])
            np.testing.assert_allclose(reproduced, [new_scalar(row) for row in test], atol=2e-10, rtol=1e-12)
            per_row = [[], []]
            per_batch = [[], []]
            for repeat in range(13):
                for index in (0, 1) if repeat % 2 == 0 else (1, 0):
                    scalar = (old_scalar, new_scalar)[index]
                    batched = (bearing, runtime)[index].predict
                    start = time.process_time_ns()
                    for row in test:
                        scalar(row)
                    per_row[index].append((time.process_time_ns() - start)/len(test)/1000)
                    start = time.process_time_ns()
                    for _ in range(24):
                        batched(model, state, test)
                    per_batch[index].append((time.process_time_ns() - start)/len(test)/24/1000)
            result[f"{name}/{family}"] = dict(
                samples=len(test), max_batch_difference=float(np.max(abs(reproduced - reference))),
                scalar_us=[float(np.median(duration)) for duration in per_row],
                batch_us_per_row=[float(np.median(duration)) for duration in per_batch],
            )
    for version in ("v5", "v8", "v9", "production-conditional"):
        path = VERSIONS/"work/v10/bearing/artifacts"/version/"B"
        if path.exists():
            historical, state, _ = contest_submission.artifact(path)
        else:
            historical = model
            if version == "production-conditional":
                state = bearing.fit_candidates(model, x, y, 1)["conditional"]
            else:
                legacy = load("bearing_" + version, VERSIONS / version.upper() / "bearing.py")
                state = legacy.fit(model, x, y, 1)
        old = bearing.prepare_inference(historical, state)
        new = runtime.prepare_inference(historical, state)
        if old is None:
            assert new is None
        else:
            np.testing.assert_array_equal([old(row) for row in z], [new(row) for row in z])
        result[f"legacy/{version}"] = dict(samples=len(z), max_scalar_difference=0.)
    (OUT/"runtime-parity.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def main():

    if sys.argv[1:] == ["verify"]:
        verify()
        return
    if sys.argv[1:] == ["folds"]:
        folds()
        return
    if sys.argv[1:] == ["summary"]:
        paired_summary()
        return
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=(*MODES, *PANELS, "production"), default=MODES)
    parser.add_argument("--protocols", nargs="+", choices=("anchored", "schedule", "transfer", "feedback", "fresh"),
                        default=("anchored", "transfer", "feedback", "fresh"))
    parser.add_argument("--seeds", nargs="+", type=int, choices=DEVELOPMENT_SEEDS, default=(0, 2, 5, 8, 11, 13, 16, 19))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    jobs = [(mode, protocol, seed) for protocol in args.protocols for seed in args.seeds for mode in args.modes]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(replay, jobs))


if __name__ == "__main__":
    main()
