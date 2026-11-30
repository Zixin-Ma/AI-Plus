"""Check C arithmetic and time paired V5/V15 paths on independent public engines."""
from argparse import ArgumentParser
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np

from baseline_model import Model
from c_v5 import engine
from c_v5.contest_submission import projection

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parents[1] / "校赛/work/C"
OUT = HERE.parent / "work/v15"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def paired_cpu(old, new, pairs, repeat=1):
    old_times, new_times = [], []
    for i in range(pairs):
        timings = {}
        order = (("old", old), ("new", new))
        for key, call in order if i % 2 == 0 else reversed(order):
            tick = process_time()
            for _ in range(repeat):
                call()
            timings[key] = (process_time() - tick) / repeat
        old_times.append(timings["old"])
        new_times.append(timings["new"])
    return {
        "pairs": pairs, "repeat": repeat,
        "v5_cpu_ms": median(old_times) * 1000,
        "v15_cpu_ms": median(new_times) * 1000,
        "v15_faster": sum(a > b for a, b in zip(old_times, new_times, strict=True)),
        "paired_median_saving": median((a-b) / a for a,b in zip(old_times,new_times,strict=True)),
    }


def equal_heads(old, new):
    if old.keys() != new.keys():
        raise ValueError("C head fields changed")
    for key, value in old.items():
        np.testing.assert_array_equal(new[key], value, err_msg=f"C head field {key}")


def table(path, model):
    with path.open(encoding="utf-8") as f:
        return projection(map(json.loads, f), model, "C")[:2]


def errors(pred, target):
    error = pred - target
    return {"rmse": float(np.sqrt((error ** 2).mean())),
            "overestimate_nasa_per_row": float(np.expm1(np.maximum(0., error/10.)).mean()),
            "underestimate_nasa_per_row": float(np.expm1(np.maximum(0., -error/13.)).mean())}


def official(old):
    model = Model.load(PUBLIC / "checkpoint.npz")
    x, y = table(PUBLIC / "public/train.jsonl", model)
    valid, target = table(PUBLIC / "public/validation.jsonl", model)
    subset = valid[np.linspace(0, len(valid)-1, 576, dtype=int)]
    boundary = subset[:64].copy()
    boundary[:, -3] = np.floor(boundary[:, -3]) + .5
    boundary[:, -1] = np.floor(boundary[:, -1]) + .5
    boundary[:, :5] *= 20.
    results = {}
    for label, stable in (("new_release", False), ("stable_release", True)):
        refit = {"previous": {"exists": True} if stable else None, "stable_release": stable}
        left = old.fit(model, x, y, 2, **refit)
        right = engine.fit(model, x, y, 2, **refit)
        equal_heads(left, right)
        batches = (valid, subset, subset[:1], boundary, boundary[:1], valid[::-1])
        for batch in batches:
            np.testing.assert_array_equal(old.predict(model, left, batch),
                                          engine.predict(model, right, batch))
        left_one, right_one = old.prepare_inference(model, left), engine.prepare_inference(model, right)
        np.testing.assert_array_equal([left_one(row) for row in subset],
                                      [right_one(row) for row in subset])
        result = {
            "fit_fields": len(left), "ordinal_calibration": "ord_coef" in left,
            "batch_comparisons": len(batches), "scalar_comparisons": len(subset),
            "errors": errors(engine.predict(model,right,valid), target),
            "prediction_cpu": paired_cpu(lambda: old.predict(model,left,valid),
                                         lambda: engine.predict(model,right,valid), 13, 2),
            "training_cpu": paired_cpu(lambda: old.fit(model,x,y,2,**refit),
                                       lambda: engine.fit(model,x,y,2,**refit), 9),
        }
        if stable and "ord_coef" in left:
            left_one = old.prepare_inference(model, left)
            right_one = engine.prepare_inference(model, right)
            result["scalar_cpu"] = paired_cpu(lambda:[left_one(row) for row in subset],
                                              lambda:[right_one(row) for row in subset], 9, 2)
        results[label] = result
    # Exercise the ordinal path even when the fit's published correction is
    # rejected by V5's two-sided calibration check on a particular snapshot.
    supported = old.fit_neural(model, x, y, stable=True, ordinal_weight=.2)
    supported["ord_coef"] = np.linspace(-.01, .01, 11 + len(supported["centers"]))
    prior = old.predict(model, supported, valid)
    np.testing.assert_array_equal(prior, engine.predict(model, supported, valid))
    np.testing.assert_array_equal(old.predict(model, supported, valid[:1]),
                                  engine.predict(model, supported, valid[:1]))
    results["ordinal_fixture"] = {
        "rows": len(valid),
        "prediction_cpu": paired_cpu(lambda:old.predict(model,supported,valid),
                                     lambda:engine.predict(model,supported,valid), 13, 2),
        "fixture": "V5 fitted ordinal outputs with a fixed test readout",
    }
    return {"train_rows": len(x), "validation_rows": len(valid), "paths": results}


def external(old):
    data = load("engine_external_projection", HERE.parent / "V9/engine_study.py")
    report = {}
    for domain in ("DS01","DS02"):
        x, y, audit, age, units, _, model = data.evaluation_data(domain)
        if set(units[audit]) & set(units[~audit]):
            raise ValueError("External audit engines overlap training engines")
        vintages = {}
        for i, fraction in enumerate((.7, 1.), 1):
            selected = ~audit & (age <= fraction)
            left = old.fit(model, x[selected], y[selected], i)
            right = engine.fit(model, x[selected], y[selected], i)
            equal_heads(left,right)
            pred = engine.predict(model,right,x[audit])
            np.testing.assert_array_equal(old.predict(model,left,x[audit]), pred)
            vintages[str(fraction)] = {"train_rows": int(selected.sum()),
                                        "held_rows": int(audit.sum()),
                                        "held_engines": int(np.unique(units[audit]).size),
                                        "metrics": errors(pred, y[audit])}
        report[domain] = vintages
    return report


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("official", "external"))
    args = p.parse_args()
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    old = load("v5_engine_reference", HERE.parent / "V5/engine.py")
    value = (official if args.dataset == "official" else external)(old)
    file = OUT / ("engine-" + args.dataset + ".json")
    file.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print(file)


if __name__ == "__main__":
    main()
