"""Run the V15 public replay, freeze the selected runtime and audit matched stages."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import itertools
import json
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

from objective_rules import performance_points

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / "work/v15"
PUBLIC = HERE.parents[1] / "校赛/work"
SELECTION = HERE / "selection_decision.json"
SCREEN = ("anchored", "feedback", "transfer", "fresh-measured", "full-anchored", "full-feedback")
DEVELOPMENT = (0, 5, 13, 16)
CONFIRMATION = tuple(range(1501, 1509))
TREATMENTS = ("base", "bands", "grid", "bands-grid", "signed")
VERSIONS = ("v5", "v14", "v15")


def matrix(part):
    if part == "screen":
        return [(case, "C", version, seed, route)
                for case, seed in itertools.product(SCREEN, DEVELOPMENT)
                for version, route in [("v5", "base"), *(("v15", name) for name in TREATMENTS)]]
    return [(case, key, version, seed, "base")
            for case, key, version, seed in itertools.product(SCREEN, "ABC", VERSIONS, CONFIRMATION)
            if key == "C" or not case.startswith("full-")]


def record_path(spec):
    case, key, version, seed, route = spec
    if route != "base":
        case += "-" + route
    return WORK / "replay" / f"{case}-{version}-{key}-{seed}.json"


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def manifest():
    files = [p for p in HERE.rglob("*") if p.is_file()
             and p.suffix in (".py", ".json") and "__pycache__" not in p.parts]
    return {
        "implementation": {p.relative_to(HERE).as_posix(): digest(p) for p in sorted(files)},
        "inputs": {f"{k}/{name}": digest(PUBLIC / k / name) for k in "ABC"
                   for name in ("checkpoint.npz", "public/train.jsonl", "public/validation.jsonl")},
        "comparators": {v: {p.name: digest(p) for p in sorted((HERE.parent / v).glob("*.py"))}
                        for v in ("V5", "V14")},
        "confirmation_seeds": list(CONFIRMATION),
    }


def write_record(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_record(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if [r["round"] for r in value["rounds"]] != list(range(1, 11)):
        raise ValueError(f"Missing completed rounds: {path}")
    return value


def freeze():
    if not SELECTION.is_file():
        raise ValueError("Record the selected production route before freezing")
    holdout = [record_path(s) for s in matrix("confirm") if record_path(s).exists()]
    if holdout:
        raise ValueError("Freeze precedes confirmation results")
    write_record(WORK / "freeze.json", manifest())


def require_frozen():
    if json.loads((WORK / "freeze.json").read_text(encoding="utf-8")) != manifest():
        raise ValueError("Runtime, comparator or public data changed after freezing")


def run(spec):
    case, key, version, seed, route = spec
    name = record_path(spec).stem
    base_case = case.removeprefix("full-").removesuffix("-measured")
    args = [sys.executable, "-B", str(HERE / "benchmark.py"), key, version, str(seed),
            "--setting", base_case, "--profile", "--treatment", route,
            "--review", "measured" if case.endswith("-measured") else "controlled"]
    if case.startswith("full-"):
        args.append("--platform-c")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               BASELINE_CPU_THREADS="1")
    log = WORK / "replay-logs" / (name + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as out:
        result = subprocess.run(args, stdout=out, stderr=subprocess.STDOUT,
                                env=env, timeout=450)
    if result.returncode != 0:
        raise RuntimeError(f"{name}: {log.read_text()[-1000:]}")
    load_record(record_path(spec))
    return name


def run_matrix(part, workers, resume):
    if part == "confirm":
        require_frozen()
    jobs = matrix(part)
    if resume:
        jobs = [s for s in jobs if not record_path(s).is_file()]
    errors = []
    with ThreadPoolExecutor(max_workers=workers) as task_pool:
        futures = {task_pool.submit(run, spec): spec for spec in jobs}
        from concurrent.futures import as_completed
        for future in as_completed(futures):
            try:
                print(future.result(), flush=True)
            except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
                errors.append(str(exc))
                print(f"ERROR {futures[future]}: {exc}", flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} replays failed")


def metrics(row):
    terminal = row["terminal"]
    return {
        **{k: row[k] for k in ("stage_floor", "stage_mean", "recovery", "spaced_recovery", "retention")},
        "terminal_primary": terminal["primary"],
        "terminal_nasa_per_row": terminal.get("nasa_per_row", 0.),
        "overestimate_nasa_per_row": terminal.get("late_nasa_per_row", 0.),
        "underestimate_nasa_per_row": terminal.get("early_nasa_per_row", 0.),
        "cpu_seconds": sum(r["cpu"] for r in row["rounds"]),
        "prompt_bytes": sum(r["prompt_bytes"] for r in row["rounds"]),
        "model_calls": sum(r["calls"] for r in row["rounds"]),
        "prediction_us": row["prediction_us"],
    }


def paired(reference, candidate):
    important = ("stage_floor", "stage_mean", "recovery", "retention", "terminal_primary",
                 "terminal_nasa_per_row")
    if (reference["terminal"]["audit_ids"] != candidate["terminal"]["audit_ids"] or
            any(any(a[k] != b[k] for k in ("train_ids","selection_ids","audit_ids","stage_id","static"))
                for a, b in zip(reference["rounds"], candidate["rounds"], strict=True))):
        raise ValueError("The compared flows have different public rows or starting models")
    before, after = metrics(reference), metrics(candidate)
    return {
        "deltas": {k: after[k] - before[k] for k in important},
        "exact_rounds": sum(
            {k: v for k, v in a.items() if k != "cpu"} ==
            {k: v for k, v in b.items() if k != "cpu"}
            for a, b in zip(reference["rounds"], candidate["rounds"], strict=True)),
        "same_terminal": reference["terminal"] == candidate["terminal"],
    }


def screen_summary():
    out = {}
    for case in SCREEN:
        block = {}
        for route in TREATMENTS:
            rows = [load_record(record_path((case, "C", "v15", seed, route))) for seed in DEVELOPMENT]
            base = [load_record(record_path((case, "C", "v15", seed, "base"))) for seed in DEVELOPMENT]
            pairs = [paired(a,b) for a,b in zip(base, rows, strict=True)]
            block[route] = {
                "deltas": {k: mean(row["deltas"][k] for row in pairs)
                           for k in pairs[0]["deltas"]},
                "floor_up": sum(r["deltas"]["stage_floor"] > 0 for r in pairs),
                "floor_down": sum(r["deltas"]["stage_floor"] < 0 for r in pairs),
                "exact_rounds": sum(r["exact_rounds"] for r in pairs),
                "paired": pairs,
            }
        out[case] = block
    write_record(WORK / "screen-summary.json", out)


def confirmation_report():
    require_frozen()
    report = {}
    for case in SCREEN:
        tasks = "C" if case.startswith("full-") else "ABC"
        rows = {(version,key,seed): load_record(record_path((case,key,version,seed,"base")))
                for version,key,seed in itertools.product(VERSIONS,tasks,CONFIRMATION)}
        parity = {}
        for key in tasks:
            source = "v5" if key == "C" else "v14"
            pairs = [paired(rows[source,key,seed], rows["v15",key,seed]) for seed in CONFIRMATION]
            if not all(p["exact_rounds"] == 10 and p["same_terminal"] for p in pairs):
                raise ValueError(f"V15 differs from its frozen source in {case}/{key}: {pairs}")
            parity[key] = 10 * len(pairs)
        all_versions = {}
        for version in VERSIONS:
            grouped = {}
            for key in tasks:
                samples = [metrics(rows[version,key,seed]) for seed in CONFIRMATION]
                grouped[key] = {k: (median if k == "prediction_us" else mean)(r[k] for r in samples)
                                for k in samples[0]}
                grouped[key]["positive_floor_count"] = sum(r["stage_floor"] > 0 for r in samples)
            all_versions[version] = {"tasks": grouped}
            if tasks == "ABC":
                from objective_rules import stage_endpoints, stage_gain
                points = []
                for seed in CONFIRMATION:
                    gains = {
                        key: [stage_gain(key, s["baseline"], 1. if key == "A" else 0., s["actual"])
                              for s in stage_endpoints(key, rows[version,key,seed]["rounds"])]
                        for key in tasks
                    }
                    points.append(performance_points(gains))
                keys = ("drift_points", "worst_stage_points")
                all_versions[version].update({k: mean(p[k] for p in points) for k in keys},
                                             recovery=mean(r["recovery"] for r in grouped.values()),
                                             retention=mean(r["retention"] for r in grouped.values()))
        report[case] = {"versions": all_versions, "exact_rounds": parity}
    write_record(WORK / "confirmation-summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("screen", "screen-summary", "freeze", "confirm", "report"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    opts = parser.parse_args()
    if opts.action in ("screen", "confirm"):
        run_matrix(opts.action, opts.workers, opts.resume)
    else:
        {"screen-summary": screen_summary, "freeze": freeze, "report": confirmation_report}[opts.action]()


if __name__ == "__main__":
    main()
