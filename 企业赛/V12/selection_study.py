"""Isolate recovery-selection rules on the frozen V11 engine using public development flows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

import benchmark
from objective_rules import replay_scores

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / "work/v12"
MODES = ("anchored", "feedback", "transfer", "fresh")
SEEDS = (0, 5, 13)
ROUTES = ("v11", "window", "paired", "cautious", "primary", "blend", "weak", "weaksoft", "carry", "retry", "fullreplay", "stratified", "combined", "pairedretry", "retryhalf", "retryanchor", "retrystrata", "retrymid", "retrymoderate")


def load_reference(name):
    filename = HERE.parent / "V11" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


def configure(harness, route):
    # Keep the ablation reference fixed even after V12 production chooses a new default.
    harness.ENGINE_RETRY_SCALE = 1.
    harness.NASA_POLICY = "tight"
    harness.MAX_RESCUE_RMSE_COST = .005
    harness.ENGINE_NASA_WEIGHT = .025
    harness.PAIRED_RISK = {}
    harness.STAGE_FLOOR_TASKS = set()
    harness.RECOVERY_WEIGHT = 0.
    harness.RECOVERY_BUDGET = None
    harness.ENGINE_CARRY = False
    harness.REPLAY_SAMPLING = {}
    harness.WEIGHTS = dict(harness.WEIGHTS) if hasattr(harness,"WEIGHTS") else {}
    harness.WEIGHTS["C"] = (1., .85)
    if route in ("retrymid", "retrymoderate"):
        harness.ENGINE_RETRY_SCALE = .35 if route == "retrymid" else .40
        return
    if route in ("retryhalf", "retryanchor", "retrystrata"):
        harness.ENGINE_RETRY_SCALE = .5 if route == "retryhalf" else .25
        if route == "retryanchor":
            harness.NASA_POLICY = "anchor"
        elif route == "retrystrata":
            harness.NASA_POLICY = "strata"
    elif route in ("combined", "pairedretry"):
        harness.ENGINE_RETRY_SCALE = .25
        if route == "combined":
            harness.MAX_RESCUE_RMSE_COST = .001
            harness.ENGINE_NASA_WEIGHT = .005
        else:
            harness.PAIRED_RISK = {"C": ("relative", .35)}
    elif route == "carry":
        harness.ENGINE_CARRY = True
    elif route == "retry":
        harness.ENGINE_RETRY_SCALE = .25
    elif route == "fullreplay":
        harness.REPLAY_SAMPLING = {"C":"target"}
    elif route == "stratified":
        harness.REPLAY_SAMPLING = {"C":"balanced"}
    elif route == "window":
        harness.STAGE_FLOOR_TASKS = {"C"}
    elif route == "paired":
        harness.PAIRED_RISK = {"C": ("relative", .35)}
    elif route == "cautious":
        harness.MAX_RESCUE_RMSE_COST = 0.
    elif route == "primary":
        harness.MAX_RESCUE_RMSE_COST = .001
        harness.ENGINE_NASA_WEIGHT = .005
    elif route == "blend":
        harness.WEIGHTS["C"] = (1., .95, .85)
    elif route in ("weak", "weaksoft"):
        harness.RECOVERY_WEIGHT = .45 if route == "weak" else .20
        harness.RECOVERY_BUDGET = .015 if route == "weak" else .035


def run_case(mode, route, seed, production, study="selection"):
    if not production:
        load_reference("engine")
    import contest_submission as harness
    configure(harness, route)
    root = WORK / (study + "-production" if production else study)
    benchmark.OUT = root / route
    benchmark.run("C", "v12", seed, mode, profile=True,
                  review="measured" if mode=="fresh" else "controlled")


def case_path(root, mode, route, seed):
    prefix = "fresh-measured" if mode == "fresh" else mode
    return root / route / f"{prefix}-v12-C-{seed}.json"


def summarize(root, modes, routes, seeds):
    result = {}
    for mode in modes:
        for route in routes:
            rows = []
            for seed in seeds:
                stream = json.loads(case_path(root, mode, route, seed).read_text())
                quality = replay_scores("C", stream["rounds"])
                row = {k:quality[k] for k in ("stage_mean","stage_floor","recovery","spaced_recovery","retention")}
                row.update({k:v for k,v in stream["terminal"].items() if k not in ("audit_ids","n")})
                row["cpu_seconds"] = sum(r["cpu"] for r in stream["rounds"])
                rows.append(row)
            result[f"{mode}/{route}"] = {k:mean(row[k] for row in rows) for k in rows[0]}
    (root / "summary.json").write_text(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", nargs=3)
    parser.add_argument("--route", choices=ROUTES, nargs="+", default=ROUTES)
    parser.add_argument("--production", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--study", choices=("selection","selection-carry","selection-stress","selection-refined","selection-final"), default="selection")
    parser.add_argument("--seeds",type=int,nargs="+",choices=(*range(20),*range(501,509)),default=SEEDS)
    args = parser.parse_args()
    if args.case:
        mode, route, seed = args.case
        if mode not in MODES or route not in ROUTES or int(seed) not in args.seeds:
            parser.error("Use the registered development cases only")
        run_case(mode, route, int(seed), args.production, args.study)
        return
    root = WORK / (args.study + "-production" if args.production else args.study)
    logs = root / "logs"
    logs.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", BASELINE_CPU_THREADS="1")
    def run(case):
        with (logs / ("-".join(map(str, case)) + ".log")).open("w") as log:
            cmd = [sys.executable, "-B", __file__, "--case", *map(str, case), "--study", args.study, "--seeds", *map(str,args.seeds)]
            if args.production:
                cmd.append("--production")
            subprocess.run(cmd, env=env, stdout=log, stderr=log, check=True)
    cases = [(mode, route, seed) for mode in MODES for route in args.route for seed in args.seeds]
    with ThreadPoolExecutor(args.workers) as executor:
        list(executor.map(run, cases))
    summarize(root, MODES, args.route, args.seeds)


if __name__ == "__main__":
    main()
