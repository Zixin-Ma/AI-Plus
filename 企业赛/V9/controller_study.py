"""Isolate V9 controller changes on fixed V8 experts, using public development splits."""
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

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent / "work/v9"
BASELINE = ROOT.parent / "V8"
FEATURES = {"A": {"legacy": (), "exposure": ("exposure",)},
            "B": {"legacy": (), "regime": ("panel",)},
            "C": {"legacy": (), "tail": ("tail",), "tail-economy": ("tail", "economy")}}
SETTINGS = ("anchored", "feedback", "transfer")
SPLITS = (0, 5, 13)
ENGINE_REVIEW_SPLITS = (0, 2, 5, 7, 8, 13, 16, 19)


def load_baseline_experts():
    for name in ("prototype", "gas", "bearing", "engine"):
        spec = importlib.util.spec_from_file_location(name, BASELINE / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)


def run_case(key, variant, mode, split, production_engine=False):
    if not production_engine:
        load_baseline_experts()
    if variant == "exposure":
        import contest_submission
        contest_submission.EXPOSURE["A"] = ("confidence", .18)
    folder = "controller-engine" if production_engine else "controller"
    benchmark.OUT = WORK / folder / variant
    benchmark.run(key, "v9", split, mode, profile=True,
                  review="measured" if production_engine else "controlled",
                  ablation=FEATURES[key][variant] or ("legacy",))


def run_matrix(workers, production_engine=False):
    if production_engine:
        jobs = [("C", variant, "fresh", split) for variant in ("legacy","tail")
                for split in ENGINE_REVIEW_SPLITS]
    else:
        jobs = [(key, variant, mode, split) for key, variants in FEATURES.items()
                for variant in variants for mode in SETTINGS for split in SPLITS]
    logs = WORK / "controller-logs"
    logs.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", BASELINE_CPU_THREADS="1")
    def run(case):
        with (logs / ("-".join(map(str, case)) + ".log")).open("w") as output:
            command = [sys.executable, "-B", __file__, "--case", *map(str, case)]
            if production_engine:
                command.append("--production-engine")
            subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT, check=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run, jobs))


def summarize_production_engine():
    """Reduce paired repeated-validation diagnostics without touching the frozen replays."""
    combined = {}
    for variant in ("legacy", "tail"):
        folder = WORK / "controller-engine" / variant
        streams = [json.loads((folder/f"fresh-measured-v9-C-{seed}.json").read_text())
                   for seed in ENGINE_REVIEW_SPLITS]
        combined[variant] = {name: mean(stream[name] for stream in streams)
                             for name in ("stage_mean", "stage_floor", "forget", "delay")}
        combined[variant]["nasa"] = mean(row["nasa_mean"] for stream in streams for row in stream["rounds"])
    (WORK/"engine-controller-diagnostic.json").write_text(json.dumps(combined,indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", nargs=4)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--production-engine", action="store_true")
    args = p.parse_args()
    if args.case:
        key, variant, mode, split = args.case
        split = int(split)
        if args.production_engine:
            if key != "C" or variant not in ("legacy", "tail") or mode != "fresh" or split not in ENGINE_REVIEW_SPLITS:
                p.error("Production diagnostic is restricted to the prespecified engine development cases")
        elif split not in SPLITS:
            p.error("The fixed controller study only uses development splits")
        run_case(key, variant, mode, split, args.production_engine)
    else:
        run_matrix(args.workers, args.production_engine)
        if args.production_engine:
            summarize_production_engine()


if __name__ == "__main__":
    main()
