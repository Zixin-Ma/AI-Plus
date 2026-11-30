"""Dispatch the competition SDK by package and preserve V5 C artefacts."""
from functools import lru_cache
from importlib import import_module
from pathlib import Path


TASKS = ("classification", "regression")


@lru_cache(maxsize=3)
def runtime_for(key):
    if key == "C":
        return import_module("c_v5.contest_submission")
    if key in ("A", "B"):
        return import_module("ab_submission")
    raise ValueError("Unsupported dataset package")


@lru_cache(maxsize=2)
def legacy_runtime(model_dir):
    # Older prediction frames omit the package. The three checkpoint widths
    # are disjoint, and the prediction model directory is immutable.
    from baseline_model import Model
    weights = Model.load(Path(model_dir) / "checkpoint.npz")
    key = {128: "A", 34: "B", 24: "C"}.get(len(weights.mean))
    return runtime_for(key)


def train(rnd):
    return runtime_for(rnd.dataset_key).train(rnd)


def predict(sample, model_dir):
    runtime = runtime_for(sample.dataset_key) if sample.dataset_key else legacy_runtime(model_dir)
    return runtime.predict(sample, model_dir)
