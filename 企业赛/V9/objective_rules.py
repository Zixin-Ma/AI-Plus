"""Partial competition scoring and an offline audit of V9's stage-end artifacts."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent / "work/v9"
TASKS = ("A", "B", "C")
VERSIONS = ("v5", "v8", "v9")
ZERO_TOLERANCE = 1e-12


def stage_gain(task, baseline, reference, actual):
    """Normalize an endpoint against the baseline and reference of that same stage."""
    if task not in TASKS or not all(math.isfinite(x) for x in (baseline, reference, actual)):
        raise ValueError("Expected task A, B or C and finite metrics")
    direction = 1 if task == "A" else -1
    reference_gap = direction * (reference - baseline)
    if reference_gap <= 0.:
        raise ValueError("The supplied rules need a reference better than its same-stage baseline")
    return direction * (actual - baseline) / reference_gap


def clipped(value):
    return max(0., min(1., value))


def performance_points(packages):
    if set(packages) != set(TASKS):
        raise ValueError("Provide one set of stage gains for each of A, B and C")
    for key, gains in packages.items():
        if not gains or not all(math.isfinite(gain) for gain in gains):
            raise ValueError(f"{key} must have at least one finite normalized stage gain")
    means = {key: mean(gains) for key, gains in packages.items()}
    worst = {key: min(gains) for key, gains in packages.items()}
    overall = mean(means.values())
    if abs(overall) <= ZERO_TOLERANCE:
        overall = 0.
    return dict(package_means=means, package_worst=worst, combined_gain=overall,
                drift_points=5. * math.fsum(clipped(v) for v in means.values()),
                worst_stage_points=(5. / len(TASKS)) * math.fsum(clipped(v) for v in worst.values()))


def compute_cost(cpu_core_seconds, gpu_seconds, settled_tokens, released_labels):
    components = (cpu_core_seconds / 3600., gpu_seconds / 3600.,
                  settled_tokens / 1_000_000., released_labels / 1000.)
    if not all(math.isfinite(v) and v >= 0. for v in components):
        raise ValueError("Use nonnegative settled usage")
    return math.fsum(components)


def resource_points(efficiency, other_best):
    """Use one frozen best efficiency per other team, with exact mid-ranks for ties."""
    if not (math.isfinite(efficiency) and efficiency >= 0.) or not all(
            math.isfinite(x) and x >= 0. for x in other_best):
        raise ValueError("Efficiencies must be finite and nonnegative")
    if efficiency <= 0.:
        return 0, None
    if not other_best:
        return 5, 1.
    ahead = sum(x > efficiency for x in other_best)
    tied = sum(x == efficiency for x in other_best)
    twice_offset = 2*ahead + tied
    bucket = (5*twice_offset) // (2*len(other_best))
    return max(1, 5-bucket), 1. + twice_offset/2.


def score_report(report):
    packages = report["packages"]
    for stages in packages.values():
        stage_ids = [stage["stage_id"] for stage in stages]
        if len(stage_ids) != len(set(stage_ids)):
            raise ValueError("Provide exactly one selected endpoint per stage in each package")
    gains = {key: [stage_gain(key, stage["baseline"], stage["reference"], stage["actual"])
                   for stage in stages] for key, stages in packages.items()}
    result = performance_points(gains)
    usage = report.get("usage")
    comparison = report.get("other_best_efficiencies")
    combined = result["combined_gain"]
    result["resource_points"] = 0 if combined <= 0. else None
    if usage is not None:
        cost = compute_cost(**usage)
        if cost == 0. and combined > 0.:
            raise ValueError("Positive gain requires a positive settled cost to compute efficiency")
        result["cost"] = cost
        result["efficiency"] = max(0., combined) / cost if cost > 0. else 0.
        if comparison is not None:
            points, rank = resource_points(result["efficiency"], comparison)
            result.update(resource_points=points, resource_rank=rank)
    return result


def stage_endpoints(task, rounds):
    """Take each contiguous stage's last selected artifact from an offline replay."""
    endings = []
    for i, row in enumerate(rounds):
        stage = row["stage"]
        if i+1 < len(rounds) and rounds[i+1]["stage"] == stage:
            continue
        baseline, actual = row["static"][stage], row["metrics"][stage]
        direction = 1 if task == "A" else -1
        change = direction * (actual - baseline)
        assert math.isclose(change / max(1.e-9, baseline), row["stage_gain"], abs_tol=1.e-10)
        endings.append(dict(stage=stage, round=row["round"], baseline=baseline, actual=actual, change=change,
                            static_relative_change=row["stage_gain"]))
    return endings


def read(path):
    return json.loads(path.read_text())


def replay_audit():
    import qualify
    lock = read(WORK/"freeze.json")
    if qualify.manifest() != lock:
        raise ValueError("The current V9 manifest does not match the replay")
    protocol = read(WORK/"protocol.json")
    rows = []
    for mode in protocol["protocols"]:
        for key in TASKS:
            for seed in protocol["confirmation"]:
                matched = []
                for version in VERSIONS:
                    data = read(qualify.path_for(mode, version, key, seed))
                    endings = stage_endpoints(key, data["rounds"])
                    if mode != "fresh-measured":
                        assert len({row["stage"] for row in endings}) == len(endings)
                    gains = [row["static_relative_change"] for row in endings]
                    minimum = min(gains)
                    matched.append(dict(version=version, average=mean(gains), minimum=minimum,
                                        negative=sum(g < 0. for g in gains), positive_floor=minimum > 0.,
                                        endpoints=endings))
                checks = [[(x["stage"], x["round"], x["baseline"]) for x in item["endpoints"]]
                          for item in matched]
                assert checks[0] == checks[1] == checks[2]
                rows.append(dict(protocol=mode, task=key, seed=seed, comparison=matched))
    summary = {}
    for mode in protocol["protocols"]:
        for key in TASKS:
            pairs = [d["comparison"] for d in rows if (d["protocol"],d["task"]) == (mode,key)]
            versions = {}
            for i, v in enumerate(VERSIONS):
                cases = [r[i] for r in pairs]
                versions[v] = dict(average=mean(r["average"] for r in cases),
                                   minimum=mean(r["minimum"] for r in cases),
                                   negative_endpoints=sum(r["negative"] for r in cases),
                                   positive_floor_count=sum(r["positive_floor"] for r in cases),
                                   misses_vs_v5=sum(r[i]["minimum"] < r[0]["minimum"]-1.e-10 for r in pairs),
                                   wins_vs_v5=sum(r[i]["minimum"] > r[0]["minimum"]+1.e-10 for r in pairs))
            summary[f"{mode}/{key}"] = versions

    archived = read(WORK.parent/"v5/formal/analysis.json")
    actual = archived["objective"]
    check = performance_points({task: data["stage_gains"] for task, data in actual["datasets"].items()})
    assert math.isclose(check["drift_points"], actual["objective_components"]["mean_gain"], abs_tol=1.e-12)
    assert math.isclose(check["worst_stage_points"], actual["objective_components"]["worst_stage"], abs_tol=1.e-12)
    official_reference = dict(check, recorded_compute_cost=actual["compute_cost"],
                              efficiency_at_recorded_cost=check["combined_gain"]/actual["compute_cost"],
                              reported_resource_points=actual["objective_components"]["resource_efficiency"],
                              cpu_cost=archived["cpu_seconds"]/3600,
                              token_cost=archived["costs"]["total_tokens"]/1_000_000)
    result = dict(summary=summary, cases=rows, v5_official_reproduction=official_reference,
                  count_streams=len(rows)*len(VERSIONS),
                  endpoint_units="Local audit percent change versus static, with no same-stage target reference")
    (WORK/"objective-audit.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({"V5":official_reference,"replays":result["count_streams"]},indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?", type=Path,
                        help="Scoring JSON with one selected endpoint per stage, plus settled usage and comparisons")
    arguments = parser.parse_args()
    if arguments.input is None:
        replay_audit()
    else:
        print(json.dumps(score_report(read(arguments.input)), indent=2))


if __name__ == "__main__":
    main()
