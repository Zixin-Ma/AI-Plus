"""Competition scoring and an offline audit of stage-end deployments."""
import argparse
import json
import math
from decimal import Decimal
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent / "work/v13"
TASKS = ("A", "B", "C")
VERSIONS = ("v5", "v11", "v12", "v13")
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
        if cost <= 0.:
            raise ValueError("Official cost must be positive")
        result["cost"] = cost
        result["efficiency"] = max(0., combined) / cost
        if comparison is not None:
            points, rank = resource_points(result["efficiency"], comparison)
            result.update(resource_points=points, resource_rank=rank)
    drift_events = report.get("drift_event_stages")
    if drift_events is not None:
        if set(drift_events) != set(TASKS):
            raise ValueError("Provide a possibly empty event list for each package")
        outcomes = {}
        for key, rows in packages.items():
            ordered = [row["stage_id"] for row in rows]
            starts = [ordered.index(stage) for stage in drift_events[key]]
            outcomes[key] = recovery_events(key, [row["actual"] for row in rows], starts)
        result["recovery_events"] = outcomes
        result["recovery_points"] = mean(event_points(outcomes[t]) for t in TASKS)
    historical = report.get("historical_batches")
    if historical is not None:
        if set(historical) != set(TASKS):
            raise ValueError("Provide historical sample batches for each package")
        ratios = {key:[historical_ratio(key, batch["then"], batch["final"]) for batch in batches]
                  for key, batches in historical.items()}
        result["retention_ratios"] = ratios
        result["retention_points"] = mean(history_points(ratios[t]) for t in TASKS)
    pieces = [result.get(field) for field in ("drift_points","worst_stage_points",
              "recovery_points","retention_points","resource_points")]
    result["total_out_of_35"] = math.fsum(pieces) if all(piece is not None for piece in pieces) else None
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





def recovery_events(task, metrics, event_starts):
    """Index events by the first post-drift stage, using the preceding stage's score."""
    if task not in TASKS or not all(math.isfinite(value) and value >= 0. for value in metrics):
        raise ValueError("Recovery needs the same task metric at every stage endpoint")
    starts = list(event_starts)
    if starts != sorted(set(starts)) or any(i < 1 or i >= len(metrics) for i in starts):
        raise ValueError("Drift starts must be unique, ordered stage positions with a preceding stage")
    out=[]
    for start, stop in zip(starts, starts[1:]+[len(metrics)]):
        before = metrics[start-1]
        target = before*.90 if task=="A" else before/.90
        decimal_before = Decimal(str(before))
        if task=="A":
            passes = lambda value: Decimal(str(value)) >= decimal_before * Decimal(".90")
        else:
            passes = lambda value: Decimal(str(value)) * Decimal(".90") <= decimal_before
        recovered = next((k for k, value in enumerate(metrics[start:stop],1) if passes(value)),None)
        out.append(dict(start=start, stop=stop, before=before, target=target,
                        recovered_at=recovered, points=5./recovered if recovered else 0.))
    return out


def historical_ratio(task, then, final):
    if task not in TASKS or not all(math.isfinite(x) and x >= 0. for x in (then,final)):
        raise ValueError("Historical scores must be finite and nonnegative")
    top, denominator = (final, then) if task=="A" else (then, final)
    return top/denominator if denominator else 1.


def history_points(ratios):
    if not ratios or not all(math.isfinite(ratio) and ratio >= 0. for ratio in ratios):
        raise ValueError("At least one valid historical retention ratio is needed for each package")
    return mean(5.*clipped(ratio/.95) for ratio in ratios)


def event_points(events):
    return mean(e["points"] for e in events) if events else 5.


def replay_scores(task, rounds):
    """Audit closed stages and the final model on the same old audit cohorts."""
    stages = stage_endpoints(task, rounds)
    values = [s["actual"] for s in stages]
    # Each change of contiguous public regime is a proxy event. A spaced
    # sensitivity gives a model two or more stages to recover before the next event.
    events = recovery_events(task,values,range(1,len(stages)))
    spaced = recovery_events(task,values,range(1,len(stages),2))
    last = rounds[-1]
    ratios = [historical_ratio(task,s["actual"],last["metrics"][s["stage"]]) for s in stages[:-1]]
    changes = [s["static_relative_change"] for s in stages]
    reference = 1. if task=="A" else 0.
    gains = [stage_gain(task,s["baseline"],reference,s["actual"]) for s in stages]
    return dict(stage_mean=mean(changes), stage_floor=min(changes), positive_floor=min(changes)>0.,
                recovery=event_points(events), spaced_recovery=event_points(spaced),
                retention=history_points(ratios), retention_ratios=ratios,
                local_bound_gains=gains, endpoints=stages, events=events)


def final_replay_audit():
    from collections import defaultdict
    import qualify
    lock = read(WORK/"freeze.json")
    if qualify.manifest() != lock:
        raise ValueError("The source has changed since the protocol was frozen")
    by_task=defaultdict(list)
    by_run=defaultdict(dict)
    streams=[]
    for part in ("dev","confirm"):
        for task,version,seed,mode in qualify.matrix(part):
            run=read(qualify.path_for(mode,version,task,seed))
            score=replay_scores(task,run["rounds"])
            score["cpu_seconds"]=sum(r["cpu"] for r in run["rounds"])
            score["prompt_bytes"]=sum(r["prompt_bytes"] for r in run["rounds"])
            score["model_calls"]=sum(r["calls"] for r in run["rounds"])
            score["prediction_us"]=run["prediction_us"]
            score["post_initial_updates"]=sum(row["round"]>1 and row["selected_round"]==row["round"] for row in run["rounds"])
            score["last_selected_round"]=run["rounds"][-1]["selected_round"]
            score["stuck_at_first"]=all(row["selected_round"]==1 for row in run["rounds"])
            score["feedback_labels"]=run["rounds"][-1]["feedback_count"]
            for field,value in run["terminal"].items():
                if field not in ("n","audit_ids"):
                    score["terminal_"+field]=value
            if task=="C":
                selected=[r for r in run["rounds"] if r["round"] in {s["round"] for s in score["endpoints"]}]
                score["nasa_per_row"]=mean(r["nasa_mean"] for r in selected)
            manifest=(part,mode,version)
            streams.append(dict(part=part,mode=mode,task=task,version=version,seed=seed,metrics=score))
            by_task[manifest+(task,)].append(score)
            by_run[manifest+(seed,)][task]=score
    packed = defaultdict(list)
    for (part,mode,version,seed), tasks in by_run.items():
        three=performance_points({t:tasks[t]["local_bound_gains"] for t in TASKS})
        for key in ("recovery","spaced_recovery","retention","cpu_seconds","prompt_bytes","model_calls","feedback_labels"):
            values=[s[key] for s in tasks.values()]
            three[key]=mean(values) if key in ("recovery","spaced_recovery","retention") else sum(values)
        three["public_subtotal"]=sum(three[x] for x in ("drift_points","worst_stage_points","recovery","retention"))
        packed[part,mode,version].append(three)
    keys = ("stage_mean","stage_floor","positive_floor","recovery","spaced_recovery","retention",
            "cpu_seconds","prompt_bytes","prediction_us","feedback_labels","model_calls","post_initial_updates","last_selected_round","stuck_at_first")
    tasks = {"/".join(index):{k:mean(r[k] for r in rows)
                               for k in keys + ("terminal_primary",) + (
                                   ("terminal_accuracy",) if index[-1]=="A" else
                                   ("terminal_mae","nasa_per_row","terminal_nasa_per_row",
                                    "terminal_late_nasa_per_row","terminal_early_nasa_per_row") if index[-1]=="C" else
                                   ("terminal_mae",))}
             for index, rows in by_task.items()}
    aggregate = {"/".join(key):{k:mean(r[k] for r in rows) for k in (
        "drift_points","worst_stage_points","combined_gain","recovery","spaced_recovery","retention",
        "public_subtotal","cpu_seconds","prompt_bytes","model_calls","feedback_labels")}
                 for key, rows in packed.items()}
    av5=read(WORK.parent/"v5/formal/analysis.json")["objective"]
    reps=av5["datasets"]
    v5=performance_points({t:reps[t]["stage_gains"] for t in TASKS})
    v5["recovery"]=mean(event_points([
        {"points":5./(e["lag"]+1) if e["lag"] is not None else 0.} for e in reps[t]["recovery_events"]])
                        for t in TASKS)
    v5["retention"]=mean(history_points(reps[t]["retention_ratios"]) for t in TASKS)
    for local, official in (("drift_points","mean_gain"),("worst_stage_points","worst_stage"),
                            ("recovery","recovery"),("retention","retention")):
        assert math.isclose(v5[local],av5["objective_components"][official],abs_tol=1.e-10)
    v5.update(cost=av5["compute_cost"],efficiency=v5["combined_gain"]/av5["compute_cost"],
              recorded_resource=av5["objective_components"]["resource_efficiency"])
    v5["replayed_total"]=sum(v5[k]for k in ("drift_points","worst_stage_points","recovery","retention","recorded_resource"))
    assert math.isclose(v5["replayed_total"],av5["objective_score"],abs_tol=1.e-10)
    result=dict(v5_official=v5, tasks=tasks, aggregate=aggregate,
                streams=streams, count=len(streams))
    (WORK/"objective-audit.json").write_text(json.dumps(result,indent=2))
    print("Streams",len(streams),"V5 verified",v5["replayed_total"])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?", type=Path,
                        help="Scoring JSON with one selected endpoint per stage, plus settled usage and comparisons")
    arguments = parser.parse_args()
    if arguments.input is None:
        final_replay_audit()
    else:
        print(json.dumps(score_report(read(arguments.input)), indent=2))


if __name__ == "__main__":
    main()
