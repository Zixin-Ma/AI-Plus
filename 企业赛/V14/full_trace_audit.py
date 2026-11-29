"""Audit complete-visibility C trace replays alongside the main confirmation."""
import json
from statistics import mean

import qualify
from objective_rules import replay_scores


def load(path):
    return json.loads(path.read_text())


def endpoint_rows(run):
    result = replay_scores("C", run["rounds"])
    metrics = {k:result[k] for k in ("stage_mean","stage_floor","recovery","retention","positive_floor")}
    terminal = {k:v for k,v in run["terminal"].items() if k not in ("audit_ids","n")}
    metrics.update(terminal)
    selected = sum(row["deployed"] == "candidate" for row in run["rounds"])
    metrics.update(selected=selected, cpu_seconds=sum(row["cpu"] for row in run["rounds"]),
                   prompt_bytes=sum(row["prompt_bytes"] for row in run["rounds"]))
    return metrics


def main():
    assert qualify.manifest() == load(qualify.OUT/"freeze.json")
    grouped = {}
    rounds = 0
    for part in ("dev","confirm"):
        pairs = {}
        for task,version,seed,mode in qualify.full_matrix(part):
            raw = load(qualify.path_for(mode,version,task,seed))
            pairs.setdefault((mode,seed), {})[version] = raw
        for (mode,seed), versions in pairs.items():
            recorded = {}
            x, y, z = [versions[v] for v in ("v5","v12","v14")]
            for rows in zip(x["rounds"],y["rounds"],z["rounds"],strict=True):
                fields = ("stage_id","train_ids","selection_ids","audit_ids","static","train",
                          "selection","audit","feedback_count")
                assert all(rows[0][f] == rows[1][f] == rows[2][f] for f in fields)
            for field in ("n","audit_ids"):
                assert x["terminal"][field] == y["terminal"][field] == z["terminal"][field]
            for version, raw in versions.items():
                recorded[version] = endpoint_rows(raw)
                rounds += len(raw["rounds"])
            grouped.setdefault(part+"/"+mode, {})[seed] = recorded
    summary = {}
    for label, cases in grouped.items():
        result = {}
        for version in ("v5","v12","v14"):
            points = [case[version] for case in cases.values()]
            result[version] = {k:mean(m[k] for m in points) for k in points[0]}
        for reference in ("v5","v12"):
            differences = [row["v14"]["stage_floor"]-row[reference]["stage_floor"] for row in cases.values()]
            result[reference+"_floor_wtl"] = [sum(d > 1e-9 for d in differences),
                sum(abs(d)<=1e-9 for d in differences),sum(d < -1e-9 for d in differences)]
        summary[label] = result
    (qualify.OUT/"full-trace-audit.json").write_text(json.dumps(
        dict(summary=summary, cases=grouped, rounds=rounds),indent=2))
    print("Complete-public C trace", rounds, "rounds")


if __name__ == "__main__":
    main()
