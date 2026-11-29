"""Replay V8's published A/C decision evidence through V9's numeric guard."""
import json
from pathlib import Path
import math

import contest_submission as harness
import policy

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / "work/v9"
REFERENCE = HERE.parent / "work/v8/platform-trial/report.json"


def reconstruct(dataset, round_index):
    rounds = dataset["rounds"]
    record = rounds[round_index - 1]
    scores = {name: dict(value) for name, value in record["configuration"]["scores"].items()
              if name in ("parent", "candidate")}
    if dataset["key"] == "C":
        if round_index == 2:
            last = rounds[0]
            assert record["parent_artifact_id"] == last["selected_artifact_id"]
            for field in ("training_signature", "validation_rows", "train_rows"):
                assert last["configuration"][field] == record["configuration"][field]
            parent_metrics = last["validation_metrics"]
        else:
            assert record["parent_artifact_id"] == record["selected_artifact_id"]
            parent_metrics = record["validation_metrics"]
        candidate_metrics = record["candidates"][0]["validation_metrics"]
        for name, values in (("parent", parent_metrics), ("candidate", candidate_metrics)):
            primary = scores[name]["primary"]
            assert abs(primary - values["rmse"]) < 1.e-7
            # The same validation pool was scored by both models in each decision.
            count = record["configuration"]["validation_rows"]
            scores[name]["tail_log_risk"] = math.log1p(values["nasa_score"] / count)
    scores["candidate"]["allowed"] = bool(harness.eligible(dataset["key"], scores["parent"], scores["candidate"]))
    return {"task": dataset["key"], "round": round_index, "old_choice": record["configuration"]["deployed"],
            "old_reason": record["reason"], "configuration": scores,
            "v9_review": policy.final_request(dataset["key"], {}, scores)[0]["content"]}


def main():
    report = json.loads(REFERENCE.read_text())["report"]
    datasets = {ds["key"]: ds for ds in report["workspace_report"]["datasets"]}
    checks = [reconstruct(datasets["A"], 10), reconstruct(datasets["C"], 2), reconstruct(datasets["C"], 9)]
    assert [r["configuration"]["candidate"]["allowed"] for r in checks] == [True, False, True]
    for r in checks:
        print(r["task"], r["round"], r["v9_review"])
    (WORK/"historical-review.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
