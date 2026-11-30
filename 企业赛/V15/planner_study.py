"""Ablate valid V5 planner actions without changing the production C release checks."""
from argparse import ArgumentParser
from pathlib import Path

import benchmark
from contest_submission import runtime_for

WORK = Path(__file__).resolve().parent.parent / "work/v15/planner-study"
ROUTES = ("full-opening", "damped-retry", "stable-continue", "carry", "carry-after-holds")


def run(case, split, route):
    engine_runtime = runtime_for("C")
    baseline = benchmark.PublicRound.model
    if route == "damped-retry":
        engine_runtime.ENGINE_RETRY_SCALE = .5
    elif route == "carry":
        engine_runtime.ENGINE_CARRY = True
    elif route == "carry-after-holds":
        original_train = engine_runtime.train

        def train(episode):
            history = episode.history()[-2:]
            engine_runtime.ENGINE_CARRY = len(history) == 2 and all(
                row["stage_id"] == episode.stage_id and
                row["configuration"]["deployed"] == "parent" for row in history
            )
            original_train(episode)

        engine_runtime.train = train
    elif route == "full-opening":
        def plan(episode, messages, **options):
            saved = episode.plan
            if episode.round_index == 1 and "Choose one of" not in messages[0]["content"]:
                episode.plan = "refit|full|test a stronger opening with the original release checks"
            answer = baseline(episode, messages, **options)
            episode.plan = saved
            return answer
        benchmark.PublicRound.model = plan
    else:
        def plan(episode, messages, **options):
            saved = episode.plan
            history = episode.records[-2:]
            held_at_stage = len(history) == 2 and all(
                row["stage_id"] == episode.stage_id and
                row["configuration"]["deployed"] == "parent" for row in history
            )
            if held_at_stage and "Choose one of" not in messages[0]["content"]:
                episode.plan = "continue|half|probe the retained head after repeated holds"
            answer = baseline(episode, messages, **options)
            episode.plan = saved
            return answer
        benchmark.PublicRound.model = plan

    benchmark.OUT = WORK / route
    benchmark.run("C", "v15", split, case.removeprefix("full-").removesuffix("-measured"),
                  profile=True, review="measured" if case.endswith("-measured") else "controlled",
                  platform_c=case.startswith("full-"))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("full-anchored", "full-feedback", "transfer", "fresh-measured"))
    parser.add_argument("seed", type=int, choices=(0,5,13,16))
    parser.add_argument("route", choices=ROUTES)
    args = parser.parse_args()
    run(args.case, args.seed, args.route)


if __name__ == "__main__":
    main()
