"""Freeze, run and summarize version-paired public evaluations on the server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "work/v14"
PUBLIC = ROOT.parents[1] / "校赛/work"
BASELINE_RUNTIME = ("baseline_model", "industrial", "contest_submission", "policy", "guard",
                    "gas", "prototype", "bearing", "engine", "serving")
RUNTIME = (*BASELINE_RUNTIME, "blend14", "benchmark")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest():
    code = {n + ".py": sha(ROOT / (n + ".py")) for n in RUNTIME}
    inputs = {f"{k}/{name}": sha(PUBLIC / k / name) for k in "ABC"
              for name in ("checkpoint.npz", "public/train.jsonl", "public/validation.jsonl")}
    baseline = {v: {n+".py":sha(ROOT.parent/v/(n+".py")) for n in BASELINE_RUNTIME}
                for v in ("V5","V12")}
    return dict(code=code, public_inputs=inputs, baseline=baseline, protocol=sha(OUT / "protocol.json"),
                pairing=sha(ROOT/"qualify.py"), objective=sha(ROOT/"objective_rules.py"),
                selection=sha(ROOT/"selection_decision.json"))


def path_for(case, version, key, split):
    return OUT / "replay" / f"{case}-{version}-{key}-{split}.json"


def freeze():
    protocol = json.loads((OUT / "protocol.json").read_text())
    if (sha(ROOT / "benchmark.py") != protocol["evaluator_sha256"] or
            sha(ROOT / "objective_rules.py") != protocol["objective_sha256"]):
        raise ValueError("Evaluator changed after the schedules were registered")
    lock = OUT / "freeze.json"
    if lock.exists():
        if json.loads(lock.read_text()) != manifest():
            raise ValueError("Existing freeze differs from current runtime or data")
        return
    if any(p.stem.rsplit("-",1)[-1] in tuple(map(str,range(1401,1409))) for p in (OUT / "replay").glob("*.json")):
        raise ValueError("Confirmation must begin after freezing")
    lock.write_text(json.dumps(manifest(), indent=2))


def run_one(spec):
    key, version, split, case = spec
    measured = case.endswith("-measured")
    platform_c = case.startswith("full-")
    setting = case.removeprefix("full-").removesuffix("-measured")
    cmd = [sys.executable, "-B", str(ROOT / "benchmark.py"), key, version, str(split),
           "--setting", setting, "--review", "measured" if measured else "controlled", "--profile"]
    if platform_c:
        cmd.append("--platform-c")
    logs = OUT / "paired-logs"
    logs.mkdir(exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", BASELINE_CPU_THREADS="1")
    with (logs / f"{case}-{version}-{key}-{split}.log").open("w") as stream:
        subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)


def matrix(part):
    orders = range(1401,1409) if part == "confirm" else (0,5,13,16)
    specs = [(case,n) for case in ('anchored', 'feedback', 'transfer', 'fresh-measured') for n in orders]
    return [(k,v,n,c) for k in "ABC" for v in ("v5","v12","v14") for c,n in specs]



def full_matrix(part):
    orders = range(1401,1409) if part == "confirm" else (0,5,13,16)
    return [("C",v,n,c) for v in ("v5","v12","v14")
            for c in ("full-anchored","full-feedback") for n in orders]


def pool(rows):
    rounds = [z for r in rows for z in r["rounds"]]
    return dict(**{k:statistics.mean(r[k] for r in rows) for k in ("mean","worst","forget","delay","stage_mean","stage_floor")},
                lowest=min(r["worst"] for r in rows), calls=sum(z["calls"] for z in rounds),
                prompt_bytes=sum(z["prompt_bytes"] for z in rounds),
                checkpoint_bytes=sum(z["checkpoint_bytes"] for z in rounds), cpu=sum(z["cpu"] for z in rounds),
                streams=len(rows), prediction_us=statistics.median(r["prediction_us"] for r in rows))


def summarize():
    result = {}
    for part in ("dev", "confirm"):
        for k,v,n,c in matrix(part):
            path = path_for(c,v,k,n)
            record = json.loads(path.read_text())
            if len(record["rounds"]) != 10 or any(row["audit"] <= 0 or row["selection"] <= 0 for row in record["rounds"]):
                raise ValueError(f"Incomplete stream {path}")
            bucket = result.setdefault(part + "/" + c, {})
            bucket.setdefault(v, []).append((k,n,record))
    final = {}
    for case,versions in result.items():
        final[case] = {v:{"all":pool([r for _,_,r in values]),
                          **{k:pool([r for task,_,r in values if task==k]) for k in "ABC"}}
                       for v,values in versions.items()}
    (OUT / "paired-summary.json").write_text(json.dumps(final,indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["register","freeze","dev","confirm","summary"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--full", action="store_true", help="run only the matched C full trace")
    p.add_argument("--version",choices=["v5","v12","v14"])
    p.add_argument("--tasks",choices=list("ABC"),nargs="+",default=list("ABC"))
    a = p.parse_args()
    if a.action == "register":
        OUT.mkdir(parents=True,exist_ok=True)
        tracked=ROOT/"evaluation_protocol.json"
        target=OUT/"protocol.json"
        if target.exists() and target.read_bytes()!=tracked.read_bytes():
            raise ValueError("Existing registered protocol differs")
        if not target.exists():
            target.write_bytes(tracked.read_bytes())
    elif a.action == "freeze":
        freeze()
    elif a.action == "summary":
        summarize()
    else:
        if a.action == "confirm" and json.loads((OUT/"freeze.json").read_text()) != manifest():
            raise ValueError("Frozen manifest mismatch")
        cases = full_matrix(a.action) if a.full else matrix(a.action)
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            list(ex.map(run_one, [spec for spec in cases if spec[0] in a.tasks and (a.version is None or spec[1] == a.version)]))


if __name__ == "__main__":
    main()
