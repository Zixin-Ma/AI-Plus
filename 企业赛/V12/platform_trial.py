"""Register the frozen V12 image once, start a trial and read its official report."""
import argparse
import base64
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time
import tomllib
import re
from urllib.parse import quote

import requests

import qualify

BASE = "https://rsi-index.115.zone/api/v1"
OUT = qualify.OUT / "platform-trial"
SESSION = Path("/opt/data/private/mzx/.bjtu-remote-access/state/rsi-v5-session.json")
MODEL = "Qwen/Qwen3.8-27B"
TERMINAL = {"completed", "failed", "quarantined", "cancelled", "canceled"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write(name, payload):
    target = OUT / name
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    temp.replace(target)


def load(name, folder=OUT):
    return json.loads((folder / name).read_text())


def client():
    session = requests.Session()
    session.headers["Authorization"] = "Bearer " + json.loads(SESSION.read_text())["token"]
    return session


def request(session, verb, path, **options):
    response = session.request(verb, BASE + path, timeout=(15, 60) if verb == "GET" else (20, 900), allow_redirects=False, **options)
    if not response.ok:
        raise RuntimeError(f"{verb} {path} returned HTTP {response.status_code}")
    return response.json()


def pinned_source(lock):
    root = qualify.ROOT
    rev = subprocess.check_output(["git", "rev-parse", "origin/main"], cwd=root, text=True).strip()
    for name, sha in lock["code"].items():
        if name == "benchmark.py":
            continue
        code = subprocess.check_output(["git", "show", rev + ":企业赛/V12/" + name], cwd=root)
        if hashlib.sha256(code).hexdigest() != sha:
            raise ValueError(f"Remote source differs from frozen runtime at {name}")
    return "https://github.com/Zixin-Ma/AI-Plus/tree/" + rev + "/" + quote("企业赛") + "/V12"


def verified_release():
    work = qualify.OUT
    lock = load("freeze.json", work)
    if qualify.manifest() != lock:
        raise ValueError("V12 differs from the frozen manifest")
    image = work / "delivery/harness.tar"
    proof = load("artifact-audit.json", work)
    if qualify.sha(image) != proof["archive_sha256"] or image.stat().st_size != proof["archive_bytes"]:
        raise ValueError("Image differs from the audited archive")
    doc = image.with_name("企业赛V12冻结验证报告.pdf")
    hashes = {line[66:]:line[:64] for line in image.with_name("SHA256SUMS.txt").read_text().splitlines()}
    if qualify.sha(doc) != hashes[doc.name]:
        raise ValueError("PDF differs from the verified release")
    return image, doc, proof["archive_sha256"], pinned_source(lock)


def rules(session):
    body = request(session, "GET", "/rules")
    write("rules-latest.json", body)
    return body


def prepared_receipts(session, image, doc):
    if not (OUT / "image.json").exists():
        with image.open("rb") as stream:
            upload = request(session, "POST", "/image-archives", data=stream,
                             headers={"Content-Type":"application/x-tar"})
        write("image.json", upload)
    if not (OUT / "document.json").exists():
        payload = {"name":doc.name, "content_base64":base64.b64encode(doc.read_bytes()).decode()}
        write("document.json", request(session, "POST", "/documents", json=payload))


def archive_ready(session):
    archive_id = load("image.json")["id"]
    image = next(row for row in request(session, "GET", "/image-archives")["items"]
                 if row["id"] == archive_id)
    write("image-status.json", image)
    print(now(), "image", image["status"], flush=True)
    if image["status"] in {"failed","quarantined","rejected","invalid","error"}:
        raise RuntimeError(f"Image preparation ended in {image['status']}")
    return image["status"] == "ready"


def registration(session, source):
    if (OUT / "submission.json").exists():
        return load("submission.json")["id"]
    image_id = load("image.json")["id"]
    doc_id = load("document.json")["id"]
    matches = [s for s in request(session, "GET", "/submissions")["items"]
               if (s["image_archive_id"], s["document_id"]) == (image_id, doc_id)]
    if matches:
        if len(matches) != 1:
            raise ValueError("The release refers to multiple submissions")
        submission = matches[0]
    else:
        key = tomllib.loads((Path.home() / ".pytrio/config.toml").read_text())["api_key"]
        data = dict(model=MODEL, model_source="base", base_model_confirmed=True,
                    api_key=key, image_archive_id=image_id, document_id=doc_id,
                    training_url="https://swanlab.cn/@Zixin-Ma/ai-plus-campus-rsi", source_url=source)
        submission = request(session, "POST", "/submissions", json=data)
    # Persist identifiers only. The submitted gateway credential stays out of receipts.
    keep = ("id","status","version","created_at","model","source_url","document_id","image_archive_id")
    write("submission.json", {field:submission[field] for field in keep if field in submission})
    return submission["id"]


def download_report(session, run_id):
    response = session.get(BASE + "/runs/" + run_id + "/report", timeout=(15,60), allow_redirects=False)
    if response.status_code in (404,409,425):
        return None
    response.raise_for_status()
    payload = response.json()
    write("report.json", payload)
    return payload


def locate_trial(session, submission_id):
    matches = [r for r in request(session, "GET", "/runs")["items"]
               if r["submission_id"] == submission_id and r["mode"] == "trial"]
    if len(matches) > 1:
        raise ValueError("Multiple trials already exist for this frozen submission")
    return matches[0] if matches else None


def start_trial(session, submission_id, digest):
    previously_started = locate_trial(session, submission_id)
    if previously_started:
        write("run.json", previously_started)
        return
    if (OUT / "trial-request.json").exists():
        raise RuntimeError("A trial request was already issued. Resume by reading its receipt.")
    checked = request(session, "POST", f"/submissions/{submission_id}/validate")
    write("validation.json",{field:checked[field] for field in ("id","status","validation","validation_errors") if field in checked})
    registered = next(x for x in request(session, "GET", "/submissions")["items"] if x["id"] == submission_id)
    if registered["status"] != "valid":
        raise RuntimeError(f"Platform submission status is {registered['status']}")
    before = rules(session)
    if (before["contest_stage"] != "enterprise" or not before["trial_enabled"] or
            before["trial_blockers"] or before["trial_usage"]["remaining"] < 1):
        raise RuntimeError("Enterprise trial eligibility changed before the request")
    write("quota-before.json", {k:before[k] for k in ("trial_usage","formal_usage")})
    config = before["rules"]["evaluation_config_id"]
    write("trial-request.json", dict(submission_id=submission_id,image_sha256=digest,
                                    evaluation_config_id=config,kind="trial",requested_at=now()))
    trial = request(session, "POST", f"/submissions/{submission_id}/trial",
                    json=dict(evaluation_config_id=config, execution="full_training",
                              note="企业赛 V12 冻结版一次试运行，比较 V5 正式、V10 和 V11 试运行，复核阶段低谷、恢复、气体跨日以及轴承和 NASA 保持情况。"))
    if trial["mode"] != "trial" or trial["submission_id"] != submission_id:
        raise ValueError("The platform receipt did not identify the requested trial")
    write("run.json", trial)


def watch(session, delay):
    last = None
    while True:
        if (OUT / "run.json").exists():
            run_id = load("run.json")["id"]
        else:
            recovered = locate_trial(session, load("submission.json")["id"])
            if not recovered:
                print(now(), "waiting for the issued request to appear in the trial ledger", flush=True)
                time.sleep(delay)
                continue
            write("run.json", recovered)
            run_id = recovered["id"]
        try:
            run = next(x for x in request(session, "GET", "/runs")["items"] if x["id"] == run_id)
            write("run-status.json", run)
            status = run["status"]
            if status not in TERMINAL:
                view = (status, (run.get("progress") or {}).get("datasets"))
                if view != last:
                    print(now(), run_id, view, flush=True)
                    last = view
            elif status != "completed":
                rules(session)
                raise SystemExit(f"Trial {run_id} ended with status {status}")
            else:
                report = download_report(session, run_id)
                objective = (report or {}).get("report") or {}
                if (report and report["run"]["status"] == "completed" and objective.get("usage_settled")
                        and objective.get("training_complete")):
                    formal_unchanged(session)
                    final = rules(session)
                    write("quota-after.json",{k:final[k] for k in ("trial_usage","formal_usage")})
                    print(now(), run_id, "completed and settled", flush=True)
                    return
        except (requests.ConnectionError, requests.Timeout) as exc:
            print(now(), type(exc).__name__, "while reading trial status", flush=True)
        time.sleep(delay)



def wait_for_predecessor(session, run_id, interval):
    last = None
    while True:
        runs = request(session, "GET", "/runs")["items"]
        previous = next((row for row in runs if row["id"] == run_id), None)
        if previous is None:
            raise ValueError("The specified earlier trial is absent from the account")
        if previous["mode"] != "trial":
            raise ValueError("The predecessor must be the existing trial")
        write("predecessor-status.json", previous)
        view = previous["status"], previous.get("progress")
        if view != last:
            print(now(), "preceding trial", run_id, view, flush=True)
            last = view
        if previous["status"] in TERMINAL:
            response = session.get(BASE + "/runs/" + run_id + "/report",
                                   timeout=(15,60),allow_redirects=False)
            if response.ok:
                write("predecessor-report.json", response.json())
            write("predecessor-finished.json", dict(run_id=run_id,status=previous["status"],observed_at=now()))
            return previous
        time.sleep(interval)


def formal_unchanged(session):
    authorization = load("authorization.json")
    current = request(session, "GET", "/rules")["formal_usage"]
    if current["used"] != authorization["formal_used"]:
        raise ValueError("Formal usage changed during this operation and needs inspection")


def prepare(session):
    image, doc, digest, source = verified_release()
    prepared_receipts(session,image,doc)
    write("prepared-release.json",dict(image_sha256=digest,source_url=source,prepared_at=now()))
    return source,digest

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare","launch","watch"))
    parser.add_argument("--interval", type=int, default=45)
    parser.add_argument("--after-run", help="Wait for the already-authorized earlier trial to finish")
    args = parser.parse_args()
    if args.interval < 20:
        parser.error("Use at least twenty seconds between reads")
    if args.after_run and not re.fullmatch(r"[0-9a-f]{32}",args.after_run):
        parser.error("Use a platform run ID for --after-run")
    OUT.mkdir(exist_ok=True, parents=True)
    session = client()
    if args.action == "prepare":
        with (OUT/"operation.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            prepare(session)
        return
    if args.action == "launch":
        with (OUT / "operation.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (OUT/"authorization.json").exists():
                current = request(session, "GET", "/rules")
                write("authorization.json",dict(scope="One V12 trial after the current trial ends",
                    after_run=args.after_run,formal_used=current["formal_usage"]["used"],
                    recorded_at=now(),trial_used=current["trial_usage"]["used"]))
            authorization=load("authorization.json")
            if authorization["after_run"] != args.after_run:
                raise ValueError("The recorded predecessor differs from this launch")
            if not (OUT/"trial-request.json").exists() and not (OUT/"run.json").exists():
                source,digest = prepare(session)
                if args.after_run:
                    wait_for_predecessor(session,args.after_run,args.interval)
                formal_unchanged(session)
                while not archive_ready(session):
                    time.sleep(args.interval)
                submission_id=registration(session,source)
                start_trial(session,submission_id,digest)
                formal_unchanged(session)
    elif not (OUT/"trial-request.json").exists() and not (OUT/"run.json").exists():
        parser.error("The read-only monitor requires an existing trial request")
    watch(session, args.interval)


if __name__ == "__main__":
    main()
