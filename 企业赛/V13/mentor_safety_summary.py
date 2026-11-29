"""Audit exact-source mentor risk ablations against matched grid and existing off controls."""
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/"work/v13/mentor-safety"
import objective_rules as rules


def read(path):
    if not path.exists():
        return None
    try:
        data=json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    if "safety_route"in data and data.get("source_sha256")!=data.get("source_sha256_after"):
        raise ValueError("Unstable source: "+str(path))
    if "safety_route"not in data and not data.get("study",{}).get("source_unchanged"):
        return None
    return data


def sources(data):
    return data.get("source_sha256",data.get("study",{}).get("source_sha256",{}))


def same_sources(a,b):
    source_a,source_b=sources(a),sources(b)
    names=("contest_submission.py","engine.py","expert_mix.py","guard.py","policy.py","benchmark.py",
           "industrial.py","baseline_model.py")
    common=[name for name in names if name in source_a and name in source_b]
    if any(source_a[name]!=source_b[name]for name in common):
        raise ValueError("Different source in paired case")
    if not all(name in common for name in ("contest_submission.py","engine.py","expert_mix.py","benchmark.py")):
        raise ValueError("Insufficient source evidence")
    assert a["terminal"]["audit_ids"]==b["terminal"]["audit_ids"]
    return common


def record(data):
    phase=data.get("phase_end")or rules.replay_scores("C",data["rounds"])
    return {**{key:phase[key]for key in ("stage_mean","stage_floor","recovery","spaced_recovery","retention")},
            "rmse":data["terminal"]["primary"],"nasa":data["terminal"]["nasa_per_row"],
            "late_nasa":data["terminal"]["late_nasa_per_row"],
            "cpu":sum(row["cpu"]for row in data["rounds"]),
            "selected_round":data["rounds"][-1]["selected_round"]}


def summarize():
    cases=[];counts={}
    for route in ("grid","strict","envelope-tight","envelope-mature"):
        count=0
        for seed in (0,503,601,605):
            for mode in ("released","feedback","transfer","fresh"):
                file=ROOT/route/f"{mode}-platform-v13-C-{seed}.json"
                data=read(file)
                if data is None or"safety_route"not in data:
                    continue
                count+=1
                for baseline in ("grid","off"):
                    if route==baseline:
                        continue
                    ref=(ROOT/"grid"if baseline=="grid"else HERE.parent/"work/v13/mentor/platform/off")/file.name
                    before=read(ref)
                    if before is None:
                        continue
                    common=same_sources(before,data)
                    a,b=record(before),record(data)
                    cases.append(dict(route=route,baseline=baseline,seed=seed,mode=mode,before=a,after=b,
                                      shared_source_names=common,gate_calls=data["gate_calls"],
                                      result_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                                      baseline_result_sha256=hashlib.sha256(ref.read_bytes()).hexdigest()))
        counts[route]=count
    aggregates={}
    for baseline in ("grid","off"):
        for route in ("grid","strict","envelope-tight","envelope-mature"):
            for mode in ("all","released","feedback","transfer","fresh"):
                rows=[row for row in cases if row["baseline"]==baseline and row["route"]==route and(mode=="all"or row["mode"]==mode)]
                if not rows:
                    continue
                summary={"cases":len(rows)}
                for key in ("stage_mean","stage_floor","recovery","spaced_recovery","retention","rmse","nasa","late_nasa","cpu"):
                    a=[row["before"][key]for row in rows];b=[row["after"][key]for row in rows]
                    gain=np.subtract(a,b)if key in ("rmse","nasa","late_nasa","cpu")else np.subtract(b,a)
                    summary[key]={"baseline":mean(a),"candidate":mean(b),"mean_signed_improvement":float(gain.mean()),
                                  "minimum_signed_improvement":float(gain.min()),"wins":int(sum(gain>1.e-9)),
                                  "ties":int(sum(abs(gain)<=1.e-9)),"losses":int(sum(gain< -1.e-9))}
                nasa_relative=[row["after"]["nasa"]/row["before"]["nasa"]-1. for row in rows]
                summary["nasa_relative_change"]={"mean":mean(nasa_relative),"minimum":min(nasa_relative),"maximum":max(nasa_relative)}
                summary["positive_floor_cases"]=sum(row["after"]["stage_floor"]>0. for row in rows)
                summary["joint_nasa_floor_noninferior"]=sum(row["after"]["nasa"]<=row["before"]["nasa"]*(1+1.e-12)and
                                                            row["after"]["stage_floor"]>=row["before"]["stage_floor"]-1.e-12 for row in rows)
                aggregates[f"{baseline}/{route}/{mode}"]=summary
    result={"counts":counts,"aggregates":aggregates,"paired_cases":cases}
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/"summary.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({"counts":counts,"aggregates":{k:v for k,v in aggregates.items()if k.endswith("/all")}},indent=2))
    return result


if __name__=="__main__":
    summarize()
