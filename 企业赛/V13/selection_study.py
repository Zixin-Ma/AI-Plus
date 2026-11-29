"""Development-only, support-qualified A selector rescue experiments; production stays untouched."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import mean

import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE.parent/"work/v13/gas/selection"
import benchmark
import contest_submission as agent
import policy
import objective_rules as rules

AUDIT=[]
NEAR=[]
BASE_ELIGIBLE=agent.eligible
BASE_REVIEW=policy.final_request


def supported(parent,candidate,tolerance,floor_gain):
    if not all(k in parent and k in candidate for k in ("primary","floor","groups","worst_group")):
        return False
    main=candidate["primary"]-parent["primary"]
    floor=candidate["floor"]-parent["floor"]
    label=parent["worst_group"]
    previous,count=parent["groups"][label]
    current,new_count=candidate["groups"].get(label,(previous,0))
    if (main < -tolerance or main > 1.e-8 or floor < floor_gain or
            count<24 or new_count<24 or current<=previous or candidate["worst"]<parent["worst"]):
        return False
    # Reuse the original release/memory/window checks with zero positive-main credit.
    probe=dict(candidate,primary=parent["primary"]+1.e-12,switch_margin=0.)
    # Original eligibility has a >1e-8 improvement trigger; present an explicit
    # floor rescue solely for that final boolean while retaining the true groups.
    probe["floor"]=max(probe["floor"],parent["floor"]+.04000001)
    if not BASE_ELIGIBLE("A",parent,probe):
        return False
    if agent.CLASS_DROP_LIMIT is not None:
        for key,(now,n)in candidate["groups"].items():
            if (parent["groups"][key][0]-now)*n/(n+8.)>agent.CLASS_DROP_LIMIT:
                return False
    if agent.GAS_WINDOW_DROP is not None and "time_floor"in candidate:
        if parent["time_floor"]-candidate["time_floor"]>agent.GAS_WINDOW_DROP:
            return False
    if "window_gain"in candidate and "window_gain"in parent:
        if candidate["window_gain"]-parent["window_gain"]<-.035:
            return False
    if candidate.get("replay_ratio",1.)<.95:
        return False
    return True


def install(tolerance,floor_gain):
    def eligible(key,parent,candidate):
        normal=BASE_ELIGIBLE(key,parent,candidate)
        if key=="A"and not normal and "groups"in parent and "groups"in candidate:
            main=candidate["primary"]-parent["primary"]
            floor=candidate.get("floor",0.)-parent.get("floor",0.)
            label=parent["worst_group"]
            previous,count=parent["groups"][label]
            current,n=candidate["groups"].get(label,(previous,0))
            if -.00100001<=main<=1.e-8 and floor>=.00199999:
                NEAR.append(dict(main=main,floor=floor,count=int(count),new_count=int(n),
                                 old_weak_recall=previous,new_weak_recall=current,
                                 worst_gain=candidate["worst"]-parent["worst"]))
        if normal or key!="A"or not supported(parent,candidate,tolerance,floor_gain):
            return normal
        AUDIT.append(dict(main=candidate["primary"]-parent["primary"],
                          floor=candidate["floor"]-parent["floor"],
                          weakest=str(parent["worst_group"]),
                          count=int(parent["groups"][parent["worst_group"]][1])))
        return True

    def final_request(key,plan,scores):
        messages=BASE_REVIEW(key,plan,scores)
        if key!="A":
            return messages
        parent=scores["parent"]
        permitted=[(name,entry)for name,entry in scores.items()if name!="parent"and entry["allowed"]]
        def rank(entry):
            main=entry["primary"]-parent["primary"]
            floor=entry["floor"]-parent["floor"]
            result=100.*main+6.*min(0.,floor)
            if not BASE_ELIGIBLE(key,parent,entry)and supported(parent,entry,tolerance,floor_gain):
                result+=25.*min(.02,max(0.,floor))
            return result
        if permitted:
            best,entry=max(permitted,key=lambda item:rank(item[1]))
            preferred=best if rank(entry)>0. else"parent"
            text=messages[0]["content"]
            text=re.sub(r"Measured preference (parent|candidate|history)",f"Measured preference {preferred}",text)
            messages=[dict(messages[0],content=text+" Only support-qualified weak-class rescues receive bounded floor credit.")]
        return messages
    agent.eligible=eligible
    policy.final_request=final_request



def summarize():
    result={}
    for planning in ("platform","full","half"):
        root=OUT/planning
        if not root.exists():
            continue
        for route in sorted(root.iterdir()):
            if route.name=="baseline"or not route.is_dir():
                continue
            pairs=[]
            for file in sorted(route.glob("*.json")):
                ref=root/"baseline"/file.name
                if ref.exists():
                    a,b=[json.loads(f.read_text())for f in (ref,file)]
                    pairs.append((a,b))
            if not pairs:
                continue
            row={"streams":len(pairs),"approved_rescue_calls":sum(len(b.get("rescue_checks",[]))for a,b in pairs),
                 "near_miss_calls":sum(len(b.get("near_misses",[]))for a,b in pairs)}
            for field in ("stage_mean","stage_floor","recovery","spaced_recovery","retention"):
                before=[a["phase_end"][field]for a,b in pairs]
                after=[b["phase_end"][field]for a,b in pairs]
                delta=np.subtract(after,before)
                row[field]={"baseline":mean(before),"candidate":mean(after),"minimum_delta":float(delta.min()),
                            "wins":int(sum(delta>1.e-9)),"losses":int(sum(delta< -1.e-9))}
            before=[a["terminal"]["primary"]for a,b in pairs]
            after=[b["terminal"]["primary"]for a,b in pairs]
            delta=np.subtract(after,before)
            row["terminal_f1"]={"baseline":mean(before),"candidate":mean(after),"minimum_delta":float(delta.min()),
                                "wins":int(sum(delta>1.e-9)),"losses":int(sum(delta< -1.e-9))}
            row["changed_selected_rounds"]=sum(x["selected_round"]!=y["selected_round"]
                                               for a,b in pairs for x,y in zip(a["rounds"],b["rounds"]))
            row["protocol_source_mismatches"]=[name for name in ("contest_submission.py","policy.py","gas.py","prototype.py","benchmark.py")
                                               if any(a.get("source_sha256",{}).get(name)!=b.get("source_sha256",{}).get(name)
                                                      for a,b in pairs)]
            result[planning+"/"+route.name]=row
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"summary.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("route",choices=("summary","baseline",*[f"d{d}-f{f}"for d in (25,50,100)for f in (2,5,10)]))
    parser.add_argument("--seeds",default="0,503")
    parser.add_argument("--planning",choices=("platform","full","half"),default="platform")
    parser.add_argument("--modes",nargs="+",default=["released","feedback","transfer","fresh"])
    args=parser.parse_args()
    if args.route=="summary":
        summarize()
        return
    seeds=list(map(int,args.seeds.split(",")))
    if any(seed not in (*range(20),*range(501,509),*range(601,609))for seed in seeds):
        raise ValueError("Only previously available development seeds are permitted")
    if any(mode not in ("released","feedback","transfer","fresh")for mode in args.modes):
        raise ValueError("Choose a public replay mode")
    if args.route!="baseline":
        d,f=map(int,re.fullmatch(r"d(\d+)-f(\d+)",args.route).groups())
        install(d/100000.,f/1000.)
    benchmark.OUT=OUT/args.planning/args.route
    benchmark.OUT.mkdir(parents=True,exist_ok=True)
    for seed in seeds:
        for mode in args.modes:
            AUDIT.clear()
            NEAR.clear()
            benchmark.run("A","v13",seed,mode,profile=False,planning=args.planning,review="evidence",release_mode="initial")
            path=benchmark.OUT/f"{mode}-{args.planning}-v13-A-{seed}.json"
            result=json.loads(path.read_text())
            result["rescue_checks"]=AUDIT.copy()
            result["near_misses"]=NEAR.copy()
            result["phase_end"]=rules.replay_scores("A",result["rounds"])
            result["source_sha256"]={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                                     for name in ("contest_submission.py","policy.py","gas.py","prototype.py","selection_study.py","benchmark.py")}
            path.write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
