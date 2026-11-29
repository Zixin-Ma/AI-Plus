"""Paired, ten-round public replay with growing training releases and isolated audit rows."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace
from itertools import chain

import numpy as np

HERE = Path(__file__).resolve().parent
SCHOOL = HERE.parents[1] / "校赛"
WORK = SCHOOL / "work"
OUT = HERE.parent / "work" / "v13" / "replay"


# Published training and validation counts and plan actions from V5 formal run
# 80900572e91d7d33d6637088915dc5e6. No hidden examples are read.
TRACE_SCHEDULE = {'A': [(445, 1244, 'refit'),
       (445, 1244, 'continue'),
       (952, 1371, 'refit'),
       (952, 1371, 'refit'),
       (1003, 1384, 'refit'),
       (1065, 1400, 'continue'),
       (1801, 1584, 'refit'),
       (2957, 1873, 'refit'),
       (3050, 1897, 'refit'),
       (3200, 1935, 'refit')],
 'B': [(7032, 1679, 'refit'),
       (7032, 1679, 'continue'),
       (7032, 1679, 'continue'),
       (7032, 1679, 'refit'),
       (7048, 1683, 'continue'),
       (7048, 1683, 'continue'),
       (7048, 1683, 'refit'),
       (7156, 1710, 'continue'),
       (7156, 1710, 'continue'),
       (7156, 1710, 'refit')],
 'C': [(113089, 23049, 'refit'),
       (113089, 23049, 'refit'),
       (113089, 23049, 'refit'),
       (114141, 23313, 'refit'),
       (114141, 23313, 'refit'),
       (114141, 23313, 'refit'),
       (116746, 23965, 'refit'),
       (116746, 23965, 'refit'),
       (117909, 24256, 'refit'),
       (117909, 24256, 'refit')]}

PLATFORM_PLANS = {'A': [('refit', 'full'), ('continue', 'half'), ('refit', 'full'), ('refit', 'full'), ('refit', 'full'), ('continue', 'half'), ('refit', 'full'), ('refit', 'half'), ('refit', 'half'), ('refit', 'half')], 'B': [('refit', 'full'), ('continue', 'half'), ('continue', 'half'), ('refit', 'half'), ('continue', 'half'), ('continue', 'half'), ('refit', 'half'), ('continue', 'half'), ('continue', 'half'), ('refit', 'half')], 'C': [('refit', 'full'), ('refit', 'full'), ('continue', 'half'), ('refit', 'full'), ('continue', 'half'), ('refit', 'full'), ('refit', 'full'), ('continue', 'half'), ('refit', 'half'), ('continue', 'half')]}

def codes(key):
    from hashlib import blake2b
    return int.from_bytes(blake2b(str(key).encode(),digest_size=8).digest(),"big")


def audit_window(block, seed, group, part):
    """Hold out a contiguous quarter to two fifths at a seed-specific starting point."""
    if len(block)<=1:
        return block if codes((seed,group,part))%3==0 else block[:0]
    h=codes(("enterprise13",seed,group,part))
    width=max(1, min(len(block)-1, round(len(block)*(.25+(h%151)/1000))))
    start=(h//151)%(len(block)-width+1)
    return block[start:start+width]


def digest_ids(ids):
    import hashlib
    return hashlib.blake2b(np.asarray(ids,dtype="<i8").tobytes(),digest_size=12).hexdigest()


def partitions(rows, key, split):
    groups = {}
    for i, row in enumerate(rows):
        m = row["meta"]
        g = row["answer"] if key == "A" else m["bearing"] if key == "B" else (m["source_subset"], m["unit"])
        groups.setdefault(g, []).append(i)
    phase = np.zeros(len(rows), dtype=int)
    audit = np.zeros(len(rows), dtype=bool)
    release = np.zeros(len(rows))
    for g, ids in groups.items():
        ids = np.asarray(ids)
        if key != "A":
            ids = ids[np.argsort([rows[i]["meta"]["snapshot" if key == "B" else "cycle"] for i in ids])]
        for n, block in enumerate(np.array_split(ids, 4)):
            phase[block] = n
            # Blocked halves for gas and bearing. Hold out whole engines for C.
            if split >= 101:
                if key=="C":
                    audit[block]=codes(("enterprise13-unit",split,g))%4==0
                else:
                    audit[audit_window(block,split,g,n)]=True
            elif split >= 8:
                import hashlib
                seed = f"enterprise4-{split}-{g}"
                code = int.from_bytes(hashlib.sha256(seed.encode()).digest()[:4], "big")
                if key == "C":
                    audit[block] = code % 4 == 0
                else:
                    audit[np.array_split(block, 3)[(code+n) % 3]] = True
            elif split >= 5:
                if key == "C":
                    audit[block] = (g[1] % 5 == split - 5)
                else:
                    # Rotate contiguous within-stage blocks across classes/devices and phases.
                    import hashlib
                    domain = int.from_bytes(hashlib.blake2b(str(g).encode(), digest_size=2).digest(), "big")
                    pick = (domain + n + split - 5) % 4
                    audit[np.array_split(block, 4)[pick]] = True
            elif key == "C":
                audit[block] = (g[1] % 3 == 1) if split==2 else (g[1] % 4 == split-2) if split>=3 else (g[1] % 2 == split)
            else:
                audit[np.array_split(block, 3)[1] if split==2 else np.array_split(block,4)[split-2] if split>=3 else np.array_split(block, 2)[split]] = True
        release[ids] = (np.arange(len(ids)) + .5) / len(ids)
    if key == "C" and split >= 501:
        fleet = {}
        for unit, rows_of_unit in groups.items():
            fleet.setdefault(unit[0], []).append((unit, rows_of_unit))
        for members in fleet.values():
            if not any(audit[ids[0]] for _, ids in members):
                _, chosen = min(members, key=lambda item: codes(("v13-engine-coverage", split, item[0])))
                audit[chosen] = True
    return release, phase, audit


def feedback_pool(rows, key, split, audit):
    """Designate separate labeled feedback before any model is trained."""
    groups = {}
    for i, row in enumerate(rows):
        if audit[i]:
            continue
        meta = row["meta"]
        group = row["answer"] if key == "A" else meta["bearing"] if key == "B" else (meta["source_subset"], meta["unit"])
        groups.setdefault(group, []).append(i)
    ready = []
    for group, ids in groups.items():
        if key == "C":
            if codes(("v13-feedback-unit", split, group)) % 5 == 0:
                ready.extend(ids)
            continue
        field = "source_index" if key == "A" else "snapshot"
        ids.sort(key=lambda i: rows[i]["meta"][field])
        parts = np.array_split(ids, 4)
        ready.extend(parts[codes(("v13-feedback", split, group)) % 4])
    return np.asarray(sorted(ready), dtype=int)


class Parent:
    def __init__(self, folder):
        self.folder = folder
        self.artifact_id = folder.name

    def path(self, name):
        return self.folder / name

    def declared_paths(self):
        return [p.name for p in self.folder.glob("*.npz")]


class PublicRound:
    model_name = "Qwen/Qwen3.8-27B"
    max_output_tokens = 56

    def history(self):
        return self.records

    def model(self, messages, **opts):
        # Fixed planner and reviewer for a paired CPU comparison of the two harnesses.
        # Only the production gateway supplies real model decisions.
        review = "Choose one of" in messages[0]["content"]
        text = "candidate|use the measured candidate" if review else self.plan
        if review and getattr(self, "review_mode", "") == "evidence":
            import re
            match = re.search(r"Measured preference (parent|candidate|history)",messages[0]["content"])
            if match:
                best = match.group(1)
            else:
                # V5 describes passing signed gains rather than spelling out a
                # preferred option. Never turn absence of that newer phrase into
                # an unconditional veto of an older baseline.
                panel = self.candidate_config["scores"]
                sign = 1 if self.dataset_key == "A" else -1
                passing = [name for name, score in panel.items()
                           if name != "parent" and score["allowed"] and
                           sign*(score["primary"]-panel["parent"]["primary"]) > 1e-8]
                best = max(passing,key=lambda name:sign*panel[name]["primary"]) if passing else "parent"
            text = best + "|follow the declared public evidence preference"
        if review and getattr(self, "review_mode", "") == "measured":
            cfg = self.candidate_config
            panel = cfg["scores"]
            allowed = [n for n in panel if n != "parent" and self.agent.eligible(self.dataset_key, panel["parent"], panel[n])]
            if allowed:
                sign = 1 if self.dataset_key == "A" else -1
                best = max(allowed, key=lambda n: sign*panel[n]["primary"])
            else:
                best = "parent"
            text = best + "|best permitted measured primary"
        self.prompt_bytes += sum(len(m["content"].encode()) for m in messages)
        self.call_ids.append("offline-" + str(len(self.call_ids)+1))
        return SimpleNamespace(text=text)

    def submit_candidate(self, folder, **spec):
        self.candidate_config = spec["configuration"]
        self.candidate = self.root/f"round-{self.round_index}"
        shutil.copytree(folder,self.candidate)
        model,head,_ = self.agent.artifact(self.candidate)
        x,y = self.selection
        score = self.agent.metric(self.dataset_key,y,self.agent.values(self.dataset_key,model,head,x))
        return {"artifact_id":self.candidate.name,"summary":{"metrics":{self.agent.METRIC[self.dataset_key]:score}}}

    def restore_artifact(self, name, dest):
        return shutil.copytree(self.root/name,dest)

    def finish(self, **record):
        self.record = record


def run(key, version, split, setting="released", profile=False, review="evidence", ablation=None, planning="platform", release_mode="initial"):
    if version != "v13":
        sys.path.insert(0,str(HERE.parent/version.upper()))
    import contest_submission as agent
    if ablation:
        if version != "v13" or split >= 701:
            raise ValueError("Controller variants are restricted to V13 development only")
        agent.NASA_POLICY = ablation[0]
    base = WORK/key
    def read(name):
        with (base/"public"/(name+".jsonl")).open() as f:
            return [json.loads(line) for line in f]
    train, valid = read("train"), read("validation")
    release,_,_ = partitions(train,key,split)
    _,phase,audit = partitions(valid,key,split)
    official = agent.Model.load(base/"checkpoint.npz")
    xt,yt,_ = agent.projection(train,official,key)
    xv,yv,_ = agent.projection(valid,official,key)
    # Rebuild the starting model on the first release: later training pairs are unseen.
    if setting in ("trace","schedule","transfer","anchored","feedback","released"):
        # Apply only the released row-count ratios and action schedule from the V5
        # trial to public data. The hidden samples and hidden metrics are never used.
        observed = TRACE_SCHEDULE[key]
        train_sizes = np.array([row[0] for row in observed])
        valid_sizes = np.array([row[1] for row in observed])
        train_rates = train_sizes / train_sizes[-1]
        valid_rates = valid_sizes / valid_sizes[-1]
        valid_release = partitions(valid,key,split)[0]
    else:
        train_rates = np.linspace(.55,1.,10)
    first = release <= train_rates[0]
    m = official.meta
    static = agent.Model(m["task"], m["paths"], m["classes"],xt[first],yt[first],
                         hidden=m["hidden"], seed=m["seed"], batch_size=m["batch_size"])
    if setting in ("official","anchored","feedback","released","transfer"):
        static = official
        if release_mode in ("complete","initial"):
            release[:] = 0.
    else:
        static.fit(xt[first],yt[first],15)
    selection_domains = [row["answer"] if key=="A" else row["meta"]["bearing"] if key=="B"
                         else (row["meta"]["source_subset"], row["meta"]["unit"]) for row in valid]
    if setting in ("schedule","transfer","anchored","feedback","released"):
        # Stages follow the observed V5 round sequence. Public-only domains are proxies.
        if key == "A":
            import hashlib
            for label in set(selection_domains):
                ids = [i for i,v in enumerate(selection_domains) if v == label]
                ids.sort(key=lambda i: valid[i]["meta"]["source_index"])
                for group, block in enumerate(np.array_split(ids, 8)):
                    phase[block] = group
                    audit[block] = False
                    if split>=101:
                        audit[audit_window(block,split,label,group)]=True
                    elif len(block):
                        fold = (group+split)%3 if split < 14 else int.from_bytes(hashlib.blake2b(f"{split}:{label}:{group}".encode(), digest_size=4).digest(), "big") % 3
                        audit[np.array_split(block, 3)[fold]] = True
        elif key == "B":
            phase = np.array([int(v.split("_")[0][-1])-1 for v in selection_domains])
        else:
            phase = np.array([int(v[0][-1])-1 for v in selection_domains])
    feedback = feedback_pool(valid,key,split,audit) if setting == "feedback" else np.empty(0,dtype=int)
    is_feedback = np.zeros(len(valid), dtype=bool)
    is_feedback[feedback] = True
    if setting == "feedback" and key == "C":
        units = [selection_domains[j] for j in feedback]
        engine_boundaries = np.asarray([0]+[j for j in range(1,len(units)) if units[j-1]!=units[j]]+[len(units)])
    # Platform deployments sometimes omit device metadata.
    for r in train+valid:
        r.pop("meta",None)
    OUT.mkdir(exist_ok=True,parents=True)
    records, report, seen, peaks = [], [], set(), {}
    phases = [0,0,1,1,2,2,3,3,0,1] if split==0 else [2,2,0,0,3,3,1,1,2,0]
    if split == 2:
        phases = [3,3,2,2,1,1,0,0,3,2]
    if split==3:
        phases=[1,3,0,2,1,0,3,2,2,1]
    elif split==4:
        phases=[3,0,3,1,1,2,0,2,1,3]
    if split >= 14:
        phases = np.random.default_rng(6020+split).permutation([0,0,0,1,1,1,2,2,3,3]).tolist()
    elif split >= 5:
        phases = {5:[0,2,3,1,0,3,1,2,2,0], 6:[2,1,3,0,1,3,2,0,0,1],
                  7:[3,3,1,2,0,2,1,3,0,2],
                  8:[2,0,2,3,1,1,0,3,2,1],9:[1,3,3,0,2,1,0,2,3,0],
                  10:[0,3,1,2,2,0,1,3,1,0],
                  11:[2,2,0,3,2,1,0,0,3,1],12:[3,1,1,0,2,1,3,0,2,2],
                  13:[1,0,3,3,2,1,0,2,0,1]}[split]
    if setting in ("schedule","transfer","anchored","feedback","released"):
        phases = {"A":[0,0,1,1,2,3,4,5,6,7], "B":[0,0,0,0,1,1,1,2,2,2],
                  "C":[0,0,0,1,1,1,2,2,3,3]}[key]
    masks = [(phase==p)&audit for p in range(max(phases)+1)]
    def metrics(model,head):
        pred = agent.values(key,model,head,xv[audit])
        return [agent.metric(key,yv[mask],pred[mask[audit]]) for mask in masks]
    ref = metrics(static,{})
    with tempfile.TemporaryDirectory(dir=OUT) as t:
        root = Path(t)
        os.environ["CONTEST_WORK"]=t
        parent=root/"initial"; parent.mkdir(); static.save(parent/"checkpoint.npz")
        paths=[parent]
        stage_count = 0
        for i,stage in enumerate(phases,1):
            if i==1 or phases[i-2]!=stage:
                stage_count += 1
            tr=np.flatnonzero(release <= train_rates[i-1])
            added = feedback[:0]
            if setting == "feedback":
                fraction = (train_sizes[i-1]-train_sizes[0])/max(1,train_sizes[-1]-train_sizes[0])
                count = round(fraction*len(feedback))
                if key == "C" and 0 < count < len(feedback):
                    # Add a whole engine at once. Whole audit engines have already been excluded.
                    count = int(engine_boundaries[np.searchsorted(engine_boundaries,count,side="right")-1])
                added = feedback[:count]
            sel=np.flatnonzero((phase==stage)&~audit)
            if setting in ("trace","schedule","transfer","anchored","feedback","released"):
                sel = np.flatnonzero((valid_release <= valid_rates[i-1]) & ~audit & ~is_feedback)
            if setting=="transfer":
                sel=sel[phase[sel]!=stage]
            if setting == "fresh":
                # Each visit receives a different selection block inside each domain.
                # The audit side remains completely isolated in this replay.
                visit = phases[:i-1].count(stage)
                visits = phases.count(stage)
                buckets = {}
                for j in sel:
                    buckets.setdefault(selection_domains[j], []).append(j)
                parts = [np.array_split(ids, visits)[visit] for ids in buckets.values()]
                sel = np.asarray(sorted(index for part in parts for index in part), dtype=int)
            r=PublicRound()
            r.review_mode = review
            r.agent,r.root,r.dataset_key,r.round_index=agent,root,key,i
            r.parent,r.records,r.call_ids=Parent(parent),records,[]
            r.stage_id=f"{key}-public-{stage_count:02d}"
            r.artifacts=[{"artifact_id":p.name} for p in paths]
            r.selection=(xv[sel],yv[sel])
            r.data=SimpleNamespace(training_rows=lambda:chain((train[j] for j in tr),(valid[j] for j in added)),
                                   validation_rows=lambda:(valid[j] for j in sel))
            # Include backbone-only actions for bearings, matching the prevalent V2 choice.
            tool="adam" if key=="B" and i not in (1,5,9) else "refit"
            if setting in ("trace","schedule","transfer","anchored","feedback","released"):
                tool=observed[i-1][2]
            strength = planning
            if planning == "platform":
                tool, strength = PLATFORM_PLANS[key][i-1]
            r.plan=f"{tool}|{strength}|test changed training release"
            r.prompt_bytes = 0
            tick = time.process_time()
            agent.train(r)
            elapsed = time.process_time()-tick
            paths.append(r.candidate)
            r.record["id"]=f"{key}-{i}"
            r.record["stage_id"]=r.stage_id
            records.append(r.record)
            parent=root/r.record["selected_artifact_id"]
            model,head,_=agent.artifact(parent)
            pred=metrics(model,head)
            gain=[agent.gain(key,a,b)/max(a,1e-9) for a,b in zip(ref,pred)]
            if key == "C":
                error = agent.values(key,model,head,xv[masks[stage]])[:,0]-yv[masks[stage]]
                nasa = float(np.mean(np.expm1(np.maximum(error/10.,-error/13.))))
            drops=[max(0.,peaks[p]-gain[p]) for p in seen]
            seen.add(stage)
            for p in seen:
                peaks[p]=max(peaks.get(p,-np.inf),gain[p])
            cfg = r.record["configuration"]
            outcome = {a:{k:v for k,v in values.items() if k in ("primary","worst","floor","memory_loss","release_movement","allowed","tail_log_risk","condition_floor","shift_floor")}
                       for a,values in cfg["scores"].items()}
            report.append(dict(round=i,stage=stage,stage_id=r.stage_id,
                       selected_round=int(r.record["selected_artifact_id"].split("-")[-1]) if r.record["selected_artifact_id"].startswith("round-") else 0,
                       plan_tool=(cfg.get("plan")or{}).get("tool"),
                       plan_strength=(cfg.get("plan")or{}).get("strength"),
                       same_training=cfg.get("same_training"),
                       mentor_share=cfg.get("mentor_share"),
                       train_ids=digest_ids(np.r_[tr,len(train)+added]),selection_ids=digest_ids(sel),audit_ids=digest_ids(np.flatnonzero(masks[stage])),scores=outcome,expert_weight=cfg.get("expert_weight"),head_family=r.record["configuration"].get("head_family"),replanned=cfg.get("replanned"),stable_followup=cfg.get("stable_followup",False),historical_probe=cfg.get("historical_probe",False),cpu=elapsed,calls=len(r.call_ids),prompt_bytes=r.prompt_bytes,checkpoint_bytes=sum(p.stat().st_size for p in r.candidate.glob("*.npz")),static=ref,metrics=pred,gains=gain,
                       nasa_mean=nasa if key=="C" else None,stage_gain=gain[stage],forget=max(drops,default=0.),train=len(tr)+len(added),feedback_count=len(added),
                       selection=len(sel),audit=int(masks[stage].sum()),deployed=r.record["configuration"]["deployed"]))
        audit_rows = np.flatnonzero(audit)
        final_model, final_head, _ = agent.artifact(parent)
        terminal_pred = agent.values(key, final_model, final_head, xv[audit])
        true = yv[audit]
        terminal = dict(n=len(true), audit_ids=digest_ids(audit_rows),
                        primary=agent.metric(key,true,terminal_pred))
        if key=="A":
            terminal["accuracy"] = float(np.mean(terminal_pred.argmax(axis=1)==true))
        else:
            error = terminal_pred[:,0] - true
            terminal["mae"] = float(np.mean(np.abs(error)))
            if key=="C":
                terminal["nasa_per_row"] = float(np.mean(np.expm1(np.maximum(error/10., -error/13.))))
                terminal["late_nasa_per_row"] = float(np.mean(np.expm1(np.maximum(0.,error/10.))))
                terminal["early_nasa_per_row"] = float(np.mean(np.expm1(np.maximum(0.,-error/13.))))
        if profile:
            ids=np.linspace(0,len(valid)-1,min(512,len(valid)),dtype=int)
            task=m["task"]
            samples=[SimpleNamespace(inputs=valid[j]["inputs"],task=task,dataset_key=key) for j in ids]
            t0=time.process_time()
            for sample in samples:
                json.dumps(agent.predict(sample,parent),allow_nan=False)
            inference_us=1e6*(time.process_time()-t0)/len(samples)
    gains=[row["stage_gain"] for row in report]
    delays=[]
    for i,p in enumerate(phases):
        if i and phases[i-1]!=p:
            j=i
            while j<len(phases) and phases[j]==p and gains[j]<0:
                j+=1
            delays.append(j-i)
    result=dict(initial_train_rows=len(train),initial_validation_rows=len(valid),planning=planning,release_mode=release_mode,review=review,rounds=report,terminal=terminal,mean=float(np.mean(gains)),worst=min(gains),
                forget=max(r["forget"] for r in report),delay=float(np.mean(delays)),
                recovery_delays=delays)
    stage_means = [float(np.mean([r["stage_gain"] for r in report if r["stage"] == p])) for p in sorted(set(phases))]
    result.update(stage_means=stage_means, stage_mean=float(np.mean(stage_means)), stage_floor=min(stage_means))
    if profile:
        result["prediction_us"]=inference_us
    (OUT/f"{setting}-{planning}-{version}-{key}-{split}.json").write_text(json.dumps(result,indent=2))
    print(version,key,split,{k:v for k,v in result.items() if k not in ("rounds","recovery_delays")},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=list("ABC"))
    parser.add_argument("version",choices=["v5","v11","v12","v13"])
    parser.add_argument("split",type=int,choices=[*range(20),*range(501,509),*range(601,609),*range(701,709)])
    parser.add_argument("--setting",choices=["released","drift","official","fresh","trace","schedule","transfer","anchored","feedback"],default="drift")
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--profile",action="store_true")
    parser.add_argument("--review",choices=["controlled","measured","evidence"],default="evidence")
    parser.add_argument("--planning",choices=["half","full","platform"],default="platform")
    parser.add_argument("--release-mode",choices=["initial","growing","complete"],default="initial")
    parser.add_argument("--ablation",nargs="+",choices=["legacy","tight","strata","anchor","envelope"])
    a=parser.parse_args()
    OUT=a.output
    run(a.task,a.version,a.split,a.setting,a.profile,a.review,a.ablation,a.planning,a.release_mode)
