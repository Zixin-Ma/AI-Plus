"""Paired, ten-round public replay with growing training releases and isolated audit rows."""
import argparse
from hashlib import sha256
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
OUT = HERE.parent / "work" / "v15" / "replay"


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

def codes(key):
    from hashlib import blake2b
    return int.from_bytes(blake2b(str(key).encode(),digest_size=8).digest(),"big")


def audit_window(block, seed, group, part):
    """Hold out a contiguous quarter to two fifths at a seed-specific starting point."""
    if len(block)<=1:
        return block if codes((seed,group,part))%3==0 else block[:0]
    h=codes(("enterprise11",seed,group,part))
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
                    audit[block]=codes(("enterprise11-unit",split,g))%4==0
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
                _, chosen = min(members, key=lambda item: codes(("v11-engine-coverage", split, item[0])))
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
            if codes(("v11-feedback-unit", split, group)) % 5 == 0:
                ready.extend(ids)
            continue
        field = "source_index" if key == "A" else "snapshot"
        ids.sort(key=lambda i: rows[i]["meta"][field])
        parts = np.array_split(ids, 4)
        ready.extend(parts[codes(("v11-feedback", split, group)) % 4])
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
        self.prompt_hash.update(json.dumps([messages, opts], sort_keys=True).encode())
        # Fixed planner and reviewer for a paired CPU comparison of the two harnesses.
        # Only the production gateway supplies real model decisions.
        review = "Choose one of" in messages[0]["content"]
        text = "candidate|use the measured candidate" if review else self.plan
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


# The settled V5 receipt used half-strength refits for every C round. The
# simulator supplies the recorded action but retains each version's planner reuse.
C_PLATFORM_PLAN = (("refit", "half"),) * 10


def run(key, version, split, setting="drift", profile=False, review="controlled",
        platform_c=False, treatment="base"):
    if platform_c and (key != "C" or setting not in ("anchored", "feedback")):
        raise ValueError("The matched full trace is available for C anchored and feedback")
    if version != "v15":
        sys.path.insert(0, str(HERE.parent / version.upper()))
    import contest_submission as entry
    agent = entry.runtime_for(key) if version == "v15" else entry
    if treatment != "base":
        if version != "v15" or key != "C" or split >= 1501:
            raise ValueError("C screening uses V15 and previously opened development splits")
        if treatment in ("bands", "bands-grid"):
            agent.ENGINE_PANEL = "static_prediction"
        if treatment in ("grid", "bands-grid"):
            agent.WEIGHTS["C"] = (1., .95, .90, .85)
        if treatment == "signed":
            agent.ENGINE_TAIL_WEIGHT = .08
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
    if setting in ("trace","schedule","transfer","anchored","feedback"):
        # Apply only the released row-count ratios and action schedule from the V5
        # trial to public data. The hidden samples and hidden metrics are never used.
        observed = TRACE_SCHEDULE[key]
        train_sizes = np.array([row[0] for row in observed])
        valid_sizes = np.array([row[1] for row in observed])
        train_rates = train_sizes / train_sizes[-1]
        valid_rates = valid_sizes / valid_sizes[-1]
        valid_release = partitions(valid,key,split)[0]
        if platform_c:
            valid_release[:] = 0.  # Keep the complete non-audit portion of the original public pool.
    else:
        train_rates = np.linspace(.55,1.,10)
    first = release <= train_rates[0]
    m = official.meta
    static = agent.Model(m["task"], m["paths"], m["classes"],xt[first],yt[first],
                         hidden=m["hidden"], seed=m["seed"], batch_size=m["batch_size"])
    if setting in ("official","anchored","feedback"):
        static = official
        release[:] = 0.
    else:
        static.fit(xt[first],yt[first],15)
    selection_domains = [row["answer"] if key=="A" else row["meta"]["bearing"] if key=="B"
                         else (row["meta"]["source_subset"], row["meta"]["unit"]) for row in valid]
    if setting in ("schedule","transfer","anchored","feedback"):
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
    if setting in ("schedule","transfer","anchored","feedback"):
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
            if setting in ("trace","schedule","transfer","anchored","feedback"):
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
            if setting in ("trace","schedule","transfer","anchored","feedback"):
                tool=observed[i-1][2]
            strength = "half"
            if platform_c:
                tool, strength = C_PLATFORM_PLAN[i-1]
            r.plan=f"{tool}|{strength}|test changed training release"
            r.prompt_bytes = 0
            r.prompt_hash = sha256()
            tick = time.process_time()
            entry.train(r)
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
            def digest(folder):
                return {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*.npz"))}
            report.append(dict(round=i,stage=stage,stage_id=r.stage_id,
                               chosen_artifact=r.record["selected_artifact_id"],
                               candidate_state=digest(r.candidate),selected_state=digest(parent),
                               prompt_sha256=r.prompt_hash.hexdigest(),train_ids=digest_ids(np.r_[tr,len(train)+added]),selection_ids=digest_ids(sel),audit_ids=digest_ids(np.flatnonzero(masks[stage])),scores=outcome,expert_weight=cfg.get("expert_weight"),head_family=r.record["configuration"].get("head_family"),replanned=cfg.get("replanned"),stable_followup=cfg.get("stable_followup",False),historical_probe=cfg.get("historical_probe",False),cpu=elapsed,calls=len(r.call_ids),prompt_bytes=r.prompt_bytes,checkpoint_bytes=sum(p.stat().st_size for p in r.candidate.glob("*.npz")),static=ref,metrics=pred,gains=gain,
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
                json.dumps(entry.predict(sample,parent),allow_nan=False)
            inference_us=1e6*(time.process_time()-t0)/len(samples)
    gains=[row["stage_gain"] for row in report]
    delays=[]
    for i,p in enumerate(phases):
        if i and phases[i-1]!=p:
            j=i
            while j<len(phases) and phases[j]==p and gains[j]<0:
                j+=1
            delays.append(j-i)
    result=dict(rounds=report,terminal=terminal,mean=float(np.mean(gains)),worst=min(gains),
                forget=max(r["forget"] for r in report),delay=float(np.mean(delays)),
                recovery_delays=delays)
    from objective_rules import replay_scores
    objective = replay_scores(key, report)
    result.update(stage_mean=objective["stage_mean"], stage_floor=objective["stage_floor"],
                  recovery=objective["recovery"], spaced_recovery=objective["spaced_recovery"],
                  retention=objective["retention"])
    if profile:
        result["prediction_us"]=inference_us
    suffix = "" if review == "controlled" else "-"+review
    if treatment != "base":
        suffix += "-" + treatment
    prefix = f"full-{setting}" if platform_c else setting
    (OUT/f"{prefix}{suffix}-{version}-{key}-{split}.json").write_text(json.dumps(result,indent=2))
    print(version,key,split,{k:v for k,v in result.items() if k not in ("rounds","recovery_delays")},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=list("ABC"))
    parser.add_argument("version",choices=["v5","v14","v15"])
    parser.add_argument("split",type=int,choices=[*range(20),*range(501,509),*range(601,609),*range(1401,1409),*range(1501,1509)])
    parser.add_argument("--setting",choices=["drift","official","fresh","trace","schedule","transfer","anchored","feedback"],default="drift")
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--profile",action="store_true")
    parser.add_argument("--review",choices=["controlled","measured"],default="controlled")
    parser.add_argument("--treatment", choices=("base", "bands", "grid", "bands-grid", "signed"), default="base")
    parser.add_argument("--platform-c",action="store_true")
    a=parser.parse_args()
    OUT=a.output
    run(a.task,a.version,a.split,a.setting,a.profile,a.review,a.platform_c,a.treatment)
