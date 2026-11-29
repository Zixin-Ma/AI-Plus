"""Test immutable mentor mixtures only inside their fitted train/validation context.

Only process-local wrappers change; immutable parent prediction is always untouched.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE.parent/"work/v13/context-mentor"
MODES=("released","feedback","transfer","fresh")
SEEDS=(0,503,601,605)
ROUTES=("context","grid","off")
PRIORITY=(("transfer",601),("transfer",605),("feedback",503),("fresh",0))
SOURCES=("context_mentor_study.py","expert_mix.py","contest_submission.py","engine.py",
         "benchmark.py","objective_rules.py","guard.py","serving.py","industrial.py",
         "baseline_model.py","policy.py")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signatures():
    return {name:sha(HERE/name)for name in SOURCES}


def encoded(value):
    return np.frombuffer(bytes.fromhex(value),dtype=np.uint8).copy()


def field_signature(head,name):
    value=head.get(name)
    return None if value is None else np.asarray(value).tobytes().hex()


def run_case(route,mode,seed,legacy=False):
    if seed not in SEEDS:
        raise ValueError("Only explicitly registered old development splits are permitted")
    sys.path.insert(0,str(HERE))
    import benchmark
    before=signatures()
    context_records=[]
    if legacy:
        benchmark.OUT=OUT/"v12"
        benchmark.run("C","v12",seed,mode,profile=True,review="evidence",
                      planning="platform",release_mode="initial")
        root=benchmark.OUT
    else:
        import contest_submission as agent
        import engine
        import expert_mix
        import guard
        original_train=agent.train
        original_fit=engine.fit_candidates
        original_update=agent.continue_mlp
        original_strip=guard.strip_mix
        state={}
        def stamp_fit(*args,**kwargs):
            heads=original_fit(*args,**kwargs)
            return {family:dict(head,fit_validation=encoded(state["validation_signature"]))
                    for family,head in heads.items()}
        def update(*args,**kwargs):
            result=original_update(*args,**kwargs)
            state["candidate_phase"]=True
            return result
        def strip_candidate(head):
            fitted=original_strip(head)
            # The parent hydration call is before continue_mlp; artifact/history
            # hydration calls have a different direct caller. Both must stay exact.
            caller=inspect.currentframe().f_back
            in_candidate=(caller.f_code is original_train.__code__ and state.get("candidate_phase",False))
            if route=="context"and in_candidate and not state.get("allowed",False):
                fitted=expert_mix.without_reference(fitted)
            return fitted
        def train(rnd):
            model=agent.Model.load(rnd.parent.path("checkpoint.npz"))
            head=agent.load_head(rnd.parent.path("head.npz")
                                 if "head.npz"in rnd.parent.declared_paths()else None)
            projected=agent.projection(rnd.data.training_rows(),model,"C")
            training_signature=agent.release_signature(*projected[:2])
            validation_signature=agent.release_signature(*rnd.selection)
            teacher_head=({key[len("mentor_head_"):]:value for key,value in head.items()
                           if key.startswith("mentor_head_")}if "mentor_meta"in head else head)
            teacher_train=field_signature(teacher_head,"fit_release")
            teacher_validation=field_signature(teacher_head,"fit_validation")
            allowed=bool(rnd.round_index>1 and "w_sensor"in head and
                         teacher_train==training_signature and
                         teacher_validation==validation_signature)
            state.clear()
            state.update(candidate_phase=False,allowed=allowed,validation_signature=validation_signature)
            shares=(.125,.25,.5)if route=="grid"or(route=="context"and allowed)else()
            agent.MENTOR_SHARES=shares
            original_train(rnd)
            context_records.append(dict(round=rnd.round_index,allowed=allowed,
                training_signature=training_signature,validation_signature=validation_signature,
                teacher_training_signature=teacher_train,teacher_validation_signature=teacher_validation,
                new_expert_shares=shares,selected=rnd.record["selected_artifact_id"],
                candidate_share=rnd.record["configuration"].get("mentor_share")))
        agent.train=train
        engine.fit_candidates=stamp_fit
        agent.continue_mlp=update
        guard.strip_mix=strip_candidate
        root=OUT/route
        benchmark.OUT=root
        try:
            benchmark.run("C","v13",seed,mode,profile=True,review="evidence",
                          planning="platform",release_mode="initial")
        finally:
            agent.train=original_train
            engine.fit_candidates=original_fit
            agent.continue_mlp=original_update
            guard.strip_mix=original_strip
    version="v12"if legacy else"v13"
    path=root/f"{mode}-platform-{version}-C-{seed}.json"
    result=json.loads(path.read_text())
    after=signatures()
    result["study"]=dict(route="v12"if legacy else route,source_sha256=before,
                         source_after_sha256=after,source_unchanged=before==after,
                         context=context_records,development_only=True)
    path.write_text(json.dumps(result,indent=2))
    if before!=after:
        raise RuntimeError("Source changed during the process-local ablation")


def case_path(route,mode,seed):
    return OUT/route/f"{mode}-platform-{'v12'if route=='v12'else'v13'}-C-{seed}.json"


def score(route,mode,seed):
    from objective_rules import replay_scores
    data=json.loads(case_path(route,mode,seed).read_text())
    if not data["study"]["source_unchanged"]:
        raise RuntimeError("Unverified source provenance")
    value=replay_scores("C",data["rounds"])
    result={key:value[key]for key in("stage_mean","stage_floor","recovery","retention")}
    result.update(data["terminal"])
    result.update(seed=seed,
        post_initial_updates=sum(row["round"]>1 and row["selected_round"]==row["round"]for row in data["rounds"]),
        final_selected_round=data["rounds"][-1]["selected_round"],
        mentor_adoptions=sum(row["deployed"]=="candidate"and(row.get("mentor_share")or 1.)<1.
                             for row in data["rounds"]),
        eligible_context_rounds=sum(row["allowed"]for row in data["study"]["context"]),
        cpu_seconds=sum(row["cpu"]for row in data["rounds"]),
        prediction_us=data["prediction_us"])
    return result


def summary():
    result={}
    for mode in MODES:
        for route in ROUTES:
            rows=[score(route,mode,seed)for seed in SEEDS if case_path(route,mode,seed).exists()]
            if rows:
                fields=[key for key,value in rows[0].items()
                        if key!="seed"and all(isinstance(row.get(key),(int,float))for row in rows)]
                result[mode+"/"+route]=dict(n=len(rows),means={key:mean(row[key]for row in rows)for key in fields},cases=rows)
    parity=[]
    fields=("stage","stage_id","static","metrics","gains","stage_gain","deployed",
            "head_family","expert_weight","train_ids","selection_ids","audit_ids",
            "selected_round","plan_strength")
    for seed in SEEDS:
        names=[case_path(route,"fresh",seed)for route in("off","context","v12")]
        if not all(path.exists()for path in names):
            continue
        values=[json.loads(path.read_text())for path in names]
        first=values[0]
        for other in values[1:]:
            assert first["terminal"]==other["terminal"],("fresh terminal parity",seed)
            assert all(all(a[field]==b[field]for field in fields)
                       for a,b in zip(first["rounds"],other["rounds"],strict=True)),("fresh round parity",seed)
        parity.append(seed)
    result["fresh_off_context_v12_exact_parity"]=parity
    (OUT/"summary.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({key:{"n":value["n"],"means":value["means"]}if isinstance(value,dict)else value
                      for key,value in result.items()},indent=2))


def matrix(workers):
    if not 1<=workers<=8:
        raise ValueError("At most eight isolated cases may run concurrently")
    OUT.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",BASELINE_CPU_THREADS="1")
    priority=[(route,mode,seed)for mode,seed in PRIORITY for route in ROUTES]
    rest=[(route,mode,seed)for mode in MODES for seed in SEEDS for route in ROUTES
          if (mode,seed)not in PRIORITY]
    # Four old fresh V12 controls independently establish the no-change invariant.
    jobs=priority+rest+[("v12","fresh",seed)for seed in SEEDS]
    def execute(item):
        route,mode,seed=item
        with(OUT/f"{route}-{mode}-{seed}.log").open("w")as log:
            subprocess.run([sys.executable,"-B",__file__,"case",route,mode,str(seed)],
                           env=env,stdout=log,stderr=log,check=True)
    with ThreadPoolExecutor(workers)as pool:
        list(pool.map(execute,jobs))
    summary()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("matrix","case","summary"))
    parser.add_argument("items",nargs="*")
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(HERE))
    if args.action=="case":
        route,mode,seed=args.items
        if route not in(*ROUTES,"v12")or mode not in MODES:
            parser.error("Invalid route/mode")
        run_case(route,mode,int(seed),legacy=route=="v12")
    elif args.action=="summary":summary()
    else:matrix(args.workers)


if __name__=="__main__":
    main()
