"""Bitwise-safe engine prediction reuse experiments; never modifies production files."""
import argparse
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
from statistics import median
import sys
import time
from types import ModuleType

import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE.parent/"work/v13/engine-compute"
PUBLIC=HERE.parents[1]/"校赛/work/C"
REFERENCE=HERE.parent/"V12/engine.py"
sys.path.insert(0,str(HERE))


def load_engine(path,name):
    source=path.read_text()
    module=ModuleType(name)
    module.__file__=str(path)
    exec(compile(source,str(path),"exec"),module.__dict__)
    return module


def base_reuse_engine():
    source=REFERENCE.read_text()
    for name in ("_predict_prior","_ordinal_hidden"):
        old=f"def {name}(model, head, x):\n    base = model.predict(x).reshape(-1)"
        new=f"def {name}(model, head, x, base=None):\n    if base is None:\n        base = model.predict(x).reshape(-1)"
        if source.count(old)!=1:raise ValueError("Unexpected helper source")
        source=source.replace(old,new)
    old="def _predict_core(model, head, x):\n    prior = _predict_prior(model, head, x)"
    new="def _predict_core(model, head, x):\n    base = model.predict(x).reshape(-1)\n    prior = _predict_prior(model, head, x, base=base)"
    if source.count(old)!=1:raise ValueError("Unexpected core source")
    source=source.replace(old,new)
    source=source.replace("        group, hidden = _ordinal_hidden(model, head, x)\n        delta = _ordinal_basis",
                          "        group, hidden = _ordinal_hidden(model, head, x, base=base)\n        delta = _ordinal_basis")
    module=ModuleType("compute_base_reuse")
    exec(compile(source,str(HERE/"engine.py"),"exec"),module.__dict__)
    return module


class CandidatePredictionCache:
    """One immutable model/candidate loop; input and array identity, with strong references."""
    def __init__(self,engine,model):
        self.engine,self.model=engine,model
        self.cores,self.anchors={},{}
        self.keepalive=[]
        self.core_calls=self.anchor_calls=0

    def predict(self,head,x):
        self.keepalive.append((x,dict(head)))
        core_key=(id(x),tuple(sorted((name,id(value))for name,value in head.items()
                                    if not name.startswith("anchor_"))))
        if core_key not in self.cores:
            prior=self.engine._predict_core(self.model,head,x)
            self.core_calls+=1
            if "risk_knots" in head:
                prior=np.maximum(0.,prior+np.interp(prior,head["risk_knots"],head["risk_offsets"]))
            prior.flags.writeable=False
            self.cores[core_key]=prior
        prior=self.cores[core_key]
        if "anchor_mix" not in head:
            return prior
        names=("anchor_w1","anchor_b1","anchor_w2","anchor_b2")
        anchor_key=(id(x),tuple(id(head[name])for name in names))
        if anchor_key not in self.anchors:
            z=np.clip((x-self.model.mean)/self.model.scale,-10.,10.)
            hidden=np.tanh(z@head["anchor_w1"]+head["anchor_b1"])
            raw=(hidden@head["anchor_w2"]+head["anchor_b2"]).reshape(-1)
            ref=np.maximum(0.,raw*self.model.meta["target_scale"]+self.model.meta["target_mean"])
            ref.flags.writeable=False
            self.anchors[anchor_key]=ref
            self.anchor_calls+=1
        ref=self.anchors[anchor_key]
        return ref+float(head["anchor_mix"])*(prior-ref)


def array_digest(arrays):
    value=hashlib.sha256()
    for array in arrays:
        array=np.asarray(array)
        value.update(str(array.dtype).encode())
        value.update(str(array.shape).encode())
        value.update(array.tobytes())
    return value.hexdigest()


def serialized(head):
    stream=io.BytesIO()
    np.savez(stream,**head)
    stream.seek(0)
    with np.load(stream,allow_pickle=False)as data:
        return {name:data[name]for name in data.files}


def benchmark_pair(old,new,repeats=9):
    records=[]
    # Each callable builds its own cache. No cross-trial prediction reuse.
    old();new()
    for index in range(repeats):
        row={}
        for name,call in ((("old",old),("new",new))if index%2==0 else(("new",new),("old",old))):
            wall=time.perf_counter()
            cpu=time.process_time()
            call()
            row[name+"_cpu"]=time.process_time()-cpu
            row[name+"_wall"]=time.perf_counter()-wall
        records.append(row)
    return {"pairs":records,"cpu_old_median":median(x["old_cpu"]for x in records),
            "cpu_new_median":median(x["new_cpu"]for x in records),
            "paired_cpu_speedup_median":median(x["old_cpu"]/x["new_cpu"]for x in records),
            "wall_old_median":median(x["old_wall"]for x in records),
            "wall_new_median":median(x["new_wall"]for x in records)}


def run(repeats=9):
    import contest_submission as agent
    engine=load_engine(REFERENCE,"compute_original")
    fast=load_engine(HERE/"engine.py","compute_current")
    if not hasattr(fast,"CandidatePredictionCache"):fast=base_reuse_engine()
    legacy_engine=load_engine(HERE.parent/"V5/engine.py","compute_legacy")
    model=agent.Model.load(PUBLIC/"checkpoint.npz")
    def rows(name):
        with(PUBLIC/"public"/(name+".jsonl")).open()as stream:
            return [json.loads(line)for line in stream]
    train=rows("train")
    valid=rows("validation")
    xt,yt,_=agent.projection(train,model,"C")
    xv,_,_=agent.projection(valid,model,"C")
    heads=engine.fit_candidates(model,xt,yt,1,anchor=model)
    head=next(iter(heads.values()))
    legacy=legacy_engine.fit(model,xt[:32768],yt[:32768],1)
    anchor={"anchor_"+key:model.params[key]for key in("w1","b1","w2","b2")}
    plain=dict(head,**anchor)
    twins=[dict(plain,anchor_mix=np.asarray(alpha))for alpha in(.25,.65)]
    # This is exactly the shallow-sharing structure after mentor metadata is stripped.
    eight=[dict(item)for item in twins for _ in range(4)]
    knots=dict(head,risk_knots=np.asarray([0.,20.,60.,120.,200.]),
               risk_offsets=np.asarray([.3,-.4,.5,0.,-1.]))
    rng=np.random.default_rng(813)
    ordinal=dict(head,ord_out=rng.normal(0.,.1,(head["w_sensor"].shape[1],3)),
                 ord_bias=np.zeros(3))
    group,hidden=engine._ordinal_hidden(model,ordinal,xv[:8])
    basis=engine._ordinal_basis(ordinal,engine._predict_prior(model,ordinal,xv[:8]),group,hidden)
    ordinal["ord_coef"]=rng.normal(0.,.02,basis.shape[1])
    no_ordinal={key:value for key,value in head.items()if not key.startswith("ord_")}
    fixtures={"current":head,"legacy_v5":legacy,"serialized_current":serialized(head),
              "serialized_v5":serialized(legacy),"risk_knots_exercise":knots,
              "without_ordinal":no_ordinal,"ordinal_branch_exercise":ordinal}
    variants={"scalar":xv[:1],"batch127":xv[:127],"all_validation":xv,
              "extreme":np.vstack((xv[:8],np.full_like(xv[:1],1.e6),
                                    np.full_like(xv[:1],-1.e6),np.zeros_like(xv[:1])))}
    checks=[]
    protected=[model.mean,model.scale,*model.params.values(),xv,xt]
    protected+=[value for item in fixtures.values()for value in item.values()if isinstance(value,np.ndarray)]
    before=array_digest(protected)
    for name,item in fixtures.items():
        for input_name,x in variants.items():
            original_predict=model.predict
            calls=[]
            def counted(rows):
                calls.append(len(rows))
                return original_predict(rows)
            model.predict=counted
            baseline=engine.predict(model,item,x)
            old_calls=len(calls)
            calls.clear()
            optimized=fast.predict(model,item,x)
            new_calls=len(calls)
            model.predict=original_predict
            if (old_calls,new_calls)!=((2,1)if "ord_coef" in item else(1,1)):
                raise AssertionError("Unexpected backbone forward count")
            if not np.array_equal(baseline,optimized):
                raise AssertionError("Base reuse mismatch: "+name+"/"+input_name)
            # Reuse only alpha; all other values remain identical objects.
            twin=[dict(item,**anchor,anchor_mix=np.asarray(a))for a in(.25,.65)]
            for module in (engine,fast):
                cache=(module.CandidatePredictionCache(model)if hasattr(module,"CandidatePredictionCache")
                       else CandidatePredictionCache(module,model))
                for candidate in twin:
                    expected=engine.predict(model,candidate,x)
                    actual=cache.predict(candidate,x)
                    if not np.array_equal(expected,actual):
                        raise AssertionError("Candidate cache mismatch: "+name+"/"+input_name)
                if cache.core_calls!=1:raise AssertionError("Shared arrays did not reuse core")
            checks.append({"head":name,"input":input_name,"rows":len(x),"array_equal":True,
                           "old_backbone_calls":old_calls,"new_backbone_calls":new_calls})
    # A distinct non-alpha array must force a cache miss, even if values are equal.
    cache=CandidatePredictionCache(engine,model)
    sample=xv[:127]
    cache.predict(twins[0],sample)
    changed=dict(twins[1],output=twins[1]["output"].copy())
    actual=cache.predict(changed,sample)
    if cache.core_calls!=2 or not np.array_equal(actual,engine.predict(model,changed,xv[:127])):
        raise AssertionError("Identity key accepted a distinct array")
    if array_digest(protected)!=before:raise AssertionError("Prediction mutated model, inputs, or heads")
    def uncached(items,module=engine):
        return [module.predict(model,item,xv)for item in items]
    def cached(items,module=engine):
        instance=(module.CandidatePredictionCache(model)if hasattr(module,"CandidatePredictionCache")
                  else CandidatePredictionCache(module,model))
        return [instance.predict(item,xv)for item in items]
    timings={}
    timings["single_family_base_reuse"]=benchmark_pair(lambda:uncached([head]),lambda:uncached([head],fast),repeats)
    timings["single_family_ordinal_base_reuse"]=benchmark_pair(lambda:uncached([ordinal]),lambda:uncached([ordinal],fast),repeats)
    timings["two_anchor_families_cache"]=benchmark_pair(lambda:uncached(twins),lambda:cached(twins),repeats)
    timings["two_families_plus_three_mentor_shares_cache"]=benchmark_pair(lambda:uncached(eight),lambda:cached(eight),repeats)
    timings["two_families_combined"]=benchmark_pair(lambda:uncached(twins),lambda:cached(twins,fast),repeats)
    timings["eight_families_combined"]=benchmark_pair(lambda:uncached(eight),lambda:cached(eight,fast),repeats)
    result={"checks":checks,"array_equal_all":True,"inputs_unchanged":True,
            "head_fields":sorted(head),"legacy_head_fields":sorted(legacy),
            "train_rows":len(xt),"validation_rows":len(xv),"timings":timings,
            "thread_environment":{name:os.environ.get(name)for name in
                       ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","BASELINE_CPU_THREADS")},
            "engine_sha256":hashlib.sha256((HERE/"engine.py").read_bytes()).hexdigest(),
            "reference_engine_sha256":hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
            "optimized_implementation":"current V13 production predict and CandidatePredictionCache",
            "study_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "scope":"one immutable model/input within one candidate evaluation loop"}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"result.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({name:{key:value for key,value in row.items()if key!="pairs"}for name,row in timings.items()},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--repeats",type=int,default=9)
    arguments=parser.parse_args()
    run(arguments.repeats)
