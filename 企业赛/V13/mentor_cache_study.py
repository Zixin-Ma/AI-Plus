"""Exact, per-fit identity memoization microbenchmark; never patches production."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import process_time,perf_counter

import numpy as np

HERE=Path(__file__).resolve().parent
import contest_submission as agent
import engine
import expert_mix
import guard

OUT=HERE.parent/"work/v13/gas/mentor-cache"


class PredictionMemo:
    """Keep source references alive; caller owns immutable model/input scope."""
    def __init__(self,model,inputs):
        self.model=model
        self.inputs=inputs
        self.memo={}
        self.hits=0
        self.misses=0

    def get(self,head,token):
        signature=tuple(sorted((name,id(value))for name,value in head.items()))
        key=(signature,token)
        if key not in self.memo:
            # Retaining the dictionary prevents id reuse even if callers discard heads.
            pred=agent.values("C",self.model,head,self.inputs[token])
            pred.setflags(write=False)
            self.memo[key]=(head,pred)
            self.misses+=1
        else:
            self.hits+=1
        return self.memo[key][1]


def public_rows(name,limit):
    file=HERE.parents[1]/"校赛/work/C/public"/(name+".jsonl")
    with file.open()as stream:
        rows=[]
        for line in stream:
            rows.append(json.loads(line))
            if len(rows)>=limit:
                break
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--rows",type=int,default=8192)
    parser.add_argument("--repeats",type=int,default=9)
    args=parser.parse_args()
    cpus=os.sched_getaffinity(0)
    os.sched_setaffinity(0,{min(cpus)})
    model=agent.Model.load(HERE.parents[1]/"校赛/work/C/checkpoint.npz")
    xt,yt,_=agent.projection(public_rows("train",2048),model,"C")
    xv,yv,_=agent.projection(public_rows("validation",args.rows),model,"C")
    # Geometry fitted to old public rows, solely to exercise the actual inference path.
    head=engine.fit_neural(model,xt,yt,epochs=1,width=48,ordinal_weight=0.,curvature=False)
    head.update({f"anchor_{key}":model.params[key]for key in ("w1","b1","w2","b2")})
    families={f"engine_{i}":dict(head,anchor_mix=np.asarray(mix))for i,mix in enumerate((.25,.65))}
    snapshot=expert_mix.reference(model,next(iter(families.values())))
    candidates={}
    for family,state in families.items():
        candidates[family]=state
        for share in (.5,.7,.85):
            candidates[f"{family}_mentor_{share:g}"]=expert_mix.attach(state,snapshot,share)
    inputs={"full":xv,"probe":xt[np.linspace(0,len(xt)-1,min(768,len(xt)),dtype=int)],
            "offset":xt[np.linspace(0,len(xt)-1,min(512,len(xt)),dtype=int)]}
    teacher,correction=expert_mix.restore(model,dict(snapshot,mentor_share=np.asarray(1.)))
    mentor={token:agent.values("C",teacher,correction,x)for token,x in inputs.items()}
    static={token:agent.values("C",model,{},x)for token,x in inputs.items()}

    def evaluate(cached):
        cache=PredictionMemo(model,inputs)
        results={}
        for family,fitted in candidates.items():
            fitted=guard.strip_mix(fitted)
            fitted.pop("life_offset",None);fitted.pop("life_ramp",None)
            raw=expert_mix.without_reference(fitted)if"mentor_share"in fitted else fitted
            values={token:cache.get(raw,token)if cached else agent.values("C",model,raw,x)
                    for token,x in inputs.items()}
            for token,pred in values.items():
                results[family+"/"+token]=pred
            # Exercise downstream offsets/weight/share in the same arithmetic order.
            training=values["offset"][:,0]
            residual=yt[np.linspace(0,len(yt)-1,min(512,len(yt)),dtype=int)]-training
            step=.15*np.median(abs(residual))
            ramp=np.quantile(training,[.2,.65])
            for offset in (0.,step):
                for weight in (.15,.35,.65,1.):
                    token="full"
                    pred=weight*guard.shift_life(values[token],offset,ramp)+(1-weight)*static[token]
                    if"mentor_share"in fitted:
                        share=float(fitted["mentor_share"])
                        pred=share*pred+(1-share)*mentor[token]
                    results[f"{family}/{offset:g}/{weight:g}"]=pred
        return results,cache

    plain,_=evaluate(False);memo,m= evaluate(True)
    assert plain.keys()==memo.keys()
    for name in plain:
        np.testing.assert_array_equal(plain[name],memo[name],err_msg=name)
    signatures=[tuple(sorted((k,id(v))for k,v in expert_mix.without_reference(h).items()))
                for h in candidates.values()]
    assert len(set(signatures))==2
    # An equal-value copy must miss; differing anchor_mix must never alias.
    test=PredictionMemo(model,inputs);first=next(iter(families.values()))
    test.get(first,"full")
    second=dict(first,anchor_mix=first["anchor_mix"].copy())
    test.get(second,"full")
    assert test.misses==2
    def digest(arrays):
        h=hashlib.sha256()
        for name,value in sorted(arrays.items()):
            h.update(name.encode());h.update(str((value.shape,value.dtype.str)).encode())
            h.update(memoryview(np.ascontiguousarray(value)).cast("B"))
        return h.hexdigest()
    prediction_sha256=[digest(plain),digest(memo)]
    assert prediction_sha256[0]==prediction_sha256[1]
    # Exercise the full reachable prediction call graph with frozen raw parameters.
    before={name:{key:np.asarray(value).copy()for key,value in state.items()}for name,state in families.items()}
    for state in families.values():
        for rows in (inputs["full"],inputs["probe"],inputs["offset"],inputs["full"][:1]):
            agent.values("C",model,state,rows)
    for name,state in families.items():
        for key,value in state.items():
            np.testing.assert_array_equal(value,before[name][key],err_msg=f"head-mutated:{name}/{key}")
    times=[[],[]];wall=[[],[]]
    for repeat in range(args.repeats):
        for choice in (repeat%2,1-repeat%2):
            start=process_time();clock=perf_counter()
            evaluate(bool(choice))
            wall[choice].append(perf_counter()-clock)
            times[choice].append(process_time()-start)
    result=dict(exact_array_equal=True,head_arrays_unchanged=True,prediction_sha256=prediction_sha256,
                cpu_seconds_by_repeat=times,wall_seconds_by_repeat=wall,compared_arrays=len(plain),candidates=len(candidates),
                unique_raw_states=len(set(signatures)),rows={k:len(x)for k,x in inputs.items()},
                cached_calls=m.misses,hits=m.hits,uncached_calls=3*len(candidates),
                cached_prediction_bytes=sum(pred.nbytes for state,pred in m.memo.values()),
                cached_arrays_readonly=all(not pred.flags.writeable for state,pred in m.memo.values()),
                median_cpu_seconds=[float(np.median(t))for t in times],
                paired_cpu_delta=float(np.median(np.subtract(times[1],times[0]))),
                cpu_speedup=float(np.median(times[0])/np.median(times[1])),
                cached_cpu_wins=int(sum(np.less(times[1],times[0]))),
                median_wall_seconds=[float(np.median(t))for t in wall],
                repeats=args.repeats,cpu=min(cpus),
                source_sha256={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                               for name in ("contest_submission.py","engine.py","expert_mix.py","guard.py","mentor_cache_study.py")})
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/f"micro-{args.rows}.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
