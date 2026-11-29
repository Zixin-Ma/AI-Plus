"""Paired source-only bearing RUL calibration, device holdouts and public streamed deployment."""
import json
import os
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VERSIONS = HERE.parent
OUT = VERSIONS/"work/v9/bearing"
OUT.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(VERSIONS/"V8"))


def load(name, path):
    spec = spec_from_file_location(name, path)
    result = module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


v8 = load("fixed_bearing_eight", VERSIONS/"V8/bearing.py")
v5 = load("fixed_bearing_five", VERSIONS/"V5/bearing.py")
data = load("sources_bearing", VERSIONS/"V3/bearing_v3_study.py")
control = load("bearing_reference_study", VERSIONS/"V8/bearing_v8_study.py")
ROUTES = ["v5","v8","unit","unitgate","ratio","center","split","tail","stage","trust","anchor","shrunk","affine","angular","mixture","risk","bary","correct"]


def ordered_runs(y):
    delta = np.diff(y)
    if len(y)<32 or np.mean(delta>=0)>.14: return []
    edges = np.r_[0,1+np.flatnonzero(delta>0.),len(y)]
    spans=[slice(a,b) for a,b in zip(edges[:-1],edges[1:]) if b-a>=10]
    return spans if 3<=len(spans)<=80 and sum(s.stop-s.start for s in spans)>=.85*len(y) else []


def features(m,h,x,route):
    names=[json.loads(t)[-1][1] for t in m.meta["paths"]]
    def pair(first):
        cols=[i for i,name in enumerate(names) if name==first]
        return np.log(np.maximum(x[:,cols],1e-9))
    lo=pair("band1_energy_0_2k"); mid=pair("band2_energy_2k_6k"); hi=pair("band3_energy_6k_12k")
    freq=v8.order_evidence(x,h["order_cols"])
    prob=np.exp(7*(freq-freq.max(1)[:,None]));prob/=prob.sum(1)[:,None]
    if route=="angular": return np.c_[prob[:,[0,2]],(mid-lo).mean(1),(hi-lo).mean(1)]
    if route=="ratio": return np.c_[(mid-lo).mean(1),(hi-lo).mean(1),lo[:,0]-lo[:,1],hi[:,0]-hi[:,1]]
    if route=="center": return np.c_[lo,mid,hi]
    return np.c_[prob[:,[0,2]],(mid-lo).mean(1),(hi-mid).mean(1),lo[:,0]-lo[:,1],hi[:,0]-hi[:,1],pair("kurtosis").mean(1),lo.mean(1)]


def calibrate(m,h,x,y,route):
    if route=="v8": return h
    if route=="v5": return v5.fit(m,x,y,1)
    if route=="production": return load("actual_b9",HERE/"bearing.py").fit(m,x,y,1)
    mode,*av=route.split("_"); amount=float(av[0]) if av else .6
    spans=ordered_runs(y)
    if not spans or "curve_bands" not in h:return h
    if mode in ("support","energygate","frequencygate","robustgate","strictgate"):
        tuned=calibrate(m,h,x,y,"release_"+str(amount))
        if tuned is h:return h
        names=[json.loads(k)[-1][1] for k in m.meta["paths"]]
        allowed={"frequencygate":["spectral_centroid"],"energygate":["rms","band3_energy_6k_12k"]}.get(mode,["rms","spectral_centroid","spectral_rms"])
        cols=np.array([i for i,v in enumerate(names) if v in allowed],dtype=int)
        qs=[.025,.975] if mode=="robustgate" else [.005,.995]
        bounds=np.quantile(x[:,cols],qs,axis=0)
        return {**tuned,"support_cols":cols,"support_bounds":bounds,"support_count":np.asarray(1 if mode=="strictgate" or len(cols)<4 else 2),"source_coef":h["coef"],"source_means":h["order_means"]}
    if mode in ("endpoint","attenuated","terminal","tempered","complete","observed","trustgate","gated","equalized","runmedian","shapesafe","strict","safejack","rankgate","release","native","verified","hybrid","steady","exposure","qualified"):
        threshold=max(3,int(np.ceil(2*len(spans)/3)))
        actual=sum(abs(y[s.stop-1])<=1e-8 and np.ptp(y[s])>0. for s in spans)
        plausible=sum(y[s.stop-1]<=max(1.,.1*np.max(y[s])) for s in spans)
        if plausible<threshold:return h
        if actual>=threshold:
            branch={"release":"offset","qualified":"offset","native":"fixed","verified":"offset","hybrid":"offset","steady":"medium","exposure":"offset","endpoint":"medium","attenuated":"paired","terminal":"dual","tempered":"fixed","complete":"low","observed":"staged","trustgate":"offset","equalized":"balanced","safejack":"jack","rankgate":"central","shapesafe":"tight"}.get(mode,"medium")
            return calibrate(m,h,x,y,branch+"_"+str(amount))
        if mode in ("strict","verified"):return h
        if mode in ("equalized","gated","safejack","shapesafe"):
            return calibrate(m,h,x,y,"risk_0.5")
        # Without measured failure, only use device-average bias, never distort the three priors.
        if mode in ("terminal","tempered","trustgate"):return calibrate(m,h,x,y,"unit_0.5")
        err=y-v8.predict(m,h,x)
        center=np.median([np.mean(err[s]) for s in spans]);limit=np.median(abs(err))
        if mode in ("hybrid","qualified"): center=np.mean([np.mean(err[s]) for s in spans])
        if mode=="exposure": center=np.quantile([np.mean(err[s]) for s in spans],.65)
        coef=h["coef"].copy();coef[0]+=.35*np.clip(center,-limit,limit)
        return {**h,"coef":coef}
    if mode in ("paired","dual","offset","gentle","tight","model","pure","mid","mix","low","medium","light","env","signal","fixed","balanced","staged","central"):
        head=landmarks(m,h,x,y,spans,"jack",amount)
        if mode=="pure":return head
        if mode in ("paired","dual","tight","mix","model"):
            second={"paired":"unit_0.35","dual":"risk_0.55","tight":"shoulder_0.30","mix":"risk_0.30","model":"source_0.45"}[mode]
            return calibrate(m,head,x,y,second)
        er=y-v8.predict(m,head,x)
        centers=[np.mean(er[s]) for s in spans]
        typical=np.median(centers)
        lim=np.median(abs(er))
        if mode=="balanced":typical=np.mean(centers)
        if mode=="staged":
            # The midlife window gives each device comparable representation.
            typical=np.median([np.mean(er[np.array_split(np.arange(s.start,s.stop),3)[1]]) for s in spans])
        if mode=="central":typical=np.median([np.median(er[s]) for s in spans])
        power={"low":.20,"medium":.35,"light":.10,"fixed":.5,"gentle":.30,"env":.24,"signal":.4,"offset":.65}.get(mode,.4)
        c=head["coef"].copy()
        c[0]+=power*np.clip(typical,-lim,lim)
        return {**head,"coef":c}
    if mode.startswith(("prior","slope","tangent","combo","metric","jack","barrier","order","pooled","proj","elastic","align")):
        return landmarks(m,h,x,y,spans,mode,amount)
    u=features(m,h,x,mode)
    loc=np.median(u,0); scale=np.maximum(np.quantile(u,.8,axis=0)-np.quantile(u,.2,axis=0),1e-4)
    u=np.clip((u-loc)/scale,-4.,4.)
    old=v8.predict(m,h,x)
    base=m.predict(x)
    error=y-old
    # A physical condition can span several machines. Each device contributes its
    # own stage prototypes instead of borrowing every window from a long device.
    centers=[];bias=[];ids=[];strength=[];life=[]
    for i,s in enumerate(spans):
        pieces=np.array_split(np.arange(s.start,s.stop),3) if mode not in ("unit","unitgate","center","angular") else [np.arange(s.start,s.stop)]
        for t in pieces:
            centers.append(np.median(u[t],0))
            strength.append(np.mean((base[t]-old[t])*error[t])/max(np.mean((base[t]-old[t])**2),1.))
            v=np.median(error[t]) if mode in ("tail","shrunk","risk") else error[t].mean()
            bias.append(v); ids.append(i); life.append(y[t].mean())
    centers=np.stack(centers); ids=np.asarray(ids); life=np.asarray(life);bias=np.asarray(bias)
    # A fixed low cost student map compiles the estimated changes into the V8 residual.
    ix=np.linspace(0,len(y)-1,min(len(y),2048),dtype=int)
    dist=np.mean((u[ix,None,:]-centers[None,:,:])**2,axis=2)
    weights=np.exp(-(dist-dist.min(1)[:,None])/(.18 if mode in ("split","risk","correct") else .65))
    if mode not in ("mixture","bary"):
        source=np.full(len(y),-1)
        for i,s in enumerate(spans):source[s]=i
        weights[ids[None,:]==source[ix,None]]=0.
    weights/=np.maximum(weights.sum(1)[:,None],1e-9)
    direction=weights@bias
    if mode in ("trust","anchor"):
        strength=np.clip(strength,0,1)
        direction=(weights@strength)*(base[ix]-old[ix])
    if mode in ("unitgate","risk","shrunk"):
        second=weights@(bias**2)
        direction*=np.maximum(0.,.20+abs(direction)/np.sqrt(np.maximum(second,1.)))
    if mode in ("stage","correct","bary"):
        direction=weights@life-old[ix]
    if mode=="affine":
        med=np.quantile(old,[.33,.67]);bins=np.searchsorted(med,old[ix])
        for j in range(3):
            ii=ix[bins==j];direction[bins==j]=.5*direction[bins==j]+.5*np.median(error[ii])
    if mode in ("anchor","tail"):
        direction=np.minimum(direction,0.)
    if mode in ("mass","pivot","load","conserve","shoulder","tilt","margin","rescale","window","clip","source","contrast","centerlife","deviation","skew","reinforce","switch","guarded","capped"):
        evidence=v8.order_evidence(x[ix],h["order_cols"])
        vote=np.exp(7*(evidence-evidence.max(1)[:,None]));vote/=vote.sum(1)[:,None]
        if mode in ("mass","pivot"): direction-=np.mean(direction)
        if mode=="pivot": direction*=1.5
        if mode in ("source","contrast","deviation","centerlife"):
            labels=np.stack([features(m,h,x[s],"angular").mean(0) for s in spans])
            mean_e=np.array([error[s].mean() for s in spans])
            mean_t=np.array([y[s].mean() for s in spans])
            mass=np.array([s.stop-s.start for s in spans])
            dim=labels.shape[1]
            mu=np.average(labels,axis=0,weights=np.sqrt(mass))
            sig=np.maximum(labels.std(0),1e-3)
            def matrix(ff):
                return np.c_[np.ones(len(ff)),np.clip((ff-mu)/sig,-3,3)]
            source=matrix(labels); tar=mean_t if mode=="centerlife" else mean_e
            ww=mass**.5;ww/=ww.mean()
            normal=source.T@(ww[:,None]*source)+.35*len(spans)*np.eye(dim+1)
            learned=matrix(features(m,h,x[ix],"angular"))@np.linalg.solve(normal,source.T@(ww*tar))
            if mode=="centerlife":learned-=old[ix]
            direction=learned
            if mode=="deviation":direction-=np.mean(direction)
            if mode=="contrast":direction-=np.median(direction)
        if mode in ("conserve","tilt","skew","rescale","margin","load","guarded","capped"):
            slow,fast=vote[:,0],vote[:,2]
            # Preserve the trained marginal correction while allowing operating orders to differ.
            if mode=="conserve":direction=(1-fast)*direction;direction-=np.mean(direction)
            if mode=="load":direction*=(1-fast)**2
            if mode=="tilt":direction*=1-2*fast
            if mode=="skew":direction=direction*(slow-fast)
            if mode in ("margin","rescale","guarded","capped"):
                lo,hi=np.quantile(base,[.35,.8])
                rising=np.clip((base[ix]-lo)/max(hi-lo,1.),0.,1.)
                if mode=="margin": direction*=1-rising
                elif mode=="rescale": direction*=1-2*rising
                elif mode=="capped": direction*=1.-rising*fast
                else:direction*=1.-2*np.maximum(rising,fast)
        if mode=="shoulder":
            order=np.quantile(old,[.25,.85]);rank=np.clip((old[ix]-order[0])/max(np.ptp(order),1.),0,1)
            direction*=1.-2*rank
        if mode=="clip":
            direction-=np.mean(direction);direction=np.minimum(direction,0.)
        if mode=="window":
            direction-=np.median(direction)
        if mode=="reinforce":
            direction+=.6*(weights@life-old[ix])
        if mode=="switch":
            direction*=np.clip((np.quantile(y,.67)-old[ix])/max(np.median(y),1.),-1,1)
    bound=max(np.median(abs(error)),1.)
    direction=np.clip(direction,-1.25*bound,1.25*bound)
    design=v8._design(x[ix],h)
    gram=design.T@design
    gram.flat[::len(gram)+1]+=.035*len(ix)
    change=np.linalg.solve(gram,design.T@direction)
    return {**h,"coef":h["coef"]+amount*change}


def landmarks(m,h,x,y,spans,mode,amount):
    ix=np.linspace(0,len(y)-1,min(1800,len(y)),dtype=int); xx=x[ix]
    pred=v8.predict(m,h,xx); error=y[ix]-pred
    if mode in ("slope","barrier"): keys=("curve_spans",)
    elif mode in ("tangent","combo","metric","elastic"): keys=("order_means","curve_spans")
    else: keys=("order_means",)
    jac=[]
    for key in keys:
        for j in range(3):
            tmp={**h,key:h[key].copy()};tmp[key][j]+=4.
            jac.append((v8.predict(m,tmp,xx)-pred)/4.)
    jac=np.column_stack(jac)
    wg=np.zeros(len(ix));pieces=[]
    for sl in spans:
        ids=np.where((ix>=sl.start)&(ix<sl.stop))[0]
        if len(ids)==0: continue
        length=sl.stop-sl.start
        norm=length**.35 if mode not in ("metric","jack","order","pooled") else (1. if mode=="jack" else length**.75)
        wg[ids]=norm/len(ids);pieces.append(ids)
    wg/=max(wg.mean(),1e-8)
    mat=jac.T@(wg[:,None]*jac)
    reg=len(ix)*(.015 if mode not in ("pooled","elastic") else .055)
    mat.flat[::len(mat)+1]+=reg
    cross=jac.T@(wg*error)
    dc=np.linalg.solve(mat,cross)
    if mode not in ("order","slope","pooled"):
        # Equality constraint on the released-window average prediction change.
        protected=np.mean(jac,0)
        if mode=="barrier":protected=np.mean(jac[pred>=np.median(pred)],0)
        force=np.linalg.solve(mat,protected)
        dc-=force*(protected@dc)/max(protected@force,1e-12)
    limit=max(np.median(abs(error)),1.)
    dc*=min(1.,limit*2./max(np.max(abs(dc)),1e-8))
    delta={key:np.maximum(h[key]+amount*dc[3*j:3*j+3],0.) for j,key in enumerate(keys)}
    candidate={**h,**delta}
    if mode=="combo":candidate=calibrate(m,candidate,x,y,"unit_0.22")
    elif mode=="align":candidate=calibrate(m,candidate,x,y,"margin_0.35")
    return candidate


def expert(route):
    if route=="v8":return v8
    if route=="v5":return v5
    if route=="production":return load("b9_production",HERE/"bearing.py")
    mod=load("trial_bearing",VERSIONS/"V8/bearing.py")
    def fit(m,x,y,index):
        h=v8.fit(m,x,y,index)
        return calibrate(m,h,x,y,route.removeprefix("choice-"))
    mod.fit=fit
    def predict(m,h,x):
        if "support_cols" not in h:return v8.predict(m,h,x)
        mask=(np.sum((x[:,h["support_cols"]]<h["support_bounds"][0])|(x[:,h["support_cols"]]>h["support_bounds"][1]),axis=1)>=int(h["support_count"]))
        if not mask.any():return v8.predict(m,h,x)
        pred=np.empty(len(x))
        if np.any(~mask):pred[~mask]=v8.predict(m,h,x[~mask])
        old={**h,"coef":h["source_coef"],"order_means":h["source_means"]}
        pred[mask]=v8.predict(m,old,x[mask])
        return pred
    mod.predict=predict
    if route.startswith("choice-"):
        def candidates(m,x,y,index):
            raw=v8.fit(m,x,y,index)
            other=calibrate(m,raw,x,y,route[7:])
            return {"bearing":raw,"local_support":other}
        mod.fit_candidates=candidates
    return mod


def folds(routes):
    from industrial import Model
    import contest_submission as cs
    start=Model.load(data.loader.DATA/"checkpoint.npz")
    result={}
    def evaluate(label,m,x,y,z,t,grp):
        h=v8.fit(m,x,y,1); out={};result[label]=out
        for rt in routes:
            module=expert(rt)
            head=calibrate(m,h,x,y,rt)
            out[rt]=control.metrics(module.predict(m,head,z),t,grp)
    for label,(x,y,grp) in [("XJTU",data.loader.load("train",start)),("FEMTO",data.external(start))]:
        for g in np.unique(grp):
            train=grp!=g
            m=Model("regression",start.meta["paths"],[],x[train],y[train],hidden=24)
            m.fit(x[train],y[train],15)
            cs.continue_mlp("B",1,m,x[train],y[train],"half")
            evaluate(label+"/"+str(g),m,x[train],y[train],x[~train],y[~train],grp[~train])
    x,y,_=data.loader.load("train",start);z,t,group=data.loader.load("validation",start)
    cs.continue_mlp("B",1,start,x,y,"half")
    evaluate("public",start,x,y,z,t,group)
    for g in np.unique(group):
        keep=group==g;evaluate("public/"+str(g),start,x,y,z[keep],t[keep],group[keep])
    ext=load("kaist",VERSIONS/"V4/bearing_v4_study.py");ext.OUT=OUT
    z,t=ext.kaist_samples(start,data);evaluate("KAIST",start,x,y,z,t,np.zeros(len(t)))
    (OUT/("folds-"+"-".join(routes)+".json")).write_text(json.dumps(result,indent=2))
    for rt in routes:
        print(rt,*[round(np.mean([v[rt]["rmse"] for k,v in result.items() if k.startswith(label+"/")]),2) for label in ["XJTU","FEMTO"]],*[round(result[k][rt]["rmse"],2) for k in ["KAIST","public","public/Bearing1_4","public/Bearing3_4"]],flush=True)


def opening(routes):
    sys.path.insert(1,str(VERSIONS/"V7"))
    import benchmark,serving_study as svc,contest_submission as cs
    svc.WORK=OUT;svc.ASSETS=OUT/"artifacts"
    m=cs.Model.load(benchmark.WORK/"B"/"checkpoint.npz"); valid=svc.rows("B","validation")
    z,t,_=cs.projection(valid,m,"B");grp=np.asarray([r["meta"]["bearing"] for r in valid])
    out={}
    for route in routes:
        sys.modules["bearing"]=expert(route);svc.make_artifact("B",route)
        dst=svc.ASSETS/route/"B";m,h,_=cs.artifact(dst);pr=cs.values("B",m,h,z)[:,0];summary=control.metrics(pr,t,grp)
        summary["dev"]=[round(control.metrics(pr[grp==g],t[grp==g],grp[grp==g])["rmse"],2) for g in np.unique(grp)]
        summary["choice"]=json.loads((dst/"record.json").read_text());summary["offset"]=float(h.get("life_offset",0.))
        print(route,round(summary["rmse"],2),summary["dev"],summary["choice"],summary["offset"],flush=True);out[route]=summary
    (OUT/("opening-"+"-".join(routes)+".json")).write_text(json.dumps(out,indent=2))


def verify():
    from industrial import Model
    from time import perf_counter_ns
    import contest_submission as cs
    m=Model.load(data.loader.DATA/"checkpoint.npz");x,y,g=data.loader.load("train",m)
    z,_,_=data.loader.load("validation",m)
    cs.continue_mlp("B",1,m,x,y,"half")
    production=expert("production");design=expert("energygate_1.3")
    rng=np.random.default_rng(41231);report={}
    for name,idx in [("full",np.arange(len(y))),("near",np.concatenate([np.where(g==t)[0][:max(1,int((g==t).sum()*.97))] for t in np.unique(g)])),("half",np.concatenate([np.where(g==t)[0][:max(1,(g==t).sum()//2)] for t in np.unique(g)])),("shuffled",rng.permutation(len(y)))]:
        ph=production.fit(m,x[idx],y[idx],1);sh=design.fit(m,x[idx],y[idx],1);base=v8.fit(m,x[idx],y[idx],1)
        a=production.predict(m,ph,z);expect=design.predict(m,sh,z)
        b=production.prepare_inference(m,ph)
        actual=np.array([b(row) for row in z])
        report[name]=dict(max_design=float(np.max(abs(a-expect))),max_scalar=float(np.max(abs(a-actual))),legacy=float(np.max(abs(production.predict(m,base,z)-v8.predict(m,base,z)))),delta=float(np.max(abs(a-v8.predict(m,base,z)))),fallback=int(np.sum(np.count_nonzero((z[:,ph["energy_columns"]]<ph["energy_bounds"][0])|(z[:,ph["energy_columns"]]>ph["energy_bounds"][1]),axis=1)>=2)) if "energy_columns" in ph else 0)
    times={};fit_times={}
    for rep in range(9):
        idx=rng.permutation(len(z))[:800]
        for name,mod in ([("v8",v8),("production",production)] if rep%2 else [("production",production),("v8",v8)]):
            t0=perf_counter_ns(); h=mod.fit(m,x,y,1);fit_times.setdefault(name,[]).append((perf_counter_ns()-t0)/1e6)
            call=mod.prepare_inference(m,h);t0=perf_counter_ns()
            for row in z[idx]:call(row)
            times.setdefault(name,[]).append((perf_counter_ns()-t0)/len(idx)/1e3)
    report["us"]=times;report["fit_ms"]=fit_times
    (OUT/"production_checks.json").write_text(json.dumps(report,indent=2));print(report,flush=True)


def paired_profile():
    """CPU time on warm immutable heads. Alternate order and use the same rows within each pair."""
    from time import process_time_ns
    from industrial import Model
    import contest_submission as cs
    m=Model.load(data.loader.DATA/"checkpoint.npz");x,y,_=data.loader.load("train",m)
    z,_,_=data.loader.load("validation",m);cs.continue_mlp("B",1,m,x,y,"half")
    versions={"v8":v8,"production":expert("production")}
    heads={n:v.fit(m,x,y,1) for n,v in versions.items()}
    predictors={n:v.prepare_inference(m,heads[n]) for n,v in versions.items()}
    for cb in predictors.values():
        for row in z[:80]:cb(row)
    rng=np.random.default_rng(92026);scalar={k:[] for k in versions};fit={k:[] for k in versions}
    for i in range(17):
        rows=z[rng.permutation(len(z))[:700]]
        for key in (list(versions) if i%2 else list(reversed(versions))):
            start=process_time_ns()
            for row in rows:predictors[key](row)
            scalar[key].append((process_time_ns()-start)/len(rows)/1000.)
            start=process_time_ns();versions[key].fit(m,x,y,1)
            fit[key].append((process_time_ns()-start)/1e6)
    out=dict(singleton_cpu_us=scalar,expert_fit_cpu_ms=fit)
    (OUT/"paired_profile.json").write_text(json.dumps(out,indent=2))
    print({k:{n:float(np.median(vals)) for n,vals in groups.items()} for k,groups in out.items()})


def replay(route,mode,seed):
    if not 0<=seed<=19:raise ValueError("development seeds only")
    import benchmark
    sys.modules["bearing"]=expert(route);benchmark.OUT=OUT/route;benchmark.OUT.mkdir(exist_ok=True)
    benchmark.run("B","v8",seed,mode)


if __name__=="__main__":
    if sys.argv[1]=="folds":folds(sys.argv[2:] or ROUTES)
    elif sys.argv[1]=="opening":opening(sys.argv[2:] or ROUTES)
    elif sys.argv[1]=="verify":verify()
    elif sys.argv[1]=="profile":paired_profile()
    else:replay(sys.argv[2],sys.argv[3],int(sys.argv[4]))
