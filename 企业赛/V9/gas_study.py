"""V9 gas paired development, using only the released benchmark and external instruments."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE.parent/"work/v9/gas"
def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    return obj

sys.path.insert(0,str(HERE))
import gas
import prototype
sys.path.insert(0,str(HERE.parent/"V7"))
import contest_submission as harness
bench=module(HERE.parent/"V7/benchmark.py","development_benchmark")
sys.modules["benchmark"]=bench
ref=module(HERE.parent/"V5/prototype.py","v5_gas_geometry")
v5=module(HERE.parent/"V5/gas.py","v5_gas_head")
v5.prototype=ref
v8=module(HERE.parent/"V8/gas.py","v8_gas_head")
v8.prototype=module(HERE.parent/"V8/prototype.py","v8_gas_geometry")
legacy_fit=ref.fit
legacy_phys=ref.fit_physical

def importance(x,nodes,k,coef,y,route):
    group=[np.flatnonzero(y==j) for j in range(coef.shape[1])]
    # Equal chemical weights and a deterministic quantile of training rows bound the extra fit.
    ids=np.concatenate([ix[np.linspace(0,len(ix)-1,min(48,len(ix)),dtype=int)] for ix in group])
    xi=x[ids]
    labels=y[ids]
    weights=1/np.bincount(labels)[labels]
    if "fisher" in route:
        mu=np.stack([x[ix].mean(0) for ix in group])
        between=mu.var(0)+.025
        within=np.mean([x[ix].var(0) for ix in group],axis=0)+.025
        energy=between/within
    else:
        energy=np.zeros(x.shape[1])
        # Opposing one-vs-all logits carry signal; their common shift cancels in argmax.
        coef=coef-coef.mean(1,keepdims=True)
        for col in coef.T:
            weighted=k[ids]*col
            grad=weighted@nodes-weighted.sum(1,keepdims=True)*xi
            energy+=weights@(grad*grad)
        if "drift" in route:
            changes=[]
            for ix in group:
                center=x[ix].mean(0)
                changes.extend([(x[block].mean(0)-center)**2 for block in np.array_split(ix,min(4,max(1,len(ix)//4)))])
            energy/=np.sqrt(.1+np.mean(changes,0))
    energy=(energy+.05*energy.mean()+1e-12)/(1.05*energy.mean()+1e-12)
    gamma=.25 if "mild" in route else .75 if "strong" in route else .5
    value=np.clip(energy**gamma,.4,2.5)
    return value/value.mean()

def kinetic(f,raw,y,n,route):
    if "sparse" in route:
        counts=np.bincount(y,minlength=n)
        if counts.min()<24:
            return v8.prototype.fit(f,raw,y,n)
    h=legacy_fit(f,raw,y,n)
    if not any(k in route for k in ("kernel","fisher","mix","joint","drift","norm","kmed","wide","narrow","trim","compact","prior","median")):return h
    x=ref._normalize(f,h["kernel_center"],h["kernel_scale"])
    ctr=h["kernel_landmarks"]
    if any(t in route for t in ("kernel","fisher","joint","drift")):
        k=ref._kernel(x,ctr,h["kernel_norm"])
        weight=importance(x,ctr,k,h["kernel_coef"],y,route)
        h["kernel_scale"]=h["kernel_scale"]/np.sqrt(weight)
        x=ref._normalize(f,h["kernel_center"],h["kernel_scale"])
    groups=[np.flatnonzero(y==c) for c in range(n)]
    if "wide" in route or "narrow" in route:
        h["kernel_scale"]=h["kernel_scale"]*(1.20 if "wide" in route else .85)
        x=ref._normalize(f,h["kernel_center"],h["kernel_scale"])
    limit=10 if "compact" in route else 16
    segments=[b for ids in groups for b in np.array_split(ids,min(limit,max(1,len(ids)//4)))]
    ctr=np.stack([np.median(x[b],axis=0) if "kmed" in route else x[b].mean(0) for b in segments])
    if "softmedian" in route:
        for j,b in enumerate(segments):
            med=np.median(x[b],axis=0)
            ctr[j]=.5*(med+x[b].mean(0))
    if "gmedian" in route:
        for j,b in enumerate(segments):
            for _ in range(3):
                delta=np.sqrt(np.mean((x[b]-ctr[j])**2,axis=1))
                wt=1/np.maximum(delta,.01)
                ctr[j]=np.average(x[b],weights=wt,axis=0)
    if "trim" in route:
        for j,b in enumerate(segments):
            dist=np.mean((x[b]-ctr[j])**2,axis=1)
            wt=1/np.maximum(1.,np.sqrt(dist/max(np.median(dist),1e-8)))
            ctr[j]=np.average(x[b],weights=wt,axis=0)
    if "pull" in route:
        start=0
        strength=.25 if "gentle" in route else .5
        for ids in groups:
            size=min(limit,max(1,len(ids)//4))
            centers=ctr[start:start+size]
            assign=((centers*centers).sum(1)-2*x[ids]@centers.T).argmin(1)
            refined=np.stack([x[ids[assign==i]].mean(0) if np.any(assign==i) else v for i,v in enumerate(centers)])
            centers+=strength*(refined-centers)
            start+=size
    norm=(ctr*ctr).mean(1)
    k=ref._kernel(x,ctr,norm)
    sw=1/np.maximum(1.,np.bincount(y,minlength=n)[y]/40)
    if "prior" in route:
        power=.35 if "light" in route else .65
        sw=sw**power
    size=len(y)
    if "norm" in route:
        strength=.5 if "root" in route else 1.
        size=size*(sw.sum()/size)**strength
    reg=.001*size*ref._kernel(ctr,ctr,norm)+.0001*np.eye(len(ctr))
    if "guard" in route:
        strength=.25 if "gentle" in route else .5
        for ids in groups:
            avg=k[ids].mean(0)
            for b in np.array_split(ids,min(6,max(1,len(ids)//4))):
                delta=k[b].mean(0)-avg
                reg+=strength*len(b)*sw[b[0]]*np.outer(delta,delta)
    gram=(k.T*sw)@k
    rhs=(k.T*sw)@np.eye(n)[y]
    if "mix" in route:
        ii=np.concatenate(groups)
        jj=np.concatenate([np.roll(ids,len(ids)//2) for ids in groups])
        mid=.5*x[ii]+.5*x[jj]
        design=ref._kernel(mid,ctr,norm)
        w=(.15 if "light" in route else .75 if "strong" in route else .35)*sw[ii]
        gram+=(design.T*w)@design
        rhs+=(design.T*w)@np.eye(n)[y[ii]]
    h.update(kernel_landmarks=ctr,kernel_norm=norm,kernel_coef=np.linalg.solve(gram+reg,rhs))
    return h

def physical(z,y,n,route):
    h=legacy_phys(z,y,n)
    if not ("phys" in route or "joint" in route):return h
    f=ref.invariant_features(z,h["phys_loc"],h["phys_scale"])
    x=np.clip((f-h["phys_mid"])/h["phys_std"],-8.,8.)
    def kernel(x,nodes,norm):
        sq=(x*x).mean(1)[:,None]+norm-2*(x@nodes.T)/x.shape[1]
        return np.exp(-.85*np.maximum(sq,0.)/h["phys_width"])
    nodes=h["phys_nodes"]
    k=kernel(x,nodes,h["phys_norm"])
    weight=importance(x,nodes,k,h["phys_coef"],y,route)
    h["phys_std"]=h["phys_std"]/np.sqrt(weight)
    x=np.clip((f-h["phys_mid"])/h["phys_std"],-8.,8.)
    h["phys_width"]=np.asarray(max(float(np.mean((x-x.mean(0))**2)),1e-5))
    groups=[np.flatnonzero(y==c) for c in range(n)]
    nodes=np.stack([x[b].mean(0) for ids in groups for b in np.array_split(ids,min(6,max(1,len(ids)//3)))])
    norm=(nodes*nodes).mean(1)
    k=kernel(x,nodes,norm)
    sw=len(y)/(n*np.bincount(y,minlength=n)[y])
    coef=np.linalg.solve((k.T*sw)@k+.003*len(y)*kernel(nodes,nodes,norm)+.001*np.eye(len(nodes)),(k.T*sw)@np.eye(n)[y])
    h.update(phys_nodes=nodes,phys_norm=norm,phys_coef=coef)
    return h

def install(route):
    if route=="production":return gas
    if route=="v8":head=v8
    elif route=="v5":head=v5
    else:
        head=module(HERE.parent/"V8/gas.py","experiment_head")
        geom=module(HERE.parent/"V5/prototype.py","experiment_geometry")
        geom.fit=lambda f,r,y,n:kinetic(f,r,y,n,route)
        geom.fit_physical=lambda z,y,n:physical(z,y,n,route)
        head.prototype=geom
    gas.fit_candidates,gas.predict,gas.prepare_inference=head.fit_candidates,head.predict,head.prepare_inference
    return head

def releases(head):
    # Chronological outer audit windows come only from the FIRST public validation batch.
    # Use earlier labels to simulate larger releases in an offline-only comparison.
    static=harness.Model.load(bench.WORK/"A/checkpoint.npz")
    def get(name):
        rows=[json.loads(line) for line in (bench.WORK/"A/public"/(name+".jsonl")).read_text().splitlines()]
        x,y,_=harness.projection(rows,static,"A")
        return rows,x,y
    _,train,yt=get("train");rows,x,y=get("validation")
    labels=range(len(static.meta["classes"]))
    release=np.zeros(len(rows))
    for c in labels:
        ids=np.flatnonzero(y==c)
        ids=sorted(ids,key=lambda i:rows[i]["meta"]["source_index"])
        release[ids]=(np.arange(len(ids))+.5)/len(ids)
    results=[]
    for end in [.5,.625,.75,.875]:
        trained=release < end-.15
        query=(release>=end)&(release<end+.125)
        early=(release>=end-.15)&(release<end)
        tx=np.concatenate([train,x[trained]]);ty=np.concatenate([yt,y[trained]])
        m=harness.Model.load(bench.WORK/"A/checkpoint.npz")
        m.meta["learning_rate"]=.001;m.fit(tx,ty,2)
        scores={}
        target=np.flatnonzero(early|query)
        for family,st in head.fit_candidates(m,tx,ty,1).items():
            scores_head=head.predict(m,st,x[target])
            prior=np.log(np.maximum(static.predict(x[target]),1e-12))
            for weight in (.15,.35,.65,1.):
                scores[family+str(weight)]=weight*scores_head+(1-weight)*prior
        best=max(scores,key=lambda k:harness.metric("A",y[early],scores[k][early[target]]))
        pred=scores[best][query[target]]
        guess=pred.argmax(1);truth=y[query]
        results.append(dict(cut=end,train=len(tx),validation=int(early.sum()),test=len(truth),choice=best,
                            accuracy=float(np.mean(guess==truth)),f1=harness.metric("A",truth,pred),
                            confusion=np.bincount(len(labels)*truth+guess,minlength=len(labels)**2).reshape(len(labels),-1).tolist()))
    return results


def domains(head):
    """Temporal retention: withhold source blocks before fitting the backbone."""
    src=bench.WORK/"A"
    spec=harness.Model.load(src/"checkpoint.npz")
    def load(name):
        rows=[json.loads(s) for s in (src/"public"/(name+".jsonl")).read_text().splitlines()]
        x,y,_=harness.projection(rows,spec,"A")
        r=np.zeros(len(y))
        for label in np.unique(y):
            ids=sorted(np.flatnonzero(y==label),key=lambda i:rows[i]["meta"]["source_index"])
            r[ids]=(np.arange(len(ids))+.5)/len(ids)
        return x,y,r
    b1=load("train");b2=load("validation")
    out=[]
    meta=spec.meta
    for name,source,target in [("forward",b1,b2),("reverse",b2,b1)]:
        x,y,r=source;tx,ty,t=target
        for fold in range(4):
            held=(r>=fold/4)&(r<(fold+1)/4)
            src_ids=np.flatnonzero(~held)
            src_ids=src_ids[np.argsort(r[src_ids],kind="stable")]
            base=harness.Model(meta["task"],meta["paths"],meta["classes"],x[src_ids],y[src_ids],
                               hidden=meta["hidden"],seed=meta["seed"],batch_size=meta["batch_size"])
            base.fit(x[src_ids],y[src_ids],15)
            for rate in (.25,.50,.75):
                entered = t<rate-.125
                select = (t>=rate-.125)&(t<rate)
                future = (t>=rate)&(t<rate+.25)
                train=np.concatenate((x[src_ids],tx[entered]))
                yt=np.concatenate((y[src_ids],ty[entered]))
                import copy
                model=copy.deepcopy(base)
                model.meta["learning_rate"]=.001
                model.fit(train,yt,2)
                query=np.concatenate((tx[select],tx[future],x[held]))
                scores={}
                prior=np.log(np.maximum(base.predict(query),1e-12))
                for fam,h in head.fit_candidates(model,train,yt,1).items():
                    value=head.predict(model,h,query)
                    for weight in (.15,.35,.65,1.):
                        scores[fam+str(weight)]=weight*value+(1-weight)*prior
                n=int(select.sum());z=int(future.sum())
                winner=max(scores,key=lambda k:harness.metric("A",ty[select],scores[k][:n]))
                score=scores[winner]
                def summary(t,p):
                    return dict(f1=harness.metric("A",t,p),acc=float((t==p.argmax(1)).mean()))
                out.append(dict(direction=name,fold=fold,rate=rate,train=len(yt),family=winner,
                                past=summary(y[held],score[n+z:]),future=summary(ty[future],score[n:n+z])))
    return out

def external(route,head,kind):
    src=module(HERE.parent/"V5/gas_v5_study.py","native_external")
    def native(args,train,test,unused):
        x,f,relative,raw,q,z,classes,y,dates=args
        n=len(classes); st={}
        m=harness.Model("classification",[str(i) for i in range(x.shape[1])],list(classes),x[train],y[train])
        m.fit(x[train],y[train],20);m.meta["learning_rate"]=.001;m.fit(x[train],y[train],1)
        for name,mat,rank,mix in [("absolute_",f,48,0.),("relative_",relative,24,.8)]:
            st.update({name+k:v for k,v in v5._discriminant(mat[train],y[train],n,rank,mix,.005).items()})
        b,a,r=v5.components(m,st,x[test],(f[test],relative[test]))
        scores={};feed=f[test],raw[test],q[test]
        for name,geom,shrink in [("v4",ref,False),("v5",head.prototype,route!="v5")]:
            kin=geom.fit(f[train],raw[train],y[train],n)
            k,s=ref.scores(f[test],raw[test],kin)
            c=ref.fit_curve(f[train],raw[train],q[train],y[train],n,kin)
            sensor=ref.score_curve(*feed,c)
            ph=geom.fit_physical(z[train],y[train],n)
            t=ref.invariant_features(z[test],ph["phys_loc"],ph["phys_scale"])
            t=np.clip((t-ph["phys_mid"])/ph["phys_std"],-8.,8.)
            d=(t*t).mean(1)[:,None]+ph["phys_norm"]-2*(t@ph["phys_nodes"].T)/t.shape[1]
            phys=ref.physical_vote(np.exp(-.85*np.maximum(0.,d)/ph["phys_width"])@ph["phys_coef"])
            scores[name+"_independent"]=b+.4*(a+r)+.5*(k+s)+np.clip(sensor-sensor.max(1,keepdims=True),-4,0)+phys
            u=np.clip((q[train]-c["amp_center"])/c["amp_scale"],-3,3)
            c["amplitude_bounds"]=np.stack([np.quantile(u[y[train]==j],[.05,.95]) for j in range(n)])
            c["agreement_fraction"]=np.asarray(.3)
            strength=.5*np.clip(4/np.sqrt(np.bincount(y[train],minlength=n).min())-1,0,1) if shrink else 0.
            scores[name+"_tail"]=b-strength*(b-b.mean(1,keepdims=True))+ref.robust_score(*feed,c)
        return scores
    src.native=native
    if kind=="year":return src.forward(route)
    if kind=="calendar":
        # Nine adjacent, disjoint three-date audit windows; freeze the production head first.
        reader=module(HERE.parent/"V4/gas_v4_study.py","dated_device")
        args=reader.instrument();days=args[-1]
        return {str(cut):src.compare(args,days<cut-3,(days>=cut-3)&(days<cut),days<cut,
                              (days>=cut)&(days<cut+3),True,route) for cut in range(9,34,3)}
    if kind=="dsps":
        with np.load(OUT/"dsps-features.npz",allow_pickle=False) as data:
            x,f,relative,raw,q,classes,y=[data[k] for k in ("x","f","relative","raw","q","classes","y")]
        n=len(y);rep=np.arange(n)//6%10;ppm=20*(np.arange(n)%6+1)
        pairs=x.reshape(n,2,-1)
        z=np.stack((pairs[:,1],pairs[:,0]/np.maximum(abs(pairs[:,1]),1e-6)),axis=2)
        args=x,f,relative,raw,q,z,classes,y,rep
        loose=ppm<=80
        return dict(repetitions=src.compare(args,rep<4,(rep>=4)&(rep<6),rep<6,rep>=6,False,route),
                    concentration=src.compare(args,loose&(rep<6),loose&(rep>=6)&(rep<8),loose&(rep<8),(ppm>=100)&(rep>=8),False,route))
    if kind=="home":return src.home(route)

def cache_dsps():
    src=module(HERE.parent/"V2/gas_v2_study.py","dsps_native")
    def save(x,f,relative,raw,q,classes,y,*args,**kwargs):
        out=OUT/"dsps-features.npz"
        import tempfile
        with tempfile.NamedTemporaryFile(dir=OUT,suffix=".npz",delete=False) as file:
            temp=Path(file.name)
        try:
            np.savez(temp,x=x,f=f,relative=relative,raw=raw,q=q,classes=classes,y=y)
            temp.replace(out)
        finally:
            temp.unlink(missing_ok=True)
    src.native_compare=save
    src.dsps()


def verify():
    import hashlib
    import time
    home=bench.WORK/"A"
    model=harness.Model.load(home/"checkpoint.npz")
    def get(s):
        return harness.projection([json.loads(v) for v in (home/"public"/(s+".jsonl")).read_text().splitlines()],model,"A")[:2]
    x,y=get("train");v,_=get("validation")
    check=np.vstack((v,np.zeros(128),v[:4]*120.,v[4:8]*.001,-v[8:12]))
    prod=module(HERE/"gas.py","production_head");prod.prototype=module(HERE/"prototype.py","production_proto")
    lab=install("kmedwidepriorlightguardgentle")
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    out={}
    for size in (2,5,15,16,999):
        ids=np.concatenate([np.flatnonzero(y==i)[:size] for i in range(len(model.meta["classes"]))])
        h=prod.fit_candidates(model,x[ids],y[ids],1);want=lab.fit_candidates(model,x[ids],y[ids],1)
        before=[old.fit_candidates(model,x[ids],y[ids],1) for old in (v5,v8)]
        for fam,state in h.items():
            p=prod.predict(model,state,check);target=lab.predict(model,want[fam],check)
            hot=prod.prepare_inference(model,state);batch=np.stack([hot(row) for row in check])
            np.testing.assert_allclose(p,target,atol=1e-7,rtol=1e-8)
            np.testing.assert_allclose(batch,p,atol=1e-9,rtol=1e-9)
            for old,st in zip((v5,v8),before):
                expected=old.predict(model,st[fam],check)
                compiled=prod.prepare_inference(model,st[fam])
                np.testing.assert_allclose([compiled(row) for row in check],expected,atol=1e-9,rtol=1e-9)
            times=[[],[],[]]
            if size==999:
                funcs=[v5.prepare_inference(model,before[0][fam]),v8.prepare_inference(model,before[1][fam]),hot]
                for rep in range(12):
                    for j in ((rep+i)%3 for i in range(3)):
                        start=time.process_time()
                        for row in v[:160]:funcs[j](row)
                        times[j].append((time.process_time()-start)*1e6/160)
            out[f"{size}-{fam}"]=dict(rows=len(check),research=float(abs(p-target).max()),serving=float(abs(p-batch).max()),
                                      bytes=[sum(t.nbytes for t in g.values()) for g in (before[0][fam],before[1][fam],state)],
                                      latency_us=[float(np.median(t)) for t in times] if size==999 else [])
    fits=[[],[],[]]
    for rep in range(9):
        for j in ((rep+i)%3 for i in range(3)):
            a=(v5,v8,prod)[j];start=time.process_time();a.fit_candidates(model,x,y,1)
            fits[j].append((time.process_time()-start)*1000)
    return dict(cases=out,fit_ms=[float(np.median(t)) for t in fits],sha256={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ("gas.py","prototype.py")})

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("route");parser.add_argument("job");parser.add_argument("extra",nargs="*");a=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    head=install(a.route)
    if a.job=="verify":result=verify()
    elif a.job=="domains":
        result=domains(head)
    elif a.job=="dense":
        result=releases(head)
    elif a.job=="cache":cache_dsps();return
    elif a.job in ("year","dsps","home","calendar"):
        result=external(a.route,head,a.job)
    elif a.job=="full":
        runner=module(HERE.parent/"V4/gas_v4_study.py","opening_full")
        runner.OUT=OUT;runner.full_round(a.route);return
    elif a.job=="stress":
        runner=module(HERE.parent/"V8/gas_study.py","previous_public_gain_test")
        runner.OUT=OUT;runner.stress(a.route);return
    elif a.job=="opening":
        runner=module(HERE.parent/"V7/opening_study.py","opening_groups")
        runner.OUT=OUT/"opening"/a.route;runner.run("A","v9");return
    elif a.job=="stream":
        bench.OUT=OUT/"streams"/a.route
        for seed in map(int,a.extra[0].split(",")):
            assert 0<=seed<20
            for case in a.extra[1:]:
                bench.run("A","v9",seed,case)
        return
    else: raise ValueError(a.job)
    (OUT/f"{a.job}-{a.route}.json").write_text(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
