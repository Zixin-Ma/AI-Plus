"""A-task public development under the frozen V9 controller."""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE.parent/"work/v10/gas"
def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    return obj

sys.path.insert(0,str(HERE))
import gas
import prototype
sys.path.insert(0,str(HERE.parent/"V9"))
import contest_submission as harness
old=module(HERE.parent/"V9/gas_study.py","gas_reference_study")
bench=module(HERE.parent/"V9/benchmark.py","gas_public_bench")
sys.modules["benchmark"]=bench
v9=module(HERE.parent/"V9/gas.py","gas_reference_head")
p9=module(HERE.parent/"V9/prototype.py","gas_reference_geometry")
v9.prototype=p9

def conditional(x,raw,amp,y,n,raw_state,kind):
    st=p9.fit_curve(x,raw,amp,y,n,raw_state)
    counts=np.bincount(y,minlength=n)
    if ("thin" in kind and counts.min()>=12) or ("scarce" in kind and counts.min()>=24):return st
    z=p9._normalize(x,st["curve_center"],st["curve_scale"])
    q=np.clip((amp-st["amp_center"])/st["amp_scale"],-3,3)
    F=np.column_stack((np.ones(len(q)),q,q*q))
    coeff=[];errors=[]
    for c in range(n):
        idx=np.flatnonzero(y==c)
        f=F[idx];g=z[idx]
        blocks=np.array_split(np.arange(len(f)),min(4,max(1,len(f)//3)))
        regs=[np.diag(a) for a in ((.01,1,2),(.01,4,12),(.01,4,80),(.01,12,1e4))]
        def solve(ii,reg,weight=None):
            wf=f[ii].T if weight is None else f[ii].T*weight
            return np.linalg.solve(wf@f[ii]+reg,wf@g[ii])
        reg=regs[0]
        all_ids=np.arange(len(f))
        if "cv" in kind and len(blocks)>1:
            costs=[]
            for r in regs:
                loss=[]
                for block in blocks:
                    tr=np.setdiff1d(all_ids,block)
                    e=g[block]-f[block]@solve(tr,r)
                    loss.append(np.mean(e*e))
                costs.append(.5*max(loss)+.5*np.mean(loss))
            reg=regs[np.argmin(costs)]
        co=solve(all_ids,reg)
        if any(t in kind for t in ("dro","huber","irm")):
            err=g-f@co;loss=np.mean(err*err,axis=1)
            weight=np.ones(len(f))
            if "dro" in kind:
                risk=np.array([loss[b].mean() for b in blocks])
                for b,r in zip(blocks,risk):
                    raw_weight=np.clip((r+.02)/(risk.mean()+.02),.5,2.)
                    if "sqrt" in kind:raw_weight=np.sqrt(raw_weight)
                    strength=.35 if "soft" in kind else 1.
                    if "local" in kind:strength*=min(1.,24/len(f))
                    if "weakclass" in kind and len(f)>=24:strength=0.
                    if "eb" in kind:
                        noise=np.mean([loss[b].var()/len(b) for b in blocks])
                        strength*=np.clip(1-noise/max(risk.var(),1e-12),0,1)
                    weight[b]=1+strength*(raw_weight-1)
            if "huber" in kind:
                weight=1/np.maximum(1.,np.sqrt(loss/(np.median(loss)+.025)))
            if "irm" in kind:
                gram=f.T@f+reg;rhs=f.T@g
                for b in blocks:
                    v=f[b].mean(0)-f.mean(0);d=g[b].mean(0)-g.mean(0)
                    gram+=len(b)*np.outer(v,v);rhs+=len(b)*np.outer(v,d)
                co=np.linalg.solve(gram,rhs)
            else:
                candidate=solve(all_ids,reg,weight/weight.mean())
                if "select" in kind and len(blocks)>=3:
                    errors0=[];errors1=[]
                    for fold,hold in enumerate(blocks):
                        tr=np.setdiff1d(all_ids,hold)
                        co0=solve(tr,reg)
                        left=[b for j,b in enumerate(blocks) if j!=fold]
                        risk=np.array([np.mean((g[b]-f[b]@co0)**2) for b in left])
                        sw=np.ones(len(f))
                        for b,r in zip(left,risk):sw[b]=np.clip((r+.02)/(risk.mean()+.02),.5,2.)
                        co1=solve(tr,reg,sw[tr]/sw[tr].mean())
                        errors0.append(np.mean((g[hold]-f[hold]@co0)**2))
                        errors1.append(np.mean((g[hold]-f[hold]@co1)**2))
                    score=lambda v:.5*np.max(v)+.5*np.mean(v)
                    if score(errors1)>=score(errors0):candidate=co
                co=candidate
        coeff.append(co);errors.append(g-f@co)
    covs=[e.T@e/max(1,len(e)-1) for e in errors]
    if "lcov" in kind:
        for j,e in enumerate(errors):
            shift=np.zeros_like(covs[j])
            for block in np.array_split(e,min(4,max(1,len(e)//3))):
                v=block.mean(0)-e.mean(0)
                shift+=len(block)/len(e)*np.outer(v,v)
            covs[j]+=(.5 if "soft" in kind else 1.5)*shift
    ev,u=np.linalg.eigh(np.mean(covs,axis=0))
    proj=u[:,-24:]/np.sqrt(ev[-24:]+.12)
    axes=[];gain=[]
    for e,cov in zip(errors,covs):
        h=e@proj
        mat=proj.T@cov@proj if "lcov" in kind else h.T@h/max(1,len(h)-1)
        ev,u=np.linalg.eigh(mat)
        axes.append(u[:,-4:].T);gain.append(ev[-4:]/(1+ev[-4:]))
    st.update(curve_coeff=np.stack(coeff)@proj,curve_proj=proj,curve_axes=np.stack(axes),curve_gain=np.stack(gain))
    return st


def grouped_kernel(features,raw,y,n,kind):
    state=p9.fit(features,raw,y,n)
    x=p9._normalize(features,state["kernel_center"],state["kernel_scale"])
    nodes=state["kernel_landmarks"];norm=state["kernel_norm"];k=p9._kernel(x,nodes,norm)
    ids=[np.flatnonzero(y==j) for j in range(n)]
    if min(map(len,ids))<3:return state
    sw=(1/np.maximum(1.,np.bincount(y,minlength=n)[y]/40))**.35
    target=np.eye(n)[y]
    num=min(4,min(map(len,ids)))
    folds=np.zeros(len(y),dtype=int)
    for ix in ids:
        for j,b in enumerate(np.array_split(ix,num)):folds[b]=j
    penalty=.001*len(y)*p9._kernel(nodes,nodes,norm)+.0001*np.eye(len(nodes))
    for ix in ids:
        avg=k[ix].mean(0)
        for b in np.array_split(ix,min(6,max(1,len(ix)//4))):
            d=k[b].mean(0)-avg
            penalty+=.25*len(b)*sw[b[0]]*np.outer(d,d)
    members=[];pred=np.zeros((len(y),n))
    for j in range(num):
        kept=folds!=j
        kt=k[kept].T*sw[kept]
        reg=penalty*(sw[kept].sum()/sw.sum())
        member=np.linalg.solve(kt@k[kept]+reg,kt@target[kept])
        members.append(member);pred[~kept]=k[~kept]@member
    coef=state["kernel_coef"]
    if "jack" in kind:
        # Median/M-estimation in *prediction space*, then project onto the existing basis.
        if "med" in kind:
            pool=np.median(np.stack([k@c for c in members]),axis=0)
            kt=k.T*sw
            candidate=coef+np.linalg.solve(kt@k+.25*penalty,kt@(pool-k@coef))
        else:candidate=np.mean(members,axis=0)
        eta=.5 if "light" in kind else 1.
        coef=coef+eta*(candidate-coef)
    if "readout" in kind:
        f=pred-pred.mean(1,keepdims=True);ys=target-target.mean(1,keepdims=True)
        w=1/np.bincount(y)[y];w*=len(w)/w.sum()
        ft=f.T*w
        correction=np.linalg.solve(ft@f+.05*len(y)*np.eye(n),ft@(ys-f))
        delta=coef-coef.mean(1,keepdims=True)
        coef=coef+(.25 if "light" in kind else .65)*delta@correction
    if "hard" in kind:
        true=pred[np.arange(len(y)),y]
        alt=pred.copy();alt[np.arange(len(y)),y]=-np.inf
        risk=1/(1+np.exp(np.clip(4*(true-alt.max(1)-.35),-30,30)))
        wt=sw.copy()
        for ix in ids:
            h=(.5+risk[ix])
            if "group" in kind:
                for j in range(num):
                    mask=folds[ix]==j
                    h[mask]=h[mask].mean()
            wt[ix]*=h/h.mean()
        kt=k.T*wt
        coef=np.linalg.solve(kt@k+penalty,kt@target)
    state["kernel_coef"]=coef
    return state

def amend(heads,m,x,y,kind):
    if "tail" not in heads:return heads
    f,raw,amp=v9.curve_inputs(x)
    n=len(m.meta["classes"]);ind=heads["independent"];tail=heads["tail"]
    if any(t in kind for t in ("jack","hard","readout")):
        extra=grouped_kernel(f,raw,y,n,kind)
        ind["kernel_coef"]=extra["kernel_coef"].astype(np.float32)
    if any(t in kind for t in ("cv","dro","huber","irm","lcov")):
        corr=conditional(f,raw,amp,y,n,ind,kind)
        for k,v in corr.items():
            if k.startswith("curve_"):
                tail[k]=v.astype(np.float32)
                if "both" in kind:ind[k]=tail[k]
    if "vote" in kind:
        for k in ("absolute_weights","absolute_bias","absolute_center","absolute_scale"):
            tail[k]=ind[k]
        val=.1 if "light" in kind else .35 if "strong" in kind else .2
        if "mature" in kind:
            val*=np.clip(np.bincount(y,minlength=n).min()/24-0.5,0,1)
        tail["extra_vote"]=np.asarray(val,dtype=np.float32)
    return heads

def adjust_scores(head,scores,f):
    if "extra_vote" in head:
        standardized=np.clip((f-head["absolute_center"])/head["absolute_scale"],-8.,8.)
        d=.25*(standardized@head["absolute_weights"]+head["absolute_bias"])
        scores=scores+float(head["extra_vote"])*np.clip(d-d.max(1,keepdims=True),-10,0)
    return scores

def install(name):
    if name=="production":return gas
    if name in ("v5","v9"):
        mod=old.v5 if name=="v5" else v9
    else:
        mod=module(HERE.parent/"V9/gas.py","experimental_gas")
        mod.prototype=p9
        mod.fit_candidates=lambda m,x,y,i:amend(v9.fit_candidates(m,x,y,i),m,x,y,name)
        mod.predict=lambda m,h,x:adjust_scores(h,v9.predict(m,h,x),v9.signatures(x)[0]) if "extra_vote" in h else v9.predict(m,h,x)
        mod.prepare_inference=lambda m,h:None
    gas.fit_candidates,gas.predict,gas.prepare_inference=mod.fit_candidates,mod.predict,mod.prepare_inference
    return mod


def external(name,head,job):
    src=module(HERE.parent/"V5/gas_v5_study.py","gas_native_external")
    def predict(args,train,test,unused):
        x,f,relative,raw,q,z,classes,y,dates=args;n=len(classes);st={}
        if job.startswith("limited"):
            cap=int(job[7:])
            if cap not in (8,16,24):raise ValueError("Use the fixed calibration budgets")
            mask=np.zeros(len(y),dtype=bool)
            for c in range(n):
                ids=np.flatnonzero(train&(y==c))
                ids=ids[np.argsort(dates[ids],kind="stable")]
                mask[ids[np.linspace(0,len(ids)-1,min(cap,len(ids)),dtype=int)]]=True
            train=mask
        model=harness.Model("classification",[str(i) for i in range(x.shape[1])],list(classes),x[train],y[train])
        model.fit(x[train],y[train],20);model.meta["learning_rate"]=.001;model.fit(x[train],y[train],1)
        for prefix,mat,rank,mix in [("absolute_",f,48,0.),("relative_",relative,24,.8)]:
            st.update({prefix+k:v for k,v in v9._discriminant(mat[train],y[train],n,rank,mix,.005).items()})
        b,a,r=v9.components(model,st,x[test],(f[test],relative[test]))
        feed=f[test],raw[test],q[test];out={}
        for nm,kind,geom in [("v4","v9",p9),("v5",name,head.prototype)]:
            if any(t in kind for t in ("jack","hard","readout")):kin=grouped_kernel(f[train],raw[train],y[train],n,kind)
            else:kin=geom.fit(f[train],raw[train],y[train],n)
            kernel,sub=p9.scores(f[test],raw[test],kin)
            curve=geom.fit_curve(f[train],raw[train],q[train],y[train],n,kin)
            ind=curve
            if any(t in kind for t in ("cv","dro","huber","irm","lcov")):
                curve=conditional(f[train],raw[train],q[train],y[train],n,kin,kind)
                if "both" in kind:ind=curve
            sensor=p9.score_curve(*feed,ind)
            ph=geom.fit_physical(z[train],y[train],n)
            t=p9.invariant_features(z[test],ph["phys_loc"],ph["phys_scale"])
            t=np.clip((t-ph["phys_mid"])/ph["phys_std"],-8.,8.)
            d=(t*t).mean(1)[:,None]+ph["phys_norm"]-2*(t@ph["phys_nodes"].T)/t.shape[1]
            phys=p9.physical_vote(np.exp(-.85*np.maximum(0.,d)/ph["phys_width"])@ph["phys_coef"])
            out[nm+"_independent"]=b+.4*(a+r)+.5*(kernel+sub)+np.clip(sensor-sensor.max(1,keepdims=True),-4,0)+phys
            v=np.clip((q[train]-curve["amp_center"])/curve["amp_scale"],-3,3)
            curve["amplitude_bounds"]=np.stack([np.quantile(v[y[train]==j],[.05,.95]) for j in range(n)])
            curve["agreement_fraction"]=np.asarray(.3)
            smallest=np.bincount(y[train],minlength=n).min()
            shrink=0. if kind=="v5" else .5*np.clip(4/np.sqrt(smallest)-1,0,1)
            score=b-shrink*(b-b.mean(1,keepdims=True))+p9.robust_score(*feed,curve)
            if "vote" in kind:
                val=.1 if "light" in kind else .35 if "strong" in kind else .2
                if "mature" in kind:val*=np.clip(smallest/24-.5,0,1)
                score+=val*a
            out[nm+"_tail"]=score
        return out
    src.native=predict
    if job=="year":return src.forward(name)
    if job=="home":return src.home(name)
    if job=="calendar" or job.startswith("limited"):
        reader=module(HERE.parent/"V4/gas_v4_study.py","dated_instrument")
        args=reader.instrument();days=args[-1]
        return {str(cut):src.compare(args,days<cut-3,(days>=cut-3)&(days<cut),days<cut,
                        (days>=cut)&(days<cut+3),True,name) for cut in range(9,34,3)}
    with np.load(HERE.parent/"work/v9/gas/dsps-features.npz",allow_pickle=False) as data:
        x,f,relative,raw,q,classes,y=[data[k] for k in ("x","f","relative","raw","q","classes","y")]
    n=len(y);rep=np.arange(n)//6%10;ppm=20*(np.arange(n)%6+1);pair=x.reshape(n,2,-1)
    z=np.stack((pair[:,1],pair[:,0]/np.maximum(abs(pair[:,1]),1e-6)),axis=2)
    args=x,f,relative,raw,q,z,classes,y,rep
    return dict(repetitions=src.compare(args,rep<4,(rep>=4)&(rep<6),rep<6,rep>=6,False,name),
                concentration=src.compare(args,(ppm<=80)&(rep<6),(ppm<=80)&(rep>=6)&(rep<8),
                       (ppm<=80)&(rep<8),(ppm>=100)&(rep>=8),False,name))

def phase_end(result):
    rules=module(HERE/"objective_rules.py","published_stage_rules")
    return rules.replay_scores("A",result["rounds"])

def verify():
    import time
    import hashlib
    root=bench.WORK/"A";m=harness.Model.load(root/"checkpoint.npz")
    def data(split):
        return harness.projection([json.loads(r) for r in (root/"public"/(split+".jsonl")).read_text().splitlines()],m,"A")[:2]
    x,y=data("train");v,_=data("validation")
    check=np.vstack((v,np.zeros(128),v[:4]*120.,v[4:8]*.001,-v[8:12]))
    deployed=module(HERE/"gas.py","verified_live");deployed.prototype=module(HERE/"prototype.py","verified_geo")
    trial=install("droebweakclassboth")
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    out={}
    for count in (2,5,6,15,23,24,999):
        ii=np.concatenate([np.flatnonzero(y==j)[:count] for j in range(len(m.meta["classes"]))])
        yfit=y[ii];xfit=x[ii]
        want=trial.fit_candidates(m,xfit,yfit,1)
        got=deployed.fit_candidates(m,xfit,yfit,1)
        previous=[a.fit_candidates(m,xfit,yfit,1) for a in (old.v5,v9)]
        for fam,state in got.items():
            p=deployed.predict(m,state,check);target=trial.predict(m,want[fam],check)
            hot=deployed.prepare_inference(m,state);one=np.stack([hot(r) for r in check])
            np.testing.assert_allclose(p,target,atol=2e-7,rtol=1e-7)
            np.testing.assert_allclose(one,p,atol=1e-9,rtol=1e-9)
            for mod,h in zip((old.v5,v9),previous):
                comp=deployed.prepare_inference(m,h[fam]);baseline=mod.predict(m,h[fam],check)
                np.testing.assert_allclose([comp(r) for r in check],baseline,atol=1e-9,rtol=1e-9)
            clocks=[[],[]]
            if count==999:
                for rep in range(12):
                    funcs=[v9.prepare_inference(m,previous[1][fam]),hot]
                    for j in ((rep+i)%2 for i in range(2)):
                        tic=time.process_time()
                        for row in v[:160]:funcs[j](row)
                        clocks[j].append((time.process_time()-tic)*1e6/160)
            out[f"{count}-{fam}"]=dict(train=len(ii),rows=len(check),reference_diff=float(abs(p-target).max()),
                                       single_diff=float(abs(p-one).max()),bytes=[sum(t.nbytes for t in g.values()) for g in (previous[1][fam],state)],
                                       us=[float(np.median(ch)) for ch in clocks] if count==999 else [])
    costs={}
    for count in (8,20,999):
        ids=np.concatenate([np.flatnonzero(y==j)[:count] for j in range(len(m.meta["classes"]))])
        clocks=[[],[]]
        for rep in range(12):
            for j in ((rep+i)%2 for i in range(2)):
                tic=time.process_time();(v9,deployed)[j].fit_candidates(m,x[ids],y[ids],1)
                clocks[j].append((time.process_time()-tic)*1000)
        costs[str(count)]=[float(np.median(ch)) for ch in clocks]
    return dict(cases=out,fit_ms=costs,hashes={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in ["gas.py","prototype.py"]})

def main():
    a=argparse.ArgumentParser()
    a.add_argument("route");a.add_argument("job");a.add_argument("extra",nargs="*")
    arg=a.parse_args();OUT.mkdir(parents=True,exist_ok=True);head=install(arg.route)
    if arg.job=="verify":result=verify()
    elif arg.job in ("dsps","year","calendar","home","limited8","limited16","limited24"):result=external(arg.route,head,arg.job)
    elif arg.job=="dense":result=old.releases(head)
    elif arg.job=="domains":result=old.domains(head)
    elif arg.job=="full":
        m=module(HERE.parent/"V4/gas_v4_study.py","full")
        m.OUT=OUT;m.full_round(arg.route);return
    elif arg.job=="opening":
        m=module(HERE.parent/"V7/opening_study.py","opening")
        m.OUT=OUT/"opening"/arg.route;m.run("A","v9");return
    elif arg.job=="stream":
        bench.OUT=OUT/"streams"/arg.route
        for seed in map(int,arg.extra[0].split(",")):
            assert 0<=seed<20
            for case in arg.extra[1:]:
                bench.run("A","v9",seed,case)
                f=bench.OUT/f"{case}-v9-A-{seed}.json"
                data=json.loads(f.read_text());data["phase_end"]=phase_end(data)
                f.write_text(json.dumps(data,indent=2))
        return
    else:raise ValueError(arg.job)
    (OUT/f"{arg.job}-{arg.route}.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__":main()
