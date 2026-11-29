"""Engine head ablations on public releases and engine-disjoint audit rows."""
from pathlib import Path
from time import process_time
import importlib.util
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "work/v9/engine"
V5 = HERE.parent / "V5"
V8 = HERE.parent / "V8"
sys.path.insert(0,str(V5))
import engine as entry
import engine_v5_study as lab


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


old=load("engine5",V5/"engine.py")
prev=load("engine8",V8/"engine.py")
live=load("engine9",HERE/"engine.py")


def calibration_rows(y):
    """Disjoint from the neural, ordinal and V8 readout samples."""
    if len(y)<24576+512:
        return np.array([],int)
    allowed=np.ones(len(y),bool)
    rng=np.random.default_rng(145)
    allowed[rng.choice(len(y),24576,replace=False)]=False
    allowed[prev._reserve_rows(len(y))]=False
    allowed[prev._reserve_rows(len(y),separate_ordinal=True)]=False
    ids=np.flatnonzero(allowed)
    if len(ids)<2048:return np.array([],int)
    return np.random.default_rng(949).choice(ids,min(32768,len(ids)),replace=False)


def tail_calibrate(model,head,x,y,route):
    ids=calibration_rows(y)
    if not len(ids):return head
    xx=x[ids]
    prediction=prev.predict(model,head,xx)
    err=prediction-y[ids]
    group,hidden=prev._ordinal_hidden(model,head,xx)
    design=np.column_stack((hidden,np.eye(len(head["centers"]))[group]))
    # Engine IDs play no role at inference. Infer blocks only from released one-cycle labels.
    steps=np.diff(y)
    if np.mean(np.isclose(steps,-1.,atol=1e-6))>.93:
        units=np.r_[0,np.cumsum(~np.isclose(steps,-1.,atol=1e-6))][ids]
    else:
        units=ids//128
    fold=(units*2654435761)%7
    train=fold<5
    if min(train.sum(),(~train).sum())<512:return head
    j=design[train]
    e=err[train]
    u=units[train]
    _,code=np.unique(u,return_inverse=True)
    def gradient(sign,den):
        ex=np.maximum(0.,sign*e/den)
        temperature=2.5 if 'hot' not in route else 1.6
        # Per-engine caps keep the direction from chasing a single extreme residual.
        logit=ex/temperature
        cap=np.quantile(logit,.998)
        unscaled=np.exp(np.minimum(logit,cap))*(ex>0.)
        sums=np.bincount(code,weights=unscaled)
        if 'device' in route:unscaled/=np.sqrt(np.maximum(sums[code],1.))
        weights=unscaled/max(1e-12,unscaled.sum())
        return (sign*weights)@j,weights
    gp,wp=gradient(1.,10.)
    gn,wn=gradient(-1.,13.)
    curvature=j.T@j/len(j)+np.eye(j.shape[1])*.11
    if 'tail' in route:
        curvature+=.25*j.T@((wp+wn)[:,None]*j)
    # Two signed entropic descent directions plus the ordinary MSE direction.
    step=np.linalg.solve(curvature,-j.T@e/len(j))
    for direction in (gp,gn):
        step-=2.*np.linalg.solve(curvature,direction)
    normals=[(normal,np.linalg.solve(curvature,normal))for normal in (gp,gn,j.T@np.sign(e)/len(e))]
    for _ in range(14):
        for i,(normal,dual) in enumerate(normals):
            margin=.55 if i<2 else 0.
            step-=max(0.,float(normal@step)+margin)*dual/max(1e-10,normal@dual)
    step/=max(1.,np.sqrt(np.mean((j@step)**2))/5.)
    delta=design@step
    def risks(e):
        return np.array([np.mean(np.expm1(np.maximum(sign*e/den,0.))) for sign,den in ((1.,10.),(-1.,13.))])
    held=~train
    original=risks(err[held])
    limit=12. if 'wide' in route else 7.
    for alpha in (1.,.6,.3,.15):
        adjusted=np.maximum(0.,prediction+np.clip(alpha*delta,-limit,limit))-y[ids]
        ei=adjusted[held];base=err[held]
        costs=risks(ei)
        if np.mean(ei*ei)<=np.mean(base*base)*1.002 and np.mean(abs(ei))<=np.mean(abs(base))*1.003 and np.all(costs<=original*1.025) and costs.sum()<original.sum():
            return dict(head,tail_hidden=step[:hidden.shape[1]]*alpha,
                        tail_group=step[hidden.shape[1]:]*alpha,tail_limit=np.asarray(limit))
    return head


def balance_head(m,h,x,y,route):
    """Estimate an asymmetric exponential-loss offset by predicted lifetime band."""
    ids=calibration_rows(y)
    if not len(ids):return h
    xx,yy=x[ids],y[ids]
    prior=prev.predict(m,h,xx)
    err=prior-yy
    steps=np.isclose(np.diff(y),-1.)
    units=np.r_[0,np.cumsum(~steps)][ids] if steps.mean()>.93 else ids//128
    folds=(units*2654435761)%5
    knots=np.unique(np.quantile(prior,np.linspace(.05,.95,7)))
    if len(knots)<3:return h
    near=np.searchsorted((knots[1:]+knots[:-1])/2,prior)
    offsets=[]
    temperature=1.7 if 'temp' in route else 1.
    for i in range(len(knots)):
        values=[]
        for k in range(5):
            # Neighboring bands offer support where the sensor signal is sparse.
            select=(np.abs(near-i)<=1)&(folds!=k)
            e=err[select]
            if len(e)<64:continue
            lplus=np.logaddexp.reduce(np.maximum(e,0.)/(10*temperature))
            lminus=np.logaddexp.reduce(np.maximum(-e,0.)/(13*temperature))
            optimum=(lminus-lplus+np.log(10/13))/(1/10+1/13)*temperature
            values.append(optimum)
        if not values:offsets.append(0.);continue
        low,high=np.quantile(values,[.2,.8])
        conservative=low if low>0 else high if high<0 else 0.
        offsets.append(conservative)
    limit=10. if 'wide' in route else 5.
    offsets=np.clip(np.array(offsets)*(.70 if 'wide' in route else .45),-limit,limit)
    offsets[1:-1]=.25*offsets[:-2]+.50*offsets[1:-1]+.25*offsets[2:]
    if 'high' in route:
        offsets*=np.linspace(0,1,len(offsets))
    return dict(h,risk_knots=knots,risk_offsets=offsets)


def balance_predict(h,prior):
    if 'risk_knots' in h:
        return np.maximum(0.,prior+np.interp(prior,h['risk_knots'],h['risk_offsets']))
    return prior


def warm_fit(route,m,x,y,index,previous,stable):
    if stable and previous is not None and 'w_sensor' in previous:
        # New backbone can move while a release is unchanged. Refit a bounded
        # readout around incumbent features, preserving its sensor coordinates.
        head={k:v for k,v in previous.items() if k not in ('tail_hidden','tail_group','tail_limit')}
        if 'copy' not in route:
            head=prev._calibrate_output(m,head,x,y,stable=True)
        if 'tail' in route:head=tail_calibrate(m,head,x,y,route)
        if 'tail_hidden' not in head and 'tail_hidden' in previous and 'copy' in route:
            return previous
        return head
    return None


def risk_gradient(raw,target,aligned,strength,median=0.):
    """Penalize saturated errors with an asymmetric, sign-normalized soft maximum."""
    full=raw-target
    correction=np.where(raw>0.,.5,1.)
    clipped=np.clip(raw,-65/55,65/55)
    served=correction*clipped-target
    jac=correction*np.where(abs(raw)<65/55,1.,.08)
    if aligned:gradient=.4*full+.6*served*jac
    else:gradient=.70*full+.30*served*jac
    # Ground the emphasis in deployed prediction error even when the head saturates.
    weights=np.exp(np.minimum(np.maximum(served*55/10.,-served*55/13.)/3.,3.2))
    for mask in (served>=0,served<0):
        if np.any(mask):weights[mask]/=weights[mask].mean()
    robust=gradient/np.sqrt(1.+(gradient/.75)**2)
    return (gradient+median*(robust-gradient))*(1.+strength*(weights-1.))


def base_fit(route,m,x,y,index,previous,stable):
    if route in ('v5','v8','frozen'):
        return {'v5':old,'v8':prev,'frozen':live}[route].fit(m,x,y,index,previous,stable)
    fn=old if route.startswith('plain') else prev
    supply=getattr(fn,"_released_targets",None)
    if supply and ("raw" in route or "opp" in route):
        def targets(y,index,previous):
            z,levels,soft,supported=supply(y,index,previous)
            return (y+(y-z)*.5 if "opp" in route else y),levels,soft,supported
        fn._released_targets=targets
    original_gradient=fn._training_residual
    if "ex" in route:fn._training_residual=lambda raw,target,aligned=True:risk_gradient(raw,target,aligned,.5 if "strong" in route else .28,.65 if "huber" in route else .35 if "rob" in route else 0.)
    neural=fn.fit_neural
    post=getattr(fn,'_refine_hidden',None)
    readout=getattr(fn,'_calibrate_output',None)
    def smaller(*args,**kw):
        if 'long' not in route:
            kw['epochs']=12 if kw.get('stable',False) else 8
        if 'noavg' in route:kw['average']=False
        return neural(*args,**kw)
    fn.fit_neural=smaller
    if post:fn._refine_hidden=lambda m,h,x,y:h
    if readout:fn._calibrate_output=lambda m,h,x,y,stable:h
    try:
        return fn.fit(m,x,y,index,previous,stable)
    finally:
        if supply:fn._released_targets=supply
        fn._training_residual=original_gradient
        fn.fit_neural=neural
        if post:fn._refine_hidden=post
        if readout:fn._calibrate_output=readout


def complete_trajectories(y):
    """Distinguish complete run-to-failure cohorts from right-truncated releases."""
    if len(y)<512:return False
    steps=np.isclose(np.diff(y),-1.,atol=1e-6)
    if steps.mean()<.93:return False
    starts=np.r_[0,1+np.flatnonzero(~steps)]
    ends=np.r_[starts[1:],len(y)]
    valid=ends-starts>=16
    if valid.sum()<8 or (ends-starts)[valid].sum()<.9*len(y):return False
    return np.median((y[ends-1]/np.maximum(1.,y[starts]))[valid])<.005


def adaptive(route,m,x,y,i,previous,stable):
    if stable and previous and 'w_sensor' in previous:
        return warm_fit('curvecopywarm' if 'copy' in route else 'curvewarm',m,x,y,i,previous,stable)
    if complete_trajectories(y):
        if 'short' in route:return base_fit('curveexstrong',m,x,y,i,previous,False)
        return prev.fit(m,x,y,i,previous,False)
    epoch_route='plainlongexwarm' if 'long' in route else 'plainexstrongwarm' if 'strong' in route else 'plainexwarm'
    if 'huber' in route:epoch_route+='huber'
    elif 'rob' in route:epoch_route+='rob'
    return base_fit(epoch_route,m,x,y,i,previous,False)


def opening(route,m,x,y,i,previous,stable):
    if i==1 or not previous or 'w_sensor' not in previous:
        return prev.fit(m,x,y,i,previous,False)
    if stable and 'mature' in route and complete_trajectories(y):
        if 'fast' in route:return base_fit('curvelongexstrongrob' if 'strong' in route else 'curve',m,x,y,i,previous,True)
        return prev.fit(m,x,y,i,previous,True)
    if stable:
        return warm_fit('curvewarm',m,x,y,i,previous,True)
    if complete_trajectories(y):return prev.fit(m,x,y,i,previous,False)
    if 'raw' in route:
        return base_fit('curverawlongexstrongrobwarm',m,x,y,i,previous,False)
    name='plainexhuberwarm' if 'hub' in route else 'plainexwarm'
    return base_fit(name,m,x,y,i,previous,False)


def neutral_median(m,h,x,y,route):
    """Fit median offsets in supported lifetime bands; project against signed tail gradients."""
    ids=calibration_rows(y)
    if not len(ids):return h
    prior=prev.predict(m,h,x[ids])
    labels=y[ids];err=prior-labels
    knots=np.unique(np.quantile(prior,np.linspace(.04,.96,9)))
    if len(knots)<4:return h
    weights=np.column_stack([np.interp(prior,knots,row) for row in np.eye(len(knots))])
    units=np.r_[0,np.cumsum(~np.isclose(np.diff(y),-1.))][ids]
    f=(units*2654435761)%5
    tr=f!=0
    if min(tr.sum(),(~tr).sum())<512:return h
    z,e=weights[tr],err[tr]
    # One smoothed-L1 Newton step initialized at the incumbent median correction.
    huber=1./np.maximum(6.,abs(e))
    gram=z.T@(z*huber[:,None])/len(z)+np.eye(z.shape[1])*.0015
    delta=np.linalg.solve(gram,-z.T@(huber*e)/len(z))
    constraints=[z.T@e/len(z)]
    for sign,den in ((1.,10.),(-1.,13.)):
        ex=sign*e/den
        for temperature in (1.,2.):
            u=sign*np.exp(np.minimum(ex/temperature,np.quantile(ex/temperature,.999)))
            constraints.append(u@z/max(1e-10,abs(u).sum()))
    duals=[np.linalg.solve(gram,g) for g in constraints]
    for _ in range(12):
        for g,d in zip(constraints,duals):
            delta-=max(0.,g@delta)*d/max(1e-10,g@d)
    delta/=max(1.,np.max(abs(delta))/5.)
    for alpha in (1.,.6,.3):
        err2=err[~tr]+(weights[~tr]@delta)*alpha;old=err[~tr]
        if np.mean(abs(err2))>=np.mean(abs(old)) or np.mean(err2**2)>np.mean(old**2)*1.001:continue
        a=np.expm1(np.maximum(err2/10.,-err2/13.)).sum()
        b=np.expm1(np.maximum(old/10.,-old/13.)).sum()
        if a<=b*1.025:
            return dict(h,risk_knots=knots,risk_offsets=delta*alpha)
    return h


def fit(route,m,x,y,index,previous=None,stable_release=False):
    if "med" in route:
        base=fit(route.split("med")[0],m,x,y,index,previous,stable_release)
        return neutral_median(m,base,x,y,route)
    if "bal" in route:
        root=route.split("bal")[0];head=fit(root,m,x,y,index,previous,stable_release)
        return balance_head(m,head,x,y,route)
    if route.startswith("opening"):return opening(route,m,x,y,index,previous,stable_release)
    if route.startswith("adaptive"):return adaptive(route,m,x,y,index,previous,stable_release)
    if "warm" in route:
        warm=warm_fit(route,m,x,y,index,previous,stable_release)
        if warm is not None:return warm
    h=base_fit(route,m,x,y,index,previous,stable_release)
    if 'tail' in route:return tail_calibrate(m,h,x,y,route)
    return h


def predict(route,m,h,x):
    if route=='frozen':return live.predict(m,h,x)
    prior=prev.predict(m,h,x)
    if 'tail_hidden' in h:
        g,hidden=prev._ordinal_hidden(m,h,x)
        prior=np.maximum(0.,prior+np.clip(hidden@h['tail_hidden']+h['tail_group'][g],-h['tail_limit'],h['tail_limit']))
    return balance_predict(h,prior)


def external_data(code):
    """Read one complementary N-CMAPSS native-domain development subset in a bounded subsample."""
    import shutil
    import tempfile
    import zipfile
    if code!='DS01':raise ValueError(code)
    cache=OUT/f'{code}-sample.npz'
    if not cache.exists():
        sys.path.insert(0,str(OUT/'external-deps'))
        import h5py
        archive_path,=list((HERE.parents[1]/'Supp_Datasets/C/01_N_CMAPSS').glob('*.zip'))
        with tempfile.TemporaryDirectory(dir=OUT) as dirname:
            temp=Path(dirname)
            with zipfile.ZipFile(archive_path) as archive:
                name,=[n for n in archive.namelist() if n.endswith('.zip')]
                with archive.open(name) as src,(temp/'archive.zip').open('wb') as dest:
                    shutil.copyfileobj(src,dest,16*1024*1024)
            with zipfile.ZipFile(temp/'archive.zip') as archive:
                name,=[n for n in archive.namelist() if 'N-CMAPSS_DS01-' in n and n.endswith('.h5')]
                with archive.open(name) as src,(temp/'data.h5').open('wb') as dest:
                    shutil.copyfileobj(src,dest,16*1024*1024)
            with h5py.File(temp/'data.h5') as dataset:
                take=slice(None,None,192)
                data={k:dataset[v][take] for k,v in [('sensors','X_s_dev'),('settings','W_dev'),('identity','A_dev'),('y','Y_dev')]}
            np.savez_compressed(temp/'data.npz',**data)
            (temp/'data.npz').replace(cache)
    with np.load(cache) as data:
        sensors,settings,identity,y=[data[k] for k in ('sensors','settings','identity','y')]
    y=y.ravel();unit=identity[:,0];cycle=identity[:,1]
    held=np.isin(unit,np.unique(unit)[-2:]);age=np.empty(len(unit))
    for u in np.unique(unit):
        mask=unit==u;t=cycle[mask]
        age[mask]=(t-t.min()+.5)/(np.ptp(t)+1)
    first=(~held)&(age<=.55)
    alt=np.searchsorted(np.quantile(settings[first,0],[.25,.50,.75]),settings[:,0])
    mach=settings[:,1]>np.median(settings[first,1])
    x=np.column_stack((sensors,settings,alt,settings[:,1],mach))
    model=lab.harness.Model('regression',[str(i) for i in range(x.shape[1])],[],x[first],y[first],hidden=32,seed=42,batch_size=256)
    model.fit(x[first],y[first],15)
    return x,y,held,age,unit,None,model


def evaluation_data(data):
    if data=='DS01':return external_data(data)
    if data not in ('DS02pair0','DS02pair1'):return lab.evaluation_data(data)
    # Rotate the untouched engines so the three DS02 audits cover all development units.
    with np.load(HERE.parent/'work/engine/external.npz') as archive:
        sensors,settings,y,cycle,units,cruise=[archive[key] for key in ('sensors','settings','y','cycle','unit','cruise')]
    groups=np.array_split(np.unique(units),3)
    audit=np.isin(units,groups[int(data[-1])]);age=np.empty(len(y))
    for unit in np.unique(units):
        same=units==unit;steps=cycle[same]
        age[same]=(steps-steps.min()+.5)/(np.ptp(steps)+1)
    first=(~audit)&(age<=.55)
    altitude=np.searchsorted(np.quantile(settings[first,0],[.25,.50,.75]),settings[:,0])
    mach=settings[:,1]>np.median(settings[first,1])
    x=np.column_stack((sensors,settings,altitude,settings[:,1],mach))
    m=lab.harness.Model('regression',[str(i) for i in range(x.shape[1])],[],x[first],y[first],hidden=32,seed=42,batch_size=256)
    m.fit(x[first],y[first],15)
    return x,y,audit,age,units,cruise,m


def probe(data,routes):
    x,y,audit,age,unit,cruise,model=evaluation_data(data)
    if data=='official':cuts=[(.96,False),(.96,True),(.97,False),(.99,False),(1.,False),(1.,True)]
    else:cuts=[(.55,False),(.7,False),(.85,False),(1.,False)]
    results=[];previous={}
    for i,(cut,stable) in enumerate(cuts,1):
        use=(~audit)&(age<=cut)
        xx,yy=x[use],y[use]
        ref=None
        for r in routes:
            tick=process_time()
            h=fit(r,model,xx,yy,i,previous.get(r),stable)
            cpu=process_time()-tick
            previous[r]=h
            pred=predict(r,model,h,x[audit])
            metrics=lab.diagnostics.metrics(pred,y[audit],age[audit],cruise[audit] if cruise is not None else None)
            metrics.update(route=r,round=i,stable=stable,release=cut,fit_s=cpu,mae=float(np.mean(abs(pred-y[audit]))),tail=int('tail_hidden'in h))
            results.append(metrics)
    (OUT/f'probe-{data}-{routes[-1]}.json').write_text(json.dumps(results,indent=2))


def replay(route,mode,seed):
    if not 0<=seed<20:raise ValueError("Engine development seed outside 0..19")
    b=load('replaybenchmark',V8/'benchmark.py')
    entry.fit=lambda m,x,y,i,previous=None,stable_release=False:fit(route,m,x,y,i,previous,stable_release)
    entry.predict=lambda m,h,x:predict(route,m,h,x)
    entry.prepare_inference=live.prepare_inference
    b.OUT=OUT/route
    b.OUT.mkdir(exist_ok=True)
    b.run('C','v5',seed,mode)


def verify():
    """Match research and deployment on staged releases, repeated pools, and old artifacts."""
    from statistics import median
    import os
    if hasattr(os,'sched_setaffinity'):
        os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    x,y,audit,age,units,_,m=lab.evaluation_data('official')
    sample=x[audit][np.linspace(0,audit.sum()-1,600,dtype=int)]
    stress=sample[:48].copy()
    stress[:,[-3,-1]]=np.rint(stress[:,[-3,-1]])+.5
    stress[:,:5]*=10.
    route='openinghubmaturefaststrongmed'; prior={}; records=[]
    for i,(cut,stable) in enumerate(((.96,False),(.96,True),(.97,False),(.99,False),(1.,False),(1.,True)),1):
        tr=(~audit)&(age<=cut)
        predictions={}
        for r in ('v5','v8',route,'frozen'):
            start=process_time()
            h=fit(r,m,x[tr],y[tr],i,prior.get(r),stable)
            elapsed=process_time()-start
            prior[r]=h
            expected=predict(r,m,h,sample)
            predictions[r]=expected
            fast=live.prepare_inference(m,h)
            discrepancy=0.
            for rows in (sample,stress):
                target=predict(r,m,h,rows)
                streamed=np.array([fast(row) for row in rows])
                discrepancy=max(discrepancy,float(np.max(abs(target-streamed))))
                np.testing.assert_allclose(streamed,target,atol=1e-8,rtol=1e-10)
            clocks=[]
            for j in range(7):
                t=process_time()
                for row in sample:fast(row)
                clocks.append((process_time()-t)*1e6/len(sample))
            records.append(dict(route=r,round=i,pool=cut,cpu_s=elapsed,scalar_us=median(clocks),discrepancy=discrepancy,bytes=sum(np.asarray(v).nbytes for v in h.values())))
        np.testing.assert_allclose(predictions[route],predictions['frozen'],atol=1e-10,rtol=0)
    (OUT/'verification.json').write_text(json.dumps(records,indent=2))


def bootstrap(data):
    """Resample whole evaluation engines, keeping competing predictions paired."""
    x,y,audit,age,units,_,m=evaluation_data(data)
    cuts=[(.96,False),(.96,True),(.97,False),(.99,False),(1.,False),(1.,True)] if data=='official' else [(.55,False),(.70,False),(.85,False),(1.,False)]
    names,index=np.unique(units[audit],return_inverse=True)
    draws=np.random.default_rng(90101).integers(0,len(names),(1500,len(names)))
    count=np.bincount(index);cluster={};totals={}
    for route in ('v5','v8','frozen'):
        prev_head=None
        for i,(cut,stable) in enumerate(cuts,1):
            sel=(~audit)&(age<=cut)
            prev_head=fit(route,m,x[sel],y[sel],i,prev_head,stable)
        err=predict(route,m,prev_head,x[audit])-y[audit]
        loss=np.column_stack([np.bincount(index,weights=v) for v in (err**2,abs(err),np.expm1(np.maximum(err/10.,0.)),np.expm1(np.maximum(-err/13.,0.)))])
        sample=loss[draws].sum(1)/count[draws].sum(1)[:,None]
        sample[:,0]=np.sqrt(sample[:,0]);sample=np.column_stack((sample,sample[:,2]+sample[:,3]))
        cluster[route]=sample
        totals[route]=[float(np.sqrt(np.mean(err**2))),float(np.mean(abs(err))),*loss[:,2:].sum(0).tolist()]
    intervals={}
    for other in ('v5','v8'):
        d=cluster['frozen']-cluster[other]
        d[:,2:]=cluster['frozen'][:,2:]/cluster[other][:,2:]-1.
        intervals[other]=dict(zip(('RMSE','MAE','late_rel','early_rel','NASA_rel'),np.quantile(d,[.025,.50,.975],axis=0).T.tolist()))
    (OUT/f'bootstrap-{data}.json').write_text(json.dumps(dict(units=len(names),rows=int(audit.sum()),totals=totals,intervals=intervals),indent=2))


def summarize():
    """Recompute release comparisons from raw predictions and ten-round replay reports."""
    from statistics import mean
    release=json.loads((OUT/'probe-official-frozen.json').read_text())
    fields=('rmse','mae','nasa','nasa_early','nasa_late','fit_s')
    folds={f.stem:json.loads(f.read_text()) for f in sorted(OUT.glob('bootstrap-*.json'))}
    stages=[{r:{name:next(v[name] for v in release if v['round']==i and v['route']==r) for name in fields} for r in ('v5','v8','frozen')} for i in range(1,7)]
    replay={}
    for label,mode,seeds,candidate in [('development','schedule',[1,3,5,7,9,14,15],'openinghubmaturefaststrongmed'),('locked-schedule','schedule',[18],'frozen'),('locked-trace','trace',[12],'frozen'),('locked-drift','drift',[13],'frozen')]:
        replay[label]={}
        for route in ('v5','v8',candidate):
            records=[json.loads((OUT/route/f'{mode}-v5-C-{s}.json').read_text()) for s in seeds]
            result={k:mean(r[k] for r in records) for k in ('stage_mean','stage_floor','forget','delay')}
            result['nasa']=mean(mean(e['nasa_mean'] for e in r['rounds']) for r in records)
            result['cpu']=mean(sum(e['cpu'] for e in r['rounds']) for r in records)
            result['seeds']=seeds
            replay[label]['v9' if route==candidate else route]=result
    (OUT/'summary.json').write_text(json.dumps(dict(stages=stages,whole_engines=folds,replay=replay),indent=2))


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    if sys.argv[1]=='verify':verify()
    elif sys.argv[1]=='summary':summarize()
    elif sys.argv[1]=='ci':bootstrap(sys.argv[2])
    elif sys.argv[1]=='probe':probe(sys.argv[2],sys.argv[3].split(','))
    elif sys.argv[1]=='replay':replay(sys.argv[2],sys.argv[3],int(sys.argv[4]))
