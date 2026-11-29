"""Compare C-MAPSS early-release learners under a fixed competition controller."""
from pathlib import Path
from time import process_time
import importlib.util
import sys
import json
import numpy as np

HERE=Path(__file__).resolve().parent
V9=HERE.parent/'V9'
OUT=HERE.parent/'work/v10/engine'
sys.path.insert(0,str(V9))
import benchmark
import engine as entry


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


old=load('engine5',HERE.parent/'V5/engine.py')
previous=load('engine9',V9/'engine.py')
live=load('engine10',HERE/'engine.py')


def trajectories(y):
    if len(y)<512:return None
    dec=np.isclose(np.diff(y),-1.,atol=1e-6)
    if np.mean(dec)<.93:return None
    starts=np.r_[0,1+np.flatnonzero(~dec)]
    ends=np.r_[starts[1:],len(y)]
    lengths=ends-starts
    good=lengths>=16
    if good.sum()<8 or lengths[good].sum()<.9*len(y):return None
    missing=np.median((y[ends-1]/np.maximum(1.,y[starts]))[good])
    return starts,ends,lengths,good,float(missing)


def weak_lifetime(y,info,weight):
    starts,ends,lengths,good,_=info
    unit=np.repeat(np.arange(len(starts)),lengths)
    total=y[starts]+1.
    shift=(np.median(total[good])-total[unit])*np.clip(y/np.maximum(1.,total[unit]-1.),0.,1.)
    return y+weight*np.clip(shift,-90.,90.)*good[unit]


def wear_head(m,h,x,y,info,route):
    """Estimate a degradation direction from within-engine differences in released sensors."""
    starts,ends,lengths,good,missing=info
    take=np.flatnonzero(good)
    ids=np.concatenate([np.linspace(starts[u],ends[u]-1,min(lengths[u],64),dtype=int) for u in take])
    units=np.repeat(np.arange(len(take)),np.minimum(lengths[take],64))
    pos=(ids-starts[take][units])/np.maximum(1.,lengths[take][units]-1.)
    groups=previous._regimes(x[ids],h['centers'])
    z=np.clip((x[ids,:-3]-h['means'][groups])*h['inv_scale'][groups],-6.,6.)
    counts=np.bincount(units); mean=np.zeros((len(counts),z.shape[1]))
    np.add.at(mean,units,z)
    dz=z-mean[units]/counts[units,None]
    centered=pos-np.bincount(units,weights=pos)[units]/counts[units]
    cov=dz.T@dz/len(dz)+np.eye(dz.shape[1])*.12
    axis=np.linalg.solve(cov,dz.T@centered/len(dz))
    wear=z@axis
    early=pos<.25;late=pos>.75
    progression=np.median(wear[late])-np.median(wear[early])
    if progression<.025:return h
    q0=float(np.quantile(wear,.72 if 'wide' in route else .85))
    cap=36. if 'strong' in route else 24.
    ratio=float(np.median(lengths[take])/(max(progression,.05)*1.5))
    gain=min(180.,ratio)*(.65 if 'mild' in route else 1.)
    return dict(h,wear_axis=axis,wear_start=np.array(q0),wear_gain=np.array(gain),wear_cap=np.array(cap))


def predict(m,h,x):
    p=previous.predict(m,h,x)
    if 'wear_axis' in h:
        g=previous._regimes(x,h['centers'])
        z=np.clip((x[:,:-3]-h['means'][g])*h['inv_scale'][g],-6.,6.)
        correction=np.clip((z@h['wear_axis']-h['wear_start'])*h['wear_gain'],0.,h['wear_cap'])
        p=np.maximum(0.,p-correction)
    if 'source_weights' in h:return table_values(m,h,x,p)
    if 'anchor_mix' in h:return anchor_prediction(m,h,x,p)
    return interval_values(m,h,x,anchored_values(m,h,x,panel_predict(m,h,x,p)))


def simple(route,m,x,y,index,prior,stable,info):
    if route=='inherit5' and (index==1 or not prior or not bool(prior.get('early_start',False))):
        h=old.fit(m,x,y,index,prior,stable)
        return dict(h,early_start=np.array(1))
    if route=='inherit5':return dict(old.fit(m,x,y,index,prior,stable),early_start=np.array(1))
    if route=='first5':
        return (old if index==1 or not prior or 'w_sensor' not in prior else previous).fit(m,x,y,index,prior,stable)
    if route.startswith('plainstep'):
        h=old.fit(m,x,y,index,prior,stable)
        a=int(route[9:])/100.
        return dict(h,output=h['output']*a,intercept=h['intercept']*a)
    if route.startswith('plaintraj'):
        weight=int(route[9:])/100.; neural=old.fit_neural
        old.fit_neural=lambda m,xx,yy,**kw:neural(m,xx,weak_lifetime(yy,info,weight),**kw)
        try:return old.fit(m,x,y,index,prior,stable)
        finally:old.fit_neural=neural
    if route.startswith('plainfrac'):
        h=old.fit(m,x,y,index,prior,stable)
        return dict(h,extension_fraction=np.asarray(int(route[9:])/100.))
    raise ValueError(route)

def causal_extension(x,y,info,route):
    """Create short forward training increments from released same-engine, same-regime contrasts."""
    starts,ends,lengths,good,missing=info
    unit=np.repeat(np.arange(len(starts)),lengths)
    pos=(np.arange(len(y))-starts[unit])/np.maximum(1.,lengths[unit]-1)
    centers,count=np.unique(np.round(x[:,[-3,-1]]),axis=0,return_counts=True)
    centers=centers[np.argsort(-count)[:8]]
    reg=previous._regimes(x,centers);ng=len(centers)
    group=unit*ng+reg;ngroup=len(starts)*ng
    raw=x[:,:-3]
    # Estimate per-unit changes between two observed portions at matched operating settings.
    means=[]
    counts=[]
    for mask in ((pos<=.32)&good[unit],(pos>=.68)&good[unit]):
        count=np.bincount(group[mask],minlength=ngroup)
        sums=np.zeros((ngroup,raw.shape[1]));np.add.at(sums,group[mask],raw[mask])
        means.append(sums/np.maximum(1,count[:,None]))
        counts.append(count)
    n=np.minimum(*counts)
    valid=n>=2
    slope=(means[1]-means[0])/(.68*np.maximum(1.,np.repeat(lengths,ng))[:,None])
    for k in range(ng):
        ids=np.arange(k,ngroup,ng)
        use=ids[valid[ids]]
        if not len(use):
            slope[ids]=0.
            continue
        typical=np.median(slope[use],axis=0)
        spread=np.maximum(np.median(abs(slope[use]-typical),axis=0)*1.48,1e-12)
        clipped=np.clip(slope[ids],typical-2*spread,typical+2*spread)
        a=(n[ids]/(n[ids]+16.))[:,None]
        slope[ids]=np.where(valid[ids,None],a*clipped+(1.-a)*typical,typical)
    rng=np.random.default_rng(651)
    chance=.75 if 'wide' in route else .50
    use=(pos>.55)&good[unit]&(rng.random(len(x))<chance)
    ids=np.flatnonzero(use)
    if not len(ids):return x,y
    horizon=.70 if 'long' in route else .40
    delta=np.minimum(y[ids]*.90,(y[starts[unit[ids]]]+1.)*missing*horizon*(.40+.60*rng.random(len(ids))))
    # Attenuate advanced degradation features; the synthetic label still follows the known clock.
    speed=1.5 if 'accel' in route else 1.
    xx=x.copy();yy=y.copy()
    xx[ids,:-3]+=slope[group[ids]]*(delta*speed)[:,None]
    yy[ids]=np.maximum(0.,yy[ids]-delta)
    return xx,yy


def extrapolate(route,m,x,y,i,h,stable,info):
    module=previous if 'curve' in route else old
    neural=module.fit_neural
    xx,yy=causal_extension(x,y,info,route)
    def learner(m,features,labels,**kw):
        # Only the inner fit consumes extrapolated pairs; diagnostics and calibration see observations.
        return neural(m,xx,labels+(yy-y),**kw)
    module.fit_neural=learner
    try:return module.fit(m,x,y,i,h,stable)
    finally:module.fit_neural=neural

def phase_panel(m,h,x,y,info,route):
    starts,ends,lengths,good,missing=info
    age=np.arange(len(y))-np.repeat(starts,lengths)
    age=age/np.maximum(1.,np.repeat(y[starts],lengths))
    valid=np.repeat(good,lengths)
    pool=np.flatnonzero(valid)
    rng=np.random.default_rng(1105)
    if len(pool)>24576+1024:
        mask=valid.copy()
        mask[np.random.default_rng(145).choice(len(y),24576,replace=False)]=False
        pool=np.flatnonzero(mask)
    rows=rng.choice(pool,min(len(pool),16384),replace=False)
    g,hidden=previous._ordinal_hidden(m,h,x[rows])
    p=previous.predict(m,h,x[rows]);e=y[rows]-p; t=age[rows]
    z=np.column_stack((hidden,np.ones(len(rows))))
    gate_label=np.clip((.50-t)/.32,0.,1.)
    gate_coef=np.linalg.solve(z.T@z/len(z)+np.eye(z.shape[1])*.008,z.T@gate_label/len(z))
    gate=np.clip(z@gate_coef,0.,1.)
    # Interactions allow ambiguous middle-life sensors to share the residual with both panels.
    basis=np.column_stack((z*gate[:,None],z*(1.-gate[:,None])))
    weight=np.where(t<.25,7. if 'boost' in route else 3.,1.)
    reg=.06 if 'wide' in route else .14
    gram=basis.T@(weight[:,None]*basis)/len(z)+np.eye(basis.shape[1])*reg
    coef=np.linalg.solve(gram,basis.T@(weight*e)/len(z))
    cap=24. if 'wide' in route else 15.
    return dict(h,phase_gate=gate_coef,phase_coef=coef.reshape(2,-1),phase_cap=np.asarray(cap),
                early_origin=np.asarray(1))


def panel_predict(m,h,x,p):
    if 'phase_gate' not in h:return p
    _,hidden=previous._ordinal_hidden(m,h,x)
    coef=h['phase_coef'];gcoef=h['phase_gate']
    gate=np.clip(hidden@gcoef[:-1]+gcoef[-1],0.,1.)
    delta=(hidden@coef[0,:-1]+coef[0,-1])*gate+(hidden@coef[1,:-1]+coef[1,-1])*(1.-gate)
    return np.maximum(0.,p+np.clip(delta,-h['phase_cap'],h['phase_cap']))

def anchored_head(m,h,x,y,info,route,anchor):
    starts,ends,lengths,good,_=info
    pool=np.flatnonzero(np.repeat(good,lengths))
    ids=np.random.default_rng(730).choice(pool,min(len(pool),12288),replace=False)
    age=(ids-np.repeat(starts,lengths)[ids])/np.maximum(1.,np.repeat(y[starts],lengths)[ids])
    group,hidden=previous._ordinal_hidden(m,h,x[ids])
    base=m.predict(x[ids]).reshape(-1)
    z=np.column_stack((hidden,(base-100.)/60.,np.ones(len(ids))))
    target=anchor.predict(x[ids]).reshape(-1)-base
    penalties=np.eye(z.shape[1]);penalties[-1,-1]=.001
    cov=z.T@z/len(ids)
    gate=np.linalg.solve(cov+penalties*.015,z.T@age/len(ids))
    teacher=np.linalg.solve(cov+penalties*.012,z.T@target/len(ids))
    cap=45. if 'full' in route else 25.
    if 'margin' in route or 'lift' in route:
        # A healthy fleet's observed residuals estimate the bias of the static teacher.
        young_res=y[ids]-base-target
        early=age<=.25;late=age>=max(.4,float(np.quantile(age,.70)))
        young=float(np.clip(np.mean(young_res[early]) if early.any() else 0.,0.,20.))
        worn=float(np.clip(np.mean(young_res[late]) if late.any() else 0.,-20.,0.))
        extra=np.array([young,worn])
    else:extra=np.zeros(2)
    return dict(h,clock_gate=gate,clock_ref=teacher,clock_cap=np.asarray(cap),
                clock_margin=extra,clock_lift=np.array(int('lift' in route)),clock_side=np.array(1 if 'young' in route else 2 if 'old' in route else 0),
                early_origin=np.asarray(1))


def anchored_values(m,h,x,p):
    if 'clock_gate' not in h:return p
    _,hidden=previous._ordinal_hidden(m,h,x)
    base=m.predict(x).reshape(-1)
    z=np.column_stack((hidden,(base-100.)/60.,np.ones(len(p))))
    age=z@h['clock_gate']
    reference=base+z@h['clock_ref']
    young=np.clip((.43-age)/.25,0.,1.)
    worn=np.clip((age-.30)/.27,0.,1.)
    if h.get('clock_lift',0):
        young=np.clip((.65-age)/.25,0.,1.)
        worn=np.clip((age-.42)/.25,0.,1.)
    gap=reference-p;delta=np.zeros_like(p)
    young_margin,worn_margin=h.get('clock_margin',(0.,0.))
    if h['clock_side']!=2:delta+=young*np.maximum(0.,gap+young_margin)
    if h['clock_side']!=1:delta+=worn*np.minimum(0.,gap+worn_margin)
    return np.maximum(0.,p+np.clip(delta,-h['clock_cap'],h['clock_cap']))


def interval_head(m,h,x,y,info,route,anchor):
    starts,ends,lengths,good,missing=info
    pool=np.flatnonzero(np.repeat(good,lengths));rng=np.random.default_rng(7762)
    rows=rng.choice(pool,min(len(pool),16384),replace=False)
    age=(rows-np.repeat(starts,lengths)[rows])/np.maximum(1.,np.repeat(y[starts],lengths)[rows])
    _,hidden=previous._ordinal_hidden(m,h,x[rows]);base=m.predict(x[rows]).reshape(-1)
    ref=anchor.predict(x[rows]).reshape(-1)
    z=np.column_stack((hidden,(base-100)/60.,np.ones(len(rows))))
    regular=np.eye(z.shape[1]);regular[-1,-1]=.01
    label=np.searchsorted([.25,.50,.75],age)
    active=np.flatnonzero(np.bincount(label,minlength=4)>=128)
    if len(active)<2:return h
    teacher=np.linalg.solve(z.T@z/len(z)+.005*regular,z.T@(ref-base)/len(z))
    gates=[];means=[]
    for k in active:
        take=label==k
        j=z[take]
        gates.append(np.linalg.solve(z.T@z/len(z)+.02*regular,z.T@take.astype(float)/len(z)))
        means.append(np.linalg.solve(j.T@j/len(j)+.06*regular,j.T@(y[rows][take]-ref[take])/len(j)))
    return dict(h,interval_teacher=teacher,interval_gates=np.asarray(gates),interval_means=np.asarray(means),
                interval_direct=np.array(.60 if 'direct' in route else .25),interval_soft=np.array(.5 if 'soft' in route else .20),
                early_origin=np.array(1))


def interval_values(m,h,x,p):
    if 'interval_teacher' not in h:return p
    _,hidden=previous._ordinal_hidden(m,h,x);b=m.predict(x).reshape(-1)
    z=np.column_stack((hidden,(b-100)/60,np.ones(len(p))))
    ref=b+z@h['interval_teacher']
    prob=np.clip(z@h['interval_gates'].T,0,1)
    plausible=prob>=np.maximum(.10,prob.max(1)*float(h['interval_soft']))[:,None]
    means=z@h['interval_means'].T
    lower=np.min(np.where(plausible,means,np.inf),axis=1)
    upper=np.max(np.where(plausible,means,-np.inf),axis=1)
    ok=np.isfinite(lower)&np.isfinite(upper)
    safe=np.where(ok,np.maximum(0.,lower-1.5)+np.minimum(0.,upper+1.5),0)
    safe=np.clip(safe,-40.,40.)
    delta=np.clip(p-ref,np.minimum(0.,1.5*safe)-1.,np.maximum(0.,1.5*safe)+1.)
    alpha=float(h['interval_direct'])
    return np.maximum(0.,ref+(1-alpha)*delta+alpha*safe)

def shrink_to_anchor(m,h,x,y,info,route,anchor):
    _,_,_,_,missing=info
    coef=int(''.join(c for c in route if c.isdigit()))/100
    if 'dynamic' in route:
        h=anchored_head(m,h,x,y,info,route,anchor)
    return dict(h,anchor_w1=anchor.params['w1'],anchor_b1=anchor.params['b1'],
                anchor_w2=anchor.params['w2'],anchor_b2=anchor.params['b2'],
                anchor_mix=np.array(coef),anchor_dynamic=np.array('dynamic'in route),early_origin=np.array(1))


def anchor_prediction(m,h,x,p):
    if 'anchor_mix' not in h:return p
    z=np.clip((x-m.mean)/m.scale,-10.,10.)
    ref=np.maximum(0.,((np.tanh(z@h['anchor_w1']+h['anchor_b1'])@h['anchor_w2']+h['anchor_b2']).reshape(-1)
                   *m.meta['target_scale']+m.meta['target_mean']))
    a=float(h['anchor_mix'])
    if 'support_knots' in h:
        low,high=h['support_knots']
        data=.5*(p+ref) if h['support_mode']==1 else ref if h['support_mode']==2 else p
        healthy=np.clip((data-low)/max(1.,high-low),0.,1.)
        gate=np.where(p>ref,healthy,1.-healthy)
        if h['support_up']:gate=np.where(p>ref,1.,1.-healthy)
        a=a+(1.-a)*gate
    if 'residual_range' in h:
        low,high=h['residual_range']
        distance=(ref-p) if h['residual_down'] else abs(ref-p)
        a=a+(1.-a)*np.clip((distance-low)/max(1.,high-low),0.,1.)
    if bool(h['anchor_dynamic']):
        _,hidden=previous._ordinal_hidden(m,h,x);b=m.predict(x).reshape(-1)
        design=np.column_stack((hidden,(b-100.)/60.,np.ones(len(b))))
        age=design@h['clock_gate']
        a=a+(1-a)*np.clip((age-.33)/.42,0.,1.)
    return ref+a*(p-ref)

def risk_table(m,h,x,y,info,route,anchor):
    starts,_,lengths,good,missing=info
    allowed=np.repeat(good,lengths)
    if len(y)>24576+1024:
        allowed[np.random.default_rng(145).choice(len(y),24576,replace=False)]=False
    available=np.flatnonzero(allowed)
    ids=np.random.default_rng(636).choice(available,min(24576,len(available)),replace=False)
    ref=anchor.predict(x[ids]).reshape(-1)
    pred=previous.predict(m,h,x[ids])
    age=(ids-np.repeat(starts,lengths)[ids])/np.maximum(1.,np.repeat(y[starts],lengths)[ids])
    strata=np.searchsorted([.25,.50,.75],age)
    cuts=np.quantile(ref,[.25,.50,.75])
    group=np.searchsorted(cuts,ref)*2+(pred>ref)
    delta=pred-ref;target=y[ids]-ref
    mix=np.zeros(8)
    grid=np.linspace(0.,1.,17)
    for g in range(8):
        segment=group==g
        if segment.sum()<64:continue
        risks=[]
        for a in np.unique(strata[segment]):
            flag=segment&(strata==a)
            if flag.sum()<40:continue
            d=delta[flag];t=target[flag]
            risks.append((2*grid*np.mean(d*t)-grid*grid*np.mean(d*d))/max(16.,np.mean(t*t)))
        if not risks:continue
        score=np.asarray(risks)
        robust=np.min(score,axis=0)
        trade=.33 if 'mean'in route else .10
        value=(1.-trade)*robust+trade*score.mean(0)
        mix[g]=grid[np.argmax(value)]
    if 'smooth' in route:mix=.20+.8*mix
    return dict(h,source_cuts=cuts,source_weights=mix,
                anchor_w1=anchor.params['w1'],anchor_b1=anchor.params['b1'],
                anchor_w2=anchor.params['w2'],anchor_b2=anchor.params['b2'],early_origin=np.array(1))


def table_values(m,h,x,p):
    z=np.clip((x-m.mean)/m.scale,-10.,10.)
    ref=np.maximum(0.,((np.tanh(z@h['anchor_w1']+h['anchor_b1'])@h['anchor_w2']+h['anchor_b2']).reshape(-1)
                   *m.meta['target_scale']+m.meta['target_mean']))
    group=np.searchsorted(h['source_cuts'],ref)*2+(p>ref)
    return ref+h['source_weights'][group]*(p-ref)

def directed_head(m,h,x,y,info,route,anchor):
    state=shrink_to_anchor(m,h,x,y,info,'source'+('15' if 'low' in route else '30'),anchor)
    idx=np.linspace(0,len(y)-1,min(4096,len(y)),dtype=int)
    pred=previous.predict(m,h,x[idx]);ref=anchor.predict(x[idx]).reshape(-1)
    signal=.5*(pred+ref) if 'both' in route else ref if 'ref' in route else pred
    state.update(support_knots=np.quantile(signal,[.28,.72]),support_mode=np.asarray(1 if 'both' in route else 2 if 'ref' in route else 0),
                 support_up=np.asarray(1 if 'up'in route else 0))
    return state


def early_fit(route,m,x,y,index,prior,stable,info):
    if route.startswith('extend'):return extrapolate(route,m,x,y,index,prior,stable,info)
    if route.startswith(('plainstep','plaintraj','plainfrac','first5','inherit5')):
        return simple(route,m,x,y,index,prior,stable,info)
    if route.startswith('wear'):
        h=(old if 'plain' in route else previous).fit(m,x,y,index,prior,stable)
        return wear_head(m,h,x,y,info,route)
    if route=='v5early':return old.fit(m,x,y,index,prior,stable)
    if route.startswith('shrink') or route.startswith('signed'):
        original=previous.fit(m,x,y,index,prior,stable)
        amount=int(''.join(ch for ch in route if ch.isdigit()))/100.
        if route.startswith('signed'):
            return dict(original,extension_fraction=np.asarray(float(original['extension_fraction'])*amount))
        return dict(original,output=original['output']*amount,intercept=original['intercept']*amount)
    if route.startswith('trajectory'):
        weight=int(''.join(ch for ch in route if ch.isdigit()))/100.
        neural=previous.fit_neural
        def local(m,xx,yy,**kwargs):
            return neural(m,xx,weak_lifetime(yy,info,weight),**kwargs)
        try:
            previous.fit_neural=local
            return previous.fit(m,x,y,index,prior,stable)
        finally:previous.fit_neural=neural
    raise ValueError(route)


def fingerprint(x,y,n):
    from hashlib import blake2b
    ids=np.linspace(0,n-1,min(n,16),dtype=int)
    digest=blake2b(digest_size=12)
    digest.update(np.ascontiguousarray(x[ids],dtype='<f8').tobytes())
    digest.update(np.ascontiguousarray(y[ids],dtype='<f8').tobytes())
    return np.frombuffer(digest.digest(),dtype=np.uint8).copy()


def adapt_feedback(route,m,h,x,y,n):
    if 'carry' in route:return dict(h)
    if 'refit' in route:
        return previous._median_calibration(m,previous._calibrate_output(m,dict(h),x,y,stable=True),x,y)
    rng=np.random.default_rng(8804)
    old=rng.choice(n,min(n,4096),replace=False)
    new=np.sort(rng.choice(np.arange(n,len(y)),min(4096,len(y)-n),replace=False))
    ids=np.r_[old,new]; is_new=np.arange(len(ids))>=len(old)
    xx=x[ids]; target=y[ids]; pred=previous.predict(m,h,xx)
    _,hidden=previous._ordinal_hidden(m,h,xx)
    base=m.predict(xx).reshape(-1)
    raw=hidden@h['output']+h['intercept'][0]
    slope=((abs(raw)<65.)&(base+raw>0))*np.where(raw>0.,float(h.get('extension_fraction',1.)),1.)
    jac=np.column_stack((hidden,np.ones(len(hidden))))*slope[:,None]
    # Split new rows by device where cycle ordering permits it.
    segments=np.r_[0,np.cumsum(~np.isclose(np.diff(y[n:]),-1.))]
    devices=segments[new-n]
    if len(np.unique(devices))<3:return dict(h)
    test=np.zeros(len(ids),bool)
    test[:len(old)]=np.arange(len(old))%3==0
    test[len(old):]=(devices%3)==0
    if not np.any(test&is_new) or not np.any(~test&is_new):return dict(h)
    fit=~test;e=pred-target
    rate=.4 if 'aggr' in route else .18
    weight=np.where(is_new,rate/max(1,(is_new&fit).sum()),(1-rate)/max(1,(~is_new&fit).sum()))*fit
    weight=weight/np.sqrt(1+(e/90)**2)
    gram=jac.T@(jac*weight[:,None])+np.eye(jac.shape[1])*.18
    step=np.linalg.solve(gram,-jac.T@(weight*e))
    step/=max(1.,np.sqrt(np.mean((jac@step)**2))/3.)
    for alpha in (1.,.5,.25):
        cand=dict(h,output=h['output']+step[:-1]*alpha,intercept=h['intercept']+step[-1]*alpha)
        trial=previous.predict(m,cand,xx)-target
        archive=test&~is_new;fresh=test&is_new
        if np.mean(trial[fresh]**2)>=np.mean(e[fresh]**2):continue
        if np.mean(trial[archive]**2)>np.mean(e[archive]**2)*1.002:continue
        if all(np.sum(np.expm1(np.maximum(sign*trial[archive]/den,0.)))<=1.04*np.sum(np.expm1(np.maximum(sign*e[archive]/den,0.))) for sign,den in ((1.,10.),(-1.,13.))):
            return cand
    return dict(h)


def feedback(route,m,x,y,index,h,stable):
    n=int(h.get('initial_count',0)) if h else 0
    known=n>0 and n<=len(y) and np.array_equal(h['initial_key'],fingerprint(x,y,n))
    if known and n<len(y)<=1.12*n and 'w_sensor' in h:
        candidate=adapt_feedback(route,m,h,x,y,n)
    else:
        candidate=previous.fit(m,x,y,index,h,stable)
    if known:
        candidate['initial_count']=np.asarray(n)
        candidate['initial_key']=h['initial_key']
    elif previous.complete_trajectories(y):
        candidate['initial_count']=np.asarray(len(y))
        candidate['initial_key']=fingerprint(x,y,len(y))
    return candidate


def fit(route,m,x,y,index,previous_head=None,stable_release=False):
    if route.startswith('feedback'):return feedback(route,m,x,y,index,previous_head,stable_release)
    if route=='v9':return previous.fit(m,x,y,index,previous_head,stable_release)
    if route=='v5':return old.fit(m,x,y,index,previous_head,stable_release)
    if route=='frozen':return live.fit(m,x,y,index,previous_head,stable_release)
    info=trajectories(y)
    if route=='inherit5' and previous_head and bool(previous_head.get('early_start',False)):
        return simple(route,m,x,y,index,previous_head,stable_release,info)
    if route.startswith('table') and info is not None and (info[-1]>=.12 or previous_head and bool(previous_head.get('early_origin',False))):
        h=(old if 'plain' in route else previous).fit(m,x,y,index,previous_head,stable_release)
        return risk_table(m,h,x,y,info,route,STATIC)
    if route.startswith('magnitude') and info is not None and (info[-1]>=.12 or previous_head and bool(previous_head.get('early_origin',False))):
        h=(old if 'plain' in route else previous).fit(m,x,y,index,previous_head,stable_release)
        h=shrink_to_anchor(m,h,x,y,info,'source20' if 'low' in route else 'source35',STATIC)
        spread=max(12.,np.std(y))
        h['residual_range']=np.array([.28*spread,.8*spread])
        h['residual_down']=np.array('down' in route)
        return h
    if route.startswith('directed') and info is not None and (info[-1]>=.12 or previous_head and bool(previous_head.get('early_origin',False))):
        h=(old if 'plain' in route else previous).fit(m,x,y,index,previous_head,stable_release)
        return directed_head(m,h,x,y,info,route,STATIC)
    if route.startswith('source') and info is not None and (info[-1]>=.12 or previous_head and bool(previous_head.get('early_origin',False))):
        h=(old if 'plain' in route else previous).fit(m,x,y,index,previous_head,stable_release)
        return shrink_to_anchor(m,h,x,y,info,route,STATIC)
    if route.startswith('interval') and info is not None and (info[-1]>=.12 or previous_head and bool(previous_head.get('early_origin',False))):
        h=(old if 'plain' in route else previous).fit(m,x,y,index,previous_head,stable_release)
        return interval_head(m,h,x,y,info,route,STATIC)
    if route.startswith('clock') and info is not None and (info[-1]>=.12 or previous_head and bool(previous_head.get('early_origin',False))):
        h=(old if 'plain' in route else previous).fit(m,x,y,index,previous_head,stable_release)
        return anchored_head(m,h,x,y,info,route,STATIC)
    if route.startswith('panel') and info is not None and (info[-1]>=.12 or previous_head and bool(previous_head.get('early_origin',False))):
        h=(old if 'plain'in route else previous).fit(m,x,y,index,previous_head,stable_release)
        return phase_panel(m,h,x,y,info,route)
    if info is None or info[-1]<.12:return previous.fit(m,x,y,index,previous_head,stable_release)
    return early_fit(route,m,x,y,index,previous_head,stable_release,info)


def replay(route,mode,seed):
    if not 0<=seed<20:raise ValueError('Development only')
    import contest_submission as controller
    from copy import copy
    original=controller.continue_mlp
    def capture(key,ix,m,*args,**kw):
        global STATIC
        if ix==1:
            STATIC=copy(m)
            STATIC.params={k:v.copy() for k,v in m.params.items()}
        return original(key,ix,m,*args,**kw)
    controller.continue_mlp=capture
    entry.fit=lambda m,x,y,i,previous=None,stable_release=False:fit(route,m,x,y,i,previous,stable_release)
    if route.startswith('menu'):
        def choices(m,x,y,i,previous=None,stable_release=False):
            first='sourceplain25' if 'plain' in route else 'source25'
            h=fit(first,m,x,y,i,previous,stable_release)
            if 'anchor_mix' not in h:return {'engine':h}
            weights=(.25,.50,.70) if 'three' in route else (.25,.65) if 'wide' in route else (.30,.50)
            return {f'engine_{j}':dict(h,anchor_mix=np.asarray(a)) for j,a in enumerate(weights)}
        entry.fit_candidates=choices
    elif route=='frozen':
        def frozen_candidates(m,x,y,i,previous=None,stable_release=False):
            return live.fit_candidates(m,x,y,i,previous,stable_release,anchor=STATIC)
        entry.fit_candidates=frozen_candidates
    entry.predict=live.predict if route=='frozen' else predict
    entry.prepare_inference=live.prepare_inference if route=='frozen' else previous.prepare_inference
    benchmark.OUT=OUT/route
    benchmark.OUT.mkdir(exist_ok=True,parents=True)
    benchmark.run('C','v9',seed,mode,review='measured' if mode=='fresh' else 'controlled')


def endings(run):
    rows=run['rounds']
    return [r for i,r in enumerate(rows) if i+1==len(rows) or rows[i+1]['stage']!=r['stage']]


def statistics(run):
    rows=run['rounds'];ends=endings(run)
    return dict(floor=min(r['stage_gain'] for r in ends),mean=np.mean([r['stage_gain'] for r in ends]),
                negative=sum(r['stage_gain']<0 for r in ends),nasa=np.mean([r['nasa_mean'] for r in ends]),
                forget=run['forget'],delay=run['delay'],cpu=sum(r['cpu'] for r in rows))


def verification():
    """Check exact serving and matched legacy behavior on public whole-engine splits."""
    from statistics import median
    import os
    v9_lab=load("engine_v9_study_lab",V9/"engine_study.py")
    if hasattr(os,"sched_setaffinity"):
        os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    records={}
    reference_keys=[("official",.55,False),("official",.55,True),("official",.96,False),
                    ("official",1.,False),("DS01",1.,False),("DS02",1.,False)]
    for data,cut,stable in reference_keys:
        x,y,audit,age,units,_,anchor=v9_lab.evaluation_data(data)
        eligible=(~audit)&(age<=cut)
        xx,yy=x[eligible],y[eligible]
        sample=x[audit][np.linspace(0,audit.sum()-1,600,dtype=int)]
        stress=sample[:24].copy()
        stress[:,[-3,-1]]=np.rint(stress[:,[-3,-1]])+.5
        rows=np.r_[sample,stress]
        previous_head = old.fit(anchor,xx,yy,1) if stable else None
        begin=process_time()
        states=live.fit_candidates(anchor,xx,yy,2 if stable else 1,previous=previous_head,
                                  stable_release=stable,anchor=anchor)
        elapsed=process_time()-begin
        reference_prediction, reference_head = {}, {}
        if len(states)==2:
            plain=old.fit(anchor,xx,yy,2 if stable else 1,previous=previous_head,stable_release=stable)
            prior=previous.predict(anchor,plain,rows)
            static=anchor.predict(rows).reshape(-1)
            for name,head in states.items():
                reference_prediction[name]=static+float(head["anchor_mix"])*(prior-static)
            reference_head["V5"]=plain
        else:
            legacy=previous.fit(anchor,xx,yy,1)
            reference_prediction["engine"]=previous.predict(anchor,legacy,rows)
            reference_head["V9"]=legacy

        stats={}
        for name,head in {**states,**reference_head}.items():
            head_predictor=live.prepare_inference(anchor,head)
            full=live.predict(anchor,head,rows)
            streamed=np.asarray([head_predictor(row) for row in rows])
            np.testing.assert_allclose(streamed,full,atol=1.e-8,rtol=1.e-10)
            if name in reference_prediction:
                np.testing.assert_allclose(reference_prediction[name],full,atol=1.e-8,rtol=1.e-10)
            durations=[]
            for _ in range(7):
                started=process_time()
                for row in sample:
                    head_predictor(row)
                durations.append((process_time()-started)*1.e6/len(sample))
            test_error=live.predict(anchor,head,x[audit])-y[audit]
            stats[name]={"scalar_us":median(durations),"serving_error":float(np.max(abs(full-streamed))),
                         "rmse":float(np.sqrt(np.mean(test_error**2))),
                         "mae":float(np.mean(abs(test_error))),
                         "nasa":float(np.expm1(np.maximum(test_error/10.,-test_error/13.)).sum()),
                         "artifact_bytes":sum(np.asarray(value).nbytes for value in head.values())}
        if len(xx)>128:
            key=live._release_key(xx,yy,128)
            changed=xx[:128].copy()
            changed[1,0]+=1.
            assert not np.array_equal(key,live._release_key(changed,yy,128))
        records[f"{data}/{cut}/{stable}"]={"fit_s":elapsed,"train":int(eligible.sum()),
                                           "test":int(audit.sum()),"heads":stats}
    (OUT/"verification.json").write_text(json.dumps(records,indent=2))


def summarize():
    from statistics import mean
    objective=load("v10_objective_rules",HERE/"objective_rules.py")
    specifications={"fresh-priority":("fresh-measured",(0,2,7,11,17,19)),
                    "fresh-additional":("fresh-measured",(1,4,5,8,13,15,16,18)),
                    "feedback":("feedback",(0,5,13,16))}
    runs={}
    for name,(mode,seeds) in specifications.items():
        modes=("v5","v9","menuplainwide","frozen") if name=="fresh-priority" else (
            "v5","v9","feedbackaggr","frozen") if name=="feedback" else ("v5","v9","frozen")
        scores={}
        paired={}
        for route in modes:
            fields=[]
            for seed in seeds:
                file=OUT/route/f"{mode}-v9-C-{seed}.json"
                run=json.loads(file.read_text())
                trace=[(r["stage"],r["static"],r.get("train_ids"),r.get("selection_ids"),r.get("audit_ids"))
                       for r in run["rounds"]]
                same=paired.setdefault(seed,trace)
                assert trace==same
                stats=objective.replay_scores("C",run["rounds"])
                stages=stats["endpoints"]
                rows=run["rounds"]
                fields.append(dict(floor=stats["stage_floor"],mean=stats["stage_mean"],
                                   positive=float(stats["positive_floor"]),recovery=stats["recovery"],
                                   retention=stats["retention"],nasa=mean(rows[s["round"]-1]["nasa_mean"] for s in stages),
                                   cpu=sum(r["cpu"] for r in rows),
                                   peak_loss=run["forget"]))
            scores[route]={k:mean(d[k] for d in fields) for k in fields[0]}
        runs[name]={"seeds":seeds,"scores":scores}
    (OUT/"summary.json").write_text(json.dumps(runs,indent=2))


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    if sys.argv[1]=='replay':replay(sys.argv[2],sys.argv[3],int(sys.argv[4]))
    elif sys.argv[1]=='verify':verification()
    elif sys.argv[1]=='summary':summarize()
