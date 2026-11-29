"""Cross-device sensor calibration and stage-end experiments for the V10 bearing expert."""
import json
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
VERSIONS=HERE.parent
OUT=VERSIONS/"work/v10/bearing"
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(VERSIONS/"V9"))


def load(name,path):
    spec=spec_from_file_location(name,path)
    m=module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


v9=load("fixed_b9",VERSIONS/"V9/bearing.py")
v8=load("fixed_b8",VERSIONS/"V8/bearing.py")
old=load("b9_protocol",VERSIONS/"V9/bearing_study.py")
sys.path.insert(0,str(VERSIONS/"V9"))
bench=load("b9_replay",VERSIONS/"V9/benchmark.py")
ROUTES=["v8","v9","bin","balanced","support","pool","add","peak","safe","device","severity","arithmetic","stump","shift","life","scale","early"]


def sensor_features(m,h,x):
    names=[json.loads(path)[-1][1] for path in m.meta["paths"]]
    def cols(k):
        return np.asarray([i for i,v in enumerate(names) if v==k])
    fl=x[:,h["order_cols"]]; pa=cols("spectral_centroid");lo=x[:,cols("band1_energy_0_2k")];mi=x[:,cols("band2_energy_2k_6k")];hi=x[:,cols("band3_energy_6k_12k")]
    log=lambda a:np.log(np.maximum(a,1e-10))
    lo,mi,hi=log(lo),log(mi),log(hi)
    ords=v9.order_evidence(x,h["order_cols"])
    return np.column_stack([x,ords,lo[:,0]-lo[:,1],mi[:,0]-mi[:,1],hi[:,0]-hi[:,1],mi-lo,hi-lo,x[:,pa].mean(1),log(fl[:,0]+1.)-log(fl[:,1]+1.)])


def train_table(m,h,x,y,spec):
    mode,*args=spec.split("_");level=float(args[0]) if args else .85
    runs=old.ordered_runs(y)
    if not runs or "curve_bands" not in h:return h
    ids=np.linspace(0,len(y)-1,min(2300,len(y)),dtype=int)
    uid=np.full(len(y),-1)
    for k,s in enumerate(runs):uid[s]=k
    ids=ids[uid[ids]>=0];uid=uid[ids]
    early=np.mean([y[s.stop-1] <= max(1., .10*np.max(y[s])) for s in runs])<2/3.
    if early and mode!="early":return h
    if mode.startswith(("cert","warranted","stable","reliable","calibrated","alternate","adaptive","sensitivity","statistical","transport","relative","resonant","pooled","recenter")):
        lengths=np.array([np.max(y[s]) for s in runs]);ranks=np.argsort(lengths);logs=np.log1p(lengths[ranks])
        cuts=list(range(1,len(runs)-2))
        if not cuts:return h
        j=1+max(cuts,key=lambda k:logs[k+1]-logs[k]);peak=fast_posterior(h,x,"odds")
        mu=np.array([peak[s].mean() for s in runs]);effect=np.median(mu[ranks[j:]])-np.median(mu[ranks[:j]])
        var=np.median([np.var(peak[s]) for s in runs])
        if effect<=0. or effect**2<=var:return h
        conf=effect**2/(effect**2+var+1e-12)
        if mode=="statistical":amount=level
        else:amount=min(.6,level*conf)
        actual=sum(abs(y[s.stop-1])<=1e-8 and np.ptp(y[s])>0 for s in runs)>=max(3,int(np.ceil(2*len(runs)/3)))
        if actual:
            candidate=operating_calibration(m,h,x,y,runs,"odds",amount)
            if mode in ("transport","relative","resonant","pooled","recenter"):
                left=np.median(mu[ranks[:j]]);right=np.median(mu[ranks[j:]])
                strength=len(ranks[j:])/(len(ranks[j:])+(2. if mode=="relative" else 8. if mode=="pooled" else 4.))
                reliability=(1.-strength)*peak+strength*np.clip((peak-left)/max(right-left,.05),0.,1.)
                if mode=="resonant":reliability=np.sqrt(peak)*strength+(1.-strength)*peak
                if mode=="recenter":reliability=peak**(1.+strength)
                oldpred=v9.predict(m,h,x);debt=(1.-reliability)*np.minimum(0.,float(candidate["gate_target"])-oldpred)
                candidate.update(gate_transport=np.array([left,right,strength,1. if mode=="resonant" else 2. if mode=="recenter" else 0.]),gate_rescue=np.asarray(-np.mean(debt)/max(np.mean(reliability),.1)))
            return {**candidate,"gate_support":np.asarray(1)}
        if mode in ("alternate","stable"):
            return {**operating_calibration(m,h,x,y,runs,"regime",.85),"gate_support":np.array(1)}
        if mode=="sensitivity":return h
        return selective(m,h,x,y,runs,"reserve",.85)
    if mode in ("histlife","clock","vital","thermal","rise","damage","remain","timeaware","increment","fraction","localage","healthy","span","healthspan","direct","physical","hazard","survive","pchip"):
        return health_age(m,h,x,y,runs,mode,level)
    if mode in ("verified","warrant","cycle","safeodds","sourcegate","guardodds","qualified","paired","hardcap","held","hybrid","fleet","stability","tame"):
        ready=sum(abs(y[s.stop-1])<=1e-8 and np.ptp(y[s])>0 for s in runs)>=max(3,int(np.ceil(2*len(runs)/3)))
        if mode in ("safeodds","guardodds") or ready:
            if mode=="stability" and not ready:return h
            modelname="odds" if mode not in ("paired","tame") else "regime"
            candidate=operating_calibration(m,h,x,y,runs,modelname,level)
            return {**candidate,"gate_support":np.asarray(1)}
        if mode in ("held","stability"):return h
        if mode in ("warrant","fleet","qualified"):
            return selective(m,h,x,y,runs,"reserve",.85)
        if mode in ("verified","hybrid","hardcap"):
            return {**operating_calibration(m,h,x,y,runs,"regime",.85),"gate_support":np.array(1)}
        return selective(m,h,x,y,runs,"reserve",.50)
    if mode.startswith("mix") or mode in ("shapeprior","phaseprior","shapeanchor","stageanchor"):
        first="balanced_0.4" if "peak" not in mode else "peak_0.65"
        head=train_table(m,h,x,y,first)
        cond="reserve" if mode in ("mixreserve","mixpeakreserve") else "baserisk" if mode=="mixbase" else "concord" if mode=="mixlow" else "native" if mode=="shapeprior" else "coarsebase" if mode in ("shapeanchor","stageanchor") else "odds" if mode in ("mixodds","mixpeakodds") else "cohort" if mode=="mixcohort" else "steady"
        if cond in ("reserve","concord","baserisk","native","coarsebase"):
            head=selective(m,head,x,y,runs,cond,level)
        else:head=operating_calibration(m,head,x,y,runs,cond,level)
        return {**head,"joint_fields":np.asarray(1)}
    if mode.startswith("static"):
        return static_fit(m,h,x,y,runs,mode,level)
    if mode in ["oddband","protect","concord","posterior","baserisk","anchor","foot","bound","joint","sketch","prior","priorescue","bias","learned","witness","truncate","native","reserve","minimax","coarsebase","cautious","tailbase","weighted","veto"]:
        return selective(m,h,x,y,runs,mode,level)
    if mode in ("regime","steady","odds","soft","safety","keep","lifetime","project","asym","valley","median","shrunk","partial","credit","bounded","ramp","cohort","likelihood","center","phys","late","logit"):
        return operating_calibration(m,h,x,y,runs,mode,level)
    feat=sensor_features(m,h,x[ids]); old_pred=v9.predict(m,h,x[ids]); err=y[ids]-old_pred
    ng=len(runs); size=np.bincount(uid,minlength=ng);n=len(ids)
    unit_weights=(np.maximum(size,1.)**(.8 if mode=="pool" else 0. if mode in ("balanced","device","add") else .4))
    w=unit_weights[uid]/size[uid];w/=w.mean()
    nbin=4 if mode=="stump" else 9 if mode in ("peak","add") else 6
    if mode=="peak":columns=list(h["order_cols"])+list(range(x.shape[1],feat.shape[1]))
    elif mode=="severity":columns=[j for j in range(feat.shape[1]) if j not in h["order_cols"]]
    else:columns=list(range(feat.shape[1]))
    bins={};edges={}
    for j in columns:
        cuts=np.unique(np.quantile(feat[:,j],np.linspace(0.,1.,nbin+1)[1:-1]))
        if len(cuts)>0:
            edges[j]=cuts;bins[j]=np.searchsorted(cuts,feat[:,j])
    depth=5 if mode in ("add","arithmetic") else 1 if mode=="shift" else 3
    if mode=="life": err=y[ids]-np.mean(y[ids])
    scale=max(np.median(abs(y[ids]-old_pred)),1.)
    fit=np.zeros(n);oof=np.zeros(n)
    chosen=[]
    for step in range(depth):
        best=None
        for j,b in bins.items():
            nb=len(edges[j])+1; loc=b+nb*uid
            counts=np.bincount(loc,weights=w,minlength=ng*nb).reshape(ng,nb)
            sums=np.bincount(loc,weights=w*(err-fit),minlength=ng*nb).reshape(ng,nb)
            total=counts.sum(0); sums_all=sums.sum(0)
            ridge=(n/nb)*(.3 if mode in ("support","safe") else .12)
            loo=(sums_all[b]-sums[uid,b])/(total[b]-counts[uid,b]+ridge)
            estimate=sums_all/(total+ridge)
            if mode in ("support","device"):
                support=(counts>0).sum(0);estimate*=np.minimum(1.,(support-1)/3)
            if mode=="scale":
                estimate=np.clip(estimate,-.75*scale,.75*scale)
            gain=2*(err-oof)*loo-.45*loo**2
            ug=np.bincount(uid,weights=gain,minlength=ng)/np.maximum(size,1)
            reward=np.average(ug,weights=unit_weights)
            if mode in ("safe","device"):reward=.65*reward+.35*np.quantile(ug,.2)
            if best is None or reward>best[0]:best=(reward,j,estimate,loo)
        if best is None or best[0]<=0:break
        _,j,bias,loo=best
        eta=.35 if depth>1 else .65
        fit+=eta*bias[bins[j]];oof+=eta*loo
        chosen.append((j,edges[j],eta*bias))
    if not chosen:return h
    if mode=="life":chosen=[]
    if not chosen:return h
    return {**h,"table_features":np.asarray([a for a,_,_ in chosen],dtype=int),"table_edges":np.stack([np.pad(e,(0,nbin-1-len(e)),constant_values=np.inf) for _,e,_ in chosen]),"table_means":np.stack([np.pad(mu,(0,nbin-len(mu)),mode="edge") for _,_,mu in chosen]),"table_bound":np.array(1.6*scale),"table_strength":np.array(level)}


def fast_posterior(h,x,mode):
    evidence=v9.order_evidence(x,h["order_cols"])
    if mode in ("odds","valley","credit","cohort","late"):return evidence[:,2]
    if mode in ("safety","median","bounded"):return np.maximum(0,evidence[:,2]-np.maximum(evidence[:,0],evidence[:,1]))
    soft=np.exp(7.*(evidence-evidence.max(1)[:,None]));soft/=soft.sum(1)[:,None]
    return soft[:,2]


def operating_calibration(m,h,x,y,runs,mode,level):
    lifetimes=np.array([np.max(y[s]) for s in runs])
    if np.ptp(lifetimes)<1.:return h
    # The partition is learned from released trajectories and only used during source fitting.
    ranks=np.argsort(lifetimes)
    lo=np.log1p(lifetimes[ranks]); gap=np.diff(lo)
    allowed=[j for j in range(1,len(runs)-2)]
    if not allowed:return h
    split=1+max(allowed,key=lambda j:gap[j])
    short=[runs[i] for i in ranks[:split]];long=[runs[i] for i in ranks[split:]]
    signal=fast_posterior(h,x,mode);old_pred=v9.predict(m,h,x)
    if mode in ("logit","likelihood","cohort"):
        u=np.linspace(0.,1.,10);bins=np.searchsorted(u[1:-1],signal)
        hist=[]
        for group in (short,long):
            means=np.mean([(np.bincount(bins[s],minlength=9)+2.)/(s.stop-s.start+18.) for s in group],axis=0);hist.append(means)
        post=hist[1]/(hist[0]+hist[1])
        gate=post[bins]
    else:
        u=np.array([]);post=np.array([])
        gate=signal
    if mode in ("credit","phys","keep","late"):
        gate=gate**2
    if mode=="shrunk":gate=np.sqrt(gate)
    target=np.median([np.mean(y[s]) for s in short]);width=np.median([np.mean(y[s]) for s in long])-target
    if mode in ("median","steady"):target=np.median([np.median(y[s]) for s in short])
    if mode in ("partial","ramp","center"):target=np.quantile([np.mean(y[s]) for s in short],.75)
    debt=(1.-gate)*np.minimum(0.,target-old_pred)
    rescue=-np.mean(debt)/max(np.mean(gate),.1)
    if mode in ("soft","keep","safety","bounded"):rescue=0.
    if mode in ("partial","late","shrunk"):rescue*=.5
    if mode=="asym":rescue*=1.5
    bound=max(1.,np.median(abs(y-old_pred)))
    if mode in ("ramp","regime","phys","odds","credit","logit","cohort","center","lifetime","project","likelihood","valley"):
        bound=max(bound,.5*width)
    return {**h,"gate_name":np.asarray(mode),"gate_target":np.asarray(target),"gate_rescue":np.asarray(rescue),"gate_bound":np.asarray(bound),"gate_strength":np.asarray(level),"gate_edges":u,"gate_post":post}


def selective(m,h,x,y,runs,mode,level):
    lengths=np.array([np.max(y[s]) for s in runs]);ranks=np.argsort(lengths);loglen=np.log1p(lengths[ranks])
    splits=list(range(1,len(runs)-2))
    if not splits:return h
    cut=1+max(splits,key=lambda j:loglen[j+1]-loglen[j])
    short=[runs[j] for j in ranks[:cut]];long=[runs[j] for j in ranks[cut:]]
    target=np.median([np.median(y[s]) for s in short])
    predicted=v9.predict(m,h,x);base=m.predict(x)
    power=fast_posterior(h,x,"regime");lo=0.;hi=1/3
    if mode in ("learned","witness","veto"):
        lo=np.median([np.quantile(power[s],.25) for s in short]);hi=max(lo+.08,np.median([np.median(power[s]) for s in long]))
    if mode in ("concord","minimax","weighted"):hi=.5
    if mode=="truncate":hi=.25
    if mode in ("oddband","cautious","tailbase"):lo=hi*.5
    severity=np.clip((hi-power)/max(.001,hi-lo),0.,1.)
    if mode=="posterior":severity=severity**2
    anchor=np.minimum(0.,base-predicted) if mode in ("anchor","baserisk","coarsebase","tailbase","veto") else np.minimum(0.,target-predicted)
    if mode=="joint":anchor=.5*(np.minimum(0.,base-predicted)+anchor)
    bound=max(1.,np.median(abs(y-predicted)))
    if mode in ("foot","protect","coarsebase","cautious","exposure"):bound*=.65
    rescue=(-np.mean(severity*anchor)/max(np.mean(np.maximum(0.,power-1/3)),.1)) if mode in ("raking","dual","reserve","priorescue") else 0.
    gain=1.
    if mode in ("witness","veto","baserisk","minimax","weighted"):
        d=severity*anchor; fitted=[np.mean(d[s]*(y[s]-predicted[s]))/(np.mean(d[s]**2)+.08*bound**2) for s in runs]
        gain=np.clip(np.quantile(fitted,.40 if mode=="minimax" else .60),0.,1.5)
    result={**h,"select_mode":np.asarray(mode),"select_parameters":np.array([target,lo,hi,bound,gain*level,rescue])}
    if mode in ("sketch","prior","priorescue","bias","native"):
        ids=np.linspace(0,len(x)-1,min(1800,len(x)),dtype=int); xx=x[ids]
        d=np.clip(severity*anchor+rescue*np.maximum(0.,power-1/3),-bound,bound)[ids]
        if mode=="sketch":
            field=v9._design(xx,h);g=field.T@field;g.flat[::len(g)+1]+=.02*len(xx)
            return {**h,"coef":h["coef"]+level*np.linalg.solve(g,field.T@d)}
        param=[]
        for k in range(3):
            sh=h["order_means"].copy();sh[k]+=3.;param.append((v9.predict(m,{**h,"order_means":sh},xx)-predicted[ids])/3.)
        if mode in ("bias","native"):
            sh=h["coef"].copy();sh[0]+=3.;param.append((v9.predict(m,{**h,"coef":sh},xx)-predicted[ids])/3.)
        jd=np.stack(param,axis=1);gram=jd.T@jd+.005*len(xx)*np.eye(jd.shape[1]);delta=np.linalg.solve(gram,jd.T@d)
        if mode=="native":
            mu=jd.mean(0);c=np.linalg.solve(gram,mu);delta-=c*(mu@delta)/max(mu@c,1e-8)
        head={**h,"order_means":np.maximum(0.,h["order_means"]+level*delta[:3])}
        if len(delta)>3:
            sh=h["coef"].copy();sh[0]+=level*delta[3];head["coef"]=sh
        return head
    return result


REFERENCE=None


def observe_reference():
    """Expose just the immutable starting checkpoint to the research-only candidate."""
    import copy
    import contest_submission as cs
    original=cs.train
    if getattr(original,"tracks_reference",False):return
    def train(round_data):
        global REFERENCE
        m=cs.Model.load(round_data.parent.path("checkpoint.npz"))
        if "reference.npz" in round_data.parent.declared_paths():
            with np.load(round_data.parent.path("reference.npz"),allow_pickle=False) as weights:
                m.params={key:weights[key] for key in m.params}
        REFERENCE=m
        try:return original(round_data)
        finally:REFERENCE=None
    train.tracks_reference=True;cs.train=train


def static_fit(m,h,x,y,runs,mode,level):
    ref=m if REFERENCE is None else REFERENCE
    h={**h,"start_mean":ref.mean,"start_scale":ref.scale,"start_multiplier":np.asarray(ref.meta["target_scale"]),"start_center":np.asarray(ref.meta["target_mean"])}
    h.update({"start_"+k:v for k,v in ref.params.items()})
    r=ref.predict(x);prior=v9.predict(m,h,x);p=fast_posterior(h,x,"regime")
    lengths=np.array([y[s].max() for s in runs]);short=[s for i,s in enumerate(runs) if lengths[i]<=np.median(lengths)]
    high=.5 if mode in ("staticwide","staticdirect","staticbrake","staticpoint") else 1/3
    if mode in ("staticlocal","staticbias","staticassess"):high=max(.2,np.mean([np.quantile(p[s],.75) for s in short]))
    low=0. if mode not in ("statichard","staticpoint","staticbrake") else high*.75
    gate=np.clip((high-p)/max(high-low,1e-8),0.,1.)
    stats=[np.sum(gate[s]*(y[s]-r[s]))/max(gate[s].sum(),1.) for s in short]
    bias=np.median(stats) if mode in ("staticlocal","staticbias","staticpoint","staticbrake") else 0.
    if mode=="staticbrake":bias*=.35
    if mode=="staticcenter":bias=np.median(abs(y-prior))*.4
    change=gate*(r+bias-prior)
    reliability=np.array([np.mean(change[s]*(y[s]-prior[s]))/(np.mean(change[s]**2)+1.) for s in runs])
    strength=max(0.,min(1.,np.median(reliability))) if mode in ("staticassess","statictrust") else 1.
    return {**h,"static_trial":np.array([low,high,bias,strength*level]),"static_lower":np.asarray(mode in ("staticmin","staticbrake"))}


def health_axis(m,h,x,mode):
    if mode in ("clock","localage","thermal","increment","pchip"):return v9.predict(m,h,x)
    if mode in ("remain","fraction","rise","direct"):return m.predict(x)
    if mode=="hazard":return -x[:,h["rms_columns"]].max(1)
    key=h["curve_bands"][:2] if mode in ("damage","span","physical","survive") else h["curve_bands"][2:]
    return -np.log(np.maximum(x[:,key],1e-10)).mean(1)


def health_age(m,h,x,y,runs,mode,level):
    lengths=np.array([y[s].max() for s in runs]);rank=np.argsort(lengths);z=np.log1p(lengths[rank])
    if len(runs)<4:return h
    cut=1+max(range(1,len(runs)-2),key=lambda j:z[j+1]-z[j])
    short=[runs[i] for i in rank[:cut]];long=[runs[i] for i in rank[cut:]]
    axis=health_axis(m,h,x,mode);pred=v9.predict(m,h,x);power=fast_posterior(h,x,"odds" if mode in ("rise","vital","thermal","damage","hazard","survive","pchip") else "regime")
    if mode in ("physical","survive","pchip"):power=np.clip((power-.1)/.6,0,1)
    qs=np.linspace(0,1.,7);knots=np.quantile(axis,qs)
    age=[];curves=[]
    for cohort in (short,long):
        target=np.median([y[s].max() for s in cohort])
        profile=np.zeros(7);rr=[]
        for sl in cohort:
            order=np.argsort(axis[sl]);fraction=y[sl]/max(y[sl].max(),1.)
            segments=[g for g in np.array_split(order,7) if len(g)]
            reps=np.asarray([np.median(axis[sl][g]) for g in segments])
            local=np.asarray([np.median(fraction[g]) for g in segments])
            rr.append(np.interp(knots,reps,local))
        profile=np.mean(rr,axis=0);profile=np.maximum.accumulate(profile) if mode not in ("histlife","thermal") else profile
        curves.append(target*profile)
    S,L=[np.interp(axis,knots,values) for values in curves]
    low=(1.-power)*np.minimum(0.,S-pred)
    if mode in ("histlife","clock","vital","thermal","remain","fraction"):
        high=power*np.maximum(0.,L-pred);rescue=1.
    else:
        high=power*np.maximum(.05,np.interp(axis,knots,np.linspace(.05,1.,7)))
        rescue=-np.mean(low)/max(np.mean(high),.01)
    budget=np.median(abs(y-pred))*(1. if mode not in ("survive","physical","pchip") else 2.)
    return {**h,"age_mode":np.asarray(mode),"age_knots":knots,"age_curves":np.stack(curves),"age_scale":np.array([rescue,budget,level])}


def apply_table(m,h,x):
    before=v9.predict(m,h,x)
    if "joint_fields" in h and "table_features" in h:
        selected=sensor_features(m,h,x)[:,h["table_features"]]
        correction=sum(t[np.searchsorted(e,values)] for e,t,values in zip(h["table_edges"],h["table_means"],selected.T))
        if "energy_columns" in h:
            v=x[:,h["energy_columns"]];lo,hi=h["energy_bounds"];correction[np.sum((v<lo)|(v>hi),axis=1)>=2]=0.
        before=np.maximum(0.,before+h["table_strength"]*np.clip(correction,-h["table_bound"],h["table_bound"]))
    if "age_mode" in h:
        mode=str(h["age_mode"]);axis=health_axis(m,h,x,mode)
        power=fast_posterior(h,x,"odds" if mode in ("rise","vital","thermal","damage","hazard","survive","pchip") else "regime")
        if mode in ("physical","survive","pchip"):power=np.clip((power-.1)/.6,0,1)
        S,L=[np.interp(axis,h["age_knots"],values) for values in h["age_curves"]];rescue,budget,level=h["age_scale"]
        low=(1-power)*np.minimum(0.,S-before)
        high=power*(np.maximum(0,L-before) if mode in ("histlife","clock","vital","thermal","remain","fraction") else rescue*np.maximum(.05,np.interp(axis,h["age_knots"],np.linspace(.05,1.,7))))
        change=level*np.clip(low+high,-budget,budget)
        if "energy_columns" in h:
            v=x[:,h["energy_columns"]];lo,hi=h["energy_bounds"];change[np.sum((v<lo)|(v>hi),axis=1)>=2]=0.
        return np.maximum(0.,before+change)
    if "static_trial" in h:
        low,high,bias,level=h["static_trial"];p=fast_posterior(h,x,"regime")
        gate=level*np.clip((high-p)/max(high-low,1e-8),0.,1.)
        zz=np.clip((x-h["start_mean"])/h["start_scale"],-10,10)
        reference=np.maximum(0.,(np.tanh(zz@h["start_w1"]+h["start_b1"])@h["start_w2"]+h["start_b2"]).reshape(-1)*h["start_multiplier"]+h["start_center"])
        delta=np.maximum(0.,reference+bias)-before
        if bool(h["static_lower"]): delta=np.minimum(0.,delta)
        if "energy_columns" in h:
            values=x[:,h["energy_columns"]];l,u=h["energy_bounds"];gate[np.sum((values<l)|(values>u),axis=1)>=2]=0.
        return np.maximum(0.,before+gate*delta)
    if "select_mode" in h:
        mode=str(h["select_mode"]);target,low,high,bound,level,rescue=h["select_parameters"]
        power=fast_posterior(h,x,"regime");gate=np.clip((high-power)/max(.001,high-low),0,1)
        if mode=="posterior":gate*=gate
        change=np.minimum(0.,target-before)
        if mode in ("anchor","baserisk","coarsebase","tailbase","veto"):change=np.minimum(0.,m.predict(x)-before)
        if mode=="joint":change=.5*(change+np.minimum(0.,m.predict(x)-before))
        shift=level*np.clip(gate*change+rescue*np.maximum(0.,power-1/3),-bound,bound)
        if "energy_columns" in h:
            v=x[:,h["energy_columns"]];lo,hi=h["energy_bounds"];shift[np.sum((v<lo)|(v>hi),axis=1)>=2]=0.
        return np.maximum(0.,before+shift)
    if "gate_name" in h:
        mode=str(h["gate_name"]);gate=fast_posterior(h,x,mode)
        if len(h["gate_post"]):gate=h["gate_post"][np.searchsorted(h["gate_edges"][1:-1],gate)]
        if "gate_transport" in h:
            left,right,amount,method=h["gate_transport"]
            if method==1.:gate=(1.-amount)*gate+amount*np.sqrt(gate)
            elif method==2.:gate=gate**(1.+amount)
            else:gate=(1.-amount)*gate+amount*np.clip((gate-left)/max(right-left,.05),0.,1.)
        if mode in ("credit","phys","keep","late"):gate=gate**2
        if mode=="shrunk":gate=np.sqrt(gate)
        debt=(1.-gate)*np.minimum(0.,float(h["gate_target"])-before)
        change=debt+float(h["gate_rescue"])*gate
        if ("joint_fields" in h or "gate_support" in h) and "energy_columns" in h:
            v=x[:,h["energy_columns"]];lo,hi=h["energy_bounds"];change[np.sum((v<lo)|(v>hi),axis=1)>=2]=0.
        return np.maximum(0.,before+float(h["gate_strength"])*np.clip(change,-h["gate_bound"],h["gate_bound"]))
    if "joint_fields" in h or "table_features" not in h:return before
    selected=sensor_features(m,h,x)[:,h["table_features"]]
    changes=sum(t[np.searchsorted(e,values)] for e,t,values in zip(h["table_edges"],h["table_means"],selected.T))
    return np.maximum(0.,before+h["table_strength"]*np.clip(changes,-h["table_bound"],h["table_bound"]))


def expert(route):
    if route in ("v9","v8","v5"):return {"v9":v9,"v8":v8,"v5":old.v5}[route]
    if route in ("production","production-conditional"):
        installed=load("production_b10",HERE/"bearing.py")
        if route=="production-conditional":
            original_fit=installed.fit
            def conditional(m,x,y,index):
                champion=original_fit(m,x,y,index)
                calibration=installed._fit_cohort_calibration(m,champion,x,y)
                return champion if calibration is None else calibration
            installed.fit=conditional
            del installed.fit_candidates
        return installed
    base=load("candidate_b10",VERSIONS/"V9/bearing.py")
    def fit(m,x,y,index):
        h=v9.fit(m,x,y,index)
        return train_table(m,h,x,y,route)
    base.fit=fit;base.predict=apply_table
    if "+" in route:
        def candidates(m,x,y,index):
            h=v9.fit(m,x,y,index);out={}
            for i,name in enumerate(route.split("+")):
                fitted=h if name=="v9" else train_table(m,h,x,y,name)
                if i==0 or fitted is not h:out[("bearing","conditional","adaptive")[i]] = fitted
            return out
        base.fit_candidates=candidates
    return base


def folds(routes):
    from industrial import Model
    import contest_submission as cs
    src=old.data; model=Model.load(src.loader.DATA/"checkpoint.npz")
    result={}
    def assess(key,m,x,y,z,t,grp):
        h=v9.fit(m,x,y,1);d={};result[key]=d
        for r in routes:
            ex=expert(r)
            a=h if r=="v9" else ex.fit(m,x,y,1) if r in ("v8","v5","production","production-conditional") else train_table(m,h,x,y,r)
            d[r]=old.control.metrics(ex.predict(m,a,z),t,grp)
    for dataset,(x,y,g) in [("XJTU",src.loader.load("train",model)),("FEMTO",src.external(model))]:
        for unit in np.unique(g):
            tr=g!=unit;m=Model("regression",model.meta["paths"],[],x[tr],y[tr],hidden=24);m.fit(x[tr],y[tr],15);cs.continue_mlp("B",1,m,x[tr],y[tr],"half")
            assess(dataset+"/"+str(unit),m,x[tr],y[tr],x[~tr],y[~tr],g[~tr])
    x,y,_=src.loader.load("train",model); z,t,g=src.loader.load("validation",model);cs.continue_mlp("B",1,model,x,y,"half")
    assess("public",model,x,y,z,t,g)
    ext=load("kaist_src",VERSIONS/"V4/bearing_v4_study.py");ext.OUT=OUT;z,t=ext.kaist_samples(model,src)
    assess("KAIST",model,x,y,z,t,np.zeros(len(t)))
    (OUT/("folds-"+"-".join(routes)+".json")).write_text(json.dumps(result,indent=2))
    for r in routes:
        print(r,*[round(np.mean([v[r]["rmse"] for key,v in result.items() if key.startswith(d+"/")]),3) for d in ["XJTU","FEMTO"]],round(result["KAIST"][r]["rmse"],2),round(result["public"][r]["rmse"],2),flush=True)


def opening(routes):
    observe_reference()
    import contest_submission as cs
    svc=load("service7",VERSIONS/"V7/serving_study.py");svc.WORK=OUT;svc.ASSETS=OUT/"artifacts"
    fixed=cs.Model.load(bench.WORK/"B"/"checkpoint.npz");valid=svc.rows("B","validation")
    z,t,_=cs.projection(valid,fixed,"B");grp=np.array([r["meta"]["bearing"] for r in valid]);result={}
    for r in routes:
        sys.modules["bearing"]=expert(r);svc.make_artifact("B",r)
        dst=svc.ASSETS/r/"B";m,h,_=cs.artifact(dst);pr=cs.values("B",m,h,z)[:,0]
        obj=old.control.metrics(pr,t,grp);obj["device"]={g:old.control.metrics(pr[grp==g],t[grp==g],grp[grp==g]) for g in np.unique(grp)}
        obj["choice"]=json.loads((dst/"record.json").read_text());obj["offset"]=float(h.get("life_offset",0.))
        result[r]=obj;print(r,round(obj["rmse"],2),[round(a["rmse"],1) for a in obj["device"].values()],obj["choice"],flush=True)
    (OUT/("opening-"+"-".join(routes)+".json")).write_text(json.dumps(result,indent=2))


def replay(route,mode,seed):
    if seed not in range(20):raise ValueError("development only")
    observe_reference()
    sys.modules["bearing"]=expert(route);bench.OUT=OUT/route;bench.OUT.mkdir(exist_ok=True)
    bench.run("B","v9",seed,mode)



def verification():
    """Check deployed and historical heads on public and support-boundary samples."""
    import time
    from industrial import Model
    import contest_submission as harness
    model=Model.load(bench.WORK/"B/checkpoint.npz")
    x,y,_=old.data.loader.load("train",model)
    z,_,_=old.data.loader.load("validation",model)
    harness.continue_mlp("B",1,model,x,y,"half")
    runtime=expert("production")
    cases={}
    for name,features,labels in (
        ("complete",x,y),
        ("censored",x,y+.05),
        ("unordered",x[::-1],y[::-1]),
    ):
        legacy=v9.fit(model,features,labels,1)
        research=train_table(model,legacy,features,labels,"cert_0.667")
        actual=runtime.fit_candidates(model,features,labels,1)
        assert set(actual)==({"bearing","conditional"} if research is not legacy else {"bearing"})
        test=z[np.linspace(0,len(z)-1,256,dtype=int)]
        if "energy_columns" in legacy:
            boundary=test.copy()
            columns=legacy["energy_columns"]
            boundary[::2,columns[0]] = legacy["energy_bounds"][0,0]
            boundary[::2,columns[1]] = legacy["energy_bounds"][1,1]
            boundary[1::2,columns[:2]] *= 1.e9
            test=np.vstack((test,boundary))
        expected={"bearing":v9.predict(model,legacy,test)}
        if research is not legacy:
            expected["conditional"]=apply_table(model,research,test)
        row={}
        for family,head in actual.items():
            batch=runtime.predict(model,head,test)
            predictor=runtime.prepare_inference(model,head)
            scalar=np.asarray([predictor(row) for row in test])
            np.testing.assert_allclose(batch,expected[family],atol=2.e-10,rtol=1.e-12)
            np.testing.assert_allclose(scalar,batch,atol=2.e-10,rtol=1.e-12)
            row[family]={
                "research_batch_max_abs_error":float(np.max(abs(batch-expected[family]))),
                "scalar_batch_max_abs_error":float(np.max(abs(scalar-batch))),
                "state_bytes":sum(arr.nbytes for arr in head.values() if isinstance(arr,np.ndarray))
            }
        cases[name]=row

    test=z[np.linspace(0,len(z)-1,384,dtype=int)]
    for version in ("v5","v8","v9"):
        prior=expert(version)
        artifact=OUT/"artifacts"/version/"B"
        if artifact.exists():
            m,head,_=harness.artifact(artifact)
        else:
            m,head=model,prior.fit(model,x,y,1)
        expected=prior.predict(m,head,test)
        fn=runtime.prepare_inference(m,head)
        scalar=np.array([fn(row) for row in test])
        np.testing.assert_allclose(scalar,expected,atol=2.e-10,rtol=1.e-12)
        cases[version+"_legacy"]={"scalar_batch_max_abs_error":float(np.max(abs(scalar-expected)))}

    heads=runtime.fit_candidates(model,x,y,1)
    predict={key:runtime.prepare_inference(model,head) for key,head in heads.items()}
    speeds={key:[] for key in predict}
    fits={"v9":[],"v10":[]}
    for i in range(9):
        ordered=list(predict)
        if i%2:ordered.reverse()
        for key in ordered:
            start=time.process_time()
            for row in test:predict[key](row)
            speeds[key].append((time.process_time()-start)*1.e6/len(test))
        for key,fn in (("v9",v9.fit),("v10",runtime.fit_candidates))[::(-1 if i%2 else 1)]:
            start=time.process_time()
            fn(model,x,y,1)
            fits[key].append((time.process_time()-start)*1.e3)
    result=dict(parity=cases,us_per_sample={k:float(np.median(t))for k,t in speeds.items()},
                ms_per_training_release={k:float(np.median(t))for k,t in fits.items()})
    (OUT/"production_checks.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    if sys.argv[1]=="folds":folds(sys.argv[2:] or ROUTES)
    elif sys.argv[1]=="opening":opening(sys.argv[2:] or ROUTES)
    elif sys.argv[1]=="verify":verification()
    else:replay(sys.argv[2],sys.argv[3],int(sys.argv[4]))
