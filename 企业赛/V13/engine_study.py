"""V13 controlled engine studies: full planning, complete initial train, and sparse stress."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from types import ModuleType

import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"V12"
OUT=HERE.parent/"work/v13/engine"
ROUTES=("v12","proximal","moderate","readout","distilled","projected","locked","locked-moderate","locked-projected","open","locked-open")
MODES=("released","feedback","transfer","fresh")
SEEDS=(0,5,13,503)
GATED_HELPER="\nENGINE_USES_PARENT = True\n\ndef proximal_readout(model, head, x, y, parent_predict, beta=.25, radius=2., ridge=.08):\n    \"\"\"Fit a bounded teacher-anchored readout on released training trajectories.\"\"\"\n    if parent_predict is None or \"w_sensor\" not in head or _trajectory_tail(y) is None:\n        return None\n    units=np.r_[0,np.cumsum(~np.isclose(np.diff(y),-1.,atol=1.e-6))]\n    if len(np.unique(units))<12:\n        return None\n    chosen=np.sort(np.random.default_rng(3013).choice(len(y),min(12288,len(y)),replace=False))\n    rows,labels=x[chosen],y[chosen]\n    teacher=np.asarray(parent_predict(rows)).reshape(-1)\n    before=predict(model,head,rows)\n    group,hidden=_ordinal_hidden(model,head,rows)\n    upper=predict(model,dict(head,intercept=head[\"intercept\"]+.25),rows)\n    lower=predict(model,dict(head,intercept=head[\"intercept\"]-.25),rows)\n    derivative=np.clip((upper-lower)/.5,0.,2.)\n    design=np.column_stack((hidden,np.ones(len(hidden))))*derivative[:,None]\n    held=(units[chosen]*2654435761)%5==1\n    fit=~held\n    if min(held.sum(),fit.sum())<256:\n        return None\n    target=teacher+beta*np.clip(labels-teacher,-40.,40.)\n    weight=1./np.sqrt(1.+((teacher-labels)/90.)**2)\n    weight*=fit\n    weight/=weight.sum()\n    gram=design.T@(design*weight[:,None])+ridge*np.eye(design.shape[1])\n    update=np.linalg.solve(gram,design.T@(weight*(target-before)))\n    movement=design@update\n    update/=max(1.,np.sqrt(np.mean(movement[fit]**2))/radius)\n    error=teacher-labels\n    def risks(values):\n        e=values-labels\n        mse=float(np.mean(e[held]**2))\n        signed=np.asarray([np.expm1(np.minimum(50.,np.maximum(sign*e[held]/scale,0.))).mean()\n                           for sign,scale in ((1.,10.),(-1.,13.))])\n        return e,mse,signed\n    _,old_mse,old_cost=risks(teacher)\n    best=None\n    best_gain=0.\n    for fraction in (1.,.5,.25,.1,.05):\n        candidate=dict(head,output=head[\"output\"]+fraction*update[:-1],\n                       intercept=head[\"intercept\"]+fraction*update[-1:])\n        e,mse,cost=risks(predict(model,candidate,rows))\n        if mse>old_mse*1.001 or np.any(cost>1.02*np.maximum(old_cost,1.e-8)):\n            continue\n        if any(np.mean(e[held&(group==g)]**2)>1.01*np.mean(error[held&(group==g)]**2)\n               for g in np.unique(group)if np.sum(held&(group==g))>=64):\n            continue\n        gain=(old_mse-mse)/max(1.,old_mse)+.025*np.log((1.+old_cost.sum())/(1.+cost.sum()))\n        if gain>best_gain+1.e-5:\n            best,best_gain=candidate,gain\n    return best\n\n_original_candidates = fit_candidates\n\ndef fit_candidates(model,x,y,index,previous=None,stable_release=False,anchor=None,training=None,\n                   parent_model=None,parent_predict=None):\n    choices=_original_candidates(model,x,y,index,previous,stable_release,anchor,training)\n    if previous and \"w_sensor\" in previous and parent_predict is not None:\n        basis=previous if STUDY_ROUTE!=\"distilled\" else next(iter(choices.values()))\n        beta={\"readout\":1.,\"moderate\":.5}.get(STUDY_ROUTE,.25)\n        radius=1. if STUDY_ROUTE==\"readout\" else 2.\n        head=proximal_readout(model,basis,x,y,parent_predict,beta=beta,radius=radius)\n        if head is not None:\n            choices[\"engine_proximal\"]=head\n    return choices\n"
HELPER="\nENGINE_USES_PARENT = True\n\ndef proximal_readout(model, head, x, y, parent_predict, beta=.25, radius=2., ridge=.08):\n    \"\"\"Fit a bounded teacher-anchored readout on released training trajectories.\"\"\"\n    if parent_predict is None or \"w_sensor\" not in head or len(y)<512:\n        return None\n    changes=np.diff(y)\n    if np.mean(changes<=1.e-6)>=.90 and np.sum(changes>1.e-6)>=8:\n        units=np.r_[0,np.cumsum(changes>1.e-6)]\n    else:\n        units=np.arange(len(y))//256\n    if len(np.unique(units))<12:\n        return None\n    chosen=np.sort(np.random.default_rng(3013).choice(len(y),min(12288,len(y)),replace=False))\n    rows,labels=x[chosen],y[chosen]\n    teacher=np.asarray(parent_predict(rows)).reshape(-1)\n    before=predict(model,head,rows)\n    group,hidden=_ordinal_hidden(model,head,rows)\n    upper=predict(model,dict(head,intercept=head[\"intercept\"]+.25),rows)\n    lower=predict(model,dict(head,intercept=head[\"intercept\"]-.25),rows)\n    derivative=np.clip((upper-lower)/.5,0.,2.)\n    design=np.column_stack((hidden,np.ones(len(hidden))))*derivative[:,None]\n    held=(units[chosen]*2654435761)%5==1\n    fit=~held\n    if min(held.sum(),fit.sum())<256:\n        return None\n    target=teacher+beta*np.clip(labels-teacher,-40.,40.)\n    weight=1./np.sqrt(1.+((teacher-labels)/90.)**2)\n    weight*=fit\n    weight/=weight.sum()\n    gram=design.T@(design*weight[:,None])+ridge*np.eye(design.shape[1])\n    update=np.linalg.solve(gram,design.T@(weight*(target-before)))\n    if STUDY_ROUTE==\"projected\":\n        errors=before-labels\n        restrictions=[]\n        for sign,scale in ((1.,10.),(-1.,13.)):\n            ex=np.maximum(sign*errors[fit]/scale,0.)\n            peak=float(ex.max())\n            weights=np.exp(ex-peak)\n            normal=design[fit].T@(sign/scale*weights*(sign*errors[fit]>0.))/weights.sum()\n            desired=np.maximum(sign*(teacher-labels)[fit]/scale,0.)\n            top=float(desired.max())\n            margin=top+np.log(np.exp(desired-top).mean())-peak-np.log(weights.mean())+.005\n            dual=np.linalg.solve(gram,normal)\n            restrictions.append((normal,dual,margin,max(1.e-10,float(normal@dual))))\n        for _ in range(10):\n            for normal,dual,margin,norm in restrictions:\n                update-=max(0.,float(normal@update)-margin)/norm*dual\n    movement=design@update\n    update/=max(1.,np.sqrt(np.mean(movement[fit]**2))/radius)\n    error=teacher-labels\n    def risks(values):\n        e=values-labels\n        mse=float(np.mean(e[held]**2))\n        signed=np.asarray([np.expm1(np.minimum(50.,np.maximum(sign*e[held]/scale,0.))).mean()\n                           for sign,scale in ((1.,10.),(-1.,13.))])\n        return e,mse,signed\n    _,old_mse,old_cost=risks(teacher)\n    best=None\n    best_gain=0.\n    for fraction in (1.,.5,.25,.1,.05):\n        candidate=dict(head,output=head[\"output\"]+fraction*update[:-1],\n                       intercept=head[\"intercept\"]+fraction*update[-1:])\n        e,mse,cost=risks(predict(model,candidate,rows))\n        if not STUDY_ROUTE.endswith(\"open\") and (mse>old_mse*1.001 or np.any(cost>1.02*np.maximum(old_cost,1.e-8))):\n            continue\n        if not STUDY_ROUTE.endswith(\"open\") and any(np.mean(e[held&(group==g)]**2)>1.01*np.mean(error[held&(group==g)]**2)\n               for g in np.unique(group)if np.sum(held&(group==g))>=64):\n            continue\n        gain=(old_mse-mse)/max(1.,old_mse)+.025*np.log((1.+old_cost.sum())/(1.+cost.sum()))\n        if gain>best_gain+1.e-5:\n            best,best_gain=candidate,gain\n    return best\n\n_original_candidates = fit_candidates\n\ndef fit_candidates(model,x,y,index,previous=None,stable_release=False,anchor=None,training=None,\n                   parent_model=None,parent_predict=None):\n    choices=_original_candidates(model,x,y,index,previous,stable_release,anchor,training)\n    if previous and \"w_sensor\" in previous and parent_predict is not None:\n        basis=previous if STUDY_ROUTE!=\"distilled\" else next(iter(choices.values()))\n        beta={\"readout\":1.,\"moderate\":.5}.get(STUDY_ROUTE,.25)\n        radius=1. if STUDY_ROUTE==\"readout\" else 2.\n        head=proximal_readout(model,basis,x,y,parent_predict,beta=beta,radius=radius)\n        if head is not None:\n            choices[\"engine_proximal\"]=head\n    return choices\n"
LOCKED_HELPER="\nENGINE_USES_PARENT = True\n\ndef proximal_readout(model, head, x, y, parent_predict, beta=.25, radius=2., ridge=.08):\n    \"\"\"Fit a bounded teacher-anchored readout on released training trajectories.\"\"\"\n    if parent_predict is None or \"w_sensor\" not in head or len(y)<512:\n        return None\n    changes=np.diff(y)\n    if np.mean(changes<=1.e-6)>=.90 and np.sum(changes>1.e-6)>=8:\n        units=np.r_[0,np.cumsum(changes>1.e-6)]\n    else:\n        units=np.arange(len(y))//256\n    if len(np.unique(units))<12:\n        return None\n    chosen=np.sort(np.random.default_rng(3013).choice(len(y),min(12288,len(y)),replace=False))\n    rows,labels=x[chosen],y[chosen]\n    teacher=np.asarray(parent_predict(rows)).reshape(-1)\n    before=predict(model,head,rows)\n    group,hidden=_ordinal_hidden(model,head,rows)\n    upper=predict(model,dict(head,intercept=head[\"intercept\"]+.25),rows)\n    lower=predict(model,dict(head,intercept=head[\"intercept\"]-.25),rows)\n    derivative=np.clip((upper-lower)/.5,0.,2.)\n    design=np.column_stack((hidden,np.ones(len(hidden))))*derivative[:,None]\n    held=(units[chosen]*2654435761)%5==1\n    fit=~held\n    if min(held.sum(),fit.sum())<256:\n        return None\n    target=teacher+beta*np.clip(labels-teacher,-40.,40.)\n    weight=1./np.sqrt(1.+((teacher-labels)/90.)**2)\n    weight*=fit\n    weight/=weight.sum()\n    gram=design.T@(design*weight[:,None])+ridge*np.eye(design.shape[1])\n    update=np.linalg.solve(gram,design.T@(weight*(target-before)))\n    if STUDY_ROUTE.endswith(\"projected\"):\n        errors=before-labels\n        restrictions=[]\n        for sign,scale in ((1.,10.),(-1.,13.)):\n            ex=np.maximum(sign*errors[fit]/scale,0.)\n            peak=float(ex.max())\n            weights=np.exp(ex-peak)\n            normal=design[fit].T@(sign/scale*weights*(sign*errors[fit]>0.))/weights.sum()\n            desired=np.maximum(sign*(teacher-labels)[fit]/scale,0.)\n            top=float(desired.max())\n            margin=top+np.log(np.exp(desired-top).mean())-peak-np.log(weights.mean())+.005\n            dual=np.linalg.solve(gram,normal)\n            restrictions.append((normal,dual,margin,max(1.e-10,float(normal@dual))))\n        for _ in range(10):\n            for normal,dual,margin,norm in restrictions:\n                update-=max(0.,float(normal@update)-margin)/norm*dual\n    movement=design@update\n    update/=max(1.,np.sqrt(np.mean(movement[fit]**2))/radius)\n    error=teacher-labels\n    def risks(values):\n        e=values-labels\n        mse=float(np.mean(e[held]**2))\n        signed=np.asarray([np.expm1(np.minimum(50.,np.maximum(sign*e[held]/scale,0.))).mean()\n                           for sign,scale in ((1.,10.),(-1.,13.))])\n        return e,mse,signed\n    _,old_mse,old_cost=risks(teacher)\n    best=None\n    best_gain=0.\n    for fraction in (1.,.5,.25,.1,.05):\n        candidate=dict(head,output=head[\"output\"]+fraction*update[:-1],\n                       intercept=head[\"intercept\"]+fraction*update[-1:])\n        e,mse,cost=risks(predict(model,candidate,rows))\n        if not STUDY_ROUTE.endswith(\"open\") and (mse>old_mse*1.001 or np.any(cost>1.02*np.maximum(old_cost,1.e-8))):\n            continue\n        if not STUDY_ROUTE.endswith(\"open\") and any(np.mean(e[held&(group==g)]**2)>1.01*np.mean(error[held&(group==g)]**2)\n               for g in np.unique(group)if np.sum(held&(group==g))>=64):\n            continue\n        gain=(old_mse-mse)/max(1.,old_mse)+.025*np.log((1.+old_cost.sum())/(1.+cost.sum()))\n        if gain>best_gain+1.e-5:\n            best,best_gain=candidate,gain\n    return best\n\n_original_candidates = fit_candidates\n\ndef fit_candidates(model,x,y,index,previous=None,stable_release=False,anchor=None,training=None,\n                   parent_model=None,parent_predict=None):\n    choices=_original_candidates(model,x,y,index,previous,stable_release,anchor,training)\n    if previous and \"w_sensor\" in previous and parent_predict is not None:\n        basis=previous if STUDY_ROUTE!=\"distilled\" else next(iter(choices.values()))\n        beta={\"readout\":1.,\"moderate\":.5}.get(STUDY_ROUTE,.25)\n        radius=1. if STUDY_ROUTE==\"readout\" else 2.\n        head=proximal_readout(model,basis,x,y,parent_predict,beta=beta,radius=radius)\n        if head is not None:\n            choices[\"engine_proximal\"]=head\n    return choices\n\ndef _prediction_model(model,head):\n    if \"locked_w1\" not in head:\n        return model\n    from copy import copy\n    fixed=copy(model)\n    fixed.params={key:head[\"locked_\"+key]for key in (\"w1\",\"b1\",\"w2\",\"b2\")}\n    return fixed\n\ndef fit_candidates(model,x,y,index,previous=None,stable_release=False,anchor=None,training=None,\n                   parent_model=None,parent_predict=None):\n    locked=bool(previous and \"locked_w1\"in previous)\n    if locked and stable_release:\n        choices={\"engine_locked\":dict(previous)}\n    else:\n        clean={key:value for key,value in previous.items()if not key.startswith(\"locked_\")} if previous else previous\n        choices=_original_candidates(model,x,y,index,clean,False if locked else stable_release,anchor,training)\n    if previous and \"w_sensor\"in previous and parent_predict is not None and parent_model is not None:\n        basis=dict(previous)\n        for key in (\"w1\",\"b1\",\"w2\",\"b2\"):\n            basis[\"locked_\"+key]=previous[\"locked_\"+key] if locked else parent_model.params[key].copy()\n        fixed=_prediction_model(model,basis)\n        beta=.5 if STUDY_ROUTE==\"locked-moderate\"else .25\n        proposed=proximal_readout(fixed,basis,x,y,parent_predict,beta=beta,radius=2.)\n        if proposed is not None:\n            choices[\"engine_proximal\"]=proposed\n    return choices\n"

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def engine_module(route):
    source=(BASE/"engine.py").read_text()
    if route!="v12":
        actual=route.removeprefix("gated-")
        if route.startswith("locked"):
            source=source.replace("def predict(model, head, x):\n", "def predict(model, head, x):\n    model=_prediction_model(model,head)\n")
            source=source.replace("def prepare_inference(model, head):\n", "def prepare_inference(model, head):\n    model=_prediction_model(model,head)\n")
        helper=LOCKED_HELPER if route.startswith("locked") else GATED_HELPER if route.startswith("gated-") else HELPER
        source+="\nSTUDY_ROUTE="+repr(actual)+"\n"+helper
    module=ModuleType("engine")
    module.__file__=str(HERE/"engine.py")
    exec(compile(source,module.__file__,"exec"),module.__dict__)
    return module

def controller():
    source=(BASE/"contest_submission.py").read_text()
    needle="    steps, sampled = continue_mlp(key, rnd.round_index, model, x, y, plan[\"strength\"], retry_scale)"
    assert needle in source
    source=source.replace(needle,'''    prior_model=copy.copy(model)
    prior_model.params={key:value.copy()for key,value in model.params.items()}
    prior_head=copy.deepcopy(head)
    parent_predict=lambda rows: values(key,prior_model,prior_head,rows)
'''+needle)
    needle="            options_c = dict(previous=head, stable_release=fitted_here)"
    assert needle in source
    source=source.replace(needle,needle+'''
            if getattr(expert,"ENGINE_USES_PARENT",False):
                options_c.update(parent_model=prior_model,parent_predict=parent_predict)''')
    module=ModuleType("contest_submission")
    module.__file__=str(HERE/"contest_submission.py")
    exec(compile(source,module.__file__,"exec"),module.__dict__)
    return module

def run_case(route,mode,seed,release_mode="growing"):
    if seed not in (*range(20),*range(501,509),*range(601,609)):
        raise ValueError("Study uses old public development splits only")
    sys.path.insert(0,str(HERE))
    sys.modules["engine"]=engine_module(route)
    sys.modules["contest_submission"]=controller()
    import benchmark
    benchmark.OUT=(OUT/"initial" if release_mode=="initial"else OUT)/route
    benchmark.run("C","v13",seed,mode,profile=True,planning="full",release_mode=release_mode,
                  review="measured"if mode=="fresh"else"controlled")

def error_metrics(error):
    return dict(rmse=float(np.sqrt(np.mean(error**2))),mae=float(abs(error).mean()),
                nasa_over=float(np.expm1(np.maximum(error/10.,0.)).sum()),
                nasa_under=float(np.expm1(np.maximum(-error/13.,0.)).sum()))

def summarize(routes,modes=MODES,seeds=SEEDS,root=OUT):
    from objective_rules import replay_scores
    output={}
    for mode in modes:
        for route in routes:
            rows=[]
            for seed in seeds:
                files=list((root/route).glob(f"{mode}-full-v13-C-{seed}.json"))
                if not files: continue
                record=json.loads(files[0].read_text())
                quality=replay_scores("C",record["rounds"])
                row={k:quality[k]for k in ("stage_mean","stage_floor","recovery","retention")}
                row.update({k:v for k,v in record["terminal"].items()if k not in ("audit_ids","n")})
                row.update(seed=seed,adoptions=sum(r["deployed"]!="parent"for r in record["rounds"]),
                           final_selected_round=record["rounds"][-1].get("selected_round"),
                           proximal_adoptions=sum(r["deployed"]=="candidate"and r["head_family"]=="engine_proximal"for r in record["rounds"]),
                           cpu_seconds=sum(r["cpu"]for r in record["rounds"]))
                if row["final_selected_round"] is None:row["final_selected_round"]=0
                rows.append(row)
            if rows:
                output[mode+"/"+route]=dict(n=len(rows),means={k:mean(r[k]for r in rows)for k in rows[0]if k!="seed"},cases=rows)
    (root/"summary.json").write_text(json.dumps(output,indent=2))

def independent(routes,external=False):
    lab=load("v13_engine_data",HERE.parent/"V9/engine_study.py")
    result={}
    for data in (("official","DS01","DS02")if external else("official",)):
        x,y,audit,age,units,_,anchor=lab.evaluation_data(data)
        for cutoff in ((.96,1.)if data=="official"else(1.,)):
            training=(~audit)&(age<=cutoff)
            initial=engine_module("v12")
            head=initial.fit_candidates(anchor,x[training],y[training],1,anchor=anchor)
            head=head.get("engine",head.get("engine_1"))
            teacher=lambda rows: initial.predict(anchor,head,rows)
            row={"train":int(training.sum()),"audit":int(audit.sum()),"units":int(len(np.unique(units[audit]))),"models":{}}
            for route in routes:
                model=engine_module(route)
                if route=="v12":
                    candidate=head
                else:
                    beta={"readout":1.,"moderate":.5}.get(route,.25)
                    proposal=model.proximal_readout(anchor,head,x[training],y[training],teacher,beta=beta,
                                                   radius=1. if route=="readout"else 2.)
                    candidate=proposal if proposal is not None else head
                metrics=error_metrics(model.predict(anchor,candidate,x[audit])-y[audit])
                row["models"][route]=dict(**metrics,updated=candidate is not head)
            result[data+"/"+str(cutoff)]=row
    (OUT/"independent.json").write_text(json.dumps(result,indent=2))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("case","matrix","summary","independent"))
    parser.add_argument("items",nargs="*")
    parser.add_argument("--workers",type=int,default=12)
    parser.add_argument("--external",action="store_true")
    parser.add_argument("--release-mode",choices=("growing","initial"),default="growing")
    parser.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.action=="case":
        route,mode,seed=args.items
        run_case(route,mode,int(seed),args.release_mode)
        return
    routes=args.items or list(ROUTES)
    if any(route not in ROUTES for route in routes):parser.error("Unknown route")
    if args.action=="independent":
        independent(routes,args.external);return
    if args.action=="summary":
        summarize(routes,seeds=args.seeds,root=OUT/"initial" if args.release_mode=="initial"else OUT);return
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",BASELINE_CPU_THREADS="1")
    def run(case):
        with (OUT/(args.release_mode+"-"+"-".join(map(str,case))+".log")).open("w")as log:
            subprocess.run([sys.executable,"-B",__file__,"case",*map(str,case),"--release-mode",args.release_mode],env=env,stdout=log,stderr=log,check=True)
    cases=[(route,mode,seed)for route in routes for mode in MODES for seed in args.seeds]
    with ThreadPoolExecutor(args.workers)as pool:list(pool.map(run,cases))
    summarize(routes,seeds=args.seeds,root=OUT/"initial" if args.release_mode=="initial"else OUT)

if __name__=="__main__":
    main()
