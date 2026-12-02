"""Export the measurements shown by the technical defense film from the archived experiments."""
import argparse
import json
from pathlib import Path
from statistics import mean

def collect(root):
    def read(rel):
        return json.loads((root / rel).read_text())
    reports=read('platform/trial-report.json')['report']['workspace_report']['datasets']
    rounds=next(x for x in reports if x['key']=='C')['rounds']
    third,fourth=[rounds[i]['configuration'] for i in (2,3)]
    a,b=third['scores']['parent'],third['scores']['candidate']
    groups=[]
    for name,(before,count) in a['groups'].items():
        after,other=b['groups'][name]
        assert count==other
        groups.append(dict(label=name.split('-')[1],before=before,after=after,n=int(count),delta=after-before))
    assert sum(x['n'] for x in groups)==third['validation_rows']
    assert sum(x['delta']<0 for x in groups)==4
    gas=[]
    for i in range(11):
        values=[read(f'gas/replay/{route}/fresh-v5-A-{i}.json') for route in ('v4','frozen')]
        assert all(len(v['rounds'])==10 for v in values)
        gas.append([100*v['worst'] for v in values])
    folds=read('bearing/folds.json')['FEMTO']['folds']
    bearing=[dict(label=k.replace('Bearing',''),before=v['baseline']['rmse'],after=v['endpoints']['rmse'],cover=v['baseline']['near_end']) for k,v in folds.items()]
    ablation=[]
    for route in ('base','deploy60','scheduled'):
        flows=[read(f'engine/{route}/drift-v5-C-{i}.json') for i in (3,5,8)]
        assert all(len(v['rounds'])==10 for v in flows)
        ablation.append(dict(floor=mean(v['worst'] for v in flows)*100,nasa=mean(r['nasa_mean'] for v in flows for r in v['rounds'])))
    trial=read('platform/comparison.json')
    endpoints={}
    for name,entry in trial.items():
        assert entry['calls']==40
        endpoints[{'V4':'before','V5':'after'}[name]]={v['key']:v['metrics'] for v in entry['datasets']}
    gmeans=[mean(v[i] for v in gas) for i in range(2)]
    assert [round(v,2) for v in gmeans]==[5.72,11.98]
    assert [round(v['floor'],2) for v in ablation]==[-2.10,-1.26,-.43]
    assert [round(mean(v[k] for v in bearing),2) for k in ['before','after']]==[92.66,87.73]
    return dict(groups=groups,gas=gas,gasMeans=gmeans,bearing=bearing,ablation=ablation,endpoints=endpoints,
                third=dict(parent=[a['primary'],a['worst']],candidate=[b['primary'],b['worst']],floor=[a["floor"],b["floor"]],memory=b["memory_loss"],movement=b["release_movement"],n=int(third['validation_rows']),rows=int(third['train_rows']),sample=int(third['adam_rows']),steps=[int(third['old_steps']),int(third['steps'])],plan=[third['method'],third['plan']['strength']],reused=not third['replanned'],drift=third['diagnosis']['drift_train_sd']),
                fourth={k:dict(score=v['primary'],allowed=v['allowed']) for k,v in fourth['scores'].items()})

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('experiments',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.write_text('export const DATA = '+json.dumps(collect(args.experiments),ensure_ascii=False,indent=2)+';\n')

