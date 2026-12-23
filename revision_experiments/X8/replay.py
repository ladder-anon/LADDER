from pathlib import Path
import csv, json, math
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
def check(ok,msg):
    if not ok:raise ValueError(msg)
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def validate(p,records):
    ref=pd.read_csv(p,keep_default_na=False,dtype=str)
    actual=pd.DataFrame(records).fillna('').astype(str)
    assert list(ref)==list(actual) and ref.shape==actual.shape,p
    for k in ref:
        a,b=ref[k],actual[k]
        if a.equals(b):continue
        for i,(u,v) in enumerate(zip(a,b)):
            if u!=v:assert math.isclose(float(u),float(v),rel_tol=1e-12,abs_tol=1e-12),(p,k,i,u,v)
    print('PASS',p.name,len(ref))
from collections import Counter
LEVELS=['L1','L2','L3','L4']
SEED=2026
def div(a,b):
    return a/b if b else None


def keyed(seq):
    return {v['fid']:v['label'] for v in seq}


def unpack(keys,answers):
    by_level=[]; by_step=[]; nested=[]; labels={}; controls=[]
    for row in keys['records']:
        base=dict(source=row['source'],describer=row['model'])
        vis={}
        for level in LEVELS:
            v=keyed(answers['verify'][row['verify'][level]]['judgments'])
            vis[level]=v
            labels.update({(row['source'],row['describer'],'visual',level,'',k):z for k,z in v.items()})
            c=Counter(v.values()); n=len(v)
            by_level.append(dict(**base,group=level,facts=n,supported=c['supported'],
                              errors=c['contradicted'],uncertain=c['unverifiable'],
                              supported_rate=div(c['supported'],n),visual_error_rate=div(c['contradicted'],n),
                              unverifiable_rate=div(c['unverifiable'],n)))
        strict=True
        eligible=all(vis[l] for l in LEVELS)
        for group,(ident,first) in row['match'].items():
            a,b=group.split('_')
            ans=answers['match'][ident]
            old=keyed(ans[first]); new=keyed(ans['A' if first=='B' else 'B'])
            assert set(new)==set(vis[b])
            count=Counter(old.values())
            n=len(old)
            if a=='P1':
                controls.append(dict(**base,group=group,eligible=n,retained=count['entailed'],
                                     rate=div(count['entailed'],n)))
                continue
            assert set(old)==set(vis[a])
            for side,items in [('old',old),('new',new)]:
                labels.update({(row['source'],row['describer'],'matching',group,side,k):z for k,z in items.items()})
            if group!='L1_L4':
                strict &= n>0 and n==count['entailed']
            add=Counter(vis[b][k] for k,label in new.items() if label=='absent')
            by_step.append(dict(**base,group=group,previous=n,retention=div(count['entailed'],n),
                           omission=div(count['absent'],n),contradiction=div(count['conflict'],n),
                           ambiguous=div(count['unclear'],n),added=sum(add.values()),
                           new_grounded=add['supported'],new_errors=add['contradicted'],
                           new_unverifiable=add['unverifiable'],
                           replacements=sum(z=='conflict' for z in new.values()),
                           reverse_unclear=sum(z=='unclear' for z in new.values())))
        nested.append(dict(**base,group='L1_L4_chain',strict_nesting=int(strict) if eligible else None))
    synthetic=[]
    for ident,(typ,expected) in keys['controls'].items():
        a=answers['match'][ident]
        synthetic.append(dict(type=typ,task_id=ident,expected=expected,A=a['A'][0]['label'],B=a['B'][0]['label'],
                              both_correct=int(all(a[k][0]['label']==expected for k in 'AB'))))
    return dict(level=by_level,transition=by_step,nesting=nested,prefix=controls,synthetic=synthetic),labels


def summary(data):
    rows=[]
    for section,obs in data.items():
        if not obs:
            continue
        if section=='synthetic':
            for cat in ['all']+sorted({o['type'] for o in obs}):
                v=[o['both_correct'] for o in obs if cat=='all' or o['type']==cat]
                rows.append(dict(section=section,group=cat,describer='all',measure='both_correct',
                                 valid=len(v),total=len(v),sources=None,mean=sum(v)/len(v),low=None,high=None))
            continue
        for g in sorted({r['group'] for r in obs}):
            for model in ['all']+sorted({r['describer'] for r in obs}):
                items=[r for r in obs if r['group']==g and (model=='all' or r['describer']==model)]
                for metric in list(items[0])[3:]:
                    usable=[r for r in items if r[metric] is not None]
                    ids=sorted({r['source'] for r in usable})
                    est=lo=hi=None
                    if ids:
                        means=np.array([np.mean([r[metric] for r in usable if r['source']==i]) for i in ids])
                        draws=np.random.default_rng(SEED).integers(len(ids),size=(2000,len(ids)))
                        est=means.mean()
                        lo,hi=np.quantile(means[draws].mean(1),[.025,.975])
                    rows.append(dict(section=section,group=g,describer=model,measure=metric,
                                     valid=len(usable),total=len(items),sources=len(ids),mean=est,low=lo,high=hi))
    return rows


keys=json.loads((ROOT/'inputs/primary_keys.json').read_text())
answers=json.loads((ROOT/'inputs/answers.json').read_text())
data,_=unpack(keys,answers)
stats=summary(data)
for part,obs in dict(data,summary=stats).items():
    validate(ROOT/'outputs/primary'/('primary_'+part+'.csv'),obs)
