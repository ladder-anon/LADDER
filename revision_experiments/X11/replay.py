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
from itertools import product
RUN=ROOT
T=ROOT/'outputs/tables'
DESC=('qwen-vl_chat_qwen-vl','internvl_chat_internvl')
GEN=('zimage','qwen','flux','ernie')
SEEDS=('2026','2027','2028')
METRICS=('clip_I_G_global','dino_I_G_global','lpips_I_G_global_quality')
require=check
write_csv=validate
L=tuple(f'L{i}' for i in range(1,7))
LABELS=('CLIP','DINOv2','LPIPS-Q')
KEY=('image_id','encoder_name','decoder_name','generation_seed','prompt_level')
EDGES=[(i,i+1) for i in range(5)]+[(3,5),(0,3),(0,5)]
NBOOT=2000


def key(r):
    return tuple(r[k] for k in KEY)


def combine():
    records=rows(T/'paired_L1_L6.csv')
    ids=sorted({r['image_id'] for r in records})
    assert len(ids)==50 and list(map(key,records))==list(product(ids,DESC,GEN,SEEDS,L))
    assert sum(r['origin']=='reuse_previous' for r in records)==168
    values=np.array([[float(r[m]) for m in METRICS] for r in records]).reshape(50,2,4,3,6,3)
    words=np.array([r['words'] for r in records],float).reshape(50,2,4,3,6)
    require(np.all(words==words[:,:,:1,:1,:]),'word count')
    return values,words,records


def summarize(values,words):
    draws=np.random.default_rng(2026).integers(50,size=(NBOOT,50))
    weights=np.stack([np.bincount(x,minlength=50) for x in draws])/50
    levels=[]; pairs=[]; fractions=[]
    scopes={'all':(slice(None),slice(None),slice(None)),
            'without_qwen_image':(slice(None),[0,2,3],slice(None))}
    for i,d in enumerate(DESC): scopes[d]=(slice(i,i+1),slice(None),slice(None))
    for i,g in enumerate(GEN): scopes[g]=(slice(None),slice(i,i+1),slice(None))
    for i,s in enumerate(SEEDS): scopes['seed_'+s]=(slice(None),slice(None),slice(i,i+1))
    def interval(d):
        return dict(low=float(np.quantile(d,.025)),high=float(np.quantile(d,.975)))
    for scope,(d,g,s) in scopes.items():
        v=values[:,d,g,s].mean(axis=(1,2,3))
        w=words[:,d,g,s].mean(axis=(1,2,3))
        for j,label in enumerate(LABELS):
            x=v[:,:,j]
            boot=weights@x
            for i,level in enumerate(L):
                levels.append(dict(scope=scope,metric=label,level=level,mean_words=w[:,i].mean(),
                               mean=x[:,i].mean(),**interval(boot[:,i])))
            for a,b in EDGES:
                delta=x[:,b]-x[:,a]
                dw=w[:,b]-w[:,a]
                pairs.append(dict(scope=scope,metric=label,contrast=L[b]+'-'+L[a],n_sources=50,
                            mean_added_words=dw.mean(),mean=delta.mean(),**interval(boot[:,b]-boot[:,a]),
                            gain_per_100_words=100*delta.mean()/dw.mean() if dw.mean()>0 else ''))
            for end in (3,4,5):
                denom=x[:,end].mean()-x[:,0].mean()
                bd=boot[:,end]-boot[:,0]
                stable=bool(np.all(bd>0) and denom>0)
                fractions.append(dict(scope=scope,metric=label,ratio=f'(L3-L1)/({L[end]}-L1)',
                        mean=(x[:,2].mean()-x[:,0].mean())/denom if denom>0 else '',
                        **(interval((boot[:,2]-boot[:,0])/bd) if stable else dict(low='',high=''))))
    for a,b in [(3,4),(4,5),(3,5)]:
        inc=words[:,:,0,0,b]-words[:,:,0,0,a]
        keep=inc>0
        count=keep.sum(1)
        active=count>0
        if not active.any():
            continue
        n=int(active.sum())
        sample=np.random.default_rng(2026).integers(n,size=(NBOOT,n))
        dw=((inc*keep).sum(1)[active]/count[active]).mean()
        for j,label in enumerate(LABELS):
            change=(values[...,b,j]-values[...,a,j]).mean(axis=(2,3))
            delta=(change*keep).sum(1)[active]/count[active]
            pairs.append(dict(scope='changed_only',metric=label,contrast=L[b]+'-'+L[a],n_sources=n,
                          mean_added_words=dw,mean=delta.mean(),**interval(delta[sample].mean(1)),
                          gain_per_100_words=100*delta.mean()/dw))
    return levels,pairs,fractions


def report(values,words,records):
    levels,pairs,fractions=summarize(values,words)
    multi={r['image_id'] for name in ('qwen','internvl')
           for r in map(json.loads,(RUN/f'descriptions/{name}_L4_L5_L6.jsonl').read_text().splitlines())
           if any(len(r[k].splitlines())>1 for k in ('delta5','delta6'))}
    if multi:
        ids=sorted({r['image_id'] for r in records})
        mask=[i not in multi for i in ids]
        n=sum(mask)
        sample=np.random.default_rng(2026).integers(n,size=(NBOOT,n))
        for a,b in [(3,4),(4,5),(3,5)]:
            dw=(words[mask,...,b]-words[mask,...,a]).mean()
            for j,label in enumerate(LABELS):
                delta=(values[mask,...,b,j]-values[mask,...,a,j]).mean(axis=(1,2,3))
                lo,hi=np.quantile(delta[sample].mean(1),[.025,.975])
                pairs.append(dict(scope='without_multiline_source',metric=label,contrast=L[b]+'-'+L[a],
                                  n_sources=n,mean_added_words=dw,mean=delta.mean(),low=lo,high=hi,
                                  gain_per_100_words=100*delta.mean()/dw if dw>0 else ''))
    write_csv(T/'levels.csv',levels)
    write_csv(T/'paired_gains.csv',pairs)
    write_csv(T/'relative_gains.csv',fractions)

report(*combine())
