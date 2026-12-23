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
import hashlib
OUT=ROOT/'outputs'
X3=ROOT/'data'
proto=json.loads((ROOT/'protocol.json').read_text())
h=hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()
assert h==json.loads((OUT/'test_lock.json').read_text())['protocol_sha256']==(ROOT/'protocol.sha256').read_text().split()[0]
def indices(k):
    return np.loadtxt(X3/('bootstrap_indices_'+k+'.csv'),delimiter=',',dtype=int)
def credit(scores, p):
    s = np.asarray(scores, dtype=float)
    assert np.isfinite(s).all()
    return (1 + np.sign(s[p.j] - s[p.i]) * (2*p.preference.to_numpy()-1)) / 2


def estimate(scores, p):
    ids = pd.read_csv(X3/"bootstrap_source_ids_calibration100.csv").image_id.tolist()
    draws = indices('calibration100')
    assert draws.shape == (2000, 100) and sorted(p.image_id.unique()) == ids
    c = credit(scores, p)
    sums = np.bincount(pd.Index(ids).get_indexer(p.image_id), weights=c)
    return c, sums[draws].sum(1)/len(c)


p=pd.read_csv(X3/'train_pairs.csv')
c=pd.read_csv(X3/'train_candidates.csv').drop_duplicates('idx').sort_values('idx')
oo=pd.read_csv(X3/'oof.csv',float_precision='round_trip')
assert len(p)==7200 and np.array_equal(c.idx,oo.idx)
cd,bd=estimate(c['DreamSim-Q'].values,p)
for r in rows(OUT/'dev_log.csv'):
    pred,boot=estimate(oo[r['name']].values,p)
    delta=boot-bd
    for k,x in zip(['correct','acc','vs_dreamsim_net','lo','hi'],[pred.sum(),pred.mean(),pred.sum()-cd.sum(),*np.quantile(delta,[.025,.975])]):
        assert abs(x-float(r[k]))<1e-12,k
    print('PASS',r['name'],pred.sum(),pred.mean(),np.quantile(boot,[.025,.975]))
REFS={'consensus3':['rank1','rank2','rank3'],'consensus_non_author':['rank2','rank3'],'author':['rank1'],'user2':['rank2'],'user3':['rank3']}
I,J=np.triu_indices(4,1)

def cross_check():
    a=pd.read_csv(OUT/'cross_predictions.csv',float_precision='round_trip')
    ids=pd.read_csv(X3/'bootstrap_source_ids_crosslevel27.csv').image_id.tolist()
    draws=indices('crosslevel27')
    assert a.image_id.tolist()==np.repeat(ids,16).tolist() and a.candidate_id.tolist()==['L1','L2','L3','L4']*108
    methods=['DreamSim-Q','scorer']+list(proto['candidates'])
    sg=lambda x: np.sign(np.asarray(x).reshape(-1,4)[:,I]-np.asarray(x).reshape(-1,4)[:,J])
    rows,deltas=[],[]
    for ref,cols in REFS.items():
        y=-sg(a[cols].sum(axis=1)); el=y!=0; n=el.reshape(27,-1).sum(1); den=n[draws].sum(1)
        res={}
        for m in methods:
            p=sg(a[m]); cr=np.where(p==0,.5,p==y)*el; hits=cr.reshape(27,-1).sum(1)
            res[m]=(hits,hits[draws].sum(1)/den)
            rows.append(dict(reference=ref,method=m,pairs=n.sum(),correct=hits.sum(),acc=hits.sum()/n.sum(),
                             lo=np.quantile(res[m][1],.025),hi=np.quantile(res[m][1],.975)))
        for m in proto['candidates']:
            for r in ['DreamSim-Q','scorer']:
                d=res[m][1]-res[r][1]
                deltas.append(dict(reference=ref,method=m,baseline=r,net=res[m][0].sum()-res[r][0].sum(),
                                   diff=(res[m][0].sum()-res[r][0].sum())/n.sum(),lo=np.quantile(d,.025),hi=np.quantile(d,.975)))

    validate(OUT/'cross_summary.csv', rows)
    validate(OUT/'cross_contrasts.csv', deltas)
cross_check()
