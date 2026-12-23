import sys, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(HERE/'scripts'),str(HERE.parent/'scripts')]
from data import l4, cross
from model import *
OUT=HERE/'outputs'
X3=HERE.parents[1]/'X3_scorer_validation/outputs'
REFS={'consensus3':['rank1','rank2','rank3'],'consensus_non_author':['rank2','rank3'],'author':['rank1'],'user2':['rank2'],'user3':['rank3']}
I,J=np.triu_indices(4,1)

def select_and_refit(grid,seeds,X,T,tfold):
    best=None
    for gi,c in enumerate(grid):
        curves=[]
        for v in range(5):
            tr=torch.where(tfold!=v)[0]; va=torch.where(tfold==v)[0]
            for s in seeds:
                curves.append(train(c,X,T,tr,5000+10*v+s,va)[1])
        m=np.array(curves).mean(0); ep=int(m[:,0].argmin())
        if best is None or m[ep,0]<best[0]: best=(m[ep,0],gi,ep+1,m[ep,1])
    _,gi,ep,acc=best
    nets=[train(grid[gi],X,T,torch.arange(len(T),device=DEV),9000+s,epochs=ep)[0] for s in seeds]
    return gi,ep,acc,nets

def main():
    proto=json.loads((HERE/'protocol.json').read_text())
    h=hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest()
    lock=OUT/'test_lock.json'
    if lock.exists():
        assert json.loads(lock.read_text())['protocol_sha256']==h, 'protocol changed after the cross-level test'
    u,Xn,Tn,img,fold=l4()
    X=to_t(Xn); T=torch.tensor(Tn,device=DEV)
    tfold=torch.tensor(pd.Series(fold,index=u.image_id).groupby(level=0).first().loc[img].values,device=DEV)
    a,Cn=cross(); C=to_t(Cn)
    chosen={}
    for name,spec in proto['candidates'].items():
        gi,ep,acc,nets=select_and_refit(spec['grid'],proto['seeds'],X,T,tfold)
        a[name]=np.mean([predict(n,C,432) for n in nets],0)
        chosen[name]=dict(config=gi,epochs=ep,cv_acc=acc,
                          weights=[dict(zip([str(c) for c in n.cols],n.lin.weight.detach().cpu().numpy().ravel().round(4).tolist())) for n in nets])
        print(name,chosen[name]['config'],ep,round(acc,4),flush=True)
    a.to_csv(OUT/'cross_predictions.csv',index=False)
    ids=pd.read_csv(X3/'bootstrap_source_ids_crosslevel27.csv').image_id.tolist()
    draws=np.load(X3/'bootstrap_indices_crosslevel27.npy')
    assert a.image_id.tolist()==np.repeat(ids,16).tolist() and a.candidate_id.tolist()==['L1','L2','L3','L4']*108
    methods=['DreamSim-Q','scorer']+list(proto['candidates'])
    sg=lambda x: np.sign(np.asarray(x).reshape(-1,4)[:,I]-np.asarray(x).reshape(-1,4)[:,J])
    rows,deltas=[],[]
    for ref,cols in REFS.items():
        y=-sg(a[cols].sum(1)); el=y!=0; n=el.reshape(27,-1).sum(1); den=n[draws].sum(1)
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
    S=pd.DataFrame(rows); D=pd.DataFrame(deltas)
    S.to_csv(OUT/'cross_summary.csv',index=False); D.to_csv(OUT/'cross_contrasts.csv',index=False)
    (OUT/'cross_chosen.json').write_text(json.dumps(chosen,indent=1))
    if not lock.exists(): lock.write_text(json.dumps(dict(protocol_sha256=h)))
    print(S.to_string(index=False)); print(D.to_string(index=False))

if __name__=='__main__':
    main()
