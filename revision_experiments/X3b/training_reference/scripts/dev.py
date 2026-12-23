import sys, json, time, itertools
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(HERE/'scripts'),str(HERE.parent/'scripts')]
from data import l4
from model import *
from prepare import estimate
OUT=HERE/'outputs'; OUT.mkdir(exist_ok=True)

def run(name,grid,seeds=(0,1,2),inner_select='loss'):
    u,Xn,Tn,img,fold=l4()
    X=to_t(Xn); T=torch.tensor(Tn,device=DEV)
    tfold=torch.tensor(pd.Series(fold,index=u.image_id).groupby(level=0).first().loc[img].values,device=DEV)
    p=pd.read_csv(HERE.parent/'data/train_pairs.csv')
    oof=np.full(1600,np.nan); chosen=[]
    for f in range(5):
        trf=[g for g in range(5) if g!=f]
        best=None
        for gi,c in enumerate(grid):
            curves=[]
            for v in trf:
                tr=torch.where((tfold!=f)&(tfold!=v))[0]; va=torch.where(tfold==v)[0]
                for s in seeds:
                    _,h=train(c,X,T,tr,1000*f+10*v+s,va)
                    curves.append(h)
            H=np.array(curves)
            m=H.mean(0)
            ep=int(m[:,0].argmin()) if inner_select=='loss' else int(m[:,1].argmax())
            score=(m[ep,0],-m[ep,1]) if inner_select=='loss' else (-m[ep,1],m[ep,0])
            if best is None or score<best[0]: best=(score,gi,ep+1,m[ep].tolist())
        _,gi,ep,vm=best; c=grid[gi]
        tr=torch.where(tfold!=f)[0]; te=np.where(fold==f)[0]
        ps=[]
        for s in seeds:
            net,_=train(c,X,T,tr,77+1000*f+s,epochs=ep)
            ps.append(predict(net,X,1600)[te])
        oof[te]=np.mean(ps,0)
        chosen.append(dict(fold=f,config=gi,epochs=ep,inner_loss=vm[0],inner_acc=vm[1]))
        print(name,'fold',f,'cfg',gi,'ep',ep,'inner',np.round(vm,4),flush=True)
    c_,boot=estimate(oof,p)
    ds=pd.read_csv(HERE.parent/'data/train_candidates.csv').drop_duplicates('idx').sort_values('idx')['DreamSim-Q'].values
    cd,bd=estimate(ds,p)
    d=boot-bd
    row=dict(name=name,time=time.strftime('%F %T'),n_configs=len(grid),correct=c_.sum(),acc=c_.mean(),
             vs_dreamsim_net=c_.sum()-cd.sum(),lo=np.quantile(d,.025),hi=np.quantile(d,.975),
             chosen=json.dumps(chosen),grid=json.dumps(grid))
    log=OUT/'dev_log.csv'
    pd.DataFrame([row]).to_csv(log,mode='a',header=not log.exists(),index=False)
    np.save(OUT/f'oof_{name}.npy',oof)
    print(name,f"{c_.sum():.0f}/7200 = {c_.mean():.4f}; DreamSim {cd.sum():.0f}; net {c_.sum()-cd.sum():+.0f} [{row['lo']:+.4f},{row['hi']:+.4f}]",flush=True)
    return row
