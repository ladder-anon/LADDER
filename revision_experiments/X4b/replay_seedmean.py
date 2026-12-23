from audit import inputs, tensor, rates, models, M, NAMES, DRAWS
from pathlib import Path
import numpy as np
import pandas as pd

base=Path(__file__).resolve().parent
full=inputs(base/'inputs')[2]
steps=['strict','L2_L1','L3_L2','L4_L3']
rows=[]
for m,label in zip(M,NAMES):
    x=tensor(full,m)
    obs=tensor(full[full.generation_seed==2026],m)[:,:,0,:]
    actual=x.reshape(800,3,4).transpose(1,0,2)
    zero=lambda a: (np.diff(a,axis=-1)<=0).all(axis=-3).sum(axis=-2)
    experiments=[e for e in models(x,obs) if e[0] in ('empirical','B0','S8','S10a')]
    rng=[np.random.default_rng(k) for k in range(3)]
    data={e[0]:[] for e in experiments}
    for i in range(0,DRAWS,20):
        z=np.stack([g.normal(size=(20,16,50,4)) for g in rng],axis=1)
        for name,latent,L,sd,*_ in experiments:
            noise=np.einsum('rspni,pji->rspnj',z,L,optimize=True)*sd[None,None,:,None,:]
            sim=(latent[None,None]+noise).reshape(20,3,800,4)
            rs=rates(sim)
            data[name].append(np.column_stack([rs[:,0],rates(sim.mean(1)),rs.mean(1),zero(sim)]))
    for name,_,_,_,fallback,_,ar in experiments:
        row=dict(metric=label,setting=name,target=50,trajectories=800,draws=DRAWS,
                 shape_fallback=fallback,ar_global=ar and name=='S8')
        a=np.vstack(data[name])
        def record(key,v):
            row[key]=v.mean()
            row[key+'_p025'],row[key+'_p975']=np.quantile(v,[.025,.975])
        for j,q in enumerate(steps):
            row[q+'_obs_single_avg']=rates(actual).mean(0)[j]
            row[q+'_obs_mean3']=rates(actual.mean(0))[j]
            for k,mode in enumerate(['single','mean3','single_avg']):
                record(q+'_sim_'+mode,a[:,5*k+j])
            if j:
                row[q+'_n0_obs']=zero(actual)[j-1]
                record(q+'_n0_sim',a[:,14+j])
        rows.append(row)
ref=pd.read_csv(base/'seedmean_simulation.csv')
def align(d):return d.set_index(['metric','setting']).sort_index().sort_index(axis=1)
pd.testing.assert_frame_equal(align(pd.DataFrame(rows)),align(ref),check_dtype=False,atol=1e-12,rtol=0)
print('X4b seedmean: 12 rows, all fields passed')
