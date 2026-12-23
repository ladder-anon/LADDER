from pathlib import Path
import sys
import numpy as np
import pandas as pd

M=['clip_I_G_global','dino_I_G_global','lpips_I_G_global_quality']
NAMES=['CLIP','DINOv2','LPIPS-Q']
LEVELS=['L1','L2','L3','L4']
KEY=['encoder_name','decoder_name','image_id']
C=KEY+['prompt_level','generation_seed']
SEEDS=[2026,2027,2028]
STEPS=['L2-L1','L3-L2','L4-L3','L4-L1']
QUANT=['strict',*STEPS]
BOOT=2000
DRAWS=1000
CONTROLS={'S8_equicorr_matched':'S8','S9_equicorr_matched':'S9'}
DISTANCE=np.abs(np.arange(4)[:,None]-np.arange(4))
def parameters(pair_est, pool, name, global_ar):
    original_name = CONTROLS.get(name, name)
    a, b, rho = pool if original_name == "S5" else pair_est
    if original_name == "S1":
        rho *= .5
    elif original_name == "S2":
        rho = min(rho * 1.5, .95)
    elif original_name == "S3":
        rho = 0.
    elif original_name in ("S8", "S9") and global_ar:
        rho = float(pool[2])
    sigma = np.linspace(a, b, 4)
    if original_name == "S4":
        sigma[:] = (a+b)/2
    elif original_name in ("S6", "S9"):
        sigma[1:3] = min(a, b)
    elif original_name == "S7":
        sigma[1:3] = max(a, b)
    if name in ("S8", "S9"):
        assert 0 <= rho < 1
        r = np.cbrt(rho)
        correlation = r ** DISTANCE
    else:
        assert -1/3 < rho < 1
        r = rho
        correlation = np.full((4, 4), rho)
        np.fill_diagonal(correlation, 1)
    return sigma, rho, r, np.linalg.cholesky(correlation)

def latent_amplitude(values, sigma, rho):
    gap = values[:, 3] - values[:, 0]
    v = float(np.var(gap, ddof=1))
    error_v = sigma[0] ** 2 + sigma[3] ** 2 - 2 * rho * sigma[0] * sigma[3]
    residual_v = max(v - error_v, 0.)
    factor = np.sqrt(residual_v/v) if v > 0 else 0.
    return gap.mean() + factor * (gap-gap.mean()), factor, residual_v == 0

def inputs(src):
    def read(s):return pd.read_csv(src/(s+'.csv'),float_precision='round_trip')
    hist,end,rc,new=map(read,['main','endpoints','rc1','new'])
    full=pd.concat([rc,new],ignore_index=True)
    for t,levels,seeds,count in [(hist,LEVELS,[2026],500),(end,['L1','L4'],SEEDS,50),
                                (rc,LEVELS,[2026],50),(new,LEVELS,SEEDS[1:],50),(full,LEVELS,SEEDS,50)]:
        assert not t[C+M].isna().any().any() and np.isfinite(t[M]).all().all()
        assert not t.duplicated(C).any() and t.image_id.nunique()==count
        assert set(t.prompt_level)==set(levels) and set(t.generation_seed)==set(seeds)
        assert len(t)==count*16*len(levels)*len(seeds)
        for k in KEY[:2]:assert t[k].nunique()==4 and set(t[k])==set(hist[k])
    assert set(rc.image_id)==set(new.image_id)==set(end.image_id)<=set(hist.image_id)
    assert len(full)==9600
    return hist,end,full.sort_values(C),read('offsets')

def tensor(df,m):
    a=df.sort_values(C)
    return a[m].to_numpy().reshape(16,a.image_id.nunique(),a.prompt_level.nunique(),-1).transpose(0,1,3,2)

def icc(x,weights):
    v=x.transpose(1,0,2).reshape(50,-1,3)
    n=50*v.shape[1]
    t=weights@v.sum(1)
    ss=weights@(v*v).sum((1,2))
    r=weights@(v.sum(2)**2).sum(1)/3
    g=t.sum(1)**2/(3*n)
    c=(t*t).sum(1)/n
    msr=(r-g)/(n-1)
    msc=(c-g)/2
    mse=(ss-r-c+g)/((n-1)*2)
    vals=(msr-mse)/(msr+2*mse+3*(msc-mse)/n)
    assert np.isfinite(vals).all()
    return dict(targets=n,icc=vals[0],low=np.quantile(vals[1:],.025),high=np.quantile(vals[1:],.975))

def changes(x):
    return np.concatenate([np.diff(x,axis=-1),x[...,3:]-x[...,:1]],axis=-1)

def rates(x):
    diff=changes(x)>0
    return np.concatenate([diff[...,:3].all(-1,keepdims=True),diff],-1).mean(-2)

def structure(x):
    r=x-x.mean(axis=2,keepdims=True)
    cov=np.einsum('pisl,pisk->plk',r,r)/(x.shape[1]*2)
    cov=np.concatenate([cov,cov.mean(0,keepdims=True)])
    sd=np.sqrt(np.diagonal(cov,axis1=1,axis2=2))
    corr=cov/sd[:,:,None]/sd[:,None,:]
    return sd,corr

def direct(end,full,pairs,out):
    w=np.vstack([np.ones(50),np.random.default_rng(20260724).multinomial(50,[.02]*50,BOOT)])
    reliability=[]; gain=[]; direction=[]; means=[]; noise=[]; strict=[]; scatter=[]
    for metric,m in zip(NAMES,M):
        for batch,df in [('historical',end),('current',full)]:
            x=tensor(df,m)
            fields=(['L1','L4'] if batch=='historical' else LEVELS)
            cols={name:x[...,j] for j,name in enumerate(fields)}
            cols['endpoints']=np.concatenate([x[...,0],x[...,-1]],0)
            steps=STEPS[-1:] if batch=='historical' else STEPS
            for s in steps:
                a,b=s.split('-')
                y=cols[s]=cols[a]-cols[b]
                for i,seed in enumerate(SEEDS):
                    gain.append([batch,metric,s,seed,y[:,:,i].mean(),(y[:,:,i]>0).mean()])
                    for (enc,gen),part in zip(pairs,y):
                        means.append([batch,metric,s,enc,gen,seed,part[:,i].mean()])
                cnt=np.bincount((y>0).sum(2).ravel(),minlength=4)
                direction.append([batch,metric,s,*cnt,((y.min(2)<0)&(y.max(2)>0)).sum(),(y==0).sum()])
            for name,y in cols.items():
                reliability.append(dict(batch=batch,metric=metric,quantity=name,**icc(y,w)))
            sd,rho=structure(x)
            for i,(enc,gen) in enumerate(pairs+[('all','all')]):
                row=dict(batch=batch,metric=metric,encoder=enc,generator=gen)
                for j,l in enumerate(fields):
                    row['sd_'+l]=sd[i,j]
                    for k in range(j+1,len(fields)):
                        row['rho_'+l+'_'+fields[k]]=rho[i,j,k]
                noise.append(row)
            if batch=='current':
                idx=df[KEY].drop_duplicates().sort_values(KEY)
                for key,delta in zip(idx.itertuples(index=False,name=None),cols['L4-L1'].reshape(-1,3),strict=True):
                    scatter.append([metric,*key,*delta])
                flat=x.reshape(800,3,4)
                single=rates(flat.transpose(1,0,2))
                for s,v in zip([*SEEDS,'single_average','averaged_scores'],[*single,single.mean(0),rates(flat.mean(1))]):
                    strict.append([metric,s,*v])
    for name,vals,headers in [
      ('gains',gain,['step','seed','mean','positive']),
      ('pair_means',means,['step','encoder','generator','seed','mean']),
      ('direction',direction,['step','n0','n1','n2','n3','mixed_sign','ties'])]:
        pd.DataFrame(vals,columns=['batch','metric',*headers]).to_csv(out/(name+'.csv'),index=False)
    pd.DataFrame(reliability).to_csv(out/'icc.csv',index=False)
    pd.DataFrame(noise).to_csv(out/'noise.csv',index=False)
    pd.DataFrame(strict,columns=['metric','seed',*QUANT]).to_csv(out/'monotonic.csv',index=False)
    pd.DataFrame(scatter,columns=['metric',*KEY,*map(str,SEEDS)]).to_csv(out/'scatter.csv',index=False)

def models(x,obs):
    sd,r=structure(x)
    endpoint=list(zip(sd[:,0],sd[:,3],r[:,0,3]))
    pool=endpoint[-1]
    glob=any(t[2]<0 for t in endpoint[:-1])
    means=obs.mean(1)
    shape=(means-means[:,:1])/(means[:,3:]-means[:,:1])
    assert np.isfinite(shape).all()
    for name in ['empirical','B0',*[f'S{i}' for i in range(1,10)],*CONTROLS,'S10a','S10b']:
        diag=name.startswith('S10')
        factor=[];amp=[];sds=[]
        for i,t in enumerate(endpoint[:-1]):
            if name=='empirical':
                s,rho,L=sd[i],t[2],np.linalg.cholesky(r[i])
            else:
                s,rho,_,L=parameters(t,pool,'B0' if diag else name,glob)
            a=latent_amplitude(obs[i],s,rho)[0]
            if diag:
                a=np.where(a>0,a,1e-6 if name=='S10a' else np.maximum(abs(a),1e-6))
            factor.append(L);amp.append(a);sds.append(s)
        fallback=diag and not (np.diff(shape,axis=1)>0).all()
        profile=np.broadcast_to(np.linspace(0,1,4),shape.shape) if fallback else shape
        latent=obs[:,:,:1]+np.array(amp)[:,:,None]*profile[:,None,:]
        failures=int((np.diff(latent,axis=-1)<=0).any(-1).sum())
        assert not diag or not failures
        yield name,latent,np.stack(factor),np.stack(sds),fallback,failures,glob

def simulations(hist,full,out):
    results=[]
    for ns,frame in [(500,hist),(50,full[full.generation_seed==2026])]:
        for m,label in zip(M,NAMES):
            obs=tensor(frame,m)[:,:,0,:]
            x=tensor(full,m)
            observed=rates(obs.reshape(-1,4))
            print('simulation',ns,label,flush=True)
            experiments=list(models(x,obs))
            rng=np.random.default_rng(0)
            draws={e[0]:[] for e in experiments}
            for j in range(0,DRAWS,20):
                n=min(20,DRAWS-j)
                z=rng.normal(size=(n,16,ns,4))
                for name,latent,L,sds,*_ in experiments:
                    if name.startswith('S10'):noise=shared
                    else:
                        noise=np.einsum('rpni,pji->rpnj',z,L,optimize=True)*sds[None,:,None,:]
                        if name=='B0':shared=noise
                    draws[name].append(rates((latent[None]+noise).reshape(n,-1,4)))
            for name,_,_,_,fallback,failures,glob in experiments:
                v=np.vstack(draws[name])
                mu=v.mean(0);lo,hi=np.quantile(v,[.025,.975],axis=0)
                for j,q in enumerate(QUANT):
                    results.append(dict(target=ns,metric=label,setting=name,quantity=q,observed=observed[j],
                        simulated=mu[j],p025=lo[j],p975=hi[j],E=(1-mu[j])/(1-observed[j]) if j==0 else None,
                        n=DRAWS,shape_fallback=fallback,latent_not_strict=failures,ar_global=glob and name.startswith(('S8','S9'))))
    pd.DataFrame(results).to_csv(out/'simulation.csv',index=False)

def environment(hist,end,full,offset,out):
    old=pd.concat([hist[hist.image_id.isin(end.image_id)],end[end.generation_seed!=2026]])
    p=old.merge(full,on=C,validate='one_to_one',suffixes=('_old','_new'))
    assert len(p)==6400
    w=np.random.default_rng(20260724).multinomial(50,[.02]*50,BOOT)/50
    rows=[]
    for m,label in zip(M,NAMES):
        p[label]=p[m+'_new']-p[m+'_old']
        for gen in sorted(p.decoder_name.unique())+['overall']:
            g=p if gen=='overall' else p[p.decoder_name==gen]
            prior=offset[(offset.generator==gen)&(offset.metric==label)].iloc[0]
            def record(level,seed,v):
                assert len(v)==50 and np.isfinite(v).all()
                lo,hi=np.quantile(w@v,[.025,.975])
                rows.append(dict(metric=label,generator=gen,level=level,seed=seed,delta=v.mean(),low=lo,high=hi,
                    old_X6=prior.point,old_low=prior.ci_low,old_high=prior.ci_high))
            for seed,b in g.groupby('generation_seed'):
                v=b.groupby(['image_id','prompt_level'])[label].mean().unstack()
                for l in v.columns:record(l,seed,v[l].values)
                record('L4-L1',seed,(v.L4-v.L1).values)
                if seed==2026:
                    record('L3-L4',seed,(v.L3-v.L4).values)
                    for enc,h in b.groupby('encoder_name'):
                        record('L4:'+enc,seed,h[h.prompt_level=='L4'].groupby('image_id')[label].mean().values)
            v=g[g.prompt_level.isin(['L1','L4'])].groupby(['image_id','prompt_level'])[label].mean().unstack()
            record('L4-L1','mean3',(v.L4-v.L1).values)
    pd.DataFrame(rows).to_csv(out/'environment.csv',index=False)
    p[C+NAMES].to_csv(out/'paired_deltas.csv',index=False)

def run(src,out):
    out.mkdir(parents=True,exist_ok=True)
    hist,end,full,offset=inputs(src)
    pairs=sorted(set(zip(full.encoder_name,full.decoder_name)))
    print('01 validated 9600; 02–07 gains, ICC, signs, SD/correlation, monotonicity',flush=True)
    direct(end,full,pairs,out)
    print('08–10 empirical covariance, scenarios and 50-source simulation',flush=True)
    simulations(hist,full,out)
    print('11–12 paired batches and X6 check',flush=True)
    environment(hist,end,full,offset,out)

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
