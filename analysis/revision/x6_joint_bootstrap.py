from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

from package_common import MET, NAMES, KEY

EXP = Path("reproduction/X6")
OUT = EXP
OUT.mkdir(parents=True,exist_ok=True)
rng_seed = 20260724
main=pd.read_csv("metrics/reconstruction_metrics.csv")
controls=pd.read_csv("metrics/control_scores.csv")
a=pd.read_csv("metrics/pipeline_consistency_differences.csv")
assert len(a)==48 and a.image_id.nunique()==46 and not a.duplicated(KEY[:-1]).any()
dc=controls[controls.condition=='DOCCI']
ids=sorted(main.image_id.unique())
pos=pd.Index(ids)
gens=sorted(dc.decoder_name.unique())
descs=sorted(main.encoder_name.unique())
assert len(dc)==2000 and len(gens)==len(descs)==4
raw_delta=dc.drop(columns='encoder_name').merge(main[main.prompt_level.isin(['L3','L4'])],on=['image_id','decoder_name'],suffixes=('_new','_old'))
for col in MET:
    raw_delta[col]=raw_delta[col+'_new']-raw_delta[col+'_old']
assert len(raw_delta)==16000 and not raw_delta.duplicated(KEY).any()
n=len(ids)
rng=np.random.default_rng(rng_seed)
simple=rng.integers(n,size=(2000,n))
simple=np.vstack([np.bincount(row,minlength=n) for row in simple])
cols=[f'{m}_difference' for m in NAMES]
gi={}
bad=np.zeros(2000,dtype=bool)
strata=[]
for g in gens:
    gi[g]=[]
    for d in descs:
        sub=a[(a.decoder_name==g)&(a.encoder_name==d)]
        j=pos.get_indexer(sub.image_id)
        assert len(j)==3 and (j>=0).all()
        empty=simple[:,j].sum(axis=1)==0
        bad|=empty
        strata.append(dict(generator=g,describer=d,cells=3,unique_images=sub.image_id.nunique(),empty_replicates=int(empty.sum())))
        gi[g].append((j,sub[cols].to_numpy()))
multiplier=bool(bad.any())
weights=np.random.default_rng(rng_seed).exponential(size=(2000,n)) if multiplier else simple
normalized=weights/weights.sum(axis=1,keepdims=True)
ordinary=simple/simple.sum(axis=1,keepdims=True)
np.save(OUT/'joint_source_weights.npy',weights)
pd.DataFrame({'image_id':ids}).to_csv(OUT/'joint_source_ids.csv',index=False)
pd.DataFrame(strata).to_csv(OUT/'audit_stratum_diagnostics.csv',index=False)
point_offset={}
boot_offset={}
for g, groups in gi.items():
    point_offset[g]=np.mean([y.mean(axis=0) for _,y in groups],axis=0)
    boot_offset[g]=np.mean([(weights[:,j] @ y)/weights[:,j].sum(axis=1,keepdims=True) for j,y in groups],axis=0)

def summary(point,boots,**keys):
    return [dict(keys,metric=m,point=p,ci_low=lo,ci_high=hi,draws=len(boots))
            for m,p,lo,hi in zip(NAMES,point,*np.quantile(boots,[.025,.975],axis=0),strict=True)]
def avg(mapping,gs):
    return np.mean([mapping[g] for g in gs],axis=0)
offsets=[]
for g in [*gens,'overall']:
    selected=gens if g=='overall' else [g]
    subset=a[a.decoder_name.isin(selected)]
    offsets+=summary(avg(point_offset,selected),avg(boot_offset,selected),generator=g,
                     cells=len(subset),source_images=subset.image_id.nunique())
pd.DataFrame(offsets).to_csv(OUT/'environment_offsets.csv',index=False)
scenarios=[]
detail=[]
for level in ('L3','L4'):
    for ds in ['equal_describer_mean',*descs]:
        data=raw_delta[raw_delta.prompt_level==level]
        if ds!='equal_describer_mean':
            data=data[data.encoder_name==ds]
        source_deltas={g:data[data.decoder_name==g].groupby('image_id')[MET].mean().reindex(ids).to_numpy()
                       for g in gens}
        assert all(np.isfinite(x).all() for x in source_deltas.values())
        for label,excluded,correction,propagate in [
            ('S1',False,False,False),('S2',False,True,False),('S3',False,True,True),
            ('S4',True,False,False),('S5',True,True,True)
        ]:
            if ds!='equal_describer_mean' and label not in ('S1','S3'):
                continue
            gs=[g for g in gens if not excluded or g!='qwen']
            values=avg(source_deltas,gs)
            posoffset=avg(point_offset,gs)
            used=normalized if propagate or (ds!='equal_describer_mean' and label=='S1') else ordinary
            point=values.mean(axis=0)-(posoffset if correction else 0)
            boots=used@values
            if correction:
                boots-=avg(boot_offset,gs) if propagate else posoffset
            rows=summary(point,boots,scenario=label,level=level,describer=ds,images=n,generators=len(gs),
                         method='Exp(1) source multiplier' if used is normalized and multiplier else 'ordinary source cluster')
            (scenarios if ds=='equal_describer_mean' else detail).extend(rows)
pd.DataFrame(scenarios).to_csv(OUT/'docci_sensitivity.csv',index=False)
pd.DataFrame(detail).to_csv(OUT/'docci_by_describer_fig_s7.csv',index=False)
(OUT/'bootstrap_diagnostics.json').write_text(json.dumps(dict(ordinary_invalid_draws=int(bad.sum()),positive_multiplier=multiplier,
    shared_source_images=46,total_draws=2000,audit_cells=48),indent=2)+'\n')
