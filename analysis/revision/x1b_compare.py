from collections import Counter
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
from PIL import Image

from package_common import MET, NAMES, KEY

out=Path("reproduction/X1b")
out.mkdir(parents=True,exist_ok=True)
raw=pd.read_csv("revision_experiments/X1/tables/per_image_metrics.csv")
all_controls=pd.read_csv("metrics/control_scores.csv")
scores=raw[raw.group.eq('ladder')&raw.level.isin(['L3','L4'])].rename(columns={
    'source_image_id':'image_id','generator':'decoder_name','describer':'encoder_name','level':'prompt_level'})
assert len(scores)==1600 and scores.metric_status.eq('valid').all() and not scores.duplicated(KEY).any()
ids=sorted(scores.image_id.unique())
docci=all_controls[all_controls.condition.eq('DOCCI') & all_controls.image_id.isin(ids)].set_index(['image_id','decoder_name'])
assert len(ids)==50 and len(docci)==200
original=all_controls[all_controls.condition.isin(['L3','L4'])].rename(columns={'condition':'prompt_level'})
original=original.set_index(KEY)
assert len(original)==1600
rng=np.random.default_rng(20260724)
draws=rng.integers(50,size=(2000,50))

def points(frame,**dim):
    values=frame.groupby('image_id')[MET].mean().reindex(ids).to_numpy()
    assert np.isfinite(values).all()
    estimates=values.mean(axis=0)
    lower,upper=np.quantile(values[draws].mean(axis=1),[.025,.975],axis=0)
    return [dict(dim,metric=m,point=p,low=l,high=h,images=50,bootstrap=2000,
                 evidentiary_scope='descriptive only; environment equivalence not verified') for m,p,l,h in zip(NAMES,estimates,lower,upper,strict=True)]
summary=[]
run_detail=[]
for lv in ['L3','L4']:
    s=scores[scores.prompt_level==lv]
    means=s.groupby(['image_id','decoder_name'])[MET].mean()
    diff=docci[MET]-means
    summary+=points(diff.reset_index(),contrast=f'DOCCI−RC1 {lv}')
    paired=s.set_index(KEY)[MET]-original.loc[s.set_index(KEY).index,MET]
    log=paired.reset_index()
    assert len(log)==800 and log[MET].notna().all().all()
    run_detail.append(log)
    for g,grp in log.groupby('decoder_name'):
        summary+=points(grp,contrast=f'RC1 minus Table 4 same-batch {lv}, {g}')
    summary+=points(log,contrast=f'RC1 minus Table 4 same-batch {lv}, pooled')
pd.DataFrame(summary).to_csv(out/'descriptive_contrasts.csv',index=False)
pd.concat(run_detail).to_csv(out/'table4_run_to_run_by_image.csv',index=False)

