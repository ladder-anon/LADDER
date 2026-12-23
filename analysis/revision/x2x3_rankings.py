from itertools import combinations
import sys
from pathlib import Path
import json

import numpy as np
import pandas as pd

from package_common import MET, NAMES, KEY, HUMAN, JUDGE, read
import common

OUT=Path("reproduction/X3")
OUT.mkdir(parents=True,exist_ok=True)
TAB=OUT
SEED=20260724
BASE_METHODS=['CLIP','DINOv2','LPIPS-Q','equal3','scorer']
PANELS={'crosslevel27':27,'crosslevel30':30,'calibration100':100}
REFS=['author','user2','user3','consensus3','consensus_non_author']
RANK_COLS={'author':'rank1','user2':'rank2','user3':'rank3'}
PAIR=np.array(list(combinations(range(4),2)))

def method_rows(frame,methods,refs,panel):
    images=pd.read_csv(OUT/f'bootstrap_source_ids_{panel}.csv').image_id.to_list()
    draws=np.load(OUT/f'bootstrap_indices_{panel}.npy')
    assert len(draws)==2000 and sorted(frame.image_id.unique())==images
    groups=frame.sort_values(['task_id','candidate_id']).groupby('task_id',sort=True)
    assert (groups.size()==4).all() and not frame.duplicated(['task_id','candidate_id']).any()
    order=frame.sort_values(['task_id','candidate_id'])
    image_index=pd.Index(images).get_indexer(order.image_id.to_numpy()[::4])
    def signs(col):
        vals=order[col].to_numpy(dtype=float).reshape(-1,4)
        assert np.isfinite(vals).all(),col
        return np.sign(vals[:,PAIR[:,0]]-vals[:,PAIR[:,1]])
    scores={m:signs(m) for m in methods}
    rows=[]
    deltas=[]
    for ref,col in refs.items():
        expected=-signs(col)
        eligible=expected!=0
        per_image_n=np.bincount(image_index,weights=eligible.sum(axis=1),minlength=len(images))
        per_boot_n=per_image_n[draws].sum(axis=1)
        estim={}
        for method,pred in scores.items():
            credit=np.where(pred==0,.5,pred==expected)*eligible
            p=np.bincount(image_index,weights=credit.sum(axis=1),minlength=len(images))
            point=p.sum()/per_image_n.sum()
            sample=p[draws].sum(axis=1)/per_boot_n
            estim[method]=(point,sample)
            rows.append(dict(panel=panel,reference=ref,method=method,images=len(images),tasks=len(groups),
                             pairs=int(per_image_n.sum()),points=point,low=np.quantile(sample,.025),high=np.quantile(sample,.975)))
        if panel=='calibration100' and 'scorer' in estim and ref=='author':
            best=max(NAMES,key=lambda m:estim[m][0])
            targets=[('scorer',n) for n in ['Judge','equal3',best] if n in estim]
        else:
            targets=[]
        if 'DreamSim-Q' in estim:
            targets += [('DreamSim-Q',m) for m in methods if m!='DreamSim-Q']
        for lhs,rhs in targets:
            lv,ls=estim[lhs]
            rv,rs=estim[rhs]
            lo,hi=np.quantile(ls-rs,[.025,.975])
            deltas.append(dict(panel=panel,reference=ref,method=lhs,comparator=rhs,images=len(images),tasks=len(groups),
                               pairs=int(per_image_n.sum()),difference=lv-rv,low=lo,high=hi,
                               note='Exploratory; not selection-adjusted.' if panel=='calibration100' and lhs=='scorer' and rhs in NAMES else ''))
    return rows,deltas

def save_draws(panel,frame):
    ids=sorted(frame.image_id.unique())
    assert len(ids)==PANELS[panel]
    pd.DataFrame({'image_id':ids}).to_csv(OUT/f'bootstrap_source_ids_{panel}.csv',index=False)
    rng=np.random.default_rng(SEED)
    np.save(OUT/f'bootstrap_indices_{panel}.npy',rng.integers(len(ids),size=(2000,len(ids))))

def judge_scores(manifest,result,id_cols):
    orders={r['task_id']:json.loads(r['ranking_json']) for r in read(result)}
    j=pd.read_csv(manifest,dtype={'task_id':str,'candidate_id':str})
    j['Judge']=[4-orders[tid].index(label) for tid,label in zip(j.task_id,j.display_label,strict=True)]
    return j[id_cols+['Judge']]

def prepare():
    x=Path("annotations")
    feature=pd.read_csv("metrics/full_benchmark_diagnostic_scores.csv")
    fmodel=json.loads((x/'scorer_weights.json').read_text())
    features=fmodel['feature_names']
    w=dict(zip(features,fmodel['weights'],strict=True))
    assert isinstance(w,dict) and abs(sum(w.values())-1)<1e-6
    z=(feature[features]-pd.Series(fmodel['feature_means']))/pd.Series(fmodel['feature_stds'])
    feature['scorer']=z[features] @ pd.Series(w).reindex(features)
    feature['equal3']=z[MET].mean(axis=1)
    fields=['scorer','equal3',*MET]
    a=pd.read_csv(x/'crosslevel_tasks.csv').rename(columns={'hidden_prompt_level':'prompt_level'})
    for i in range(1,4):
        ann=pd.read_csv(x/f'Annotator_{chr(64+i)}_crosslevel.csv')
        a=a.merge(ann[['task_id','hidden_prompt_level','human_rank']].rename(columns={
            'hidden_prompt_level':'prompt_level','human_rank':f'rank{i}'}),on=['task_id','prompt_level'],validate='one_to_one')
    a=a.merge(feature[KEY+fields],on=KEY,validate='one_to_one').rename(columns=dict(zip(MET,NAMES)))
    a=a.rename(columns={'prompt_level':'candidate_id'})
    assert len(a)==480
    a['consensus3']=a[['rank1','rank2','rank3']].mean(axis=1)
    a['consensus_non_author']=a[['rank2','rank3']].mean(axis=1)
    for i in range(1,4):
        a[f'leave{i}']=a[[f'rank{k}' for k in range(1,4) if k!=i]].mean(axis=1)
        a[f'Human_{i}']=-a[f'rank{i}']
    jpaths=JUDGE['judge_crosslevel_6400']
    j=judge_scores(*jpaths,['image_id','encoder_name','decoder_name','hidden_prompt_level'])
    j=j.rename(columns={'hidden_prompt_level':'candidate_id'})
    ids=set(pd.read_csv(Path('source_ids/cross_level_nonoverlap_27.csv')).image_id)
    c=a[a.image_id.isin(ids)].merge(j,on=['image_id','encoder_name','decoder_name','candidate_id'],validate='one_to_one')
    assert len(c)==432 and c.task_id.nunique()==108
    tasks=common.read_human_ranking_csv(HUMAN,user_id='Annotator_A',prompt_level='L4')
    a_fold={r['image_id']:int(r['fold']) for r in read(x/'fold_assignments.csv')}
    weights={(int(r['fold']),r['feature']):float(r['weight']) for r in read(x/'fold_weights.csv')}
    historical=pd.read_csv(x/'fold_metrics.csv').set_index('fold')
    cols={'pairwise_accuracy':'learned_test_pairwise_accuracy','mean_srcc':'learned_test_mean_srcc',
          'mean_kendall_tau':'learned_test_mean_kendall_tau','top1_agreement':'learned_test_top1_agreement'}
    cal=[]
    diagnostics=[]
    stats=[]
    for i in sorted(set(a_fold.values())):
        train=[t for t in tasks if a_fold[t.image_id]!=i]
        test=[t for t in tasks if a_fold[t.image_id]==i]
        train_ids={t.image_id for t in train}
        test_ids={t.image_id for t in test}
        assert not train_ids&test_ids and len(train_ids)==80 and len(test_ids)==20
        ms,ss=common.standardization_stats([c for t in train for c in t.candidates],features)
        ws=[weights[i,f] for f in features]
        result=common.task_metric_summary(test,features,ms,ss,ws)
        for k,label in cols.items():
            baseline=historical.loc[i,label]
            diagnostics.append(dict(fold=i,metric=k,archived=baseline,reproduced=result[k],matches=abs(baseline-result[k])<1e-8))
        stats.extend(dict(fold=i,feature=f,train_images=80,test_images=20,mean=ms[f],sd=ss[f],weight=weights[i,f]) for f in features)
        for t in test:
            for q in t.candidates:
                z={f:(q.features[f]-ms[f])/ss[f] for f in MET}
                cal.append(dict(task_id=t.task_id,candidate_id=q.row_id,image_id=t.image_id,fold=i,
                                rank1=q.human_rank,original_path=q.original_path,generated_path=q.generated_path,
                                scorer=common.score_candidate(q,features,ms,ss,ws),equal3=np.mean(list(z.values())),
                                **{name:q.features[f] for name,f in zip(NAMES,MET)}))
    pd.DataFrame(stats).to_csv(TAB/'oof_training_fold_parameters.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(TAB/'oof_fold_archive_audit.csv',index=False)
    audit=pd.DataFrame(diagnostics)
    assert audit.matches.all(), 'OOF predictions do not match the archived fold metrics'
    cal=pd.DataFrame(cal)
    jpaths=JUDGE['judge_calibration_1200']
    cal=cal.merge(judge_scores(*jpaths,['image_id','task_id','candidate_id']),on=['image_id','task_id','candidate_id'],validate='one_to_one')
    assert len(cal)==4800 and cal.task_id.nunique()==1200
    outs={'crosslevel27':c,'crosslevel30':a,'calibration100':cal}
    for panel, df in outs.items():
        save_draws(panel,df)
        df.to_csv(TAB/f'candidates_{panel}.csv',index=False)

def run(dream=None):
    all_rows=[]
    deltas=[]
    for panel in PANELS:
        frame=pd.read_csv(TAB/f'candidates_{panel}.csv',dtype={'candidate_id':str,'task_id':str})
        refs={'author':'rank1'} if panel=='calibration100' else RANK_COLS|{'consensus3':'consensus3','consensus_non_author':'consensus_non_author'}
        if panel!='calibration100' and dream is None:
            refs.update({f'leave_one_{i}':f'leave{i}' for i in range(1,4)})
        methods=BASE_METHODS+(['Judge'] if panel!='crosslevel30' else [])
        if dream is not None:
            frame=frame.merge(dream[['original_path','generated_path','DreamSim-Q']],validate='many_to_one',on=['original_path','generated_path'])
            assert len(frame)==(4800 if panel=='calibration100' else (432 if panel=='crosslevel27' else 480))
            methods+=['DreamSim-Q']
        rows,ds=method_rows(frame,methods,refs,panel)
        all_rows+=rows
        deltas+=ds
        if panel!='calibration100' and dream is None:
            for i in range(1,4):
                rs,_=method_rows(frame,[f'Human_{i}'],{f'leave_one_{i}':f'leave{i}'},panel)
                all_rows+=rs
            for i,j in combinations(range(1,4),2):
                rs,_=method_rows(frame,[f'Human_{i}'],{f'annotator_{j}':f'rank{j}'},panel)
                all_rows+=rs
    return pd.DataFrame(all_rows),pd.DataFrame(deltas)

if __name__=='__main__':
    prepare()
    agreement, contrasts=run()
    agreement.to_csv(TAB/'ranking_agreement.csv',index=False)
    contrasts.to_csv(TAB/'table8_paired_differences.csv',index=False)
    table7=agreement[agreement.panel.str.startswith('crosslevel')].copy()
    table7['display']=table7.apply(lambda r: f"{r.points:.3f} [{r.low:.3f}, {r.high:.3f}]",axis=1)
    wide=table7.pivot(index=['panel','reference'],columns='method',values='display')
    wide.fillna('—').to_csv(TAB/'table7_locked_protocol_display.csv')

    dream_path = Path("revision_experiments/X2/tables/dreamsim_pair_scores.csv")
    dream = pd.read_csv(dream_path,dtype={"DreamSim-Q":"float32","distance":"float32"})
    agreement, contrasts = run(dream=dream)
    agreement[agreement.method=="DreamSim-Q"].to_csv(TAB/"dreamsim_agreement.csv",index=False)
    contrasts[contrasts.method=="DreamSim-Q"].to_csv(TAB/"dreamsim_paired_differences.csv",index=False)
