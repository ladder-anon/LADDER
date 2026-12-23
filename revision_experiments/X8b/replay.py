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
from collections import Counter, defaultdict
X=ROOT.parent/'X8'
Y=ROOT.parent/'X11'
METRICS=('clip_I_G_global','dino_I_G_global','lpips_I_G_global_quality')
NAMES=('CLIP','DINOv2','LPIPS-Q')
DESCS={'qwen-vl_chat_qwen-vl':'qwen','internvl_chat_internvl':'internvl'}
STEPS=('L1_L2','L2_L3','L3_L4','L4_L5','L5_L6')
COMMON=('added','new_grounded','new_errors','new_unverifiable','replacements','reverse_unclear')
EXTRA=('checkable','nonvisual','repeated','increment_supported','increment_errors','increment_unverifiable',
       'novelty_rate','repetition_rate','conflict_rate','unclear_rate','new_supported_rate','new_error_rate',
       'new_unverifiable_rate','increment_error_rate')
SCORES=('clip_gain','dino_gain','lpips_q_gain')


def ratio(n,d):
    return n/d if d else None


def unpack(keys,answers):
    labeled=[]; detailed=[]; control=[]
    for entry in keys['records']:
        r={k:entry[k] for k in ('source','describer','model','group','words','empty','flags')}
        visual={}; rel={}; facts={}; nonvisual=0
        if not r['empty']:
            x=answers['extract'][entry['extract']]
            facts={f['fid']:f for f in x['facts'] if f['checkable']}
            nonvisual=len(x['facts'])-len(facts)
            visual={v['fid']:v for v in answers['verify'][entry['verify']]['judgments']}
            rel={m['fid']:m for m in answers['match'][entry['match']]['matches']}
            check(set(visual)==set(rel)==set(facts),'unmatched fact keys')
        else:
            check(r['words']==0 and all(entry[k] is None for k in ('extract','verify','match')),'invalid empty position')
        for fid,f in facts.items():
            detailed.append(dict(source=r['source'],describer=r['describer'],group=r['group'],extract_id=entry['extract'],
                                 match_id=entry['match'],**f,visual=visual[fid]['label'],evidence=visual[fid]['evidence'],
                                 relation=rel[fid]['label'],links=';'.join(rel[fid]['links']),reason=rel[fid]['reason']))
        m=Counter(a['label'] for a in rel.values())
        v=Counter(a['label'] for a in visual.values())
        add=Counter(visual[f]['label'] for f in rel if rel[f]['label']=='absent')
        n=len(facts); a=m['absent']
        check(a==sum(add.values()) and n==sum(m.values())==sum(v.values()),'counts')
        r.update(added=a,new_grounded=add['supported'],new_errors=add['contradicted'],new_unverifiable=add['unverifiable'],
                 replacements=m['conflict'],reverse_unclear=m['unclear'],checkable=n,nonvisual=nonvisual,repeated=m['entailed'],
                 increment_supported=v['supported'],increment_errors=v['contradicted'],increment_unverifiable=v['unverifiable'],
                 novelty_rate=ratio(a,n),repetition_rate=ratio(m['entailed'],n),conflict_rate=ratio(m['conflict'],n),
                 unclear_rate=ratio(m['unclear'],n),new_supported_rate=ratio(add['supported'],a),
                 new_error_rate=ratio(add['contradicted'],a),new_unverifiable_rate=ratio(add['unverifiable'],a),
                 increment_error_rate=ratio(v['contradicted'],n))
        labeled.append(r)
    for i,(kind,expected) in keys['controls'].items():
        label=answers['match'][i]['matches'][0]['label']
        control.append(dict(id=i,category=kind,expected=expected,observed=label,correct=int(label==expected)))
    return labeled,detailed,control


def comparison(extensions):
    models={r['model']:r['describer'] for r in extensions}
    base=[]
    for r in rows(X/'outputs/primary/primary_transition.csv'):
        if r['describer'] in models and r['group'] in STEPS[:3]:
            base.append(dict(source=r['source'],describer=models[r['describer']],model=r['describer'],
                             group=r['group'],**{k:int(r[k]) for k in COMMON}))
    trajectory=defaultdict(dict)
    for r in rows(Y/'outputs/tables/paired_L1_L6.csv'):
        key=(r['image_id'],r['encoder_name'],r['prompt_level'])
        sub=(r['decoder_name'],r['generation_seed'])
        check(sub not in trajectory[key],'duplicate model/seed')
        trajectory[key][sub]=(int(r['words']),*[float(r[m]) for m in METRICS])
    grid={(g,str(s)) for g in ('qwen','zimage','ernie','flux') for s in (2026,2027,2028)}
    check(len(trajectory)==600 and all(set(v)==grid for v in trajectory.values()),'X11 grid')
    paired=[];seen=set()
    for r in base+extensions:
        a,b=r['group'].split('_')
        source=(r['source'],r['describer'])
        check(source+(a,b) not in seen,'duplicate step')
        seen.add(source+(a,b))
        x,y=trajectory[source+(a,)],trajectory[source+(b,)]
        diff=np.array([y[k] for k in sorted(grid)])-np.array([x[k] for k in sorted(grid)])
        check(np.isfinite(diff).all() and np.ptp(diff[:,0])==0,'invalid score or word count')
        if 'words' in r:
            check(diff[0,0]==r['words'],'increment word count')
            if r['empty']:
                check(not diff.any(),'empty delta changed score')
        paired.append(dict(source=r['source'],describer=r['describer'],model=r['model'],group=r['group'],
                           words=int(diff[0,0]),**{k:r[k] for k in COMMON},**dict(zip(SCORES,diff.mean(0)[1:]))))
    check(len(paired)==500 and Counter(r['group'] for r in paired)==dict.fromkeys(STEPS,100),'paired coverage')
    ref={(r['contrast'],r['metric']):r for r in rows(Y/'outputs/tables/paired_gains.csv') if r['scope']=='all'}
    for step in STEPS:
        a,b=step.split('_')
        sub=[r for r in paired if r['group']==step]
        for name,key in zip(NAMES,SCORES):
            target=ref[b+'-'+a,name]
            for metric,col in [(key,'mean'),('words','mean_added_words')]:
                check(math.isclose(np.mean([r[metric] for r in sub]),float(target[col]),abs_tol=1e-10),'X11 cross-check '+step)
    return paired


def summarize(extensions,paired):
    stats=[]; cache={}
    def block(data,metrics,scope):
        for step in STEPS:
            if not any(r['group']==step for r in data):
                continue
            for model in ['all']+sorted({r['model'] for r in data}):
                sub=[r for r in data if r['group']==step and (model=='all' or model==r['model'])]
                for metric in metrics:
                    by=defaultdict(list)
                    for r in sub:
                        if r[metric] is not None:
                            by[r['source']].append(r[metric])
                    n=len(by); mean=lo=hi=None
                    if n:
                        vals=np.array([np.mean(by[i]) for i in sorted(by)])
                        if n not in cache:
                            cache[n]=np.random.default_rng(2026).integers(n,size=(2000,n))
                        mean=vals.mean()
                        lo,hi=np.quantile(vals[cache[n]].mean(1),[.025,.975])
                    stats.append(dict(scope=scope,group=step,model=model,measure=metric,total=len(sub),
                                      valid=sum(map(len,by.values())),sources=n,mean=mean,low=lo,high=hi))
    block(paired,('words',*COMMON,*SCORES),'all')
    block(extensions,EXTRA,'all')
    block([r for r in extensions if not r['empty']],('words',*COMMON,*EXTRA),'nonempty_only')
    return stats


keys=json.loads((ROOT/'inputs/keys.json').read_text())
answers=json.loads((ROOT/'inputs/answers.json').read_text())
ext,detail,ctrl=unpack(keys,answers)
paired=comparison(ext)
stats=summarize(ext,paired)
for name,data in [('increments',ext),('paired_steps',paired),('summary',stats),('controls',ctrl),('facts',detail)]:
    validate(ROOT/'outputs/primary'/(name+'.csv'),data)
