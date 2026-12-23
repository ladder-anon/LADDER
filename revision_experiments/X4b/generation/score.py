import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from preflight import CONTROL, GENERATORS, METRICS, ROOT, RUN, SOURCE, read_csv, require, write_csv
from run_generation import append, load_metadata

sys.path.insert(0,str(ROOT/"step6-evaluate"))
from evaluate_generation_metrics import ClipMetric, DinoMetric, LpipsMetric

NA="NA"
METRIC_NAMES=dict(zip(METRICS,("CLIP","DINOv2","LPIPS-Q")))


def rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def scorer():
    clip=ClipMetric("openai/clip-vit-large-patch14","cuda",True,True,20)
    dino=DinoMetric("facebook/dinov2-base","cuda",True,224,True,20)
    lpips=LpipsMetric("alex","cuda",224)

    def score(rows):
        a=[rgb(r["source_image_path"]) for r in rows]
        b=[rgb(r["output_path"]) for r in rows]
        c=clip.compute([r["prompt_text"] for r in rows],a,b)[0]
        d=dino.compute(a,b)
        p=lpips.compute(a,b)
        return [dict(zip(METRICS,(s,t,1-u))) for s,t,u in zip(c,d,p)]
    return score

from preflight import sha, workflow_for, RC, STEP3
from run_generation import verify_image
import os

def main():
    sources={r["image_id"]:r["source_image_path"] for r in read_csv(RC/"manifests/table4_50_sources.csv")}
    jobs=read_csv(RUN/'manifests/generation_jobs_full.csv')
    done=load_metadata()
    assert len(done)==len(jobs)==6416
    cache=RUN/'runtime/metrics'
    cache.mkdir(exist_ok=True)
    rc_paths={(x["source_image_id"],x["describer"],x["generator"],x["level"]):x["output_path"]
              for x in read_csv(RC/'analysis/per_image_metrics.csv') if x['group']=='ladder'}
    todo=[]
    checks=[]
    for r in jobs:
        key=r['job_id']
        path=Path(r['output_path'])
        cfg=json.loads((RC/f"configs/generators/{r['generator']}.json").read_text())
        graph=workflow_for(r,json.loads(Path(r['workflow']).read_text()),cfg)
        assert sha(path)==done[key]['output_sha256']
        verify_image(path.read_bytes(),graph,tuple(cfg['size']))
        item=dict(r,key=key,source_image_path=sources[r['source_image_id']])
        todo.append(item)
        if r['role']=='replay':
            hist=STEP3/'outputs'/r['describer']/r['level']/r['generator']
            if r['seed']!='2026':
                hist=hist/'seed_repeats'/('seed_'+r['seed'])
            hist=hist/(r['source_image_id']+'.png')
            with Image.open(hist) as im:
                old=json.loads(im.info['prompt'])
            old={k:v for k,v in old.items() if v['class_type']!='PreviewAny'}
            match_rc1=None
            if r['seed']=='2026':
                rc_path=rc_paths[tuple(r[k] for k in ('source_image_id','describer','generator','level'))]
                match_rc1=rgb(path).tobytes()==rgb(rc_path).tobytes()
            checks.append(dict(job_id=key,reference=str(hist),workflow_match=old==graph,rc1_pixels_match=match_rc1,
                               pixels_match=rgb(path).tobytes()==rgb(hist).tobytes()))
            todo.append(dict(item,key=key+'_historical',role='historical',output_path=str(hist)))
    write_csv(RUN/'outputs/tables/replay_checks.csv',checks)
    score=scorer()
    rows=[]
    for i in range(0,len(todo),8):
        batch=todo[i:i+8]
        pending=[x for x in batch if not (cache/(x['key']+'.json')).exists()]
        if pending:
            values=score(pending)
            for x,v in zip(pending,values,strict=True):
                assert all(math.isfinite(f) for f in v.values())
                tmp=cache/(x['key']+'.part')
                tmp.write_text(json.dumps(dict(**v,sha256=sha(Path(x['output_path'])))))
                tmp.replace(tmp.with_suffix('.json'))
        for x in batch:
            v=json.loads((cache/(x['key']+'.json')).read_text())
            assert v['sha256']==sha(Path(x['output_path']))
            rows.append(dict(image_id=x['source_image_id'],encoder_name=x['describer'],decoder_name=x['generator'],
                             prompt_level=x['level'],generation_seed=x['seed'],role=x['role'],job_id=x['key'],**v))
        if i%200==0 or len(rows)==len(todo):print(len(rows),len(todo),flush=True)
    write_csv(RUN/'outputs/tables/scored.csv',rows)

if __name__=='__main__':
    main()
