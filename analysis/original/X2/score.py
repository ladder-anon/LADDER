from importlib.metadata import version
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

EXP=Path(__file__).resolve().parents[1]
RUN=EXP.parent
sys.stdout=(EXP/'logs/gpu.log').open('w',encoding='utf-8',buffering=1)
sys.stderr=sys.stdout
x3=RUN/'X3_scorer_validation'
sys.path.insert(0,str(x3/'scripts'))
import rankings

import torch
from torch.nn import functional as F
from dreamsim import dreamsim

ENV=Path(sys.prefix)
CACHE=ENV/'share/dreamsim_official'
OUT=EXP/'outputs/tables'
BATCH=24
COLUMNS=['original_path','generated_path']
files=[x3/'outputs/tables'/f'candidates_{p}.csv' for p in rankings.PANELS]
assert all(f.is_file() for f in files)
audit=pd.read_csv(x3/'outputs/tables/oof_fold_archive_audit.csv')
assert len(audit)==20 and audit.matches.all()
pairs=pd.concat([pd.read_csv(f,usecols=COLUMNS) for f in files]).drop_duplicates().reset_index(drop=True)
paths=sorted(set(pairs.original_path)|set(pairs.generated_path))
assert all(Path(p).is_file() for p in paths)
assert torch.cuda.is_available()
config=dict(package=version('dreamsim'),model='ensemble',preprocess='official supplied preprocessing function',
            weights_dir=str(CACHE),torch=torch.__version__,torchvision=version('torchvision'),
            device=torch.cuda.get_device_name(0),cuda=torch.version.cuda,batch=BATCH,
            directions='similarity = 1 - official distance')
(EXP/'config/dreamsim_runtime.json').write_text(json.dumps(config,indent=2)+'\n')
model,prep=dreamsim(pretrained=True,device='cuda',cache_dir=str(CACHE),dreamsim_type='ensemble')
weights=sorted(p for p in CACHE.rglob('*') if p.is_file() and (p.name.startswith('adapter_model') or p.suffix in {'.pth','.tar','.safetensors','.zip'}))
assert weights
hashes=[{'path':p,'sha256':rankings.digest(p),'size_bytes':p.stat().st_size} for p in weights]
pd.DataFrame(hashes).to_csv(EXP/'config/checkpoint_hashes.csv',index=False)

def load_image(path):
    with Image.open(path) as image:
        return prep(image)

checkpoint=OUT/'dreamsim_embeddings.npz'
if not checkpoint.is_file():
    embeddings=[]
    with torch.inference_mode(), (EXP/'logs/images_read.csv').open('w') as stream:
        import csv
        log=csv.writer(stream)
        log.writerow(['path'])
        for i in range(0,len(paths),BATCH):
            subset=paths[i:i+BATCH]
            batch=torch.cat([load_image(p) for p in subset]).cuda()
            log.writerows((p,) for p in subset)
            e=model.embed(batch).cpu().numpy()
            assert e.shape[0]==len(subset) and np.isfinite(e).all()
            embeddings.append(e)
            if i%(BATCH*10)==0:
                print(f'DreamSim embeddings {i+len(subset)}/{len(paths)}',flush=True)
        matrix=np.vstack(embeddings)
        np.savez_compressed(checkpoint,paths=np.asarray(paths),embedding=matrix)
else:
    archive=np.load(checkpoint,allow_pickle=False)
    assert archive['paths'].tolist()==paths
    matrix=archive['embedding']
idx=pd.Index(paths)
left=idx.get_indexer(pairs.original_path)
right=idx.get_indexer(pairs.generated_path)
assert (left>=0).all() and (right>=0).all()
values=F.cosine_similarity(torch.from_numpy(matrix[left]),torch.from_numpy(matrix[right]),dim=-1).numpy()
selection=np.linspace(0,len(pairs)-1,8,dtype=int)
with torch.inference_mode(), (EXP/'logs/validation_pairs_read.csv').open('w') as stream:
    import csv
    log=csv.writer(stream)
    log.writerow(COLUMNS)
    for i in selection:
        row=pairs.iloc[i]
        t1,t2=[load_image(row[c]).cuda() for c in COLUMNS]
        log.writerow([row[c] for c in COLUMNS])
        official=1-float(model(t1,t2).item())
        if abs(official-values[i])>1e-5:
            raise ValueError(f'Official DreamSim forward discrepancy at pair {i}: {official} vs {values[i]}')
pairs['DreamSim-Q']=values
pairs['distance']=1-values
pairs.to_csv(OUT/'dreamsim_pair_scores.csv',index=False)
agreement,contrasts=rankings.run(dream=pairs)
agreement[agreement.method=='DreamSim-Q'].to_csv(OUT/'dreamsim_agreement.csv',index=False)
contrasts[contrasts.method=='DreamSim-Q'].to_csv(OUT/'dreamsim_paired_differences.csv',index=False)
print(f'Completed {len(pairs)} distinct pairs, {len(paths)} image embeddings',flush=True)
