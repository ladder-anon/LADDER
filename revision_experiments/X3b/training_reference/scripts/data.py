from pathlib import Path
import glob, numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT.parent
DS=np.load(RUN/'X2_dreamsim/outputs/tables/dreamsim_embeddings.npz')
DSIDX=pd.Index(DS['paths'])
DSE=DS['embedding'].astype(np.float32)
CH=[(0,768),(768,1280),(1280,1792)]

def ds_pair(orig,gen):
    a=DSE[DSIDX.get_indexer(orig)]; b=DSE[DSIDX.get_indexer(gen)]
    assert (DSIDX.get_indexer(orig)>=0).all() and (DSIDX.get_indexer(gen)>=0).all()
    return np.stack([a,b],1)

def scalars(ds,dino,clip,perc,patch):
    def cos(x): return (x[:,0]*x[:,1]).sum(-1)/np.linalg.norm(x[:,0],axis=-1)/np.linalg.norm(x[:,1],axis=-1)
    s=[cos(ds)]+[cos(ds[:,:,a:b]) for a,b in CH]+[cos(dino),cos(clip)]
    return np.column_stack(s+[-perc,patch,-perc.sum(1,keepdims=True)]).astype(np.float32)

def l4():
    u=pd.read_csv(ROOT/'data/unique_candidates.csv')
    f=np.load(ROOT/'features/l4.npz'); assert (f['idx']==u.idx).all()
    p=np.load(ROOT/'features/patch.npz'); assert (p['idx']==u.idx).all()
    ds=ds_pair(u.original_path,u.generated_path)
    c=pd.read_csv(ROOT/'data/train_candidates.csv')
    ref=c.drop_duplicates('idx').set_index('idx').sort_index()
    assert np.allclose(scalars(ds,f['dino'],f['clip'],f['perceptual'],p['patch'])[:,0],ref['DreamSim-Q'],atol=1e-4)
    X=dict(ds=ds,dino=f['dino'],clip=f['clip'],scal=scalars(ds,f['dino'],f['clip'],f['perceptual'],p['patch']))
    tasks=c.sort_values(['task_id','rank1']).groupby('task_id').idx.apply(list)
    T=np.array(tasks.tolist()); img=c.drop_duplicates('task_id').set_index('task_id').loc[tasks.index,'image_id'].values
    fold=u.fold.values
    return u,X,T,img,fold

def cross():
    a=pd.read_csv(ROOT/'data/crosslevel_panel.csv')
    sh=[np.load(s) for s in sorted(glob.glob(str(ROOT/'features/crosslevel/shard_*.npz')))]
    idx=np.concatenate([z['idx'] for z in sh]); assert (idx==np.arange(432)).all()
    g=lambda k: np.concatenate([z[k] for z in sh])
    ds=ds_pair(a.original_path,a.generated_path)
    sc=scalars(ds,g('dino'),g('clip'),g('perceptual'),g('patch'))
    assert np.allclose(sc[:,0],a['DreamSim-Q'],atol=1e-4)
    return a,dict(ds=ds,dino=g('dino'),clip=g('clip'),scal=sc)
