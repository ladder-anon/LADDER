import os,subprocess,sys,hashlib,tempfile
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
E=root/'revision_experiments'
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(path,*args):
    subprocess.run([sys.executable,'-B',str(path),*args],check=True,cwd=path.parent)
def key(d):
    return d.set_index(['image_id','encoder_name','decoder_name','generation_seed','prompt_level']).sort_index()
cols=['clip_I_G_global','dino_I_G_global','lpips_I_G_global_quality']
if __name__=='__main__':
    ref={n:h for h,n in (r.split('  ',1) for r in (root/'MANIFEST.sha256').read_text().splitlines())}
    for n,h in ref.items():assert digest(root/n)==h,n
    print('PASS manifest',len(ref),flush=True)
    t=E/'X1/tables'
    a=pd.read_csv(t/'per_image_metrics.csv')
    means=pd.read_csv(t/'fig_prefix_control_level_means.csv')
    assert len(means)==12 and not means.duplicated(['level','metric_name']).any()
    for r in means.itertuples():
        q=a[(a.group=='ladder')&(a.level==r.level)]
        col=dict(zip(['CLIP','DINOv2','LPIPS-Q'],cols))[r.metric_name]
        assert len(q)==r.n==800
        np.testing.assert_allclose([q.word_count.mean(),q[col].mean()],[r.actual_mean_words,r.mean_metric],atol=1e-12,rtol=0)
    print('PASS RC1 level means: 12',flush=True)
    x=E/'X4b'
    full=key(pd.concat([pd.read_csv(x/f'inputs/{n}.csv') for n in ('rc1','new')]))
    assert len(full)==9600 and full.index.is_unique
    y=key(pd.read_csv(E/'X11/outputs/tables/paired_L1_L6.csv'))
    sub=y[y.index.get_level_values('prompt_level').isin(['L1','L2','L3','L4'])]
    assert len(sub)==4800
    np.testing.assert_allclose(sub[cols],full.loc[sub.index,cols],rtol=0,atol=1e-12)
    assert len(y[y.origin=='X11'])==2232 and y.index.is_unique
    print('PASS X11: 4800 baseline rows matched to X4b',flush=True)
    for n in ('X3b','X8','X11','X8b'):run(E/n/'replay.py')
    run(x/'replay_seedmean.py')
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)/'tables'
        run(x/'audit.py',x/'inputs',d)
        assert {p.name for p in d.iterdir()}=={p.name for p in (x/'tables').iterdir()}
        for f in sorted(d.iterdir()):
            if digest(f)!=digest(x/'tables'/f.name):
                pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(x/'tables'/f.name),atol=1e-12,rtol=1e-12)
            print('PASS X4b',f.name)
