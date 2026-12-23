import sys; sys.path.insert(0,__file__.rsplit('/',1)[0])
from dev import run
base=dict(loss='pl',lr=0.01,bs=64,epochs=60,k=0)
w=sys.argv[1]
if w=='scorer_ds':
    run('A1c_ds_plus_3metrics',[dict(base,cols=[0,4,5,14],lam=l) for l in (1.0,0.1,0.01,0.001)])
if w=='lin14':
    run('A1_lin_pl_rerun',[dict(base,cols=list(range(14)),lam=l) for l in (1.0,0.1,0.01,0.001)])
if w=='mlp':
    b=dict(base,lr=1e-3,bs=64,cols=list(range(14)),k=16,branches=['ds0','ds1','ds2','dino','clip'],hidden=[64],act='gelu',drop=0.2,lam=0.001)
    run('A2_mlp_pl',[dict(b,wd=x) for x in (0.01,0.1,1.0)])
