import sys; sys.path.insert(0,__file__.rsplit('/',1)[0])
from dev import run
base=dict(loss='pl',lr=0.01,bs=64,epochs=60,k=0)
which=sys.argv[1]
if which=='lin':
    run('A1_lin_pl',[dict(base,lam=l) for l in (1.0,0.1,0.01,0.001)])
if which=='linpair':
    run('A1b_lin_pair',[dict(base,loss='pair',lam=l) for l in (1.0,0.1,0.01,0.001)])
if which=='mlp':
    b=dict(base,lr=1e-3,k=16,branches=['ds0','ds1','ds2','dino','clip'],hidden=[64],act='gelu',drop=0.2,lam=0.01)
    run('A2_mlp_pl',[dict(b,wd=w) for w in (0.01,0.1,1.0)])
