import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
DEV='cuda'
BR={'ds0':('ds',0,768),'ds1':('ds',768,1280),'ds2':('ds',1280,1792),'dino':('dino',0,768),'clip':('clip',0,768)}
ACT={'gelu':nn.GELU,'silu':nn.SiLU,'relu':nn.ReLU,'tanh':nn.Tanh}

def to_t(X):
    return {k:torch.tensor(v,device=DEV) for k,v in X.items()}

class Net(nn.Module):
    def __init__(s,c,stats):
        super().__init__()
        s.c=c
        s.register_buffer('mu',stats[0]); s.register_buffer('sd',stats[1])
        s.cols=list(c.get('cols',range(s.mu.numel())))
        assert s.cols[0]==0
        ns=len(s.cols)
        s.lin=nn.Linear(ns,1)
        w0=torch.zeros(1,ns); w0[0,0]=c.get('anchor',1.0)
        with torch.no_grad(): s.lin.weight.copy_(w0); s.lin.bias.zero_()
        s.register_buffer('w0',w0)
        s.mlp=None
        if c.get('k',0):
            k=c['k']; s.br=[b for b in c['branches']]
            s.proj=nn.ModuleDict({b:nn.Linear(BR[b][2]-BR[b][1],k,bias=False) for b in s.br})
            n=ns+2*k*len(s.br)
            layers=[]
            for h in c['hidden']:
                layers+=[nn.Linear(n,h),ACT[c['act']](),nn.Dropout(c['drop'])]; n=h
            last=nn.Linear(n,1); nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)
            s.mlp=nn.Sequential(*layers,last)
    def forward(s,X,idx):
        z=((X['scal'][idx]-s.mu)/s.sd)[...,s.cols]
        out=s.lin(z).squeeze(-1)
        if s.mlp is not None:
            v=[z]
            for b in s.br:
                key,a,e=BR[b]
                r,g=F.normalize(s.proj[b](X[key][idx][...,a:e]),dim=-1).unbind(-2)
                v+=[(r-g).abs(),r*g]
            out=out+s.mlp(torch.cat(v,-1)).squeeze(-1)
        return out

def stats_of(X,idx):
    z=X['scal'][idx]; return z.mean(0),z.std(0).clamp_min(1e-6)

def pl_loss(S):
    l=0
    for k in range(3):
        l=l+(torch.logsumexp(S[:,k:],1)-S[:,k])
    return l.mean()

def pair_loss(S):
    i,j=torch.triu_indices(4,4,1,device=S.device)
    return F.softplus(-(S[:,i]-S[:,j])).mean()

def task_acc(S):
    i,j=torch.triu_indices(4,4,1,device=S.device)
    d=S[:,i]-S[:,j]
    return (.5+.5*torch.sign(d)).mean().item()

def train(c,X,T,tr_tasks,seed,val_tasks=None,epochs=None):
    torch.manual_seed(seed)
    cand=torch.unique(T[tr_tasks].flatten())
    net=Net(c,stats_of(X,cand)).to(DEV)
    groups=[dict(params=net.lin.parameters(),weight_decay=0.0)]
    if net.mlp is not None:
        groups.append(dict(params=list(net.proj.parameters())+list(net.mlp.parameters()),weight_decay=c['wd']))
    opt=torch.optim.AdamW(groups,lr=c['lr'])
    E=epochs or c['epochs']
    hist=[]
    lossf=pl_loss if c['loss']=='pl' else pair_loss
    for ep in range(E):
        net.train()
        perm=tr_tasks[torch.randperm(len(tr_tasks),device=DEV)]
        for b in perm.split(c['bs']):
            opt.zero_grad()
            S=net(X,T[b].flatten()).view(-1,4)
            loss=lossf(S)+c['lam']*((net.lin.weight-net.w0)**2).sum()
            loss.backward(); opt.step()
        if val_tasks is not None:
            net.eval()
            with torch.no_grad():
                S=net(X,T[val_tasks].flatten()).view(-1,4)
                hist.append((lossf(S).item(),task_acc(S)))
    return net,hist

@torch.no_grad()
def predict(net,X,n):
    net.eval(); return net(X,torch.arange(n,device=DEV)).cpu().numpy()
