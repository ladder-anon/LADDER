from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from audit import NAMES,SEEDS
INK='#253746'
CM=LinearSegmentedColormap.from_list('loss_gain',['#B75D42','#FAF8F1','#27688B'])
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'svg.fonttype':'none','pdf.fonttype':42,
                     'axes.linewidth':.55,'axes.edgecolor':INK,'text.color':INK,'axes.labelcolor':INK,
                     'xtick.color':INK,'ytick.color':INK,'xtick.major.size':2,'ytick.major.size':2,
                     'xtick.major.pad':2,'ytick.major.pad':2})

def save(fig,root,name,data):
    for ext in ('pdf','svg'):
        fig.savefig(root/f'{name}.{ext}',dpi=300)
    plt.close(fig)
    data.to_csv(root/f'{name}_values.csv',index=False)

def cloud(fig,ax,m,j,points,small):
    v=points[points.metric==m]
    assert len(v)==800
    a,b,c=v[['2026','2027','2028']].values.T
    mx=v.limit.iloc[0]
    sc=ax.scatter(a,b,c=c,s=3 if small else 8,cmap=CM,vmin=-mx,vmax=mx,alpha=.76,
                  linewidths=.17,edgecolor='#536d7d')
    lo=min(0,a.min(),b.min())-.027
    hi=max(0,a.max(),b.max())+.027
    ax.plot([lo,hi],[lo,hi],'--',lw=.65,color='#6b7c86',zorder=0)
    ax.axhline(0,lw=.45,color='#a9b7be',zorder=0)
    ax.axvline(0,lw=.45,color='#a9b7be',zorder=0)
    ax.set(xlim=(lo,hi),ylim=(lo,hi),aspect='equal')
    ax.text(0,1.08,'abc'[j],transform=ax.transAxes,weight='bold',fontsize=9)
    ax.text(.55,1.08,m,transform=ax.transAxes,ha='center',fontsize=7)
    ax.tick_params(labelsize=5.7 if small else 6.5)
    nt=2 if small else 4
    ax.xaxis.set_major_locator(MaxNLocator(nt))
    ax.yaxis.set_major_locator(MaxNLocator(nt))
    if j==0:ax.set_ylabel('L4 − L1, seed 2027',fontsize=6 if small else 7)
    x,y,w,h=ax.get_position().bounds
    cb=fig.colorbar(sc,cax=fig.add_axes([x,y-(.21 if small else .067),w,.028 if small else .012]),
                    orientation='horizontal',ticks=[-mx,0,mx])
    cb.ax.tick_params(labelsize=5.4 if small else 6)
    if not small:
        ax.set_xlabel('L4 − L1, seed 2026')
        cb.set_label('L4 − L1, seed 2028',fontsize=6.5,labelpad=1.5)

def run(t,out):
    out.mkdir(exist_ok=True,parents=True)
    read=lambda s:pd.read_csv(t/(s+'.csv'),float_precision='round_trip')
    pts=read('scatter')
    pts['limit']=pts.groupby('metric')[['2026','2027','2028']].transform(lambda x:abs(x).max()).max(axis=1).mul(10).apply(np.ceil)/10
    pts['panel']=pts.metric.map(dict(zip(NAMES,'abc')))
    fig=plt.figure(figsize=(3.5,1.72))
    for j,m in enumerate(NAMES):
        cloud(fig,fig.add_axes([.111+j*.306,.39,.25,.51]),m,j,pts,True)
    fig.text(.54,.258,'L4 − L1, seed 2026',ha='center',fontsize=6)
    fig.text(.54,.018,'Color: L4 − L1, seed 2028',ha='center',fontsize=6)
    save(fig,out,'fig_seed_scatter_col',pts)
    fig=plt.figure(figsize=(499.92/72,439.42/72))
    for j,m in enumerate(NAMES):
        cloud(fig,fig.add_axes([.105+j*.305,.671,.247,.277]),m,j,pts,False)
    heat=read('pair_means').query("batch=='current' and step=='L4-L1'").copy()
    heat['panel']='d'
    labels={'doubao':'Doubao','openai':'GPT-5.4-mini','internvl':'InternVL','qwen-vl':'Qwen-VL'}
    gen={'zimage':'Z-Image','qwen':'Qwen-Image','flux':'FLUX','ernie':'ERNIE-Image'}
    heat['label']=[labels[e.split('_')[0]]+' / '+gen[g] for e,g in zip(heat.encoder,heat.generator)]
    heat['limit']=heat.groupby('metric')['mean'].transform(lambda v:abs(v).max())
    order=[a+' / '+b for a in labels.values() for b in gen.values()]
    fig.text(.195,.509,'d',weight='bold',fontsize=9)
    for j,m in enumerate(NAMES):
        ax=fig.add_axes([.195+.173*j,.085,.16,.40])
        v=heat[heat.metric==m].pivot(index='label',columns='seed',values='mean').loc[order,SEEDS].values
        lim=np.abs(v).max()
        ax.imshow(v,aspect='auto',cmap=CM,vmin=-lim,vmax=lim)
        for (r,k),val in np.ndenumerate(v):
            ax.text(k,r,f'{val:.2f}',fontsize=5.7,color='white' if abs(val)>.62*lim else INK,ha='center',va='center')
        ax.set_yticks(range(16),order if not j else ['']*16)
        ax.set_xticks(range(3),['26','27','28'])
        ax.tick_params(length=0,labelsize=6)
        ax.set_xlabel('Seed (20xx)',fontsize=6.5)
        for r in [4,8,12]: ax.axhline(r-.5,color=INK,lw=.5)
        ax.text(.5,1.05,m,ha='center',transform=ax.transAxes)
    ic=read('icc').query("batch=='current' and quantity in ['L4-L1','endpoints']").copy()
    ic['panel']='e'
    ax=fig.add_axes([.817,.345,.164,.14])
    for label,marker,color,offset in [('endpoints','o','#266589',-.15),('L4-L1','s','#b97950',.15)]:
        v=ic[ic.quantity==label].set_index('metric').loc[NAMES]
        ax.errorbar(v.icc,np.arange(3)+offset,xerr=[v.icc-v.low,v.high-v.icc],fmt=marker,color=color,
                    ms=3,capsize=2,lw=.8,label='Score' if label=='endpoints' else 'Gain')
    ax.set_yticks(range(3),NAMES);ax.set_ylim(2.5,-.5)
    ax.set_xlim(min(.65,ic.low.min()-.025),1.0)
    ax.xaxis.set_major_locator(MaxNLocator(3));ax.tick_params(labelsize=5.8)
    ax.set_xlabel('ICC(A,1) / 95% CI',fontsize=6.5)
    ax.legend(loc='lower center',bbox_to_anchor=(.55,1.01),frameon=False,ncol=2,fontsize=6,handlelength=.8,columnspacing=.6)
    fig.text(.743,.51,'e',weight='bold',fontsize=9)
    ax=fig.add_axes([.817,.085,.164,.14])
    dr=read('direction').query("batch=='current' and step=='L4-L1'").copy()
    dr['panel']='f'
    left=np.zeros(3)
    for k,col in enumerate(['#93432d','#d69060','#aed3db','#246789']):
        dr[f'pct{k}']=dr['n'+str(k)]/8
        v=dr.set_index('metric').loc[NAMES,f'pct{k}'].values
        ax.barh(range(3),v,left=left,label=str(k),color=col)
        for j,n in enumerate(v):
            if n>=10:ax.text(left[j]+n/2,j,f'{n:.0f}',ha='center',va='center',fontsize=5.5,color='white' if k in (0,3) else INK)
        left+=v
    assert np.allclose(left,100)
    ax.set_yticks(range(3),NAMES);ax.set_ylim(2.5,-.5)
    ax.set_xlim(0,100);ax.set_xticks([0,50,100]);ax.tick_params(labelsize=5.8)
    ax.set_xlabel('Trajectories (%)',fontsize=6.5)
    ax.legend(loc='lower center',bbox_to_anchor=(.49,1.01),frameon=False,ncol=4,fontsize=5.8,
              handlelength=.65,columnspacing=.6,handletextpad=.2,title='Positive seeds',title_fontsize=6.5)
    fig.text(.743,.25,'f',weight='bold',fontsize=9)
    save(fig,out,'fig_seed_audit',pd.concat([pts,heat,ic,dr],ignore_index=True))

if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]),Path(sys.argv[2]))
