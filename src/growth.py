"""Economic behavior-path constraints, without population share quotas."""
import numpy as np
from .scoring import assign
from .simulation import population,simulate

def paths(cfg,scheme):
    p=population(cfg,5,cfg['seed']+77);m=cfg['months']
    p['initial']=np.full(5,20000.);p['term_idx']=np.full(5,1)
    deposit=np.zeros((m,5));deposit[:,0:2]=1000;deposit[2::3,2]=3000;deposit[:,3]=6000
    withdrawal=np.zeros_like(deposit);withdrawal[5::6,1]=2000;withdrawal[4::5,3]=30000
    _,d=simulate(cfg,p,scheme,detail=True,forced={'deposit':deposit,'withdrawal':withdrawal})
    return d['trace']

def growth_constraints(cfg,scheme,template=None):
    tr=(paths(cfg,None) if template is None else template).copy();k=scheme['levels'];m=cfg['months']
    previous=np.zeros(5,dtype=int)
    for month,g in tr.groupby('月',sort=False):
        metrics=g[['C','R','V','T']].to_numpy()
        score,level=assign(metrics,metrics[:,0]*cfg['score_window']/100,np.full(5,month-1),scheme,previous)
        previous=level;tr.loc[g.index,'等级']=level+1;tr.loc[g.index,'同心值']=score
    levels=tr.pivot(index='月',columns='客户ID',values='等级')
    strong=levels.loc[min(30,m),0];ordinary=levels.loc[min(18,m),1]
    intermittent=levels.loc[min(24,m),2];volatile=levels[3].max();stock=levels.loc[m,4]
    separation=(levels.loc[12:,0]-levels.loc[12:,3]).mean()
    g=[k-strong,max(2,(k+1)//2)-ordinary,2-intermittent,volatile-(k-1),k-stock,.5-separation]
    return np.asarray(g,dtype=float),tr

def holdout_paths(cfg,scheme):
    """Independent behavior variants, never used in policy selection."""
    n=160;p=population(cfg,n,cfg['validation_seed']+1700);m=cfg['months']
    rng=np.random.default_rng(cfg['validation_seed']+1701)
    kind=np.arange(n)%4;deposit=np.zeros((m,n));withdrawal=np.zeros_like(deposit)
    monthly=p['initial']*rng.uniform(.025,.065,n)
    for t in range(m):
        deposit[t]=monthly
        intermittent=kind==2;deposit[t,intermittent]=monthly[intermittent]*3*((t+np.arange(n)[intermittent])%3==0)
        ordinary=(kind==1)&((t+np.arange(n))%rng.integers(5,8,n)==0)
        withdrawal[t,ordinary]=monthly[ordinary]*rng.uniform(1,3,ordinary.sum())
        volatile=kind==3;deposit[t,volatile]=p['initial'][volatile]*.3
        withdrawal[t,volatile]=p['initial'][volatile]*rng.uniform(1.1,1.6,volatile.sum())*(t%4==3)
    _,d=simulate(cfg,p,scheme,detail=True,forced={'deposit':deposit,'withdrawal':withdrawal})
    tr=d['trace'];tr['行为类型']=tr.客户ID.map(lambda i:['持续积累','普通支取','间歇储蓄','波动用款'][i%4])
    return tr
