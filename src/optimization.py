import json
import numpy as np
import pandas as pd
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.core.callback import Callback
from .scoring import decode
from .simulation import population,simulate
from .financial import compare
from .growth import growth_constraints,paths

def optimize(cfg,root):
    pop=population(cfg,cfg['optimization_customers'],cfg['seed'])
    base,_=simulate(cfg,pop)
    template=paths(cfg,None)
    def assess(s,a,b):
        v=compare(a,b);gg,_=growth_constraints(cfg,s,template)
        g=[v['extra_cost']/max(v['balance_years'],1)-cfg['extra_cost_budget_ratio'],cfg['minimum_upgrade_share']-v['upgrade'],*gg]
        return v,np.asarray(g)
    records=[]; history=[]; cache={}
    class Log(Callback):
        def notify(self,algorithm):
            f=algorithm.pop.get('F'); cv=algorithm.pop.get('CV').ravel()
            history.append({'等级数':k,'代数':algorithm.n_gen,'最佳增量贡献元':float(-f[:,0].min()*1e6),
                            '最高稳定资金元':float(-f[:,1].min()*1e8),'可行占比':float(np.mean(cv<=0))})
    class Problem(ElementwiseProblem):
        def __init__(self,k):
            self.k=k
            super().__init__(n_var=3+3*(k-1)+1,n_obj=2,n_ieq_constr=8,
              xl=np.r_[np.zeros(3),np.full(k-1,10),np.zeros(k-1),np.zeros(k-1),0],
              xu=np.r_[np.ones(3),np.full(k-1,90),np.full(k-1,36),np.full(k-1,cfg['max_bonus_bp']),3])
        def _evaluate(self,x,out,*args,**kwargs):
            s=decode(x,self.k); key=json.dumps(s,sort_keys=True)
            if key not in cache:
                a,_=simulate(cfg,pop,s)
                v,g=assess(s,a,base)
                cache[key]=(v,g)
                records.append(dict(scheme=key,levels=self.k,**v,g_budget=g[0],g_upgrade=g[1],g_growth=float(max(g[2:]))))
            v,g=cache[key]
            out['F']=[-v['delta_profit']/1e6,-v['stable']/1e8]; out['G']=g
    for k in [3,4,5]:
        minimize(Problem(k),NSGA2(pop_size=cfg['population']),('n_gen',cfg['generations']),seed=cfg['seed']+k,callback=Log(),verbose=False)
        # Deliberate zero bonus boundary, same product overheads retained.
        for weights in [[.3,.3,0,.4],[.2,.4,0,.4]]:
            s=dict(levels=k,weights=weights,thresholds=np.linspace(0,60,k).tolist(),min_months=np.linspace(0,18,k).astype(int).tolist(),bonus_bp=[0]*k,active_months=0)
            a,_=simulate(cfg,pop,s); v,g=assess(s,a,base)
            records.append(dict(scheme=json.dumps(s),levels=k,**v,g_budget=g[0],g_upgrade=g[1],g_growth=float(max(g[2:]))))
        print(f'NSGA-II 等级数{k} 完成，累计实际评估 {len(records)}',flush=True)
    frame=pd.DataFrame(records).drop_duplicates('scheme')
    feasible=frame[(frame.g_budget<=0)&(frame.g_upgrade<=0)&(frame.g_growth<=0)].copy()
    if feasible.empty: raise RuntimeError('No feasible policy; adjust documented scenario constraints explicitly.')
    vals=feasible[['delta_profit','stable']].to_numpy()
    nd=np.array([not np.any(np.all(vals>=v,axis=1)&np.any(vals>v,axis=1)) for v in vals])
    feasible['pareto']=nd
    frame['pareto']=frame.index.isin(feasible[nd].index)
    frame.to_csv(root/'results/tables/optimization_evaluations.csv',index=False,encoding='utf-8-sig')
    front=frame[frame.pareto].copy(); front.to_csv(root/'results/tables/pareto_solutions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(history).to_csv(root/'results/tables/convergence.csv',index=False,encoding='utf-8-sig')
    # Re-evaluate frontier plus every zero boundary on 10,000 independent customers.
    # Limit to 15 evenly spaced frontier points + 6 zero candidates.
    frontier=front.sort_values('delta_profit')
    chosen=frontier.iloc[np.unique(np.linspace(0,len(frontier)-1,min(15,len(frontier))).astype(int))]
    zero=frame[frame.scheme.map(lambda s: max(json.loads(s)['bonus_bp'])==0)]
    candidates=pd.concat([chosen,zero]).drop_duplicates('scheme')
    vp=population(cfg,seed=cfg['validation_seed']-1); vb,_=simulate(cfg,vp)
    full=[]
    for _,r in candidates.iterrows():
        s=json.loads(r.scheme); a,_=simulate(cfg,vp,s); v,g=assess(s,a,vb)
        if np.all(g<=0):
            full.append(dict(scheme=r.scheme,levels=s['levels'],**v))
    full=pd.DataFrame(full)
    if full.empty: raise RuntimeError('Full population screening has no feasible policies.')
    full['balanced_score']=0.
    for col in ['delta_profit','stable']:
        full['balanced_score']+=.5*(full[col]-full[col].min())/max(full[col].max()-full[col].min(),1e-9)
    pool=full[full.delta_profit>=0]
    if pool.empty: recommended=full.sort_values(['delta_profit','levels'],ascending=[False,True]).iloc[0]
    else: recommended=pool.sort_values(['balanced_score','levels'],ascending=[False,True]).iloc[0]
    representatives={'利润优先':full.loc[full.delta_profit.idxmax()], '稳定性优先':full.loc[full.stable.idxmax()], '均衡型':recommended}
    rep=pd.DataFrame([dict(角色=key,**r.to_dict()) for key,r in representatives.items()])
    full.to_csv(root/'results/tables/full_population_candidates.csv',index=False,encoding='utf-8-sig')
    rep.to_csv(root/'results/tables/representative_schemes.csv',index=False,encoding='utf-8-sig')
    return json.loads(recommended.scheme),frame,rep
