import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from .simulation import population,simulate
from .financial import compare,conversion_metrics

SCENARIOS={
 '正常市场':{},'市场利率下降':{'base_shift':-.002,'ftp_shift':-.003},
 '同业竞争加剧':{'market_bp':15},'客户集中支取':{'shock':.35},
 '敏感度下降':{'response':.3},'零激励响应':{'response':0},
 'FTP利差收窄':{'ftp_shift':-.006},'高激励响应':{'response':2},
 '目标与自动零效应':{'goal_effect':0.,'auto_effect':0.},
 '全部行为零效应':{'response':0.,'goal_effect':0.,'auto_effect':0.}}

def evaluate(cfg,scheme,root):
    rows=[];conversion_rows=[]
    def reprice(frame,shift):
        f=frame.copy(); change=f['全行日均存款']*shift/12
        f['FTP价值']+=change;f['经营贡献']+=change
        return f
    for j in range(cfg['mc_repeats']):
        pop=population(cfg,seed=cfg['validation_seed']+j)
        bn,db=simulate(cfg,pop);an,dn=simulate(cfg,pop,scheme)
        for q in [0,.5,.65,.7,.75,.8,.85,.9,.95,1.]:
            cv=conversion_metrics(an,bn,q)
            conversion_rows.append(dict(种子=cfg['validation_seed']+j,客户转化率=q,**cv))
        for name,sc in SCENARIOS.items():
            if name=='正常市场':b,a,d=bn,an,dn
            elif name=='FTP利差收窄': b,a,d=reprice(bn,sc['ftp_shift']),reprice(an,sc['ftp_shift']),dn
            else:
                b=simulate(cfg,pop,scenario=sc)[0] if ('base_shift' in sc or 'market_bp' in sc or 'shock' in sc) else bn
                a,d=simulate(cfg,pop,scheme,sc)
            rows.append(dict(情景=name,种子=cfg['validation_seed']+j,**compare(a,b),
                             censored=d['censored'],conservation=d['conservation'],wealth_error=d['wealth_error'],lock_error=d['lock_error']))
        rows.append(dict(情景='营销转化下降10%',种子=cfg['validation_seed']+j,**conversion_metrics(an,bn,.9),
            censored=.9*dn['censored']+.1*db['censored'],conservation=max(dn['conservation'],db['conservation']),wealth_error=max(dn['wealth_error'],db['wealth_error']),lock_error=max(dn['lock_error'],db['lock_error'])))
        if (j+1)%2==0:print(f'蒙特卡洛十一情景：{j+1}/{cfg["mc_repeats"]}组独立客户群完成',flush=True)
    raw=pd.DataFrame(rows); summaries=[]
    for name,g in raw.groupby('情景',sort=False):
        for c in ['delta_profit','delta_stable','stable','extra_cost','upgrade']:
            mean=g[c].mean(); sd=g[c].std(ddof=1); ci=student_t.ppf(.975,len(g)-1)*sd/np.sqrt(len(g))
            summaries.append({'情景':name,'指标':c,'均值':mean,'标准差':sd,'均值95%区间下限':mean-ci,'均值95%区间上限':mean+ci,
                '样本2.5%分位数':g[c].quantile(.025),'样本97.5%分位数':g[c].quantile(.975)})
    summary=pd.DataFrame(summaries)
    raw.to_csv(root/'results/tables/monte_carlo_raw.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(conversion_rows).to_csv(root/'results/tables/marketing_conversion_raw.csv',index=False,encoding='utf-8-sig')
    summary.to_csv(root/'results/tables/monte_carlo_summary.csv',index=False,encoding='utf-8-sig')
    grid=[]; pop=population(cfg,seed=cfg['validation_seed']+500)
    bn,_=simulate(cfg,pop)
    for response in [0,.3,1,2]:
        an,_=simulate(cfg,pop,scheme,{'response':response})
        for shift in [-.006,-.003,0,.003,.006]:
            b,a=reprice(bn,shift),reprice(an,shift)
            grid.append(dict(response=response,ftp_shift=shift,**compare(a,b)))
    sensitivity=pd.DataFrame(grid); sensitivity.to_csv(root/'results/tables/sensitivity.csv',index=False,encoding='utf-8-sig')
    behavior=[]
    for goal in [-.25,0,.25,.5]:
        for auto in [0,.5,1.]:
            a,d=simulate(cfg,pop,scheme,{'goal_effect':goal,'auto_effect':auto})
            behavior.append(dict(goal_effect=goal,auto_effect=auto,**compare(a,bn)))
    pd.DataFrame(behavior).to_csv(root/'results/tables/behavior_sensitivity.csv',index=False,encoding='utf-8-sig')
    return raw,summary,sensitivity
