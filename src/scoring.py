import numpy as np

def indicators(net_history,out_history,balance_history,lots,month,cfg):
    n=lots.shape[1]
    if month==0:return np.zeros((n,4)),np.zeros(n)
    end=max(0,month-cfg['seasoning_months']);start=max(0,end-cfg['score_window'])
    net=net_history[start:end];surviving=lots[np.arange(start,end)+1]
    qualifying=(net>=cfg['qualifying_net_ratio']*np.maximum(balance_history[start:end],1e-7))&(surviving>=.8*np.maximum(net,1e-7))
    c=qualifying.sum(axis=0)/cfg['score_window']
    opening_month=max(0,month-12);opening=balance_history[opening_month]
    r=np.clip(lots[:opening_month+1].sum(axis=0)/np.maximum(opening,1e-9),0,1)*min(month/12,1)
    ages=np.maximum(month-np.maximum(np.arange(lots.shape[0])-1,0),0)
    t=np.minimum((lots*ages[:,None]).sum(axis=0)/np.maximum(lots.sum(axis=0),1e-9)/cfg['age_score_cap'],1)
    live=lots.sum(axis=0)>1e-7
    return np.column_stack([c,r,np.zeros(n),t])*100*live[:,None],qualifying.sum(axis=0)

def assign(metrics,active,tenure,scheme,previous=None):
    score=np.sum(metrics*np.array(scheme['weights']),axis=1);level=np.zeros(len(score),dtype=int)
    for j in range(1,scheme['levels']):
        eligible=(score>=scheme['thresholds'][j])&(tenure>=scheme['min_months'][j])&(active>=scheme['active_months'])
        if j==scheme['levels']-1:
            eligible&=((metrics[:,0]>=50)&(metrics[:,3]>=50))|((metrics[:,1]>=85)&(metrics[:,3]>=75))
        level[eligible]=j
    if previous is not None:level=np.minimum(level,np.asarray(previous)+1)
    return score,level

def decode(x,k):
    raw=np.maximum(np.rint(np.asarray(x[:3])*20),0);normalized=raw/raw.sum() if raw.sum() else np.ones(3)/3
    w=.2+.4*normalized;p=3
    threshold=np.sort(np.rint(np.asarray(x[p:p+k-1])/5)*5);p+=k-1
    threshold=np.clip(threshold,10,100-10*(k-2))
    for j in range(1,len(threshold)):threshold[j]=max(threshold[j],threshold[j-1]+10)
    months=np.sort(np.rint(x[p:p+k-1]).astype(int));p+=k-1
    for j in range(len(months)):months[j]=max(months[j],3*(j+1),months[j-1]+3 if j else 3)
    months[-1]=max(months[-1],12);months=np.minimum(months,36-3*np.arange(k-2,-1,-1))
    bonus=np.sort(np.rint(x[p:p+k-1]).astype(int));p+=k-1
    if np.any(bonus>0):
        for j in range(len(bonus)):bonus[j]=max(bonus[j],j+1,bonus[j-1]+1 if j else 1)
        bonus=np.minimum(bonus,20-np.arange(k-2,-1,-1))
    return dict(levels=k,weights=[float(w[0]),float(w[1]),0.,float(w[2])],thresholds=[0]+threshold.tolist(),min_months=[0]+months.tolist(),bonus_bp=[0]+bonus.tolist(),active_months=int(np.clip(round(x[p]),0,3)))
