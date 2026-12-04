import numpy as np
import pandas as pd
from .simulation import population,simulate

def customer_cases(cfg,scheme):
    p=population(cfg,6,cfg['validation_seed']+800); m=cfg['months']
    names=['普通工资客户','非代发客户','长期稳定储蓄客户','高收入波动客户','公平配对甲','公平配对乙']
    p['income']=np.array([6000,5000,7000,20000,4000,20000.])
    p['payroll']=np.array([1,0,0,1,0,1],dtype=bool)
    p['initial']=np.array([20000,20000,50000,100000,20000,20000.])
    p['term_idx']=np.array([1,1,3,1,1,1])
    d=np.tile([1000,1000,2000,6000,1000,1000.],(m,1))
    w=np.zeros((m,6)); w[5::6,0:2]=2000; w[4::5,3]=40000
    w[18,2]=5000
    # Same cashflow, principal and maturity, different protected attributes.
    w[:,4:6]=w[:,0:1]
    monthly,detail=simulate(cfg,p,scheme,detail=True,forced={'deposit':d,'withdrawal':w})
    trace=detail['trace']; trace.insert(0,'案例',trace.客户ID.map(dict(enumerate(names))))
    return trace
