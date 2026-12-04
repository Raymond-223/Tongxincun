import numpy as np
import pandas as pd

def annualize(monthly):
    records=[]
    for product,g in monthly.groupby('产品',sort=False):
        for y,h in g.groupby('年',sort=False):
            r={'产品':product,'年':int(y)}
            stocks=['当前满12月资金余额','期末余额','全行存款余额','稳定资金累计','原有资金留存','内部资金余额','本行其他账户余额','工资结算余额','外部钱包余额','自动额累计','自动资金产品余额']
            means=['月均余额近似日均','全行日均存款','等级升级占比','期初可用活期及到期本金']
            excluded=['月','年','产品','资金守恒误差','加权加点BP','综合付息率','留存率']
            for c in h.select_dtypes(include='number').columns:
                if c in excluded: continue
                r[c]=float(h[c].iloc[-1] if c in stocks or c.endswith('人数') or (c.startswith('期限') and c.endswith('余额')) else h[c].mean() if c in means else h[c].sum())
            r['加权加点BP']=r['加点利息成本']/max(r['全行日均存款'],1e-9)*10000
            r['综合付息率']=(r['基础利息成本']+r['加点利息成本'])/max(r['全行日均存款'],1e-9)
            r['留存率']=float(h['留存率'].iloc[-1])
            records.append(r)
    return pd.DataFrame(records)

def compare(product,baseline):
    return {'delta_profit':float(product['经营贡献'].sum()-baseline['经营贡献'].sum()),
            'stable':float(product['稳定资金累计'].iloc[-1]),
            'delta_stable':float(product['稳定资金累计'].iloc[-1]-baseline['稳定资金累计'].iloc[-1]),
            'upgrade':float(product['等级升级占比'].iloc[-1]),
            'extra_cost':float(product['加点利息成本'].sum()+product['营销成本'].sum()+product['产品运营成本'].sum()+product['机制运营成本'].sum()+product['IT成本'].sum()),
            'balance_years':float(product['全行日均存款'].sum()/12)}

def contribution_bridge(product,baseline):
    """A disjoint bridge. Internal migration figures are memo items, not added twice."""
    positive=['外部新资金价值','原有资金留存价值','期限结构FTP贡献']
    costs=['基础利息成本','加点利息成本','营销成本','产品运营成本','机制运营成本','IT成本','共用运营成本']
    rows=[{'项目':c,'三年增量贡献元':float(product[c].sum()-baseline[c].sum())*(1 if c in positive else -1)} for c in positive+costs]
    bridge=pd.DataFrame(rows)
    assert abs(bridge['三年增量贡献元'].sum()-(product.经营贡献.sum()-baseline.经营贡献.sum()))<1e-5
    return bridge

def conversion_metrics(product,baseline,conversion):
    """Expected portfolio under uniform conversion, without altering behavior.

    Non-converts follow the matched traditional path. The full target audience
    incurs campaign and IT costs; per-converted-customer operating/bonus costs scale.
    This is a conditional expectation, not a forecast of selective acquisition.
    """
    if not 0<=conversion<=1:raise ValueError('conversion must lie in [0,1]')
    v=compare(product,baseline)
    fixed=float(product.营销成本.sum()+product.IT成本.sum())
    base_years=float(baseline.全行日均存款.sum()/12)
    return dict(delta_profit=conversion*(v['delta_profit']+fixed)-fixed,
      stable=float(baseline.稳定资金累计.iloc[-1])+conversion*v['delta_stable'],
      delta_stable=conversion*v['delta_stable'],upgrade=conversion*v['upgrade'],
      extra_cost=fixed+conversion*(v['extra_cost']-fixed),
      balance_years=base_years+conversion*(v['balance_years']-base_years))
