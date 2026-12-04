"""Conditional thresholds plus bounded, paired adoption scans; no fitted profits."""
import numpy as np
import pandas as pd
from .simulation import simulate
from .financial import compare

def solve(cfg,scheme,pop,product,baseline,initial_bank,root):
    delta=compare(product,baseline)['delta_profit'];years=cfg['months']/12
    exposure=(product['全行日均存款'].sum()-baseline['全行日均存款'].sum())/12
    product_years=product['月均余额近似日均'].sum()/12
    spread=(product['产品FTP价值'].sum()-product['产品基础利息'].sum()-product['加点利息成本'].sum())/max(product_years,1e-9)
    gap=max(-delta,0)
    needed_avg=gap/(years*spread) if spread>0 else np.nan
    lost=np.maximum(initial_bank-product['原有资金留存'].to_numpy(),0)
    preventable_years=lost.sum()/12
    prevention=gap/(preventable_years*spread) if preventable_years*spread>0 else np.nan
    end_lost=lost[-1]/initial_bank if initial_bank>0 else np.nan
    fund_margin=(product.FTP价值.sum()-baseline.FTP价值.sum())-(product.基础利息成本.sum()-baseline.基础利息成本.sum())-product.加点利息成本.sum()
    op_limit=fund_margin-product.营销成本.sum()-product.IT成本.sum()
    fixed=product.营销成本.sum()+product.IT成本.sum()
    conversion=fixed/(delta+fixed) if delta+fixed>0 else np.nan
    rows=[
      ['额外外部日均存款',needed_avg,'元', '新增外部本金按当前产品组合净利差持续全部观察期；不改变客群或费用，不代表已获得资金'],
      ['防止既有流失的比例',prevention,'比例','按已观察的原有资金流失时间曲线同比例挽回；大于1表示超过可挽回上限'],
      ['期末留存率需提升',prevention*end_lost,'比例（乘100为百分点）','与上一项相同的流失曲线假设，不是实证留存弹性'],
      ['三年额外运营总成本上限',op_limit,'元','包含产品运营及机制执行费用；保持营销和IT费用不变，负值表示非负运营成本也无法覆盖'],
      ['每客年额外运营上限',op_limit/(cfg['customers']*years),'元/人/年','上项除客户数及年数，不含已有共用运营'],
      ['FTP全曲线平移阈值',-delta/exposure*10000 if abs(exposure)>1e-9 else np.nan,'BP','固定所有客户现金流、期限结构与费用，全行各账户FTP同步平移'],
      ['当前产品组合净利差',spread,'小数年率','产品FTP减基础及加点利息，除产品余额年；含本次实际提前支取结算'],
      ['客户转化率盈亏下限',conversion,'比例','均匀随机转化的期望组合；未转化客户沿用传统路径，营销和IT全额承担，活跃客户费用按转化率缩放'],
      ['可承受FTP整体收窄',max(delta/exposure*10000,0) if exposure>0 else np.nan,'BP','冻结资金现金流及所有费用；全行FTP同步平移，不等于真实重定价预测']]
    table=pd.DataFrame(rows,columns=['临界条件','数值','单位','适用假设'])
    table['可行性说明']='条件测算'
    table.loc[table.临界条件=='防止既有流失的比例','可行性说明']='已盈利，无额外要求' if gap==0 else '超出可挽回范围' if prevention>1 else '模型范围内的条件阈值'
    table.loc[table.临界条件.str.contains('运营'),'可行性说明']='存在非负费用上限' if op_limit>=0 else '不存在非负可行费用上限'
    table.loc[table.临界条件.isin(['额外外部日均存款','期末留存率需提升']),'可行性说明']='基准已非负，无额外要求' if gap==0 else '条件测算'
    table.loc[table.临界条件=='客户转化率盈亏下限','可行性说明']='不存在0—100%范围内可行解' if not np.isfinite(conversion) or conversion>1 else '均匀转化假设下的条件阈值'
    table.to_csv(root/'results/tables/breakeven_conditions.csv',index=False,encoding='utf-8-sig')
    adoption=[]
    for effect in [0,.5,1.]:
        for rate in [0,.25,.30,.35,.40,.5,.75,1.]:
            a,d=simulate(cfg,pop,scheme,{'auto_adoption':rate,'auto_effect':effect})
            adoption.append({'自动开通率':rate,'自动行为效应':effect,'三年增量贡献元':compare(a,baseline)['delta_profit'],
                '自动执行额累计元':a.自动执行额.sum(),'全行新增日均存款元':a.全行日均存款.mean()-baseline.全行日均存款.mean(),
                '自动实际开通人数':a.自动授权人数.iloc[-1]})
    auto=pd.DataFrame(adoption);auto.to_csv(root/'results/tables/auto_adoption_sensitivity.csv',index=False,encoding='utf-8-sig')
    positive=auto[(auto.自动行为效应==1)&(auto.三年增量贡献元>=0)]
    threshold=positive.sort_values('自动开通率').iloc[0].to_dict() if len(positive) else None
    grid=[]
    # Hypothetical acquisition target, separate from the conserved customer budget.
    axis=np.linspace(0,max(needed_avg*2 if np.isfinite(needed_avg) else 0,1e6),6)
    for avg in axis:
        for shift in [-.006,-.003,0,.003,.006]:
            grid.append({'额外外部日均存款元':avg,'FTP平移BP':shift*10000,'三年增量贡献元':delta+exposure*shift+avg*years*(spread+shift)})
    deposits=pd.DataFrame(grid);deposits.to_csv(root/'results/tables/deposit_ftp_sensitivity.csv',index=False,encoding='utf-8-sig')
    return table,auto,deposits,threshold
