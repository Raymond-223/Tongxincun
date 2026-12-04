import json
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment,Border,Side
from openpyxl.utils import get_column_letter
from openpyxl.workbook.properties import CalcProperties
from .simulation import population,simulate
from .financial import annualize,compare,contribution_bridge,conversion_metrics
from .cases import customer_cases
from .data import build_sources,CMB
from .visualization import make_figures

def md(df): return df.to_markdown(index=False,floatfmt='.2f')

def workbook(path,sheets):
    """Excel contains calculated Python snapshots plus explicit formula schedules.
    Re-run Python to refresh stochastic simulation; changing a cell is not a re-fit.
    """
    wb=Workbook(); wb.remove(wb.active)
    wb._fonts[0]=Font(name='Microsoft YaHei',size=10)
    wb.calculation=CalcProperties(calcMode='autoNoTable',iterate=True,iterateCount=100,iterateDelta=.001)
    for title,df in sheets.items():
        ws=wb.create_sheet(title);ws.sheet_view.showGridLines=False
        ws.cell(2,2,title+'（课程设计仿真）');ws.cell(3,2,title)
        for j,c in enumerate(df.columns,2):ws.cell(5,j,str(c))
        for i,row in enumerate(df.itertuples(index=False,name=None),6):
            for j,v in enumerate(row,2):
                if isinstance(v,np.generic):v=v.item()
                if isinstance(v,float) and not np.isfinite(v):v=None
                cell=ws.cell(i,j,v)
                header=str(df.columns[j-2])
                percent=any(x in header for x in ['利率','年率','占比','留存率','付息率','开通率','转化率'])
                count=header in ['年','月','客户ID','等级','活跃要求月数','最短存续月','提前支取天数','等级数'] or header.endswith('人数')
                cell.number_format='0.0000%' if percent and (isinstance(v,(int,float)) or cell.data_type=='f') else '0' if count else '#,##0.00;(#,##0.00);0.00'
                if isinstance(v,str) and v.startswith('https://'):cell.hyperlink=v;cell.font=Font(name='Microsoft YaHei',size=10,color='0563C1',underline='single')
        for row in ws:
            for c in row:
                is_formula=c.data_type=='f'
                if c.hyperlink is None:c.font=Font(name='Microsoft YaHei',size=14 if c.row==2 else 10,color='008000' if is_formula and '!' in c.value else '000000')
                c.alignment=Alignment(vertical='center',horizontal='right' if isinstance(c.value,(float,int)) or is_formula else 'left')
        if '数值' in df.columns and '单位' in df.columns:
            valuecol=2+df.columns.get_loc('数值')
            for idx,unit in enumerate(df['单位'],6):
                if (unit in ['年率','小数年率','受访储户比例'] or str(unit).startswith('比例')) and isinstance(ws.cell(idx,valuecol).value,(int,float)):
                    ws.cell(idx,valuecol).number_format='0.0000%'
        if '单位' in df.columns:
            for idx,unit in enumerate(df['单位'],6):
                if str(unit).startswith('比例'):
                    for key in ['传统存款','同心存','差额']:
                        if key in df.columns:ws.cell(idx,2+df.columns.get_loc(key)).number_format='0.0000%'
        for c in ws[5][1:]:c.fill=PatternFill('solid',fgColor='17365D');c.font=Font(name='Microsoft YaHei',size=10,color='FFFFFF',bold=True);c.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
        for c in ws[2][1:]:c.border=Border(bottom=Side(style='thin',color='B8C6D7'))
        for j,col in enumerate(df.columns,2):
            values=[str(col)]+[str(x) for x in df.iloc[:50,j-2] if not (isinstance(x,str) and x.startswith('='))]
            width=max(sum(1.8 if ord(ch)>127 else 1 for ch in s) for s in values)+3
            ws.column_dimensions[get_column_letter(j)].width=min(55,max(15,width))
        ws.column_dimensions['A'].width=2
        for i in range(6,ws.max_row+1):
            ws.row_dimensions[i].height=14
            for c in ws[i][1:]:
                width=ws.column_dimensions[c.column_letter].width
                display_width=sum(1.8 if ord(ch)>127 else 1 for ch in c.value) if isinstance(c.value,str) else 0
                if isinstance(c.value,str) and not c.value.startswith('=') and display_width>width:
                    c.alignment=Alignment(vertical='center',wrap_text=True)
                    ws.row_dimensions[i].height=max(ws.row_dimensions[i].height,14*np.ceil(display_width/width))
        ws.row_dimensions[5].height=30
        ws.freeze_panes='C6';ws.auto_filter.ref=f'B5:{get_column_letter(ws.max_column)}{ws.max_row}'
        ws.page_setup.orientation='landscape';ws.page_setup.paperSize=ws.PAPERSIZE_A3;ws.page_setup.fitToWidth=1;ws.page_setup.fitToHeight=0
        ws.sheet_properties.pageSetUpPr.fitToPage=True
        ws.print_title_rows='1:5';ws.print_options.gridLines=False
        ws.print_area=f'B2:{get_column_letter(ws.max_column)}{ws.max_row}'
        for side in ['left','right','top','bottom']:setattr(ws.page_margins,side,.25)
    wb.save(path)
    check=load_workbook(path)
    assert check.sheetnames==list(sheets)
    for ws in check:
        for row in ws:
            for c in row: assert c.data_type!='e', (path,c.coordinate,c.value)

def outputs(cfg,scheme,root):
    sources=build_sources(cfg,root)
    p=population(cfg,seed=cfg['validation_seed']+1000)
    b,bd=simulate(cfg,p,detail=False);a,ad=simulate(cfg,p,scheme,detail=True)
    trace=ad['trace'];cases=customer_cases(cfg,scheme)
    for frame in [trace,cases]:frame.drop(columns=['V'],inplace=True)
    ids=trace['客户ID'].to_numpy(dtype=int)
    trace['目标类型']=np.array(['教育','购房','养老'])[p['goal_type'][ids]]
    trace['目标授权']=p['goal_u'][ids]<cfg['operations']['goal_adoption']
    trace['自动授权']=p['auto_u'][ids]<cfg['operations']['auto_adoption']
    trace['预计目标到期月']=p['goal_due'][ids]
    scheme['score_groups']={'C持续储蓄':scheme['weights'][0],'R批次留存':scheme['weights'][1],'T资金年龄':scheme['weights'][3]}
    from .growth import growth_constraints,holdout_paths
    gg,growth=growth_constraints(cfg,scheme)
    growth=growth.drop(columns=['V'])
    growth.to_csv(root/'results/tables/behavior_paths.csv',index=False,encoding='utf-8-sig')
    holdout=holdout_paths(cfg,scheme)
    holdout[['行为类型','客户ID','月','同心值','等级']].to_csv(root/'results/tables/behavior_holdout.csv',index=False,encoding='utf-8-sig')
    monthly=pd.concat([b,a],ignore_index=True);annual=annualize(monthly);v=compare(a,b)
    for frame,name in [(monthly,'monthly_financial'),(annual,'annual_financial'),(cases,'customer_cases')]:frame.to_csv(root/f'results/tables/{name}.csv',index=False,encoding='utf-8-sig')
    trace[trace.月==cfg['months']].to_csv(root/'results/tables/customer_end_state.csv',index=False,encoding='utf-8-sig')
    termnames=['活期','3个月','6个月','1年','2年','3年']
    rates=pd.DataFrame({'存款期限':termnames,'基础挂牌年利率':cfg['base_rates']})
    for k,bp in enumerate(scheme['bonus_bp']):rates['等级'+str(k+1)+'年利率']=np.array(cfg['base_rates'])+np.array([0]+[bp/10000]*5)
    end=trace[trace.月==cfg['months']]
    tiers=pd.DataFrame({'等级':['等级'+str(k+1) for k in range(scheme['levels'])], '评分门槛分':scheme['thresholds'],
       '最短存续月':scheme['min_months'],'活跃要求月数':[scheme['active_months']]*scheme['levels'],'加点BP':scheme['bonus_bp'],
       '期末客户占比':[float(np.mean(end.等级==k+1)) for k in range(scheme['levels'])]})
    # Simple editable interest calculator, source rate linked to generated rates.
    calculation=[]
    for j,termname in enumerate(termnames):
        for k in range(scheme['levels']):
            row=6+len(calculation)
            calculation.append({'期限':termname,'等级':k+1,'本金元':10000,'正常持有年数':[1,.25,.5,1,2,3][j],
                '合同年率':f"='等级利率'!{get_column_letter(4+k)}{6+j}",'正常持有利息元':f'=D{row}*E{row}*F{row}',
                '提前支取天数':min(90,[365,90,180,365,730,1095][j]),'活期年率':"='等级利率'!C6",'提前支取利息元':f'=D{row}*H{row}*I{row}/365'})
    calc=pd.DataFrame(calculation)
    workbook(root/'results/product/同心存利率表.xlsx',{'等级利率':rates,'等级规则':tiers,'利息计算':calc,'利率来源':sources[sources.数据名称.str.contains('挂牌年利率')].reset_index(drop=True)})
    pair=cases[cases.客户ID>=4].pivot(index='月',columns='案例',values='同心值')
    fair=pd.DataFrame({'月':pair.index,'甲同心值':pair.iloc[:,0].values,'乙同心值':pair.iloc[:,1].values,'评分差分':pair.iloc[:,0].values-pair.iloc[:,1].values})
    sample=list(range(8))
    for gt in range(3):
        found=np.flatnonzero((p['goal_type']==gt)&(p['goal_u']<cfg['operations']['goal_adoption'])&(p['auto_u']<cfg['operations']['auto_adoption']))
        if len(found):sample.append(int(found[0]))
    operating=trace[trace.客户ID.isin(sorted(set(sample)))].copy()
    operating.to_csv(root/'results/tables/operating_cases.csv',index=False,encoding='utf-8-sig')
    ad['contract_audit'].to_csv(root/'results/tables/contract_audit.csv',index=False,encoding='utf-8-sig')
    workbook(root/'results/tables/同心存客户案例.xlsx',{'成长案例':cases,'公平配对':fair,'行为路径约束':growth,'运营机制案例':operating,'合同签订台账':ad['contract_audit']})
    # Snapshot simulations feed editable cost/margin schedules, not the other way round.
    financial=annual.copy()
    formulas=[]
    for _,r in financial.iterrows():
        i=len(formulas)+6
        formulas.append({'产品':r['产品'],'年':int(r['年']),'FTP价值元':r.FTP价值,'基础利息元':r.基础利息成本,'加点利息元':r.加点利息成本,
            '营销元':r.营销成本,'运营元':r.产品运营成本,'机制运营元':r.机制运营成本,'IT元':r.IT成本,'共用成本元':r.共用运营成本,
            '总成本元':f'=SUM(E{i}:K{i})','经营贡献元':f'=D{i}-L{i}'})
    build=pd.DataFrame(formulas)
    summary_rows=[]
    for y in range(1,4):
        rr=6+y-1;pr=9+y-1
        summary_rows.append({'年':y,'传统贡献元':f"='经营计算'!M{rr}",'同心存贡献元':f"='经营计算'!M{pr}",'增量贡献元':f'=D{rr}-C{rr}'})
    summary=pd.read_csv(root/'results/tables/monte_carlo_summary.csv')
    raw=pd.read_csv(root/'results/tables/monte_carlo_raw.csv');sensitivity=pd.read_csv(root/'results/tables/sensitivity.csv')
    from .breakeven import solve
    print('计算经营盈亏临界条件与自动开通率扫描',flush=True)
    conditions,auto,deposits,auto_threshold=solve(cfg,scheme,p,a,b,ad['initial_bank'],root)
    conversion_raw=pd.read_csv(root/'results/tables/marketing_conversion_raw.csv')
    from scipy.stats import t as student_t
    convrows=[]
    for q,g in conversion_raw.groupby('客户转化率',sort=True):
        mean=g.delta_profit.mean();se=g.delta_profit.std(ddof=1)/np.sqrt(len(g));ci=student_t.ppf(.975,len(g)-1)*se
        convrows.append({'客户转化率':q,'期望产品客户人数':q*cfg['customers'],'三年增量贡献均值元':mean,'均值95%下限元':mean-ci,'均值95%上限元':mean+ci})
    conversion_summary=pd.DataFrame(convrows)
    conversion_summary.to_csv(root/'results/tables/marketing_conversion_summary.csv',index=False,encoding='utf-8-sig')
    baseconv=pd.DataFrame([dict(客户转化率=q,**conversion_metrics(a,b,q)) for q in sorted(set(list(conversion_summary.客户转化率)+[float(conditions.loc[conditions.临界条件=='客户转化率盈亏下限','数值'].iloc[0])])) if np.isfinite(q) and 0<=q<=1])
    baseconv.to_csv(root/'results/tables/marketing_conversion_base.csv',index=False,encoding='utf-8-sig')
    budget=pd.DataFrame([
      ['营销','元/目标客户/年',cfg['marketing_per_customer_year'],a.营销成本.sum(),'复用手机银行、企业代发、既有网点及客户触达渠道；全目标客群承担，不随实际转化同比减少'],
      ['额外产品运营','元/已转化产品客户/年',cfg['operation_per_customer_year'],a.产品运营成本.sum(),'复用自动等级计算、资格审核与储蓄计划管理；不含单独列示的机制执行费'],
      ['IT开发','元，一次',cfg['it_cost'],a.IT成本.sum(),'复用账户、计息、身份核验和交易系统；增量预算覆盖评分与储蓄计划、必要接口、测试与发布'],
      ['机制执行','按成功笔数和授权人月',None,a.机制运营成本.sum(),'自动执行每笔0.05元、目标授权每客户月0.1元；由实际仿真执行量计算'],
      ['等级加点','按合格锁定合同',None,a.加点利息成本.sum(),'按固定等级、合格本金及锁定合同实际计提，不作为可任意压缩的运营费用']],
      columns=['成本项目','计量基础','预算参数','三年实际测算元','设计依据'])
    budget.to_csv(root/'results/tables/operating_budget.csv',index=False,encoding='utf-8-sig')
    metrics=[]
    for label,unit,fn in [
      ('三年经营贡献','元',lambda x:x.经营贡献.sum()),('三年外部总流入','元',lambda x:x.外部存入.sum()),
      ('三年外部净流入','元',lambda x:x.外部净新增.sum()),('三年全行日均存款','元',lambda x:x.全行日均存款.mean()),
      ('期末当前稳定本金','元',lambda x:x.当前满12月资金余额.iloc[-1]),('历史累计达标本金','元',lambda x:x.稳定资金累计.iloc[-1]),
      ('期末原有资金留存率','比例',lambda x:x.留存率.iloc[-1]),
      ('三年综合年化付息率','比例',lambda x:(x.基础利息成本.sum()+x.加点利息成本.sum())/(x.全行日均存款.sum()/12))]:
        bv,pv=float(fn(b)),float(fn(a));metrics.append({'指标':label,'单位':unit,'传统存款':bv,'同心存':pv,'差额':pv-bv})
    metrics=pd.DataFrame(metrics);metrics.to_csv(root/'results/tables/operating_metrics.csv',index=False,encoding='utf-8-sig')
    bridge=contribution_bridge(a,b)
    bridge.to_csv(root/'results/tables/contribution_bridge.csv',index=False,encoding='utf-8-sig')
    workbook(root/'results/tables/同心存财务测算.xlsx',{'三年对照':pd.DataFrame(summary_rows),'经营计算':build,'年度指标':annual,'月度台账':monthly,
       '经营贡献分解':bridge,'盈亏临界条件':conditions,'自动开通扫描':auto,'存款FTP扫描':deposits,
       '轻量化预算':budget,'经营指标对照':metrics,'营销转化统计':conversion_summary,'营销转化运行值':conversion_raw,'基准转化条件':baseconv,
       '行为效应扫描':pd.read_csv(root/'results/tables/behavior_sensitivity.csv'),
       '情景统计':summary,'情景运行值':raw,'参数与来源':sources})
    corr=end[['C','R','T']].corr();corr.to_csv(root/'results/tables/score_correlations.csv',encoding='utf-8-sig')
    grade_cols=[x for x in annual.columns if x.startswith('等级') and x.endswith('人数')]
    assert np.allclose(annual[annual.产品=='同心存'][grade_cols].sum(axis=1),cfg['customers'])
    diagnostic=trace.groupby('月').agg(最低评分=('同心值','min'),平均评分=('同心值','mean'),最高评分=('同心值','max'),最高级占比=('等级',lambda x:np.mean(x==scheme['levels'])))
    diagnostic.to_csv(root/'results/tables/monthly_grade_diagnostics.csv',encoding='utf-8-sig')
    cost_rows=[]
    for marketing_scale in [.5,1,2]:
        for it_scale in [.5,1,2]:
            cost_rows.append({'营销成本倍数':marketing_scale,'IT成本倍数':it_scale,'三年增量贡献元':v['delta_profit']-(marketing_scale-1)*a.营销成本.sum()-(it_scale-1)*a.IT成本.sum()})
    pd.DataFrame(cost_rows).to_csv(root/'results/tables/cost_sensitivity.csv',index=False,encoding='utf-8-sig')
    actual_report(cfg,scheme,root,tiers,rates,annual,v,ad,bd,summary,corr,conditions,auto_threshold,bridge)
    make_figures(cfg,scheme,root,p,trace,cases,monthly,annual,raw,summary,sensitivity,rates,conditions,auto,deposits)
    checks={'max_cash_conservation_error_yuan':max(ad['conservation'],bd['conservation']),
      'fair_pair_max_score_gap':float(np.max(np.abs(fair.评分差分))), 'delta_profit_yuan':v['delta_profit'],
      'stable_delta_yuan':v['delta_stable'],'stable_metric_definition':'历史累计达标本金',
      'current_stable_delta_yuan':float(a['当前满12月资金余额'].iloc[-1]-b['当前满12月资金余额'].iloc[-1]),
      'max_household_budget_error_yuan':max(ad['wealth_error'],bd['wealth_error']),
      'max_contract_lock_error':max(ad['lock_error'],bd['lock_error']),
      'final_levels':scheme['levels'],'charts':34,'selected_charts':8,'frozen_components_verified':True,
      'growth_constraints_max_violation':float(max(gg)), 'month3_top_share':float(diagnostic.loc[3,'最高级占比']), 'annual_grade_counts_equal_population':True, 'simulation_is_not_market_validation':True}
    (root/'results/report/validation_summary.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    return checks

def actual_report(c,s,r,tiers,rates,annual,v,ad,bd,mc,corr,conditions,auto_threshold,bridge):
    dest=r/'results';w=s['weights'];o=c['operations']
    status='基准情景尚无增量盈利优势，不建议据此直接发行' if v['delta_profit']<0 else '仅在所设情景下具有增量经营贡献，仍需实测与定价确认'
    rate_show=rates.copy()
    for col in rate_show.columns[1:]:rate_show[col]=rate_show[col].map(lambda x:f'{x:.2%}')
    grade=tiers.copy();grade['期末客户占比']=grade['期末客户占比'].map(lambda x:f'{x:.2%}')
    stats=mc[mc.指标=='delta_profit'].copy()
    for col in ['均值','标准差','均值95%区间下限','均值95%区间上限']:stats[col]/=10000
    normal=stats[stats.情景=='正常市场'].iloc[0]
    zero=stats[stats.情景=='目标与自动零效应'].iloc[0]
    conversion_summary=pd.read_csv(dest/'tables/marketing_conversion_summary.csv')
    converted90=conversion_summary[np.isclose(conversion_summary.客户转化率,.9)].iloc[0]
    fixed=c['customers']*c['months']/12*c['marketing_per_customer_year']+c['it_cost']
    mean_conversion_min=fixed/(normal['均值']*10000+fixed)
    qmin=float(conditions.loc[conditions.临界条件=='客户转化率盈亏下限','数值'].iloc[0])
    conversion_text=f'''自有渠道营销的适用条件是足够的产品转化及费用预算兑现。单次基准的均匀转化盈亏下限为{qmin:.2%}，20次平均贡献对应下限为{mean_conversion_min:.2%}。相对基准少转化10%（转化率90%）时，20次三年增量贡献均值{converted90['三年增量贡献均值元']/10000:.2f}万元，均值95%区间[{converted90['均值95%下限元']/10000:.2f}, {converted90['均值95%上限元']/10000:.2f}]万元。

转化率是相对本模型100%产品覆盖基准的实现比例，不是银行渠道已经实测的绝对获客转化率。未转化客户沿用配对传统存款路径；全部1万目标客户仍承担营销预算和一次性IT，只有已转化客户的产品运营、机制及加点费用按比例发生。各客户被均匀转化且与潜在收益独立，使用已运行配对路径的期望组合，未重新设定客户利率敏感度，也未减少必要支出。若流失主要集中在高价值客户，或低成本渠道同时削弱客户使用强度，本阈值不再适用，需真实渠道数据验证。'''
    budget=pd.read_csv(dest/'tables/operating_budget.csv');budget_show=budget.copy()
    budget_show['三年实际测算元']=(budget_show.三年实际测算元/10000).round(4)
    budget_show=budget_show.rename(columns={'三年实际测算元':'三年测算万元'})
    budget_show['预算参数']=budget_show.预算参数.astype(object).where(budget_show.预算参数.notna(),'按实际发生量')
    metric_show=pd.read_csv(dest/'tables/operating_metrics.csv')
    metric_show[['传统存款','同心存','差额']]=metric_show[['传统存款','同心存','差额']].astype(object)
    for idx,row in metric_show.iterrows():
        for col in ['传统存款','同心存','差额']:metric_show.loc[idx,col]=f'{row[col]:.4%}' if row.单位=='比例' else f'{row[col]/10000:,.2f}'
    metric_show['单位']=metric_show.单位.replace({'元':'万元','比例':'百分比（差额为百分点）'})
    be=conditions.copy()
    be['数值']=be.apply(lambda row:f'{row.数值:.4%}' if row.单位.startswith('比例') or row.单位=='小数年率' else f'{row.数值:,.2f}',axis=1)
    auto_text=('本次扫描中，在自动行为效应为1、其他条件固定时，首个非负利润网格点的开通率为'
      f"{auto_threshold['自动开通率']:.0%}，实际开通{auto_threshold['自动实际开通人数']:.0f}人，累计执行{auto_threshold['自动执行额累计元']/10000:.2f}万元，全行日均增量{auto_threshold['全行新增日均存款元']/10000:.2f}万元。"
      if auto_threshold else '本次自动行为效应为1的0—100%开通率网格内，没有找到非负利润点。')
    auto_text+='这是有限网格的条件结果，不是连续最小开通率；全行日均增量包含所有机制的共同影响，不能归因于自动储蓄单一机制。'
    mechanisms=f'''## 经营机制与客户预算

每次新增配置、活期再配置或到期续存，以Softmax选择活期、3个月、6个月、1年、2年、3年：P(k)=exp(U(k)/τ)/Σexp(U(j)/τ)。效用为利率偏好×报价年率/1%减流动性偏好×锁定年数、预计提前支取概率×预期利息损失及目标到期错配惩罚；τ={o['term_temperature']}。未来用款概率与目标期限进入选择，银行FTP不进入客户效用。报价按当期可用加点资格加权；客户对加点的注意程度另做零响应检验。原合同期限、基础利率和加点均锁定，只有新签/续存部分重新选择。

目标储蓄将教育、购房、养老设为三种示例目标：金额分别为月收入的{o['goal_income_multiples']}倍，期限分别为{o['goal_horizon_months']}个月。双方承担相同的目标到期用款和必要生活支出，只有同心存提供额外计划机制。缺口/剩余月数形成计划金额，再受可支配资金、执行概率和情景效应约束；不直接提高留存概率。目标设立率{o['goal_adoption']:.0%}、计划执行概率{o['goal_follow_probability']:.0%}、效应系数{o['goal_effect']}均为假设，不是中国客户调查估计。

自动储蓄自愿开通率{o['auto_adoption']:.0%}，约定月收入比例{o['auto_income_ratio']:.0%}，执行成功概率{o['auto_success']:.0%}，当月暂停概率{o['auto_pause']:.0%}；暂停仅按月模拟，未建立长期退出状态。先支付必要支出，再按真实可用资金封顶，余额不足则部分执行或失败。效应为0时仅替代原本手动储蓄，不额外增加储蓄总额。工资是两产品相同的外生收入，不因自动储蓄增加。

支取优先动用工资结算及产品活期、本行其他活期，然后到期本金，最后未到期定期，类内按批次先后处理。未到期支取部分冲回定期应计利息，按活期和实际持有月数结算；未支取部分合同不变。台账区分资金原始入行月份与当前合同签订月份，到期续存不重置资金年龄。

全行范围包括本产品、本行期初存量账户及工资结算账户。初始本行其他账户为产品初始本金的{o['initial_origin_balance_ratio']:.0%}，有限可迁移；外部钱包为{o['initial_wallet_income_months']}个月收入，两者都属于双方相同的期初财富。工资入账是全行外部流入一次，工资转储、本行旧资金迁移、到期续存均为内部转移；真实对外支取才减少全行本金。自动执行总额、尚在产品内的自动归因本金、因机制产生的全行净增量是不同口径，不能相互替代。

月初发生现金流、月内本金恒定，以月余额近似日均。已付利息单独列入客户收益结算池，不复投，也不作为额外储蓄收入；该池不在本金预算中。本金预算逐客满足：全行本金＋外部钱包＋实际累计支出＝初始财富＋累计外生收入。单笔合同按批次轻量管理，不模拟真实逐日核心账务。
'''
    rule=f'''# 同心存完整产品制度

资料整理日：{c['as_of']}。参考银行为招商银行，所有报价为课程设计情景，适用发行上限尚未核实。

## 评分与等级

S={w[0]:.8f}C+{w[1]:.8f}R+{w[3]:.8f}T，各项0—100分。收入、代发身份及绝对财富不直接进入评分，全部资金等比例缩放不改变分数。

- C持续储蓄：存入月后留出3个完整月份检验期，再观察最近12个存入月；该月净合格存入不少于月初余额的1%，且对应资金批次当前剩余不少于该月净存入的80%，才计为合格月。C=合格月数/12×100，历史不足补零。本行旧存量迁移不计合格新增，当前工资转储属于客户当期储蓄，但不是第二次全行外部流入。
- R批次留存：窗口最多12个月，当前仍在账的窗口起点本金/窗口起点本金×min(已观察月数/12,1)×100，封顶100；后续新增不能掩盖既有本金流失。
- T资金年龄：当前本金加权平均实际资金年龄/24个月×100，封顶100；续存不重置年龄。空账户各项为0。

{md(grade)}

表列评分、最短存续及活跃要求同时满足；所有客户从V1开始，月初按已完成月份重算，每月最多升一级，降级按实际条件执行。清零后账户连续月数重置，恢复后按同样规则成长。最高级还须满足①C≥50且T≥50，或②R≥85且T≥75，长期持有者也有可达路径，不设等级人数配额。评分、权重、公平性和等级配置均通过冻结文件校验。

## 各等级合同利率

{md(rate_show)}

来源：[招商银行挂牌页]({CMB})，表列基础利率生效日2025-05-20；不是对当前可执行发行上限的确认。1BP=0.01个百分点，活期不加点。

加点资金须真实存续至少3个月，到新签或续存定价时才应用等级报价。合格加点总本金受过去6个月可观察月初余额最低值限制，扣除仍在执行的加点合同本金后，剩余额度在当期续存批次间分配；历史不足6月用已有记录，可拆为加点与基础合同部分。新转入本金先签基础合同，不因随后升级追溯改率。支取自由，不另收惩罚费；提前支取按照实际利息变化处理。

{mechanisms}

## 客户与银行价值

客户可通过持续储蓄、真实留存和资金年龄获得合格资金加点；目标计划、自愿自动储蓄与期限配置帮助安排用款。三份Excel分别提供利率计算、规范性成长/公平配对及真实仿真路径、完整经营测算；规范性案例采用指定现金流检验规则，不代表真实客户。

经营采用轻量化开发、自有渠道营销和自动化运营，复用现有手机银行、代发、账户、核验及计息基础设施。营销{c['marketing_per_customer_year']}元/目标客户年、额外运营{c['operation_per_customer_year']}元/已转化产品客户年、一次性IT {c['it_cost']:,.0f}元均为预算假设，不是已核实银行成本，也不表示已有生产系统完成投产。

独立基准种子{c['validation_seed']+1000}的三年增量经营贡献为{v['delta_profit']/10000:.2f}万元；**{status}**。盈利需要符合实测资金、行为及成本条件，不能以等级分布或自动执行总额替代盈利证据。
'''
    (dest/'product/同心存产品说明.md').write_text(rule,encoding='utf-8')
    fcols=['产品','年','全行存款余额','全行日均存款','稳定资金累计','当前满12月资金余额','加权加点BP','综合付息率','经营贡献']
    financial=annual[fcols].copy()
    for col in ['全行存款余额','全行日均存款','稳定资金累计','当前满12月资金余额','经营贡献']:financial[col]=(financial[col]/10000).map(lambda x:f'{x:,.2f}')
    financial['综合付息率']=financial['综合付息率'].map(lambda x:f'{x:.4%}')
    bridgeshow=bridge.copy();bridgeshow['三年增量贡献元']=(bridge.三年增量贡献元/10000).round(4);bridgeshow.columns=['项目','三年增量贡献万元']
    growth=pd.read_csv(dest/'tables/behavior_paths.csv')
    path_table=growth.pivot(index='月',columns='客户ID',values='等级').loc[[3,12,18,24,30,36]].reset_index()
    path_table.columns=['月','持续积累','普通支取','季度储蓄','波动用款','长期持有']
    report=f'''# 同心存经营实验报告

## 实验结论

固定四级制度下，独立基准三年增量经营贡献{v['delta_profit']/10000:.2f}万元，累计历史达标资金增量{v['delta_stable']/10000:.2f}万元。正常市场20次模拟均值{normal['均值']:.2f}万元，均值95%区间[{normal['均值95%区间下限']:.2f}, {normal['均值95%区间上限']:.2f}]万元。**{status}**。单次基准与20次均值使用不同种子，分别列示。

目标及自动储蓄行为效应同时为0时，利率响应仍保留，20次均值为{zero['均值']:.2f}万元。全部行为零效应另单列。这些结果检验盈利是否依赖未获实证的行为假设，不将正向行为效应视为必然。

## 公开资料与情景边界

data/data_sources.csv逐项给出原始出处、链接、统计时间、单位、用途与适用范围。国家统计局2026年前三季度居民收入和消费提供金额尺度，城镇消费/收入27312/44945仅用于情景生活支出比例，不等于客户微观预算校准。招商银行2026年三季报存款102589.11亿元、期末活期占比48.76%提供真实银行结构背景，定期占比可由其补数51.24%推得；模拟期初期限组合仍明确标记为假设。2025年一季度居民储蓄意愿数据保留原统计期，不表述为最新调查。

Blumenstock等AER 2018工资关联自动储蓄试验、Karlan等Management Science 2016目标提醒研究提供机制依据；国外样本、默认加入、匹配奖励与本项目自愿开通不同，不移植效果量。J-PAL的异质及零效果证据支持零/负效应检验。ECB及英格兰银行存款研究支持期限、重定价与利率反应异质性，未估计中国客户Softmax系数。

招商银行2025年金融科技投入129.01亿元、占营收4.31%仅作经营背景，不据此除客户数推算单产品边际IT成本。FTP={c['ftp_rates']}及所有基础行为参数不因预算方案改变；营销{c['marketing_per_customer_year']}元/目标客户年、产品运营{c['operation_per_customer_year']}元/已转化产品客户年、已有共用运营{c['base_operation_per_customer_year']}元/人年，系统{c['it_cost']:,.0f}元一次；另显式计自动成功执行每笔{o['auto_transaction_cost']}元、目标授权客户每月{o['goal_monthly_cost']}元。不得将银行科技总投入等同本模型IT预算。来源中待核实条目不采用数值。

## 轻量化经营预算

复用银行已有渠道及基础系统，仅计本产品额外投入，预算构成如下。没有真实采购报价、工时结算或渠道转化实测支持，不称为已验证成本；开发与渠道预算约束需要银行实际复核。

{md(budget_show)}

上述五项三年合计{budget.三年实际测算元.sum()/10000:.2f}万元；基础存款付息和已有共用运营另在完整财务表扣除，不能把这五项合计误当全行全部成本。营销预算复用现有手机银行、代发和网点触达，不增加单独建设渠道；运营依赖现有自动等级和资格审核，必要的人工处理、接口适配及运维若超预算，增量贡献将下降。IT预算覆盖评分、目标储蓄、现有自动储蓄授权衔接、必要集成测试及发布，假设基础账户/身份核验/交易/计息系统已有可用能力。

## 配对设计与运行方式

每种产品使用相同{c['customers']}名虚拟客户、初始财富、收入、必要消费、目标到期需求和市场随机数。初始合同组合相同；后续选择内生变化。客户收入、财富、储蓄倾向和利率敏感度来自配置分布，不是匿名真实交易。目标和自动授权使用预生成独立随机数，开通率扫描形成嵌套客群，不更换客户。

经营仿真读取config/fixed_scheme.json，校验scoring.py、optimization.py和固定配置SHA256。NSGA-II源码完整保留，本次运行不搜索新制度，不用参数调优选择盈利样本。最终单次种子{c['validation_seed']+1000}，蒙特卡洛种子{c['validation_seed']}—{c['validation_seed']+c['mc_repeats']-1}，行为效应敏感性另用{c['validation_seed']+500}。规范性成长路径与独立行为变体只验证制度，不参与经营参数选择。

{mechanisms}

## 经营核算

全行FTP价值=外部新资金参考价值＋原有资金留存参考价值＋期限结构FTP差额；前两项统一用活期FTP作为参考，第三项为实际合同FTP与参考价值之差。逐项减基础利息、等级加点、营销、产品运营、机制执行、系统与共用运营成本得到经营贡献。产品与传统同口径相减，分解严格闭合：

{md(bridgeshow)}

内部迁移FTP差额及付息差额另列备查，已包含在全行期限结构、基础利息及加点项目，不再叠加扣算；内部转账不增加全行本金。不计未经依据的交叉销售。FTP是内部资金价值情景，不等于贷款收入、行业净息差或包含税费资本风险成本的实际会计利润。

下表货币单位万元，利率为百分比，加点为BP。日均为月均近似；年度人数取年末，流量求和，余额取年末，日均取月平均。综合付息率和加权加点以全行日均为分母。显示金额四舍五入，合计按未舍入原值计算，可能与逐行显示值相加存在0.01万元差异。

{md(financial)}

主要经营指标同口径比较如下；外部流入包括工资入账和外部钱包入行，内部转储不再次计入。净流入为真实流入减真实对外流出，可能因共同目标到期用款呈负值。利率三年按本金余额年加权，非三个年度比率简单相加。

{md(metric_show)}

“稳定资金累计”是各资金批次首次完成12个月观察时剩余本金的历史累计，支取不追溯冲回；“当前满12月资金余额”是当前仍在账且年龄至少12个月的本金。两者均采用全行范围，包含期初原有本金及后续真正外部流入，内部转账不新建资金年龄。它们不是监管NSFR。观察期末不足12月的新资金右删失，同心存{ad['censored']/10000:.2f}万元、传统{bd['censored']/10000:.2f}万元，不算观察失败或成功。

## 盈亏平衡与行为敏感性

{md(be)}

以上分别为单因素条件测算，不能同时相加作为组合方案；额外外部日均本金假设持续三年、按当前组合净利差计值且无新增获客费用，不是仿真客户预算中实际产生的资金。防止流失按已观察原有资金流失时间曲线同比例回补，超过100%表示无可行解；期末留存率提升量表中以百分比显示，数值等于百分点提升幅度。FTP阈值为全行曲线同步平移、冻结现金流后的精确线性根，受负利差和实际期限重定价限制。

{auto_text}

behavior_sensitivity.csv使用目标效应−0.25/0/0.25/0.5与自动效应0/0.5/1交叉，覆盖目标计划反作用、零效果与较高效果。auto_adoption_sensitivity.csv使用8个开通率×3个效应，共24次完整配对经营重算。自动执行量含替代手动储蓄部分；沉淀、外部新资金与执行金额分别列示，不能以执行金额直接计算新增利润。deposit_ftp_sensitivity.csv是获客条件与FTP平移的二维条件网格，不拟合利润曲面。

## 自有渠道营销与客户转化

{conversion_text}

marketing_conversion_raw.csv保存20个种子×10个转化比例的条件期望值；summary表报告均值及其模拟95%区间。基准转化条件另存单次独立样本，包括精确线性盈亏根。该扫描不含渠道转化与客户价值选择偏差，也不宣称投放费用与转化存在已验证因果曲线。

## 蒙特卡洛与压力情景

十一种情景各{c['mc_repeats']}个独立客户种子，合计{11*c['mc_repeats']}项配对结果：十个完整行为仿真情景为正常市场、基础降息20BP且FTP下降30BP、同业优势15BP、第19月额外支取35%、利率响应0.3、利率响应0、FTP收窄60BP、高响应2、目标与自动零效应、全部行为零效应；另有营销转化下降10%的配对路径条件期望。基础曲线下限0，降息情景从起点设定，不追溯改签合同。表中单位万元：

{md(stats[['情景','均值','标准差','均值95%区间下限','均值95%区间上限']])}

区间仅描述给定模型下20个独立种子的模拟均值不确定性；CSV另列单次运行分位数，二者不混用。共同随机数保留产品与传统的配对，场景间也共用同一批种子。公开研究并未使这些行为概率成为实证参数。

## 制度、公平性和核验

四级门槛{s['thresholds']}、最短月数{s['min_months']}、加点{s['bonus_bp']}BP保持不变。规范性路径如下：

{md(path_table)}

评分相关性如下，仅描述相关，不声称三个行为指标独立：

{md(corr.reset_index().rename(columns={'index':'指标'}))}

客户案例表含固定现金流规范性成长案例、公平配对、独立实际运营样本及前8名客户合同签订台账。相同行为不同收入身份及金额缩放的评分不变。群体占比只作描述，不强求不同行为组同分布。

最终基准最大银行本金守恒误差{max(ad['conservation'],bd['conservation']):.3g}元，家庭预算误差{max(ad['wealth_error'],bd['wealth_error']):.3g}元，合同锁定误差{max(ad['lock_error'],bd['lock_error']):.3g}。测试覆盖守恒、生活支出预算、工资只计一次外部流入、有限内部迁移、合同锁率、提前支取、动态期限选择、零效应、公平评分、年度人数和经营分解闭合。完整测试及蒙特卡洛错误上限见validation_summary.json。

## 答辩材料与结论

34组图表统一PNG（320 DPI）与SVG，精选8组见results/figures/答辩精选，其余26组见results/figures/补充图表，清单见figure_manifest.json。所有财务数字由同一运行生成，Excel经营公式与CSV对账。等级激励、目标与自动储蓄、期限配置共同构成产品机制；更稳定资金只有覆盖实际付息和运营成本才转化为经营优势。当前结论为：**{status}**。可行性临界条件是条件目标，需真实客户、FTP及成本数据验证后才能据此经营决策。
'''
    report+='\n## 程序运行\n\n在项目根目录执行（Python 3.10或以上）：\n\n```powershell\npython -m pip install -r requirements.txt\npython run.py\npython -m unittest discover -s tests -v\n```\n\n已保存完整运行结果，可直接查看。重新运行会按相同文件名生成成果；核心参数位于config/parameters.json，固定等级位于config/fixed_scheme.json。\n'
    (dest/'report/同心存实验报告.md').write_text(report,encoding='utf-8')
