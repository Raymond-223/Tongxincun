"""Verified public observations and explicit assumptions, not fitted microdata."""
import json
import pandas as pd

NBS='https://www.stats.gov.cn/sj/zxfbhjd/202610/t20261019_1965612.html'
CMB='https://fin.paas.cmbchina.com/'
BANK='https://s3gw.cmbimg.com/lb5001-cmbweb-prd-1255000097/cmbir/20261030/3170338a-b297-4f7d-8a18-de6bbd1d7f24.pdf'
PBC='https://cif.mofcom.gov.cn/cif/html/upload/20261123141508627_2026%E5%B9%B4%E7%AC%AC%E4%B8%89%E5%AD%A3%E5%BA%A6%E4%B8%AD%E5%9B%BD%E8%B4%A7%E5%B8%81%E6%94%BF%E7%AD%96%E6%89%A7%E8%A1%8C%E6%8A%A5%E5%91%8A.pdf'
SURVEY='https://wuhan.pbc.gov.cn/diaochatongjisi/116219/116227/5791304/2025072514365234083.pdf'
POLICY='https://www.pbc.gov.cn/zhengcehuobisi/125207/125227/125957/4021036/8d39aa9d730046c896289d17c09346d2/2021020821282167078.pdf'

def build_sources(cfg,root):
    rows=[]
    def add(name,value,unit,period,publisher,url,use,kind='直接引用',note=''):
        rows.append(dict(数据名称=name,数值=value,单位=unit,统计时间=period,发布机构=publisher,原始链接或DOI=url,模型用途=use,性质=kind,资料整理日期=cfg['as_of'],说明=note))
    for name,value in [('全国收入',34230),('全国消费',22354),('城镇收入',44945),('城镇消费',27312),('农村收入',18809),('农村消费',15218)]:
        add(name,value,'元/人','2026年前三季度','国家统计局',NBS,'宏观展示；城镇收入除9仅提供虚拟客户收入均值尺度')
    for term,rate in zip(['活期','3个月','6个月','1年','2年','3年'],cfg['base_rates']):
        add(term+'挂牌年利率',rate,'小数年率','2025-05-20起执行，2026-12-03检索','招商银行',CMB,'合同基础利率；仅情景加点，上限未核实')
    for name,val in [('人民币各项存款',3494460),('住户存款',1752979),('非金融企业存款',835793),('机关团体存款',413749),('财政性存款',79489),('非银存款',392964),('境外存款',19486)]:
        add(name,val,'亿元','2026-09-30','中国人民银行（商务部转载原报告）',PBC,'规模及部门结构展示；不是客户余额校准',note='报告表3；采用可核实完整结构口径')
    add('人民币存款余额',350.65,'万亿元','2026-10-31','中国人民银行（上海市委金融办转载）','https://jrj.sh.gov.cn/SCGK194/20261116/00d09e641a1148d5bdee81e3f0f483de.html','最新总量背景，不与9月结构混合')
    add('住户存款年内新增',8.47,'万亿元','2026年1—10月','中国人民银行（上海市委金融办转载）','https://jrj.sh.gov.cn/SCGK194/20261116/00d09e641a1148d5bdee81e3f0f483de.html','背景，非住户存款余额')
    for name,val,unit in [('招行客户存款',102589.11,'亿元'),('招行零售存款',46757.26,'亿元'),('招行公司存款',55831.85,'亿元'),('招行期末活期占比',.4876,'比例')]:
        add(name,val,unit,'2026-09-30','招商银行',BANK,'参考银行经营尺度；不将模拟样本外推全行',note='三季报负债段；期限分布仅以约50%活期作为情景锚点')
    add('招行活期日均占比',.4975,'比例','2026年1—9月','招商银行',BANK,'虚拟期限客户结构50%活期的参考；客户数比例不等于余额比例')
    add('招行期末定期占比',1-.4876,'比例','2026-09-30','招商银行',BANK,'参考银行期限结构','推导计算','1－期末活期占比48.76%；不等于模拟客户数量分布')
    add('招行零售客户数',2.36,'亿户','2026-09-30','招商银行',BANK,'参考银行客户规模背景，不据此外推样本',note='三季报4.7；含借记卡和信用卡客户')
    add('行业净息差','附件尚未完整取得，不采用数值','年率','2026年前三季度','国家金融监督管理总局','https://www.nfra.gov.cn/cn/view/pages/ItemDetail.html?docId=1279786','资料检索记录；未用作FTP',kind='待核实，不采用',note='官方发布页已定位，动态附件未完整获取；不作为数值输入')
    add('招行净利息收益率',.0182,'年率','2026年1—9月','招商银行',BANK,'参考银行经营指标，仅背景，不等于FTP',note='三季报主要财务比率表')
    add('更多储蓄意愿',.622,'受访储户比例','2025Q1','中国人民银行',SURVEY,'定性背景；不能解释为每月储蓄概率',note='已核实报告，未声称是截至日最新调查')
    add('存款利差与资金流动研究','10.1093/qje/qjx019','DOI','2017','Drechsler, Savov & Schnabl','https://doi.org/10.1093/qje/qjx019','支持利差影响资金流动的机制；未移植美国参数')
    add('存款利率弹性与冲击差异','英国研究，不移植数值','文献','2015','英格兰银行','https://www.bankofengland.co.uk/working-paper/2015/the-rate-elasticity-of-retail-deposits-in-the-uk-a-macroeconomic-investigation','低/零响应与异质性检验依据；不是中国Logistic系数')
    add('存款成本与期限结构','新定期与活期重定价差异','研究','2023-05','欧洲中央银行','https://www.ecb.europa.eu/press/financial-stability-publications/fsr/focus/2023/html/ecb.fsrbox202305_04~7fbb3af52c.da.html','识别期限结构局限；不移植欧洲参数')
    add('CHFS数据更新公告','2011—2023七轮','调查年份','2026-12-03','西南财经大学CHFS','https://chfs.swufe.edu.cn/info/1041/4211.htm','家庭异质性建模的研究背景；未取得授权微观数据，未进行训练')
    add('提前支取计息约束','按活期计息，不采用靠档计息','规则','2020Q4货币政策报告','中国人民银行',POLICY,'合同及提前支取处理')
    add('存款市场化调整机制','参考市场利率合理调整','规则','2022Q1货币政策报告','中国人民银行','https://www.pbc.gov.cn/zhengcehuobisi/125207/125227/125957/4584071/b455ea168faa400199173a3f02bd2db1/2022050917023223026.pdf','定价边界；未核实本产品现行适用加点上限')
    add('合格储蓄月批次保留要求',.8,'该月净外部存入的比例','产品规则','课程设计规范性约束','','防止已循环支取资金继续累积频次分','情景假设','规则设定，不是客户实证参数')
    add('自动工资储蓄默认选项研究','10.1257/aer.20171676','DOI','2018','Blumenstock, Callen & Ghani / AER','https://pubs.aeaweb.org/doi/10.1257/aer.20171676','说明工资关联自动储蓄可能影响参与；不移植阿富汗实验效应或默认开通做法',note='自愿授权；本项目开通率、成功率、暂停率均为假设')
    add('目标提醒与储蓄研究','10.1287/mnsc.2015.2296','DOI','2016','Karlan et al. / Management Science','https://pubsonline.informs.org/doi/abs/10.1287/mnsc.2015.2296','支持目标显著性机制及效果异质性；不将国外平均效果作为中国系数')
    add('目标与提醒效果不稳定','目标单独设置未必改善储蓄','研究结论','研究网页检索2026-12-04','J-PAL','https://www.povertyactionlab.org/print/pdf/node/2346','支持零效应、负效应与退出情景，未用于数值校准')
    add('招行信息科技投入',129.01,'亿元','2025全年','招商银行','https://s3gw.cmbimg.com/lb5001-cmbweb-prd-1255000097/cmbir/20260327/7522b005-0c53-4c12-92a3-dc3cdd23e18d.pdf','数字化费用背景，不用全行平均投入推算本产品边际成本',note='2025可持续发展报告数字金融指标；项目IT和单笔费用仍为情景假设')
    add('消费收入比尺度',27312/44945,'比例','2026年前三季度城镇人均数据','国家统计局',NBS,'必要生活支出的情景尺度锚点','推导计算','27312/44945；宏观比例不证明微观家庭消费率')
    add('评分单项权重下限',.2,'权重比例','产品规则','课程设计规范性约束','','避免优化完全忽略某一行为维度','情景假设','C、R、T三项各至少20%')
    add('最高级行为资格','C≥50且T≥50，或R≥85且T≥75','分数条件','产品规则','课程设计规范性约束','','持续积累与长期持有两条成长路径','情景假设','不是等级人数配额或真实客户统计')
    derived={'monthly_income_mean':('44945/9','NBS城镇收入仅尺度参考'),'term_share':('约50%活期','参考银行余额比不等于客户数比，其余期限均为假设')}
    units={'ftp_rates':'小数年率，按活期至三年期顺序','internal_origin_rate':'小数年率','internal_origin_ftp':'小数年率',
           'marketing_per_customer_year':'元/人/年','operation_per_customer_year':'元/人/年','base_operation_per_customer_year':'元/人/年',
           'it_cost':'元，一次列支','monthly_income_mean':'元/人/月','initial_balance_median':'元/人',
           'rate_beta_per_10bp':'每10BP的Logistic对数几率系数','reward_log_beta':'ln(1+月奖励/元)的Logistic系数',
           'wait_beta':'每等待月的Logistic系数','extra_cost_budget_ratio':'元额外成本/元余额年','qualifying_net_ratio':'净外部存入/期初余额',
           'score_window':'月','age_score_cap':'月','seasoning_months':'月','bonus_cap_window':'月','max_bonus_bp':'BP'}
    operation_units={'consumption_income_ratio':'比例','initial_wallet_income_months':'月收入倍数','initial_origin_balance_ratio':'比例',
      'extra_need_income_ratio':'月收入比例','goal_adoption':'比例','goal_effect':'无量纲行为系数','goal_follow_probability':'比例',
      'goal_income_multiples':'月收入倍数，教育/购房/养老','goal_horizon_months':'月，教育/购房/养老','auto_adoption':'比例',
      'auto_effect':'无量纲行为系数','auto_income_ratio':'月收入比例','auto_success':'比例','auto_pause':'比例',
      'term_rate_utility':'每1%年率效用系数','term_liquidity_utility':'每锁定年流动性效用系数','term_risk_utility':'每1%预期损失效用系数',
      'term_temperature':'Softmax效用尺度','term_goal_mismatch_penalty':'每错配年效用系数','auto_transaction_cost':'元/成功执行笔','goal_monthly_cost':'元/授权客户/月'}
    budget_basis={
      'marketing_per_customer_year':'自有手机银行、企业代发、既有网点和客户触达渠道；每目标客户每年预算4元，不是实测获客成本；全部目标客群承担，转化下降另检验',
      'operation_per_customer_year':'复用自动等级计算、资格校验及储蓄计划管理；每已转化产品客户每年额外预算3.5元，不是银行已验证实际运营成本',
      'it_cost':'复用账户、身份核验和计息基础设施，仅计评分、储蓄计划、必要接口适配、测试与投产的一次性增量开发预算80000元；不是银行报价或已实施系统成本'}
    for key,value in cfg.items():
        if key in ['base_rates','as_of']: continue
        if key=='operations':
            for sub,val in value.items():
                add('operations.'+sub,json.dumps(val,ensure_ascii=False) if isinstance(val,list) else val,operation_units.get(sub,'见配置定义'),'36个月情景','项目情景设定','',
                    '动态期限、目标储蓄、自动储蓄或资金预算','情景假设','未用国外实验系数替代中国客户参数；逐项进行效应或开通率敏感性检验')
            continue
        formula,note=derived.get(key,('',budget_basis.get(key,'未获得真实客户或FTP数据，须进行敏感性或情景检验')))
        if key in budget_basis:formula='轻量化经营预算；非银行已核实实际成本'
        add(key,json.dumps(value,ensure_ascii=False) if isinstance(value,(dict,list)) else value,units.get(key,'见配置字段定义'),'36个月课程设计','项目情景设定',NBS if key=='monthly_income_mean' else '',
            formula or '仿真/规则/成本配置','推导计算' if key=='monthly_income_mean' else '情景假设',note)
    df=pd.DataFrame(rows)
    df.to_csv(root/'data/data_sources.csv',index=False,encoding='utf-8-sig')
    return df
