import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.special import expit

NAVY='#17365D'; GOLD='#C49B43'; GRAY='#9099A5'
def setup():
    names={f.name for f in font_manager.fontManager.ttflist}
    font=next((f for f in ['Microsoft YaHei','SimHei','Noto Sans CJK SC'] if f in names),'DejaVu Sans')
    plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':11,
       'axes.spines.top':False,'axes.spines.right':False,'axes.prop_cycle':plt.cycler(color=[NAVY,GOLD,GRAY,'#4E8293','#96734B']),
       'svg.fonttype':'path','figure.facecolor':'white','axes.titleweight':'bold'})

def make_figures(cfg,scheme,root,pop,trace,cases,monthly,annual,mc,summary,sensitivity,rates,conditions,auto,deposits):
    setup(); directory=root/'results/figures'; files=[]
    selected=['10_利率热力','12_客户成长','23_收益成本','24_经营瀑布','25_资金留存','26_盈利临界','27_压力情景','34_营销转化']
    def save(name,title,fn,source=None):
        source=source or f'仿真结果；{cfg["customers"]:,}名虚拟客户，{cfg["months"]}个月；金额为人民币'
        fig,ax=plt.subplots(figsize=(10,5.6)); fn(ax)
        ax.set_title(title,loc='left',pad=18,color=NAVY); ax.grid(axis='y',alpha=.16)
        fig.text(.08,.018,source,fontsize=8,color='#66717C')
        fig.tight_layout(rect=(0,.05,1,1))
        target=directory/('答辩精选' if name in selected else '补充图表');target.mkdir(parents=True,exist_ok=True)
        for ext in ['png','svg']: fig.savefig(target/f'{name}.{ext}',dpi=320)
        plt.close(fig); files.append((name,title))
    save('01_居民收支','居民人均收入与消费：城乡比较',lambda a:(a.bar(np.arange(3)-.18,[34230,44945,18809],.36,label='可支配收入'),a.bar(np.arange(3)+.18,[22354,27312,15218],.36,label='消费支出'),a.set_xticks(range(3),['全国','城镇','农村']),a.set_ylabel('元/人，前三季度累计'),a.legend()),'公开统计；国家统计局，2026年前三季度；来源见data_sources.csv')
    save('02_存款结构','人民币存款规模与部门结构',lambda a:(a.barh(['住户','非金融企业','机关团体','财政','非银','境外'],np.array([1752979,835793,413749,79489,392964,19486])/10000),a.set_xlabel('万亿元')), '公开统计；中国人民银行2026Q3货币政策报告表3；非住户内部期限结构数据未取得')
    save('03_基础利率','招商银行储蓄存款挂牌利率',lambda a:(a.plot(range(6),np.array(cfg['base_rates'])*100,marker='o'),a.set_xticks(range(6),['活期','3个月','6个月','1年','2年','3年']),a.set_ylabel('年利率（%）')),'公开挂牌；招商银行，2025-05-20起执行，2026-12-03检索；非发行报价')
    save('04_客户分布','虚拟客户的收入与初始存款分布',lambda a:(a.hist(np.log10(pop['income']),bins=40,alpha=.8,label='月收入'),a.hist(np.log10(pop['initial']),bins=40,alpha=.6,label='初始本金'),a.set_xlabel('金额以10为底的对数（元）'),a.set_ylabel('客户数'),a.legend()))
    def response(a):
        bp=np.linspace(0,20,100)
        for name,f in cfg['response_levels'].items(): a.plot(bp,expit(2.5+f*.55*bp/10),label=name+'响应')
        a.set_xlabel('有效加点（BP）'); a.set_ylabel('示意留存概率'); a.legend()
    save('05_激励响应','激励响应：假设机制而非实证拟合',response,'情景函数；固定基础留存截距2.5，仅展示利率项；非真实客户估计')
    save('06_运行机制','同心存产品经营运行机制',lambda a:diagram(a,['同一收入、支出与初始财富','目标储蓄与自愿自动储蓄','固定公平等级与资金资格','Softmax期限配置与锁定合同','流动性优先支取与全行资金台账','经营贡献、零效应与临界条件验证']))
    save('07_评分权重','行为评分权重',lambda a:(a.bar(['C持续储蓄','R批次留存','T资金年龄'],np.array([scheme['weights'][0],scheme['weights'][1]+scheme['weights'][2],scheme['weights'][3]])*100),a.set_ylabel('权重（%）')))
    levels=np.arange(1,scheme['levels']+1)
    save('08_等级门槛','等级成长条件：同心值与最短存续月数',lambda a:(a.plot(levels,scheme['thresholds'],marker='o',label='同心值门槛（分）'),a.plot(levels,scheme['min_months'],marker='s',label='最短存续（月）'),a.set_xticks(levels),a.set_xlabel('等级'),a.set_ylabel('分 / 月（分别标注）'),a.legend()))
    save('09_等级加点','合格定期资金的等级加点',lambda a:(a.step(levels,scheme['bonus_bp'],where='mid'),a.scatter(levels,scheme['bonus_bp'],color=GOLD),a.set_xticks(levels),a.set_xlabel('等级'),a.set_ylabel('加点（BP）')))
    save('10_利率热力','各等级与期限的情景合同年利率',lambda a:heat(a,rates.iloc[:,2:].to_numpy()*100,['等级'+str(i) for i in levels],rates.存款期限.tolist(),'%'))
    save('11_客户利息','1万元合格本金持有一年：新增合同利息',lambda a:(a.bar(['传统']+['等级'+str(i) for i in levels],10000*np.r_[cfg['base_rates'][3],np.array(cfg['base_rates'][3])+np.array(scheme['bonus_bp'])/10000]),a.set_ylabel('一年到期利息（元）')),'情景合同示例；已满足全部加点资格，不代表新客户立即获得加点')
    save('12_客户成长','四类客户的36个月同心值成长',lambda a:[(a.plot(g.月,g.同心值,label=name),a.set_xlabel('月'),a.set_ylabel('同心值（分）'),a.legend()) for name,g in cases[cases.客户ID<4].groupby('案例',sort=False)])
    end=trace[trace.月==cfg['months']].copy()
    save('13_指标相关','评分指标相关性检查',lambda a:heat(a,end[['C','R','T']].corr().to_numpy(),list('CRT'),list('CRT'),'相关系数',True))
    save('14_群体成长','收入分组与代发身份的最高等级占比',lambda a:groupfair(a,end,scheme['levels']))
    save('15_公平配对','相同资金行为、不同收入身份：评分完全一致',lambda a:[(a.plot(g.月,g.同心值,label=name,linestyle='--' if name.endswith('乙') else '-'),a.set_xlabel('月'),a.set_ylabel('同心值（分）'),a.legend()) for name,g in cases[cases.客户ID>=4].groupby('案例')])
    a=monthly[monthly.产品=='同心存'];b=monthly[monthly.产品=='传统存款']
    terms=[0,3,6,12,24,36];names=['活期','3个月','6个月','1年','2年','3年']
    choice=np.array([a[f'选择{t}月本金'].sum() for t in terms]);choice/=max(choice.sum(),1)
    save('16_期限选择','新增配置与续存的期限选择分布',lambda ax:(ax.bar(names,choice*100),ax.set_ylabel('配置本金占比（%）')),'仿真结果；按实际配置本金加权；含续存与活期再配置，不等于全行外部新增')
    save('17_目标储蓄','目标储蓄的实际资金进度',lambda ax:goals(ax,trace))
    save('18_自动储蓄','自动执行总额与产品在账资金',lambda ax:(ax.plot(a.月,a.自动额累计/10000,label='累计执行额'),ax.plot(a.月,a.自动资金产品余额/10000,label='尚在产品中的归因本金'),ax.set_xlabel('月'),ax.set_ylabel('万元'),ax.legend()),'仿真结果；执行额含手动储蓄替代，不等于全行新增；工资转储只计内部转移')
    save('19_用款匹配','期初流动资金与当月用款需求',lambda ax:(ax.plot(a.月,a.期初可用活期及到期本金/10000,label='期初可用活期及已到期本金'),ax.bar(a.月,a.外部支取/10000,alpha=.5,label='当月对外实际支取'),ax.set_xlabel('月'),ax.set_ylabel('万元'),ax.legend()))
    amounts=[a['期限0月余额']+a['本行其他账户余额']]+[a[f'期限{t}月余额'] for t in terms[1:]]
    save('20_期限结构','全行存款期限结构',lambda ax:(ax.stackplot(a.月,*[v/1e8 for v in amounts],labels=names),ax.set_xlabel('月'),ax.set_ylabel('亿元'),ax.legend(ncol=3)), '仿真结果；全行口径包括产品及本行结算账户；内部转账不增加总量')
    save('21_资金余额','传统存款与同心存的全行资金余额',lambda ax:[(ax.plot(g.月,g.全行存款余额/1e8,label=name),ax.set_xlabel('月'),ax.set_ylabel('亿元'),ax.legend()) for name,g in monthly.groupby('产品',sort=False)])
    save('22_等级分布','固定制度下的客户等级成长',lambda ax:(ax.stackplot(a.月,*[a[f'等级{i}人数'] for i in levels],labels=['等级'+str(i) for i in levels]),ax.set_xlabel('月'),ax.set_ylabel('客户数'),ax.legend(ncol=scheme['levels'])))
    save('23_收益成本','三年经营贡献与传统存款比较',lambda ax:annual_profit(ax,annual),f'情景仿真；三年合计：传统{b.经营贡献.sum()/10000:.2f}万元，同心存{a.经营贡献.sum()/10000:.2f}万元')
    save('24_经营瀑布','全行增量经营贡献分解',lambda ax:waterfall(ax,a,b))
    save('25_资金留存','全行原有本金的实际留存',lambda ax:(ax.plot(a.月,a.原有资金留存/1e8,label='同心存'),ax.plot(b.月,b.原有资金留存/1e8,label='传统存款'),ax.set_xlabel('月'),ax.set_ylabel('原有本金（亿元）'),ax.legend()))
    save('26_盈利临界','额外运营预算与增量盈利边界',lambda ax:operating_boundary(ax,a,b,conditions),'条件测算；仅改变三年产品运营与机制费用总额，资金行为、营销和IT预算固定')
    stat=summary[summary.指标=='delta_profit']
    save('27_压力情景','市场与零行为效应验证',lambda ax:(ax.barh(stat.情景,stat.均值/10000,xerr=(stat['均值95%区间上限']-stat.均值)/10000),ax.axvline(0,color=GRAY),ax.set_xlabel('万元；误差线为模拟均值95%区间')))
    matrix=deposits.pivot(index='额外外部日均存款元',columns='FTP平移BP',values='三年增量贡献元')/10000
    save('28_存款FTP敏感性','外部日均存款与FTP利差条件',lambda ax:heat(ax,matrix.to_numpy(),[f'{x:.0f}BP' for x in matrix.columns],[f'{x/10000:.0f}万' for x in matrix.index],'增量贡献（万元）'))
    save('29_仿真分布','正常市场经营贡献的不确定性',lambda ax:(ax.hist(mc[mc.情景=='正常市场'].delta_profit/10000,bins=10),ax.set_xlabel('三年增量经营贡献（万元）'),ax.set_ylabel('次数')),f'独立种子{cfg["mc_repeats"]}次；模型不确定性，不是真实市场验证')
    save('30_稳定资金','历史达标贡献与当前稳定余额',lambda ax:[(ax.plot(g.月,g.稳定资金累计/1e8,label=name+'累计达标'),ax.plot(g.月,g.当前满12月资金余额/1e8,linestyle='--',label=name+'当前余额'),ax.set_xlabel('月'),ax.set_ylabel('亿元'),ax.legend()) for name,g in monthly.groupby('产品',sort=False)])
    save('31_提前支取','提前支取与客户实际利息',lambda ax:early_interest(ax,a))
    matrix=auto.pivot(index='自动行为效应',columns='自动开通率',values='三年增量贡献元')/10000
    save('32_自动开通敏感性','自动开通率与经营可行性',lambda ax:heat(ax,matrix.to_numpy(),[f'{x:.0%}' for x in matrix.columns],[str(x) for x in matrix.index],'增量贡献（万元）'),'仿真参数扫描；目标储蓄效应固定，非因果估计；效应0表示只替代既有手动储蓄')
    save('33_经营指标对照','同一客户群体的经营指标对照',lambda ax:comparison(ax,a,b))
    conversion=pd.read_csv(root/'results/tables/marketing_conversion_summary.csv')
    save('34_营销转化','自有渠道营销的转化条件',lambda ax:conversion_plot(ax,conversion),'条件期望组合；20个配对种子；均匀转化，不代表已验证渠道效果；营销及IT全部承担')
    import json
    (root/'results/report/figure_manifest.json').write_text(json.dumps({'figures':[n for n,t in files],'selected':selected,'paths':{n:f'{"答辩精选" if n in selected else "补充图表"}/{n}' for n,t in files}},ensure_ascii=False,indent=2),encoding='utf-8')

def goals(a,trace):
    data=trace[trace.目标授权 & (trace.月<=trace.预计目标到期月)]
    for name,g in data.groupby('目标类型',sort=False):
        avg=g.groupby('月').目标资金进度.mean()*100;a.plot(avg.index,avg.values,label=name)
    a.set_xlabel('月');a.set_ylabel('目标资金进度（%）');a.legend()

def annual_profit(a,d):
    b=d[d.产品=='传统存款'];p=d[d.产品=='同心存'];x=np.arange(len(p))
    a.bar(x-.18,b.经营贡献/10000,.36,label='传统存款');a.bar(x+.18,p.经营贡献/10000,.36,label='同心存')
    a.set_xticks(x,[f'第{i}年' for i in p.年]);a.set_ylabel('年度经营贡献（万元）');a.legend(loc='upper left')
    for i,delta in enumerate((p.经营贡献.to_numpy()-b.经营贡献.to_numpy())/10000):
        a.text(i,max(p.经营贡献.iloc[i],b.经营贡献.iloc[i])/10000+3,f'增量{delta:+.2f}万',ha='center',color=NAVY,fontsize=10)
    a.margins(y=.18)

def operating_boundary(a,p,b,conditions):
    cap=float(conditions.loc[conditions.临界条件=='三年额外运营总成本上限','数值'].iloc[0]);current=p.产品运营成本.sum()+p.机制运营成本.sum()
    x=np.linspace(0,max(cap*1.5,current*1.5,1),100);a.plot(x/10000,(cap-x)/10000)
    a.scatter([current/10000],[(p.经营贡献.sum()-b.经营贡献.sum())/10000],color=GOLD,label='当前预算情景')
    a.axhline(0,color=GRAY);a.axvline(cap/10000,color=GRAY,ls='--',alpha=.6,label=f'费用上限{cap/10000:.2f}万元')
    a.set_xlabel('三年额外产品运营及机制费用（万元）');a.set_ylabel('三年增量贡献（万元）');a.legend()

def conversion_plot(a,d):
    x=d.客户转化率.to_numpy()*100;y=d.三年增量贡献均值元.to_numpy()/10000
    a.plot(x,y,marker='o',label='三年增量贡献均值')
    a.fill_between(x,d['均值95%下限元'].to_numpy()/10000,d['均值95%上限元'].to_numpy()/10000,alpha=.18,label='模拟均值95%区间')
    root=-100*y[0]/(y[-1]-y[0]) if abs(y[-1]-y[0])>1e-12 else np.nan
    if 0<=root<=100:a.axvline(root,color=GOLD,ls='--',label=f'条件均值盈亏点{root:.2f}%')
    a.axhline(0,color=GRAY);a.set_xlabel('相对基准覆盖的客户转化比例（%）');a.set_ylabel('三年增量贡献（万元）');a.legend()

def early_interest(a,d):
    rate=d.提前支取本金/np.maximum(d.产品支取本金,1e-9)*100
    a.plot(d.月,rate,color=NAVY,label='提前支取本金比例');a.set_xlabel('月');a.set_ylabel('提前支取比例（%）')
    right=a.twinx();right.plot(d.月,d.实付利息/10000,color=GOLD,label='全行实际付息');right.set_ylabel('实际付息（万元）')
    a.legend(loc='upper left');right.legend(loc='upper right')

def comparison(a,p,b):
    values=np.array([[p.全行日均存款.mean(),b.全行日均存款.mean()],
      [p.当前满12月资金余额.iloc[-1],b.当前满12月资金余额.iloc[-1]]])/1e8
    x=np.arange(2);a.bar(x-.18,values[:,0],.36,label='同心存');a.bar(x+.18,values[:,1],.36,label='传统存款')
    a.set_xticks(x,['三年全行日均存款','期末满12个月余额']);a.set_ylabel('亿元');a.legend()

def diagram(a,labels):
    a.axis('off')
    for i,s in enumerate(labels):
        y=.94-i*.17
        a.text(.5,y,s,ha='center',va='center',bbox=dict(boxstyle='round,pad=.5',fc='#EDF1F5',ec=NAVY),transform=a.transAxes)
        if i<len(labels)-1: a.annotate('',xy=(.5,y-.11),xytext=(.5,y-.04),xycoords='axes fraction',arrowprops={'arrowstyle':'->','color':GOLD})
def heat(a,values,x,y,unit,signed=False):
    im=a.imshow(values,cmap='RdBu_r' if signed else 'YlGnBu',aspect='auto',vmin=-1 if signed else None,vmax=1 if signed else None)
    a.set_xticks(range(len(x)),x);a.set_yticks(range(len(y)),y)
    for i in range(len(y)):
        for j in range(len(x)): a.text(j,i,f'{values[i,j]:.2f}',ha='center',va='center',color='white' if values[i,j]>np.nanmax(values)*.7 else NAVY,fontsize=10)
    a.figure.colorbar(im,ax=a,label=unit)
def groupfair(a,d,top):
    d=d.copy();d['收入组']=pd.qcut(d.收入,4,labels=['低','中低','中高','高'])
    g=d.groupby(['收入组','代发'],observed=True).等级.apply(lambda x:np.mean(x==top)).unstack()
    g.plot.bar(ax=a,color=[NAVY,GOLD]);a.set_ylabel('最高等级客户占比');a.legend(['非代发','代发']);a.tick_params(axis='x',rotation=0)
def waterfall(a,p,b):
    from .financial import contribution_bridge
    d=contribution_bridge(p,b);running=0.
    labels=['新资金','原有留存','期限结构','基础利息','等级加点','营销','运营','机制费用','系统','共用费用']
    for i,value in enumerate(d.三年增量贡献元/10000):
        a.bar(i,value,bottom=running,color=NAVY if value>=0 else GOLD)
        a.text(i,max(running,running+value)+2,f'{value:+.2f}',ha='center',fontsize=8);running+=value
    a.bar(len(d),running,color=GRAY);a.text(len(d),max(running,0)+2,f'{running:+.2f}',ha='center',fontweight='bold',color=NAVY)
    a.set_xticks(range(len(d)+1),labels+['净增量'],rotation=25);a.margins(y=.12)
    a.axhline(0,color=GRAY);a.set_ylabel('万元')
