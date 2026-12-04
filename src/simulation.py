"""Monthly contract batches, household budget and full-bank source accounting.
Interest is paid into a separate settlement pool and is not reinvested.
Original batch IDs survive contract renewals; signed contracts remain locked.
"""
import numpy as np
import pandas as pd
from scipy.special import expit,softmax
from .scoring import indicators,assign

def population(cfg,n=None,seed=None):
    n=n or cfg['customers'];seed=int(cfg['seed'] if seed is None else seed);rng=np.random.default_rng(seed)
    sig=cfg['income_log_sigma'];b=cfg.get('behavior',{});o=cfg['operations'];m=cfg['months']
    income=rng.lognormal(np.log(cfg['monthly_income_mean'])-sig**2/2,sig,n)
    p=dict(seed=seed,income=income,initial=rng.lognormal(np.log(cfg['initial_balance_median']),cfg['balance_log_sigma'],n),
      saving=rng.beta(*cfg['saving_beta'],n),payroll=rng.random(n)<cfg['payroll_share'],
      sensitivity=rng.lognormal(b.get('sensitivity_log_mean',-.15),b.get('sensitivity_log_sigma',.5),n),
      loyalty=rng.normal(0,b.get('loyalty_sigma',.6),n),term_idx=rng.choice(6,n,p=cfg['term_share']),
      u=rng.random((m,n,5)),cash_noise=rng.lognormal(b.get('cash_noise_log_mean',-.045),b.get('cash_noise_log_sigma',.3),(m,n)))
    p.update(liquidity=rng.lognormal(0,.45,n),rate_taste=rng.lognormal(0,.3,n),auto_u=rng.random(n),goal_u=rng.random(n),
      goal_type=rng.integers(0,3,n),auto_random=rng.random((m,n,2)),goal_random=rng.random((m,n)),
      planned_need_months=rng.uniform(3,24,n))
    p['goal_target']=income*np.array(o['goal_income_multiples'])[p['goal_type']]
    p['goal_due']=np.array(o['goal_horizon_months'])[p['goal_type']]
    return p

def choose_terms(cfg,rates,bonus,eligible_fraction,liquidity,rate_taste,horizon,need_probability,goal_strength,u,premium_attention=1.):
    """Actual annual contract rates enter utility; no bank FTP enters choices."""
    o=cfg['operations'];term=np.asarray(cfg['term_months']);years=term/12
    quoted=rates[None,:]+bonus[:,None]*eligible_fraction[:,None]*(term[None,:]>0)
    valued=rates[None,:]+premium_attention*(quoted-rates[None,:])
    risk=1-np.exp(-need_probability[:,None]*years[None,:]*12)
    mismatch=np.maximum(term[None,:]-horizon[:,None],0)/12
    utility=(o['term_rate_utility']*rate_taste[:,None]*valued/.01
      -o['term_liquidity_utility']*liquidity[:,None]*years[None,:]
      -o['term_risk_utility']*risk*np.maximum(valued-rates[0],0)/.01
      -o['term_goal_mismatch_penalty']*goal_strength[:,None]*mismatch)
    probabilities=softmax(utility/o['term_temperature'],axis=1)
    selected=(u[:,None]>np.cumsum(probabilities,axis=1)).sum(axis=1)
    return np.minimum(selected,len(term)-1),probabilities

def simulate(cfg,pop,scheme=None,scenario=None,detail=False,forced=None):
    o=cfg['operations'];beh=cfg.get('behavior',{});n=len(pop['income']);m=cfg['months'];scale=cfg['customers']/n
    sc=dict(response=1.,market_bp=0.,ftp_shift=0.,base_shift=0.,shock=0.,goal_effect=o['goal_effect'],auto_effect=o['auto_effect'],auto_adoption=o['auto_adoption'])
    sc.update(scenario or {})
    rates=np.maximum(np.array(cfg['base_rates'])+sc['base_shift'],0);ftps=np.array(cfg['ftp_rates'])+sc['ftp_shift'];demand=rates[0]
    term_options=np.array(cfg['term_months']);idx=np.tile(pop['term_idx'],(m+1,1));start=np.zeros((m+1,n),int)
    end=np.tile(term_options[pop['term_idx']],(m+1,1));base=np.tile(rates[pop['term_idx']],(m+1,1))
    ftp=np.tile(ftps[pop['term_idx']],(m+1,1));bp=np.zeros_like(base);qualified=np.zeros_like(base)
    principal=np.zeros_like(base);principal[0]=pop['initial'];inside=np.zeros_like(base)
    payroll_settlement=np.zeros_like(base);salary_tag=np.zeros_like(base);auto_tag=np.zeros_like(base)
    oldtag=np.zeros_like(base);oldtag[0]=pop['initial']
    ab=np.zeros_like(base);ap=np.zeros_like(base)
    origin=pop['initial']*o['initial_origin_balance_ratio'] if forced is None else np.zeros(n)
    wallet=pop['income']*o['initial_wallet_income_months'] if forced is None else np.zeros(n)
    initial_bank=principal.sum()+origin.sum();initial_wealth=principal.sum(axis=0)+origin+wallet
    original=float(principal.sum());net_history=np.zeros((m,n));out_history=np.zeros_like(net_history)
    balance_history=np.zeros((m+1,n));balance_history[0]=pop['initial'];previous=np.zeros(n,int);tenure=np.zeros(n)
    rng=np.random.default_rng(pop['seed']+15001)
    auto_on=(pop['auto_u']<sc['auto_adoption']) if scheme and forced is None else np.zeros(n,bool)
    goal_on=(pop['goal_u']<o['goal_adoption']) if scheme and forced is None else np.zeros(n,bool)
    paid_total=np.zeros(n);spent_total=np.zeros(n);income_total=np.zeros(n);stable=0.;auto_cum=np.zeros(n)
    conservation=0.;wealth_error=0.;lock_error=0.;records=[];traces=[];audit=[];lastmetrics=np.zeros((n,4));metrics_all=[]
    for t in range(m):
        opening=principal.sum(axis=0);bank_open=opening+origin+payroll_settlement.sum(axis=0);tenure=np.where(opening>1e-7,tenure,0)
        metrics,active=indicators(net_history,out_history,balance_history,principal,t,cfg)
        if scheme:
            score,level=assign(metrics,active,tenure,scheme,previous);level=np.where(opening>1e-7,level,0);previous=level.copy()
            bonus=np.asarray(scheme['bonus_bp'])[level]/10000;waiting=np.maximum(np.asarray(scheme['min_months'])[-1]-tenure,0)
        else:score=np.zeros(n);level=np.zeros(n,int);bonus=np.zeros(n);waiting=np.zeros(n)
        expected_share=np.where(t>=cfg['seasoning_months'],beh.get('expected_eligible_share',.7),0)
        reward=opening*bonus*expected_share
        signal=sc['response']*pop['sensitivity']*(cfg['rate_beta_per_10bp']*bonus/.001*expected_share+cfg['reward_log_beta']*np.log1p(reward/12)-cfg['wait_beta']*waiting*(bonus>0))
        signal-=pop['sensitivity']*sc['market_bp']/10*cfg['rate_beta_per_10bp']
        need=pop['u'][t,:,2]<cfg['need_probability']
        savep=expit(cfg['base_save_intercept']+beh.get('saving_tendency_beta',2)*(pop['saving']-beh.get('saving_center',.3))+beh.get('payroll_beta',.15)*pop['payroll']+signal-beh.get('saving_need_beta',1.1)*need)
        retainp=expit(cfg['base_retention_intercept']+pop['loyalty']+signal-beh.get('retention_need_beta',1.8)*need)
        income=pop['income']*pop['cash_noise'][t] if forced is None else np.zeros(n)
        life=pop['income']*o['consumption_income_ratio']*(.8+.4*pop['u'][t,:,4])+need*pop['income']*o['extra_need_income_ratio']
        goal_bill=np.where(pop['goal_due']==t+1,pop['goal_target'],0)
        requested_expense=life+goal_bill if forced is None else np.zeros(n)
        payroll_in=income*pop['payroll']
        payroll_settlement[t+1]=payroll_in
        wallet+=income-payroll_in;income_total+=income
        from_wallet=np.minimum(wallet,requested_expense);wallet-=from_wallet
        expense_short=requested_expense-from_wallet
        voluntary=bank_open*cfg['withdraw_fraction']*(pop['u'][t,:,1]>retainp)
        if t==18:voluntary+=bank_open*sc['shock']
        requested_out=expense_short+voluntary
        if forced is not None:requested_out=np.asarray(forced['withdrawal'][t]).copy()
        remaining=np.minimum(requested_out,bank_open+payroll_in)
        liquid_begin=(principal*((idx==0)|(end<=t))).sum(axis=0)+origin+payroll_settlement.sum(axis=0)
        product_out=np.zeros(n);origin_out=np.zeros(n);internal_out=np.zeros(n);early=np.zeros(n)
        reversal_b=np.zeros(n);reversal_p=np.zeros(n);early_paid=np.zeros(n);internal_net_interest=np.zeros(n)
        paid_month=np.zeros(n)
        # Withdraw demand first, then matured principal, then unexpired contracts.
        def take_batch(row,mask):
            nonlocal remaining,product_out,internal_out,early,reversal_b,reversal_p,early_paid,internal_net_interest
            amount=np.minimum(remaining,principal[row])*mask
            fraction=amount/np.maximum(principal[row],1e-9)
            internal_ratio=(inside[row]+salary_tag[row])/np.maximum(principal[row],1e-9)
            locked=(idx[row]>0)&(end[row]>t)
            rb=ab[row]*fraction;rp=ap[row]*fraction
            interest=amount*demand*np.maximum(t-start[row],0)/12*locked
            early+=amount*locked;early_paid+=interest;reversal_b+=rb;reversal_p+=rp
            internal_net_interest+=(interest-rb-rp)*internal_ratio
            internal_out+=inside[row]*fraction
            principal[row]-=amount;inside[row]*=1-fraction;oldtag[row]*=1-fraction;qualified[row]*=1-fraction
            salary_tag[row]*=1-fraction;auto_tag[row]*=1-fraction
            ab[row]*=1-fraction;ap[row]*=1-fraction
            remaining-=amount;product_out+=amount
        settlement_out=np.zeros(n)
        for row in range(t+2):
            amount=np.minimum(remaining,payroll_settlement[row])
            payroll_settlement[row]-=amount;remaining-=amount;settlement_out+=amount
        for row in range(t+1):take_batch(row,idx[row]==0)
        from_origin=np.minimum(remaining,origin);origin-=from_origin;remaining-=from_origin;origin_out+=from_origin
        for row in range(t+1):take_batch(row,(idx[row]>0)&(end[row]<=t))
        for row in range(t+1):take_batch(row,(idx[row]>0)&(end[row]>t))
        actual_out=product_out+origin_out+settlement_out
        paid_expense=from_wallet+np.minimum(expense_short,actual_out)
        if forced is None:wallet+=np.maximum(actual_out-expense_short,0)
        spent_total+=paid_expense
        paid_total+=early_paid;paid_month+=early_paid
        available=wallet+payroll_settlement[t+1]
        manual=np.minimum(available,pop['income']*pop['saving']*pop['cash_noise'][t])*(pop['u'][t,:,0]<savep)
        auto_success=auto_on&(pop['auto_random'][t,:,0]<o['auto_success'])&(pop['auto_random'][t,:,1]>=o['auto_pause'])
        auto_request=auto_success*pop['income']*o['auto_income_ratio']
        auto_extra=sc['auto_effect']*np.maximum(auto_request-manual,0)
        gap=np.maximum(pop['goal_target']-principal.sum(axis=0),0)
        horizon=np.maximum(pop['goal_due']-t,1)
        goal_plan=gap/horizon
        goal_extra=sc['goal_effect']*goal_on*(t<pop['goal_due'])*(pop['goal_random'][t]<o['goal_follow_probability'])*np.maximum(goal_plan-manual-auto_extra,0)
        deposit=np.clip(manual+auto_extra+goal_extra,0,available)
        auto_amount=np.minimum(auto_request,deposit);auto_cum+=auto_amount
        auto_success&=auto_amount>1e-7
        moved=np.minimum(origin,pop['income']*cfg['internal_amount_income_multiple']*(pop['u'][t,:,3]<cfg['internal_monthly_probability'])*expit(signal+beh.get('internal_intercept',-1)))
        salary_to_product=np.minimum(deposit,payroll_settlement[t+1])
        external_deposit=deposit-salary_to_product
        if forced is not None:
            deposit=np.asarray(forced['deposit'][t]).copy();external_deposit=deposit.copy();salary_to_product=np.zeros(n);moved=np.zeros(n);auto_amount=np.zeros(n)
        else:
            wallet-=external_deposit;payroll_settlement[t+1]-=salary_to_product
        origin-=moved;principal[t+1]=deposit+moved;inside[t+1]=moved;oldtag[t+1]=moved
        salary_tag[t+1]=salary_to_product;auto_tag[t+1]=auto_amount
        # A reversal of an identified internal allocation remains inside the bank.
        # Only its demand/matured component can return to the origin account.
        return_need=pop['income']*cfg['internal_amount_income_multiple']*(pop['u'][t,:,3]>1-cfg['internal_monthly_probability']/2) if forced is None else np.zeros(n)
        returned=np.zeros(n);salary_returned=np.zeros(n)
        for row in range(t+1):
            amount=np.minimum(return_need,inside[row])*((idx[row]==0)|(end[row]<=t))
            fraction=amount/np.maximum(principal[row],1e-9)
            qualified[row]*=1-fraction
            principal[row]-=amount;inside[row]-=amount;oldtag[row]-=amount
            origin+=amount;returned+=amount;return_need-=amount
            salary_amount=np.minimum(return_need,salary_tag[row])*((idx[row]==0)|(end[row]<=t))
            fraction=salary_amount/np.maximum(principal[row],1e-9)
            qualified[row]*=1-fraction
            auto_tag[row]*=1-np.minimum(1,salary_amount/np.maximum(principal[row]-inside[row],1e-9))
            principal[row]-=salary_amount;salary_tag[row]-=salary_amount
            payroll_settlement[row]+=salary_amount;salary_returned+=salary_amount;return_need-=salary_amount
        # Original batch birth dates are independent of current contract dates.
        ages=np.maximum(t-np.maximum(np.arange(m+1)-1,0),0)[:,None]
        active_lots=principal>1e-7
        reprice=active_lots&((idx==0)|(end<=t))
        reprice[t+1]=principal[t+1]>1e-7
        prior_base=base.copy();prior_bp=bp.copy();prior_end=end.copy();prior_idx=idx.copy()
        locked_before=active_lots&(~reprice)
        cap=np.min(balance_history[max(0,t-cfg['bonus_cap_window']+1):t+1],axis=0)
        room=np.maximum(cap-(qualified*locked_before).sum(axis=0),0)
        potential=principal*reprice*(ages>=cfg['seasoning_months'])
        ratio=np.minimum(1,room/np.maximum(potential.sum(axis=0),1e-9))
        proposed_q=potential*ratio
        rr,cc=np.nonzero(reprice);u_choice=rng.random((m+1,n))
        if len(rr):
            horizon_need=pop['planned_need_months'][cc]
            gs=goal_on[cc]*max(sc['goal_effect'],0)
            horizon_need=np.where(gs>0,np.minimum(horizon_need,np.maximum(pop['goal_due'][cc]-t,1)),horizon_need)
            selected,probs=choose_terms(cfg,rates,bonus[cc],proposed_q[rr,cc]/np.maximum(principal[rr,cc],1e-9),
                pop['liquidity'][cc],pop['rate_taste'][cc],horizon_need,np.full(len(cc),cfg['need_probability'])+.15*need[cc],gs,u_choice[rr,cc],sc['response'])
            if forced is not None:
                pin=forced.get('term_idx')
                selected=pop['term_idx'][cc] if pin is None else np.asarray(pin[t])[cc]
            idx[rr,cc]=selected;start[rr,cc]=t;end[rr,cc]=t+term_options[selected]
            base[rr,cc]=rates[selected];ftp[rr,cc]=ftps[selected]
            qualified[rr,cc]=proposed_q[rr,cc]*(selected>0)
            bp[rr,cc]=bonus[cc]*qualified[rr,cc]/np.maximum(principal[rr,cc],1e-9)
            if detail:
                subset=cc<8
                for row,col,k in zip(rr[subset],cc[subset],selected[subset]):
                    audit.append({'月':t+1,'客户ID':int(col),'原始批次':int(row),'合同起始月':t,'合同到期月':int(end[row,col]),'期限月':int(term_options[k]),'本金':principal[row,col],'基础年率':base[row,col],'加点年率':bp[row,col]})
        if locked_before.any():
            lock_error=max(lock_error,float(np.max(np.abs(base[locked_before]-prior_base[locked_before]))),float(np.max(np.abs(bp[locked_before]-prior_bp[locked_before]))),float(np.max(np.abs(end[locked_before]-prior_end[locked_before]))),float(np.max(np.abs(idx[locked_before]-prior_idx[locked_before]))))
        balance=principal.sum(axis=0);settlement_balance=payroll_settlement.sum(axis=0);bank_balance=balance+origin+settlement_balance
        base_new=(principal*base/12).sum(axis=0);bonus_new=(principal*bp/12).sum(axis=0)
        ab+=principal*base/12*(idx>0);ap+=principal*bp/12
        demand_paid=(principal*base/12*(idx==0)).sum(axis=0)
        due=(idx>0)&(end==t+1)
        matured_paid=((ab+ap)*due).sum(axis=0)
        paid_total+=demand_paid+matured_paid;paid_month+=demand_paid+matured_paid
        ab[due]=0;ap[due]=0
        origin_interest=(origin+settlement_balance)*demand/12
        base_cost=base_new-reversal_b+early_paid+origin_interest;bonus_cost=bonus_new-reversal_p
        internal_net_interest+=((inside+salary_tag)*(base+bp)/12).sum(axis=0)
        ftp_product=(principal*ftp/12).sum(axis=0);ftp_origin=(origin+settlement_balance)*(cfg['internal_origin_ftp']+sc['ftp_shift'])/12
        old_bank=oldtag.sum(axis=0)+origin;ref=cfg['internal_origin_ftp']+sc['ftp_shift']
        external_value=(bank_balance-old_bank)*ref/12;retention_value=old_bank*ref/12
        term_value=ftp_product+ftp_origin-bank_balance*ref/12
        external_in=external_deposit+payroll_in
        net=external_in-actual_out
        net_history[t]=deposit-product_out+internal_out;out_history[t]=product_out;balance_history[t+1]=balance
        if t+1>=12:
            born=t+1-12
            stable+=(old_bank.sum() if born==0 else 0)+(principal[born+1]-oldtag[born+1]+payroll_settlement[born+1]).sum()
        current_stable=((principal-oldtag+payroll_settlement)*(ages+1>=12)).sum()+(old_bank.sum() if t+1>=12 else 0)
        err=bank_balance-bank_open-external_in+actual_out
        conservation=max(conservation,float(np.max(np.abs(err))))
        if forced is None:
            wealth_error=max(wealth_error,float(np.max(np.abs(bank_balance+wallet+spent_total-initial_wealth-income_total))))
        common=cfg['base_operation_per_customer_year']*n/12
        marketing=cfg['marketing_per_customer_year']*n/12 if scheme else 0
        operation=cfg['operation_per_customer_year']*n/12 if scheme else 0
        mechanisms=float(auto_success.sum()*o['auto_transaction_cost']+goal_on.sum()*o['goal_monthly_cost']) if scheme else 0
        it=cfg['it_cost']/scale if scheme and t==0 else 0
        r={'产品':'同心存' if scheme else '传统存款','月':t+1,'年':t//12+1,
          '期末余额':balance.sum(),'月均余额近似日均':balance.sum(),'全行存款余额':bank_balance.sum(),'全行日均存款':bank_balance.sum(),
          '外部净新增':net.sum(),'外部存入':external_in.sum(),'外部支取':actual_out.sum(),'内部迁入':moved.sum()+salary_to_product.sum(),'内部迁出':returned.sum()+salary_returned.sum(),
          '产品外部存入':external_deposit.sum(),'本行工资入账':payroll_in.sum(),'工资到账转储':salary_to_product.sum(),
          '内部资金余额':inside.sum()+salary_tag.sum(),'本行其他账户余额':origin.sum()+settlement_balance.sum(),'工资结算余额':settlement_balance.sum(),'外部钱包余额':wallet.sum(),
          '原有资金留存':old_bank.sum(),'稳定资金累计':stable,'当前满12月资金余额':current_stable,
          '基础利息成本':base_cost.sum(),'加点利息成本':bonus_cost.sum(),'FTP价值':float((ftp_product+ftp_origin).sum()),
          '外部新资金价值':external_value.sum(),'原有资金留存价值':retention_value.sum(),'期限结构FTP贡献':term_value.sum(),
          '内部迁移FTP差额':float(((inside+salary_tag)*(ftp-ref)/12).sum()),'内部迁移付息差额':float(internal_net_interest.sum()-(inside+salary_tag).sum()*demand/12),
          '产品FTP价值':ftp_product.sum(),'产品基础利息':float((base_cost-origin_interest).sum()),
          '营销成本':marketing,'产品运营成本':operation,'机制运营成本':mechanisms,'IT成本':it,'共用运营成本':common,
          '经营贡献':float((ftp_product+ftp_origin-base_cost-bonus_cost).sum()-marketing-operation-mechanisms-it-common),
          '实际收入':income.sum(),'必要及目标支出':paid_expense.sum(),'未满足支出':float(np.maximum(requested_expense-paid_expense,0).sum()),
          '自动执行额':auto_amount.sum(),'自动额累计':auto_cum.sum(),'自动资金产品余额':auto_tag.sum(),'自动授权人数':int(auto_on.sum()),'自动成功次数':int(auto_success.sum()),
          '目标计划额':float((goal_plan*goal_on*(t<pop['goal_due'])).sum()),'目标客户人数':int(goal_on.sum()),
          '提前支取本金':early.sum(),'提前支取计提损失':float(np.maximum(reversal_b+reversal_p-early_paid,0).sum()),
          '产品支取本金':product_out.sum(),'期初可用活期及到期本金':liquid_begin.sum(),'到期本金':float((principal*due).sum()),
          '目标用款支出':float(np.minimum(goal_bill,np.maximum(paid_expense-life,0)).sum()),
          '到期结算利息':matured_paid.sum(),'实付利息':paid_month.sum()+origin_interest.sum(),
          '等级升级占比':np.mean(level>0),'留存率':old_bank.sum()/initial_bank if initial_bank>0 else np.nan,
          '资金守恒误差':float(np.max(np.abs(err)))}
        for k,value in list(r.items()):
            if k not in ['产品','月','年','等级升级占比','留存率','资金守恒误差']:r[k]=value*scale
        for j,term in enumerate(term_options):r[f'期限{term}月余额']=float((principal*(idx==j)).sum()*scale)
        for j,term in enumerate(term_options):
            selected_mask=idx[rr,cc]==j
            r[f'选择{term}月本金']=float(principal[rr[selected_mask],cc[selected_mask]].sum()*scale)
        for j in range(scheme['levels'] if scheme else 1):r[f'等级{j+1}人数']=int((level==j).sum()*scale)
        records.append(r)
        if detail:
            metrics_all.append(metrics)
            weighted_term=(principal*term_options[idx]).sum(axis=0)/np.maximum(balance,1e-9)
            traces.append(pd.DataFrame({'客户ID':np.arange(n),'月':t+1,'收入':pop['income'],'代发':pop['payroll'],
              'C':metrics[:,0],'R':metrics[:,1],'V':metrics[:,2],'T':metrics[:,3],'同心值':score,'等级':level+1,
              '月初有效等级加点BP':bonus*10000,'存款期限月':weighted_term,
              '本月合同加权年利率':(principal*(base+bp)).sum(axis=0)/np.maximum(balance,1e-9),
              '本金余额':balance,'全行余额':bank_balance,'外部存入':external_deposit,'产品存入额':deposit,'支取':product_out,'内部迁入':moved+salary_to_product,
              '本月净计提利息':base_cost-origin_interest+bonus_cost,'累计实付利息':paid_total,'期末应付未付利息':(ab+ap).sum(axis=0),
              '外部钱包':wallet,'自动储蓄额':auto_amount,'自动储蓄累计':auto_cum,'目标金额':pop['goal_target'],
              '目标剩余月':np.maximum(pop['goal_due']-(t+1),0),'目标资金进度':np.minimum(opening/np.maximum(pop['goal_target'],1e-9),1),
              '必要支出':paid_expense,'提前支取本金':early,'工资到账转储':salary_to_product,'自动资金产品余额':auto_tag.sum(axis=0)}))
        tenure=np.where(balance>1e-7,tenure+1,0);lastmetrics=metrics
    censored=float(((principal-oldtag+payroll_settlement)*(ages+1<12)).sum()*scale)
    return pd.DataFrame(records),dict(trace=pd.concat(traces,ignore_index=True) if detail else None,
      metrics=np.array(metrics_all) if detail else lastmetrics,censored=censored,remaining=principal,
      conservation=conservation,wealth_error=wealth_error,lock_error=lock_error,initial_bank=initial_bank*scale,
      contract_audit=pd.DataFrame(audit),origin_remaining=origin,wallet=wallet,
      contracts={'term_idx':idx,'start':start,'end':end,'base':base,'bonus':bp,'internal':inside,'old_bank':oldtag})
