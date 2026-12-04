import copy
import json
import unittest
from pathlib import Path
import numpy as np
from src.simulation import population,simulate
from src.scoring import assign,decode,indicators
from src.growth import growth_constraints
from src.cases import customer_cases
from src.financial import annualize,contribution_bridge

ROOT=Path(__file__).resolve().parents[1]
CFG=json.loads((ROOT/'config/parameters.json').read_text(encoding='utf-8'))
SCHEME=json.loads((ROOT/'config/fixed_scheme.json').read_text(encoding='utf-8'))

class ModelTests(unittest.TestCase):
    def test_cash_and_nonnegative(self):
        p=population(CFG,100,333);a,d=simulate(CFG,p,SCHEME,{'shock':1.0})
        self.assertLess(d['conservation'],1e-6)
        self.assertGreaterEqual(d['remaining'].min(),0)
        self.assertTrue(np.isfinite(a.select_dtypes('number')).all().all())

    def test_zero_response_common_cashflows(self):
        p=population(CFG,80,444)
        sc={'response':0,'goal_effect':0,'auto_effect':0}
        a,_=simulate(CFG,p,SCHEME,sc);b,_=simulate(CFG,p,scenario=sc)
        for col in ['期末余额','外部存入','外部支取','内部迁入','内部迁出','原有资金留存','稳定资金累计']:
            np.testing.assert_allclose(a[col],b[col],rtol=0,atol=1e-7)
        self.assertLess(a.经营贡献.sum()-b.经营贡献.sum(),0)

    def test_income_identity_and_scale_fairness(self):
        cases=customer_cases(CFG,SCHEME)
        a=cases[cases.客户ID==4];b=cases[cases.客户ID==5]
        for col in ['同心值','等级','本月合同加权年利率','累计实付利息']:
            np.testing.assert_allclose(a[col],b[col],atol=1e-8)
        p=population(CFG,1,888);p['term_idx'][:]=1
        f={'deposit':np.full((36,1),200.),'withdrawal':np.zeros((36,1))}
        x,dx=simulate(CFG,p,SCHEME,detail=True,forced=f)
        q=copy.deepcopy(p);q['initial']*=10
        ff={k:v*10 for k,v in f.items()}
        _,dy=simulate(CFG,q,SCHEME,detail=True,forced=ff)
        np.testing.assert_allclose(dx['trace'].同心值,dy['trace'].同心值,atol=1e-7)

    def test_maturity_and_early_withdrawal(self):
        c=copy.deepcopy(CFG);c['customers']=1;c['months']=12
        p=population(c,1,555);p['initial'][:]=10000;p['term_idx'][:]=3
        forced={'deposit':np.zeros((12,1)),'withdrawal':np.zeros((12,1))}
        a,d=simulate(c,p,forced=forced,detail=True)
        self.assertAlmostEqual(d['trace']['期末应付未付利息'].iloc[-1],0,places=6)
        self.assertAlmostEqual(d['trace']['累计实付利息'].iloc[-1],95,places=6)
        self.assertAlmostEqual(a.稳定资金累计.iloc[-1],10000,places=6)
        forced['withdrawal'][6]=10000
        _,d=simulate(c,p,forced=forced,detail=True)
        self.assertAlmostEqual(d['trace']['累计实付利息'].iloc[-1],2.5,places=6)
        self.assertEqual(d['remaining'].sum(),0)

    def test_no_retroactive_bonus_and_spike(self):
        c=copy.deepcopy(CFG);c['customers']=1;c['months']=24
        p=population(c,1,99);p['initial'][:]=1;p['term_idx'][:]=3
        s=dict(levels=3,weights=[0,1,0,0],thresholds=[0,5,10],min_months=[0,0,0],bonus_bp=[0,10,20],active_months=0)
        f={'deposit':np.zeros((24,1)),'withdrawal':np.zeros((24,1))};f['deposit'][21]=1000000
        a,d=simulate(c,p,s,forced=f,detail=True)
        self.assertEqual(d['trace'].等级.iloc[20],3)
        self.assertLess(a.加点利息成本.sum(),.01)
        self.assertLess(np.max(d['trace']['本月合同加权年利率'].iloc[21:]-.0095),2e-9)

    def test_withdraw_at_maturity_keeps_earned_interest(self):
        c=copy.deepcopy(CFG);c['customers']=1;c['months']=6
        p=population(c,1,655);p['initial'][:]=10000;p['term_idx'][:]=1
        f={'deposit':np.zeros((6,1)),'withdrawal':np.zeros((6,1))};f['withdrawal'][3]=10000
        _,d=simulate(c,p,forced=f,detail=True)
        self.assertAlmostEqual(d['trace']['累计实付利息'].iloc[-1],16.25,places=6)


    def test_internal_migration_and_censoring(self):
        c=copy.deepcopy(CFG);c['customers']=1;c['months']=12
        c['operations']=copy.deepcopy(c['operations']);c['operations']['goal_income_multiples']=[0,0,0]
        p=population(c,1,777);p['initial'][:]=10000;p['term_idx'][:]=0;p['saving'][:]=0
        p['u'][:,:,3]=0;p['u'][:,:,1]=0;p['u'][:,:,2]=1
        a,d=simulate(c,p)
        np.testing.assert_allclose(a['全行存款余额'],14000)
        self.assertAlmostEqual(a.外部净新增.sum(),0,places=7)
        self.assertAlmostEqual(a.稳定资金累计.iloc[-1],14000)
        self.assertLessEqual(a.内部迁入.sum(),4000+1e-6)
        self.assertTrue((a.FTP价值>=-1e-8).all())

    def test_rule_constraints_and_finance_rollup(self):
        for k in [3,4,5]:
            s=decode(np.ones(3+3*(k-1)+1)*.4,k)
            self.assertAlmostEqual(sum(s['weights']),1)
            self.assertTrue(np.all(np.diff(s['thresholds'])>0))
            self.assertTrue(np.all(np.diff(s['bonus_bp'])>=0))
        p=population(CFG,30,666);a,_=simulate(CFG,p,SCHEME)
        yearly=annualize(a)
        self.assertAlmostEqual(yearly.经营贡献.sum(),a.经营贡献.sum(),places=6)
        self.assertAlmostEqual(yearly.稳定资金累计.iloc[-1],a.稳定资金累计.iloc[-1],places=6)

    def test_customer_interest_reconciliation(self):
        trace=customer_cases(CFG,SCHEME)
        for _,g in trace.groupby('客户ID'):
            self.assertAlmostEqual(g.本月净计提利息.sum(),g.累计实付利息.iloc[-1]+g.期末应付未付利息.iloc[-1],places=6)

    def test_exact_ftp_repricing(self):
        p=population(CFG,25,989)
        a,_=simulate(CFG,p,SCHEME)
        shifted,_=simulate(CFG,p,SCHEME,{'ftp_shift':-.006})
        np.testing.assert_allclose(shifted.期末余额,a.期末余额,rtol=0,atol=1e-8)
        np.testing.assert_allclose(shifted.经营贡献,a.经营贡献-a.全行日均存款*.006/12,rtol=1e-12,atol=1e-6)

    def test_annual_counts_are_year_end(self):
        a,_=simulate(CFG,population(CFG,50,182),SCHEME)
        yearly=annualize(a);cols=[x for x in a if x.startswith('等级') and x.endswith('人数')]
        for _,g in a.groupby('年'):
            row=yearly[yearly.年==g.年.iloc[0]].iloc[0]
            self.assertAlmostEqual(sum(row[x] for x in cols),CFG['customers'])
            for col in cols:self.assertEqual(row[col],g[col].iloc[-1])

    def test_top_cannot_be_shortcut_and_no_level_skips(self):
        p=population(CFG,60,789);a,d=simulate(CFG,p,SCHEME,detail=True)
        tr=d['trace'];k=SCHEME['levels']
        self.assertFalse((tr[tr.月<=12].等级==k).any())
        changes=tr.sort_values(['客户ID','月']).groupby('客户ID').等级.diff()
        self.assertTrue((changes.dropna()<=1).all())

    def test_growth_constraints_really_distinguish_behavior(self):
        g,tr=growth_constraints(CFG,SCHEME)
        self.assertTrue(np.all(g<=0),g)
        paths=tr.pivot(index='月',columns='客户ID',values='等级')
        self.assertGreater(paths[0].max(),paths[3].max())
        for level in range(1,SCHEME['levels']+1):self.assertIn(level,paths[0].values)

    def test_new_inflow_cannot_conceal_original_fund_loss(self):
        lots=np.zeros((37,1));lots[0]=20;lots[12]=1000
        net=np.zeros((36,1));out=net.copy();balances=np.full((37,1),100.)
        metrics,_=indicators(net,out,balances,lots,12,CFG)
        self.assertAlmostEqual(metrics[0,1],20)
        self.assertEqual(metrics[0,2],0)

    def test_recycled_contribution_does_not_score(self):
        lots=np.zeros((37,1));lots[0]=100
        net=np.zeros((36,1));net[0]=10
        metrics,_=indicators(net,np.zeros_like(net),np.full((37,1),100.),lots,6,CFG)
        self.assertEqual(metrics[0,0],0)

    def test_positive_bonus_has_distinct_grade_benefits(self):
        bp=np.asarray(SCHEME['bonus_bp'])
        self.assertTrue(np.all(bp==0) or np.all(np.diff(bp)>0))

    def test_frozen_rules_and_algorithm(self):
        import hashlib
        expected=json.loads((ROOT/'config/frozen_components.json').read_text(encoding='utf-8'))
        for name,digest in expected.items():self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),digest)
        self.assertEqual(SCHEME['bonus_bp'],[0,4,5,6]);self.assertEqual(SCHEME['thresholds'],[0,30,40,65])

    def test_dynamic_contracts_and_locking(self):
        _,d=simulate(CFG,population(CFG,60,137),SCHEME,detail=True)
        self.assertEqual(d['lock_error'],0)
        audit=d['contract_audit']
        self.assertTrue((audit.groupby('客户ID').期限月.nunique()>1).any())
        self.assertTrue(((audit.基础年率+audit.加点年率)>=0).all())

    def test_liquid_funds_used_before_locked_contract(self):
        c=copy.deepcopy(CFG);c['customers']=1;c['months']=12
        p=population(c,1,213);p['initial'][:]=10000;p['term_idx'][:]=3
        f={'deposit':np.zeros((12,1)),'withdrawal':np.zeros((12,1)),'term_idx':np.zeros((12,1),int)}
        f['deposit'][0]=5000;f['withdrawal'][1]=5000
        a,d=simulate(c,p,forced=f)
        self.assertAlmostEqual(d['remaining'][0,0],10000)
        self.assertEqual(a.提前支取本金.sum(),0)

    def test_household_budget_and_common_expenses(self):
        p=population(CFG,80,632)
        a,ad=simulate(CFG,p,SCHEME);b,bd=simulate(CFG,p)
        self.assertLess(ad['wealth_error'],1e-6);self.assertLess(bd['wealth_error'],1e-6)
        np.testing.assert_allclose(a.实际收入,b.实际收入,rtol=0,atol=1e-6)
        np.testing.assert_allclose(a.必要及目标支出,b.必要及目标支出,rtol=0,atol=1e-6)
        self.assertTrue(np.all(ad['wallet']>=-1e-7))

    def test_automatic_saving_cannot_create_income(self):
        c=copy.deepcopy(CFG);c['customers']=3;c['operations']['initial_wallet_income_months']=0
        p=population(c,3,393);p['initial'][:]=0;p['income'][:]=0
        a,d=simulate(c,p,SCHEME,{'auto_adoption':1})
        self.assertEqual(a.外部存入.sum(),0);self.assertEqual(a.自动执行额.sum(),0)
        self.assertEqual(d['remaining'].sum(),0)

    def test_auto_failure_and_pause(self):
        c=copy.deepcopy(CFG);c['operations']['auto_success']=0
        a,_=simulate(c,population(c,40,397),SCHEME,{'auto_adoption':1})
        self.assertEqual(a.自动执行额.sum(),0)
        c['operations']['auto_success']=1;c['operations']['auto_pause']=1
        a,_=simulate(c,population(c,40,398),SCHEME,{'auto_adoption':1})
        self.assertEqual(a.自动执行额.sum(),0)

    def test_disjoint_financial_bridge(self):
        p=population(CFG,55,495);a,_=simulate(CFG,p,SCHEME);b,_=simulate(CFG,p)
        bridge=contribution_bridge(a,b)
        self.assertAlmostEqual(bridge.三年增量贡献元.sum(),a.经营贡献.sum()-b.经营贡献.sum(),places=6)
        np.testing.assert_allclose(a.外部新资金价值+a.原有资金留存价值+a.期限结构FTP贡献,a.FTP价值,atol=1e-6)

    def test_payroll_transfer_is_not_second_external_inflow(self):
        c=copy.deepcopy(CFG);c['customers']=12
        c['operations'].update(consumption_income_ratio=0,extra_need_income_ratio=0,initial_wallet_income_months=0,
            auto_success=1,auto_pause=0,goal_income_multiples=[0,0,0])
        p=population(c,12,982);p['payroll'][:]=True;p['saving'][:]=0;p['u'][:,:,1]=0
        a,d=simulate(c,p,SCHEME,{'auto_adoption':1,'response':0,'goal_effect':0})
        b,_=simulate(c,p,scenario={'response':0})
        np.testing.assert_allclose(a.外部存入,a.实际收入,rtol=0,atol=1e-6)
        np.testing.assert_allclose(a.全行存款余额,b.全行存款余额,rtol=0,atol=1e-6)
        self.assertGreater(a.工资到账转储.sum(),0)
        self.assertLess(d['wealth_error'],1e-6)

    def test_preserved_business_assumptions(self):
        self.assertEqual(CFG['ftp_rates'],[.013,.015,.016,.018,.019,.020])
        self.assertEqual([CFG[x] for x in ['marketing_per_customer_year','operation_per_customer_year','it_cost','rate_beta_per_10bp']],[4,3.5,80000,.55])

    def test_conversion_retains_campaign_and_it_costs(self):
        from src.financial import conversion_metrics,compare
        p=population(CFG,30,771);a,_=simulate(CFG,p,SCHEME);b,_=simulate(CFG,p)
        v=conversion_metrics(a,b,0)
        self.assertAlmostEqual(v['delta_profit'],-float(a.营销成本.sum()+a.IT成本.sum()),places=6)
        self.assertAlmostEqual(v['delta_stable'],0)
        self.assertAlmostEqual(conversion_metrics(a,b,1)['delta_profit'],compare(a,b)['delta_profit'],places=6)

    def test_conversion_is_uniform_conditional_expectation(self):
        from src.financial import conversion_metrics
        p=population(CFG,30,772);a,_=simulate(CFG,p,SCHEME);b,_=simulate(CFG,p)
        x,y,z=[conversion_metrics(a,b,q) for q in [0,.5,1]]
        for key in x:self.assertAlmostEqual(y[key],(x[key]+z[key])/2,places=6)
        with self.assertRaises(ValueError):conversion_metrics(a,b,1.1)

if __name__=='__main__':unittest.main()
