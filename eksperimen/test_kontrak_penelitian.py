import copy
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from statistik_uma import split_panel, weighted_ap, prepare_ap, episode_blocks, threshold_at_fpr, bootstrap
from jalankan_eksperimen import HERE, audit, load_config, spaces

class ResearchContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(HERE/'config_penelitian_revisi.json')
        cls.report, cls.panel, cls.calendar = audit(cls.cfg)

    def test_real_panel_passes_temporal_audit_but_not_confirmatory(self):
        self.assertTrue(self.report['can_run'])
        self.assertFalse(self.report['confirmatory_eligible'])
        self.assertEqual(next(x['n'] for x in self.report['counts'] if x['horizon']==3 and x['split']=='train'),42832)

    def test_future_features_rejected(self):
        frame=self.panel.iloc[:8].copy()
        frame.loc[frame.index[0],'feature_max_date']=frame.iloc[0].anchor_date+pd.Timedelta(days=1)
        with self.assertRaisesRegex(ValueError,'leakage'):
            split_panel(frame,self.cfg['splits'])

    def test_split_crossing_label_is_purged(self):
        frame=self.panel.copy()
        crossing=frame.anchor_date.le('2024-12-31') & frame.label_window_end.gt('2024-12-31')
        self.assertTrue(crossing.any())
        self.assertTrue(split_panel(frame,self.cfg['splits']).loc[crossing,'purged_at_split'].all())

    def test_tied_weighted_ap_matches_independent_sklearn(self):
        rng=np.random.default_rng(123)
        for _ in range(20):
            y=rng.integers(0,2,100);p=rng.integers(0,6,100)/5;w=rng.integers(0,4,100)
            self.assertAlmostEqual(weighted_ap(prepare_ap(y,p),w),average_precision_score(y,p,sample_weight=w),places=12)

    def test_real_episodes_not_split_between_blocks(self):
        f=self.panel[self.panel.horizon.eq(3)&self.panel.split.eq('test')&~self.panel.purged_at_split]
        for nominal in [10,20,40]:
            blocks=episode_blocks(f,self.calendar,nominal)
            positive=f.assign(block=blocks).query('label==1')
            self.assertTrue(positive.groupby('target_episode').block.nunique().eq(1).all())

    def test_identical_predictors_have_zero_bootstrap_effect(self):
        y=np.tile([0,1,0,0],20);p=np.linspace(0,1,len(y));blocks=np.repeat(np.arange(4),20)
        values,info=bootstrap(y,p,p,blocks,100)
        np.testing.assert_array_equal(values,np.zeros(100))
        self.assertEqual(info['ci_low'],0.)
        self.assertEqual(info['ci_high'],0.)

    def test_threshold_respects_ties_and_cap(self):
        y=np.array([0]*100+[1]*10);p=np.r_[np.linspace(0,.99,100),np.linspace(.5,1,10)]
        row=threshold_at_fpr(y,p,.05)
        pred=p>=row['threshold']
        self.assertLessEqual(pred[y==0].mean(),.05)
        self.assertEqual(row['recall'],pred[y==1].mean())

    def test_frozen_search_has_exact_equal_unique_budget(self):
        import json
        plan=spaces(30)
        self.assertEqual(set(plan),{'LR','RF','XGBoost'})
        for family, configs in plan.items():
            self.assertEqual(len(configs),30)
            self.assertEqual(len({json.dumps(x,sort_keys=True) for x in configs}),30)

    def test_proposal_does_not_silently_use_revised_split(self):
        cfg=load_config(HERE/'config_proposal.json')
        report,_,_=audit(cfg)
        self.assertFalse(report['can_run'])
        self.assertEqual(cfg['splits']['train'],['2020-01-01','2023-12-31'])
        self.assertTrue(report['blockers'])

    def test_validation_and_test_never_enter_training_folds(self):
        cutoff=pd.Timestamp(self.cfg['splits']['train'][1])
        for bounds in self.cfg['folds']:
            self.assertLessEqual(pd.Timestamp(bounds[-1]),cutoff)
        self.assertTrue(self.cfg['test_previously_exposed'])

    def test_rebuilt_gap20_matches_frozen_real_training_panel(self):
        from sensitivitas_episode import build
        rebuilt=build(20,self.cfg['splits'],3).sort_values(['ticker','anchor_date']).reset_index(drop=True)
        original=self.panel[self.panel.horizon.eq(3)&self.panel.split.eq('train')&~self.panel.purged_at_split].sort_values(['ticker','anchor_date']).reset_index(drop=True)
        self.assertEqual(len(rebuilt),len(original))
        self.assertTrue(rebuilt.ticker.eq(original.ticker).all())
        self.assertTrue(rebuilt.anchor_date.eq(original.anchor_date).all())
        np.testing.assert_array_equal(rebuilt.label,original.label)
        from statistik_uma import FEATURES
        other_features=[name for name in FEATURES if name!='volatility_20']
        np.testing.assert_allclose(rebuilt[other_features],original[other_features],rtol=1e-10,atol=1e-12)
        actual=rebuilt.volatility_20.to_numpy()
        expected=original.volatility_20.to_numpy()
        differing=np.flatnonzero(~np.isclose(actual,expected,rtol=1e-10,atol=1e-12))
        if len(differing):
            # Rolling variance can retain tiny cancellation residuals across pandas
            # versions. Allow these ONLY for independently verified flat-price
            # windows, never as a blanket tolerance for real volatility changes.
            processed=HERE.parent/'baseline_p09/data_expanded/processed'
            bars=pd.read_csv(processed/'market_daily.csv',parse_dates=['date'])
            for i in differing:
                row=original.iloc[i]
                close=bars[bars.ticker.eq(row.ticker)].set_index('date').reindex(self.calendar).close
                pos=self.calendar.get_loc(row.anchor_date)
                window=close.iloc[pos-20:pos+1].to_numpy()
                self.assertEqual(len(window),21)
                self.assertTrue(np.isfinite(window).all())
                self.assertTrue((window==window[0]).all(),f'Nonconstant price window: {row.ticker} {row.anchor_date}')
                self.assertEqual(float(np.std(window[1:]/window[:-1]-1,ddof=1)),0.)
                self.assertGreaterEqual(actual[i],0.)
                self.assertGreaterEqual(expected[i],0.)
                self.assertLessEqual(max(actual[i],expected[i]),2e-9)

if __name__=='__main__':
    unittest.main()
