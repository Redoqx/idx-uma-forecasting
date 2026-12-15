"""Uji aturan inferensi, episode dan data nyata pada perluasan P09."""
import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from jalankan_baseline import prepare_ap, weighted_ap, episode_safe_blocks, paired_block_bootstrap
from lengkapi_data import PROCESSED, REVISED_SPLITS, PROTOCOL
from baseline_uma import FEATURES, temporal_split

class ExpandedContracts(unittest.TestCase):
    def test_weighted_ap_matches_sklearn_with_ties_and_zero_weights(self):
        y=np.array([1,0,1,0,1,0,1,0])
        p=np.array([.8,.8,.6,.6,.5,.5,.2,.1])
        weights=np.array([0,2,1,3,2,1,1,0])
        self.assertAlmostEqual(weighted_ap(prepare_ap(y,p),weights),
                               average_precision_score(y,p,sample_weight=weights),places=12)

    def test_episode_boundary_carries_whole_episode(self):
        calendar=pd.bdate_range('2024-01-01',periods=70)
        frame=pd.DataFrame(dict(ticker=['X']*70,anchor_date=calendar,label=[int(i in [18,19,20]) for i in range(70)],
            target_episode=['X_2024-02-01' if i in [18,19,20] else '' for i in range(70)]))
        blocks,edges=episode_safe_blocks(frame,calendar)
        self.assertEqual(len(np.unique(blocks[18:21])),1)
        self.assertEqual(edges[1],21)

    def test_paired_identical_predictions_have_zero_delta(self):
        y=np.tile([0,1,0,0],20);p=np.linspace(0,1,len(y));blocks=np.repeat(np.arange(4),20)
        delta=paired_block_bootstrap(y,p,p,blocks,repeats=25)
        np.testing.assert_array_equal(delta,np.zeros(25))

    def test_real_expanded_panel_has_purged_time_order(self):
        panel=pd.read_csv(PROCESSED/'panel_with_splits.csv')
        checked=temporal_split(panel,REVISED_SPLITS)
        self.assertTrue(checked.split.eq(panel.split).all())
        self.assertTrue(checked.purged_at_split.eq(panel.purged_at_split).all())
        active=checked[~checked.purged_at_split&checked.split.ne('outside')]
        self.assertTrue(np.isfinite(active[FEATURES]).all().all())
        for horizon,g in active.groupby('horizon'):
            for split in REVISED_SPLITS:
                self.assertEqual(g[g.split.eq(split)].label.nunique(),2)
            train=g[g.split.eq('train')];val=g[g.split.eq('validation')];test=g[g.split.eq('test')]
            self.assertLess(train.label_window_end.max(),val.anchor_date.min())
            self.assertLess(val.label_window_end.max(),test.anchor_date.min())

    def test_fixed_cohort_is_not_selected_from_future_events(self):
        cohort=pd.read_csv(PROCESSED/'cohort_selected_before_modeling.csv',parse_dates=['listing_date'])
        self.assertEqual(len(cohort),200)
        self.assertTrue(cohort.KodeEmiten.is_unique)
        self.assertTrue(cohort.listing_date.lt('2024-01-01').all())
        self.assertFalse(PROTOCOL['selection']['replace_failed_downloads'])

if __name__=='__main__':unittest.main()
