import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from uma_pilot import episode_positions, labels_for_anchor, make_features, valid_bars


class TimeRules(unittest.TestCase):
    def test_future_window_and_right_censoring(self):
        # Event on the anchor is never a future positive. An unobserved tail
        # is unknown even if one already sees an event inside a longer horizon.
        self.assertEqual(labels_for_anchor(10,[10,13],30,[1,3,5]),{1:0,3:1,5:1})
        self.assertEqual(labels_for_anchor(27,[28],30,[1,3,5]),{1:1,3:None,5:None})

    def test_episode_gap_counts_sessions_not_calendar_days(self):
        sessions=pd.bdate_range('2025-01-01',periods=70)
        positions,onsets=episode_positions(sessions[[1,21,42]],sessions,20)
        self.assertEqual(positions,[1,21,42])
        self.assertEqual(onsets,[1,42])

    def test_future_prices_cannot_change_past_features(self):
        sessions=pd.bdate_range('2025-01-01',periods=60)
        price=np.arange(60,dtype=float)+100
        bars=pd.DataFrame({'open':price,'high':price+2,'low':price-2,
                           'close':price+1,'volume':1000.},index=sessions)
        bars['valid_bar']=valid_bars(bars)
        original=make_features(bars,bars,sessions,20)
        altered=bars.copy()
        altered.loc[sessions[41]:,['open','high','low','close','volume']]*=100
        changed=make_features(altered,altered,sessions,20)
        pd.testing.assert_frame_equal(original.loc[:sessions[40]],changed.loc[:sessions[40]])

    def test_missing_sessions_are_not_forward_filled(self):
        sessions=pd.bdate_range('2025-01-01',periods=60)
        price=np.arange(60,dtype=float)+100
        bars=pd.DataFrame({'open':price,'high':price+2,'low':price-2,
                           'close':price+1,'volume':1000.},index=sessions)
        bars.loc[sessions[10],'volume']=0
        bars['valid_bar']=valid_bars(bars)
        self.assertTrue(bars.loc[sessions[10],'valid_bar'])
        result=make_features(bars.drop(sessions[30]),bars,sessions,20)
        self.assertFalse(result.loc[sessions[31],'history_valid'])
        self.assertTrue(result.loc[sessions[51],'history_valid'])


if __name__=='__main__': unittest.main()
