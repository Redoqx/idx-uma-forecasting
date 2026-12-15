"""Uji kontrak metode. Fixture buatan hanya untuk uji kode, bukan hasil riset."""
import unittest
import numpy as np
import pandas as pd
import torch
from baseline_uma import FEATURES, temporal_split, threshold_at_fpr, model_factory, NumericMLP, search_spaces

class BaselineContracts(unittest.TestCase):
    def test_purge_future_labels_and_temporal_splits(self):
        frame = pd.DataFrame(dict(ticker=['X','Y'], horizon=[3,3],
            anchor_date=['2023-12-28','2024-01-02'], feature_max_date=['2023-12-28','2024-01-02'],
            label_window_start=['2023-12-29','2024-01-03'], label_window_end=['2024-01-03','2024-01-05'],
            **{f:[1.,2.] for f in FEATURES}))
        result = temporal_split(frame)
        self.assertEqual(result.split.tolist(), ['train','validation'])
        self.assertEqual(result.purged_at_split.tolist(), [True,False])
        frame.loc[0, 'feature_max_date'] = '2024-01-01'
        with self.assertRaises(AssertionError):
            temporal_split(frame)

    def test_threshold_respects_ties_and_fpr_cap(self):
        y = np.array([0]*20 + [1]*3)
        p = np.array([0.9,0.8]+[0.1]*18+[0.95,0.85,0.75])
        result = threshold_at_fpr(y,p)
        self.assertEqual(result['threshold'],0.85)
        self.assertAlmostEqual(result['fpr'],0.05)
        self.assertAlmostEqual(result['recall'],2/3)
        no_skill = threshold_at_fpr(y,np.ones(23)*0.5)
        self.assertTrue(np.isinf(no_skill['threshold']))
        self.assertEqual(no_skill['fpr'],0)

    def test_scaler_cannot_learn_from_evaluation(self):
        x = np.arange(42,dtype=float).reshape(6,7)
        model = model_factory('LR', {'C':1.0},42)
        model.fit(x,np.array([0,1,0,1,0,1]))
        old = model.named_steps['scale'].mean_.copy()
        model.predict_proba(np.full((2,7),1e9))
        np.testing.assert_array_equal(old,model.named_steps['scale'].mean_)
        np.testing.assert_allclose(old,x.mean(axis=0))

    def test_search_budgets_unique_and_seeded(self):
        a,b = search_spaces(), search_spaces()
        self.assertEqual(a,b)
        for configurations in a.values():
            self.assertEqual(len(configurations),30)
            self.assertEqual(len({str(sorted(h.items())) for h in configurations}),30)

    def test_gpu_mlp_checkpoint_contract(self):
        self.assertTrue(torch.cuda.is_available())
        model = NumericMLP().cuda().eval()
        x = torch.randn(8,7,device='cuda')
        prediction = model(x)
        self.assertEqual(prediction.shape,(8,))
        prediction.square().mean().backward()
        rebuilt = NumericMLP().cuda().eval()
        rebuilt.load_state_dict(model.state_dict())
        torch.testing.assert_close(prediction,rebuilt(x))

if __name__ == '__main__':
    unittest.main()
