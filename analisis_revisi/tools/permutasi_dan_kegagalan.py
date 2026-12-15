"""Permutation importance (20 permutasi global, seed 42) dan diagnostik episode terlewat RF pada h = 3."""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.metrics import average_precision_score as AP
warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parents[1]; U = HERE.parent
(HERE/'hasil').mkdir(exist_ok=True)
RUN = U/'hasil_eksperimen/penelitian_revisi_giga_v1'; D = U/'baseline_p09/data_expanded/processed'
sys.path.insert(0, str(RUN)); sys.dont_write_bytecode = True
from statistik_uma_executed import FEATURES, split_panel
cfg = json.loads((RUN/'config_original.json').read_text())
p = split_panel(pd.read_csv(D/'panel_with_splits.csv'), cfg['splits'])
te = p[p.horizon.eq(3) & p.split.eq('test') & ~p.purged_at_split].reset_index(drop=True)
pr = pd.read_csv(RUN/'test_predictions_h3.csv'); assert (pr.ticker == te.ticker).all()
X, y = te[FEATURES], te.label.to_numpy(); rng = np.random.default_rng(42); perms = [rng.permutation(len(X)) for _ in range(20)]
res = []
for f in ['LR', 'RF', 'XGBoost']:
    ms = [joblib.load(RUN/f'fits/h3_{f}_final_seed{s}.joblib') for s in (42, 123, 2026)]
    sc = lambda Z: np.mean([m.predict_proba(Z)[:, 1] for m in ms], axis=0)
    base = sc(X); assert np.abs(base-pr[f]).max() < 1e-6
    for c in FEATURES:
        d = []
        for k in perms:
            Z = X.copy(); Z[c] = X[c].to_numpy()[k]; d.append(AP(y, base)-AP(y, sc(Z)))
        res.append(dict(model=f, feature=c, mean_ap_drop=float(np.mean(d)), sd=float(np.std(d))))
pd.DataFrame(res).to_csv(HERE/'hasil/permutation_importance_h3.csv', index=False)
thr = json.loads((RUN/'selected_models_and_thresholds.json').read_text())['thresholds']
pos = te[y == 1].assign(ep=pr.target_episode[y == 1])
det = {f: set(pos.ep[(pr[f][y == 1] >= thr[f'h3_{f}']['threshold']).to_numpy()]) for f in ['RF', 'XGBoost']}
last = pos.sort_values('anchor_date').groupby('ep').tail(1).set_index('ep'); allep = set(last.index)
mr, mx = allep-det['RF'], allep-det['XGBoost']; last['missed'] = last.index.isin(mr)
low = set(last[last.missed & (last.return_5d.abs() < .1)].index)
w = pos[pos.ep.isin(low)]; sig = (w.relative_volume_20 >= 2) | (w.intraday_range >= .1) | (w.return_1d.abs() >= .05) | (w.price_to_ma20.abs() >= .1)
out = dict(rf_missed=len(mr), also_missed_by_xgb=len(mr & mx), missed_low_r5=len(low), overlap_two_23_sets=len(low & mr & mx),
           low_r5_with_other_signal=int(w[sig].ep.nunique()), medians=last.groupby('missed')[['return_5d', 'price_to_ma20', 'relative_volume_20']].median().round(4).to_dict())
json.dump(out, open(HERE/'hasil/kegagalan_rf_h3.json', 'w'), indent=1)
print(pd.DataFrame(res).pivot(index='feature', columns='model', values='mean_ap_drop').round(4)); print(out)
