"""Holm atas empat kontras AP h = 3 pada holdout A (sesuai protokol). Memakai fungsi bootstrap yang sama."""
import sys, numpy as np, pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parent; RUN = H.parent/'hasil_eksperimen/penelitian_revisi_giga_v1'
sys.path.insert(0, str(RUN)); sys.dont_write_bytecode = True
from statistik_uma_executed import episode_blocks, bootstrap
cal = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(H.parent/'baseline_p09/data_expanded/processed/observed_sessions.csv').date))
s = pd.read_csv(H/'hasil/A/scores_h3.csv', parse_dates=['anchor_date']); s['target_episode'] = s.target_episode.fillna('')
b = episode_blocks(s, cal, 20); y = s.label.to_numpy(); rows = []
for a, c in [('RF', 'Heuristic'), ('XGBoost', 'RF'), ('XGBoost', 'Heuristic'), ('LR', 'Heuristic')]:
    v, info = bootstrap(y, s[a].to_numpy(), s[c].to_numpy(), b, 2000); v = v[np.isfinite(v)]
    rows.append(dict(a=a, b=c, delta_ap=info['delta_ap'], ci_low=info['ci_low'], ci_high=info['ci_high'],
                     p=min(1, 2*max(min((v <= 0).mean(), (v >= 0).mean()), 1/2001))))
r = pd.DataFrame(rows).sort_values('p'); m = len(r)
r['holm'] = np.minimum(1, np.maximum.accumulate(r.p.to_numpy()*(m-np.arange(m))))
r.to_csv(H/'hasil/A/holm_h3.csv', index=False); print(r.round(4).to_string(index=False))
print('blok', b.max()+1, 'blok berisi positif', len(np.unique(b[y == 1])), 'episode', s.target_episode[y == 1].nunique())
