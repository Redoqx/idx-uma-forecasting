"""Uji: builder ini harus mereproduksi panel 192 emiten asli dari cache P09, tanpa jaringan."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.dont_write_bytecode = True
import bangun_panel as B
D = B.UMA/'baseline_p09/data_expanded'
cal = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(D/'processed/observed_sessions.csv').date))
jk = B.parse_market(json.loads((D/'raw/market/INDEX_JKSE.json').read_bytes()), '^JKSE', '2026-09-30')
assert (jk.index[jk.valid_bar] == cal).all()
arch = pd.read_csv(D/'processed/uma_archive.csv'); arch['uma_date'] = pd.to_datetime(arch.uma_date)
cov = pd.read_csv(D/'processed/ticker_coverage.csv').ticker
bars = {t: B.parse_market(json.loads((D/f'raw/market/{t}.JK.json').read_bytes()), t+'.JK', '2026-09-30') for t in cov}
panel, ep = B.build(bars, jk, cal, arch)
old = pd.read_csv(D/'processed/panel_with_splits.csv').drop(columns=['split', 'purged_at_split'])
old['target_episode'] = old.target_episode.fillna('')
for c in old:
    if c.endswith('date') or c.endswith('start') or c.endswith('end'): old[c] = pd.to_datetime(old[c])
key = ['ticker', 'anchor_date', 'horizon']
a = panel.sort_values(key).reset_index(drop=True); b = old.sort_values(key).reset_index(drop=True)
assert len(a) == len(b), (len(a), len(b))
assert (a[key+['label', 'target_episode']].astype(str).values == b[key+['label', 'target_episode']].astype(str).values).all()
dmax = np.abs(a[B.FEATURES].to_numpy()-b[B.FEATURES].to_numpy()).max()
oe = pd.read_csv(D/'processed/uma_episodes.csv')
print('baris', len(a), 'identik; selisih fitur maks', dmax, '| episode', len(ep), 'vs', len(oe), 'onset', int(ep.is_episode_onset.sum()), int(oe.is_episode_onset.sum()))
assert dmax < 1e-12
