"""Atrisi emiten antarpartisi (192/188/186) dan hari yang hilang karena volume nol 20 sesi.

Fitur relative_volume_20 = V_t / rata-rata V 20 sesi; bila rata-rata itu nol, fitur tak terdefinisi
dan anchor dibuang (pilot/src/uma_pilot.py: make_features). Skrip ini hanya membaca data tersimpan.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
D = HERE.parent.parent/'baseline_p09'/'data_expanded'
cfg = json.loads((HERE.parent/'penelitian_revisi_giga_v1'/'config_original.json').read_text())
m = pd.read_csv(D/'processed'/'market_daily.csv', parse_dates=['date'])
cal = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(D/'processed'/'observed_sessions.csv')['date']))
p = pd.read_csv(D/'processed'/'panel_with_splits.csv', usecols=['ticker', 'anchor_date', 'horizon', 'label', 'split', 'purged_at_split'], parse_dates=['anchor_date'])
p = p[p.horizon.eq(3)]
arch = pd.read_csv(D/'processed'/'uma_archive.csv', parse_dates=['uma_date'])
prof = {r['KodeEmiten'].strip(): r for r in json.loads((D/'raw'/'idx_company_profiles.json').read_text())['data']}
tickers = sorted(p.ticker.unique())

def split_of(d):
    for s, (a, b) in cfg['splits'].items():
        if pd.Timestamp(a) <= d <= pd.Timestamp(b): return s
    return 'outside'

rows, per = [], []
for t in tickers:
    g = m[m.ticker.eq(t)].set_index('date').reindex(cal)
    dead = g.volume.rolling(20, min_periods=20).mean().eq(0)
    zero = g.volume.eq(0).to_numpy()
    runs, cur = [], 0
    for z in zero:
        cur = cur+1 if z else 0
        runs.append(cur)
    longest = int(max(runs))
    nz = g.index[g.volume.gt(0)]
    for s, (a, b) in cfg['splits'].items():
        mask = (cal >= pd.Timestamp(a)) & (cal <= pd.Timestamp(b))
        per.append(dict(ticker=t, split=s, sessions=int(mask.sum()), dead_sessions=int(dead[mask].sum())))
    present = {s: bool(((p.ticker == t) & p.split.eq(s) & ~p.purged_at_split).any()) for s in cfg['splits']}
    rows.append(dict(ticker=t, zero_volume_bars=int(zero.sum()), longest_zero_run=longest,
                     last_traded=str(nz.max().date()) if len(nz) else None,
                     uma_announcements=int(arch.ticker.eq(t).sum()),
                     board_current=prof.get(t, {}).get('PapanPencatatan'), **{f'in_{s}': v for s, v in present.items()}))
eq = pd.DataFrame(rows); per = pd.DataFrame(per)
eq.to_csv(HERE/'emiten.csv', index=False); per.to_csv(HERE/'sesi_volume_nol_per_partisi.csv', index=False)
drop = eq[~(eq.in_train & eq.in_validation & eq.in_test)]
summ = per.groupby('split').agg(dead=('dead_sessions', 'sum'), sessions=('sessions', 'sum'),
                                 tickers_affected=('dead_sessions', lambda x: int((x > 0).sum())))
summ['share_dead'] = summ.dead/summ.sessions
out = dict(dropped=drop.to_dict('records'), per_split=summ.reset_index().to_dict('records'),
           tickers_with_any_20_zero_window=int((eq.longest_zero_run >= 20).sum()),
           uma_on_dropped_total=int(drop.uma_announcements.sum()))
(HERE/'ringkasan.json').write_text(json.dumps(out, indent=1, default=str))
pd.set_option('display.width', 250)
print(drop.to_string(index=False)); print(summ.to_string()); print('emiten dg >=20 sesi nol beruntun:', out['tickers_with_any_20_zero_window'])
