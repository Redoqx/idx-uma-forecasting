"""Analisis kenaikan prevalensi dan hubungannya dengan pelanggaran FPR (h=3).

Hanya membaca artefak tersimpan; tidak ada model yang dilatih atau skor yang dihitung ulang,
kecuali skor heuristik (fitur abnormal_return mentah) dan ambang terkunci dari baseline_heuristik_20261208.
"""
import json, sys, hashlib
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE.parent/'penelitian_revisi_giga_v1'
HEUR = HERE.parent/'baseline_heuristik_20261208'
DATA = HERE.parent.parent/'baseline_p09'/'data_expanded'/'processed'
sys.path.insert(0, str(RUN))
from statistik_uma_executed import split_panel

cfg = json.loads((RUN/'config_original.json').read_text())
audit = json.loads((RUN/'audit_before_training.json').read_text())
for fn, key in [('panel_with_splits.csv', 'panel_sha256'), ('observed_sessions.csv', 'calendar_sha256')]:
    assert hashlib.sha256((DATA/fn).read_bytes()).hexdigest() == audit[key], fn
cal = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(DATA/'observed_sessions.csv')['date']))
panel = split_panel(pd.read_csv(DATA/'panel_with_splits.csv'), cfg['splits'])
panel = panel[panel.split.ne('outside') & ~panel.purged_at_split & panel.horizon.eq(3)].reset_index(drop=True)
arch = pd.read_csv(DATA/'uma_archive.csv', parse_dates=['uma_date'])
out = {}

# 1. Kelengkapan arsip: nomor urut pengumuman per tahun
m = arch.AnnouncementNo.str.extract(r'UMA-(\d+)/[^/]+/\d{2}-(\d{4})').astype(int)
comp = []
for y, g in m.groupby(1):
    s = set(g[0]); comp.append(dict(year=y, records=len(g), first_no=min(s), last_no=max(s),
                                   missing_numbers=len(set(range(min(s), max(s)+1)) - s), duplicate_numbers=len(g)-len(s)))
pd.DataFrame(comp).to_csv(HERE/'kelengkapan_arsip.csv', index=False)

# 2. Skor per stock-day: validasi dan uji
lock = json.loads((RUN/'locked_before_test_h3.json').read_text())['thresholds']
hl = json.loads((HEUR/'locked_before_test_h3.json').read_text())['locked']['Heuristic']
frames = []
for split, fn in [('validation', 'validation_predictions_h3.csv'), ('test', 'test_predictions_h3.csv')]:
    p = pd.read_csv(RUN/fn, parse_dates=['anchor_date'])
    sub = panel[panel.split.eq(split)].reset_index(drop=True)
    assert p.ticker.equals(sub.ticker) and p.anchor_date.equals(sub.anchor_date) and p.label.equals(sub.label)
    f = sub[['ticker', 'anchor_date', 'label', 'split', 'volatility_20', 'relative_volume_20', 'intraday_range', 'abnormal_return']].copy()
    for fam in ['LR', 'RF', 'XGBoost']:
        f[f'alarm_{fam}'] = p[fam].to_numpy() >= lock[fam]['threshold']
    f['alarm_Heuristic'] = (hl['direction']*sub[hl['feature']]).to_numpy() >= hl['threshold']
    frames.append(f)
d = pd.concat(frames, ignore_index=True)
d['month'] = d.anchor_date.dt.to_period('M')

# 3. Kedekatan dengan UMA lain pada saham yang sama: sesi sejak pengumuman UMA terakhir (<= anchor)
pos = {t: np.sort(cal.get_indexer(pd.DatetimeIndex(g.uma_date))) for t, g in arch.groupby('ticker')}
ai = cal.get_indexer(pd.DatetimeIndex(d.anchor_date))
since = np.full(len(d), np.inf)
for t, idx in d.groupby('ticker').indices.items():
    u = pos.get(t)
    if u is None or len(u) == 0: continue
    k = np.searchsorted(u, ai[idx], side='right') - 1
    ok = k >= 0
    since[idx[ok]] = ai[idx[ok]] - u[k[ok]]
d['sessions_since_uma'] = since
d['recent_uma_20'] = since <= 20

# Desain mengecualikan anchor pada hari pengumuman dan 20 sesi sesudahnya; pastikan.
assert not d.recent_uma_20.any(), 'Ada anchor <=20 sesi setelah UMA'
neg = d[d.label.eq(0)]
fams = ['LR', 'RF', 'XGBoost', 'Heuristic']

# 4. Bulanan
mon = d.groupby('month').agg(stock_days=('label', 'size'), positives=('label', 'sum'))
mon['prevalence'] = mon.positives/mon.stock_days
for f in fams:
    mon[f'fpr_{f}'] = neg.groupby('month')[f'alarm_{f}'].mean()
mon['median_volatility_20_neg'] = neg.groupby('month').volatility_20.median()
ex = arch.groupby(arch.uma_date.dt.to_period('M')).size().rename('uma_exchange')
cohort = set(panel.ticker)
exc = arch[arch.ticker.isin(cohort)].groupby(arch.uma_date.dt.to_period('M')).size().rename('uma_cohort')
mon = mon.join(ex).join(exc).fillna({'uma_cohort': 0})
mon.index = mon.index.astype(str)
mon.to_csv(HERE/'bulanan_h3.csv')

# 5. Ringkasan per partisi (termasuk latih) dan per tahun kalender untuk seluruh bursa
part = panel.groupby('split').agg(n=('label', 'size'), pos=('label', 'sum'), tickers=('ticker', 'nunique'))
part['prevalence'] = part.pos/part.n
part['uma_exchange_per_month'] = [arch[arch.uma_date.between(*map(pd.Timestamp, cfg['splits'][s]))].shape[0] /
                                  len(pd.period_range(*cfg['splits'][s], freq='M')) for s in part.index]
part['uma_cohort_per_month'] = [arch[arch.ticker.isin(cohort) & arch.uma_date.between(*map(pd.Timestamp, cfg['splits'][s]))].shape[0] /
                                len(pd.period_range(*cfg['splits'][s], freq='M')) for s in part.index]
part.to_csv(HERE/'ringkasan_partisi.csv')
t = mon.loc[mon.index >= '2025-07']
out['korelasi_bulanan_uji'] = {f: float(np.corrcoef(t.uma_exchange, t[f'fpr_{f}'])[0, 1]) for f in fams}
out['korelasi_bulanan_uji_prevalensi_vs_uma_bursa'] = float(np.corrcoef(t.prevalence, t.uma_exchange)[0, 1])
neg_n = t.stock_days - t.positives; hi = t.uma_exchange >= 60
out['bulan_uma_bursa_ge60'] = dict(bulan=list(t.index[hi]), porsi_negatif=float(neg_n[hi].sum()/neg_n.sum()),
    **{f: dict(fpr_bulan_ramai=float((t[f'fpr_{f}']*neg_n)[hi].sum()/neg_n[hi].sum()),
               fpr_bulan_lain=float((t[f'fpr_{f}']*neg_n)[~hi].sum()/neg_n[~hi].sum()),
               porsi_fp=float((t[f'fpr_{f}']*neg_n)[hi].sum()/(t[f'fpr_{f}']*neg_n).sum())) for f in fams})
v = mon.loc[mon.index < '2025-07']
out['validasi_maks_uma_bursa_per_bulan'] = int(v.uma_exchange.max())
(HERE/'ringkasan.json').write_text(json.dumps(out, indent=1))
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(pd.DataFrame(comp).to_string(index=False)); print(part.round(5).to_string())
print(json.dumps(out, indent=1))
print(mon.round(4).to_string())
