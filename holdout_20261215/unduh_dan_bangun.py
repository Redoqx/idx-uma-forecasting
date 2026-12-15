"""Unduh data holdout dan bangun panel A (lintas emiten) dan B (perpanjangan waktu).

Bisa dijalankan ulang kapan pun: unduhan yang sudah ada di cache (hash cocok) tidak diulang.
Pemakaian: python unduh_dan_bangun.py A|B
"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.dont_write_bytecode = True
import bangun_panel as B
HERE = B.HERE; D = B.UMA/'baseline_p09/data_expanded'
RUN = B.UMA/'hasil_eksperimen/penelitian_revisi_giga_v1'
sys.path.insert(0, str(RUN))
from statistik_uma_executed import split_panel
P = json.loads((HERE/'protokol_holdout.json').read_text())

def download(tickers, end_excl, end_incl, folder):
    def one(t):
        try:
            data = B.fetch(B.market_url(t+'.JK', end_excl), HERE/'raw'/folder/f'{t}.JK.json')
            return t, B.parse_market(data, t+'.JK', end_incl), None
        except Exception as e:
            return t, None, repr(e)[:300]
    bars, fails = {}, []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, (t, b, err) in enumerate(pool.map(one, tickers), 1):
            if err: fails.append(dict(ticker=t, error=err))
            else: bars[t] = b
            if i % 100 == 0: print(f'{folder}: {i}/{len(tickers)}', flush=True)
    return bars, fails

def save(tag, panel, ep, fails, bars):
    out = HERE/'data'/tag; out.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out/'panel.csv', index=False); ep.to_csv(out/'uma_episodes.csv', index=False)
    pd.DataFrame(fails, columns=['ticker', 'error']).to_csv(out/'download_failures.csv', index=False)
    pd.DataFrame([dict(ticker=t, bars=len(b), valid_bars=int(b.valid_bar.sum()), zero_volume_bars=int(b.volume.eq(0).sum()))
                  for t, b in bars.items()]).to_csv(out/'ticker_coverage.csv', index=False)
    print(tag, 'emiten diunduh', len(bars), 'gagal', len(fails), '| baris', len(panel), flush=True)

def run_A():
    tickers = P['holdout_A']['tickers']
    cal = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(D/'processed/observed_sessions.csv').date))
    jk = B.parse_market(json.loads((D/'raw/market/INDEX_JKSE.json').read_bytes()), '^JKSE', '2026-09-30')
    arch = pd.read_csv(D/'processed/uma_archive.csv'); arch['uma_date'] = pd.to_datetime(arch.uma_date)
    bars, fails = download(tickers, '2026-10-01', '2026-09-30', 'market_A')
    panel, ep = B.build(bars, jk, cal, arch)
    cfg = json.loads((RUN/'config_original.json').read_text())
    panel = split_panel(panel, cfg['splits'])
    panel = panel[panel.split.eq('test') & ~panel.purged_at_split]
    save('A', panel, ep, fails, bars)

def read_archive_new(date_from, date_to):
    recs, total = [], None
    while total is None or len(recs) < total:
        q = f'indexFrom={len(recs)}&pageSize=250&dateFrom={date_from}&dateTo={date_to}&lang=id'
        data = B.fetch('https://www.idx.id/primary/NewsAnnouncement/GetUma?'+q,
                       HERE/'raw/announcements'/f'uma_{date_from}_{date_to}_{len(recs):04d}.json')
        total = data['ResultCount']
        if not data['Results']: raise ValueError('Paginasi UMA berhenti sebelum ResultCount')
        recs.extend(data['Results'])
    a = pd.DataFrame(recs).rename(columns={'CompanyID': 'ticker', 'UMADate': 'uma_date'})
    a['uma_date'] = pd.to_datetime(a.uma_date).dt.normalize()
    a['ticker'] = a.ticker.astype(str).str.upper().str.strip()
    return a.drop_duplicates(['ticker', 'uma_date', 'AnnouncementNo'])

def run_B():
    pb = P['holdout_B']
    arch = read_archive_new('20231001', pb['as_of'].replace('-', ''))
    jkd = B.fetch(B.market_url('^JKSE', pb['download_end_exclusive']), HERE/'raw/market_B/INDEX_JKSE.json')
    jk = B.parse_market(jkd, '^JKSE', pb['as_of'])
    cal = jk.index[jk.valid_bar]
    out = HERE/'data/B'; out.mkdir(parents=True, exist_ok=True)
    arch.to_csv(out/'uma_archive.csv', index=False); pd.DataFrame({'date': cal}).to_csv(out/'observed_sessions.csv', index=False)
    bars, fails = download(pb['tickers'], pb['download_end_exclusive'], pb['as_of'], 'market_B')
    panel, ep = B.build(bars, jk, cal, arch, first_anchor=pb['first_anchor'])
    for c in ['anchor_date', 'label_window_end']: panel[c] = pd.to_datetime(panel[c])
    save('B', panel, ep, fails, bars)

if __name__ == '__main__':
    {'A': run_A, 'B': run_B}[sys.argv[1]]()
