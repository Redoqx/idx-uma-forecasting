"""Pembangun panel holdout UMA: logika identik dengan baseline_p09/lengkapi_data.py.

Fungsi fitur, validitas bar, dan episode diambil langsung dari pilot/src/uma_pilot.py
(sama seperti lengkapi_data.py). Unduhan disimpan dengan hash dan provenance sehingga
bisa dilanjutkan bila koneksi putus: berkas yang sudah ada dan cocok hash-nya tidak diunduh ulang.
"""
from datetime import datetime, timezone
import hashlib, importlib.util, json, time, urllib.parse
from pathlib import Path
import numpy as np, pandas as pd, requests

HERE = Path(__file__).resolve().parent
UMA = HERE.parent
PILOT = UMA/'pilot'
FEATURES = ['return_1d', 'return_5d', 'volatility_20', 'relative_volume_20',
            'intraday_range', 'abnormal_return', 'price_to_ma20']
MARKET_START = '2023-10-01'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

_pilot = None
def pilot():
    global _pilot
    if _pilot is None:
        spec = importlib.util.spec_from_file_location('original_uma_pilot', PILOT/'src/uma_pilot.py')
        _pilot = importlib.util.module_from_spec(spec); spec.loader.exec_module(_pilot)
    return _pilot

def fetch(url, path, tries=4):
    """Cache berhash. Gagal -> error setelah beberapa percobaan; jalankan ulang untuk melanjutkan."""
    path = Path(path); meta = path.with_name(path.name+'.provenance.json')
    if path.exists() and meta.exists():
        if sha(path) != json.loads(meta.read_text())['sha256']:
            raise ValueError('Hash cache tidak cocok: '+str(path))
        return json.loads(path.read_bytes())
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(tries):
        try:
            r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=30)
            r.raise_for_status(); data = r.json()
            if isinstance(data, str): data = json.loads(data)
            tmp = path.with_name(path.name+'.part'); tmp.write_bytes(r.content); tmp.replace(path)
            meta.write_text(json.dumps(dict(url=url, sha256=sha(path), bytes=len(r.content),
                retrieved_at_utc=datetime.now(timezone.utc).isoformat(), status=r.status_code), indent=2))
            return data
        except (requests.RequestException, ValueError):
            if attempt == tries-1: raise
            time.sleep(2*(attempt+1))

def market_url(symbol, end_exclusive):
    start = int(pd.Timestamp(MARKET_START, tz='UTC').timestamp())
    end = int(pd.Timestamp(end_exclusive, tz='UTC').timestamp())
    q = urllib.parse.urlencode(dict(period1=start, period2=end, interval='1d', events='div,splits', includeAdjustedClose='true'))
    return 'https://query1.finance.yahoo.com/v8/finance/chart/'+urllib.parse.quote(symbol, safe='')+'?'+q

def parse_market(data, symbol, end_inclusive):
    """Sama dengan lengkapi_data.market setelah unduhan."""
    if data['chart'].get('error'): raise ValueError(str(data['chart']['error']))
    result = data['chart']['result'][0]
    if result['meta']['symbol'].upper() != symbol.upper(): raise ValueError('Symbol mismatch')
    frame = pd.DataFrame(result['indicators']['quote'][0])
    frame['date'] = pd.to_datetime(result.get('timestamp', []), unit='s', utc=True).tz_convert('Asia/Jakarta').tz_localize(None).normalize()
    frame = frame[frame.date.between(MARKET_START, end_inclusive)].sort_values('date')
    if frame.date.duplicated().any() or frame.empty: raise ValueError('Invalid market dates')
    frame = frame.set_index('date')
    frame['valid_bar'] = pilot().valid_bars(frame)
    return frame

def build(bars, index, calendar, archive, first_anchor='2024-01-01'):
    """Panel stock-day per ticker; logika baris demi baris mengikuti lengkapi_data.collect()."""
    P = pilot()
    archive_left = pd.Timestamp(archive.uma_date.min())
    earliest_anchor = calendar.searchsorted(archive_left)+20
    panels, episodes = [], []
    for ticker, b in bars.items():
        dates = archive.loc[archive.ticker.eq(ticker), 'uma_date']
        positions, onsets = P.episode_positions(dates, calendar, 20)
        for pos in positions:
            episodes.append(dict(ticker=ticker, uma_date=calendar[pos], is_episode_onset=pos in onsets,
                                 left_history_verified=pos >= earliest_anchor))
        f = P.make_features(b, index, calendar, 20)
        posarr = np.arange(len(calendar))
        cooldown = np.zeros(len(calendar), dtype=bool)
        for pos in positions: cooldown[pos:min(pos+21, len(calendar))] = True
        valid = f.history_valid.to_numpy() & f.features_finite.to_numpy() & ~cooldown
        valid &= (calendar >= pd.Timestamp(first_anchor)) & (posarr >= earliest_anchor)
        for h in [1, 3, 5]:
            idx = np.flatnonzero(valid & (posarr+h < len(calendar)))
            labels = np.array([int(any(pos < o <= pos+h for o in onsets)) for pos in idx], dtype=int)
            p = f.iloc[idx][FEATURES].copy().reset_index(drop=True)
            p.insert(0, 'label', labels); p.insert(0, 'horizon', h)
            p.insert(0, 'anchor_date', calendar[idx]); p.insert(0, 'ticker', ticker)
            p['feature_support_start'] = calendar[idx-20]; p['feature_window_start'] = calendar[idx-19]
            p['feature_max_date'] = calendar[idx]
            p['label_window_start'] = calendar[idx+1]; p['label_window_end'] = calendar[idx+h]
            tgt = [next((o for o in onsets if pos < o <= pos+h), None) if lab else None for pos, lab in zip(idx, labels)]
            p['target_episode'] = [ticker+'_'+calendar[int(t)].strftime('%Y-%m-%d') if t is not None else '' for t in tgt]
            panels.append(p)
    return pd.concat(panels, ignore_index=True), pd.DataFrame(episodes)
