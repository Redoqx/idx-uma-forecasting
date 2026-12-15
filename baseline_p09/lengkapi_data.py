"""Perluasan dataset riil P09, cohort dipilih tanpa melihat label UMA.

Snapshot pilot asli dipertahankan. Semua unduhan baru masuk data_expanded/.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import urllib.parse
import requests
import numpy as np
import pandas as pd

from baseline_uma import ROOT, PILOT, FEATURES, dump, sha, temporal_split

DATA = ROOT/'data_expanded'
RAW = DATA/'raw'
PROCESSED = DATA/'processed'
REVISED_SPLITS = {'train':['2024-01-01','2024-12-31'],
    'validation':['2025-01-01','2025-06-30'], 'test':['2025-07-01','2026-09-30']}
PROTOCOL = dict(version='P09_RETROSPECTIVE_V2', date='2026-10-31',
    purpose='Implementasi baseline P09 pada data nyata; bukan pengujian konfirmatori H1 Proposal V1.',
    original_proposal_unchanged=True, splits=REVISED_SPLITS, horizons=[1,3,5], primary_horizon=3,
    selection=dict(source='Current official IDX company profiles', listing_before='2024-01-01',
        tickers=200, seed=42, method='uniform without replacement from sorted ticker list; no UMA labels used',
        replace_failed_downloads=False),
    source_archive='Original laptop snapshot proposal_audit_20261023/all_records.json; 1169 announcements',
    market_start='2023-10-01', market_end_inclusive='2026-09-30',
    label_lookback_sessions=20, cooldown_sessions=20, feature_lookback_sessions=20,
    candidate_budget_per_family=2, selection_seed=42, final_seeds=[42,123,2026],
    folds=[['2024-01-01','2024-06-30','2024-07-01','2024-09-30'],
           ['2024-01-01','2024-09-30','2024-10-01','2024-12-31']],
    primary_metric='Average Precision', threshold='validation max recall at FPR <= 0.05; ties lower FPR then higher threshold',
    uncertainty='2000 paired calendar-block bootstrap resamples; boundaries adjusted to avoid splitting positive episodes',
    limitations=['Surviving-company cohort: current list does not recover historically delisted companies.',
        'Public current historical prices are not an audited point-in-time vintage.',
        'Observed IHSG calendar is not independently reconciled to official exchange sessions.',
        'Announcement dates are not first-publication timestamp audit.',
        'Archive consistency is not an independent proof of complete historical negatives.',
        'Cohort prevalence is not prevalence of all IDX stocks.',
        'Two candidates are P09 budget, not 30-configuration P10/final proposal search.'])

def fetch(url, path):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    meta = path.with_suffix(path.suffix+'.provenance.json')
    if path.exists() and meta.exists():
        info=json.loads(meta.read_text())
        if sha(path)!=info['sha256']:
            raise ValueError('Cache hash mismatch: '+str(path))
        return json.loads(path.read_bytes())
    for attempt in range(3):
        try:
            response=requests.get(url,headers={'User-Agent':'Mozilla/5.0'},timeout=25)
            response.raise_for_status()
            data=response.json()
            if isinstance(data,str):data=json.loads(data)
            path.write_bytes(response.content)
            dump(meta,dict(url=url,sha256=sha(path),bytes=len(response.content),
                retrieved_at_utc=datetime.now(timezone.utc).isoformat(),status=response.status_code))
            return data
        except (requests.RequestException,ValueError):
            if attempt==2:raise
            time.sleep(attempt+1)

def market(symbol):
    start=int(pd.Timestamp(PROTOCOL['market_start'],tz='UTC').timestamp())
    end=int(pd.Timestamp('2026-10-01',tz='UTC').timestamp())
    query=urllib.parse.urlencode(dict(period1=start,period2=end,interval='1d',events='div,splits',includeAdjustedClose='true'))
    url='https://query1.finance.yahoo.com/v8/finance/chart/'+urllib.parse.quote(symbol,safe='')+'?'+query
    name=symbol.replace('^','INDEX_')
    data=fetch(url,RAW/'market'/f'{name}.json')
    if data['chart'].get('error'):raise ValueError(str(data['chart']['error']))
    result=data['chart']['result'][0]
    if result['meta']['symbol'].upper()!=symbol.upper():raise ValueError('Symbol mismatch')
    timestamps=result.get('timestamp',[])
    frame=pd.DataFrame(result['indicators']['quote'][0])
    frame['date']=pd.to_datetime(timestamps,unit='s',utc=True).tz_convert('Asia/Jakarta').tz_localize(None).normalize()
    frame=frame[frame.date.between(PROTOCOL['market_start'],PROTOCOL['market_end_inclusive'])].sort_values('date')
    if frame.date.duplicated().any() or frame.empty:raise ValueError('Invalid market dates')
    frame=frame.set_index('date')
    original=pilot_module()
    frame['valid_bar']=original.valid_bars(frame)
    return frame,result.get('events',{})

_original=None
def pilot_module():
    global _original
    if _original is None:
        spec=importlib.util.spec_from_file_location('original_uma_pilot',PILOT/'src/uma_pilot.py')
        _original=importlib.util.module_from_spec(spec);spec.loader.exec_module(_original)
    return _original

def collect():
    PROCESSED.mkdir(parents=True,exist_ok=True)
    # Freeze the revision before any market-model experiment.
    frozen=ROOT/'protocol_revisi_p09.json'
    if frozen.exists():
        if json.loads(frozen.read_text())!=PROTOCOL:raise ValueError('Frozen protocol differs')
    else:dump(frozen,PROTOCOL)
    profiles=fetch('https://www.idx.id/primary/ListedCompany/GetCompanyProfiles?emitenType=s&start=0&length=2000',
                   RAW/'idx_company_profiles.json')
    companies=pd.DataFrame(profiles['data'])
    companies['listing_date']=pd.to_datetime(companies.TanggalPencatatan,errors='coerce')
    companies=companies[companies.EfekEmiten_Saham.eq(True)&companies.listing_date.lt('2024-01-01')]
    companies=companies[companies.KodeEmiten.str.fullmatch('[A-Z]{4}')].sort_values('KodeEmiten').drop_duplicates('KodeEmiten')
    rng=np.random.default_rng(42)
    selected=companies.iloc[np.sort(rng.choice(len(companies),200,replace=False))].copy()
    selected[['KodeEmiten','NamaEmiten','listing_date']].to_csv(PROCESSED/'cohort_selected_before_modeling.csv',index=False)
    print(f'Frozen cohort: 200 / {len(companies)} pre-2024 current surviving tickers; no label selection.',flush=True)
    index,actions=market('^JKSE')
    calendar=index.index[index.valid_bar]
    assert calendar.is_unique and calendar.is_monotonic_increasing
    assert not (calendar.dayofweek>=5).any()
    index.to_csv(PROCESSED/'jkse_daily.csv')
    pd.DataFrame({'date':calendar}).to_csv(PROCESSED/'observed_sessions.csv',index=False)
    original=pilot_module()
    all_events=json.loads((PILOT/'proposal_audit_20261023/all_records.json').read_text())
    archive=pd.DataFrame(all_events).rename(columns={'CompanyID':'ticker','UMADate':'uma_date'})
    archive['uma_date']=pd.to_datetime(archive.uma_date).dt.normalize()
    archive=archive.drop_duplicates(['ticker','uma_date','AnnouncementNo'])
    archive.to_csv(PROCESSED/'uma_archive.csv',index=False)
    archive_left=pd.Timestamp(archive.uma_date.min())
    earliest_anchor=calendar.searchsorted(archive_left)+20
    failures=[];panels=[];bars_all=[];episode_rows=[];coverage=[]
    def one(ticker):
        try:
            bars, corporate_actions=market(ticker+'.JK')
            return ticker,bars,corporate_actions,None
        except Exception as exc:return ticker,None,None,str(exc)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,(ticker,bars,corporate_actions,error) in enumerate(pool.map(one,selected.KodeEmiten),1):
            if error:
                failures.append(dict(ticker=ticker,error=error));print('DOWNLOAD FAILED',ticker,error,flush=True);continue
            bars=bars.copy();bars['ticker']=ticker;bars_all.append(bars.reset_index())
            dates=archive.loc[archive.ticker.eq(ticker),'uma_date']
            positions,onsets=original.episode_positions(dates,calendar,20)
            for pos in positions:
                episode_rows.append(dict(ticker=ticker,uma_date=calendar[pos],is_episode_onset=pos in onsets,
                    left_history_verified=pos>=earliest_anchor))
            features=original.make_features(bars,index,calendar,20)
            positions_array=np.arange(len(calendar))
            cooldown=np.zeros(len(calendar),dtype=bool)
            for pos in positions:cooldown[pos:min(pos+21,len(calendar))]=True
            valid=features.history_valid.to_numpy()&features.features_finite.to_numpy()&~cooldown
            valid &= (calendar>=pd.Timestamp('2024-01-01'))&(positions_array>=earliest_anchor)
            for h in [1,3,5]:
                idx=np.flatnonzero(valid&(positions_array+h<len(calendar)))
                labels=np.array([int(any(pos<onset<=pos+h for onset in onsets)) for pos in idx])
                panel=features.iloc[idx][FEATURES].copy().reset_index(drop=True)
                panel.insert(0,'label',labels);panel.insert(0,'horizon',h)
                panel.insert(0,'anchor_date',calendar[idx]);panel.insert(0,'ticker',ticker)
                panel['feature_support_start']=calendar[idx-20]
                panel['feature_window_start']=calendar[idx-19]
                panel['feature_max_date']=calendar[idx]
                panel['label_window_start']=calendar[idx+1];panel['label_window_end']=calendar[idx+h]
                target_positions=[]
                for pos,label in zip(idx,labels):
                    target_positions.append(next((onset for onset in onsets if pos<onset<=pos+h),None) if label else None)
                panel['target_episode']=[ticker+'_'+calendar[int(pos)].strftime('%Y-%m-%d') if pos is not None else '' for pos in target_positions]
                panels.append(panel)
            coverage.append(dict(ticker=ticker,observed_bars=len(bars),valid_bars=int(bars.valid_bar.sum()),
                zero_volume_bars=int(bars.volume.eq(0).sum()),missing_sessions=int(len(calendar)-len(bars.index.intersection(calendar))),
                date_start=bars.index.min(),date_end=bars.index.max(),corporate_action_types=list(corporate_actions)))
            if i%20==0 or i==200:print(f'Market/labels {i}/200',flush=True)
    panel=pd.concat(panels,ignore_index=True)
    panel=temporal_split(panel,REVISED_SPLITS)
    panel.to_csv(PROCESSED/'panel_with_splits.csv',index=False)
    pd.concat(bars_all,ignore_index=True).to_csv(PROCESSED/'market_daily.csv',index=False)
    pd.DataFrame(episode_rows).to_csv(PROCESSED/'uma_episodes.csv',index=False)
    pd.DataFrame(coverage).to_csv(PROCESSED/'ticker_coverage.csv',index=False)
    pd.DataFrame(failures,columns=['ticker','error']).to_csv(PROCESSED/'download_failures.csv',index=False)
    active=panel[panel.split.ne('outside')&~panel.purged_at_split]
    counts=active.groupby(['split','horizon']).agg(samples=('label','size'),positives=('label','sum'),
        prevalence=('label','mean'),tickers=('ticker','nunique'),start=('anchor_date','min'),end=('anchor_date','max'))
    counts.to_csv(PROCESSED/'label_counts_by_split.csv')
    ep_counts=active[active.label.eq(1)].groupby(['split','horizon']).target_episode.nunique()
    ep_counts.rename('eligible_episodes').to_csv(PROCESSED/'episode_counts_by_split.csv')
    manifest=dict(protocol=PROTOCOL,protocol_sha256=sha(frozen),cohort_sha256=sha(PROCESSED/'cohort_selected_before_modeling.csv'),
        original_archive_sha256=sha(PILOT/'proposal_audit_20261023/all_records.json'),download_failures=failures,
        selected_tickers=200,successfully_downloaded=len(coverage),
        raw_snapshots=[dict(path=str(f.relative_to(DATA)),sha256=sha(f)) for f in sorted(RAW.rglob('*.json')) if '.provenance.' not in f.name],
        samples=len(panel),training_executed=False)
    dump(DATA/'data_manifest.json',manifest)
    print(counts.to_string(),flush=True)
    print('Eligible episodes:\n'+ep_counts.to_string(),flush=True)
    print('DATASET COMPLETE; no model fitting has occurred.',flush=True)
    return panel

if __name__=='__main__':collect()
