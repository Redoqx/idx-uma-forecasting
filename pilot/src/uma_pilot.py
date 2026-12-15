"""Small reproducible data-feasibility audit; deliberately does not train models."""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
from pypdf import PdfReader

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / 'data' / 'raw'
PROCESSED = BASE / 'data' / 'processed'
RESULTS = BASE / 'results'
USER_AGENT = 'Mozilla/5.0 (compatible; academic-data-feasibility-pilot/0.1)'
MONTHS = ['Januari','Februari','Maret','April','Mei','Juni','Juli','Agustus','September','Oktober','November','Desember']
BAR = ['open','high','low','close','volume']


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def fetch(url: str, path: Path, refresh=False):
    """Cache exact bytes with origin and retrieval time; never substitute fake data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = path.with_suffix(path.suffix + '.provenance.json')
    if path.exists() and sidecar.exists() and not refresh:
        b = path.read_bytes()
        info = json.loads(sidecar.read_text(encoding='utf-8'))
        if hashlib.sha256(b).hexdigest() != info['sha256']:
            raise ValueError('Cache hash mismatch: '+str(path))
        return b, info
    last = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT, 'Accept': '*/*'})
            with urllib.request.urlopen(req, timeout=35) as r:
                b = r.read()
                info = {'url':url,'retrieved_at_utc':utc_now(),'status':r.status,
                        'content_type':r.headers.get('Content-Type'),'bytes':len(b),
                        'sha256':hashlib.sha256(b).hexdigest()}
            path.write_bytes(b)
            sidecar.write_text(json.dumps(info,indent=2),encoding='utf-8')
            return b, info
        except (OSError, ValueError) as ex:
            last = ex
            if attempt < 2: time.sleep(attempt + 1)
    raise RuntimeError(f'{url}: {last}')


def read_archive(cfg, refresh=False):
    records = []
    pages = []
    total = None
    while total is None or len(records) < total:
        query = urllib.parse.urlencode({'indexFrom':len(records),'pageSize':250,
            'dateFrom':cfg['archive_start'].replace('-',''),
            'dateTo':cfg['as_of_date'].replace('-',''),'lang':'id'})
        url = 'https://www.idx.id/primary/NewsAnnouncement/GetUma?' + query
        path = RAW / 'announcements' / f'uma_{cfg["archive_start"]}_{cfg["as_of_date"]}_{len(records):04d}.json'
        b, info = fetch(url, path, refresh)
        data = json.loads(b)
        total = data['ResultCount']
        batch = data['Results']
        pages.append(info)
        if not batch: raise ValueError('UMA pagination stopped before ResultCount')
        records.extend(batch)
    if len(records) != total: raise ValueError('UMA ResultCount mismatch')
    frame = pd.DataFrame(records)
    frame = frame.rename(columns={'UMAID':'event_id','UMADate':'uma_date',
        'CompanyID':'ticker','CompanyName':'company','AnnouncementNo':'announcement_no',
        'Attachment':'attachment','Judul':'title'})
    frame['uma_date'] = pd.to_datetime(frame['uma_date']).dt.normalize()
    frame['ticker'] = frame['ticker'].astype(str).str.upper().str.strip()
    frame['source_url'] = frame['attachment'].map(lambda s:urllib.parse.urljoin('https://www.idx.id',s))
    assert frame['uma_date'].between(pd.Timestamp(cfg['archive_start']),pd.Timestamp(cfg['as_of_date'])).all()
    duplicates = int(frame.duplicated(['ticker','uma_date','announcement_no']).sum())
    frame = frame.drop_duplicates(['ticker','uma_date','announcement_no'])
    return frame.sort_values(['uma_date','event_id'],ascending=False).reset_index(drop=True), pages, duplicates


def market(symbol, cfg, refresh=False):
    start = int(pd.Timestamp(cfg['market_start'],tz='UTC').timestamp())
    end = int((pd.Timestamp(cfg['as_of_date'],tz='UTC')+pd.Timedelta(days=1)).timestamp())
    query = urllib.parse.urlencode({'period1':start,'period2':end,'interval':'1d','events':'div,splits','includeAdjustedClose':'true'})
    url = 'https://query1.finance.yahoo.com/v8/finance/chart/' + urllib.parse.quote(symbol,safe='') + '?' + query
    path = RAW / 'market' / f'{symbol.replace("^","INDEX_")}_{cfg["market_start"]}_{cfg["as_of_date"]}.json'
    b, info = fetch(url,path,refresh)
    data = json.loads(b)
    if data['chart'].get('error'): raise ValueError(str(data['chart']['error']))
    result = data['chart']['result'][0]
    if result['meta']['symbol'].upper() != symbol.upper(): raise ValueError('Ticker mismatch')
    if result['meta'].get('exchangeName') != 'JKT': raise ValueError('Not Jakarta exchange')
    timestamps = result.get('timestamp',[])
    if not timestamps: raise ValueError('Empty market history')
    frame = pd.DataFrame(result['indicators']['quote'][0])
    frame['date'] = pd.to_datetime(timestamps,unit='s',utc=True).tz_convert(dt.timezone(dt.timedelta(hours=7))).tz_localize(None).normalize()
    adj = result['indicators'].get('adjclose',[{}])[0].get('adjclose')
    frame['adj_close'] = adj if adj is not None else np.nan
    frame['symbol'] = symbol
    frame = frame[frame['date'] <= pd.Timestamp(cfg['as_of_date'])]
    if frame['date'].duplicated().any(): raise ValueError('Duplicate market dates')
    frame = frame.sort_values('date').set_index('date')
    frame['valid_bar'] = valid_bars(frame)
    actions = []
    for kind, entries in result.get('events',{}).items():
        for event in entries.values(): actions.append({'symbol':symbol,'kind':kind,**event})
    return frame, info, actions


def valid_bars(frame):
    finite = np.isfinite(frame[BAR]).all(axis=1)
    return (finite & frame[['open','high','low','close']].gt(0).all(axis=1)
        & frame['volume'].ge(0)
        & frame['high'].ge(frame[['open','close','low']].max(axis=1))
        & frame['low'].le(frame[['open','close','high']].min(axis=1)))


def verify_pdf(event, refresh=False):
    name = str(event['event_id'])+'_'+event['ticker']+'.pdf'
    path = RAW / 'pdf' / name
    b, info = fetch(event['source_url'],path,refresh)
    if not b.startswith(b'%PDF'): raise ValueError('Attachment is not PDF')
    text = '\n'.join(p.extract_text() or '' for p in PdfReader(io.BytesIO(b)).pages)
    norm = re.sub(r'\s+',' ',text).lower()
    date = event['uma_date']
    date_phrase = f'{date.day} {MONTHS[date.month-1]} {date.year}'.lower()
    date_english = date.strftime('%B %d, %Y').replace(' 0',' ').lower()
    checks = {'pdf_ticker_present':bool(re.search(r'\b'+re.escape(event['ticker'])+r'\b',text)),
        'pdf_announcement_no_present':event['announcement_no'].lower() in norm,
        'pdf_date_present':date_phrase in norm or date_english in norm}
    path.with_suffix('.txt').write_text(text,encoding='utf-8')
    return {**checks,'pdf_verified':all(checks.values()),'pdf_path':str(path.relative_to(BASE)),
        'pdf_sha256':info['sha256'],'pdf_error':''}


def episode_positions(dates, calendar, gap):
    """An episode starts only after >gap exchange sessions since previous alert."""
    positions = sorted(set(calendar.get_indexer(pd.DatetimeIndex(dates)).tolist()))
    if any(x < 0 for x in positions): raise ValueError('UMA date absent from observed market calendar')
    onsets = [p for i,p in enumerate(positions) if i==0 or p-positions[i-1]>gap]
    return positions, onsets


def make_features(bars, index, calendar, lookback):
    """Only trailing transforms; never fill across a missing/suspended session."""
    b = bars.reindex(calendar)
    good = b['valid_bar'].fillna(False).astype(bool)
    close = b['close'].where(good)
    volume = b['volume'].where(good)
    ret = close.pct_change(fill_method=None)
    idxret = index.reindex(calendar)['close'].pct_change(fill_method=None)
    f = pd.DataFrame(index=calendar)
    f['return_1d'] = ret
    f['return_5d'] = close.pct_change(5,fill_method=None)
    f['volatility_20'] = ret.rolling(20,min_periods=20).std()
    f['relative_volume_20'] = volume / volume.rolling(20,min_periods=20).mean().replace(0,np.nan)
    f['intraday_range'] = (b['high']-b['low'])/close
    f['abnormal_return'] = ret-idxret
    f['price_to_ma20'] = close / close.rolling(20,min_periods=20).mean()-1
    f['history_valid'] = good.rolling(lookback,min_periods=lookback).sum().eq(lookback)
    f['features_finite'] = np.isfinite(f.drop(columns='history_valid')).all(axis=1)
    return f


def labels_for_anchor(pos, onsets, n_sessions, horizons):
    """Require the complete future horizon even for apparent positive samples."""
    out = {}
    for h in horizons:
        out[h] = None if pos+h>=n_sessions else int(any(pos<e<=pos+h for e in onsets))
    return out


def run(cfg, refresh=False):
    for d in [RAW,PROCESSED,RESULTS]: d.mkdir(parents=True,exist_ok=True)
    archive, provenance, duplicates = read_archive(cfg,refresh)
    archive.to_csv(PROCESSED/'uma_archive.csv',index=False,date_format='%Y-%m-%d')
    selected = archive.head(cfg['sample_size']).copy()
    if len(selected) != cfg['sample_size']: raise ValueError('Insufficient announcements in archive window')
    print(f'Archive {len(archive)}, selected {len(selected)} latest announcements',flush=True)
    index, index_info, index_actions = market('^JKSE',cfg,refresh)
    provenance.append(index_info)
    calendar = index.index[index['valid_bar']]
    if not calendar.is_monotonic_increasing or not calendar.is_unique: raise ValueError('Invalid calendar')
    if (calendar.dayofweek>=5).any(): raise ValueError('Unexpected weekend market sessions')
    pd.DataFrame({'date':calendar}).to_csv(PROCESSED/'observed_market_sessions.csv',index=False,date_format='%Y-%m-%d')
    index.to_csv(PROCESSED/'jkse_daily.csv',date_format='%Y-%m-%d')
    prices = {}
    errors = []
    actions = list(index_actions)
    tickers = sorted(selected['ticker'].unique())
    def one_market(ticker):
        try: return ticker, market(ticker+'.JK',cfg,refresh), None
        except Exception as ex: return ticker,None,str(ex)
    with concurrent.futures.ThreadPoolExecutor(max_workers=cfg['network_workers']) as pool:
        for ticker,result,error in pool.map(one_market,tickers):
            if error: errors.append({'stage':'market','ticker':ticker,'error':error})
            else:
                frame,info,events=result;prices[ticker]=frame;provenance.append(info);actions.extend(events)
    print(f'Market histories {len(prices)}/{len(tickers)}',flush=True)
    pdf_results = {}
    def one_pdf(event):
        try: return event['event_id'],verify_pdf(event,refresh)
        except Exception as ex: return event['event_id'],{'pdf_verified':False,'pdf_error':str(ex)}
    with concurrent.futures.ThreadPoolExecutor(max_workers=cfg['network_workers']) as pool:
        for eid,result in pool.map(one_pdf,selected.to_dict('records')): pdf_results[eid]=result
    audit=[]
    for ev in selected.to_dict('records'):
        ticker=ev['ticker'];date=ev['uma_date'];pos=calendar.get_indexer([date])[0]
        before=calendar[max(0,pos-cfg['history_sessions']):pos] if pos>=0 else calendar[:0]
        after=calendar[pos+1:pos+1+cfg['post_sessions']] if pos>=0 else calendar[:0]
        bars=prices.get(ticker)
        prior_good=0 if bars is None else int(bars.reindex(before)['valid_bar'].fillna(False).sum())
        post_good=0 if bars is None else int(bars.reindex(after)['valid_bar'].fillna(False).sum())
        mature=len(after)==cfg['post_sessions']
        record={**ev,**pdf_results[ev['event_id']],
            'ticker_mapped':bars is not None,'uma_on_observed_session':pos>=0,
            'prior_expected_sessions':len(before),'prior_valid_sessions':prior_good,
            'history_60_complete':len(before)==cfg['history_sessions'] and prior_good==cfg['history_sessions'],
            'post_expected_sessions_so_far':len(after),'post_valid_sessions':post_good,
            'post_window_mature':mature,
            'post_10_complete':mature and post_good==cfg['post_sessions']}
        record['usable_mature_event']=record['pdf_verified'] and record['history_60_complete'] and record['post_10_complete']
        audit.append(record)
    audit=pd.DataFrame(audit)
    audit.to_csv(PROCESSED/'event_audit.csv',index=False,date_format='%Y-%m-%d')
    combined=[];panel=[];episodes=[];excluded=[]
    earliest_archive=pd.Timestamp(cfg['archive_start'])
    earliest_anchor=calendar.searchsorted(earliest_archive)+cfg['episode_gap_sessions']
    for ticker,bars in prices.items():
        out=bars.copy();out.insert(0,'ticker',ticker);combined.append(out.reset_index())
        events=archive.loc[archive['ticker'].eq(ticker),'uma_date']
        positions,onsets=episode_positions(events,calendar,cfg['episode_gap_sessions'])
        for p in positions:
            episodes.append({'ticker':ticker,'uma_date':calendar[p],
                'is_episode_onset':p in onsets,'left_history_verified':p>=earliest_anchor})
        features=make_features(bars,index,calendar,cfg['lookback_sessions'])
        for pos in range(max(earliest_anchor,cfg['lookback_sessions']),len(calendar)):
            date=calendar[pos]
            if not features.iloc[pos]['history_valid'] or not features.iloc[pos]['features_finite']:
                excluded.append({'ticker':ticker,'anchor_date':date,'reason':'missing_bar_or_trailing_feature'})
                continue
            if any(p<=pos<=p+cfg['cooldown_sessions'] for p in positions):
                excluded.append({'ticker':ticker,'anchor_date':date,'reason':'event_day_or_cooldown'})
                continue
            labels=labels_for_anchor(pos,onsets,len(calendar),cfg['horizons'])
            for h,y in labels.items():
                if y is None:
                    excluded.append({'ticker':ticker,'anchor_date':date,'reason':f'right_censored_h{h}'})
                    continue
                row={'ticker':ticker,'anchor_date':date,'horizon':h,'label':y,
                    'feature_window_start':calendar[pos-cfg['lookback_sessions']+1],
                    'feature_support_start':calendar[pos-max(cfg['lookback_sessions'],20)],
                    'feature_max_date':date,'label_window_start':calendar[pos+1],
                    'label_window_end':calendar[pos+h]}
                row.update(features.iloc[pos].drop(['history_valid','features_finite']).to_dict())
                panel.append(row)
    market_frame=pd.concat(combined,ignore_index=True) if combined else pd.DataFrame()
    market_frame.to_csv(PROCESSED/'market_daily.csv',index=False,date_format='%Y-%m-%d')
    pd.DataFrame(actions).to_csv(PROCESSED/'provider_corporate_actions.csv',index=False)
    episodes=pd.DataFrame(episodes)
    episodes.to_csv(PROCESSED/'uma_episodes.csv',index=False,date_format='%Y-%m-%d')
    samples=pd.DataFrame(panel)
    if samples.empty: raise ValueError('No valid labeled anchors')
    assert (samples['feature_max_date']<=samples['anchor_date']).all()
    assert (samples['label_window_start']>samples['anchor_date']).all()
    assert (samples['label_window_end']<=calendar[-1]).all()
    assert not samples.duplicated(['ticker','anchor_date','horizon']).any()
    samples.to_csv(PROCESSED/'pilot_samples.csv',index=False,date_format='%Y-%m-%d')
    excluded=pd.DataFrame(excluded)
    excluded.to_csv(PROCESSED/'excluded_anchors.csv',index=False,date_format='%Y-%m-%d')
    label_counts=[]
    for h,g in samples.groupby('horizon'):
        label_counts.append({'horizon':int(h),'samples':len(g),'positives':int(g['label'].sum()),
            'negatives':int((g['label']==0).sum()),'positive_fraction':float(g['label'].mean())})
    pd.DataFrame(label_counts).to_csv(RESULTS/'label_counts.csv',index=False)
    # A calendar-only design audit, not a trained-model score or adequate final test.
    dates=pd.DatetimeIndex(sorted(samples['anchor_date'].unique()))
    cut1=dates[int(.6*len(dates))];cut2=dates[int(.8*len(dates))]
    samples['split']=np.where(samples['anchor_date']<cut1,'train',np.where(samples['anchor_date']<cut2,'validation','test'))
    samples['purged_at_split']=((samples['split']=='train')&(samples['label_window_end']>=cut1))|((samples['split']=='validation')&(samples['label_window_end']>=cut2))
    splits=[]
    for (split,h),g in samples.loc[~samples['purged_at_split']].groupby(['split','horizon']):
        splits.append({'split':split,'horizon':int(h),'samples':len(g),'positives':int(g['label'].sum()),
            'unique_tickers':int(g['ticker'].nunique()),'anchor_start':str(g['anchor_date'].min().date()),'anchor_end':str(g['anchor_date'].max().date())})
    samples[['ticker','anchor_date','horizon','split','purged_at_split']].to_csv(PROCESSED/'temporal_split_plan.csv',index=False,date_format='%Y-%m-%d')
    pd.DataFrame(splits).to_csv(RESULTS/'split_counts.csv',index=False)
    hist=float(audit['history_60_complete'].mean())
    mapped=float(audit['ticker_mapped'].mean())
    pdf_ok=float(audit['pdf_verified'].mean())
    mature=int(audit['post_window_mature'].sum())
    mature_ok=int(audit['usable_mature_event'].sum())
    both=all(x['positives']>0 and x['negatives']>0 for x in label_counts) and len(label_counts)==3
    gates={'majority_tickers_mapped':mapped>cfg['minimum_ticker_mapping_fraction'],
        'strict_history_coverage_above_90pct':hist>cfg['historical_coverage_threshold_strictly_greater_than'],
        'all_selected_official_pdfs_verified':pdf_ok==1,
        'at_least_30_mature_usable_events':mature_ok>=cfg['minimum_mature_usable_events'],
        'both_labels_all_three_horizons':both,'time_boundary_assertions_passed':True}
    verdict='GO_DATA_EXPANSION_ONLY' if all(gates.values()) else 'CONDITIONAL_HOLD_DATA_ISSUES'
    summary={'run_completed_at_utc':utc_now(),'config':cfg,'verdict':verdict,'gates':gates,
        'archive_events':len(archive),'archive_result_count_checked':True,'archive_duplicate_records_removed':duplicates,
        'selected_events':len(selected),'selected_unique_tickers':len(tickers),
        'selected_date_min':str(selected['uma_date'].min().date()),'selected_date_max':str(selected['uma_date'].max().date()),
        'archive_date_min':str(archive['uma_date'].min().date()),'archive_date_max':str(archive['uma_date'].max().date()),
        'market_last_observed_session':str(calendar[-1].date()),'market_tickers_mapped':int(audit['ticker_mapped'].sum()),
        'official_pdfs_verified':int(audit['pdf_verified'].sum()),'events_full_60_prior_sessions':int(audit['history_60_complete'].sum()),
        'history_coverage_fraction':hist,'events_post_window_mature':mature,'events_right_censored_for_10_post_sessions':len(audit)-mature,
        'mature_events_full_post10':int(audit['post_10_complete'].sum()),'mature_usable_events':mature_ok,
        'sampled_uma_episode_onsets':int(episodes['is_episode_onset'].sum()),'label_counts':label_counts,
        'temporal_split_counts':splits,'purged_boundary_samples':int(samples['purged_at_split'].sum()),
        'exclusion_counts':excluded['reason'].value_counts().to_dict(),'network_errors':errors,
        'market_rows':len(market_frame),'market_zero_volume_rows':int(market_frame['volume'].eq(0).sum()),
        'runtime':{'python':sys.version,'pandas':pd.__version__,'numpy':np.__version__,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'config_sha256':hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()},
        'final_test_adequacy':'NOT_ESTABLISHED_BY_THIS_EVENT_CONDITIONED_PILOT',
        'limitations':['Universe selected by recent UMA events; class proportions are not market prevalence.',
            'Calendar uses observed Yahoo IHSG sessions, not an independently reconciled official exchange calendar.',
            'Current public historical prices may include retrospective corporate-action adjustments; no point-in-time market-data archive verified.',
            'Announcement dates are official document dates, not audited publication timestamps.',
            'No trained-model forecastability or statistical power has been established.']}
    (RESULTS/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (RESULTS/'source_manifest.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    write_report(summary,audit)
    print(json.dumps({k:summary[k] for k in ['verdict','selected_events','market_tickers_mapped','official_pdfs_verified','events_full_60_prior_sessions','events_post_window_mature','mature_usable_events','gates','label_counts']},indent=2),flush=True)
    return summary


def write_report(s,audit):
    lines=['# Hasil feasibility pilot UMA', '',f"Tanggal batas data: **{s['config']['as_of_date']}**. Keputusan: **{s['verdict']}**.",'',
        'Saya mengulang pilot dari sumber publik di laptop ini. Saya belum melatih model. Pilot ini mengecek apakah data bisa diambil, dicocokkan, dan diberi label masa depan dengan aturan waktu yang jelas.','',
        f"Saya memilih {s['selected_events']} pengumuman UMA terbaru tanpa mengganti kasus yang gagal. Rentangnya {s['selected_date_min']} sampai {s['selected_date_max']}, mencakup {s['selected_unique_tickers']} ticker. Arsip pembanding berisi {s['archive_events']} pengumuman sejak {s['config']['archive_start']}; jumlahnya cocok dengan ResultCount API resmi.",'',
        '| Pemeriksaan | Hasil |','|---|---:|',
        f"| Ticker mendapat riwayat Yahoo Jakarta | {s['market_tickers_mapped']}/{s['selected_events']} |",
        f"| PDF resmi cocok ticker, nomor pengumuman, dan tanggal | {s['official_pdfs_verified']}/{s['selected_events']} |",
        f"| Lengkap 60 sesi valid sebelum UMA | {s['events_full_60_prior_sessions']}/{s['selected_events']} ({s['history_coverage_fraction']:.1%}) |",
        f"| Sudah tersedia 10 sesi pasar setelah UMA | {s['events_post_window_mature']}/{s['selected_events']} |",
        f"| Belum cukup waktu observasi setelah UMA | {s['events_right_censored_for_10_post_sessions']} |",
        f"| Periode sesudah UMA lengkap 10 bar valid | {s['mature_events_full_post10']}/{s['events_post_window_mature']} kejadian matang |",
        f"| Lolos PDF + 60 sesi sebelum + 10 sesi sesudah | {s['mature_usable_events']} |",'',
        'Kriteria ditetapkan dalam config.json sebelum pengunduhan batch. Ambang >90% memakai seluruh 50 kasus terpilih sebagai pembagi; kasus yang datanya bermasalah tidak dikeluarkan agar persentase terlihat baik. Minimal 30 kasus matang adalah kriteria operasional pilot, bukan hasil perhitungan statistical power.','',
        '| Gate pilot | Lolos? |','|---|---|']
    lines += [f'| {k} | {v} |' for k,v in s['gates'].items()]
    lines += ['', '## Label yang berhasil dibentuk','',
        'Saya memakai anchor penutupan hari t, lookback 20 sesi, dan label positif jika onset episode UMA muncul dalam 1, 3, atau 5 sesi sesudah t. Hari UMA dan 20 sesi setelah tiap alert dikeluarkan. Alert berjarak ≤20 sesi masuk satu episode. Sampel hanya dibuat jika semua sesi label masa depan sudah teramati; sisanya ditandai right-censored, bukan diberi label 0. Tidak ada pengisian harga untuk sesi yang hilang.','',
        'Untuk menghitung volatilitas 20 return, saya memerlukan satu harga penutupan tambahan sebelum jendela 20 sesi. Tanggal paling awal yang benar-benar mendukung fitur dicatat pada feature_support_start (21 harga); feature_window_start tetap menunjukkan jendela masukan 20 sesi. Keduanya selalu berada sebelum atau pada tanggal prediksi.','',
        '| Horizon | Sampel | Positif | Negatif | Proporsi positif pilot |','|---:|---:|---:|---:|---:|']
    lines += [f"| {x['horizon']} | {x['samples']} | {x['positives']} | {x['negatives']} | {x['positive_fraction']:.2%} |" for x in s['label_counts']]
    lines += ['', 'Proporsi ini hanya berlaku pada 50 ticker yang dipilih karena UMA. Saya tidak menafsirkannya sebagai prevalensi alami seluruh pasar. Label memakai seluruh arsip dalam rentang pilot, bukan hanya 50 pengumuman terpilih.','',
        '## Masalah yang ditemukan','']
    bad=audit.loc[~audit['history_60_complete']|(~audit['post_10_complete']&audit['post_window_mature'])|~audit['pdf_verified']]
    if bad.empty: lines.append('Tidak ada kegagalan pada gate kelengkapan bar atau PDF untuk jendela yang sudah matang.')
    else:
        lines += ['| Ticker | UMA | Bar sebelum / 60 | Bar sesudah / sesi yang tersedia | PDF |','|---|---|---:|---:|---|']
        lines += [f"| {r.ticker} | {r.uma_date.date()} | {r.prior_valid_sessions} | {r.post_valid_sessions}/{r.post_expected_sessions_so_far} | {r.pdf_verified} |" for r in bad.itertuples()]
    lines += ['', 'Sesi saham yang hilang bisa berkaitan dengan suspensi, saham tidak aktif, atau keterbatasan penyedia. Pilot ini mencatat gejalanya; belum membuktikan penyebab untuk setiap kasus. Volume nol tetap boleh jika OHLC lengkap dan valid.','',
        '## Batas keputusan','',
        'GO_DATA_EXPANSION_ONLY berarti pengumpulan dataset lebih besar layak diteruskan; bukan bukti model akan akurat atau riset pasti berhasil. CONDITIONAL_HOLD_DATA_ISSUES berarti ada gate yang belum lolos dan perlu ditangani sebelum memperbesar eksperimen.','',
        'Kecukupan final test **belum terbukti**. Pemisahan 60/20/20 pada split_counts.csv hanya audit desain berurutan dengan purge label yang melewati batas; tidak ada tuning atau skor model. Dataset penuh tetap perlu rentang waktu lebih panjang, kedua kelas, audit histori emiten, dan jumlah episode uji yang memadai.','',
        'Pada contoh split pilot h=1, training hanya punya 13 sampel positif dan validation 5. Ini terlalu tipis untuk menjadikan pilot sebagai eksperimen model utama, apalagi membandingkan banyak model. Jumlah sampel positif juga bukan otomatis jumlah episode independen. Perluasan data tetap diperlukan meskipun pengambilannya sudah layak.','',
        'Kalender memakai sesi IHSG yang teramati di Yahoo. Kalender libur bursa resmi belum direkonsiliasi secara mandiri. Harga historis publik yang diunduh sekarang belum diaudit sebagai snapshot point-in-time; penyesuaian corporate action dapat berubah retrospektif. Tanggal PDF adalah tanggal pengumuman resmi, belum tentu timestamp pertama tersedia untuk publik. Pemeriksaan batas waktu fitur/label lolos, tetapi hal itu tidak membuktikan seluruh sumber bebas leakage.','',
        '## Berkas dan cara melanjutkan','',
        '- data/processed/event_audit.csv: hasil setiap pengumuman, termasuk kegagalan dan censoring.',
        '- data/processed/pilot_samples.csv: fitur trailing serta label h=1/3/5.',
        '- data/processed/uma_archive.csv dan uma_episodes.csv: arsip dan aturan pengelompokan.',
        '- data/raw/: respons API, JSON pasar, PDF asli, teks PDF, serta SHA-256 dan URL sumber.',
        '- results/summary.json, label_counts.csv, split_counts.csv: ringkasan terstruktur.',
        '- README.md: cara menjalankan ulang dan batas interpretasi.','',
        'Sumber: [arsip UMA IDX](https://www.idx.id/id/berita/unusual-market-activity-uma/), endpoint resmi NewsAnnouncement/GetUma (URL lengkap di manifest), dan Yahoo Finance chart API (URL tiap ticker tersimpan bersama respons asli).']
    (RESULTS/'feasibility_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=BASE/'config.json')
    parser.add_argument('--refresh',action='store_true')
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text(encoding='utf-8'))
    run(cfg,args.refresh)
