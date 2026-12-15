"""Baseline P09 UMA: temporal preprocessing, model factories, threshold, audit.

Default CLI melakukan audit snapshot lokal. Training final tidak dijalankan
karena Proposal V1 mensyaratkan histori lengkap dan universe point-in-time.
"""
from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
from zoneinfo import ZoneInfo
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve, log_loss, brier_score_loss, accuracy_score, f1_score
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent / 'pilot'
FEATURES = ['return_1d', 'return_5d', 'volatility_20', 'relative_volume_20',
            'intraday_range', 'abnormal_return', 'price_to_ma20']
SEEDS = [42, 123, 2026]
SPLITS = {'train': ['2020-01-01', '2023-12-31'],
          'validation': ['2024-01-01', '2024-12-31'],
          'test': ['2025-01-01', '2026-09-30']}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, default=str), encoding='utf-8')

def temporal_split(frame, splits=SPLITS):
    """Purge label melewati batas akhir; tidak mengacak baris/ticker."""
    frame = frame.copy()
    for name in ['anchor_date', 'feature_max_date', 'label_window_start', 'label_window_end']:
        frame[name] = pd.to_datetime(frame[name])
    assert (frame.feature_max_date <= frame.anchor_date).all(), 'Future feature leakage'
    assert (frame.label_window_start > frame.anchor_date).all(), 'Label must start after anchor'
    assert (frame.label_window_end >= frame.label_window_start).all()
    assert not frame.duplicated(['ticker', 'anchor_date', 'horizon']).any()
    assert np.isfinite(frame[FEATURES].to_numpy()).all()
    frame['split'] = 'outside'
    frame['purged_at_split'] = False
    previous_end = None
    for split, (start, end) in splits.items():
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        assert start <= end
        assert previous_end is None or start > previous_end, 'Overlapping temporal splits'
        previous_end = end
        mask = frame.anchor_date.between(start, end)
        frame.loc[mask, 'split'] = split
        frame.loc[mask, 'purged_at_split'] = frame.loc[mask, 'label_window_end'] > end
    return frame

def threshold_at_fpr(y, probability, cap=0.05):
    """Recall tertinggi, FPR terendah, threshold tertinggi pada validation."""
    y, probability = np.asarray(y), np.asarray(probability)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError('Threshold requires both validation classes')
    if not np.isfinite(probability).all():
        raise ValueError('Nonfinite probabilities')
    fpr, recall, thresholds = roc_curve(y, probability, drop_intermediate=False)
    candidates = pd.DataFrame({'threshold': thresholds, 'recall': recall, 'fpr': fpr})
    return candidates[candidates.fpr <= cap].sort_values(
        ['recall', 'fpr', 'threshold'], ascending=[False, True, False]).iloc[0].to_dict()

def score_metrics(y, probability, threshold):
    y, probability = np.asarray(y), np.asarray(probability)
    prediction = probability >= threshold
    pos, neg = y == 1, y == 0
    tp, fp = int((prediction & pos).sum()), int((prediction & neg).sum())
    prevalence = float(pos.mean())
    return dict(n=len(y), positive=int(pos.sum()), prevalence=prevalence,
        ap=average_precision_score(y, probability),
        ap_over_prevalence=average_precision_score(y, probability)/prevalence if prevalence else None,
        roc_auc=roc_auc_score(y, probability) if pos.any() and neg.any() else None,
        accuracy=accuracy_score(y,prediction),f1=f1_score(y,prediction,zero_division=0),
        logloss=log_loss(y,np.clip(probability,1e-7,1-1e-7),labels=[0,1]),
        brier=brier_score_loss(y,probability),
        precision=tp/max(1, tp+fp), recall=tp/max(1, pos.sum()),
        fpr=fp/max(1, neg.sum()), alarms_per_1000=float(prediction.mean()*1000))

def model_factory(family, hp, seed):
    if family == 'Dummy':
        return DummyClassifier(strategy='prior', random_state=seed)
    if family == 'LR':
        return Pipeline([('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler()), ('model', LogisticRegression(**hp, max_iter=4000, random_state=seed))])
    if family == 'RF':
        return RandomForestClassifier(**hp, n_jobs=1, random_state=seed)
    if family == 'XGBoost':
        return XGBClassifier(**hp, tree_method='hist', device='cpu', eval_metric='logloss', n_jobs=1, random_state=seed)
    raise ValueError(family)

def search_spaces():
    """30 konfigurasi unik, disimpan sebelum skor; seed sesuai Proposal V1."""
    grids = {
        'LR': dict(C=np.logspace(-3, 3, 60).tolist(), class_weight=[None, 'balanced']),
        'RF': dict(n_estimators=[200, 400, 600], max_depth=[None, 4, 8, 12],
                   min_samples_leaf=[1, 5, 20], max_features=['sqrt', 0.5, 1.0]),
        'XGBoost': dict(n_estimators=[100, 300, 600], max_depth=[2, 3, 5], learning_rate=[0.01, 0.05, 0.1],
            subsample=[0.6, 0.8, 1.0], colsample_bytree=[0.6, 0.8, 1.0], reg_lambda=[1, 5, 10])}
    return {name: list(ParameterSampler(grid, n_iter=30, random_state=42)) for name, grid in grids.items()}

def walk_forward_search(panel, family, configs, horizon, folds, output):
    """Hanya fold di training; tidak menerima test sebagai validation."""
    panel = panel[panel.horizon.eq(horizon)].copy()
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    dump(output/'search_configurations.json', configs)
    rows = []
    for trial, hp in enumerate(configs):
        for fold_index, (train_start, train_end, dev_start, dev_end) in enumerate(folds):
            assert pd.Timestamp(dev_end) <= pd.Timestamp(SPLITS['train'][1])
            fold = temporal_split(panel, {'train': [train_start, train_end], 'dev': [dev_start, dev_end]})
            train = fold[fold.split.eq('train') & ~fold.purged_at_split]
            dev = fold[fold.split.eq('dev') & ~fold.purged_at_split]
            if train.label.nunique() != 2 or dev.label.nunique() != 2:
                raise ValueError('Fold lacks both classes; expand dataset rather than invent scores')
            scores = []
            for seed in SEEDS:
                model = model_factory(family, hp, seed)
                t0 = perf_counter(); model.fit(train[FEATURES], train.label)
                seconds = perf_counter()-t0
                probability = model.predict_proba(dev[FEATURES])[:, 1]
                scores.append(probability)
                rows.append(dict(trial=trial, fold=fold_index, seed=seed, seconds=seconds,
                    validation_ap=average_precision_score(dev.label, probability)))
            mean_score = np.mean(scores, axis=0)
            rows.append(dict(trial=trial, fold=fold_index, seed='ensemble', seconds=None,
                validation_ap=average_precision_score(dev.label, mean_score)))
    table = pd.DataFrame(rows)
    table.to_csv(output/'walk_forward_runs.csv', index=False)
    best = table[table.seed.eq('ensemble')].groupby('trial').validation_ap.mean().sort_values(
        ascending=False, kind='stable').index[0]
    dump(output/'selected_config.json', configs[int(best)])
    return configs[int(best)], table

class NumericMLP(nn.Module):
    def __init__(self, n_features=7, hidden=32, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    def forward(self, x):
        return self.net(x).squeeze(1)

def fit_mlp(train, early_stop, seed=42, epochs=45, patience=7, hidden=32, dropout=0.1):
    """Pembanding neural P09; bukan perubahan diam-diam pada H1 Proposal V1.

    early_stop berasal dari inner-training fold; validation 2024 tetap untuk threshold.
    """
    if pd.to_datetime(train.label_window_end).max() >= pd.to_datetime(early_stop.anchor_date).min():
        raise ValueError('Purge training labels before neural early-stopping interval')
    if not torch.cuda.is_available():
        raise RuntimeError('GPU lab required for this P09 neural comparison')
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    pre = Pipeline([('fill', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
    x = torch.tensor(pre.fit_transform(train[FEATURES]), dtype=torch.float32, device='cuda')
    y = torch.tensor(train.label.to_numpy(), dtype=torch.float32, device='cuda')
    vx = torch.tensor(pre.transform(early_stop[FEATURES]), dtype=torch.float32, device='cuda')
    vy = torch.tensor(early_stop.label.to_numpy(), dtype=torch.float32, device='cuda')
    model = NumericMLP(hidden=hidden, dropout=dropout).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    best, state, stale, history = np.inf, None, 0, []
    for epoch in range(epochs):
        model.train(); order = rng.permutation(len(train))
        for start in range(0, len(train), 256):
            idx = torch.tensor(order[start:start+256], device='cuda')
            optimizer.zero_grad(); loss = criterion(model(x[idx]), y[idx]); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        model.eval()
        with torch.no_grad():
            loss = float(criterion(model(vx), vy))
        history.append(dict(epoch=epoch+1, validation_bce=loss))
        if loss < best-1e-5:
            best, stale = loss, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= patience:
            break
    model.load_state_dict(state); model.eval()
    return model, pre, pd.DataFrame(history)

def audit(pilot=PILOT, output=ROOT/'hasil_audit'):
    """Audit file nyata yang dipindahkan dari laptop; tidak mengunduh ulang."""
    pilot, output = Path(pilot), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    samples = pd.read_csv(pilot/'data/processed/pilot_samples.csv')
    planned = temporal_split(samples)
    planned.to_csv(output/'proposal_split_assignments.csv', index=False)
    count_rows = []
    for h in [1, 3, 5]:
        for split in SPLITS:
            g = planned[planned.horizon.eq(h) & planned.split.eq(split) & ~planned.purged_at_split]
            count_rows.append(dict(horizon=h, split=split, samples=len(g), positives=int(g.label.sum()),
                negatives=int(g.label.eq(0).sum()), prevalence=float(g.label.mean()) if len(g) else None))
    pd.DataFrame(count_rows).to_csv(output/'label_counts_by_split.csv', index=False)
    records = json.loads((pilot/'proposal_audit_20261023/all_records.json').read_text())
    archive = pd.DataFrame(records)
    archive['date'] = pd.to_datetime(archive.UMADate).dt.normalize()
    archive = archive.drop_duplicates(['CompanyID', 'UMADate', 'AnnouncementNo'])
    archive_counts = []
    for name, (start, end) in SPLITS.items():
        g = archive[archive.date.between(start, end)]
        archive_counts.append(dict(split=name, announcements=len(g),
            observed_start=g.date.min(), observed_end=g.date.max()))
    pd.DataFrame(archive_counts).to_csv(output/'archive_counts_by_split.csv', index=False)
    # Count *eligible* future onsets in the pilot split, not positive rows as events.
    plan = pd.read_csv(pilot/'data/processed/temporal_split_plan.csv')
    data = samples.merge(plan, on=['ticker', 'anchor_date', 'horizon'], validate='one_to_one')
    data = data[~data.purged_at_split].copy()
    for col in ['anchor_date', 'label_window_start', 'label_window_end']:
        data[col] = pd.to_datetime(data[col])
    events = pd.read_csv(pilot/'data/processed/uma_episodes.csv', parse_dates=['uma_date'])
    onsets = events[events.is_episode_onset & events.left_history_verified]
    calendar = pd.DatetimeIndex(pd.read_csv(pilot/'data/processed/observed_market_sessions.csv', parse_dates=['date']).date)
    episode_rows = []
    for (split, horizon), group in data.groupby(['split', 'horizon']):
        eligible = []
        for ev in onsets.itertuples():
            matches = group[group.ticker.eq(ev.ticker) & group.label.eq(1)
                & group.label_window_start.le(ev.uma_date) & group.label_window_end.ge(ev.uma_date)]
            if len(matches):
                eligible.append((ev.ticker, ev.uma_date, calendar.get_loc(ev.uma_date)//20))
        episode_rows.append(dict(scope='event_conditioned_pilot', split=split, horizon=int(horizon),
            eligible_episodes=len(eligible), onset_blocks_20=len({v[2] for v in eligible})))
    pd.DataFrame(episode_rows).to_csv(output/'episode_counts_by_split.csv', index=False)
    data.groupby(['split', 'horizon']).label.agg(['size','sum','mean']).to_csv(output/'pilot_label_counts_by_split.csv')
    # Recompute all seven features from the copied daily bars, checking true provenance.
    spec = importlib.util.spec_from_file_location('original_uma_pilot', pilot/'src/uma_pilot.py')
    original = importlib.util.module_from_spec(spec); spec.loader.exec_module(original)
    market = pd.read_csv(pilot/'data/processed/market_daily.csv', parse_dates=['date'])
    index = pd.read_csv(pilot/'data/processed/jkse_daily.csv', parse_dates=['date']).set_index('date')
    for ticker, group in samples.groupby('ticker'):
        bars = market[market.ticker.eq(ticker)].set_index('date')
        rebuilt = original.make_features(bars, index, calendar, 20)
        observed = rebuilt.loc[pd.to_datetime(group.anchor_date), FEATURES].to_numpy()
        np.testing.assert_allclose(observed, group[FEATURES].to_numpy(), rtol=1e-9, atol=1e-12)
    # Recompute labels and cooldown from all alerts, not only selected 50 events.
    pilot_archive = pd.read_csv(pilot/'data/processed/uma_archive.csv', parse_dates=['uma_date'])
    for ticker, group in samples.groupby('ticker'):
        positions, onset_positions = original.episode_positions(
            pilot_archive.loc[pilot_archive.ticker.eq(ticker), 'uma_date'], calendar, 20)
        for row in group.itertuples():
            pos = calendar.get_loc(pd.Timestamp(row.anchor_date))
            assert not any(p <= pos <= p+20 for p in positions), 'Cooldown anchor included'
            assert pos+row.horizon < len(calendar), 'Right-censored label included'
            expected = original.labels_for_anchor(pos,onset_positions,len(calendar),[row.horizon])[row.horizon]
            assert expected == row.label, 'Label mismatch'
            assert pd.Timestamp(row.label_window_start) == calendar[pos+1]
            assert pd.Timestamp(row.label_window_end) == calendar[pos+row.horizon]
            assert pd.Timestamp(row.feature_support_start) == calendar[pos-20]
            assert pd.Timestamp(row.feature_window_start) == calendar[pos-19]
    provenance = []
    for sidecar in sorted((pilot/'data/raw').rglob('*.provenance.json')):
        meta = json.loads(sidecar.read_text())
        path = Path(str(sidecar).removesuffix('.provenance.json'))
        provenance.append(dict(path=str(path.relative_to(pilot)), exists=path.exists(),
            hash_matches=path.exists() and sha(path)==meta['sha256']))
    archive_meta = json.loads((pilot/'proposal_audit_20261023/summary.json').read_text())
    for record in archive_meta['manifest']:
        path = pilot/'proposal_audit_20261023'/record['file']
        provenance.append(dict(path=str(path.relative_to(pilot)), exists=path.exists(),
            hash_matches=path.exists() and sha(path)==record['sha256']))
    pd.DataFrame(provenance).to_csv(output/'snapshot_integrity.csv', index=False)
    hash_ok = all(v['hash_matches'] for v in provenance)
    dump(output/'data_manifest.json', dict(created_local=datetime.now(ZoneInfo('Asia/Jakarta')).isoformat(),
        pilot_path=str(pilot), files=[dict(path=str(f.relative_to(pilot)), sha256=sha(f))
            for f in sorted(pilot.rglob('*')) if f.is_file() and '__pycache__' not in str(f)],
        feature_recomputation='PASS', label_and_cooldown_recomputation='PASS', snapshot_hashes_pass=hash_ok))
    dump(output/'split_dates.json', dict(proposal_splits=SPLITS, horizons=[1,3,5], primary_horizon=3,
        seeds=SEEDS, purge='label_window_end > split_end', random_split=False))
    dump(output/'search_spaces.json', search_spaces())
    reasons = [
        'Arsip yang tersedia mulai 2023-10-24; training 2020–2023 belum lengkap.',
        'Harga saham pilot hanya Maret–Oktober 2026; tidak ada bar training/validation proposal.',
        'Universe 50 ticker dipilih dari UMA masa depan, belum universe point-in-time pasar.',
        'Kalender resmi, waktu publikasi, corporate action dan izin penggunaan belum ditutup auditnya.',
        'Kecukupan 50 episode pada >=10 blok untuk final test belum dibuktikan pada panel penuh.']
    if not hash_ok:
        reasons.append('Ada hash snapshot yang tidak cocok; periksa snapshot_integrity.csv.')
    result = dict(status='HOLD_CONFIRMATORY_TRAINING', baseline_implementation='READY',
        actual_uma_training_executed=False, final_test_opened=False, feature_recomputation='PASS',
        label_and_cooldown_recomputation='PASS',
        snapshot_integrity_pass=hash_ok, snapshot_files_checked=len(provenance),
        market_date_start=str(market.date.min().date()), market_date_end=str(market.date.max().date()),
        market_tickers=int(market.ticker.nunique()), archive_announcements=len(archive),
        proposal_label_counts=count_rows, eligible_pilot_episode_counts=episode_rows, reasons=reasons,
        decision='Ikuti gate Proposal V1 pekan 9; lanjutkan audit/perluasan data sebelum pelatihan konfirmatori.')
    dump(output/'audit_status.json', result)
    return result

if __name__ == '__main__':
    print(json.dumps(audit(), indent=2, default=str))
