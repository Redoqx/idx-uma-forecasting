"""Temporal evaluation without neural/GPU dependencies."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

FEATURES = ['return_1d', 'return_5d', 'volatility_20', 'relative_volume_20',
            'intraday_range', 'abnormal_return', 'price_to_ma20']
DATE_COLUMNS = ['anchor_date', 'feature_max_date', 'feature_support_start',
                'feature_window_start', 'label_window_start', 'label_window_end']

def split_panel(frame, splits):
    frame = frame.copy()
    for col in DATE_COLUMNS:
        if col in frame:
            frame[col] = pd.to_datetime(frame[col], errors='raise')
    required = set(FEATURES + ['ticker', 'anchor_date', 'horizon', 'label',
                             'feature_max_date', 'label_window_start', 'label_window_end', 'target_episode'])
    if not required.issubset(frame):
        raise ValueError(f'Missing columns: {sorted(required - set(frame))}')
    if frame[DATE_COLUMNS[:2]+['label_window_start', 'label_window_end']].isna().any().any():
        raise ValueError('Missing temporal provenance')
    if frame.duplicated(['ticker', 'anchor_date', 'horizon']).any():
        raise ValueError('Duplicate stock-day-horizon')
    if not frame.label.isin([0, 1]).all() or not np.isfinite(frame[FEATURES].to_numpy()).all():
        raise ValueError('Invalid labels or nonfinite features')
    if not ((frame.feature_max_date <= frame.anchor_date) &
            (frame.label_window_start > frame.anchor_date) &
            (frame.label_window_end >= frame.label_window_start)).all():
        raise ValueError('Future feature leakage or invalid label window')
    if frame.loc[frame.label.eq(1), 'target_episode'].isna().any():
        raise ValueError('Positive samples need target episode IDs')
    frame['split'] = 'outside'
    frame['purged_at_split'] = False
    last = None
    for name, (start, end) in splits.items():
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        if start > end or (last is not None and start <= last):
            raise ValueError('Invalid or overlapping temporal splits')
        last = end
        mask = frame.anchor_date.between(start, end)
        frame.loc[mask, 'split'] = name
        frame.loc[mask, 'purged_at_split'] = frame.loc[mask, 'label_window_end'] > end
    return frame

def threshold_at_fpr(y, probability, cap=.05):
    if set(np.unique(y)) != {0, 1} or not np.isfinite(probability).all():
        raise ValueError('Threshold requires both classes and finite scores')
    fpr, recall, thresholds = roc_curve(y, probability, drop_intermediate=False)
    row = pd.DataFrame(dict(threshold=thresholds, recall=recall, fpr=fpr))
    return row[row.fpr <= cap].sort_values(['recall', 'fpr', 'threshold'],
                                          ascending=[False, True, False]).iloc[0].to_dict()

def metrics(y, p, threshold):
    y, p = np.asarray(y), np.asarray(p)
    if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError('Invalid probabilities')
    pred = p >= threshold
    pos, neg = y == 1, y == 0
    tp, fp = int((pred & pos).sum()), int((pred & neg).sum())
    ap = float(average_precision_score(y, p))
    return dict(n=len(y), positives=int(pos.sum()), negatives=int(neg.sum()),
                prevalence=float(pos.mean()), ap=ap, ap_over_prevalence=ap/pos.mean(),
                roc_auc=float(roc_auc_score(y, p)), precision=tp/max(1, tp+fp),
                recall=tp/pos.sum(), fpr=fp/neg.sum(), alarms_per_1000=float(pred.mean()*1000))

def episode_blocks(frame, calendar, nominal=20):
    dates = pd.DatetimeIndex(sorted(frame.anchor_date.unique()))
    positions = calendar.get_indexer(dates)
    if len(dates) == 0 or (positions < 0).any():
        raise ValueError('Anchor dates absent from observed calendar')
    positive = frame[frame.label.eq(1)]
    spans = positive.groupby('target_episode').anchor_date.agg(['min', 'max'])
    starts = calendar.get_indexer(pd.DatetimeIndex(spans['min']))
    ends = calendar.get_indexer(pd.DatetimeIndex(spans['max']))
    start, last = int(positions.min()), int(positions.max())
    edges = [start]
    while start <= last:
        end = min(start + nominal, last + 1)
        while end <= last and ((starts < end) & (ends >= end)).any():
            end = int(ends[(starts < end) & (ends >= end)].max()) + 1
        edges.append(min(end, last + 1))
        start = end
    row_pos = calendar.get_indexer(pd.DatetimeIndex(frame.anchor_date))
    blocks = np.searchsorted(edges[1:], row_pos, side='right')
    if positive.assign(block=blocks[frame.label.to_numpy() == 1]).groupby('target_episode').block.nunique().gt(1).any():
        raise ValueError('Episode split between bootstrap blocks')
    return blocks

def prepare_ap(y, p):
    order = np.argsort(-np.asarray(p), kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(np.asarray(p)[order])), len(order)-1]
    return order, np.asarray(y)[order], ends

def weighted_ap(prepared, weights):
    order, y, ends = prepared
    w = np.asarray(weights)[order]
    tp, total = np.cumsum(w*y)[ends], np.cumsum(w)[ends]
    if tp[-1] <= 0:
        return np.nan
    precision = np.divide(tp, total, out=np.zeros_like(tp, dtype=float), where=total > 0)
    return float(np.sum(np.diff(np.r_[0., tp])*precision)/tp[-1])

def bootstrap(y, a, b, blocks, repeats=2000):
    aa, bb = prepare_ap(y, a), prepare_ap(y, b)
    for prepared, p in [(aa, a), (bb, b)]:
        np.testing.assert_allclose(weighted_ap(prepared, np.ones(len(y))), average_precision_score(y, p), atol=1e-12)
    n = int(blocks.max()) + 1
    rng = np.random.default_rng(2026)
    deltas = []
    for _ in range(repeats):
        w = np.bincount(rng.integers(0, n, n), minlength=n)[blocks]
        positive = np.dot(w, y)
        deltas.append(weighted_ap(aa, w)-weighted_ap(bb, w) if 0 < positive < w.sum() else np.nan)
    values = np.array(deltas)
    valid = np.isfinite(values)
    lo, hi = np.quantile(values[valid], [.025, .975]) if valid.any() else [np.nan, np.nan]
    return values, dict(delta_ap=float(average_precision_score(y, a)-average_precision_score(y, b)),
                        ci_low=float(lo), ci_high=float(hi), resamples=repeats,
                        invalid_resamples=int((~valid).sum()), n_blocks=n,
                        ci_stable=bool(valid.mean() >= .95))

def episode_table(frame, p, threshold, calendar):
    g = frame[frame.label.eq(1)].copy()
    g['probability'] = np.asarray(p)[frame.label.to_numpy() == 1]
    rows = []
    for episode, group in g.groupby('target_episode'):
        onset = pd.Timestamp(str(episode).split('_', 1)[1])
        warnings = group[group.probability >= threshold]
        first = warnings.anchor_date.min() if len(warnings) else pd.NaT
        if onset not in calendar:
            raise ValueError(f'Onset not in calendar: {onset}')
        rows.append(dict(episode=episode, onset=onset, detected=bool(len(warnings)), first_warning=first,
                         lead_sessions=int(calendar.get_loc(onset)-calendar.get_loc(first)) if len(warnings) else None))
    return pd.DataFrame(rows)
