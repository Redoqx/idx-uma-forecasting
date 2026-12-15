"""Baseline heuristik satu-fitur tanpa pelatihan untuk run beku penelitian_revisi_giga_v1.

Aturan (mengikuti protokol model sebisa mungkin):
  * Kandidat: 7 fitur x 2 arah (skor = +fitur atau -fitur), tanpa parameter terlatih.
  * Pemilihan utama: rata-rata AP pada dua lipatan development di 2024, sama dengan
    aturan pemilihan konfigurasi model (mean training-fold AP).
  * Sensitivitas: pemilihan menurut AP validasi (usulan reviewer kedua).
  * Ambang: threshold_at_fpr pada validasi dengan batas FPR 5%, dikunci sebelum skor uji dibaca.
  * Uji: metrik, episode, dan bootstrap blok kalender berpasangan (2.000 replikasi, seed 2026)
    memakai fungsi yang sama persis dengan run beku (statistik_uma_executed.py).
Catatan kejujuran: AP uji beberapa fitur tunggal sudah dilihat pada 8 Des 2026 saat memeriksa
klaim reviewer, sebelum aturan ini ditulis. Aturan pemilihan utama dipilih karena sama dengan
protokol model, dan hasil pemilihan alternatif dilaporkan berdampingan.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
RUN = HERE.parent/'penelitian_revisi_giga_v1'
sys.path.insert(0, str(RUN))
from statistik_uma_executed import (FEATURES, split_panel, threshold_at_fpr,
                                    episode_blocks, bootstrap, episode_table)

cfg = json.loads((RUN/'config_original.json').read_text())
base = RUN.parent.parent/'baseline_p09'/'data_expanded'/'processed'
import hashlib
audit = json.loads((RUN/'audit_before_training.json').read_text())
for fn, key in [('panel_with_splits.csv','panel_sha256'), ('observed_sessions.csv','calendar_sha256')]:
    if hashlib.sha256((base/fn).read_bytes()).hexdigest() != audit[key]:
        raise ValueError(f'Hash {fn} berbeda dari run beku')
panel = split_panel(pd.read_csv(base/'panel_with_splits.csv'), cfg['splits'])
calendar = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(base/'observed_sessions.csv')['date']))
panel = panel[panel.split.ne('outside') & ~panel.purged_at_split].reset_index(drop=True)

def metrics_raw(y, s, thr):
    y, s = np.asarray(y), np.asarray(s); pred = s >= thr
    pos, neg = y == 1, y == 0
    tp, fp = int((pred & pos).sum()), int((pred & neg).sum())
    ap = float(average_precision_score(y, s))
    return dict(n=len(y), positives=int(pos.sum()), prevalence=float(pos.mean()), ap=ap,
                ap_over_prevalence=ap/pos.mean(), roc_auc=float(roc_auc_score(y, s)),
                precision=tp/max(1, tp+fp), recall=tp/pos.sum(), fpr=fp/neg.sum(),
                alarms=int(pred.sum()), false_positives=fp, alarms_per_1000=float(pred.mean()*1000))

CANDS = [(f, d) for f in FEATURES for d in (1, -1)]
sel_rows, test_rows, ep_rows, ci_rows, locked = [], [], [], [], {}
for h in cfg['horizons']:
    data = panel[panel.horizon.eq(h)]
    train, val, test = [data[data.split.eq(s)].reset_index(drop=True) for s in ['train', 'validation', 'test']]
    devs = []
    for bounds in cfg['folds']:
        f = split_panel(train, {'train': bounds[:2], 'dev': bounds[2:]})
        devs.append(f[f.split.eq('dev') & ~f.purged_at_split].reset_index(drop=True))
    for feat, d in CANDS:
        dv = [average_precision_score(x.label, d*x[feat]) for x in devs]
        sel_rows.append(dict(horizon=h, feature=feat, direction=d, dev_ap_fold0=dv[0], dev_ap_fold1=dv[1],
                             dev_ap_mean=float(np.mean(dv)), validation_ap=average_precision_score(val.label, d*val[feat])))
    S = pd.DataFrame([r for r in sel_rows if r['horizon'] == h])
    rules = {'Heuristic': S.sort_values('dev_ap_mean', ascending=False).iloc[0],
             'Heuristic_valsel': S.sort_values('validation_ap', ascending=False).iloc[0]}
    # Kunci aturan dan ambang SEBELUM skor uji dihitung.
    lock = {}
    for name, r in rules.items():
        t = threshold_at_fpr(val.label.to_numpy(), (r.direction*val[r.feature]).to_numpy(), cfg['fpr_cap'])
        lock[name] = dict(feature=r.feature, direction=int(r.direction), dev_ap_mean=float(r.dev_ap_mean),
                          validation_ap=float(r.validation_ap), threshold=float(t['threshold']),
                          validation_recall=float(t['recall']), validation_fpr=float(t['fpr']))
    locked[str(h)] = lock
    (HERE/f'locked_before_test_h{h}.json').write_text(json.dumps(dict(locked=lock, test_used_for_selection=False), indent=2))
    # Skor uji
    pred = pd.read_csv(RUN/f'test_predictions_h{h}.csv', parse_dates=['anchor_date'])
    if not (pred.ticker.equals(test.ticker) and pred.anchor_date.equals(test.anchor_date) and pred.label.equals(test.label)):
        raise ValueError('Baris uji tidak sejajar dengan prediksi run beku')
    scores = {name: (lk['direction']*test[lk['feature']]).to_numpy() for name, lk in lock.items()}
    test[['ticker','anchor_date','label']].assign(**scores).to_csv(HERE/f'test_scores_h{h}.csv', index=False)
    for name, s in scores.items():
        m = metrics_raw(test.label, s, lock[name]['threshold'])
        test_rows.append(dict(horizon=h, family=name, feature=lock[name]['feature'], direction=lock[name]['direction'], **m))
        e = episode_table(test, s, lock[name]['threshold'], calendar)
        e.to_csv(HERE/f'episodes_h{h}_{name}.csv', index=False)
        ep_rows.append(dict(horizon=h, family=name, eligible_episodes=len(e), detected_episodes=int(e.detected.sum()),
                            episode_recall=float(e.detected.mean()), mean_lead_sessions=float(e.lead_sessions.mean()),
                            lead3=int((e.lead_sessions == h).sum()) if h > 1 else None))
    for model in ['RF', 'XGBoost', 'LR']:
        for name in scores:
            for nominal in cfg['block_lengths']:
                blocks = episode_blocks(test, calendar, nominal)
                vals, info = bootstrap(test.label.to_numpy(), pred[model].to_numpy(), scores[name], blocks, cfg['bootstrap_repeats'])
                ci_rows.append(dict(horizon=h, model=model, versus=name, nominal_block_sessions=nominal,
                                    share_replicates_le_0=float(np.mean(vals[np.isfinite(vals)] <= 0)), **info))
                if h == 3 and model == 'RF' and name == 'Heuristic' and nominal == 20:
                    pd.DataFrame({'delta_ap': vals}).to_csv(HERE/'bootstrap_h3_RF_vs_heuristic_block20.csv', index=False)

pd.DataFrame(sel_rows).to_csv(HERE/'selection_candidates.csv', index=False)
pd.DataFrame(test_rows).to_csv(HERE/'test_metrics_heuristic.csv', index=False)
pd.DataFrame(ep_rows).to_csv(HERE/'episode_metrics_heuristic.csv', index=False)
pd.DataFrame(ci_rows).to_csv(HERE/'paired_block_ci_vs_heuristic.csv', index=False)
print(json.dumps(locked, indent=1))
