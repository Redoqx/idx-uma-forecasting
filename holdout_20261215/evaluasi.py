"""Evaluasi model beku pada panel baru. Tanpa refit, tanpa mengubah ambang.

Pemakaian: python evaluasi.py <panel.csv> <kalender.csv> <folder_keluaran> [anchor_mulai] [anchor_akhir]
Semua titik akhir ditetapkan di PROTOKOL_HOLDOUT.md sebelum skor dihitung.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, joblib
from scipy.stats import binomtest
HERE = Path(__file__).resolve().parent
RUN = HERE.parent/'hasil_eksperimen/penelitian_revisi_giga_v1'
HEUR = HERE.parent/'hasil_eksperimen/baseline_heuristik_20261208'
sys.path.insert(0, str(RUN)); sys.dont_write_bytecode = True
from statistik_uma_executed import FEATURES, episode_blocks, bootstrap, episode_table
from sklearn.metrics import average_precision_score

FAMILIES = ['LR', 'RF', 'XGBoost']
BUDGETS = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10]
CONTRASTS = [('RF', 'Heuristic'), ('XGBoost', 'RF'), ('XGBoost', 'Heuristic'), ('LR', 'Heuristic')]
SELECTED = json.loads((RUN/'selected_models_and_thresholds.json').read_text())

def scores(test, h):
    out = {}
    for fam in FAMILIES:
        ms = [joblib.load(RUN/f'fits/h{h}_{fam}_final_seed{s}.joblib') for s in (42, 123, 2026)]
        out[fam] = np.mean([m.predict_proba(test[FEATURES])[:, 1] for m in ms], axis=0)
    lock = json.loads((HEUR/f'locked_before_test_h{h}.json').read_text())['locked']['Heuristic']
    out['Heuristic'] = lock['direction']*test[lock['feature']].to_numpy()
    thr = {fam: SELECTED['thresholds'][f'h{h}_{fam}']['threshold'] for fam in FAMILIES}
    thr['Heuristic'] = lock['threshold']
    return out, thr

def daily_top(test, s, q):
    """Alarm untuk floor(q*N_t) skor tertinggi per sesi (minimal 1); seri diurutkan menurut kode emiten."""
    d = test[['anchor_date', 'ticker']].assign(s=s)
    d = d.sort_values(['anchor_date', 's', 'ticker'], ascending=[True, False, True])
    rank = d.groupby('anchor_date').cumcount().reindex(test.index)
    n = test.groupby('anchor_date').ticker.transform('size')
    return (rank < np.maximum(1, np.floor(q*n))).to_numpy()

def alarm_row(test, alarm, ep_ids):
    y = test.label.to_numpy() == 1
    det = set(test.target_episode[alarm & y])
    return dict(alarms=int(alarm.sum()), precision=float((alarm & y).sum()/max(1, alarm.sum())),
                recall=float((alarm & y).sum()/y.sum()), fpr=float((alarm & ~y).sum()/(~y).sum()),
                episodes_detected=len(det), episodes=len(ep_ids)), det

def episode_diff(det_a, det_b, ep_block, nblocks, reps=2000):
    eps = ep_block.index
    x = pd.Series([(e in det_a)-(e in det_b) for e in eps], index=eps)
    per = x.groupby(ep_block).sum().reindex(range(nblocks), fill_value=0).to_numpy()
    size = ep_block.value_counts().reindex(range(nblocks), fill_value=0).to_numpy()
    rng = np.random.default_rng(2026); idx = rng.integers(0, nblocks, (reps, nblocks))
    tot = size[idx].sum(1); ok = tot > 0
    r = per[idx].sum(1)[ok]/tot[ok]
    n1, n2 = int((x == 1).sum()), int((x == -1).sum())
    return dict(diff_episodes=int(x.sum()), diff_share=float(x.mean()),
                ci_low=float(np.quantile(r, .025)), ci_high=float(np.quantile(r, .975)),
                discordant_a=n1, discordant_b=n2,
                mcnemar_p=float(binomtest(n1, n1+n2).pvalue) if n1+n2 else 1.0)

def main(panel_path, cal_path, out, start=None, end=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    cal = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(cal_path).date))
    panel = pd.read_csv(panel_path, parse_dates=['anchor_date'])
    panel['target_episode'] = panel.target_episode.fillna('')
    if start: panel = panel[panel.anchor_date >= start]
    if end: panel = panel[pd.to_datetime(panel.label_window_end) <= end]
    rows, contr, pol, epd = [], [], [], []
    for h in (3, 1, 5):
        test = panel[panel.horizon.eq(h)].sort_values(['ticker', 'anchor_date']).reset_index(drop=True)
        y = test.label.to_numpy()
        s, thr = scores(test, h)
        pd.DataFrame({'ticker': test.ticker, 'anchor_date': test.anchor_date, 'label': y,
                      'target_episode': test.target_episode, **s}).to_csv(out/f'scores_h{h}.csv', index=False)
        blocks = episode_blocks(test, cal, 20)
        pos_blocks = int(len(np.unique(blocks[y == 1])))
        ep_ids = sorted(set(test.target_episode[y == 1]))
        for name, p in s.items():
            alarm = p >= thr[name]
            r, det = alarm_row(test, alarm, ep_ids)
            et = episode_table(test, p, thr[name], cal)
            rows.append(dict(horizon=h, scorer=name, n=len(y), positives=int(y.sum()), prevalence=float(y.mean()),
                             ap=float(average_precision_score(y, p)), tickers=test.ticker.nunique(),
                             positive_blocks=pos_blocks, n_blocks=int(blocks.max()+1),
                             mean_lead=float(et.lead_sessions.mean()) if len(et) else np.nan, policy='static', **r))
        for a, b in CONTRASTS:
            for nominal in (20, 10, 40):
                _, info = bootstrap(y, s[a], s[b], episode_blocks(test, cal, nominal), 2000)
                contr.append(dict(horizon=h, a=a, b=b, nominal_block_sessions=nominal, **info))
        if h != 3: continue
        ep_block = pd.Series({e: blocks[(test.target_episode == e).to_numpy()][0] for e in ep_ids})
        dets = {}
        for q in BUDGETS:
            for name, p in s.items():
                r, det = alarm_row(test, daily_top(test, p, q), ep_ids); dets[q, name] = det
                pol.append(dict(horizon=h, budget=q, scorer=name, **r))
        for a, b in CONTRASTS:
            epd.append(dict(horizon=h, budget=0.05, a=a, b=b, **episode_diff(dets[.05, a], dets[.05, b], ep_block, int(blocks.max()+1))))
    pd.DataFrame(rows).to_csv(out/'metrik_statis.csv', index=False)
    c = pd.DataFrame(contr); c.to_csv(out/'kontras_ap.csv', index=False)
    pd.DataFrame(pol).to_csv(out/'kurva_anggaran.csv', index=False)
    pd.DataFrame(epd).to_csv(out/'selisih_episode.csv', index=False)
    m = pd.DataFrame(rows); print(m[m.horizon == 3][['scorer', 'n', 'positives', 'ap', 'precision', 'recall', 'fpr', 'episodes_detected', 'episodes', 'positive_blocks']].to_string(index=False))
    print(c[c.nominal_block_sessions == 20][['horizon', 'a', 'b', 'delta_ap', 'ci_low', 'ci_high']].round(5).to_string(index=False))

if __name__ == '__main__':
    main(*sys.argv[1:])
