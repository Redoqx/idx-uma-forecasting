"""Analisis ulang atas skor uji beku untuk revisi naskah (tanpa refit, tanpa data baru).

Menghasilkan: kebijakan alarm (statis, Top-5%, Top-9, rolling 20/60), kurva anggaran harian k,
uji berpasangan selisih episode, koreksi Holm, rekonsiliasi episode, dan Gambar 2-4.
"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import precision_recall_curve
warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parents[1]; U = HERE.parent
RUN = U/'hasil_eksperimen/penelitian_revisi_giga_v1'; HE = U/'hasil_eksperimen/baseline_heuristik_20261208'
PR = U/'hasil_eksperimen/analisis_prevalensi_20261208'; D = U/'baseline_p09/data_expanded/processed'
OUT = HERE/'hasil'; FIG = HERE/'figures'
OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
sys.path.insert(0, str(RUN)); sys.dont_write_bytecode = True
from statistik_uma_executed import episode_blocks, bootstrap
cal = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(D/'observed_sessions.csv').date))
SEL = json.loads((RUN/'selected_models_and_thresholds.json').read_text())['thresholds']
HL = json.loads((HE/'locked_before_test_h3.json').read_text())['locked']
THR = {f: SEL[f'h3_{f}']['threshold'] for f in ['LR', 'RF', 'XGBoost']}; THR['Heuristic'] = HL['Heuristic']['threshold']
S = ['RF', 'XGBoost', 'LR', 'Heuristic']

t = pd.read_csv(RUN/'test_predictions_h3.csv', parse_dates=['anchor_date'])
h = pd.read_csv(HE/'test_scores_h3.csv', parse_dates=['anchor_date'])
t = t.merge(h[['ticker', 'anchor_date', 'Heuristic', 'Heuristic_valsel']], on=['ticker', 'anchor_date'], validate='1:1')
t['target_episode'] = t.target_episode.fillna('')
v = pd.read_csv(RUN/'validation_predictions_h3.csv', parse_dates=['anchor_date'])
y = t.label.to_numpy() == 1
blocks = episode_blocks(t, cal, 20); nb = int(blocks.max()+1)
eps = sorted(set(t.target_episode[y]))
ep_block = pd.Series({e: blocks[(t.target_episode == e).to_numpy()][0] for e in eps})
month = t.anchor_date.dt.to_period('M')

def topk(s, k=None, q=None):
    d = t[['anchor_date', 'ticker']].assign(s=s).sort_values(['anchor_date', 's', 'ticker'], ascending=[True, False, True])
    r = d.groupby('anchor_date').cumcount().reindex(t.index)
    n = t.groupby('anchor_date').ticker.transform('size')
    lim = np.maximum(1, np.floor(q*n)) if q else k
    return (r < lim).to_numpy()

def rolling(f, w):
    hist = [g[f].to_numpy() for _, g in v.sort_values('anchor_date').groupby('anchor_date')]
    out = np.zeros(len(t), bool)
    for _, g in t.groupby('anchor_date'):
        q = np.quantile(np.concatenate(hist[-w:]), .95); out[g.index] = g[f].to_numpy() >= q; hist.append(g[f].to_numpy())
    return out

def row(a):
    det = set(t.target_episode[a & y]); f = pd.Series(a & ~y).groupby(month).sum()/pd.Series(~y).groupby(month).sum()
    return dict(alarms=int(a.sum()), precision=(a & y).sum()/a.sum(), recall=(a & y).sum()/y.sum(),
                fpr=(a & ~y).sum()/(~y).sum(), episodes=len(det), months_fpr_gt5=int((f > .05).sum())), det

pol, det = [], {}
for f in S:
    al = {'Static': t[f].to_numpy() >= THR[f], 'Top-5%': topk(t[f], q=.05), 'Top-9': topk(t[f], k=9)}
    if f != 'Heuristic': al.update({'Rolling-20': rolling(f, 20), 'Rolling-60': rolling(f, 60)})
    for p, a in al.items():
        r, det[f, p] = row(a); pol.append(dict(scorer=f, policy=p, **r))
pol = pd.DataFrame(pol); pol.to_csv(OUT/'kebijakan_alarm.csv', index=False)
quota = np.floor(.05*t.groupby('anchor_date').size())

curve = []
for k in range(1, 21):
    for f in S:
        a = topk(t[f], k=k); curve.append(dict(k=k, scorer=f, episodes=len(set(t.target_episode[a & y])),
                                              precision=(a & y).sum()/a.sum(), fpr=(a & ~y).sum()/(~y).sum()))
curve = pd.DataFrame(curve); curve.to_csv(OUT/'kurva_anggaran.csv', index=False)

def ediff(da, db):
    x = pd.Series([(e in da)-(e in db) for e in eps], index=eps)
    per = x.groupby(ep_block).sum().reindex(range(nb), fill_value=0).to_numpy()
    size = ep_block.value_counts().reindex(range(nb), fill_value=0).to_numpy()
    idx = np.random.default_rng(2026).integers(0, nb, (2000, nb)); r = per[idx].sum(1)/size[idx].sum(1)
    n1, n2 = int((x == 1).sum()), int((x == -1).sum())
    return dict(diff=int(x.sum()), diff_pp=100*x.mean(), ci_low_pp=100*np.quantile(r, .025), ci_high_pp=100*np.quantile(r, .975),
                only_a=n1, only_b=n2, mcnemar_p=binomtest(n1, n1+n2).pvalue)
ed = pd.DataFrame([dict(policy=p, a=a, b=b, **ediff(det[a, p], det[b, p]))
                   for p in ['Static', 'Top-5%'] for a, b in [('XGBoost', 'RF'), ('XGBoost', 'Heuristic'), ('RF', 'Heuristic'), ('XGBoost', 'LR')]])
ed.to_csv(OUT/'selisih_episode.csv', index=False)

c = pd.read_csv(HE/'paired_block_ci_vs_heuristic.csv'); c = c[(c.nominal_block_sessions == 20) & (c.horizon == 3)].copy()
pb = pd.read_csv(RUN/'paired_block_ci.csv'); pb = pb[(pb.horizon == 3) & (pb.nominal_block_sessions == 20)]
_, best = bootstrap(t.label.to_numpy(), t.RF.to_numpy(), pd.read_csv(D/'panel_with_splits.csv').pipe(
    lambda p: t[['ticker', 'anchor_date']].assign(anchor_date=t.anchor_date.dt.strftime('%Y-%m-%d')).merge(
        p[p.horizon == 3][['ticker', 'anchor_date', 'price_to_ma20']], on=['ticker', 'anchor_date'], how='left')).price_to_ma20.to_numpy(), blocks, 2000)
c['p'] = np.minimum(1, 2*np.maximum(np.minimum(c.share_replicates_le_0, 1-c.share_replicates_le_0), 1/2001))
c = c.sort_values('p'); m = len(c); c['holm'] = np.minimum(1, np.maximum.accumulate(c.p.to_numpy()*(m-np.arange(m))))
c[['model', 'versus', 'delta_ap', 'ci_low', 'ci_high', 'p', 'holm']].to_csv(OUT/'holm_h3.csv', index=False)

e = pd.read_csv(D/'uma_episodes.csv'); on = e[e.is_episode_onset]
rec = dict(announcements=len(e), merged=int((~e.is_episode_onset).sum()), onsets=len(on),
           onsets_before_2024=int((pd.to_datetime(on.uma_date) < '2024-01-01').sum()), episodes_in_panel=53+33+132,
           topk_quota=quota.value_counts().to_dict(), sessions=int(len(quota)), eligible_min=int(t.groupby('anchor_date').size().min()),
           eligible_max=int(t.groupby('anchor_date').size().max()), rf_minus_testbest=best)
json.dump(rec, open(OUT/'rekonsiliasi.json', 'w'), indent=1, default=str)

# ---------- Gambar ----------
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
                     'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 6.8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.0})
ST = {'RF': dict(color='#1b4f8a', ls='-'), 'XGBoost': dict(color='#c0392b', ls='--'), 'LR': dict(color='#5d6d7e', ls='-.'), 'Heuristic': dict(color='#7d3c98', ls=':')}
from sklearn.metrics import average_precision_score as AP
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.05), gridspec_kw=dict(width_ratios=[1, 1.05], wspace=.75))
for f in S:
    p, r, _ = precision_recall_curve(y, t[f]); ax[0].plot(r, p, label=f'{"Heuristic (dev.)" if f=="Heuristic" else f} (AP {AP(y, t[f]):.4f})', **ST[f])
ax[0].axhline(y.mean(), color='0.5', lw=.7, ls=(0, (1, 2)), label=f'Prevalence ({y.mean():.5f})')
ax[0].set(xlim=(0, 1), ylim=(0, .35), xlabel='Recall', ylabel='Precision'); ax[0].legend(frameon=False, loc='upper right')
ax[0].text(-.2, 1.02, '(a)', transform=ax[0].transAxes, fontweight='bold')
hv = pd.read_csv(HE/'paired_block_ci_vs_heuristic.csv').query('horizon==3 and nominal_block_sessions==20')
rows = [('XGBoost $-$ RF (primary)', pb.delta_ap.iloc[0], pb.ci_low.iloc[0], pb.ci_high.iloc[0]),
        ('RF $-$ heuristic (dev.)', *hv.query('model=="RF" and versus=="Heuristic"')[['delta_ap', 'ci_low', 'ci_high']].iloc[0]),
        ('RF $-$ heuristic (val.)', *hv.query('model=="RF" and versus=="Heuristic_valsel"')[['delta_ap', 'ci_low', 'ci_high']].iloc[0]),
        ('XGBoost $-$ heuristic (dev.)', *hv.query('model=="XGBoost" and versus=="Heuristic"')[['delta_ap', 'ci_low', 'ci_high']].iloc[0]),
        ('RF $-$ test-best feature\n(diagnostic)', best['delta_ap'], best['ci_low'], best['ci_high'])]
for i, (lab, d0, lo, hi) in enumerate(rows):
    yy = len(rows)-1-i; ax[1].plot([lo, hi], [yy, yy], color='k', lw=.9); ax[1].plot(d0, yy, 'o' if i == 0 else 's', ms=4, mfc='k' if i == 0 else 'w', mec='k')
ax[1].axvline(0, color='0.4', lw=.7, ls='--'); ax[1].set_yticks(range(len(rows))[::-1], [r[0] for r in rows]); ax[1].spines['left'].set_visible(False)
ax[1].tick_params(axis='y', length=0); ax[1].set_xlabel(r'Paired $\Delta$AP (95% interval)'); ax[1].text(-.62, 1.02, '(b)', transform=ax[1].transAxes, fontweight='bold')
fig.savefig(FIG/'fig_predictive.pdf', bbox_inches='tight'); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.9), gridspec_kw=dict(wspace=.55))
for f in S:
    g = curve[curve.scorer == f]; ax[0].plot(g.k, g.episodes, label=f, **ST[f]); ax[1].plot(g.k, 100*g.precision, **ST[f])
for a in ax: a.axvline(8, color='0.6', lw=.6, ls=(0, (1, 2))); a.set_xlabel('Daily alarm budget $k$'); a.set_xticks([1, 5, 10, 15, 20])
ax[0].set_ylabel('Episodes detected (/132)'); ax[1].set_ylabel('Precision (%)'); ax[0].legend(frameon=False, fontsize=6, loc='lower right', handlelength=2.2, borderaxespad=.2)
ax[1].text(8.4, 13.2, 'Top-5%', fontsize=6, color='0.35'); fig.savefig(FIG/'fig_budget.pdf', bbox_inches='tight'); plt.close(fig)

mo = pd.read_csv(PR/'bulanan_h3.csv'); mo = mo[mo.month >= '2025-07']
mf = {p: pd.Series(a & ~y).groupby(month).sum()/pd.Series(~y).groupby(month).sum() for p, a in
      [('Static', t.RF.to_numpy() >= THR['RF']), ('Top-5%', topk(t.RF, q=.05)), ('Rolling-20', rolling('RF', 20)), ('Rolling-60', rolling('RF', 60))]}
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 2.45), sharex=True, gridspec_kw=dict(height_ratios=[2.3, 1], hspace=.12))
x = np.arange(len(mo)); mk = {'Static': 'o', 'Top-5%': 's', 'Rolling-20': '^', 'Rolling-60': 'D'}
for p, s in mf.items(): a1.plot(x, 100*s.to_numpy(), marker=mk[p], ms=2.6, lw=.8, label=p, color={'Static': 'k'}.get(p, None))
a1.axhline(5, color='0.4', ls='--', lw=.7, label='5% FPR'); a1.set_ylabel('Monthly FPR (%)'); a1.legend(frameon=False, ncol=3, fontsize=6, loc='upper right')
a2.bar(x, mo.uma_exchange, color='0.6', width=.7); a2.set_ylabel('IDX UMA'); lab = pd.PeriodIndex(mo.month, freq='M')
a2.set_xticks(x[::3], [d.strftime('%b %y') for d in lab[::3]]); fig.savefig(FIG/'fig_monthly.pdf', bbox_inches='tight'); plt.close(fig)
print(pol.round(4).to_string(index=False)); print(ed.round(3).to_string(index=False)); print(c.round(4).to_string(index=False)); print(json.dumps(rec, default=str)[:600])
