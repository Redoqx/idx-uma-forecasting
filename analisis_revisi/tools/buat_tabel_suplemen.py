"""Membuat tabel LaTeX suplemen langsung dari berkas hasil (tanpa salin manual)."""
from pathlib import Path
import pandas as pd
H = Path(__file__).resolve().parents[1]; U = H.parent
RUN = U/'hasil_eksperimen/penelitian_revisi_giga_v1'; HE = U/'hasil_eksperimen/baseline_heuristik_20261208'
HA = U/'holdout_20261215/hasil/A'
f4 = lambda x: f'{x:.4f}'.replace('-', '$-$'); f2 = lambda x: f'{x:.2f}'
name = {'Heuristic': 'heuristic (dev.)', 'Heuristic_valsel': 'heuristic (val.)'}
def tab(cap, label, cols, rows, align):
    s = [r'\begin{table}[h]\centering\footnotesize', rf'\caption{{{cap}}}\label{{{label}}}', r'\setlength{\tabcolsep}{3pt}',
         rf'\begin{{tabular}}{{@{{}}{align}@{{}}}}\toprule', ' & '.join(cols)+r'\\\midrule']
    s += [' & '.join(map(str, r))+r'\\' for r in rows]
    return '\n'.join(s+[r'\bottomrule\end{tabular}\end{table}', ''])
out = []
p = pd.read_csv(H/'hasil/kebijakan_alarm.csv')
out.append(tab('All alarm policies on the test period ($h=3$; post hoc).', 'tab:s-policy',
    ['Scorer', 'Policy', 'FPR (\\%)', 'Prec. (\\%)', 'Rec. (\\%)', 'Alarms', 'Ep. (/132)', 'Months$>$5\\%'],
    [[r.scorer, r.policy.replace('%', '\\%'), f2(100*r.fpr), f2(100*r.precision), f2(100*r.recall), f'{r.alarms:,}', r.episodes, r.months_fpr_gt5] for r in p.itertuples()], 'llrrrrrr'))
c = pd.read_csv(HE/'paired_block_ci_vs_heuristic.csv'); c = c[c.nominal_block_sessions == 20]
x = pd.read_csv(RUN/'paired_block_ci.csv'); x = x[x.nominal_block_sessions == 20].assign(model='XGBoost', versus='RF')
hm = pd.read_csv(H/'hasil/holm_h3.csv')
rows = []
for r in pd.concat([x.rename(columns={'baseline': 'b'}), c]).sort_values(['horizon', 'model', 'versus']).itertuples():
    adj = hm[(hm.model == r.model) & (hm.versus == r.versus)].holm if r.horizon == 3 and r.versus != 'RF' else []
    rows.append([r.horizon, f'{r.model} $-$ {name.get(r.versus, r.versus)}', f4(r.delta_ap), f'[{f4(r.ci_low)}, {f4(r.ci_high)}]', f'{adj.iloc[0]:.3f}' if len(adj) else '--'])
out.append(tab('Paired AP contrasts on the test period (nominal 20-session blocks, 2,000 resamples). Holm adjustment covers the six heuristic contrasts at $h=3$.',
    'tab:s-contrasts', ['$h$', 'Contrast', '$\\Delta$AP', '95\\% interval', 'Holm $p$'], rows, 'clrrr'))
k = pd.read_csv(H/'hasil/kurva_anggaran.csv'); kp = k.pivot(index='k', columns='scorer', values='episodes'); pp = k.pivot(index='k', columns='scorer', values='precision')
out.append(tab('Episodes detected (/132) and precision (\\%) by daily alarm budget $k$ on the test period ($h=3$).', 'tab:s-budget',
    ['$k$', 'RF', 'XGBoost', 'LR', 'Heuristic', 'Prec. RF', 'Prec. XGB', 'Prec. heur.'],
    [[i, kp.RF[i], kp.XGBoost[i], kp.LR[i], kp.Heuristic[i], f2(100*pp.RF[i]), f2(100*pp.XGBoost[i]), f2(100*pp.Heuristic[i])] for i in kp.index], 'rrrrrrrr'))
e = pd.read_csv(H/'hasil/selisih_episode.csv')
out.append(tab('Paired episode-coverage differences on the test period ($h=3$). Interval: block bootstrap of the coverage difference (percentage points).', 'tab:s-episodes',
    ['Policy', 'Contrast', 'Diff.', 'Only A', 'Only B', '95\\% interval (pp)', 'McNemar $p$'],
    [[r.policy.replace('%', '\\%'), f'{r.a} $-$ {r.b.replace("Heuristic", "heuristic")}', r.diff, r.only_a, r.only_b, f'[{r.ci_low_pp:.1f}, {r.ci_high_pp:.1f}]', f'{r.mcnemar_p:.3f}'] for r in e.itertuples()], 'llrrrrr'))
m = pd.read_csv(HA/'metrik_statis.csv'); ca = pd.read_csv(HA/'kontras_ap.csv')
out.append(tab('Unscored equities: AP and static operating points by horizon.', 'tab:s-hold-static',
    ['$h$', 'Scorer', 'AP', 'Prec. (\\%)', 'Rec. (\\%)', 'FPR (\\%)', 'Episodes', 'Pos. blocks'],
    [[r.horizon, r.scorer, f4(r.ap), f2(100*r.precision), f2(100*r.recall), f2(100*r.fpr), f'{r.episodes_detected}/{r.episodes}', r.positive_blocks] for r in m.sort_values(['horizon', 'scorer']).itertuples()], 'clrrrrrr'))
out.append(tab('Unscored equities: paired AP contrasts at three nominal block lengths.', 'tab:s-hold-contrasts',
    ['$h$', 'Contrast', 'Blocks', '$\\Delta$AP', '95\\% interval'],
    [[r.horizon, f'{r.a} $-$ {r.b.replace("Heuristic", "heuristic")}', f'{r.nominal_block_sessions} ({r.n_blocks})', f4(r.delta_ap), f'[{f4(r.ci_low)}, {f4(r.ci_high)}]'] for r in ca.sort_values(['horizon', 'a', 'b', 'nominal_block_sessions']).itertuples()], 'clrrr'))
b = pd.read_csv(HA/'kurva_anggaran.csv'); bp = b.pivot(index='budget', columns='scorer', values='episodes_detected'); bq = b.pivot(index='budget', columns='scorer', values='precision')
out.append(tab('Unscored equities: episodes detected (/416) and precision (\\%) by daily budget (share of eligible equities).', 'tab:s-hold-budget',
    ['Budget', 'RF', 'XGBoost', 'LR', 'Heuristic', 'Prec. RF', 'Prec. XGB', 'Prec. heur.'],
    [[f'{100*i:.0f}\\%', bp.RF[i], bp.XGBoost[i], bp.LR[i], bp.Heuristic[i], f2(100*bq.RF[i]), f2(100*bq.XGBoost[i]), f2(100*bq.Heuristic[i])] for i in bp.index], 'rrrrrrrr'))
ea = pd.read_csv(HA/'selisih_episode.csv')
out.append(tab('Unscored equities: paired episode-coverage differences at the Top-5\\% budget ($h=3$).', 'tab:s-hold-episodes',
    ['Contrast', 'Diff.', 'Only A', 'Only B', 'McNemar $p$'],
    [[f'{r.a} $-$ {r.b.replace("Heuristic", "heuristic")}', r.diff_episodes, r.discordant_a, r.discordant_b, f'{r.mcnemar_p:.3f}'] for r in ea.itertuples()], 'lrrrr'))
(H/'supplement_tables.tex').write_text('\n'.join(out)); print('ok', len(out), 'tabel')
