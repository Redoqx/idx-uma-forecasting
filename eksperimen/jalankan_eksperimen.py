"""Auditable proposal/retrospective UMA HPO; run from any working directory.

Every fit is checkpointed. Resume reuses only the same code, configuration,
input hashes, versions and backend. Original P09 evidence is read-only.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import json
import os
import platform
import shutil
import sys
import traceback
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from statistik_uma import (FEATURES, split_panel, threshold_at_fpr, metrics,
                           episode_blocks, bootstrap, episode_table)

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
FAMILIES = ['LR', 'RF', 'XGBoost']

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)  # Explicit "inf"/"nan" instead of nonstandard JSON numbers.
    return value

def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(plain(data), indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)

def now():
    return datetime.now(timezone.utc).isoformat()

def spaces(count):
    grids = {
        'LR': dict(C=np.logspace(-3, 3, 60).tolist(), class_weight=[None, 'balanced']),
        'RF': dict(n_estimators=[200, 400, 600], max_depth=[None, 4, 8, 12],
                   min_samples_leaf=[1, 5, 20], max_features=['sqrt', .5, 1.0]),
        'XGBoost': dict(n_estimators=[100, 300, 600], max_depth=[2, 3, 5],
                        learning_rate=[.01, .05, .1], subsample=[.6, .8, 1.],
                        colsample_bytree=[.6, .8, 1.], reg_lambda=[1, 5, 10])}
    return plain({family: list(ParameterSampler(grid, n_iter=count, random_state=42))
                  for family, grid in grids.items()})

def model_factory(family, hp, seed, config):
    if family == 'LR':
        return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                             LogisticRegression(**hp, max_iter=4000, random_state=seed))
    if family == 'RF':
        return RandomForestClassifier(**hp, random_state=seed, n_jobs=config['n_jobs'])
    if family == 'XGBoost':
        return XGBClassifier(**hp, random_state=seed, n_jobs=config['n_jobs'],
                             device=config['xgb_device'], tree_method='hist', eval_metric='logloss')
    raise ValueError(family)

def load_config(path, smoke=False, integration=False):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text(encoding='utf-8'))
    for key in ['panel', 'calendar', 'audit_evidence']:
        if key in cfg:
            cfg[key] = str((path.parent/cfg[key]).resolve())
    if smoke:
        cfg.update(name=cfg['name']+'_SMOKE', configurations_per_family=1,
                   horizons=[3], seeds=[42], bootstrap_repeats=100,
                   block_lengths=[20], smoke_only=True, n_jobs=2)
    if integration:
        cfg.update(name=cfg['name']+'_INTEGRATION_CHECK', configurations_per_family=1,
                   horizons=[3], seeds=[42], bootstrap_repeats=100,
                   integration_check_only=True, n_jobs=2)
    return cfg

def audit(config):
    report = dict(created_utc=now(), mode=config['mode'], can_run=False,
                  confirmatory_eligible=False, blockers=[], limitations=config.get('limitations', []))
    snapshot=RESEARCH/'pilot/proposal_audit_20261023/summary.json'
    if snapshot.exists():
        historical=json.loads(snapshot.read_text(encoding='utf-8'))
        report['existing_archive_evidence']={key:historical.get(key) for key in ['deduplicated_count','observed_min','observed_max','period_counts']}
        report['existing_archive_evidence']['note']='Snapshot coverage is not proof that earlier dates had no UMA.'
    panel_path, calendar_path = Path(config['panel']), Path(config['calendar'])
    for path in [panel_path, calendar_path]:
        if not path.is_file():
            report['blockers'].append('Missing input: '+str(path))
    if report['blockers']:
        return report, None, None
    try:
        panel = split_panel(pd.read_csv(panel_path), config['splits'])
        calendar = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(calendar_path)['date']))
        if not calendar.is_monotonic_increasing or not calendar.is_unique:
            raise ValueError('Calendar must be ordered and unique')
        for col in ['anchor_date', 'label_window_start', 'label_window_end']:
            if not panel[col].isin(calendar).all():
                raise ValueError(f'{col} not in calendar')
        positions = {col: calendar.get_indexer(pd.DatetimeIndex(panel[col]))
                     for col in ['anchor_date', 'label_window_start', 'label_window_end']}
        if not ((positions['label_window_start'] == positions['anchor_date']+1) &
                (positions['label_window_end']-positions['anchor_date'] == panel.horizon.to_numpy())).all():
            raise ValueError('Label windows do not match declared session horizons')
        active = panel[panel.split.ne('outside') & ~panel.purged_at_split]
        counts = []
        for h in config['horizons']:
            data = active[active.horizon.eq(h)]
            for name in config['splits']:
                frame = data[data.split.eq(name)]
                counts.append(dict(horizon=h, split=name, n=len(frame), positives=int(frame.label.sum()),
                                   episodes=int(frame.loc[frame.label.eq(1), 'target_episode'].nunique())))
                if frame.label.nunique() != 2:
                    report['blockers'].append(f'H={h} {name} lacks both classes')
            for i, bounds in enumerate(config['folds']):
                if pd.Timestamp(bounds[-1]) > pd.Timestamp(config['splits']['train'][1]):
                    raise ValueError('Development fold extends past training period')
                fold = split_panel(data[data.split.eq('train')], {'train': bounds[:2], 'dev': bounds[2:]})
                for side in ['train', 'dev']:
                    frame = fold[fold.split.eq(side) & ~fold.purged_at_split]
                    if frame.label.nunique() != 2:
                        report['blockers'].append(f'H={h} fold={i} {side} lacks both classes')
        report['counts'] = counts
        report['panel_sha256'], report['calendar_sha256'] = sha(panel_path), sha(calendar_path)
        if config['mode'] == 'proposal':
            evidence_path = Path(config['audit_evidence'])
            if not evidence_path.exists():
                report['blockers'].append('Missing evidence-backed historical data audit')
            else:
                evidence = json.loads(evidence_path.read_text(encoding='utf-8'))
                report['evidence_sha256'] = sha(evidence_path)
                for check in ['complete_label_history', 'historical_universe', 'publication_timing',
                              'official_calendar', 'corporate_actions', 'point_in_time_prices', 'usage_terms']:
                    item = evidence.get(check, {})
                    proof = (evidence_path.parent/item.get('evidence_file', '')).resolve()
                    if item.get('pass') is not True or not proof.is_file() or not item.get('explanation'):
                        report['blockers'].append('Unaudited proposal requirement: '+check)
                if evidence.get('panel_sha256') != report['panel_sha256'] or evidence.get('calendar_sha256') != report['calendar_sha256']:
                    report['blockers'].append('Audit evidence does not match input hashes')
        report['can_run'] = not report['blockers']
        report['confirmatory_eligible'] = bool(report['can_run'] and config['mode'] == 'proposal'
                                               and not config.get('test_previously_exposed', True)
                                               and not config.get('smoke_only', False)
                                               and not config.get('integration_check_only', False))
        return report, panel, calendar
    except (ValueError, KeyError, AssertionError) as exc:
        report['blockers'].append(f'{type(exc).__name__}: {exc}')
        return report, None, None

@contextlib.contextmanager
def run_lock(out):
    handle = (out/'run.lock').open('a+b')
    handle.write(b'0'); handle.flush(); handle.seek(0)
    try:
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise RuntimeError('Another process is using this run folder')
    try:
        yield
    finally:
        handle.close()  # OS releases the lock, including after process termination.

def fit_cached(out, key, family, hp, seed, config, train, targets, features=FEATURES, labels=None):
    cache = out/'fits'/key
    metadata, checkpoint = cache.with_suffix('.json'), cache.with_suffix('.joblib')
    if metadata.exists() and checkpoint.exists():
        info = json.loads(metadata.read_text(encoding='utf-8'))
        if info.get('model_sha256') == sha(checkpoint):
            model = joblib.load(checkpoint)
            return model, info
        raise ValueError('Checkpoint hash mismatch: '+key)
    model = model_factory(family, hp, seed, config)
    start = perf_counter()
    try:
        model.fit(train[features], train.label if labels is None else labels)
        info = dict(key=key, family=family, seed=seed, hp=hp, features=features,
                    training_seconds=perf_counter()-start, n_train=len(train), created_utc=now(),
                    rss_after_fit_mib=psutil.Process().memory_info().rss/2**20,
                    backend='cpu', status='COMPLETE')
        if family == 'XGBoost':
            info['backend'] = json.loads(model.get_booster().save_config())['learner']['generic_param']['device']
            if config['xgb_device'].startswith('cuda') and not info['backend'].startswith('cuda'):
                raise RuntimeError('GPU requested but fit ran on CPU; choose CPU explicitly in a separate config/run')
        cache.parent.mkdir(parents=True, exist_ok=True)
        temp = checkpoint.with_suffix('.joblib.tmp')
        joblib.dump(model, temp); os.replace(temp, checkpoint)
        for target in targets:
            p1 = model.predict_proba(target[features].iloc[:64])[:, 1]
            p2 = joblib.load(checkpoint).predict_proba(target[features].iloc[:64])[:, 1]
            np.testing.assert_allclose(p1, p2, atol=1e-12)
        info['model_sha256'] = sha(checkpoint)
        info['reload_verified'] = True
        dump(metadata, info)
        print(f'FIT {key} {info["training_seconds"]:.1f}s', flush=True)
        return model, info
    except Exception as exc:
        dump(cache.with_suffix('.failed.json'), dict(key=key, status='FAILED', error=repr(exc), traceback=traceback.format_exc()))
        raise

def development_checks(out, cfg, family, hp, horizon, folds):
    rows = []
    for i, (train, dev) in enumerate(folds):
        # Fixed selected configuration, development-only sensitivity (not a new model-selection claim).
        features = FEATURES[:5]
        model, info = fit_cached(out, f'h{horizon}_{family}_ablation_fold{i}', family, hp, cfg['seeds'][0], cfg, train, [dev], features)
        rows.append(dict(horizon=horizon, family=family, fold=i, check='remove_abnormal_return_and_ma20',
                         development_ap=average_precision_score(dev.label, model.predict_proba(dev[features])[:, 1]),
                         training_seconds=info['training_seconds']))
        ordered = train.sort_values(['anchor_date', 'ticker'])
        dates = pd.DatetimeIndex(sorted(ordered.anchor_date.unique()))
        blocks = dates.get_indexer(ordered.anchor_date)//20
        vectors = [ordered.label.to_numpy()[blocks == k] for k in np.unique(blocks)]
        rng = np.random.default_rng(2026+i)
        labels = np.concatenate([vectors[k] for k in rng.permutation(len(vectors))])
        model, info = fit_cached(out, f'h{horizon}_{family}_labelcontrol_fold{i}', family, hp, cfg['seeds'][0], cfg,
                                 ordered, [dev], labels=labels)
        rows.append(dict(horizon=horizon, family=family, fold=i, check='training_label_20session_block_permutation',
                         development_ap=average_precision_score(dev.label, model.predict_proba(dev[FEATURES])[:, 1]),
                         training_seconds=info['training_seconds']))
    return rows

def run(cfg, config_path, out, resume):
    report, panel, calendar = audit(cfg)
    if not report['can_run']:
        target = RESEARCH/'hasil_audit_kesiapan'/f'{cfg["name"]}.json'
        dump(target, report)
        raise RuntimeError(f'Data gate failed; see {target}. '+ '; '.join(report['blockers']))
    versions = {name: version(name) for name in ['numpy', 'pandas', 'scikit-learn', 'xgboost', 'scipy', 'joblib']}
    from sensitivitas_episode import source_files
    fingerprint = dict(config=cfg, panel_sha256=report['panel_sha256'], calendar_sha256=report['calendar_sha256'],
                       implementation_sha256=sha(__file__), statistics_sha256=sha(HERE/'statistik_uma.py'), versions=versions,
                       evidence_sha256=report.get('evidence_sha256'),
                       episode_sensitivity_sha256=sha(HERE/'sensitivitas_episode.py'),
                       sensitivity_inputs={p.name: sha(p) for p in source_files()} if cfg['mode']=='retrospective' and not cfg.get('smoke_only') else {})
    out.mkdir(parents=True, exist_ok=True)
    with run_lock(out):
        frozen = out/'frozen_before_training.json'
        if frozen.exists():
            prior = json.loads(frozen.read_text(encoding='utf-8'))
            if not resume or prior['fingerprint'] != fingerprint:
                raise ValueError('Resume requires identical code/config/data/versions; use a fresh run folder')
            candidates = prior['search_spaces']
        else:
            if resume:
                raise ValueError('Cannot resume: no frozen run found')
            candidates = spaces(cfg['configurations_per_family'])
            dump(frozen, dict(created_utc=now(), fingerprint=fingerprint, search_spaces=candidates,
                              selection='mean training-fold AP of seed-ensemble; baseline tie chooses LR',
                              early_stopping=False, controls='development only, selected hp fixed; 5-feature ablation and label block permutation'))
            shutil.copy2(__file__, out/'jalankan_eksperimen_executed.py')
            shutil.copy2(HERE/'statistik_uma.py', out/'statistik_uma_executed.py')
            shutil.copy2(HERE/'sensitivitas_episode.py', out/'sensitivitas_episode_executed.py')
            shutil.copy2(config_path, out/'config_original.json')
        dump(out/'audit_before_training.json', report)
        dump(out/'status.json', dict(status='RUNNING', updated_utc=now(), smoke_only=cfg.get('smoke_only', False)))
        try:
            _execute(cfg, out, panel, calendar, candidates, report)
        except BaseException as exc:
            dump(out/'status.json', dict(status='INTERRUPTED_OR_FAILED', updated_utc=now(), error=repr(exc),
                                        resume='Use the same command with --resume; completed fits are preserved.'))
            raise
    return out

def _execute(cfg, out, panel, calendar, candidates, audit_report):
    panel[['ticker','anchor_date','horizon','label','label_window_end','split','purged_at_split']].to_csv(out/'split_ids_and_purge.csv',index=False)
    panel = panel[panel.split.ne('outside') & ~panel.purged_at_split].reset_index(drop=True)
    cv_rows, fit_rows, selections, thresholds = [], [], {}, {}
    test_rows, episode_rows, control_rows, ci_rows, temporal_rows = [], [], [], [], []
    for h in cfg['horizons']:
        data = panel[panel.horizon.eq(h)].copy()
        train, val, test = [data[data.split.eq(s)].reset_index(drop=True) for s in ['train', 'validation', 'test']]
        folds = []
        for fold_id,bounds in enumerate(cfg['folds']):
            f = split_panel(train, {'train': bounds[:2], 'dev': bounds[2:]})
            f[['ticker','anchor_date','horizon','label','label_window_end','split','purged_at_split']].to_csv(out/f'fold_ids_h{h}_fold{fold_id}.csv',index=False)
            folds.append(tuple(f[f.split.eq(s) & ~f.purged_at_split].reset_index(drop=True) for s in ['train', 'dev']))
        probs_val, probs_test, individual_test, family_configs = {}, {}, {}, {}
        family_scores = {}
        for family in FAMILIES:
            scores = []
            for trial, hp in enumerate(candidates[family]):
                fold_scores = []
                for fold_id, (tr, dev) in enumerate(folds):
                    seed_probs = []
                    for seed in cfg['seeds']:
                        key = f'h{h}_{family}_trial{trial:02d}_fold{fold_id}_seed{seed}'
                        model, info = fit_cached(out, key, family, hp, seed, cfg, tr, [dev])
                        p = model.predict_proba(dev[FEATURES])[:, 1]
                        seed_probs.append(p); fit_rows.append(info)
                        cv_rows.append(dict(horizon=h, family=family, trial=trial, fold=fold_id, seed=str(seed),
                                            development_ap=average_precision_score(dev.label, p), seconds=info['training_seconds']))
                    ap = average_precision_score(dev.label, np.mean(seed_probs, axis=0))
                    fold_scores.append(ap)
                    cv_rows.append(dict(horizon=h, family=family, trial=trial, fold=fold_id, seed='ensemble', development_ap=ap))
                scores.append(float(np.mean(fold_scores)))
                pd.DataFrame(cv_rows).to_csv(out/'cross_validation_trials.csv', index=False)
                print(f'TRIAL H={h} {family} {trial+1}/{len(candidates[family])} AP={scores[-1]:.6f}', flush=True)
            selected = int(np.argmax(scores))
            family_configs[family] = candidates[family][selected]
            family_scores[family] = scores[selected]
            vpred, tpred = [], []
            for seed in cfg['seeds']:
                key = f'h{h}_{family}_final_seed{seed}'
                model, info = fit_cached(out, key, family, family_configs[family], seed, cfg, train, [val])
                fit_rows.append(info)
                vpred.append(model.predict_proba(val[FEATURES])[:, 1])
                # Inference on test is intentionally deferred until thresholds/selections are frozen.
                tpred.append((model, seed))
            probs_val[family] = np.mean(vpred, axis=0)
            thresholds[f'h{h}_{family}'] = threshold_at_fpr(val.label, probs_val[family], cfg['fpr_cap'])
            probs_test[family] = tpred
        baseline = 'LR' if family_scores['LR'] >= family_scores['RF'] else 'RF'
        selections[str(h)] = dict(baseline=baseline, configurations=family_configs, development_scores=family_scores)
        precision_checks=[]
        # This development diagnostic is saved before any final-test inference.
        for i, (tr, dev) in enumerate(folds):
            predictions = {}
            for family in ['XGBoost', baseline]:
                selected_hp = family_configs[family]
                fitted = []
                for seed in cfg['seeds']:
                    trial = candidates[family].index(selected_hp)
                    model, _ = fit_cached(out, f'h{h}_{family}_trial{trial:02d}_fold{i}_seed{seed}', family, selected_hp, seed, cfg, tr, [dev])
                    fitted.append(model.predict_proba(dev[FEATURES])[:, 1])
                predictions[family] = np.mean(fitted, axis=0)
            _, precision = bootstrap(dev.label.to_numpy(), predictions['XGBoost'], predictions[baseline],
                                     episode_blocks(dev, calendar, 20), cfg['bootstrap_repeats'])
            precision_check=dict(**precision,created_utc=now(),
                width=precision['ci_high']-precision['ci_low'], target=cfg['precision_ci_total_width_target'],
                meets_target=bool(precision['ci_high']-precision['ci_low'] <= cfg['precision_ci_total_width_target']),
                scope='post-selection development diagnostic; not a power guarantee')
            dump(out/f'development_precision_h{h}_fold{i}.json',precision_check)
            precision_checks.append(precision_check)
        dump(out/f'locked_before_test_h{h}.json', dict(created_utc=now(), selection=selections[str(h)],
             thresholds={f: thresholds[f'h{h}_{f}'] for f in FAMILIES}, test_used_for_selection=False,
             development_precision=precision_checks,
             confirmatory_eligible=audit_report['confirmatory_eligible'], test_previously_exposed=cfg.get('test_previously_exposed', True)))
        val_out = val[['ticker', 'anchor_date', 'label', 'target_episode']].copy()
        for family in FAMILIES:
            val_out[family] = probs_val[family]
        val_out.to_csv(out/f'validation_predictions_h{h}.csv', index=False)
        for family in FAMILIES:
            seed_predictions = []
            for model, seed in probs_test[family]:
                p = model.predict_proba(test[FEATURES])[:, 1]
                seed_predictions.append(p); individual_test[f'{family}_seed{seed}'] = p
                test_rows.append(dict(horizon=h, family=family, seed=str(seed),
                    **metrics(test.label, p, thresholds[f'h{h}_{family}']['threshold'])))
            probs_test[family] = np.mean(seed_predictions, axis=0)
        probs_test['Dummy'] = np.full(len(test), train.label.mean())
        thresholds[f'h{h}_Dummy'] = threshold_at_fpr(val.label, np.full(len(val), train.label.mean()), cfg['fpr_cap'])
        pred = test[['ticker', 'anchor_date', 'label', 'target_episode']].copy()
        for col, p in individual_test.items():
            pred[col] = p
        blocks20 = episode_blocks(test, calendar, 20)
        eligible = int(test.loc[test.label.eq(1), 'target_episode'].nunique())
        positive_blocks = int(np.unique(blocks20[test.label.to_numpy() == 1]).size)
        sample_gate = eligible >= cfg['minimum_test_episodes'] and positive_blocks >= cfg['minimum_positive_blocks']
        for family, p in probs_test.items():
            pred[family] = p
            threshold = thresholds[f'h{h}_{family}']['threshold']
            test_rows.append(dict(horizon=h, family=family, seed='ensemble', **metrics(test.label, p, threshold)))
            episodes = episode_table(test, p, threshold, calendar)
            episodes.to_csv(out/f'episodes_h{h}_{family}.csv', index=False)
            episode_rows.append(dict(horizon=h, family=family, eligible_episodes=len(episodes),
                                     detected_episodes=int(episodes.detected.sum()), episode_recall=episodes.detected.mean(),
                                     mean_lead_sessions=episodes.lead_sessions.mean()))
            for year, g in test.groupby(test.anchor_date.dt.year):
                idx = g.index.to_numpy()
                if g.label.nunique() == 2:
                    temporal_rows.append(dict(horizon=h, family=family, year=int(year), **metrics(g.label, p[idx], threshold)))
        pred.to_csv(out/f'test_predictions_h{h}.csv', index=False)
        test[['ticker', 'anchor_date', 'label', 'target_episode']].assign(block=blocks20).to_csv(out/f'block_assignments_h{h}.csv', index=False)
        for nominal in cfg['block_lengths']:
            blocks = episode_blocks(test, calendar, nominal)
            delta, info = bootstrap(test.label.to_numpy(), probs_test['XGBoost'], probs_test[baseline], blocks, cfg['bootstrap_repeats'])
            pd.DataFrame({'delta_ap': delta}).to_csv(out/f'bootstrap_h{h}_block{nominal}.csv', index=False)
            criteria = metrics(test.label, probs_test['XGBoost'], thresholds[f'h{h}_XGBoost']['threshold'])
            numeric = bool(info['delta_ap'] >= cfg['minimum_delta_ap'] and info['ci_low'] > 0 and
                           criteria['ap'] > criteria['prevalence'] and criteria['recall'] > 0 and criteria['fpr'] <= cfg['fpr_cap'])
            ci_rows.append(dict(horizon=h, baseline=baseline, nominal_block_sessions=nominal, **info,
                                eligible_episodes=eligible, positive_blocks=positive_blocks, sample_gate=sample_gate,
                                numeric_h1_criteria_pass=numeric, confirmatory_eligible=audit_report['confirmatory_eligible'],
                                h1_supported=bool(h == cfg['primary_horizon'] and nominal == 20 and numeric and sample_gate
                                                  and info['ci_stable'] and audit_report['confirmatory_eligible'])))
        if not cfg.get('smoke_only'):
            for family in FAMILIES:
                control_rows.extend(development_checks(out, cfg, family, family_configs[family], h, folds))
        pd.DataFrame(test_rows).to_csv(out/'test_metrics.csv', index=False)
        pd.DataFrame(episode_rows).to_csv(out/'episode_metrics.csv', index=False)
        pd.DataFrame(ci_rows).to_csv(out/'paired_block_ci.csv', index=False)
        pd.DataFrame(temporal_rows).to_csv(out/'temporal_stability.csv', index=False)
        pd.DataFrame(control_rows).to_csv(out/'development_controls.csv', index=False)
        pd.DataFrame(fit_rows).to_csv(out/'fit_costs.csv', index=False)
        dump(out/'selected_models_and_thresholds.json', dict(selections=selections, thresholds=thresholds))
    if cfg['mode']=='retrospective' and not cfg.get('smoke_only'):
        from sensitivitas_episode import run as sensitivity_run
        sensitivity_run(out,cfg,selections,fit_cached,dump)
    all_fit_metadata=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((out/'fits').glob('*.json')) if not p.name.endswith('.failed.json')]
    pd.DataFrame(all_fit_metadata).to_csv(out/'all_fit_costs_including_controls.csv',index=False)
    status = ('SMOKE_ONLY' if cfg.get('smoke_only') else 'INTEGRATION_CHECK_ONLY' if cfg.get('integration_check_only')
              else 'COMPLETE_CONFIRMATORY_PROTOCOL' if audit_report['confirmatory_eligible'] else 'COMPLETE_EXPLORATORY')
    summary = dict(status=status, finished_utc=now(), primary_horizon=cfg['primary_horizon'],
                   completed_cv_fits=sum(r['key'].find('_trial') >= 0 for r in fit_rows),
                   confirmatory_eligible=audit_report['confirmatory_eligible'], limitations=cfg.get('limitations', []),
                   primary_comparison=[r for r in ci_rows if r['horizon'] == cfg['primary_horizon'] and r['nominal_block_sessions'] == 20],
                   memory_measurement='RSS sampled after each fit; not peak RAM during fit; no peak GPU claim')
    dump(out/'summary.json', summary)
    make_report(out)
    dump(out/'status.json', dict(status=status, updated_utc=now()))
    dump(out/'artifact_manifest.json', [{'path': p.relative_to(out).as_posix(), 'sha256': sha(p), 'bytes': p.stat().st_size}
                                       for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ['run.lock', 'artifact_manifest.json']])
    print(json.dumps(summary, indent=2), flush=True)

def make_report(out):
    summary = json.loads((out/'summary.json').read_text(encoding='utf-8'))
    metrics_frame = pd.read_csv(out/'test_metrics.csv')
    primary = metrics_frame[metrics_frame.seed.eq('ensemble') & metrics_frame.horizon.eq(summary['primary_horizon'])]
    lines = ['# Hasil eksperimen lanjutan UMA', '', f'Status: **{summary["status"]}**.', '',
             'Angka di bawah dihitung dari artefak run ini. SMOKE_ONLY dan INTEGRATION_CHECK_ONLY hanya memeriksa implementasi dengan anggaran dikurangi.', '',
             '| Model | AP | Prevalensi | Precision | Recall | FPR | Alarm/1.000 |', '|---|---:|---:|---:|---:|---:|---:|']
    for r in primary.itertuples():
        lines.append(f'| {r.family} | {r.ap:.6f} | {r.prevalence:.6f} | {r.precision:.4f} | {r.recall:.4f} | {r.fpr:.4f} | {r.alarms_per_1000:.2f} |')
    for comparison in summary['primary_comparison']:
        lines += ['', f"XGBoost − {comparison['baseline']}: ΔAP {comparison['delta_ap']:.6f}; CI 95% [{comparison['ci_low']:.6f}, {comparison['ci_high']:.6f}].",
                  f"Episode layak {comparison['eligible_episodes']}; blok berisi positif {comparison['positive_blocks']}; resampel tidak valid {comparison['invalid_resamples']}.",
                  f"Kriteria numerik H1 terpenuhi: {comparison['numeric_h1_criteria_pass']}. Kelayakan konfirmatori: {comparison['confirmatory_eligible']}. H1 didukung: {comparison['h1_supported']}."]
    lines += ['', 'Hasil test P09 sudah pernah dilihat. Pengembangan berikutnya pada periode itu bersifat eksploratif, walaupun model dan threshold run ini dikunci sebelum inferensi ulang.', '',
              '## Batas dan bukti', ''] + ['- '+x for x in summary['limitations']]
    lines += ['', 'Lihat cross_validation_trials.csv, fit_costs.csv, selected_models_and_thresholds.json, paired_block_ci.csv, episode_metrics.csv, temporal_stability.csv, development_controls.csv, serta development_precision_*.json.',
              'Sensitivitas gap episode 10/40 sesi dijalankan pada development untuk konfigurasi retrospektif penuh. Konfigurasi proposal eksternal memerlukan sumber bar/arsip setara untuk sensitivitas gap. Rekonstruksi sumber historis tetap memerlukan bukti. Kontrol fitur memakai konfigurasi terpilih yang tetap; bukan pencarian ulang setara pada ruang fitur berbeda.',
              'CI pengembangan setelah pemilihan konfigurasi adalah diagnostik. RSS sesudah fit bukan pengukuran peak RAM selama fit.']
    (out/'analisis_hasil.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, column in zip(axes, ['ap', 'fpr']):
        ax.bar(primary.family, primary[column]); ax.set_ylabel(column.upper()); ax.set_title(f'UMA h={summary["primary_horizon"]} — {summary["status"]}')
    axes[1].axhline(.05, color='red', linestyle='--', label='5%'); axes[1].legend()
    fig.tight_layout(); fig.savefig(out/'hasil_horizon_utama.png', dpi=160); plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['audit', 'run', 'report'])
    parser.add_argument('--config', type=Path, default=HERE/'config_penelitian_revisi.json')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--integration-check', action='store_true', help='Reduced budget including all development controls/sensitivities; not a full research result')
    args = parser.parse_args()
    if args.command == 'report':
        if args.out is None:
            parser.error('report requires --out')
        make_report(args.out.resolve()); return
    if args.smoke and args.integration_check:
        parser.error('Choose either --smoke or --integration-check')
    cfg = load_config(args.config, args.smoke, args.integration_check)
    if args.command == 'audit':
        report, _, _ = audit(cfg)
        target = RESEARCH/'hasil_audit_kesiapan'/f'{cfg["name"]}.json'
        dump(target, report); print(json.dumps(report, indent=2))
        return 0 if report['can_run'] else 2
    out = args.out or RESEARCH/'hasil_eksperimen'/f'{cfg["name"]}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}'
    run(cfg, args.config.resolve(), out.resolve(), args.resume)
    return 0

if __name__ == '__main__':
    sys.exit(main())
