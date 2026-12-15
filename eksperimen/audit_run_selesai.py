"""Read-only audit of completed Giga run. Reports are written outside run evidence."""
from pathlib import Path
import hashlib,json,importlib.util,gc
import numpy as np
import pandas as pd
import joblib
from importlib.metadata import version
from sklearn.metrics import average_precision_score,roc_auc_score,confusion_matrix

R=Path(__file__).resolve().parents[1]
RUN=R/'hasil_eksperimen/penelitian_revisi_giga_v1'
OUT=R/'docs/audit_hasil_giga_20261108'
OUT.mkdir(exist_ok=True)
report={'run':str(RUN),'checks':{},'errors':[]}
report['model_reload_limitations']=[]
report['audit_environment']={p:version(p) for p in ['numpy','pandas','scikit-learn','xgboost','joblib']}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def read(name):return json.loads((RUN/name).read_text(encoding='utf-8'))
def eq(a,b):np.testing.assert_allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),rtol=1e-7,atol=1e-10)

def audit():
    manifest=read('artifact_manifest.json'); bad=[]
    for row in manifest:
        p=(RUN/row['path']).resolve()
        if not p.is_relative_to(RUN.resolve()) or not p.is_file():bad.append({'path':row['path'],'issue':'missing/unsafe'})
        elif p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:bad.append({'path':row['path'],'issue':'size/hash mismatch'})
    report['checks']['manifest']={'entries':len(manifest),'bytes':sum(x['bytes'] for x in manifest),'mismatches':bad}
    assert not bad,bad
    print('PASS all manifest hashes',len(manifest),flush=True)
    frozen=read('frozen_before_training.json'); cfg=frozen['fingerprint']['config']; selected=read('selected_models_and_thresholds.json')
    assert read('status.json')['status']==read('summary.json')['status']=='COMPLETE_EXPLORATORY'
    source_checks={}
    for field,name in [('implementation_sha256','jalankan_eksperimen_executed.py'),('statistics_sha256','statistik_uma_executed.py'),('episode_sensitivity_sha256','sensitivitas_episode_executed.py')]:
        source_checks[name]=sha(RUN/name)==frozen['fingerprint'][field]
    data=R/'baseline_p09/data_expanded/processed'
    assert sha(data/'panel_with_splits.csv')==frozen['fingerprint']['panel_sha256']
    assert sha(data/'observed_sessions.csv')==frozen['fingerprint']['calendar_sha256']
    for name,digest in frozen['fingerprint']['sensitivity_inputs'].items():
        p=R/'pilot/src/uma_pilot.py' if name=='uma_pilot.py' else data/name
        assert sha(p)==digest,name
    assert all(source_checks.values())
    report['checks']['source_and_input_fingerprints']=source_checks
    spec=importlib.util.spec_from_file_location('frozen_stats_audit',RUN/'statistik_uma_executed.py')
    stats=importlib.util.module_from_spec(spec);spec.loader.exec_module(stats)
    panel=stats.split_panel(pd.read_csv(data/'panel_with_splits.csv'),cfg['splits'])
    ids=pd.read_csv(RUN/'split_ids_and_purge.csv',parse_dates=['anchor_date','label_window_end'])
    for col in ids:
        assert ids[col].reset_index(drop=True).equals(panel[col].reset_index(drop=True)),col
    calendar=pd.DatetimeIndex(pd.to_datetime(pd.read_csv(data/'observed_sessions.csv').date))
    active=panel[panel.split.ne('outside')&~panel.purged_at_split].copy()
    cv=pd.read_csv(RUN/'cross_validation_trials.csv',dtype={'seed':str})
    fits=pd.read_csv(RUN/'all_fit_costs_including_controls.csv')
    assert len(fits)==1719 and fits.key.is_unique and fits.status.eq('COMPLETE').all()
    assert len(list((RUN/'fits').glob('*.joblib')))==1719
    assert len(list((RUN/'fits').glob('*.json')))==1719
    assert not list((RUN/'fits').glob('*.failed.json'))
    assert len(cv[cv.seed.ne('ensemble')])==1620
    assert len(cv[cv.seed.eq('ensemble')])==540
    for (h,fam),g in cv.groupby(['horizon','family']):
        assert len(g[g.seed.ne('ensemble')])==180
        assert len(frozen['search_spaces'][fam])==30
        assert not g.duplicated(['trial','fold','seed']).any()
        ranking=g[g.seed.eq('ensemble')].groupby('trial').development_ap.mean()
        best=int(ranking.idxmax())
        assert selected['selections'][str(h)]['configurations'][fam]==frozen['search_spaces'][fam][best]
        eq(selected['selections'][str(h)]['development_scores'][fam],ranking.loc[best])
    report['checks']['budget']={'cv_seed_fits':1620,'cv_ensemble_rows':540,'final_fits':27,'development_controls':36,'gap_sensitivity_fits':36,'total_checkpoints':len(fits),'failed_checkpoints':0}
    table=pd.read_csv(RUN/'test_metrics.csv',dtype={'seed':str})
    ci=pd.read_csv(RUN/'paired_block_ci.csv')
    eps=pd.read_csv(RUN/'episode_metrics.csv')
    recomputed=0; reloads=0; bootstraps=0; thresholds=0; timeline=[]
    for h in cfg['horizons']:
        frame=active[active.horizon.eq(h)]
        tr,va,te=[frame[frame.split.eq(s)].reset_index(drop=True) for s in ['train','validation','test']]
        assert tr.label_window_end.max()<va.anchor_date.min()<te.anchor_date.min()
        assert va.label_window_end.max()<te.anchor_date.min()
        val=pd.read_csv(RUN/f'validation_predictions_h{h}.csv',parse_dates=['anchor_date'])
        pred=pd.read_csv(RUN/f'test_predictions_h{h}.csv',parse_dates=['anchor_date'])
        # XGBoost emits float32. Restore its original dtype after CSV parsing
        # before comparing ties/threshold boundaries and seed averaging.
        for col in pred:
            if col.startswith('XGBoost'):pred[col]=pred[col].astype(np.float32)
        val['XGBoost']=val['XGBoost'].astype(np.float32)
        for f,p in [(va,val),(te,pred)]:
            assert len(f)==len(p)
            for col in ['ticker','anchor_date','label']:assert f[col].equals(p[col]),col
        for fold,bounds in enumerate(cfg['folds']):
            f=stats.split_panel(tr,{'train':bounds[:2],'dev':bounds[2:]})
            saved=pd.read_csv(RUN/f'fold_ids_h{h}_fold{fold}.csv',parse_dates=['anchor_date','label_window_end'])
            for col in saved:assert saved[col].equals(f[col].reset_index(drop=True)),col
        locked=read(f'locked_before_test_h{h}.json')
        assert locked['test_used_for_selection'] is False
        assert locked['selection']==selected['selections'][str(h)]
        for fold in [0,1]:
            precision=read(f'development_precision_h{h}_fold{fold}.json')
            assert precision['created_utc']<=locked['created_utc']
        baseline='LR' if locked['selection']['development_scores']['LR']>=locked['selection']['development_scores']['RF'] else 'RF'
        assert baseline==locked['selection']['baseline']
        for fam in ['LR','RF','XGBoost']:
            threshold=selected['thresholds'][f'h{h}_{fam}']
            recal=stats.threshold_at_fpr(va.label,val[fam].to_numpy(),.05)
            for key in threshold:eq(threshold[key],recal[key])
            assert recal['fpr']<=.05;thresholds+=1
            eq(pred[fam],pred[[f'{fam}_seed{s}' for s in cfg['seeds']]].mean(axis=1))
            pv=[]
            for seed in cfg['seeds']:
                path=RUN/'fits'/f'h{h}_{fam}_final_seed{seed}.joblib'
                try:model=joblib.load(path)
                except Exception as exc:
                    if fam!='XGBoost':raise
                    report['model_reload_limitations'].append({'file':path.name,'error':str(exc),
                        'sha256_verified':True,'giga_reload_verified':read(f'fits/h{h}_{fam}_final_seed{seed}.json')['reload_verified']})
                    continue
                p=model.predict_proba(te[stats.FEATURES])[:,1]
                np.testing.assert_allclose(p,pred[f'{fam}_seed{seed}'],atol=2e-7,rtol=1e-6)
                pv.append(model.predict_proba(va[stats.FEATURES])[:,1]);reloads+=1
                del model;gc.collect()
            if pv:np.testing.assert_allclose(np.mean(pv,axis=0),val[fam],atol=2e-7,rtol=1e-6)
        for row in table[table.horizon.eq(h)].itertuples():
            col=row.family if row.seed=='ensemble' else f'{row.family}_seed{row.seed}'
            p=pred[col].to_numpy();y=te.label.to_numpy();threshold=float(selected['thresholds'][f'h{h}_{row.family}']['threshold'])
            tn,fp,fn,tp=confusion_matrix(y,p>=threshold,labels=[0,1]).ravel()
            actual=dict(n=len(y),positives=int(y.sum()),negatives=int((y==0).sum()),prevalence=y.mean(),ap=average_precision_score(y,p),
                        roc_auc=roc_auc_score(y,p),precision=tp/max(1,tp+fp),recall=tp/(tp+fn),fpr=fp/(fp+tn),alarms_per_1000=1000*(tp+fp)/len(y))
            actual['ap_over_prevalence']=actual['ap']/actual['prevalence']
            for col,value in actual.items():eq(value,getattr(row,col))
            recomputed+=1
        eq(pred.Dummy,np.full(len(te),tr.label.mean()))
        blocks=stats.episode_blocks(te,calendar,20)
        assignments=pd.read_csv(RUN/f'block_assignments_h{h}.csv')
        np.testing.assert_array_equal(blocks,assignments.block)
        for fam in ['LR','RF','XGBoost','Dummy']:
            e=stats.episode_table(te,pred[fam].to_numpy(),float(selected['thresholds'][f'h{h}_{fam}']['threshold']),calendar)
            erow=eps[(eps.horizon==h)&(eps.family==fam)].iloc[0]
            eq(erow.eligible_episodes,len(e));eq(erow.detected_episodes,e.detected.sum());eq(erow.episode_recall,e.detected.mean())
            if e.detected.any():eq(erow.mean_lead_sessions,e.lead_sessions.mean())
            saved=pd.read_csv(RUN/f'episodes_h{h}_{fam}.csv',parse_dates=['onset','first_warning'])
            for col in e:
                if col=='lead_sessions':eq(saved[col],e[col])
                else:assert saved[col].equals(e[col]),col
        for nominal in cfg['block_lengths']:
            b=stats.episode_blocks(te,calendar,nominal)
            values,computed=stats.bootstrap(te.label.to_numpy(),pred.XGBoost.to_numpy(),pred[baseline].to_numpy(),b,2000)
            saved=pd.read_csv(RUN/f'bootstrap_h{h}_block{nominal}.csv').delta_ap
            eq(values,saved)
            row=ci[(ci.horizon==h)&(ci.nominal_block_sessions==nominal)].iloc[0]
            for col in ['delta_ap','ci_low','ci_high','invalid_resamples','n_blocks']:eq(computed[col],row[col])
            bootstraps+=1
        timeline.append({'horizon':h,'locked_utc':locked['created_utc'],'samples':{'train':len(tr),'validation':len(va),'test':len(te)}})
        print('PASS horizon',h,'models/metrics/bootstrap',flush=True)
    assert len(pd.read_csv(RUN/'development_controls.csv'))==36
    assert len(pd.read_csv(RUN/'episode_gap_sensitivity_development.csv'))==12
    assert pd.read_csv(RUN/'episode_gap_sensitivity_development.csv').status.eq('COMPLETE').all()
    report['checks']['recalculation']={'metric_rows':recomputed,'final_models_reloaded_full_validation_and_test':reloads,'thresholds':thresholds,'bootstrap_comparisons_2000_each':bootstraps,'timelines':timeline}
    report['checks']['runtime']={'start_utc':frozen['created_utc'],'finished_utc':read('summary.json')['finished_utc'],
        'elapsed_minutes':(pd.Timestamp(read('summary.json')['finished_utc'])-pd.Timestamp(frozen['created_utc'])).total_seconds()/60,
        'fit_training_seconds_sum':fits.training_seconds.sum(),'backend_counts':fits.backend.value_counts().to_dict()}
    report['status']='PASS_NUMERICAL_WITH_XGBOOST_RELOAD_LIMITATION' if report['model_reload_limitations'] else 'PASS_ARTIFACT_AND_NUMERICAL_AUDIT'

try:audit()
except Exception as exc:
    import traceback
    report['status']='AUDIT_FAILED';report['errors'].append(traceback.format_exc());print(traceback.format_exc())
finally:
    (OUT/'verifikasi_numerik.json').write_text(json.dumps(report,indent=2,default=str),encoding='utf-8')
    print(json.dumps(report,indent=2,default=str),flush=True)
if report['errors']:raise SystemExit(1)
