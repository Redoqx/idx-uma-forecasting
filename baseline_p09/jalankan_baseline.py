"""Eksperimen E P09: train baseline riil pada panel UMA yang diperluas.

Protokol retrospektif dan perubahan split dibekukan sebelum training.
Tidak mengganti H1 atau mengklaim reproduksi konfirmatori Proposal V1.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from datetime import datetime,timezone
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score, roc_auc_score, ConfusionMatrixDisplay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from xgboost import XGBClassifier

from baseline_uma import ROOT, FEATURES, SEEDS, dump, sha, temporal_split, model_factory, threshold_at_fpr, score_metrics, NumericMLP
from lengkapi_data import DATA, PROCESSED, REVISED_SPLITS, PROTOCOL

RESULTS=ROOT/'hasil_baseline_expanded'
MODELS=RESULTS/'models'
CANDIDATES={
    'LR':[dict(C=0.1,class_weight='balanced'),dict(C=1.0,class_weight='balanced')],
    'RF':[dict(n_estimators=150,max_depth=5,min_samples_leaf=5,class_weight='balanced_subsample'),
          dict(n_estimators=250,max_depth=8,min_samples_leaf=20,class_weight='balanced_subsample')],
    'XGBoost':[dict(max_depth=3,learning_rate=0.08,n_estimators=400),
               dict(max_depth=5,learning_rate=0.05,n_estimators=400)],
    'MLP':[dict(hidden=32,dropout=0.1,lr=1e-3),dict(hidden=64,dropout=0.2,lr=5e-4)]}

def seed_all(seed):
    np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)

def neural_probability(model,pre,frame):
    model.eval();outputs=[]
    x=pre.transform(frame[FEATURES]).astype(np.float32)
    with torch.no_grad():
        for start in range(0,len(x),4096):
            batch=torch.from_numpy(x[start:start+4096]).cuda()
            outputs.append(model(batch).sigmoid().cpu().numpy())
    return np.concatenate(outputs)

def fit_neural(train,hp,seed,dev=None,fixed_epochs=None):
    seed_all(seed)
    pre=Pipeline([('fill',SimpleImputer(strategy='median')),('scale',StandardScaler())])
    x=torch.tensor(pre.fit_transform(train[FEATURES]),dtype=torch.float32,device='cuda')
    y=torch.tensor(train.label.to_numpy(),dtype=torch.float32,device='cuda')
    if dev is not None:
        assert train.label_window_end.max()<dev.anchor_date.min()
        vx=torch.tensor(pre.transform(dev[FEATURES]),dtype=torch.float32,device='cuda')
        vy=torch.tensor(dev.label.to_numpy(),dtype=torch.float32,device='cuda')
    model=NumericMLP(hidden=hp['hidden'],dropout=hp['dropout']).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=hp['lr'],weight_decay=1e-4)
    loss_fn=nn.BCEWithLogitsLoss()
    history=[];best=np.inf;best_state=None;stale=0;best_epoch=0
    rng=np.random.default_rng(seed)
    torch.cuda.synchronize();start=perf_counter()
    for epoch in range(1,(fixed_epochs or 45)+1):
        model.train();order=rng.permutation(len(train));total=0.
        for first in range(0,len(train),1024):
            idx=torch.tensor(order[first:first+1024],device='cuda')
            optimizer.zero_grad();loss=loss_fn(model(x[idx]),y[idx]);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
            total+=float(loss.detach())*len(idx)
        row=dict(epoch=epoch,training_bce=total/len(train))
        if dev is not None:
            model.eval()
            with torch.no_grad():vl=float(loss_fn(model(vx),vy))
            row['development_bce']=vl
            if vl<best-1e-6:
                best=vl;stale=0;best_epoch=epoch
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:stale+=1
        history.append(row)
        if dev is not None and stale>=7:break
    if dev is not None:model.load_state_dict(best_state)
    else:best_epoch=len(history)
    model.eval();torch.cuda.synchronize()
    return model,pre,pd.DataFrame(history),dict(seconds=perf_counter()-start,best_epoch=best_epoch,
        epochs_run=len(history),parameter_count=sum(p.numel() for p in model.parameters()))

def fit_classical(family,hp,seed,train,dev=None):
    hp=hp.copy()
    if family=='XGBoost':
        if dev is not None:hp['early_stopping_rounds']=25
        model=XGBClassifier(**hp,tree_method='hist',device='cpu',eval_metric='logloss',n_jobs=4,random_state=seed)
    else:
        model=model_factory(family,hp,seed)
        if family=='RF':model.set_params(n_jobs=4)
    start=perf_counter()
    if family=='XGBoost' and dev is not None:
        model.fit(train[FEATURES],train.label,eval_set=[(dev[FEATURES],dev.label)],verbose=False)
    else:model.fit(train[FEATURES],train.label)
    return model,dict(seconds=perf_counter()-start,best_rounds=int(model.best_iteration)+1
        if family=='XGBoost' and dev is not None else hp.get('n_estimators',None))

def episode_safe_blocks(frame,calendar,nominal=20):
    """Blocks carry all tickers; boundary extends if it would split an episode."""
    dates=pd.DatetimeIndex(sorted(frame.anchor_date.unique()))
    positions=calendar.get_indexer(dates)
    assert (positions>=0).all()
    positive=frame[frame.label.eq(1)]
    spans=positive.groupby('target_episode').anchor_date.agg(['min','max'])
    span_start=calendar.get_indexer(pd.DatetimeIndex(spans['min']))
    span_end=calendar.get_indexer(pd.DatetimeIndex(spans['max']))
    start=int(positions.min());last=int(positions.max());edges=[start]
    while start<=last:
        end=min(start+nominal,last+1)
        while end<=last and ((span_start<end)&(span_end>=end)).any():
            end=int(span_end[(span_start<end)&(span_end>=end)].max())+1
        edges.append(min(end,last+1));start=end
    row_pos=calendar.get_indexer(pd.DatetimeIndex(frame.anchor_date))
    blocks=np.searchsorted(edges[1:],row_pos,side='right')
    assert positive.assign(block=blocks[frame.label.to_numpy()==1]).groupby('target_episode').block.nunique().max()==1
    return blocks,edges

def prepare_ap(y,p):
    order=np.argsort(-np.asarray(p),kind='stable')
    sorted_scores=np.asarray(p)[order]
    ends=np.r_[np.flatnonzero(np.diff(sorted_scores)),len(order)-1]
    return order,np.asarray(y)[order],ends

def weighted_ap(prepared,weights):
    order,y,ends=prepared
    w=np.asarray(weights)[order]
    positives=np.cumsum(w*y)[ends];totals=np.cumsum(w)[ends]
    if positives[-1]<=0:return np.nan
    precision=np.divide(positives,totals,out=np.zeros_like(positives,dtype=float),where=totals>0)
    return float(np.sum(np.diff(np.r_[0.,positives])*precision)/positives[-1])

def paired_block_bootstrap(y,p_a,p_b,blocks,repeats=2000):
    a,b=prepare_ap(y,p_a),prepare_ap(y,p_b)
    # Validate tie handling against sklearn before computing a single resample.
    np.testing.assert_allclose(weighted_ap(a,np.ones(len(y))),average_precision_score(y,p_a),atol=1e-12)
    np.testing.assert_allclose(weighted_ap(b,np.ones(len(y))),average_precision_score(y,p_b),atol=1e-12)
    n=int(blocks.max())+1;rng=np.random.default_rng(2026);differences=[]
    for _ in range(repeats):
        multiplicities=np.bincount(rng.integers(0,n,size=n),minlength=n)
        weights=multiplicities[blocks]
        positives=np.dot(weights,np.asarray(y))
        negatives=weights.sum()-positives
        if positives<=0 or negatives<=0:differences.append(np.nan);continue
        differences.append(weighted_ap(a,weights)-weighted_ap(b,weights))
    return np.asarray(differences)

def episode_metrics(frame,probability,threshold):
    positives=frame[frame.label.eq(1)].copy()
    positives['probability']=np.asarray(probability)[frame.label.to_numpy()==1]
    episodes=[]
    calendar=pd.DatetimeIndex(pd.read_csv(PROCESSED/'observed_sessions.csv',parse_dates=['date']).date)
    for episode,g in positives.groupby('target_episode'):
        onset=pd.Timestamp(str(episode).split('_',1)[1])
        warnings=g[g.probability>=threshold]
        earliest=warnings.anchor_date.min() if len(warnings) else pd.NaT
        episodes.append(dict(episode=episode,detected=bool(len(warnings)),onset=onset,first_warning=earliest,
            lead_sessions=int(calendar.get_loc(onset)-calendar.get_loc(earliest)) if len(warnings) else None))
    e=pd.DataFrame(episodes)
    return e,dict(eligible_episodes=len(e),detected_episodes=int(e.detected.sum()),
        episode_recall=float(e.detected.mean()),mean_lead_sessions=float(e.lead_sessions.mean()) if e.detected.any() else None)

def run():
    # The original run asserted the lab server's virtual environment path here (removed for publication).
    assert torch.cuda.is_available(),'GPU required'
    torch.set_num_threads(1);torch.cuda.reset_peak_memory_stats()
    RESULTS.mkdir(parents=True,exist_ok=True);MODELS.mkdir(exist_ok=True)
    frozen=json.loads((ROOT/'protocol_revisi_p09.json').read_text())
    assert frozen==PROTOCOL
    # Save exact search budget, before model fit.
    dump(RESULTS/'search_spaces_p09_frozen.json',dict(candidates=CANDIDATES,protocol_sha256=sha(ROOT/'protocol_revisi_p09.json'),
        implementation_sha256=sha(Path(__file__)),panel_sha256=sha(PROCESSED/'panel_with_splits.csv'),
        batch_size=1024,max_epochs=45,patience=7,weight_decay=1e-4,loss='unweighted BCEWithLogitsLoss',
        checkpoint='development BCE',configuration_selection='mean development AP across two training-only folds'))
    panel=pd.read_csv(PROCESSED/'panel_with_splits.csv',parse_dates=['anchor_date','feature_max_date',
        'feature_support_start','feature_window_start','label_window_start','label_window_end'])
    panel=panel[panel.split.ne('outside')&~panel.purged_at_split].reset_index(drop=True)
    assert not panel.duplicated(['ticker','anchor_date','horizon']).any()
    models={};configs={};histories=[];trial_rows=[];fit_rows=[];validation_scores={};thresholds={};selected_baselines={};primary_families={}
    validation_rows=[]
    for horizon in [1,3,5]:
        print('HORIZON',horizon,'selecting configs in 2024 only',flush=True)
        data=panel[panel.horizon.eq(horizon)].copy()
        train=data[data.split.eq('train')];val=data[data.split.eq('validation')]
        assert train.label_window_end.max()<val.anchor_date.min()
        assert train.label.nunique()==val.label.nunique()==2
        for family,hps in CANDIDATES.items():
            family_rows=[]
            for trial,hp in enumerate(hps):
                for fold_id,bounds in enumerate(PROTOCOL['folds']):
                    fold=temporal_split(train,{'train':bounds[:2],'dev':bounds[2:]})
                    tr=fold[fold.split.eq('train')&~fold.purged_at_split]
                    dev=fold[fold.split.eq('dev')&~fold.purged_at_split]
                    assert tr.label.nunique()==dev.label.nunique()==2
                    if family=='MLP':
                        model,pre,history,fit=fit_neural(tr,hp,42,dev=dev)
                        probability=neural_probability(model,pre,dev)
                        history.to_csv(RESULTS/f'history_cv_h{horizon}_{family}_trial{trial}_fold{fold_id}.csv',index=False)
                    else:
                        model,fit=fit_classical(family,hp,42,tr,dev)
                        probability=model.predict_proba(dev[FEATURES])[:,1]
                    row=dict(horizon=horizon,family=family,trial=trial,fold=fold_id,seed=42,
                        development_ap=average_precision_score(dev.label,probability),n_train=len(tr),
                        positive_train=int(tr.label.sum()),n_dev=len(dev),positive_dev=int(dev.label.sum()),**fit)
                    trial_rows.append(row);family_rows.append(row)
                    print('CV',horizon,family,trial,fold_id,'AP',round(row['development_ap'],5),flush=True)
            table=pd.DataFrame(family_rows)
            selected=int(table.groupby('trial').development_ap.mean().sort_values(ascending=False,kind='stable').index[0])
            hp=hps[selected].copy()
            if family=='XGBoost':hp['n_estimators']=max(1,int(np.rint(table[table.trial.eq(selected)].best_rounds.median())))
            if family=='MLP':hp['epochs']=max(1,int(np.rint(table[table.trial.eq(selected)].best_epoch.median())))
            configs[(horizon,family)]=hp
            for seed in SEEDS:
                if family=='MLP':
                    fit_hp={k:v for k,v in hp.items() if k!='epochs'}
                    model,pre,history,fit=fit_neural(train,fit_hp,seed,fixed_epochs=hp['epochs'])
                    model_bundle=(model,pre)
                    history.to_csv(RESULTS/f'history_final_h{horizon}_{family}_seed{seed}.csv',index=False)
                    probability=neural_probability(model,pre,val)
                    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},MODELS/f'h{horizon}_MLP_seed{seed}.pt')
                    joblib.dump(pre,MODELS/f'h{horizon}_MLP_seed{seed}_preprocessing.joblib')
                    check=NumericMLP(hidden=hp['hidden'],dropout=hp['dropout']).cuda().eval()
                    check.load_state_dict(torch.load(MODELS/f'h{horizon}_MLP_seed{seed}.pt',weights_only=True,map_location='cuda'))
                    np.testing.assert_allclose(neural_probability(check,pre,val.iloc[:20]),probability[:20],atol=1e-6)
                    del check
                else:
                    model,fit=fit_classical(family,hp,seed,train)
                    model_bundle=model;probability=model.predict_proba(val[FEATURES])[:,1]
                    joblib.dump(model,MODELS/f'h{horizon}_{family}_seed{seed}.joblib')
                models[(horizon,family,seed)]=model_bundle
                validation_scores[(horizon,family,seed)]=probability
                fit_rows.append(dict(horizon=horizon,family=family,seed=seed,backend='cuda' if family=='MLP' else 'cpu',**fit))
                thresholds[(horizon,family,seed)]=threshold_at_fpr(val.label,probability)
            ensemble=np.mean([validation_scores[(horizon,family,s)] for s in SEEDS],axis=0)
            validation_scores[(horizon,family,'ensemble')]=ensemble
            thresholds[(horizon,family,'ensemble')]=threshold_at_fpr(val.label,ensemble)
            validation_rows.append(dict(horizon=horizon,family=family,
                **score_metrics(val.label,ensemble,thresholds[(horizon,family,'ensemble')]['threshold'])))
        # Dummy uses the empirical train prevalence, constant for every validation/test row.
        prior=float(train.label.mean())
        configs[(horizon,'Dummy')]=dict(constant_probability=prior)
        for seed in [*SEEDS,'ensemble']:
            validation_scores[(horizon,'Dummy',seed)]=np.full(len(val),prior)
            thresholds[(horizon,'Dummy',seed)]=threshold_at_fpr(val.label,np.full(len(val),prior))
        validation_rows.append(dict(horizon=horizon,family='Dummy',**score_metrics(val.label,np.full(len(val),prior),
            thresholds[(horizon,'Dummy','ensemble')]['threshold'])))
        cv=pd.DataFrame(trial_rows)
        cv=cv[cv.horizon.eq(horizon)].groupby(['family','trial']).development_ap.mean().groupby('family').max()
        selected_baselines[horizon]='LR' if cv['LR']>=cv['RF'] else 'RF'
        primary_families[horizon]=cv.sort_values(ascending=False,kind='stable').index[0]
        print('HORIZON',horizon,'complete; baseline',selected_baselines[horizon],'main',primary_families[horizon],flush=True)
        pd.DataFrame(trial_rows).to_csv(RESULTS/'cross_validation_trials.csv',index=False)
        pd.DataFrame(fit_rows).to_csv(RESULTS/'final_training_runs.csv',index=False)
    frozen_before_test=dict(protocol_version=PROTOCOL['version'],created_utc=datetime.now(timezone.utc).isoformat(),
        selected_baselines=selected_baselines,primary_families=primary_families,
        configurations={f'h{h}_{f}':v for (h,f),v in configs.items()},
        thresholds={f'h{h}_{f}_seed{s}':{k:('Infinity' if k=='threshold' and not np.isfinite(vv) else vv)
                    for k,vv in v.items()} for (h,f,s),v in thresholds.items()},
        selection='two training-only walk-forward folds; validation only for threshold',
        test_used_for_selection=False,confirmatory_H1_test=False)
    dump(RESULTS/'protocol_frozen_before_test.json',frozen_before_test)
    pd.DataFrame(validation_rows).to_csv(RESULTS/'validation_ensemble_metrics.csv',index=False)
    print('PROTOCOL FROZEN; opening test scores now.',flush=True)
    test_rows=[];ensemble_predictions={};episode_rows=[]
    for horizon in [1,3,5]:
        data=panel[panel.horizon.eq(horizon)&panel.split.eq('test')].copy().reset_index(drop=True)
        predictions=data[['ticker','anchor_date','label','target_episode']].copy()
        for family in ['Dummy',*CANDIDATES]:
            scores=[]
            for seed in SEEDS:
                start=perf_counter()
                if family=='Dummy':p=np.full(len(data),configs[(horizon,'Dummy')]['constant_probability'])
                elif family=='MLP':
                    model,pre=models[(horizon,family,seed)];p=neural_probability(model,pre,data)
                else:p=models[(horizon,family,seed)].predict_proba(data[FEATURES])[:,1]
                seconds=perf_counter()-start;scores.append(p)
                predictions[f'{family}_seed{seed}']=p
                test_rows.append(dict(horizon=horizon,family=family,seed=str(seed),inference_seconds=seconds,
                    **score_metrics(data.label,p,thresholds[(horizon,family,seed)]['threshold'])))
            p=np.mean(scores,axis=0);predictions[f'{family}_ensemble']=p
            ensemble_predictions[(horizon,family)]=p
            threshold=thresholds[(horizon,family,'ensemble')]['threshold']
            metrics=score_metrics(data.label,p,threshold)
            test_rows.append(dict(horizon=horizon,family=family,seed='ensemble',**metrics))
            episodes,ep=episode_metrics(data,p,threshold)
            episodes.to_csv(RESULTS/f'episodes_h{horizon}_{family}.csv',index=False)
            episode_rows.append(dict(horizon=horizon,family=family,**ep))
        predictions.to_csv(RESULTS/f'predictions_test_h{horizon}.csv',index=False)
    test_table=pd.DataFrame(test_rows)
    test_table.to_csv(RESULTS/'test_all_seeds_and_ensembles.csv',index=False)
    pd.DataFrame(episode_rows).to_csv(RESULTS/'episode_metrics.csv',index=False)
    # 2000 paired, episode-safe time-block resamples at the predeclared primary h=3.
    data=panel[panel.horizon.eq(3)&panel.split.eq('test')].copy().reset_index(drop=True)
    calendar=pd.DatetimeIndex(pd.read_csv(PROCESSED/'observed_sessions.csv',parse_dates=['date']).date)
    blocks,edges=episode_safe_blocks(data,calendar)
    block_assignments=data[['ticker','anchor_date','target_episode']].copy();block_assignments['block']=blocks
    block_assignments.to_csv(RESULTS/'bootstrap_block_assignments_h3.csv',index=False)
    delta_rows=[];bootstrap_columns={}
    for comparator in [selected_baselines[3],'MLP']:
        delta=paired_block_bootstrap(data.label.to_numpy(),ensemble_predictions[(3,'XGBoost')],
            ensemble_predictions[(3,comparator)],blocks)
        bootstrap_columns[f'XGBoost_minus_{comparator}']=delta
        finite=delta[np.isfinite(delta)]
        lo,hi=np.quantile(finite,[0.025,0.975])
        delta_rows.append(dict(comparison=f'XGBoost minus {comparator}',horizon=3,
            difference=average_precision_score(data.label,ensemble_predictions[(3,'XGBoost')])-
                       average_precision_score(data.label,ensemble_predictions[(3,comparator)]),
            ci_low=lo,ci_high=hi,resamples=2000,invalid_resamples=int((~np.isfinite(delta)).sum()),
            calendar_blocks=int(blocks.max())+1,positive_blocks=int(len(np.unique(blocks[data.label.to_numpy()==1])))))
    pd.DataFrame(bootstrap_columns).to_csv(RESULTS/'bootstrap_delta_ap_h3.csv',index=False)
    delta_table=pd.DataFrame(delta_rows);delta_table.to_csv(RESULTS/'paired_block_ci_h3.csv',index=False)
    main=primary_families[3];main_p=ensemble_predictions[(3,main)]
    threshold=thresholds[(3,main,'ensemble')]['threshold']
    error=data.copy();error['probability']=main_p;error['predicted']=(main_p>=threshold).astype(int)
    error['wrong']=error.predicted.ne(error.label)
    error.to_csv(RESULTS/'errors_main_h3.csv',index=False)
    error['quarter']=error.anchor_date.dt.to_period('Q').astype(str)
    error.groupby('quarter').agg(n=('wrong','size'),positive=('label','sum'),error_rate=('wrong','mean')).to_csv(RESULTS/'quarter_errors_h3.csv')
    fig,ax=plt.subplots(figsize=(4.2,3.5))
    ConfusionMatrixDisplay.from_predictions(data.label,main_p>=threshold,ax=ax,colorbar=False)
    ax.set_title(f'UMA h=3: {main}, frozen threshold');fig.tight_layout();fig.savefig(RESULTS/'confusion_h3.png',dpi=150);plt.close(fig)
    ensemble_table=test_table[test_table.seed.eq('ensemble')]
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for family,g in ensemble_table.groupby('family'):
        axes[0].plot(g.horizon,g.ap,marker='o',label=family)
        axes[1].plot(g.horizon,g.fpr,marker='o',label=family)
    axes[0].set(xlabel='Horizon (sessions)',ylabel='Test AP',title='Retrospective cohort; 3-seed ensemble')
    axes[1].set(xlabel='Horizon (sessions)',ylabel='Test FPR',title='Threshold frozen on validation')
    axes[1].axhline(.05,linestyle='--',color='black');axes[0].legend(fontsize=8);axes[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(RESULTS/'scores_horizons.png',dpi=150);plt.close(fig)
    cohort_manifest=json.loads((DATA/'data_manifest.json').read_text())
    summary=dict(status='COMPLETE_P09_RETROSPECTIVE_BASELINES',actual_uma_training_executed=True,
        original_proposal_confirmatory_status='HOLD: revised split/surviving cohort does not establish original H1',
        panel_rows=len(panel),successfully_downloaded=cohort_manifest['successfully_downloaded'],
        selected_tickers=cohort_manifest['selected_tickers'],failed_downloads=len(cohort_manifest['download_failures']),
        final_model_fits=len(fit_rows),cv_model_fits=len(trial_rows),seeds=SEEDS,
        neural_device=torch.cuda.get_device_name(0),python=sys.executable,
        peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
        selected_baselines=selected_baselines,primary_families=primary_families,
        test_ensemble_metrics=ensemble_table.to_dict('records'),paired_ci_h3=delta_rows,
        protocol_sha256=sha(ROOT/'protocol_revisi_p09.json'),limitations=PROTOCOL['limitations'])
    dump(RESULTS/'experiment_summary.json',summary)
    print(ensemble_table[['horizon','family','ap','roc_auc','precision','recall','fpr']].to_string(index=False),flush=True)
    print(delta_table.to_string(index=False),flush=True)
    print('P09 UMA BASELINES COMPLETE',flush=True)
    return summary

if __name__=='__main__':run()
