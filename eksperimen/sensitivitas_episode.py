"""Rebuild gap/cooldown sensitivity from frozen bars, not already-filtered anchors.

This is development-only for the existing P09 cohort. It does not manufacture
missing historical data and does not open another final test.
"""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from statistik_uma import FEATURES, split_panel

HERE=Path(__file__).resolve().parent

def source_files():
    processed=HERE.parent/'baseline_p09/data_expanded/processed'
    return [processed/name for name in ['market_daily.csv','jkse_daily.csv','uma_archive.csv','observed_sessions.csv']] + [HERE.parent/'pilot/src/uma_pilot.py']

def build(gap, splits, horizon=3):
    paths=source_files()
    spec=importlib.util.spec_from_file_location('uma_frozen_pilot_sensitivity',paths[-1])
    pilot=importlib.util.module_from_spec(spec);spec.loader.exec_module(pilot)
    market=pd.read_csv(paths[0],parse_dates=['date'])
    index=pd.read_csv(paths[1],parse_dates=['date']).set_index('date')
    archive=pd.read_csv(paths[2],parse_dates=['uma_date'])
    calendar=pd.DatetimeIndex(pd.to_datetime(pd.read_csv(paths[3]).date))
    earliest_anchor=calendar.searchsorted(archive.uma_date.min())+gap
    panels=[]
    for ticker,bars in market.groupby('ticker',sort=True):
        bars=bars.set_index('date')
        positions,onsets=pilot.episode_positions(archive.loc[archive.ticker.eq(ticker),'uma_date'],calendar,gap)
        features=pilot.make_features(bars,index,calendar,20)
        cooldown=np.zeros(len(calendar),dtype=bool)
        for pos in positions:
            cooldown[pos:min(pos+gap+1,len(calendar))]=True
        valid=features.history_valid.to_numpy()&features.features_finite.to_numpy()&~cooldown
        pos_array=np.arange(len(calendar))
        valid &= (pos_array>=earliest_anchor)&(calendar>=pd.Timestamp('2024-01-01'))&(pos_array+horizon<len(calendar))
        idx=np.flatnonzero(valid)
        target=[next((o for o in onsets if p<o<=p+horizon),None) for p in idx]
        panel=features.iloc[idx][FEATURES].reset_index(drop=True)
        panel['ticker']=ticker;panel['anchor_date']=calendar[idx];panel['horizon']=horizon
        panel['label']=[int(o is not None) for o in target]
        panel['feature_support_start']=calendar[idx-20]
        panel['feature_window_start']=calendar[idx-19]
        panel['feature_max_date']=calendar[idx]
        panel['label_window_start']=calendar[idx+1];panel['label_window_end']=calendar[idx+horizon]
        panel['target_episode']=[f'{ticker}_{calendar[o]:%Y-%m-%d}' if o is not None else '' for o in target]
        panels.append(panel)
    # The helper deliberately returns train/development only.
    panel=split_panel(pd.concat(panels,ignore_index=True),splits)
    return panel[panel.split.eq('train')&~panel.purged_at_split].reset_index(drop=True)

def run(out,cfg,selections,fit_cached,dump):
    rows=[]
    for gap in [10,40]:
        data=build(gap,cfg['splits'],cfg['primary_horizon'])
        data.to_csv(out/f'gap{gap}_development_panel.csv',index=False)
        for fold_id,bounds in enumerate(cfg['folds']):
            f=split_panel(data,{'train':bounds[:2],'dev':bounds[2:]})
            train,dev=[f[f.split.eq(s)&~f.purged_at_split].reset_index(drop=True) for s in ['train','dev']]
            for family in ['LR','RF','XGBoost']:
                if train.label.nunique()!=2 or dev.label.nunique()!=2:
                    rows.append(dict(gap=gap,family=family,fold=fold_id,status='INSUFFICIENT_CLASSES'))
                    continue
                hp=selections[str(cfg['primary_horizon'])]['configurations'][family]
                predictions=[]
                for seed in cfg['seeds']:
                    model,info=fit_cached(out,f'gap{gap}_{family}_fold{fold_id}_seed{seed}',family,hp,seed,cfg,train,[dev])
                    predictions.append(model.predict_proba(dev[FEATURES])[:,1])
                from sklearn.metrics import average_precision_score
                rows.append(dict(gap=gap,family=family,fold=fold_id,status='COMPLETE',n_train=len(train),n_dev=len(dev),
                                 positive_dev=int(dev.label.sum()),episodes_dev=dev.loc[dev.label.eq(1),'target_episode'].nunique(),
                                 development_ap=average_precision_score(dev.label,np.mean(predictions,axis=0))))
    pd.DataFrame(rows).to_csv(out/'episode_gap_sensitivity_development.csv',index=False)
    dump(out/'episode_gap_sensitivity_protocol.json',dict(gaps=[10,40],cooldown='same as gap',horizon=cfg['primary_horizon'],
        retuned=False,scope='development only, fixed selected hp; gaps alter both target episodes and eligible anchors; no direct same-target superiority claim'))
