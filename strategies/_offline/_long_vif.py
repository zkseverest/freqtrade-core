'''Отсев мультиколлинеарности среди кандидатов long-only (метод ETH: |corr|>0.9 -> оставить
признак с БОЛЬШИМ min|IC|). Итог -> готовый feature_keep.'''
import sys
import numpy as np, pandas as pd
sys.path.insert(0,'/freqtrade/user_data/strategies')
import fl_divergence, fl_ichimoku, fl_ichimoku_ext, fl_impulse, fl_interactions, fl_levels
import fl_macd_extended, fl_microstructure, fl_momentum, fl_multi_timeframe
import fl_prediction_proxy, fl_regime, fl_returns, fl_sequence_patterns, fl_smart_money
import fl_speed, fl_strategy_metrics, fl_swing_position, fl_time_features, fl_trend
import fl_volatility, fl_volume
MODS=[fl_divergence, fl_ichimoku, fl_ichimoku_ext, fl_impulse, fl_interactions, fl_levels,
 fl_macd_extended, fl_microstructure, fl_momentum, fl_multi_timeframe, fl_prediction_proxy,
 fl_regime, fl_returns, fl_sequence_patterns, fl_smart_money, fl_speed, fl_strategy_metrics,
 fl_swing_position, fl_time_features, fl_trend, fl_volatility, fl_volume]
REG={m.GROUP:m.build for m in MODS}

cand=pd.read_csv('/freqtrade/user_data/models/_long_select_candidates.csv')
o=pd.read_feather('/freqtrade/user_data/data/binance/futures/ETH_USDT_USDT-1h-futures.feather')
o['date']=pd.to_datetime(o['date']).dt.tz_localize(None); o=o.set_index('date').sort_index()
src=o[['open','high','low','close','volume']].copy(); src.insert(0,'date',o.index)
need_groups={f.split('__')[0] for f in cand['feature']}
cols={}
for g in need_groups:
    f=REG[g](src.copy())
    for col in f.columns:
        nm=f'{g}__{col}'
        if nm in set(cand['feature']):
            cols[nm]=f[col].replace([np.inf,-np.inf],np.nan).values
F=pd.DataFrame(cols,index=o.index)
m=(o.index>='2024-01-01')&(o.index<'2026-01-01')
F=F[m].dropna()
corr=F.corr(method='spearman').abs()
score=dict(zip(cand['feature'],cand['min_abs']))
ordered=sorted(F.columns,key=lambda x:-score.get(x,0))
keep=[]
for f in ordered:
    if all(corr.loc[f,k]<=0.9 for k in keep):
        keep.append(f)
    else:
        dup=[k for k in keep if corr.loc[f,k]>0.9]
        print(f'ОТБРОШЕН {f} (|corr|>0.9 c {dup[0]}, min|IC| {score.get(f,0):.4f} <= {score.get(dup[0],0):.4f})')
print()
print('='*76)
print(f'ИТОГОВЫЙ НАБОР long-only: {len(keep)} признаков (было {len(cand)})')
print('='*76)
for i,f in enumerate(keep,1):
    print(f'{i:3d} {f:52s} min|IC|={score.get(f,0):.4f}')
import json
json.dump(keep, open('/freqtrade/user_data/models/_long_feature_keep.json','w'), indent=1)
print()
print('сохранено: models/_long_feature_keep.json')
