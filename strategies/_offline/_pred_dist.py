"""Распределение предсказаний меты среди РЕАЛЬНЫХ входов a@0.7 (калибровка floor/cap сайзинга)."""
import glob
import numpy as np
import pandas as pd

DATA = '/freqtrade/user_data/data/binance/futures/ETH_USDT_USDT-1h-futures.feather'
META_MIN, MAE_MAX = 0.7, 1.0
PK = {'2024': 'ichimoku1h_rr25a_2024', '2025': 'ichimoku1h_rr25a_solo', '2026H1': 'ichimoku1h_rr25a_oos26'}
RANGE = {'2024': ('2024-01-01','2025-01-01'), '2025': ('2025-01-01','2026-01-01'), '2026H1': ('2026-01-01','2026-07-01')}

o = pd.read_feather(DATA)
o['date'] = pd.to_datetime(o['date']).dt.tz_localize(None)
c, h, l = o['close'], o['high'], o['low']
tk = (h.rolling(9).max()+l.rolling(9).min())/2
kj = (h.rolling(26).max()+l.rolling(26).min())/2
sa = (tk+kj)/2
sb = (h.rolling(52).max()+l.rolling(52).min())/2
ct = pd.concat([sa.shift(26), sb.shift(26)], axis=1).max(axis=1)
cb = pd.concat([sa.shift(26), sb.shift(26)], axis=1).min(axis=1)
gl = ((c>ct)&(tk>kj)&(c>c.shift(26))).fillna(False)
gs = ((c<cb)&(tk<kj)&(c<c.shift(26))).fillna(False)
o['gate'] = (gl|gs).values
oi = o.set_index('date')

allp = []
print('='*78)
print('РАСПРЕДЕЛЕНИЕ pred MAE СРЕДИ ВХОДОВ (Ишимоку-гейт & meta>%.2f & MAE<%.1f)' % (META_MIN, MAE_MAX))
print('='*78)
for yl, ident in PK.items():
    fs = sorted(glob.glob('/freqtrade/user_data/models/%s/backtesting_predictions/*.feather' % ident))
    if not fs:
        print(yl, ': нет предсказаний'); continue
    df = pd.concat([pd.read_feather(f) for f in fs], ignore_index=True)
    df['date'] = pd.to_datetime(df['date']).dt.tz_localize(None)
    df = df.set_index('date')
    d0, d1 = RANGE[yl]
    base = oi[(oi.index>=d0)&(oi.index<d1)][['gate']]
    j = base.join(df[['&-trend_slope','&-mae']], how='inner').dropna()
    ent = j[j['gate'] & (j['&-trend_slope']>META_MIN) & (j['&-mae']<MAE_MAX)]['&-mae']
    allp.append(ent)
    if len(ent)==0:
        print(yl, ': 0 входов'); continue
    q = np.percentile(ent, [0,10,25,50,75,90,100])
    print('%-7s n=%4d | min %.3f | p10 %.3f | p25 %.3f | med %.3f | p75 %.3f | p90 %.3f | max %.3f'
          % (yl, len(ent), *q))
comb = pd.concat(allp)
q = np.percentile(comb, [0,10,25,50,75,90,95,100])
print('-'*78)
print('ВСЕ  n=%4d | min %.3f | p10 %.3f | p25 %.3f | med %.3f | p75 %.3f | p90 %.3f | p95 %.3f | max %.3f'
      % (len(comb), *q))
print()
print('Метка RR (tp/sl=3.75/1.5) = +2.5R максимум; порог входа %.2f' % META_MIN)
print('ВЫВОД для floor/cap: floor=%.2f (порог гейта); разумный cap ~ p90 = %.3f' % (META_MIN, np.percentile(comb,90)))
