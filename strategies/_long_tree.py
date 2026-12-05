'''ДЕРЕВО РЕШЕНИЙ ПО LONG-ВЫБОРКЕ СЕТАПОВ (ETH) -> собственные long-интеракции.

Метод базовой ветки (этап 8-9 ETH-журнала, 599 сделок): ищем УСЛОВНЫЕ эффекты, которые
маргинальный IC не видит (знак зависит от контекста -> IC размывается к нулю).

Дисциплина:
  * выборка = ВСЕ long-сетапы Ишимоку-гейта (не только сделки модели: их всего 67);
  * обучение дерева ТОЛЬКО на 2024-2025; 2026 = holdout, деревом не виден;
  * контексты = сырые интерпретируемые индикаторы (не производные библиотеки);
  * глубина 3, min_samples_leaf=400 -> пороги грубые и устойчивые;
  * цель = знак исхода (tp-first vs sl-first), таргет метки как у лидера.
'''
import sys
import numpy as np, pandas as pd
import talib.abstract as ta
from sklearn.tree import DecisionTreeClassifier, export_text

DATA='/freqtrade/user_data/data/binance/futures/ETH_USDT_USDT-1h-futures.feather'
SL,TP,H=1.5,3.75,24

o=pd.read_feather(DATA); o['date']=pd.to_datetime(o['date']).dt.tz_localize(None)
o=o.set_index('date').sort_index()
c,h,l,v=o['close'],o['high'],o['low'],o['volume']

tk=(h.rolling(9).max()+l.rolling(9).min())/2
kj=(h.rolling(26).max()+l.rolling(26).min())/2
sa=(tk+kj)/2; sb=(h.rolling(52).max()+l.rolling(52).min())/2
ct=pd.concat([sa.shift(26),sb.shift(26)],axis=1).max(axis=1)
gate=((c>ct)&(tk>kj)&(c>c.shift(26))).fillna(False).to_numpy(bool)

# --- метка: triple barrier на long-барах ---
atr=ta.ATR(o,timeperiod=14).to_numpy(float)
close,high,low=c.to_numpy(float),h.to_numpy(float),l.to_numpy(float)
n=len(o); rr=TP/SL
lab=np.full(n,np.nan); outcome=np.full(n,np.nan)
for t in range(n-H):
    if not gate[t]: continue
    a=atr[t]
    if not np.isfinite(a) or a<=0: continue
    e=close[t]; risk=SL*a
    hi=high[t+1:t+H+1]; lo=low[t+1:t+H+1]
    tp_h=hi>=e+TP*a; sl_h=lo<=e-risk
    ti=int(np.argmax(tp_h)) if tp_h.any() else H+1
    si=int(np.argmax(sl_h)) if sl_h.any() else H+1
    if ti<si:    lab[t]=rr;  outcome[t]=1
    elif si<=H:  lab[t]=-1.0; outcome[t]=0
    else:
        r=float(np.clip((close[t+H]-e)/risk,-1.0,rr)); lab[t]=r; outcome[t]=1 if r>0 else 0

# --- СЫРЫЕ контексты (интерпретируемые) ---
X=pd.DataFrame(index=o.index)
X['atr_pct']=(ta.ATR(o,timeperiod=14)/c*100)
adx=ta.ADX(o,timeperiod=14); X['adx14']=adx
tr=ta.TRANGE(o); hh=h.rolling(14).max(); ll=l.rolling(14).min()
X['chop14']=100*np.log10(tr.rolling(14).sum()/(hh-ll).where(lambda x:x>0,np.nan))/np.log10(14)
X['rsi14']=ta.RSI(o,timeperiod=14)
ema20=ta.EMA(o,timeperiod=20); ema50=ta.EMA(o,timeperiod=50)
X['ema_gap_pct']=(ema20-ema50)/c*100
X['dist_kijun_atr']=(c-kj)/ta.ATR(o,timeperiod=14)
X['cloud_thick_pct']=(ct-pd.concat([sa.shift(26),sb.shift(26)],axis=1).min(axis=1))/c*100
X['vol_z50']=(v-v.rolling(50).mean())/v.rolling(50).std()
X['ret_5']=c.pct_change(5)*100
X['dow']=o.index.dayofweek
X['hour']=o.index.hour
X['bars_above_cloud']=pd.Series(gate,index=o.index).groupby((~pd.Series(gate,index=o.index)).cumsum()).cumcount()

m_all=np.isfinite(outcome)&X.notna().all(axis=1).to_numpy()
is_train=(o.index>='2024-01-01')&(o.index<'2026-01-01')&m_all
is_hold=(o.index>='2026-01-01')&(o.index<'2026-07-01')&m_all
print(f'long-сетапов: train(2024-25)={is_train.sum()}  holdout(2026H1)={is_hold.sum()}')
print(f'базовый WR train: {outcome[is_train].mean()*100:.1f}%   holdout: {outcome[is_hold].mean()*100:.1f}%')
print()

clf=DecisionTreeClassifier(max_depth=3,min_samples_leaf=400,random_state=42)
clf.fit(X[is_train],outcome[is_train])
print('='*88); print('ДЕРЕВО (train 2024-2025, глубина 3, min_leaf 400)'); print('='*88)
print(export_text(clf,feature_names=list(X.columns),show_weights=True))

# --- листья: WR на train и holdout ---
lt=clf.apply(X[is_train]); lh=clf.apply(X[is_hold])
print('='*88); print('ЛИСТЬЯ: WR train -> WR holdout (проверка переноса)'); print('='*88)
print(f"{'лист':>5s} {'n_train':>8s} {'WR_train':>9s} {'n_hold':>7s} {'WR_hold':>8s} {'перенос':>9s}")
rows=[]
for leaf in sorted(set(lt)):
    mt=lt==leaf; mh=lh==leaf
    wt=outcome[is_train][mt].mean()*100
    wh=outcome[is_hold][mh].mean()*100 if mh.sum()>20 else np.nan
    ok='ДА' if (np.isfinite(wh) and (wt-50)*(wh-50)>0) else ('нет' if np.isfinite(wh) else '-')
    print(f'{leaf:5d} {mt.sum():8d} {wt:8.1f}% {mh.sum():7d} {wh:7.1f}% {ok:>9s}')
    rows.append((leaf,mt.sum(),wt,mh.sum(),wh))
print()
base_t=outcome[is_train].mean()*100
print(f'(базовый WR train {base_t:.1f}% — лист интересен, если заметно отклоняется И перенос ДА)')
