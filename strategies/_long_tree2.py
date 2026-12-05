'''Пересчёт листьев ОТНОСИТЕЛЬНО БАЗОВОГО WR (а не 50%) + проверка переноса на holdout.'''
import numpy as np, pandas as pd
import talib.abstract as ta
from sklearn.tree import DecisionTreeClassifier

DATA='/freqtrade/user_data/data/binance/futures/ETH_USDT_USDT-1h-futures.feather'
SL,TP,H=1.5,3.75,24
o=pd.read_feather(DATA); o['date']=pd.to_datetime(o['date']).dt.tz_localize(None)
o=o.set_index('date').sort_index()
c,h,l,v=o['close'],o['high'],o['low'],o['volume']
tk=(h.rolling(9).max()+l.rolling(9).min())/2
kj=(h.rolling(26).max()+l.rolling(26).min())/2
sa=(tk+kj)/2; sb=(h.rolling(52).max()+l.rolling(52).min())/2
ctop=pd.concat([sa.shift(26),sb.shift(26)],axis=1).max(axis=1)
cbot=pd.concat([sa.shift(26),sb.shift(26)],axis=1).min(axis=1)
gate=((c>ctop)&(tk>kj)&(c>c.shift(26))).fillna(False).to_numpy(bool)
atr=ta.ATR(o,timeperiod=14).to_numpy(float)
close,high,low=c.to_numpy(float),h.to_numpy(float),l.to_numpy(float)
n=len(o); rr=TP/SL; outcome=np.full(n,np.nan); R=np.full(n,np.nan)
for t in range(n-H):
    if not gate[t]: continue
    a=atr[t]
    if not np.isfinite(a) or a<=0: continue
    e=close[t]; risk=SL*a
    hi=high[t+1:t+H+1]; lo=low[t+1:t+H+1]
    tp_h=hi>=e+TP*a; sl_h=lo<=e-risk
    ti=int(np.argmax(tp_h)) if tp_h.any() else H+1
    si=int(np.argmax(sl_h)) if sl_h.any() else H+1
    if ti<si:    R[t]=rr; outcome[t]=1
    elif si<=H:  R[t]=-1.0; outcome[t]=0
    else:
        r=float(np.clip((close[t+H]-e)/risk,-1.0,rr)); R[t]=r; outcome[t]=1 if r>0 else 0
X=pd.DataFrame(index=o.index)
X['atr_pct']=(ta.ATR(o,timeperiod=14)/c*100); X['adx14']=ta.ADX(o,timeperiod=14)
tr=ta.TRANGE(o); hh=h.rolling(14).max(); ll=l.rolling(14).min()
X['chop14']=100*np.log10(tr.rolling(14).sum()/(hh-ll).where(lambda x:x>0,np.nan))/np.log10(14)
X['rsi14']=ta.RSI(o,timeperiod=14)
X['ema_gap_pct']=(ta.EMA(o,timeperiod=20)-ta.EMA(o,timeperiod=50))/c*100
X['dist_kijun_atr']=(c-kj)/ta.ATR(o,timeperiod=14)
X['cloud_thick_pct']=(ctop-cbot)/c*100
X['vol_z50']=(v-v.rolling(50).mean())/v.rolling(50).std()
X['ret_5']=c.pct_change(5)*100
X['dow']=o.index.dayofweek; X['hour']=o.index.hour
X['bars_above_cloud']=pd.Series(gate,index=o.index).groupby((~pd.Series(gate,index=o.index)).cumsum()).cumcount()
m=np.isfinite(outcome)&X.notna().all(axis=1).to_numpy()
tr_m=(o.index>='2024-01-01')&(o.index<'2026-01-01')&m
ho_m=(o.index>='2026-01-01')&(o.index<'2026-07-01')&m
clf=DecisionTreeClassifier(max_depth=3,min_samples_leaf=400,random_state=42).fit(X[tr_m],outcome[tr_m])
bt=outcome[tr_m].mean()*100; bh=outcome[ho_m].mean()*100
lt=clf.apply(X[tr_m]); lh=clf.apply(X[ho_m])
Rt=R[tr_m]; Rh=R[ho_m]
print('='*104)
print(f'ЛИСТЬЯ vs БАЗА (train WR {bt:.1f}%, holdout WR {bh:.1f}%) — lift в п.п. и средний R')
print('='*104)
print(f"{'лист':>4s} {'n_tr':>6s} {'WR_tr':>7s} {'lift_tr':>8s} {'R_tr':>7s} | {'n_ho':>5s} {'WR_ho':>7s} {'lift_ho':>8s} {'R_ho':>7s} | {'вердикт':>12s}")
for leaf in sorted(set(lt)):
    a=lt==leaf; b=lh==leaf
    wt=outcome[tr_m][a].mean()*100; rt=Rt[a].mean()
    if b.sum()>=20:
        wh=outcome[ho_m][b].mean()*100; rh=Rh[b].mean()
        lt_=wt-bt; lh_=wh-bh
        if lt_*lh_>0 and abs(lt_)>=2: verdict='ПЕРЕНОС' if lt_>0 else 'перенос(-)'
        elif lt_*lh_<0 and abs(lt_)>=2: verdict='ИНВЕРСИЯ'
        else: verdict='слабо'
        print(f'{leaf:4d} {a.sum():6d} {wt:6.1f}% {lt_:+7.1f} {rt:+7.3f} | {b.sum():5d} {wh:6.1f}% {lh_:+7.1f} {rh:+7.3f} | {verdict:>12s}')
    else:
        print(f'{leaf:4d} {a.sum():6d} {wt:6.1f}% {wt-bt:+7.1f} {rt:+7.3f} | {b.sum():5d} {"мало":>7s} {"-":>8s} {"-":>7s} | {"н/д":>12s}')
