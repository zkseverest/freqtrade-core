'''Разбивка эффекта листьев дерева ПО ГОДАМ — объясняет, почему IC-критерий не прошёл.'''
import numpy as np, pandas as pd, talib.abstract as ta
from sklearn.tree import DecisionTreeClassifier
DATA='/freqtrade/user_data/data/binance/futures/ETH_USDT_USDT-1h-futures.feather'
SL,TP,H=1.5,3.75,24
o=pd.read_feather(DATA); o['date']=pd.to_datetime(o['date']).dt.tz_localize(None)
o=o.set_index('date').sort_index()
c,h,l,v=o['close'],o['high'],o['low'],o['volume']
tk=(h.rolling(9).max()+l.rolling(9).min())/2; kj=(h.rolling(26).max()+l.rolling(26).min())/2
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
    if ti<si: R[t]=rr; outcome[t]=1
    elif si<=H: R[t]=-1.0; outcome[t]=0
    else:
        r=float(np.clip((close[t+H]-e)/risk,-1.0,rr)); R[t]=r; outcome[t]=1 if r>0 else 0
X=pd.DataFrame(index=o.index)
X['atr_pct']=(ta.ATR(o,timeperiod=14)/c*100); X['adx14']=ta.ADX(o,timeperiod=14)
trg=ta.TRANGE(o); hh=h.rolling(14).max(); ll=l.rolling(14).min()
X['chop14']=100*np.log10(trg.rolling(14).sum()/(hh-ll).where(lambda x:x>0,np.nan))/np.log10(14)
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
clf=DecisionTreeClassifier(max_depth=3,min_samples_leaf=400,random_state=42).fit(X[tr_m],outcome[tr_m])
leaves=clf.apply(X[m]); idx=o.index[m]; oc=outcome[m]; Rm=R[m]
Y={'2024':('2024-01-01','2025-01-01'),'2025':('2025-01-01','2026-01-01'),'2026H1':('2026-01-01','2026-07-01')}
print('='*92); print('ЭФФЕКТ ЛИСТЬЕВ ПО ГОДАМ (lift WR в п.п. к базе ГОДА, и средний R)'); print('='*92)
print(f"{'лист':>4s} | " + ' | '.join(f'{y:>22s}' for y in Y))
for leaf in sorted(set(leaves)):
    cells=[]
    for y,(d0,d1) in Y.items():
        ym=(idx>=d0)&(idx<d1); base=oc[ym].mean()*100
        s=ym&(leaves==leaf)
        if s.sum()>=25:
            cells.append(f'n={s.sum():4d} lift{oc[s].mean()*100-base:+5.1f} R{Rm[s].mean():+6.3f}')
        else:
            cells.append(f'{"мало (n="+str(s.sum())+")":>22s}')
    print(f'{leaf:4d} | ' + ' | '.join(cells))
print()
print('база WR по годам: ' + ', '.join(f'{y}={oc[(idx>=d0)&(idx<d1)].mean()*100:.1f}%' for y,(d0,d1) in Y.items()))
