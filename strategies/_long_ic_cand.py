'''ПРЕДРЕГИСТРАЦИЯ + проверка кандидатов long-интеракций.

Пороги ЗАФИКСИРОВАНЫ деревом на train 2024-2025 (в этом скрипте НЕ подбираются):
  cloud_thick_pct = 0.90 %   (лист 7 vs 8)
  chop14          = 35.24    (граница пилы/тренда)
Проверяемая гипотеза (из переносимых листьев 7/8): в ПИЛЕ тонкое облако лучше толстого.
Лист 5 (chop<=35.24 = тренд) ИНВЕРТИРОВАЛСЯ -> в кандидаты НЕ берём, фиксируем как ловушку.

Формы: перцентильные ранги (конвенция fl_interactions, шкало-стабильны) + бинарный карман.
Критерий приёмки тот же, что у отбора признаков: знак IC стабилен 2024<->2025 И |IC|>=пола,
ПЛЮС дополнительно смотрим 2026 (holdout, в решении не участвует).
'''
import numpy as np, pandas as pd, talib.abstract as ta
from scipy.stats import spearmanr

DATA='/freqtrade/user_data/data/binance/futures/ETH_USDT_USDT-1h-futures.feather'
SL,TP,H=1.5,3.75,24; WIN=200; FLOOR=0.0348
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
n=len(o); rr=TP/SL; R=np.full(n,np.nan)
for t in range(n-H):
    if not gate[t]: continue
    a=atr[t]
    if not np.isfinite(a) or a<=0: continue
    e=close[t]; risk=SL*a
    hi=high[t+1:t+H+1]; lo=low[t+1:t+H+1]
    tp_h=hi>=e+TP*a; sl_h=lo<=e-risk
    ti=int(np.argmax(tp_h)) if tp_h.any() else H+1
    si=int(np.argmax(sl_h)) if sl_h.any() else H+1
    R[t]=rr if ti<si else (-1.0 if si<=H else float(np.clip((close[t+H]-e)/risk,-1.0,rr)))
def rank(s): return s.rolling(WIN,min_periods=30).rank(pct=True)
thick=(ctop-cbot)/c*100
trg=ta.TRANGE(o); hh=h.rolling(14).max(); ll=l.rolling(14).min()
chop=100*np.log10(trg.rolling(14).sum()/(hh-ll).where(lambda x:x>0,np.nan))/np.log10(14)
r_thin=1.0-rank(thick); r_chop=rank(chop)
C={}
C['i_long_thin_chop']   = r_thin*r_chop                       # тонкое облако В ПИЛЕ (лист 7)
C['i_long_thin']        = r_thin                              # контроль: тонкое облако само по себе
C['i_long_chop']        = r_chop                              # контроль: пила сама по себе
C['i_long_pocket7']     = ((thick<=0.90)&(chop>35.24)).astype(float)   # бинарный карман листа 7
C['i_long_thin_x_notmon']= r_thin*(o.index.dayofweek>0).astype(float)  # тонкое облако вне пн
Y={'2024':('2024-01-01','2025-01-01'),'2025':('2025-01-01','2026-01-01'),'2026H1':('2026-01-01','2026-07-01')}
print('='*96)
print(f'КАНДИДАТЫ long-интеракций: IC(Spearman) к R-метке на long-барах. Пол |IC|={FLOOR}')
print('='*96)
print(f"{'кандидат':26s} {'IC2024':>9s} {'IC2025':>9s} {'знак ст.':>9s} {'min|IC|':>8s} {'|IC|>пол':>9s} {'IC2026*':>9s}")
res={}
for nm,ser in C.items():
    x=np.asarray(ser,dtype=float); ics={}
    for y,(d0,d1) in Y.items():
        m=(o.index>=d0)&(o.index<d1)&np.isfinite(R)&np.isfinite(x)
        ics[y]=spearmanr(x[m],R[m])[0] if m.sum()>40 and np.nanstd(x[m])>0 else np.nan
    st=np.sign(ics['2024'])==np.sign(ics['2025'])
    mn=min(abs(ics['2024']),abs(ics['2025']))
    ok=st and mn>=FLOOR
    res[nm]=(ics,ok)
    print(f"{nm:26s} {ics['2024']:9.4f} {ics['2025']:9.4f} {('ДА' if st else 'нет'):>9s} {mn:8.4f} {('ДА' if ok else 'нет'):>9s} {ics['2026H1']:9.4f}")
print()
print('* 2026H1 показан СПРАВОЧНО — в критерий отбора не входит (holdout).')
print()
print('ПРОШЛИ КРИТЕРИЙ:', [k for k,(_,ok) in res.items() if ok] or 'НЕТ НИ ОДНОГО')
