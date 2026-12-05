'''РЕВИЗИЯ long-only: (1) учится ли модель (IC по годам), (2) СВИП ПОРОГА — пропущенный шаг.

Свип офлайн на сохранённых предсказаниях, с ЧЕСТНОЙ последовательной блокировкой
(max_open_trades=1): после входа следующий вход возможен только после выхода.
Барьеры как в конфиге: SL 1.5 / TP 3.75 x ATR14, тайм-экзит 36ч.
⚠️ Скрин оптимистичнее money-прогона (журнал) -> служит ТОЛЬКО для поиска плато,
   финальные ячейки обязательно money-прогоном.
'''
import glob
import numpy as np, pandas as pd, talib.abstract as ta
from scipy.stats import spearmanr

DATA='/freqtrade/user_data/data/binance/futures/ETH_USDT_USDT-1h-futures.feather'
SLM,TPM,H=1.5,3.75,36
PK={'2024':'ichi_long_v3_2024','2025':'ichi_long_v3_solo','2026H1':'ichi_long_v3_oos26'}
RG={'2024':('2024-01-01','2025-01-01'),'2025':('2025-01-01','2026-01-01'),'2026H1':('2026-01-01','2026-07-01')}

o=pd.read_feather(DATA); o['date']=pd.to_datetime(o['date']).dt.tz_localize(None)
o=o.set_index('date').sort_index()
c,h,l=o['close'],o['high'],o['low']
tk=(h.rolling(9).max()+l.rolling(9).min())/2; kj=(h.rolling(26).max()+l.rolling(26).min())/2
sa=(tk+kj)/2; sb=(h.rolling(52).max()+l.rolling(52).min())/2
ctop=pd.concat([sa.shift(26),sb.shift(26)],axis=1).max(axis=1)
gate=((c>ctop)&(tk>kj)&(c>c.shift(26))).fillna(False)
o['gate']=gate.values; o['bar_i']=np.arange(len(o))
atr=ta.ATR(o,timeperiod=14).to_numpy(float)
close,high,low=c.to_numpy(float),h.to_numpy(float),l.to_numpy(float)
n=len(o); RR=TPM/SLM

def sim(t):
    a=atr[t]
    if not np.isfinite(a) or a<=0 or t+H>=n: return None
    e=close[t]; risk=SLM*a
    hi=high[t+1:t+H+1]; lo=low[t+1:t+H+1]
    tp_h=hi>=e+TPM*a; sl_h=lo<=e-risk
    ti=int(np.argmax(tp_h)) if tp_h.any() else H+1
    si=int(np.argmax(sl_h)) if sl_h.any() else H+1
    if ti<si: return RR, t+1+ti
    if si<=H: return -1.0, t+1+si
    return float(np.clip((close[t+H]-e)/risk,-1.0,RR)), t+H

P={}
print('='*70); print('(1) УЧИТСЯ ЛИ МОДЕЛЬ: IC предсказания к факту на long-барах'); print('='*70)
for y,ident in PK.items():
    fs=sorted(glob.glob(f'/freqtrade/user_data/models/{ident}/backtesting_predictions/*.feather'))
    if not fs: print(y,'нет предсказаний'); continue
    df=pd.concat([pd.read_feather(f) for f in fs],ignore_index=True)
    df['date']=pd.to_datetime(df['date']).dt.tz_localize(None); df=df.set_index('date')
    d0,d1=RG[y]
    base=o[(o.index>=d0)&(o.index<d1)][['gate','bar_i']]
    j=base.join(df[['&-trend_slope','&-mae']],how='inner').dropna()
    j=j[j['gate']]
    real=[]
    for i in j['bar_i']:
        r=sim(int(i)); real.append(r[0] if r else np.nan)
    j=j.assign(real=real).dropna()
    ic=spearmanr(j['&-trend_slope'],j['real'])[0]
    P[y]=j
    q=np.percentile(j['&-trend_slope'],[10,25,50,75,90])
    print(f'{y}: n={len(j):5d}  IC={ic:+.4f}  pred: p10 {q[0]:.3f} p25 {q[1]:.3f} med {q[2]:.3f} p75 {q[3]:.3f} p90 {q[4]:.3f}')

print()
print('='*94); print('(2) СВИП ПОРОГА meta_min_r (честная блокировка, MAE-вето 1.0) — ПРОПУЩЕННЫЙ ШАГ'); print('='*94)
print(f"{'порог':>7s} | "+' | '.join(f'{y:>22s}' for y in PK))
for thr in [-0.6,-0.5,-0.4,-0.3,-0.2,-0.1,0.0,0.1,0.2,0.3]:
    cells=[]
    for y in PK:
        if y not in P: cells.append(f'{"-":>22s}'); continue
        j=P[y]
        k=j[(j['&-trend_slope']>thr)&(j['&-mae']<1.0)]
        pos=neg=0.0; cnt=0; busy=-1
        for i in k['bar_i']:
            t=int(i)
            if t<=busy: continue
            r=sim(t)
            if not r: continue
            cnt+=1
            if r[0]>0: pos+=r[0]
            else: neg+=-r[0]
            busy=r[1]
        pf=pos/neg if neg>0 else float('inf')
        cells.append(f'R{pos-neg:+7.1f} PF{pf:5.2f} n{cnt:4d}')
    print(f'{thr:7.2f} | '+' | '.join(cells))

print()
print('='*100)
print('(3) 2D-СВИП: meta_min_r x mae_veto_max — ищем ПЛАТО (решение только по 2024+2025)')
print('='*100)
hdr=f"{'meta':>6s} {'mae':>5s} | "+' | '.join(f'{y:>20s}' for y in PK)+' |  сумма24+25'
print(hdr)
best=[]
for thr in [-0.4,-0.3,-0.2,-0.1,0.0,0.1]:
    for mv in [0.7,0.8,0.9,1.0,1.1,99.0]:
        cells=[]; s2425=0.0; ok=True
        for y in PK:
            j=P[y]; k=j[(j['&-trend_slope']>thr)&(j['&-mae']<mv)]
            pos=neg=0.0; cnt=0; busy=-1
            for i in k['bar_i']:
                t=int(i)
                if t<=busy: continue
                r=sim(t)
                if not r: continue
                cnt+=1
                if r[0]>0: pos+=r[0]
                else: neg+=-r[0]
                busy=r[1]
            pf=pos/neg if neg>0 else float('inf')
            cells.append(f'R{pos-neg:+6.1f} PF{pf:5.2f} n{cnt:3d}')
            if y in ('2024','2025'): s2425+=pos-neg
        mvs='off' if mv>50 else f'{mv:.1f}'
        print(f'{thr:6.2f} {mvs:>5s} | '+' | '.join(cells)+f' | {s2425:+11.1f}')
