'''Поиск ячеек с PF>=1.5 на ВСЕХ трёх периодах: стиль входа x порог x MAE-вето.
onset = вход только на ПЕРВОМ баре включения Ишимоку-состояния (не всю полосу).
Мотив: журнал, парадокс сторон — «эдж живёт в редких СВЕЖИХ эпизодах состояния».
Стиль входа метку НЕ меняет -> свипается офлайн на готовых предсказаниях.
Решение по 2024+2025; 2026H1 показывается, но в выбор не входит.
'''
import glob
import numpy as np, pandas as pd, talib.abstract as ta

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
g=((c>ctop)&(tk>kj)&(c>c.shift(26))).fillna(False)
onset=(g & ~g.shift(1,fill_value=False))
pull=(g & (l<=kj) & (c>kj))
o['g']=g.values; o['onset']=onset.values; o['pull']=pull.values; o['bar_i']=np.arange(len(o))
atr=ta.ATR(o,timeperiod=14).to_numpy(float)
close,high,low=c.to_numpy(float),h.to_numpy(float),l.to_numpy(float); n=len(o); RR=TPM/SLM
def sim(t):
    a=atr[t]
    if not np.isfinite(a) or a<=0 or t+H>=n: return None
    e=close[t]; risk=SLM*a
    hi=high[t+1:t+H+1]; lo=low[t+1:t+H+1]
    tp=hi>=e+TPM*a; sl=lo<=e-risk
    ti=int(np.argmax(tp)) if tp.any() else H+1
    si=int(np.argmax(sl)) if sl.any() else H+1
    if ti<si: return RR,t+1+ti
    if si<=H: return -1.0,t+1+si
    return float(np.clip((close[t+H]-e)/risk,-1.0,RR)),t+H
P={}
for y,ident in PK.items():
    fs=sorted(glob.glob(f'/freqtrade/user_data/models/{ident}/backtesting_predictions/*.feather'))
    df=pd.concat([pd.read_feather(f) for f in fs],ignore_index=True)
    df['date']=pd.to_datetime(df['date']).dt.tz_localize(None); df=df.set_index('date')
    d0,d1=RG[y]
    base=o[(o.index>=d0)&(o.index<d1)][['g','onset','pull','bar_i']]
    P[y]=base.join(df[['&-trend_slope','&-mae']],how='inner').dropna()
def run(y,style,thr,mv):
    j=P[y]; j=j[j[style]] if style!='state' else j[j['g']]
    k=j[(j['&-trend_slope']>thr)&((j['&-mae']<mv) if mv else True)]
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
    pf=pos/neg if neg>0 else (float('inf') if pos>0 else 0.0)
    return pos-neg,pf,cnt
print('='*104)
print('ЯЧЕЙКИ С PF>=1.5 НА ВСЕХ ТРЁХ ПЕРИОДАХ (стиль x порог x MAE-вето)')
print('='*104)
found=[]
for style in ('state','onset','pull'):
    for thr in (-0.4,-0.3,-0.2,-0.1,0.0,0.1,0.2,0.3,0.4,0.5):
        for mv in (0.7,0.8,0.9,1.0,1.1,None):
            res={y:run(y,style,thr,mv) for y in PK}
            if all(res[y][1]>=1.5 for y in PK) and all(res[y][2]>=8 for y in PK):
                s=sum(res[y][0] for y in ('2024','2025'))
                found.append((s,style,thr,mv,res))
if not found:
    print('НЕТ ни одной ячейки с PF>=1.5 на всех трёх при n>=8')
else:
    found.sort(reverse=True, key=lambda x:x[0])
    print(f"{'стиль':>6s} {'порог':>6s} {'MAE':>5s} | "+' | '.join(f'{y:>20s}' for y in PK)+' | сум24+25')
    for s,style,thr,mv,res in found[:15]:
        mvs='off' if mv is None else f'{mv:.1f}'
        cells=' | '.join(f'R{res[y][0]:+6.1f} PF{res[y][1]:5.2f} n{res[y][2]:3d}' for y in PK)
        print(f'{style:>6s} {thr:6.2f} {mvs:>5s} | {cells} | {s:+8.1f}')
print()
print('--- для сравнения: лучшие по PF-минимуму (без порога 1.5) ---')
allc=[]
for style in ('state','onset','pull'):
    for thr in (-0.4,-0.2,0.0,0.2,0.4):
        for mv in (0.8,0.9,1.0,None):
            res={y:run(y,style,thr,mv) for y in PK}
            if all(res[y][2]>=8 for y in PK):
                allc.append((min(res[y][1] for y in PK),style,thr,mv,res))
allc.sort(reverse=True,key=lambda x:x[0])
for mn,style,thr,mv,res in allc[:8]:
    mvs='off' if mv is None else f'{mv:.1f}'
    cells=' | '.join(f'R{res[y][0]:+6.1f} PF{res[y][1]:5.2f} n{res[y][2]:3d}' for y in PK)
    print(f'{style:>6s} {thr:6.2f} {mvs:>5s} | {cells} | minPF {mn:.2f}')
