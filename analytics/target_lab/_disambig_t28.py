"""Разводка T28: IC (screen) vs DA (знак) для топ-групп — детектор vol-конфаунда.
IC высокий + DA≈base_rate → «сигнал» = магнитуда/vol, не сторона. DA>base_rate робастно → направление.
Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._disambig_t28"""
from __future__ import annotations
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from xgboost import XGBRegressor
from feature_lab.core.pipeline import build_all_groups
from target_lab.core.data import load_feather
from target_lab.targets import trend_scanning

USER="/home/dev/trade/user-data-ai"; PAIR="ETH/USDT:USDT"; TR="20240101-20260630"
df=load_feather(USER,"binance",PAIR,"1h","futures",TR)
idx=df.index
# те же периоды, что screen_v2 P2 (самый честный forward): train 2024+2025 → test 2026H1
tr=(idx>="2024-01-01")&(idx<"2026-01-01"); te=(idx>="2026-01-01")&(idx<"2026-07-01")
H=48
y=trend_scanning.compute(df)                       # таргет T28
fut_ret=np.log(df["close"].shift(-H)/df["close"])  # чистый будущий ход (знак = торгуемая сторона)
sign_fut=np.sign(fut_ret)

GROUPS=["smart_money","volume","macd_extended","prediction_proxy","microstructure",  # топ T28
        "volatility","momentum","time_features"]                                       # контроли
def fit(group):
    raw,_=build_all_groups(df,[group]); X=raw.replace([np.inf,-np.inf],np.nan)
    ok=y.notna()
    tri=X.index[tr&ok]; tri=tri[:-H]                # anti overlap
    tei=X.index[te&ok&sign_fut.notna()]
    if len(tri)<300 or len(tei)<100: return None
    m=XGBRegressor(n_estimators=200,max_depth=4,subsample=0.8,colsample_bytree=0.8,
                   learning_rate=0.05,tree_method="hist",random_state=42,n_jobs=4,verbosity=0)
    m.fit(X.loc[tri],y.loc[tri]); pred=m.predict(X.loc[tei])
    ic=spearmanr(pred,y.loc[tei]).correlation
    sp=np.sign(pred); sf=sign_fut.loc[tei].values
    mask=sp!=0
    da=float((sp[mask]==sf[mask]).mean())
    return ic,da
# base rate: доля «вверх» на тесте (DA наивного «всегда лонг»)
base=float((sign_fut[te].dropna()>0).mean()); base=max(base,1-base)
print(f"### РАЗВОДКА T28 (test 2026H1, H={H}ч). base_rate(всегда одна сторона) DA={base:.3f}")
print(f"{'группа':18s}{'IC(trend_scan)':>16s}{'DA(знак буд.хода)':>20s}   вывод")
for g in GROUPS:
    r=fit(g)
    if r is None: print(f"{g:18s}  n/a"); continue
    ic,da=r
    verdict="vol-конфаунд (DA≈base)" if da<=base+0.02 else ("★ направление" if da>=base+0.04 else "погранично")
    print(f"{g:18s}{ic:>16.3f}{da:>20.3f}   {verdict}")
