"""IC Stage-2 меты каскада по годам (pred &-trend_slope vs realized R H=24, паттерн-бары).
Репер — metaRi (плоская мета на тех же фичах): IC 0.050/0.129/−0.002.
"""
import glob

import numpy as np
import pandas as pd
import talib.abstract as ta
from scipy.stats import spearmanr

DATA = "/freqtrade/user_data/data/binance/futures/ETH_USDT_USDT-1h-futures.feather"
H, SLM, TPM = 24, 1.5, 3.0
RR = TPM / SLM

o = pd.read_feather(DATA)
o["date"] = pd.to_datetime(o["date"]).dt.tz_localize(None)
c, h, l = o["close"], o["high"], o["low"]
tk = (h.rolling(9).max() + l.rolling(9).min()) / 2
kj = (h.rolling(26).max() + l.rolling(26).min()) / 2
sa, sb = (tk + kj) / 2, (h.rolling(52).max() + l.rolling(52).min()) / 2
ct = pd.concat([sa.shift(26), sb.shift(26)], axis=1).max(axis=1)
cb = pd.concat([sa.shift(26), sb.shift(26)], axis=1).min(axis=1)
gl = ((c > ct) & (tk > kj) & (c > c.shift(26))).fillna(False).to_numpy()
gs = ((c < cb) & (tk < kj) & (c < c.shift(26))).fillna(False).to_numpy()
n = len(o)
close, high, low = c.to_numpy(float), h.to_numpy(float), l.to_numpy(float)
atr = ta.ATR(o, timeperiod=14).to_numpy(float)
lab = np.full(n, np.nan)
for t in range(n - H):
    if not (gl[t] or gs[t]):
        continue
    a = atr[t]
    if not np.isfinite(a) or a <= 0:
        continue
    e, rk = close[t], SLM * a
    hi, lo = high[t + 1:t + H + 1], low[t + 1:t + H + 1]
    if gl[t]:
        tph, slh = hi >= e + TPM * a, lo <= e - rk
        er = (close[t + H] - e) / rk
    else:
        tph, slh = lo <= e - TPM * a, hi >= e + rk
        er = (e - close[t + H]) / rk
    ti = int(np.argmax(tph)) if tph.any() else H + 1
    si = int(np.argmax(slh)) if slh.any() else H + 1
    lab[t] = RR if ti < si else (-1.0 if si <= H else float(np.clip(er, -1.0, RR)))
o["realized"] = lab
oi = o.set_index("date")

print("Stage-2 мета — IC по годам (паттерн-бары), волна 1:")
for ident_t in ["k1", "k2", "k4", "c0"]:
  print(f"--- {ident_t} ---")
  for p in ["2024", "solo", "oos26"]:
    fs = sorted(glob.glob(f"/freqtrade/user_data/models/ichimoku1h_{ident_t}_{p}/backtesting_predictions/*.feather"))
    if not fs:
        print(f"{p}: нет predictions")
        continue
    df = pd.concat([pd.read_feather(f) for f in fs], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    j = df.set_index("date")[["&-trend_slope"]].join(oi[["realized"]], how="inner").dropna()
    ic, _ = spearmanr(j["&-trend_slope"], j["realized"])
    q = j["&-trend_slope"].quantile([0.5, 0.9]).round(3).tolist()
    print(f"{p:6s} IC={ic:+.3f}  n={len(j)}  pred q50/q90={q}")
