"""IC по годам для M5 (классификатор на metaRi-фичах: P(tp) vs realized R H=24)
и M7 (MAE-голова H=12: pred vs realized adverse excursion H=12). Паттерн-бары.
Шаблон — meta_ic_by_year.py (журнал IchimokuFreqAI, правило «IC до денежного свипа»).
"""
import glob

import numpy as np
import pandas as pd
import talib.abstract as ta
from scipy.stats import spearmanr

DATA = "/freqtrade/user_data/data/binance/futures/ETH_USDT_USDT-1h-futures.feather"
H, SLM, TPM = 24, 1.5, 3.0
RR = TPM / SLM
K_MAE = 12  # горизонт MAE-метки M7

o = pd.read_feather(DATA)
o["date"] = pd.to_datetime(o["date"]).dt.tz_localize(None)
c, h, l = o["close"], o["high"], o["low"]
tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
sa, sb = (tenkan + kijun) / 2, (h.rolling(52).max() + l.rolling(52).min()) / 2
ctop = pd.concat([sa.shift(26), sb.shift(26)], axis=1).max(axis=1)
cbot = pd.concat([sa.shift(26), sb.shift(26)], axis=1).min(axis=1)
gl = ((c > ctop) & (tenkan > kijun) & (c > c.shift(26))).fillna(False).to_numpy()
gs = ((c < cbot) & (tenkan < kijun) & (c < c.shift(26))).fillna(False).to_numpy()

n = len(o)
close, high, low = c.to_numpy(float), h.to_numpy(float), l.to_numpy(float)
atr = ta.ATR(o, timeperiod=14).to_numpy(float)
ema20 = ta.EMA(o, timeperiod=20)
ema_dir = np.where(pd.Series(ema20).diff(3).fillna(0.0).to_numpy() >= 0, 1.0, -1.0)

# realized мета-исход H=24 (только паттерн-бары) и realized MAE H=12 (везде, метим паттерн)
lab_meta = np.full(n, np.nan)
lab_mae = np.full(n, np.nan)
is_pattern = gl | gs
for t in range(n - H):
    a = atr[t]
    if not np.isfinite(a) or a <= 0:
        continue
    entry, risk = close[t], SLM * a
    # MAE H=12 (направление: гейт, иначе EMA)
    is_long = gl[t] if is_pattern[t] else (ema_dir[t] > 0)
    if t < n - K_MAE:
        if is_long:
            adverse = entry - low[t + 1:t + K_MAE + 1].min()
        else:
            adverse = high[t + 1:t + K_MAE + 1].max() - entry
        lab_mae[t] = max(0.0, adverse) / risk
    # мета-исход только на паттерн-барах
    if not is_pattern[t]:
        continue
    hi, lo = high[t + 1:t + H + 1], low[t + 1:t + H + 1]
    if gl[t]:
        tph, slh = hi >= entry + TPM * a, lo <= entry - risk
        endr = (close[t + H] - entry) / risk
    else:
        tph, slh = lo <= entry - TPM * a, hi >= entry + risk
        endr = (entry - close[t + H]) / risk
    ti = int(np.argmax(tph)) if tph.any() else H + 1
    si = int(np.argmax(slh)) if slh.any() else H + 1
    lab_meta[t] = RR if ti < si else (-1.0 if si <= H else float(np.clip(endr, -1.0, RR)))
o["realized_meta"] = lab_meta
o["realized_mae"] = lab_mae
o["is_pattern"] = is_pattern
oi = o.set_index("date")


def preds(ident: str) -> pd.DataFrame:
    fs = sorted(glob.glob(f"/freqtrade/user_data/models/{ident}/backtesting_predictions/*.feather"))
    if not fs:
        return pd.DataFrame()
    df = pd.concat([pd.read_feather(f) for f in fs], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    return df.set_index("date")


print("=== M5: mCri (классификатор на metaRi-фичах) — IC(P(tp), realized R) на паттерн-барах ===")
for p in ["2024", "solo", "oos26"]:
    df = preds(f"ichimoku1h_mCri_{p}")
    if df.empty or "tp" not in df.columns:
        print(f"{p}: нет предсказаний/колонки tp {list(df.columns)[:6] if not df.empty else ''}")
        continue
    j = df[["tp"]].join(oi[["realized_meta"]], how="inner").dropna()
    ic, _ = spearmanr(j["tp"], j["realized_meta"])
    print(f"{p:6s} IC={ic:+.3f}  n={len(j)}")

print("\n=== M7: maeh12 — IC(pred &-mae, realized MAE H=12) на паттерн-барах ===")
for p in ["2024", "solo", "oos26"]:
    df = preds(f"ichimoku1h_maeh12_{p}")
    if df.empty or "&-mae" not in df.columns:
        print(f"{p}: нет предсказаний/колонки &-mae")
        continue
    j = df[["&-mae"]].join(oi[["realized_mae", "is_pattern"]], how="inner")
    j = j[j["is_pattern"]].dropna(subset=["&-mae", "realized_mae"])
    ic, _ = spearmanr(j["&-mae"], j["realized_mae"])
    # квантили предсказаний — калибровка вето
    q = j["&-mae"].quantile([0.1, 0.5, 0.9]).round(3).tolist()
    print(f"{p:6s} IC={ic:+.3f}  n={len(j)}  pred q10/50/90={q}")
