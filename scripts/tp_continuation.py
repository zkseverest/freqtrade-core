"""Диагностика RR: сколько цена проходит ПОСЛЕ достижения тейка 3.0×ATR + офлайн-свип
множителя тейка на РЕАЛЬНО отобранных гибридом барах (мета>0.6 & MAE12<1.0).

Вопрос пользователя (2026-07-17): не занижен ли тейк 2:1 — если отобранные моделью
входы предсказывают трендовые движения, больший тейк может поднять прибыль без потери PF.

Часть 1: для входов, дошедших до TP 3.0×ATR, — максимальный ход ДАЛЬШЕ (в R) и доля,
         дошедшая бы до 3.75 (RR 2.5) и 4.5 (RR 3.0).
Часть 2: честная симуляция сделки с разными TP × горизонтами тайм-экзита,
         с последовательной блокировкой (max_open_trades=1).
⚠️ Предсказания взяты от модели, ОБУЧЕННОЙ под TP=3.0 — при реальной смене TP метка
   меняется, поэтому это ориентир, а не замена money-прогону.
"""
import glob

import numpy as np
import pandas as pd
import talib.abstract as ta

DATA = "/freqtrade/user_data/data/binance/futures/ETH_USDT_USDT-1h-futures.feather"
SLM = 1.5
META_MIN, MAE_MAX = 0.6, 1.0
PERIODS = {"2024": ("2024-01-01", "2025-01-01"), "2025": ("2025-01-01", "2026-01-01"),
           "2026": ("2026-01-01", "2026-07-01")}
PKEY = {"2024": "2024", "2025": "solo", "2026": "oos26"}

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
o["bar_i"] = np.arange(n)
oi = o.set_index("date")


def preds(ident):
    fs = sorted(glob.glob(f"/freqtrade/user_data/models/{ident}/backtesting_predictions/*.feather"))
    if not fs:
        return pd.DataFrame()
    df = pd.concat([pd.read_feather(f) for f in fs], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    return df.set_index("date")


def sim(t: int, tp_m: float, H: int):
    """Симуляция сделки от бара t: → (исход в R, бар выхода, дошло ли до TP)."""
    a = atr[t]
    if not np.isfinite(a) or a <= 0 or t + H >= n:
        return None
    e, rk = close[t], SLM * a
    hi, lo = high[t + 1:t + H + 1], low[t + 1:t + H + 1]
    rr = tp_m / SLM
    if gl[t]:
        tph, slh = hi >= e + tp_m * a, lo <= e - rk
        er = (close[t + H] - e) / rk
    else:
        tph, slh = lo <= e - tp_m * a, hi >= e + rk
        er = (e - close[t + H]) / rk
    ti = int(np.argmax(tph)) if tph.any() else H + 1
    si = int(np.argmax(slh)) if slh.any() else H + 1
    if ti < si:
        return rr, t + 1 + ti, True
    if si <= H:
        return -1.0, t + 1 + si, False
    return float(np.clip(er, -1.0, rr)), t + H, False


print("=" * 78)
print("ЧАСТЬ 1. Продолжение движения ПОСЛЕ достижения тейка 3.0×ATR (на входах гибрида)")
print("=" * 78)
gated_all = {}
for yl, (d0, d1) in PERIODS.items():
    pr = preds(f"ichimoku1h_k2m12_{PKEY[yl]}")
    if pr.empty:
        print(f"{yl}: нет предсказаний")
        continue
    base = oi[(oi.index >= d0) & (oi.index < d1)][["bar_i"]]
    j = base.join(pr[["&-trend_slope", "&-mae"]], how="inner").dropna()
    keep = j[(j["&-trend_slope"] > META_MIN) & (j["&-mae"] < MAE_MAX)]
    idx = [int(i) for i in keep["bar_i"] if gl[int(i)] or gs[int(i)]]
    gated_all[yl] = idx

    cont, reach375, reach45, ntp = [], 0, 0, 0
    for t in idx:
        r = sim(t, 3.0, 24)
        if r is None or not r[2]:
            continue
        ntp += 1
        a, e = atr[t], close[t]
        tp_bar = r[1]
        # максимальный ход в нашу сторону ДО конца окна 24ч (в R), после хита TP
        end = min(t + 24, n - 1)
        if gl[t]:
            mfe_after = (high[tp_bar:end + 1].max() - e) / (SLM * a)
        else:
            mfe_after = (e - low[tp_bar:end + 1].min()) / (SLM * a)
        cont.append(mfe_after)
        if mfe_after >= 3.75 / SLM:
            reach375 += 1
        if mfe_after >= 4.5 / SLM:
            reach45 += 1
    if ntp:
        cont = np.array(cont)
        print(f"{yl}: входов {len(idx)}, дошли до TP 3.0×ATR = {ntp}")
        print(f"   макс. ход в нашу сторону (в R, тейк=+2R): медиана {np.median(cont):.2f}R, "
              f"среднее {cont.mean():.2f}R, p75 {np.percentile(cont,75):.2f}R")
        print(f"   дошли бы и до 3.75×ATR (+2.5R): {reach375}/{ntp} = {reach375/ntp:.0%}; "
              f"до 4.5×ATR (+3R): {reach45}/{ntp} = {reach45/ntp:.0%}")

print()
print("=" * 78)
print("ЧАСТЬ 2. Офлайн-свип тейка × тайм-экзита (честная блокировка max_open_trades=1)")
print("=" * 78)
print(f"{'TP×ATR (RR)':>14s} {'H':>4s} | " + " | ".join(f"{y}: sumR/PF/n" for y in PERIODS))
for tp_m in (3.0, 3.75, 4.5, 5.25):
    for H in (24, 36, 48):
        row = []
        for yl in PERIODS:
            pos = neg = 0.0
            cnt, busy = 0, -1
            for t in gated_all.get(yl, []):
                if t <= busy:
                    continue
                r = sim(t, tp_m, H)
                if r is None:
                    continue
                cnt += 1
                if r[0] > 0:
                    pos += r[0]
                else:
                    neg += -r[0]
                busy = r[1]
            pf = pos / neg if neg > 0 else float("inf")
            row.append(f"{pos-neg:+6.1f}R/{pf:4.2f}/{cnt:3d}")
        print(f"{tp_m:8.2f} ({tp_m/SLM:.1f}:1) {H:4d} | " + " | ".join(row))
