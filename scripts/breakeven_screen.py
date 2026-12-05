"""Офлайн-скрин переноса стопа в безубыток (гипотеза пользователя 2026-07-19).

Правило: когда цена доходит до +X·R в нашу сторону — стоп переносится на цену входа
(вариант с офсетом: на +offset·R, «безубыток плюс комиссии»). Проверяем X ∈ {1.0, 1.5, 2.0}
и офсет ∈ {0, 0.1R} против базы (без переноса).

Барьеры базовой конфигурации-лидера RR 2.5: стоп 1.5×ATR, тейк 3.75×ATR, тайм-экзит 36ч.
Входы — реально отобранные моделями (b@0.5 и a@0.7), честная блокировка max_open_trades=1.

⚠️ Внутрибарная неоднозначность: если в одном баре задет и триггер безубытка, и уровень
стопа/тейка — считаем консервативно (сначала стоп/безубыток, потом тейк).
"""
import glob

import numpy as np
import pandas as pd
import talib.abstract as ta

DATA = "/freqtrade/user_data/data/binance/futures/ETH_USDT_USDT-1h-futures.feather"
SLM, TPM, H = 1.5, 3.75, 36
RR = TPM / SLM
PERIODS = {"2024": ("2024-01-01", "2025-01-01"), "2025": ("2025-01-01", "2026-01-01"),
           "2026": ("2026-01-01", "2026-07-01")}
PKEY = {"2024": "2024", "2025": "solo", "2026": "oos26"}
# (идентификатор моделей, порог меты) — два лидера этапа 16
VARIANTS = {"b@0.5": ("ichimoku1h_rr25b_{p}", 0.5), "a@0.7": ("ichimoku1h_rr25a_{p}", 0.7)}
MAE_MAX = 1.0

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


def sim(t: int, be_trig: float, be_off: float):
    """Сделка от бара t с опц. переносом стопа в безубыток. → (исход R, бар выхода)."""
    a = atr[t]
    if not np.isfinite(a) or a <= 0 or t + H >= n:
        return None
    e, rk = close[t], SLM * a
    long = gl[t]
    sl = e - rk if long else e + rk
    tp = e + TPM * a if long else e - TPM * a
    moved = False
    for k in range(t + 1, t + H + 1):
        hi_k, lo_k = high[k], low[k]
        # 1) проверка стопа (консервативно — раньше тейка)
        if long and lo_k <= sl:
            return (sl - e) / rk, k
        if not long and hi_k >= sl:
            return (e - sl) / rk, k
        # 2) перенос в безубыток по триггеру
        if be_trig > 0 and not moved:
            reached = ((hi_k - e) / rk) if long else ((e - lo_k) / rk)
            if reached >= be_trig:
                sl = e + be_off * rk if long else e - be_off * rk
                moved = True
        # 3) тейк
        if long and hi_k >= tp:
            return RR, k
        if not long and lo_k <= tp:
            return RR, k
    end = t + H
    r = (close[end] - e) / rk if long else (e - close[end]) / rk
    return float(np.clip(r, -1.0, RR)), end


print("=" * 92)
print("ОФЛАЙН-СКРИН: перенос стопа в безубыток (барьеры RR 2.5: SL 1.5 / TP 3.75×ATR, 36ч)")
print("=" * 92)
for vname, (ident_t, meta_min) in VARIANTS.items():
    gated = {}
    for yl, (d0, d1) in PERIODS.items():
        pr = preds(ident_t.format(p=PKEY[yl]))
        if pr.empty:
            continue
        base = oi[(oi.index >= d0) & (oi.index < d1)][["bar_i"]]
        j = base.join(pr[["&-trend_slope", "&-mae"]], how="inner").dropna()
        keep = j[(j["&-trend_slope"] > meta_min) & (j["&-mae"] < MAE_MAX)]
        gated[yl] = [int(i) for i in keep["bar_i"] if gl[int(i)] or gs[int(i)]]

    print(f"\n### {vname} (вход мета>{meta_min} & MAE12<{MAE_MAX}) ###")
    print(f"{'правило':>26s} | " + " | ".join(f"{y}: sumR/PF/n/WR" for y in PERIODS))
    for be_trig, be_off in [(0.0, 0.0), (1.0, 0.0), (1.5, 0.0), (2.0, 0.0),
                            (1.0, 0.1), (1.5, 0.1), (2.0, 0.1)]:
        label = "база (без переноса)" if be_trig == 0 else \
                f"БУ при +{be_trig}R" + (f", офсет +{be_off}R" if be_off else "")
        cells = []
        for yl in PERIODS:
            pos = neg = 0.0
            cnt = win = 0
            busy = -1
            for t in gated.get(yl, []):
                if t <= busy:
                    continue
                r = sim(t, be_trig, be_off)
                if r is None:
                    continue
                cnt += 1
                if r[0] > 0:
                    pos += r[0]
                    win += 1
                else:
                    neg += -r[0]
                busy = r[1]
            pf = pos / neg if neg > 0 else float("inf")
            wr = 100.0 * win / cnt if cnt else 0.0
            cells.append(f"{pos-neg:+6.1f}R/{pf:4.2f}/{cnt:3d}/{wr:4.1f}%")
        print(f"{label:>26s} | " + " | ".join(cells))
