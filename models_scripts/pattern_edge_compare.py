"""Сравнение ЭДЖА двух паттернов входа без артефактов исполнения (Этап 27, по запросу).

Проблема: hand-rolled стратегии (standalone) дают недостоверные метрики — тот же state-гейт
в отдельной стратегии = 4126 сделок/−98%, а в движке (g0) = 299/−0.15%. Поэтому сравниваем
не прогоны, а ЧИСТЫЙ ЭДЖ паттерна: на барах-сигналах каждого паттерна симулируем сделку
first-touch по ОБЩИМ ATR-барьерам (одинаковые для обоих → сопоставимо) и считаем n, WR (доля
TP-первым), чистый PF, средний R.

Паттерны:
  STATE  — текущий гейт линии: close>облако & Tenkan>Kijun & close>close[-26] (зеркально шорт).
  PULLBACK — старый паттерн (1h-конверсия): тренд N баров у облака → коррекция В облако (без
             пробоя противоположной границы) → пробой обратно + подтверждение (TK/цвет/Chikou)
             + EMA-фильтр. Порты 1:1 из стратегий.

Барьеры общие: SL 1.5×ATR14 / TP 3.75×ATR14 (RR 2.5), окно 24ч. Периоды 2024/2025/2026H1.
Запуск (контейнер): PEC_DATA=<feather> python3 pattern_edge_compare.py
"""
from __future__ import annotations

import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import talib.abstract as ta

DATA = os.environ.get("PEC_DATA",
                      "/freqtrade/user_data/data/binance/futures/ETH_USDT_USDT-1h-futures.feather")
SL_M, TP_M, H = 1.5, 3.75, 24
PER = (("2024", "2024-01-01", "2025-01-01"), ("2025", "2025-01-01", "2026-01-01"),
       ("2026H1", "2026-01-01", "2026-07-01"))


def state_signals(df):
    h, l, c = df["high"], df["low"], df["close"]
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
    sa = ((tenkan + kijun) / 2).shift(26)
    sb = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    top = pd.concat([sa, sb], axis=1).max(axis=1)
    bot = pd.concat([sa, sb], axis=1).min(axis=1)
    lg = (c > top) & (tenkan > kijun) & (c > c.shift(26))
    sh = (c < bot) & (tenkan < kijun) & (c < c.shift(26))
    return lg.fillna(False), sh.fillna(False)


def pullback_signals(df, tenkan_p=9, kijun_p=26, senkou_b=52, trend_req=3, corr_lb=3,
                     ema_p=100, ema_lb=11, ema_thr=0.8):
    h, l, c = df["high"], df["low"], df["close"]
    tenkan = (h.rolling(tenkan_p).max() + l.rolling(tenkan_p).min()) / 2
    kijun = (h.rolling(kijun_p).max() + l.rolling(kijun_p).min()) / 2
    sa = ((tenkan + kijun) / 2).shift(kijun_p)
    sb = ((h.rolling(senkou_b).max() + l.rolling(senkou_b).min()) / 2).shift(kijun_p)
    top = pd.concat([sa, sb], axis=1).max(axis=1)
    bot = pd.concat([sa, sb], axis=1).min(axis=1)
    above = c > top
    below = c < bot
    incloud = (c >= bot) & (c <= top)
    tk_above = tenkan > kijun
    green = sa > sb
    chikou_up = c > c.shift(kijun_p)
    chikou_dn = c < c.shift(kijun_p)
    up_ok = tk_above & green & chikou_up
    dn_ok = (~tk_above) & (~green) & chikou_dn
    # EMA-фильтр
    ema = ta.EMA(df, timeperiod=ema_p)
    above_ratio = (c > ema).astype(float).rolling(ema_lb).mean()
    below_ratio = (c < ema).astype(float).rolling(ema_lb).mean()
    ema_up = above_ratio >= ema_thr
    ema_dn = below_ratio >= ema_thr
    # ЛОНГ: тренд был → коррекция в облако (без пробоя низа) → пробой вверх
    uptrend = above.rolling(trend_req).sum() >= trend_req
    vcorr_l = pd.Series(False, index=df.index)
    for i in range(1, corr_lb + 1):
        vcorr_l = vcorr_l | (incloud.shift(i) & (below.shift(i) != True) & uptrend.shift(i + 1))
    nobreak_l = pd.Series(True, index=df.index)
    for i in range(1, corr_lb + 1):
        nobreak_l = nobreak_l & (below.shift(i) != True)
    brk_up = (c > top) & (c.shift(1) <= top.shift(1))
    long_sig = vcorr_l & nobreak_l & brk_up & up_ok & ema_up
    # ШОРТ зеркально
    downtrend = below.rolling(trend_req).sum() >= trend_req
    vcorr_s = pd.Series(False, index=df.index)
    for i in range(1, corr_lb + 1):
        vcorr_s = vcorr_s | (incloud.shift(i) & (above.shift(i) != True) & downtrend.shift(i + 1))
    nobreak_s = pd.Series(True, index=df.index)
    for i in range(1, corr_lb + 1):
        nobreak_s = nobreak_s & (above.shift(i) != True)
    brk_dn = (c < bot) & (c.shift(1) >= bot.shift(1))
    short_sig = vcorr_s & nobreak_s & brk_dn & dn_ok & ema_dn
    return long_sig.fillna(False), short_sig.fillna(False)


def sim(df, long_sig, short_sig):
    """First-touch R по общим барьерам на барах-сигналах. Возврат: dict period → массив R."""
    c = df["close"].to_numpy(float); h = df["high"].to_numpy(float); l = df["low"].to_numpy(float)
    atr = ta.ATR(df, timeperiod=14).to_numpy(float)
    ls = long_sig.to_numpy(bool); ss = short_sig.to_numpy(bool)
    n = len(df); rr = TP_M / SL_M
    out = {tag: [] for tag, _, _ in PER}
    idx = df.index
    for t in range(n - H):
        if not (ls[t] or ss[t]):
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        is_long = ls[t]
        entry, risk = c[t], SL_M * a
        hi = h[t + 1:t + H + 1]; lo = l[t + 1:t + H + 1]
        if is_long:
            tp = hi >= entry + TP_M * a; sl = lo <= entry - risk
            end = (c[t + H] - entry) / risk
        else:
            tp = lo <= entry - TP_M * a; sl = hi >= entry + risk
            end = (entry - c[t + H]) / risk
        ti = int(np.argmax(tp)) if tp.any() else H + 1
        si = int(np.argmax(sl)) if sl.any() else H + 1
        r = rr if ti < si else (-1.0 if si <= ti and si <= H else float(np.clip(end, -1.0, rr)))
        d = idx[t]
        for tag, a0, b0 in PER:
            if pd.Timestamp(a0, tz="UTC") <= d < pd.Timestamp(b0, tz="UTC"):
                out[tag].append(r)
    return out


def stats(rs):
    rs = np.array(rs)
    if len(rs) == 0:
        return "n=0"
    w, lo = rs[rs > 0].sum(), -rs[rs < 0].sum()
    pf = (w / lo) if lo > 0 else np.inf
    wr = (rs >= TP_M / SL_M - 1e-6).mean() * 100
    return f"n={len(rs):4d}  TP%={wr:5.1f}  PF={pf:.2f}  avgR={rs.mean():+.2f}"


def main():
    df = pd.read_feather(DATA); df.index = pd.DatetimeIndex(df["date"])
    print(f"данные {df.index[0]} … {df.index[-1]}  n={len(df)}")
    print(f"ОБЩИЕ барьеры: SL {SL_M}×ATR / TP {TP_M}×ATR (RR {TP_M/SL_M:.1f}), окно {H}ч\n")
    for name, sig_fn in (("STATE (текущий гейт)", state_signals),
                         ("PULLBACK (старый, 1h)", pullback_signals)):
        lg, sh = sig_fn(df)
        res = sim(df, lg, sh)
        print(f"=== {name} ===  всего сигналов long={int(lg.sum())} short={int(sh.sum())}")
        for tag, _, _ in PER:
            print(f"    {tag:8s} {stats(res[tag])}")
        print()


if __name__ == "__main__":
    main()
