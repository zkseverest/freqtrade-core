"""
Группа tsmom_slow (ветка FeatureSources, Ф4a).

Механизм (§4): time-series momentum 1–8 недель — единственная ценовая аномалия с живой литературой
(Moskowitz/Ooi/Pedersen). В текущем фичсете окна обрываются на ~50 барах → медленный momentum не покрыт.
Источник — чистый OHLCV (df). НЕ внешние данные.

Состав (~8 фич), обёртки §3.3:
  ts_cum_ret_{168,336,720}  кум. ретёрн 1/2нед/30д, ÷ATR·√w (стационаризация), clip;
  ts_sign_consist_4w        доля из 4 недельных блоков с тем же знаком, что суммарный (согласованность);
  ts_dist_52w_high/low      расстояние до годового хай/лоу ÷close (min_periods мягкий — данные <1г NaN);
  ts_ma200d_dist            расст. до MA200 по 1d-фрейму (resample+shift(1) — правило HTF #20/#21), ÷close;
  ts_donchian_pos_720       позиция в Donchian(720h) ∈[0,1].
Lookahead-safe: всё rolling backward; MA200d по завершённому дню (shift 1d).
"""
import numpy as np
import pandas as pd

GROUP = "tsmom_slow"
EPS = 1e-9


def _atr_pct(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([(h - l).abs(), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period // 2).mean() / (c + EPS)


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    close = df["close"]
    atrp = _atr_pct(df)

    # кумулятивные ретёрны, нормировка ÷ATR·√w (сопоставимость окон)
    for w in (168, 336, 720):
        cr = close / close.shift(w) - 1.0
        out[f"cum_ret_{w}"] = (cr / (atrp * np.sqrt(w) + EPS)).clip(-6, 6)

    # согласованность знака по 4 недельным блокам (168h)
    wk = [np.sign(close.shift(168 * k) / close.shift(168 * (k + 1)) - 1.0) for k in range(4)]
    tot_sign = np.sign(close / close.shift(672) - 1.0)
    consist = sum((w_ == tot_sign).astype(float) for w_ in wk) / 4.0
    out["sign_consist_4w"] = consist.where(close.shift(672).notna())

    # расстояние до годового хай/лоу (52w=8736h; мягкий min_periods)
    hi = close.rolling(8736, min_periods=2000).max()
    lo = close.rolling(8736, min_periods=2000).min()
    out["dist_52w_high"] = ((close - hi) / (close + EPS)).clip(-1, 0)
    out["dist_52w_low"] = ((close - lo) / (close + EPS)).clip(0, 3)

    # расстояние до MA200 по дневному фрейму (HTF: resample→MA→shift(1)→reindex-ffill)
    if "date" in df.columns:
        idx = pd.DatetimeIndex(pd.to_datetime(df["date"], utc=True))
    else:
        idx = pd.DatetimeIndex(df.index)
    daily = close.copy()
    daily.index = idx
    d1 = daily.resample("1D").last()
    ma200 = d1.rolling(200, min_periods=100).mean().shift(1)          # завершённый день
    ma200_1h = ma200.reindex(d1.index.union(idx)).sort_index().ffill().reindex(idx)
    out["ma200d_dist"] = ((close.values - ma200_1h.values) / (close.values + EPS)).clip(-1, 1)

    # позиция в Donchian(720h)
    dh = close.rolling(720, min_periods=200).max()
    dl = close.rolling(720, min_periods=200).min()
    out["donchian_pos_720"] = ((close - dl) / (dh - dl + EPS)).clip(0, 1)

    return out
