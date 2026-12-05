"""
Группа regime: классификатор режимов рынка (trend/range/vol/chop).
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

GROUP = "regime"


def _hurst_rs(x: np.ndarray) -> float:
    """Hurst exponent через R/S statistic. <0.5 — mean-reverting, >0.5 — trending."""
    x = np.asarray(x, dtype=float)
    if len(x) < 20:
        return np.nan
    s = np.std(x)
    if s == 0:
        return np.nan
    mean = x.mean()
    z = np.cumsum(x - mean)
    r = z.max() - z.min()
    return np.log(r / s) / np.log(len(x)) if s > 0 else np.nan


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    c = df["close"]
    ret = c.pct_change()

    # Trend strength: slope EMA, нормированный
    for p in [20, 50, 100]:
        ema = ta.ema(c, length=p)
        slope = (ema - ema.shift(p // 2)) / ema.shift(p // 2)
        out[f"trend_strength_{p}"] = slope

    # Choppiness Index (range vs движение)
    for p in [14, 28]:
        atr_sum = (df["high"] - df["low"]).rolling(p).sum()
        hh = df["high"].rolling(p).max()
        ll = df["low"].rolling(p).min()
        rng = (hh - ll).replace(0, np.nan)
        out[f"choppiness_{p}"] = 100 * np.log10(atr_sum / rng) / np.log10(p)

    # Hurst (R/S) на коротком окне
    out["hurst_50"] = ret.rolling(50).apply(_hurst_rs, raw=True)

    # Volatility regime: short vs long
    short_vol = ret.rolling(10).std()
    long_vol = ret.rolling(100).std()
    out["vol_regime"] = short_vol / long_vol

    # Skew / Kurtosis — асимметрия распределения returns
    out["ret_skew_50"] = ret.rolling(50).skew()
    out["ret_kurt_50"] = ret.rolling(50).kurt()

    # Trend / Range классификатор через ADX
    adx_df = ta.adx(df["high"], df["low"], df["close"], length=14)
    if adx_df is not None and not adx_df.empty:
        adx = adx_df.iloc[:, 0]
        out["is_trending"] = (adx > 25).astype(int)
        out["is_strong_trend"] = (adx > 40).astype(int)

    return out