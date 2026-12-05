"""
Группа volatility: ATR / Bollinger / реализованная волатильность / Parkinson.
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

GROUP = "volatility"


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # ATR относительный (натральная волатильность)
    for p in [7, 14, 28]:
        atr = ta.atr(df["high"], df["low"], df["close"], length=p)
        out[f"atr_{p}"] = atr / df["close"]

    # Bollinger Bands — ширина и позиция
    for p in [20, 50]:
        bb = ta.bbands(df["close"], length=p)
        if bb is not None and not bb.empty:
            lower, mid, upper = bb.iloc[:, 0], bb.iloc[:, 1], bb.iloc[:, 2]
            out[f"bb_width_{p}"] = (upper - lower) / df["close"]
            rng = (upper - lower).replace(0, np.nan)
            out[f"bb_pos_{p}"] = (df["close"] - lower) / rng

    # Реализованная волатильность returns
    ret = df["close"].pct_change()
    for p in [10, 30, 60]:
        out[f"realized_vol_{p}"] = ret.rolling(p).std()

    # Parkinson volatility (high/low range, не зависит от close)
    log_hl = np.log(df["high"] / df["low"])
    for p in [10, 30]:
        out[f"parkinson_{p}"] = np.sqrt((log_hl ** 2).rolling(p).mean() / (4 * np.log(2)))

    # Garman-Klass estimator
    log_hl_sq = 0.5 * np.log(df["high"] / df["low"]) ** 2
    log_co_sq = (2 * np.log(2) - 1) * np.log(df["close"] / df["open"]) ** 2
    gk = log_hl_sq - log_co_sq
    for p in [10, 30]:
        out[f"gk_vol_{p}"] = np.sqrt(gk.rolling(p).mean())

    # ATR ratio: текущая волатильность vs долгосрочная
    # Показывает расширение/сжатие волатильности относительно нормы
    atr14 = ta.atr(df["high"], df["low"], df["close"], length=14)
    for long_p in [50, 100, 200]:
        atr_long = ta.atr(df["high"], df["low"], df["close"], length=long_p)
        out[f"atr_ratio_{long_p}"] = (atr14 / atr_long.replace(0, np.nan)).clip(0.1, 10.0)

    return out