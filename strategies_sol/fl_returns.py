"""
Группа returns: лаги, накопленные returns, автокорреляция, z-score цены.
"""
import numpy as np
import pandas as pd

GROUP = "returns"


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    c = df["close"]
    ret = c.pct_change()
    logret = np.log(c / c.shift(1))

    # Лаги returns (прошлые движения)
    for k in [1, 2, 3, 5, 8, 13]:
        out[f"ret_lag_{k}"] = ret.shift(k)
        out[f"logret_lag_{k}"] = logret.shift(k)

    # Кумулятивные returns на разных окнах
    for w in [3, 5, 10, 20, 50]:
        out[f"cum_ret_{w}"] = c.pct_change(w)

    # Rolling автокорреляция returns (момент. как меняется зависимость)
    for w in [20, 50]:
        out[f"autocorr_1_{w}"] = ret.rolling(w).apply(
            lambda x: pd.Series(x).autocorr(lag=1), raw=False
        )

    # Z-score цены относительно скользящей средней
    for w in [20, 50, 100]:
        mean = c.rolling(w).mean()
        std = c.rolling(w).std().replace(0, np.nan)
        out[f"zscore_{w}"] = (c - mean) / std

    return out