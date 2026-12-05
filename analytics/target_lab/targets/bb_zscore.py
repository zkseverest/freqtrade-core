"""
Target: BB Z-score — отклонение от SMA, нормированное на скользящее стд.отклонение.
Гипотеза: Z-score стационарен по конструкции → режимно-независим → решает проблему Stability σ.
Таргет: (future_close - future_SMA_n) / rolling_std_n
"""
import pandas as pd
import pandas_ta as ta

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(df: pd.DataFrame, sma_period: int, horizon: int) -> pd.Series:
    """
    Z-score отклонения будущей цены от будущей SMA.
    Нормировка на rolling std той же длины → стационарный таргет.
    """
    sma = df["close"].rolling(sma_period).mean()
    std = df["close"].rolling(sma_period).std(ddof=0)

    future_close = df["close"].shift(-horizon)
    future_sma   = sma.shift(-horizon)
    future_std   = std.shift(-horizon)

    target = (future_close - future_sma) / future_std
    return target.rename(f"target_bb_zscore_sma{sma_period}_{horizon}h")


def reference_feature(df: pd.DataFrame, sma_period: int, **kwargs) -> pd.Series:
    """Текущий Z-score цены относительно SMA (= BB %B в z-единицах)."""
    sma = df["close"].rolling(sma_period).mean()
    std = df["close"].rolling(sma_period).std(ddof=0)
    return ((df["close"] - sma) / std).rename(f"bb_zscore_sma{sma_period}")


def compute_for_tradability(df: pd.DataFrame, sma_period: int, horizon: int, **kwargs) -> pd.Series:
    """Таргет в единицах price-return (для tradability — совместим с max_long/max_short)."""
    sma = df["close"].rolling(sma_period).mean()
    future_close = df["close"].shift(-horizon)
    future_sma   = sma.shift(-horizon)
    return ((future_close - future_sma) / df["close"]).rename(f"target_bb_sma{sma_period}_{horizon}h")
