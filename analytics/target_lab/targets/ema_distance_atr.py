"""
Target: Distance from EMA, normalized by ATR
Гипотеза: Цена возвращается к EMA; нормировка на ATR убирает зависимость от режима волатильности.
"""
import pandas as pd
import pandas_ta as ta

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(df: pd.DataFrame, ema_period: int, horizon: int, atr_period: int = 14) -> pd.Series:
    """
    (future_close - future_ema) / ATR — безразмерный таргет.
    Положительное => цена будет выше EMA через horizon свечей.
    """
    ema = ta.ema(df["close"], length=ema_period)
    atr = ta.atr(df["high"], df["low"], df["close"], length=atr_period)

    future_close = df["close"].shift(-horizon)
    future_ema   = ema.shift(-horizon)

    target = (future_close - future_ema) / atr
    return target.rename(f"target_ema{ema_period}_{horizon}h_atr{atr_period}")


def reference_feature(df: pd.DataFrame, ema_period: int, atr_period: int = 14, **kwargs) -> pd.Series:
    """Текущее расстояние от EMA, нормированное на ATR."""
    ema = ta.ema(df["close"], length=ema_period)
    atr = ta.atr(df["high"], df["low"], df["close"], length=atr_period)
    return ((df["close"] - ema) / atr).rename(f"dist_ema{ema_period}_atr{atr_period}")


def compute_for_tradability(df: pd.DataFrame, ema_period: int, horizon: int, **kwargs) -> pd.Series:
    """Таргет в единицах price-return (для tradability — должен быть сопоставим с max_long/max_short)."""
    ema = ta.ema(df["close"], length=ema_period)
    future_close = df["close"].shift(-horizon)
    future_ema   = ema.shift(-horizon)
    return ((future_close - future_ema) / df["close"]).rename(f"target_ema{ema_period}_{horizon}h")
