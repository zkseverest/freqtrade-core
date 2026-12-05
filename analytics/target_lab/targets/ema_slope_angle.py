"""
Target: Угол наклона EMA через horizon баров.
Гипотеза: Направление и сила тренда через N свечей предсказуемы по текущим признакам,
независимо от текущего положения цены относительно EMA.
Формула: sin(arctan( (EMA[t+h] - EMA[t]) / EMA[t] / h / atr_pct[t] ))
Таргет ограничен [-1, 1]; знак = направление тренда, |значение| = сила.
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(df: pd.DataFrame, ema_period: int, horizon: int, atr_period: int = 14) -> pd.Series:
    """
    Будущий нормированный угол наклона EMA через horizon баров.
    slope = (EMA[t+h] - EMA[t]) / EMA[t] / h  — средний % рост EMA за окно
    normalized = slope / (ATR / close)          — безразмерно, сопоставимо между парами
    target = sin(arctan(normalized))            — ограничен [-1, 1]
    """
    ema = ta.ema(df["close"], length=ema_period)
    atr = ta.atr(df["high"], df["low"], df["close"], length=atr_period)
    atr_pct = atr / df["close"]

    future_ema = ema.shift(-horizon)
    slope = (future_ema - ema) / ema / horizon
    normalized = slope / atr_pct

    target = np.sin(np.arctan(normalized))
    return target.rename(f"target_ema_slope_ema{ema_period}_{horizon}h")


def reference_feature(df: pd.DataFrame, ema_period: int, atr_period: int = 14, **kwargs) -> pd.Series:
    """Текущий нормированный угол наклона EMA — симметричная пара к таргету."""
    ema = ta.ema(df["close"], length=ema_period)
    atr = ta.atr(df["high"], df["low"], df["close"], length=atr_period)
    atr_pct = atr / df["close"]

    slope_window = max(3, ema_period // 10)
    current_slope = (ema - ema.shift(slope_window)) / ema.shift(slope_window) / slope_window
    normalized = current_slope / atr_pct

    return np.sin(np.arctan(normalized)).rename(f"ema_slope_ema{ema_period}")


def compute_for_tradability(df: pd.DataFrame, ema_period: int, horizon: int, **kwargs) -> pd.Series:
    """Таргет в единицах price-return (для совместимости с tradability max_long/max_short)."""
    return (
        (df["close"].shift(-horizon) - df["close"]) / df["close"]
    ).rename(f"target_return_{horizon}h")
