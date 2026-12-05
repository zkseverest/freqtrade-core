"""
Target: Совмещённый таргет EMA ATR distance + EMA Slope Angle.
Гипотеза: mean-reversion (ATR distance) и momentum (slope angle) — комплементарные сигналы;
их взвешенная сумма стабильнее каждого по отдельности.

Формула:
  norm_atr   = sin(arctan( (future_close - future_EMA) / ATR ))          → [-1, 1]
  norm_slope = sin(arctan( (EMA[t+h] - EMA[t]) / EMA[t] / h / atr_pct )) → [-1, 1]
  combined   = alpha × norm_atr + (1 - alpha) × norm_slope               → [-1, 1]

alpha = 1.0 → чистый EMA ATR
alpha = 0.0 → чистый EMA Slope
alpha = 0.5 → равные веса
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(
    df: pd.DataFrame,
    ema_period: int,
    horizon: int,
    alpha: float = 0.5,
    atr_period: int = 14,
) -> pd.Series:
    ema = ta.ema(df["close"], length=ema_period)
    atr = ta.atr(df["high"], df["low"], df["close"], length=atr_period)
    atr_pct = atr / df["close"]

    future_close = df["close"].shift(-horizon)
    future_ema   = ema.shift(-horizon)

    # Компонент 1: EMA ATR distance (mean-reversion)
    raw_atr = (future_close - future_ema) / atr
    norm_atr = np.sin(np.arctan(raw_atr))

    # Компонент 2: EMA Slope angle (momentum)
    slope = (future_ema - ema) / ema / horizon
    norm_slope = np.sin(np.arctan(slope / atr_pct))

    combined = alpha * norm_atr + (1.0 - alpha) * norm_slope
    label = f"a{int(alpha*10)}"
    return combined.rename(f"target_combined_ema{ema_period}_{horizon}h_{label}")


def reference_feature(
    df: pd.DataFrame,
    ema_period: int,
    alpha: float = 0.5,
    atr_period: int = 14,
    slope_window: int = 3,
    **kwargs,
) -> pd.Series:
    """Текущий совмещённый сигнал — симметричная пара к таргету."""
    ema = ta.ema(df["close"], length=ema_period)
    atr = ta.atr(df["high"], df["low"], df["close"], length=atr_period)
    atr_pct = atr / df["close"]

    norm_atr = np.sin(np.arctan((df["close"] - ema) / atr))

    slope_window = max(3, ema_period // 10)
    cur_slope = (ema - ema.shift(slope_window)) / ema.shift(slope_window) / slope_window
    norm_slope = np.sin(np.arctan(cur_slope / atr_pct))

    label = f"a{int(alpha*10)}"
    return (alpha * norm_atr + (1.0 - alpha) * norm_slope).rename(
        f"combined_ema{ema_period}_{label}"
    )


def compute_for_tradability(
    df: pd.DataFrame, ema_period: int, horizon: int, **kwargs
) -> pd.Series:
    """Таргет в единицах price-return для tradability."""
    return (
        (df["close"].shift(-horizon) - df["close"]) / df["close"]
    ).rename(f"target_return_{horizon}h")
