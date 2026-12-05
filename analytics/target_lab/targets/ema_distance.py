"""
Target: Distance from EMA
Гипотеза: Цена имеет тенденцию возвращаться к или удаляться от EMA на определённом горизонте.
"""
import pandas as pd
import pandas_ta as ta

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"

def compute(df: pd.DataFrame, ema_period: int, horizon: int) -> pd.Series:
    """
    Расстояние цены от EMA через `horizon` свечей вперёд, нормированное на close.
    Положительное => цена будет выше EMA.
    """
    ema = ta.ema(df["close"], length=ema_period)
    future_close = df["close"].shift(-horizon)
    future_ema   = ema.shift(-horizon)
    target = (future_close - future_ema) / df["close"]
    return target.rename(f"target_ema{ema_period}_{horizon}h")

def reference_feature(df: pd.DataFrame, ema_period: int, **kwargs) -> pd.Series:
    """Простая фича-кандидат для IC: текущее расстояние от EMA."""
    ema = ta.ema(df["close"], length=ema_period)
    return ((df["close"] - ema) / df["close"]).rename(f"dist_ema{ema_period}")