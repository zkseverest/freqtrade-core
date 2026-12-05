"""
Таргет: Abs Return с EMA-slope как reference feature (Path A)
Тот же compute() что у abs_return_clipped, но reference_feature = ema_slope.
Цель: проверить IC между текущим трендом (ema slope) и будущей магнитудой движения.
Положительный IC → ema_slope хорошая directional фича для FreqAI модели.
"""
import numpy as np
import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(df: pd.DataFrame, horizon: int, atr_period: int = 14,
            clip_pct: float = 90.0, **kwargs) -> pd.Series:
    """Abs return / atr_norm с clip — идентично abs_return_clipped."""
    future_close = df["close"].shift(-horizon)
    abs_log_ret = np.abs(np.log(future_close / df["close"]))
    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift(1)).abs()
    lc = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean()
    atr_norm = (atr / df["close"]).where(lambda x: x > 1e-8, np.nan)
    raw = abs_log_ret / atr_norm
    clip_val = raw.quantile(clip_pct / 100.0)
    return raw.clip(upper=clip_val).rename(f"target_abs_ret_{horizon}h_clip{int(clip_pct)}")


def reference_feature(df: pd.DataFrame, ema_period: int = 50, **kwargs) -> pd.Series:
    """
    EMA slope: нормированное изменение EMA за последние 5 свечей.
    Положительный → восходящий тренд, отрицательный → нисходящий.
    Проверяем: сильный тренд → большие будущие движения?
    """
    ema = df["close"].ewm(span=ema_period, adjust=False).mean()
    slope = (ema - ema.shift(5)) / ema.shift(5)
    return slope.rename(f"ema{ema_period}_slope_5")
