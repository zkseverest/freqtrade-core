"""
Таргет: Absolute Return Clipped — магнитуда движения с обрезкой хвостов
Модификация abs_return: clip на 95-м перцентиле убирает outlier-события (flash crash,
pump&dump), которые делали stability σ = 10–36. После клиппинга ожидается stability σ < 5.
Log-вариант дополнительно сжимает правый хвост (skew 2.82 → ~1.0).
"""
import numpy as np
import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(df: pd.DataFrame, horizon: int, atr_period: int = 14,
            clip_pct: float = 95.0, use_log: bool = False) -> pd.Series:
    """
    Базовый abs_return / atr_norm, затем clip на clip_pct-перцентиле.
    use_log=True: дополнительно применяет log(1 + x) для сжатия хвоста.
    """
    future_close = df["close"].shift(-horizon)
    abs_log_ret = np.abs(np.log(future_close / df["close"]))

    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift(1)).abs()
    lc = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean()
    atr_norm = (atr / df["close"]).where(lambda x: x > 1e-8, np.nan)

    raw = abs_log_ret / atr_norm

    # Клиппинг по перцентилю (вычисляется на всей серии, без lookahead в direction)
    clip_val = raw.quantile(clip_pct / 100.0)
    clipped = raw.clip(upper=clip_val)

    if use_log:
        result = np.log1p(clipped)
        suffix = f"_log_clip{int(clip_pct)}"
    else:
        result = clipped
        suffix = f"_clip{int(clip_pct)}"

    return result.rename(f"target_abs_ret_{horizon}h_atr{atr_period}{suffix}")


def reference_feature(df: pd.DataFrame, atr_period: int = 14, **kwargs) -> pd.Series:
    """Процентильный ранг нормированного ATR в окне 200 свечей."""
    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift(1)).abs()
    lc = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean()
    atr_norm = atr / df["close"]
    return atr_norm.rolling(200).rank(pct=True).rename(f"atr_norm_percentile_{atr_period}p")
