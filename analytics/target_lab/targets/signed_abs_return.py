"""
Таргет: Signed Abs Return (Path B) — магнитуда × направление текущего тренда
Гипотеза: abs_return даёт сигнал о СИЛЕ движения, EMA slope даёт НАПРАВЛЕНИЕ.
Комбинация: target = abs_return_clipped * sign(ema_slope) — oracle-совместимый:
положительный = ожидаем большое движение ВВЕРХ, отрицательный = большое движение ВНИЗ.
Oracle корректно лонгует при target > 0 и шортит при target < 0.
"""
import numpy as np
import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(df: pd.DataFrame, horizon: int, ema_period: int = 50,
            atr_period: int = 14, clip_pct: float = 90.0) -> pd.Series:
    """
    direction = sign(ema_period slope за последние 5 свечей) — текущее направление тренда
    abs_ret   = clip(|log(close[t+horizon] / close[t])| / atr_norm, clip_pct)
    target    = abs_ret * direction
    Нет lookahead: direction использует только текущие данные (EMA без shift).
    """
    # --- Направление (текущее, без lookahead) ---
    ema = df["close"].ewm(span=ema_period, adjust=False).mean()
    slope = (ema - ema.shift(5)) / ema.shift(5)
    direction = np.sign(slope)

    # --- Магнитуда (будущая, со shift) ---
    future_close = df["close"].shift(-horizon)
    abs_log_ret = np.abs(np.log(future_close / df["close"]))
    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift(1)).abs()
    lc = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean()
    atr_norm = (atr / df["close"]).where(lambda x: x > 1e-8, np.nan)
    raw_abs = abs_log_ret / atr_norm
    clip_val = raw_abs.quantile(clip_pct / 100.0)
    clipped_abs = raw_abs.clip(upper=clip_val)

    target = clipped_abs * direction
    return target.rename(f"target_signed_abs_{horizon}h_ema{ema_period}")


def reference_feature(df: pd.DataFrame, ema_period: int = 50, **kwargs) -> pd.Series:
    """
    EMA slope как reference: ожидаем положительный IC —
    восходящий тренд → положительный signed_abs_return.
    """
    ema = df["close"].ewm(span=ema_period, adjust=False).mean()
    slope = (ema - ema.shift(5)) / ema.shift(5)
    return slope.rename(f"ema{ema_period}_slope_5")
