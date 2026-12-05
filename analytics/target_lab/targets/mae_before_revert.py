"""
Таргет T27: MAE Before Revert — «сколько боли» соберёт MR-вход за первые H часов.

Ветка ETH_Extrema_Strategy (вход далеко от EMA → возврат к средней). T26 показал:
КОГДА вернётся — непредсказуемо. T27 меряет предсказуемую сторону — ВЕЛИЧИНУ хода
ПРОТИВ позиции (excursion-класс: единственный, что переносится на ETH — excursion_atr,
Пакет D). Прямая польза: динамический мягкий стоп / сайзинг = лекарство от DD-хвоста.

  Маска: |gap| = |close − EMA|/ATR ≥ min_gap_atr (бары, где сетап входит).
  Для gap<0 (лонг-MR ниже EMA): MAE = (close − min(low[t+1..t+H])) / ATR  — ход дальше ВНИЗ
  Для gap>0 (шорт-MR выше EMA): MAE = (max(high[t+1..t+H]) − close) / ATR — ход дальше ВВЕРХ
  target = clip(MAE, 0, clip), NaN вне маски. БЕЗНАКОВЫЙ (величина риска).

⚠️ regression. Lookahead только shift(-H) (паттерн excursion_atr).
"""
import numpy as np
import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(
    df: pd.DataFrame,
    horizon: int = 8,
    ema_period: int = 50,
    atr_period: int = 14,
    min_gap_atr: float = 1.0,
    clip: float = 6.0,
) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean().replace(0, np.nan)
    ema = c.ewm(span=ema_period, adjust=False).mean()
    gap = (c - ema) / atr

    fwd_low = l.rolling(horizon).min().shift(-horizon)
    fwd_high = h.rolling(horizon).max().shift(-horizon)
    mae_long = (c - fwd_low) / atr    # для входа лонг (gap<0)
    mae_short = (fwd_high - c) / atr  # для входа шорт (gap>0)
    mae = mae_long.where(gap < 0, mae_short).clip(0, clip)
    return mae.where(gap.abs() >= min_gap_atr).rename(f"mae_revert_ema{ema_period}_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    ema_period: int = 50,
    atr_period: int = 14,
    **kwargs,
) -> pd.Series:
    """Past-only якорь: текущая нормированная вола ATR/close (MAE = vol-класс)."""
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean().replace(0, np.nan)
    return (atr / c).rename("atr_pct_ref")
