"""
Таргет T26: EMA Gap Revert — доля закрытия гэпа к EMA за horizon, ТОЛЬКО на барах
«далеко от средней» (маска в compute — MR-сетап ветки ETH_Extrema_Strategy).

Идея пользователя (2026-07-03): для MR-сетапа «лонг ниже EMA → возврат к средней» вторым
таргетом предсказывать, закроет ли цена расстояние до EMA через 4/8/12 часов.

⚠️ Отличие от T01 ema_distance (ARCHIVE: персистентность): (1) НЕ сырое расстояние, а ДОЛЯ
закрытия текущего гэпа (нормировка на сам гэп убивает автокорреляцию уровня); (2) маска
|gap| ≥ min_gap_atr×ATR — оцениваем только там, где стратегия входит (протокол mask агента 05).

  gap_now = (close − EMA) / ATR                (знаковый)
  gap_fut = (close[t+H] − EMA[t+H]) / ATR
  closure = 1 − gap_fut / gap_now              (1 = дошли до EMA; 0 = не сдвинулись;
                                                <0 = ушли дальше от средней; >1 = пересекли)
  target  = clip(closure, −clip, clip), NaN где |gap_now| < min_gap_atr

Безнаково-симметричен по сторонам (лонг ниже EMA и шорт выше — одна формула).
⚠️ regression. Lookahead только shift(-H).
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
    clip: float = 3.0,
) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean().replace(0, np.nan)
    ema = c.ewm(span=ema_period, adjust=False).mean()

    gap_now = (c - ema) / atr
    gap_fut = (c.shift(-horizon) - ema.shift(-horizon)) / atr
    closure = (1.0 - gap_fut / gap_now.replace(0, np.nan)).clip(-clip, clip)
    closure = closure.where(gap_now.abs() >= min_gap_atr)  # маска «далеко от средней»
    return closure.rename(f"ema{ema_period}_gap_revert_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    ema_period: int = 50,
    atr_period: int = 14,
    **kwargs,
) -> pd.Series:
    """
    Past-only якорь: ВЕЛИЧИНА текущего гэпа |close−EMA|/ATR. Гипотеза тавтологии:
    чем больше гэп, тем меньшую ДОЛЮ закроет за H (чистая геометрия расстояния).
    Если модель ≈ этот якорь — ML не нужен, хватает правила от размера гэпа.
    """
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean().replace(0, np.nan)
    ema = c.ewm(span=ema_period, adjust=False).mean()
    return ((c - ema).abs() / atr).rename(f"gap_abs_ema{ema_period}")
