"""
PinBar Long (Hammer) — свеча с длинной нижней тенью.

Определение (по пользовательской спецификации):
  - нижняя тень ≥ 2× тела
  - нижняя тень ≥ 2× верхней тени (опровержение низкой цены сильнее любого опровержения высокой)
  - тело ≥ 5% от полного размера свечи (high − low), чтобы исключить доджи

Сигнал бычьего разворота: рынок отверг низкую цену, тело осмысленное.
"""
import pandas as pd


def compute(df: pd.DataFrame) -> pd.Series:
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    body = (c - o).abs()
    body_high = df[["open", "close"]].max(axis=1)
    body_low = df[["open", "close"]].min(axis=1)
    upper_wick = h - body_high
    lower_wick = body_low - l
    candle_range = (h - l).replace(0, float("nan"))

    return (
        (body > 0)
        & (lower_wick >= 2.0 * body)
        & (lower_wick >= 2.0 * upper_wick)
        & ((body / candle_range) >= 0.05)
    ).fillna(False)
