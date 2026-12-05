"""
PinBar Short (Shooting Star) — свеча с длинной верхней тенью.

Определение (по пользовательской спецификации):
  - верхняя тень ≥ 2× тела
  - верхняя тень ≥ 2× нижней тени
  - тело ≥ 5% от полного размера свечи (high − low), чтобы исключить доджи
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
        & (upper_wick >= 2.0 * body)
        & (upper_wick >= 2.0 * lower_wick)
        & ((body / candle_range) >= 0.05)
    ).fillna(False)
