"""
Outside Bar Long — бычий outside bar (engulfing с прорывом вверх).

Условия:
  high(t) > high(t-1)         — поглощает максимум
  low(t)  < low(t-1)          — поглощает минимум
  close(t) > high(t-1)        — закрытие выше предыдущего максимума (бычий прорыв)

Возвращает True на барах где сработал OB Long.
"""
import pandas as pd


def compute(df: pd.DataFrame) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    return (
        (h > h.shift(1))
        & (l < l.shift(1))
        & (c > h.shift(1))
    )
