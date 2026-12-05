"""
Outside Bar Short — медвежий outside bar (engulfing с прорывом вниз).

Условия:
  high(t) > high(t-1)         — поглощает максимум
  low(t)  < low(t-1)          — поглощает минимум
  close(t) < low(t-1)         — закрытие ниже предыдущего минимума (медвежий прорыв)
"""
import pandas as pd


def compute(df: pd.DataFrame) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    return (
        (h > h.shift(1))
        & (l < l.shift(1))
        & (c < l.shift(1))
    )
