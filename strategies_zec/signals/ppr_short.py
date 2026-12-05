"""
PPR Short (Price Pivot Reversal — медвежий разворот).

3-свечной паттерн:
  C0 (n-2): любая свеча
  C1 (n-1): бычья + high(C1) > high(C0)    → новый локальный максимум
  C2 (n):   медвежья + close(C2) < low(C1) → закрытие ниже low C1
            + high(C2) <= high(C1)          → high не пробил сопротивление

Возвращает True на барах где сработал PPR Short.
"""
import pandas as pd


def compute(df: pd.DataFrame) -> pd.Series:
    h, l, c, o = df["high"], df["low"], df["close"], df["open"]
    prev_h, prev_l, prev_c, prev_o = h.shift(1), l.shift(1), c.shift(1), o.shift(1)
    prev2_h = h.shift(2)

    return (
        (prev_c > prev_o)        # C1 бычья
        & (prev_h > prev2_h)     # новый локальный максимум на C1
        & (c < o)                # C2 медвежья
        & (c < prev_l)           # закрытие ниже low C1
        & (h <= prev_h)          # high не пробил сопротивление
    )
