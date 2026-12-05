"""
PPR Long (Price Pivot Reversal — бычий разворот).

3-свечной паттерн:
  C0 (n-2): любая свеча — C0-агностичный
  C1 (n-1): медвежья + low(C1) < low(C0)   → новый локальный минимум
  C2 (n):   бычья + close(C2) > high(C1)   → закрытие выше high C1
            + low(C2) >= low(C1)            → low не пробивает поддержку

Возвращает True на барах где сработал PPR Long.
"""
import pandas as pd


def compute(df: pd.DataFrame) -> pd.Series:
    h, l, c, o = df["high"], df["low"], df["close"], df["open"]
    prev_h, prev_l, prev_c, prev_o = h.shift(1), l.shift(1), c.shift(1), o.shift(1)
    prev2_l = l.shift(2)

    return (
        (prev_c < prev_o)        # C1 медвежья
        & (prev_l < prev2_l)     # новый локальный минимум на C1
        & (c > o)                # C2 бычья
        & (c > prev_h)           # закрытие выше high C1
        & (l >= prev_l)          # low не пробил поддержку
    )
