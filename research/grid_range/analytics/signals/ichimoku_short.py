"""
Ichimoku Short (классический медвежий сетап — зеркало ichimoku_long.py).

  1. Цена ПОД облаком:      close < cloud_bot(t)
  2. Tenkan(9) < Kijun(26):  медвежье состояние TK.
  3. Chikou-подтверждение:   close < close.shift(26).

Возвращает True на барах где сработал Ichimoku Short.
"""
import pandas as pd


def _donchian_mid(high: pd.Series, low: pd.Series, window: int) -> pd.Series:
    return (high.rolling(window).max() + low.rolling(window).min()) / 2.0


def compute(df: pd.DataFrame) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]

    tenkan = _donchian_mid(h, l, 9)
    kijun = _donchian_mid(h, l, 26)
    senkou_a = (tenkan + kijun) / 2.0
    senkou_b = _donchian_mid(h, l, 52)

    cloud_bot = pd.concat([senkou_a.shift(26), senkou_b.shift(26)], axis=1).min(axis=1)

    return (
        (c < cloud_bot)          # 1. цена под облаком
        & (tenkan < kijun)       # 2. TK медвежье состояние
        & (c < c.shift(26))      # 3. Chikou-подтверждение
    )
