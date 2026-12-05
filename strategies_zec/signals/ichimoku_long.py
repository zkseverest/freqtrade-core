"""
Ichimoku Long (классический бычий сетап — 3 условия одновременно).

  1. Цена НАД облаком:      close > cloud_top(t)
     cloud_top = max(senkou_a, senkou_b), где senkou_a/b считаются по классическим
     формулам Tenkan/Kijun/Donchian-52 и переносятся на 26 баров вперёд —
     здесь это эквивалентно "текущее облако" = значения, посчитанные 26 баров назад
     (shift(26), lookahead-safe: перенос ПРОШЛОГО в настоящее).
  2. Tenkan(9) > Kijun(26):  бычье состояние конверсионной/базовой линии (TK).
  3. Chikou-подтверждение:   close > close.shift(26) — цена сейчас выше цены
     26 баров назад (эквивалент "Chikou Span выше графика цены" в классической системе).

Возвращает True на барах где сработал Ichimoku Long.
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

    cloud_top = pd.concat([senkou_a.shift(26), senkou_b.shift(26)], axis=1).max(axis=1)

    return (
        (c > cloud_top)          # 1. цена над облаком
        & (tenkan > kijun)       # 2. TK бычье состояние
        & (c > c.shift(26))      # 3. Chikou-подтверждение
    )
