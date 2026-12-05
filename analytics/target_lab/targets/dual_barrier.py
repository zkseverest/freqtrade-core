"""
Таргет: Двойной барьер — max_profit и min_loss за горизонт N.

Гипотеза: Прибыльная сделка — это та где максимальная потенциальная прибыль
(future high vs entry) превышает максимальную потенциальную просадку
(future low vs entry). "Net opportunity score" = max_profit - abs(min_loss).

Варианты:
  net_hN    — max_profit - |min_loss| (net long opportunity score)
              > 0: выгодно для лонга, < 0: выгодно для шорта
  profit_hN — только max_profit (future best case)
  loss_hN   — только min_loss (future worst case, отрицательное)

Для Oracle:
  net target > threshold → long, < -threshold → short
  Oracle проверяет: когда score > 0, идёт ли реальный close_t+N вверх?

Связь с ORBFreqAIStrategy_v6:
  Там &-min_loss = min_loss_hN (один из двух барьеров).
  Здесь расширяем до обоих барьеров и их разности.

⚠️ Tradability-метрика для 'net' варианта особая:
   capture = |net_score| / max(max_profit, |min_loss|) = АСИММЕТРИЯ возможности.
   1.0 = полная асимметрия (только вверх или только вниз), 0 = симметрично.
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

TARGET_TYPE = "regression"
HORIZON_TYPE = "barrier"


def compute(
    df: pd.DataFrame,
    horizon: int,
    mode: str = "net",
    clip: float = 0.15,
) -> pd.Series:
    """
    mode='net':    max_profit - abs(min_loss). Диапазон: [-clip, +clip].
    mode='profit': (future_high_max - close) / close. Диапазон: [0, clip].
    mode='loss':   (future_low_min - close) / close. Диапазон: [-clip, 0].

    future_high_max = rolling(horizon).max() по СЛЕДУЮЩИМ horizon барам.
    future_low_min  = rolling(horizon).min() по СЛЕДУЮЩИМ horizon барам.
    """
    close = df["close"]

    # rolling max/min по следующим horizon барам (паттерн из tradability.py)
    fwd_high = df["high"].rolling(horizon).max().shift(-horizon)
    fwd_low  = df["low"].rolling(horizon).min().shift(-horizon)

    max_profit = (fwd_high - close) / close
    min_loss   = (fwd_low  - close) / close  # отрицательное значение

    if mode == "profit":
        return max_profit.clip(0, clip).rename(f"max_profit_h{horizon}")
    elif mode == "loss":
        return min_loss.clip(-clip, 0).rename(f"min_loss_h{horizon}")
    else:  # net
        net = (max_profit + min_loss).clip(-clip, clip)  # min_loss уже отрицательный → вычитается
        return net.rename(f"net_barrier_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int,
    atr_period: int = 14,
    **kwargs,
) -> pd.Series:
    """
    Past-only: нормированная волатильность ATR/close.
    Высокая волатильность → широкие барьеры → больше шансов достичь TP.
    Должна коррелировать с max_profit.
    """
    atr = ta.atr(df["high"], df["low"], df["close"], length=atr_period)
    feat = atr / df["close"]
    return feat.replace([np.inf, -np.inf], np.nan).rename(f"atr{atr_period}_ratio")
