"""
Таргет: Dual Barrier нормированный на ATR (REWORK от dual_barrier).

Проблема оригинала: max_profit в % от close поглощает смену волатильного режима
(Q1 2025 BTC ходит дальше в %, Q2 меньше) → σ = 7–54.

Решение: делим на ATR(14) → таргет в ATR-единицах.
В любом режиме цена движется на схожее число ATR (по определению), а не схожий %.

Формулы:
  profit_atr  = (max(high[t+1..t+N]) - close[t]) / ATR[t]   ∈ [0, clip]
  loss_atr    = (min(low[t+1..t+N])  - close[t]) / ATR[t]   ∈ [-clip, 0]
  net_atr     = profit_atr + loss_atr                         ∈ [-clip, clip]
                > 0 = больше апсайда чем даунсайда (long opportunity)
                < 0 = больше даунсайда (short opportunity)

Oracle:
  profit_atr: только long-сигналы (target ≥ 0 всегда)
  net_atr: 2-сторонний (направленный)

reference_feature: (close - EMA100) / ATR — позиция в ATR-пространстве (EMA ATR таргет).
Тест: предсказывает ли текущая mean-reversion позиция ATR-нормированный апсайд?
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

TARGET_TYPE = "regression"
HORIZON_TYPE = "barrier"


def compute(
    df: pd.DataFrame,
    horizon: int,
    mode: str = "profit",
    clip: float = 15.0,
    atr_period: int = 14,
) -> pd.Series:
    """
    mode='profit': (fwd_max_high - close) / ATR, clip [0, clip]
    mode='loss':   (fwd_min_low  - close) / ATR, clip [-clip, 0]
    mode='net':    profit_atr + loss_atr,         clip [-clip, clip]
    """
    close    = df["close"]
    atr      = ta.atr(df["high"], df["low"], df["close"], length=atr_period)
    atr_safe = atr.replace(0, np.nan)

    # rolling max/min по следующим horizon барам
    fwd_high = df["high"].rolling(horizon).max().shift(-horizon)
    fwd_low  = df["low"].rolling(horizon).min().shift(-horizon)

    profit_atr = (fwd_high - close) / atr_safe
    loss_atr   = (fwd_low  - close) / atr_safe   # отрицательное

    if mode == "profit":
        return profit_atr.clip(0, clip).rename(f"profit_atr_h{horizon}")
    elif mode == "loss":
        return loss_atr.clip(-clip, 0).rename(f"loss_atr_h{horizon}")
    else:  # net
        return (profit_atr + loss_atr).clip(-clip, clip).rename(f"net_atr_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int,
    atr_period: int = 14,
    ema_period: int = 100,
    **kwargs,
) -> pd.Series:
    """
    (close - EMA100) / ATR — текущая позиция в ATR-пространстве.
    Предсказывает ли отклонение от EMA будущий ATR-нормированный апсайд?
    Mean-reversion: выше EMA → меньше апсайда → отрицательный IC.
    Momentum:       выше EMA → больше апсайда → положительный IC.
    Любой случай |IC| > 0 полезен.
    """
    ema = ta.ema(df["close"], length=ema_period)
    atr = ta.atr(df["high"], df["low"], df["close"], length=atr_period)
    return ((df["close"] - ema) / atr.replace(0, np.nan)).rename(
        f"dist_ema{ema_period}_atr{atr_period}"
    )
