"""
Таргет: ATR-нормализованные MFE/MAE — экстремальные экскурсии цены за горизонт N.

Гипотеза: максимальное благоприятное движение (MFE) и максимальная просадка (MAE)
после входа, выраженные в единицах ATR, предсказуемы и напрямую информируют выбор стопа:
  - типичный MAE ≈ 1.0×ATR → стоп в 1×ATR от close часто будет выбит шумом
  - типичный MAE ≈ 0.3-0.5×ATR → более узкий стоп (например low − 0.3×ATR) может пережить шум
    и дать лучший реализованный R/R

Формулы (для direction='long'):
  MFE = (future_high_max − close) / ATR   — макс. благоприятная экскурсия, ≥ 0
  MAE = (close − future_low_min) / ATR    — макс. неблагоприятная экскурсия, ≥ 0
  ratio = MFE / MAE                        — реализованный potential risk/reward

Для direction='short' — зеркально: MFE = (close − future_low_min)/ATR, MAE = (future_high_max − close)/ATR.

future_high_max / future_low_min — rolling(horizon).max()/.min() по СЛЕДУЮЩИМ horizon барам
(паттерн идентичен dual_barrier.py — корректный lookahead через .shift(-horizon)).
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(
    df: pd.DataFrame,
    horizon: int,
    mode: str = "mae",
    direction: str = "long",
    atr_period: int = 14,
    clip: float = 6.0,
) -> pd.Series:
    """
    mode: 'mae' | 'mfe' | 'ratio'.
    direction: 'long' | 'short' — относительно какой стороны считаем избыток/просадку.
    MFE и MAE неотрицательны и нормированы на ATR(atr_period), клипуются в [0, clip].
    ratio = MFE / MAE, тоже клипуется в [0, clip].
    """
    close = df["close"]
    atr = ta.atr(df["high"], df["low"], df["close"], length=atr_period).replace(0, np.nan)

    fwd_high = df["high"].rolling(horizon).max().shift(-horizon)
    fwd_low = df["low"].rolling(horizon).min().shift(-horizon)

    if direction == "long":
        mfe = (fwd_high - close) / atr
        mae = (close - fwd_low) / atr
    else:  # short
        mfe = (close - fwd_low) / atr
        mae = (fwd_high - close) / atr

    mfe = mfe.clip(lower=0, upper=clip)
    mae = mae.clip(lower=0, upper=clip)

    if mode == "mfe":
        return mfe.rename(f"mfe_atr_{direction}_h{horizon}")
    elif mode == "ratio":
        ratio = (mfe / mae.replace(0, np.nan)).clip(upper=clip)
        return ratio.rename(f"mfe_mae_ratio_{direction}_h{horizon}")
    else:  # mae
        return mae.rename(f"mae_atr_{direction}_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int,
    direction: str = "long",
    atr_period: int = 14,
    **kwargs,
) -> pd.Series:
    """
    Past-only: текущая нормированная волатильность ATR/close.
    Проверяем гипотезу: режим волатильности на входе предсказывает масштаб
    будущих ATR-нормированных экскурсий (если ATR уже впитал режим — связь будет слабой,
    это и есть содержательный результат для интерпретации IC).
    """
    atr = ta.atr(df["high"], df["low"], df["close"], length=atr_period)
    feat = atr / df["close"]
    return feat.replace([np.inf, -np.inf], np.nan).rename(f"atr{atr_period}_ratio")
