"""
Таргет: PPR-Native Structural Target — барьеры из структуры паттерна, не ATR.

Гипотеза: Структурные уровни предыдущей свечи (C1) точнее предсказывают
направление движения, чем ATR-нормированные барьеры. SL = структурный минимум/максимум C1,
TP = 2× размер C1 — те же уровни что использует реальная PPR стратегия.

Формулы:
  C1_range = prev_high - prev_low    (диапазон предыдущей свечи)
  TP_long  = close + tp_mult × C1_range
  SL_long  = prev_low                (структурный минимум C1)
  TP_short = close - tp_mult × C1_range
  SL_short = prev_high               (структурный максимум C1)

Лейбл (Triple-Barrier логика):
  +1.0 → TP_long  сработал первым  (long opportunity)
  -1.0 → TP_short сработал первым  (short opportunity)
   0.0 → тайм-аут (ничего не сработало в горизонте N)

Reference feature:
  Позиция close относительно C1:
  (close - prev_low) / C1_range - 0.5
  < 0 → нижняя зона C1 (паттерн лонга, pullback к prev_low)
  > 0 → верхняя зона C1 (паттерн шорта, pullback к prev_high)

Отличие от Triple Barrier: барьеры масштабируются к силе предыдущего движения,
а не к текущей ATR — устраняет ARCH-артефакт (IC≠тавтология).
"""
import numpy as np
import pandas as pd

TARGET_TYPE = "regression"   # {-1, 0, +1} float, аналог Triple Barrier
HORIZON_TYPE = "barrier"


def compute(
    df: pd.DataFrame,
    horizon: int,
    tp_mult: float = 2.0,
) -> pd.Series:
    """
    First-hit по структурным уровням C1.
    horizon — окно поиска (в барах).
    tp_mult — кратность C1_range для TP.
    """
    close = df["close"].values
    high  = df["high"].values
    low   = df["low"].values

    n = len(close)
    labels = np.zeros(n, dtype=np.float32)

    for i in range(1, n - horizon):
        prev_h = high[i - 1]
        prev_l = low[i - 1]
        c1_range = prev_h - prev_l

        if c1_range <= 0:
            continue

        entry    = close[i]
        tp_long  = entry + tp_mult * c1_range
        sl_long  = prev_l
        tp_short = entry - tp_mult * c1_range
        sl_short = prev_h

        fh = high[i + 1: i + 1 + horizon]
        fl = low [i + 1: i + 1 + horizon]

        long_tp_hits  = np.where(fh >= tp_long)[0]
        long_sl_hits  = np.where(fl <= sl_long)[0]
        short_tp_hits = np.where(fl <= tp_short)[0]
        short_sl_hits = np.where(fh >= sl_short)[0]

        long_tp_idx  = long_tp_hits[0]  if len(long_tp_hits)  else horizon
        long_sl_idx  = long_sl_hits[0]  if len(long_sl_hits)  else horizon
        short_tp_idx = short_tp_hits[0] if len(short_tp_hits) else horizon
        short_sl_idx = short_sl_hits[0] if len(short_sl_hits) else horizon

        long_hit  = long_tp_idx  < long_sl_idx
        short_hit = short_tp_idx < short_sl_idx

        if long_hit and (not short_hit or long_tp_idx <= short_tp_idx):
            labels[i] = 1.0
        elif short_hit:
            labels[i] = -1.0
        # else: 0.0 — тайм-аут или оба SL выбиты

    target = pd.Series(labels, index=df.index)
    target.iloc[0] = np.nan           # нет prev_high/prev_low для первой свечи
    target.iloc[-horizon:] = np.nan   # нет будущего окна
    return target.rename(f"ppr_native_h{horizon}_k{tp_mult}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int,
    tp_mult: float = 2.0,
    **kwargs,
) -> pd.Series:
    """
    Структурная позиция close внутри C1 предыдущей свечи.
    0 = середина C1, <0 = нижняя зона (лонг), >0 = верхняя (шорт).
    """
    prev_high = df["high"].shift(1)
    prev_low  = df["low"].shift(1)
    c1_range  = (prev_high - prev_low).replace(0, np.nan)
    feat = (df["close"] - prev_low) / c1_range - 0.5
    return feat.clip(-2.0, 2.0).rename("ppr_c1_position")
