"""
C1∧EMA — direction-overlay из ETH_Solo_Research (Пакет C, DA 0.705/0.705 OOS 2024/2026).

Сигнал (обе стороны): бар ВНУТРИ диапазона предыдущей свечи C1 (без геометрии пробоя,
где barrier-метка детерминирована), и знак позиции close в C1 СОВПАДАЕТ со знаком
EMA-режима (ema9 − ema21). Направление сделки = знак c1_pos (в маску не входит —
маска только булева; знак берёт таргет/стратегия).

Формулы 1:1 из analytics/target_lab/_eth_dir_overlay.py (Фаза 1ж, 2026-06-30):
  c1_pos = (close − prev_low) / (prev_high − prev_low) − 0.5
  inside = |c1_pos| < 0.5
  ema9_21 = EMA9(close) − EMA21(close)
  signal = inside & (sign(c1_pos) == sign(ema9_21))
"""
import numpy as np
import pandas as pd


def compute(df: pd.DataFrame) -> pd.Series:
    c = df["close"]
    ph, pl = df["high"].shift(1), df["low"].shift(1)
    c1_range = (ph - pl).replace(0, np.nan)
    c1_pos = (c - pl) / c1_range - 0.5
    inside = (c1_pos > -0.5) & (c1_pos < 0.5)
    ema9_21 = c.ewm(span=9, adjust=False).mean() - c.ewm(span=21, adjust=False).mean()
    sig = inside & (np.sign(c1_pos) == np.sign(ema9_21)) & c1_pos.notna() & ema9_21.notna()
    return sig.fillna(False)


def direction(df: pd.DataFrame) -> pd.Series:
    """Знак сделки правила (+1 лонг / −1 шорт / 0 нет сигнала) — для мета-таргета T25."""
    c = df["close"]
    ph, pl = df["high"].shift(1), df["low"].shift(1)
    c1_range = (ph - pl).replace(0, np.nan)
    c1_pos = (c - pl) / c1_range - 0.5
    sig = compute(df)
    return (np.sign(c1_pos) * sig.astype(float)).fillna(0.0)
