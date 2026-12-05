"""
Таргет: Absolute Return — магнитуда движения цены через N часов
Гипотеза: XGBoost может предсказать НАСКОЛЬКО СИЛЬНЫМ будет движение (не в какую сторону).
Сигнал волатильности (vol mean-reversion) конвертируется в oracle-совместимый формат:
большой abs_return = рынок двигался активно = потенциальная прибыль.
Oracle корректен: больший таргет → более агрессивная позиция → больше PnL.

DT-исследование 2026-06 (журнал PPRFreqAI_1h_ATR_DT.md): использован как ВТОРОЙ таргет DT-C
(fwd_sharpe × abs_return, ортогональны corr +0.007). ПРЕДСКАЗУЕМ моделью (per-target val-IC 0.139),
НО как entry-фильтр БЕСПОЛЕЗЕН: abs_return БЕЗЗНАКОВЫЙ — «крупный ход» не гарантирует сторону сделки,
а направление уже ловит fwd_sharpe. Двойной таргет НЕ улучшил деньги vs sharpe-only (Calmar 18.3 vs 19.5).
Вывод: магнитуда хороша как co-таргет/oracle, но не как направленный гейт входа. Для входа нужен
ЗНАКОВЫЙ таргет (atr_hit/triple_barrier).
"""
import numpy as np
import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(df: pd.DataFrame, horizon: int, atr_period: int = 14) -> pd.Series:
    """
    target = |log(close[t+horizon] / close[t])| / atr_normalized
    Нормировка на ATR убирает ценовой масштаб и делает таргет стационарным.
    atr_normalized = ATR(atr_period) / close (безразмерная относительная волатильность)
    """
    future_close = df["close"].shift(-horizon)
    abs_log_ret = np.abs(np.log(future_close / df["close"]))

    # Нормировка на текущий ATR/close — делает таргет сравнимым в разных vol-режимах
    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift(1)).abs()
    lc = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean()
    atr_norm = (atr / df["close"]).where(lambda x: x > 1e-8, np.nan)

    target = abs_log_ret / atr_norm
    return target.rename(f"target_abs_ret_{horizon}h_atr{atr_period}")


def reference_feature(df: pd.DataFrame, atr_period: int = 14, **kwargs) -> pd.Series:
    """
    Текущий процентиль нормированного ATR в окне 200 свечей.
    Высокая текущая vol → ожидаем большой abs_return (прямая корреляция).
    """
    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift(1)).abs()
    lc = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean()
    atr_norm = atr / df["close"]
    return atr_norm.rolling(200).rank(pct=True).rename(f"atr_norm_percentile_{atr_period}p")
