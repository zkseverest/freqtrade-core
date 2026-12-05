"""
Пересечение EMA10/EMA50 — крест пар BAND и ATOM линии MACross-4h (ночь №3, SixPairs).

Параметры заданы явно и НЕ зависят от `PRIMARY` — модуль нужен, чтобы Feature Lab и Target Lab
размечали события на том же кресте, на котором торгует стратегия этих пар.
"""
import pandas as pd

from ._ma_cross_core import cross_dir, cross_mask

KIND, SHORT_P, LONG_P = "ema", 10, 50


def compute(df: pd.DataFrame) -> pd.Series:
    """True на баре пересечения EMA10 × EMA50 (любое направление)."""
    return cross_mask(df, SHORT_P, LONG_P, KIND)


def direction(df: pd.DataFrame) -> pd.Series:
    """Знак сделки: +1 лонг / −1 шорт / 0 нет сигнала."""
    return cross_dir(df, SHORT_P, LONG_P, KIND)
