"""
Пересечение EMA20/EMA100 — вторая (медленная) конфигурация для параллельной ноги матрицы M1.

Параметры заданы явно и НЕ зависят от `PRIMARY`: этот модуль существует, чтобы две ветки
матрицы можно было гонять одновременно, не переключая рабочую конфигурацию линии.
"""
import pandas as pd

from ._ma_cross_core import cross_dir, cross_mask

KIND, SHORT_P, LONG_P = "ema", 20, 100


def compute(df: pd.DataFrame) -> pd.Series:
    """True на баре пересечения EMA20 × EMA100 (любое направление)."""
    return cross_mask(df, SHORT_P, LONG_P, KIND)


def direction(df: pd.DataFrame) -> pd.Series:
    """Знак сделки: +1 лонг / −1 шорт / 0 нет сигнала."""
    return cross_dir(df, SHORT_P, LONG_P, KIND)
