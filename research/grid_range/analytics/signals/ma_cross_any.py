"""Пересечение скользящих средних (рабочая конфигурация PRIMARY) — обе стороны."""
import pandas as pd

from ._ma_cross_core import cross_dir, cross_mask, primary_params


def compute(df: pd.DataFrame) -> pd.Series:
    """True на баре, где короткая средняя пересекла длинную (вверх или вниз)."""
    s, l, k = primary_params()
    return cross_mask(df, s, l, k)


def direction(df: pd.DataFrame) -> pd.Series:
    """Знак сделки правила: +1 лонг / −1 шорт / 0 нет сигнала."""
    s, l, k = primary_params()
    return cross_dir(df, s, l, k)
