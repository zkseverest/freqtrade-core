"""Пересечение скользящих средних сверху вниз (short-сигнал), конфигурация PRIMARY."""
import pandas as pd

from ._ma_cross_core import cross_dir, primary_params


def compute(df: pd.DataFrame) -> pd.Series:
    """True на баре, где короткая средняя пересекла длинную сверху вниз."""
    s, l, k = primary_params()
    return (cross_dir(df, s, l, k) < 0).fillna(False)
