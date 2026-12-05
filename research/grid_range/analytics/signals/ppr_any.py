"""
PPR Any — объединение бычьего и медвежьего PPR.

Используется когда стратегия торгует обе стороны паттерна и в Feature Lab
нужно искать фичи общие для лонга и шорта (а не направление отдельно).

Пример комбо-сигнала из двух базовых — 2 строки кода.
"""
import pandas as pd

from .ppr_long import compute as ppr_long
from .ppr_short import compute as ppr_short


def compute(df: pd.DataFrame) -> pd.Series:
    return ppr_long(df) | ppr_short(df)
