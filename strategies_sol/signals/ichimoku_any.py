"""
Ichimoku Any — объединение бычьего и медвежьего классического сетапа.

Используется когда стратегия торгует обе стороны паттерна и в Target Lab /
Feature Lab нужно искать сигнал общий для лонга и шорта (а не направление отдельно).
"""
import pandas as pd

from .ichimoku_long import compute as ichimoku_long
from .ichimoku_short import compute as ichimoku_short


def compute(df: pd.DataFrame) -> pd.Series:
    return ichimoku_long(df) | ichimoku_short(df)
