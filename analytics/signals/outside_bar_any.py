"""
Outside Bar Any — объединение бычьего и медвежьего outside bar.
"""
import pandas as pd

from .outside_bar_long import compute as ob_long
from .outside_bar_short import compute as ob_short


def compute(df: pd.DataFrame) -> pd.Series:
    return ob_long(df) | ob_short(df)
