"""PinBar Any — объединение Hammer и Shooting Star."""
import pandas as pd

from .pinbar_long import compute as pinbar_long
from .pinbar_short import compute as pinbar_short


def compute(df: pd.DataFrame) -> pd.Series:
    return pinbar_long(df) | pinbar_short(df)
