"""
PPR + PinBar Any — совместная маска двух паттернов разворота.

Используется в Feature Lab для подбора фич которые работают на обоих паттернах.
Позволяет строить универсальную модель разворота без привязки к конкретному паттерну.
"""
import pandas as pd

from .ppr_any import compute as ppr_any
from .pinbar_any import compute as pinbar_any


def compute(df: pd.DataFrame) -> pd.Series:
    return ppr_any(df) | pinbar_any(df)
