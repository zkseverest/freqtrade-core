"""
PPR ∩ Trending — PPR-паттерн активен В трендовой фазе рынка (ADX(14) > 25).

Используется для проверки гипотезы: edge паттерн-таргетов (trailing_stop_2rr,
excursion_atr) концентрируется в трендовых фазах и размывается шумом во флэте.
Парная маска для контраста — ppr_ranging.py (ADX(14) <= 25).
"""
import pandas as pd

from .ppr_any import compute as ppr_any
from .trending_adx import compute as trending_adx


def compute(df: pd.DataFrame) -> pd.Series:
    return ppr_any(df) & trending_adx(df)
