"""
PPR ∩ Ranging — PPR-паттерн активен ВНЕ трендовой фазы рынка (ADX(14) <= 25, флэт/коридор).

Контрастная пара к ppr_trending.py — для сравнения edge паттерн-таргетов
между трендовыми и флэтовыми барами активации PPR.
"""
import pandas as pd

from .ppr_any import compute as ppr_any
from .trending_adx import compute as trending_adx


def compute(df: pd.DataFrame) -> pd.Series:
    return ppr_any(df) & ~trending_adx(df)
