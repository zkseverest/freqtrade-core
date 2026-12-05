"""Бары решения внутри сделки без тейка (стоп / тайм-барьер 72), каркас ZEC 2h — см. `ma_cross_in_trade`."""
from __future__ import annotations

import pandas as pd

from .ma_cross_in_trade import in_trade_mask


def compute(df: pd.DataFrame) -> pd.Series:
    """True, пока сделка сегмента без тейка жива (c+1 … c+71, стопа не было)."""
    return in_trade_mask(df, "notp", 0.0)
