"""Бары решения H2 «резать»: сделка с тейком жива (тейка не было) и лучший ход ≥ 0.5 тейка (каркас ZEC 2h, см. `ma_cross_in_trade`)."""
from __future__ import annotations

import pandas as pd

from .ma_cross_in_trade import in_trade_mask

ACT = 0.5


def compute(df: pd.DataFrame) -> pd.Series:
    """True на барах, где правило H2 принимает решение (в прибыли ≥ 0.5 тейка, тейк не достигнут)."""
    return in_trade_mask(df, "tp", ACT)
