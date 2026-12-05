"""Бары решения H1 «держать»: сделка без тейка жива и лучший ход с входа ≥ 0.9 тейка (каркас ZEC 2h, см. `ma_cross_in_trade`)."""
from __future__ import annotations

import pandas as pd

from .ma_cross_in_trade import in_trade_mask

ACT = 0.9


def compute(df: pd.DataFrame) -> pd.Series:
    """True на барах, где правило H1 принимает решение (касание/удержание за тейком)."""
    return in_trade_mask(df, "notp", ACT)
