"""
Grid 1h / 4h, часть 5 (бриф `agent/factory/briefs/Grid_1h4h_P5_2026-10.md` §2.2): волатильность Гармана — Класса на барах ТФ — единая точка истины для стенда
`analytics/runs/grid_range/gc_stand.py` и движка `strategies_gs/GridRangeP5.py`. Формула — Feature Lab `analytics/feature_lab/features/volatility.py`
(`gk_vol_<p>`): gk_vol_n = sqrt(mean_n[0.5 · ln(H / L)² − (2 · ln 2 − 1) · ln(C / O)²]); значение бара t включает сам бар t (решение принимается на его закрытии —
заглядывания нет), окно — n последних баров ТФ (rolling без min_periods: неполное окно и пропуски данных → NaN).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def gk_vol(df: pd.DataFrame, n: int) -> pd.Series:
    """Волатильность Гармана — Класса за n баров (те же операции и порядок, что у Feature Lab `volatility.build`)."""
    log_hl_sq = 0.5 * np.log(df["high"] / df["low"]) ** 2
    log_co_sq = (2 * np.log(2) - 1) * np.log(df["close"] / df["open"]) ** 2
    gk = log_hl_sq - log_co_sq
    return np.sqrt(gk.rolling(int(n)).mean())
