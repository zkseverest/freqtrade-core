"""MR-Range, ступень M: объединение масок сетапа носителей 2h (маска рыночных голов mae / ext / pa).

Единственное определение — `analytics.signals.mr_labels.setup_mask_any` (бриф MR_Range_ML_2026-10 §3)."""
import pandas as pd

from analytics.signals import mr_labels


def compute(df: pd.DataFrame) -> pd.Series:
    """True на барах сигнала любого носителя 2h (K4·1444 / K4·1012 / K2·388 / K1·1444)."""
    return mr_labels.setup_mask_any(df, mr_labels.CARRIERS_2H)
