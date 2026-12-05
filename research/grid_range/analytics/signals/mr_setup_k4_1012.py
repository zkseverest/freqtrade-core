"""MR-Range, ступень M: маска сетапа носителя K4·1012 (та же, что у K4·1444: носители отличаются только барьером).

Единственное определение — `analytics.signals.mr_labels.setup_mask` (бриф MR_Range_ML_2026-10 §3)."""
import pandas as pd

from analytics.signals import mr_labels


def compute(df: pd.DataFrame) -> pd.Series:
    """True на барах сигнала носителя K4·1012."""
    return mr_labels.setup_mask(df, "k4_1012")
