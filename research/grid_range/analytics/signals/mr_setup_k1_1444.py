"""MR-Range, ступень M: маска сетапа носителя K1·1444 (Боллинджер 2.0 · лонг · vol ≥ 0.8).

Единственное определение — `analytics.signals.mr_labels.setup_mask` (бриф MR_Range_ML_2026-10 §3)."""
import pandas as pd

from analytics.signals import mr_labels


def compute(df: pd.DataFrame) -> pd.Series:
    """True на барах сигнала носителя K1·1444."""
    return mr_labels.setup_mask(df, "k1_1444")
