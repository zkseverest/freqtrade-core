"""MR-Range, ступень M v4: маска сетапа ослабленного носителя K2 `k2_l8` (RSI 29/71 · лонг · vol ≥ 0.8; бриф MR_Range_ML_2026-10 §11.1).

Единственное определение — `analytics.signals.mr_labels.setup_mask`."""
import pandas as pd

from analytics.signals import mr_labels


def compute(df: pd.DataFrame) -> pd.Series:
    """True на барах сигнала носителя k2_l8."""
    return mr_labels.setup_mask(df, "k2_l8")
