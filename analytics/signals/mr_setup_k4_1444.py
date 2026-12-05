"""MR-Range, ступень M: маска сетапа носителя K4·1444 (сигналы узла без ML: вход каркаса, состояние, vol, сторона).

Единственное определение — `analytics.signals.mr_labels.setup_mask` (бриф MR_Range_ML_2026-10 §3); этот файл — имя для
`mask: mr_setup_k4_1444` в Target Lab / Feature Lab."""
import pandas as pd

from analytics.signals import mr_labels


def compute(df: pd.DataFrame) -> pd.Series:
    """True на барах сигнала носителя K4·1444."""
    return mr_labels.setup_mask(df, "k4_1444")
