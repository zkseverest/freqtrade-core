"""MR-Range, ступень M (этап 2, 4h): маска сетапа носителя K3·6204 (отклонение от EMA50 ≥ 2 ATR · ER-ранг ≤ 0.3 · vol ≥ 0.5 · обе стороны).

Единственное определение — `analytics.signals.mr_labels.setup_mask` (бриф MR_Range_ML_2026-10 §3)."""
import pandas as pd

from analytics.signals import mr_labels


def compute(df: pd.DataFrame) -> pd.Series:
    """True на барах сигнала носителя K3·6204 (лонг или шорт)."""
    return mr_labels.setup_mask(df, "k3_6204")
