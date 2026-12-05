"""
Inside Bar Any — любой пробой внутреннего бара (обе стороны, без тренд-контекста).

Симметричная «any»-обёртка (как ppr_any / outside_bar_any) для скрининга/масок:
берёт ВСЕ бары пробоя внутреннего бара независимо от направления и тренда
(`side="both", use_trend=False`). talib не требуется (EMA-контекст не вызывается).
"""
import pandas as pd

from .inside_bar import compute as ib_compute


def compute(df: pd.DataFrame) -> pd.Series:
    return ib_compute(df, side="both", mode="both", use_trend=False)
