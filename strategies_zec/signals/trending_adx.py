"""
Trending (ADX) — классификатор трендового режима рынка.

True на барах где ADX(14) > 25 — рынок в фазе направленного движения
(а не во флэте/коридоре). Порог и период идентичны классификатору
is_trending из feature_lab/features/regime.py — переиспользуем уже
провалидированную логику, не дублируем с другим порогом.

Назначение: проверка гипотезы "edge паттерн-таргетов концентрируется
в трендовых фазах, во флэте размывается шумом" — комбинируется с
паттерн-маской через ppr_trending / ppr_ranging.
"""
import pandas as pd
import pandas_ta as ta


def compute(df: pd.DataFrame) -> pd.Series:
    adx_df = ta.adx(df["high"], df["low"], df["close"], length=14)
    adx = adx_df.iloc[:, 0]
    return (adx > 25).fillna(False)
