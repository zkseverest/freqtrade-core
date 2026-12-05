"""
Группа derivatives: funding rate, open interest.
ВНИМАНИЕ: ожидает в df колонки 'funding_rate' и/или 'open_interest'.
Они подмешиваются в стратегию через dataprovider.historic_ohlcv() + ccxt.
Если колонок нет — группа возвращает пустой DataFrame (тихо пропускается).
"""
import numpy as np
import pandas as pd

GROUP = "derivatives"


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    has_funding = "funding_rate" in df.columns
    has_oi = "open_interest" in df.columns
    if not has_funding and not has_oi:
        return out

    if has_funding:
        fr = df["funding_rate"]
        out["funding_rate"] = fr
        out["funding_abs"] = fr.abs()
        out["funding_ema_24"] = fr.ewm(span=24).mean()
        # Экстремальные funding (топ-5% по модулю на окне)
        q95 = fr.abs().rolling(200).quantile(0.95)
        out["funding_extreme"] = (fr.abs() > q95).astype(int)
        out["funding_sign_change"] = (np.sign(fr) != np.sign(fr.shift(1))).astype(int)

    if has_oi:
        oi = df["open_interest"]
        out["oi_change_1"] = oi.pct_change(1)
        out["oi_change_24"] = oi.pct_change(24)
        out["oi_zscore_100"] = (oi - oi.rolling(100).mean()) / oi.rolling(100).std()
        # OI / Volume (насколько позиции "тяжёлые" относительно оборота)
        out["oi_volume_ratio"] = oi / df["volume"].rolling(24).sum()
        # OI растёт + цена растёт = long buildup; OI растёт + цена падает = short buildup
        out["oi_price_div"] = np.sign(oi.pct_change(6)) * np.sign(df["close"].pct_change(6))

    return out