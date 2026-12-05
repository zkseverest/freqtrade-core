"""
Группа momentum: RSI / Stochastic / CCI / ROC на разных периодах.
Используется в Feature Lab для подачи в селектор фич.
"""
import pandas as pd
import pandas_ta as ta

GROUP = "momentum"


def build(df: pd.DataFrame) -> pd.DataFrame:
    """Семейство momentum-индикаторов с разными периодами."""
    out = pd.DataFrame(index=df.index)

    for p in [7, 14, 21, 28, 50]:
        out[f"rsi_{p}"] = ta.rsi(df["close"], length=p)

    for p in [9, 14, 21]:
        stoch = ta.stoch(df["high"], df["low"], df["close"], k=p, d=3)
        if stoch is not None and not stoch.empty:
            out[f"stoch_k_{p}"] = stoch.iloc[:, 0]
            out[f"stoch_d_{p}"] = stoch.iloc[:, 1]

    for p in [14, 21, 28]:
        out[f"cci_{p}"] = ta.cci(df["high"], df["low"], df["close"], length=p)

    for p in [10, 20]:
        out[f"roc_{p}"] = ta.roc(df["close"], length=p)

    # Williams %R
    for p in [14, 28]:
        out[f"willr_{p}"] = ta.willr(df["high"], df["low"], df["close"], length=p)

    # ── короткие периоды для таргетов H=3-5 (ETH_Solo 2026-07: короткая
    # момент-автокорреляция на ETH жива — impulse[1-5], roc_4; сетка p>=7 её не видит)
    for p in [3, 5]:
        out[f"roc_{p}"] = ta.roc(df["close"], length=p)
    out["rsi_5"] = ta.rsi(df["close"], length=5)

    return out
