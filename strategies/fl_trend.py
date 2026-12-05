"""
Группа trend: EMA distances / MACD / ADX / SuperTrend.
"""
import pandas as pd
import pandas_ta as ta

GROUP = "trend"


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # Расстояние цены от EMA — главная trend-фича
    for p in [10, 20, 50, 100, 200]:
        ema = ta.ema(df["close"], length=p)
        out[f"ema_dist_{p}"] = (df["close"] - ema) / df["close"]

    # Расстояние EMA друг от друга (cross-period spread)
    ema20 = ta.ema(df["close"], length=20)
    ema50 = ta.ema(df["close"], length=50)
    ema200 = ta.ema(df["close"], length=200)
    out["ema_spread_20_50"] = (ema20 - ema50) / df["close"]
    out["ema_spread_50_200"] = (ema50 - ema200) / df["close"]

    # MACD — ÷close + clip: сырой MACD в единицах цены нестационарен (масштаб зависит
    # от уровня цены → невалиден на OOS). Нормируем на close, обрезаем хвосты (Ошибка #30).
    macd = ta.macd(df["close"])
    if macd is not None and not macd.empty:
        c = df["close"]
        out["macd"] = (macd.iloc[:, 0] / c).clip(-0.15, 0.15)
        out["macd_hist"] = (macd.iloc[:, 1] / c).clip(-0.10, 0.10)
        out["macd_signal"] = (macd.iloc[:, 2] / c).clip(-0.15, 0.15)

    # ADX (тренд силы)
    for p in [14, 28]:
        adx = ta.adx(df["high"], df["low"], df["close"], length=p)
        if adx is not None and not adx.empty:
            out[f"adx_{p}"] = adx.iloc[:, 0]
            out[f"dmp_{p}"] = adx.iloc[:, 1]
            out[f"dmn_{p}"] = adx.iloc[:, 2]

    # SuperTrend direction
    st = ta.supertrend(df["high"], df["low"], df["close"], length=10, multiplier=3.0)
    if st is not None and not st.empty:
        # Колонки: SUPERT_..., SUPERTd_... (direction), SUPERTl_..., SUPERTs_...
        for col in st.columns:
            if "SUPERTd" in col:
                out["supertrend_dir"] = st[col]
                break

    return out