"""
Группа ichimoku: Ichimoku Cloud (Tenkan/Kijun/Senkou/Chikou).
Все фичи lookahead-safe — Senkou A/B используют shift(26) для "текущего облака",
Chikou использует shift(26) (прошлое сдвинутое назад) для сравнения с текущей ценой.
"""
import numpy as np
import pandas as pd

GROUP = "ichimoku"


def _midpoint(high: pd.Series, low: pd.Series, window: int) -> pd.Series:
    """Mid of rolling high/low — основа всех линий Ichimoku."""
    return (high.rolling(window).max() + low.rolling(window).min()) / 2.0


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    c = df["close"]
    h = df["high"]
    l = df["low"]

    # --- Базовые линии (текущие значения, без проекции) ---
    tenkan = _midpoint(h, l, 9)   # Conversion line
    kijun  = _midpoint(h, l, 26)  # Base line

    # ATR-нормированные расстояния от цены до линий (масштаб-инвариантно)
    atr14 = (h - l).rolling(14).mean().replace(0, np.nan)
    out["tk_spread"] = (tenkan - kijun) / atr14            # знак + амплитуда TK cross
    out["price_vs_tenkan"] = (c - tenkan) / atr14
    out["price_vs_kijun"] = (c - kijun) / atr14

    # --- Senkou A/B: "текущее облако" = значения посчитанные 26 баров назад ---
    # Это lookahead-safe потому что shift(+26) — это перенос ПРОШЛОГО в текущий момент
    senkou_a_calc = (tenkan + kijun) / 2.0
    senkou_b_calc = _midpoint(h, l, 52)

    cloud_top = pd.concat(
        [senkou_a_calc.shift(26), senkou_b_calc.shift(26)], axis=1
    ).max(axis=1)
    cloud_bot = pd.concat(
        [senkou_a_calc.shift(26), senkou_b_calc.shift(26)], axis=1
    ).min(axis=1)

    out["cloud_thickness"] = (cloud_top - cloud_bot) / atr14

    # Позиция цены относительно облака: -1 ниже, 0 внутри, +1 выше
    out["price_vs_cloud"] = np.select(
        [c > cloud_top, c < cloud_bot],
        [1.0, -1.0],
        default=0.0,
    )
    out["price_to_cloud_top"] = (c - cloud_top) / atr14
    out["price_to_cloud_bot"] = (c - cloud_bot) / atr14

    # Senkou A vs Senkou B (направление будущего облака сейчас)
    out["senkou_a_vs_b"] = (senkou_a_calc.shift(26) - senkou_b_calc.shift(26)) / atr14

    # --- Chikou span: сравнение текущей цены с ценой 26 баров назад ---
    # shift(+26) даёт close[T-26] на позиции T → разница = текущий close - close прошлый
    out["chikou_dist"] = (c - c.shift(26)) / atr14
    out["chikou_above_price"] = (c > c.shift(26)).astype(float)

    # Сравнение Chikou с прошлым облаком (классический сигнал силы)
    out["chikou_vs_cloud_top_26"] = (c - cloud_top.shift(26)) / atr14
    out["chikou_vs_cloud_bot_26"] = (c - cloud_bot.shift(26)) / atr14

    return out
