"""
Группа microstructure: структура свечи (body/wicks/gaps/CVD proxy).
"""
import numpy as np
import pandas as pd

GROUP = "microstructure"


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]
    rng = (h - l).replace(0, np.nan)

    # Тело и тени относительно диапазона свечи
    out["body_ratio"] = (c - o).abs() / rng
    out["upper_wick_ratio"] = (h - np.maximum(o, c)) / rng
    out["lower_wick_ratio"] = (np.minimum(o, c) - l) / rng
    out["close_position"] = (c - l) / rng
    out["open_position"] = (o - l) / rng

    # Гэпы между свечами
    prev_c = c.shift(1)
    out["gap_open"] = (o - prev_c) / prev_c
    out["gap_filled"] = ((l <= prev_c) & (o > prev_c)).astype(int)

    # Направление и сила
    out["direction"] = np.sign(c - o)
    out["true_range_rel"] = rng / c

    # Streak направления (накопленное движение в одну сторону)
    sign = np.sign(c - c.shift(1)).fillna(0)
    out["streak"] = sign.groupby((sign != sign.shift()).cumsum()).cumsum()

    # CVD proxy — кумулятивный signed volume
    signed_vol = v * np.sign(c - o)
    out["cvd_change_20"] = signed_vol.rolling(20).sum()
    out["cvd_change_50"] = signed_vol.rolling(50).sum()
    # Нормированный CVD (относительный, без накопления)
    out["cvd_rel_20"] = signed_vol.rolling(20).sum() / v.rolling(20).sum()

    # VWAP отклонение (rolling 24-bar)
    typical = (h + l + c) / 3
    vwap_num = (typical * v).rolling(24).sum()
    vwap_den = v.rolling(24).sum()
    out["vwap_dist_24"] = (c - vwap_num / vwap_den) / c

    # ── stop-hunt / path (ETH_Solo 2026-07: сделки убивает MAE первых часов;
    # фичи для path-таргетов T22-T25 и MR-сетапов) ────────────────────────────
    # Асимметрия теней за 12 баров: >0 — нижние тени длиннее (проколы вниз выкупают)
    out["wick_asym_12"] = (out["lower_wick_ratio"] - out["upper_wick_ratio"]).rolling(12).mean()
    # Частота свипов за 24 бара: прокол экстремума прошлого 12-бар окна с возвратом
    # (закрытие обратно за уровень) — интенсивность стоп-ханта; бинарные -> rate [0,1]
    lo12 = l.rolling(12).min().shift(1)
    hi12 = h.rolling(12).max().shift(1)
    out["sweep_low_rate_24"] = ((l < lo12) & (c > lo12)).astype(float).rolling(24).mean()
    out["sweep_high_rate_24"] = ((h > hi12) & (c < hi12)).astype(float).rolling(24).mean()

    return out
