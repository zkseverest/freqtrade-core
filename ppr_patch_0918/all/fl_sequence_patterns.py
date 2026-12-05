"""
Группа sequence_patterns: структура последних N свечей.
То что читает человек-трейдер с графика: persistence, HH/HL, расширение диапазона,
бинарные подписи направлений. Все фичи lookahead-safe (только rolling/прошлое).
"""
import numpy as np
import pandas as pd

GROUP = "sequence_patterns"


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    c = df["close"]
    o = df["open"]
    h = df["high"]
    l = df["low"]

    direction = np.sign(c - o).fillna(0)  # +1 бычья, -1 медвежья, 0 doji

    # --- Persistence: сколько подряд баров в одном направлении ---
    # Накопленный счётчик одной полярности
    for w in [3, 5, 8]:
        out[f"same_dir_count_{w}"] = direction.rolling(w).apply(
            lambda x: (x == x.iloc[-1]).sum(), raw=False
        )
        out[f"bullish_share_{w}"] = (direction == 1).rolling(w).mean()

    # --- Higher-Highs / Higher-Lows: Dow Theory классификация тренда ---
    for w in [5, 10, 20]:
        # Сколько раз high обновлял локальный максимум за окно
        out[f"hh_count_{w}"] = (h > h.shift(1)).rolling(w).sum()
        out[f"hl_count_{w}"] = (l > l.shift(1)).rolling(w).sum()
        out[f"lh_count_{w}"] = (h < h.shift(1)).rolling(w).sum()
        out[f"ll_count_{w}"] = (l < l.shift(1)).rolling(w).sum()
        # Композитный uptrend score: (HH + HL - LH - LL) / w → [-1, 1]
        out[f"trend_structure_{w}"] = (
            out[f"hh_count_{w}"] + out[f"hl_count_{w}"]
            - out[f"lh_count_{w}"] - out[f"ll_count_{w}"]
        ) / w

    # --- Range Expansion / Contraction ---
    bar_range = h - l
    for short, long in [(5, 20), (10, 50)]:
        short_mean = bar_range.rolling(short).mean()
        long_mean = bar_range.rolling(long).mean().replace(0, np.nan)
        out[f"range_expansion_{short}_{long}"] = short_mean / long_mean

    # NR4/NR7: последний бар имеет самый узкий диапазон из N (squeeze signal)
    out["is_nr4"] = (bar_range == bar_range.rolling(4).min()).astype(float)
    out["is_nr7"] = (bar_range == bar_range.rolling(7).min()).astype(float)

    # WR4/WR7: самый широкий из N (climax)
    out["is_wr4"] = (bar_range == bar_range.rolling(4).max()).astype(float)
    out["is_wr7"] = (bar_range == bar_range.rolling(7).max()).astype(float)

    # --- Бинарные подписи направлений (компактное описание паттерна) ---
    # 8-битная подпись последних 8 баров, нормированная к [0, 1]
    is_up = (c > o).astype(int)
    for w in [4, 8]:
        weights = 2 ** np.arange(w)[::-1]
        signature = is_up.rolling(w).apply(
            lambda x: np.dot(x.values.astype(int), weights) / (2 ** w - 1),
            raw=False
        )
        out[f"dir_signature_{w}"] = signature

    # --- Streak метрики ---
    # Длина текущей бычьей/медвежьей серии
    bull = (direction == 1).astype(int)
    bear = (direction == -1).astype(int)
    out["bull_streak"] = bull * (bull.groupby((bull == 0).cumsum()).cumsum())
    out["bear_streak"] = bear * (bear.groupby((bear == 0).cumsum()).cumsum())

    # --- Inside / Outside bars (volatility regime) ---
    out["is_inside_bar"] = ((h < h.shift(1)) & (l > l.shift(1))).astype(float)
    out["is_outside_bar"] = ((h > h.shift(1)) & (l < l.shift(1))).astype(float)
    for w in [10, 20]:
        out[f"inside_bar_density_{w}"] = out["is_inside_bar"].rolling(w).mean()
        out[f"outside_bar_density_{w}"] = out["is_outside_bar"].rolling(w).mean()

    # --- Close position в N-баровом диапазоне (наследник swing_position) ---
    # Здесь другой угол: где находится текущий close относительно близких N баров
    for w in [3, 5, 8]:
        rng_high = h.rolling(w).max()
        rng_low = l.rolling(w).min()
        rng = (rng_high - rng_low).replace(0, np.nan)
        out[f"close_pos_in_{w}_range"] = (c - rng_low) / rng

    return out
