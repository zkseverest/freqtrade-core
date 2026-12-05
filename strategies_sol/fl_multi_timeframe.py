"""
Группа multi_timeframe: фичи с 4h и 1d ресэмплингом из 1h данных.
Ресэмплинг через pandas resample() — НЕ dp.get_pair_dataframe() (всегда пустой).
Эти фичи (#1-4 в FI модели) не видел FL с маской PPR т.к. на 578 барах
медленно меняющиеся 4h/1d фичи выглядят менее дискриминативными.
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

GROUP = "multi_timeframe"

_OHLCV_AGG = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
}


def _resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Ресэмплинг 1h OHLCV → rule (4h, 1D). Индекс — левый конец периода."""
    df_idx = df.set_index("date") if "date" in df.columns else df
    return df_idx[list(_OHLCV_AGG)].resample(rule).agg(_OHLCV_AGG).dropna()


def _align_back(series_htf: pd.Series, df: pd.DataFrame,
                shift_periods: int = 1) -> pd.Series:
    """
    Выравнивает HTF серию на исходный 1h индекс через ffill.
    shift_periods=1 — берём ПРЕДЫДУЩУЮ завершённую свечу (защита от lookahead #21).
    Без shift: на 01:00 UTC используется 4h бар 00:00-03:59 который ещё не закрыт.
    С shift(1): на 01:00 UTC используется бар 20:00-23:59 предыдущего дня → корректно.
    """
    idx = df["date"] if "date" in df.columns else df.index
    return series_htf.shift(shift_periods).reindex(idx, method="ffill").values


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # --- 4h ресэмплинг ---
    df4 = _resample(df, "4h")

    if len(df4) > 50:
        c4 = df4["close"]

        # EMA slope (тренд 4h) — #1 фича в FI модели
        # ⚠️ pandas_ta возвращает None, если свечей меньше length (в LIVE окно короткое) —
        # без защиты это TypeError и бот не анализирует свечи вовсе (деплой bot24, 2026-08-03).
        ema50_4h = ta.ema(c4, length=50)
        ema20_4h = ta.ema(c4, length=20)
        ema200_4h = ta.ema(c4, length=200)

        if ema50_4h is not None:
            # Направление тренда: знак наклона EMA50 на 4h
            slope50_4h = (ema50_4h - ema50_4h.shift(3)) / ema50_4h.shift(3)
            out["4h_trend"] = _align_back(slope50_4h, df)
            out["4h_ema_dist_50"] = _align_back((c4 - ema50_4h) / c4, df)

        # Нормированное расстояние от EMA (4h контекст)
        if ema20_4h is not None:
            out["4h_ema_dist_20"] = _align_back((c4 - ema20_4h) / c4, df)
        if ema200_4h is not None:
            out["4h_price_vs_ema200"] = _align_back((c4 - ema200_4h) / c4, df)

        # EMA cross 20/50 на 4h — бинарный сигнал смены тренда
        if ema20_4h is not None and ema50_4h is not None:
            out["4h_ema_cross"] = _align_back(np.sign(ema20_4h - ema50_4h), df)

        # ATR на 4h (% от цены) — #2 фича в FI модели
        atr4h = ta.atr(df4["high"], df4["low"], df4["close"], length=14)
        out["4h_atr_pct"] = _align_back(atr4h / c4, df)

        # RSI на 4h
        out["4h_rsi_14"] = _align_back(ta.rsi(c4, length=14), df)

        # ADX на 4h
        adx4h = ta.adx(df4["high"], df4["low"], df4["close"], length=14)
        if adx4h is not None and not adx4h.empty:
            out["4h_adx"] = _align_back(adx4h.iloc[:, 0], df)

    # --- 1D ресэмплинг ---
    df1d = _resample(df, "1D")

    if len(df1d) > 20:
        c1d = df1d["close"]

        ema50_1d = ta.ema(c1d, length=50)
        ema20_1d = ta.ema(c1d, length=20)

        # ATR на 1d (% от цены) — #2 в FI модели, ключевой контекст волатильности
        atr1d = ta.atr(df1d["high"], df1d["low"], df1d["close"], length=14)
        out["1d_atr_pct"] = _align_back(atr1d / c1d, df)

        # Slope EMA50 за 1d (та же защита от None при коротком окне LIVE)
        if ema50_1d is not None:
            slope_1d = (ema50_1d - ema50_1d.shift(5)) / ema50_1d.shift(5)
            out["1d_trend"] = _align_back(slope_1d, df)

        # Расстояние от EMA на 1d
        if ema20_1d is not None:
            out["1d_ema_dist_20"] = _align_back((c1d - ema20_1d) / c1d, df)

        # ATR ratio: 1d ATR / 1h ATR14 (нормировка масштаба движения)
        atr_1h = ta.atr(df["high"], df["low"], df["close"], length=14)
        atr_1d_aligned = pd.Series(
            _align_back(atr1d, df), index=df.index
        )
        out["1d_vs_1h_atr_ratio"] = (atr_1d_aligned / atr_1h.replace(0, np.nan)).clip(0.5, 20.0)

    return out