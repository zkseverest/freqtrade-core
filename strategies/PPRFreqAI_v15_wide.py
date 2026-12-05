"""
PPRFreqAI_v15_wide — широкий feature_set + нативный FreqAI PCA.
================================================================

Эксперимент: даём FreqAI богатый исходный набор индикаторов и включаем
встроенный principal_component_analysis. FreqAI сам отбирает и сжимает.

Стратегия фичей:
  - feature_engineering_expand_all: стандартные индикаторы × periods [7,14,21,28,50,100]
  - feature_engineering_standard: специфичные «полезные» фичи из multipair FL
  - include_timeframes: ["1h"] (для multi_timeframe — через ресэмплинг в коде, не dp)
  - include_corr_pairlist: BTC/ETH/SOL — кросс-парная информация
  - PCA: true (в конфиге)

PPR mask применяется в populate_entry_trend (фильтр входа).
Обучение на ВСЕХ барах с sample_weight × 5 на PPR-барах.

Identifier: v15_wide
Конфиг: config_v15_wide.json
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_1h_ATR_F05_NoLA import PPRFreqAI_1h_ATR_F05_NoLA


def _ppr_long(df: pd.DataFrame) -> pd.Series:
    h, l, c, o = df["high"], df["low"], df["close"], df["open"]
    return (
        (c.shift(1) < o.shift(1))
        & (l.shift(1) < l.shift(2))
        & (c > o)
        & (c > h.shift(1))
        & (l >= l.shift(1))
    )


def _ppr_short(df: pd.DataFrame) -> pd.Series:
    h, l, c, o = df["high"], df["low"], df["close"], df["open"]
    return (
        (c.shift(1) > o.shift(1))
        & (h.shift(1) > h.shift(2))
        & (c < o)
        & (c < l.shift(1))
        & (h <= h.shift(1))
    )


class PPRFreqAI_v15_wide(PPRFreqAI_1h_ATR_F05_NoLA):
    """Богатый feature_set + нативный freqai PCA + PPR mask вход."""

    # ─────────────────────────────────────────────────────────────────────────
    # feature_engineering_expand_all: индикаторы × periods (FreqAI прокачает
    # каждый по indicator_periods_candles из конфига [7,14,21,28,50,100])
    # ─────────────────────────────────────────────────────────────────────────

    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        """Базовые индикаторы — FreqAI вызывает на каждый period из конфига."""
        if dataframe.empty:
            return dataframe

        dataframe[f"%-rsi-period_{period}"] = ta.RSI(dataframe, timeperiod=period)
        dataframe[f"%-mfi-period_{period}"] = ta.MFI(dataframe, timeperiod=period)
        dataframe[f"%-adx-period_{period}"] = ta.ADX(dataframe, timeperiod=period)
        dataframe[f"%-atr-period_{period}"] = ta.ATR(dataframe, timeperiod=period)
        dataframe[f"%-cci-period_{period}"] = ta.CCI(dataframe, timeperiod=period)
        dataframe[f"%-willr-period_{period}"] = ta.WILLR(dataframe, timeperiod=period)
        dataframe[f"%-roc-period_{period}"] = ta.ROC(dataframe, timeperiod=period)

        # EMA distance
        ema_p = ta.EMA(dataframe, timeperiod=period)
        dataframe[f"%-ema_dist-period_{period}"] = (
            (dataframe["close"] - ema_p) / (dataframe["close"] + 1e-9)
        ).clip(-0.5, 0.5)

        # BB width
        bb = ta.BBANDS(dataframe, timeperiod=period)
        dataframe[f"%-bb_width-period_{period}"] = (
            (bb["upperband"] - bb["lowerband"]) / (bb["middleband"] + 1e-9)
        ).clip(0, 1)

        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # feature_engineering_expand_basic: фичи независимые от period (вызовутся 1 раз)
    # ─────────────────────────────────────────────────────────────────────────

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        if dataframe.empty:
            return dataframe

        eps = 1e-9
        c = dataframe["close"]

        # Returns
        dataframe["%-logret_1"] = np.log(c / c.shift(1)).fillna(0)
        dataframe["%-logret_5"] = np.log(c / c.shift(5)).fillna(0)
        dataframe["%-logret_20"] = np.log(c / c.shift(20)).fillna(0)

        # OBV z-score
        obv = ta.OBV(dataframe)
        dataframe["%-obv_z100"] = (
            (obv - obv.rolling(100).mean()) / (obv.rolling(100).std() + eps)
        ).clip(-5, 5)

        # Candle structure
        body = (c - dataframe["open"]).abs()
        rng = dataframe["high"] - dataframe["low"]
        dataframe["%-body_ratio"] = (body / (rng + eps)).fillna(0)
        dataframe["%-upper_wick_ratio"] = (
            (dataframe["high"] - dataframe[["open", "close"]].max(axis=1)) / (rng + eps)
        ).fillna(0)
        dataframe["%-lower_wick_ratio"] = (
            (dataframe[["open", "close"]].min(axis=1) - dataframe["low"]) / (rng + eps)
        ).fillna(0)

        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # feature_engineering_standard: «полезные» фичи из multipair FL анализа
    # ─────────────────────────────────────────────────────────────────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        if dataframe.empty:
            return dataframe

        eps = 1e-9
        c = dataframe["close"]
        atr14 = ta.ATR(dataframe, timeperiod=14)
        dataframe["atr14"] = atr14  # для order_filled / confirm_trade_entry

        # ── 1d resample + shift(1) — STABLE_BOTH из FL
        d = (
            dataframe[["date", "open", "high", "low", "close", "volume"]]
            .set_index("date")
            .resample("D")
            .agg({"open": "first", "high": "max", "low": "min",
                  "close": "last", "volume": "sum"})
            .dropna()
            .shift(1)
            .reset_index()
        )
        if not d.empty:
            d_atr = ta.ATR(d, timeperiod=14)
            d["%-1d_atr_pct"] = (d_atr / (d["close"] + eps)).clip(0, 0.15)
            d_ema20 = ta.EMA(d, timeperiod=20)
            d["%-1d_trend"] = (d["close"] > d_ema20).astype(float)
            dataframe = pd.merge_asof(
                dataframe.sort_values("date"),
                d[["date", "%-1d_atr_pct", "%-1d_trend"]].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
        dataframe["%-1d_atr_pct"] = dataframe.get("%-1d_atr_pct", 0.0).fillna(0)
        dataframe["%-1d_trend"] = dataframe.get("%-1d_trend", 0.0).fillna(0)

        # ── Sequence patterns (из STABLE_BOTH reduced)
        body = (c - dataframe["open"]).abs()
        rng = dataframe["high"] - dataframe["low"]
        inside = (
            (dataframe["high"] < dataframe["high"].shift(1))
            & (dataframe["low"] > dataframe["low"].shift(1))
        ).astype(int)
        dataframe["%-inside_bar_density_20"] = inside.rolling(20).mean()

        # MACD extended
        macd = ta.MACD(dataframe)
        dataframe["%-macd_z50"] = (
            (macd["macd"] - macd["macd"].rolling(50).mean())
            / (macd["macd"].rolling(50).std() + eps)
        ).fillna(0).clip(-5, 5)
        macd_hist_sign = np.sign(macd["macdhist"])
        flip = (macd_hist_sign != macd_hist_sign.shift(1)).astype(int)
        # bars since last flip
        bars_since = np.zeros(len(dataframe))
        cnt = 0
        for i in range(len(dataframe)):
            if flip.iloc[i] == 1:
                cnt = 0
            else:
                cnt += 1
            bars_since[i] = cnt
        dataframe["%-bars_since_hist_flip"] = np.minimum(bars_since, 100)

        # Time features
        dom = pd.to_datetime(dataframe["date"]).dt.day
        dow = pd.to_datetime(dataframe["date"]).dt.dayofweek
        hour = pd.to_datetime(dataframe["date"]).dt.hour
        dataframe["%-dom_sin"] = np.sin(2 * np.pi * dom / 31)
        dataframe["%-dom_cos"] = np.cos(2 * np.pi * dom / 31)
        dataframe["%-dow_sin"] = np.sin(2 * np.pi * dow / 7)
        dataframe["%-dow_cos"] = np.cos(2 * np.pi * dow / 7)
        dataframe["%-hour_sin"] = np.sin(2 * np.pi * hour / 24)
        dataframe["%-hour_cos"] = np.cos(2 * np.pi * hour / 24)
        dataframe["%-is_us_session"] = ((hour >= 13) & (hour < 21)).astype(int)

        # Swing position
        for n in [8, 16, 60]:
            rh = dataframe["high"].rolling(n).max()
            rl = dataframe["low"].rolling(n).min()
            dataframe[f"%-dist_to_high_{n}"] = ((c - rh) / (atr14 + eps)).clip(-10, 0)
            dataframe[f"%-dist_to_low_{n}"] = ((c - rl) / (atr14 + eps)).clip(0, 10)

        # Volatility ratio
        atr200 = ta.ATR(dataframe, timeperiod=200)
        dataframe["%-atr_ratio_200"] = (atr14 / (atr200 + eps)).clip(0, 10)

        # Returns autocorr (LONG_ONLY в STABLE)
        lr = np.log(c / c.shift(1))
        dataframe["%-autocorr_1_50"] = lr.rolling(50).apply(
            lambda x: pd.Series(x).autocorr(lag=1), raw=False
        ).fillna(0).clip(-1, 1)

        # ── PPR mask маркер с префиксом %- для патча XGBoostRegressorMultiTarget
        dataframe["%-ppr_long_mark"] = _ppr_long(dataframe).astype(float)
        dataframe["%-ppr_short_mark"] = _ppr_short(dataframe).astype(float)

        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # populate_entry_trend: PPR mask + ML threshold (тот же что в compact)
    # ─────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        thr_long = float(self.min_win_prob_long.value)
        thr_short = float(self.min_win_prob_short.value)

        has_ml = (
            "&-tp_long" in dataframe.columns
            and "&-tp_short" in dataframe.columns
            and "do_predict" in dataframe.columns
        )
        if not has_ml:
            return dataframe

        ppr_l_mask = _ppr_long(dataframe)
        ppr_s_mask = _ppr_short(dataframe)

        dataframe.loc[
            ppr_l_mask
            & (dataframe["&-tp_long"] > thr_long)
            & (dataframe["do_predict"] == 1),
            "enter_long",
        ] = 1

        dataframe.loc[
            ppr_s_mask
            & (dataframe["&-tp_short"] > thr_short)
            & (dataframe["do_predict"] == 1),
            "enter_short",
        ] = 1

        return dataframe
