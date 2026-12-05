"""
PPRFreqAI_v15_compact — компактный feature_set из STABLE_BOTH raw Feature Lab.
==============================================================================

Эксперимент: даём FreqAI только 8 raw фич, которые в multipair FL (36 пар)
попали в STABLE_BOTH (работают для long И short в ≥20% пар) + LONG_ONLY/SHORT_ONLY.
Без freqai PCA — feature_set уже компактен.

Источник отбора: runs/feature_lab/multipair_20260523_122830_raw_iter2/stability_report.md

PPR mask применяется в populate_entry_trend (фильтр входа).
Обучение на ВСЕХ барах с sample_weight × 5 на PPR-барах (через патч
XGBoostRegressorMultiTarget + ppr_sample_weight_multiplier в конфиге).

Identifier: v15_compact
Конфиг: config_v15_compact.json
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_1h_ATR_F05_NoLA import PPRFreqAI_1h_ATR_F05_NoLA


# ── PPR signals (продублированы из analytics/signals/ — нет доступа из стратегии)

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


class PPRFreqAI_v15_compact(PPRFreqAI_1h_ATR_F05_NoLA):
    """8 raw фич из STABLE_BOTH multipair FL + PPR mask вход."""

    # ─────────────────────────────────────────────────────────────────────────
    # feature_engineering_standard: ПОЛНАЯ ЗАМЕНА (не super) под наш feature_set
    # ─────────────────────────────────────────────────────────────────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """8 фич из multipair raw STABLE_BOTH + LONG_ONLY/SHORT_ONLY."""
        if dataframe.empty:
            return dataframe

        eps = 1e-9
        c = dataframe["close"]
        h = dataframe["high"]
        l_ = dataframe["low"]
        v = dataframe["volume"]

        # ── ATR для нескольких задач (SL/TP + ratio + норм. swing dist)
        atr14 = ta.ATR(dataframe, timeperiod=14)
        atr200 = ta.ATR(dataframe, timeperiod=200)
        dataframe["atr14"] = atr14  # нужен в order_filled / confirm_trade_entry

        # ── 1. volatility__atr_ratio_200 = ATR(14) / ATR(200)
        dataframe["%-atr_ratio_200"] = (atr14 / (atr200 + eps)).clip(0, 10)

        # ── 2. volume__obv = on-balance volume (нормируем z-score 100)
        obv = ta.OBV(dataframe)
        obv_mean = obv.rolling(100).mean()
        obv_std = obv.rolling(100).std()
        dataframe["%-obv_z100"] = ((obv - obv_mean) / (obv_std + eps)).clip(-5, 5)

        # ── 3-4. multi_timeframe 1d (resample + shift(1) защита от lookahead)
        d = (
            dataframe[["date", "open", "high", "low", "close", "volume"]]
            .set_index("date")
            .resample("D")
            .agg({"open": "first", "high": "max", "low": "min",
                  "close": "last", "volume": "sum"})
            .dropna()
            .shift(1)  # ← КРИТИЧНО: предыдущий завершённый день
            .reset_index()
        )
        if not d.empty:
            d_atr = ta.ATR(d, timeperiod=14)
            d["%-1d_atr_pct"] = (d_atr / (d["close"] + eps)).clip(0, 0.15)
            # 1d_trend: 1 если close > EMA20, иначе 0
            d_ema20 = ta.EMA(d, timeperiod=20)
            d["%-1d_trend"] = (d["close"] > d_ema20).astype(float)
            dataframe = pd.merge_asof(
                dataframe.sort_values("date"),
                d[["date", "%-1d_atr_pct", "%-1d_trend"]].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
        dataframe["%-1d_atr_pct"] = dataframe.get("%-1d_atr_pct", 0.0).fillna(0.0)
        dataframe["%-1d_trend"] = dataframe.get("%-1d_trend", 0.0).fillna(0.0)

        # ── 5. returns__autocorr_1_50 = rolling(50) autocorr(lag=1)
        lr = np.log(c / c.shift(1))
        dataframe["%-autocorr_1_50"] = lr.rolling(50).apply(
            lambda x: pd.Series(x).autocorr(lag=1), raw=False
        ).fillna(0.0).clip(-1, 1)

        # ── 6. time__dom_sin = sin(2π × day_of_month / 31)
        dom = pd.to_datetime(dataframe["date"]).dt.day
        dataframe["%-dom_sin"] = np.sin(2 * np.pi * dom / 31)

        # ── 7. swing_position__dist_to_high_8 = (close - max_high_8) / atr
        rolling_high_8 = h.rolling(8).max()
        dataframe["%-dist_to_high_8"] = ((c - rolling_high_8) / (atr14 + eps)).clip(-10, 0)

        # ── 8. trend__ema_dist_10 = (close - EMA10) / close
        ema10 = ta.EMA(dataframe, timeperiod=10)
        dataframe["%-ema_dist_10"] = ((c - ema10) / (c + eps)).clip(-0.2, 0.2)

        # ── PPR mask маркер с префиксом %- для патча XGBoostRegressorMultiTarget
        # Патч ищет эти колонки в X.columns и применяет sample_weight × N
        dataframe["%-ppr_long_mark"] = _ppr_long(dataframe).astype(float)
        dataframe["%-ppr_short_mark"] = _ppr_short(dataframe).astype(float)

        return dataframe

    # ── feature_engineering_expand_all / _basic: пустые — НЕ хотим
    # стандартные FreqAI расширения для compact версии
    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        return dataframe

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # populate_entry_trend: PPR mask + ML threshold (replaces F05_NoLA ML-only)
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

        # PPR пересчитываем на лету (после freqAI predict, raw `%-ppr_*_mark` уже
        # ушли в обучение и могут быть удалены из dataframe в inference pipeline)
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
