"""
PPRFreqAI_1h_ATR_v14 — НАСЛЕДНИК v11b (3 таргета) + G5 Day Levels + G7v2
=========================================================================

⚠️ АРХИТЕКТУРА: v14 наследует через цепочку:
   PPRFreqAI_1h_ATR_v14 → PPRFreqAI_1h_ATR_v13 → PPRFreqAI_1h_ATR (v11b, 849 строк)

Таргет v11b — ATR Multi-Scale (3 уровня):
  &-tp_long_1 / &-tp_short_1  (TP=1×ATR, SL=0.5×ATR)
  &-tp_long_2 / &-tp_short_2  (TP=2×ATR, SL=1×ATR) ← gate для входа (target_level=2)
  &-tp_long_3 / &-tp_short_3  (TP=3×ATR, SL=1.5×ATR)

Это НЕ v9-архитектура. Для одиночного таргета (&-tp_long / &-tp_short) используй v15.

Наследует PPRFreqAI_1h_ATR_v13. Добавляет:

  G5 — Day Levels (5 фич, resample+shift(1)):
    prior_day_close_dist, prior_day_high_dist, prior_day_low_dist,
    dist_day_high (rolling 24h), dist_day_low (rolling 24h)

  G7v2 — Higher-Order Volatility (3 фичи, ортогональны baseline):
    vol_of_vol_20   (std/mean ATR-pct за 20 баров)
    vol_ratio_24_168 (краткосрочная vol / долгосрочная)
    return_skew_50   (асимметрия returns за 50 баров)

Проверка мультиколлинеарности (2026-05-31):
  G5 ↔ pivot_*_dist_d: r=0.71-0.77  — допустимо (гипотеза проверяется)
  G7v2 ↔ baseline:     max r=0.49   — чисто
  Condition number (G3+G5+G7v2 13 фич): 27.7 — OK

Матрица v14: 7 ранов (N=24/36, train=90/120, ES=30 в одном ране).
"""

from __future__ import annotations

import os
from typing import Any, Dict, Set

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_1h_ATR_v13 import PPRFreqAI_1h_ATR_v13

SPOT_DATA_DIR = "/freqtrade/user_data/data/binance_spot"


class PPRFreqAI_1h_ATR_v14(PPRFreqAI_1h_ATR_v13):
    """v14: v13 + G5 Day Levels + G7v2 Higher-Order Volatility."""

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        # Все фичи v13 (baseline + lookahead-fix + G3 + G2 spot)
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)

        if dataframe.empty:
            return dataframe

        eps = 1e-9
        c = dataframe["close"]
        h = dataframe["high"]
        l = dataframe["low"]
        atr14 = ta.ATR(dataframe, timeperiod=14)

        # ── G5: Day Levels ───────────────────────────────────────────────────
        if "day_levels" in self.feature_groups:
            # 1-2. Rolling 24h high/low (безопасно — текущий бар уже закрыт)
            day_high_roll = h.rolling(24, min_periods=12).max()
            day_low_roll  = l.rolling(24, min_periods=12).min()
            dataframe["%-G5_dist_day_high"] = (
                (day_high_roll - c) / (c + eps)
            ).clip(0.0, 0.2).fillna(0.0)
            dataframe["%-G5_dist_day_low"] = (
                (c - day_low_roll) / (c + eps)
            ).clip(0.0, 0.2).fillna(0.0)

            # 3-5. Prior day OHLC через resample("D") + shift(1)
            d = (
                dataframe[["date", "open", "high", "low", "close", "volume"]]
                .set_index("date").resample("D")
                .agg({"open": "first", "high": "max", "low": "min",
                      "close": "last", "volume": "sum"})
                .dropna().shift(1).reset_index()
            )
            for col in ["%-G5_prior_day_close_dist", "%-G5_prior_day_high_dist",
                        "%-G5_prior_day_low_dist"]:
                dataframe[col] = 0.0
            if not d.empty:
                d["date"] = d["date"].astype(dataframe["date"].dtype)
                merged = pd.merge_asof(
                    dataframe.sort_values("date"),
                    d[["date", "close", "high", "low"]]
                      .rename(columns={"close": "_pd_c", "high": "_pd_h", "low": "_pd_l"})
                      .sort_values("date"),
                    on="date", direction="backward",
                ).sort_values("date").reset_index(drop=True)

                dataframe["%-G5_prior_day_close_dist"] = (
                    (c - merged["_pd_c"]) / (atr14 + eps)
                ).clip(-15.0, 15.0).fillna(0.0)
                dataframe["%-G5_prior_day_high_dist"] = (
                    (merged["_pd_h"] - c) / (atr14 + eps)
                ).clip(-15.0, 15.0).fillna(0.0)
                dataframe["%-G5_prior_day_low_dist"] = (
                    (c - merged["_pd_l"]) / (atr14 + eps)
                ).clip(-15.0, 15.0).fillna(0.0)

        # ── G7v2: Higher-Order Volatility ────────────────────────────────────
        if "vol_regime_v2" in self.feature_groups:
            atr_pct = atr14 / (c + eps)

            # vol-of-vol: насколько нестабильна сама волатильность
            vov_std = atr_pct.rolling(20).std()
            vov_mean = atr_pct.rolling(20).mean()
            dataframe["%-G7v2_vol_of_vol_20"] = (
                vov_std / (vov_mean + eps)
            ).clip(0.0, 3.0).fillna(0.5)

            # Ratio краткосрочной vol к долгосрочной (24h vs 168h)
            ret = c.pct_change()
            std24  = ret.rolling(24).std()
            std168 = ret.rolling(168, min_periods=60).std()
            dataframe["%-G7v2_vol_ratio_24_168"] = (
                std24 / (std168 + eps)
            ).clip(0.0, 5.0).fillna(1.0)

            # Асимметрия распределения returns (left-skew = медвежий режим)
            dataframe["%-G7v2_return_skew_50"] = (
                ret.rolling(50, min_periods=20).skew()
            ).clip(-3.0, 3.0).fillna(0.0)

        return dataframe
