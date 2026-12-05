"""
PPRFreqAI_4h_v1b — Pruned по FI анализу Шага 2
================================================
Наследует PPRFreqAI_4h_v1. Удалены фичи с FI < P15 (< ~0.1%).

FI анализ ppr_4h_v1 (27 окон, 3 пары, &-ret_6h):
  Топ-10 несут 97% важности. Все остальные ~0%.

expand_all: оставлены bb_pos, adx, mfi, atr_pct (4 инд. × 2 period × 2 TF × 2 shift = 32)
  Убрано: bb_width (0% FI во всех окнах)

expand_basic: оставлены body_ratio, upper_wick_ratio, ppr_close_vs_push_mid (3 × 2 TF × 2 shift = 12)
  Убрано: volume_pct, lower_wick_ratio, ppr_rev_vs_push_range, ppr_reversal_vol, ppr_pre_push_trend

standard: только regime (1 фича)
  Убрано: dist_vwap, hour_of_day, day_of_week, is_weekend, btc_rel_ret_4h, funding_cum_3d

Итого: ~45 фичей. Ratio: 720/45 = 16.0 (было 9.1 → намного лучше)

Конфиг: config_ppr_4h_v1b.json (identifier = ppr_4h_v1b)
"""

from __future__ import annotations

import logging

import pandas as pd
from pandas import DataFrame
import talib.abstract as ta

from PPRFreqAI_4h_v1 import PPRFreqAI_4h_v1

logger = logging.getLogger(__name__)


class PPRFreqAI_4h_v1b(PPRFreqAI_4h_v1):
    """Pruned v1: только топ-10 фичей по FI. Ratio 720/45 = 16.0."""

    # ──────────────────────────────────────────────────────────────────────────
    # EXPAND ALL: убрана bb_width (0% FI), оставлены 4 индикатора
    # ──────────────────────────────────────────────────────────────────────────

    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        4 индикатора × 2 периода × 2 TF × 2 shift = 32 фичи.
        bb_width убрана (FI = 0% во всех окнах).
        """
        if dataframe.empty:
            return dataframe

        dataframe[f"%-adx-{period}"]     = ta.ADX(dataframe, timeperiod=period)
        dataframe[f"%-mfi-{period}"]     = ta.MFI(dataframe, timeperiod=period)

        # bb_pos — топ-3 по FI (18.2%)
        typical = (dataframe["high"] + dataframe["low"] + dataframe["close"]) / 3.0
        bb_mid   = typical.rolling(period).mean()
        bb_std   = typical.rolling(period).std(ddof=0)
        bb_upper = bb_mid + 2.2 * bb_std
        bb_lower = bb_mid - 2.2 * bb_std
        dataframe[f"%-bb_pos-{period}"] = (
            (dataframe["close"] - bb_lower) / (bb_upper - bb_lower + 1e-9)
        ).clip(0.0, 1.0)

        dataframe[f"%-atr_pct-{period}"] = (
            ta.ATR(dataframe, timeperiod=period) / (dataframe["close"] + 1e-9)
        )

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # EXPAND BASIC: оставлены body_ratio, upper_wick, ppr_close_vs_push_mid
    # ──────────────────────────────────────────────────────────────────────────

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        3 фичи × 2 TF × 2 shift = 12 фичей.
        По FI: body_ratio (26.2%), upper_wick (5.46%), ppr_close_vs_push_mid (4.77%).
        Убраны: volume_pct, lower_wick, ppr_rev_vs_push_range, ppr_reversal_vol, ppr_pre_push_trend.
        """
        if dataframe.empty:
            return dataframe

        # body_ratio: тело свечи / диапазон (26.2% FI — самая важная фича!)
        rng  = dataframe["high"] - dataframe["low"] + 1e-9
        body = abs(dataframe["close"] - dataframe["open"])
        dataframe["%-body_ratio"] = (body / rng).clip(0.0, 1.0)

        # upper_wick: верхний фитиль / диапазон (5.46% FI)
        dataframe["%-upper_wick_ratio"] = (
            (dataframe["high"] - dataframe[["close", "open"]].max(axis=1)) / rng
        ).clip(0.0, 1.0)

        # ppr_close_vs_push_mid: позиция reversal в диапазоне push (4.77% FI — работает на 1d TF!)
        c1_high = dataframe["high"].shift(1)
        c1_low  = dataframe["low"].shift(1)
        c1_mid  = (c1_high + c1_low) / 2.0
        c1_rng  = c1_high - c1_low + 1e-9
        dataframe["%-ppr_close_vs_push_mid"] = (
            (dataframe["close"] - c1_mid) / c1_rng
        ).clip(-2.0, 2.0)

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING STANDARD: только regime (22.95% FI)
    # ──────────────────────────────────────────────────────────────────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Только 1 фича: %-regime (22.95% FI).
        Все остальные (dist_vwap, hour, weekend, btc_rel_ret, funding) = 0% FI → убраны.
        """
        if dataframe.empty:
            return dataframe

        c       = dataframe["close"]
        ema200  = ta.EMA(dataframe, timeperiod=200)
        adx14   = ta.ADX(dataframe, timeperiod=14)
        atr14   = ta.ATR(dataframe, timeperiod=14)
        atr_pct = (atr14 / (c + 1e-9)).clip(0.0, 0.5)
        atr_p90 = atr_pct.rolling(200, min_periods=50).quantile(0.90)

        import pandas as pd
        regime = pd.Series(0.0, index=dataframe.index)
        regime[(adx14 > 25) & (c > ema200)] = 2.0
        regime[(adx14 > 25) & (c < ema200)] = 1.0
        regime[atr_pct > atr_p90]           = 3.0
        dataframe["%-regime"] = regime

        return dataframe

    def version(self) -> str:
        return "4h_v1b_1.0"
