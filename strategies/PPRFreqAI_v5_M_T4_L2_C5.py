"""
PPRFreqAI_v5_M_T4_L2_C5 — Feature Pruning
==========================================
Наследует PPRFreqAI_v5_M_T4_L2_C3 (3T + regime + funding rate).

Изменения (Этап 2.1 плана улучшений, 2026-04-30):

  Удалены из expand_all (FI < 0.5% каждый из 124 моделей):
    RSI    — 0.32% суммарной важности (дублируется ADX + bb_pos)
    dist_ema — 0.32% (дублируется RSI + bb_pos)
    MOM    — 1.29% (дублируется close_pct + ADX)

  Удалены из expand_basic (FI = 0%):
    close_pct, high_pct, low_pct — нулевая важность

  Сохранены:
    expand_all:  ADX, MFI, bb_width, bb_pos, ATR  (5 × 2 периода × 3 TF × 2 shift)
    expand_basic: volume_pct, body_ratio, upper/lower_wick, hlc3_vs_close (5 × 3 TF × 2 shift)
    standard:    все блоки без изменений (176 - 24 RSI - 24 EMA - 24 MOM - 18 close/h/l = ~86)

Ожидаемое число фич: 176 → ~106 (-40%)

Конфиг: config_ppr_t4_l2_c5_bt.json
  identifier = ppr_t4_l2_c5_bt1
"""

from __future__ import annotations

import logging

import numpy as np
from pandas import DataFrame

from PPRFreqAI_v5_M_T4_L2_C3 import PPRFreqAI_v5_M_T4_L2_C3

logger = logging.getLogger(__name__)


class PPRFreqAI_v5_M_T4_L2_C5(PPRFreqAI_v5_M_T4_L2_C3):
    """
    PPR x10 — чистая + 3T + regime + funding + pruning.

    Изменения vs PPRFreqAI_v5_M_T4_L2_C3:
      - feature_engineering_expand_all: убраны RSI, dist_ema, MOM
      - feature_engineering_expand_basic: убраны close_pct, high_pct, low_pct
    """

    # ──────────────────────────────────────────────────────────────────────────
    # EXPAND ALL: только высокоинформативные индикаторы
    # ──────────────────────────────────────────────────────────────────────────

    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Оставлены: ADX, MFI, bb_width, bb_pos, ATR_pct.
        Удалены:   RSI (дублирует ADX/bb_pos, FI=0.32%),
                   dist_ema (FI=0.32%),
                   MOM (FI=1.29%, дублирует close_pct+ADX).

        × 2 периода × 3 TF × 2 (base+shift) = 60 фич из expand_all.
        """
        import talib.abstract as ta

        dataframe[f"%-adx-{period}"]    = ta.ADX(dataframe, timeperiod=period)
        dataframe[f"%-mfi-{period}"]    = ta.MFI(dataframe, timeperiod=period)

        # Полосы Боллинджера по typical price (hlc3), std=2.2
        typical = (dataframe["high"] + dataframe["low"] + dataframe["close"]) / 3.0
        bb_mid  = typical.rolling(period).mean()
        bb_std  = typical.rolling(period).std(ddof=0)
        bb_upper = bb_mid + 2.2 * bb_std
        bb_lower = bb_mid - 2.2 * bb_std

        dataframe[f"bb_middle-{period}"]  = bb_mid
        dataframe[f"%-bb_width-{period}"] = (
            (bb_upper - bb_lower) / (bb_mid + 1e-9)
        )
        dataframe[f"%-bb_pos-{period}"] = (
            (dataframe["close"] - bb_lower)
            / (bb_upper - bb_lower + 1e-9)
        )

        dataframe[f"%-atr_pct-{period}"] = (
            ta.ATR(dataframe, timeperiod=period) / (dataframe["close"] + 1e-9)
        )

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # EXPAND BASIC: только объём и структура свечи
    # ──────────────────────────────────────────────────────────────────────────

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Оставлены: volume_pct, body_ratio, upper/lower_wick, hlc3_vs_close.
        Удалены:   close_pct, high_pct, low_pct (FI = 0% во всех моделях).

        × 3 TF × 2 (base+shift) = 30 фич из expand_basic.
        """
        import numpy as np

        dataframe["%-volume_pct"] = (
            dataframe["volume"].pct_change()
        ).clip(-5.0, 5.0).fillna(0.0)

        body = abs(dataframe["close"] - dataframe["open"])
        rng  = dataframe["high"] - dataframe["low"] + 1e-9
        dataframe["%-body_ratio"] = (body / rng).clip(0.0, 1.0)

        dataframe["%-upper_wick_ratio"] = (
            (dataframe["high"] - dataframe[["close","open"]].max(axis=1))
            / rng
        ).clip(0.0, 1.0)

        dataframe["%-lower_wick_ratio"] = (
            (dataframe[["close","open"]].min(axis=1) - dataframe["low"])
            / rng
        ).clip(0.0, 1.0)

        dataframe["%-hlc3_vs_close"] = (
            (dataframe["high"] + dataframe["low"] + dataframe["close"]) / 3.0
            - dataframe["close"]
        ) / (dataframe["close"] + 1e-9)

        return dataframe
