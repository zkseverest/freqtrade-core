"""
PPRFreqAI_4h_v3 — PPR 4h + XGBoost Iteration 3: Triple Barrier ATR
====================================================================
Таргет: Triple Barrier первого касания.
  - TP = close × (1 + 1.5 × ATR14 / close) = close + 1.5 × ATR14
  - SL = close × (1 - 1.5 × ATR14 / close) = close - 1.5 × ATR14
  - Горизонт: 12 свечей × 4h = 48h
  - Исход: +1.0 (TP первым) | -1.0 (SL первым) | 0.0 (timeout)

Гипотеза: дискретный исход (TP/SL/timeout) менее чувствителен к шуму
чем rolling mean return. ATR-адаптивные барьеры учитывают волатильность пары.

populate_entry_trend: prediction > 0.5 → long, prediction < -0.5 → short.

Фичи: те же что в v1 (~79 фичей).
Конфиг: config_ppr_4h_v3.json (identifier = ppr_4h_v3, label_period_candles = 12)
"""

from __future__ import annotations

import logging

import numpy as np
from pandas import DataFrame
import talib.abstract as ta

from PPRFreqAI_4h_v1 import PPRFreqAI_4h_v1

logger = logging.getLogger(__name__)


class PPRFreqAI_4h_v3(PPRFreqAI_4h_v1):
    """Итерация 3: Triple Barrier ATR таргет (горизонт 48h = 12 × 4h)."""

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Triple Barrier первого касания, ATR-адаптивный, симметричный.

        tb_atr:
          +1.0 → цена достигла TP (close + 1.5×ATR14) за 12 баров
          -1.0 → цена достигла SL (close - 1.5×ATR14) за 12 баров
           0.0 → ни то ни другое (timeout 48h)

        label_period_candles = 12 в конфиге.
        """
        n   = 12
        atr = ta.ATR(dataframe, timeperiod=14)

        closes = dataframe["close"].values
        highs  = dataframe["high"].values
        lows   = dataframe["low"].values
        atrs   = atr.values
        N      = len(closes)

        tb = np.zeros(N, dtype=np.float32)

        for i in range(N - n):
            c   = closes[i]
            a   = atrs[i]
            if np.isnan(a) or a <= 0:
                continue
            tp = c + 1.5 * a
            sl = c - 1.5 * a
            if sl <= 0:
                continue

            outcome = 0.0
            for j in range(1, n + 1):
                if highs[i + j] >= tp:
                    outcome = 1.0
                    break
                if lows[i + j] <= sl:
                    outcome = -1.0
                    break
            tb[i] = outcome

        dataframe["&-tb_atr"] = tb
        return dataframe

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """PPR + ML фильтр: prediction > 0.5 → long, < -0.5 → short."""
        has_ml = (
            "&-tb_atr" in dataframe.columns
            and "do_predict" in dataframe.columns
        )

        if has_ml:
            dataframe.loc[
                dataframe["ppr_long"]
                & (dataframe["&-tb_atr"] > 0.5)
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short"]
                & (dataframe["&-tb_atr"] < -0.5)
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe

    def version(self) -> str:
        return "4h_v3_1.0"
