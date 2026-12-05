"""
PPRFreqAI_v5_M_T4_L2_C4 — Адаптивный порог по ATR
===================================================
Наследует PPRFreqAI_v5_M_T4_L2_C3 (3T + regime + funding rate).

Изменения (Этап 1.2 плана улучшений, 2026-04-30):

  Адаптивный порог входа вместо фиксированного min_return=0.003:
    dynamic_threshold = ATR(24h) / close × k
    где k — параметр для hyperopt, диапазон [0.4, 1.2], default=0.7

  Мотивация:
    Фиксированный порог 0.003 (0.3%) не учитывает текущую волатильность.
    На высоковолатильном рынке (ATR>1%) порог 0.3% отсеивает слабые сигналы
    недостаточно строго. На низковолатильном (ATR<0.3%) порог избыточен.
    Адаптация к ATR позволяет модели применять пропорциональный фильтр.

Конфиг: config_ppr_t4_l2_c4_bt.json
  identifier = ppr_t4_l2_c4_bt1
"""

from __future__ import annotations

import logging
from typing import Optional

import talib.abstract as ta
from pandas import DataFrame
from freqtrade.strategy import DecimalParameter

from PPRFreqAI_v5_M_T4_L2_C3 import PPRFreqAI_v5_M_T4_L2_C3

logger = logging.getLogger(__name__)


class PPRFreqAI_v5_M_T4_L2_C4(PPRFreqAI_v5_M_T4_L2_C3):
    """
    PPR x10 — чистая + 3T + regime + funding + адаптивный порог.

    Изменения vs PPRFreqAI_v5_M_T4_L2_C3:
      - populate_indicators: добавлен dynamic_threshold = ATR(24) / close × k
      - populate_entry_trend: использует dynamic_threshold вместо min_return
      - Параметр atr_k для hyperopt [0.4, 1.2]
    """

    # ATR-множитель для адаптивного порога (для hyperopt)
    atr_k = DecimalParameter(
        0.4, 1.2, default=0.7, decimals=1,
        space="buy", optimize=True, load=True
    )

    # ──────────────────────────────────────────────────────────────────────────
    # ИНДИКАТОРЫ: добавляем dynamic_threshold после freqai.start()
    # ──────────────────────────────────────────────────────────────────────────

    def populate_indicators(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Наследует PPR паттерн + freqai.start() из родительского класса,
        добавляет dynamic_threshold на основе ATR(24).
        """
        # Всё из PPRFreqAI_v5 (PPR паттерн + freqai.start)
        dataframe = super().populate_indicators(dataframe, metadata)

        # Адаптивный порог: ATR(24) / close × k
        # ATR(24) = волатильность за последние 24 свечи (24h на 1h ТФ)
        atr24 = ta.ATR(dataframe, timeperiod=24)
        atr_pct = (atr24 / (dataframe["close"] + 1e-9)).clip(0.0, 0.2)
        dataframe["dynamic_threshold"] = atr_pct * float(self.atr_k.value)
        dataframe["dynamic_threshold"] = dataframe["dynamic_threshold"].fillna(
            float(self.min_return.value)
        )

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ ВХОДА: используем dynamic_threshold вместо min_return
    # ──────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Long:  PPR long + все 3 таргета > dynamic_threshold + do_predict == 1
        Short: PPR short + все 3 таргета < -dynamic_threshold + do_predict == 1
        """
        targets = ["&-ret_12h", "&-ret_16h", "&-ret_20h"]
        has_ml = (
            all(t in dataframe.columns for t in targets)
            and "do_predict" in dataframe.columns
            and "dynamic_threshold" in dataframe.columns
        )

        if has_ml:
            thr = dataframe["dynamic_threshold"]

            all_long = (
                (dataframe["&-ret_12h"] > thr)
                & (dataframe["&-ret_16h"] > thr)
                & (dataframe["&-ret_20h"] > thr)
            )
            all_short = (
                (dataframe["&-ret_12h"] < -thr)
                & (dataframe["&-ret_16h"] < -thr)
                & (dataframe["&-ret_20h"] < -thr)
            )
            dataframe.loc[
                dataframe["ppr_long"] & all_long & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short"] & all_short & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe
