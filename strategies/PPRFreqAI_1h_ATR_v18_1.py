"""
PPRFreqAI_1h_ATR_v18_1 — v18_deriv + жёсткий ТРЕНД-ФИЛЬТР (EMA)
================================================================

Наследование: v18_1 → v18 → v17 → v16 → v15 → v9.
Модификация НЕ трогает фичи/модель (только слой входа) → backtest переиспользует
предсказания identifier=v18_deriv (та же модель, без обучения).

Идея: не идём против тренда. EMA(close, period):
  long  разрешён только если close >= EMA
  short разрешён только если close <= EMA
(лонг-сигнал, но цена закрылась НИЖЕ средней → НЕ входим; рассматриваем только шорт, и наоборот.)

Конфиг (freqai):
   "trend_filter_ma_period": 200   # варианты 24 / 50 / 200
"""

from __future__ import annotations

from typing import Any, Dict

import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_1h_ATR_v18 import PPRFreqAI_1h_ATR_v18


class PPRFreqAI_1h_ATR_v18_1(PPRFreqAI_1h_ATR_v18):
    """v18_1: v18_deriv + EMA тренд-фильтр входа (не против тренда)."""

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        _fr = self.config.get("freqai", {})
        self.trend_filter_ma_period: int = int(_fr.get("trend_filter_ma_period", 200))

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # сигналы v18 (PPR + Шарп-гейт)
        dataframe = super().populate_entry_trend(dataframe, metadata)
        p = self.trend_filter_ma_period
        if p and p > 0 and not dataframe.empty:
            ema = ta.EMA(dataframe, timeperiod=p)
            below = (dataframe["close"] < ema).fillna(True)   # цена ниже средней → нет лонга
            above = (dataframe["close"] > ema).fillna(True)   # цена выше средней → нет шорта
            if "enter_long" in dataframe.columns:
                dataframe.loc[below, "enter_long"] = 0
            if "enter_short" in dataframe.columns:
                dataframe.loc[above, "enter_short"] = 0
        return dataframe
