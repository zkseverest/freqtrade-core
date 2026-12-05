"""
PPRFreqAI_1h_EMA_V4 — Вариант 4: ATR-Normalized EMA Target
============================================================
Наследует PPRFreqAI_1h_EMA_v2. Переопределяет set_freqai_targets + populate_entry_trend.

Логика: таргет в единицах ATR14 вместо %.
В боковике: ATR высокий, EMA сдвигается мало → деление даёт ~0 → не входит.
В тренде: EMA сдвигается на несколько ATR → проходит порог.
Кросс-ассетная нормализация: +1 ATR на BTC = +1 ATR на DOGE.
Порог: min_atr_move = 0.5 ATR (вместо 0.1% min_return).
"""
from __future__ import annotations
import talib.abstract as ta
from freqtrade.strategy import DecimalParameter
from pandas import DataFrame
from PPRFreqAI_1h_EMA_v2 import PPRFreqAI_1h_EMA_v2


class PPRFreqAI_1h_EMA_V4(PPRFreqAI_1h_EMA_v2):
    """ATR-нормализованный EMA-таргет: авто-режимная адаптация."""

    # Порог в единицах ATR (заменяет min_return)
    min_atr_move = DecimalParameter(0.3, 3.0, default=0.5, decimals=1, space="buy")

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Таргет = (EMA_future - close) / ATR14.
        В боковике ATR велик, EMA едва смещается → таргет ~0.
        В тренде EMA уходит на 1-3 ATR → легко проходит порог 0.5.
        """
        close = dataframe["close"]
        eps   = 1e-9
        atr   = ta.ATR(dataframe, timeperiod=14) + eps
        ema20 = ta.EMA(dataframe, timeperiod=20)
        ema50 = ta.EMA(dataframe, timeperiod=50)

        dataframe["&-target_ema20_8h"] = (
            (ema20.shift(-8) - close) / atr
        ).clip(-5.0, 5.0)

        dataframe["&-target_ema50_16h"] = (
            (ema50.shift(-16) - close) / atr
        ).clip(-5.0, 5.0)

        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Порог входа в ATR-единицах вместо %."""
        t_fast = "&-target_ema20_8h"
        t_slow = "&-target_ema50_16h"
        has_ml = (
            t_fast in dataframe.columns
            and t_slow in dataframe.columns
            and "do_predict" in dataframe.columns
        )

        if has_ml:
            thr = float(self.min_atr_move.value)

            dataframe.loc[
                dataframe["ppr_long"]
                & (dataframe[t_fast] > thr)
                & (dataframe[t_slow] > thr)
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short"]
                & (dataframe[t_fast] < -thr)
                & (dataframe[t_slow] < -thr)
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe
