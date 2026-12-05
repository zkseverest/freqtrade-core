"""
PPRFreqAI_1h_EMA_V5 — Вариант 5: ADX + Dynamic Threshold (комбо)
=================================================================
Наследует PPRFreqAI_1h_EMA_v2. Переопределяет только populate_entry_trend.

Комбинирует оба фильтра:
  1. ADX(4h) > 22 — есть тренд
  2. EMA > 0.5 × 1d_ATR — движение достаточно крупное

Самый строгий фильтр из всех вариантов.
Ожидание: меньше всего трейдов, но наилучшее качество.
"""
from __future__ import annotations
from pandas import DataFrame
from PPRFreqAI_1h_EMA_v2 import PPRFreqAI_1h_EMA_v2


class PPRFreqAI_1h_EMA_V5(PPRFreqAI_1h_EMA_v2):
    """ADX 4h > 22 И динамический порог = 0.5 × 1d_atr_pct."""

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        t_fast = "&-target_ema20_8h"
        t_slow = "&-target_ema50_16h"
        has_ml = (
            t_fast in dataframe.columns
            and t_slow in dataframe.columns
            and "do_predict" in dataframe.columns
        )

        if has_ml:
            # adx_4h и atr_1d вычислены в _add_filter_cols (populate_indicators)
            adx_ok  = dataframe["adx_4h"] > 0.22
            dyn_thr = dataframe["atr_1d"] * 0.5

            dataframe.loc[
                dataframe["ppr_long"]
                & (dataframe[t_fast] > dyn_thr)
                & (dataframe[t_slow] > dyn_thr)
                & (dataframe["do_predict"] == 1)
                & adx_ok,
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short"]
                & (dataframe[t_fast] < -dyn_thr)
                & (dataframe[t_slow] < -dyn_thr)
                & (dataframe["do_predict"] == 1)
                & adx_ok,
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe
