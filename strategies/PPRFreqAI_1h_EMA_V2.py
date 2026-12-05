"""
PPRFreqAI_1h_EMA_V2 — Вариант 2: Dynamic Threshold
====================================================
Наследует PPRFreqAI_1h_EMA_v2. Переопределяет только populate_entry_trend.

Логика: порог входа = 50% от дневного ATR.
В боковике ATR низкий, но таргеты EMA ещё меньше → не проходят порог.
В тренде ATR высокий, таргеты крупные → проходят.
"""
from __future__ import annotations
from pandas import DataFrame
from PPRFreqAI_1h_EMA_v2 import PPRFreqAI_1h_EMA_v2


class PPRFreqAI_1h_EMA_V2(PPRFreqAI_1h_EMA_v2):
    """Динамический порог = 0.5 × 1d_atr_pct вместо статичного min_return."""

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        t_fast = "&-target_ema20_8h"
        t_slow = "&-target_ema50_16h"
        has_ml = (
            t_fast in dataframe.columns
            and t_slow in dataframe.columns
            and "do_predict" in dataframe.columns
        )

        if has_ml:
            # atr_1d вычислен в _add_filter_cols (populate_indicators) — не %-колонка
            dyn_thr = dataframe["atr_1d"] * 0.5

            dataframe.loc[
                dataframe["ppr_long"]
                & (dataframe[t_fast] > dyn_thr)
                & (dataframe[t_slow] > dyn_thr)
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short"]
                & (dataframe[t_fast] < -dyn_thr)
                & (dataframe[t_slow] < -dyn_thr)
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe
