"""
PPRFreqAI_1h_EMA_V1 — Вариант 1: Hard ADX Filter
=================================================
Наследует PPRFreqAI_1h_EMA_v2. Переопределяет только populate_entry_trend.

Фильтр: ADX(14) на 4h > 22 — входим только при наличии тренда.
Логика: без тренда PPR-развороты чаще ложные (ranging рынок 2025 лето).
"""
from __future__ import annotations
from pandas import DataFrame
from PPRFreqAI_1h_EMA_v2 import PPRFreqAI_1h_EMA_v2


class PPRFreqAI_1h_EMA_V1(PPRFreqAI_1h_EMA_v2):
    """ADX 4h > 22 — запрет торговли в мёртвом рынке."""

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        t_fast = "&-target_ema20_8h"
        t_slow = "&-target_ema50_16h"
        has_ml = (
            t_fast in dataframe.columns
            and t_slow in dataframe.columns
            and "do_predict" in dataframe.columns
        )

        if has_ml:
            thr    = float(self.min_return.value)
            # adx_4h вычислен в _add_filter_cols (populate_indicators) — не %-колонка
            adx_ok = dataframe["adx_4h"] > 0.22

            dataframe.loc[
                dataframe["ppr_long"]
                & (dataframe[t_fast] > thr)
                & (dataframe[t_slow] > thr)
                & (dataframe["do_predict"] == 1)
                & adx_ok,
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short"]
                & (dataframe[t_fast] < -thr)
                & (dataframe[t_slow] < -thr)
                & (dataframe["do_predict"] == 1)
                & adx_ok,
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe
