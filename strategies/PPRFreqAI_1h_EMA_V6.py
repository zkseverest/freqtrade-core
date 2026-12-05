"""
PPRFreqAI_1h_EMA_V6 — Вариант 6: Horizon Term Structure Filter
===============================================================
Наследует PPRFreqAI_1h_EMA_v2. Переопределяет только populate_entry_trend.

Идея: используем ВЗАИМНОЕ ПОЛОЖЕНИЕ двух таргетов как индикатор тренда.

  Лонг:  ema50_16h > ema20_8h → тренд ПРОДОЛЖАЕТСЯ за горизонт 8h
  Шорт:  ema50_16h < ema20_8h → медвежий тренд УГЛУБЛЯЕТСЯ

Математика:
  - ema20_8h высокий, ema50_16h ниже → отскок без продолжения ("bounce-and-fade")
  - ema50_16h > ema20_8h → EMA на 16h будет выше чем на 8h → тренд ещё не иссяк

Фильтрует именно "ranging" сигналы: модель видит краткосрочный откат,
но структура таргетов говорит что тренда за ним нет.

Преимущество: чисто внутренний сигнал из самих предсказаний,
не требует внешних индикаторов (ADX, ATR).
"""
from __future__ import annotations
from pandas import DataFrame
from PPRFreqAI_1h_EMA_v2 import PPRFreqAI_1h_EMA_v2


class PPRFreqAI_1h_EMA_V6(PPRFreqAI_1h_EMA_v2):
    """Term structure фильтр: ema50_16h > ema20_8h для лонга (и наоборот для шорта)."""

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        t_fast = "&-target_ema20_8h"
        t_slow = "&-target_ema50_16h"
        has_ml = (
            t_fast in dataframe.columns
            and t_slow in dataframe.columns
            and "do_predict" in dataframe.columns
        )

        if has_ml:
            thr = float(self.min_return.value)

            # Term structure: medium-horizon EMA продолжает движение за short-horizon
            horizon_bull = dataframe[t_slow] > dataframe[t_fast]   # лонг: тренд растёт
            horizon_bear = dataframe[t_slow] < dataframe[t_fast]   # шорт: тренд падает

            dataframe.loc[
                dataframe["ppr_long"]
                & (dataframe[t_fast] > thr)
                & (dataframe[t_slow] > thr)
                & horizon_bull
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short"]
                & (dataframe[t_fast] < -thr)
                & (dataframe[t_slow] < -thr)
                & horizon_bear
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe
