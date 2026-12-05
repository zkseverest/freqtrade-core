"""
PPRFreqAI v5_F — тест F: 3 из 4 таргетов
==========================================
Наследует PPRFreqAI_v5. Меняет только условие входа.

Базовый v5: ВСЕ 4 таргета согласованы (ret_4h AND ret_12h AND ret_24h AND ret_48h)
Среднее время сделки ~8h → проверяем что значит убрать крайние горизонты:

FA — без ret_4h:   ret_12h AND ret_24h AND ret_48h
     Гипотеза: ret_4h слишком шумный для 8h-сделки, убираем краткосрочный шум

FB — без ret_48h:  ret_4h AND ret_12h AND ret_24h
     Гипотеза: ret_48h неактуален если сделка живёт ~8h, убираем нерелевантный горизонт
"""

from __future__ import annotations

import logging
from pandas import DataFrame
from PPRFreqAI_v5 import PPRFreqAI_v5

logger = logging.getLogger(__name__)


class PPRFreqAI_v5_FA(PPRFreqAI_v5):
    """
    Вариант A: убираем ret_4h из условия входа.
    Активные таргеты: ret_12h, ret_24h, ret_48h.
    Гипотеза: 4h горизонт — шум для ~8h-сделок.
    """

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        targets_3 = ["&-ret_12h", "&-ret_24h", "&-ret_48h"]
        has_ml = (
            all(t in dataframe.columns for t in targets_3)
            and "do_predict" in dataframe.columns
        )

        thr = float(self.min_return.value)

        if has_ml:
            all_long = (
                (dataframe["&-ret_12h"] > thr)
                & (dataframe["&-ret_24h"] > thr)
                & (dataframe["&-ret_48h"] > thr)
            )
            all_short = (
                (dataframe["&-ret_12h"] < -thr)
                & (dataframe["&-ret_24h"] < -thr)
                & (dataframe["&-ret_48h"] < -thr)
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


class PPRFreqAI_v5_FB(PPRFreqAI_v5):
    """
    Вариант B: убираем ret_48h из условия входа.
    Активные таргеты: ret_4h, ret_12h, ret_24h.
    Гипотеза: 48h горизонт нерелевантен для ~8h-сделок.
    """

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        targets_3 = ["&-ret_4h", "&-ret_12h", "&-ret_24h"]
        has_ml = (
            all(t in dataframe.columns for t in targets_3)
            and "do_predict" in dataframe.columns
        )

        thr = float(self.min_return.value)

        if has_ml:
            all_long = (
                (dataframe["&-ret_4h"]  > thr)
                & (dataframe["&-ret_12h"] > thr)
                & (dataframe["&-ret_24h"] > thr)
            )
            all_short = (
                (dataframe["&-ret_4h"]  < -thr)
                & (dataframe["&-ret_12h"] < -thr)
                & (dataframe["&-ret_24h"] < -thr)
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
