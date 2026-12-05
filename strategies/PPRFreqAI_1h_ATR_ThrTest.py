"""
PPRFreqAI_1h_ATR_ThrTest — тест разных порогов входа без переобучения.

Читает порог из freqai.test_threshold в конфиге (default 0.60).
Использует --cache day для загрузки предсказаний из кэша.

Для v11b (3 таргета): использует &-tp_long_2 / &-tp_short_2 (gate level 2).
Для v9  (1 таргет):  использует &-tp_long / &-tp_short.

Тип таргета определяется автоматически по наличию &-tp_long_2 в dataframe.
"""

from __future__ import annotations
from typing import Any, Dict

from pandas import DataFrame
from PPRFreqAI_1h_ATR_v15 import PPRFreqAI_1h_ATR_v15


class PPRFreqAI_1h_ATR_ThrTest(PPRFreqAI_1h_ATR_v15):
    """Тест порогов: threshold из freqai.test_threshold в конфиге."""

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        thr = float(
            self.config.get("freqai", {}).get("test_threshold", 0.60)
        )

        # Автодетект архитектуры
        if "&-tp_long_2" in dataframe.columns:
            # v11b: 3-level target, gate = level 2
            t_long  = "&-tp_long_2"
            t_short = "&-tp_short_2"
        else:
            # v9: single target
            t_long  = "&-tp_long"
            t_short = "&-tp_short"

        has_ml = (
            t_long in dataframe.columns
            and t_short in dataframe.columns
            and "do_predict" in dataframe.columns
        )

        if has_ml:
            dataframe.loc[
                dataframe["ppr_long"]
                & (dataframe[t_long] > thr)
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short"]
                & (dataframe[t_short] > thr)
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe
