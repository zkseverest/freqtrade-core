"""
PPRFreqAI_1h_ATR_v23_of — v23_dtfl + группа orderflow (исследование робастности).
Базы DT-A и DT-BEST. Эмит %-orderflow__* ПОСЛЕ super (после keep-фильтра v23_dtfl).
Семейство батча — freqai.orderflow_family (A|B|C|X|ALL).
"""
from __future__ import annotations

from pandas import DataFrame

from orderflow_mixin import OrderflowMixin
from PPRFreqAI_1h_ATR_v23_dtfl import PPRFreqAI_1h_ATR_v23_dtfl


class PPRFreqAI_1h_ATR_v23_of(OrderflowMixin, PPRFreqAI_1h_ATR_v23_dtfl):
    """v23_dtfl + orderflow-группа поверх инкумбентного набора."""

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)
        if not dataframe.empty:
            self._emit_orderflow(dataframe, metadata)
        return dataframe
