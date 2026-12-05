"""
PPRFreqAI_TC_FSX_of — FSX (traj_short bb) + группа orderflow.
Эмит %-orderflow__* в standard (после passthrough money.standard; _KEEP/
feature_keep_list уже построены в expand_basic). Семейство — freqai.orderflow_family.
"""
from __future__ import annotations

from pandas import DataFrame

from orderflow_mixin import OrderflowMixin
from PPRFreqAI_TC_FSX import PPRFreqAI_TC_FSX


class PPRFreqAI_TC_FSX_of(OrderflowMixin, PPRFreqAI_TC_FSX):
    """FSX + orderflow-группа."""

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)
        if not dataframe.empty:
            self._emit_orderflow(dataframe, metadata)
        return dataframe
