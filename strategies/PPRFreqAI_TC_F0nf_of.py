"""
PPRFreqAI_TC_F0nf_of — F0nf (traj_slope D5) + группа orderflow.
Эмит %-orderflow__* в standard (после passthrough money.standard; _KEEP-фичи
уже построены в expand_basic). Семейство — freqai.orderflow_family.
"""
from __future__ import annotations

from pandas import DataFrame

from orderflow_mixin import OrderflowMixin
from PPRFreqAI_TC_F0nf import PPRFreqAI_TC_F0nf


class PPRFreqAI_TC_F0nf_of(OrderflowMixin, PPRFreqAI_TC_F0nf):
    """F0nf + orderflow-группа."""

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)
        if not dataframe.empty:
            self._emit_orderflow(dataframe, metadata)
        return dataframe
