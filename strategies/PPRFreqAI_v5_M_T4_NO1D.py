"""
PPRFreqAI_v5_M_T4_NO1D — T4 без 1d признаков (контрольный тест)
================================================================
Цель: сравнить результаты T4 с 1d признаками vs без них.

Механика: наследует PPRFreqAI_v5_M_T4, переопределяет
feature_engineering_standard — вызывает родительский метод,
затем принудительно обнуляет все 1d фичи.

Если T4_NO1D << T4 → 1d признаки существенны → добавить informative_pairs().
Если T4_NO1D ≈ T4 → 1d не помогает → оставить как есть.

Конфиг: config_ppr_t4_no1d.json, identifier: ppr_t4_no1d
"""

from __future__ import annotations

import logging
from pandas import DataFrame

from PPRFreqAI_v5_M_Targets import PPRFreqAI_v5_M_T4

logger = logging.getLogger(__name__)

# 1d признаки из feature_engineering_standard (PPRFreqAI_v5)
_1D_FEATURES = [
    "%-1d_rsi",
    "%-1d_adx",
    "%-1d_atr_pct",
    "%-1d_trend",
    "%-1d_ema_cross",
]


class PPRFreqAI_v5_M_T4_NO1D(PPRFreqAI_v5_M_T4):
    """T4 с принудительно обнулёнными 1d признаками — контрольный вариант."""

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Вызываем родительский метод (PPRFreqAI_v5),
        затем обнуляем 1d фичи — имитируем live без informative_pairs().
        """
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)

        for col in _1D_FEATURES:
            if col in dataframe.columns:
                dataframe[col] = 0.0

        return dataframe
