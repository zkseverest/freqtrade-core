"""
PPRFreqAI_v5_M_T4_L2_C13 — Feature Pruning на основе XGBoost Feature Importance
==================================================================================
Наследует C10 (142 фичи). Убирает 13 слабых фичей по анализу FI из XGBoost n=50
на 31 паре × 465 окнах обучения (2026-05-06).

Удалённые фичи (bottom 15% по средней FI):
  Фракталы (4):       fractal_high, fractal_low, dist_frac_high, dist_frac_low
  PPR паттерн (5):    ppr_c1_body, ppr_c2_body, ppr_c1_size_ratio,
                      ppr_c2_upper_wick, ppr_c2_vs_c1
  Прочие (4):         dist_supertrend, funding_rate, btc_rel_ret_12h,
                      ppr_c2_size_ratio

Итого: 142 → 129 фичей. Ratio баров/фичи: 1062/129 = 8.2 (лучше чем 7.5 у C10).

Модель: XGBoostRegressorMultiTarget, n_estimators=50.
Создано: 2026-05-06
"""

from __future__ import annotations

import logging

from pandas import DataFrame

from PPRFreqAI_v5_M_T4_L2_C10 import PPRFreqAI_v5_M_T4_L2_C10

logger = logging.getLogger(__name__)

# Фичи для удаления — определены по FI анализу XGBoost n=50, 31 пара
_DROP_FEATURES = [
    # Фракталы — все (пользователь: убрать все фракталы)
    "%-fractal_high",
    "%-fractal_low",
    "%-dist_frac_high",
    "%-dist_frac_low",
    # PPR паттерн — слабые компоненты
    "%-ppr_c1_body",
    "%-ppr_c2_body",
    "%-ppr_c1_size_ratio",
    "%-ppr_c2_size_ratio",
    "%-ppr_c2_upper_wick",
    "%-ppr_c2_vs_c1",
    # Расстояние до SuperTrend — почти нулевой FI
    "%-dist_supertrend",
    # Funding rate текущий — слабый; накопленный funding_cum_3d остаётся (топ-5)
    "%-funding_rate",
    # BTC relative return 12h — слабый; 4h остаётся (топ-23)
    "%-btc_rel_ret_12h",
]


class PPRFreqAI_v5_M_T4_L2_C13(PPRFreqAI_v5_M_T4_L2_C10):
    """
    C10 с удалёнными 13 слабыми фичами по FI анализу XGBoost.
    Подход: вызываем super() для всех методов, затем удаляем лишние колонки
    в feature_engineering_standard (последний вызываемый метод FreqAI).
    """

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        if dataframe.empty:
            return dataframe

        # Получаем все фичи от C10 (включая C3, C базовые)
        dataframe = super().feature_engineering_standard(
            dataframe, metadata, **kwargs
        )

        # Удаляем слабые фичи
        cols_to_drop = [c for c in _DROP_FEATURES if c in dataframe.columns]
        if cols_to_drop:
            dataframe = dataframe.drop(columns=cols_to_drop)

        return dataframe

    def version(self) -> str:
        return "C13_FI_PRUNED_1.0"
