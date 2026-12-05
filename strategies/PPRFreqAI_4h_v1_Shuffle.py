"""
PPRFreqAI_4h_v1_Shuffle — Shuffle test контроль для PPRFreqAI_4h_v1
=====================================================================
Идентичен v1, но таргет &-ret_6h перемешивается случайно (seed=42).

Назначение: диагностика — действительно ли ML находит сигнал или учит случайный шум.

Критерий успеха (патч из плана):
  real_rmse ≤ 0.80 × shuffle_rmse
  → ML с реальными таргетами значительно лучше случайного → есть сигнал

Если shuffle_rmse ≤ real_rmse (или close) → anti-edge подтверждён →
переход к итерации 2 лестницы (другой таргет, другой горизонт).

Конфиг: config_ppr_4h_v1_shuffle.json  (identifier = ppr_4h_v1_shuffle)
"""

from __future__ import annotations

import numpy as np
from pandas import DataFrame

from PPRFreqAI_4h_v1 import PPRFreqAI_4h_v1


class PPRFreqAI_4h_v1_Shuffle(PPRFreqAI_4h_v1):
    """PPR 4h v1 с перемешанным таргетом — контрольный эксперимент."""

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """Рассчитывает реальный &-ret_6h, затем перемешивает (seed=42)."""
        dataframe = super().set_freqai_targets(dataframe, metadata, **kwargs)

        np.random.seed(42)
        dataframe["&-ret_6h"] = np.random.permutation(
            dataframe["&-ret_6h"].values
        )

        return dataframe

    def version(self) -> str:
        return "4h_v1_shuffle_1.0"
