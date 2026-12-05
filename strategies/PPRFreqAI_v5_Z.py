"""
PPRFreqAI v5_Z — z-score вход
====================================
Наследует PPRFreqAI_v5 (1h, C0-агностичный паттерн, Multi-Horizon таргеты).

КЛЮЧЕВОЕ ИЗМЕНЕНИЕ vs v5:
  Вместо фиксированного порога min_return используем rolling z-score:
    z = (prediction - rolling_mean(window)) / (rolling_std(window) + eps)

  Условие входа: ВСЕ 4 таргета имеют z-score выше порога (лонг) / ниже -порога (шорт).

  Rolling window = 168 свечей (1 неделя на 1h) — стабильная статистика
  без lookahead bias (все данные из прошлого).

Подклассы для последовательного тестирования:
  PPRFreqAI_v5_Z000  — z >= 0.00 (базовый, все PPR-сделки с ML)
  PPRFreqAI_v5_Z025  — z >= 0.25 (лёгкая фильтрация)
  PPRFreqAI_v5_Z050  — z >= 0.50 (умеренная фильтрация)
  PPRFreqAI_v5_Z075  — z >= 0.75 (строгая фильтрация)
  PPRFreqAI_v5_Z100  — z >= 1.00 (очень строгая)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from pandas import DataFrame

from PPRFreqAI_v5 import PPRFreqAI_v5

logger = logging.getLogger(__name__)


class PPRFreqAI_v5_Z(PPRFreqAI_v5):
    """
    PPR + FreqAI v5 с rolling z-score фильтром входа.

    z-score нормализует предсказания модели относительно их скользящего
    среднего за последние Z_WINDOW свечей — убирает смещение базового уровня.
    """

    # Окно для rolling z-score (1 неделя на 1h)
    Z_WINDOW: int = 168

    # Порог z-score (переопределяется в подклассах)
    Z_THRESHOLD: float = 0.5

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Вход: PPR паттерн + все 4 таргета имеют z-score выше/ниже порога.

        z-score вычисляется rolling по предсказаниям модели:
          z_t = (pred_t - mean(pred_{t-W}..pred_{t-1})) / (std(...) + eps)

        Лонг:  z_4h > thr AND z_12h > thr AND z_24h > thr AND z_48h > thr
        Short: z_4h < -thr AND z_12h < -thr AND z_24h < -thr AND z_48h < -thr
        """
        targets = ["&-ret_4h", "&-ret_12h", "&-ret_24h", "&-ret_48h"]
        has_ml = (
            all(t in dataframe.columns for t in targets)
            and "do_predict" in dataframe.columns
        )

        if not has_ml:
            # Без ML — базовый паттерн
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1
            return dataframe

        thr = float(self.Z_THRESHOLD)
        w   = self.Z_WINDOW
        eps = 1e-9

        # Вычисляем rolling z-score для каждого таргета
        z_cols_long  = []
        z_cols_short = []

        for target in targets:
            z_col = f"_z_{target}"
            roll = dataframe[target].rolling(w, min_periods=max(24, w // 7))
            z = (dataframe[target] - roll.mean()) / (roll.std() + eps)
            dataframe[z_col] = z.fillna(0.0)
            z_cols_long.append(z_col)
            z_cols_short.append(z_col)

        # Условие: все z-score согласованы по направлению
        all_z_long = (
            (dataframe[z_cols_long[0]] > thr)
            & (dataframe[z_cols_long[1]] > thr)
            & (dataframe[z_cols_long[2]] > thr)
            & (dataframe[z_cols_long[3]] > thr)
        )
        all_z_short = (
            (dataframe[z_cols_short[0]] < -thr)
            & (dataframe[z_cols_short[1]] < -thr)
            & (dataframe[z_cols_short[2]] < -thr)
            & (dataframe[z_cols_short[3]] < -thr)
        )

        dataframe.loc[
            dataframe["ppr_long"]
            & all_z_long
            & (dataframe["do_predict"] == 1),
            "enter_long",
        ] = 1

        dataframe.loc[
            dataframe["ppr_short"]
            & all_z_short
            & (dataframe["do_predict"] == 1),
            "enter_short",
        ] = 1

        return dataframe


# ─────────────────────────────────────────────────────────────────────────────
# ПОДКЛАССЫ ДЛЯ ПОСЛЕДОВАТЕЛЬНОГО ТЕСТИРОВАНИЯ
# ─────────────────────────────────────────────────────────────────────────────

class PPRFreqAI_v5_Z000(PPRFreqAI_v5_Z):
    """z >= 0.00 — все PPR-сделки проходят ML (базовый)"""
    Z_THRESHOLD: float = 0.00


class PPRFreqAI_v5_Z025(PPRFreqAI_v5_Z):
    """z >= 0.25 — лёгкая фильтрация (чуть выше среднего)"""
    Z_THRESHOLD: float = 0.25


class PPRFreqAI_v5_Z050(PPRFreqAI_v5_Z):
    """z >= 0.50 — умеренная фильтрация (половина std)"""
    Z_THRESHOLD: float = 0.50


class PPRFreqAI_v5_Z075(PPRFreqAI_v5_Z):
    """z >= 0.75 — строгая фильтрация (3/4 std)"""
    Z_THRESHOLD: float = 0.75


class PPRFreqAI_v5_Z100(PPRFreqAI_v5_Z):
    """z >= 1.00 — очень строгая (1 сигма выше среднего)"""
    Z_THRESHOLD: float = 1.00
