"""
PPRFreqAI v6 — funding rate фичи + улучшенные параметры модели
===============================================================
Наследует PPRFreqAI_v5_M_T4 (лучший baseline: +44.2%, WR 48.9%, DD 24d).

Изменения vs T4:
  1. Новые фичи: funding_rate, funding_zscore, funding_momentum, funding_cum24h
     → Funding rate = официальный «базис» perp vs spot (обновляется каждые 8h).
     → funding > 0: лонги доминируют / перп с премией
     → funding < 0: медведи / страх / перп с дисконтом
     → Гипотеза: аномально высокий funding (zscore > 2) → перегрев → разворот вероятен.

  2. Параметры модели: n_estimators 150→300, learning_rate 0.05→0.03,
     max_depth 4→5, num_leaves 15→31
     → Больше деревьев + меньше LR = плавнее обучение, лучше генерализация.
     → max_depth 5, num_leaves 31 = 2^5 — стандарт LightGBM для средних датасетов.

Почему funding_rate лучше сырого spot:
  - Spot close ≈ perp close (ρ ≈ 0.999) — дубликат, LightGBM игнорирует.
  - Funding rate = ИМЕННО разница perp vs spot, сжатая в одно число.
  - Данные уже скачаны (BTC/ETH/SOL *-1h-funding_rate.feather).
  - Обновление каждые 8h — достаточно для 1h-стратегии.
"""

from __future__ import annotations

import logging
from typing import Optional
from datetime import datetime

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.enums import CandleType

from PPRFreqAI_v5_M_Targets import PPRFreqAI_v5_M_T4

logger = logging.getLogger(__name__)


class PPRFreqAI_v6(PPRFreqAI_v5_M_T4):
    """
    PPR + FreqAI v6: funding rate фичи + больше деревьев.
    Базируется на T4 (лучший результат среди v5_M вариантов).
    """

    # ────────────────────────────────────────────────────────────────
    # FUNDING RATE ФИЧИ
    # ────────────────────────────────────────────────────────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Добавляем funding rate фичи поверх стандартных фич v5.

        Funding rate (каждые 8h):
          > 0  → лонги платят шортам → рынок «разогрет», лонги доминируют
          < 0  → шорты платят лонгам → страх, медвежий сентимент
          z-score → насколько аномален текущий rate vs история
        """
        # Сначала вызываем родительский метод (все стандартные фичи v5)
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)

        pair = metadata.get("pair", "")

        # Получаем funding rate через DataProvider
        try:
            fr_df = self.dp.get_pair_dataframe(
                pair, self.timeframe, candle_type=CandleType.FUNDING_RATE
            )
        except Exception as e:
            logger.warning("[v6] Funding rate недоступен для %s: %s", pair, e)
            fr_df = pd.DataFrame()

        if fr_df.empty:
            logger.warning("[v6] Funding rate пуст для %s — заполняем нулями", pair)
            for col in ["%-funding_rate", "%-funding_zscore",
                        "%-funding_momentum", "%-funding_cum24h"]:
                dataframe[col] = 0.0
            return dataframe

        # Funding rate хранится в колонке `open` (freqtrade-соглашение)
        fr_feats = fr_df[["date", "open"]].rename(columns={"open": "_fr_raw"})

        # Мёрж по времени: forward-fill (значение действует до следующего обновления)
        dataframe = pd.merge_asof(
            dataframe.sort_values("date"),
            fr_feats.sort_values("date"),
            on="date",
            direction="backward",
        ).sort_values("date").reset_index(drop=True)

        fr = dataframe["_fr_raw"].fillna(0.0)

        # 1. Сырой funding rate (% / 8h, обычно ±0.01–0.1%)
        dataframe["%-funding_rate"] = fr.clip(-0.005, 0.005)

        # 2. Накопленный за 24h (3 периода по 8h)
        # forward-fill дал нам одно значение на каждую свечу → sum за 24 свечи
        dataframe["%-funding_cum24h"] = (
            fr.rolling(24, min_periods=1).sum().clip(-0.015, 0.015)
        )

        # 3. Z-score: насколько текущий rate аномален (окно 168h = 1 неделя)
        window = 168
        fr_mean = fr.rolling(window, min_periods=24).mean()
        fr_std  = fr.rolling(window, min_periods=24).std() + 1e-9
        dataframe["%-funding_zscore"] = (
            ((fr - fr_mean) / fr_std).clip(-4.0, 4.0).fillna(0.0)
        )

        # 4. Momentum: изменение направления funding за 3 периода (= 24h)
        dataframe["%-funding_momentum"] = (
            fr.diff(3).clip(-0.003, 0.003).fillna(0.0)
        )

        dataframe.drop(columns=["_fr_raw"], inplace=True, errors="ignore")

        return dataframe
