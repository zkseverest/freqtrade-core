"""
PPRFreqAI v7 — 2 funding фичи (momentum + cum24h) + оптимальные параметры модели
===================================================================================
Базируется на T4 baseline. Изменения vs v6:
  1. Только 2 значимые funding фичи (убраны funding_rate и funding_zscore):
     - %-funding_momentum : изменение direction за 3 периода (краткосрочный сентимент)
     - %-funding_cum24h   : накопленный funding за 24h (рыночный bias)
  2. Параметры модели: n_estimators 300→200, learning_rate 0.03→0.04
     → компромисс: меньше деревьев = меньше переобучения, но больше чем T4 (150)

Диагноз v6: 300 деревьев на ~918 точек = переобучение → осторожные входы → ниже profit.
Диагноз funding фич по FI: funding_momentum #4 на 4h, funding_cum24h #3 на 8/16/20h.
funding_rate (сырой) и funding_zscore — слабые, убраны.
"""

from __future__ import annotations

import logging

import pandas as pd
from pandas import DataFrame

from freqtrade.enums import CandleType

from PPRFreqAI_v5_M_Targets import PPRFreqAI_v5_M_T4

logger = logging.getLogger(__name__)


class PPRFreqAI_v7(PPRFreqAI_v5_M_T4):
    """
    PPR + FreqAI v7: 2 ключевые funding фичи + оптимальные параметры.
    Наследует T4 (лучший baseline: +44.2%, WR 48.9%, DD 24d).
    """

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Добавляем 2 funding фичи поверх стандартных v5.

        funding_momentum: изменение funding rate за 3 периода (= 24h)
          → ловит разворот рыночного настроя (перегрев → охлаждение)
          → важен для краткосрочного горизонта (4h, #4 по FI)

        funding_cum24h: накопленный funding за 24h (3 платежа по 8h)
          → отражает устойчивый рыночный bias (лонги vs шорты доминируют)
          → важен для средне-длинных горизонтов (8-20h, стабильно #3 по FI)
        """
        # Сначала все стандартные фичи v5
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)

        pair = metadata.get("pair", "")

        try:
            fr_df = self.dp.get_pair_dataframe(
                pair, self.timeframe, candle_type=CandleType.FUNDING_RATE
            )
        except Exception as e:
            logger.warning("[v7] Funding rate недоступен для %s: %s", pair, e)
            fr_df = pd.DataFrame()

        if fr_df.empty:
            logger.warning("[v7] Funding rate пуст для %s — заполняем нулями", pair)
            dataframe["%-funding_momentum"] = 0.0
            dataframe["%-funding_cum24h"]   = 0.0
            return dataframe

        # Funding rate хранится в колонке `open` (соглашение freqtrade)
        fr_feats = fr_df[["date", "open"]].rename(columns={"open": "_fr_raw"})

        # merge_asof: forward-fill (значение действует до следующего обновления через 8h)
        dataframe = pd.merge_asof(
            dataframe.sort_values("date"),
            fr_feats.sort_values("date"),
            on="date",
            direction="backward",
        ).sort_values("date").reset_index(drop=True)

        fr = dataframe["_fr_raw"].fillna(0.0)

        # 1. Накопленный за 24h (3 платежа × 8h = 24 свечи 1h)
        dataframe["%-funding_cum24h"] = (
            fr.rolling(24, min_periods=1).sum().clip(-0.015, 0.015)
        )

        # 2. Momentum: изменение направления за 3 периода (= 24h)
        dataframe["%-funding_momentum"] = (
            fr.diff(3).clip(-0.003, 0.003).fillna(0.0)
        )

        dataframe.drop(columns=["_fr_raw"], inplace=True, errors="ignore")

        return dataframe
