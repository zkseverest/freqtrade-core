"""
PPRFreqAI_v5_M_T4_L2_C8 — No-SL Survival Target
==================================================
Наследует PPRFreqAI_v5_M_T4_L2_C5 (pruning, 122 фичи).
Hparams: P4 (extreme regularization).

Изменения (Этап 7, 2026-05-04):

  Гипотеза #2: таргет «цена НЕ пробьёт SL-зону»
  -----------------------------------------------
  Вместо предсказания возврата через N часов — предсказываем ВЫЖИВАЕМОСТЬ.
  Бинарный float-таргет (через регрессор, НЕ классификатор — classifiers broken в FreqAI):

    &-safe_long_4h  = 1.0 если max_down_4h  < safe_pct (для longs:  нет быстрого падения)
    &-safe_long_12h = 1.0 если max_down_12h < safe_pct_12h
    &-safe_short_4h = 1.0 если max_up_4h    < safe_pct  (для shorts: нет быстрого роста)
    &-safe_short_12h = 1.0 если max_up_12h  < safe_pct_12h

  Пороги (обоснование из диагностики SL trades P4):
    4h:  safe_pct     = 0.015 (1.5%) — 44% SL случаются ≤ 2h, типичная свеча ≈ 1%
    12h: safe_pct_12h = 0.030 (3.0%) — расширенное окно, 80% SL ≤ 8h

  Условие входа LONG:  ppr_long  + safe_long_4h  > 0.65 + safe_long_12h  > 0.55
  Условие входа SHORT: ppr_short + safe_short_4h > 0.65 + safe_short_12h > 0.55

  Достоинство: предсказывает ровно то, что важно для торговли —
               не «куда пойдёт цена», а «не пробьёт ли она стоп за ближайшие часы».

Конфиг: config_ppr_t4_l2_c8_bt.json
  identifier = ppr_t4_l2_c8_bt1
  freqaimodel = LightGBMRegressorMultiTarget
"""

from __future__ import annotations

import logging

import numpy as np
import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_v5_M_T4_L2_C5 import PPRFreqAI_v5_M_T4_L2_C5

logger = logging.getLogger(__name__)

# Пороги «безопасной зоны» в долях цены
_SAFE_PCT_4H  = 0.015   # 1.5% за 4h
_SAFE_PCT_12H = 0.030   # 3.0% за 12h

# Пороги вероятности выживания для входа
_ENTRY_THR_4H  = 0.65
_ENTRY_THR_12H = 0.55


class PPRFreqAI_v5_M_T4_L2_C8(PPRFreqAI_v5_M_T4_L2_C5):
    """
    PPR x10 — pruning + No-SL survival target.

    4 таргета (float 0.0/1.0 через регрессор):
      safe_long_4h,  safe_long_12h  — нет падения > 1.5%/3% для longs
      safe_short_4h, safe_short_12h — нет роста   > 1.5%/3% для shorts
    """

    # ──────────────────────────────────────────────────────────────────────────
    # ТАРГЕТЫ: survival / no-SL (float 0.0/1.0)
    # ──────────────────────────────────────────────────────────────────────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Forward rolling:
          max_down_Nh = (close[t] - min(low[t+1..t+N])) / close[t]
          max_up_Nh   = (max(high[t+1..t+N]) - close[t]) / close[t]

        Формула forward max: low.shift(-h).rolling(h).min() at t = min(low[t+1..t+h])
        """
        close = dataframe["close"]
        high  = dataframe["high"]
        low   = dataframe["low"]

        for h, safe_pct, suffix in [
            (4,  _SAFE_PCT_4H,  "4h"),
            (12, _SAFE_PCT_12H, "12h"),
        ]:
            # min(low[t+1..t+h]) и max(high[t+1..t+h])
            fwd_min_low  = low.shift(-h).rolling(h).min()
            fwd_max_high = high.shift(-h).rolling(h).max()

            max_down = (close - fwd_min_low)  / (close + 1e-9)
            max_up   = (fwd_max_high - close) / (close + 1e-9)

            # Float 0.0/1.0 — safe = 1 если неблагоприятного движения НЕ было
            dataframe[f"&-safe_long_{suffix}"]  = (max_down < safe_pct).astype(float).fillna(0.0)
            dataframe[f"&-safe_short_{suffix}"] = (max_up   < safe_pct).astype(float).fillna(0.0)

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ ВХОДА: фильтр выживаемости
    # ──────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        LONG:  ppr_long  + safe_long_4h  > 0.65 + safe_long_12h  > 0.55 + do_predict == 1
        SHORT: ppr_short + safe_short_4h > 0.65 + safe_short_12h > 0.55 + do_predict == 1
        """
        targets = [
            "&-safe_long_4h", "&-safe_long_12h",
            "&-safe_short_4h", "&-safe_short_12h",
        ]
        has_ml = (
            all(t in dataframe.columns for t in targets)
            and "do_predict" in dataframe.columns
        )

        if has_ml:
            cond_long = (
                (dataframe["&-safe_long_4h"]  > _ENTRY_THR_4H)
                & (dataframe["&-safe_long_12h"] > _ENTRY_THR_12H)
            )
            cond_short = (
                (dataframe["&-safe_short_4h"]  > _ENTRY_THR_4H)
                & (dataframe["&-safe_short_12h"] > _ENTRY_THR_12H)
            )
            dataframe.loc[
                dataframe["ppr_long"]  & cond_long  & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short"] & cond_short & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe
