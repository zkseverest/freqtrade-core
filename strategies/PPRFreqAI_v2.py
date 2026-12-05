"""
PPRFreqAI v2 — Triple Barrier (один таргет, регрессор)
=======================================================
Таргет: &-barrier
  +1.0 = TP достигнут первым (сильный разворот)
  -1.0 = SL достигнут первым (ложный сигнал)
   0.0 = ни барьер не пробит за N свечей (слабое/медленное движение)

Вход long:  &-barrier > 0.5
Вход short: &-barrier < -0.5
Модель: LightGBMRegressor (одиночный)

Наследует feature engineering от PPRFreqAI_v1.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
from pandas import DataFrame

from freqtrade.strategy import DecimalParameter

from PPRFreqAI_v1 import PPRFreqAI_v1

logger = logging.getLogger(__name__)


class PPRFreqAI_v2(PPRFreqAI_v1):
    """PPR + FreqAI: Triple Barrier таргет (+1/-1/0)."""

    # ── Порог входа для Triple Barrier ─────────────────────────────────────────
    entry_threshold = DecimalParameter(0.3, 0.8, default=0.5, decimals=2, space="buy")

    plot_config = {
        "main_plot": {},
        "subplots": {
            "PPR": {
                "ppr_long_mark": {"color": "green", "type": "bar"},
                "ppr_short_mark": {"color": "red", "type": "bar"},
            },
            "ML": {
                "&-barrier": {"color": "purple"},
                "do_predict": {"color": "brown"},
            },
        },
    }

    # ──────────────────────────────────────────────────────────────────────────
    # ТАРГЕТ: Triple Barrier
    # ──────────────────────────────────────────────────────────────────────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Triple Barrier: один таргет для обоих направлений.

        Логика определения:
          Смотрим на PPR паттерн — если был ppr_long → ищем TP long (выше) / SL long (ниже)
          Если был ppr_short → ищем TP short (ниже) / SL short (выше)
          Если ни одного паттерна — используем симметричные барьеры от текущего close.

        Результат:
          +1.0 = достигнут TP (или close двинулся вверх на >2×ATR)
          -1.0 = достигнут SL (или close двинулся вниз на >2×ATR)
           0.0 = время истекло, движения не было
        """
        n = self.freqai_info["feature_parameters"]["label_period_candles"]
        rr = float(self.rr_ratio.value)
        sl_off = self.SL_OFFSET

        highs = dataframe["high"].values
        lows = dataframe["low"].values
        prev_highs = dataframe["high"].shift(1).values
        prev_lows = dataframe["low"].shift(1).values
        ppr_long = dataframe["ppr_long"].values.astype(bool)
        ppr_short = dataframe["ppr_short"].values.astype(bool)

        N = len(highs)
        barrier = np.zeros(N, dtype=np.float32)

        for i in range(N - n):
            ph = prev_highs[i]
            pl = prev_lows[i]
            if np.isnan(ph) or np.isnan(pl):
                continue

            if ppr_long[i]:
                # PPR Long: TP выше, SL ниже pivot
                entry = ph
                sl = pl * (1.0 - sl_off)
                risk = entry - sl
                if risk <= 1e-9:
                    continue
                tp = entry + risk * rr

                fh = highs[i + 1 : i + n + 1]
                fl = lows[i + 1 : i + n + 1]
                tp_hits = np.where(fh >= tp)[0]
                sl_hits = np.where(fl <= sl)[0]

                if len(tp_hits) == 0 and len(sl_hits) == 0:
                    barrier[i] = 0.0
                elif len(tp_hits) == 0:
                    barrier[i] = -1.0
                elif len(sl_hits) == 0:
                    barrier[i] = 1.0
                elif tp_hits[0] < sl_hits[0]:
                    barrier[i] = 1.0
                else:
                    barrier[i] = -1.0

            elif ppr_short[i]:
                # PPR Short: TP ниже, SL выше pivot
                entry = pl
                sl = ph * (1.0 + sl_off)
                risk = sl - entry
                if risk <= 1e-9:
                    continue
                tp = entry - risk * rr

                fh = highs[i + 1 : i + n + 1]
                fl = lows[i + 1 : i + n + 1]
                tp_hits = np.where(fl <= tp)[0]
                sl_hits = np.where(fh >= sl)[0]

                if len(tp_hits) == 0 and len(sl_hits) == 0:
                    barrier[i] = 0.0
                elif len(tp_hits) == 0:
                    barrier[i] = -1.0
                elif len(sl_hits) == 0:
                    barrier[i] = 1.0
                elif tp_hits[0] < sl_hits[0]:
                    barrier[i] = 1.0
                else:
                    barrier[i] = -1.0
            # Если ни лонга ни шорта — оставляем 0.0 (нейтраль)

        dataframe["&-barrier"] = barrier
        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ ВХОДА
    # ──────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Вход: PPR паттерн + Triple Barrier предсказание.
          Long:  &-barrier > entry_threshold
          Short: &-barrier < -entry_threshold
        """
        has_ml = (
            "&-barrier" in dataframe.columns
            and "do_predict" in dataframe.columns
        )

        thr = float(self.entry_threshold.value)

        if has_ml:
            dataframe.loc[
                dataframe["ppr_long"]
                & (dataframe["&-barrier"] > thr)
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1

            dataframe.loc[
                dataframe["ppr_short"]
                & (dataframe["&-barrier"] < -thr)
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"], "enter_long"] = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe
