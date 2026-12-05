"""
PinBarFreqAI v0_4 — Hard filter roc_3h + признаки п.4/п.5
==========================================================

Базовая: PinBarFreqAI_v0_1 (двухфазный Supertrend выход).

Изменения:
- ФИЛЬТР (п.2): жёсткий фильтр краткосрочного моментума roc_3h.
  Для бычьего пинбара (лонг): требуем roc_3h > 0 (цена растёт 3 часа).
  Для медвежьего пинбара (шорт): требуем roc_3h < 0 (цена падает 3 часа).
  Гипотеза: если цена уже идёт «в нашу сторону», меньше вероятность что
  она сразу развернётся и заденет SL (0-4h проблема).

- ФИЧА (п.4): %-pb_momentum_align — совпадает ли 3h-импульс с направлением
  пинбара. +1 = попутный, -1 = встречный.

- ФИЧА (п.5): %-market_structure_bull — структура рынка (HH/HL vs LL/LH).
  +1 = восходящая, -1 = нисходящая, 0 = боковик.

Таргеты: без изменений (как v0_1 — 5 горизонтов ret_4h..ret_20h).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from pandas import DataFrame

from PinBarFreqAI_v0_1 import PinBarFreqAI_v0_1

logger = logging.getLogger(__name__)


class PinBarFreqAI_v0_4(PinBarFreqAI_v0_1):
    """
    v0_1 + жёсткий roc_3h фильтр + признаки momentum_align и market_structure.

    Ключевая идея: входим только если краткосрочный импульс (3h) попутный.
    Отсекаем «входы против ветра» — основную причину 0-4h SL hits.
    """

    # ═══════════════════════════════════════════════════════════════════════
    # ИНДИКАТОРЫ: добавляем roc_3h как обычный индикатор (не фичу FreqAI)
    # Нужен в populate_entry_trend для фильтрации, поэтому НЕ с префиксом %-
    # ═══════════════════════════════════════════════════════════════════════

    def populate_indicators(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """Вызываем v0_1 (Supertrend + FreqAI), добавляем roc_3h."""
        dataframe = super().populate_indicators(dataframe, metadata)
        if dataframe.empty:
            return dataframe

        # roc_3h: return за последние 3h. Используется как hard filter в entry.
        # Отдельно от %-roc_3h (фича) — FreqAI не использует колонки без %-
        dataframe["roc_3h"] = (
            dataframe["close"] / (dataframe["close"].shift(3) + 1e-9) - 1
        ).clip(-0.10, 0.10)

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════
    # ФИЧИ: п.4 + п.5
    # ═══════════════════════════════════════════════════════════════════════

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """Добавляем %-pb_momentum_align (п.4) и %-market_structure_bull (п.5)."""
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)
        if dataframe.empty:
            return dataframe

        close = dataframe["close"]
        high  = dataframe["high"]
        low   = dataframe["low"]

        # ── п.4: направленный моментум относительно пинбара ──────────────
        roc_3h = (close / (close.shift(3) + 1e-9) - 1).clip(-0.10, 0.10)

        is_bull = dataframe.get("bullish_pin", pd.Series(False, index=dataframe.index))
        is_bear = dataframe.get("bearish_pin", pd.Series(False, index=dataframe.index))

        aligned = np.where(
            is_bull.values.astype(bool),
            np.sign(roc_3h.values),
            np.where(is_bear.values.astype(bool), -np.sign(roc_3h.values), 0.0),
        )
        dataframe["%-pb_momentum_align"] = aligned.astype(float)

        # ── п.5: структура рынка (HH/HL vs LL/LH) ────────────────────────
        roll_high = high.shift(1).rolling(4, min_periods=2).max()
        roll_low  = low.shift(1).rolling(4, min_periods=2).min()

        hh = (high > roll_high).astype(float)
        hl = (low  > roll_low ).astype(float)
        ll = (low  < roll_low ).astype(float)
        lh = (high < roll_high).astype(float)

        dataframe["%-market_structure_bull"] = (
            (hh + hl - ll - lh) / 2.0
        ).clip(-1.0, 1.0)

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════
    # СИГНАЛЫ ВХОДА: добавляем roc_3h hard filter
    # ═══════════════════════════════════════════════════════════════════════

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Вызываем v0_1 logic, затем применяем roc_3h hard filter:
          Лонг:  roc_3h > 0  (цена росла последние 3h — импульс попутный)
          Шорт:  roc_3h < 0  (цена падала последние 3h — импульс попутный)
        """
        dataframe = super().populate_entry_trend(dataframe, metadata)

        if "roc_3h" not in dataframe.columns:
            return dataframe

        # Фильтр: убираем лонги при нисходящем 3h моментуме
        dataframe.loc[
            (dataframe["enter_long"] == 1) & (dataframe["roc_3h"] <= 0),
            "enter_long",
        ] = 0

        # Фильтр: убираем шорты при восходящем 3h моментуме
        dataframe.loc[
            (dataframe["enter_short"] == 1) & (dataframe["roc_3h"] >= 0),
            "enter_short",
        ] = 0

        return dataframe

    def version(self) -> str:
        return "0.4.0"
