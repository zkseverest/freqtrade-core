"""
PinBarFreqAI v0_3 — MAE-таргет + признаки п.4/п.5
===================================================

Базовая: PinBarFreqAI_v0_1 (двухфазный Supertrend выход).

Изменения:
- ТАРГЕТ (п.1): добавлены &-mae_4h и &-mfe_4h — предсказание максимальной
  просадки за первые 4h. Модель учится отличать «цена сразу идёт в нужную
  сторону» от «цена дёргается и задевает SL» (MAE winners=0.38% vs losers=1.33%).
  Вход только если предсказанный MAE лучше mae_threshold.

- ФИЧА (п.4): %-pb_momentum_align — совпадает ли 3h-импульс с направлением
  пинбара. +1 = импульс попутный, -1 = против пинбара. В отличие от roc_3h,
  несёт направленную информацию относительно паттерна.

- ФИЧА (п.5): %-market_structure_bull — структура рынка (HH/HL vs LL/LH)
  на последних 4 свечах. +1 = восходящая, -1 = нисходящая, 0 = боковик.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.strategy import DecimalParameter

from PinBarFreqAI_v0_1 import PinBarFreqAI_v0_1

logger = logging.getLogger(__name__)


class PinBarFreqAI_v0_3(PinBarFreqAI_v0_1):
    """
    v0_1 + MAE-таргет + признаки momentum_align и market_structure.

    Ключевая идея: предсказываем не только «куда пойдёт цена через N часов»,
    но и «насколько далеко цена уйдёт ПРОТИВ нас в первые 4h».
    Это прямо адресует проблему 0-4h SL (WR=13% в базовой v0_1).
    """

    # ── Порог MAE-фильтра ─────────────────────────────────────────────────────
    # mae_threshold: максимально допустимая предсказанная просадка.
    # default 0.020 = 2.0%. Если модель предсказывает просадку > 2% → пропускаем.
    # Типичный SL пинбара: 2-5%. При threshold=0.020 отсекаем половину убыточных.
    mae_threshold = DecimalParameter(0.010, 0.040, default=0.020, space="buy", optimize=True)

    # ═══════════════════════════════════════════════════════════════════════
    # ТАРГЕТЫ: добавляем MAE/MFE к существующим 5 горизонтам
    # ═══════════════════════════════════════════════════════════════════════

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Вызываем v0 таргеты (ret_4h..ret_20h), добавляем:
          &-mae_4h — минимальный return за первые 4h (максимальная просадка для лонга).
                     Всегда <= 0. Пример: -0.015 = цена упала максимум на 1.5%.
          &-mfe_4h — максимальный return за первые 4h (максимальный рост для шорта).
                     Всегда >= 0. Пример: +0.015 = цена выросла максимум на 1.5%.
        """
        dataframe = super().set_freqai_targets(dataframe, metadata, **kwargs)

        eps = 1e-9
        close = dataframe["close"]

        # shift(-1): начинаем со следующей свечи (не входной свечи)
        # rolling(4).min() = наихудшая точка за следующие 4 часа
        dataframe["&-mae_4h"] = (
            dataframe["low"].shift(-1).rolling(4, min_periods=1).min()
            / (close + eps) - 1
        ).clip(-0.15, 0.05).fillna(0.0)

        # MFE для шортов: максимальный high за первые 4h
        dataframe["&-mfe_4h"] = (
            dataframe["high"].shift(-1).rolling(4, min_periods=1).max()
            / (close + eps) - 1
        ).clip(-0.05, 0.15).fillna(0.0)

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
        # roc_3h: доходность за 3 часа
        roc_3h = (close / (close.shift(3) + 1e-9) - 1).clip(-0.10, 0.10)

        is_bull = dataframe.get("bullish_pin", pd.Series(False, index=dataframe.index))
        is_bear = dataframe.get("bearish_pin", pd.Series(False, index=dataframe.index))

        # +1 = импульс совпадает с паттерном (хорошо: меньше вероятность 0-4h SL)
        # -1 = импульс против паттерна (плохо: цена идёт в сторону SL)
        #  0 = нейтральная свеча (нет паттерна или нулевой импульс)
        aligned = np.where(
            is_bull.values.astype(bool),
            np.sign(roc_3h.values),
            np.where(is_bear.values.astype(bool), -np.sign(roc_3h.values), 0.0),
        )
        dataframe["%-pb_momentum_align"] = aligned.astype(float)

        # ── п.5: структура рынка (HH/HL vs LL/LH) ────────────────────────
        # Сравниваем текущую свечу с предыдущими 4
        roll_high = high.shift(1).rolling(4, min_periods=2).max()
        roll_low  = low.shift(1).rolling(4, min_periods=2).min()

        hh = (high > roll_high).astype(float)   # Higher High
        hl = (low  > roll_low ).astype(float)   # Higher Low
        ll = (low  < roll_low ).astype(float)   # Lower Low
        lh = (high < roll_high).astype(float)   # Lower High

        # +1 = чистый восходящий тренд (HH+HL), -1 = нисходящий, 0 = боковик
        dataframe["%-market_structure_bull"] = (
            (hh + hl - ll - lh) / 2.0
        ).clip(-1.0, 1.0)

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════
    # СИГНАЛЫ ВХОДА: добавляем MAE-фильтр
    # ═══════════════════════════════════════════════════════════════════════

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Вызываем v0 logic (все 5 таргетов > thr + bullish/bearish pin),
        затем добавляем фильтр MAE:
          Лонг:  предсказанный &-mae_4h > -mae_threshold (просадка приемлема)
          Шорт:  предсказанный &-mfe_4h < +mae_threshold (рост приемлем)
        """
        dataframe = super().populate_entry_trend(dataframe, metadata)

        if "&-mae_4h" not in dataframe.columns or "&-mfe_4h" not in dataframe.columns:
            return dataframe

        thr = self.mae_threshold.value

        # Убираем входы где предсказанная просадка слишком велика
        dataframe.loc[
            (dataframe["enter_long"] == 1) & (dataframe["&-mae_4h"] <= -thr),
            "enter_long",
        ] = 0

        dataframe.loc[
            (dataframe["enter_short"] == 1) & (dataframe["&-mfe_4h"] >= thr),
            "enter_short",
        ] = 0

        return dataframe

    def version(self) -> str:
        return "0.3.0"
