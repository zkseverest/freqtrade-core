"""
PinBarFreqAI v0_2 — v0_1 + новые признаки (Группы D/E/F/G)
=============================================================

Добавлено относительно v0_1:
- Группа D: Шум vs размер пинбара (noise_ratio, pb_risk_vs_atr, sl_zone_touches)
- Группа E: Импульс в момент входа (close_position_10, roc_3, prev_confirms)
- Группа F: Качество отскока (tail_penetration, pb_vol_vs_prev, close_vs_hl2)
- Группа G: Контекст суперттренда (st_aligned, dist_st_atr)

Цель: дать модели признаки для предсказания MAE — «пойдёт ли цена
сразу в нужную сторону или будет шум и SL будет задет».

Всё остальное (паттерн, двухфазный выход, flash crash guard) — от v0_1.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from pandas import DataFrame

from PinBarFreqAI_v0_1 import PinBarFreqAI_v0_1

logger = logging.getLogger(__name__)


class PinBarFreqAI_v0_2(PinBarFreqAI_v0_1):
    """
    PinBarFreqAI v0_2: v0_1 + группы D/E/F/G признаков.

    Новые признаки нацелены на предсказание «пойдёт ли цена сразу
    в нужную сторону» (MAE winners=0.38% vs losers=1.33%).
    """

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """Вызываем v0_1 (→ v0 → PPRFreqAI_v5_M) и добавляем группы D/E/F/G."""
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)
        if dataframe.empty:
            return dataframe

        close = dataframe["close"]
        high  = dataframe["high"]
        low   = dataframe["low"]
        opn   = dataframe["open"]
        vol   = dataframe["volume"]

        candle_range = high - low + 1e-9
        body         = abs(close - opn)
        upper_wick   = high - dataframe[["close", "open"]].max(axis=1)
        lower_wick   = dataframe[["close", "open"]].min(axis=1) - low

        # ATR ручной (через rolling)
        atr_3  = candle_range.rolling(3, min_periods=1).mean()
        atr_14 = candle_range.rolling(14, min_periods=5).mean()
        atr_20 = candle_range.rolling(20, min_periods=10).mean()

        # ── ГРУППА D: Шум vs размер пинбара ─────────────────────────────────
        # D1. Краткосрочный шум / средний шум (ATR3/ATR14)
        #     > 1 → рынок шумнее обычного → SL под угрозой
        dataframe["%-noise_ratio"] = (atr_3 / (atr_14 + 1e-9)).clip(0.0, 5.0)

        # D2. Размер тени пинбара в единицах ATR
        #     Для bullish pin: lower_wick / ATR14, для bearish: upper_wick / ATR14
        #     < 0.5 → SL слишком близко для текущей волатильности
        signal_wick = np.where(
            lower_wick > upper_wick, lower_wick, upper_wick
        )
        dataframe["%-pb_risk_vs_atr"] = (signal_wick / (atr_14 + 1e-9)).clip(0.0, 5.0)

        # D3. Сколько из 5 предыдущих свечей пробивали зону SL пинбара?
        #     Для bullish: сколько свечей имели low < текущий low (зона SL)
        #     Для bearish: сколько свечей имели high > текущий high (зона SL)
        sl_zone_low = sum(
            (low.shift(i) < low).astype(float) for i in range(1, 6)
        ) / 5.0
        sl_zone_high = sum(
            (high.shift(i) > high).astype(float) for i in range(1, 6)
        ) / 5.0
        # Берём максимум: для bullish pin важна зона вниз, для bearish — вверх
        dataframe["%-sl_zone_touches"] = np.maximum(sl_zone_low, sl_zone_high).clip(0.0, 1.0)

        # ── ГРУППА E: Импульс в момент входа ────────────────────────────────
        # E1. Позиция close в диапазоне последних 10 свечей
        #     0 = close на дне → bullish pin у поддержки (хорошо)
        #     1 = close на вершине → bearish pin у сопротивления (хорошо)
        high_10 = high.rolling(10, min_periods=3).max()
        low_10  = low.rolling(10, min_periods=3).min()
        dataframe["%-close_position_10"] = (
            (close - low_10) / (high_10 - low_10 + 1e-9)
        ).clip(0.0, 1.0)

        # E2. ROC 3h — краткосрочный импульс
        dataframe["%-roc_3h"] = (
            close / (close.shift(3) + 1e-9) - 1
        ).clip(-0.10, 0.10)

        # E3. Предыдущая свеча — противоположного цвета (разворотная структура)?
        prev_bull = (close.shift(1) > opn.shift(1)).astype(float)
        prev_bear = (close.shift(1) < opn.shift(1)).astype(float)
        # Для bullish pin: prev_bear → разворот; для bearish pin: prev_bull → разворот
        # Без знания направления пина → даём оба сигнала
        dataframe["%-prev_was_bearish"] = prev_bear
        dataframe["%-prev_was_bullish"] = prev_bull

        # ── ГРУППА F: Качество отскока ──────────────────────────────────────
        # F1. Проникновение тени за диапазон предыдущих 3 свечей
        #     Для bullish: (min_low_3 − pin_low) / ATR14 → положительное = ложный пробой
        min_low_3  = low.shift(1).rolling(3, min_periods=1).min()
        max_high_3 = high.shift(1).rolling(3, min_periods=1).max()
        tail_pen_bull = (min_low_3 - low) / (atr_14 + 1e-9)
        tail_pen_bear = (high - max_high_3) / (atr_14 + 1e-9)
        dataframe["%-tail_penetration"] = np.maximum(
            tail_pen_bull, tail_pen_bear
        ).clip(-2.0, 5.0)

        # F2. Объём пинбара относительно предыдущей свечи
        dataframe["%-pb_vol_vs_prev"] = (
            vol / (vol.shift(1) + 1e-9)
        ).clip(0.0, 10.0)

        # F3. Позиция close относительно hl2 свечи
        #     > 0 = close выше середины → сильный бычий отскок
        #     < 0 = close ниже середины → сильный медвежий отскок
        hl2 = (high + low) / 2
        dataframe["%-close_vs_hl2"] = (
            (close - hl2) / (candle_range + 1e-9)
        ).clip(-1.0, 1.0)

        # ── ГРУППА G: Контекст суперттренда при входе ────────────────────────
        if "supertrend_dir" in dataframe.columns and "supertrend" in dataframe.columns:
            st_dir = dataframe["supertrend_dir"]
            st_val = dataframe["supertrend"]

            # G1. ST совпадает с бычьим пинбаром? (1 = попутный тренд)
            #     bullish_pin + ST_dir=1 → попутный
            #     bearish_pin + ST_dir=-1 → попутный
            is_bull = dataframe.get("bullish_pin", pd.Series(False, index=dataframe.index))
            is_bear = dataframe.get("bearish_pin", pd.Series(False, index=dataframe.index))
            aligned = np.where(
                is_bull, (st_dir == 1).astype(float),
                np.where(is_bear, (st_dir == -1).astype(float), 0.5)
            )
            dataframe["%-st_aligned"] = aligned.astype(float)

            # G2. Расстояние до Supertrend в единицах ATR
            dataframe["%-dist_st_atr"] = (
                (close - st_val) / (atr_14 + 1e-9)
            ).clip(-5.0, 5.0)
        else:
            # Если ST ещё не рассчитан (фаза training)
            dataframe["%-st_aligned"]  = 0.5
            dataframe["%-dist_st_atr"] = 0.0

        return dataframe

    def version(self) -> str:
        return "0.2.0"
