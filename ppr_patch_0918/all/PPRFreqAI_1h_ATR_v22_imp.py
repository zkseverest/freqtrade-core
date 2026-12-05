"""
PPRFreqAI_1h_ATR_v22_imp — lean-19 + 6 импульсных фич (короткий список группы impulse)
======================================================================================

Наследование: v22_imp → v21_lean → v18_fi → ... → v9.

Цель: проверить, поднимут ли короткогоризонтные (1-5 баров) импульсные фичи IC выше
потолка lean-19 (0.1583). PPR = импульс+разворот на 1-3 свечах; существующий фичсет весь
средне/длиннопериодный (≥6-7) → импульс на свече входа не виден. Это честная переоценка
находки v19 (`indicator_periods=[1,5]` был лучшим в свипе, но списан по шумному Calmar).

Короткий список (по 1 из каждого измерения группы impulse, разнотипные, past-only):
  mom_atr_3       — 3-бар направленный импульс, ATR-норм (сравнимо между парами)
  accel_3         — ускорение (2-я производная): импульс разгоняется/истощается
  rsi_5           — быстрое истощение осциллятора (канонический ipc15)
  atr_spike_5_20  — расширение волатильности = сигнатура импульса
  vol_spike_3     — всплеск объёма (подтверждение реального импульса)
  dir_streak      — длина серии однонаправленных баров (толкающая нога PPR)

Lookahead: всё past-only (ATR/RSI/rolling/shift на закрытом баре t). Добавляем ПОСЛЕ
whitelist-дропа v18_fi (как ppx) — переживают без правки feature_keep. own-pair (без _gen_).
"""
from __future__ import annotations

import numpy as np
import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_1h_ATR_v21_lean import PPRFreqAI_1h_ATR_v21_lean


class PPRFreqAI_1h_ATR_v22_imp(PPRFreqAI_1h_ATR_v21_lean):
    """lean-19 + 6 импульсных фич (короткий список)."""

    def _add_impulse_features(self, dataframe: DataFrame) -> None:
        c = dataframe["close"]
        o = dataframe["open"]
        eps = 1e-9

        atr14 = ta.ATR(dataframe, timeperiod=14)
        atr5 = ta.ATR(dataframe, timeperiod=5)
        atr20 = ta.ATR(dataframe, timeperiod=20)

        # PRICE: 3-бар направленный импульс, ATR-норм
        dataframe["%-mom_atr_3"] = ((c - c.shift(3)) / (atr14 + eps)).clip(-10, 10)
        # ACCEL: 2-я производная (разгон/истощение)
        dataframe["%-accel_3"] = (c.pct_change(3) - c.pct_change(3).shift(3)).clip(-0.3, 0.3)
        # OSC: быстрый RSI (истощение)
        dataframe["%-rsi_5"] = ta.RSI(dataframe, timeperiod=5) / 100.0
        # VOL: расширение волатильности
        dataframe["%-atr_spike_5_20"] = (atr5 / (atr20 + eps)).clip(0, 5)
        # VOLUME: всплеск объёма
        dataframe["%-vol_spike_3"] = (
            dataframe["volume"] / (dataframe["volume"].rolling(3).mean() + eps)
        ).clip(0, 10)
        # CANDLE: длина серии однонаправленных закрытий (толкающая нога)
        dir_ = np.sign(c - o)
        streak = dir_ * (dir_.groupby((dir_ != dir_.shift()).cumsum()).cumcount() + 1)
        dataframe["%-dir_streak"] = streak.clip(-8, 8)

        for col in ("%-mom_atr_3", "%-accel_3", "%-rsi_5", "%-atr_spike_5_20",
                    "%-vol_spike_3", "%-dir_streak"):
            dataframe[col] = dataframe[col].replace([np.inf, -np.inf], np.nan)

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)
        if dataframe.empty:
            return dataframe
        self._add_impulse_features(dataframe)
        return dataframe
