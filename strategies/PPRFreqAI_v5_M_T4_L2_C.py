"""
PPRFreqAI_v5_M_T4_L2_C — Чистая версия без lookahead
=====================================================
Наследует PPRFreqAI_v5_M_T4_L2 и исправляет lookahead bias,
подтверждённый анализом BT vs Dry-Run (бот8, 13-29.04.2026).

Что изменено по сравнению с PPRFreqAI_v5_M_T4_L2:
  1. Удалён блок 8 из feature_engineering_standard:
     ручной dp.get_pair_dataframe("4h") + merge_asof.
     Вместо него: FreqAI авторасширяет expand_all/basic на "4h"
     через include_timeframes = ["1h", "4h", "1d"].

  2. Удалён блок 9 из feature_engineering_standard:
     ручной resample("D") + merge_asof.
     Вместо него: FreqAI авторасширяет expand_all/basic на "1d"
     через include_timeframes = ["1h", "4h", "1d"].

  3. informative_pairs() → возвращает [] (FreqAI сам загружает 1d).

Диагностика lookahead (29.04.2026, 11 656 совпавших баров):
  - 1d resample: BT использует close текущего дня (23:59) для всех
    1h-баров дня → look-ahead до 23h. Доминирующий источник:
    &-ret_20h: BT mean=0.00894 vs DR=0.00726, +23% систематически.
  - 4h через dp: merge_asof(direction="backward") в BT даёт свечу,
    закрывшуюся в +4h → несистематический шум (~5-10% вклада).

Конфиг: config_ppr_t4_l2_c_bt.json
  include_timeframes = ["1h", "4h", "1d"]
  identifier = ppr_t4_l2_c_bt1

Создано: 2026-04-29
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from pandas import DataFrame

from PPRFreqAI_v5_M_T4_L2 import PPRFreqAI_v5_M_T4_L2

logger = logging.getLogger(__name__)


class PPRFreqAI_v5_M_T4_L2_C(PPRFreqAI_v5_M_T4_L2):
    """
    PPR T4 x10 — чистая версия без lookahead.

    Вся мультитаймфреймовая feature engineering делегирована FreqAI:
      - include_timeframes = ["1h", "4h", "1d"]
      - expand_all / expand_basic авторасширяются на все 3 ТФ
      - feature_engineering_standard содержит только base-TF специфические фичи

    По сравнению с PPRFreqAI_v5_M_T4_L2:
      - удалены блоки 8 (4h dp) и 9 (1d resample) из feature_engineering_standard
      - informative_pairs() → [] (FreqAI загружает 1d сам)
    """

    # ──────────────────────────────────────────────────────────────────────────
    # ИНФОРМАЦИОННЫЕ ПАРЫ — больше не нужны, FreqAI сам загружает 1d
    # ──────────────────────────────────────────────────────────────────────────

    def informative_pairs(self) -> list:
        """
        FreqAI обрабатывает все ТФ из include_timeframes.
        Дополнительная регистрация dp-пар не нужна.
        """
        return []

    # ──────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING STANDARD — только base-TF фичи (без lookahead)
    # ──────────────────────────────────────────────────────────────────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Feature engineering на базовом ТФ (1h) без ручного мультитаймфреймового слияния.

        Блоки 1–7 (без изменений vs PPRFreqAI_v5):
          1. Временные фичи (день недели, час, выходной)
          2. Структура PPR-паттерна (C1/C2 тело, тени, размер)
          3. Объём и VWAP (20h и 50h rolling)
          4. Ишимоку (9/26/52 на 1h)
          5. Каналы Кельтнера (EMA20 ± 2×ATR)
          6. SuperTrend (period=10, mult=3.0)
          7. Фракталы Вильямса (5-баровые)

        Блоки удалены (источники lookahead):
          8. dp.get_pair_dataframe("4h") → заменён expand_all на "4h"
          9. resample("D") 1d → заменён expand_all на "1d"

        include_timeframes = ["1h", "4h", "1d"] в конфиге обеспечивает
        авторасширение RSI, ADX, EMA, ATR, MFI, pct_change, body_ratio
        на все три ТФ без lookahead через механизм FreqAI.
        """
        if dataframe.empty:
            return dataframe

        import talib.abstract as ta

        # ── 1. ВРЕМЕННЫ́Е ФИЧИ ───────────────────────────────────────────────
        dataframe["%-day_of_week"] = dataframe["date"].dt.dayofweek / 6.0
        dataframe["%-hour_of_day"] = dataframe["date"].dt.hour / 23.0
        dataframe["%-is_weekend"]  = (
            dataframe["date"].dt.dayofweek.isin([5, 6]).astype(float)
        )

        # ── 2. СТРУКТУРА PPR-ПАТТЕРНА (3 свечи) ────────────────────────────
        for shift, prefix in [(1, "c2"), (2, "c1")]:
            h = dataframe["high"].shift(shift)
            l = dataframe["low"].shift(shift)
            o = dataframe["open"].shift(shift)
            c = dataframe["close"].shift(shift)
            r = h - l + 1e-9
            body    = abs(c - o)
            upper_w = h - pd.concat([c, o], axis=1).max(axis=1)
            lower_w = pd.concat([c, o], axis=1).min(axis=1) - l

            dataframe[f"%-ppr_{prefix}_body"]       = (body    / r).clip(0.0, 1.0)
            dataframe[f"%-ppr_{prefix}_upper_wick"] = (upper_w / r).clip(0.0, 1.0)
            dataframe[f"%-ppr_{prefix}_lower_wick"] = (lower_w / r).clip(0.0, 1.0)
            curr_range = dataframe["high"] - dataframe["low"] + 1e-9
            dataframe[f"%-ppr_{prefix}_size_ratio"] = (r / curr_range).clip(0.0, 5.0)

        c2_range = dataframe["high"].shift(2) - dataframe["low"].shift(2) + 1e-9
        c1_range = dataframe["high"].shift(1) - dataframe["low"].shift(1) + 1e-9
        dataframe["%-ppr_c2_vs_c1"] = (c2_range / c1_range).clip(0.0, 5.0)

        # ── 3. ОБЪЁМ И VWAP ─────────────────────────────────────────────────
        typical_price = (
            dataframe["high"] + dataframe["low"] + dataframe["close"]
        ) / 3.0
        tp_vol = typical_price * dataframe["volume"]

        vwap_20 = tp_vol.rolling(20, min_periods=5).sum() / (
            dataframe["volume"].rolling(20, min_periods=5).sum() + 1e-9
        )
        dataframe["%-dist_vwap"] = (
            (dataframe["close"] - vwap_20) / (dataframe["close"] + 1e-9)
        ).clip(-0.2, 0.2)

        vol_ma20 = dataframe["volume"].rolling(20, min_periods=5).mean()  + 1e-9
        vol_ma50 = dataframe["volume"].rolling(50, min_periods=10).mean() + 1e-9
        dataframe["%-vol_spike"]    = (dataframe["volume"] / vol_ma20).clip(0.0, 10.0)
        dataframe["%-vol_ma_ratio"] = (vol_ma20 / vol_ma50).clip(0.0, 5.0)
        dataframe["%-vol_trend"]    = (
            dataframe["volume"].rolling(5, min_periods=2).mean() / vol_ma20
        ).clip(0.0, 5.0)

        # ── 4. ИШИМОКУ (параметры 9/26/52 хорошо работают на 1h) ──────────
        tenkan  = (
            dataframe["high"].rolling(9).max() + dataframe["low"].rolling(9).min()
        ) / 2.0
        kijun   = (
            dataframe["high"].rolling(26).max() + dataframe["low"].rolling(26).min()
        ) / 2.0
        senkou_a = ((tenkan + kijun) / 2.0).shift(26)
        senkou_b = (
            (
                dataframe["high"].rolling(52).max()
                + dataframe["low"].rolling(52).min()
            ) / 2.0
        ).shift(26)

        c = dataframe["close"]
        dataframe["%-ichi_tk_diff"]   = ((tenkan - kijun) / (c + 1e-9)).clip(-0.1, 0.1)
        cloud_top = pd.concat([senkou_a, senkou_b], axis=1).max(axis=1)
        cloud_bot = pd.concat([senkou_a, senkou_b], axis=1).min(axis=1)
        dataframe["%-dist_cloud_top"] = ((c - cloud_top) / (c + 1e-9)).clip(-0.1, 0.1)
        dataframe["%-dist_cloud_bot"] = ((c - cloud_bot) / (c + 1e-9)).clip(-0.1, 0.1)

        # ── 5. КАНАЛЫ КЕЛЬТНЕРА ─────────────────────────────────────────────
        kc_ema   = ta.EMA(dataframe, timeperiod=20)
        kc_atr   = ta.ATR(dataframe, timeperiod=20)
        kc_upper = kc_ema + 2.0 * kc_atr
        kc_lower = kc_ema - 2.0 * kc_atr
        dataframe["%-dist_kc_upper"] = ((c - kc_upper) / (c + 1e-9)).clip(-0.1, 0.1)
        dataframe["%-dist_kc_lower"] = ((c - kc_lower) / (c + 1e-9)).clip(-0.1, 0.1)

        # ── 6. SUPERTREND ────────────────────────────────────────────────────
        st_line, _ = self._supertrend(dataframe, period=10, mult=3.0)
        dataframe["%-dist_supertrend"] = (
            (c - st_line) / (c + 1e-9)
        ).clip(-0.15, 0.15)

        # ── 7. ФРАКТАЛЫ ВИЛЬЯМСА ─────────────────────────────────────────────
        roll5_max = dataframe["high"].rolling(5, min_periods=5).max()
        roll5_min = dataframe["low"].rolling(5,  min_periods=5).min()
        frac_h = (dataframe["high"].shift(2) == roll5_max.shift(2)).astype(float)
        frac_l = (dataframe["low"].shift(2)  == roll5_min.shift(2)).astype(float)
        dataframe["%-fractal_high"] = frac_h
        dataframe["%-fractal_low"]  = frac_l

        last_frac_h = dataframe["high"].where(frac_h == 1).ffill()
        last_frac_l = dataframe["low"].where(frac_l == 1).ffill()
        dataframe["%-dist_frac_high"] = (
            (c - last_frac_h) / (c + 1e-9)
        ).clip(-0.2, 0.2)
        dataframe["%-dist_frac_low"]  = (
            (c - last_frac_l) / (c + 1e-9)
        ).clip(-0.2, 0.2)

        # Блоки 8 (4h dp) и 9 (1d resample) — удалены.
        # FreqAI авторасширяет expand_all/expand_basic на ["1h","4h","1d"]
        # без lookahead через механизм include_timeframes в конфиге.

        return dataframe
