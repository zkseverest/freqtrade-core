"""
PPRFreqAI_v5_M_T4_L2_C11 — EMA-иерархия + Order Flow + sin/cos время
=====================================================================
Наследует PPRFreqAI_v5_M_T4_L2_C10 (~142 фичи для ETH/DOGE, 140 для BTC).

Изменения (2026-05-06):

  А. expand_basic (+2 фичи × 3 TF × 2 shift = +12):
     %-order_flow_z    — (close-open)/range × volume, z-score 24 баров
                         "агрессивность направленной торговли на свече"
     %-order_flow_cum6 — rolling sum(order_flow_z, 6) = "давление за 6h"

  Б. standard блок 11 — синусоидальное кодирование времени (+4):
     %-hour_sin, %-hour_cos — непрерывное кодирование часа (нет разрыва 23→0)
     %-dow_sin, %-dow_cos   — непрерывное кодирование дня недели (нет разрыва Вс→Пн)
     (hour_of_day и day_of_week из C остаются — линейные и тригонометрические
      дополняют друг друга, а не дублируют)

  В. standard блок 12 — EMA-иерархия (+3):
     %-dist_ema50  — (close - EMA50) / close — среднесрочный тренд
     %-dist_ema100 — (close - EMA100) / close — долгосрочный тренд
     %-slope_ema50 — (EMA50 - EMA50.shift(5)) / close — наклон тренда (momentum)
     (dist_ema200 из C2 остаётся — даёт 3-уровневую иерархию: 50/100/200)

Итого новых фичей vs C10:
  expand_basic: +12 (order_flow_z × 6, order_flow_cum6 × 6)
  standard:     +7 (sin/cos × 4, EMA-иерархия × 3)
  Ожидаемо: ~142 → ~161 для ETH/DOGE, ~140 → ~159 для BTC

Конфиг: config_ppr_t4_l2_c11_31p_bt.json
  identifier = ppr_t4_l2_c11_31p_bt1
  pair_whitelist = все 31 пара

Создано: 2026-05-06
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from pandas import DataFrame

from PPRFreqAI_v5_M_T4_L2_C10 import PPRFreqAI_v5_M_T4_L2_C10

logger = logging.getLogger(__name__)


class PPRFreqAI_v5_M_T4_L2_C11(PPRFreqAI_v5_M_T4_L2_C10):
    """
    C10 + Order Flow + синусоидальное время + EMA-иерархия.
    """

    # ──────────────────────────────────────────────────────────────────────────
    # EXPAND BASIC: C10 фичи + order flow (2 новых признака)
    # ──────────────────────────────────────────────────────────────────────────

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Сначала вызываем C10.expand_basic (8 фич),
        затем добавляем 2 новых order flow фичи.
        FreqAI расширит каждую на 3 TF × 2 shift = 6 фич на признак.
        """
        dataframe = super().feature_engineering_expand_basic(
            dataframe, metadata, **kwargs
        )

        eps = 1e-9

        # ── ORDER FLOW PROXY ───────────────────────────────────────────────
        # Агрессивность направленной торговли на свече.
        # (close - open) / range — знаковое тело нормализованное на диапазон.
        # × volume — взвешиваем по обороту.
        # Отличие от OBV: нормализация на range убирает искажение от
        # "накопленного" характера OBV. Это per-bar мгновенный сигнал.
        #
        # Сценарии:
        # +высокий = агрессивные покупатели поглощают продавцов
        # −высокий = агрессивные продавцы
        # ≈ 0 при высоком volume = поглощение лимиткой (крупный игрок)

        body_signed = dataframe["close"] - dataframe["open"]
        rng = dataframe["high"] - dataframe["low"] + eps
        raw_of = (body_signed / rng) * dataframe["volume"]

        # Z-score за 24 бара: масштаб одинаков для BTC и DOGE
        of_mean = raw_of.rolling(24, min_periods=5).mean()
        of_std  = raw_of.rolling(24, min_periods=5).std() + eps
        dataframe["%-order_flow_z"] = (
            ((raw_of - of_mean) / of_std).clip(-5.0, 5.0).fillna(0.0)
        )

        # Накопленный за 6 баров: "давление за 6h"
        # Устойчивый положительный order_flow → планомерное поглощение продаж
        dataframe["%-order_flow_cum6"] = (
            dataframe["%-order_flow_z"]
            .rolling(6, min_periods=2)
            .sum()
            .clip(-15.0, 15.0)
            .fillna(0.0)
        )

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING STANDARD: блоки 1-10 от C10, + блоки 11 и 12
    # ──────────────────────────────────────────────────────────────────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Вызывает C10.feature_engineering_standard (блоки 1-10),
        затем добавляет:
          Блок 11 — синусоидальное кодирование времени
          Блок 12 — EMA-иерархия 50/100
        """
        if dataframe.empty:
            return dataframe

        dataframe = super().feature_engineering_standard(
            dataframe, metadata, **kwargs
        )

        # ── 11. СИНУСОИДАЛЬНОЕ КОДИРОВАНИЕ ВРЕМЕНИ ─────────────────────────
        # Проблема линейного кодирования (час/23): 23:00 → 1.0, 00:00 → 0.0.
        # Модель не знает что они соседние — виден "разрыв" 1→0 ночью.
        # Sin/Cos кодирование непрерывно: час 23 и час 0 находятся рядом
        # на тригонометрическом круге.
        #
        # hour_of_day и day_of_week из блока 1 (C.py) ОСТАЮТСЯ —
        # линейные и тригонометрические фичи дополняют друг друга.
        dates = pd.to_datetime(dataframe["date"])

        hour = dates.dt.hour
        dataframe["%-hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        dataframe["%-hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

        dow = dates.dt.dayofweek  # 0=пн, 6=вс
        dataframe["%-dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        dataframe["%-dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

        # ── 12. EMA-ИЕРАРХИЯ 50 / 100 ──────────────────────────────────────
        # dist_ema200 (блок 8, C2) = позиция в макроцикле.
        # dist_ema50/100 добавляют среднесрочный контекст — "золотые кресты"
        # и структуру тренда модель выучит через их комбинацию.
        # slope_ema50 = наклон тренда = momentum EMA (не цены).
        c = dataframe["close"]

        ema50  = c.ewm(span=50,  adjust=False).mean()
        ema100 = c.ewm(span=100, adjust=False).mean()

        dataframe["%-dist_ema50"]  = (
            (c - ema50)  / (c + 1e-9)
        ).clip(-0.3, 0.3)

        dataframe["%-dist_ema100"] = (
            (c - ema100) / (c + 1e-9)
        ).clip(-0.3, 0.3)

        # Наклон EMA50 за 5 баров (скорость изменения тренда)
        dataframe["%-slope_ema50"] = (
            (ema50 - ema50.shift(5)) / (c + 1e-9)
        ).clip(-0.05, 0.05).fillna(0.0)

        return dataframe

    def version(self) -> str:
        return "C11_ORDERFLOW_EMA_SINCOS_1.0"
