"""
PPRFreqAI_v5_M_T4_L2_C2 — Таргеты сокращены + %-regime
=========================================================
Наследует PPRFreqAI_v5_M_T4_L2_C (чистая без lookahead).

Изменения (Этапы 1.1 и 2.3 плана улучшений, 2026-04-30):

  Этап 1.1 — Сокращение таргетов по результатам диагностики IC:
    Удалены:    &-ret_4h  (IC_signal=0.005 — слабый)
                &-ret_8h  (IC_signal=0.036 — низкий)
    Оставлены:  &-ret_12h (IC_signal=0.069)
                &-ret_16h (IC_signal=0.069)
                &-ret_20h (IC_signal=0.089 — лучший)
    Эффект: снижаем шум в multi-target обучении, фокусируем модель
            на горизонтах с реальным предсказательным сигналом.

  Этап 2.3 — Режим рынка (%-regime):
    ADX(14) + EMA(200) + ATR волатильность -> 4 состояния рынка:
      0 = флэт/боковик (ADX <= 25)
      1 = медвежий тренд (ADX > 25, close < EMA200)
      2 = бычий тренд (ADX > 25, close > EMA200)
      3 = высокая волатильность (ATR > 90-й перцентиль за 500 баров)
    Мотивация: IC нестабилен по месяцам (от -0.24 до +0.17) именно
    из-за отсутствия контекста. Модель применяла bear-паттерны
    в bull-рынке и наоборот.

Конфиг: config_ppr_t4_l2_c2_bt.json
  identifier = ppr_t4_l2_c2_bt1
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from pandas import DataFrame

from PPRFreqAI_v5_M_T4_L2_C import PPRFreqAI_v5_M_T4_L2_C

logger = logging.getLogger(__name__)


class PPRFreqAI_v5_M_T4_L2_C2(PPRFreqAI_v5_M_T4_L2_C):
    """
    PPR x10 — чистая + сокращённые таргеты + режим рынка.

    Изменения vs PPRFreqAI_v5_M_T4_L2_C:
      - set_freqai_targets: 3 таргета (ret_12h, ret_16h, ret_20h)
      - populate_entry_trend: условие по 3 таргетам
      - feature_engineering_standard: добавлен %-regime + dist_ema200 + adx14_norm
    """

    # ──────────────────────────────────────────────────────────────────────────
    # ТАРГЕТЫ: 3 горизонта с лучшим IC (ret_12h, ret_16h, ret_20h)
    # ──────────────────────────────────────────────────────────────────────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        3 таргета rolling mean return — горизонты с IC_signal > 0.05.
        Удалены ret_4h (IC=0.005) и ret_8h (IC=0.036) как шумовые.
        """
        close = dataframe["close"]
        eps   = 1e-9

        dataframe["&-ret_12h"] = (
            close.shift(-12).rolling(12).mean() / (close + eps) - 1
        ).clip(-0.10, 0.10).fillna(0.0)

        dataframe["&-ret_16h"] = (
            close.shift(-16).rolling(16).mean() / (close + eps) - 1
        ).clip(-0.12, 0.12).fillna(0.0)

        dataframe["&-ret_20h"] = (
            close.shift(-20).rolling(20).mean() / (close + eps) - 1
        ).clip(-0.15, 0.15).fillna(0.0)

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ ВХОДА: условие по 3 таргетам
    # ──────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Long:  PPR long + все 3 таргета > min_return + do_predict == 1
        Short: PPR short + все 3 таргета < -min_return + do_predict == 1
        """
        targets = ["&-ret_12h", "&-ret_16h", "&-ret_20h"]
        has_ml = (
            all(t in dataframe.columns for t in targets)
            and "do_predict" in dataframe.columns
        )
        thr = float(self.min_return.value)

        if has_ml:
            all_long = (
                (dataframe["&-ret_12h"] > thr)
                & (dataframe["&-ret_16h"] > thr)
                & (dataframe["&-ret_20h"] > thr)
            )
            all_short = (
                (dataframe["&-ret_12h"] < -thr)
                & (dataframe["&-ret_16h"] < -thr)
                & (dataframe["&-ret_20h"] < -thr)
            )
            dataframe.loc[
                dataframe["ppr_long"] & all_long & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short"] & all_short & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING STANDARD: наследуем блоки 1-7 + добавляем %-regime
    # ──────────────────────────────────────────────────────────────────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Вызывает родительский метод (блоки 1-7), затем добавляет блок 8: %-regime.
        """
        if dataframe.empty:
            return dataframe

        # Блоки 1-7 из PPRFreqAI_v5_M_T4_L2_C (Ишимоку, SuperTrend, VWAP, фракталы и т.д.)
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)

        # ── 8. РЕЖИМ РЫНКА ────────────────────────────────────────────────────
        # 0=флэт, 1=bear trend, 2=bull trend, 3=high volatility
        # LightGBM обрабатывает как ordinal — one-hot не нужен.
        import talib.abstract as ta

        adx14   = ta.ADX(dataframe, timeperiod=14)
        ema200  = ta.EMA(dataframe["close"], timeperiod=200)
        atr14   = ta.ATR(dataframe, timeperiod=14)
        atr_pct = (atr14 / (dataframe["close"] + 1e-9)).clip(0.0, 0.5)
        # 90-й перцентиль ATR за последние 500 свечей
        atr_p90 = atr_pct.rolling(500, min_periods=100).quantile(0.9)

        c = dataframe["close"]
        regime = pd.Series(0.0, index=dataframe.index)
        regime[(adx14 > 25) & (c > ema200)] = 2.0   # bull trend
        regime[(adx14 > 25) & (c < ema200)] = 1.0   # bear trend
        regime[atr_pct > atr_p90]           = 3.0   # high volatility (override)

        dataframe["%-regime"] = regime

        # Непрерывные производные от режима
        dataframe["%-dist_ema200"] = (
            (c - ema200) / (c + 1e-9)
        ).clip(-0.3, 0.3)

        dataframe["%-adx14_norm"] = (adx14 / 100.0).clip(0.0, 1.0)

        return dataframe
