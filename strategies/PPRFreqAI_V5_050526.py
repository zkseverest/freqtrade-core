"""
PPRFreqAI_V5_050526 — Новые таргеты + дневной/недельный диапазон вместо фракталов
====================================================================================
Наследует PPRFreqAI_v5_M_T4_L2_C5 (pruned features, P4 hparams baseline).

Изменения vs baseline (C5):

  1. ТАРГЕТЫ — 3 горизонта rolling mean return:
       &-ret_8h  = close.shift(-8).rolling(8).mean() / close - 1   clip ±5%
       &-ret_16h = close.shift(-16).rolling(16).mean() / close - 1  clip ±10%
       &-ret_24h = close.shift(-24).rolling(24).mean() / close - 1  clip ±15%

     Было (C2): ret_12h (IC=0.069), ret_16h (IC=0.069), ret_20h (IC=0.089)
     Стало: ret_8h (ближний), ret_16h (средний), ret_24h (дальний)

  2. ЗАМЕНА ФРАКТАЛОВ ВИЛЬЯМСА на ДНЕВНОЙ / НЕДЕЛЬНЫЙ ДИАПАЗОН:
       Было: %-fractal_high, %-fractal_low, %-dist_frac_high, %-dist_frac_low
       Стало:
         %-dist_day_high  = (max(high за 24h) - close) / close   clip ±15%
         %-dist_day_low   = (close - min(low за 24h))  / close   clip ±15%
         %-dist_week_high = (max(high за 168h) - close) / close  clip ±30%
         %-dist_week_low  = (close - min(low за 168h)) / close   clip ±30%
       Shift(1) везде — нет lookahead.

  3. ВХОД: условие по 3 новым таргетам (ret_8h / ret_16h / ret_24h).

Конфиг: config_ppr_v5_050526_bt.json
Identifier: ppr_v5_050526_bt1 (полное переобучение)
label_period_candles: 24
"""

from __future__ import annotations

import logging

from pandas import DataFrame

from PPRFreqAI_v5_M_T4_L2_C5 import PPRFreqAI_v5_M_T4_L2_C5

logger = logging.getLogger(__name__)


class PPRFreqAI_V5_050526(PPRFreqAI_v5_M_T4_L2_C5):
    """
    PPR C5 + таргеты 8h/16h/24h + дневной/недельный диапазон вместо фракталов.
    """

    # ═══════════════════════════════════════════════════════════════════════
    # ТАРГЕТЫ: 8h / 16h / 24h
    # ═══════════════════════════════════════════════════════════════════════

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        rolling mean return: среднее следующих N баров / текущий close - 1.
        Устойчивее к одиночным пикам чем простой shift(-N).
        """
        close = dataframe["close"]
        eps   = 1e-9

        dataframe["&-ret_8h"] = (
            close.shift(-8).rolling(8).mean() / (close + eps) - 1
        ).clip(-0.05, 0.05).fillna(0.0)

        dataframe["&-ret_16h"] = (
            close.shift(-16).rolling(16).mean() / (close + eps) - 1
        ).clip(-0.10, 0.10).fillna(0.0)

        dataframe["&-ret_24h"] = (
            close.shift(-24).rolling(24).mean() / (close + eps) - 1
        ).clip(-0.15, 0.15).fillna(0.0)

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════
    # FEATURE ENGINEERING: замена фракталов на день/неделя диапазон
    # ═══════════════════════════════════════════════════════════════════════

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        super() → все блоки C5→C3→C2→C (включая фракталы).
        Затем удаляем 4 фрактальные фичи, добавляем 4 диапазонные.
        """
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)
        if dataframe.empty:
            return dataframe

        close = dataframe["close"]
        high  = dataframe["high"]
        low   = dataframe["low"]

        # ── Дневной диапазон (последние 24 × 1h закрытых свечи) ──────────
        day_high = high.shift(1).rolling(24, min_periods=12).max()
        day_low  = low.shift(1).rolling(24,  min_periods=12).min()

        dataframe["%-dist_day_high"] = (
            (day_high - close) / (close + 1e-9)
        ).clip(-0.15, 0.15)

        dataframe["%-dist_day_low"] = (
            (close - day_low) / (close + 1e-9)
        ).clip(-0.15, 0.15)

        # ── Недельный диапазон (последние 168 × 1h закрытых свечи) ──────
        week_high = high.shift(1).rolling(168, min_periods=72).max()
        week_low  = low.shift(1).rolling(168,  min_periods=72).min()

        dataframe["%-dist_week_high"] = (
            (week_high - close) / (close + 1e-9)
        ).clip(-0.30, 0.30)

        dataframe["%-dist_week_low"] = (
            (close - week_low) / (close + 1e-9)
        ).clip(-0.30, 0.30)

        # ── Удаляем фракталы ──────────────────────────────────────────────
        dataframe.drop(
            columns=["%-fractal_high", "%-fractal_low",
                     "%-dist_frac_high", "%-dist_frac_low"],
            inplace=True,
            errors="ignore",
        )

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════
    # ENTRY: условие по новым таргетам
    # ═══════════════════════════════════════════════════════════════════════

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Long:  PPR long + ВСЕ 3 таргета > min_return + do_predict==1
        Short: PPR short + ВСЕ 3 таргета < -min_return + do_predict==1
        """
        targets = ["&-ret_8h", "&-ret_16h", "&-ret_24h"]
        has_ml = (
            all(t in dataframe.columns for t in targets)
            and "do_predict" in dataframe.columns
        )
        thr = float(self.min_return.value)

        if has_ml:
            all_long = (
                (dataframe["&-ret_8h"]  > thr)
                & (dataframe["&-ret_16h"] > thr)
                & (dataframe["&-ret_24h"] > thr)
            )
            all_short = (
                (dataframe["&-ret_8h"]  < -thr)
                & (dataframe["&-ret_16h"] < -thr)
                & (dataframe["&-ret_24h"] < -thr)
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

    def version(self) -> str:
        return "V5_050526"
