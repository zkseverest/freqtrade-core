"""
PPRFreqAI v3 — Multi-Horizon Trajectory (4 точки)
==================================================
Таргеты: 4 rolling-mean return на горизонтах 2h/8h/24h/48h (4f таймфрейм):
  &-ret_2h  = rolling_mean(2)  через 2 свечи  (8h)
  &-ret_8h  = rolling_mean(8)  через 8 свечей (32h)
  &-ret_24h = rolling_mean(12) через 12 свечей (48h)
  &-ret_48h = rolling_mean(24) через 24 свечи  (96h)

Идея: модель понимает ФОРМУ движения после паттерна.
  Если предсказания [+0.3%, +0.8%, +1.2%, +1.5%] → сильный тренд вверх → long.
  Если [-0.1%, -0.3%, -0.1%, +0.2%] → флэт/разворот → не входить.

Вход: все 4 таргета согласованы по направлению (среднее > min_return).
Модель: LightGBMRegressorMultiTarget

Наследует feature engineering от PPRFreqAI_v1.
"""

from __future__ import annotations

import logging

import numpy as np
from pandas import DataFrame

from freqtrade.strategy import DecimalParameter

from PPRFreqAI_v1 import PPRFreqAI_v1

logger = logging.getLogger(__name__)


class PPRFreqAI_v3(PPRFreqAI_v1):
    """PPR + FreqAI: Multi-Horizon траектория (4 rolling-mean таргета)."""

    # Минимальный усреднённый return для входа (0.3% = 0.003)
    min_return = DecimalParameter(0.001, 0.01, default=0.003, decimals=4, space="buy")

    plot_config = {
        "main_plot": {},
        "subplots": {
            "PPR": {
                "ppr_long_mark": {"color": "green", "type": "bar"},
                "ppr_short_mark": {"color": "red", "type": "bar"},
            },
            "ML_short": {
                "&-ret_2h": {"color": "lightblue"},
                "&-ret_8h": {"color": "blue"},
            },
            "ML_long": {
                "&-ret_24h": {"color": "orange"},
                "&-ret_48h": {"color": "red"},
            },
        },
    }

    # ──────────────────────────────────────────────────────────────────────────
    # ТАРГЕТ: Multi-Horizon rolling mean return
    # ──────────────────────────────────────────────────────────────────────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        4 таргета: rolling mean return на разных горизонтах.
        Используем rolling mean для сглаживания шума (официальный шаблон).

        Формула: close.shift(-n).rolling(n).mean() / close - 1
        Смысл: не просто точка +N, а среднее за последние N свечей начиная с +N.
        Если движение пришло и осталось → высокий score. Если развернулось → низкий.
        """
        close = dataframe["close"]
        eps = 1e-9

        # Горизонты в свечах (4h каждая)
        # 2 свечи = 8h: краткосрочный разворот
        dataframe["&-ret_2h"] = (
            close.shift(-2).rolling(2).mean() / (close + eps) - 1
        ).clip(-0.1, 0.1).fillna(0.0)

        # 8 свечей = 32h: среднесрочное движение
        dataframe["&-ret_8h"] = (
            close.shift(-8).rolling(8).mean() / (close + eps) - 1
        ).clip(-0.1, 0.1).fillna(0.0)

        # 12 свечей = 48h: тренд 2 дня
        dataframe["&-ret_24h"] = (
            close.shift(-12).rolling(12).mean() / (close + eps) - 1
        ).clip(-0.15, 0.15).fillna(0.0)

        # 24 свечи = 96h: тренд 4 дня
        dataframe["&-ret_48h"] = (
            close.shift(-24).rolling(24).mean() / (close + eps) - 1
        ).clip(-0.2, 0.2).fillna(0.0)

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ ВХОДА
    # ──────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Вход: PPR паттерн + все 4 таргета согласованы по направлению.
        Long:  все 4 предсказания > min_return (устойчивый рост на всех горизонтах)
        Short: все 4 предсказания < -min_return (устойчивое падение)
        """
        targets = ["&-ret_2h", "&-ret_8h", "&-ret_24h", "&-ret_48h"]
        has_ml = (
            all(t in dataframe.columns for t in targets)
            and "do_predict" in dataframe.columns
        )

        min_ret = float(self.min_return.value)

        if has_ml:
            # Long: все таргеты в плюсе
            all_positive = (
                (dataframe["&-ret_2h"] > min_ret)
                & (dataframe["&-ret_8h"] > min_ret)
                & (dataframe["&-ret_24h"] > min_ret)
                & (dataframe["&-ret_48h"] > min_ret)
            )
            # Short: все таргеты в минусе
            all_negative = (
                (dataframe["&-ret_2h"] < -min_ret)
                & (dataframe["&-ret_8h"] < -min_ret)
                & (dataframe["&-ret_24h"] < -min_ret)
                & (dataframe["&-ret_48h"] < -min_ret)
            )

            dataframe.loc[
                dataframe["ppr_long"]
                & all_positive
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1

            dataframe.loc[
                dataframe["ppr_short"]
                & all_negative
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"], "enter_long"] = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe
