"""
PPRFreqAI v4 — Risk-Normalized Score (один регрессор)
=====================================================
Таргет: &-rr_score
  Нормированный на риск доход за N свечей:
    rr_score = return_N / risk_pivot
  где:
    return_N   = close[+N] / close - 1 (сдвиг на N свечей вперёд)
    risk_pivot = (prev_high - prev_low) / close (динамический риск из PPR)

Интерпретация:
  ≈ +2.0 → достигнут TP (RR=2)
  ≈  0.0 → флэт
  ≈ -1.0 → выбит SL
  < -2.0 → сильное движение против нас

Вход: pred > min_rr (например 0.8 → ожидаем хотя бы 0.8R прибыли)
Модель: LightGBMRegressor (одиночный)

Преимущество над rolling mean: нормирован на КОНКРЕТНЫЙ риск данного паттерна.
Паттерн с узкой pivot-свечой (малый риск) и тот же return → высокий score.

Наследует feature engineering от PPRFreqAI_v1.
"""

from __future__ import annotations

import logging

import numpy as np
from pandas import DataFrame

from freqtrade.strategy import DecimalParameter

from PPRFreqAI_v1 import PPRFreqAI_v1

logger = logging.getLogger(__name__)


class PPRFreqAI_v4(PPRFreqAI_v1):
    """PPR + FreqAI: Risk-Normalized Score (return / pivot_risk)."""

    # Минимальный ожидаемый RR для входа (0.8 = хотя бы 0.8R прибыли)
    min_rr = DecimalParameter(0.5, 2.0, default=0.8, decimals=1, space="buy")

    plot_config = {
        "main_plot": {},
        "subplots": {
            "PPR": {
                "ppr_long_mark": {"color": "green", "type": "bar"},
                "ppr_short_mark": {"color": "red", "type": "bar"},
            },
            "ML": {
                "&-rr_score": {"color": "teal"},
                "do_predict": {"color": "brown"},
            },
        },
    }

    # ──────────────────────────────────────────────────────────────────────────
    # ТАРГЕТ: Risk-Normalized Score
    # ──────────────────────────────────────────────────────────────────────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        rr_score = return_N / risk_pivot.

        risk_pivot = (prev_high - prev_low) / close — нормированный риск PPR.
        return_N = rolling mean return за N свечей от текущей позиции.
        Клиппинг [-3.0, +3.0]: больше 3R или убыток больше 3R — экстремальные случаи.
        """
        n = self.freqai_info["feature_parameters"]["label_period_candles"]
        close = dataframe["close"]
        eps = 1e-9

        # Риск текущего PPR паттерна (нормирован на close)
        pivot_range = (
            dataframe["high"].shift(1) - dataframe["low"].shift(1)
        )
        risk_pct = pivot_range / (close + eps)
        # Защита от нулевого знаменателя
        risk_pct = risk_pct.clip(lower=0.001)

        # Rolling mean return за N свечей (официальный шаблон FreqAI)
        return_N = close.shift(-n).rolling(n).mean() / (close + eps) - 1

        # Нормируем на риск
        rr_score = return_N / risk_pct
        rr_score = rr_score.clip(-3.0, 3.0).fillna(0.0)

        dataframe["&-rr_score"] = rr_score.astype(np.float32)
        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ ВХОДА
    # ──────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Вход: PPR паттерн + ожидаемый RR > min_rr.
          Long:  &-rr_score > min_rr (движение вверх на N×RR)
          Short: &-rr_score < -min_rr (движение вниз на N×RR)
        """
        has_ml = (
            "&-rr_score" in dataframe.columns
            and "do_predict" in dataframe.columns
        )
        min_rr = float(self.min_rr.value)

        if has_ml:
            dataframe.loc[
                dataframe["ppr_long"]
                & (dataframe["&-rr_score"] > min_rr)
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1

            dataframe.loc[
                dataframe["ppr_short"]
                & (dataframe["&-rr_score"] < -min_rr)
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"], "enter_long"] = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe
