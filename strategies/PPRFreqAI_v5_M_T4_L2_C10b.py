"""
PPRFreqAI_v5_M_T4_L2_C10b — Очищенная версия C10 (без мультиколинеарных фич)
=============================================================================
Наследует PPRFreqAI_v5_M_T4_L2_C10 (новые признаки из YouTube research).

Изменения (по результатам анализа FI + корреляционной матрицы, 2026-05-06):

  УДАЛЕНЫ из expand_basic (мультиколинеарность):
    %-vol_spike      — r=0.952 с %-volume_zscore, FI < 0.71% (volume_zscore лучше)
    %-hlc3_vs_close  — r=-0.786 с %-dist_near_close, не в топ-25 FI

  ОСТАВЛЕНЫ новые фичи C10 (FI > 1% во всех таргетах):
    %-dist_near_close  2.24% / 1.72% / 1.38% для ret_12h/16h/20h
    %-garman_klass_vol 1.11% / 1.25% / 1.15%
    %-volume_zscore    2.04% / 1.75% / 1.27%
    %-btc_rel_ret      0.99% / 1.06% / 1.15%

Итог по expand_basic:
  C5 baseline: volume_pct, body_ratio, upper_wick, lower_wick, hlc3_vs_close, vol_spike = 6 фич
  C10b:        volume_pct, body_ratio, upper_wick, lower_wick, dist_near_close,
               garman_klass_vol, volume_zscore = 7 фич
               (удалены hlc3_vs_close + vol_spike, добавлены 3 новых = +1)
  × 3 TF × 2 shift = 42 (было 36 в C5, +6)

Конфиг: config_ppr_t4_l2_c10b_bt.json
  identifier = ppr_t4_l2_c10b_bt1 (НОВЫЙ — не смешивать с C10)

Создано: 2026-05-06
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from pandas import DataFrame

from PPRFreqAI_v5_M_T4_L2_C10 import PPRFreqAI_v5_M_T4_L2_C10

logger = logging.getLogger(__name__)


class PPRFreqAI_v5_M_T4_L2_C10b(PPRFreqAI_v5_M_T4_L2_C10):
    """
    C10 + удалены мультиколинеарные фичи:
      - vol_spike    (r=0.952 с volume_zscore, FI < 0.71%)
      - hlc3_vs_close (r=-0.786 с dist_near_close, FI < 0.71%)

    Переопределяем только expand_basic, standard наследуется от C10.
    """

    # ──────────────────────────────────────────────────────────────────────────
    # EXPAND BASIC: переопределяем полностью (без super() C10)
    # Фичи: volume_pct, body_ratio, upper_wick, lower_wick (из C5 baseline)
    #        + dist_near_close, garman_klass_vol, volume_zscore (из C10)
    # УДАЛЕНЫ: hlc3_vs_close (дублирует dist_near_close), vol_spike (дублирует volume_zscore)
    # ──────────────────────────────────────────────────────────────────────────

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        7 фич × 3 TF × 2 shift = 42 (vs 36 в C5, vs 48 в C10).
        Убраны мультиколинеарные: hlc3_vs_close (r=-0.79 с dist_near_close)
        и vol_spike (r=0.95 с volume_zscore).
        """
        eps = 1e-9

        # ── Из C5 baseline (объём и структура свечи) ──────────────────────────
        dataframe["%-volume_pct"] = (
            dataframe["volume"].pct_change()
        ).clip(-5.0, 5.0).fillna(0.0)

        body = abs(dataframe["close"] - dataframe["open"])
        rng  = dataframe["high"] - dataframe["low"] + eps
        dataframe["%-body_ratio"] = (body / rng).clip(0.0, 1.0)

        dataframe["%-upper_wick_ratio"] = (
            (dataframe["high"] - dataframe[["close", "open"]].max(axis=1))
            / rng
        ).clip(0.0, 1.0)

        dataframe["%-lower_wick_ratio"] = (
            (dataframe[["close", "open"]].min(axis=1) - dataframe["low"])
            / rng
        ).clip(0.0, 1.0)

        # hlc3_vs_close — УДАЛЕНО (r=-0.786 с dist_near_close, FI < 0.71%)
        # vol_spike — УДАЛЕНО (r=0.952 с volume_zscore, FI < 0.71%)

        # ── Новые фичи C10 (превышают порог FI > 1%) ─────────────────────────

        # Моментум закрытия: (close - low) / range → 1 у high, 0 у low
        dataframe["%-dist_near_close"] = (
            (dataframe["close"] - dataframe["low"]) / rng
        ).clip(0.0, 1.0)

        # Волатильность Гармана-Класса (мгновенная, без скользящего среднего)
        log_hl = np.log((dataframe["high"] + eps) / (dataframe["low"] + eps))
        log_co = np.log((dataframe["close"] + eps) / (dataframe["open"] + eps))
        gk_var = 0.5 * log_hl**2 - (2.0 * np.log(2.0) - 1.0) * log_co**2
        dataframe["%-garman_klass_vol"] = np.sqrt(np.maximum(gk_var, 0.0))

        # Z-score объёма: (volume - rolling_24_mean) / rolling_24_std
        vol = dataframe["volume"]
        vol_mean = vol.rolling(24, min_periods=5).mean()
        vol_std  = vol.rolling(24, min_periods=5).std() + eps
        dataframe["%-volume_zscore"] = (
            ((vol - vol_mean) / vol_std).clip(-5.0, 5.0).fillna(0.0)
        )

        return dataframe

    def version(self) -> str:
        return "C10b_PRUNED_1.0"
