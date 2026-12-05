"""
PPRFreqAI_2H_050526 — PPR стратегия на 2h таймфрейме (C5 baseline → 2h)
=========================================================================
Наследует PPRFreqAI_v5_M_T4_L2_C5 (все признаки и параметры C5 baseline).

Ключевые изменения:
  timeframe = "2h"  (было 1h)

  include_timeframes = ["2h", "8h", "1d"]  (было ["1h","4h","1d"])
  → 2h = base TF, 8h = старший TF (4×2h), 1d = глобальный контекст

  Таргеты (те же ВРЕМЕННЫ́Е горизонты, но в свечах 2h):
    &-ret_12h = close.shift(-6).rolling(6).mean() / close - 1   clip ±10%
    &-ret_16h = close.shift(-8).rolling(8).mean() / close - 1   clip ±12%
    &-ret_20h = close.shift(-10).rolling(10).mean() / close - 1  clip ±15%
    (6 × 2h = 12h, 8 × 2h = 16h, 10 × 2h = 20h)

  label_period_candles = 10  (10 свечей × 2h = 20h = максимальный горизонт)

Что остаётся без изменений:
  - PPR паттерн (C1/C2 условия на 2h свечах — нативно)
  - Все ML признаки (expand_all, expand_basic, standard блоки 1-7)
    → rolling-периоды теперь в 2h свечах (rolling(20) = 40h вместо 20h)
  - SL: prev_low_2h / prev_high_2h (структура 2h паттерна, шире чем 1h)
  - TP: entry ± risk × rr_ratio (2.0)
  - Выход: time_exit 28h, stop_loss -10%
  - Плечо: 10× (из T4_L2)

Конфиг: config_ppr_2h_050526_bt.json
Identifier: ppr_2h_050526_bt1
"""

from __future__ import annotations

import logging

from pandas import DataFrame

from PPRFreqAI_v5_M_T4_L2_C5 import PPRFreqAI_v5_M_T4_L2_C5

logger = logging.getLogger(__name__)


class PPRFreqAI_2H_050526(PPRFreqAI_v5_M_T4_L2_C5):
    """
    C5 baseline на 2h таймфрейме.

    Гипотеза: PPR паттерн на 2h даёт более значимые структурные сигналы,
    а ML признаки на 2h/8h/1d лучше соответствуют этому паттерну.
    SL от 2h prev_low/high — структурный стоп, менее подверженный шуму.
    """

    # ── ТАЙМФРЕЙМ ─────────────────────────────────────────────────────────────
    timeframe = "2h"

    # ═══════════════════════════════════════════════════════════════════════
    # ТАРГЕТЫ: те же временны́е горизонты (12h/16h/20h), но в 2h свечах
    # ═══════════════════════════════════════════════════════════════════════

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        rolling mean return на 6 / 8 / 10 свечей × 2h = 12h / 16h / 20h.

        Формула идентична C5, только shift и rolling в свечах (не часах).
        label_period_candles=10 покрывает максимальный сдвиг (10 × 2h = 20h).
        """
        close = dataframe["close"]
        eps   = 1e-9

        # 6 свечей × 2h = 12h
        dataframe["&-ret_12h"] = (
            close.shift(-6).rolling(6).mean() / (close + eps) - 1
        ).clip(-0.10, 0.10).fillna(0.0)

        # 8 свечей × 2h = 16h
        dataframe["&-ret_16h"] = (
            close.shift(-8).rolling(8).mean() / (close + eps) - 1
        ).clip(-0.12, 0.12).fillna(0.0)

        # 10 свечей × 2h = 20h
        dataframe["&-ret_20h"] = (
            close.shift(-10).rolling(10).mean() / (close + eps) - 1
        ).clip(-0.15, 0.15).fillna(0.0)

        return dataframe

    def version(self) -> str:
        return "2H_050526_1.0"
