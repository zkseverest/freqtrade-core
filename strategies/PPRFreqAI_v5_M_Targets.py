"""
PPRFreqAI v5_M — варианты с разными наборами таргетов
======================================================

T2: 4h + 12h + 24h          (без 48h)
T3: 4h + 8h  + 12h + 16h    (короткие горизонты)
T4: 4h + 8h  + 12h + 16h + 20h (5 таргетов, короткие+средние)

Все варианты наследуют PPRFreqAI_v5_M:
  - вход по close(C2)
  - таймаут 4h
  - хард-экзит max_trade_hours (параметр hyperopt)
  - SL/TP структурный

Меняются только:
  - set_freqai_targets()
  - populate_entry_trend()
"""

from __future__ import annotations

import logging
from typing import Optional
from datetime import datetime

import numpy as np
from pandas import DataFrame

from PPRFreqAI_v5_M import PPRFreqAI_v5_M

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# T2: 4h + 12h + 24h  (без 48h)
# ═══════════════════════════════════════════════════════════════════

class PPRFreqAI_v5_M_T2(PPRFreqAI_v5_M):
    """Таргеты: ret_4h + ret_12h + ret_24h (убираем 48h)."""

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        close = dataframe["close"]
        eps   = 1e-9

        dataframe["&-ret_4h"] = (
            close.shift(-4).rolling(4).mean() / (close + eps) - 1
        ).clip(-0.08, 0.08).fillna(0.0)

        dataframe["&-ret_12h"] = (
            close.shift(-12).rolling(12).mean() / (close + eps) - 1
        ).clip(-0.10, 0.10).fillna(0.0)

        dataframe["&-ret_24h"] = (
            close.shift(-24).rolling(24).mean() / (close + eps) - 1
        ).clip(-0.15, 0.15).fillna(0.0)

        return dataframe

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        targets = ["&-ret_4h", "&-ret_12h", "&-ret_24h"]
        has_ml = (
            all(t in dataframe.columns for t in targets)
            and "do_predict" in dataframe.columns
        )
        thr = float(self.min_return.value)

        if has_ml:
            all_long  = (
                (dataframe["&-ret_4h"]  > thr)
                & (dataframe["&-ret_12h"] > thr)
                & (dataframe["&-ret_24h"] > thr)
            )
            all_short = (
                (dataframe["&-ret_4h"]  < -thr)
                & (dataframe["&-ret_12h"] < -thr)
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


# ═══════════════════════════════════════════════════════════════════
# T3: 4h + 8h + 12h + 16h  (только короткие горизонты)
# ═══════════════════════════════════════════════════════════════════

class PPRFreqAI_v5_M_T3(PPRFreqAI_v5_M):
    """Таргеты: ret_4h + ret_8h + ret_12h + ret_16h (короткие горизонты)."""

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        close = dataframe["close"]
        eps   = 1e-9

        dataframe["&-ret_4h"] = (
            close.shift(-4).rolling(4).mean() / (close + eps) - 1
        ).clip(-0.08, 0.08).fillna(0.0)

        dataframe["&-ret_8h"] = (
            close.shift(-8).rolling(8).mean() / (close + eps) - 1
        ).clip(-0.08, 0.08).fillna(0.0)

        dataframe["&-ret_12h"] = (
            close.shift(-12).rolling(12).mean() / (close + eps) - 1
        ).clip(-0.10, 0.10).fillna(0.0)

        dataframe["&-ret_16h"] = (
            close.shift(-16).rolling(16).mean() / (close + eps) - 1
        ).clip(-0.12, 0.12).fillna(0.0)

        return dataframe

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        targets = ["&-ret_4h", "&-ret_8h", "&-ret_12h", "&-ret_16h"]
        has_ml = (
            all(t in dataframe.columns for t in targets)
            and "do_predict" in dataframe.columns
        )
        thr = float(self.min_return.value)

        if has_ml:
            all_long  = (
                (dataframe["&-ret_4h"]  > thr)
                & (dataframe["&-ret_8h"]  > thr)
                & (dataframe["&-ret_12h"] > thr)
                & (dataframe["&-ret_16h"] > thr)
            )
            all_short = (
                (dataframe["&-ret_4h"]  < -thr)
                & (dataframe["&-ret_8h"]  < -thr)
                & (dataframe["&-ret_12h"] < -thr)
                & (dataframe["&-ret_16h"] < -thr)
            )
            dataframe.loc[
                dataframe["ppr_long"] & all_long & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short"] & all_short & (dataframe["do_predict"] == 1),
                "enter_short"] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe


# ═══════════════════════════════════════════════════════════════════
# T4: 4h + 8h + 12h + 16h + 20h  (5 таргетов)
# ═══════════════════════════════════════════════════════════════════

class PPRFreqAI_v5_M_T4(PPRFreqAI_v5_M):
    """Таргеты: ret_4h + ret_8h + ret_12h + ret_16h + ret_20h (5 таргетов)."""

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        close = dataframe["close"]
        eps   = 1e-9

        dataframe["&-ret_4h"] = (
            close.shift(-4).rolling(4).mean() / (close + eps) - 1
        ).clip(-0.08, 0.08).fillna(0.0)

        dataframe["&-ret_8h"] = (
            close.shift(-8).rolling(8).mean() / (close + eps) - 1
        ).clip(-0.08, 0.08).fillna(0.0)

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

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        targets = ["&-ret_4h", "&-ret_8h", "&-ret_12h", "&-ret_16h", "&-ret_20h"]
        has_ml = (
            all(t in dataframe.columns for t in targets)
            and "do_predict" in dataframe.columns
        )
        thr = float(self.min_return.value)

        if has_ml:
            all_long  = (
                (dataframe["&-ret_4h"]  > thr)
                & (dataframe["&-ret_8h"]  > thr)
                & (dataframe["&-ret_12h"] > thr)
                & (dataframe["&-ret_16h"] > thr)
                & (dataframe["&-ret_20h"] > thr)
            )
            all_short = (
                (dataframe["&-ret_4h"]  < -thr)
                & (dataframe["&-ret_8h"]  < -thr)
                & (dataframe["&-ret_12h"] < -thr)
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
