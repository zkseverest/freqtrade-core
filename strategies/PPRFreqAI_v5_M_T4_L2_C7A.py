"""
PPRFreqAI_v5_M_T4_L2_C7A — ATR-нормированный таргет
=====================================================
Наследует PPRFreqAI_v5_M_T4_L2_C5 (pruning, 122 фичи).
Hparams: P4 (n_estimators=500, lr=0.015, extreme regularization).

Изменения (Этап 6.3, 2026-04-30):

  Таргет: rolling mean return → ATR-нормированный point return
    ret_Nh_atr = (close[t+h] - close[t]) / close[t] / ATR_pct(14)
    Clip: [-5, 5] ATR-единиц

  Мотивация:
    Текущий таргет (rolling mean) предсказывает average цены за N часов.
    Это не коррелирует с path: TP или SL первым.
    ATR-нормированный point return:
      1. Стационарен по режимам волатильности (нет смещения в тихих/бурных периодах)
      2. ATR(14) ≈ дистанция от TP (2×ATR) и SL (1×ATR) — таргет напрямую в единицах TP
      3. Порог входа 1.2 ATR = 60% пути к TP → отсекаем слабые сигналы

  Условие входа: all(pred_Nh_atr > 1.2) — ожидаем ≥1.2 ATR движение

Конфиг: config_ppr_t4_l2_c7a_bt.json
  identifier = ppr_t4_l2_c7a_bt1
"""

from __future__ import annotations

import logging

import numpy as np
import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_v5_M_T4_L2_C5 import PPRFreqAI_v5_M_T4_L2_C5

logger = logging.getLogger(__name__)

# Порог входа в единицах ATR
_ATR_ENTRY_THR = 1.2


class PPRFreqAI_v5_M_T4_L2_C7A(PPRFreqAI_v5_M_T4_L2_C5):
    """
    PPR x10 — pruning + ATR-нормированный point return таргет.

    Изменения vs C5:
      - set_freqai_targets: rolling mean → ATR-нормированный point return
      - populate_entry_trend: порог 1.2 ATR вместо 0.003 (абс. return)
    """

    # ──────────────────────────────────────────────────────────────────────────
    # ТАРГЕТЫ: ATR-нормированный point return на горизонтах 12/16/20h
    # ──────────────────────────────────────────────────────────────────────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        &-ret_12h_atr = (close[t+12] - close[t]) / close[t] / ATR_pct(14)
        Clip [-5, 5] ATR-единиц.

        ATR_pct(14) ≈ типичный диапазон свечи / цена.
        Значение 1.0 = движение размером в один ATR.
        Значение 2.0 = TP (2×ATR), -1.0 = SL (1×ATR).
        """
        close = dataframe["close"]
        atr_pct = ta.ATR(dataframe, timeperiod=14) / (close + 1e-9)
        # Если ATR не вычислен — заполняем backward
        atr_pct_safe = atr_pct.replace(0, np.nan).bfill().fillna(0.01)

        for h, name in [(12, "&-ret_12h_atr"), (16, "&-ret_16h_atr"), (20, "&-ret_20h_atr")]:
            # Point return на горизонте h (не rolling mean)
            point_ret = (close.shift(-h) - close) / (close + 1e-9)
            dataframe[name] = (point_ret / atr_pct_safe).clip(-5.0, 5.0).fillna(0.0)

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ ВХОДА: порог в единицах ATR
    # ──────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Long:  PPR long + все 3 ATR-таргета > 1.2 + do_predict == 1
        Short: PPR short + все 3 ATR-таргета < -1.2 + do_predict == 1

        1.2 ATR ≈ 60% пути до TP (2×ATR) — отсекаем сигналы с малым ожидаемым движением.
        """
        targets = ["&-ret_12h_atr", "&-ret_16h_atr", "&-ret_20h_atr"]
        has_ml = (
            all(t in dataframe.columns for t in targets)
            and "do_predict" in dataframe.columns
        )

        if has_ml:
            all_long = (
                (dataframe["&-ret_12h_atr"] > _ATR_ENTRY_THR)
                & (dataframe["&-ret_16h_atr"] > _ATR_ENTRY_THR)
                & (dataframe["&-ret_20h_atr"] > _ATR_ENTRY_THR)
            )
            all_short = (
                (dataframe["&-ret_12h_atr"] < -_ATR_ENTRY_THR)
                & (dataframe["&-ret_16h_atr"] < -_ATR_ENTRY_THR)
                & (dataframe["&-ret_20h_atr"] < -_ATR_ENTRY_THR)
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
