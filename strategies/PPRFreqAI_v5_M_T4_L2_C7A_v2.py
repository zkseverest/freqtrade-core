"""
PPRFreqAI_v5_M_T4_L2_C7A_v2 — ATR-таргет, порог 0.8 ATR
==========================================================
Наследует C7A. Единственное изменение: порог входа 1.2 → 0.8 ATR.

Мотивация: C7A (1.2 ATR) режет 59% сделок → Sharpe/Profit просели.
0.8 ATR ≈ 40% пути к TP (2×ATR) — менее жёсткий фильтр.

Конфиг: config_ppr_t4_l2_c7a_v2_bt.json
  identifier = ppr_t4_l2_c7a_v2_bt1
"""
from __future__ import annotations
import logging
from pandas import DataFrame
from PPRFreqAI_v5_M_T4_L2_C7A import PPRFreqAI_v5_M_T4_L2_C7A

logger = logging.getLogger(__name__)

_ATR_ENTRY_THR = 0.8


class PPRFreqAI_v5_M_T4_L2_C7A_v2(PPRFreqAI_v5_M_T4_L2_C7A):

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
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
