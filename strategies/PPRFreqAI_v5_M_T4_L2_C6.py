"""
PPRFreqAI_v5_M_T4_L2_C6 — Meta-labelling
==========================================
Наследует PPRFreqAI_v5_M_T4_L2_C5 (feature pruning, ~106 фич).

Изменения (Этап 5 плана улучшений, 2026-04-30):

  Meta-labelling фильтр входа:
    MetaLabelLGBM добавляет meta_proba в предсказания FreqAI.
    meta_proba = P(realized_return > 0 | primary_signal, features)
    Фильтр: meta_proba > 0.55 как дополнительное условие входа.

  Цель: снизить SL% 50% → 30–35%, поднять WR ≥ 48%.
  Ожидаемый эффект: −40% сделок, +8–12pp WR.

Конфиг: config_ppr_t4_l2_c6_bt.json
  identifier = ppr_t4_l2_c6_bt1
  freqaimodel = MetaLabelLGBM
"""

from __future__ import annotations

import logging

from pandas import DataFrame

from PPRFreqAI_v5_M_T4_L2_C5 import PPRFreqAI_v5_M_T4_L2_C5

logger = logging.getLogger(__name__)

# Порог мета-вероятности для разрешения входа
_META_THR = 0.55


class PPRFreqAI_v5_M_T4_L2_C6(PPRFreqAI_v5_M_T4_L2_C5):
    """
    PPR x10 — pruning + meta-labelling.

    Изменения vs PPRFreqAI_v5_M_T4_L2_C5:
      - populate_entry_trend: добавлено условие meta_proba > 0.55
      - Модель: MetaLabelLGBM (вместо LightGBMRegressorMultiTarget)
    """

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Long:  PPR long + все 3 таргета > min_return + meta_proba > 0.55 + do_predict == 1
        Short: PPR short + все 3 таргета < -min_return + meta_proba > 0.55 + do_predict == 1

        Если meta_proba отсутствует (fallback) — фильтр не применяется.
        """
        targets = ["&-ret_12h", "&-ret_16h", "&-ret_20h"]
        has_ml = (
            all(t in dataframe.columns for t in targets)
            and "do_predict" in dataframe.columns
        )
        has_meta = "meta_proba" in dataframe.columns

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

            meta_ok = (
                dataframe["meta_proba"] > _META_THR
                if has_meta
                else True
            )

            dataframe.loc[
                dataframe["ppr_long"]
                & all_long
                & (dataframe["do_predict"] == 1)
                & meta_ok,
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short"]
                & all_short
                & (dataframe["do_predict"] == 1)
                & meta_ok,
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe
