"""
PPRFreqAI_v5_M_T4_L2_C9 — Режимный + часовой фильтр
=====================================================
Наследует PPRFreqAI_v5_M_T4_L2_C5 (pruning, 122 фичи).
Использует модели P4 (identifier: ppr_c5_p4_bt1) — без переобучения.

Изменения (2026-05-04, по результатам диагностики SL trades):

  1. Режимный фильтр (симметричный):
       Long  разрешён когда %-regime != 1.0 (не медвежий тренд)
       Short разрешён когда %-regime != 2.0 (не бычий тренд)
     Обоснование: Long SL rate = 61.2%, Short = 48.2%.
     PPR-лонги в bear trend торгуют против тренда → высокий SL%.

  2. Часовой фильтр:
       Исключить часы 21:00, 22:00, 23:00 UTC
     Обоснование: SL% в эти часы 72–81% из-за pre-funding
     позиционирования перед выплатой 00:00 UTC.
     Хорошие часы (SL% < 50%): 00, 09, 10, 16, 17 UTC.

  3. Модели не переобучаются — используется кеш P4 (ppr_c5_p4_bt1).
     Фичи, таргеты, условие ML-фильтра без изменений.

Конфиг: config_ppr_t4_l2_c9_bt.json
  identifier = ppr_c5_p4_bt1   ← тот же что P4
"""

from __future__ import annotations

import logging

from pandas import DataFrame

from PPRFreqAI_v5_M_T4_L2_C5 import PPRFreqAI_v5_M_T4_L2_C5

logger = logging.getLogger(__name__)

# Часы UTC с системно высоким SL% (72–81%), исключаем входы
_BAD_HOURS = {21, 22, 23}


class PPRFreqAI_v5_M_T4_L2_C9(PPRFreqAI_v5_M_T4_L2_C5):
    """
    PPR x10 — pruning + часовой фильтр + режимный фильтр.

    Изменения vs PPRFreqAI_v5_M_T4_L2_C5:
      - populate_entry_trend: добавлены два поста-фильтра без изменений ML-части
    """

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Long:  PPR long + ML (3 таргета > 0.003) + do_predict
               + %-regime != 1.0 (не медвежий тренд)
               + hour NOT IN {21, 22, 23}

        Short: PPR short + ML (3 таргета < −0.003) + do_predict
               + %-regime != 2.0 (не бычий тренд)
               + hour NOT IN {21, 22, 23}
        """
        targets = ["&-ret_12h", "&-ret_16h", "&-ret_20h"]
        has_ml = (
            all(t in dataframe.columns for t in targets)
            and "do_predict" in dataframe.columns
        )
        has_regime = "%-regime" in dataframe.columns

        thr = float(self.min_return.value)

        # Часовой фильтр
        hour = dataframe["date"].dt.hour
        good_hour = ~hour.isin(_BAD_HOURS)

        # Режимный фильтр (симметричный)
        if has_regime:
            safe_for_long  = (dataframe["%-regime"] != 1.0)  # не медведь
            safe_for_short = (dataframe["%-regime"] != 2.0)  # не бык
        else:
            safe_for_long  = True
            safe_for_short = True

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
                dataframe["ppr_long"]
                & all_long
                & (dataframe["do_predict"] == 1)
                & safe_for_long
                & good_hour,
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short"]
                & all_short
                & (dataframe["do_predict"] == 1)
                & safe_for_short
                & good_hour,
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe
