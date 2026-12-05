"""
PPRFreqAI_1h_ATR_v21_lean — агрессивное сокращение признаков до ~20 сильнейших
=============================================================================

Наследование: v21_lean → v18_fi → v18 → ... → v9.

Гипотеза: текущий baseline (~36 фич) содержит мёртвый вес. Лин-набор из ~20 сильнейших
по FI (per-pair) даст тот же IC при меньшем шуме (лучше Calmar/DD, устойчивее, быстрее).

Что режем (по FI per-pair анализу прогона v20_ppx, скрипт fi_per_pair.py):
  1) Бесполезные corr expand-фичи — у ИСТОЧНИКА (override expand_basic):
     rsi_14 (medRank 41-47), roc_12 (49-54), ema20_dist (36-51) — мусор во ВСЕХ парах.
     Оставляем atr_pct_14 (medRank 12-24) и ema50_slope (13-20) — полезны.
     (через include_corr_pairlist дропнуть нельзя — он all-or-nothing; через feature_keep
      тоже — _gen_ corr-варианты обходят whitelist v18_fi. Только override expand_basic.)
  2) Слабые own-фичи — через freqai.feature_keep (оставляем только сильнейшие).

feature_keep (конфиг) задаёт сильнейшие own + atr_pct_14 + ema50_slope.
"""
from __future__ import annotations

import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_1h_ATR_v18_fi import PPRFreqAI_1h_ATR_v18_fi


class PPRFreqAI_1h_ATR_v21_lean(PPRFreqAI_1h_ATR_v18_fi):
    """v18_fi с урезанным expand_basic (только atr_pct_14 + ema50_slope) + сильнейший feature_keep."""

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """Только 2 полезные cross-asset фичи (atr_pct_14, ema50_slope). rsi_14/roc_12/ema20_dist
        убраны как мусор по FI per-pair — и для own, и для ВСЕХ corr-пар."""
        if dataframe.empty:
            return dataframe
        c = dataframe["close"]
        eps = 1e-9
        dataframe["%-atr_pct_14"] = (ta.ATR(dataframe, timeperiod=14) / (c + eps)).clip(0.0, 0.1)
        ema50 = ta.EMA(dataframe, timeperiod=50)
        dataframe["%-ema50_slope"] = ((ema50 - ema50.shift(20)) / (ema50 + eps)).clip(-0.05, 0.05)
        return dataframe
