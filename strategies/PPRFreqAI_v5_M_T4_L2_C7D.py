"""
PPRFreqAI_v5_M_T4_L2_C7D — Path-aware PERCENT target (max_up / max_down)
==========================================================================
Вариант C7C, но таргет в долях от цены (без ATR-нормировки).

Мотивация (от пользователя):
  ATR не является измерителем профита — процент цены является.
  Статистика показывает: трейды работают в диапазоне 1–6% от цены входа.
  Гипотеза: проверка прямого процентного таргета без скрытой нормировки.

Изменения vs C7C:
  - max_up_Nh_pct  = (max_high[t+1..t+N] - close[t]) / close[t]   ∈ [0, 0.30]
  - max_down_Nh_pct = (close[t] - min_low[t+1..t+N]) / close[t]    ∈ [0, 0.20]
  - НЕТ деления на ATR_pct
  - Пороги в долях от цены:
      max_down_4h_pct  < 0.010  (адверс ≤ 1% за 4h)
      max_up_12h_pct   > 0.025  (≥ 2.5% за 12h)
      max_up_20h_pct   > 0.040  (≥ 4% за 20h — устойчивость)

Конфиг: config_ppr_t4_l2_c7d_bt.json
  identifier = ppr_t4_l2_c7d_bt1
"""

from __future__ import annotations

import logging

from pandas import DataFrame

from PPRFreqAI_v5_M_T4_L2_C5 import PPRFreqAI_v5_M_T4_L2_C5

logger = logging.getLogger(__name__)

_HORIZONS = [4, 12, 20]

# Пороги в долях от цены (на основе диапазона 1–6%)
_THR_DOWN_4H_PCT = 0.010    # ≤ 1% — нет агрессивного адверс-отката за 4h
_THR_UP_12H_PCT  = 0.025    # ≥ 2.5% — направление подтверждено
_THR_UP_20H_PCT  = 0.040    # ≥ 4% — устойчивое движение

# Clip-границы таргетов (выбросы → выпадают, экстремальные движения ловятся)
_CLIP_UP   = 0.30  # 30% — потолок up-движения
_CLIP_DOWN = 0.20  # 20% — потолок down-движения


class PPRFreqAI_v5_M_T4_L2_C7D(PPRFreqAI_v5_M_T4_L2_C5):
    """
    PPR x10 — pruning + path-aware PERCENT таргет.

    Изменения vs C5:
      - set_freqai_targets: 6 percent-таргетов (max_up + max_down × 4/12/20h)
      - populate_entry_trend: пороги в долях цены
    """

    # ──────────────────────────────────────────────────────────────────────────
    # ТАРГЕТЫ: max_up / max_down в долях от цены
    # ──────────────────────────────────────────────────────────────────────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Path-aware percent target:
          max_up_Nh   = (max(high[t+1..t+N]) - close[t]) / close[t]
          max_down_Nh = (close[t] - min(low[t+1..t+N]))  / close[t]

        Forward rolling: high.shift(-h).rolling(h).max() at t = max(high[t+1..t+h])
        """
        close = dataframe["close"]
        high  = dataframe["high"]
        low   = dataframe["low"]

        for h in _HORIZONS:
            fwd_max_high = high.shift(-h).rolling(h).max()
            fwd_min_low  = low.shift(-h).rolling(h).min()

            max_up_pct   = (fwd_max_high - close) / (close + 1e-9)
            max_down_pct = (close - fwd_min_low) / (close + 1e-9)

            dataframe[f"&-max_up_{h}h_pct"]   = max_up_pct.clip(0, _CLIP_UP).fillna(0.0)
            dataframe[f"&-max_down_{h}h_pct"] = max_down_pct.clip(0, _CLIP_DOWN).fillna(0.0)

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ ВХОДА: пороги в долях цены
    # ──────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        LONG entry: ppr_long + do_predict + ML-фильтр пути:
          max_down_4h_pct  < 0.010  (≤ 1% адверс за 4h)
          max_up_12h_pct   > 0.025  (≥ 2.5% профита подтверждено)
          max_up_20h_pct   > 0.040  (≥ 4% устойчиво)

        SHORT — зеркально.
        """
        targets = [
            "&-max_up_4h_pct",  "&-max_down_4h_pct",
            "&-max_up_12h_pct", "&-max_down_12h_pct",
            "&-max_up_20h_pct", "&-max_down_20h_pct",
        ]
        has_ml = (
            all(t in dataframe.columns for t in targets)
            and "do_predict" in dataframe.columns
        )

        if has_ml:
            cond_long = (
                (dataframe["&-max_down_4h_pct"]  < _THR_DOWN_4H_PCT)
                & (dataframe["&-max_up_12h_pct"] > _THR_UP_12H_PCT)
                & (dataframe["&-max_up_20h_pct"] > _THR_UP_20H_PCT)
            )
            cond_short = (
                (dataframe["&-max_up_4h_pct"]      < _THR_DOWN_4H_PCT)
                & (dataframe["&-max_down_12h_pct"] > _THR_UP_12H_PCT)
                & (dataframe["&-max_down_20h_pct"] > _THR_UP_20H_PCT)
            )
            dataframe.loc[
                dataframe["ppr_long"]  & cond_long  & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short"] & cond_short & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe
