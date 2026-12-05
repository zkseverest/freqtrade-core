"""
PPRFreqAI_TC_FSD2 — money/IC-стратегия конфигурации D2 (TC fwd_sharpe).
====================================================================
T1 = fwd_sharpe, T2 = sign_flip_rate (из конфига: primary_target/dt_second_target).
Набор `_KEEP` (31 фича) — выход Фазы 1 (FL-скрининг с нуля, ≥2/5 union по fwdsharpe+signflip,
журнал §7). Все фичи — `fl_*` с обработкой (Ошибка #30); funding/cross-market не используются.
Старый отсев sign_flip «IC≈пол» аннулирован — переоценка по MODEL IC (Фаза 2).
"""
from __future__ import annotations

from typing import List

from PPRFreqAI_TC_money import PPRFreqAI_TC_money


class PPRFreqAI_TC_FSD2(PPRFreqAI_TC_money):
    """D2: fwd_sharpe × sign_flip_rate на FL-наборе Фазы 1 (31 фича)."""

    _KEEP: List[str] = [
        "ichimoku__chikou_vs_cloud_bot_26",
        "levels__dist_round_c",
        "multi_timeframe__1d_trend",
        "multi_timeframe__4h_adx",
        "multi_timeframe__4h_atr_pct",
        "prediction_proxy__ppx_consensus_96",
        "prediction_proxy__ppx_flip_rate_24",
        "prediction_proxy__ppx_momentum_96",
        "prediction_proxy__ppx_uncertainty_24",
        "prediction_proxy__ppx_uncertainty_96",
        "regime__choppiness_28",
        "returns__ret_lag_13",
        "sequence_patterns__inside_bar_density_10",
        "sequence_patterns__range_expansion_10_50",
        "smart_money__bos_high_dist_10",
        "smart_money__fvg_bull_count_50",
        "strategy_metrics__cur_dd_168",
        "strategy_metrics__kelly_168",
        "strategy_metrics__max_dd_72",
        "strategy_metrics__ret_kurt_168",
        "strategy_metrics__ret_kurt_72",
        "strategy_metrics__ret_skew_168",
        "strategy_metrics__ret_skew_72",
        "strategy_metrics__win_rate_72",
        "swing_position__dist_to_low_240",
        "swing_position__swing_pos_48",
        "time__dom_cos",
        "time__dow_sin",
        "time__hours_to_friday_8utc",
        "trend__dmn_14",
        "volume__cmf_20",
    ]
