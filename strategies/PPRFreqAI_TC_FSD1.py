"""
PPRFreqAI_TC_FSD1 — money/IC-стратегия конфигурации D1 (TC fwd_sharpe).
====================================================================
T1 = fwd_sharpe, T2 = regime_persistence (из конфига: primary_target/dt_second_target).
Набор `_KEEP` (34 фичи) — выход Фазы 1 (FL-скрининг с нуля, ≥2/5 union по fwdsharpe+regimepers,
журнал §7). Все фичи — `fl_*` с обработкой (норм/clip/fillna, Ошибка #30); funding/cross-market
не используются (FL-отбор их не выбрал). Схема детерминирована (эмит итерацией по `_KEEP`) → reuse-safe.
"""
from __future__ import annotations

from typing import List

from PPRFreqAI_TC_money import PPRFreqAI_TC_money


class PPRFreqAI_TC_FSD1(PPRFreqAI_TC_money):
    """D1: fwd_sharpe × regime_persistence на FL-наборе Фазы 1 (34 фичи)."""

    _KEEP: List[str] = [
        "ichimoku__chikou_vs_cloud_bot_26",
        "levels__dist_pwh",
        "levels__dist_pwl",
        "multi_timeframe__1d_atr_pct",
        "multi_timeframe__1d_trend",
        "multi_timeframe__4h_adx",
        "multi_timeframe__4h_atr_pct",
        "multi_timeframe__4h_ema_cross",
        "prediction_proxy__ppx_consensus_96",
        "prediction_proxy__ppx_flip_rate_96",
        "regime__choppiness_28",
        "regime__trend_strength_100",
        "regime__trend_strength_50",
        "returns__ret_lag_13",
        "sequence_patterns__inside_bar_density_10",
        "sequence_patterns__range_expansion_10_50",
        "smart_money__bos_high_dist_10",
        "strategy_metrics__calmar_168",
        "strategy_metrics__calmar_72",
        "strategy_metrics__cur_dd_168",
        "strategy_metrics__kelly_168",
        "strategy_metrics__max_dd_168",
        "strategy_metrics__max_dd_72",
        "strategy_metrics__ret_skew_168",
        "strategy_metrics__ret_skew_72",
        "strategy_metrics__vov_168",
        "strategy_metrics__win_rate_72",
        "swing_position__dist_to_high_240",
        "swing_position__swing_pos_240",
        "swing_position__swing_pos_48",
        "time__dom_cos",
        "time__hours_to_friday_8utc",
        "trend__adx_28",
        "volume__cmf_20",
    ]
