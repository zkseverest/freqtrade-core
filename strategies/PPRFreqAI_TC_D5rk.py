"""
PPRFreqAI_TC_D5rk — D5 fc27+ret_kurt (double traj_slope × regime_persistence, 28ф). FS-DT-тренд-v1.
Широкий набор + ret_kurt_168. validation-IC t0=0.116, t1=0.270 (суммарно лучший D5: 0.386).
dt_second_target=regime_persistence (T2-гейт во входе: off/прямой/инверсия).
"""
from PPRFreqAI_TC_money import PPRFreqAI_TC_money


class PPRFreqAI_TC_D5rk(PPRFreqAI_TC_money):
    _KEEP = [
        "ichimoku__price_to_cloud_top",
        "impulse__rsi_5_slope", "impulse__vol_accel", "impulse__vol_spike_3",
        "levels__dist_pwl",
        "macd_extended__bars_since_macd_zero_cross",
        "momentum__cci_28",
        "multi_timeframe__1d_trend", "multi_timeframe__4h_adx",
        "prediction_proxy__ppx_consensus_96", "prediction_proxy__ppx_flip_rate_12",
        "prediction_proxy__ppx_uncertainty_12",
        "smart_money__fvg_bull_count_50", "smart_money__fvg_bull_support_dist",
        "strategy_metrics__kelly_168", "strategy_metrics__max_dd_72",
        "strategy_metrics__ret_kurt_168", "strategy_metrics__ret_skew_72",
        "strategy_metrics__vov_168",
        "swing_position__dist_to_high_240", "swing_position__dist_to_low_120",
        "swing_position__dist_to_low_16", "swing_position__swing_pos_240",
        "time__dom_cos", "time__dom_sin",
        "trend__adx_14", "trend__dmp_28",
        "volume__cmf_20",
    ]
