"""
PPRFreqAI_TC_S4clean — S4 clean (single traj_slope, 18ф). FS-ST-тренд-v1.
Чистый минимальный набор: strategy_metrics-тройка + impulse/swing/trend/volume/time/mtf.
validation-IC t0=0.113. dt_second_target=none (одиночный таргет).
"""
from PPRFreqAI_TC_money import PPRFreqAI_TC_money


class PPRFreqAI_TC_S4clean(PPRFreqAI_TC_money):
    _KEEP = [
        "impulse__rsi_5_slope", "impulse__vol_accel", "impulse__vol_spike_3",
        "multi_timeframe__1d_atr_pct",
        "strategy_metrics__ret_kurt_168", "strategy_metrics__ret_skew_168",
        "strategy_metrics__vov_168", "strategy_metrics__vov_72",
        "strategy_metrics__win_rate_168",
        "swing_position__dist_to_low_120", "swing_position__dist_to_low_16",
        "time__dom_cos", "time__dom_sin", "time__hours_to_friday_8utc",
        "trend__adx_14", "trend__dmp_28",
        "volume__cmf_20", "volume__obv",
    ]
