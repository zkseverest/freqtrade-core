"""
PPRFreqAI_TC_F0nf — ПОЛНЫЙ паритет набора F0 в Feature Lab (F0norm + impulse-ядро + полная time).
====================================================================================================

F0norm (§14) восстановил IC, но НЕ воспроизвёл деньги F0 при сопоставимом пороге (t05: F0=35.4 vs
F0norm=10.9). Причина (сверка реальных feature-листов tcp1_d5 vs tcf0n_d5): F0norm не хватало
**6 impulse-признаков** (mom_atr_3/accel_3/rsi_5/atr_spike_5_20/vol_spike_3/dir_streak) и **5 time**.
Плюс у F0 atr_pct_14/ema50_slope существуют ТОЛЬКО как corr-фичи (cm_atr/cm_ema), не как main.

F0nf приводит набор к ТОЧНО 34 признакам, как у F0 (tcp1_d5):
  • 13 инкумбент-уровней (БЕЗ atr_pct_14/ema50_slope) → группа `f0`;
  • 6 impulse-ядро → группа `f0` (порт из v22_imp, добавлен в fl_f0);
  • 8 time (dom/dow/month + hours_to_friday + is_sunday) → `fl_time_features`;
  • 6 cross-market (atr_pct/ema50_slope для BTC/ETH/SOL) → `_add_cross_market`;
  • 1 funding (d_funding_mean_24) → `_add_funding` (наследуется от F0norm).
Итого 19×f0 + 8×time + 6 corr + 1 funding = 34.

Цель: проверить, догоняет ли ПОЛНАЯ FL-копия F0 деньги F0 на ОДИНАКОВОМ пороге (особенно t05).
identifier tcf0nf_s4 (single) / tcf0nf_d5 (double × regime_persistence).
"""
from __future__ import annotations

from typing import List

from PPRFreqAI_TC_F0norm import PPRFreqAI_TC_F0norm


class PPRFreqAI_TC_F0nf(PPRFreqAI_TC_F0norm):
    """Полный паритет F0: 13 уровней + 6 impulse + 8 time + 6 corr + funding = 34 фичи."""

    _KEEP: List[str] = [
        # 13 инкумбент-уровней (atr_pct_14/ema50_slope ИСКЛЮЧЕНЫ — у F0 они только corr)
        "f0__ema_cross_20_50", "f0__pivot_high_dist_w", "f0__pivot_low_dist_w",
        "f0__swing_position_w", "f0__price_vs_ema200", "f0__dist_week_high",
        "f0__dist_week_low", "f0__round_number_dist", "f0__sm_vov_72",
        "f0__sm_ret_kurt_168", "f0__sm_ret_skew_168", "f0__sm_win_rate_168", "f0__1d_atr_pct",
        # 6 impulse-ядро F0 (порт из v22_imp в fl_f0)
        "f0__mom_atr_3", "f0__accel_3", "f0__rsi_5",
        "f0__atr_spike_5_20", "f0__vol_spike_3", "f0__dir_streak",
        # 8 time (полная группа F0 из fl_keep tcp1_d5)
        "time__dom_cos", "time__dom_sin", "time__dow_cos", "time__dow_sin",
        "time__hours_to_friday_8utc", "time__is_sunday", "time__month_cos", "time__month_sin",
    ]
    # corr и funding наследуются от F0norm (_CORR_PAIRS + _add_funding).
