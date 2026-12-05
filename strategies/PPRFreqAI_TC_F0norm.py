"""
PPRFreqAI_TC_F0norm — ТОЧНАЯ копия набора признаков F0, перенесённого в Feature Lab С обработкой.
====================================================================================================

Гипотеза (Ошибка #30): money-FL стратегии S4clean/D5rk провалились (Calmar −1 vs F0 35) не из-за
идеи, а из-за ПОТЕРИ обработки инкумбент-признаков (норм ÷ATR/÷close + clip + fillna) и выпавших
признаков (недельные уровни, pivot_w, price_vs_ema200, ema_cross, funding). Эта стратегия
воспроизводит инкумбент-набор F0 РОВНО (формулы 1:1 в `fl_f0`), но по FL-пути (ссылка на FL, без
наследования feature-цепочки). Если IC/деньги вернутся к уровню F0 → гипотеза подтверждена,
FL-путь готов; если нет → искать дальше.

Состав набора (= feature_keep F0 tcp1 + fl_groups[time] + corr):
  • 15 инкумбент-признаков F0 → группа `f0` (`fl_f0.build`): atr_pct_14, ema50_slope, ema_cross_20_50,
    pivot_high/low_dist_w, swing_position_w, price_vs_ema200, dist_week_high/low, round_number_dist,
    sm_vov_72, sm_ret_kurt/skew_168, sm_win_rate_168, 1d_atr_pct;
  • 3 time-признака (как в S4clean) → `fl_time_features`;
  • 6 cross-market (atr_pct/ema50_slope для BTC/ETH/SOL) → `_add_cross_market` базы TC_money;
  • 1 funding (d_funding_mean_24) → `_add_funding` (внешние данные, на OHLCV невоспроизводим).

Таргет/вход/выход/гейты — из конфига (primary_target=traj_slope; dt_second_target none|regime_
persistence). identifier фикс на стратегию → первый прогон обучает, свип порога — reuse (RT=0).
"""
from __future__ import annotations

import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from pandas import DataFrame

from PPRFreqAI_TC_money import PPRFreqAI_TC_money

EPS = 1e-9


class PPRFreqAI_TC_F0norm(PPRFreqAI_TC_money):
    """Копия набора F0 в Feature Lab (с обработкой). 15×f0 + 3×time + 6 corr + 1 funding = 25 фич."""

    _KEEP: List[str] = [
        # 15 инкумбент-признаков F0 (точные формулы в fl_f0)
        "f0__atr_pct_14", "f0__ema50_slope", "f0__ema_cross_20_50",
        "f0__pivot_high_dist_w", "f0__pivot_low_dist_w", "f0__swing_position_w",
        "f0__price_vs_ema200", "f0__dist_week_high", "f0__dist_week_low",
        "f0__round_number_dist", "f0__sm_vov_72", "f0__sm_ret_kurt_168",
        "f0__sm_ret_skew_168", "f0__sm_win_rate_168", "f0__1d_atr_pct",
        # 3 time (как S4clean — отобранные)
        "time__dom_cos", "time__dom_sin", "time__hours_to_friday_8utc",
    ]
    # 6 cross-market фич (atr_pct_14/ema50_slope для каждой пары) через _add_cross_market базы.
    _CORR_PAIRS = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]

    # ── expand_basic: _KEEP + corr (super) + funding (16-й признак F0, внешние данные) ──
    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        dataframe = super().feature_engineering_expand_basic(dataframe, metadata, **kwargs)
        if not dataframe.empty:
            self._add_funding(dataframe, metadata.get("pair", ""))
        return dataframe

    def _add_funding(self, dataframe: DataFrame, pair: str) -> None:
        """d_funding_mean_24 (v18.deriv) — порт 1:1: funding-rate (колонка `open` в 8h-feather),
        merge_asof backward на 1h, rolling(24).mean, clip(−0.01,0.01), fillna(0). Эмит ОДНУ колонку
        всегда (нет данных → 0.0) — детерминированная схема для reuse."""
        col = "%-f0_d_funding_mean_24"
        datadir = self.config.get("datadir")
        if not datadir:
            ud = str(self.config.get("user_data_dir", "/freqtrade/user_data"))
            exch = self.config.get("exchange", {}).get("name", "binance").lower()
            datadir = os.path.join(ud, "data", exch)
        sym = pair.replace("/", "_").replace(":", "_")
        path = os.path.join(datadir, "futures", f"{sym}-1h-funding_rate.feather")
        if not pair or not os.path.exists(path):
            dataframe[col] = np.float32(0.0)
            return
        try:
            fdf = pd.read_feather(path)
        except Exception:
            dataframe[col] = np.float32(0.0)
            return
        main = pd.DataFrame({"date": pd.to_datetime(dataframe["date"], utc=True)})
        main = main.reset_index(drop=True)
        fdf = fdf[["date", "open"]].copy()
        # ms/ns: feather-дата может быть в ИНОМ разрешении (datetime64[ms]) чем df бэктеста
        # (datetime64[ns]) → merge_asof падает MergeError "must be the same type". Приводим
        # ключ feather к dtype df (как _merge_backward в v18). Ошибка #31.
        fdf["date"] = pd.to_datetime(fdf["date"], utc=True).astype(main["date"].dtype)
        merged = pd.merge_asof(
            main.sort_values("date"),
            fdf.sort_values("date"),
            on="date", direction="backward",
        )
        fr = merged["open"]
        val = fr.rolling(24).mean().clip(-0.01, 0.01).fillna(0.0)
        dataframe[col] = val.astype("float32").values
