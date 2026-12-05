"""
PPRFreqAI_1h_ATR_v18_4 — v18_deriv + 2-СТАДИЙНЫЙ выход по SuperTrend
=====================================================================

Наследование: v18_4 → v18 → v17 → v16 → v15 → v9.
Модификация — ТОЛЬКО слой выхода (модель/фичи не меняются) → backtest
переиспользует предсказания identifier=v18_deriv (без переобучения).

Базовый выход v9 (наследуется):
  • SL  = экстремум PPR (prev_low/prev_high), R = entry−SL
  • TP  = entry ± R×rr_ratio (rr_ratio=2.0 → 2R)
  • custom_exit закрывает по tp_price (tp_long/tp_short) или time_exit

2-стадийный SuperTrend поверх (порт PinBarH1_v2_0):
  Фаза 1 (tp_reached=False):
    SL = экстремум PPR (как в v9).
    При достижении 2R:
      • use_supertrend=true И ST подтверждает направление → ФАЗА 2 (держим, tp_reached=True)
      • иначе → выход tp_long/tp_short (поведение v9)
  Фаза 2 (tp_reached=True):
    SL = max(supertrend, entry) для long / min(...) для short → breakeven floor
         (после 2R сделка НИКОГДА не закрывается в минус) + трейлинг по SuperTrend
    custom_exit → 'supertrend_exit' при развороте SuperTrend

Конфиг (freqai):
  "use_supertrend": true,
  "supertrend_period": 10,
  "supertrend_multiplier": 1.0
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np
import talib.abstract as ta
from pandas import DataFrame
from freqtrade.strategy import stoploss_from_absolute

from PPRFreqAI_1h_ATR_v18 import PPRFreqAI_1h_ATR_v18


class PPRFreqAI_1h_ATR_v18_4(PPRFreqAI_1h_ATR_v18):
    """v18_4: v18_deriv + 2-фазный SuperTrend-выход (breakeven floor + трейлинг)."""

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        _fr = self.config.get("freqai", {})
        self.use_supertrend: bool = bool(_fr.get("use_supertrend", True))
        self.supertrend_period: int = int(_fr.get("supertrend_period", 10))
        self.supertrend_multiplier: float = float(_fr.get("supertrend_multiplier", 1.0))

    # ── SuperTrend (порт PinBarH1_v2_0, как НЕ-фича) ───────────────────────────
    @staticmethod
    def _compute_supertrend(dataframe: DataFrame, period: int, multiplier: float):
        atr_vals = ta.ATR(dataframe, timeperiod=period).values
        hl2 = ((dataframe["high"] + dataframe["low"]) / 2.0).values
        close = dataframe["close"].values
        n = len(dataframe)
        upper_raw = hl2 + multiplier * atr_vals
        lower_raw = hl2 - multiplier * atr_vals
        upper = upper_raw.copy()
        lower = lower_raw.copy()
        st = np.full(n, np.nan)
        direction = np.zeros(n, dtype=int)

        start = 0
        for i in range(n):
            if not np.isnan(atr_vals[i]):
                start = i
                break
        if start >= n - 1:
            return (DataFrame({"st": st}, index=dataframe.index)["st"],
                    DataFrame({"d": direction}, index=dataframe.index)["d"])

        st[start] = upper[start]
        direction[start] = -1
        for i in range(start + 1, n):
            if np.isnan(atr_vals[i]):
                st[i] = st[i - 1]
                direction[i] = direction[i - 1]
                continue
            upper[i] = upper_raw[i] if close[i - 1] > upper[i - 1] else min(upper_raw[i], upper[i - 1])
            lower[i] = lower_raw[i] if close[i - 1] < lower[i - 1] else max(lower_raw[i], lower[i - 1])
            if direction[i - 1] == -1:
                if close[i] > upper[i]:
                    st[i], direction[i] = lower[i], 1
                else:
                    st[i], direction[i] = upper[i], -1
            else:
                if close[i] < lower[i]:
                    st[i], direction[i] = upper[i], -1
                else:
                    st[i], direction[i] = lower[i], 1
        return (DataFrame({"st": st}, index=dataframe.index)["st"],
                DataFrame({"d": direction}, index=dataframe.index)["d"])

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_indicators(dataframe, metadata)
        if dataframe.empty:
            return dataframe
        st, d = self._compute_supertrend(
            dataframe, self.supertrend_period, self.supertrend_multiplier
        )
        dataframe["supertrend"] = st          # НЕ %- → не фича, модель не меняется
        dataframe["supertrend_dir"] = d
        return dataframe

    # ── Фаза 2: breakeven floor + трейлинг по SuperTrend ──────────────────────
    def custom_stoploss(self, pair: str, trade: Any, current_time: datetime,
                        current_rate: float, current_profit: float,
                        after_fill: bool, **kwargs) -> Optional[float]:
        info = self.trade_data.get(trade.id)
        if info is None:
            return None

        if self.use_supertrend and info.get("tp_reached"):
            df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if df.empty:
                return None
            entry_price = info["entry_price"]
            st_level = float(df.iloc[-1].get("supertrend", np.nan))
            if np.isnan(st_level) or st_level <= 0:
                sl_price = entry_price                          # breakeven fallback
            elif not trade.is_short:
                sl_price = max(st_level, entry_price)
            else:
                sl_price = min(st_level, entry_price)
            if not trade.is_short and sl_price >= current_rate:
                return 1
            if trade.is_short and sl_price <= current_rate:
                return 1
            return stoploss_from_absolute(
                sl_price, current_rate=current_rate,
                is_short=trade.is_short, leverage=trade.leverage,
            )

        # Фаза 1: стоп от экстремума PPR (как v9)
        return stoploss_from_absolute(
            info["sl_price"], current_rate=current_rate,
            is_short=trade.is_short, leverage=trade.leverage,
        )

    # ── Выход: time_exit + переход 2R→Фаза2 + supertrend_exit ─────────────────
    def custom_exit(self, pair: str, trade: Any, current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs) -> Optional[str]:
        duration_h = (current_time - trade.open_date_utc).total_seconds() / 3600.0
        if duration_h >= float(self.max_trade_hours.value):
            return "time_exit"

        info = self.trade_data.get(trade.id)
        if info is None:
            return None
        if info.get("entry_time"):
            if 0 < (current_time - info["entry_time"]).total_seconds() < 3600:
                return None

        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None
        last = df.iloc[-1]
        is_long = not trade.is_short
        st_raw = last.get("supertrend_dir", np.nan)
        st_dir = int(st_raw) if not (st_raw is None or np.isnan(st_raw)) else 0

        # Фаза 2: удержание после 2R, выход по развороту ST
        if self.use_supertrend and info.get("tp_reached"):
            if is_long and st_dir != 1:
                return "supertrend_exit"
            if not is_long and st_dir != -1:
                return "supertrend_exit"
            return None

        # Фаза 1: проверка 2R
        tp_hit = (is_long and float(last["high"]) >= info["tp_price"]) or \
                 (not is_long and float(last["low"]) <= info["tp_price"])
        if tp_hit:
            if self.use_supertrend:
                st_confirms = (is_long and st_dir == 1) or (not is_long and st_dir == -1)
                if st_confirms:
                    info["tp_reached"] = True      # → Фаза 2, держим
                    return None
            return "tp_long" if is_long else "tp_short"
        return None
