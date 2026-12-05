"""
PinBarFreqAI v0 — «изобретённое» определение пин-бара + FreqAI T4
===================================================================

ВНИМАНИЕ: Это экспериментальная версия с произвольными порогами,
НЕ основанная на реальном определении PinBarH1_v1_0.

v0 definition (invented):
  Бычий: body_pct ≤ 0.40, lower_wick_pct ≥ 0.45, lower_wick ≥ 1.5×upper_wick
  Медвежий: body_pct ≤ 0.40, upper_wick_pct ≥ 0.45, upper_wick ≥ 1.5×lower_wick
  Цвет свечи не важен.

Переименована из PinBarFreqAI_v1 после того как выяснилось, что пороги
(0.40, 0.45, 1.5×) не соответствуют оригинальному определению PinBarH1_v1_0
(0.15–0.30 тело, ≥ 0.60 тень, цвет обязателен, body/avg_body ≤ 0.50).

Используется для сравнения с v1 (правильным определением).

Бэктест #1 (3 пары, Q1 2025): 57 трейдов, WR 50.9%, +2.52%, PF 1.50, DD 1.27%
"""

from __future__ import annotations

import logging
from typing import Any, Optional
from datetime import datetime

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import IntParameter, DecimalParameter

from PPRFreqAI_v5_M import PPRFreqAI_v5_M

logger = logging.getLogger(__name__)


class PinBarFreqAI_v0(PPRFreqAI_v5_M):
    """
    PinBar + FreqAI v0 (произвольное определение, не из PinBarH1_v1_0).

    Тело ≤ 40%, сигнальная тень ≥ 45%, соотношение ≥ 1.5×.
    Цвет свечи не учитывается.
    """

    INTERFACE_VERSION = 3

    timeframe = "1h"

    sma_period = IntParameter(12, 48, default=24, space="buy")

    # Flash crash guard: пропускать если SL дальше max_sl_pct от цены входа.
    # Нормальный пин-бар 1h: SL 2–8%. Flash crash: 50–100% → блокируется.
    max_sl_pct = DecimalParameter(0.05, 0.20, default=0.10, space="buy", optimize=False)

    plot_config = {
        "main_plot": {
            "sma_trend": {"color": "orange"},
        },
        "subplots": {
            "Signals": {
                "pin_long_mark":  {"color": "green", "type": "bar"},
                "pin_short_mark": {"color": "red",   "type": "bar"},
            },
            "Targets": {
                "&-ret_4h":  {"color": "lightblue"},
                "&-ret_12h": {"color": "blue"},
                "&-ret_20h": {"color": "darkblue"},
            },
        },
    }

    # ═══════════════════════════════════════════════════════════════════════
    # ИНДИКАТОРЫ: v0 «изобретённое» определение
    # ═══════════════════════════════════════════════════════════════════════

    def populate_indicators(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        v0 definition: body ≤ 40%, signal_wick ≥ 45%, signal/opposite ≥ 1.5×.
        Цвет свечи не имеет значения — отличие от оригинального v1_0.
        """
        if dataframe.empty:
            return dataframe

        dataframe["sma_trend"] = (
            dataframe["close"].rolling(window=self.sma_period.value).mean()
        )

        candle_range = (dataframe["high"] - dataframe["low"]).replace(0, np.nan)
        body          = abs(dataframe["close"] - dataframe["open"])
        upper_wick    = dataframe["high"] - dataframe[["close", "open"]].max(axis=1)
        lower_wick    = dataframe[["close", "open"]].min(axis=1) - dataframe["low"]

        valid_bar     = candle_range.notna()
        safe_range    = candle_range.fillna(1e-9)
        body_pct      = body       / safe_range
        lower_wick_pct = lower_wick / safe_range
        upper_wick_pct = upper_wick / safe_range

        # v0: произвольные пороги (не из v1_0), SMA-фильтр отключён
        dataframe["bullish_pin"] = (
            valid_bar
            & (body_pct      <= 0.40)
            & (lower_wick_pct >= 0.45)
            & (lower_wick    >= 1.5 * upper_wick)
        )
        dataframe["bearish_pin"] = (
            valid_bar
            & (body_pct      <= 0.40)
            & (upper_wick_pct >= 0.45)
            & (upper_wick    >= 1.5 * lower_wick)
        )

        dataframe["pb_high"] = dataframe["high"]
        dataframe["pb_low"]  = dataframe["low"]

        dataframe["pin_long_mark"]  = np.where(dataframe["bullish_pin"], 1, 0)
        dataframe["pin_short_mark"] = np.where(dataframe["bearish_pin"], 1, 0)

        dataframe = self.freqai.start(dataframe, metadata, self)
        return dataframe

    # ═══════════════════════════════════════════════════════════════════════
    # FEATURE ENGINEERING
    # ═══════════════════════════════════════════════════════════════════════

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)
        if dataframe.empty:
            return dataframe

        candle_range = dataframe["high"] - dataframe["low"] + 1e-9
        body         = abs(dataframe["close"] - dataframe["open"])
        upper_wick   = dataframe["high"] - dataframe[["close", "open"]].max(axis=1)
        lower_wick   = dataframe[["close", "open"]].min(axis=1) - dataframe["low"]
        avg_range_14 = candle_range.rolling(14, min_periods=5).mean()

        # ── ГРУППА A: анатомия свечи ──────────────────────────────────────
        dataframe["%-pb_body_pct"]        = (body        / candle_range).clip(0.0, 1.0)
        dataframe["%-pb_lower_wick_pct"]  = (lower_wick  / candle_range).clip(0.0, 1.0)
        dataframe["%-pb_upper_wick_pct"]  = (upper_wick  / candle_range).clip(0.0, 1.0)
        dataframe["%-pb_lower_wick_body_ratio"] = (lower_wick / (body + 1e-9)).clip(0.0, 20.0)
        dataframe["%-pb_upper_wick_body_ratio"] = (upper_wick / (body + 1e-9)).clip(0.0, 20.0)
        dataframe["%-pb_wick_dominance"] = (
            (lower_wick - upper_wick) / candle_range
        ).clip(-1.0, 1.0)
        dataframe["%-pb_color"] = np.where(
            dataframe["close"] > dataframe["open"],  1.0,
            np.where(dataframe["close"] < dataframe["open"], -1.0, 0.0)
        )
        dataframe["%-pb_range_vs_avg"] = (candle_range / avg_range_14).clip(0.0, 5.0)
        atr_20 = (dataframe["high"] - dataframe["low"]).rolling(20, min_periods=10).mean()
        dataframe["%-pb_body_vs_atr"] = (body / (atr_20 + 1e-9)).clip(0.0, 3.0)

        # ── ГРУППА B: контекст 3 свечи ────────────────────────────────────
        for i, shift in enumerate([1, 2, 3], 1):
            h = dataframe["high"].shift(shift)
            l = dataframe["low"].shift(shift)
            o = dataframe["open"].shift(shift)
            c = dataframe["close"].shift(shift)
            r = h - l + 1e-9
            b = abs(c - o)
            uw = h - pd.concat([c, o], axis=1).max(axis=1)
            lw = pd.concat([c, o], axis=1).min(axis=1) - l
            dataframe[f"%-ctx_c{i}_color"]       = np.where(c > o, 1.0, np.where(c < o, -1.0, 0.0))
            dataframe[f"%-ctx_c{i}_body_pct"]    = (b / r).clip(0.0, 1.0)
            dataframe[f"%-ctx_c{i}_wick_dom"]    = ((lw - uw) / r).clip(-1.0, 1.0)
            dataframe[f"%-ctx_c{i}_range_ratio"] = (r / avg_range_14).clip(0.0, 5.0)

        c1_bull = (dataframe["close"].shift(1) > dataframe["open"].shift(1)).astype(float)
        c2_bull = (dataframe["close"].shift(2) > dataframe["open"].shift(2)).astype(float)
        c3_bull = (dataframe["close"].shift(3) > dataframe["open"].shift(3)).astype(float)
        dataframe["%-ctx_all_bullish"] = c1_bull * c2_bull * c3_bull
        dataframe["%-ctx_all_bearish"] = (1 - c1_bull) * (1 - c2_bull) * (1 - c3_bull)
        dataframe["%-ctx_3bar_return"] = (
            dataframe["close"].shift(1) / (dataframe["close"].shift(4) + 1e-9) - 1
        ).clip(-0.15, 0.15)
        bull_5 = sum(
            (dataframe["close"].shift(i) > dataframe["open"].shift(i)).astype(float)
            for i in range(1, 6)
        )
        dataframe["%-ctx_bull_pct_5"] = bull_5 / 5.0
        ctx_high_3 = pd.concat([dataframe["high"].shift(i) for i in range(1, 4)], axis=1).max(axis=1)
        ctx_low_3  = pd.concat([dataframe["low"].shift(i)  for i in range(1, 4)], axis=1).min(axis=1)
        dataframe["%-ctx_3bar_range_ratio"] = ((ctx_high_3 - ctx_low_3 + 1e-9) / avg_range_14).clip(0.0, 10.0)

        # ── ГРУППА C: флаг паттерна v0 ────────────────────────────────────
        safe_range_fe = dataframe["high"] - dataframe["low"] + 1e-9
        body_fe       = abs(dataframe["close"] - dataframe["open"])
        upper_wick_fe = dataframe["high"] - dataframe[["close", "open"]].max(axis=1)
        lower_wick_fe = dataframe[["close", "open"]].min(axis=1) - dataframe["low"]

        if "bullish_pin" in dataframe.columns:
            dataframe["%-is_bullish_pin"] = dataframe["bullish_pin"].astype(float)
            dataframe["%-is_bearish_pin"] = dataframe["bearish_pin"].astype(float)
        else:
            dataframe["%-is_bullish_pin"] = 0.0
            dataframe["%-is_bearish_pin"] = 0.0

        dataframe["%-pb_v0_body_pct"]          = (body_fe / safe_range_fe).clip(0.0, 1.0)
        dataframe["%-pb_v0_lower_wick_pct"]    = (lower_wick_fe / safe_range_fe).clip(0.0, 1.0)
        dataframe["%-pb_v0_upper_wick_pct"]    = (upper_wick_fe / safe_range_fe).clip(0.0, 1.0)
        dataframe["%-pb_v0_lower_upper_ratio"] = (lower_wick_fe / (upper_wick_fe + 1e-9)).clip(0.0, 10.0)
        dataframe["%-pb_v0_upper_lower_ratio"] = (upper_wick_fe / (lower_wick_fe + 1e-9)).clip(0.0, 10.0)

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════
    # ТАРГЕТЫ T4
    # ═══════════════════════════════════════════════════════════════════════

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        close = dataframe["close"]
        eps   = 1e-9
        dataframe["&-ret_4h"]  = (close.shift(-4).rolling(4).mean()   / (close + eps) - 1).clip(-0.08, 0.08).fillna(0.0)
        dataframe["&-ret_8h"]  = (close.shift(-8).rolling(8).mean()   / (close + eps) - 1).clip(-0.08, 0.08).fillna(0.0)
        dataframe["&-ret_12h"] = (close.shift(-12).rolling(12).mean() / (close + eps) - 1).clip(-0.10, 0.10).fillna(0.0)
        dataframe["&-ret_16h"] = (close.shift(-16).rolling(16).mean() / (close + eps) - 1).clip(-0.12, 0.12).fillna(0.0)
        dataframe["&-ret_20h"] = (close.shift(-20).rolling(20).mean() / (close + eps) - 1).clip(-0.15, 0.15).fillna(0.0)
        return dataframe

    # ═══════════════════════════════════════════════════════════════════════
    # СИГНАЛЫ ВХОДА
    # ═══════════════════════════════════════════════════════════════════════

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        targets = ["&-ret_4h", "&-ret_8h", "&-ret_12h", "&-ret_16h", "&-ret_20h"]
        has_ml  = (all(t in dataframe.columns for t in targets)
                   and "do_predict" in dataframe.columns)
        thr = float(self.min_return.value)

        if has_ml:
            all_long = (
                (dataframe["&-ret_4h"]  > thr) & (dataframe["&-ret_8h"]  > thr)
                & (dataframe["&-ret_12h"] > thr) & (dataframe["&-ret_16h"] > thr)
                & (dataframe["&-ret_20h"] > thr)
            )
            all_short = (
                (dataframe["&-ret_4h"]  < -thr) & (dataframe["&-ret_8h"]  < -thr)
                & (dataframe["&-ret_12h"] < -thr) & (dataframe["&-ret_16h"] < -thr)
                & (dataframe["&-ret_20h"] < -thr)
            )
            dataframe.loc[dataframe["bullish_pin"] & all_long  & (dataframe["do_predict"] == 1), "enter_long"]  = 1
            dataframe.loc[dataframe["bearish_pin"] & all_short & (dataframe["do_predict"] == 1), "enter_short"] = 1
        else:
            dataframe.loc[dataframe["bullish_pin"], "enter_long"]  = 1
            dataframe.loc[dataframe["bearish_pin"], "enter_short"] = 1

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════
    # ПОДТВЕРЖДЕНИЕ ВХОДА
    # ═══════════════════════════════════════════════════════════════════════

    def confirm_trade_entry(
        self, pair, order_type, amount, rate, time_in_force,
        current_time, entry_tag, side, **kwargs,
    ) -> bool:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return True

        last        = df.iloc[-1]
        entry_price = float(last["close"])

        if side == "long":
            sl_price = float(last["pb_low"])  * (1.0 - self.SL_OFFSET)
            risk     = entry_price - sl_price
            tp_price = entry_price + risk * self.rr_ratio.value
        else:
            sl_price = float(last["pb_high"]) * (1.0 + self.SL_OFFSET)
            risk     = sl_price - entry_price
            tp_price = entry_price - risk * self.rr_ratio.value

        if risk <= 0:
            return False

        # Flash crash guard: аномально широкий SL → пропускаем
        if entry_price > 0 and abs(entry_price - sl_price) / entry_price > self.max_sl_pct.value:
            logger.info(
                f"{pair} — пропуск flash crash: SL-дистанция "
                f"{abs(entry_price - sl_price) / entry_price:.1%} > {self.max_sl_pct.value:.1%}"
            )
            return False

        temp_key = f"{pair}_{side}_{current_time.timestamp()}"
        self.trade_data[temp_key] = {
            "entry_price": entry_price,
            "sl_price":    sl_price,
            "tp_price":    tp_price,
            "risk":        risk,
            "side":        side,
            "entry_time":  None,
        }
        return True

    # ═══════════════════════════════════════════════════════════════════════
    # ПЛЕЧО
    # ═══════════════════════════════════════════════════════════════════════

    def leverage(self, pair, current_time, current_rate, proposed_leverage,
                 max_leverage, entry_tag, side, **kwargs) -> float:
        return min(2.0, max_leverage)

    # ═══════════════════════════════════════════════════════════════════════
    # CUSTOM EXIT: только TP
    # ═══════════════════════════════════════════════════════════════════════

    def custom_exit(self, pair, trade, current_time, current_rate,
                    current_profit, **kwargs) -> Optional[str]:
        info = self.trade_data.get(trade.id)
        if info is None:
            return None
        if info.get("entry_time"):
            if 0 < (current_time - info["entry_time"]).total_seconds() < 3600:
                return None
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None
        c = df.iloc[-1]
        if not trade.is_short:
            if float(c["high"]) >= info["tp_price"]:
                return "tp_long"
        else:
            if float(c["low"]) <= info["tp_price"]:
                return "tp_short"
        return None

    def version(self) -> str:
        return "0.0.0"
