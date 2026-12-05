"""
PPRFreqAI_1h_EMA_v2 — PPR + FreqAI EMA Deviation, обновлённые фичи
====================================================================

Изменения vs v1:
  - Убран SuperTrend (CV=1.12, нестабилен)
  - Добавлено Ichimoku облако: %-dist_cloud, %-cloud_bias
  - Добавлен %-4h_adx_14 (режим тренда на 4h)
  - Итого: 19 нормализованных признаков

Фичи:
  Тренд (5):         ema20_dist, ema_cross_20_50, 4h_trend, dist_cloud, cloud_bias
  Осцилляторы (4):   rsi_14, bb_pos_20, dist_vwap, ichi_tk_diff
  Режим/Волат (4):   atr_pct_14, bb_width_20, 1d_atr_pct, 4h_adx_14
  Объём (3):         vol_spike, close_pct, body_ratio
  Контекст (3):      hour_sin, hour_cos, ppr_c1_body

Таргеты и логика входа идентичны v1 (EMA deviation ×2).
Этот класс является базой для вариантов V1–V6.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import DecimalParameter, IntParameter, IStrategy, stoploss_from_absolute

logger = logging.getLogger(__name__)


class PPRFreqAI_1h_EMA_v2(IStrategy):
    """PPR + FreqAI EMA Deviation v2: Ichimoku облако вместо SuperTrend + ADX 4h."""

    # ─────────────────────────────────────────────────────────────────────────
    # БАЗОВЫЕ ПАРАМЕТРЫ
    # ─────────────────────────────────────────────────────────────────────────

    timeframe = "1h"
    process_only_new_candles = True
    startup_candle_count: int = 200   # Ichimoku 52+26=78 + запас

    can_short = True
    position_adjustment_enable = False

    stoploss = -0.10
    minimal_roi = {"0": 100}

    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False
    use_custom_stoploss = True
    trailing_stop = False

    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }
    order_time_in_force = {"entry": "GTC", "exit": "GTC"}

    # ─────────────────────────────────────────────────────────────────────────
    # ПАРАМЕТРЫ
    # ─────────────────────────────────────────────────────────────────────────

    SL_OFFSET: float = 0.001

    rr_ratio = DecimalParameter(1.5, 3.0, default=2.0, decimals=1, space="sell")

    min_return = DecimalParameter(0.001, 0.02, default=0.001, decimals=4, space="buy")

    max_trade_hours = IntParameter(
        low=4, high=40, default=28, step=1, space="sell", optimize=True, load=True
    )

    plot_config = {
        "main_plot": {},
        "subplots": {
            "PPR": {
                "ppr_long_mark":  {"color": "green", "type": "bar"},
                "ppr_short_mark": {"color": "red",   "type": "bar"},
            },
            "ML": {
                "&-target_ema20_8h":  {"color": "#42a5f5"},
                "&-target_ema50_16h": {"color": "#ef5350"},
            },
        },
    }

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        self.trade_data: Dict[Any, Dict[str, Any]] = {}

    # ─────────────────────────────────────────────────────────────────────────
    # ИНФОРМАЦИОННЫЕ ПАРЫ
    # ─────────────────────────────────────────────────────────────────────────

    def informative_pairs(self) -> list:
        return [(pair, "4h") for pair in self.dp.current_whitelist()]

    # ─────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING (expand_all / expand_basic отключены)
    # ─────────────────────────────────────────────────────────────────────────

    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        return dataframe

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """ВАЖНО: сигнатура metadata: dict обязательна — без неё FreqAI молча игнорирует метод."""
        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING — standard (19 нормализованных признаков)
    # ─────────────────────────────────────────────────────────────────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        19 нормализованных признаков — все relative/ratio, диапазон ≈ [-0.15, 0.15] или [0, 1].

        Тренд (5):       ema20_dist, ema_cross_20_50, 4h_trend, dist_cloud, cloud_bias
        Осцилляторы (4): rsi_14, bb_pos_20, dist_vwap, ichi_tk_diff
        Режим/Волат (4): atr_pct_14, bb_width_20, 1d_atr_pct, 4h_adx_14
        Объём (3):       vol_spike, close_pct, body_ratio
        Контекст (3):    hour_sin, hour_cos, ppr_c1_body
        """
        if dataframe.empty:
            return dataframe

        c   = dataframe["close"]
        eps = 1e-9

        # ── 1. ТРЕНД (1h) ────────────────────────────────────────────────────
        ema20 = ta.EMA(dataframe, timeperiod=20)
        ema50 = ta.EMA(dataframe, timeperiod=50)

        dataframe["%-ema20_dist"]      = ((c - ema20) / (c + eps)).clip(-0.15, 0.15)
        dataframe["%-ema_cross_20_50"] = ((ema20 - ema50) / (c + eps)).clip(-0.15, 0.15)

        # ── 2. ТРЕНД (4h) через DataProvider ─────────────────────────────────
        pair  = metadata.get("pair", "")
        h4_df = self.dp.get_pair_dataframe(pair, "4h")
        if not h4_df.empty:
            h4     = h4_df.copy()
            h4_e20 = ta.EMA(h4, timeperiod=20)
            h4_e50 = ta.EMA(h4, timeperiod=50)

            # Тренд-режим: 0.0=медвежий, 0.5=нейтральный, 1.0=бычий
            h4["%-4h_trend"] = np.where(
                h4["close"] > h4_e20,
                np.where(h4["close"] > h4_e50, 1.0, 0.5),
                0.0,
            )
            # ADX(14): сила тренда [0, 1] (нормализован /100)
            h4["%-4h_adx_14"] = ta.ADX(h4, timeperiod=14) / 100.0

            h4_cols = ["date", "%-4h_trend", "%-4h_adx_14"]
            dataframe = pd.merge_asof(
                dataframe.sort_values("date"),
                h4[h4_cols].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
            for col in h4_cols[1:]:
                dataframe[col] = dataframe[col].fillna(0.0)
        else:
            dataframe["%-4h_trend"]  = 0.0
            dataframe["%-4h_adx_14"] = 0.0

        # ── 3. ИШИМОКУ (полный: TK-diff + облако) ───────────────────────────
        tenkan = (
            dataframe["high"].rolling(9).max() + dataframe["low"].rolling(9).min()
        ) / 2.0
        kijun  = (
            dataframe["high"].rolling(26).max() + dataframe["low"].rolling(26).min()
        ) / 2.0

        # TK-diff: разница линий Тенкан и Киджун (краткосрочный vs среднесрочный)
        dataframe["%-ichi_tk_diff"] = ((tenkan - kijun) / (c + eps)).clip(-0.1, 0.1)

        # Облако Ишимоку (Senkou A и B сдвинуты на 26 баров вперёд)
        senkou_a = ((tenkan + kijun) / 2.0).shift(26)
        senkou_b = (
            (dataframe["high"].rolling(52).max() + dataframe["low"].rolling(52).min()) / 2.0
        ).shift(26)
        cloud_top = pd.concat([senkou_a, senkou_b], axis=1).max(axis=1)
        cloud_bot = pd.concat([senkou_a, senkou_b], axis=1).min(axis=1)

        # Дистанция от центра облака: >0 = выше облака (бычий), <0 = ниже (медвежий)
        cloud_mid = (cloud_top + cloud_bot) / 2.0
        dataframe["%-dist_cloud"] = ((c - cloud_mid) / (c + eps)).clip(-0.15, 0.15)

        # Уклон/тип облака: >0 = бычье (senkou_a > senkou_b), <0 = медвежье
        dataframe["%-cloud_bias"] = ((senkou_a - senkou_b) / (c + eps)).clip(-0.10, 0.10)

        # ── 4. ОСЦИЛЛЯТОРЫ / MEAN-REVERSION ──────────────────────────────────
        dataframe["%-rsi_14"]    = ta.RSI(dataframe, timeperiod=14) / 100.0

        bb = ta.BBANDS(dataframe, timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
        dataframe["%-bb_pos_20"] = (
            (c - bb["lowerband"]) / (bb["upperband"] - bb["lowerband"] + eps)
        ).clip(0.0, 1.0)

        typical = (dataframe["high"] + dataframe["low"] + c) / 3.0
        vwap20  = (
            (typical * dataframe["volume"]).rolling(20, min_periods=5).sum()
            / (dataframe["volume"].rolling(20, min_periods=5).sum() + eps)
        )
        dataframe["%-dist_vwap"] = ((c - vwap20) / (c + eps)).clip(-0.15, 0.15)

        # ── 5. ВОЛАТИЛЬНОСТЬ ──────────────────────────────────────────────────
        dataframe["%-atr_pct_14"]  = (ta.ATR(dataframe, timeperiod=14) / (c + eps)).clip(0.0, 0.1)
        dataframe["%-bb_width_20"] = (
            (bb["upperband"] - bb["lowerband"]) / (bb["middleband"] + eps)
        ).clip(0.0, 0.2)

        # Дневная волатильность (ресэмплинг из 1h — dp("1d") всегда пуст)
        d = (
            dataframe[["date", "open", "high", "low", "close", "volume"]]
            .set_index("date").resample("D")
            .agg({"open": "first", "high": "max", "low": "min",
                  "close": "last", "volume": "sum"})
            .dropna().reset_index()
        )
        if not d.empty:
            d["%-1d_atr_pct"] = (ta.ATR(d, timeperiod=14) / (d["close"] + eps)).clip(0.0, 0.15)
            dataframe = pd.merge_asof(
                dataframe.sort_values("date"),
                d[["date", "%-1d_atr_pct"]].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
            dataframe["%-1d_atr_pct"] = dataframe["%-1d_atr_pct"].fillna(0.0)
        else:
            dataframe["%-1d_atr_pct"] = 0.0

        # ── 6. ОБЪЁМ / МИКРОСТРУКТУРА ─────────────────────────────────────────
        vol_ma20 = dataframe["volume"].rolling(20, min_periods=5).mean() + eps
        dataframe["%-vol_spike"]  = (dataframe["volume"] / vol_ma20).clip(0.0, 10.0)
        dataframe["%-close_pct"]  = dataframe["close"].pct_change().clip(-0.2, 0.2).fillna(0.0)
        candle_range = dataframe["high"] - dataframe["low"] + eps
        body         = abs(dataframe["close"] - dataframe["open"])
        dataframe["%-body_ratio"] = (body / candle_range).clip(0.0, 1.0)

        # ── 7. КОНТЕКСТ ───────────────────────────────────────────────────────
        hour = dataframe["date"].dt.hour.astype(float)
        dataframe["%-hour_sin"]    = np.sin(hour * 2.0 * np.pi / 24.0)
        dataframe["%-hour_cos"]    = np.cos(hour * 2.0 * np.pi / 24.0)

        c1_rng                     = dataframe["high"].shift(1) - dataframe["low"].shift(1) + eps
        c1_body                    = abs(dataframe["close"].shift(1) - dataframe["open"].shift(1))
        dataframe["%-ppr_c1_body"] = (c1_body / c1_rng).clip(0.0, 1.0)

        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # ТАРГЕТ: FUTURE EMA DEVIATION (идентичен v1)
    # ─────────────────────────────────────────────────────────────────────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        EMA20 через 8h и EMA50 через 16h — предсказываем сглаженный тренд.
        Диапазон clip(-0.05, 0.05) → таргет в [-5%, +5%].
        """
        close = dataframe["close"]
        eps   = 1e-9
        ema20 = ta.EMA(dataframe, timeperiod=20)
        ema50 = ta.EMA(dataframe, timeperiod=50)

        dataframe["&-target_ema20_8h"] = (
            (ema20.shift(-8) - close) / (close + eps)
        ).clip(-0.05, 0.05)

        dataframe["&-target_ema50_16h"] = (
            (ema50.shift(-16) - close) / (close + eps)
        ).clip(-0.05, 0.05)

        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # ИНДИКАТОРЫ + PPR ПАТТЕРН
    # ─────────────────────────────────────────────────────────────────────────

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe

        dataframe["prev_high"]  = dataframe["high"].shift(1)
        dataframe["prev_low"]   = dataframe["low"].shift(1)
        dataframe["prev_open"]  = dataframe["open"].shift(1)
        dataframe["prev_close"] = dataframe["close"].shift(1)
        dataframe["prev2_high"] = dataframe["high"].shift(2)
        dataframe["prev2_low"]  = dataframe["low"].shift(2)

        dataframe["ppr_long"] = (
            (dataframe["prev_close"]  < dataframe["prev_open"])
            & (dataframe["prev_low"]  < dataframe["prev2_low"])
            & (dataframe["close"]     > dataframe["open"])
            & (dataframe["close"]     > dataframe["prev_high"])
            & (dataframe["low"]       >= dataframe["prev_low"])
        )
        dataframe["ppr_short"] = (
            (dataframe["prev_close"]  > dataframe["prev_open"])
            & (dataframe["prev_high"] > dataframe["prev2_high"])
            & (dataframe["close"]     < dataframe["open"])
            & (dataframe["close"]     < dataframe["prev_low"])
            & (dataframe["high"]      <= dataframe["prev_high"])
        )
        dataframe["ppr_long_mark"]  = np.where(dataframe["ppr_long"],  1, 0)
        dataframe["ppr_short_mark"] = np.where(dataframe["ppr_short"], 1, 0)

        dataframe = self.freqai.start(dataframe, metadata, self)

        # FreqAI удаляет %-колонки из выходного df, поэтому вычисляем
        # вспомогательные колонки для V1/V2/V5 ПОСЛЕ freqai.start()
        dataframe = self._add_filter_cols(dataframe, metadata)

        return dataframe

    def _add_filter_cols(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Добавляет adx_4h и atr_1d после FreqAI.
        Используется в V1/V2/V5 как фильтры входа.
        """
        eps  = 1e-9
        pair = metadata.get("pair", "")

        # 4h ADX /100 → [0, 1]
        h4 = self.dp.get_pair_dataframe(pair, "4h")
        if not h4.empty:
            h4 = h4.copy()
            h4["adx_4h"] = ta.ADX(h4, timeperiod=14) / 100.0
            dataframe = pd.merge_asof(
                dataframe.sort_values("date"),
                h4[["date", "adx_4h"]].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
            dataframe["adx_4h"] = dataframe["adx_4h"].fillna(0.0)
        else:
            dataframe["adx_4h"] = 0.0

        # 1d ATR % (ресэмплинг из 1h)
        d = (
            dataframe[["date", "open", "high", "low", "close", "volume"]]
            .set_index("date").resample("D")
            .agg({"open": "first", "high": "max", "low": "min",
                  "close": "last", "volume": "sum"})
            .dropna().reset_index()
        )
        if not d.empty:
            d["atr_1d"] = (ta.ATR(d, timeperiod=14) / (d["close"] + eps)).clip(0.0, 0.15)
            dataframe = pd.merge_asof(
                dataframe.sort_values("date"),
                d[["date", "atr_1d"]].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
            dataframe["atr_1d"] = dataframe["atr_1d"].fillna(0.0)
        else:
            dataframe["atr_1d"] = 0.0

        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ ВХОДА — базовая логика (идентична v1)
    # ─────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Базовый вход: оба EMA-таргета согласованы > min_return.
        Переопределяется в V1–V6 для добавления дополнительных фильтров.
        """
        t_fast = "&-target_ema20_8h"
        t_slow = "&-target_ema50_16h"
        has_ml = (
            t_fast in dataframe.columns
            and t_slow in dataframe.columns
            and "do_predict" in dataframe.columns
        )

        if has_ml:
            thr = float(self.min_return.value)
            dataframe.loc[
                dataframe["ppr_long"]
                & (dataframe[t_fast] > thr)
                & (dataframe[t_slow] > thr)
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short"]
                & (dataframe[t_fast] < -thr)
                & (dataframe[t_slow] < -thr)
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"]  = 0
        dataframe["exit_short"] = 0
        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # TRADE LIFECYCLE (идентично v1)
    # ─────────────────────────────────────────────────────────────────────────

    def custom_entry_price(
        self, pair: str, trade: Optional["Trade"], current_time: datetime,
        proposed_rate: float, entry_tag: Optional[str], side: str, **kwargs,
    ) -> float:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        return float(df.iloc[-1]["close"]) if not df.empty else proposed_rate

    def confirm_trade_entry(
        self, pair: str, order_type: str, amount: float, rate: float,
        time_in_force: str, current_time: datetime, entry_tag: Optional[str],
        side: str, **kwargs,
    ) -> bool:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return False
        last        = df.iloc[-1]
        entry_price = float(last["close"])
        if side == "long":
            sl_price = float(last["prev_low"])  * (1.0 - self.SL_OFFSET)
            risk     = entry_price - sl_price
            tp_price = entry_price + risk * self.rr_ratio.value
        else:
            sl_price = float(last["prev_high"]) * (1.0 + self.SL_OFFSET)
            risk     = sl_price - entry_price
            tp_price = entry_price - risk * self.rr_ratio.value
        if risk <= 0:
            return False
        temp_key = f"{pair}_{side}_{current_time.timestamp()}"
        self.trade_data[temp_key] = {
            "entry_price": entry_price, "sl_price": sl_price,
            "tp_price": tp_price, "risk": risk, "side": side, "entry_time": None,
        }
        logger.info("[EMAv2] %s %s: entry=%.5f sl=%.5f tp=%.5f", pair, side, entry_price, sl_price, tp_price)
        return True

    def check_entry_timeout(
        self, pair: str, trade: "Trade", order: Any, current_time: datetime,
        entry_tag: Optional[str] = None, **kwargs,
    ) -> bool:
        return (current_time - trade.open_date_utc).total_seconds() > 4 * 3600

    def order_filled(
        self, pair: str, trade: "Trade", order: Any, current_time: datetime, **kwargs,
    ) -> None:
        side = "long" if not trade.is_short else "short"
        for key, data in list(self.trade_data.items()):
            if isinstance(key, str) and key.startswith(f"{pair}_{side}_"):
                data["entry_time"] = trade.open_date_utc
                self.trade_data[trade.id] = data
                del self.trade_data[key]
                break

    def custom_stoploss(
        self, pair: str, trade: "Trade", current_time: datetime,
        current_rate: float, current_profit: float, after_fill: bool, **kwargs,
    ) -> Optional[float]:
        """return None = применяем stoploss = -0.10 из конфига."""
        info = self.trade_data.get(trade.id)
        if info is None:
            return None
        return stoploss_from_absolute(
            info["sl_price"], current_rate=current_rate,
            is_short=trade.is_short, leverage=trade.leverage,
        )

    def custom_exit(
        self, pair: str, trade: "Trade", current_time: datetime,
        current_rate: float, current_profit: float, **kwargs,
    ) -> Optional[str]:
        duration_h = (current_time - trade.open_date_utc).total_seconds() / 3600.0
        if duration_h >= float(self.max_trade_hours.value):
            logger.info("[EMAv2] %s: time_exit после %.1fh", pair, duration_h)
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
        if not trade.is_short:
            if float(last["high"]) >= info["tp_price"]:
                return "tp_long"
        else:
            if float(last["low"]) <= info["tp_price"]:
                return "tp_short"
        return None

    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        stale = [
            key for key in list(self.trade_data.keys())
            if isinstance(key, str)
            and current_time.timestamp() - float(key.rsplit("_", 1)[-1]) > 86400
        ]
        for key in stale:
            self.trade_data.pop(key, None)
