"""
ExtremaFreqAI_CT — Confirmed Turn: вход после подтверждённого разворота,
структурный стоп под свингом, TP к уровню, перенос в безубыток.
=====================================================================

Решает проблему «нож обновляет экстремум и выбивает стоп»: НЕ ловим нож,
а входим ПОСЛЕ подтверждения, что экстремум уже позади.

ВХОД (подтверждённый разворот):
  long  = (pred < -thr) & (pred растёт: pred[t] > pred[t-1]) & (close[t] > close[t-1]) & do_predict
  short = (pred > +thr) & (pred падает) & (close[t] < close[t-1]) & do_predict
  Кривая самой модели как триггер: входим, когда score развернулся от экстремума,
  + цена тикнула в сторону входа. Отсекает «ещё падает/растёт».

СТОП (структурный, тугой, но не выбиваемый шумом):
  long:  SL = min(low за sl_lookback баров) − 0.15×ATR   (за подтверждённым свинг-лоу)
  При этом не шире 2×ATR (катастроф-кап). Перенос в БУ после +1×ATR в плюс.

TP (к следующему уровню, не фикс):
  long:  TP = max(high за tp_lookback баров)  (ближайшее сопротивление),
         но не ближе entry + 1×ATR; fallback entry + 2×ATR если уровня выше нет.
  → R:R задаётся дистанцией свинг-лоу → сопротивление, обычно > 2.

ФИЧИ (min6 — победители прошлых прогонов): rsi_14, macd_hist,
  dist_frac_l, dist_frac_h, dist_roll24l, dist_roll24h.
Таргет extrema_smoothed order=12. Выход по времени = max_trade_hours.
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
EPS = 1e-9


class ExtremaFreqAI_CT(IStrategy):
    timeframe = "1h"
    process_only_new_candles = True
    startup_candle_count: int = 250
    can_short = True
    position_adjustment_enable = False
    stoploss = -0.10
    minimal_roi = {"0": 100}
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False
    use_custom_stoploss = True
    trailing_stop = False

    order_types = {"entry": "market", "exit": "limit", "stoploss": "market", "stoploss_on_exchange": False}
    order_time_in_force = {"entry": "GTC", "exit": "GTC"}

    # Параметры стопа/тейка
    sl_lookback = IntParameter(3, 10, default=5, space="sell")        # окно свинг-лоу для SL
    sl_buffer_atr = DecimalParameter(0.0, 0.5, default=0.15, decimals=2, space="sell")
    sl_cap_atr = DecimalParameter(1.5, 3.0, default=2.0, decimals=1, space="sell")  # катастроф-кап
    tp_lookback = IntParameter(24, 72, default=48, space="sell")      # окно для уровня-цели
    tp_min_atr = DecimalParameter(0.5, 2.0, default=1.0, decimals=1, space="sell")  # мин. награда
    be_trigger_atr = DecimalParameter(0.5, 2.0, default=1.0, decimals=1, space="sell")  # перенос в БУ
    extrema_threshold = DecimalParameter(0.10, 0.70, default=0.40, decimals=2, space="buy")
    max_trade_hours = IntParameter(4, 48, default=28, step=4, space="sell", optimize=True, load=True)

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        self.trade_data: Dict[Any, Dict[str, Any]] = {}

    def informative_pairs(self) -> list:
        return []

    def feature_engineering_expand_all(self, dataframe, period, metadata, **kwargs):
        return dataframe

    def feature_engineering_expand_basic(self, dataframe, metadata, **kwargs):
        return dataframe

    def feature_engineering_standard(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        """min6 — победители прошлых прогонов: rsi_14, macd_hist, frac_l/h, roll24l/h."""
        if dataframe.empty:
            return dataframe
        c, h, l = dataframe["close"], dataframe["high"], dataframe["low"]
        atr = ta.ATR(dataframe, timeperiod=14)
        dataframe["%-rsi_14"] = (ta.RSI(dataframe, timeperiod=14) / 100.0).fillna(0.5)
        macd = ta.MACD(dataframe, fastperiod=12, slowperiod=26, signalperiod=9)
        dataframe["%-macd_hist"] = (macd["macdhist"] / (c + EPS)).clip(-0.05, 0.05).fillna(0.0)
        # фракталы (lookahead-safe, .shift(2))
        frac_lo = (l < l.shift(1)) & (l < l.shift(2)) & (l < l.shift(-1)) & (l < l.shift(-2))
        frac_hi = (h > h.shift(1)) & (h > h.shift(2)) & (h > h.shift(-1)) & (h > h.shift(-2))
        fl = l.where(frac_lo).shift(2).ffill()
        fh = h.where(frac_hi).shift(2).ffill()
        dataframe["%-dist_frac_l"] = ((c - fl) / (atr + EPS)).clip(-30, 30).fillna(0.0)
        dataframe["%-dist_frac_h"] = ((fh - c) / (atr + EPS)).clip(-30, 30).fillna(0.0)
        dataframe["%-dist_roll24l"] = ((c - l.rolling(25).min()) / (atr + EPS)).clip(-30, 30).fillna(0.0)
        dataframe["%-dist_roll24h"] = ((h.rolling(25).max() - c) / (atr + EPS)).clip(-30, 30).fillna(0.0)
        return dataframe

    def set_freqai_targets(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        from scipy.signal import argrelextrema
        from scipy.ndimage import gaussian_filter1d
        _fp = self.freqai_info.get("target_params", {}) if hasattr(self, "freqai_info") else {}
        order = int(_fp.get("order", 12))
        lows, highs = dataframe["low"].values, dataframe["high"].values
        n = len(dataframe)
        labels = np.zeros(n, dtype=float)
        labels[argrelextrema(lows, np.less_equal, order=order)[0]] = -1.0
        labels[argrelextrema(highs, np.greater_equal, order=order)[0]] = +1.0
        sigma = max(1.0, order / 4.0)
        sm = gaussian_filter1d(labels, sigma=sigma)
        pos = np.where(sm > 0, sm, 0.0); neg = np.where(sm < 0, sm, 0.0)
        mp = pos.max() if pos.size else 0.0; mn = abs(neg.min()) if neg.size else 0.0
        if mp > 0: pos = pos / mp
        if mn > 0: neg = neg / mn
        extrema = pos + neg; extrema[:order] = 0.0
        dataframe["&-extrema"] = extrema.astype(np.float32)
        return dataframe

    def leverage(self, pair, current_time, current_rate, proposed_leverage, max_leverage, entry_tag, side, **kwargs) -> float:
        try:
            lev = float(self.config.get("freqai", {}).get("trade_leverage", 1.0))
        except Exception:
            lev = 1.0
        return min(lev, max_leverage)

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe
        dataframe["atr14"] = ta.ATR(dataframe, timeperiod=14)
        if self.config.get("freqai", {}).get("enabled", False):
            dataframe = self.freqai.start(dataframe, metadata, self)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Подтверждённый разворот: score развернулся от экстремума + цена тикнула."""
        if "&-extrema" not in dataframe.columns or "do_predict" not in dataframe.columns:
            return dataframe
        thr = float(self.config.get("freqai", {}).get("extrema_threshold", self.extrema_threshold.value))
        pred = dataframe["&-extrema"]
        c = dataframe["close"]
        dp = dataframe["do_predict"] == 1
        # long: score был у минимума и начал расти + цена вверх
        dataframe.loc[
            (pred < -thr) & (pred > pred.shift(1)) & (c > c.shift(1)) & dp, "enter_long"
        ] = 1
        dataframe.loc[
            (pred > +thr) & (pred < pred.shift(1)) & (c < c.shift(1)) & dp, "enter_short"
        ] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"] = 0
        dataframe["exit_short"] = 0
        return dataframe

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs) -> bool:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return False
        sig = df.iloc[-1]
        entry = float(rate)
        atr = float(sig.get("atr14", 0.0))
        if not np.isfinite(atr) or atr <= 0:
            return False

        sl_lb = int(self.sl_lookback.value); tp_lb = int(self.tp_lookback.value)
        buf = float(self.sl_buffer_atr.value) * atr
        cap = float(self.sl_cap_atr.value) * atr
        tp_min = float(self.tp_min_atr.value) * atr

        if side == "long":
            swing_low = float(df["low"].iloc[-sl_lb:].min())
            sl_price = max(swing_low - buf, entry - cap)       # не шире cap
            resistance = float(df["high"].iloc[-tp_lb:-1].max()) if len(df) > tp_lb else entry + 2 * atr
            tp_price = resistance if resistance > entry + tp_min else entry + 2.0 * atr
            risk = entry - sl_price
        else:
            swing_high = float(df["high"].iloc[-sl_lb:].max())
            sl_price = min(swing_high + buf, entry + cap)
            support = float(df["low"].iloc[-tp_lb:-1].min()) if len(df) > tp_lb else entry - 2 * atr
            tp_price = support if support < entry - tp_min else entry - 2.0 * atr
            risk = sl_price - entry

        if risk <= 0:
            return False
        self.trade_data[f"{pair}_{side}_{current_time.timestamp()}"] = {
            "entry": entry, "sl_price": sl_price, "tp_price": tp_price,
            "atr": atr, "side": side, "entry_time": None, "be_done": False,
        }
        return True

    def order_filled(self, pair, trade, order, current_time, **kwargs) -> None:
        side = "long" if not trade.is_short else "short"
        for key, data in list(self.trade_data.items()):
            if isinstance(key, str) and key.startswith(f"{pair}_{side}_"):
                data["entry_time"] = trade.open_date_utc
                self.trade_data[trade.id] = data
                del self.trade_data[key]
                break

    def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs) -> Optional[float]:
        info = self.trade_data.get(trade.id)
        if info is None:
            return None
        entry, atr = info["entry"], info["atr"]
        be_trig = float(self.be_trigger_atr.value) * atr
        sl = info["sl_price"]
        # Перенос в безубыток после +be_trigger в плюс
        if not trade.is_short and current_rate >= entry + be_trig:
            sl = max(sl, entry)
        elif trade.is_short and current_rate <= entry - be_trig:
            sl = min(sl, entry)
        return stoploss_from_absolute(sl, current_rate=current_rate, is_short=trade.is_short, leverage=trade.leverage)

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs) -> Optional[str]:
        if (current_time - trade.open_date_utc).total_seconds() / 3600.0 >= float(self.max_trade_hours.value):
            return "time_exit"
        info = self.trade_data.get(trade.id)
        if info is None:
            return None
        if info.get("entry_time") and 0 < (current_time - info["entry_time"]).total_seconds() < 3600:
            return None
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None
        last = df.iloc[-1]
        if not trade.is_short and float(last["high"]) >= info["tp_price"]:
            return "tp_level_long"
        if trade.is_short and float(last["low"]) <= info["tp_price"]:
            return "tp_level_short"
        return None

    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        stale = [k for k in list(self.trade_data.keys())
                 if isinstance(k, str) and current_time.timestamp() - float(k.rsplit("_", 1)[-1]) > 86400]
        for k in stale:
            self.trade_data.pop(k, None)
