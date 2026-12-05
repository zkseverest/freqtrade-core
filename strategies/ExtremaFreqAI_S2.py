"""
ExtremaFreqAI_S2 — Extrema Regression + FreqAI, ГИБРИД: ML-сигнал И разворотный паттерн
=========================================================================================

Вариант S2 матрицы extrema (2026-05-26). Отличие от S1 — фильтр входа по паттерну:

  enter_long  = (&-extrema < -threshold) & do_predict & bullish_reversal
  enter_short = (&-extrema > +threshold) & do_predict & bearish_reversal

  bullish_reversal = ppr_long ∨ pinbar_long(hammer) ∨ outside_bar_long
  bearish_reversal = ppr_short ∨ pinbar_short(star) ∨ outside_bar_short

Паттерны встроены inline (в FreqAI-контейнере нет analytics/signals) — формулы 1:1
из analytics/signals/{ppr,pinbar,outside_bar}_{long,short}.py.

Выход и риск — как в S1: SL = entry ∓ SL_ATR_MULT×ATR14, TP = entry ± TP_ATR_MULT×ATR14,
time_exit = max_trade_hours. Таргет extrema_smoothed signed [-1,+1], order=12.
Фича-сет через config.freqai.feature_set ∈ {"rc","re"}.

Гипотеза (контроль из плана): паттерн-фильтр снижает DD vs чистый ML-only (S1),
ценой меньшего числа сделок.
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


# ── Разворотные паттерны (1:1 из analytics/signals) ───────────────────────────

def _ppr_long(h, l, c, o) -> pd.Series:
    return ((c.shift(1) < o.shift(1)) & (l.shift(1) < l.shift(2)) & (c > o)
            & (c > h.shift(1)) & (l >= l.shift(1)))


def _ppr_short(h, l, c, o) -> pd.Series:
    return ((c.shift(1) > o.shift(1)) & (h.shift(1) > h.shift(2)) & (c < o)
            & (c < l.shift(1)) & (h <= h.shift(1)))


def _pinbar_long(o, h, l, c) -> pd.Series:
    body = (c - o).abs()
    body_low = pd.concat([o, c], axis=1).min(axis=1)
    body_high = pd.concat([o, c], axis=1).max(axis=1)
    lower_wick = body_low - l
    upper_wick = h - body_high
    rng = (h - l).replace(0, np.nan)
    return ((body > 0) & (lower_wick >= 2.0 * body) & (lower_wick >= 2.0 * upper_wick)
            & ((body / rng) >= 0.05)).fillna(False)


def _pinbar_short(o, h, l, c) -> pd.Series:
    body = (c - o).abs()
    body_low = pd.concat([o, c], axis=1).min(axis=1)
    body_high = pd.concat([o, c], axis=1).max(axis=1)
    lower_wick = body_low - l
    upper_wick = h - body_high
    rng = (h - l).replace(0, np.nan)
    return ((body > 0) & (upper_wick >= 2.0 * body) & (upper_wick >= 2.0 * lower_wick)
            & ((body / rng) >= 0.05)).fillna(False)


def _outside_long(h, l, c) -> pd.Series:
    return (h > h.shift(1)) & (l < l.shift(1)) & (c > h.shift(1))


def _outside_short(h, l, c) -> pd.Series:
    return (h > h.shift(1)) & (l < l.shift(1)) & (c < l.shift(1))


class ExtremaFreqAI_S2(IStrategy):
    """Extrema regressor + FreqAI, гибрид ML+паттерн, SL=1×ATR / TP=2×ATR."""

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

    order_types = {
        "entry": "market",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }
    order_time_in_force = {"entry": "GTC", "exit": "GTC"}

    sl_atr_mult = DecimalParameter(0.5, 2.0, default=1.0, decimals=1, space="sell")
    tp_atr_mult = DecimalParameter(1.5, 3.0, default=2.0, decimals=1, space="sell")
    extrema_threshold = DecimalParameter(0.10, 0.70, default=0.30, decimals=2, space="buy")
    max_trade_hours = IntParameter(4, 36, default=28, step=4, space="sell", optimize=True, load=True)

    plot_config = {
        "main_plot": {},
        "subplots": {"Extrema_pred": {"&-extrema": {"color": "#1e88e5"}}},
    }

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        self.trade_data: Dict[Any, Dict[str, Any]] = {}

    def informative_pairs(self) -> list:
        return []

    # ── Feature engineering (идентично S1) ────────────────────────────────────
    def feature_engineering_expand_all(self, dataframe, period, metadata, **kwargs):
        return dataframe

    def feature_engineering_expand_basic(self, dataframe, metadata, **kwargs):
        return dataframe

    def feature_engineering_standard(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        if dataframe.empty:
            return dataframe
        fset = str(self.config.get("freqai", {}).get("feature_set", "re")).lower()
        c, h, l, o, v = (dataframe["close"], dataframe["high"], dataframe["low"],
                         dataframe["open"], dataframe["volume"])
        eps = 1e-9
        atr14 = (h - l).rolling(14, min_periods=5).mean() + eps

        dataframe["%-roc_10"] = ta.ROC(dataframe, timeperiod=10).clip(-30.0, 30.0).fillna(0.0)
        macd_df = ta.MACD(dataframe, fastperiod=12, slowperiod=26, signalperiod=9)
        dataframe["%-macd_hist"] = (macd_df["macdhist"] / (c + eps)).clip(-0.05, 0.05).fillna(0.0)
        dataframe["%-dmn_14"] = (ta.MINUS_DI(dataframe, timeperiod=14) / 100.0).clip(0.0, 1.0).fillna(0.0)
        dataframe["%-mfi_14"] = (ta.MFI(dataframe, timeperiod=14) / 100.0).clip(0.0, 1.0).fillna(0.5)
        past_low_8 = l.rolling(9, min_periods=4).min()
        dataframe["%-dist_to_low_8"] = ((c - past_low_8) / atr14).clip(0.0, 30.0).fillna(0.0)
        past_low_16 = l.rolling(17, min_periods=6).min()
        dataframe["%-dist_to_low_16"] = ((c - past_low_16) / atr14).clip(0.0, 30.0).fillna(0.0)
        past_high_8 = h.rolling(9, min_periods=4).max()
        dataframe["%-dist_to_high_8"] = ((past_high_8 - c) / atr14).clip(0.0, 30.0).fillna(0.0)
        dataframe["%-willr_28"] = (ta.WILLR(dataframe, timeperiod=28) / 100.0).clip(-1.0, 0.0).fillna(-0.5)
        sign = np.sign(c - c.shift(1)).fillna(0)
        streak = sign.groupby((sign != sign.shift()).cumsum()).cumsum()
        dataframe["%-streak"] = streak.clip(-15.0, 15.0)
        dataframe["%-cum_ret_50"] = c.pct_change(50).clip(-0.5, 0.5).fillna(0.0)

        if fset == "re":
            dataframe["%-macd"] = (macd_df["macd"] / (c + eps)).clip(-0.1, 0.1).fillna(0.0)
            dataframe["%-mfi_28"] = (ta.MFI(dataframe, timeperiod=28) / 100.0).clip(0.0, 1.0).fillna(0.5)
            past_low_24 = l.rolling(25, min_periods=10).min()
            dataframe["%-dist_to_low_24"] = ((c - past_low_24) / atr14).clip(0.0, 30.0).fillna(0.0)
            past_high_120 = h.rolling(121, min_periods=40).max()
            dataframe["%-dist_to_high_120"] = ((past_high_120 - c) / atr14).clip(0.0, 30.0).fillna(0.0)
            signed_vol = v * np.sign(c - o)
            dataframe["%-cvd_rel_20"] = (
                signed_vol.rolling(20).sum() / (v.rolling(20).sum() + eps)
            ).clip(-1.0, 1.0).fillna(0.0)
            dataframe["%-cum_ret_3"] = c.pct_change(3).clip(-0.2, 0.2).fillna(0.0)
            ema200 = ta.EMA(dataframe, timeperiod=200)
            dataframe["%-ema_dist_200"] = ((c - ema200) / (c + eps)).clip(-0.5, 0.5).fillna(0.0)

        # ── ex_lv (compact rc + выжившие уровни из FL, +6 фич) ───────────────
        if fset == "lv":
            per = pd.to_datetime(dataframe["date"]).dt.to_period("D")
            gh = h.groupby(per).max()
            gl = l.groupby(per).min()
            pdh = per.map(gh.shift(1)); pdh.index = dataframe.index
            pdl = per.map(gl.shift(1)); pdl.index = dataframe.index
            dataframe["%-dist_pdh"] = ((c - pdh) / atr14).clip(-30.0, 30.0).fillna(0.0)
            dataframe["%-dist_pdl"] = ((c - pdl) / atr14).clip(-30.0, 30.0).fillna(0.0)
            fh = (h > h.shift(1)) & (h > h.shift(2)) & (h > h.shift(-1)) & (h > h.shift(-2))
            fl_ = (l < l.shift(1)) & (l < l.shift(2)) & (l < l.shift(-1)) & (l < l.shift(-2))
            frac_h = h.where(fh).shift(2).ffill()
            frac_l = l.where(fl_).shift(2).ffill()
            dataframe["%-dist_frac_h"] = ((c - frac_h) / atr14).clip(-30.0, 30.0).fillna(0.0)
            dataframe["%-dist_frac_l"] = ((c - frac_l) / atr14).clip(-30.0, 30.0).fillna(0.0)
            dataframe["%-dist_roll24h"] = ((c - h.rolling(25, min_periods=10).max()) / atr14).clip(-30.0, 30.0).fillna(0.0)
            dataframe["%-dist_roll24l"] = ((c - l.rolling(25, min_periods=10).min()) / atr14).clip(-30.0, 30.0).fillna(0.0)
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
        pos = np.where(sm > 0, sm, 0.0)
        neg = np.where(sm < 0, sm, 0.0)
        max_pos = pos.max() if pos.size else 0.0
        min_neg = abs(neg.min()) if neg.size else 0.0
        if max_pos > 0:
            pos = pos / max_pos
        if min_neg > 0:
            neg = neg / min_neg
        extrema = pos + neg
        extrema[:order] = 0.0
        dataframe["&-extrema"] = extrema.astype(np.float32)
        return dataframe

    def leverage(self, pair, current_time, current_rate, proposed_leverage,
                 max_leverage, entry_tag, side, **kwargs) -> float:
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

    # ── Вход: ML И разворотный паттерн ────────────────────────────────────────
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if "&-extrema" not in dataframe.columns or "do_predict" not in dataframe.columns:
            return dataframe
        # Порог можно переопределить из конфига (для sweep без правки стратегии)
        thr = float(self.config.get("freqai", {}).get(
            "extrema_threshold", self.extrema_threshold.value))
        h, l, c, o = dataframe["high"], dataframe["low"], dataframe["close"], dataframe["open"]

        bull = _ppr_long(h, l, c, o) | _pinbar_long(o, h, l, c) | _outside_long(h, l, c)
        bear = _ppr_short(h, l, c, o) | _pinbar_short(o, h, l, c) | _outside_short(h, l, c)

        dataframe.loc[
            (dataframe["&-extrema"] < -thr) & (dataframe["do_predict"] == 1) & bull.fillna(False),
            "enter_long",
        ] = 1
        dataframe.loc[
            (dataframe["&-extrema"] > +thr) & (dataframe["do_predict"] == 1) & bear.fillna(False),
            "enter_short",
        ] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"] = 0
        dataframe["exit_short"] = 0
        return dataframe

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force,
                            current_time, entry_tag, side, **kwargs) -> bool:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return False
        sig = df.iloc[-1]
        entry_price = float(rate)
        atr_sig = float(sig.get("atr14", 0.0))
        if not np.isfinite(atr_sig) or atr_sig <= 0:
            return False
        sl_mult = float(self.sl_atr_mult.value)
        tp_mult = float(self.tp_atr_mult.value)
        if side == "long":
            sl_price = entry_price - sl_mult * atr_sig
            tp_price = entry_price + tp_mult * atr_sig
            risk = entry_price - sl_price
        else:
            sl_price = entry_price + sl_mult * atr_sig
            tp_price = entry_price - tp_mult * atr_sig
            risk = sl_price - entry_price
        if risk <= 0:
            return False
        temp_key = f"{pair}_{side}_{current_time.timestamp()}"
        self.trade_data[temp_key] = {
            "entry_price": entry_price, "sl_price": sl_price, "tp_price": tp_price,
            "risk": risk, "atr_signal": atr_sig, "side": side, "entry_time": None,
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

    def custom_stoploss(self, pair, trade, current_time, current_rate,
                        current_profit, after_fill, **kwargs) -> Optional[float]:
        info = self.trade_data.get(trade.id)
        if info is None:
            return None
        return stoploss_from_absolute(info["sl_price"], current_rate=current_rate,
                                      is_short=trade.is_short, leverage=trade.leverage)

    def custom_exit(self, pair, trade, current_time, current_rate,
                   current_profit, **kwargs) -> Optional[str]:
        duration_h = (current_time - trade.open_date_utc).total_seconds() / 3600.0
        if duration_h >= float(self.max_trade_hours.value):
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
            return "tp_long"
        if trade.is_short and float(last["low"]) <= info["tp_price"]:
            return "tp_short"
        return None

    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        stale = [k for k in list(self.trade_data.keys())
                 if isinstance(k, str)
                 and current_time.timestamp() - float(k.rsplit("_", 1)[-1]) > 86400]
        for k in stale:
            self.trade_data.pop(k, None)
