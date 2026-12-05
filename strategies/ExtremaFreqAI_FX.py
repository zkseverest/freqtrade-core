"""
ExtremaFreqAI_FX — эксперимент новых групп признаков (НЕ отталкиваясь от FL).
============================================================================

Вход/выход/таргет идентичны S1 (ML-only, SL=1×ATR, TP=2×ATR, time_exit, order=12).
Отличие — feature_engineering_standard с 4 наборами (config.freqai.feature_set):

  osc    — осцилляторы перекупленности/перепроданности:
           rsi_14, rsi_7, stoch_k, stoch_d, willr_14, cci_20, mfi_14, roc_10
  chan   — позиция в волатильностном канале:
           bb_pctb, bb_width, atr_ratio, atr_pctile, ema_dist_50, ema_dist_200,
           rvol_24, close_z50
  struct — уровни/структура (lookahead-safe):
           dist_frac_l/h, dist_roll24l/h, dist_roll120l/h, dist_pd l/h, dist_pw l/h
  combo  — кросс-смесь лучшего из всех семейств (12 фич)

Все уровневые/фрактальные признаки lookahead-safe (фрактал .shift(2), календарь — прошлый период).
Для новых прогонов включены FI (plot_feature_importances) и TensorBoard.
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


class ExtremaFreqAI_FX(IStrategy):
    """Extrema regressor + FreqAI, ML-only, наборы osc/chan/struct/combo."""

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
        "entry": "market", "exit": "limit",
        "stoploss": "market", "stoploss_on_exchange": False,
    }
    order_time_in_force = {"entry": "GTC", "exit": "GTC"}

    sl_atr_mult = DecimalParameter(0.5, 2.0, default=1.0, decimals=1, space="sell")
    tp_atr_mult = DecimalParameter(1.5, 3.0, default=2.0, decimals=1, space="sell")
    extrema_threshold = DecimalParameter(0.10, 0.70, default=0.30, decimals=2, space="buy")
    max_trade_hours = IntParameter(4, 36, default=28, step=4, space="sell", optimize=True, load=True)

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        self.trade_data: Dict[Any, Dict[str, Any]] = {}

    def informative_pairs(self) -> list:
        return []

    def feature_engineering_expand_all(self, dataframe, period, metadata, **kwargs):
        return dataframe

    def feature_engineering_expand_basic(self, dataframe, metadata, **kwargs):
        return dataframe

    # ── вспомогательные расчёты признаков ─────────────────────────────────────
    def _feat_osc(self, df: DataFrame) -> None:
        df["%-rsi_14"] = (ta.RSI(df, timeperiod=14) / 100.0).fillna(0.5)
        df["%-rsi_7"] = (ta.RSI(df, timeperiod=7) / 100.0).fillna(0.5)
        st = ta.STOCH(df, fastk_period=14, slowk_period=3, slowd_period=3)
        df["%-stoch_k"] = (st["slowk"] / 100.0).fillna(0.5)
        df["%-stoch_d"] = (st["slowd"] / 100.0).fillna(0.5)
        df["%-willr_14"] = (ta.WILLR(df, timeperiod=14) / 100.0).clip(-1, 0).fillna(-0.5)
        df["%-cci_20"] = (ta.CCI(df, timeperiod=20) / 200.0).clip(-1.5, 1.5).fillna(0.0)
        df["%-mfi_14"] = (ta.MFI(df, timeperiod=14) / 100.0).fillna(0.5)
        df["%-roc_10"] = ta.ROC(df, timeperiod=10).clip(-30, 30).fillna(0.0)

    def _feat_chan(self, df: DataFrame) -> None:
        c = df["close"]
        bb = ta.BBANDS(df, timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
        up, mid, lo = bb["upperband"], bb["middleband"], bb["lowerband"]
        df["%-bb_pctb"] = ((c - lo) / ((up - lo) + EPS)).clip(-0.5, 1.5).fillna(0.5)
        df["%-bb_width"] = ((up - lo) / (mid + EPS)).clip(0, 1).fillna(0.0)
        atr = ta.ATR(df, timeperiod=14)
        df["%-atr_ratio"] = (atr / (c + EPS)).clip(0, 0.2).fillna(0.0)
        df["%-atr_pctile"] = (atr / (atr.rolling(100).mean() + EPS)).clip(0, 3).fillna(1.0)
        df["%-ema_dist_50"] = ((c - ta.EMA(df, timeperiod=50)) / (c + EPS)).clip(-0.5, 0.5).fillna(0.0)
        df["%-ema_dist_200"] = ((c - ta.EMA(df, timeperiod=200)) / (c + EPS)).clip(-0.5, 0.5).fillna(0.0)
        df["%-rvol_24"] = c.pct_change().rolling(24).std().clip(0, 0.2).fillna(0.0)
        sma50, std50 = c.rolling(50).mean(), c.rolling(50).std()
        df["%-close_z50"] = ((c - sma50) / (std50 + EPS)).clip(-4, 4).fillna(0.0)

    def _level(self, df: DataFrame, level: pd.Series, name: str, atr: pd.Series) -> None:
        df[f"%-{name}"] = ((df["close"] - level) / (atr + EPS)).clip(-30, 30).fillna(0.0)

    def _feat_struct(self, df: DataFrame) -> None:
        h, l, c = df["high"], df["low"], df["close"]
        atr = ta.ATR(df, timeperiod=14)
        # фракталы Williams, lookahead-safe (.shift(2))
        frac_lo = (l < l.shift(1)) & (l < l.shift(2)) & (l < l.shift(-1)) & (l < l.shift(-2))
        frac_hi = (h > h.shift(1)) & (h > h.shift(2)) & (h > h.shift(-1)) & (h > h.shift(-2))
        self._level(df, l.where(frac_lo).shift(2).ffill(), "dist_frac_l", atr)
        self._level(df, h.where(frac_hi).shift(2).ffill(), "dist_frac_h", atr)
        # rolling H/L
        self._level(df, l.rolling(25).min(), "dist_roll24l", atr)
        self._level(df, h.rolling(25).max(), "dist_roll24h", atr)
        self._level(df, l.rolling(121).min(), "dist_roll120l", atr)
        self._level(df, h.rolling(121).max(), "dist_roll120h", atr)
        # календарные уровни (прошлый завершённый период)
        date = pd.to_datetime(df["date"])
        for period, tag in [("D", "pd"), ("W", "pw")]:
            per = date.dt.to_period(period)
            gh = h.groupby(per).max().shift(1)
            gl = l.groupby(per).min().shift(1)
            ph = per.map(gh); pl = per.map(gl)
            ph.index = c.index; pl.index = c.index
            self._level(df, ph, f"dist_{tag}h", atr)
            self._level(df, pl, f"dist_{tag}l", atr)

    def _feat_combo(self, df: DataFrame) -> None:
        c = df["close"]
        df["%-rsi_14"] = (ta.RSI(df, timeperiod=14) / 100.0).fillna(0.5)
        bb = ta.BBANDS(df, timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
        df["%-bb_pctb"] = ((c - bb["lowerband"]) / ((bb["upperband"] - bb["lowerband"]) + EPS)).clip(-0.5, 1.5).fillna(0.5)
        macd = ta.MACD(df, fastperiod=12, slowperiod=26, signalperiod=9)
        df["%-macd_hist"] = (macd["macdhist"] / (c + EPS)).clip(-0.05, 0.05).fillna(0.0)
        df["%-mfi_14"] = (ta.MFI(df, timeperiod=14) / 100.0).fillna(0.5)
        df["%-willr_14"] = (ta.WILLR(df, timeperiod=14) / 100.0).clip(-1, 0).fillna(-0.5)
        st = ta.STOCH(df, fastk_period=14, slowk_period=3, slowd_period=3)
        df["%-stoch_k"] = (st["slowk"] / 100.0).fillna(0.5)
        atr = ta.ATR(df, timeperiod=14)
        df["%-atr_ratio"] = (atr / (c + EPS)).clip(0, 0.2).fillna(0.0)
        df["%-ema_dist_200"] = ((c - ta.EMA(df, timeperiod=200)) / (c + EPS)).clip(-0.5, 0.5).fillna(0.0)
        sma50, std50 = c.rolling(50).mean(), c.rolling(50).std()
        df["%-close_z50"] = ((c - sma50) / (std50 + EPS)).clip(-4, 4).fillna(0.0)
        h, l = df["high"], df["low"]
        frac_lo = (l < l.shift(1)) & (l < l.shift(2)) & (l < l.shift(-1)) & (l < l.shift(-2))
        self._level(df, l.where(frac_lo).shift(2).ffill(), "dist_frac_l", atr)
        self._level(df, l.rolling(25).min(), "dist_roll24l", atr)
        date = pd.to_datetime(df["date"])
        per = date.dt.to_period("D")
        pl = per.map(l.groupby(per).min().shift(1)); pl.index = c.index
        self._level(df, pl, "dist_pdl", atr)

    def feature_engineering_standard(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        if dataframe.empty:
            return dataframe
        fset = str(self.config.get("freqai", {}).get("feature_set", "combo")).lower()
        if fset == "osc":
            self._feat_osc(dataframe)
        elif fset == "chan":
            self._feat_chan(dataframe)
        elif fset == "struct":
            self._feat_struct(dataframe)
        else:
            self._feat_combo(dataframe)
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

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if "&-extrema" in dataframe.columns and "do_predict" in dataframe.columns:
            thr = float(self.config.get("freqai", {}).get("extrema_threshold", self.extrema_threshold.value))
            dataframe.loc[(dataframe["&-extrema"] < -thr) & (dataframe["do_predict"] == 1), "enter_long"] = 1
            dataframe.loc[(dataframe["&-extrema"] > +thr) & (dataframe["do_predict"] == 1), "enter_short"] = 1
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
        entry_price = float(rate); atr_sig = float(sig.get("atr14", 0.0))
        if not np.isfinite(atr_sig) or atr_sig <= 0:
            return False
        sl_mult, tp_mult = float(self.sl_atr_mult.value), float(self.tp_atr_mult.value)
        if side == "long":
            sl_price = entry_price - sl_mult * atr_sig; tp_price = entry_price + tp_mult * atr_sig
            risk = entry_price - sl_price
        else:
            sl_price = entry_price + sl_mult * atr_sig; tp_price = entry_price - tp_mult * atr_sig
            risk = sl_price - entry_price
        if risk <= 0:
            return False
        self.trade_data[f"{pair}_{side}_{current_time.timestamp()}"] = {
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
