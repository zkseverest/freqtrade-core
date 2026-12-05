"""
ExtremaFreqAI_MR — концепция ВОЗВРАТА К СРЕДНЕМУ (mean reversion).
==================================================================

Идея: extrema = пик отклонения от средней. Входим при большом отклонении,
выходим при возврате цены к выбранной средней (TP = пересечение средней — moving target).

ВХОД: pred < -thr (long) / pred > +thr (short), do_predict. (чистый ML-порог)
СТОП: 1×ATR (согласован с близкой MR-целью; НЕ далёкий).
TP (config.freqai.tp_ma):
  ema20 / sma50  — возврат к скользящей средней (перп)
  vwap           — возврат к СПОТОВОМУ rolling VWAP(24)  ← справедливая цена по споту
  Цель пересчитывается каждый бар (moving target) в custom_exit.
Время-выход = max_trade_hours.

НАБОРЫ ПРИЗНАКОВ (config.freqai.feature_set):
  mr_pure  — чистое отклонение: dist_sma20/50, dist_ema20/50/200, close_z50/100, bb_pctb, dist_vwap24(перп)
  mr_combo — отклонение + победители: dist_sma50, dist_ema200, close_z50, bb_pctb, dist_vwap24,
             rsi_14, macd_hist, dist_frac_l, dist_roll24l
  mr_spot  — СПОТ-объём + победители: dist_spot_vwap24/48, vol_spot_z48, spot_obv_chg10,
             perp_spot_ratio_z, spot_cvd_rel20, rsi_14, macd_hist, dist_frac_l

Спот-данные грузятся из data/binance/<PAIR>-1h.feather и мёржатся по дате (как Feature Lab).
Lookahead-safe: средние/vwap/z-score causal, фрактал .shift(2). Спот выровнен по дате (без сдвига вперёд).
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import DecimalParameter, IntParameter, IStrategy, stoploss_from_absolute

logger = logging.getLogger(__name__)
EPS = 1e-9
DATA_DIR = "/freqtrade/user_data/data/binance"


class ExtremaFreqAI_MR(IStrategy):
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

    sl_atr_mult = DecimalParameter(0.5, 2.0, default=1.0, decimals=1, space="sell")
    extrema_threshold = DecimalParameter(0.10, 0.70, default=0.40, decimals=2, space="buy")
    max_trade_hours = IntParameter(4, 48, default=28, step=4, space="sell", optimize=True, load=True)
    # Фильтр отклонения от целевой средней: входим ТОЛЬКО если цена далеко от средней
    # (≥ dev_filter_atr × ATR). Иначе MR-вход некогерентен (TP-средняя впритык).
    dev_filter_atr = DecimalParameter(0.0, 3.0, default=1.0, decimals=1, space="buy")

    # Средние-цели TP на главном графике (видно в FreqUI), score — в субплоте
    plot_config = {
        "main_plot": {
            "tp_ema20": {"color": "#26a69a"},
            "tp_sma50": {"color": "#ef5350"},
            "tp_vwap": {"color": "#ab47bc"},
        },
        "subplots": {"Extrema_score": {"&-extrema": {"color": "#1e88e5"}}},
    }

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        self.trade_data: Dict[Any, Dict[str, Any]] = {}

    def informative_pairs(self) -> list:
        return []

    def feature_engineering_expand_all(self, dataframe, period, metadata, **kwargs):
        return dataframe

    def feature_engineering_expand_basic(self, dataframe, metadata, **kwargs):
        return dataframe

    # ── загрузка спот-данных (мёрж по дате) ───────────────────────────────────
    def _merge_spot(self, dataframe: DataFrame, pair: str) -> DataFrame:
        """Подмешивает спот volume+OHLC из feather по дате. Без сдвига вперёд (causal)."""
        spot_file = pair.split(":")[0].replace("/", "_")  # BTC/USDT:USDT -> BTC_USDT
        path = Path(f"{DATA_DIR}/{spot_file}-1h.feather")
        if not path.exists():
            return dataframe
        try:
            sdf = pd.read_feather(path).set_index("date")
            idx = pd.to_datetime(dataframe["date"])
            for col in ("volume", "close", "high", "low"):
                dataframe[f"spot_{col}"] = sdf[col].reindex(idx).values
        except Exception as e:
            logger.warning("[MR] spot merge fail %s: %s", pair, e)
        return dataframe

    @staticmethod
    def _vwap(price: pd.Series, vol: pd.Series, n: int) -> pd.Series:
        return (price * vol).rolling(n).sum() / (vol.rolling(n).sum() + EPS)

    # ── признаки ──────────────────────────────────────────────────────────────
    def feature_engineering_standard(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        if dataframe.empty:
            return dataframe
        fset = str(self.config.get("freqai", {}).get("feature_set", "mr_combo")).lower()
        c, h, l, o, v = (dataframe["close"], dataframe["high"], dataframe["low"],
                         dataframe["open"], dataframe["volume"])
        atr = ta.ATR(dataframe, timeperiod=14)

        def dist_ma(ma, name):
            dataframe[f"%-dist_{name}"] = ((c - ma) / (atr + EPS)).clip(-30, 30).fillna(0.0)

        if fset == "mr_pure":
            dist_ma(c.rolling(20).mean(), "sma20")
            dist_ma(c.rolling(50).mean(), "sma50")
            dist_ma(ta.EMA(dataframe, 20), "ema20")
            dist_ma(ta.EMA(dataframe, 50), "ema50")
            dist_ma(ta.EMA(dataframe, 200), "ema200")
            for n in (50, 100):
                m, s = c.rolling(n).mean(), c.rolling(n).std()
                dataframe[f"%-close_z{n}"] = ((c - m) / (s + EPS)).clip(-4, 4).fillna(0.0)
            bb = ta.BBANDS(dataframe, timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
            dataframe["%-bb_pctb"] = ((c - bb["lowerband"]) / ((bb["upperband"] - bb["lowerband"]) + EPS)).clip(-0.5, 1.5).fillna(0.5)
            tp = (h + l + c) / 3
            dist_ma(self._vwap(tp, v, 24), "vwap24")

        elif fset == "mr_spot":
            dataframe = self._merge_spot(dataframe, metadata["pair"])
            if "spot_volume" in dataframe.columns:
                sv = dataframe["spot_volume"].fillna(0.0)
                sc = dataframe["spot_close"].fillna(c)
                sh, sl_ = dataframe["spot_high"].fillna(h), dataframe["spot_low"].fillna(l)
                stp = (sh + sl_ + sc) / 3
                dist_ma(self._vwap(stp, sv, 24), "spot_vwap24")
                dist_ma(self._vwap(stp, sv, 48), "spot_vwap48")
                m48, s48 = sv.rolling(48).mean(), sv.rolling(48).std()
                dataframe["%-vol_spot_z48"] = ((sv - m48) / (s48 + EPS)).clip(-5, 5).fillna(0.0)
                obv_spot = (np.sign(sc.diff().fillna(0.0)) * sv).cumsum()
                dataframe["%-spot_obv_chg10"] = obv_spot.pct_change(10).clip(-2, 2).fillna(0.0)
                ratio = v / (sv + EPS)
                rm, rs = ratio.rolling(48).mean(), ratio.rolling(48).std()
                dataframe["%-perp_spot_ratio_z"] = ((ratio - rm) / (rs + EPS)).clip(-5, 5).fillna(0.0)
                signed = sv * np.sign(sc - dataframe["spot_close"].shift(1).fillna(sc))
                dataframe["%-spot_cvd_rel20"] = (signed.rolling(20).sum() / (sv.rolling(20).sum() + EPS)).clip(-1, 1).fillna(0.0)
            else:
                for nm in ("dist_spot_vwap24", "dist_spot_vwap48", "vol_spot_z48",
                           "spot_obv_chg10", "perp_spot_ratio_z", "spot_cvd_rel20"):
                    dataframe[f"%-{nm}"] = 0.0
            self._winners(dataframe, c, h, l, atr)

        else:  # mr_combo
            dist_ma(c.rolling(50).mean(), "sma50")
            dist_ma(ta.EMA(dataframe, 200), "ema200")
            m, s = c.rolling(50).mean(), c.rolling(50).std()
            dataframe["%-close_z50"] = ((c - m) / (s + EPS)).clip(-4, 4).fillna(0.0)
            bb = ta.BBANDS(dataframe, timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
            dataframe["%-bb_pctb"] = ((c - bb["lowerband"]) / ((bb["upperband"] - bb["lowerband"]) + EPS)).clip(-0.5, 1.5).fillna(0.5)
            tp = (h + l + c) / 3
            dist_ma(self._vwap(tp, v, 24), "vwap24")
            self._winners(dataframe, c, h, l, atr)
        return dataframe

    def _winners(self, df, c, h, l, atr):
        """Проверенные ранее победители: rsi_14, macd_hist, dist_frac_l, dist_roll24l."""
        df["%-rsi_14"] = (ta.RSI(df, timeperiod=14) / 100.0).fillna(0.5)
        macd = ta.MACD(df, fastperiod=12, slowperiod=26, signalperiod=9)
        df["%-macd_hist"] = (macd["macdhist"] / (c + EPS)).clip(-0.05, 0.05).fillna(0.0)
        frac_lo = (l < l.shift(1)) & (l < l.shift(2)) & (l < l.shift(-1)) & (l < l.shift(-2))
        fl = l.where(frac_lo).shift(2).ffill()
        df["%-dist_frac_l"] = ((c - fl) / (atr + EPS)).clip(-30, 30).fillna(0.0)
        df["%-dist_roll24l"] = ((c - l.rolling(25).min()) / (atr + EPS)).clip(-30, 30).fillna(0.0)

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
            return min(float(self.config.get("freqai", {}).get("trade_leverage", 1.0)), max_leverage)
        except Exception:
            return 1.0

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe
        c, h, l, v = dataframe["close"], dataframe["high"], dataframe["low"], dataframe["volume"]
        dataframe["atr14"] = ta.ATR(dataframe, timeperiod=14)
        # TP-средние (moving target для custom_exit)
        dataframe["tp_ema20"] = ta.EMA(dataframe, 20)
        dataframe["tp_sma50"] = c.rolling(50).mean()
        # спот-VWAP для TP=vwap (если есть спот)
        d2 = self._merge_spot(dataframe.copy(), metadata["pair"])
        if "spot_volume" in d2.columns:
            sv = d2["spot_volume"].fillna(0.0)
            stp = (d2["spot_high"].fillna(h) + d2["spot_low"].fillna(l) + d2["spot_close"].fillna(c)) / 3
            dataframe["tp_vwap"] = self._vwap(stp, sv, 24)
        else:
            tp = (h + l + c) / 3
            dataframe["tp_vwap"] = self._vwap(tp, v, 24)  # fallback на перп-vwap
        if self.config.get("freqai", {}).get("enabled", False):
            dataframe = self.freqai.start(dataframe, metadata, self)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if "&-extrema" in dataframe.columns and "do_predict" in dataframe.columns:
            thr = float(self.config.get("freqai", {}).get("extrema_threshold", self.extrema_threshold.value))
            tp_ma = str(self.config.get("freqai", {}).get("tp_ma", "sma50")).lower()
            col = {"ema20": "tp_ema20", "sma50": "tp_sma50", "vwap": "tp_vwap"}.get(tp_ma, "tp_sma50")
            mean = dataframe[col]
            dev_mult = float(self.config.get("freqai", {}).get("dev_filter_atr", self.dev_filter_atr.value))
            dev = dev_mult * dataframe["atr14"]
            c = dataframe["close"]
            dp = dataframe["do_predict"] == 1
            # ФИЛЬТР ОТКЛОНЕНИЯ: long только если цена ниже средней на ≥ dev (реальный экстремум снизу),
            # short только если выше средней на ≥ dev. Цель TP (средняя) тогда = реальная награда.
            dataframe.loc[(dataframe["&-extrema"] < -thr) & dp & (c < mean - dev), "enter_long"] = 1
            dataframe.loc[(dataframe["&-extrema"] > +thr) & dp & (c > mean + dev), "enter_short"] = 1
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
        entry = float(rate); atr = float(sig.get("atr14", 0.0))
        if not np.isfinite(atr) or atr <= 0:
            return False
        sl_mult = float(self.sl_atr_mult.value)
        sl_price = entry - sl_mult * atr if side == "long" else entry + sl_mult * atr
        self.trade_data[f"{pair}_{side}_{current_time.timestamp()}"] = {
            "entry": entry, "sl_price": sl_price, "side": side, "entry_time": None,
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
        return stoploss_from_absolute(info["sl_price"], current_rate=current_rate, is_short=trade.is_short, leverage=trade.leverage)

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
        tp_ma = str(self.config.get("freqai", {}).get("tp_ma", "sma50")).lower()
        col = {"ema20": "tp_ema20", "sma50": "tp_sma50", "vwap": "tp_vwap"}.get(tp_ma, "tp_sma50")
        target = float(last.get(col, np.nan))
        if not np.isfinite(target):
            return None
        # TP = возврат к средней (пересечение)
        if not trade.is_short and float(last["high"]) >= target:
            return f"tp_{tp_ma}_long"
        if trade.is_short and float(last["low"]) <= target:
            return f"tp_{tp_ma}_short"
        return None

    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        stale = [k for k in list(self.trade_data.keys())
                 if isinstance(k, str) and current_time.timestamp() - float(k.rsplit("_", 1)[-1]) > 86400]
        for k in stale:
            self.trade_data.pop(k, None)
