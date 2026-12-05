"""
ExtremaMR — ЧИСТАЯ самостоятельная FreqAI-стратегия (без наследования легаси-цепочки).

Идея: FreqAI предсказывает сглаженный экстремум (разворот, order=24), вход reversal-seek
(у предсказанного дна — long, у вершины — short), выход mean-reversion при возврате к EMA.

FreqUI-рендеринг индикаторов:
  • EMA50/100/200 считаются ЧИСТЫМ TA в populate_indicators — рисуются всегда.
  • FreqAI (self.freqai.start) зовётся ТОЛЬКО в backtest/live — во вьюер-режиме (webserver
    /pair_history для графика) пропускается, поэтому анализ НЕ падает и EMA отрисовываются.
  • enter_tag = прогноз (видно на свече входа в тултипе FreqUI = «на какой свече было предсказание»).

Свип: EMA-период выхода и порог входа — из config.freqai.entry_params (без правки .py).
Стоп-лосс отключён (stoploss из config, −0.99 = чистый MR).
"""
import logging
from datetime import datetime
from typing import Optional

import numpy as np
import talib.abstract as ta
from pandas import DataFrame
from scipy.ndimage import gaussian_filter1d
from scipy.signal import argrelextrema

from freqtrade.strategy import IStrategy

logger = logging.getLogger(__name__)

_TRADING = ("backtest", "hyperopt", "live", "dry_run")


class ExtremaMR(IStrategy):
    timeframe = "1h"
    can_short = True
    process_only_new_candles = True
    use_exit_signal = True
    minimal_roi = {"0": 100.0}      # ROI отключён — выход только по сигналу EMA
    stoploss = -0.99                # стоп фактически отключён (чистый MR); переопределяется config
    startup_candle_count = 220

    plot_config = {
        "main_plot": {
            "ema50":  {"color": "#2ca02c"},
            "ema100": {"color": "#ff7f0e"},
            "ema200": {"color": "#d62728"},
        },
        "subplots": {
            "Extrema prediction": {"extrema_pred": {"color": "#1f77b4"}},
        },
    }

    # ── настройки свипа из config ────────────────────────────────────────────
    def _thr(self) -> float:
        return float(self.config.get("freqai", {}).get("entry_params", {}).get("extrema_thr", 0.10))

    def _ema_exit_period(self) -> int:
        return int(self.config.get("freqai", {}).get("entry_params", {}).get("ema_exit_period", 200))

    def _order(self) -> int:
        return int(self.config.get("freqai", {}).get("entry_params", {}).get("extrema_order", 24))

    # ── FreqAI: фичи ─────────────────────────────────────────────────────────
    def feature_engineering_expand_all(self, dataframe: DataFrame, period: int,
                                       metadata: dict, **kwargs) -> DataFrame:
        # Мультипериодные фичи (FreqAI размножит по indicator_periods_candles).
        dataframe["%-rsi"] = ta.RSI(dataframe, timeperiod=period)
        dataframe["%-roc"] = ta.ROC(dataframe, timeperiod=period)
        dataframe["%-mfi"] = ta.MFI(dataframe, timeperiod=period)
        dataframe["%-willr"] = ta.WILLR(dataframe, timeperiod=period)
        stoch = ta.STOCH(dataframe, fastk_period=period)
        dataframe["%-stoch_k"] = stoch["slowk"]
        atr = ta.ATR(dataframe, timeperiod=period)
        # нормированная дистанция до недавнего минимума/максимума (структура — драйвер разворота)
        dataframe["%-dist_low"] = (dataframe["close"] - dataframe["low"].rolling(period).min()) / atr
        dataframe["%-dist_high"] = (dataframe["high"].rolling(period).max() - dataframe["close"]) / atr
        return dataframe

    def feature_engineering_standard(self, dataframe: DataFrame,
                                     metadata: dict, **kwargs) -> DataFrame:
        # Одиночные фичи (без размножения по периодам).
        macd = ta.MACD(dataframe)
        dataframe["%-macd"] = macd["macd"]
        dataframe["%-macd_hist"] = macd["macdhist"]
        dataframe["%-ema50_dist"] = (dataframe["close"] - ta.EMA(dataframe, timeperiod=50)) / dataframe["close"]
        dataframe["%-ret_1"] = dataframe["close"].pct_change()
        return dataframe

    def set_freqai_targets(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        # extrema_smoothed order=N: −1 у лок. минимума, +1 у максимума, gaussian-сглажено.
        n = self._order()
        low = dataframe["low"].to_numpy()
        high = dataframe["high"].to_numpy()
        lab = np.zeros(len(dataframe), dtype=float)
        lab[argrelextrema(low, np.less_equal, order=n)[0]] = -1.0
        lab[argrelextrema(high, np.greater_equal, order=n)[0]] = 1.0
        sm = gaussian_filter1d(lab, sigma=max(1.0, n / 4.0))
        pos = np.where(sm > 0, sm, 0.0)
        neg = np.where(sm < 0, sm, 0.0)
        if pos.max() > 0:
            pos = pos / pos.max()
        if abs(neg.min()) > 0:
            neg = neg / abs(neg.min())
        dataframe["&-extrema"] = pos + neg
        return dataframe

    # ── индикаторы: EMA всегда (TA), FreqAI только в торговле/бэктесте ────────
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["ema50"] = ta.EMA(dataframe, timeperiod=50)
        dataframe["ema100"] = ta.EMA(dataframe, timeperiod=100)
        dataframe["ema200"] = ta.EMA(dataframe, timeperiod=200)

        rm = getattr(getattr(self, "dp", None), "runmode", None)
        rmv = rm.value if rm is not None else ""
        if rmv in _TRADING:
            dataframe = self.freqai.start(dataframe, metadata, self)
            if "&-extrema" in dataframe.columns:
                dataframe["extrema_pred"] = dataframe["&-extrema"]
        else:
            logger.info("[ExtremaMR] вьюер-режим (%s): FreqAI пропущен, только EMA-индикаторы", rmv)
        return dataframe

    # ── вход: reversal-seek по прогнозу ──────────────────────────────────────
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["enter_long"] = 0
        dataframe["enter_short"] = 0
        ema_col = f"ema{self._ema_exit_period()}"
        if ("extrema_pred" in dataframe.columns and "do_predict" in dataframe.columns
                and ema_col in dataframe.columns):
            thr = self._thr()
            ok = dataframe["do_predict"] == 1
            # MR: лонг только НИЖЕ средней (реальная просадка), шорт только ВЫШЕ средней.
            # Иначе вход выше средней → условие выхода (close>ema) истинно сразу → мгновенный выход.
            long_sig = ok & (dataframe["extrema_pred"] < -thr) & (dataframe["close"] < dataframe[ema_col])
            short_sig = ok & (dataframe["extrema_pred"] > thr) & (dataframe["close"] > dataframe[ema_col])
            dataframe.loc[long_sig, ["enter_long", "enter_tag"]] = [1, "pred_bottom"]
            dataframe.loc[short_sig, ["enter_short", "enter_tag"]] = [1, "pred_top"]
        return dataframe

    # ── выход: mean-reversion к EMA ──────────────────────────────────────────
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"] = 0
        dataframe["exit_short"] = 0
        ema_col = f"ema{self._ema_exit_period()}"
        if ema_col in dataframe.columns:
            dataframe.loc[dataframe["close"] > dataframe[ema_col], "exit_long"] = 1
            dataframe.loc[dataframe["close"] < dataframe[ema_col], "exit_short"] = 1
        return dataframe
