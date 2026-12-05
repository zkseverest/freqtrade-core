"""
ExtremaMR_v23combo — денежный тест solo-таргета extrema (order=12) на curated combo.

Наследует ВЕСЬ пайплайн v23_dtfl (фичи fl_groups+feature_keep, обучение, extrema-таргет
в &-fwd_sharpe), но ПОЛНОСТЬЮ переопределяет вход/выход под mean-reversion:

  ВХОД (reversal-seek по прогнозу extrema, порог из config → свип):
    extrema_pred < −thr  → дно  → enter_long
    extrema_pred > +thr  → вершина → enter_short
    (extrema_smoothed: −1 у лок. минимума, +1 у максимума — знак прямой, инверсия НЕ нужна)

  ВЫХОД (mean-reversion к EMA50):
    long:  close > EMA50 → exit
    short: close < EMA50 → exit

  Структурный custom_exit/2ATR/time — ОТКЛЮЧЕНЫ (выход только по EMA50).
  Стоп — статический из config (страховка), custom_stoploss отключён.

Порог свипа: freqai.entry_params.extrema_thr (default 0.10).
"""
import logging
from datetime import datetime
from typing import Optional

import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_1h_ATR_v23_dtfl import PPRFreqAI_1h_ATR_v23_dtfl

logger = logging.getLogger(__name__)


class ExtremaMR_v23combo(PPRFreqAI_1h_ATR_v23_dtfl):
    """Solo extrema + curated combo: reversal-seek вход, EMA-выход (mean-reversion).

    Период EMA-выхода — из config (`freqai.entry_params.ema_exit_period`, свип 50/100/200).
    Стоп-лосс отключается через config `stoploss` (−0.99 = чистый MR без стопа).
    """

    # plot_config — чтобы FreqUI рисовал индикаторы стратегии (нужен --export signals).
    plot_config = {
        "main_plot": {
            "ema_exit": {"color": "orange"},
        },
        "subplots": {
            "Extrema prediction": {
                "extrema_pred": {"color": "#1f77b4"},
            },
            "Do predict": {
                "do_predict": {"color": "#888888"},
            },
        },
    }

    def _extrema_thr(self) -> float:
        """Порог сигнала из config (свип без правки .py)."""
        ep = self.config.get("freqai", {}).get("entry_params", {})
        return float(ep.get("extrema_thr", 0.10))

    def _ema_period(self) -> int:
        """Период EMA-выхода из config (свип 50/100/200)."""
        ep = self.config.get("freqai", {}).get("entry_params", {})
        return int(ep.get("ema_exit_period", 50))

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # super() запускает FreqAI (self.freqai.start) → &-fwd_sharpe + do_predict.
        # В режиме ВЬЮЕРА (webserver /pair_history для FreqUI-графика) модели нет, а freqai.start
        # пытается тренироваться и падает → API отдаёт сырьё. Поэтому во вьюере FreqAI НЕ зовём:
        # считаем только ema_exit (чистый TA) — FreqUI рисует линию EMA + сделки из результата.
        rm = getattr(getattr(self, "dp", None), "runmode", None)
        rmv = rm.value if rm is not None else ""
        if rmv in ("backtest", "hyperopt", "live", "dry_run"):
            dataframe = super().populate_indicators(dataframe, metadata)   # полный FreqAI
        else:
            logger.warning("[ExtremaMR] вьюер-режим (%s): FreqAI пропущен, только TA-индикаторы", rmv)
        if dataframe is None or dataframe.empty:
            return dataframe
        dataframe["ema_exit"] = ta.EMA(dataframe, timeperiod=self._ema_period())
        # Чистое имя прогноза (колонка &-fwd_sharpe со спецсимволами в FreqUI не рисуется).
        if "&-fwd_sharpe" in dataframe.columns:
            dataframe["extrema_pred"] = dataframe["&-fwd_sharpe"]
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # reversal-seek: прогноз extrema в &-fwd_sharpe. <−thr = дно → long; >+thr = вершина → short.
        dataframe["enter_long"] = 0
        dataframe["enter_short"] = 0
        pred = "&-fwd_sharpe"
        if pred in dataframe.columns and "do_predict" in dataframe.columns:
            thr = self._extrema_thr()
            dataframe.loc[
                (dataframe[pred] < -thr) & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                (dataframe[pred] > thr) & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # mean-reversion выход: цена вернулась к EMA50.
        dataframe["exit_long"] = 0
        dataframe["exit_short"] = 0
        if "ema_exit" in dataframe.columns:
            dataframe.loc[dataframe["close"] > dataframe["ema_exit"], "exit_long"] = 1
            dataframe.loc[dataframe["close"] < dataframe["ema_exit"], "exit_short"] = 1
        return dataframe

    def custom_exit(
        self, pair: str, trade: "Trade", current_time: datetime,
        current_rate: float, current_profit: float, **kwargs,
    ) -> Optional[str]:
        # Отключаем структурный/тайм-выход — выход только по EMA50 (populate_exit_trend).
        return None

    def custom_stoploss(
        self, pair: str, trade: "Trade", current_time: datetime,
        current_rate: float, current_profit: float, **kwargs,
    ) -> Optional[float]:
        # Статический стоп из config (страховка). None = использовать self.stoploss.
        return None
