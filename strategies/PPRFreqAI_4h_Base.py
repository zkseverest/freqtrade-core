"""
PPRFreqAI_4h_Base — PPR паттерн на 4h без ML (бенчмарк)
=========================================================
Наследует торговую логику PPRFreqAI_v5_M (close(C2) entry, SL/TP структурный, time exit).

Назначение: бенчмарк для исследования PPR 4h + XGBoost.
ML-версия (PPRFreqAI_4h_v1) должна улучшать Calmar этой стратегии на ≥30%.

Изменения vs PPRFreqAI_v5_M (1h):
  - timeframe = "4h"
  - max_trade_hours = 336 (14 дней), без оптимизации в Phase 1
  - check_entry_timeout = 4 свечи × 4h = 16h
  - custom_exit: candle_sec = 4h (пропускаем TP-проверку внутри первой 4h свечи)
  - populate_indicators: PPR паттерн без freqai.start()
  - populate_entry_trend: только PPR паттерн, без ML фильтра
  - Нет feature_engineering_*, set_freqai_targets (не FreqAI стратегия)

SL/TP логика (унаследована):
  - Вход: close(C2) — цена закрытия сигнальной 4h свечи
  - SL: prev_low(−0.1%) для long / prev_high(+0.1%) для short
  - TP: entry ± risk × rr_ratio (по умолчанию 2.0)
"""

from __future__ import annotations

import logging
from typing import Any, Optional
from datetime import datetime

import numpy as np
from pandas import DataFrame

from freqtrade.strategy import IntParameter

from PPRFreqAI_v5_M import PPRFreqAI_v5_M

logger = logging.getLogger(__name__)


class PPRFreqAI_4h_Base(PPRFreqAI_v5_M):
    """Чистый PPR паттерн на 4h без FreqAI — бенчмарк для 4h исследования."""

    timeframe = "4h"
    # Ichimoku(52) + rolling(50) + shift(2) = 104 свечи × 4h = 17 дней
    startup_candle_count: int = 150

    # Time exit: 24–336h (1–14 дней с шагом 1 день = 24h)
    # В Phase 1 не оптимизируем — используем максимум как страховку от зомби
    max_trade_hours = IntParameter(
        low=24, high=336, default=336, step=24,
        space="sell", optimize=False, load=True,
    )

    # ──────────────────────────────────────────────────────────────────────────
    # ИНДИКАТОРЫ — PPR паттерн без freqai.start()
    # ──────────────────────────────────────────────────────────────────────────

    def populate_indicators(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """PPR паттерн v5 (C0-агностичный) на 4h свечах. freqai.start() НЕ вызывается."""
        if dataframe.empty:
            return dataframe

        # Базовые уровни PPR (нужны для confirm_trade_entry → SL/TP расчёт)
        dataframe["prev_high"]   = dataframe["high"].shift(1)
        dataframe["prev_low"]    = dataframe["low"].shift(1)
        dataframe["prev_open"]   = dataframe["open"].shift(1)
        dataframe["prev_close"]  = dataframe["close"].shift(1)
        dataframe["prev2_high"]  = dataframe["high"].shift(2)
        dataframe["prev2_low"]   = dataframe["low"].shift(2)
        dataframe["prev2_open"]  = dataframe["open"].shift(2)
        dataframe["prev2_close"] = dataframe["close"].shift(2)

        # Бычий PPR v5 (C0-агностичный):
        #   C1(n-1): медвежья + новый локальный минимум (Push вниз)
        #   C2(n):   бычья + close > high(C1) + low ≥ low(C1) (Reversal вверх)
        dataframe["ppr_long"] = (
            (dataframe["prev_close"]  < dataframe["prev_open"])
            & (dataframe["prev_low"]   < dataframe["prev2_low"])
            & (dataframe["close"]      > dataframe["open"])
            & (dataframe["close"]      > dataframe["prev_high"])
            & (dataframe["low"]        >= dataframe["prev_low"])
        )

        # Медвежий PPR v5 (C0-агностичный):
        #   C1(n-1): бычья + новый локальный максимум (Push вверх)
        #   C2(n):   медвежья + close < low(C1) + high ≤ high(C1) (Reversal вниз)
        dataframe["ppr_short"] = (
            (dataframe["prev_close"]  > dataframe["prev_open"])
            & (dataframe["prev_high"] > dataframe["prev2_high"])
            & (dataframe["close"]     < dataframe["open"])
            & (dataframe["close"]     < dataframe["prev_low"])
            & (dataframe["high"]      <= dataframe["prev_high"])
        )

        dataframe["ppr_long_mark"]  = np.where(dataframe["ppr_long"],  1, 0)
        dataframe["ppr_short_mark"] = np.where(dataframe["ppr_short"], 1, 0)

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ ВХОДА / ВЫХОДА
    # ──────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """Вход только по PPR паттерну, без ML фильтра."""
        dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
        dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1
        return dataframe

    def populate_exit_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """Выход управляется через custom_stoploss (SL) и custom_exit (TP + time)."""
        dataframe["exit_long"]  = 0
        dataframe["exit_short"] = 0
        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # ТАЙМАУТ ОРДЕРА: 4 свечи × 4h = 16h
    # ──────────────────────────────────────────────────────────────────────────

    def check_entry_timeout(
        self,
        pair: str,
        trade: "Trade",
        order: Any,
        current_time: datetime,
        entry_tag: Optional[str] = None,
        **kwargs,
    ) -> bool:
        """Снимаем ордер если не исполнился за 4 свечи × 4h = 16h."""
        return (current_time - trade.open_date_utc).total_seconds() > 16 * 3600

    # ──────────────────────────────────────────────────────────────────────────
    # ВЫХОД: TP + TIME EXIT (candle_sec = 4h для пропуска первой свечи)
    # ──────────────────────────────────────────────────────────────────────────

    def custom_exit(
        self,
        pair: str,
        trade: "Trade",
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> Optional[str]:
        """
        1. Time exit: если сделка >= max_trade_hours → закрываем.
        2. TP: проверяем высокий/низкий на последней свече.
           Пропускаем проверку в первые 4h (одна 4h свеча) после входа.
        """
        duration_h = (current_time - trade.open_date_utc).total_seconds() / 3600.0
        if duration_h >= float(self.max_trade_hours.value):
            logger.info(
                "[4h_Base] %s: time_exit after %.1fh (max=%dh)",
                pair, duration_h, self.max_trade_hours.value,
            )
            return "time_exit"

        info = self.trade_data.get(trade.id)
        if info is None:
            return None

        # Пропускаем TP-проверку внутри первой 4h свечи после входа
        if info.get("entry_time"):
            if 0 < (current_time - info["entry_time"]).total_seconds() < 4 * 3600:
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
