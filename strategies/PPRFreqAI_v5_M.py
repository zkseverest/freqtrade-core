"""
PPRFreqAI v5_M — вход по close(C2)
====================================
Наследует PPRFreqAI_v5. Меняет только механику входа.

v5 base:
  entry = limit @ prev_high / prev_low  (ретест пробитого уровня)
  Таймаут 24h — ждём откат

v5_M:
  entry = limit @ close(C2)  (цена закрытия сигнальной свечи)
  Таймаут 4h — если за 4 свечи не исполнился → отменяем

Логика:
  close(C2) уже выше prev_high для лонга (условие паттерна).
  Лимитный ордер @ close(C2) исполняется на open(C3) при стандартном проскальзывании.
  Комиссия тейкерная (limit), как и в v5.

SL: за prev_low / prev_high (структура паттерна — без изменений).
risk: от close(C2) до SL.
TP: close(C2) ± risk × rr_ratio.

max_trade_hours: хард-экзит по времени (параметр гипероптимизации, 4-36h, шаг 4h).
"""

from __future__ import annotations

import logging
from typing import Any, Optional
from datetime import datetime

from pandas import DataFrame

from freqtrade.strategy import IntParameter

from PPRFreqAI_v5 import PPRFreqAI_v5

logger = logging.getLogger(__name__)


class PPRFreqAI_v5_M(PPRFreqAI_v5):
    """PPR + FreqAI v5: вход по close(C2) вместо ретеста prev_high/prev_low."""

    # ────────────────────────────────────────────────────────────────────────
    # ХАРД-ЭКЗИТ ПО ВРЕМЕНИ (параметр для hyperopt)
    # Диапазон: 4–36 часов, шаг 4h, default 28h
    # ────────────────────────────────────────────────────────────────────────

    max_trade_hours = IntParameter(
        low=4, high=36, default=28, step=4,
        space="sell", optimize=True, load=True,
    )

    # ────────────────────────────────────────────────────────────────────────
    # ЦЕНА ВХОДА: close(C2)
    # ────────────────────────────────────────────────────────────────────────

    def custom_entry_price(
        self,
        pair: str,
        trade: Optional["Trade"],
        current_time: datetime,
        proposed_rate: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> float:
        """
        Лимитный ордер по close(C2) — цена закрытия сигнальной свечи.
        Для лонга close(C2) > prev_high (условие паттерна) → исполняется сразу.
        Для шорта close(C2) < prev_low (условие паттерна) → исполняется сразу.
        """
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return proposed_rate
        return float(df.iloc[-1]["close"])

    def confirm_trade_entry(
        self,
        pair: str,
        order_type: str,
        amount: float,
        rate: float,
        time_in_force: str,
        current_time: datetime,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> bool:
        """
        SL за структуру паттерна, risk и TP считаем от close(C2).
        """
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return True

        last = df.iloc[-1]
        entry_price = float(last["close"])  # close(C2)

        if side == "long":
            sl_price  = float(last["prev_low"])  * (1.0 - self.SL_OFFSET)
            risk      = entry_price - sl_price
            tp_price  = entry_price + risk * self.rr_ratio.value
        else:
            sl_price  = float(last["prev_high"]) * (1.0 + self.SL_OFFSET)
            risk      = sl_price - entry_price
            tp_price  = entry_price - risk * self.rr_ratio.value

        if risk <= 0:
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
        logger.info(
            "[v5_M] %s %s: entry=%.5f sl=%.5f tp=%.5f risk=%.5f",
            pair, side, entry_price, sl_price, tp_price, risk,
        )
        return True

    # ────────────────────────────────────────────────────────────────────────
    # ТАЙМАУТ: 4 свечи (4h) — вместо 24h
    # close(C2) близко к рынку, не должен висеть дольше
    # ────────────────────────────────────────────────────────────────────────

    def check_entry_timeout(
        self,
        pair: str,
        trade: "Trade",
        order: Any,
        current_time: datetime,
        entry_tag: Optional[str] = None,
        **kwargs,
    ) -> bool:
        """Снимаем ордер если не исполнился за 4 свечи (4h)."""
        return (current_time - trade.open_date_utc).total_seconds() > 4 * 3600

    # ────────────────────────────────────────────────────────────────────────
    # ВЫХОД: TP + ХАРД-ЭКЗИТ ПО ВРЕМЕНИ
    # ────────────────────────────────────────────────────────────────────────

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
        1. Хард-экзит: если сделка висит >= max_trade_hours → закрываем по рынку.
        2. TP-выход: через родительский custom_exit (PPRFreqAI_v5).
        """
        # Хард-экзит по времени
        duration_h = (current_time - trade.open_date_utc).total_seconds() / 3600.0
        if duration_h >= float(self.max_trade_hours.value):
            logger.info(
                "[v5_M] %s: time exit after %.1fh (max=%dh)",
                pair, duration_h, self.max_trade_hours.value,
            )
            return "time_exit"

        # TP-выход (логика из PPRFreqAI_v5)
        return super().custom_exit(
            pair=pair,
            trade=trade,
            current_time=current_time,
            current_rate=current_rate,
            current_profit=current_profit,
            **kwargs,
        )
