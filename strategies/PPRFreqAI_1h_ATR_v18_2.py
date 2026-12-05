"""
PPRFreqAI_1h_ATR_v18_2 — v18_deriv + вход по 50%-ОТКАТУ (лимит 12ч)
====================================================================

Наследование: v18_2 → v18 → v17 → v16 → v15 → v9.
Модификация НЕ трогает фичи/модель (только цена/тайминг входа) → backtest
переиспользует предсказания identifier=v18_deriv (та же модель, без обучения).

Гипотеза: прежде чем уйти в профит, цена немного откатывает. Вход не по рынку,
а лимит-заявкой на откате retrace_pct диапазона сигнальной свечи:
  long:  high - retrace_pct*(high-low)   (ждём снижения цены)
  short: low  + retrace_pct*(high-low)   (ждём роста цены)
Заявка живёт 12ч (config: unfilledtimeout.entry=720 минут). Не заполнилась → отмена.

Конфиг:
   freqai.retrace_pct: 0.5
   unfilledtimeout: {"entry": 720, "exit": 720, "unit": "minutes"}
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict

from PPRFreqAI_1h_ATR_v18 import PPRFreqAI_1h_ATR_v18


class PPRFreqAI_1h_ATR_v18_2(PPRFreqAI_1h_ATR_v18):
    """v18_2: v18_deriv + лимит-вход по 50%-откату сигнальной свечи."""

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        _fr = self.config.get("freqai", {})
        self.retrace_pct: float = float(_fr.get("retrace_pct", 0.5))

    def custom_entry_price(
        self, pair: str, current_time: datetime, proposed_rate: float,
        entry_tag: Any, side: str, **kwargs
    ) -> float:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or len(df) == 0:
            return proposed_rate
        last = df.iloc[-1]
        rng = float(last["high"]) - float(last["low"])
        if rng <= 0:
            return proposed_rate
        if side == "long":
            return float(last["high"]) - self.retrace_pct * rng   # ждём снижения
        return float(last["low"]) + self.retrace_pct * rng        # short: ждём роста
