"""
PinBarFreqAI v0_5_L10 — v0_5 с плечом 10× и max_sl_pct 7%
============================================================

Изменения относительно v0_5:
- leverage() = 10× (было 2×)
- max_sl_pct = 0.07 (было 0.10) — при плече 10× расстояние SL 10%
  означает потерю 100% маржи (ликвидацию). Лимит 7% = 70% маржи.

Модель та же (identifier=pinbar_v0_5_bt25_31p), предсказания из кэша.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from freqtrade.strategy import DecimalParameter

from PinBarFreqAI_v0_5 import PinBarFreqAI_v0_5


class PinBarFreqAI_v0_5_L10(PinBarFreqAI_v0_5):
    """v0_5 с плечом 10× и max_sl_pct 7%."""

    # Снижаем порог flash-crash guard: при плече 10× SL > 7% = > 70% маржи
    max_sl_pct = DecimalParameter(0.05, 0.20, default=0.07, space="buy", optimize=False)

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float,
                 entry_tag: Optional[str], side: str, **kwargs) -> float:
        """Плечо 10× (ограничено максимальным доступным на бирже)."""
        return min(10.0, max_leverage)

    def version(self) -> str:
        return "0.5.1-L10"
