"""
PPRFreqAI_v5_M_T4_L10 — T4 с плечом x10 для dry-run
=====================================================
Наследует PPRFreqAI_v5_M_T4 без изменений.
Добавляет только метод leverage() → 10.0.

Параметры позиции:
  stake_amount  = 100 USDT (маржа на сделку)
  leverage      = 10×
  позиция       = 1000 USDT
  stoploss      = custom_stoploss (prev_low/prev_high)
  max_open      = 20
  wallet        = 2000 USDT

Обновлено: 2026-04-10
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from PPRFreqAI_v5_M_Targets import PPRFreqAI_v5_M_T4


class PPRFreqAI_v5_M_T4_L2(PPRFreqAI_v5_M_T4):
    """T4 + leverage x10 для dry-run на 20 парах."""

    def leverage(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_leverage: float,
        max_leverage: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> float:
        """Фиксированное плечо x10 для всех пар и направлений."""
        return 10.0
