"""Тайм-экзит 24h (rr 2.0). Свип хард-экзита, reuse-safe (только sell-параметр)."""
from __future__ import annotations

from freqtrade.strategy import IntParameter

from PPRFreqAI_TC_FSX import PPRFreqAI_TC_FSX


class PPRFreqAI_TC_FSX_h24(PPRFreqAI_TC_FSX):
    """Тайм-экзит 24h, RR 2.0."""

    max_trade_hours = IntParameter(low=4, high=36, default=24, step=4, space="sell",
                                   optimize=True, load=True)
