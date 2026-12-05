"""Тайм-экзит 20h + RR 1.75 (оба рычага в сторону укорочения). reuse-safe."""
from __future__ import annotations

from freqtrade.strategy import DecimalParameter, IntParameter

from PPRFreqAI_TC_FSX import PPRFreqAI_TC_FSX


class PPRFreqAI_TC_FSX_h20rr175(PPRFreqAI_TC_FSX):
    """Тайм-экзит 20h + RR 1.75 (база 28h / 2.0)."""

    max_trade_hours = IntParameter(low=4, high=36, default=20, step=4, space="sell",
                                   optimize=True, load=True)
    rr_ratio = DecimalParameter(1.5, 3.0, default=1.75, decimals=2, space="sell")
