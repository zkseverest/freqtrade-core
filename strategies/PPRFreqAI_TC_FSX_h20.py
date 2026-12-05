"""Тайм-экзит 28→20h (rr 2.0 без изменений). Изолирует эффект более раннего форс-экзита. reuse-safe."""
from __future__ import annotations

from freqtrade.strategy import IntParameter

from PPRFreqAI_TC_FSX import PPRFreqAI_TC_FSX


class PPRFreqAI_TC_FSX_h20(PPRFreqAI_TC_FSX):
    """Тайм-экзит 20h (база 28h), RR 2.0."""

    max_trade_hours = IntParameter(low=4, high=36, default=20, step=4, space="sell",
                                   optimize=True, load=True)
