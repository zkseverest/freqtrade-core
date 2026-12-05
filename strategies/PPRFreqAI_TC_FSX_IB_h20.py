"""IB-вход (continuation) + тайм-экзит 20h (принятая логика выхода §12f). reuse-safe."""
from __future__ import annotations

from freqtrade.strategy import IntParameter

from PPRFreqAI_TC_FSX_IB import PPRFreqAI_TC_FSX_IB


class PPRFreqAI_TC_FSX_IB_h20(PPRFreqAI_TC_FSX_IB):
    """Inside Bar continuation вход, тайм-экзит 20h, rr2.0 (ATR/структурный — из конфига)."""

    max_trade_hours = IntParameter(low=4, high=36, default=20, step=4, space="sell",
                                   optimize=True, load=True)
