"""RR 2.0→1.75 (тайм-экзит 28h без изменений). Изолирует эффект более близкого TP. reuse-safe."""
from __future__ import annotations

from freqtrade.strategy import DecimalParameter

from PPRFreqAI_TC_FSX import PPRFreqAI_TC_FSX


class PPRFreqAI_TC_FSX_rr175(PPRFreqAI_TC_FSX):
    """RR 1.75 (база 2.0), тайм-экзит 28h."""

    rr_ratio = DecimalParameter(1.5, 3.0, default=1.75, decimals=2, space="sell")
