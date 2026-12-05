"""
Step 1 теста выхода: тайм-экзит 28→32h (rr 2.0 без изменений).
Меняет ТОЛЬКО sell-параметр max_trade_hours → влияет лишь на хард-экзит по времени,
модель/фичи/identifier не затрагиваются → reuse-safe (RT=0). Набор фич — из конфига (FSX).
"""
from __future__ import annotations

from freqtrade.strategy import IntParameter

from PPRFreqAI_TC_FSX import PPRFreqAI_TC_FSX


class PPRFreqAI_TC_FSX_h32(PPRFreqAI_TC_FSX):
    """Тайм-экзит 32h (база 28h), RR 2.0."""

    max_trade_hours = IntParameter(low=4, high=36, default=32, step=4, space="sell",
                                   optimize=True, load=True)
