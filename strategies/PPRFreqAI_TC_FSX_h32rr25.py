"""
Step 2 теста выхода (кумулятивно на Step 1): тайм-экзит 32h + RR 2.0→2.5.
rr_ratio масштабирует ТОЛЬКО TP (TP=entry±risk×rr) на выходе; вход (min_sharpe/PPR/гейт) и
T1=traj_slope от rr не зависят → reuse-safe (RT=0). Набор фич — из конфига (FSX).
"""
from __future__ import annotations

from freqtrade.strategy import DecimalParameter, IntParameter

from PPRFreqAI_TC_FSX import PPRFreqAI_TC_FSX


class PPRFreqAI_TC_FSX_h32rr25(PPRFreqAI_TC_FSX):
    """Тайм-экзит 32h + RR 2.5 (база 28h / 2.0)."""

    max_trade_hours = IntParameter(low=4, high=36, default=32, step=4, space="sell",
                                   optimize=True, load=True)
    rr_ratio = DecimalParameter(1.5, 3.0, default=2.5, decimals=1, space="sell")
