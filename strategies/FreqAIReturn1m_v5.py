"""
FreqAIReturn1m_v5 — широкий TP 2.0%, SL 1.0% (RR 2:1)
=======================================================
Отличие от v2: TP = 2.0% вместо 1.1%. RR = 2:1 → нужен WR > 33%
для прибыльности. Меньше TP-выходов, но каждый приносит больше.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from FreqAIReturn1m import FreqAIReturn1m  # noqa: E402


class FreqAIReturn1m_v5(FreqAIReturn1m):
    """v5: TP=2.0%, SL=1.0% — RR 2:1."""

    # TP 2.0% немедленно; таймаут 90 мин — выход в любую сторону
    minimal_roi = {"0": 0.020, "90": -1.0}
