"""
FreqAIReturn1m_v4 — повышенный порог входа 1.5%
================================================
Отличие от v2: ENTRY_THRESHOLD = 0.015 (входим только если модель
предсказывает движение ≥ 1.5%, а не 1%). Меньше сделок, выше качество.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from FreqAIReturn1m import FreqAIReturn1m  # noqa: E402


class FreqAIReturn1m_v4(FreqAIReturn1m):
    """v4: ENTRY_THRESHOLD = 0.015 — фильтруем слабые сигналы."""

    ENTRY_THRESHOLD: float = 0.015
