"""
IchimokuFreqAI_15m_ETH — 15m-линия исследования Ишимоку (Эксп. 28/3, 2026-07-25).

Тонкий сабкласс движка IchimokuFreqAI_4h_ETH: вся логика (каскад, мета/MFE/MAE/regime-головы,
ATR-барьеры, sample weighting, тайм-фильтр сессий) наследуется без изменений — меняется ТОЛЬКО
таймфрейм. Замысел Эксп. 3: перенести каскад на 15m с переотбором признаков (окно отбора
2024+2025 на 15m) и горизонтами ×4 (1h→15m): meta/mfe 24→96, mae 12→48, regime 72→288 баров;
train_period_days 120 (укорочен по согласованию — на 15m 120д = 11520 баров, достаточно).

Все параметры — через freqai-конфиг. Журнал общий:
user-data-ai/strategies/IchimokuFreqAI_4h_ETH.md (Эксп. 28/3).
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from IchimokuFreqAI_4h_ETH import IchimokuFreqAI_4h_ETH  # noqa: E402


class IchimokuFreqAI_15m_ETH(IchimokuFreqAI_4h_ETH):
    """Ишимоку + FreqAI на 15m (ETH/USDT:USDT). См. Эксп. 28/3 в журнале."""

    timeframe = "15m"
    # startup: Ишимоку-52/shift26 + ATR14 + regime-окно 288 + 1d-ресэмпл (multi_timeframe) —
    # запас с большим коэффициентом, чтобы 1d/4h-группы имели полную историю на первых барах.
    startup_candle_count = 1200
