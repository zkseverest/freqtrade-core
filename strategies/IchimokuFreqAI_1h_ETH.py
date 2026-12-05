"""
IchimokuFreqAI_1h_ETH — 1h-линия исследования Ишимоку (§PLAN-1H).

Тонкий сабкласс движка IchimokuFreqAI_4h_ETH: вся логика (мета-таргет, vol-таргет формы
V0/V1/V2, abs/pct гейт, стили входа, ATR-барьер, sample weighting) наследуется без изменений —
меняется ТОЛЬКО таймфрейм. 4h-линия (флагман ens3) заморожена как research-актив в базовом
классе; 1h-калибровка (нативный отбор фич, percentile-таргет, орденфлоу, сетка горизонтов) —
здесь.

Все параметры — через freqai-конфиг (dt_params.vol_target_mode/horizon/vol_denom_bars,
entry_params.vol_gate_mode/…). Журнал общий: user-data-ai/strategies/IchimokuFreqAI_4h_ETH.md
(§PLAN-1H + история 1h-прогонов).
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from IchimokuFreqAI_4h_ETH import IchimokuFreqAI_4h_ETH  # noqa: E402


class IchimokuFreqAI_1h_ETH(IchimokuFreqAI_4h_ETH):
    """Ишимоку + FreqAI на 1h (ETH/USDT:USDT). См. §PLAN-1H в журнале."""

    timeframe = "1h"
    # startup: rolling(200)/Ишимоку-52 в барах ТФ-независимы; запас как в базе
    startup_candle_count = 400
