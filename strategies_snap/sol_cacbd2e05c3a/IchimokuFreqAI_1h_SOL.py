"""IchimokuFreqAI_1h_SOL — SOL/USDT:USDT (perp, 1h). Тонкий сабкласс ETH-движка.

Движок `IchimokuFreqAI_4h_ETH.py` пар-агностичен и config-driven: пара из whitelist,
fl_groups/feature_keep/entry_params — из конфига. Здесь меняется только таймфрейм.
Ветка R3 (Interactions_Research §12): перенос МЕТОДОЛОГИИ интеракций на SOL.
"""
from IchimokuFreqAI_4h_ETH import IchimokuFreqAI_4h_ETH


class IchimokuFreqAI_1h_SOL(IchimokuFreqAI_4h_ETH):
    timeframe = "1h"
    startup_candle_count = 400
