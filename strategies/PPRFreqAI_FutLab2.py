"""
PPRFreqAI_FutLab2 — кластер C2 (11 пар, средняя волатильность).

Пары: ETH, ADA, ZEC, SOL, XRP, DOT, SUI, NEAR, XMR, BCH, 1INCH
Доминирующие фичи кластера: bb_width_20, autocorr_1_20

Паттерн: только PPR (без PinBar).
Таргет: TP=2×ATR, SL=1×ATR, горизонт N=12h (уровень 2 multi-scale).
Маска/вес: ppr_sample_weight_multiplier только на PPR-барах.

Наследует всю логику от PPRFreqAI_1h_ATR без изменений.
"""
from PPRFreqAI_1h_ATR import PPRFreqAI_1h_ATR


class PPRFreqAI_FutLab2(PPRFreqAI_1h_ATR):
    """Кластер C2 — средняя волатильность, краткосрочная память."""
    pass