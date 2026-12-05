"""
PPRFreqAI_FutLab3 — кластер C3 (11 пар, высокая волатильность).

Пары: BNB, DOGE, AAVE, IOTA, EGLD, BAND, TAO, OP, 1000SHIB, AVAX, LTC
Доминирующие фичи кластера: stoch_d_14, autocorr_1_50

Паттерн: только PPR (без PinBar).
Таргет: TP=2×ATR, SL=1×ATR, горизонт N=12h (уровень 2 multi-scale).
Маска/вес: ppr_sample_weight_multiplier только на PPR-барах.

Наследует всю логику от PPRFreqAI_1h_ATR без изменений.
"""
from PPRFreqAI_1h_ATR import PPRFreqAI_1h_ATR


class PPRFreqAI_FutLab3(PPRFreqAI_1h_ATR):
    """Кластер C3 — высокая волатильность, импульсные пары."""
    pass