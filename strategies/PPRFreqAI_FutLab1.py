"""
PPRFreqAI_FutLab1 — кластер C1 (9 пар, режим-чувствительные).

Пары: BTC, FIL, TON, QTUM, ATOM, SUSHI, HBAR, LINK, ARPA
Доминирующие фичи кластера: choppiness_14, ret_lag_13

Паттерн: только PPR (без PinBar).
Таргет: TP=2×ATR, SL=1×ATR, горизонт N=12h (уровень 2 multi-scale).
Маска/вес: ppr_sample_weight_multiplier только на PPR-барах.

Наследует всю логику от PPRFreqAI_1h_ATR без изменений.
Отдельный класс нужен для идентификации кластера в результатах бэктеста.
"""
from PPRFreqAI_1h_ATR import PPRFreqAI_1h_ATR


class PPRFreqAI_FutLab1(PPRFreqAI_1h_ATR):
    """Кластер C1 — медленные, чувствительные к режиму пары."""
    pass
