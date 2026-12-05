"""
PPRFreqAI_TC_FSX — универсальная money/IC-стратегия TC fwd_sharpe с КОНФИГ-управляемым набором фич.
================================================================================================
`_KEEP` берётся из `freqai.feature_keep_list` конфига (а не из подкласса) — позволяет обучать
матрицу feature-set вариантов (core/nai/wide/pool/bb/bbnai) одним классом, по одному identifier
на вариант. Схема фич детерминирована (список фикс. в конфиге) → reuse-safe (ошибка #29 не возникает).

T1/T2 (primary_target/dt_second_target), гейты и пороги входа — из конфига (наследуется от DT).
Все фичи — `fl_*` с обработкой (Ошибка #30). Источник набора — Фаза 1 (FL-скрининг, журнал §7-§8).
"""
from __future__ import annotations

from PPRFreqAI_TC_money import PPRFreqAI_TC_money


class PPRFreqAI_TC_FSX(PPRFreqAI_TC_money):
    """Набор фич задаётся через freqai.feature_keep_list (см. PPRFreqAI_TC_money.__init__)."""

    pass
