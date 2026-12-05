"""
PPRFreqAI_4h_v5 — Phase A1: n_estimators=50, упрощённый XGBoost
=================================================================
Идентичен v1 (те же фичи ~79, таргет &-ret_6h).

Изменение: n_estimators=50 — остановиться на оптимуме TensorBoard.
TensorBoard v1 показал: val_0-rmse минимален на раунде ~50, после растёт.
300 деревьев = переобучение. 50 деревьев = оптимальная ёмкость модели.

Конфиг: config_ppr_4h_v5.json (identifier = ppr_4h_v5)
"""

from __future__ import annotations

from PPRFreqAI_4h_v1 import PPRFreqAI_4h_v1


class PPRFreqAI_4h_v5(PPRFreqAI_4h_v1):
    """A1: n_estimators=50, ранняя остановка, без избыточной регуляризации."""

    def version(self) -> str:
        return "4h_v5_1.0"
