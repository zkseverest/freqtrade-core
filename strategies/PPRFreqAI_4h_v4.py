"""
PPRFreqAI_4h_v4 — PPR 4h + LightGBM Iteration 4
=================================================
Итерация 4 по лестнице: переход с XGBoost на LightGBM.

Гипотеза: LightGBM leaf-wise рост деревьев эффективнее для крипто-данных.
C10 LightGBM на 1h дал Calmar 116.3 (+126%). XGBoost на 4h переобучался с ~50 деревьев.

Изменения vs v1:
  - Модель: LightGBMRegressorMultiTarget (XGBoost → LightGBM)
  - Гиперпараметры: n_estimators=150, num_leaves=15, min_child_samples=5 (как C10 1h)
  - Таргет: &-ret_6h (лучший из v1/v2, горизонт 24h)
  - Фичи: те же ~79 фичей что в v1

Конфиг: config_ppr_4h_v4.json (identifier = ppr_4h_v4)
"""

from __future__ import annotations

from PPRFreqAI_4h_v1 import PPRFreqAI_4h_v1


class PPRFreqAI_4h_v4(PPRFreqAI_4h_v1):
    """Итерация 4: LightGBM вместо XGBoost, таргет &-ret_6h, те же фичи."""

    def version(self) -> str:
        return "4h_v4_1.0"
