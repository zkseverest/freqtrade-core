"""
Таргет T30: Forward Skewness — скошенность (третий момент) будущего распределения
1-барных доходностей.

Гипотеза (RECOMMENDATIONS_2026-07-06 §3.3): моментный родственник T29 fwd_tail_asymmetry.
Среднее мертво, дисперсия (vol) предсказуема, но безнаковая; skew — знаковая характеристика
формы: >0 — редкие сильные выбросы вверх, <0 — вниз (jump-риск направленный).

  target = skew( r[t+1 .. t+H] ) , clip ±clip

Skew самонормирован (безразмерный, ÷σ³) → уровень волатильности вычтен по построению.
Чувствительнее к выбросам, чем квантильная асимметрия T29 (это и фича, и баг: ловит
jump'ы, но шумит на малых H). При скрине сравнить пару T29/T30 на редундантность
(ожидание: corr высокая; выживает более переносимый).

⚠️ regression. Lookahead только через shift(-H). H=24 — минимум для осмысленного
третьего момента; надёжнее H=48.

reference_feature — skew ПРОШЛОГО окна (модель ≈ reference → автокорреляция перекоса).
"""
from __future__ import annotations

import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(
    df: pd.DataFrame,
    horizon: int = 24,
    clip: float = 3.0,
) -> pd.Series:
    """target[t] = skew 1-барных доходностей будущего окна (t+1 .. t+H), clip ±clip."""
    r = df["close"].pct_change()
    out = r.rolling(horizon).skew().shift(-horizon).clip(-clip, clip)
    return out.rename(f"fwd_skew_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int = 24,
    clip: float = 3.0,
    **kwargs,
) -> pd.Series:
    """Past-only зеркало: skew доходностей прошлого окна (t−H+1 .. t)."""
    r = df["close"].pct_change()
    return r.rolling(horizon).skew().clip(-clip, clip).rename(f"past_skew_h{horizon}")
