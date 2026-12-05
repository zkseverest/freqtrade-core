"""
Таргет T29: Forward Tail Asymmetry — асимметрия ХВОСТОВ будущего распределения
1-барных доходностей (знаковый сигнал НЕ через среднее).

Гипотеза (RECOMMENDATIONS_2026-07-06 §3.3): среднее будущей доходности на ETH мертво
(5 подтверждений), но ФОРМА распределения может быть предсказуема — среднее и асимметрия
хвостов управляются разными механизмами (jump-риск, каскады ликвидаций, funding-перекосы).

  r = 1-барные доходности будущего окна (t+1 .. t+H)
  q_lo = quantile(r, q) ; q_hi = quantile(r, 1−q)
  target = (q_hi + q_lo) / (q_hi − q_lo + eps)   ∈ ≈[−1, 1]

>0 — хвост вверх толще (потенциал лонга), <0 — хвост вниз толще. Безразмерный,
самонормированный (деление на межквантильный размах убирает уровень волатильности —
иначе таргет был бы редундантен atr_ratio). Квантили робастнее моментов (fwd_skew T30 —
моментный родственник; при скрине проверить попарную редундантность).

⚠️ При H=24 квантиль 0.25/0.75 надёжнее хвостовых 0.10/0.90 (в хвосте всего 2–3 точки);
q=0.10 применять при H≥48. regression. Lookahead только через shift(-H).

reference_feature — та же асимметрия по ПРОШЛОМУ окну (если модель ≈ reference →
метка = автокорреляция перекоса, геометрия).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"

_EPS = 1e-12


def _tail_asym(r: pd.Series, horizon: int, q: float) -> pd.Series:
    """(q_hi + q_lo) / (q_hi − q_lo) по окну из `horizon` значений r (окно КОНЧАЕТСЯ в t)."""
    q_lo = r.rolling(horizon).quantile(q)
    q_hi = r.rolling(horizon).quantile(1.0 - q)
    return ((q_hi + q_lo) / (q_hi - q_lo + _EPS)).clip(-1.0, 1.0)


def compute(
    df: pd.DataFrame,
    horizon: int = 24,
    q: float = 0.25,
) -> pd.Series:
    """target[t] = асимметрия хвостов доходностей БУДУЩЕГО окна (t+1 .. t+H)."""
    r = df["close"].pct_change()
    # rolling-окно r заканчивается в t+H и покрывает r[t+1..t+H] после shift(-H)
    out = _tail_asym(r, horizon, q).shift(-horizon)
    return out.rename(f"fwd_tail_asym_h{horizon}_q{int(q * 100)}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int = 24,
    q: float = 0.25,
    **kwargs,
) -> pd.Series:
    """Past-only зеркало: асимметрия хвостов ПРОШЛОГО окна (t−H+1 .. t)."""
    r = df["close"].pct_change()
    return _tail_asym(r, horizon, q).rename(f"past_tail_asym_h{horizon}_q{int(q * 100)}")
